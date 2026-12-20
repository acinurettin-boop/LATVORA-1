"""Scale encoder (3.19 item 2): capacity as a dial, written into the scale path only.

A causal sequence encoder over the TARGET's own window whose only effect on the model is one additive, bounded,
zero-initialised term of ``f_sigma`` (the log-scale correction of the scale branch):

    z            = encode(tgt_x [B,L,F], tgt_mask [B,L], tgt_q [B,S])                      state [B, width]
    raw[b, q]    = sum_w sum_m z[b, w] * scale_w[w, m] * psi_m(d_q, h_q)                   (einsum "bw,wm,bqm->bq")
    term[b, q]   = out_bound * tanh(raw / out_bound)        (``out_bound = inf``: term = raw)
    term[b, :]   = 0 exactly for a row without any observed bar

``psi`` = ``fourier.termstruct_basis`` (the horizon profile of every explicit scale term), ``scale_w`` zero-initialised, so
the term is EXACTLY 0 at the start for every kind and size: a model with the encoder starts bit-equal to the model without
it.  The caller adds the term to ``f_sigma`` BEFORE its clamp (``net.sigma_term_clip``); nothing else of the model is read
or written, and the module holds no reference to any base parameter (train it on a frozen base: :func:`freeze_base`).

Capacity ladder (``kind``, with ``width`` and ``depth`` free positive integers -- no upper limit anywhere in the code):

``"summary"``      per-bar embedding ``SiLU(Linear(F' -> width))``, masked means over the last ``n`` observed bars for every
                   ``n`` in ``pool_scales``, then ``depth`` MLP layers (the first maps ``S*width -> width``, the others are
                   pre-norm residual layers).  The first rung of the ladder (condition 5).
``"tcn"``          ``depth`` residual blocks, each a chain of causal dilated convolutions over ``dilations`` (kernel
                   ``kernel``; ``encoder_tcn.CausalConv``, masked bars zeroed before every filter); the state is read at the
                   LAST position only, so it depends on the last ``receptive_field`` bars of the window and on nothing
                   earlier (``receptive_field = 1 + depth * (kernel - 1) * sum(dilations)``).
``"gru"``          ``depth`` stacked GRU layers (plain-op recurrence; the hidden state is HELD at unobserved bars, layers
                   after the first are residual); the state is the hidden state after the last observed bar.
``"transformer"``  latent-query (Perceiver-type) transformer: ``latents`` learned queries read the bar tokens by masked
                   cross-attention, then self-attention among the latents and a feed-forward layer, ``depth`` times
                   (pre-norm, ``heads`` heads; the hidden size of the feed-forward layer is ``ff_dim``, or
                   ``ff_mult * width`` when ``ff_dim`` is not given); bars carry a parameter-free sinusoidal encoding of
                   their AGE (bars back from the window end).  Attention memory is ``B * heads * latents * L`` -- linear
                   in ``L``.

Common to every kind: per-bar inputs ``F' = F + 2`` with ``augment`` (``|f0|`` and ``max(-f0, 0)`` appended, the transforms
of the explicit skip, ``scale_branch.SKIP_TRANSFORMS``); whatever sits at masked positions never enters; the read-out
``z = Dropout(LayerNorm(SiLU(Linear([feat, tgt_q] -> width))))`` (``tgt_q`` only with ``n_q > 0``).  No parameter is sized by
the window length: any ``L >= 1`` works at call time, and a window extended to the left by unobserved bars gives the same
state (up to float rounding).  Causal by construction: only the given window (which ends at the last visible bar ``k``) is
read.  No python loop over batch rows (the GRU loops over the ``L`` time steps); activations are ``O(B * L * width)``.

Optional second output (default OFF, ``shape_dim = 0``): ``shape[b, :] = shape_bound * tanh(z[b] @ shape_w / shape_bound)``
``[B, shape_dim]``, zero-initialised, meant as an additive term of the pooled head's mixture-SHAPE pre-activations
(``shape_dim = 3 * mixture_k``, added like L32 ``net.shape_state``).  It is a separate projection with its own bound and is
off by default because a high-capacity path into the shape is exactly what memorised; it shares the trunk.

Regularisation hooks: ``dropout`` (inside the trunk and on ``z``), ``drop_path`` (stochastic depth: a whole residual branch
is dropped per row at training time, rate rising linearly with the block index; refused for kinds/depths without a
residual branch), ``out_bound``, and AdamW groups :meth:`ScaleEncoder.decay_params` / :meth:`ScaleEncoder.no_decay_params`
(decay of ``scale_w`` towards 0 is decay towards the frozen base model).

Initialisation / build order: every non-zero parameter is drawn from a generator private to the module
(``torch.Generator().manual_seed(seed)``) and the global CPU generator is restored to the state it had before the
constructor ran.  So (i) the encoder's initial values depend on ``seed`` and the arguments only, (ii) building it draws
nothing from the global stream: every other block of a network starts at the same values with or without the encoder,
wherever in ``Net.__init__`` it is built, and the trainer's later draws are unchanged.  (Parameters are created on the
default device; build on the CPU and move, as ``Net`` does.)

Parameter count without building: :meth:`ScaleEncoder.param_count` (closed form; equality with the built module is tested).
"""
from __future__ import annotations

from collections import OrderedDict
import math
import threading
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .encoder_tcn import CausalConv, TokenLinear, last_n_valid_mean, last_n_valid_means, receptive_field  # noqa: F401
from .fourier import (TERMSTRUCT_DIM, TERMSTRUCT_HALFLIVES, check_halflives, termstruct_basis,  # noqa: F401
                      termstruct_dim)
from .latent_set import _masked_probabilities
from .scale_branch import RET_COL, SKIP_TRANSFORMS

KINDS = ("summary", "tcn", "gru", "transformer", "moderntcn")
SCALE_ENCODERS = ("none",) + KINDS            # proposed values of ``net.scale_encoder`` ("none" = not built)
N_AUGMENT = len(SKIP_TRANSFORMS)              # |f0|, max(-f0, 0)
N_DIR_BAR_AUGMENT = 5                         # signed bar transforms: body_dom, vol_ret, vol_body, shock_imb, rev_gap
DIR_FEAT_DIM = 35                             # causal_dir_features output dimension
N_ROUGH_BAR_AUGMENT = 4                       # per-bar rough volatility & VoV transforms: lv, dlv, down_lv, jump_lv
ROUGH_FEAT_DIM = 16                           # causal_rough_vol_features multi-scale Markovian output dimension
POOL_SCALES = (1, 4, 16, 64, 256)             # "summary": means over the last n observed bars
DILATIONS = (1, 2, 4, 8, 16, 32)              # "tcn": one causal conv per entry in every block (= NetConfig.tcn_dilations)
AGE_BASE = 10000.0                            # "transformer": base of the sinusoidal age encoding (parameter-free)
_CACHE_MAX = 64
_CACHE_LOCK = threading.RLock()


def _is_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    return bool(compiler is not None and compiler.is_compiling())


def _lru_get(cache: OrderedDict, key: Any) -> Any:
    if _is_compiling():
        return None
    with _CACHE_LOCK:
        val = cache.get(key)
        if val is not None:
            cache.move_to_end(key)
        return val


def _lru_put(cache: OrderedDict, key: Any, val: Any) -> None:
    if _is_compiling():
        return
    with _CACHE_LOCK:
        cache[key] = val
        cache.move_to_end(key)
        if len(cache) > _CACHE_MAX:
            cache.popitem(last=False)


def _acc_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


def return_patches(x: torch.Tensor, mask: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-aligned, disjoint return summaries from bars visible at the issue time."""
    if size < 1:
        raise ValueError(f"return_patches: size must be >= 1, got {size}")
    mask_b = mask.bool()
    if x.shape[1] == 0:
        return x.new_zeros((x.shape[0], 0, 4)), mask_b.new_zeros((x.shape[0], 0))
    ret = torch.where(mask_b, x[..., RET_COL], x.new_zeros(())).to(_acc_dtype(x.dtype))
    group = min(size, ret.shape[1])
    pad = (-ret.shape[1]) % group
    ret = F.pad(ret, (pad, 0)).reshape(ret.shape[0], -1, group)
    observed = F.pad(mask_b, (pad, 0)).reshape_as(ret)
    count = observed.sum(dim=-1).to(ret.dtype)
    divisor = count.clamp_min(1.0)
    features = torch.stack((ret.sum(-1) / divisor.sqrt(),
                            (ret.square().sum(-1) / divisor).log1p(),
                            (ret.clamp_max(0.0).square().sum(-1) / divisor).log1p(),
                            count / float(size)), dim=-1)
    return features.to(x.dtype), count > 0


def _col_or_zero(x: torch.Tensor, idx: int) -> torch.Tensor:
    """Return feature column ``idx`` from ``[B, L, F]``, or zeros of shape ``[B, L]`` if absent."""
    return x[..., idx] if x.shape[-1] > idx else torch.zeros_like(x[..., 0])


def _raw_bar_terms(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Shared raw bar quantities and base transforms for directional features."""
    f0 = _col_or_zero(x, RET_COL)
    f1 = _col_or_zero(x, 1)
    f2 = _col_or_zero(x, 2)
    f3 = _col_or_zero(x, 3)
    f4 = torch.tanh(_col_or_zero(x, 4))
    f9 = torch.tanh(_col_or_zero(x, 9))
    body_dom = f2 / (f1.abs() + 0.5)
    vol_ret = f0 * f4
    vol_body = f2 * f4
    return f0, f1, f2, f3, f4, f9, body_dom, vol_ret, vol_body


def dir_bar_features(x: torch.Tensor, _terms: tuple[torch.Tensor, ...] | None = None) -> torch.Tensor:
    """Per-bar signed directional features ``[B, L, 5]`` from raw bar features ``[B, L, F]``."""
    f0, _, f2, f3, _, f9, body_dom, vol_ret, vol_body = _raw_bar_terms(x) if _terms is None else _terms
    shock_imb = f0 * (1.0 + 0.25 * f9)
    rev_gap = f3 - f2
    return torch.stack([body_dom, vol_ret, vol_body, shock_imb, rev_gap], dim=-1)


_CAUSAL_CONSTS: OrderedDict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
_AGE_ENC_CACHE: OrderedDict[tuple[int, int, bool, torch.device, torch.dtype], torch.Tensor] = OrderedDict()
_LOG_AGE_CACHE: OrderedDict[tuple[int, torch.device, torch.dtype], torch.Tensor] = OrderedDict()


def _causal_consts(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, dtype)
    pair = _lru_get(_CAUSAL_CONSTS, key)
    if pair is None:
        with torch.inference_mode(False), torch.no_grad():
            scales_t = torch.tensor([1, 4, 16, 64], device=device, dtype=torch.long).view(1, 4, 1)
            seq_w = torch.tensor([0.5, 1.0, 2.0, 4.0], device=device, dtype=dtype).view(1, 4, 1)
        pair = (scales_t, seq_w)
        _lru_put(_CAUSAL_CONSTS, key, pair)
    return pair


def causal_dir_features(tgt_x: torch.Tensor, tgt_mask: torch.Tensor,
                        _terms: tuple[torch.Tensor, ...] | None = None) -> torch.Tensor:
    """Strictly causal, anti-symmetric/signed window statistics ``[B, 35]`` over ``tgt_x [B, L, F]``.

    Returns exact zero on empty/all-zero inputs and preserves left-padding invariance."""
    m = tgt_mask.bool()
    zero = tgt_x.new_zeros(())
    if _terms is None:
        _terms = _raw_bar_terms(torch.where(m.unsqueeze(-1), tgt_x, zero))
    raw_f0, _, raw_f2, raw_f3, _, raw_f9, raw_body_dom, raw_vol_ret, raw_vol_body = _terms
    base6 = torch.where(
        m.unsqueeze(-1),
        torch.stack([raw_f0, raw_f2, raw_f3, raw_body_dom, raw_vol_ret, raw_vol_body], dim=-1),
        zero,
    )
    f0 = base6[..., 0]
    f9 = torch.where(m, raw_f9, zero)

    tail_pos = (f0 - 1.0).clamp_min(0.0) - (-f0 - 1.0).clamp_min(0.0)
    all_seq = torch.cat([base6, torch.stack([tail_pos, f0 * f9], dim=-1)], dim=-1)
    scales_t, seq_w = _causal_consts(tgt_x.device, tgt_x.dtype)
    pooled = last_n_valid_means(all_seq, m, (1, 4, 16, 64), _scales_t=scales_t)  # [B, 4, 8]
    seq_feats = (pooled[:, :, :6] * seq_w).flatten(1)                # [B, 24]
    m4 = pooled[:, 1, :2] * 2.0
    m16 = pooled[:, 2, :2] * 4.0
    m64 = pooled[:, 3, :2] * 8.0
    extra_feats = (pooled[:, 1:, 6:] * seq_w[:, 1:, :]).flatten(1)   # [B, 6]

    has = m.any(dim=1)
    # Masked returns are already zero. An empty path therefore has zero
    # range and endpoint; include its zeros so both extrema stay finite.
    cs = f0.cumsum(dim=1, dtype=_acc_dtype(f0.dtype))
    missing = ~m & has[:, None]
    cs_hi = cs.masked_fill(missing, -torch.inf).max(dim=1).values
    cs_lo = cs.masked_fill(missing, torch.inf).min(dim=1).values
    pos_mid = (2.0 * (cs[:, -1] - 0.5 * (cs_hi + cs_lo)) / (cs_hi - cs_lo + 1.0)).to(f0.dtype)

    out = torch.tanh(torch.cat([seq_feats, m4 - 0.5 * m16, m16 - 0.5 * m64, extra_feats,
                                pos_mid.unsqueeze(-1)], dim=-1) / 3.0) * 3.0
    return torch.where(has.unsqueeze(-1), out, zero)


def rough_bar_features(x: torch.Tensor, mask: torch.Tensor | None = None,
                       _terms: tuple[torch.Tensor, ...] | None = None) -> torch.Tensor:
    """Per-bar causal log-volatility and change features ``[B, L, 4]`` from ``x [B, L, F]``.

    Preserves exact left-padding invariance when ``mask`` is supplied."""
    mask_b = None if mask is None else mask.bool()
    zero = x.new_zeros(())
    if _terms is None:
        if mask_b is not None:
            x = torch.where(mask_b.unsqueeze(-1), x, zero)
        _terms = _raw_bar_terms(x)
    f0, f1, _, _, _, f9, _, _, _ = _terms
    if mask_b is not None:
        f0 = torch.where(mask_b, f0, zero)
        f1 = torch.where(mask_b, f1, zero)
        f9 = torch.where(mask_b, f9, zero)
    lv = 0.5 * torch.log(f0.square() + 0.5 * f1.square() + 0.04) + 0.25 * f9
    if mask_b is not None:
        lv = torch.where(mask_b, lv, zero)
    if lv.shape[1] > 1:
        diff = (lv[:, 1:] - lv[:, :-1]).abs()
        if mask_b is not None:
            diff = torch.where(mask_b[:, 1:] & mask_b[:, :-1], diff, zero)
        dlv = F.pad(diff, (1, 0))
    else:
        dlv = torch.zeros_like(lv)
    down_lv = (f0 < 0.0).to(x.dtype) * lv
    jump_lv = torch.relu(f0.abs() - f1.abs())
    return torch.stack([lv, dlv, down_lv, jump_lv], dim=-1)


def causal_rough_vol_features(tgt_x: torch.Tensor, tgt_mask: torch.Tensor,
                              _terms: tuple[torch.Tensor, ...] | None = None,
                              _rb: torch.Tensor | None = None) -> torch.Tensor:
    """Causal multi-window log-volatility and volatility-of-volatility statistics ``[B, 16]``.

    All-masked rows are zero. Observed zeros contribute the finite log-volatility floor. Left padding is ignored."""
    m = tgt_mask.bool()
    has = m.any(dim=1)
    rb = rough_bar_features(tgt_x, m, _terms=_terms) if _rb is None else _rb
    scales_t, _ = _causal_consts(tgt_x.device, tgt_x.dtype)
    pooled = last_n_valid_means(rb, m, (1, 4, 16, 64), _scales_t=scales_t)  # [B, 4, 4]
    # 12 multi-scale means for (lv, dlv=VoV, down_lv) across (1, 4, 16, 64) bars
    base12 = pooled[:, :, :3].flatten(1)                                    # [B, 12]
    lv1, lv4, lv16, lv64 = pooled[:, 0, 0], pooled[:, 1, 0], pooled[:, 2, 0], pooled[:, 3, 0]
    # Differences between adjacent windows and a fixed weighted mean of the four log-volatility estimates.
    s14 = (lv1 - lv4).unsqueeze(-1)
    s416 = (lv4 - lv16).unsqueeze(-1)
    s1664 = (lv16 - lv64).unsqueeze(-1)
    weighted_lv = (0.45 * lv1 + 0.28 * lv4 + 0.17 * lv16 + 0.10 * lv64).unsqueeze(-1)
    out = torch.tanh(torch.cat([base12, s14, s416, s1664, weighted_lv], dim=-1) / 3.0) * 3.0
    return torch.where(has.unsqueeze(-1), out, out.new_zeros(()))


def bounded(raw: torch.Tensor, bound: float) -> torch.Tensor:
    """``bound * tanh(raw / bound)`` (|.| < bound, slope 1 at 0, exactly 0 at 0); ``bound = inf``: ``raw`` itself."""
    return raw if math.isinf(bound) else bound * torch.tanh(raw / bound)


def drop_path(x: torch.Tensor, rate: float, training: bool) -> torch.Tensor:
    """Stochastic depth: the whole branch ``x [B, ...]`` is dropped per batch row with probability ``rate`` (training only;
    the kept rows are scaled by ``1 / (1 - rate)``).  Identity when ``rate == 0`` or not training (no random draw)."""
    if rate <= 0.0 or not training:
        return x
    keep = 1.0 - rate
    alive = torch.rand((x.shape[0],) + (1,) * (x.dim() - 1), device=x.device) < keep
    return x * (alive.to(x.dtype) / keep)


def age_encoding(length: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """``[L, width]`` sinusoidal encoding of the age ``L - 1 - t`` of position ``t`` (0 for the window's last bar), so a
    bar's code does not depend on how long the window is.  No parameters."""
    work_dtype = _acc_dtype(dtype)
    half = max(width // 2, 1)
    age = torch.arange(length - 1, -1, -1, device=device, dtype=work_dtype)
    freq = torch.exp(-math.log(AGE_BASE) * torch.arange(half, device=device, dtype=work_dtype) / half)
    a = age.unsqueeze(-1) * freq
    enc = torch.cat([torch.sin(a), torch.cos(a)], dim=-1)[:, :width]
    if enc.shape[1] < width:
        enc = F.pad(enc, (0, width - enc.shape[1]))
    return enc.to(dtype)


def log_age_encoding(length: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """``[L, width]`` multi-scale log-age and power-law encoding of ``age = L - 1 - t``.

    Every column depends on ``age`` alone (left-padding invariant) and avoids the dead high-period dimensions of
    ``AGE_BASE = 10000`` on short windows (``L = 64``)."""
    work_dtype = _acc_dtype(dtype)
    age = torch.arange(length - 1, -1, -1, device=device, dtype=work_dtype)
    log_a = torch.log1p(age)
    u = log_a / math.log(65.0)
    one_plus = 1.0 + age
    p1 = one_plus.pow(-0.25)
    p2 = one_plus.pow(-0.50)
    p3 = one_plus.pow(-1.00)
    base = torch.stack([u, p1, p2, p3], dim=-1)
    if width <= 4:
        return base[:, :width].to(dtype)
    rem = width - 4
    half = max((rem + 1) // 2, 1)
    freq = torch.exp(torch.linspace(math.log(0.25), math.log(4.0), half, device=device, dtype=work_dtype))
    ang = log_a.unsqueeze(-1) * freq
    harm = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)[:, :rem]
    return torch.cat([base, harm], dim=-1).to(dtype)


def freeze_base(model: nn.Module, encoder: nn.Module) -> list[nn.Parameter]:
    """Design 2.1 condition 2: ``requires_grad = False`` for every parameter of ``model`` that is not a parameter of
    ``encoder``; returns the encoder's (trainable) parameters.  The encoder itself never reads a base parameter."""
    own = {id(p) for p in encoder.parameters()}
    for p in model.parameters():
        p.requires_grad_(id(p) in own)
    return list(encoder.parameters())


# ------------------------------------------------------------------------------------------------------------------ trunks
class _SummaryTrunk(nn.Module):
    def __init__(self, n_in: int, width: int, depth: int, scales: Sequence[int], dropout: float, dp_rates: Sequence[float]):
        super().__init__()
        self.scales = tuple(int(s) for s in scales)
        self.register_buffer("_scales_t", torch.tensor(self.scales, dtype=torch.long).view(1, -1, 1), persistent=False)
        self.embed = TokenLinear(n_in, width)
        self.first = nn.Linear(len(self.scales) * width, width)
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(depth - 1)])
        self.layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        self.drop = nn.Dropout(dropout)
        self.dp_rates = tuple(dp_rates)                                   # one per residual layer (depth - 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        e = F.silu(self.embed(x))                                         # [B, L, W]; masked rows are excluded by the means
        pooled = last_n_valid_means(e, mask, self.scales, _scales_t=self._scales_t).flatten(1)
        h = F.silu(self.first(pooled))
        for norm, lin, rate in zip(self.norms, self.layers, self.dp_rates):
            h = h + drop_path(self.drop(F.silu(lin(norm(h)))), rate, self.training)
        return h


class _TCNTrunk(nn.Module):
    def __init__(self, n_in: int, width: int, depth: int, kernel: int, dilations: Sequence[int], dropout: float,
                 dp_rates: Sequence[float], *, legacy_cpu: bool):
        super().__init__()
        self.embed = TokenLinear(n_in, width, legacy_cpu)
        # Historical pooled artifacts need the CPU reduction order. Their
        # GPU convolution still uses the optimized scale encoder path.
        self.convs = nn.ModuleList(
            nn.ModuleList(CausalConv(width, kernel, int(d), legacy_cpu, legacy_rocm=False) for d in dilations)
            for _ in range(depth))
        self.norms = nn.ModuleList([nn.ModuleList([nn.LayerNorm(width) for _ in dilations]) for _ in range(depth)])
        self.drop = nn.Dropout(dropout)
        self.dp_rates = tuple(dp_rates)                                   # one per block (depth)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.to(x.dtype).unsqueeze(-1)
        h = self.embed(x) * mask_f
        for convs, norms, rate in zip(self.convs, self.norms, self.dp_rates):
            u = h
            for conv, norm in zip(convs, norms):
                u = u + self.drop(F.silu(norm(conv(u * mask_f))))        # masked bars never feed a filter
            # h + (u - h), not u: the trained artifacts' outputs (bit-identity goldens) carry this rounding.
            h = h + drop_path(u - h, rate, self.training)
        return h[:, -1]                                                   # the last POSITION: receptive-field bounded


class _ModernTCNTrunk(nn.Module):
    """ModernTCN-style trunk (Luo & Wang, ICLR 2024): per block, a residual CHAIN of causal DEPTHWISE dilated
    convolutions (one filter per channel; u <- (u + conv_d(u)) * mask for d in dilations, so the receptive field is
    ``1 + depth * (kernel - 1) * sum(dilations)`` like the tcn trunk) for the temporal mix, LayerNorm, then a 1x1
    inverted-bottleneck ConvFFN (width -> 2 width -> width, GELU) for the channel mix; residual with DropPath, masked
    bars held at 0 (nothing leaks from a masked last bar). Fully vectorised (no time loop). Opt-in:
    net.scale_encoder = "moderntcn". The chain replaced a parallel sum whose receptive field was only
    ``1 + depth * (kernel - 1) * max(dilations)`` (the documented field was never read)."""

    def __init__(self, n_in: int, width: int, depth: int, kernel: int, dilations: Sequence[int], dropout: float,
                 dp_rates: Sequence[float]):
        super().__init__()
        self.embed = nn.Linear(n_in, width)
        self.kernel, self.dilations = int(kernel), tuple(int(d) for d in dilations)
        self.dw = nn.ModuleList(nn.ModuleList(nn.Conv1d(width, width, self.kernel, dilation=d, groups=width)
                                              for d in self.dilations) for _ in range(depth))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(depth))
        self.ff1 = nn.ModuleList(nn.Linear(width, 2 * width) for _ in range(depth))
        self.ff2 = nn.ModuleList(nn.Linear(2 * width, width) for _ in range(depth))
        self.drop = nn.Dropout(dropout)
        self.dp_rates = tuple(dp_rates)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.to(x.dtype).unsqueeze(-1)
        h = self.embed(x) * mask_f
        mask_t = mask_f.transpose(1, 2)                                    # [B, 1, L]
        for dws, norm, f1, f2, rate in zip(self.dw, self.norms, self.ff1, self.ff2, self.dp_rates):
            u = (h * mask_f).transpose(1, 2)                               # [B, W, L]
            for conv, d in zip(dws, self.dilations):                       # serial: the dilations compound
                u = (u + conv(F.pad(u * mask_t, ((self.kernel - 1) * d, 0)))) * mask_t   # causal left pad
            t = norm(u.transpose(1, 2))
            t = f2(self.drop(F.gelu(f1(t))))
            h = (h + drop_path(t, rate, self.training)) * mask_f
        return h[:, -1]


class _GRULayer(nn.Module):
    """One GRU layer as plain ops (``nn.GRU`` gate order r, z, n); the state is held where ``mask`` is False."""

    def __init__(self, width: int):
        super().__init__()
        self.width = width
        self.wi = nn.Linear(width, 3 * width)
        self.wh = nn.Linear(width, 3 * width)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, need_seq: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        gi = self.wi(x)                                                   # every time step in one product
        h = gi.new_zeros(x.shape[0], self.width)
        gi_steps = gi.unbind(dim=1)
        mask_steps = mask.unsqueeze(-1).unbind(dim=1)
        outs: list[torch.Tensor] | None = [] if need_seq else None
        w2 = 2 * self.width
        for gi_t, m_t in zip(gi_steps, mask_steps):                       # time steps (never batch rows)
            gh_t = self.wh(h)
            rz = torch.sigmoid(gi_t[:, :w2] + gh_t[:, :w2])
            r, z = rz.chunk(2, dim=-1)
            n = torch.tanh(gi_t[:, w2:] + r * gh_t[:, w2:])
            h = torch.where(m_t, (1.0 - z) * n + z * h, h)
            if outs is not None:
                outs.append(h)
        return h, (torch.stack(outs, dim=1) if outs is not None else None)


class _GRUTrunk(nn.Module):
    def __init__(self, n_in: int, width: int, depth: int, dropout: float, dp_rates: Sequence[float]):
        super().__init__()
        self.embed = TokenLinear(n_in, width)
        self.layers = nn.ModuleList([_GRULayer(width) for _ in range(depth)])
        self.drop = nn.Dropout(dropout)
        self.dp_rates = tuple(dp_rates)                                   # one per residual layer (depth - 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        seq = self.embed(x)
        last: torch.Tensor | None = None
        n = len(self.layers)
        for i, layer in enumerate(self.layers):
            h, out = layer(seq, mask, need_seq=i < n - 1)
            if i == 0:
                last, seq = h, out
            elif out is not None:                                         # residual on the layer below (held states add up)
                seq = seq + drop_path(self.drop(out), self.dp_rates[i - 1], self.training)
                last = seq[:, -1]
            else:                                                         # top layer: only its final state is needed
                last = last + drop_path(self.drop(h), self.dp_rates[i - 1], self.training)
        return last


class _Attention(nn.Module):
    """Multi-head attention as plain ops; ``key_ok [B, Nk]`` False = the key is never read.  The key projection has no
    bias (a bias adds the same score to every key, which the softmax removes: it would be a dead parameter)."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width)
        self.o = nn.Linear(width, width)

    def forward(self, xq: torch.Tensor, xkv: torch.Tensor, key_ok: torch.Tensor | None = None,
                attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        b, nq, w = xq.shape
        nk, hd, d = xkv.shape[1], self.heads, self.head_dim
        if nk == 0:
            return xq.new_zeros(b, nq, w)
        any_key: torch.Tensor | None = None
        zero = xq.new_zeros(())
        if key_ok is not None:
            any_key = key_ok.any(dim=1)[:, None, None]
            xq = torch.where(any_key, xq, zero)
            xkv = torch.where(key_ok.unsqueeze(-1), xkv, zero)
        q = self.q(xq).view(b, nq, hd, d).transpose(1, 2)                 # [B, H, Nq, w/H]
        k = self.k(xkv).view(b, nk, hd, d).transpose(1, 2)
        v = self.v(xkv).view(b, nk, hd, d).transpose(1, 2)
        use_sdpa = (
            xq.device.type == "cuda"
            and q.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and (attn_bias is None or not attn_bias.requires_grad)
        )
        if use_sdpa:
            if attn_bias is None:
                mask = None if key_ok is None else key_ok[:, None, None, :]
            else:
                mask = attn_bias.to(q.dtype)
                if key_ok is not None:
                    mask = mask.masked_fill(~key_ok[:, None, None, :], float("-inf"))
                live = ~torch.isneginf(mask).all(dim=-1, keepdim=True)
                mask = torch.where(live, mask, 0.)
                # Bias may broadcast across batches, heads or queries.
                any_key = live.expand(b, hd, nq, 1).any(dim=1)
            if attn_bias is None and any_key is not None:
                mask = mask | ~any_key.unsqueeze(1)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            if attn_bias is not None:
                y = torch.where(live, y, 0.)
            out = self.o(y.transpose(1, 2).reshape(b, nq, w))
            return out if any_key is None else torch.where(any_key, out, zero)
        scores = (q @ k.transpose(-1, -2)) * self.scale                   # [B, H, Nq, Nk]
        if attn_bias is not None:
            scores = scores + attn_bias.to(scores.dtype)
        if key_ok is None and attn_bias is None:
            attn = torch.softmax(scores, dim=-1)
        else:
            valid = scores.new_ones((), dtype=torch.bool) if key_ok is None else key_ok[:, None, None, :]
            attn, live = _masked_probabilities(scores, valid)
            if attn_bias is not None:
                any_key = live.any(dim=1)
        y = attn @ v
        out = self.o(y.transpose(1, 2).reshape(b, nq, w))
        return out if any_key is None else torch.where(any_key, out, zero)


class _LatentBlock(nn.Module):
    def __init__(self, width: int, heads: int, ff_dim: int, *, alibi: bool = False):
        """``ff_dim``: the hidden size of the feed-forward layer (``ff_mult * width`` unless the caller gave a size)."""
        super().__init__()
        self.norm_c, self.norm_s, self.norm_f = nn.LayerNorm(width), nn.LayerNorm(width), nn.LayerNorm(width)
        self.cross = _Attention(width, heads)
        self.self_attn = _Attention(width, heads)
        self.ff1 = nn.Linear(width, ff_dim)
        self.ff2 = nn.Linear(ff_dim, width)
        self.alibi_log_slope = nn.Parameter(torch.zeros(heads)) if alibi else None


class _TransformerTrunk(nn.Module):
    def __init__(self, n_in: int, width: int, depth: int, heads: int, ff_dim: int, latents: int, dropout: float,
                 dp_rates: Sequence[float], *, alibi: bool = False):
        super().__init__()
        self.width = width
        self.alibi = bool(alibi)
        self.embed = TokenLinear(n_in, width)
        self.tok_norm = nn.LayerNorm(width)
        self.latents = nn.Parameter(torch.zeros(latents, width))          # drawn in ScaleEncoder._init_parameters
        self.blocks = nn.ModuleList([_LatentBlock(width, heads, ff_dim, alibi=self.alibi) for _ in range(depth)])
        self.drop = nn.Dropout(dropout)
        self.dp_rates = tuple(dp_rates)                                   # one per block (depth)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, length, _ = x.shape
        pos_key = (length, self.width, self.alibi, x.device, x.dtype)
        pos = _lru_get(_AGE_ENC_CACHE, pos_key)
        if pos is None:
            with torch.inference_mode(False), torch.no_grad():
                pos = (log_age_encoding(length, self.width, x.device, x.dtype) if self.alibi
                       else age_encoding(length, self.width, x.device, x.dtype))
            _lru_put(_AGE_ENC_CACHE, pos_key, pos)
        tok = self.tok_norm(self.embed(x) + pos)
        # a row without any observed bar reads its (zero-input) tokens so that the softmax is defined; its output is
        # replaced by exactly 0 in ScaleEncoder.forward
        key_ok = mask | ~mask.any(dim=1, keepdim=True)
        lat = self.latents.unsqueeze(0).expand(b, -1, -1)
        log_age: torch.Tensor | None = None
        if self.alibi:
            la_key = (length, x.device, x.dtype)
            log_age = _lru_get(_LOG_AGE_CACHE, la_key)
            if log_age is None:
                with torch.inference_mode(False), torch.no_grad():
                    work_dtype = _acc_dtype(x.dtype)
                    log_age = torch.log1p(
                        torch.arange(length - 1, -1, -1, device=x.device, dtype=work_dtype)
                    ).to(x.dtype).view(1, 1, 1, length)
                _lru_put(_LOG_AGE_CACHE, la_key, log_age)
        tr = self.training
        for blk, rate in zip(self.blocks, self.dp_rates):
            bias = (-F.softplus(blk.alibi_log_slope).view(1, -1, 1, 1) * log_age
                    if blk.alibi_log_slope is not None else None)
            lat = lat + drop_path(self.drop(blk.cross(blk.norm_c(lat), tok, key_ok, attn_bias=bias)), rate, tr)
            s = blk.norm_s(lat)
            lat = lat + drop_path(self.drop(blk.self_attn(s, s)), rate, tr)
            lat = lat + drop_path(self.drop(blk.ff2(self.drop(F.silu(blk.ff1(blk.norm_f(lat)))))), rate, tr)
        return lat.mean(dim=1)


# ----------------------------------------------------------------------------------------------------------------- encoder
class ScaleEncoder(nn.Module):
    """See the module docstring.  ``forward(tgt_x, tgt_mask, queries, tgt_q=None, psi=None) -> (term [B,Q], shape)`` with
    ``shape = None`` unless ``shape_dim > 0`` (then ``[B, shape_dim]``)."""

    # location input of loc_term (net.scale_encoder_loc_scale / net.scale_encoder_loc_gate, set by Net; release values)
    loc_z_scale: float = 0.25
    loc_gate: str = "mult"

    def __init__(self, n_features: int, n_q: int = 0, *, kind: str = "summary", width: int = 32, depth: int = 1,
                 kernel: int = 3, dilations: Sequence[int] = DILATIONS, heads: int = 4, ff_mult: int = 2, latents: int = 8,
                 pool_scales: Sequence[int] = POOL_SCALES, out_bound: float = 0.5, dropout: float = 0.0,
                 drop_path: float = 0.0, augment: bool = True, shape_dim: int = 0, shape_bound: float = 1.0,
                 seed: int = 0, halflives: Sequence[float] = TERMSTRUCT_HALFLIVES, ff_dim: int | None = None,
                 loc: bool = False, loc_bound: float = 0.4, dir_feats: bool = False,
                 alibi: bool = False, rough_vol: bool = False, norm_readout: bool = False,
                 legacy_cpu: bool = False):
        super().__init__()
        # ``halflives`` = net.termstruct_halflives: the horizon profile of the scale term (``scale_w [W, M]``); the default
        # is the pilot basis (M = 5).  It sizes no trunk parameter and no random draw depends on it.
        # ``ff_dim`` (transformer; ``None`` / 0 = ``ff_mult * width``, the earlier network exactly): the hidden size of
        # the feed-forward layers as a size of its own -- a dial of the parameter count finer than the width.
        self.halflives = check_halflives(halflives)
        spec = self._validated(n_features, n_q, kind=kind, width=width, depth=depth, kernel=kernel, dilations=dilations,
                               heads=heads, ff_mult=ff_mult, latents=latents, pool_scales=pool_scales, out_bound=out_bound,
                               dropout=dropout, drop_path=drop_path, augment=augment, shape_dim=shape_dim,
                               shape_bound=shape_bound, seed=seed, ff_dim=ff_dim, loc=loc, loc_bound=loc_bound,
                               dir_feats=dir_feats, alibi=alibi, rough_vol=rough_vol)
        self.spec = spec                                                  # the validated arguments (JSON-able)
        self.kind, self.width, self.depth = spec["kind"], spec["width"], spec["depth"]
        self.n_features, self.n_q = spec["n_features"], spec["n_q"]
        self.augment, self.dir_feats = spec["augment"], spec["dir_feats"]
        self.alibi, self.rough_vol = spec["alibi"], spec["rough_vol"]
        self.norm_readout = bool(norm_readout)
        self._readout_scale = (1.0 / math.sqrt(self.width)) if self.norm_readout else 1.0
        self.out_bound, self.shape_bound, self.shape_dim = spec["out_bound"], spec["shape_bound"], spec["shape_dim"]
        self.loc, self.loc_bound = spec["loc"], spec["loc_bound"]
        n_in = (self.n_features + (N_AUGMENT if self.augment else 0)
                + (N_DIR_BAR_AUGMENT if self.dir_feats else 0)
                + (N_ROUGH_BAR_AUGMENT if self.rough_vol else 0))
        w, d, p = self.width, self.depth, spec["dropout"]
        n_res = self._n_residual(self.kind, d)
        rates = [spec["drop_path"] * (i + 1) / n_res for i in range(n_res)]   # linear in the block index, last = drop_path
        # receptive field in bars of the window end: the bars that can reach the state (None = the whole window)
        self.receptive_field: int | None = None
        cpu_state = torch.get_rng_state()             # the torch layer constructors draw; the global stream is restored
        try:
            if self.kind == "summary":
                self.trunk = _SummaryTrunk(n_in, w, d, spec["pool_scales"], p, rates)
            elif self.kind == "tcn":
                self.trunk = _TCNTrunk(n_in, w, d, spec["kernel"], spec["dilations"], p, rates,
                                       legacy_cpu=legacy_cpu)
                self.receptive_field = receptive_field(spec["kernel"], spec["dilations"], d)
            elif self.kind == "moderntcn":
                self.trunk = _ModernTCNTrunk(n_in, w, d, spec["kernel"], spec["dilations"], p, rates)
                self.receptive_field = receptive_field(spec["kernel"], spec["dilations"], d)
            elif self.kind == "gru":
                self.trunk = _GRUTrunk(n_in, w, d, p, rates)
            else:
                self.trunk = _TransformerTrunk(n_in, w, d, spec["heads"], spec["ff_dim"], spec["latents"], p, rates,
                                               alibi=self.alibi)
            self.state_lin = nn.Linear(w + self.n_q, w)
            self.state_norm = nn.LayerNorm(w)
            self.state_drop = nn.Dropout(p)
            # the ONLY outputs: zero => the term (and shape / loc terms) is exactly 0, the model is the base model
            m_ts = termstruct_dim(self.halflives)
            self.scale_w = nn.Parameter(torch.zeros(w, m_ts))
            self.scale_rough_w = nn.Parameter(torch.zeros(ROUGH_FEAT_DIM, m_ts)) if self.rough_vol else None
            self.shape_w = nn.Parameter(torch.zeros(w, self.shape_dim)) if self.shape_dim > 0 else None
            if self.loc:
                d_dir = DIR_FEAT_DIM if self.dir_feats else 0
                self.loc_fc1 = nn.Linear(w + d_dir, w, bias=False)
                self.loc_drop = nn.Dropout(p)
                self.loc_dir_w = nn.Parameter(torch.zeros(d_dir, m_ts)) if d_dir > 0 else None
                self.loc_w = nn.Parameter(torch.zeros(w, m_ts))
            else:
                self.loc_fc1 = self.loc_drop = self.loc_dir_w = self.loc_w = None
            self._init_parameters(spec["seed"])
        finally:
            torch.set_rng_state(cpu_state)

    # -- arguments -------------------------------------------------------------------------------------------------
    @staticmethod
    def _n_residual(kind: str, depth: int) -> int:
        """Number of residual branches stochastic depth can drop: blocks for tcn / transformer, layers after the first for
        summary / gru."""
        return depth if kind in ("tcn", "transformer", "moderntcn") else depth - 1

    @classmethod
    def _validated(cls, n_features, n_q, *, kind, width, depth, kernel, dilations, heads, ff_mult, latents, pool_scales,
                   out_bound, dropout, drop_path, augment, shape_dim, shape_bound, seed, ff_dim=None,
                   loc: bool = False, loc_bound: float = 0.4, dir_feats: bool = False,
                   alibi: bool = False, rough_vol: bool = False) -> dict[str, Any]:
        def need(cond: bool, msg: str) -> None:
            if not cond:
                raise ValueError(f"ScaleEncoder: {msg}")
        need(kind in KINDS, f"kind must be one of {KINDS}, got {kind!r}")
        n_features, n_q, width, depth = int(n_features), int(n_q), int(width), int(depth)
        need(n_features >= 1 and n_q >= 0, "n_features >= 1 and n_q >= 0")
        need(width >= 2, "width >= 2 (the state is layer-normalised)")
        need(depth >= 1, "depth >= 1")
        dilations = tuple(int(x) for x in dilations)
        pool_scales = tuple(int(x) for x in pool_scales)
        need(int(kernel) >= 2, "kernel >= 2")
        need(len(dilations) >= 1 and all(x >= 1 for x in dilations), "dilations: positive ints")
        need(len(pool_scales) >= 1 and all(x >= 1 for x in pool_scales) and len(set(pool_scales)) == len(pool_scales),
             "pool_scales: distinct positive ints")
        need(int(heads) >= 1 and int(ff_mult) >= 1 and int(latents) >= 1, "heads / ff_mult / latents >= 1")
        need(kind != "transformer" or width % int(heads) == 0, "transformer: width % heads == 0")
        need(not alibi or kind == "transformer", "alibi=true requires kind='transformer'")
        out_bound, shape_bound, loc_bound = float(out_bound), float(shape_bound), float(loc_bound)
        need(out_bound > 0.0 and shape_bound > 0.0 and loc_bound > 0.0,
             "out_bound > 0, shape_bound > 0 and loc_bound > 0 (inf = unbounded)")
        dropout, drop_path = float(dropout), float(drop_path)
        need(0.0 <= dropout < 1.0 and 0.0 <= drop_path < 1.0, "dropout and drop_path in [0, 1)")
        need(drop_path == 0.0 or cls._n_residual(kind, depth) >= 1,
             f"drop_path > 0 is refused for kind={kind!r} with depth={depth}: there is no residual branch to drop")
        need(int(shape_dim) >= 0, "shape_dim >= 0")
        need(ff_dim is None or (not isinstance(ff_dim, bool) and int(ff_dim) == ff_dim and int(ff_dim) >= 0),
             "ff_dim must be an integer >= 0 (0 / None = ff_mult * width)")
        ff_dim = int(ff_dim) if ff_dim else int(ff_mult) * width          # the resolved feed-forward hidden size
        return {"n_features": n_features, "n_q": n_q, "kind": kind, "width": width, "depth": depth, "kernel": int(kernel),
                "dilations": dilations, "heads": int(heads), "ff_mult": int(ff_mult), "ff_dim": ff_dim,
                "latents": int(latents),
                "pool_scales": pool_scales, "out_bound": out_bound, "dropout": dropout, "drop_path": drop_path,
                "augment": bool(augment), "dir_feats": bool(dir_feats), "alibi": bool(alibi), "rough_vol": bool(rough_vol),
                "loc": bool(loc), "loc_bound": loc_bound,
                "shape_dim": int(shape_dim), "shape_bound": shape_bound, "seed": int(seed)}

    @classmethod
    def param_count(cls, n_features: int, n_q: int = 0, *, kind: str = "summary", width: int = 32, depth: int = 1,
                    kernel: int = 3, dilations: Sequence[int] = DILATIONS, heads: int = 4, ff_mult: int = 2,
                    latents: int = 8, pool_scales: Sequence[int] = POOL_SCALES, augment: bool = True, shape_dim: int = 0,
                    halflives: Sequence[float] = TERMSTRUCT_HALFLIVES, ff_dim: int | None = None,
                    loc: bool = False, dir_feats: bool = False, alibi: bool = False, rough_vol: bool = False,
                    **_ignored) -> int:
        """Number of parameters of ``ScaleEncoder(...)`` with these arguments, without building it."""
        s = cls._validated(n_features, n_q, kind=kind, width=width, depth=depth, kernel=kernel, dilations=dilations,
                           heads=heads, ff_mult=ff_mult, latents=latents, pool_scales=pool_scales, out_bound=1.0,
                           dropout=0.0, drop_path=0.0, augment=augment, shape_dim=shape_dim, shape_bound=1.0, seed=0,
                           ff_dim=ff_dim, loc=loc, loc_bound=0.4, dir_feats=dir_feats, alibi=alibi, rough_vol=rough_vol)
        w, d = s["width"], s["depth"]
        fi = (s["n_features"] + (N_AUGMENT if s["augment"] else 0)
              + (N_DIR_BAR_AUGMENT if s["dir_feats"] else 0)
              + (N_ROUGH_BAR_AUGMENT if s["rough_vol"] else 0))
        m_ts = termstruct_dim(check_halflives(halflives))
        n = (fi + 1) * w + (w + s["n_q"] + 1) * w + 2 * w + w * (m_ts + s["shape_dim"])
        if s["rough_vol"]:
            n += ROUGH_FEAT_DIM * m_ts
        if s["loc"]:
            d_dir = DIR_FEAT_DIM if s["dir_feats"] else 0
            n += (w + d_dir) * w + (d_dir + w) * m_ts
        if kind == "summary":
            n += (len(s["pool_scales"]) * w + 1) * w + (d - 1) * (w * w + 3 * w)
        elif kind == "tcn":
            n += d * len(s["dilations"]) * (s["kernel"] * w * w + 3 * w)
        elif kind == "moderntcn":
            n += d * (len(s["dilations"]) * (s["kernel"] * w + w) + 4 * w * w + 5 * w)
        elif kind == "gru":
            n += d * (6 * w * w + 6 * w)
        else:
            ff = s["ff_dim"]
            n += 2 * w + s["latents"] * w + d * (8 * w * w + 13 * w + (2 * w + 1) * ff)
            if s["alibi"]:
                n += d * s["heads"]
        return int(n)

    # -- initialisation --------------------------------------------------------------------------------------------
    def _init_parameters(self, seed: int) -> None:
        """Every parameter from a private generator: weights ``U(+-1 / sqrt(fan_in))``, biases 0, LayerNorm (1, 0), the
        latent queries ``N(0, 1 / width)``, the output projections 0 (no draw)."""
        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed))

        def uniform(t: torch.Tensor, fan_in: int) -> None:
            bound = 1.0 / math.sqrt(fan_in)
            t.copy_(torch.empty(t.shape, dtype=torch.float32).uniform_(-bound, bound, generator=g).to(t))

        with torch.no_grad():
            for m in self.modules():                                      # registration order: deterministic
                if isinstance(m, nn.LayerNorm):
                    m.weight.fill_(1.0)
                    m.bias.zero_()
                elif isinstance(m, nn.Linear):
                    uniform(m.weight, m.in_features)
                    if m.bias is not None:
                        m.bias.zero_()
                elif isinstance(m, nn.Conv1d):                            # moderntcn depthwise filters
                    uniform(m.weight, m.weight.shape[1] * m.weight.shape[2])
                    if m.bias is not None:
                        m.bias.zero_()
                elif isinstance(m, (TokenLinear, CausalConv)):            # weight layout [fan_in, out]
                    uniform(m.weight, m.weight.shape[0])
                    m.bias.zero_()
                elif isinstance(m, _TransformerTrunk):
                    lat = torch.empty(m.latents.shape, dtype=torch.float32).normal_(0.0, 1.0, generator=g)
                    m.latents.copy_((lat * self.width ** -0.5).to(m.latents))
                elif isinstance(m, _LatentBlock) and m.alibi_log_slope is not None:
                    h = m.alibi_log_slope.shape[0]
                    slopes = torch.linspace(-2.0, 0.0, h, dtype=m.alibi_log_slope.dtype, device=m.alibi_log_slope.device)
                    m.alibi_log_slope.copy_(slopes)
            self.scale_w.zero_()
            if self.scale_rough_w is not None:
                self.scale_rough_w.zero_()
            if self.shape_w is not None:
                self.shape_w.zero_()
            if self.loc_w is not None:
                self.loc_w.zero_()
            if self.loc_dir_w is not None:
                self.loc_dir_w.zero_()

    # -- parameter groups ------------------------------------------------------------------------------------------
    def zero_init_params(self) -> list[nn.Parameter]:
        """The zero-initialised output projections (``scale_w``, ``scale_rough_w``, ``shape_w``, ``loc_w``, ``loc_dir_w``):
        their terms are exact 0 while they are 0; tests perturb them to make the encoder observable."""
        out = [self.scale_w]
        for p in (self.scale_rough_w, self.shape_w, self.loc_w, self.loc_dir_w):
            if p is not None:
                out.append(p)
        return out

    def decay_params(self) -> list[nn.Parameter]:
        """Weight matrices for standalone AdamW, including the output projections.

        Decay toward zero shrinks the standalone encoder's correction toward the base model. The structured network
        trainer applies its explicit-parameter and anchor policy and keeps ``scale_w`` and ``shape_w`` exempt from decay.
        """
        skip = {id(p) for p in self.no_decay_params()}
        return [p for p in self.parameters() if id(p) not in skip]

    def no_decay_params(self) -> list[nn.Parameter]:
        """Biases, LayerNorm gains / offsets, ALiBi slopes and the latent queries."""
        out = [p for p in self.parameters() if p.dim() < 2]
        if isinstance(self.trunk, _TransformerTrunk):
            out.append(self.trunk.latents)
        return out

    def param_groups(self, weight_decay: float, **extra) -> list[dict[str, Any]]:
        """AdamW parameter groups ``[{decay}, {no decay}]``; ``extra`` (e.g. ``lr=...``) is copied into both."""
        return [{"params": self.decay_params(), "weight_decay": float(weight_decay), **extra},
                {"params": self.no_decay_params(), "weight_decay": 0.0, **extra}]

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def har_init_(self) -> None:
        """HARNet-style deterministic start (arXiv:2205.07719) for a TCN trunk: every causal convolution starts as the
        per-channel mean over its dilated taps, so the stacked dilations read out multi-scale (HAR-like) averages of
        the embedded bars before any training. Opt-in: net.scale_encoder_har_init."""
        if self.kind not in ("tcn", "moderntcn"):
            raise ValueError("har_init needs a tcn or moderntcn scale encoder")
        with torch.no_grad():
            if self.kind == "tcn":
                for convs in self.trunk.convs:
                    for conv in convs:
                        k, dd = conv.kernel, conv.d
                        conv.weight.copy_(torch.eye(dd, dtype=conv.weight.dtype).repeat(k, 1) / k)
            else:
                for dws in self.trunk.dw:                   # chain: each stage adds the mean over its taps
                    for conv in dws:
                        conv.weight.fill_(1.0 / conv.kernel_size[0])
                        conv.bias.zero_()

    @property
    def batch_keys(self) -> tuple[str, ...]:
        """The batch keys :meth:`forward_batch` reads -- target keys only, present in every (reduced or full) batch."""
        return ("tgt_x", "tgt_mask", "queries") + (("tgt_q",) if self.n_q > 0 else ())

    def covers(self, length: int) -> bool:
        """Whether every bar of a window of ``length`` bars can reach the state (always, except a short-field TCN)."""
        return self.receptive_field is None or self.receptive_field >= int(length)

    def extra_repr(self) -> str:
        return (f"kind={self.kind}, width={self.width}, depth={self.depth}, out_bound={self.out_bound}, "
                f"shape_dim={self.shape_dim}, receptive_field={self.receptive_field}, n_params={self.n_params()}")

    # -- forward ---------------------------------------------------------------------------------------------------
    def _validate_inputs(self, tgt_x: torch.Tensor, tgt_mask: torch.Tensor) -> None:
        if tgt_x.dim() != 3 or tgt_x.shape[1] < 1 or tgt_x.shape[2] != self.n_features:
            raise ValueError(f"ScaleEncoder: tgt_x must be [B, L >= 1, {self.n_features}], got {tuple(tgt_x.shape)}")
        if tgt_mask.shape != tgt_x.shape[:2]:
            raise ValueError(
                f"ScaleEncoder: tgt_mask must match tgt_x[:2] {tuple(tgt_x.shape[:2])}, got {tuple(tgt_mask.shape)}"
            )

    def _encode_x(self, x: torch.Tensor, mask: torch.Tensor, tgt_q: torch.Tensor | None = None,
                  _bar_terms: tuple[torch.Tensor, ...] | None = None,
                  _rough_bars: torch.Tensor | None = None) -> torch.Tensor:
        if _bar_terms is None:
            # Sanitize before nonlinear transforms so masked NaNs cannot
            # contaminate input gradients through a zero upstream derivative.
            x = torch.where(mask.unsqueeze(-1), x, x.new_zeros(()))
            if self.dir_feats or self.rough_vol:
                _bar_terms = _raw_bar_terms(x)
        parts = [x]
        if self.augment:
            ret = x[..., RET_COL]
            parts.append(ret.abs().unsqueeze(-1))
            parts.append(torch.relu(-ret).unsqueeze(-1))
        if self.dir_feats:
            parts.append(dir_bar_features(x, _terms=_bar_terms))
        if self.rough_vol:
            rb = rough_bar_features(x, mask, _terms=_bar_terms) if _rough_bars is None else _rough_bars
            parts.append(rb)
        x_cat = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        feat = self.trunk(x_cat, mask)
        if self.n_q > 0:
            if tgt_q is None:
                raise ValueError("ScaleEncoder: built with n_q > 0, the target query scalars tgt_q are required")
            feat = torch.cat([feat, tgt_q.to(feat.dtype)], dim=-1)
        return self.state_drop(self.state_norm(F.silu(self.state_lin(feat))))

    def encode(self, tgt_x: torch.Tensor, tgt_mask: torch.Tensor, tgt_q: torch.Tensor | None = None) -> torch.Tensor:
        """``tgt_x [B,L,F]`` (oldest bar first, the window ends at the last visible bar), ``tgt_mask [B,L] bool``,
        ``tgt_q [B,n_q]`` (read only with ``n_q > 0``) -> state ``z [B, width]``."""
        self._validate_inputs(tgt_x, tgt_mask)
        return self._encode_x(tgt_x.to(self.scale_w.dtype), tgt_mask.bool(), tgt_q)

    def scale_term(self, z: torch.Tensor, queries: torch.Tensor, has: torch.Tensor,
                   psi: torch.Tensor | None = None, *, tgt_x: torch.Tensor | None = None,
                   tgt_mask: torch.Tensor | None = None,
                   _rough_feat: torch.Tensor | None = None) -> torch.Tensor:
        """``[B,Q]`` bounded log-scale term from the state; ``has [B]`` False = exactly 0 for the row."""
        psi = termstruct_basis(queries.to(z.dtype), self.halflives) if psi is None else psi.to(z.dtype)
        coeff = z @ self.scale_w
        if self._readout_scale != 1.0:
            coeff = coeff * self._readout_scale
        if self.scale_rough_w is not None:
            if _rough_feat is None and tgt_x is not None and tgt_mask is not None:
                _rough_feat = causal_rough_vol_features(tgt_x.to(z.dtype), tgt_mask)
            if _rough_feat is not None:
                coeff = coeff + _rough_feat.to(self.scale_rough_w.dtype) @ self.scale_rough_w
        raw = torch.bmm(psi.to(coeff.dtype), coeff.unsqueeze(-1)).squeeze(-1)
        term = bounded(raw, self.out_bound)
        return torch.where(has.unsqueeze(-1), term, term.new_zeros(()))

    def shape_term(self, z: torch.Tensor, has: torch.Tensor) -> torch.Tensor | None:
        """``[B, shape_dim]`` bounded additive term for the head's shape pre-activations (``None`` when disabled)."""
        if self.shape_w is None:
            return None
        raw = z @ self.shape_w
        if self._readout_scale != 1.0:
            raw = raw * self._readout_scale
        term = bounded(raw, self.shape_bound)
        return torch.where(has.unsqueeze(-1), term, term.new_zeros(()))

    def loc_term(self, tgt_x: torch.Tensor, tgt_mask: torch.Tensor, z: torch.Tensor, queries: torch.Tensor,
                 has: torch.Tensor, psi: torch.Tensor | None = None,
                 _bar_terms: tuple[torch.Tensor, ...] | None = None) -> torch.Tensor | None:
        """``[B,Q]`` zero-origin bounded directional location term (``None`` when ``loc=False``)."""
        if not self.loc:
            return None
        psi = termstruct_basis(queries.to(z.dtype), self.halflives) if psi is None else psi.to(z.dtype)
        coeff: torch.Tensor | None
        if self.dir_feats:
            d_feat = causal_dir_features(tgt_x.to(z.dtype), tgt_mask, _terms=_bar_terms)
            dir_act = torch.tanh(d_feat.abs().amax(dim=-1, keepdim=True) * 4.0)
            if self.loc_gate == "residual":      # net.scale_encoder_loc_gate: the state is never fully gated off
                dir_act = 0.25 + 0.75 * dir_act
            loc_in = torch.cat([self.loc_z_scale * z * dir_act, d_feat], dim=-1)
            coeff = d_feat.to(self.loc_dir_w.dtype) @ self.loc_dir_w
        else:
            loc_in = self.loc_z_scale * z
            coeff = None
        h_loc = self.loc_drop(torch.tanh(self.loc_fc1(loc_in)))
        loc_coeff = h_loc @ self.loc_w
        if self._readout_scale != 1.0:
            loc_coeff = loc_coeff * self._readout_scale
        coeff = loc_coeff if coeff is None else coeff + loc_coeff
        raw_loc = torch.bmm(psi.to(coeff.dtype), coeff.unsqueeze(-1)).squeeze(-1)
        term = bounded(raw_loc, self.loc_bound)
        return torch.where(has.unsqueeze(-1), term, term.new_zeros(()))

    def forward_all(self, tgt_x: torch.Tensor, tgt_mask: torch.Tensor, queries: torch.Tensor,
                    tgt_q: torch.Tensor | None = None,
                    psi: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """-> ``(term [B,Q], shape [B, shape_dim] | None, loc [B,Q] | None)`` in one shared pass."""
        self._validate_inputs(tgt_x, tgt_mask)
        dtype = self.scale_w.dtype
        mask = tgt_mask.bool()
        x_in = tgt_x.to(dtype)
        if self.dir_feats or self.rough_vol:
            x_in = torch.where(mask.unsqueeze(-1), x_in, x_in.new_zeros(()))
        terms = _raw_bar_terms(x_in) if (self.dir_feats or self.rough_vol) else None
        rb = rough_bar_features(x_in, mask, _terms=terms) if self.rough_vol else None
        r_feat = causal_rough_vol_features(x_in, mask, _terms=terms, _rb=rb) if self.rough_vol else None
        z = self._encode_x(x_in, mask, tgt_q, _bar_terms=terms, _rough_bars=rb)
        has = mask.any(dim=1)
        psi = termstruct_basis(queries.to(z.dtype), self.halflives) if psi is None else psi.to(z.dtype)
        return (self.scale_term(z, queries, has, psi, _rough_feat=r_feat), self.shape_term(z, has),
                self.loc_term(x_in, mask, z, queries, has, psi, _bar_terms=terms))

    def forward_all_batch(self, batch: Mapping[str, torch.Tensor],
                          psi: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """:meth:`forward_all` on a batch dictionary (reads :attr:`batch_keys` only)."""
        return self.forward_all(batch["tgt_x"], batch["tgt_mask"], batch["queries"],
                                batch["tgt_q"] if self.n_q > 0 else None, psi)

    def forward(self, tgt_x: torch.Tensor, tgt_mask: torch.Tensor, queries: torch.Tensor,
                tgt_q: torch.Tensor | None = None,
                psi: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """-> ``(term [B,Q], shape [B, shape_dim] | None)``.  ``queries [B,Q,2] = (d, h)``; ``psi [B,Q,M]`` may be passed
        when the caller already holds ``termstruct_basis(queries)``."""
        term, shape, _ = self.forward_all(tgt_x, tgt_mask, queries, tgt_q, psi)
        return term, shape

    def forward_batch(self, batch: Mapping[str, torch.Tensor],
                      psi: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """:meth:`forward` on a batch dictionary (reads :attr:`batch_keys` only)."""
        return self.forward(batch["tgt_x"], batch["tgt_mask"], batch["queries"],
                            batch["tgt_q"] if self.n_q > 0 else None, psi)
