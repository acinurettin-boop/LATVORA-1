"""Causal dilated TCN encoder (encoder = "tcn").

``TCNEncoder(cfg)``:  input tokens = Linear(F + cat_dim -> d)([x, sum_f Emb_f(cat_f)]) + Linear(q);
``cfg.layers`` blocks, each block = a chain of dilated causal convolutions (kernel ``tcn_kernel``, left padding only,
one conv per entry of ``tcn_dilations``), every conv step = ``h <- h + Dropout(SiLU(LayerNorm(Conv(h * mask))))``;
masked positions are zeroed before every convolution (padding/missing bars never feed the filters).

Implementation note (measured): ``torch.nn.Conv1d`` (MIOpen) on ROCm/Windows is ~35x slower than the
mathematically identical "stack the K shifted copies and multiply" form, and the weight-gradient GEMM of a plain
``Linear`` over ~10^5 tokens is slow too (tiny output tile, huge reduction).  Both therefore run as a *batched*
matmul over G groups of sequences (``grouped_matmul``: plain ``pad / slice / cat / matmul / expand`` ops, no custom
autograd), which parallelises the weight gradient.  ``CausalConv.conv1d_weight()`` gives the exact ``Conv1d``
weight so equality with ``torch.nn.functional.conv1d`` is tested.
State = Linear([masked attention-pool, last valid position, q]) -> LayerNorm.

``encode(x, mask, q, cat) -> s [B*, d]``  (chunked over B*);
``encode(..., scales=[1, 4, 16]) -> (s, tokens [B*, len(scales), d])`` where token n = mean of the encoder
sequence output over the last n *valid* positions (used by family C).
Nothing in here depends on the batch layout beyond: positions are time ordered (oldest first), ``mask`` marks
real bars.

Only plain ops are used (Linear, Conv1d, LayerNorm, SiLU, softmax, cumsum, gather, dropout).
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence, overload

import torch
import torch.nn.functional as F
from torch import nn

from .latent_set import masked_softmax

if TYPE_CHECKING:  # pragma: no cover
    from .net import NetConfig

MIN_RECEPTIVE_FIELD = 64   # asserted lower bound (receptive field >= lookback; lookback default 64)


def _is_autocast_enabled_for(device_type: str) -> bool:
    return device_type in ("cuda", "cpu") and torch.is_autocast_enabled(device_type)


def _is_narrow_rocm_ln_needed() -> bool:
    try:
        return bool(torch.__version__ < (2, 12))  # PyTorch #200592
    except TypeError:
        parts = str(torch.__version__).split(".", 2)
        return (int(parts[0]), int(parts[1])) < (2, 12)


_NARROW_ROCM_LAYER_NORM = _is_narrow_rocm_ln_needed()


def receptive_field(kernel: int, dilations: Sequence[int], layers: int) -> int:
    """Receptive field (in positions) of ``layers`` blocks, each a chain of causal convs over ``dilations``."""
    k = int(kernel)
    n_layers = int(layers)
    dils = [int(d) for d in dilations]
    if k < 1:
        raise ValueError(f"kernel must be >= 1, got {kernel}")
    if n_layers < 0:
        raise ValueError(f"layers must be >= 0, got {layers}")
    if any(d < 1 for d in dils):
        raise ValueError(f"all dilations must be >= 1, got {list(dilations)}")
    return 1 + n_layers * (k - 1) * sum(dils)


def last_n_valid_mean(seq: torch.Tensor, mask: torch.Tensor, n: int) -> torch.Tensor:
    """Mean of ``seq`` [B, L, d] over the last ``n`` valid positions of each row (0 if none) -> [B, d]."""
    if seq.shape[1] == 0:
        return seq.new_zeros((seq.shape[0], seq.shape[2]))
    valid = mask.bool()
    cs = valid.long().cumsum(1)
    rank_from_end = cs[:, -1:] - cs + 1                      # 1 for the last valid position, 2 for the one before, ...
    sel = (valid & (rank_from_end <= n)).to(seq.dtype)
    cnt = sel.sum(1).clamp_min(1.0)
    clean = torch.where(valid.unsqueeze(-1), seq, torch.zeros_like(seq))
    # Keep this reduction order: trained artifacts and the bit-identity goldens were made with it.
    return (clean * sel.unsqueeze(-1)).sum(1) / cnt.unsqueeze(-1)


def last_n_valid_means(seq: torch.Tensor, mask: torch.Tensor, scales: Sequence[int],
                       _scales_t: torch.Tensor | None = None) -> torch.Tensor:
    """Means of ``seq`` [B, L, d] over the last ``n`` valid positions for each ``n`` in ``scales`` -> [B, S, d]."""
    if not scales:
        return seq.new_empty((seq.shape[0], 0, seq.shape[2]))
    if seq.shape[1] == 0:
        return seq.new_zeros((seq.shape[0], len(scales), seq.shape[2]))
    valid = mask.bool()
    cs = valid.long().cumsum(1)
    rank_from_end = cs[:, -1:] - cs + 1                      # [B, L]
    n_t = (_scales_t if _scales_t is not None
           else torch.tensor(list(scales), device=seq.device, dtype=rank_from_end.dtype).view(1, -1, 1))
    sel = (valid.unsqueeze(1) & (rank_from_end.unsqueeze(1) <= n_t)).to(seq.dtype)
    cnt = sel.sum(2).clamp_min(1.0)
    clean = torch.where(valid.unsqueeze(-1), seq, torch.zeros_like(seq))
    if seq.device.type == "cuda":
        return torch.bmm(sel / cnt.unsqueeze(-1), clean)
    return (clean.unsqueeze(1) * sel.unsqueeze(-1)).sum(2) / cnt.unsqueeze(-1)


# grouped_matmul / _group_count live in rmf.device (hardware-specific GEMM layout); re-exported here unchanged.
from ..device import _group_count, grouped_matmul, vector_scores  # noqa: E402,F401


_POS_CACHE: dict[torch.device, torch.Tensor] = {}


def _pos_arange_1based(length: int, device: torch.device) -> torch.Tensor:
    """Return cached 1-based position indices ``[1, 2, ..., length]`` on ``device``."""
    if torch.compiler.is_compiling() or device.type == "meta":
        return torch.arange(1, length + 1, device=device)
    pos = _POS_CACHE.get(device)
    if pos is None or pos.numel() < length:
        with torch.inference_mode(False), torch.no_grad():
            pos = torch.arange(1, max(length, 256) + 1, device=device)
        if len(_POS_CACHE) < 16 or device in _POS_CACHE:
            _POS_CACHE[device] = pos
    return pos[:length]


class TokenLinear(nn.Module):
    """Linear layer applied token-wise to ``[N, L, in]`` (nn.Linear initialisation, grouped matmul)."""

    def __init__(self, n_in: int, n_out: int, legacy_cpu: bool = False):
        super().__init__()
        self.legacy_cpu = legacy_cpu
        bound = 1.0 / math.sqrt(n_in)
        self.weight = nn.Parameter(torch.empty(n_in, n_out).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n_out).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return grouped_matmul(x, self.weight, self.bias, self.legacy_cpu)


class CausalConv(nn.Module):
    """Dilated causal convolution over [N, L, d] (left padding only): y_t = b + sum_k W_k x_{t - (K-1-k) * dilation}."""

    def __init__(self, d: int, kernel: int, dilation: int, legacy_cpu: bool = False, *,
                 legacy_rocm: bool | None = None):
        super().__init__()
        d_i, k_i, dil_i = int(d), int(kernel), int(dilation)
        if d_i < 1 or k_i < 1 or dil_i < 1:
            raise ValueError(f"d, kernel, dilation must all be >= 1 (got d={d}, kernel={kernel}, dilation={dilation})")
        self.legacy_cpu = legacy_cpu
        self.legacy_rocm = legacy_cpu if legacy_rocm is None else legacy_rocm
        self.d, self.kernel, self.dilation = d_i, k_i, dil_i
        self.pad = (self.kernel - 1) * self.dilation
        bound = 1.0 / math.sqrt(self.d * self.kernel)                # nn.Conv1d default fan-in bound
        self.weight = nn.Parameter(torch.empty(self.kernel * self.d, self.d).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(self.d).uniform_(-bound, bound))

    def _live_tap_start(self, length: int, x: torch.Tensor) -> int:
        # A tap with lag >= length sees only left-padding zeros. Omit its
        # multiplication while keeping the full parameter and zero grad slice.
        if (x.dtype == torch.float32 and self.weight.dtype == torch.float32
                and not _is_autocast_enabled_for(x.device.type)):
            return max(0, self.kernel - 1 - (length - 1) // self.dilation)
        return 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[1]
        if length == 0:
            # Keep weight/bias connected to autograd (DDP-safe) while avoiding conv kernel-size errors.
            return grouped_matmul(x.new_empty(x.shape[0], 0, self.kernel * self.d),
                                  self.weight, self.bias, self.legacy_cpu)
        if (x.device.type == "cpu" and not self.legacy_cpu and x.dtype == torch.float32
                and self.weight.dtype == torch.float32
                and torch.backends.mkldnn.is_available() and torch.backends.mkldnn.enabled
                and not torch.is_autocast_enabled("cpu")):
            # [N,L,C] is already channels-last when viewed as [N,C,1,L].
            # A height-one Conv2d performs the same causal convolution without
            # copying every activation to/from contiguous [N,C,L] at each layer.
            # Keep the serialized parameters and the legacy resume reduction intact.
            xp = F.pad(x.transpose(1, 2).unsqueeze(2), (self.pad, 0, 0, 0))
            weight = self.conv1d_weight().unsqueeze(2).contiguous(memory_format=torch.channels_last)
            y = F.conv2d(xp, weight, self.bias, dilation=(1, self.dilation))
            return y.squeeze(2).transpose(1, 2).contiguous()
        if x.device.type == "privateuseone" or (x.device.type == "cpu" and not self.legacy_cpu):
            # DirectML backward cannot reliably slice batched left-padded tap views;
            # on CPU, oneDNN F.conv1d is ~8x faster than materialising stacked taps + matmul.
            # Avoid double-copying on CPU when self.pad > 0 since F.pad allocates contiguous output.
            xp = F.pad(x.transpose(1, 2).contiguous(), (self.pad, 0))
            y = F.conv1d(xp, self.conv1d_weight().contiguous(), self.bias, dilation=self.dilation)
            return y.transpose(1, 2).contiguous()
        if (x.device.type == "cuda" and torch.version.hip is not None and not self.legacy_rocm
                and x.shape[0] >= 256):
            # The same K windows in [N,L,K,C] order. A single unfold backward
            # accumulates overlapping windows instead of K separate slice
            # backward buffers. Small batches retain the cheaper existing path.
            first = self._live_tap_start(length, x)
            live = self.kernel - first
            weight = self.weight[first * self.d:] if first else self.weight
            if live == 1:
                return grouped_matmul(x, weight, self.bias, self.legacy_cpu)
            xp = F.pad(x, (0, 0, (live - 1) * self.dilation, 0))
            taps = xp.unfold(1, length, self.dilation).permute(0, 3, 1, 2)
            return grouped_matmul(taps.reshape(x.shape[0], length, live * self.d),
                                  weight, self.bias, self.legacy_cpu)

        # All K taps, dead ones included: dropping them changes the GEMM reduction and the trained outputs' bits.
        xp = F.pad(x, (0, 0, self.pad, 0))
        taps = [xp[:, k * self.dilation:k * self.dilation + length] for k in range(self.kernel)]
        return grouped_matmul(torch.cat(taps, dim=-1), self.weight, self.bias, self.legacy_cpu)

    def conv1d_weight(self) -> torch.Tensor:
        """Weight in ``torch.nn.functional.conv1d`` layout [d_out, d_in, K] (for the equivalence test)."""
        return self.weight.view(self.kernel, self.d, self.d).permute(2, 1, 0)


class _NarrowLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
        rows = x.shape[0] * x.shape[1]
        d = x.shape[-1]
        # One group per token uses the same population variance as
        # LayerNorm and takes ROCm's one-wave reduction for narrow rows.
        normalized, mean, rstd = torch.ops.aten.native_group_norm(
            x.view(1, rows, d), None, None, 1, rows, d, rows, eps)
        ctx.save_for_backward(x, weight, bias, mean.view(*x.shape[:-1], 1), rstd.view(*x.shape[:-1], 1))
        ctx.eps = eps
        ctx.d = d
        return torch.addcmul(bias, normalized.view_as(x), weight)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        x, weight, bias, mean, rstd = ctx.saved_tensors
        needed = ctx.needs_input_grad[:3]
        if not any(needed):
            return (None, None, None, None)
        if torch.is_grad_enabled():
            # Recompute the statistics in a differentiable graph for
            # higher derivatives. Saved first-order statistics are constants.
            args = tuple(t.view_as(t) for t in (x, weight, bias))
            y = F.layer_norm(args[0], (ctx.d,), args[1], args[2], ctx.eps)
            values = iter(torch.autograd.grad(
                y, [arg for arg, need in zip(args, needed) if need], grad, create_graph=True))
            return (*(next(values) if need else None for need in needed), None)
        # Use the centered LayerNorm gradient with its shared channel-wise
        # affine parameters. GroupNorm's backward uses a different reduction.
        return (*torch.ops.aten.native_layer_norm_backward(
            grad.contiguous(), x, (ctx.d,), mean, rstd, weight, bias, needed), None)


class _TCNLayerNorm(nn.LayerNorm):
    """Use the narrow-row ROCm reduction for large training activations."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (_NARROW_ROCM_LAYER_NORM and self.training and torch.is_grad_enabled() and x.device.type == "cuda"
                and torch.version.hip is not None and not torch.is_autocast_enabled("cuda")
                and not torch.compiler.is_compiling() and not torch.onnx.is_in_onnx_export()
                and not torch._C._are_functorch_transforms_active()
                and self.weight is not None and self.bias is not None
                and x.dtype == torch.float32 and self.weight.dtype == x.dtype and self.bias.dtype == x.dtype
                and x.ndim == 3 and x.is_contiguous()
                and self.weight.is_contiguous() and self.bias.is_contiguous()
                and self.normalized_shape == (32,)):
            rows = x.shape[0] * x.shape[1]
            if 32_768 <= rows <= 262_144:
                return _NarrowLayerNorm.apply(x, self.weight, self.bias, self.eps)
        return super().forward(x)


class TCNBlock(nn.Module):
    def __init__(self, d: int, kernel: int, dilations: Sequence[int], dropout: float, legacy_cpu: bool = False):
        super().__init__()
        self.convs = nn.ModuleList([CausalConv(d, kernel, int(dl), legacy_cpu) for dl in dilations])
        norm = _TCNLayerNorm if not legacy_cpu and d == 32 else nn.LayerNorm
        self.norms = nn.ModuleList([norm(d) for _ in dilations])
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, mask_f: torch.Tensor) -> torch.Tensor:
        """h [B, L, d], mask_f [B, L, 1] float {0,1}."""
        # The input is re-masked before every filter (exact, since the mask is 0/1); this order keeps the trained
        # artifacts' outputs bit-identical.
        for conv, norm in zip(self.convs, self.norms):
            h = h + self.drop(F.silu(norm(conv(h * mask_f))))       # masked positions never feed a filter
        return h


class TCNEncoder(nn.Module):
    def no_decay_params(self) -> list:
        """train.param_groups="structured": the categorical embeddings are not decayed towards 0."""
        return [p for e in self.cat_emb for p in e.parameters()]

    def __init__(self, cfg: "NetConfig", min_receptive_field: int = MIN_RECEPTIVE_FIELD):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.d = d
        self.rf = receptive_field(cfg.tcn_kernel, cfg.tcn_dilations, cfg.layers)
        if self.rf < min_receptive_field:
            raise ValueError(f"TCN receptive field {self.rf} < required {min_receptive_field} "
                             f"(kernel={cfg.tcn_kernel}, dilations={list(cfg.tcn_dilations)}, layers={cfg.layers})")
        self.cat_emb = nn.ModuleList([nn.Embedding(int(v), cfg.cat_dim) for v in cfg.cat_vocab_sizes])
        for e in self.cat_emb:
            nn.init.normal_(e.weight, std=0.1)
        # == Linear(F + cat_dim -> d) on [x, sum_f Emb_f(cat_f)] with the weight split by input block (same parameter count)
        legacy_cpu = cfg.head_shape == "conditional"
        self.inp = TokenLinear(cfg.n_features, d, legacy_cpu)
        self.cat_proj = nn.Linear(cfg.cat_dim, d, bias=False)
        self.q_proj = nn.Linear(cfg.n_q, d)
        self.blocks = nn.ModuleList([TCNBlock(d, cfg.tcn_kernel, cfg.tcn_dilations, cfg.dropout, legacy_cpu)
                                     for _ in range(cfg.layers)])
        self.pool_w = nn.Parameter(torch.randn(d) * d ** -0.5)
        self.state = nn.Linear(2 * d + cfg.n_q, d)
        self.state_norm = nn.LayerNorm(d)

    # -- full sequence pass (no chunking) --------------------------------------------------------------------------
    def forward_seq(self, x: torch.Tensor, mask: torch.Tensor, q: torch.Tensor, cat: torch.Tensor
                    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x [N, L, F], mask [N, L] bool, q [N, S], cat [N, C] -> (state [N, d], seq [N, L, d] zeroed where masked)."""
        n, length, _ = x.shape
        if length == 0:
            zeros = x.new_zeros((n, self.d))
            s = self.state_norm(self.state(torch.cat([zeros, zeros, q], dim=-1)))
            return s, x.new_zeros((n, 0, self.d))

        mask_b = mask.bool()
        x = torch.where(mask_b.unsqueeze(-1), x, x.new_zeros(()))    # whatever sits at masked slots never enters
        cond = self.q_proj(q)
        if len(self.cat_emb) > 0:
            emb = self.cat_emb[0](cat[:, 0])
            for f in range(1, len(self.cat_emb)):
                emb = emb + self.cat_emb[f](cat[:, f])
            cond = self.cat_proj(emb) + cond

        mask_f = mask_b.to(x.dtype).unsqueeze(-1)
        h = self.inp(x) + cond.unsqueeze(1)
        h = h * mask_f
        for blk in self.blocks:
            h = blk(h, mask_f)
        seq = h * mask_f

        # masked attention pool (all-masked rows give zeros, never NaN); this operation order is the trained one
        scores = vector_scores(seq, self.pool_w)
        scores = scores * (self.d ** -0.5)
        attn = masked_softmax(scores, mask_b)
        pooled = (attn.unsqueeze(-1) * seq).sum(1)

        # last valid position
        pos_1based = _pos_arange_1based(length, x.device)
        last_idx = torch.where(mask_b, pos_1based, 0).amax(dim=1)    # 0 if none, else index+1
        gather_idx = (last_idx - 1).clamp_min(0).view(n, 1, 1).expand(n, 1, self.d)
        last = seq.gather(1, gather_idx).squeeze(1) * (last_idx > 0).to(seq.dtype).unsqueeze(-1)
        s = self.state_norm(self.state(torch.cat([pooled, last, q], dim=-1)))
        return s, seq

    @overload
    def encode(self, x: torch.Tensor, mask: torch.Tensor, q: torch.Tensor, cat: torch.Tensor,
               scales: None = None, chunk: int | None = None) -> torch.Tensor: ...

    @overload
    def encode(self, x: torch.Tensor, mask: torch.Tensor, q: torch.Tensor, cat: torch.Tensor,
               scales: Sequence[int], chunk: int | None = None) -> tuple[torch.Tensor, torch.Tensor]: ...

    def encode(self, x: torch.Tensor, mask: torch.Tensor, q: torch.Tensor, cat: torch.Tensor,
               scales: Sequence[int] | None = None, chunk: int | None = None):
        """Chunked encoder.  Returns ``s [N, d]`` or, with ``scales``, ``(s, tokens [N, len(scales), d])``."""
        n = x.shape[0]
        d = self.d
        scales_t_seq = None if scales is None else tuple(int(k) for k in scales)
        n_scales = 0 if scales_t_seq is None else len(scales_t_seq)
        if n == 0:
            s0 = x.new_zeros((0, d))
            return s0 if scales_t_seq is None else (s0, x.new_zeros((0, n_scales, d)))

        step = n if not chunk or chunk <= 0 else int(chunk)
        s_parts, t_parts = [], []
        for i in range(0, n, step):
            sl = slice(i, i + step)
            s, seq = self.forward_seq(x[sl], mask[sl], q[sl], cat[sl])
            s_parts.append(s)
            if scales_t_seq is not None:
                t_parts.append(torch.stack([last_n_valid_mean(seq, mask[sl], k) for k in scales_t_seq], dim=1)
                               if scales_t_seq else seq.new_empty((seq.shape[0], 0, d)))
            del seq  # release the chunk before the next forward pass
        s_all = s_parts[0] if len(s_parts) == 1 else torch.cat(s_parts, 0)
        if scales_t_seq is None:
            return s_all
        return s_all, (t_parts[0] if len(t_parts) == 1 else torch.cat(t_parts, 0))