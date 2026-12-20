"""``net.dir_core="dual_stream"`` (opt-in, hash-neutral): a direction core beside the scale / shape trunk.

Why: in the release heads the mixture location is a sum of tightly bounded linear shifts (L22 / L25 / encoder
``loc_term``), the deep trunk (TCN / Transformer / fusion) feeds the scale and the shape, and one loss trains both.
Heteroscedastic NLL scales the location gradient by 1/sigma^2 while the variance gradient carries the heavy-tailed
(z^2 - 1) noise (Seitzer et al. 2022, ICLR; Stirn et al. 2023, AISTATS), so a shared stream specialises on scale.
This block is a separate stream whose inputs are batch features only (no trunk tensor), so no gradient of it reaches the
scale path and no scale gradient reaches it except through the mixture mean it moves.

    x_odd, x_even = tcd_features(tgt_pair_z, tgt_pair_obs)         sign-odd / sign-even causal features (no grad)
    h_odd = [trend | fluct | shock](x_odd, x_even)                 temporal disentanglement (ACT, Li & Zhang 2026)
            -> odd-equivariant: g(x, e) - g(-x, e)                  (net.dir_odd_equivariant)
    h_xs  = market-gated, active-set centred, cosine stock-axis + factor-axis attention of the same-market peers,
            minus a learned low-rank factor projection             (net.dir_core_xs="market_gated"; MASTER, Li et al.
                                                                    2024; FToken / RankGLU 2026; FactorVAE 2022)
    c     = W_lin h + W_out (tanh(U h) * sigmoid(V e))              RankGLU residual gated score (zero-init W_lin, W_out)
    loc   = bound * tanh(psi(d, h) . c / bound)                     (two heads blended by a smooth horizon band
                                                                    alpha(h) = sigmoid((log h - log h0) / tau) with
                                                                    net.dir_horizon_band)

Sign symmetry: every odd input flips sign when the return series does; every even input does not.  The odd path has no
bias outside the g(x) - g(-x) wrapper and even inputs enter only through sigmoid gates and the cosine / softmax
attention weights (even functions of odd vectors), so with ``dir_odd_equivariant`` the shift is exactly odd:
loc(-x_odd, x_even) = -loc(x_odd, x_even); a constant direction bias cannot be fitted.

``net.dir_core_skew``: a second zero-init odd score gamma moves the component logits by gamma * tanh((mu_k - m) /
(0.25 sigma_k)) -- conditional weight asymmetry of the mirrored components, the location of each component and the
scales unchanged (the unit head re-normalises the variance afterwards).

``net.dir_core_srs`` (CausalSRS, selective representation of the window; Wu et al., NeurIPS 2025): the window is
cut into overlapping patches ending at the last visible bar; a small scorer of EVEN patch statistics (|t|, rms,
observed share, recency) picks the informative patches by softmax; the selected patch t-statistic and half-patch
slope (odd) join the trend branch.  Only bars visible at the as-of enter; the selection is sign-invariant.

Regularisers read by the trainer (training only): ``last_cons`` (``train.w_branch_cons``, interPDN-style stop-gradient
consistency: each leave-one-block-out score -- trend / fluct / shock / cross-section -- and each RADH expert is pulled
towards the detached full score, so no single block or expert carries an over-confident direction alone) and
``factor_contrastive`` (``train.w_factor_cl``, FactorGCL-style temporal residual contrast: the cross-sectional
residual representation of a target from the full window and from the window ending ``shift`` bars earlier must
identify each other among the targets of the batch, InfoNCE).

All outputs are exactly 0 at initialisation (W_lin = W_out = 0), so a parent's function is kept (``dir_core.`` is a new
block prefix).  Hidden weights are drawn from a private generator: the global random stream is untouched.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from .dir_extras import (N_GAP_EVEN, N_GAP_ODD, N_LONG, N_PHYS, N_SPEC, N_XS_EVEN, N_XS_ODD, OddSequence, OddVSN,
                         long_state_features, physical_basis, physical_log_days, session_gap_features,
                         spectral_features, xs_direction_stats)
from .fourier import basis_settings, query_basis
from .loc_signals import CALENDAR_COL, CLASS_COL, n_psi

if TYPE_CHECKING:
    from .net import NetConfig

DIR_CORE_SEED = 0xD1C0E
DIR_HALFLIVES = (2, 5, 21, 63)               # EWMA half-lives (bars) of the standardised returns
TREND_IDX = (2, 3, 5, 6, 7)                  # odd feature columns of each branch (see tcd_features)
FLUCT_IDX = (0, 1, 4, 9)
SHOCK_IDX = (8, 9)
N_ODD = 10
N_EVEN = 6
CLIP = 5.0
XS_MIN_PEERS = 2                             # fewer usable same-market peers -> the cross-sectional part is exactly 0
XS_RANK = 2                                  # low-rank factor projection removed from the peer-relative features
SRS_PATCH, SRS_STRIDE = 8, 4                 # CausalSRS patch length / stride (bars), newest patch ends at the last bar
N_SRS = 2


def _ewma(z: torch.Tensor, o: torch.Tensor, hl: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal EWMA of the observed returns (weight 0.5 ** (lag / hl), lag 0 = last bar): (mean, effective n)."""
    lp = z.shape[-1]
    lag = torch.arange(lp - 1, -1, -1, dtype=z.dtype, device=z.device)
    w = torch.pow(torch.tensor(0.5, dtype=z.dtype, device=z.device), lag / hl) * o
    sw = w.sum(-1)
    mean = (w * z).sum(-1) / sw.clamp_min(1e-6)
    n_eff = sw * sw / (w * w).sum(-1).clamp_min(1e-12)
    return mean, n_eff


@torch.no_grad()
def tcd_features(z0: torch.Tensor, obs: torch.Tensor, window_scale: float = 1.) -> tuple[torch.Tensor, torch.Tensor]:
    """``(x_odd [..., N_ODD], x_even [..., N_EVEN])`` of standardised return series ``z0 [..., Lp]`` (bars visible at the
    as-of only; ``obs`` marks observed bars).  Odd columns flip sign with the series, even columns do not:

    odd  0 s2, 1 s5, 2 s21, 3 s63 (EWMA mean * sqrt(n_eff): t-like trend levels), 4 s5 - s21 (fluctuation about the
         trend), 5 s21 - s63 (MACD), 6 drawdown + run-up over 63 bars, 7 up-minus-down fraction over 21 bars,
         8 last return minus its 5-bar EWMA (signed shock), 9 last return
    even 0 log(v5 / v63) (volatility surprise), 1 63-bar range (run-up - drawdown), 2 |shock| / local vol,
         3 |s21|, 4 |s63|, 5 observed fraction * 2 - 1"""
    dt_ = torch.float64 if z0.dtype == torch.float64 else torch.float32
    obs = obs & torch.isfinite(z0)
    o = obs.to(dt_)
    z = torch.where(obs, z0.to(dt_), torch.zeros((), dtype=dt_, device=z0.device))
    lp = z.shape[-1]
    if lp == 0:
        return z.new_zeros((*z.shape[:-1], N_ODD)), z.new_zeros((*z.shape[:-1], N_EVEN))
    s, m5 = [], None
    for hl in DIR_HALFLIVES:
        mean, n_eff = _ewma(z, o, float(hl) * window_scale)
        if hl == 5:
            m5 = mean
        s.append(mean * torch.sqrt(n_eff))
    w63 = min(max(1, round(63 * window_scale)), lp)
    c = torch.cumsum(z[..., lp - w63:], dim=-1)
    c0 = torch.cat([torch.zeros_like(c[..., :1]), c], dim=-1)
    last = c[..., -1]
    dd = (last - c0.max(-1).values) / math.sqrt(w63)
    ru = (last - c0.min(-1).values) / math.sqrt(w63)
    w21 = min(max(1, round(21 * window_scale)), lp)
    o21 = o[..., lp - w21:]
    z21 = z[..., lp - w21:]
    ud = ((z21 > 0).to(dt_) - (z21 < 0).to(dt_)) * o21
    updown = ud.sum(-1) / o21.sum(-1).clamp_min(1.0)
    zl = z[..., -1]
    shock = zl - m5
    w5 = min(max(1, round(5 * window_scale)), lp)
    v5 = (z[..., -w5:] ** 2).sum(-1) / o[..., -w5:].sum(-1).clamp_min(1.0)
    v63 = (z[..., lp - w63:] ** 2).sum(-1) / o[..., lp - w63:].sum(-1).clamp_min(1.0)
    odd = torch.stack([s[0], s[1], s[2], s[3], s[1] - s[2], s[2] - s[3], dd + ru, updown, shock, zl], dim=-1)
    even = torch.stack([0.5 * (torch.log(v5.clamp_min(1e-4)) - torch.log(v63.clamp_min(1e-4))), ru - dd,
                        shock.abs() / torch.sqrt(v63.clamp_min(1e-4)), s[2].abs(), s[3].abs(), o.mean(-1) * 2.0 - 1.0],
                       dim=-1)
    return odd.clamp(-CLIP, CLIP), even.clamp(-CLIP, CLIP)


def _init(gen: torch.Generator, n_out: int, n_in: int) -> nn.Parameter:
    return nn.Parameter(torch.randn(n_out, n_in, generator=gen) * math.sqrt(2.0 / max(1, n_in)))


class OddBranch(nn.Module):
    """``g(x_odd, x_even) -> [.., H]``; with ``odd`` the output is 0.5 (g(x, e) - g(-x, e)) (exactly odd in x)."""

    def __init__(self, gen: torch.Generator, n_odd: int, n_even: int, hid: int, odd: bool):
        super().__init__()
        self.odd = bool(odd)
        self.w1 = _init(gen, hid, n_odd + n_even)
        self.b1 = nn.Parameter(torch.zeros(hid))
        self.w2 = _init(gen, hid, hid)
        self.w1x = None                      # extra odd inputs (CausalSRS), drawn after every other weight

    def add_extra(self, gen: torch.Generator, n_extra: int) -> None:
        self.w1x = _init(gen, self.w1.shape[0], n_extra)

    def _g(self, x: torch.Tensor, e: torch.Tensor, xx: torch.Tensor | None) -> torch.Tensor:
        pre = torch.cat([x, e], -1) @ self.w1.t() + self.b1
        if xx is not None and self.w1x is not None:
            pre = pre + xx @ self.w1x.t()
        return F.gelu(pre) @ self.w2.t()

    def forward(self, x: torch.Tensor, e: torch.Tensor, xx: torch.Tensor | None = None) -> torch.Tensor:
        if not self.odd:
            return self._g(x, e, xx)
        return 0.5 * (self._g(x, e, xx) - self._g(-x, e, None if xx is None else -xx))


@torch.no_grad()
def sign_information(z, obs):
    """21-bar entropy (bits, including observed flat bars) and consecutive-sign Pearson correlation."""
    z = z[..., -21:].float()
    ok = obs[..., -21:] & torch.isfinite(z)
    sign = torch.where(ok, z.sign(), 0.0)
    count = ok.sum(-1).clamp_min(1)
    prob = torch.stack([((sign == value) & ok).sum(-1) / count for value in (-1, 0, 1)], -1)
    entropy = -(prob * prob.clamp_min(1e-12).log2()).sum(-1)
    pairs = ok[..., 1:] & ok[..., :-1]
    n = pairs.sum(-1, keepdim=True).clamp_min(1)
    x, y = sign[..., :-1], sign[..., 1:]
    x = (x - (x * pairs).sum(-1, keepdim=True) / n) * pairs
    y = (y - (y * pairs).sum(-1, keepdim=True) / n) * pairs
    corr = (x * y).sum(-1) / (x.square().sum(-1) * y.square().sum(-1)).sqrt().clamp_min(1e-12)
    return torch.stack((entropy, corr), -1)


N_REGIME = 3


@torch.no_grad()
def regime_features(z0: torch.Tensor, obs: torch.Tensor, window_scale: float = 1.) -> torch.Tensor:
    """``net.dir_core_regime_feats``: EVEN regime state of the visible standardised returns ``[.., 3]`` --
    local lag-1 autocorrelation over the last 10 and 30 bars, sum(r_{t-1} r_t) / (sum r^2 + eps) on observed pairs
    (a product of two returns: unchanged when the series flips sign; momentum > 0, mean reversion < 0), and the trend
    consistency |sum sign(r)| / n over the last 10 observed bars.  Only bars visible at the as-of enter."""
    dt_ = torch.float64 if z0.dtype == torch.float64 else torch.float32
    obs = obs & torch.isfinite(z0)
    z = torch.where(obs, z0.to(dt_), torch.zeros((), dtype=dt_, device=z0.device))
    o = obs.to(dt_)
    lp = z.shape[-1]
    if lp < 2:
        return z.new_zeros((*z.shape[:-1], N_REGIME))
    out = []
    for w in (10, 30):
        n = min(max(2, round(w * window_scale)), lp)
        zz, oo = z[..., lp - n:], o[..., lp - n:]
        pair = oo[..., 1:] * oo[..., :-1]
        num = (zz[..., 1:] * zz[..., :-1] * pair).sum(-1)
        den = (zz * zz * oo).sum(-1)
        out.append(num / (den + 1e-3))
    n = min(max(1, round(10 * window_scale)), lp)
    sg = torch.sign(z[..., lp - n:]) * o[..., lp - n:]
    out.append(sg.sum(-1).abs() / o[..., lp - n:].sum(-1).clamp_min(1.0))
    return torch.stack(out, -1).clamp(-CLIP, CLIP)


class CausalSRS(nn.Module):
    """``net.dir_core_srs``: ``odd [B, N_SRS]`` = softmax-selected patch t-statistic and half-patch slope."""

    def __init__(self, gen: torch.Generator, hid: int):
        super().__init__()
        self.w1 = _init(gen, hid, 4)
        self.b1 = nn.Parameter(torch.zeros(hid))
        self.w2 = nn.Parameter(torch.randn(1, hid, generator=gen) * 0.1)

    def forward(self, z0: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        dt_ = self.w1.dtype
        obs = obs & torch.isfinite(z0)
        o = obs.to(dt_)
        z = torch.where(obs, z0.to(dt_), torch.zeros((), dtype=dt_, device=z0.device))
        lp = z.shape[-1]
        if lp == 0:
            return z.new_zeros((*z.shape[:-1], N_SRS))
        p = min(SRS_PATCH, lp)
        r = (lp - p) % SRS_STRIDE
        zp = z[..., r:].unfold(-1, p, SRS_STRIDE)                                   # [B, NP, P], last patch ends at lp
        op = o[..., r:].unfold(-1, p, SRS_STRIDE)
        n = op.sum(-1)
        sn = torch.sqrt(n.clamp_min(1.0))
        t = zp.sum(-1) / sn                                                         # odd
        half = p // 2
        # Compare observed half-patch means. Missing bars in one half must not turn a
        # constant return into a trend. Equal, fully observed halves recover the old statistic.
        left, right = op[..., :half].sum(-1), op[..., half:].sum(-1)
        slope = ((zp[..., half:].sum(-1) / right.clamp_min(1) - zp[..., :half].sum(-1) / left.clamp_min(1))
                 * (left * right / n.clamp_min(1)).sqrt())
        rms = torch.sqrt((zp * zp).sum(-1) / n.clamp_min(1.0) + 1e-8)
        n_p = zp.shape[-2]
        rec = torch.linspace(0.0, 1.0, n_p, dtype=dt_, device=z.device).expand_as(t) if n_p > 1 else torch.ones_like(t)
        even = torch.stack([t.abs().clamp(max=CLIP), rms.clamp(max=CLIP), n / p, rec], -1)
        score = (F.gelu(even @ self.w1.t() + self.b1) @ self.w2.t()).squeeze(-1)    # [B, NP] even
        ok = n >= max(1.0, p / 2)
        score = torch.where(ok, score, torch.full_like(score, torch.finfo(score.dtype).min))
        a = torch.softmax(score, -1) * ok.to(dt_)
        a = a / a.sum(-1, keepdim=True).clamp_min(torch.finfo(a.dtype).tiny)
        return torch.stack([(a * t).sum(-1), (a * slope).sum(-1)], -1).clamp(-CLIP, CLIP)


class RankGLUHead(nn.Module):
    """``c = W_lin h + W_out (tanh(U h) * sigmoid(V e + b))`` -> ``[.., M]``; W_lin, W_out zero (output 0 at start).
    tiny_lin starts W_lin at standard deviation 1e-4. No bias on the odd path, so c is odd in h when h is."""

    def __init__(self, gen: torch.Generator, n_h: int, n_e: int, m: int, rank: int, init: str = "zero"):
        super().__init__()
        lin = torch.randn(m, n_h, generator=gen) * 1e-4 if init == "tiny_lin" else torch.zeros(m, n_h)
        self.w_lin = nn.Parameter(lin)
        self.u = _init(gen, rank, n_h)
        self.v = _init(gen, rank, n_e)
        self.bv = nn.Parameter(torch.zeros(rank))
        self.w_out = nn.Parameter(torch.zeros(m, rank))

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        glu = torch.tanh(h @ self.u.t()) * torch.sigmoid(e @ self.v.t() + self.bv)
        return h @ self.w_lin.t() + glu @ self.w_out.t()


def xs_spectral_state(pair_z: torch.Tensor, pair_obs: torch.Tensor, peer: torch.Tensor, window: int):
    """``net.dir_core_xs_spectral_gate``: (absorption ratio, effective rank / n) ``[B]`` of the same-market peers'
    standardised returns over the last ``window`` visible bars (Kritzman et al. 2011; Roy & Vetterli 2007).  Even in
    the returns (C = Z Z^T / W is unchanged by a sign flip), causal (``pair_z`` holds only bars visible at the as-of).
    Rows with fewer than XS_MIN_PEERS varying histories give (0, 0)."""
    b, nc, lp = pair_z.shape
    w = min(int(window), lp)
    if nc < XS_MIN_PEERS or w < 2:
        zero = pair_z.new_zeros(b, dtype=torch.float32)
        return zero, zero
    x = pair_z[..., lp - w:].float()
    observed = pair_obs[..., lp - w:] & peer.unsqueeze(-1) & torch.isfinite(x)
    # A rounded mean can differ from a constant fp32 input. Exclude such
    # histories before standardization, including padded or one-bar peers.
    low = x.masked_fill(~observed, torch.inf).amin(-1)
    high = x.masked_fill(~observed, -torch.inf).amax(-1)
    varying = high > low
    observed = observed & varying.unsqueeze(-1)
    o = observed.float()
    x = torch.where(observed, x, 0.)
    cnt = o.sum(-1, keepdim=True).clamp_min(1.0)
    mean = x.sum(-1, keepdim=True) / cnt
    xc = (x - mean) * o
    sd = torch.sqrt((xc * xc).sum(-1, keepdim=True) / cnt + 1e-12)
    zs = torch.where(sd > 1e-6, xc / sd, torch.zeros((), device=x.device))
    c = zs @ zs.transpose(1, 2) / float(w)                                     # [B, N, N] peer correlation
    try:
        lam = torch.linalg.eigvalsh(c).clamp_min(0.0)
    except RuntimeError:                                                       # a backend without the batched solver
        lam = torch.linalg.eigvalsh(c.cpu()).clamp_min(0.0).to(c.device)
    energy = lam.sum(-1)
    tot = energy.clamp_min(1e-12)
    n = varying.float().sum(-1)
    # Entropy of an empty spectrum is undefined. exp(0) would invent a factor.
    ok = (n >= XS_MIN_PEERS) & (energy > 0)
    p = lam / tot.unsqueeze(-1)
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)
    ar = lam.max(-1).values / tot
    er = torch.exp(ent) / n.clamp_min(1.0)
    zero = torch.zeros((), device=x.device)
    return torch.where(ok, ar, zero), torch.where(ok, er, zero)


class MarketGatedXS(nn.Module):
    """Cross-sectional part (relational / placebo modes): ``(h_xs [B, D_xs], e_mkt [B, N_MKT])``.

    Peers = contexts valid in the forward pass with the target's asset class AND calendar id, at least 11 observed of
    their last 21 aligned returns (``pair_z`` / ``pair_obs`` hold only bars visible at the as-of).  Active-set centring:
    every odd feature minus the peer mean (market-neutral).  Market gate (MASTER): 2 sigmoid(W e_mkt) per feature from
    EVEN market statistics (zero init: gate 1).  Low-rank residualiser (FactorVAE-style): x - B B^T x with a learned
    orthonormal B [F, XS_RANK].  Cosine stock-axis attention of the target over the centred peers and a factor-axis
    attention over the feature tokens.  Exactly 0 when fewer than XS_MIN_PEERS peers."""

    N_MKT = N_ODD + 3

    def __init__(self, gen: torch.Generator, d: int, window_scale: float = 1., *, stats: bool = False,
                 registers: int = 0, active_session: bool = False, spectral_window: int = 0):
        super().__init__()
        # net.dir_core_xs_spectral_gate: zero-init 3-parameter dial between the stock-axis and the
        # factor-axis summaries, read from the peers' absorption ratio and effective rank (no generator draw)
        self.spec_window = int(spectral_window)
        self.spec_w = nn.Parameter(torch.zeros(3)) if self.spec_window else None
        self.window_scale = window_scale
        self.stats = bool(stats)                     # net.dir_xs_stats (models/dir_extras.py)
        self.active_session = bool(active_session)   # net.dir_xs_active_session
        self.n_mkt = self.N_MKT + (N_XS_EVEN if self.stats else 0)
        self._basis_cache = None
        self.gate = nn.Parameter(torch.zeros(N_ODD, self.N_MKT))
        self.basis = _init(gen, N_ODD, XS_RANK)
        self.wq = _init(gen, d, N_ODD)
        self.wk = _init(gen, d, N_ODD)
        self.wv = _init(gen, d, N_ODD)
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.2)))
        self.tok = _init(gen, N_ODD, d)
        self.fq = _init(gen, d, d)
        self.fk = _init(gen, d, d)
        self.d = int(d)
        self.n_out = N_ODD + 2 * d + (N_XS_ODD if self.stats else 0)
        # net.dir_xs_registers: learned attention sinks with value 0 (no generator draw: other weights unchanged)
        self.reg_logit = nn.Parameter(torch.zeros(int(registers))) if registers else None

    def _orthogonal_basis(self):
        basis = self.basis
        # Parameter mutations, EMA swaps, casts and strict loads invalidate the projection.
        cacheable = not self.training and not torch.is_grad_enabled() and not torch.is_inference(basis)
        if cacheable:
            key = (id(basis), basis.data_ptr(), basis._version, basis.device, basis.dtype)
            if self._basis_cache is not None and self._basis_cache[0] == key:
                return self._basis_cache[1]
        if not torch.isfinite(basis).all():
            raise FloatingPointError("non-finite market factor basis")
        work = basis.float() if basis.dtype in (torch.float16, torch.bfloat16) else basis
        q = torch.linalg.qr(work).Q.to(basis.dtype)
        if cacheable:
            self._basis_cache = (key, q.detach())
        return q

    def forward(self, batch: Mapping[str, torch.Tensor], valid: torch.Tensor, x_t: torch.Tensor):
        pair_z, pair_obs = batch["pair_z"], batch["pair_obs"]
        b, nc, lp = pair_z.shape
        dt_ = x_t.dtype
        zeros = (torch.zeros(b, self.n_out, dtype=dt_, device=x_t.device),
                 torch.zeros(b, self.n_mkt, dtype=dt_, device=x_t.device))
        if nc == 0 or lp == 0:
            return zeros
        cls_t, cal_t = batch["tgt_cat"][:, CLASS_COL], batch["tgt_cat"][:, CALENDAR_COL]
        peer = (valid & (batch["ctx_cat"][..., CLASS_COL] == cls_t.unsqueeze(1)) & (cls_t > 0).unsqueeze(1)
                & (batch["ctx_cat"][..., CALENDAR_COL] == cal_t.unsqueeze(1)) & (cal_t > 0).unsqueeze(1))
        w21 = min(max(1, round(21 * self.window_scale)), lp)
        pair_obs = pair_obs & torch.isfinite(pair_z)
        peer = peer & (pair_obs[..., lp - w21:].sum(-1) >= (w21 // 2 + 1))
        if self.active_session:
            peer = peer & pair_obs[..., -1]          # the peer traded on the target's last aligned bar
        xc, _ = tcd_features(pair_z.reshape(b * nc, lp), (pair_obs & peer.unsqueeze(-1)).reshape(b * nc, lp), self.window_scale)
        xc = xc.reshape(b, nc, N_ODD).to(dt_)
        pw = peer.to(dt_)
        n = pw.sum(1)
        ok = n >= XS_MIN_PEERS
        mean = (xc * pw.unsqueeze(-1)).sum(1) / n.clamp_min(1.0).unsqueeze(-1)
        cen = (xc - mean.unsqueeze(1)) * pw.unsqueeze(-1)                         # centred peers (odd)
        disp = torch.sqrt((cen * cen).sum(1) / n.clamp_min(1.0).unsqueeze(-1) + 1e-8)   # even
        e_mkt = torch.cat([disp, mean[:, 1:3].abs(), torch.log1p(n).unsqueeze(-1)], -1).clamp(-CLIP, CLIP)
        rel = (x_t - mean).clamp(-CLIP, CLIP)
        rel = rel * (2.0 * torch.sigmoid(e_mkt @ self.gate.t()))                    # market-guided gate (odd kept)
        q_b = self._orthogonal_basis()
        rel = rel - (rel @ q_b) @ q_b.t()                                          # low-rank factor residual
        q = rel @ self.wq.t()                                                      # [B, d]  odd
        k = cen @ self.wk.t()                                                      # [B, N, d] odd
        cos = (F.normalize(q, dim=-1, eps=max(1e-12, torch.finfo(q.dtype).tiny)).unsqueeze(1) * F.normalize(k, dim=-1, eps=max(1e-12, torch.finfo(k.dtype).tiny))).sum(-1)   # even
        att = torch.where(peer, cos / torch.exp(self.log_tau), torch.full_like(cos, torch.finfo(cos.dtype).min))
        if self.reg_logit is None:
            att = torch.softmax(att, dim=-1) * pw
            att = att / att.sum(-1, keepdim=True).clamp_min(torch.finfo(att.dtype).tiny)
        else:
            # register sinks (even constants) absorb attention mass; their value is 0, so the output stays odd
            full = torch.softmax(torch.cat([att, self.reg_logit.to(att.dtype).expand(b, -1)], -1), -1)
            att = full[:, :nc] * pw
            att = att / (att.sum(-1, keepdim=True) + full[:, nc:].sum(-1, keepdim=True)).clamp_min(
                torch.finfo(att.dtype).tiny)
        stock = (att.unsqueeze(-1) * (cen @ self.wv.t())).sum(1)                   # [B, d] odd
        tokens = rel.unsqueeze(-1) * self.tok.unsqueeze(0)                         # [B, F, d] odd
        fa = torch.softmax((tokens @ self.fq.t()) @ (tokens @ self.fk.t()).transpose(1, 2) / math.sqrt(self.d), -1)
        factor = (fa @ tokens).mean(1)                                             # [B, d] odd
        if self.spec_w is not None:
            with torch.no_grad():
                ar, er = xs_spectral_state(pair_z, pair_obs, peer, self.spec_window)    # [B] each, even
            w_ = self.spec_w.to(dt_)
            a_ = torch.sigmoid(w_[0] + w_[1] * ar.to(dt_) + w_[2] * er.to(dt_)).unsqueeze(-1)  # 1/2 at init
            stock, factor = stock * (2.0 * (1.0 - a_)), factor * (2.0 * a_)       # x 1 exactly at init
        h = torch.cat([rel, stock, factor], -1)
        if self.stats:
            s_odd, s_even = xs_direction_stats(batch["tgt_pair_z"], batch["tgt_pair_obs"], pair_z, pair_obs, peer,
                                               self.window_scale)
            h = torch.cat([h, s_odd.to(dt_)], -1)
            e_mkt = torch.cat([e_mkt, s_even.to(dt_)], -1)
        h = torch.where(ok.unsqueeze(-1), h, torch.zeros((), dtype=dt_, device=h.device))
        e_mkt = torch.where(ok.unsqueeze(-1), e_mkt, torch.zeros((), dtype=dt_, device=h.device))
        return h, e_mkt


class DirectionCore(nn.Module):
    """``net.dir_core="dual_stream"``; see the module docstring.  ``forward(batch, ctx_valid, mu, sigma, logits)`` ->
    ``(delta_mu [B, Q], delta_logits [B, Q, K] | None)``."""

    def __init__(self, cfg: "NetConfig", mode: str):
        super().__init__()
        self.query_basis = cfg.query_basis
        self.basis = basis_settings(cfg)
        self.add_const = cfg.query_basis == "fourier"
        self.phys = bool(getattr(cfg, "physical_time_basis", False))
        m = n_psi(self.query_basis, *self.basis) + (N_PHYS if self.phys else 0)
        hid = int(cfg.dir_core_hidden)
        self.bound = float(cfg.dir_core_loc_bound)
        self.window_scale = float(cfg.dir_window_scale)
        self.tcd = bool(cfg.dir_temporal_tcd)
        odd = bool(cfg.dir_odd_equivariant)
        gen = torch.Generator().manual_seed(DIR_CORE_SEED)
        n_srs = N_SRS if bool(getattr(cfg, "dir_core_srs", False)) else 0
        self.info_feats = cfg.dir_core_info_feats
        self.gap = bool(getattr(cfg, "session_gap_decomp", False))
        self.long = bool(getattr(cfg, "long_dir_state", False))
        self.spec = bool(getattr(cfg, "spectral_regime_feats", False))
        self.regime = bool(getattr(cfg, "dir_core_regime_feats", False))
        n_e = (N_EVEN + 2 * self.info_feats + (N_GAP_EVEN if self.gap else 0) + (N_SPEC if self.spec else 0)
               + (N_REGIME if self.regime else 0))
        n_e_base = n_e
        if self.tcd:
            self.branches = nn.ModuleList([OddBranch(gen, len(ix), n_e, hid, odd)
                                           for ix in (TREND_IDX, FLUCT_IDX, SHOCK_IDX)])
            n_h = 3 * hid
        else:
            self.branches = nn.ModuleList([OddBranch(gen, N_ODD, n_e, hid, odd)])
            n_h = hid
        self.hid = hid
        self.seq_kind = str(getattr(cfg, "dir_core_seq", "none"))
        if self.seq_kind != "none":
            n_h += hid
        self.xs = MarketGatedXS(gen, hid, self.window_scale, stats=bool(getattr(cfg, "dir_xs_stats", False)),
                                registers=int(getattr(cfg, "dir_xs_registers", 0)),
                                active_session=bool(getattr(cfg, "dir_xs_active_session", False)),
                                spectral_window=(int(getattr(cfg, "dir_core_xs_spectral_window", 30))
                                                 if getattr(cfg, "dir_core_xs_spectral_gate", False) else 0)) \
            if (cfg.dir_core_xs == "market_gated" and mode in ("relational", "placebo")) else None
        if self.xs is not None:
            n_h += self.xs.n_out
            n_e += self.xs.n_mkt
        self.band = bool(cfg.dir_horizon_band)
        n_heads = 2 if self.band else 1
        # net.dir_core_experts = E > 1 (RADH, regime-aware directional head): E RankGLU experts per band head mixed by
        # softmax(W e) of the EVEN regime / market features (the gate reads even inputs only, so the
        # mixture stays odd; a small random gate so the experts get different gradients from step 1 -- the output is
        # still 0 at start because every expert is)
        self.n_exp = int(getattr(cfg, "dir_core_experts", 1))
        self.heads = nn.ModuleList([RankGLUHead(gen, n_h, n_e, m, hid, cfg.dir_core_init) for _ in range(n_heads * self.n_exp)])
        if self.n_exp > 1:
            self.exp_gate = nn.Parameter(torch.randn(self.n_exp, n_e, generator=gen) * 0.1)
        if self.band:
            self.log_h0 = nn.Parameter(torch.tensor(math.log(5.0)))
            self.raw_tau = nn.Parameter(torch.tensor(math.log(math.expm1(0.5))))
            if self.phys:                          # net.physical_time_basis: band gate also reads log(h * bar / day)
                self.w_phys = nn.Parameter(torch.zeros(()))
        self.skew = RankGLUHead(gen, n_h, n_e, 1, hid, cfg.dir_core_init) if cfg.dir_core_skew else None
        self.skew_gain = float(getattr(cfg, "dir_core_skew_gain", 1.0))
        # net.dir_core_film (FLSDA): h <- (1 + W e) * h with W = 0 at init -- a scale-only FiLM on the EVEN inputs, so
        # the odd state stays odd (a FiLM shift would add a sign-independent bias) and the parent function is kept
        self.film_w = nn.Parameter(torch.zeros(n_h, n_e)) if getattr(cfg, "dir_core_film", False) else None
        # net.dir_core_skew_horizon: per-query skew scale 1 + tanh(psi . w) in [0, 2], zero init (identity); the one
        # odd skew no longer reshapes every horizon's mixture alike (R9/R10 h21 magnitude regression)
        self.skew_h = (nn.Parameter(torch.zeros(m))
                       if getattr(cfg, "dir_core_skew_horizon", False) and cfg.dir_core_skew else None)
        # created last: with dir_core_srs off every other initial weight is the earlier draw
        self.srs = CausalSRS(gen, hid) if n_srs else None
        # extra odd inputs per branch: trend <- SRS + long state; shock <- session gap (one branch: all of them)
        n_gap, n_long = (N_GAP_ODD if self.gap else 0), (N_LONG if self.long else 0)
        extra = [n_srs + n_long, 0, n_gap] if self.tcd else [n_srs + n_long + n_gap]
        for br, n_x in zip(self.branches, extra):
            if n_x:
                br.add_extra(gen, n_x)
        self.vsn = OddVSN(N_ODD + n_gap + n_long, n_e_base) if getattr(cfg, "dir_core_vsn", False) else None
        self.seq = OddSequence(gen, self.seq_kind, hid) if self.seq_kind != "none" else None
        self.cons_on = False                       # set by the trainer when train.w_branch_cons > 0
        self.record_shift = False                  # set by the trainer when train.shape_core_detach
        self.keep_raw = False                      # set by the trainer when train.dir_core_tsga="post_eb"
        self.shash = getattr(cfg, "dir_core_skew_mode", "logit") == "shash_mc"
        self.shash_bound = float(getattr(cfg, "dir_core_shash_bound", 0.25))
        self.last_cons: torch.Tensor | None = None

    def zero_init_params(self) -> list[nn.Parameter]:
        ps = [p for h in self.heads for p in (h.w_lin, h.w_out)]
        if self.skew is not None:
            ps += [self.skew.w_lin, self.skew.w_out]
        return ps

    def features(self, batch: Mapping[str, torch.Tensor], ctx_valid: torch.Tensor | None, *, use_peers=True):
        dt_ = self.heads[0].w_lin.dtype
        x_o, x_e = tcd_features(batch["tgt_pair_z"], batch["tgt_pair_obs"], self.window_scale)
        if self.info_feats:
            x_e = torch.cat([x_e, sign_information(batch["tgt_pair_z"], batch["tgt_pair_obs"]).to(x_e)], -1)
        x_g = None
        if self.gap:
            x_g, e_g = session_gap_features(batch["tgt_x"], batch["tgt_mask"], batch["tgt_q"])
            x_e = torch.cat([x_e, e_g.to(x_e)], -1)
        if self.spec:
            x_e = torch.cat([x_e, spectral_features(batch["tgt_pair_z"], batch["tgt_pair_obs"]).to(x_e)], -1)
        if self.regime:                            # net.dir_core_regime_feats: local autocorrelation / trend consistency
            x_e = torch.cat([x_e, regime_features(batch["tgt_pair_z"], batch["tgt_pair_obs"], self.window_scale).to(x_e)], -1)
        x_l = long_state_features(batch["tgt_pair_z"], batch["tgt_pair_obs"], self.window_scale) if self.long else None
        x_o, x_e = x_o.to(dt_), x_e.to(dt_)
        x_g = None if x_g is None else x_g.to(dt_)
        x_l = None if x_l is None else x_l.to(dt_)
        if self.vsn is not None:                   # net.dir_core_vsn: even-conditioned gates of every odd input
            parts = [x_o] + [x for x in (x_g, x_l) if x is not None]
            gated = self.vsn(torch.cat(parts, -1), x_e)
            x_o = gated[..., :N_ODD]
            off = N_ODD
            if x_g is not None:
                x_g, off = gated[..., off:off + N_GAP_ODD], off + N_GAP_ODD
            if x_l is not None:
                x_l = gated[..., off:off + N_LONG]
        x_s = self.srs(batch["tgt_pair_z"], batch["tgt_pair_obs"]).to(dt_) if self.srs is not None else None

        def _cat(*xs):
            xs = [x for x in xs if x is not None]
            return torch.cat(xs, -1) if xs else None
        if self.tcd:
            ins = [x_o[..., list(ix)] for ix in (TREND_IDX, FLUCT_IDX, SHOCK_IDX)]
            extras = [_cat(x_s, x_l), None, x_g]
            h = torch.cat([br(x, x_e, xx) for br, x, xx in zip(self.branches, ins, extras)], -1)
        else:
            h = self.branches[0](x_o, x_e, _cat(x_s, x_l, x_g))
        if self.seq is not None:                   # net.dir_core_seq: odd recurrent memory block
            h = torch.cat([h, self.seq(batch["tgt_pair_z"], batch["tgt_pair_obs"]).to(dt_)], -1)
        e = x_e
        if self.xs is not None:
            if use_peers:
                if ctx_valid is None:
                    ctx_any = batch["ctx_mask"].any(-1) if "ctx_mask" in batch else batch["ctx_any"]
                    ctx_valid = batch["ctx_valid"] & ~batch["econ_excl"] & ctx_any
                h_xs, e_mkt = self.xs(batch, ctx_valid, x_o)
            else:
                # A relational network can be evaluated under mode_context("self") with no peer arrays.
                h_xs = h.new_zeros(h.size(0), self.xs.n_out)
                e_mkt = e.new_zeros(e.size(0), self.xs.n_mkt)
            h = torch.cat([h, h_xs], -1)
            e = torch.cat([e, e_mkt], -1)
        return h, e

    def forward(self, batch: Mapping[str, torch.Tensor], ctx_valid: torch.Tensor | None, logits: torch.Tensor,
                mu: torch.Tensor, sigma: torch.Tensor, *, use_peers=True):
        qf = query_basis(batch["queries"], self.query_basis, *self.basis).to(mu.dtype)
        psi = torch.cat([qf, torch.ones_like(qf[..., :1])], dim=-1) if self.add_const else qf
        log_days = None
        if self.phys:                              # net.physical_time_basis
            psi = torch.cat([psi, physical_basis(batch["queries"], batch["tgt_q"]).to(psi.dtype)], -1)
            log_days = physical_log_days(batch["queries"], batch["tgt_q"]).to(psi.dtype)
        h, e = self.features(batch, ctx_valid, use_peers=use_peers)
        if self.film_w is not None:
            # R9-12: bounded positive scale 1 + 0.5 tanh(W e) in [0.5, 1.5]; identity at W = 0
            h = h * (1.0 + 0.5 * torch.tanh(e.to(h.dtype) @ self.film_w.to(h.dtype).t()))
        raw, experts = self._score(h, e, psi, batch["queries"], log_days)
        if self.training and self.cons_on:
            self.last_cons = self._consistency(h, e, psi, batch["queries"], raw, experts, log_days)
        d_logits = None
        if self.skew is not None:
            gam = self.skew(h, e).to(mu.dtype)                                           # [B, 1] odd
            gam = gam if self.skew_gain == 1.0 else self.skew_gain * gam                 # net.dir_core_skew_gain
            if self.shash:
                # net.dir_core_skew_mode="shash_mc": the same odd zero-init score bounds the warp gamma; the
                # component logits are not moved
                if self.skew_h is not None:
                    gam = gam * (1.0 + torch.tanh(psi @ self.skew_h.to(psi.dtype))).to(gam.dtype)
                # Return the skew parameter with this call, never via shared module state.
                return raw, self.shash_bound * torch.tanh(gam / self.shash_bound)
            gam = 0.5 * torch.tanh(gam).unsqueeze(1)                                     # [B, 1, 1]
            if self.skew_h is not None:                                                  # [B, Q, 1], even in x
                gam = gam * (1.0 + torch.tanh(psi @ self.skew_h.to(psi.dtype))).unsqueeze(-1).to(gam.dtype)
            w = torch.softmax(logits, -1)
            mbar = (w * mu).sum(-1, keepdim=True)
            d_logits = gam * torch.tanh((mu - mbar) / (0.25 * sigma + 1e-6))
        return raw, d_logits

    def _score(self, h: torch.Tensor, e: torch.Tensor, psi: torch.Tensor, queries: torch.Tensor, log_days=None):
        """Bounded direction shift ``[B, Q]`` and (RADH) the per-expert unbounded scores ``[E, B, Q]`` (or None)."""
        coefs = [hd(h, e) for hd in self.heads]                                          # [B, M] each
        experts = None
        if self.n_exp > 1:
            g = torch.softmax(e @ self.exp_gate.t(), -1)                                # [B, E] (even)
            n_band = len(coefs) // self.n_exp
            per = [[(psi * coefs[i * self.n_exp + j].to(psi.dtype).unsqueeze(1)).sum(-1) for j in range(self.n_exp)]
                   for i in range(n_band)]
            experts = (per, g)
            coefs = [sum(g[:, j:j + 1] * coefs[i * self.n_exp + j] for j in range(self.n_exp)) for i in range(n_band)]
        raws = [(psi * c.to(psi.dtype).unsqueeze(1)).sum(-1) for c in coefs]           # [B, Q] each
        if self.band:
            lh = torch.log(queries[..., 1].to(psi.dtype).clamp_min(1.0))
            arg = (lh - self.log_h0) / (F.softplus(self.raw_tau) + 1e-3)
            if log_days is not None:
                arg = arg + self.w_phys.to(psi.dtype) * log_days
            alpha = torch.sigmoid(arg)
            raw = (1.0 - alpha) * raws[0] + alpha * raws[1]
            if experts is not None:
                per, g = experts
                experts = ([(1.0 - alpha) * a + alpha * b for a, b in zip(per[0], per[1])], g)
        else:
            raw = raws[0]
            if experts is not None:
                experts = (experts[0][0], experts[1])
        if self.bound > 0.0:
            raw = self.bound * torch.tanh(raw / self.bound)
        return raw, experts

    def _bounded(self, x: torch.Tensor) -> torch.Tensor:
        return self.bound * torch.tanh(x / self.bound) if self.bound > 0.0 else x

    def _blocks(self) -> list[tuple[int, int]]:
        """Column ranges of h: one per temporal branch, plus the cross-sectional part."""
        n_t = len(self.branches) + (1 if self.seq is not None else 0)
        out = [(j * self.hid, (j + 1) * self.hid) for j in range(n_t)]
        if self.xs is not None:
            out.append((n_t * self.hid, n_t * self.hid + self.xs.n_out))
        return out

    def _consistency(self, h, e, psi, queries, raw, experts, log_days=None) -> torch.Tensor:
        """train.w_branch_cons: mean squared gap of every leave-one-block-out score and every RADH expert score to the
        detached full score (stop-gradient: the full score is the teacher, the parts are pulled towards it)."""
        tgt = raw.detach()
        terms = []
        blocks = self._blocks()
        if len(blocks) > 1:
            for a, b in blocks:
                mask = torch.ones(h.shape[-1], dtype=h.dtype, device=h.device)
                mask[a:b] = 0.0
                r_b, _ = self._score(h * mask, e, psi, queries, log_days)
                terms.append(((r_b - tgt) ** 2).mean())
        if experts is not None:
            per, g = experts
            for j, s_j in enumerate(per):
                terms.append((g[:, j:j + 1].detach() * (self._bounded(s_j) - tgt) ** 2).mean())
        if not terms:
            return raw.new_zeros(())
        return torch.stack(terms).mean()

    def factor_contrastive(self, batch: Mapping[str, torch.Tensor], ctx_valid: torch.Tensor | None, *, shift: int = 5,
                           temperature: float = 0.2, economic_ids: torch.Tensor | None = None,
                           previous_batch=None, previous_rows=None) -> torch.Tensor:
        """train.w_factor_cl: InfoNCE between the cross-sectional residual representation of each target from the full
        window and from the window ending ``shift`` bars earlier (both causal); rows without peers are left out."""
        if self.xs is None:
            raise ValueError("train.w_factor_cl needs net.dir_core_xs='market_gated' in relational / placebo mode")
        lp = batch["tgt_pair_z"].shape[-1]
        if lp <= shift + SRS_PATCH:
            return batch["tgt_pair_z"].new_zeros((), dtype=self.heads[0].w_lin.dtype)
        # A disabled slot is unavailable to both aligned tensor views. Current-window
        # observations, unlike slot permissions, must never qualify the historical view.
        allowed = batch["ctx_valid"] if ctx_valid is None else ctx_valid
        if ctx_valid is None:
            ctx_any = batch["ctx_mask"].any(-1) if "ctx_mask" in batch else batch["ctx_any"]
            ctx_valid = allowed & ~batch["econ_excl"] & ctx_any
        dt_ = self.heads[0].w_lin.dtype
        reps = []
        for cut in (0, int(shift)):
            bt = batch
            eligible = ctx_valid
            if cut and previous_batch is not None:
                bt = previous_batch
                any_obs = bt["ctx_mask"].any(-1) if "ctx_mask" in bt else bt["ctx_any"]
                eligible = bt["ctx_valid"] & ~bt["econ_excl"] & any_obs
            elif cut:
                # Tensor-only callers provide aligned windows. The older view
                # cannot use the current observation mask to qualify a peer.
                bt = dict(batch)
                for k in ("tgt_pair_z", "tgt_pair_obs", "pair_z", "pair_obs"):
                    bt[k] = batch[k][..., :-cut]
                eligible = allowed & bt["pair_obs"].any(-1) & ~bt["econ_excl"]
            x_o, _ = tcd_features(bt["tgt_pair_z"], bt["tgt_pair_obs"], self.window_scale)
            h_xs, _ = self.xs(bt, eligible, x_o.to(dt_))
            reps.append(h_xs)
        if previous_rows is not None:
            reps[0] = reps[0][previous_rows]
            if economic_ids is not None:
                economic_ids = economic_ids[previous_rows]
        ok = (reps[0].abs().sum(-1) > 0) & (reps[1].abs().sum(-1) > 0)
        if int(ok.sum()) < 4:
            return reps[0].new_zeros(())
        a = F.normalize(reps[0][ok], dim=-1)
        b = F.normalize(reps[1][ok], dim=-1)
        logits = a @ b.t() / float(temperature)
        y = torch.arange(a.shape[0], device=a.device)
        if economic_ids is not None:
            ids = economic_ids[ok]
            duplicate = (ids[:, None] == ids[None, :]) & (y[:, None] != y[None, :])
            logits = logits.masked_fill(duplicate, -torch.inf)
        return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.t(), y))
