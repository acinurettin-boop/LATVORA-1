"""Opt-in multi-resolution extensions of the direction core and the scale branch (all default off).

Every block reads only bars visible at the as-of (the batch windows end at the last visible bar) and every learned
output starts at exactly 0 (zero-init weights or gates at 1), so switching a flag on keeps the parent's function.

Direction core (``models/dir_core.py``):

* ``net.session_gap_decomp`` -- the per-bar return ``f0`` is split into the gap part ``f3 = log(O_k / C_{k-1})`` (the
  overnight / session-break move) and the continuous part ``f0 - f3``.  Odd inputs: EWMA t-levels of both parts at 2
  and 8 bars.  Even inputs: the gap share of the 21-bar return energy, the share of bars that follow a session break
  (``f7 = log1p(dt / bar - 1) > log 1.5``), the bars since the last break and ``log(bar_seconds / 1 day)``.
* ``net.long_dir_state`` -- odd EWMA t-levels at 16 / 64 / 256 / 1024 bars (times ``dir_window_scale``) of the target
  window; a half-life beyond the window uses only the bars it has (the ``data.lookback`` contract is unchanged).
* ``net.physical_time_basis`` -- the query basis gains ``tanh(log(dt) / 3)`` and ``sigmoid(2 log(dt))``,
  ``dt = h * bar_seconds`` in days (the second is a smooth "crosses a session / day" indicator); with
  ``dir_horizon_band`` the band gate becomes ``sigmoid((log h - log h0) / tau + w log(dt))`` with ``w`` zero at start.
* ``net.spectral_regime_feats`` -- four EVEN spectral statistics of the last 64 standardised returns (high-frequency
  energy share, normalised spectral entropy, normalised dominant frequency, log high / low energy); they join the even
  regime inputs (gates, RankGLU, RADH) and, in the scale branch, a zero-init scale term.
* ``net.dir_core_vsn`` -- odd-equivariant variable selection: every odd input column is multiplied by
  ``2 sigmoid(W e)`` of the EVEN inputs (``W`` zero: gate 1), so noisy odd channels can be muted per regime while
  ``loc(-x_odd, x_even) = -loc(x_odd, x_even)`` still holds exactly.
* ``net.dir_core_seq`` ("none" | "gru" | "slstm") -- a small recurrent memory over the last 64 standardised returns
  (exponential-gated sLSTM with normaliser and stabiliser states, Beck et al. 2024, or a GRU), made exactly odd by
  ``0.5 (g(z) - g(-z))``; unobserved bars keep the state.  Its state is a new block of the direction features.

Cross-section (``MarketGatedXS``):

* ``net.dir_xs_stats`` -- relative cumulative returns over 5 / 21 / 63 bars, signed ranks over 5 / 21 bars and the
  5-bar residual after the target's beta on the peer mean (odd), plus the 21-bar cross-sectional dispersion (even).
* ``net.dir_xs_registers`` = R -- R learned attention sinks (value 0) in the cosine peer attention so the target need
  not attend to noisy peers (register tokens, Darcet et al. 2024; the cosine score is already QK-normalised).
* ``net.dir_xs_active_session`` -- a peer also needs an observed return on the target's last aligned bar.

Scale branch (``ScaleExtras``, added to the encoder scale term like the path-signature term):

* ``net.scale_nrm_agg`` -- learned realised measure (Neural Realized Measures): positive, mean-1 weights over the
  observed window bars from even per-bar context (recency, |z|, jump flag, local rms); ``log`` of the weighted mean
  of z^2 feeds a zero-init scale term.  Uniform weights (the start) give the plain window mean: the old aggregate is
  a member of the family.  ``train.w_nrm_kl`` adds KL(weights || uniform).
"""
from __future__ import annotations

import math
import sys

import numpy as np

import torch
import torch.nn.functional as F
from torch import nn

from ._device_math import finite_values, log_sigmoid

CLIP = 5.0
GAP_HALFLIVES = (2.0, 8.0)
LONG_HALFLIVES = (16.0, 64.0, 256.0, 1024.0)
SESSION_BREAK = math.log1p(0.5)               # f7 > log1p(0.5): the bar follows more than 1.5 bar lengths of silence
SPEC_WINDOW = 64
SEQ_WINDOW = 64
N_GAP_ODD, N_GAP_EVEN = 4, 4
N_LONG = len(LONG_HALFLIVES)
N_SPEC = 4
N_PHYS = 2
N_XS_ODD, N_XS_EVEN = 6, 1
DAY_LOG = math.log(86400.0)


def _ewma_t(z: torch.Tensor, o: torch.Tensor, hl: float) -> torch.Tensor:
    """EWMA mean * sqrt(n_eff) of the observed values (lag 0 = last bar)."""
    lp = z.shape[-1]
    lag = torch.arange(lp - 1, -1, -1, dtype=z.dtype, device=z.device)
    w = torch.pow(torch.tensor(0.5, dtype=z.dtype, device=z.device), lag / hl) * o
    sw = w.sum(-1)
    mean = (w * z).sum(-1) / sw.clamp_min(1e-6)
    n_eff = sw * sw / (w * w).sum(-1).clamp_min(1e-12)
    return mean * torch.sqrt(n_eff)


@torch.no_grad()
def session_gap_features(tgt_x: torch.Tensor, tgt_mask: torch.Tensor, tgt_q: torch.Tensor):
    """``(odd [B, 4], even [B, 4])`` of the gap / continuous return decomposition (see the module docstring)."""
    dt_ = torch.float64 if tgt_x.dtype == torch.float64 else torch.float32
    m = tgt_mask & torch.isfinite(tgt_x[..., 0]) & torch.isfinite(tgt_x[..., 3])
    o = m.to(dt_)
    ret = torch.where(m, tgt_x[..., 0].to(dt_), torch.zeros((), dtype=dt_, device=tgt_x.device))
    gap = torch.where(m, tgt_x[..., 3].to(dt_), torch.zeros((), dtype=dt_, device=tgt_x.device))
    cont = ret - gap
    lp = ret.shape[-1]
    if lp == 0:
        z = ret.new_zeros((ret.shape[0], N_GAP_ODD))
        return z, z.clone()
    odd = [_ewma_t(x, o, hl) for x in (gap, cont) for hl in GAP_HALFLIVES]
    w = min(21, lp)
    e_gap = (gap[..., -w:] ** 2).sum(-1)
    e_cont = (cont[..., -w:] ** 2).sum(-1)
    share = e_gap / (e_gap + e_cont).clamp_min(1e-8)
    brk = m & finite_values(tgt_x[..., 7].to(dt_)).gt(SESSION_BREAK)
    brk_share = brk[..., -w:].to(dt_).sum(-1) / o[..., -w:].sum(-1).clamp_min(1.0)
    idx = torch.arange(lp, device=tgt_x.device).expand_as(brk)
    last_brk = torch.where(brk, idx, torch.full_like(idx, -1)).max(-1).values
    since = torch.where(last_brk >= 0, (lp - 1 - last_brk).to(dt_), torch.full_like(share, float(lp)))
    log_bar = (16.0 * tgt_q[:, 2].to(dt_) - DAY_LOG) / 4.0
    even = torch.stack([2.0 * share - 1.0, 2.0 * brk_share - 1.0, torch.log1p(since) / 4.0, log_bar], -1)
    return torch.stack(odd, -1).clamp(-CLIP, CLIP), even.clamp(-CLIP, CLIP)


@torch.no_grad()
def long_state_features(z0: torch.Tensor, obs: torch.Tensor, window_scale: float = 1.0) -> torch.Tensor:
    """Odd ``[B, 4]`` EWMA t-levels at 16 / 64 / 256 / 1024 bars."""
    dt_ = torch.float64 if z0.dtype == torch.float64 else torch.float32
    obs = obs & torch.isfinite(z0)
    z = torch.where(obs, z0.to(dt_), torch.zeros((), dtype=dt_, device=z0.device))
    if z.shape[-1] == 0:
        return z.new_zeros((*z.shape[:-1], N_LONG))
    o = obs.to(dt_)
    return torch.stack([_ewma_t(z, o, hl * window_scale) for hl in LONG_HALFLIVES], -1).clamp(-CLIP, CLIP)


def physical_log_days(queries: torch.Tensor, tgt_q: torch.Tensor) -> torch.Tensor:
    """``log(h * bar_seconds / 1 day)`` ``[B, Q]`` (``tgt_q[:, 2] = log(bar_seconds) / 16``)."""
    lh = torch.log(queries[..., 1].clamp_min(1.0))
    return lh + (16.0 * tgt_q[:, 2:3].to(lh.dtype) - DAY_LOG)


def physical_basis(queries: torch.Tensor, tgt_q: torch.Tensor) -> torch.Tensor:
    """``[B, Q, 2]``: ``tanh(log dt / 3)`` and the smooth day-crossing indicator ``sigmoid(2 log dt)``."""
    lt = physical_log_days(queries, tgt_q)
    return torch.stack([torch.tanh(lt / 3.0), torch.sigmoid(2.0 * lt)], -1)


def _real_dft_power(z: torch.Tensor) -> torch.Tensor:
    """Non-DC rFFT power for short windows on devices without complex tensors."""
    n = z.shape[-1]
    # Only the constant basis is constructed on the host. Keep the signal
    # and both projections on device. Include Nyquist only for even n.
    phase = (2.0 * math.pi / n) * np.outer(np.arange(n), np.arange(1, n // 2 + 1))
    basis = z.new_tensor(np.concatenate((np.cos(phase), np.sin(phase)), axis=1))
    real, imag = (z @ basis).chunk(2, dim=-1)
    return real.square() + imag.square()


@torch.no_grad()
def spectral_features(z0: torch.Tensor, obs: torch.Tensor, window: int = SPEC_WINDOW) -> torch.Tensor:
    """Even ``[B, 4]`` spectral statistics of the last ``window`` returns (missing bars as 0, window demeaned)."""
    dt_ = torch.float64 if z0.dtype == torch.float64 else torch.float32
    obs = obs & torch.isfinite(z0)
    z = torch.where(obs, z0.to(dt_), torch.zeros((), dtype=dt_, device=z0.device))[..., -window:]
    o = obs[..., -window:].to(dt_)
    n = z.shape[-1]
    if n < 8:
        return z.new_zeros((*z.shape[:-1], N_SPEC))
    z = (z - (z * o).sum(-1, keepdim=True) / o.sum(-1, keepdim=True).clamp_min(1.0)) * o
    if z.device.type == "privateuseone":
        p = _real_dft_power(z)
    else:
        p = torch.fft.rfft(z, dim=-1).abs().pow(2)[..., 1:]
    k = p.shape[-1]
    tot = p.sum(-1).clamp_min(1e-10)
    pn = p / tot.unsqueeze(-1)
    hi_mask = torch.arange(1, k + 1, device=z.device) > k / 2
    # DirectML resolves float * bool to bool. Preserve the actual band power.
    hi = (p * hi_mask.to(p.dtype)).sum(-1)
    lo = (p * (~hi_mask).to(p.dtype)).sum(-1)
    ent = -(pn * pn.clamp_min(1e-12).log()).sum(-1) / math.log(k)
    dom = (pn.argmax(-1).to(dt_) + 1.0) / k
    ok = (o.sum(-1) >= 8) & (tot > 1e-9)
    out = torch.stack([2.0 * hi / tot - 1.0, 2.0 * ent - 1.0, 2.0 * dom - 1.0,
                       (torch.log(hi + 1e-6) - torch.log(lo + 1e-6)) / 2.0], -1).clamp(-CLIP, CLIP)
    return torch.where(ok.unsqueeze(-1), out, torch.zeros((), dtype=dt_, device=z.device))


class OddVSN(nn.Module):
    """``x_odd * 2 sigmoid(W e)``: even-conditioned gates of the odd columns (zero init: gate 1)."""

    def __init__(self, n_odd: int, n_even: int):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n_odd, n_even))
        self.b = nn.Parameter(torch.zeros(n_odd))

    def forward(self, x_odd: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        return x_odd * (2.0 * torch.sigmoid(e @ self.w.t() + self.b))


class _SLSTMCell(nn.Module):
    """Exponential-gated scalar-memory LSTM cell with normaliser n and stabiliser m (sLSTM, Beck et al. 2024)."""

    def __init__(self, gen: torch.Generator, n_in: int, hid: int):
        super().__init__()
        s = 1.0 / math.sqrt(hid)
        self.wx = nn.Parameter(torch.randn(4 * hid, n_in, generator=gen) * s)
        self.wh = nn.Parameter(torch.randn(4 * hid, hid, generator=gen) * s)
        b = torch.zeros(4 * hid)
        b[hid:2 * hid] = 1.0                                                   # forget bias: start with memory
        self.b = nn.Parameter(b)
        self.hid = hid

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        bsz, steps, _ = x.shape
        hid = self.hid
        h = x.new_zeros(bsz, hid)
        c = x.new_zeros(bsz, hid)
        n = x.new_zeros(bsz, hid)
        m = x.new_zeros(bsz, hid)
        pre_x = x @ self.wx.t() + self.b
        for t in range(steps):
            pre = pre_x[:, t] + h @ self.wh.t()
            i_t, f_t, z_t, o_t = pre.split(hid, -1)
            f_log = log_sigmoid(f_t)
            m_new = torch.maximum(f_log + m, i_t)
            ig = torch.exp(i_t - m_new)
            fg = torch.exp(f_log + m - m_new)
            c_new = fg * c + ig * torch.tanh(z_t)
            n_new = fg * n + ig
            h_new = torch.sigmoid(o_t) * c_new / n_new.clamp_min(1e-6)
            k = keep[:, t:t + 1]
            h, c, n, m = (torch.where(k, h_new, h), torch.where(k, c_new, c), torch.where(k, n_new, n),
                          torch.where(k, m_new, m))
        return h


class OddSequence(nn.Module):
    """``net.dir_core_seq``: odd recurrent summary ``[B, hid]`` of the last 64 standardised returns."""

    def __init__(self, gen: torch.Generator, kind: str, hid: int):
        super().__init__()
        self.kind = kind
        if kind == "slstm":
            self.cell = _SLSTMCell(gen, 2, hid)
        else:
            # nn.GRU initializes itself before the private-generator weights are copied.
            with torch.random.fork_rng(devices=[]):
                self.gru = nn.GRU(2, hid, batch_first=True)
            with torch.no_grad():
                for p in self.gru.parameters():
                    p.copy_(torch.randn(p.shape, generator=gen) / math.sqrt(hid))

    def _g(self, z: torch.Tensor, o: torch.Tensor) -> torch.Tensor:
        x = torch.stack([z, 2.0 * o - 1.0], -1)
        keep = o > 0
        if self.kind == "slstm":
            return self.cell(x, keep)
        if x.is_cuda and torch.version.hip and sys.platform == "win32":
            # MIOpen RNN backward can fail to compile its reduction on Windows.
            # Keep the original parameters, GRU reset-after convention and gap mask.
            return self._gru_steps(x, keep)
        if x.shape[1] and keep.all():
            return self.gru(x)[1][0]
        h = x.new_zeros(1, x.shape[0], self.gru.hidden_size)
        for t in range(x.shape[1]):                     # per-step so unobserved bars keep the state
            _, h_new = self.gru(x[:, t:t + 1], h)
            h = torch.where(keep[:, t].view(1, -1, 1), h_new, h)
        return h[0]

    def _gru_steps(self, x, keep):
        g = self.gru
        inputs = F.linear(x, g.weight_ih_l0, g.bias_ih_l0)
        h = x.new_zeros(x.shape[0], g.hidden_size)
        for i, inp in enumerate(inputs.unbind(1)):
            ir, iz, inn = inp.chunk(3, -1)
            hr, hz, hn = F.linear(h, g.weight_hh_l0, g.bias_hh_l0).chunk(3, -1)
            reset = torch.sigmoid(ir + hr)
            update = torch.sigmoid(iz + hz)
            candidate = torch.tanh(inn + reset * hn)
            h = torch.where(keep[:, i:i+1], candidate + update * (h - candidate), h)
        return h

    def forward(self, z0: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        dt_ = next(self.parameters()).dtype
        obs = obs & torch.isfinite(z0)
        z = torch.where(obs, z0.to(dt_), torch.zeros((), dtype=dt_, device=z0.device))[..., -SEQ_WINDOW:]
        o = obs[..., -SEQ_WINDOW:].to(dt_)
        z = z.clamp(-CLIP, CLIP)
        both = self._g(torch.cat([z, -z], 0), torch.cat([o, o], 0))
        pos, neg = both.chunk(2, 0)
        return 0.5 * (pos - neg)


@torch.no_grad()
def xs_direction_stats(tgt_z: torch.Tensor, tgt_o: torch.Tensor, pair_z: torch.Tensor, pair_o: torch.Tensor,
                       peer: torch.Tensor, window_scale: float = 1.0):
    """``(odd [B, 6], even [B, 1])``: relative 5 / 21 / 63-bar returns, signed ranks over 5 / 21 bars and the 5-bar
    beta residual against the peer mean (odd); 21-bar cross-sectional dispersion (even).  Peers per ``peer [B, N]``."""
    dt_ = torch.float64 if tgt_z.dtype == torch.float64 else torch.float32
    lp = tgt_z.shape[-1]
    to = tgt_o & torch.isfinite(tgt_z)
    po = pair_o & torch.isfinite(pair_z) & peer.unsqueeze(-1)
    tz = torch.where(to, tgt_z.to(dt_), torch.zeros((), dtype=dt_, device=tgt_z.device))
    pz = torch.where(po, pair_z.to(dt_), torch.zeros((), dtype=dt_, device=tgt_z.device))
    pw = peer.to(dt_)
    n = pw.sum(1).clamp_min(1.0)
    wins = [min(max(1, round(w * window_scale)), lp) for w in (5, 21, 63)]
    odd, cum = [], {}
    for w in wins:
        t_c = tz[..., -w:].sum(-1) / math.sqrt(w)
        p_c = pz[..., -w:].sum(-1) / math.sqrt(w)                                  # [B, N]
        cum[w] = (t_c, p_c)
        odd.append(t_c - (p_c * pw).sum(1) / n)
    for w in wins[:2]:
        t_c, p_c = cum[w]
        diff = torch.sign(t_c.unsqueeze(1) - p_c) * pw
        odd.append(diff.sum(1) / n)
    w63 = wins[2]
    pm = pz[..., -w63:].sum(1) / po[..., -w63:].to(dt_).sum(1).clamp_min(1.0)         # [B, w] peer-mean series
    tw, ow = tz[..., -w63:], to[..., -w63:].to(dt_)
    beta = (tw * pm * ow).sum(-1) / (pm * pm * ow).sum(-1).clamp_min(1e-6)
    w5 = wins[0]
    res = ((tw - beta.unsqueeze(-1) * pm) * ow)[..., -w5:].sum(-1) / math.sqrt(w5)
    odd.append(res)
    _, p21 = cum[wins[1]]
    mean21 = (p21 * pw).sum(1, keepdim=True) / n.unsqueeze(-1)
    disp = torch.sqrt((((p21 - mean21) * pw) ** 2).sum(1) / n + 1e-8)
    return torch.stack(odd, -1).clamp(-CLIP, CLIP), torch.log(disp).clamp(-CLIP, CLIP).unsqueeze(-1)


class ScaleExtras(nn.Module):
    """``net.scale_nrm_agg`` / ``net.spectral_regime_feats`` scale term ``[B, Q]`` (zero-init, like the path-signature
    term: ``base + slope * (1 - h^-1/2)``)."""

    def __init__(self, nrm: bool, spectral: bool):
        super().__init__()
        self.nrm = bool(nrm)
        self.spectral = bool(spectral)
        n_f = (1 if self.nrm else 0) + (N_SPEC if self.spectral else 0)
        self.weight = nn.Parameter(torch.zeros(n_f, 2))
        if self.nrm:
            self.score = nn.Parameter(torch.zeros(4))                              # per-bar score weights (0: uniform)
        self.kl_on = False                     # set by the trainer when train.w_nrm_kl > 0
        self.last_kl: torch.Tensor | None = None  # graph tensor: kept only while kl_on, cleared after use (deepcopy)

    def nrm_log_rv(self, x: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        dt_ = torch.float64 if self.weight.dtype == torch.float64 else torch.float32
        obs = obs & torch.isfinite(x)
        z = torch.where(obs, x.to(dt_), torch.zeros((), dtype=dt_, device=x.device))[..., -SPEC_WINDOW:]
        o = obs[..., -SPEC_WINDOW:]
        lp = z.shape[-1]
        if lp == 0 or z.shape[0] == 0:
            self.last_kl = None  # no window contributes to the regularizer
            return z.new_zeros(z.shape[:-1])
        az = z.abs().clamp(max=CLIP)
        rec = torch.linspace(-1.0, 1.0, lp, dtype=dt_, device=x.device).expand_as(z) if lp > 1 else torch.zeros_like(z)
        # Centered +/-2 within the observed history. No value after the issue time enters this window.
        loc = F.avg_pool1d((z * z).unsqueeze(1), 5, 1, 2, count_include_pad=False).squeeze(1).clamp_min(1e-8).sqrt()
        feats = torch.stack([rec, az - 0.8, (az > 3.0).to(dt_), loc.clamp(max=CLIP) - 1.0], -1)
        # Accumulate four features in the working dtype, including under autocast.
        s = (feats * self.score.to(dt_)).sum(-1)
        s = torch.where(o, s, torch.full_like(s, torch.finfo(dt_).min))
        n = o.to(dt_).sum(-1, keepdim=True)
        a = torch.softmax(s, -1) * o.to(dt_)
        a = a / a.sum(-1, keepdim=True).clamp_min(torch.finfo(dt_).tiny)               # sums to 1 over observed bars
        rv = (a * z * z).sum(-1)
        w = a * n                                                                    # mean-1 weights
        kl = (a * torch.log((w).clamp_min(1e-12)) * o.to(dt_)).sum(-1)               # KL(a || uniform)
        has = n.squeeze(-1) >= 2
        if self.kl_on:
            self.last_kl = torch.where(has, kl, torch.zeros_like(kl)).mean()
        return torch.where(has, torch.log(rv + 1e-4).clamp(-CLIP, CLIP), torch.zeros_like(rv))

    def forward(self, tgt_x: torch.Tensor, tgt_mask: torch.Tensor, horizons: torch.Tensor) -> torch.Tensor:
        feats = []
        ret = tgt_x[..., 0]
        if self.nrm:
            feats.append(self.nrm_log_rv(ret, tgt_mask).unsqueeze(-1))
        if self.spectral:
            feats.append(spectral_features(ret, tgt_mask).to(self.weight.dtype))
        f = torch.cat(feats, -1).to(self.weight.dtype)
        base, slope = (f @ self.weight).unbind(-1)
        return base[:, None] + slope[:, None] * (1.0 - horizons.clamp_min(1).rsqrt())


class ReturnDrift(torch.nn.Module):
    """``net.return_drift_term``: a structural location term in z units from a drift in LOG-RETURN units.

    With ``eff`` = the (detached) effective scale of the query (~ sigma_bar * sqrt(h)), a per-bar log-return drift
    ``m`` and Ito's volatility drag give ``E[z] += (a * ref * h - b * eff^2) / eff``: a constant return drift is a
    larger z drift for a quieter asset and a smaller one for a noisier asset, and the drag ``-sigma^2 h / 2`` lowers
    the median log return of a noisy asset.  A scale-free network does not see the absolute volatility level, so it
    cannot form this term itself (probe: -sigma alone ranks P(up) at a cross-sectional AUC of 0.51-0.53 on
    both daily folds and hourly, the trained mean at 0.49-0.51).  ``a`` is dimensionless (drift per bar at the
    reference per-bar volatility ``ref``, a buffer fixed from the first training batch) and ``b`` both start at 0
    (zero output at start; a start at Ito's 0.5 regressed pooled AUC and Brier on the 2020-2021 fold, where noisy
    assets rallied: ````).  The per-bar volatility is kept within [ref / 4, 4 ref] and the term is soft-capped at 0.5 z (an
    unbounded first version shifted a data-jump row by -46 z and a T-bill ETF by +0.55 z).  Rows with no scale
    (unobserved targets) and every row before ``ref`` is fixed get no term."""

    def __init__(self):
        super().__init__()
        self.a = torch.nn.Parameter(torch.zeros(()))
        self.b = torch.nn.Parameter(torch.zeros(()))
        self.register_buffer("ref", torch.zeros(()))
        self._ready = False

    RATIO = 4.0
    BOUND = 0.5

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        # The Python cache belongs to the old state. A restored zero reference
        # must still learn from its first usable training batch.
        self._ready = False

    def forward(self, scale: torch.Tensor, scale_mult: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        dt = scale.dtype
        h = h.to(dt)
        valid_h = torch.isfinite(h) & (h > 0)
        h = torch.where(valid_h, h.clamp_min(1.0), 1.)
        eff = (scale * scale_mult.to(dt)).detach()
        ok = valid_h & torch.isfinite(eff) & (eff > 0) & (scale > 0)
        if self.training and not self._ready:
            if float(self.ref) == 0.0:
                per_bar = (scale.detach() / h.sqrt())[ok]
                if per_bar.numel():
                    self.ref.fill_(float(per_bar.float().median()))
            self._ready = float(self.ref) > 0.0
        return self.project(eff, h, ok, self.ref.to(dt), self.a.to(dt), self.b.to(dt))

    @classmethod
    def project(cls, eff, h, ok, ref, a, b):
        """The same drift for live inference and frozen-base candidate scales."""
        ok = ok & (ref > 0)                  # no term before the reference volatility is fixed
        root = h.sqrt()
        # per-bar volatility kept within [ref / 4, 4 ref]: a near-zero-volatility series (a T-bill ETF) or a data jump
        # (a 90-sigma bar) does not turn the drift / drag into an unbounded z shift; the sum is soft-capped at BOUND
        vol = torch.minimum(torch.maximum(eff / root, ref / cls.RATIO), ref * cls.RATIO)
        vol = torch.where(ok, vol, torch.ones_like(vol))
        raw = a * root * (ref / vol) - b * root * vol
        delta = cls.BOUND * torch.tanh(raw / cls.BOUND)
        return torch.where(ok, delta, torch.zeros_like(delta))


LAG_H = (1, 2, 4, 8, 16, 32, 64, 128, 256)   # horizon grid (bars) of ``net.dir_lag_prior``; log2-linear in between
LAG_BOUND = 0.3
# The fits regress the SIGN of the outcome (E[sign] = P(up) - P(down)) and turn it into a z location shift with the
# slope of a unit law at 0: P(up) ~ 1/2 + delta / sqrt(2 pi), so delta = sqrt(pi / 2) E[sign].  A z (Pearson) fit
# is driven by the large moves, which continue intraday, and hid the reversal of the sign: hourly crypto, fitted on
# 2021-01..2023-06, own + market last bar: next-bar AUC 2024H1 / H2 0.491 / 0.495 (z fit) vs 0.527 / 0.536 (sign fit).
SIGN_TO_Z = math.sqrt(math.pi / 2.0)


def lag_features(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``[B, 3]`` odd lag features of the target window (``tgt_x[..., 0]``, the standardised returns; last = bar k):
    the last bar, the sum of the 5 bars before it / sqrt 5, the sum of the 18 bars before those / sqrt 18, each
    through tanh (a small move carries the sign information, a large one would dominate a linear fit; unobserved bars
    are 0)."""
    r = torch.where(mask & torch.isfinite(x), x, torch.zeros_like(x))
    n = r.shape[1]
    f1 = r[:, -1]
    f2 = r[:, max(n - 6, 0):n - 1].sum(1) / math.sqrt(5.0)
    f3 = r[:, max(n - 24, 0):max(n - 6, 0)].sum(1) / math.sqrt(18.0)
    return torch.tanh(torch.stack([f1, f2, f3], -1))


def _fit_sign_prior(prep, sids, start_ns, end_ns, label_cfg, features, dim, ridge, prior_rows,
                    *, min_k=0, immediate=False):
    """Ridge on valid, strictly pre-cutoff outcomes at visible close anchors."""
    from ..labels import valid_label_spans
    from ..sampler import last_visible_mask

    shape = (2, len(LAG_H), dim)
    xtx, xty = np.zeros((*shape, dim)), np.zeros(shape)
    for sid in sids:
        ps = prep.streams.get(sid)
        if ps is None:
            continue
        # The prepared store extends through validation. Even the minimum
        # history check must depend on the training prefix alone.
        stop = int(np.searchsorted(ps.available, end_ns, side="left"))
        if stop < 30:
            continue
        available = ps.available[:stop]
        vol = ps.vol[:stop]
        eligible = (ps.obs[:stop] & (available >= start_ns) & last_visible_mask(available)
                    & np.isfinite(vol) & (vol > 0) & np.isfinite(ps.logc[:stop]))
        eligible[:min_k] = False
        eligible[-1] = False
        anchors = np.flatnonzero(eligible)
        if not anchors.size:
            continue
        f = features(sid, ps, stop, anchors)
        finite = np.isfinite(f).all(axis=1)
        for d in range(1 if immediate else 2):
            for g, h in enumerate(LAG_H[:1] if immediate else LAG_H):
                span = d + h
                n = np.searchsorted(anchors, stop - span)
                if not n:
                    continue
                starts = anchors[:n]
                ends = starts + span
                ok = finite[:n] & ps.obs[ends] & np.isfinite(ps.logc[ends]) & np.isfinite(ps.logc[starts + d])
                if label_cfg is not None:
                    ok &= valid_label_spans(ps.close_time[ends], ps.close_time[starts], span,
                                            label_cfg, ps.bar_seconds)
                if not ok.any():
                    continue
                x = f[:n][ok]
                y = np.sign(ps.logc[ends[ok]] - ps.logc[starts[ok] + d])
                xtx[d, g] += x.T @ x
                xty[d, g] += x.T @ y

    coef = np.zeros(shape)
    for d in (0, 1):
        # Relative ridge is scaled to average feature energy. The additive prior_rows is absolute.
        n = np.trace(xtx[d], axis1=1, axis2=2) / dim
        fitted = np.flatnonzero(n > 0)
        for g in fitted:
            coef[d, g] = np.linalg.solve(xtx[d, g] + (ridge * n[g] + prior_rows) * np.eye(dim), xty[d, g])
        if fitted.size and not immediate:
            for g in np.flatnonzero(n <= 0):
                coef[d, g] = coef[d, fitted[np.argmin(np.abs(fitted - g))]]
    return np.clip(SIGN_TO_Z * coef, -LAG_BOUND, LAG_BOUND)


def fit_lag_prior(prep, sids, start_ns: int, end_ns: int, *, ridge: float = 0.02, prior_rows: float = 200.0,
                  label_cfg=None, lookback=24, immediate=False) -> np.ndarray:
    """Fit the same masked 1/5/18-bar features that lag_features sees at inference."""
    def features(sid, ps, stop, k):
        # One non-finite return must not poison every subsequent prefix sum.
        raw = ps.X[:stop, 0].astype(np.float64)
        x = np.where(ps.obs[:stop] & np.isfinite(raw), raw, 0.0)
        c = np.concatenate([[0.0], np.cumsum(x)])
        # The short-window torch slices keep their original denominators.
        five = (c[k] - c[k - min(5, lookback - 1)]) / math.sqrt(5.)
        older = (c[k - min(5, lookback - 1)] - c[k - min(23, lookback - 1)]) / math.sqrt(18.)
        return np.tanh(np.column_stack((x[k], five, older)))

    return _fit_sign_prior(prep, sids, start_ns, end_ns, label_cfg, features, 3, ridge, prior_rows,
                           min_k=23, immediate=immediate)


def _prior_shift(coef, f, queries):
    """Interpolate direction coefficients in log horizon without changing the buffer layout."""
    d = queries[..., 0].clamp(0, 1).round().long()
    u = torch.log2(queries[..., 1].float().clamp_min(1.0)).clamp(0, len(LAG_H) - 1)
    lo = u.floor().long().clamp(max=len(LAG_H) - 2)
    w = (u - lo.float()).unsqueeze(-1)
    c = coef.float()
    cq = c[d, lo] * (1 - w) + c[d, lo + 1] * w
    return (cq * f.unsqueeze(1)).sum(-1).clamp(-LAG_BOUND, LAG_BOUND)


class LagPrior(torch.nn.Module):
    """``net.dir_lag_prior``: a location term ``coef(d, h) . lag_features`` (z units, bounded at +-0.3) with
    coefficients fitted in closed form on ALL training bars by :func:`fit_lag_prior` (the trainer sets the buffer
    before the first step), not learned by gradient: a short-horizon reversal / continuation of correlation ~0.05
    needs far more rows than a short training budget sees (hourly probe: -r1 ranks the next bar at AUC
    0.52-0.55 in every half-year 2021-2025).  An unfitted (zero) buffer adds nothing."""

    def __init__(self):
        super().__init__()
        self.register_buffer("coef", torch.zeros(2, len(LAG_H), 3))

    def forward(self, tgt_x: torch.Tensor, tgt_mask: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        f = lag_features(tgt_x[..., 0].float(), tgt_mask)                        # [B, 3]
        return _prior_shift(self.coef, f, queries)


def fit_xs_reversal(prep, panel, data_cfg, label_cfg, start_ns, end_ns, *,
                    ridge: float = 0.02, prior_rows: float = 200.0) -> np.ndarray:
    """Use the sampler's exact as-of market, economic exclusions, freshness and minimum peer count."""
    from dataclasses import replace
    from ..sampler import xs_rows

    # Avoid computing unrelated statistics for every close in the training set.
    ret_cfg = replace(data_cfg, xs_stat_names=("ret",))

    def features(sid, ps, stop, k):
        market = np.empty(len(k), dtype=np.float64)
        for start in range(0, len(k), 32768):
            chunk = k[start:start + 32768]
            items = [(sid, j, ps.available[j]) for j in chunk]
            values, _, _ = xs_rows(prep, panel, ret_cfg, items)
            market[start:start + len(chunk)] = values[:, 0]
        # Match XsReversal.forward before tanh, including +/-inf. A missing
        # peer observation leaves the target feature usable and vice versa.
        raw = np.column_stack((ps.X[k, 0], market))
        return np.tanh(np.where(np.isfinite(raw), raw, 0.))

    return _fit_sign_prior(prep, panel.target_streams, start_ns, end_ns, label_cfg, features, 2, ridge, prior_rows)


class XsReversal(torch.nn.Module):
    """``net.dir_xs_reversal`` (REL): a location term ``coef(d, h) . [own f0_k, xs ret]`` (z units, bounded at +-0.3)
    with coefficients fitted in closed form on all training bars by :func:`fit_xs_reversal`.  The hourly probe of
    Probes found the consistent intraday sign information at the market level (equal-weight index reversal, AUC
    0.52-0.55 every half-year 2021-2025) and in relative returns (0.51-0.54), not in an asset's own lag (autocorrelation
    ~ -0.02); the REL head has the ``ret`` statistic but a short budget cannot learn a ~0.05 effect by gradient.
    ``col`` = the column of ``ret`` in ``xs_stat``; an unfitted (zero) buffer adds nothing."""

    def __init__(self, col: int):
        super().__init__()
        self.col = int(col)
        self.register_buffer("coef", torch.zeros(2, len(LAG_H), 2))

    def forward(self, tgt_x, tgt_mask, xs_stat, queries, *, xs_n=None, min_peers=1) -> torch.Tensor:
        own = tgt_x[:, -1, 0].float()
        own = torch.where(tgt_mask[:, -1] & torch.isfinite(own), own, 0.)
        mkt = xs_stat[:, self.col].float()
        # Match xs_rows: unavailable peers contribute zero, the own term remains valid.
        valid = torch.isfinite(mkt)
        if xs_n is not None:
            valid = valid & torch.isfinite(xs_n) & (xs_n >= min_peers)
        mkt = torch.where(valid, mkt, 0.)
        f = torch.tanh(torch.stack([own, mkt], -1))
        return _prior_shift(self.coef, f, queries)
