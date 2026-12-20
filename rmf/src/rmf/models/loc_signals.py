"""Relative location signals (L22): an explicit, signed, low-capacity location path.

With ``net.loc_mode="structured"`` the mixture mean is ``bounded(drift * sqrt(h) + shifts)`` -- one learned scalar and the
explicit shifts.  A constant drift has one sign for every target at every time; this module adds a shift whose sign follows
the data: the target's recent return RELATIVE to the mean recent return of its asset-class peers (cross-sectional
short-term reversal / momentum).  The date-common part of the return is removed by construction, so the path cannot carry a
market-direction bet, and it has no intercept: without a signal it contributes exactly 0.

Signals (pure functions of the batch, no parameters; :func:`relative_signals`).  They read only the anchor-aligned pair
arrays of the sampler (``sampler.py`` module docstring), whose position ``i`` (``0 .. Lp-1``) is the target's bar
``k - Lp + 1 + i`` (``k`` = the target's last bar visible at the as-of):

* ``tgt_pair_z / tgt_pair_obs [B, Lp]``: the target's standardised return (feature 0) of that bar -- bars ``<= k``, all
  visible at the as-of;
* ``pair_z / pair_obs [B, Nc, Lp]``: per context, the sum of its standardised returns over its bars with close in
  ``(close of target bar k-Lp+i, close of target bar k-Lp+1+i]`` and ``available <= as-of`` (the donor as-of under
  placebo) -- nothing that closed after the target's bar ``k`` (those are the ``fresh_*`` keys, not read here) and nothing
  that was not yet available;
* ``tgt_cat / ctx_cat [..., 0]``: the asset-class code (``ids.CATEGORY_FIELDS[0]``; 0 = UNKNOWN; the sampler writes 0 into
  every invalid context slot).

For every window ``w`` of ``REL_WINDOWS`` (bars; a window longer than ``Lp = data.pair_window`` is inactive, its signal 0):

    own_w    = sum of the target's observed values at the last w positions / sqrt(number observed)
               (masked unless at least ``rel_min_obs(w) = ceil(w / 2)`` are observed)
    peer_w,j = the same quantity of context j, for the PEERS of the target: contexts that are valid under the single
               context mask of the forward pass, carry the target's asset-class code and whose class is known (code > 0)
    rel_w    = clip(own_w - mean_j peer_w,j, +-REL_CLIP)     if own_w is unmasked and at least ``REL_MIN_PEERS`` peers are
               unmasked for this window, else exactly 0

Location contribution (:class:`LocSignals`): ``loc_rel[B,Q] = sum_w beta_w(d, h) * rel_w`` with ``beta_w(d, h) =
weight[w, :] . psi(d, h)``; ``psi`` = the query basis selected by ``net.query_basis`` (the Fourier basis has no constant
column, so one is appended; the term-structure basis has its own).  ``weight`` (``len(REL_WINDOWS) x M``, zero-initialised)
is the only parameter, so the network starts exactly at the network without the element.  The caller adds ``loc_rel`` to
the structured location before the soft bound, like the cross channel's ``loc_shift``.

Nothing here depends on N, on the order of the contexts or on an instrument identity; in ``self`` (and ``pooled``) mode the
module is never called, so no context array is read and the contribution is exactly absent.

``net.loc_signals="relative_v2"``: the peers must ALSO share the target's calendar id
(``ids.CATEGORY_FIELDS[2]``, known, > 0) -- the asset class alone pools BIST and US equities (both ``equity``), whose
sessions do not overlap, so the "same-market" peer mean of ``"relative"`` was not one.  Everything else is identical
(same windows, rules, parameter); ``"relative"`` is unchanged.

L25 ``net.loc_own=true`` (:class:`OwnSignals`, independent of ``net.loc_signals``; needs ``loc_mode="structured"``): the
time-series counterpart for every mode -- the same windows of the target's OWN standardised returns, without the peer
mean, as a zero-initialised horizon-dependent shift.  It reads the target block only.  Deliberately NOT included: the
target's deviation from its own long-run mean (that re-introduces a per-instrument drift, the illusion of
```` section 4f).  ``net.loc_own_obs=true`` (G13, needs ``net.loc_own``) adds the zero-initialised
missing-window term of :class:`OwnSignals`.

L31 ``net.loc_funding=true`` (:class:`FundingSignals`; needs ``loc_mode="structured"`` and ``feature.funding_table``): the
target's realised funding-rate state (``features.py``, the LAST ``S_FUND`` columns of ``tgt_q``: the latest 8h-equivalent
rate, its 3 d and 30 d event EWMAs in bps, presence) as a zero-initialised horizon-dependent shift

    u_j[b]     = tgt_q[b, n_q - 4 + j] / FUNDING_U_SCALE_BPS * tgt_q[b, n_q - 1]      (j = 0, 1, 2)
    loc[b, q] += sum_j beta_j(d_q, h_q) * u_j[b],   beta_j = fund_weight[j, :] . psi(d, h)

It reads the target block only (every mode).  No intercept: a target without a present funding event contributes 0.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Mapping

import torch
from torch import nn

if TYPE_CHECKING:  # pragma: no cover
    from .net import NetConfig

from .fourier import HEAD_FOURIER, TERMSTRUCT_HALFLIVES, basis_settings, query_basis, query_basis_dim

LOC_SIGNALS = ("none", "relative", "relative_v2", "relative_v3_beta")   # net.loc_signals (v2 = same class & calendar; v3_beta = beta-shrunk)
REL_WINDOWS = (1, 5, 21, 63)                 # bars; constants of the signal version "relative-v1" (not per-run settings)
REL_CLIP = 5.0                               # bound of a relative signal (own / peer sums are ~ unit-variance z-sums)
REL_MIN_PEERS = 2                            # fewer unmasked same-class peers -> the relative signal is 0
REL_BETA_SHRINKAGE = 10.0                    # ridge penalty towards beta = 1.0 over causal pair_window
REL_BETA_MIN_OBS = 5                         # minimum jointly observed bars in pair_window before beta departs from 1.0
REL_BETA_BOUNDS = (0.25, 2.50)               # causal beta clamp bounds
CLASS_COL = 0                                # column of the asset class in tgt_cat / ctx_cat (ids.CATEGORY_FIELDS[0])
CALENDAR_COL = 2                             # column of the calendar id (ids.CATEGORY_FIELDS[2]); "relative_v2" peers
LOC_SIGNALS_NEED = frozenset({"pair_z", "pair_obs", "ctx_cat"})     # context arrays read (besides the validity bits)
N_FUND_RATES = 3                             # L31: rate columns of the funding state (latest, 3 d EWMA, 30 d EWMA)
FUNDING_U_SCALE_BPS = 10.0                   # L31: fixed standardiser of the rates (bps per 8 h; pre-2025 RMS ~6 bps)


def rel_min_obs(window: int) -> int:
    """Observed values a window needs before its sum is used: ``ceil(window / 2)``."""
    return (int(window) + 1) // 2


def n_psi(basis: str, halflives=TERMSTRUCT_HALFLIVES, n_fourier: int = HEAD_FOURIER) -> int:
    """Columns of ``psi(d, h)``: the query basis (under ``net.termstruct_halflives`` / ``net.query_fourier``; the defaults
    are the pilot basis) plus a constant column when the basis has none (``"fourier"``)."""
    return query_basis_dim(basis, halflives, n_fourier) + (1 if basis == "fourier" else 0)


_REL_NEED_CACHE: dict[tuple[tuple[int, ...], torch.device, torch.dtype], torch.Tensor] = {}
_OWN_ACTIVE_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def _rel_need_tensor(windows: tuple[int, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (windows, device, dtype)
    t = _REL_NEED_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            t = torch.tensor([float(rel_min_obs(w)) for w in windows], dtype=dtype, device=device)
        if len(_REL_NEED_CACHE) < 64:
            _REL_NEED_CACHE[key] = t
    return t


@torch.no_grad()
def relative_signals(batch: Mapping[str, torch.Tensor], valid: torch.Tensor, by_calendar: bool = False,
                     beta_neutral: bool = False):
    """``(rel [B,W], ok [B,W] bool, n_peers [B] int32)`` for ``W = len(REL_WINDOWS)`` (module docstring).

    ``valid [B,Nc]``: the single context mask of the forward pass.  ``rel`` is exactly 0 where ``ok`` is False;
    ``n_peers`` counts the valid same-class contexts (before the per-window observation rule).  Unobserved pair entries
    and the entries of contexts that are not peers may hold anything; they never enter a sum."""
    pair_z, pair_obs = batch["pair_z"], batch["pair_obs"]
    b, nc, lp = pair_z.shape
    dt_ = pair_z.dtype
    zero = torch.zeros((), dtype=dt_, device=pair_z.device)
    cls_t = batch["tgt_cat"][:, CLASS_COL]
    peer = valid & (batch["ctx_cat"][..., CLASS_COL] == cls_t.unsqueeze(1)) & (cls_t > 0).unsqueeze(1)
    if by_calendar or beta_neutral:              # "relative_v2" / "relative_v3_beta": the same market too
        cal_t = batch["tgt_cat"][:, CALENDAR_COL]
        peer = peer & (batch["ctx_cat"][..., CALENDAR_COL] == cal_t.unsqueeze(1)) & (cal_t > 0).unsqueeze(1)
    obs_c = pair_obs & peer.unsqueeze(-1)
    zc, oc = torch.where(obs_c, pair_z, zero), obs_c.to(dt_)
    obs_t = batch["tgt_pair_obs"]
    zt, ot = torch.where(obs_t, batch["tgt_pair_z"].to(dt_), zero), obs_t.to(dt_)
    beta = None
    if beta_neutral:
        peer_cnt_bar = oc.sum(1)                                                    # [B, Lp]
        mkt_ok_bar = (peer_cnt_bar >= float(REL_MIN_PEERS)) & obs_t
        mkt_bar = torch.where(mkt_ok_bar, zc.sum(1) / peer_cnt_bar.clamp_min(1.0), zero)
        t_bar = torch.where(mkt_ok_bar, zt, zero)
        n_joint = mkt_ok_bar.to(dt_).sum(-1)                                        # [B]
        cov_tm = (t_bar * mkt_bar).sum(-1)
        var_m = (mkt_bar * mkt_bar).sum(-1)
        raw_beta = ((cov_tm + REL_BETA_SHRINKAGE) / (var_m + REL_BETA_SHRINKAGE)).clamp(*REL_BETA_BOUNDS)
        beta = torch.where(n_joint >= float(REL_BETA_MIN_OBS), raw_beta, torch.ones_like(raw_beta))
    active_w = tuple(w for w in REL_WINDOWS if w <= lp)
    n_win = len(REL_WINDOWS)
    if not active_w:
        return (torch.zeros(b, n_win, dtype=dt_, device=pair_z.device),
                torch.zeros(b, n_win, dtype=torch.bool, device=pair_z.device),
                peer.sum(1).to(torch.int32))
    n_t = torch.stack([ot[:, lp - w:].sum(-1) for w in active_w], dim=-1)
    sum_t = torch.stack([zt[:, lp - w:].sum(-1) for w in active_w], dim=-1)
    n_c = torch.stack([oc[..., lp - w:].sum(-1) for w in active_w], dim=-1)         # [B,Nc,Wa]
    sum_c = torch.stack([zc[..., lp - w:].sum(-1) for w in active_w], dim=-1)
    need = _rel_need_tensor(active_w, pair_z.device, dt_)
    own = sum_t / torch.sqrt(n_t.clamp_min(1.0))
    ok_c = n_c >= need
    val_c = torch.where(ok_c, sum_c / torch.sqrt(n_c.clamp_min(1.0)), zero)
    n_p = ok_c.sum(1)
    mean = val_c.sum(1) / n_p.clamp_min(1).to(dt_)
    if beta is not None:
        mean = beta.unsqueeze(-1) * mean
    ok_a = (n_t >= need) & (n_p >= REL_MIN_PEERS)
    rel_a = torch.where(ok_a, (own - mean).clamp(-REL_CLIP, REL_CLIP), zero)
    if len(active_w) < n_win:
        pad = n_win - len(active_w)
        rel_a = torch.cat([rel_a, torch.zeros(b, pad, dtype=dt_, device=pair_z.device)], dim=-1)
        ok_a = torch.cat([ok_a, torch.zeros(b, pad, dtype=torch.bool, device=pair_z.device)], dim=-1)
    return rel_a, ok_a, peer.sum(1).to(torch.int32)


@torch.no_grad()
def own_signals(batch: Mapping[str, torch.Tensor]):
    """L25 ``(own [B,W], ok [B,W] bool)``: the target's OWN standardised return sums ``own_w`` of :func:`relative_signals`
    (same windows, same observation rule, clipped to ``+-REL_CLIP``), without any peer.  Reads only ``tgt_pair_z`` /
    ``tgt_pair_obs`` (bars ``<= k``, visible at the as-of), so it exists in every mode, ``self`` included.  Unlike
    ``rel_w`` it keeps the date-common part: a positive coefficient is time-series momentum, a negative one reversal,
    and the sign of the shift follows the target's own recent path, never a constant."""
    zt0, obs_t = batch["tgt_pair_z"], batch["tgt_pair_obs"]
    b, lp = zt0.shape
    dt_ = zt0.dtype
    zero = torch.zeros((), dtype=dt_, device=zt0.device)
    zt, ot = torch.where(obs_t, zt0, zero), obs_t.to(dt_)
    active_w = tuple(w for w in REL_WINDOWS if w <= lp)
    n_win = len(REL_WINDOWS)
    if not active_w:
        return (torch.zeros(b, n_win, dtype=dt_, device=zt0.device),
                torch.zeros(b, n_win, dtype=torch.bool, device=zt0.device))
    n_t = torch.stack([ot[:, lp - w:].sum(-1) for w in active_w], dim=-1)
    sum_t = torch.stack([zt[:, lp - w:].sum(-1) for w in active_w], dim=-1)
    need = _rel_need_tensor(active_w, zt0.device, dt_)
    ok_a = n_t >= need
    own_a = sum_t / torch.sqrt(n_t.clamp_min(1.0))
    out_a = torch.where(ok_a, own_a.clamp(-REL_CLIP, REL_CLIP), zero)
    if len(active_w) < n_win:
        pad = n_win - len(active_w)
        out_a = torch.cat([out_a, torch.zeros(b, pad, dtype=dt_, device=zt0.device)], dim=-1)
        ok_a = torch.cat([ok_a, torch.zeros(b, pad, dtype=torch.bool, device=zt0.device)], dim=-1)
    return out_a, ok_a


@torch.no_grad()
def own_missing(batch: Mapping[str, torch.Tensor], ok: torch.Tensor) -> torch.Tensor:
    """G13 ``miss [B,W]`` (``net.loc_own_obs``): ``1`` where window ``w`` of :func:`own_signals` is ACTIVE (``w <=
    data.pair_window``) but not observed (``ok`` False: fewer than ``rel_min_obs(w)`` observed returns), else ``0``.  An
    inactive window is 0 for every row (it carries no information about the row, and a column that is 1 everywhere would
    be an intercept)."""
    lp = batch["tgt_pair_z"].shape[1]
    key = (lp, ok.device)
    active = _OWN_ACTIVE_CACHE.get(key)
    if active is None:
        with torch.inference_mode(False), torch.no_grad():
            active = torch.tensor([w <= lp for w in REL_WINDOWS], dtype=torch.bool, device=ok.device)
        if len(_OWN_ACTIVE_CACHE) < 64:
            _OWN_ACTIVE_CACHE[key] = active
    return (active.unsqueeze(0) & ~ok).to(batch["tgt_pair_z"].dtype)


class HybridLocation(nn.Module):
    """Zero-initialised signed readout from the Hybrid fusion state and query basis."""

    def __init__(self, cfg: "NetConfig"):
        super().__init__()
        self.query_basis = cfg.query_basis
        self.basis = basis_settings(cfg)
        hb = float(getattr(cfg, "hybrid_loc_bound", 0.0))
        self.bound = hb if hb > 0.0 else float(cfg.mu_bound)
        self.weight = nn.Parameter(torch.zeros(cfg.d_model, n_psi(self.query_basis, *self.basis)))

    def zero_init_params(self) -> list[nn.Parameter]:
        return [self.weight]

    def forward(self, fused: torch.Tensor, queries: torch.Tensor, *, q_psi: torch.Tensor | None = None) -> torch.Tensor:
        psi = (query_basis(queries, self.query_basis, *self.basis) if q_psi is None else q_psi).to(fused.dtype)
        if self.query_basis == "fourier":
            psi = torch.cat([psi, torch.ones_like(psi[..., :1])], dim=-1)
        raw = torch.einsum("bd,dm,bqm->bq", fused, self.weight, psi)
        return self.bound * torch.tanh(raw / self.bound)


class OwnSignals(nn.Module):
    """L25 ``net.loc_own=true``: ``loc_own[B,Q] = sum_w gamma_w(d, h) * own_w`` with ``gamma_w = own_weight[w, :] . psi``
    (the same basis as :class:`LocSignals`); ``own_weight`` zero-initialised, so the network starts exactly at the network
    without the element.  No intercept: a target without an observed window contributes exactly 0.

    ``net.loc_own_obs=true`` (not measured): :func:`own_signals` writes 0 into a window that is
    not observed, so a missing window and a neutral (zero-sum) one give the same input.  The option adds a second,
    zero-initialised matrix ``miss_weight [W, M]`` and the term ``sum_w delta_w(d, h) * miss_w`` (``delta_w = miss_weight[w,
    :] . psi``, ``miss_w`` = :func:`own_missing`), computed separately and added to the L25 term: at initialisation it is
    exactly 0, so the network is bit-equal to the one without the option.  Trained, it is a learned horizon-dependent
    shift of the rows whose window is missing (a per-missingness location, not a per-instrument one); a row with every
    window observed gets exactly the L25 term."""

    def __init__(self, cfg: "NetConfig"):
        super().__init__()
        self.query_basis = cfg.query_basis
        self.basis = basis_settings(cfg)
        self.add_const = cfg.query_basis == "fourier"
        self.loc_bound = float(getattr(cfg, "loc_own_bound", 0.0))
        self.own_weight = nn.Parameter(torch.zeros(len(REL_WINDOWS), n_psi(self.query_basis, *self.basis)))
        self.miss_weight = (nn.Parameter(torch.zeros(len(REL_WINDOWS), n_psi(self.query_basis, *self.basis)))
                            if getattr(cfg, "loc_own_obs", False) else None)

    def forward(self, batch: Mapping[str, torch.Tensor], *, q_psi: torch.Tensor | None = None) -> torch.Tensor:
        own, ok = own_signals(batch)
        qf = query_basis(batch["queries"], self.query_basis, *self.basis) if q_psi is None else q_psi
        psi = torch.cat([qf, torch.ones_like(qf[..., :1])], dim=-1) if self.add_const else qf
        out = ((psi @ self.own_weight.t()) * own.to(psi.dtype).unsqueeze(1)).sum(-1)
        if self.miss_weight is not None:
            out = out + ((psi @ self.miss_weight.t()) * own_missing(batch, ok).to(psi.dtype).unsqueeze(1)).sum(-1)
        if self.loc_bound > 0.0:
            out = self.loc_bound * torch.tanh(out / self.loc_bound)
        return out


@torch.no_grad()
def funding_signals(batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """L31 ``u [B, 3]``: the target's three funding-rate columns (the last ``N_FUND_RATES + 1`` columns of ``tgt_q``) over
    ``FUNDING_U_SCALE_BPS``, times the presence column (the last one)."""
    q = batch["tgt_q"]
    rates, pres = q[:, -(N_FUND_RATES + 1):-1], q[:, -1:]
    return rates / FUNDING_U_SCALE_BPS * pres


class FundingSignals(nn.Module):
    """L31 ``net.loc_funding=true``: ``loc_fund[B,Q] = sum_j beta_j(d, h) * u_j`` with ``beta_j = fund_weight[j, :] . psi``
    (the L22 / L25 basis); ``fund_weight`` zero-initialised, so the network starts exactly at the network without it."""

    def __init__(self, cfg: "NetConfig"):
        super().__init__()
        self.query_basis = cfg.query_basis
        self.basis = basis_settings(cfg)
        self.add_const = cfg.query_basis == "fourier"
        self.fund_weight = nn.Parameter(torch.zeros(N_FUND_RATES, n_psi(self.query_basis, *self.basis)))

    def forward(self, batch: Mapping[str, torch.Tensor], *, q_psi: torch.Tensor | None = None) -> torch.Tensor:
        u = funding_signals(batch)
        qf = query_basis(batch["queries"], self.query_basis, *self.basis) if q_psi is None else q_psi
        psi = torch.cat([qf, torch.ones_like(qf[..., :1])], dim=-1) if self.add_const else qf
        return ((psi @ self.fund_weight.t()) * u.to(psi.dtype).unsqueeze(1)).sum(-1)


class LocSignals(nn.Module):
    def __init__(self, cfg: "NetConfig"):
        super().__init__()
        self.query_basis = cfg.query_basis
        self.basis = basis_settings(cfg)
        self.by_calendar = cfg.loc_signals in ("relative_v2", "relative_v3_beta")
        self.beta_neutral = cfg.loc_signals == "relative_v3_beta"
        self.add_const = cfg.query_basis == "fourier"       # the term-structure basis has its own constant member
        self.loc_bound = float(getattr(cfg, "loc_signals_bound", 0.0))
        self.weight = nn.Parameter(torch.zeros(len(REL_WINDOWS), n_psi(self.query_basis, *self.basis)))   # zero: neutral

    def psi(self, queries: torch.Tensor) -> torch.Tensor:
        """``queries [B,Q,2]`` -> ``[B,Q,M]``: the query basis, with a trailing constant column for ``"fourier"``."""
        qf = query_basis(queries, self.query_basis, *self.basis)
        return torch.cat([qf, torch.ones_like(qf[..., :1])], dim=-1) if self.add_const else qf

    def forward(self, batch: Mapping[str, torch.Tensor], valid: torch.Tensor, *, q_psi: torch.Tensor | None = None):
        """``valid [B,Nc]`` bool.  Returns ``(loc_rel [B,Q], diag)``; rows without an unmasked signal give exactly 0."""
        rel, _, n_peers = relative_signals(batch, valid, by_calendar=self.by_calendar, beta_neutral=self.beta_neutral)
        if q_psi is None:
            psi = self.psi(batch["queries"])
        else:
            psi = torch.cat([q_psi, torch.ones_like(q_psi[..., :1])], dim=-1) if self.add_const else q_psi
        beta = psi @ self.weight.t()                                                # [B,Q,W] = beta_w(d, h)
        loc_rel = (beta * rel.to(psi.dtype).unsqueeze(1)).sum(-1)
        if self.loc_bound > 0.0:
            loc_rel = self.loc_bound * torch.tanh(loc_rel / self.loc_bound)
        return loc_rel, {"loc_rel_peers": n_peers}
