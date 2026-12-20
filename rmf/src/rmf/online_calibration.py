"""Online (sequential) calibration of a forecast stream: conformal PID, AgACI and a decayed PIT transport.

Opt-in research path; the static fit in calibration.py and every artifact are unchanged.

Scores are central PIT scores s = |2u - 1| in [0, 1] (u = PIT of the realised outcome), so a central interval of
level q covers when s <= q. Every update uses only matured rows: the caller passes (asof, label_available) and a row
enters the state only once ``label_available <= now`` (as-of rule, see policy.py).

- ``ConformalPIDCalibrator`` (Angelopoulos, Candes & Tibshirani 2023): q_{t+1} = q_t + kp*(err_t - alpha)
  [P: quantile tracking] + ki*tan-saturated integral of (err - alpha) [I] + kd*scorecaster trend [D: EWMA slope
  of recent scores].
- ``AgACICalibrator`` (Zaffran et al. 2022): ACI experts on a gamma grid, aggregated online by exponentially
  weighted pinball loss; no step size to choose.
- ``MultiQTCalibrator`` (multi-level quantile tracking, Ding, Gibbs & Tibshirani 2025): one ACI step per nominal
  level (e.g. 0.5 / 0.8 / 0.95) followed by an isotonic (pool-adjacent-violators) projection, so the requested
  levels never cross; fractional 1/h weights for overlapping outcomes.
- ``replay_online_coverage``: causal replay of a forecast stream (a row is scored with the state built from the rows
  whose label was available at its as-of) -> realised coverage of the static and the online-adapted intervals.
- ``OnlinePITTransport``: exponentially forgotten histogram of matured PITs -> monotone map u -> F_hat(u) applied to
  new PITs or quantile levels (the online counterpart of pit_transport.fit_delayed_pit_transport).
- ``OnlineTailTransport``: tail-resolved online PIT recalibration. The realised tail frequency of the
  issued laws changes sign with the market regime (2018: lower tail 1.4-2.6x too frequent; 2019: 0.45-0.6x; 2020-21
  extreme 1 % 2.3x), so no static map fits both; the map tracks it from matured outcomes. Geometric knots resolve
  the tails (0.25 % ... 35 %; a 20-bin histogram puts the whole 1 % tail inside one uniform bin), forgetting is in
  calendar time (half-life in days), each (d, h) cell is shrunk to the pooled state, the knot rates are an isotonic
  fit, and ``lower_only`` leaves the law above the last lower knot untouched.
- ``replay_tail_transport``: causal replay -> recalibrated PIT, log map slope (NLL change) and mapped CDF at 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .isotonic import pava as _pav_increasing


def _finite_pits(u) -> np.ndarray:
    """PIT values for an online update: finite and in [0, 1], else ValueError (a NaN would poison the state or crash
    the bin index)."""
    x = np.atleast_1d(np.asarray(u, dtype=np.float64))
    if x.ndim != 1 or not np.all(np.isfinite(x)) or np.any((x < 0.0) | (x > 1.0)):
        raise ValueError("PIT values must be finite and in [0, 1]")
    return x


def central_score(u) -> np.ndarray:
    return np.abs(2.0 * np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0) - 1.0)


def _numeric_clock(values):
    # NumPy coerces [True, 21] to integers, silently treating True as one bar/ns.
    if isinstance(values, (list, tuple)) and any(isinstance(x, (bool, np.bool_)) for x in values):
        raise ValueError("timestamps and bar counts cannot be booleans")
    return np.asarray(values)


def _times(values):
    x = _numeric_clock(values)
    # Legacy replay callers use integral floating clocks in small synthetic
    # panels. Reject fractional values and magnitudes where adjacent ns alias.
    if x.dtype.kind == "f" and np.all(np.isfinite(x) & (x == np.trunc(x))
                                      & (np.abs(x) < 2 ** (np.finfo(x.dtype).nmant + 1))
                                      & (np.abs(x) < 2 ** 63)):
        return x.astype(np.int64)
    if x.size and (x.dtype.kind not in "iu" or (x.dtype.kind == "u" and (x > np.iinfo(np.int64).max).any())
                   or (x.dtype.kind == "i" and (x == np.iinfo(np.int64).min).any())):
        raise ValueError("expected integer timestamps in nanoseconds")
    return x.astype(np.int64, copy=False)


def _clock(t):
    if (isinstance(t, (bool, np.bool_)) or not isinstance(t, (int, np.integer))
            or not -(1 << 63) < int(t) < (1 << 63)):
        raise ValueError("expected a valid integer timestamp in nanoseconds")
    return int(t)


def _weight(w):
    w = float(w)
    if not 0. < w <= 1.:
        raise ValueError("weight must lie in (0, 1]")
    return w


def _fin(name, v, lo=None, hi=None, *, lo_open=False, hi_open=False):
    """Finite real hyperparameter in a domain; bools are refused."""
    if isinstance(v, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number")
    v = float(v)
    if not math.isfinite(v) or (lo is not None and (v <= lo if lo_open else v < lo)) or (
            hi is not None and (v >= hi if hi_open else v > hi)):
        raise ValueError(f"{name}={v} outside its domain")
    return v


def _issued_level(x) -> float:
    """An issued central level: finite, in [0, 1]. A NaN ticket never counts as a hit."""
    if isinstance(x, (bool, np.bool_)) or np.ndim(x) != 0:
        raise ValueError("issued level must be one finite scalar")
    x = float(x)
    if not (math.isfinite(x) and 0.0 <= x <= 1.0):
        raise ValueError("issued level must be finite and lie in [0, 1]")
    return x


def _issued_vector(x, k: int) -> np.ndarray:
    """Issued levels of k experts / targets: exact shape (k,), finite, in [0, 1]; no broadcasting."""
    a = np.asarray(x)
    if a.dtype.kind not in "iuf" or a.shape != (k,):
        raise ValueError(f"issued state must have shape ({k},)")
    a = a.astype(np.float64)
    if not np.all(np.isfinite(a) & (a >= 0) & (a <= 1)):
        raise ValueError("issued state must be finite and lie in [0, 1]")
    return a


def validate_horizons(h, n: int | None = None) -> np.ndarray:
    """Integer bar horizons >= 1 (no bools, no fractions, no NaN, int64-safe), one-dimensional."""
    a = _numeric_clock(h)
    if a.ndim != 1 or a.dtype.kind not in "iuf" or (n is not None and a.size != n):
        raise ValueError("h must be a one-dimensional array of integer bar horizons")
    if a.dtype.kind == "f" and not np.all(np.isfinite(a)):
        raise ValueError("h must be finite")
    if np.any(a != np.floor(a)) or np.any(a < 1) or np.any(a >= 2 ** 62):
        raise ValueError("h must be integer bar horizons in [1, 2**62)")
    return a.astype(np.int64)


def _matured(asof, label_available, now):
    issued, available = _times(asof), _times(label_available)
    if issued.shape != available.shape or np.any(available <= issued):
        raise ValueError("label_available must be after asof and timestamps must align")
    return available <= _clock(now)


def _pending_feedback(u, asof, label_available, now, forecast_ids, seen, *, issued=None, require_levels=False):
    """Validate the entire delivery before either tracker mutates its state."""
    available = _times(label_available)
    matured = _matured(asof, available, now)
    if matured.shape != u.shape:
        raise ValueError("PIT and timestamps must align")
    levels = None
    if require_levels:
        if issued is None or forecast_ids is None:
            raise ValueError("delayed feedback needs issued= and forecast_ids= tickets")
        levels = np.asarray(issued, dtype=object)
        if levels.shape != u.shape:
            raise ValueError("issued must give one level per row")
        levels = [_issued_level(x) for x in levels]
    if forecast_ids is None or isinstance(forecast_ids, (str, bytes)):
        raise ValueError("delayed feedback needs forecast_ids=, one per row")
    ids = [str(x) for x in forecast_ids]
    if len(ids) != u.size or len(set(ids)) != len(ids):
        raise ValueError("forecast_ids must be unique and align with the rows")
    pending = []
    for r in np.flatnonzero(matured):
        key = ids[r]
        outcome = float(u[r]) if levels is None else (float(u[r]), float(levels[r]))
        if key not in seen:
            pending.append((r, key, outcome))
        elif seen[key] != outcome:
            raise ValueError(f"forecast {key} already learned with a different outcome or issued level")
    pending.sort(key=lambda row: available[row[0]])
    return pending


@dataclass
class ConformalPIDCalibrator:
    target: float = 0.8                 # nominal central coverage
    kp: float = 0.05
    ki: float = 0.02
    kd: float = 0.0
    i_sat: float = 2.0
    ewma: float = 0.05
    q: float = field(init=False)
    _int: float = field(init=False, default=0.0)
    _base: float = field(init=False, default=0.0)
    _s_mean: float = field(init=False, default=float("nan"))
    _s_prev: float = field(init=False, default=float("nan"))
    n: int = field(init=False, default=0)

    _seen: dict = field(init=False, default_factory=dict)

    def __post_init__(self):
        self.target = _fin("target", self.target, 0.0, 1.0, lo_open=True, hi_open=True)
        for k in ("kp", "ki", "kd"):
            setattr(self, k, _fin(k, getattr(self, k), 0.0))
        self.i_sat = _fin("i_sat", self.i_sat, 0.0, lo_open=True)
        self.ewma = _fin("ewma", self.ewma, 0.0, 1.0, lo_open=True)
        self.q = self._base = float(self.target)

    @property
    def alpha(self) -> float:
        return 1.0 - self.target

    def level(self) -> float:
        return float(min(max(self.q, 0.0), 1.0))

    def update(self, u) -> float:
        return self.update_weighted(u, 1.0)

    def issue_state(self) -> float:
        """The level a forecast is issued with (kept with the forecast; its outcome is judged against it)."""
        return self.level()

    def update_weighted(self, u, w: float, *, issued=None) -> float:
        """One observation with fractional weight w in (0, 1] (the 1/h down-weighting of overlapping multi-bar
        outcomes, as in the other trackers): the P and I increments and the EWMA rate are scaled by w; w = 1 is
        ``update`` bit for bit. ``issued``: the level the matured forecast was ISSUED with (delayed feedback: the
        miss is judged against the published interval, not today's level); None = the current level (immediate)."""
        w = float(w)
        if not 0.0 < w <= 1.0:
            raise ValueError("weight must lie in (0, 1]")
        rate = self.ewma * w
        for s in central_score(_finite_pits(u)):
            err = 1.0 if s > (self.level() if issued is None else _issued_level(issued)) else 0.0
            self._int += w * (err - self.alpha)
            self._base += self.kp * w * (err - self.alpha)
            i_term = self.ki * self.i_sat * math.tanh(self._int / max(self.i_sat, 1e-12))
            m = s if not math.isfinite(self._s_mean) else (1 - rate) * self._s_mean + rate * s
            d_term = 0.0 if not math.isfinite(self._s_prev) else self.kd * (m - self._s_prev)
            self._s_prev, self._s_mean = m, m
            self.q = self._base + i_term + d_term
            self.n += 1
        return self.level()

    def update_matured(self, u, asof, label_available, now, *, issued=None, forecast_ids=None) -> float:
        """Learn from the outcomes matured by ``now`` (delayed feedback; immediate feedback is ``update_weighted``).
        Both tickets are REQUIRED (V4-B01, fail-closed): ``issued`` (per row) = the level each forecast was issued
        with (the miss is judged against it), ``forecast_ids`` (per row) = the idempotency ledger: an id already
        learned with the same (outcome, issued level) is skipped, any difference is a conflict. Validation runs
        before any state change (all-or-nothing)."""
        u = _finite_pits(u)
        rows = _pending_feedback(u, asof, label_available, now, forecast_ids, self._seen,
                                 issued=issued, require_levels=True)
        for _, key, outcome in rows:
            self.update_weighted(outcome[0], 1.0, issued=outcome[1])
            self._seen[key] = outcome
        return self.level()


@dataclass
class AgACICalibrator:
    target: float = 0.8
    gammas: tuple = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05)
    eta: float = 5.0
    a: np.ndarray = field(init=False)
    logw: np.ndarray = field(init=False)
    n: int = field(init=False, default=0)

    def __post_init__(self):
        self.target = _fin("target", self.target, 0.0, 1.0, lo_open=True, hi_open=True)
        g = np.asarray(self.gammas, dtype=np.float64)
        if g.ndim != 1 or g.size == 0 or not np.all(np.isfinite(g) & (g > 0)):
            raise ValueError("gammas must be a nonempty list of finite positive steps")
        self.eta = _fin("eta", self.eta, 0.0, lo_open=True)
        self.a = np.full(len(self.gammas), 1.0 - self.target)
        self.logw = np.zeros(len(self.gammas))

    def level(self) -> float:
        w = np.exp(self.logw - self.logw.max()); w /= w.sum()
        return float(np.clip(w @ np.clip(1.0 - self.a, 0.0, 1.0), 0.0, 1.0))

    def update(self, u) -> float:
        return self.update_weighted(u, 1.0)

    def issue_state(self) -> np.ndarray:
        """Every expert's issued level (the expert losses of a delayed outcome are judged against these)."""
        return np.clip(1.0 - self.a, 0.0, 1.0).copy()

    def update_weighted(self, u, w: float, *, issued=None) -> float:
        """One observation with fractional weight w in (0, 1] (deterministic 1/h down-weighting of overlapping
        multi-bar outcomes): the expert step and the exponential-weights loss are both scaled by w. ``issued``: the
        experts' levels at the matured forecast's issue (``issue_state``); None = the current levels."""
        w = _weight(w)
        g = np.asarray(self.gammas, dtype=np.float64) * w
        alpha = 1.0 - self.target
        for s in central_score(_finite_pits(u)):
            q = np.clip(1.0 - self.a, 0.0, 1.0) if issued is None else _issued_vector(issued, len(self.gammas))
            pin = np.where(s > q, (1.0 - alpha) * (s - q), alpha * (q - s))
            self.logw -= self.eta * float(w) * pin
            self.a += g * (alpha - (s > q).astype(np.float64))
            self.n += 1
        return self.level()


@dataclass
class OnlinePITTransport:
    bins: int = 20
    decay: float = 0.995
    prior: float = 1.0                   # pseudo-count per bin (uniform PIT prior)
    counts: np.ndarray = field(init=False)
    n: int = field(init=False, default=0)

    _seen: dict = field(init=False, default_factory=dict)

    def __post_init__(self):
        if isinstance(self.bins, bool) or not isinstance(self.bins, (int, np.integer)) or not 2 <= self.bins <= 10_000:
            raise ValueError("bins must be an integer in [2, 10000]")
        self.decay = _fin("decay", self.decay, 0.0, 1.0, lo_open=True)
        self.prior = _fin("prior", self.prior, 0.0, lo_open=True)
        self.bins = int(self.bins)
        self.counts = np.zeros(self.bins)

    def update(self, u) -> None:
        self.update_weighted(u, 1.0)

    def update_weighted(self, u, w: float) -> None:
        """Fractional count w (forgetting decay ** w): w = 1 is ``update``."""
        w = _weight(w)
        for x in _finite_pits(u):
            self.counts *= self.decay ** w
            self.counts[min(int(np.clip(x, 0.0, 1.0) * self.bins), self.bins - 1)] += float(w)
            self.n += 1

    def update_matured(self, u, asof, label_available, now, *, forecast_ids=None) -> None:
        """Matured outcomes by ``now``; ``forecast_ids`` (required) make a repeated call idempotent."""
        u = _finite_pits(u)
        rows = _pending_feedback(u, asof, label_available, now, forecast_ids, self._seen)
        self.update(u[[r for r, _, _ in rows]])
        self._seen.update((key, outcome) for _, key, outcome in rows)

    def knots(self):
        c = self.counts + self.prior
        cumulative = np.cumsum(c)
        return np.linspace(0.0, 1.0, self.bins + 1), np.r_[0.0, cumulative / cumulative[-1]]

    def transport(self, u) -> np.ndarray:
        """Recalibrated PIT F_hat(u): uniform when the matured PITs are uniform."""
        x, y = self.knots()
        return np.interp(np.asarray(u, dtype=np.float64), x, y)

    def quantile_level(self, level) -> np.ndarray:
        """Raw-law quantile level that the recalibrated law maps to ``level`` (inverse transport)."""
        x, y = self.knots()
        return np.interp(np.asarray(level, dtype=np.float64), y, x)


@dataclass
class MultiQTCalibrator:
    """Joint online tracking of the central levels to request for several nominal coverages (non-crossing)."""
    targets: tuple = (0.5, 0.8, 0.95)
    gamma: float = 0.005
    q: np.ndarray = field(init=False)
    n: int = field(init=False, default=0)

    def __post_init__(self):
        t = np.asarray(self.targets, dtype=np.float64)
        if (t.ndim != 1 or t.size == 0 or not np.isfinite(t).all()
                or np.any((t <= 0) | (t >= 1)) or np.any(np.diff(t) <= 0)):
            raise ValueError("targets must be increasing levels in (0, 1)")
        if not np.isfinite(self.gamma) or not self.gamma > 0:
            raise ValueError("gamma must be finite and > 0")
        self.q = t.copy()

    def level(self, target: float | None = None) -> float:
        t = np.asarray(self.targets, dtype=np.float64)
        if target is None:
            raise ValueError("MultiQTCalibrator.level needs the nominal target")
        k = np.flatnonzero(t == float(target))
        if not k.size:
            k = np.flatnonzero(np.isclose(t, float(target)))
        if k.size != 1:
            raise ValueError(f"target {target} is not tracked ({self.targets})")
        return float(np.clip(self.q[int(k[0])], 0.0, 1.0))

    def levels(self) -> np.ndarray:
        return np.clip(self.q, 0.0, 1.0)

    def issue_state(self) -> np.ndarray:
        return self.levels().copy()

    def update_weighted(self, u, w: float = 1.0, *, issued=None) -> np.ndarray:
        w = _weight(w)
        t = np.asarray(self.targets, dtype=np.float64)
        for s in central_score(_finite_pits(u)):
            ref = np.clip(self.q, 0.0, 1.0) if issued is None else _issued_vector(issued, len(self.targets))
            err = (s > ref).astype(np.float64)
            self.q = self.q + self.gamma * float(w) * (err - (1.0 - t))
            self.q = np.clip(_pav_increasing(self.q, np.ones_like(self.q)), 0.0, 1.0)
            self.n += 1
        return self.levels()

    def update_batch(self, u, issued, w) -> np.ndarray:
        """Every row maturing at ONE time: misses against each row's issued levels, the weighted sum of the steps
        applied once, then one PAV + clip -- independent of the row order."""
        sc = central_score(_finite_pits(u))
        t = np.asarray(self.targets, dtype=np.float64)
        ww = np.broadcast_to(np.asarray(w, dtype=np.float64), sc.shape)
        if np.any(~(ww > 0) | (ww > 1)):
            raise ValueError("weights must lie in (0, 1]")
        iss = np.stack([_issued_vector(x, t.size) for x in issued]) if sc.size else np.zeros((0, t.size))
        if iss.shape[0] != sc.size:
            raise ValueError("one issued state per row required")
        err = (sc[:, None] > iss).astype(np.float64)
        self.q = self.q + self.gamma * ((ww[:, None] * (err - (1.0 - t))).sum(0))
        self.q = np.clip(_pav_increasing(self.q, np.ones_like(self.q)), 0.0, 1.0)
        self.n += sc.size
        return self.levels()

    def update(self, u) -> np.ndarray:
        return self.update_weighted(u, 1.0)


ONLINE_REPLAY_METHODS = ("agaci", "conformal_pid", "multiqt", "multiqt_phase", "acmcp", "central_pit_autocorr_v1",
                         "central_pit_autocorr_aw_v1")
# versioned names; "acmcp" is the legacy alias of the central PIT autocorrelation tracker (it is NOT Wang & Hyndman's
# AcMCP, and the signed residual tracker is not a replay method)
_METHOD_ALIASES = {"central_pit_autocorr_v1": "acmcp"}


@dataclass
class CentralPITAutocorrTracker:
    """Autocorrelation-aware central-PIT coverage tracker (research, opt-in). NOT the AcMCP algorithm of Wang &
    Hyndman (arXiv:2410.13115), which tracks signed nonconformity scores with an MA + cross-horizon scorecaster; this
    is an ACI level on the binary miss e = err - alpha plus a bounded projection of the h-1 pending errors,
    sum_j phi_j (e_{t-j+1} - mean e), phi_j the shrunk, MEAN-CENTRED EWMA lag-j autocorrelation of the per-time
    error. Lags are maturity TIMES, not rows: ``update_batch`` aggregates every row maturing at one time into one
    lag (order-free); the miss of a delayed outcome is judged against its ISSUED level. Warm-up (fewer than
    ``min_lags`` matured times) or h = 1: no projection (plain ACI). ``set_regime(p)`` scales the step by
    1 + crisis_gain p (issue-time information only; default gain 0). No coverage or regret guarantee is claimed."""
    target: float = 0.8
    h: int = 1
    gamma: float = 0.02
    rho: float = 0.02
    crisis_gain: float = 0.0
    min_lags: int = 50
    shrink: float = 20.0
    q_bound: float | None = None        # V4-B04 anti-windup arm: internal q kept in [-q_bound, 1 + q_bound]
    q: float = field(init=False)
    n: int = field(init=False, default=0)
    _e: list = field(init=False, default_factory=list)
    _m: float = field(init=False, default=0.0)
    _c: np.ndarray = field(init=False, default=None)
    _t: int = field(init=False, default=0)
    _p: float = field(init=False, default=0.0)

    def __post_init__(self):
        if isinstance(self.h, bool) or not isinstance(self.h, (int, np.integer)) or int(self.h) < 1:
            raise ValueError("h must be an integer >= 1")
        if isinstance(self.min_lags, bool) or not isinstance(self.min_lags, (int, np.integer)):
            raise ValueError("min_lags must be an integer >= 1")
        vals = (self.target, self.gamma, self.rho, self.crisis_gain, self.shrink)
        if not all(math.isfinite(float(v)) for v in vals) or not 0.0 < self.target < 1.0 or not self.gamma > 0 \
                or not 0 < self.rho <= 1 or self.crisis_gain < 0 or self.shrink < 0 or int(self.min_lags) < 1:
            raise ValueError("finite target in (0, 1), gamma > 0, rho in (0, 1], crisis_gain >= 0, shrink >= 0, "
                             "min_lags >= 1 required")
        if self.q_bound is not None:
            self.q_bound = _fin("q_bound", self.q_bound, 0.0)
        self.h, self.q = int(self.h), float(self.target)
        self._c = np.zeros(self.h)

    @property
    def alpha(self) -> float:
        return 1.0 - self.target

    def set_regime(self, p_crisis: float) -> None:
        p = float(p_crisis)
        if not 0.0 <= p <= 1.0:
            raise ValueError("crisis probability must lie in [0, 1]")
        self._p = p

    def _projection(self) -> float:
        if self.h == 1 or self._t < self.min_lags or self._c[0] <= 1e-12:
            return 0.0
        k = self._t / (self._t + self.shrink)              # shrink the sample autocorrelations towards 0
        phi = np.clip(k * self._c[1:] / self._c[0], -1.0, 1.0)
        recent = [e - self._m for e in self._e[::-1][:self.h - 1]]
        return float(np.clip(sum(p * e for p, e in zip(phi, recent)), -1.0, 1.0))

    def level(self) -> float:
        return float(min(max(self.q + self.gamma * self._projection(), 0.0), 1.0))

    def issue_state(self) -> float:
        return self.level()

    def update_batch(self, u, issued=None, w=None) -> float:
        """All rows maturing at ONE time: their misses against their issued levels (default: the current level),
        weights w (default 1); the level moves by the weighted sum, the lag history by one weighted-mean error."""
        sc = central_score(_finite_pits(u))
        if sc.size == 0:
            return self.level()
        if issued is None:
            ref = np.full(sc.size, self.level())
        else:
            ref = np.asarray(issued, dtype=np.float64)
            ref = np.full(sc.size, _issued_level(ref)) if ref.ndim == 0 else ref
            if ref.shape != sc.shape or not np.all(np.isfinite(ref) & (ref >= 0) & (ref <= 1)):
                raise ValueError("one finite issued level in [0, 1] per row required")
        ww = np.ones(sc.size) if w is None else np.broadcast_to(np.asarray(w, dtype=np.float64), sc.shape)
        if np.any(~(ww > 0) | (ww > 1)):
            raise ValueError("weights must lie in (0, 1]")
        e = (sc > ref).astype(np.float64) - self.alpha
        et = float(np.sum(ww * e) / np.sum(ww))
        # one step per maturity TIME: the weighted-mean error times min(1, total weight) -- a panel of 1000
        # correlated assets maturing together is not 1000 independent feedbacks
        self.q += self.gamma * (1.0 + self.crisis_gain * self._p) * et * min(1.0, float(np.sum(ww)))
        if self.q_bound is not None:            # conditional integration: no windup beyond the served range
            self.q = float(min(max(self.q, -self.q_bound), 1.0 + self.q_bound))
        self._t += 1
        self._m += (et - self._m) / min(self._t, int(1 / self.rho))     # running mean, then EWMA
        self._e.append(et)
        del self._e[:-self.h]
        for j in range(min(self.h, len(self._e))):
            self._c[j] = (1 - self.rho) * self._c[j] + self.rho * (et - self._m) * (self._e[-1 - j] - self._m)
        self.n += sc.size
        return self.level()

    def update_weighted(self, u, w: float, *, issued=None) -> float:
        _weight(w)
        return self.update_batch(u, issued, w)

    def update(self, u) -> float:
        return self.update_batch(u)


AcMCPCalibrator = CentralPITAutocorrTracker   # legacy name (1.36.x); deprecated: it is not Wang & Hyndman's AcMCP


def delay_memory_ratio(miss, delay: int, *, max_lag: int = 200) -> dict:
    """Delay-memory diagnostic of online calibration under delayed feedback (El Halabi & Brandt 2026): ``L`` = the first
    lag whose autocorrelation of the miss indicator falls inside +-1.96 / sqrt(n) (its memory), ``r = delay / L``.
    ``r <= 1``: feedback arrives while the miss process still remembers -- adaptation helps; ``r >> 1``: the state an
    update reacts to is gone when it lands, so a small step size is the safer choice.  Reporting only (in-sample)."""
    x = np.asarray(miss, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.size
    if max_lag < 1:
        raise ValueError("max_lag must be positive")
    if n < 20 or x.std() == 0:
        return {"n": int(n), "memory": None, "ratio": None}
    x = x - x.mean()
    den = float((x * x).sum())
    band = 1.96 / np.sqrt(n)
    mem = min(max_lag, n - 2)
    for lag in range(1, min(max_lag, n - 2) + 1):
        if abs(float((x[lag:] * x[:-lag]).sum()) / den) < band:
            mem = lag
            break
    return {"n": int(n), "memory": int(mem), "ratio": float(max(int(delay), 1) / mem)}


def validate_replay_input(pit, asof, label_available, h, targets, group=None, d=None):
    """One validator for every replay arm (V4-B06): finite PITs, integer ns times with label_available > asof,
    integer horizons >= 1, unique finite targets in (0, 1), an aligned group vector and integer
    delays >= 0. Returns (u, asof, label_available, h, group codes, d)."""
    u = _finite_pits(pit)
    a = _times(asof)
    la = _times(label_available)
    hh = validate_horizons(h, u.size)
    tg_chk = np.asarray(targets, dtype=np.float64)
    if (tg_chk.ndim != 1 or tg_chk.size == 0 or not np.all(np.isfinite(tg_chk) & (tg_chk > 0) & (tg_chk < 1))
            or np.unique(tg_chk).size != tg_chk.size):
        raise ValueError("targets must be unique finite levels in (0, 1)")
    if group is None:
        g = np.zeros(u.size, dtype=np.int64)
    else:
        graw = np.asarray(group)
        if graw.ndim != 1:
            raise ValueError("group must be one label per row")
        g = np.unique(graw, return_inverse=True)[1].reshape(-1)
    if not (a.shape == la.shape == hh.shape == u.shape == g.shape):
        raise ValueError("pit, asof, label_available, h and group must align")
    if np.any(la <= a):
        raise ValueError("label_available must be after asof (an outcome is never known at its own forecast time)")
    delay = _numeric_clock(0 if d is None else d)
    if (delay.dtype.kind not in "iuf" or delay.shape not in ((), u.shape)
            or not np.all(np.isfinite(delay)) or np.any(delay < 0) or np.any(delay >= 2**63)
            or np.any(delay != np.floor(delay))):
        raise ValueError("d must be a nonnegative integer or an aligned vector of bar delays")
    dd = np.broadcast_to(delay.astype(np.int64), u.shape)
    if np.any(dd > np.iinfo(np.int64).max - hh):
        raise ValueError("d + h exceeds the supported bar count")
    return u, a, la, hh, g, dd


def replay_online_coverage(pit, asof, label_available, h, *, method: str = "agaci", targets=(0.8, 0.95),
                           group=None, d=None) -> dict:
    """Causal replay: rows in as-of order; before scoring a row every row of its group whose label was available at
    its as-of has updated the online state (weight 1/h, or unit weight within a d+h phase for multiqt_phase).
    The optional issue-to-entry delay d defaults to zero. Returns per nominal target the realised coverage of the
    static interval (|2u - 1| <= target) and of the online level.  Nothing is fitted on the scored row itself."""
    if method not in ONLINE_REPLAY_METHODS:
        raise ValueError(f"online method must be one of {ONLINE_REPLAY_METHODS}, got {method!r}")
    aw = method == "central_pit_autocorr_aw_v1"
    method = "acmcp" if aw else _METHOD_ALIASES.get(method, method)
    u, a, la, hh, g, dd = validate_replay_input(pit, asof, label_available, h, targets, group, d)
    tg = tuple(float(x) for x in targets)
    s = central_score(u)
    out = {"method": method, "n": int(u.size), "targets": list(tg)}
    static = {t: float(np.mean(s <= t)) for t in tg}
    covered = {t: np.zeros(u.size, dtype=bool) for t in tg}
    lev_sum = {t: 0.0 for t in tg}
    lev_row = {t: np.full(u.size, np.nan) for t in tg}
    # Every method: each (group, delay, horizon) cell owns its state (V3 R-02). Appending another query's rows
    # cannot change which state earlier issues read or update; acmcp's MA order is that cell's h.
    _, g = np.unique(np.column_stack((g, dd, hh)), axis=0, return_inverse=True)
    g = g.reshape(-1)
    for gi in np.unique(g):
        idx = np.flatnonzero(g == gi)
        order_issue = idx[np.argsort(a[idx], kind="stable")]
        order_mature = idx[np.argsort(la[idx], kind="stable")]
        phase = None
        if method == "multiqt_phase":
            # Distinct issue times cycle through this horizon's phases. Actual publication
            # timestamps still determine whether a predecessor can update a phase.
            tau = int(dd[idx[0]]) + int(hh[idx[0]])
            # Simultaneously issued forecasts belong to the same phase.
            _, issue_index = np.unique(a[order_issue], return_inverse=True)
            phase = dict(zip(order_issue, issue_index.reshape(-1) % tau))
            cals = {k: MultiQTCalibrator(targets=tuple(sorted(tg))) for k in set(phase.values())}
            diag = out.setdefault("delay_memory", {})
            diag[str(gi)] = delay_memory_ratio((s[order_issue] > max(tg)).astype(float), tau)
        elif method == "multiqt":
            cals = MultiQTCalibrator(targets=tuple(sorted(tg)))
        elif method == "acmcp":                  # one tracker per target; the (group, d, h) key fixes h
            cals = {t: CentralPITAutocorrTracker(target=t, h=int(hh[idx[0]]), q_bound=0.05 if aw else None)
                    for t in tg}
        else:
            cls = AgACICalibrator if method == "agaci" else ConformalPIDCalibrator
            cals = {t: cls(target=t) for t in tg}
        j = 0
        issued: dict = {}                        # row -> the state its forecast was issued with (delayed feedback)
        for i in order_issue:
            while j < order_mature.size and la[order_mature[j]] <= a[i]:
                if method in ("acmcp", "multiqt", "multiqt_phase"):   # rows maturing at one time: order-free batch
                    k = j
                    while k < order_mature.size and la[order_mature[k]] == la[order_mature[j]]:
                        k += 1
                    rows = order_mature[j:k]
                    if method == "multiqt_phase":       # one batch per phase (V4-B03), phases in sorted order
                        for ph in sorted({phase[r] for r in rows}):
                            sub_ = [r for r in rows if phase[r] == ph]
                            cals[ph].update_batch(u[sub_], [issued[r] for r in sub_], np.ones(len(sub_)))
                    elif method == "multiqt":
                        cals.update_batch(u[rows], [issued[r] for r in rows], 1.0 / hh[rows])
                    else:
                        for t, c in cals.items():
                            c.update_batch(u[rows], np.array([issued[r][t] for r in rows]), 1.0 / hh[rows])
                    j = k
                    continue
                r = order_mature[j]
                w = 1.0 / float(hh[r])
                # All multi-quantile and autocorrelation methods continued above.
                for t, c in cals.items():
                    c.update_weighted(u[r], w, issued=issued[r][t])
                j += 1
            if phase is not None:
                issued[i] = cals[phase[i]].issue_state()
                pub = {t: cals[phase[i]].level(t) for t in tg}
            elif method == "multiqt":
                issued[i] = cals.issue_state()
                pub = {t: cals.level(t) for t in tg}
            else:
                # independent per-target trackers: publish NESTED levels (V4-B02) -- one PAV over the targets in
                # increasing order; the miss of a matured row is judged against what was published
                ts_ = sorted(tg)
                raw = np.array([cals[t].level() for t in ts_])
                nested = np.clip(_pav_increasing(raw, np.ones_like(raw)), 0.0, 1.0)
                pub = dict(zip(ts_, map(float, nested)))
                issued[i] = ({t: c.issue_state() for t, c in cals.items()} if method == "agaci"
                             else dict(pub))
            for t in tg:
                lv = pub[t]
                covered[t][i] = s[i] <= lv
                lev_sum[t] += lv
                lev_row[t][i] = lv
    out["coverage_static"] = static
    out["coverage_online"] = {t: float(covered[t].mean()) for t in tg}
    out["mean_level"] = {t: lev_sum[t] / max(u.size, 1) for t in tg}
    out["issued_level"] = {t: v.tolist() for t, v in lev_row.items()}   # per row: its issued level
    return out


TAIL_KNOTS = (0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.35)
DAY_NS_ONLINE = 86_400_000_000_000


class OnlineTailTransport:
    """Tail-resolved online PIT map G with G(0) = 0, G(1) = 1 and, at each knot k, G(k) = the forgotten, shrunk
    frequency of matured PITs below k; the recalibrated law is F' = G o F (density G'(F) f).

    State per group (``"*"`` = pooled): decayed counts below every knot and the decayed total. The pooled rate is
    shrunk to the identity with ``prior`` pseudo-rows; a cell's rate is shrunk to the pooled rate with ``cell_prior``
    pseudo-rows. Rates are made strictly increasing by isotonic regression (weights = knot gaps) and a tiny floor, so
    G is a monotone piecewise-linear bijection of [0, 1]. ``lower_only``: G is the identity above the last lower knot.
    Updates use only matured rows (the caller orders them by label time); weights 1/h by default."""

    def __init__(self, knots=TAIL_KNOTS, half_life_days: float = 90.0, prior: float = 100.0, cell_prior: float = 300.0,
                 lower_only: bool = False):
        k = np.asarray(knots, dtype=np.float64)
        if k.ndim != 1 or k.size < 1 or not np.isfinite(k).all() or np.any(np.diff(k) <= 0) or k[0] <= 0.0 or k[-1] >= 0.5:
            raise ValueError("tail knots must be increasing in (0, 1/2)")
        if not all(math.isfinite(x) and x > 0 for x in (half_life_days, prior, cell_prior)):
            raise ValueError("half_life_days, prior and cell_prior must be positive")
        self.lower_only = bool(lower_only)
        self.half_life_days, self.prior, self.cell_prior = float(half_life_days), float(prior), float(cell_prior)
        self.knots = k.copy() if self.lower_only else np.r_[k, 0.5, 1.0 - k[::-1]]
        # Check the reflected float64 grid too: 1-k can round to 1 or to its neighbour.
        self._grid = np.r_[0., self.knots] if self.lower_only else np.r_[0., self.knots, 1.]
        gaps = np.diff(self._grid)
        floor = 8 * np.spacing(self._grid[-1])
        if np.any(gaps < floor):
            raise ValueError("tail knots are too close to resolve in float64")
        self._min_mass = np.maximum(1e-6 * gaps, floor)
        self.state: dict[str, list] = {}          # group -> [counts below knots, total, last update time (ns)]

    _clock = staticmethod(_clock)

    def _age(self, st, t):
        if t < st[2]:
            raise ValueError("PIT updates and forecasts require nondecreasing label times")
        return ((t - st[2]) / DAY_NS_ONLINE) / self.half_life_days

    def _project(self, st, t):
        # A standalone decay factor can underflow even when count * decay is large.
        age = self._age(st, t)
        if age >= 2100:  # even DBL_MAX * 2**-2100 is below half a subnormal
            return np.zeros_like(st[0]), 0.
        whole = int(age)
        frac = 2. ** (whole - age)
        return np.ldexp(st[0] * frac, -whole), math.ldexp(st[1] * frac, -whole)

    def _blend(self, st, t, prior, base):
        # Compute both mixture weights explicitly, even if one rounds to 1.
        z = math.log2(st[1]) - math.log2(prior) - self._age(st, t)
        small = 2. ** -abs(z)
        empirical = st[0] / st[1]
        if z >= 0:
            return (empirical + small * base) / (1. + small)
        return (small * empirical + base) / (1. + small)

    def update(self, u: float, t: int, group: str | None = None, w: float = 1.0) -> None:
        """One matured PIT ``u`` whose label became available at ``t`` (ns)."""
        uu = _finite_pits(u)
        if uu.size != 1:
            raise ValueError("update takes exactly one PIT")
        x = float(uu[0])
        if not math.isfinite(w) or w < 0.:
            raise ValueError("PIT weight must be finite and non-negative")
        if not w:
            return
        t, w = self._clock(t), float(w)
        pending = {}
        for key in ("*",) if group is None or str(group) == "*" else ("*", str(group)):   # "*" = pooled
            st = self.state.get(key)
            counts, total = (np.zeros_like(self.knots), 0.) if st is None else self._project(st, t)
            if not math.isfinite(total + w):
                raise ValueError("PIT total weight overflow")
            pending[key] = [counts + w * (x < self.knots), total + w, t]
        self.state.update(pending)

    def rates(self, group: str | None = None, *, asof=None) -> np.ndarray:
        """Evaluate at issue time without advancing state. Default to the latest label."""
        pool = self.state.get("*")
        t = self._clock(asof) if asof is not None else (pool[2] if pool else None)
        r = self.knots.copy() if pool is None else self._blend(pool, t, self.prior, self.knots)
        if group is not None and str(group) != "*" and str(group) in self.state:
            r = self._blend(self.state[str(group)], t, self.cell_prior, r)
        top = self._grid[-1]
        interior = r[:-1] if self.lower_only else r
        if np.any(np.diff(np.r_[0., interior, top]) < self._min_mass):
            # Weighted isotonic projection with fixed ends. Subtract the cumulative
            # minimum mass so each remaining increment need only be nonnegative.
            edges = self._min_mass.cumsum()
            gaps = np.diff(self._grid)
            fitted = _pav_increasing(interior - edges[:-1], .5 * (gaps[:-1] + gaps[1:]))
            interior = edges[:-1] + np.clip(fitted, 0., top - edges[-1])
        return np.r_[interior, top] if self.lower_only else interior

    def _xy(self, group, asof=None):
        return np.r_[0.0, self.knots, 1.0], np.r_[0.0, self.rates(group, asof=asof), 1.0]

    def transform(self, u, group: str | None = None, *, asof=None) -> np.ndarray:
        x, y = self._xy(group, asof)
        return np.interp(np.asarray(u, dtype=np.float64), x, y)

    def log_slope(self, u, group: str | None = None, *, asof=None) -> np.ndarray:
        """log G'(u): the NLL of the recalibrated law is NLL - log G'(F(y))."""
        x, y = self._xy(group, asof)
        sl = np.log(np.diff(y)) - np.log(np.diff(x))
        i = np.clip(np.searchsorted(x, np.asarray(u, dtype=np.float64), side="right") - 1, 0, sl.size - 1)
        return sl[i]

    def quantile_level(self, level, group: str | None = None, *, asof=None) -> np.ndarray:
        """Raw-law quantile level mapped to ``level`` by G (G^-1)."""
        x, y = self._xy(group, asof)
        return np.interp(np.asarray(level, dtype=np.float64), y, x)

    def to_json(self) -> dict:
        return {"knots": (self.knots if self.lower_only else self.knots[: (self.knots.size - 1) // 2]).tolist(),
                "half_life_days": self.half_life_days, "prior": self.prior, "cell_prior": self.cell_prior,
                "lower_only": self.lower_only,
                "state": {k: [v[0].tolist(), v[1], v[2]] for k, v in self.state.items()}}

    @classmethod
    def from_json(cls, d: dict) -> "OnlineTailTransport":
        t = cls(d["knots"], d["half_life_days"], d["prior"], d["cell_prior"], d["lower_only"])
        for key, (counts, total, when) in d["state"].items():
            counts, total = np.array(counts, dtype=np.float64), float(total)
            if (not isinstance(key, str) or not math.isfinite(total) or total <= 0
                    or counts.shape != t.knots.shape or not np.isfinite(counts).all()
                    or np.any(np.diff(counts) < 0.) or counts[0] < 0. or counts[-1] > total):
                raise ValueError("invalid online PIT counts")
            t.state[key] = [counts, total, t._clock(when)]
        if t.state and ("*" not in t.state or any(v[2] > t.state["*"][2] for v in t.state.values())):
            raise ValueError("missing or stale pooled PIT clock")
        return t


def replay_tail_transport(pit, cdf0, asof, label_available, h, group=None, *, transport: OnlineTailTransport | None = None,
                          weight: str = "inv_h") -> dict:
    """Causal replay of ``OnlineTailTransport``: rows in as-of order; before a row is mapped, every row whose label was
    available at its as-of has updated the state (weight 1/h or 1). Returns the recalibrated PIT ``u``, ``log_slope``
    (NLL change = -log_slope) and the mapped CDF at 0 ``cdf0`` (p_up = 1 - cdf0), each aligned with the input rows."""
    u = _finite_pits(pit)
    c0 = _finite_pits(cdf0)
    a = _times(asof)
    la = _times(label_available)
    hh = validate_horizons(h, u.size)
    g = None if group is None else np.asarray([str(x) for x in group], dtype=object)
    if not (a.shape == la.shape == hh.shape == u.shape == c0.shape) or (g is not None and g.shape != u.shape):
        raise ValueError("pit, cdf0, asof, label_available, h and group must align")
    if np.any(la <= a):
        raise ValueError("label_available must be after asof (an outcome is never known at its own forecast time)")
    if weight not in ("inv_h", "one"):
        raise ValueError("weight must be 'inv_h' or 'one'")
    tt = OnlineTailTransport() if transport is None else transport
    if a.size and any(v[2] is not None and v[2] > a.min() for v in tt.state.values()):
        raise ValueError("tail transport contains labels from after the first asof")
    out_u, out_ls, out_c0 = np.empty_like(u), np.empty_like(u), np.empty_like(u)
    order_issue = np.argsort(a, kind="stable")
    order_mature = np.argsort(la, kind="stable")
    j = 0
    i0 = 0
    while i0 < order_issue.size:                                  # rows issued at the same as-of share one state
        t = a[order_issue[i0]]
        i1 = i0
        while i1 < order_issue.size and a[order_issue[i1]] == t:
            i1 += 1
        while j < order_mature.size and la[order_mature[j]] <= t:
            r = order_mature[j]
            tt.update(u[r], int(la[r]), None if g is None else g[r], 1.0 / float(hh[r]) if weight == "inv_h" else 1.0)
            j += 1
        for i in order_issue[i0:i1]:
            gi = None if g is None else g[i]
            out_u[i] = tt.transform(u[i], gi, asof=t)
            out_ls[i] = tt.log_slope(u[i], gi, asof=t)
            out_c0[i] = tt.transform(c0[i], gi, asof=t)
        i0 = i1
    return {"u": out_u, "log_slope": out_ls, "cdf0": out_c0, "transport": tt}


@dataclass
class SignedResidualLagTracker:
    """Signed-residual interval tracker with a lagged-error regression correction (research, opt-in;
    forward evidence: worse interval score than no-op at 1m/5m/4h/1d, 3/3 seeds -- REJECTED as a default).
    It borrows the signed-score and h-step structure of Wang & Hyndman's AcMCP (arXiv:2410.13115) but is NOT that
    algorithm: no MA innovation fit, no cross-horizon scorecaster, no PID integral. The lower and upper bounds are
    tracked separately at alpha/2 each; the correction is a ridge (ridge > 0 required) least-squares fit of each
    side's score on its h-1 lagged scores, 0 in warm-up. ``init`` = the starting half-width (a valid interval from the
    first issue); bounds are never crossed: lower <= upper always (a would-be crossing collapses to the midpoint)."""
    alpha: float = 0.2
    h: int = 1
    gamma: float = 0.01
    ridge: float = 10.0
    warmup: int = 100
    scale: float = 1.0
    init: float = 1.0
    q: np.ndarray = field(init=False)
    _hist: list = field(init=False, default_factory=list)
    n: int = field(init=False, default=0)

    def __post_init__(self):
        for k, v in (("h", self.h), ("warmup", self.warmup)):
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 1:
                raise ValueError(f"{k} must be an integer >= 1")
        self.alpha = _fin("alpha", self.alpha, 0.0, 1.0, lo_open=True, hi_open=True)
        self.gamma = _fin("gamma", self.gamma, 0.0, lo_open=True)
        self.ridge = _fin("ridge", self.ridge, 0.0, lo_open=True)
        self.scale = _fin("scale", self.scale, 0.0, lo_open=True)
        self.init = _fin("init", self.init, 0.0)
        self.h, self.warmup = int(self.h), int(self.warmup)
        self.q = np.full(2, self.init)                     # (lower, upper) half-widths on the signed score

    def _ma(self) -> np.ndarray:
        if self.h == 1 or len(self._hist) < max(self.warmup, 2 * self.h):
            return np.zeros(2)
        e = np.asarray(self._hist, dtype=np.float64)
        k = self.h - 1
        out = np.zeros(2)
        for side in (0, 1):
            y = e[k:, side]
            X = np.column_stack([e[k - j - 1:len(e) - j - 1, side] for j in range(k)])
            Xc, yc = X - X.mean(0), y - y.mean()
            beta = np.linalg.lstsq(np.vstack([Xc, math.sqrt(self.ridge) * np.eye(k)]),
                                   np.r_[yc, np.zeros(k)], rcond=None)[0]
            recent = e[::-1][:k, side] - X.mean(0)
            v = float(beta @ recent)
            out[side] = float(np.clip(v, -self.scale, self.scale)) if math.isfinite(v) else 0.0
        return out

    def bounds(self) -> tuple:
        m = self._ma()
        lo, hi = float(-(self.q[0] + m[0])), float(self.q[1] + m[1])
        if lo > hi:                                        # never serialise a crossed interval
            lo = hi = 0.5 * (lo + hi)
        return lo, hi

    def issue_state(self) -> tuple:
        return self.bounds()

    def observe(self, score: float, issued: tuple | None = None, w: float = 1.0) -> tuple:
        s = _fin("score", score)
        if issued is None:
            lo, hi = self.bounds()
        else:
            if len(issued) != 2:
                raise ValueError("issued bounds must be (lower, upper)")
            lo, hi = _fin("issued lower", issued[0]), _fin("issued upper", issued[1])
            if lo > hi:
                raise ValueError("issued bounds are crossed")
        w = _weight(w)
        a2 = self.alpha / 2.0
        self.q[0] += self.gamma * self.scale * w * (float(s < lo) - a2)
        self.q[1] += self.gamma * self.scale * w * (float(s > hi) - a2)
        self._hist.append((-s, s))
        del self._hist[:-max(4 * self.warmup, 8 * self.h)]
        self.n += 1
        return self.bounds()


AcMCP = SignedResidualLagTracker      # deprecated name (it is not the reference AcMCP)


def replay_online_quality(pit, asof, label_available, h, *, methods=("noop", "conformal_pid", "agaci", "multiqt",
                                                                   "acmcp"),
                          targets=(0.5, 0.8, 0.95), group=None, d=None, score_from=None) -> dict:
    """Interval-level quality of online central-PIT calibrators on the same matured events (research diagnostic).
    Per method and target: online coverage, lower / upper miss rates, mean issued level (the central width in PIT
    units) and the PIT-unit interval score IS = level + (2 / alpha) * distance outside. This is NOT a return-domain
    interval score, CRPS, NLL or Brier: an interval overlay cannot be scored as a distribution. ``noop`` = the raw law
    at the nominal level (the only uncalibrated control; there is no separate "static" arm). ``score_from``: issue
    time (ns) from which rows are scored; earlier rows only warm the state (a time boundary, never splitting a
    timestamp). Inputs are validated exactly as in ``replay_online_coverage`` (also for noop-only calls); an empty
    scored segment returns status NO_SUPPORT with null metrics."""
    u, a, la, hh, _, _ = validate_replay_input(pit, asof, label_available, h, targets, group, d)
    tg = tuple(float(t) for t in targets)
    if "static" in methods:
        raise ValueError("'static' is not a distinct arm here (it equals 'noop'); score a frozen calibrated law "
                         "separately")
    bad = [m for m in methods if m != "noop" and m not in ONLINE_REPLAY_METHODS]
    if bad or not methods or len(set(methods)) != len(methods):
        raise ValueError(f"methods must be unique names from noop + {ONLINE_REPLAY_METHODS}, got {methods}")
    keep = np.flatnonzero(a >= (_clock(score_from) if score_from is not None else np.iinfo(np.int64).min))
    if keep.size == 0:
        return {"status": "NO_SUPPORT", "reason": "no issue at or after score_from", "n": 0,
                "methods": {m: None for m in methods}}
    s = central_score(u)
    out = {"status": "OK", "n": int(keep.size), "methods": {}}
    for m in methods:
        if m == "noop":
            lv = {t: np.full(u.size, t) for t in tg}
        else:
            r = replay_online_coverage(u, a, la, hh, method=m, targets=tg, group=group, d=d)
            lv = {t: np.asarray(r["issued_level"][t], dtype=np.float64) for t in tg}
        row = {}
        for t in tg:
            L, x = lv[t][keep], u[keep]
            lo_b, hi_b = (1.0 - L) / 2.0, (1.0 + L) / 2.0
            dist = np.maximum(lo_b - x, 0.0) + np.maximum(x - hi_b, 0.0)
            row[t] = {"coverage": float(np.mean(s[keep] <= L)), "lower_miss": float(np.mean(x < lo_b)),
                      "upper_miss": float(np.mean(x > hi_b)), "mean_level": float(np.mean(L)),
                      "interval_score_pit": float(np.mean(L + 2.0 / (1.0 - t) * dist))}
        out["methods"][m] = row
    return out