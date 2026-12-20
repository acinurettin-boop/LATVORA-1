"""Drift monitor on the forecast ledger.

Reads the SETTLED rows of one model / bundle id (``Ledger.settled_rows``) and reports whether the forecasts have stopped
matching the outcomes.  It changes nothing: no weight, no calibration, no published number, no ledger row.  An alarm is
a recommendation for a person (``"core_refit"``:  loop L1); nothing here starts a training.

Every statistic is a pure function of arrays in time order (no torch; :func:`monitor_ledger` is the only function that
opens a ledger).  With ``u_t`` = the PIT of forecast ``t`` (``F_t(y_t)``, uniform on (0, 1) for a calibrated forecast) and
``s_t`` = its sCRPS:

``page_hinkley``      one-sided Page-Hinkley / CUSUM test for an INCREASE of the mean of ``s``.  ``z_t = (s_t - m0) / sd0``
                      with the reference mean / standard deviation of the first ``ph_ref_n`` rows (or given);
                      ``g_t = max(0, g_{t-1} + z_t - ph_delta)``; alarm at the first ``g_t > ph_lambda``.  (The classical
                      form ``m_t - min_{s<=t} m_s > lambda`` with ``m_t = sum (z_i - delta)`` is the same statistic.)
``coverage_test``     central ``coverage_level`` interval: ``hit_t = (1-L)/2 <= u_t <= (1+L)/2``; the coverage of the LAST
                      ``coverage_window`` rows against ``L`` by an exact two-sided binomial test; the rolling series'
                      minimum / maximum are reported for reading, not tested.
``kupiec``            unconditional coverage of the tail exceedances ``u_t < p`` (lower) and ``u_t > 1 - p`` (upper) for
                      every ``p`` of ``exceed_levels``: the likelihood-ratio statistic ``LR_uc`` (chi-square, 1 d.f.) is
                      reported with its asymptotic p-value; the DECISION uses the exact two-sided binomial p-value (the
                      chi-square approximation is poor when ``n p`` is small).  Skipped below ``min_expected`` expected
                      exceedances.
``christoffersen``    independence of the same exceedance indicators: first-order Markov likelihood ratio ``LR_ind``
                      (chi-square, 1 d.f.; reported with its asymptotic p-value) from the transition counts, counted
                      inside each series (one target stream and cell) and pooled.  The DECISION uses Fisher's exact
                      two-sided test of the 2 x 2 transition table (an exceedance following an exceedance is rare, so
                      the chi-square approximation over-rejects far in its tail).  Skipped below ``min_exceed``
                      exceedances.  With label windows given, only rows whose window does not overlap the previously
                      kept row of their series are used (:func:`non_overlapping`): overlapping h-bar labels cluster by
                      construction.
``pit_variance``      ``mean((u_t - 1/2)^2)`` against 1/12: under uniformity its standard error is ``sqrt(1 / (180 n))``;
                      two-sided normal test.  Above 1/12 = the forecast distribution is too narrow, below = too wide.
``aci``               a SHADOW adaptive-conformal tracker (Gibbs and Candes): ``a_{t+1} = a_t + gamma (a* - err_t)`` with
                      ``a* = 1 - coverage_level``, ``err_t = 1`` when ``u_t`` lies outside the central ``1 - a_t`` interval.
                      It only REPORTS the nominal level it would currently ask for to realise ``coverage_level``; it is
                      never applied to a forecast and raises no alarm.

Levels.  ``alpha`` (default 0.01) is the FAMILY level of the fixed-sample tests (coverage, Kupiec, Christoffersen, PIT
variance): each of the ``m`` tests that ran is decided at ``alpha / m`` (Bonferroni), so for independent rows of a
calibrated model the probability of any such alarm is at most about ``alpha``.  The Page-Hinkley alarm is sequential;
its defaults (``ph_delta = 0.5``, ``ph_lambda = 25`` reference standard deviations, ``ph_ref_n = 200``) were chosen by
simulation (the per-forecast sCRPS is right-skewed -- skewness about 1.9 for a calibrated Gaussian forecast -- and the
reference is estimated, so the Gaussian CUSUM tables do not apply); the measured false-alarm and detection numbers are
in ``rmf/tests/test_monitor.py``.
All rates assume INDEPENDENT rows: many instruments at one as-of and overlapping label windows are dependent, which
makes every test alarm more often than stated -- ``independent_only=True`` runs every test on the non-overlapping rows.

Recommendation: ``"none"`` without an alarm; ``"core_refit"`` when a level / scale alarm fired (Page-Hinkley, coverage,
Kupiec, PIT variance); ``"investigate"`` when only independence alarms fired (clustered exceedances are a dynamics
problem that refitting the scale level does not address) or when there are too few rows to test.

CLI: ``python rmf/scripts/monitor.py --ledger <file> --model-id <id> [--asof now|<ISO>] [--json <new file>] ...``.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np

PH, COVERAGE, KUPIEC, CHRISTOFFERSEN, PIT_VARIANCE = "page_hinkley", "coverage", "kupiec", "christoffersen", "pit_variance"
SCALE_TESTS = (PH, COVERAGE, KUPIEC, PIT_VARIANCE)        # an alarm of these recommends a core refit
REC_NONE, REC_REFIT, REC_INVESTIGATE = "none", "core_refit", "investigate"
TAILS = ("lower", "upper")
PIT_VAR_UNIFORM = 1.0 / 12.0
PIT_M2_SE2 = 1.0 / 180.0                                  # Var[(U - 1/2)^2] = 1/80 - 1/144 for U ~ Uniform(0, 1)
# thresholds (arguments of drift_report / monitor_ledger and of scripts/monitor.py), with their defaults
DEFAULTS = {
    "alpha": 0.01,                  # family level of the fixed-sample tests (Bonferroni over the tests that ran)
    "ph_delta": 0.5,                # Page-Hinkley allowance, in reference standard deviations of the sCRPS
    "ph_lambda": 25.0,              # Page-Hinkley threshold, in reference standard deviations
    "ph_ref_n": 200,                # earliest rows that fix the reference mean / sd (they are not tested)
    "coverage_level": 0.8,          # central interval whose coverage is tracked
    "coverage_window": 250,         # rows of the rolling window; the LAST window is tested
    "exceed_levels": (0.01, 0.05),  # tail exceedance levels (both tails)
    "min_expected": 5.0,            # Kupiec needs n * p >= this
    "min_exceed": 10,               # Christoffersen needs at least this many exceedances
    "aci_gamma": 0.005,             # step of the shadow adaptive-conformal tracker
    "min_rows": 100,                # below this many rows nothing is tested
}


class MonitorError(ValueError):
    """Invalid input of a monitor function (lengths, values outside their domain, thresholds)."""


# =================================================================================================
# distributions (no scipy)
# =================================================================================================
def chi2_sf_1(x: float) -> float:
    """Survival function of the chi-square distribution with 1 degree of freedom: ``erfc(sqrt(x / 2))``."""
    return 1.0 if not (x > 0.0) else math.erfc(math.sqrt(x / 2.0))


def normal_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def binom_log_pmf(n: int, p: float) -> np.ndarray:
    """``log P(X = k)`` for ``k = 0..n``, ``X ~ Binomial(n, p)``, ``0 < p < 1``."""
    k = np.arange(n + 1, dtype=np.float64)
    logfact = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1, dtype=np.float64)))])     # log k!, k = 0..n
    return logfact[n] - logfact - logfact[::-1] + k * math.log(p) + (n - k) * math.log1p(-p)


def binom_two_sided_p(k: int, n: int, p: float) -> float:
    """Exact two-sided binomial p-value of ``k`` successes in ``n`` trials under success probability ``p``: the total
    probability of every outcome that is at most as likely as ``k`` (the "minimum likelihood" rule, with the usual
    relative tolerance of 1e-7 on the likelihood)."""
    if not (0.0 < p < 1.0) or n <= 0 or not (0 <= k <= n):
        raise MonitorError("binom_two_sided_p needs 0 < p < 1, n >= 1 and 0 <= k <= n")
    lp = binom_log_pmf(int(n), float(p))
    return float(min(1.0, np.exp(lp[lp <= lp[int(k)] + 1e-7]).sum()))


def fisher_exact_p(table) -> float:
    """Fisher's exact two-sided p-value of a 2 x 2 table ``[[a, b], [c, d]]`` of counts: the total hypergeometric
    probability (margins fixed) of every table that is at most as likely as the observed one."""
    t = np.asarray(table, dtype=np.int64).reshape(2, 2)
    if (t < 0).any():
        raise MonitorError("fisher_exact_p needs non-negative counts")
    r1, c0, c1, n = int(t[1].sum()), int(t[:, 0].sum()), int(t[:, 1].sum()), int(t.sum())
    if n == 0 or r1 in (0, n) or c1 in (0, n):
        return 1.0
    lf = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1, dtype=np.float64)))])       # log k!

    def lchoose(a, b):
        return lf[a] - lf[b] - lf[a - b]

    k = np.arange(max(0, r1 - c0), min(r1, c1) + 1)                   # the possible values of the cell d
    lp = lchoose(c1, k) + lchoose(c0, r1 - k) - lchoose(n, r1)
    obs = lp[int(t[1, 1]) - int(k[0])]
    return float(min(1.0, np.exp(lp[lp <= obs + 1e-7]).sum()))


# =================================================================================================
# the statistics
# =================================================================================================
def _vec(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    if a.size and not np.isfinite(a).all():
        raise MonitorError(f"{name} holds non-finite values")
    return a


def _pit(u) -> np.ndarray:
    a = _vec(u, "pit")
    if a.size and (a.min() < 0.0 or a.max() > 1.0):
        raise MonitorError("pit values must lie in [0, 1]")
    return a


def _spread(ref: np.ndarray) -> float:
    """Sample standard deviation of a reference window; 0.0 when it is numerically constant (rounding noise of a
    constant series is not a spread)."""
    sd = float(ref.std(ddof=1)) if ref.size >= 2 else 0.0
    return sd if (math.isfinite(sd) and sd > 1e-12 * max(1.0, abs(float(ref.mean())))) else 0.0


def page_hinkley(x, *, delta: float = DEFAULTS["ph_delta"], lam: float = DEFAULTS["ph_lambda"],
                 ref_n: int | None = DEFAULTS["ph_ref_n"], ref_mean: float | None = None,
                 ref_sd: float | None = None) -> dict:
    """One-sided Page-Hinkley test for an increase of the mean of ``x`` (time order; module docstring).

    The reference is ``(ref_mean, ref_sd)`` when both are given (every row is then tested), else the mean and the
    sample standard deviation of the first ``ref_n`` rows (the test starts after them).  Returns ``{"alarm",
    "alarm_index"`` (0-based position in ``x`` of the first crossing, None without one), ``"alarm_after"`` (tested rows up to
    and including it), ``"statistic_max", "statistic_last", "n_tested", "ref_mean", "ref_sd", "ref_n", "delta", "lambda",
    "status"}``; ``status`` is ``"ok"`` or ``"insufficient"`` (no tested row, or a reference without spread)."""
    a = _vec(x, "x")
    if not (delta >= 0.0 and lam > 0.0):
        raise MonitorError("page_hinkley needs delta >= 0 and lam > 0")
    out = {"alarm": False, "alarm_index": None, "alarm_after": None, "statistic_max": None, "statistic_last": None,
           "n_tested": 0, "ref_mean": None, "ref_sd": None, "ref_n": 0, "delta": float(delta), "lambda": float(lam),
           "status": "insufficient"}
    if (ref_mean is None) != (ref_sd is None):
        raise MonitorError("give both ref_mean and ref_sd, or neither")
    if ref_mean is None:
        n0 = int(ref_n or 0)
        if n0 < 2 or a.size <= n0:
            return out
        m0, s0, start = float(a[:n0].mean()), _spread(a[:n0]), n0
    else:
        m0, s0, start, n0 = float(ref_mean), float(ref_sd), 0, 0
    out.update(ref_mean=m0, ref_sd=s0, ref_n=n0)
    if not (s0 > 0.0 and math.isfinite(s0)) or a.size <= start:
        return out
    z = (a[start:] - m0) / s0 - float(delta)
    # g_t = max(0, g_{t-1} + z_t) = c_t - min(0, min_{s<=t} c_s) with c = cumsum(z): the Page-Hinkley statistic
    c = np.cumsum(z)
    g = c - np.minimum(np.minimum.accumulate(c), 0.0)
    over = np.flatnonzero(g > float(lam))
    out.update(status="ok", n_tested=int(z.size), statistic_max=float(g.max()), statistic_last=float(g[-1]))
    if over.size:
        out.update(alarm=True, alarm_index=int(start + over[0]), alarm_after=int(over[0] + 1))
    return out


def central_hits(pit, level: float) -> np.ndarray:
    """``bool[n]``: the outcome lay inside the central ``level`` interval, ``(1 - level) / 2 <= u <= (1 + level) / 2``."""
    if not (0.0 < level < 1.0):
        raise MonitorError("coverage level must lie strictly inside (0, 1)")
    u = _pit(pit)
    return (u >= (1.0 - level) / 2.0) & (u <= (1.0 + level) / 2.0)


def rolling_mean(hits, window: int) -> np.ndarray:
    """Mean of every full window of ``window`` consecutive rows (``n - window + 1`` values; empty when ``n < window``)."""
    h = np.asarray(hits, dtype=np.float64).reshape(-1)
    w = int(window)
    if w < 1:
        raise MonitorError("window must be >= 1")
    if h.size < w:
        return np.zeros(0)
    c = np.concatenate([[0.0], np.cumsum(h)])
    return (c[w:] - c[:-w]) / w


def coverage_test(pit, *, level: float = DEFAULTS["coverage_level"], window: int = DEFAULTS["coverage_window"]) -> dict:
    """Rolling coverage of the central ``level`` interval (module docstring).  ``{"level", "window", "n", "overall",
    "last", "hits_last", "rolling_min", "rolling_max", "p_value", "status"}``; ``p_value`` is the exact two-sided binomial
    p-value of the LAST ``window`` rows (``status="insufficient"`` and no p-value with fewer rows)."""
    hit = central_hits(pit, level)
    n, w = int(hit.size), int(window)
    out = {"level": float(level), "window": w, "n": n, "overall": float(hit.mean()) if n else None, "last": None,
           "hits_last": None, "rolling_min": None, "rolling_max": None, "p_value": None, "status": "insufficient"}
    if n < w:
        return out
    roll = rolling_mean(hit, w)
    k = int(hit[-w:].sum())
    out.update(status="ok", last=k / w, hits_last=k, rolling_min=float(roll.min()), rolling_max=float(roll.max()),
               p_value=binom_two_sided_p(k, w, float(level)))
    return out


def exceedances(pit, p: float, tail: str = "lower") -> np.ndarray:
    """``bool[n]``: the outcome fell below the forecast's ``p`` quantile (``tail="lower"``: ``u < p``) or above its
    ``1 - p`` quantile (``"upper"``: ``u > 1 - p``)."""
    if tail not in TAILS:
        raise MonitorError(f"tail must be one of {TAILS}")
    if not (0.0 < p < 0.5):
        raise MonitorError("an exceedance level must lie in (0, 0.5)")
    u = _pit(pit)
    return u < p if tail == "lower" else u > 1.0 - p


def _xlogy(x: float, y: float) -> float:
    return 0.0 if x == 0 else x * math.log(y)


def kupiec(hits, p: float, *, min_expected: float = DEFAULTS["min_expected"]) -> dict:
    """Kupiec's proportion-of-failures test of ``H0: P(hit) = p``.  ``LR_uc = -2 log[(1-p)^(n-x) p^x] + 2 log[(1-x/n)^(n-x)
    (x/n)^x]`` (asymptotically chi-square with 1 d.f.: ``p_value_lr``); ``p_value`` is the exact two-sided binomial one.
    ``status="insufficient"`` (no p-value) when ``n p < min_expected``."""
    h = np.asarray(hits, dtype=bool).reshape(-1)
    n, x = int(h.size), int(h.sum())
    out = {"p": float(p), "n": n, "exceedances": x, "rate": x / n if n else None, "expected": n * float(p), "lr": None,
           "p_value_lr": None, "p_value": None, "status": "insufficient"}
    if n == 0 or n * p < min_expected:
        return out
    pi = x / n
    lr = -2.0 * (_xlogy(n - x, 1.0 - p) + _xlogy(x, p)) + 2.0 * (_xlogy(n - x, 1.0 - pi) + _xlogy(x, pi))
    out.update(status="ok", lr=float(max(lr, 0.0)), p_value_lr=chi2_sf_1(lr), p_value=binom_two_sided_p(x, n, float(p)))
    return out


def transition_counts(hits, series=None) -> np.ndarray:
    """``[[n00, n01], [n10, n11]]``: transitions between consecutive rows of the same series (``series``: one id per row;
    None = one series).  Rows are in time order; the pairs never straddle two series."""
    h = np.asarray(hits, dtype=bool).reshape(-1)
    out = np.zeros((2, 2), dtype=np.int64)
    if h.size < 2:
        return out
    if series is None:
        a, b = h[:-1], h[1:]
    else:
        s = np.asarray(series).reshape(-1)
        if s.shape[0] != h.shape[0]:
            raise MonitorError("series must hold one id per row")
        order = np.argsort(s, kind="stable")              # stable: the time order inside every series is kept
        hs, ss = h[order], s[order]
        same = ss[1:] == ss[:-1]
        a, b = hs[:-1][same], hs[1:][same]
    np.add.at(out, (a.astype(np.int64), b.astype(np.int64)), 1)
    return out


def christoffersen(hits, series=None, *, min_exceed: int = DEFAULTS["min_exceed"]) -> dict:
    """Christoffersen's independence test: ``H0`` = the probability of an exceedance does not depend on whether the
    previous row of the same series was one.  ``LR_ind = 2 [log L(pi01, pi11) - log L(pi)]`` from the transition counts
    (asymptotically chi-square with 1 d.f.: ``p_value_lr``); ``p_value`` is Fisher's exact two-sided p-value of the
    transition table (:func:`fisher_exact_p`).  ``status="insufficient"`` with fewer than ``min_exceed`` exceedances among
    the transitions' second rows or without a transition out of an exceedance."""
    c = transition_counts(hits, series)
    n00, n01, n10, n11 = (int(v) for v in c.reshape(-1))
    n = n00 + n01 + n10 + n11
    out = {"n_transitions": n, "n00": n00, "n01": n01, "n10": n10, "n11": n11, "pi01": None, "pi11": None, "lr": None,
           "p_value_lr": None, "p_value": None, "status": "insufficient"}
    if n01 + n11 < int(min_exceed) or n10 + n11 == 0 or n00 + n01 == 0:
        return out
    pi01, pi11, pi = n01 / (n00 + n01), n11 / (n10 + n11), (n01 + n11) / n
    l0 = _xlogy(n00 + n10, 1.0 - pi) + _xlogy(n01 + n11, pi)
    l1 = _xlogy(n00, 1.0 - pi01) + _xlogy(n01, pi01) + _xlogy(n10, 1.0 - pi11) + _xlogy(n11, pi11)
    lr = max(2.0 * (l1 - l0), 0.0)
    out.update(status="ok", pi01=pi01, pi11=pi11, lr=float(lr), p_value_lr=chi2_sf_1(lr), p_value=fisher_exact_p(c))
    return out


def pit_variance_test(pit) -> dict:
    """PIT dispersion against the uniform 1/12 (module docstring).  ``{"n", "second_moment"`` (mean of ``(u - 1/2)^2``),
    ``"variance"`` (sample variance about the sample mean), ``"mean", "expected", "z", "p_value", "direction"}`` with
    ``direction`` ``"too_narrow"`` (second moment above 1/12: outcomes fall in the tails) or ``"too_wide"``."""
    u = _pit(pit)
    n = int(u.size)
    if n < 2:
        return {"n": n, "second_moment": None, "variance": None, "mean": None, "expected": PIT_VAR_UNIFORM, "z": None,
                "p_value": None, "direction": None, "status": "insufficient"}
    m2 = float(((u - 0.5) ** 2).mean())
    z = (m2 - PIT_VAR_UNIFORM) / math.sqrt(PIT_M2_SE2 / n)
    return {"n": n, "second_moment": m2, "variance": float(u.var(ddof=1)), "mean": float(u.mean()),
            "expected": PIT_VAR_UNIFORM, "z": float(z), "p_value": normal_two_sided_p(z),
            "direction": "too_narrow" if m2 > PIT_VAR_UNIFORM else "too_wide", "status": "ok"}


def aci_tracker(pit, *, target: float = DEFAULTS["coverage_level"], gamma: float = DEFAULTS["aci_gamma"]) -> dict:
    """Shadow adaptive conformal inference (module docstring): the miscoverage level ``a_t`` it would use, started at
    ``1 - target``.  ``{"target", "gamma", "n", "level"`` (the nominal central level ``1 - a`` it would ask for NOW, clipped
    to [0, 1]), ``"level_mean_last"`` (mean over the last 100 steps), ``"level_min", "level_max", "shadow_coverage"`` (the
    realised coverage of its own intervals), ``"nominal_coverage"`` (the realised coverage of the fixed ``target``
    interval)}``.  A level ABOVE the target means the forecast intervals are too narrow.  Nothing is applied."""
    if not (0.0 < target < 1.0) or not (gamma > 0.0):
        raise MonitorError("aci_tracker needs 0 < target < 1 and gamma > 0")
    u = _pit(pit)
    a_star = 1.0 - float(target)
    a, n = a_star, int(u.size)
    levels, errs = np.empty(n), np.empty(n)
    for t in range(n):
        ac = min(max(a, 0.0), 1.0)                         # a <= 0: the whole line (never an error); a >= 1: empty set
        err = 1.0 if (ac >= 1.0 or (ac > 0.0 and not (ac / 2.0 <= u[t] <= 1.0 - ac / 2.0))) else 0.0
        levels[t], errs[t] = 1.0 - ac, err
        a += float(gamma) * (a_star - err)
    return {"target": float(target), "gamma": float(gamma), "n": n, "level": float(1.0 - min(max(a, 0.0), 1.0)),
            "level_mean_last": float(levels[-100:].mean()) if n else None,
            "level_min": float(levels.min()) if n else None, "level_max": float(levels.max()) if n else None,
            "shadow_coverage": float(1.0 - errs.mean()) if n else None,
            "nominal_coverage": float(central_hits(u, target).mean()) if n else None,
            "applied": False}


def non_overlapping(start, end, series=None) -> np.ndarray:
    """``bool[n]``: a greedy subsequence whose label windows ``[start, end)`` do not overlap inside a series -- a row is
    kept when its ``start`` is not before the ``end`` of the previously kept row of its series.  Rows in time order."""
    s, e = np.asarray(start, dtype=np.int64).reshape(-1), np.asarray(end, dtype=np.int64).reshape(-1)
    if s.shape != e.shape:
        raise MonitorError("start and end must have the same length")
    ids = np.zeros(s.shape[0], dtype=np.int64) if series is None else np.unique(np.asarray(series).reshape(-1),
                                                                               return_inverse=True)[1]
    keep = np.zeros(s.shape[0], dtype=bool)
    last: dict[int, int] = {}
    for i in range(s.shape[0]):
        g = int(ids[i])
        if g not in last or int(s[i]) >= last[g]:
            keep[i] = True
            last[g] = int(e[i])
    return keep


# =================================================================================================
# the report
# =================================================================================================
def _thresholds(kw: Mapping) -> dict:
    unknown = sorted(set(kw) - set(DEFAULTS))
    if unknown:
        raise MonitorError(f"unknown threshold(s) {unknown}; the thresholds are {sorted(DEFAULTS)}")
    th = {**DEFAULTS, **kw}
    th["exceed_levels"] = tuple(float(p) for p in th["exceed_levels"])
    if not (0.0 < th["alpha"] < 1.0):
        raise MonitorError("alpha must lie strictly inside (0, 1)")
    return th


def drift_report(pit, scrps=None, *, series=None, cell=None, label_start=None, label_end=None,
                 independent_only: bool = False, **thresholds) -> dict:
    """The monitor's report from arrays in TIME ORDER (one entry per settled forecast).

    ``pit [n]``; ``scrps [n]`` (None / NaN entries = unknown standardiser: those rows are left out of the Page-Hinkley
    series only); ``series [n]`` ids of the sequences the independence test counts its transitions in (None = one);
    ``cell [n]`` ids of the query cells: the sCRPS is standardised per cell with that cell's reference rows before the
    Page-Hinkley statistic is formed (None = one cell); ``label_start`` / ``label_end [n]``: the label window of every
    row (as-of and exit availability) -- given, the independence test (and with ``independent_only`` every test) uses
    only :func:`non_overlapping` rows.  ``thresholds``: the keys of :data:`DEFAULTS`.

    Returns ``{"n", "n_used", "thresholds", "tests": {...}, "aci": {...}, "alarms": [...], "recommendation", "notes"}``.
    Every alarm is ``{"test", "detail", "statistic", "p_value", "threshold"}``."""
    th = _thresholds(thresholds)
    u_all = _pit(pit)
    n_all = int(u_all.size)

    def col(x, name, dtype=None):
        if x is None:
            return None
        a = np.asarray(x).reshape(-1) if dtype is None else np.asarray(x, dtype=dtype).reshape(-1)
        if a.shape[0] != n_all:
            raise MonitorError(f"{name} must hold one entry per row ({n_all}), got {a.shape[0]}")
        return a

    s_all, ser, cel = col(scrps, "scrps", np.float64), col(series, "series"), col(cell, "cell")
    ls, le = col(label_start, "label_start", np.int64), col(label_end, "label_end", np.int64)
    if (ls is None) != (le is None):
        raise MonitorError("give both label_start and label_end, or neither")
    indep = non_overlapping(ls, le, ser) if ls is not None else np.ones(n_all, dtype=bool)
    notes = []
    if independent_only and ls is None:
        raise MonitorError("independent_only=True needs label_start / label_end")
    use = indep if independent_only else np.ones(n_all, dtype=bool)
    u = u_all[use]
    n = int(u.size)
    rep = {"n": n_all, "n_used": n, "n_non_overlapping": int(indep.sum()), "independent_only": bool(independent_only),
           "thresholds": {k: (list(v) if isinstance(v, tuple) else v) for k, v in th.items()}, "tests": {}, "aci": None,
           "alarms": [], "recommendation": REC_NONE, "notes": notes}
    if n < int(th["min_rows"]):
        notes.append(f"{n} settled rows < min_rows = {th['min_rows']}: nothing was tested")
        rep["recommendation"] = REC_INVESTIGATE if n_all else REC_NONE
        if not n_all:
            notes.append("no settled row of this model: nothing to monitor yet")
        return rep
    tests, alarms, fixed = rep["tests"], rep["alarms"], []

    # ---- Page-Hinkley on the per-forecast sCRPS (standardised per cell with the reference rows) ----------------
    if s_all is not None:
        ok = use & np.isfinite(s_all)
        rows = np.flatnonzero(ok)                           # positions of the sCRPS rows in the caller's arrays
        s = s_all[ok]
        c = np.zeros(s.size, dtype=np.int64) if cel is None else np.unique(cel[ok], return_inverse=True)[1]
        n0 = int(th["ph_ref_n"])
        z = np.full(s.size, np.nan)
        skipped = 0
        if s.size > n0 >= 2:
            for g in np.unique(c):
                m = c == g
                ref = s[:n0][m[:n0]]
                if not (_spread(ref) > 0):                 # no reference row of this cell, or no spread
                    skipped += int(m[n0:].sum())
                    continue
                z[m] = (s[m] - ref.mean()) / _spread(ref)
            fin = np.isfinite(z[n0:])
            ph = page_hinkley(z[n0:][fin], delta=th["ph_delta"], lam=th["ph_lambda"], ref_mean=0.0, ref_sd=1.0)
            if ph["alarm"]:                                 # alarm_index: the row of the CALLER's arrays
                ph["alarm_index"] = int(rows[n0:][fin][ph["alarm_index"]])
            ph.update(ref_n=n0, ref_mean=float(s[:n0].mean()), ref_sd=float(s[:n0].std(ddof=1)),
                      rows_without_cell_reference=skipped, mean_tested=float(s[n0:].mean()), n_scrps=int(s.size))
        else:                                               # too few rows for a reference: status "insufficient"
            ph = page_hinkley(s, delta=th["ph_delta"], lam=th["ph_lambda"], ref_n=max(n0, int(s.size)))
        tests[PH] = ph
        if ph["alarm"]:
            alarms.append({"test": PH, "detail": f"sCRPS mean increased: alarm {ph['alarm_after']} rows after the "
                                                 f"reference window of {n0}", "statistic": ph["statistic_max"],
                           "p_value": None, "threshold": ph["lambda"]})
    else:
        notes.append("no sCRPS given: the Page-Hinkley test did not run")

    # ---- fixed-sample tests (decided together at alpha / m) ---------------------------------------------------
    cov = coverage_test(u, level=th["coverage_level"], window=min(int(th["coverage_window"]), n))
    tests[COVERAGE] = cov
    if cov["status"] == "ok":
        fixed.append((COVERAGE, f"coverage of the central {cov['level']:g} interval over the last {cov['window']} rows "
                                f"= {cov['last']:.4f}", cov["last"], cov["p_value"]))
    tests[KUPIEC], tests[CHRISTOFFERSEN] = {}, {}
    ser_i = None if ser is None else ser[indep]
    for p in th["exceed_levels"]:
        for tail in TAILS:
            key = f"{tail}_{p:g}"
            k = kupiec(exceedances(u, p, tail), p, min_expected=th["min_expected"])
            tests[KUPIEC][key] = k
            if k["status"] == "ok":
                fixed.append((KUPIEC, f"{tail} {p:g} exceedance rate {k['rate']:.4f} ({k['exceedances']} of {k['n']})",
                              k["lr"], k["p_value"]))
            ch = christoffersen(exceedances(u_all[indep], p, tail), ser_i, min_exceed=th["min_exceed"])
            tests[CHRISTOFFERSEN][key] = ch
            if ch["status"] == "ok":
                fixed.append((CHRISTOFFERSEN, f"{tail} {p:g} exceedances cluster: P(hit | hit) = {ch['pi11']:.4f}, "
                                              f"P(hit | no hit) = {ch['pi01']:.4f}", ch["lr"], ch["p_value"]))
    pv = pit_variance_test(u)
    tests[PIT_VARIANCE] = pv
    fixed.append((PIT_VARIANCE, f"PIT second moment {pv['second_moment']:.5f} against 1/12 = {PIT_VAR_UNIFORM:.5f} "
                                f"({pv['direction']})", pv["z"], pv["p_value"]))
    level = float(th["alpha"]) / max(len(fixed), 1)
    rep["fixed_tests_run"], rep["per_test_level"] = len(fixed), level
    for name, detail, stat, p_value in fixed:
        if p_value < level:
            alarms.append({"test": name, "detail": detail, "statistic": stat, "p_value": p_value, "threshold": level})
    rep["aci"] = aci_tracker(u, target=th["coverage_level"], gamma=th["aci_gamma"])
    if alarms:
        rep["recommendation"] = REC_REFIT if any(a["test"] in SCALE_TESTS for a in alarms) else REC_INVESTIGATE
    if ls is None:
        notes.append("no label windows given: the independence test used every row (overlapping labels cluster by "
                     "construction)")
    return rep


def monitor_ledger(ledger, model_id: str, *, asof=None, evidence: str | None = None, label_cfg=None,
                   independent_only: bool = False, **thresholds) -> dict:
    """The drift report of ``model_id`` (a model or bundle id) from the settled rows of ``ledger`` as known at ``asof``
    (None = the ledger clock now).  ``evidence``: one evidence class (default ``"live"``: verified forward rows only);
    ``label_cfg``: the label span rule (``Ledger.settled_rows``).  The rows of every ``(d, h)`` cell are put into one
    series in the order their outcomes became available; ``series`` = (target stream, cell), label window = [as-of,
    availability of the exit bar).  The ledger is only read."""
    from .ledger import CLASS_LIVE, _scrps_by_rule          # lazy: ledger imports the API (torch)

    if not (isinstance(model_id, str) and model_id):
        raise MonitorError("model_id must be a non-empty string (the monitor follows ONE model or bundle)")
    ev = CLASS_LIVE if evidence is None else evidence
    cells = ledger.settled_rows(asof, evidence=ev, label_cfg=label_cfg, model_id=model_id)
    keys = sorted(cells)
    parts = {k: [] for k in ("pit", "scrps", "standardiser_rule", "exit_due", "asof", "cell", "fid", "stream")}
    for ci, key in enumerate(keys):
        c = cells[key]
        n = int(c["pit"].shape[0])
        parts["pit"].append(c["pit"])
        parts["scrps"].append(c["scrps"])
        parts["standardiser_rule"].append(c["standardiser_rule"])
        parts["exit_due"].append(c["exit_due"])
        parts["asof"].append(c["asof"])
        parts["cell"].append(np.full(n, ci, dtype=np.int64))
        parts["fid"].append(c.get("ref", c["forecast_id"]))     # the row's ledger reference (forecast_key, else id)
        parts["stream"].append(c["target_stream"])
    if keys:
        a = {k: np.concatenate(v) for k, v in parts.items()}
        order = np.lexsort((a["fid"].astype(str), a["exit_due"]))
        a = {k: v[order] for k, v in a.items()}
        series = np.array([f"{s}|{c}" for s, c in zip(a["stream"], a["cell"])], dtype=object)
        groups = _scrps_by_rule(a["standardiser_rule"], a["scrps"])
        scrps = a["scrps"] if len(groups) == 1 else None
        rep = drift_report(a["pit"], scrps, series=series, cell=a["cell"], label_start=a["asof"],
                           label_end=a["exit_due"], independent_only=independent_only, **thresholds)
        by_cell = []
        for ci, (d, h) in enumerate(keys):
            m = a["cell"] == ci
            cell_groups = _scrps_by_rule(a["standardiser_rule"][m], a["scrps"][m])
            by_cell.append({"d": int(d), "h": int(h), "n": int(m.sum()),
                            "scrps": cell_groups[0]["scrps"] if len(cell_groups) == 1 else None,
                            "scrps_by_standardiser_rule": cell_groups,
                            "coverage": float(central_hits(a["pit"][m], rep["thresholds"]["coverage_level"]).mean()),
                            "pit_second_moment": float(((a["pit"][m] - 0.5) ** 2).mean())})
        span = [int(a["exit_due"].min()), int(a["exit_due"].max())]
    else:
        rep = drift_report(np.zeros(0), np.zeros(0), **thresholds)
        by_cell, span, groups = [], None, []
    if len(groups) > 1:
        rep["notes"].append("mixed stored standardiser rules: no pooled sCRPS drift test")
    rep.update(scrps_by_standardiser_rule=groups, model_id=model_id, evidence=ev, asof=asof, by_dh=by_cell, outcome_span=span, changes_nothing=True)
    return rep


__all__ = ["DEFAULTS", "MonitorError", "page_hinkley", "central_hits", "rolling_mean", "coverage_test", "exceedances",
           "kupiec", "transition_counts", "christoffersen", "pit_variance_test", "aci_tracker", "non_overlapping",
           "drift_report", "monitor_ledger", "binom_two_sided_p", "fisher_exact_p", "chi2_sf_1", "REC_NONE", "REC_REFIT", "REC_INVESTIGATE"]
