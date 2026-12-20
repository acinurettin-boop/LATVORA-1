"""Significance of a paired forecast-quality difference under overlapping-horizon dependence (research / reports).

A forecast comparison on daily issue dates with horizon ``h`` has serially dependent loss differences: two issues less
than ``h`` days apart share part of the same outcome window.  Day clustering does not absorb that dependence.  This
module gives two checks on the per-day mean loss difference ``d_t`` (candidate minus reference, one value per issue
day, NaN-free):

* :func:`stationary_block_bootstrap` -- Politis & Romano (1994): resampled series made of blocks with geometric
  lengths of mean ``b``; ``b`` defaults to :func:`block_length` ``max(7, ceil(1.5 h))`` days;
* :func:`diebold_mariano` -- Diebold & Mariano (1995) with a Newey-West (Bartlett) long-run variance of ``lag >= h - 1``
  days (the MA(h - 1) dependence of an h-step loss difference) and the Harvey-Leybourne-Newbold small-sample factor.

Nothing here reads data or touches a model; the inputs are already-scored paired rows aggregated by issue day.
"""
from __future__ import annotations

import math

import numpy as np


def block_length(h: int, bar_seconds: float = 86400.) -> int:
    """Mean block length in days for a horizon of h bars at the supplied nominal resolution."""
    if not math.isfinite(bar_seconds) or bar_seconds <= 0 or h < 1:
        raise ValueError("positive horizon and finite bar duration required")
    return max(7, math.ceil(1.5 * h * bar_seconds / 86400.))


def daily_means(values: np.ndarray, days: np.ndarray) -> np.ndarray:
    """The per-day means of ``values`` in ascending day order (``days`` any integer day key)."""
    values, days = np.asarray(values, dtype=np.float64), np.asarray(days)
    uniq, inv = np.unique(days, return_inverse=True)
    return np.bincount(inv, weights=values, minlength=len(uniq)) / np.bincount(inv, minlength=len(uniq))


def stationary_block_bootstrap(d: np.ndarray, mean_block: float, *, n_draws: int = 2000, seed: int = 0,
                               stat=np.mean) -> dict:
    """Percentile 95 % interval and two-sided p-value of ``stat(d)`` (default: the mean) by the stationary bootstrap.

    The p-value is the share of centred bootstrap statistics at least as extreme as the observed one (the null of a
    zero mean difference)."""
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    if n < 2 or not np.isfinite(d).all():
        raise ValueError("need at least two finite daily values")
    if not mean_block >= 1.0:
        raise ValueError("mean block length must be >= 1")
    rng = np.random.default_rng(seed)
    p_new = 1.0 / float(mean_block)
    obs = float(stat(d))
    draws = np.empty(n_draws)
    for k in range(n_draws):
        idx = np.empty(n, dtype=np.int64)
        i = int(rng.integers(n))
        starts = rng.random(n) < p_new
        jumps = rng.integers(n, size=n)
        for t in range(n):
            if t and starts[t]:
                i = int(jumps[t])
            idx[t] = i
            i = (i + 1) % n                                         # circular wrap
        draws[k] = float(stat(d[idx]))
    centred = draws - draws.mean()
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = float((np.abs(centred) >= abs(obs)).mean())
    return {"stat": obs, "ci95": [float(lo), float(hi)], "p": p, "mean_block": float(mean_block), "n_days": n,
            "n_draws": int(n_draws)}


def newey_west_variance(d: np.ndarray, lag: int) -> float:
    """Bartlett-kernel long-run variance of ``d`` (the variance of ``sqrt(n) * mean(d)``)."""
    d = np.asarray(d, dtype=np.float64)
    e = d - d.mean()
    n = len(e)
    v = float(e @ e) / n
    for k in range(1, min(int(lag), n - 1) + 1):
        v += 2.0 * (1.0 - k / (lag + 1.0)) * float(e[k:] @ e[:-k]) / n
    return max(v, 0.0)


def diebold_mariano(d: np.ndarray, h: int, *, lag: int | None = None) -> dict:
    """DM statistic of ``mean(d) = 0`` with a Bartlett HAC variance (``lag`` default ``max(h - 1, 0)``) and the HLN
    small-sample correction; two-sided p-value from Student t with ``n - 1`` degrees of freedom."""
    from scipy import stats
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    if n < 3 or not np.isfinite(d).all():
        raise ValueError("need at least three finite daily values")
    lag = max(int(h) - 1, 0) if lag is None else int(lag)
    if h < 1:
        raise ValueError("h must be positive")
    if h >= n:
        return {"dm": 0.0, "p": 1.0, "lag": lag, "n_days": n}
    v = newey_west_variance(d, lag)
    if v <= 0.0:
        return {"dm": 0.0, "p": 1.0, "lag": lag, "n_days": n}
    dm = float(d.mean() / math.sqrt(v / n))
    hh = max(int(h), 1)
    hln = math.sqrt(max((n + 1 - 2 * hh + hh * (hh - 1) / n) / n, 1e-12))
    t = dm * hln
    return {"dm": t, "p": float(2.0 * stats.t.sf(abs(t), df=n - 1)), "lag": lag, "n_days": n}


def giacomini_white(d: np.ndarray, h: int, *, lag: int | None = None) -> dict:
    """Giacomini & White (2006) conditional predictive ability test of E[d_t | F_{t-1}] = 0 with instruments
    (1, d_{t-h}): Wald statistic n * zbar' Omega^-1 zbar ~ chi2(2), Omega the Bartlett HAC covariance of
    z_t = (d_t, d_t * d_{t-h}) (``lag`` default ``max(h - 1, 0)``)."""
    from scipy import stats
    d = np.asarray(d, dtype=np.float64)
    if len(d) < 5 or not np.isfinite(d).all():
        raise ValueError("need at least five finite daily values")
    if h < 1 or int(h) != h or len(d) - h <= 2:
        raise ValueError("need more mature rows than instruments and a positive integer horizon")
    h = int(h)
    z = np.column_stack([d[h:], d[h:] * d[:-h]])
    n = len(z)
    lag = max(int(h) - 1, 0) if lag is None else int(lag)
    zb = z.mean(0)
    e = z - zb
    om = e.T @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        g = e[k:].T @ e[:-k] / n
        om += (1.0 - k / (lag + 1.0)) * (g + g.T)
    try:
        w = float(n * zb @ np.linalg.solve(om, zb))
    except np.linalg.LinAlgError:
        return {"gw": 0.0, "p": 1.0, "lag": lag, "n_days": n}
    return {"gw": w, "p": float(stats.chi2.sf(w, df=2)), "lag": lag, "n_days": n,
            "sign": float(np.sign(zb[0]))}


def downside_diagnostics(returns, probability, *, pit=None, strict=True) -> dict:
    """One matched (delay, horizon) cell. Members use shape [seeds, forecasts].

    Supply P(return < 0) for strict scores or P(return <= 0) with strict=False.
    With PIT observations, report quantile-hit frequencies and conditional
    severity for the pooled predictive CDF. No threshold or weight fitting.
    """
    from scipy.stats import rankdata
    from .isotonic import corp_brier

    y = np.asarray(returns, dtype=np.float64)
    p = np.atleast_2d(np.asarray(probability, dtype=np.float64))
    if (y.ndim != 1 or not y.size or not np.isfinite(y).all() or p.ndim != 2 or not len(p)
            or p.shape[1] != y.size or not np.isfinite(p).all() or np.any((p < 0.) | (p > 1.))):
        raise ValueError("downside scores require finite aligned outcomes and probability rows")
    event = y < 0. if strict else y <= 0.
    score = p.mean(axis=0)
    n = int(event.sum())
    # AUC counts ties at half credit. AP updates once per distinct threshold.
    auc = ap = None
    if 0 < n < y.size:
        auc = float((rankdata(score)[event].sum() - n * (n + 1) / 2) / (n * (y.size - n)))
    if n:
        order = np.argsort(-score, kind="stable")
        end = np.r_[np.flatnonzero(np.diff(score[order])), y.size - 1]
        tp = np.cumsum(event[order])[end]
        ap = float(np.dot(np.diff(np.r_[0, tp]), tp / (end + 1)) / n)
    # Evaluate discrimination among moves separately. A high tie rate
    # can otherwise dominate the ranking for the binary complement.
    moving = y != 0.
    n_down = int((y < 0.).sum())
    n_up = int((y > 0.).sum())
    auc_nonflat = None
    if n_down and n_up:
        rank_sum = rankdata(score[moving])[y[moving] < 0.].sum()
        auc_nonflat = float((rank_sum - n_down * (n_down + 1) / 2) / (n_down * n_up))

    def at_threshold(threshold):
        alerts = score > threshold
        hits = int(np.count_nonzero(event & alerts))
        return (hits / n if n else None, hits / int(alerts.sum()) if alerts.any() else None)

    recall, precision = at_threshold(.5)
    recall_55, precision_55 = at_threshold(.55)
    ranks = [rankdata(row) for row in p if np.ptp(row) > 0.]
    rho = None
    if len(ranks) >= 2:
        rho = float(np.corrcoef(ranks)[np.triu_indices(len(ranks), 1)].mean())
    result = dict(event="negative" if strict else "nonpositive", n=int(y.size),
                  realised=float(event.mean()), predicted=float(score.mean()), auc=auc, average_precision=ap,
                  auc_nonflat=auc_nonflat, flat_rate=float((~moving).mean()),
                  recall=recall, precision=precision, recall_55=recall_55, precision_55=precision_55,
                  seed_spearman=rho, epistemic_down_std=float(p.std(axis=0).mean()),
                  **corp_brier(score, event))
    if pit is not None:
        u = np.atleast_2d(np.asarray(pit, dtype=np.float64))
        if u.shape != p.shape or not np.isfinite(u).all() or np.any((u < 0.) | (u > 1.)):
            raise ValueError("expected one aligned PIT row per member")
        pooled = u.mean(axis=0)
        result["left"] = {f"q{q:02d}": tail_calibration(
            pooled, np.full_like(pooled, q / 100.), pooled, q / 100., upper=False) for q in (1, 5, 10)}
    return result


def tail_calibration(pit_y: np.ndarray, cdf_t: np.ndarray, y: np.ndarray, t: float, *, upper: bool = True) -> dict:
    """Tail calibration at threshold ``t`` (Allen, Koh, Segers & Ziegel, JASA 2025): occurrence -- the mean predicted
    exceedance probability against the realised exceedance rate -- and severity -- the conditional PITs of the
    exceedances, (F(y) - F(t)) / (1 - F(t)) (upper) or F(y) / F(t) (lower), which are uniform for a tail-calibrated
    forecast (KS distance and the 80 % central coverage of the conditional PIT)."""
    u, ft, y = (np.asarray(x, dtype=np.float64) for x in (pit_y, cdf_t, y))
    exc = y > t if upper else y <= t
    p_exc = 1.0 - ft if upper else ft
    out = {"threshold": float(t), "upper": bool(upper), "n": int(len(y)), "n_exceed": int(exc.sum()),
           "rate_realised": float(exc.mean()) if len(y) else None, "rate_predicted": float(p_exc.mean()) if len(y) else None}
    if exc.sum() >= 5:
        den = np.maximum(p_exc[exc], 1e-12)
        cu = np.clip(((u[exc] - ft[exc]) if upper else u[exc]) / den, 0.0, 1.0)
        s = np.sort(cu)
        k = np.arange(1, len(s) + 1) / len(s)
        out.update(severity_ks=float(max(np.abs(k - s).max(), np.abs(s - (k - 1.0 / len(s))).max())),
                   severity_cov80=float(((cu >= 0.1) & (cu <= 0.9)).mean()), severity_mean=float(cu.mean()))
    return out
