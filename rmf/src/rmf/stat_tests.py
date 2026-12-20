"""Forecast-comparison tests and drift statistics for the 3-tier validation protocol (opt-in, offline).

- ``diebold_mariano``: H0 equal expected loss; Newey-West HAC variance (Bartlett, lag = h - 1 or a rule of thumb)
  with the Harvey-Leybourne-Newbold small-sample correction; or day-block clustering when ``blocks`` is given.
- ``giacomini_white``: conditional predictive ability (Giacomini & White 2006): Wald test of E[h_t * d_{t+h}] = 0 with
  instruments h_t = (1, d_t) by default; for h > 1 the covariance is Newey-West (Bartlett) with lag h - 1.
- ``model_confidence_set``: Hansen, Lunde & Nason (2011) MCS with the T_max statistic and a circular block bootstrap;
  returns the surviving models and their MCS p-values.
- ``pesaran_timmermann``: Pesaran & Timmermann (1992) directional-accuracy test (sign independence, one-sided).
- ``psi``: population stability index of a feature between a reference and a recent window (decile bins of the
  reference); ``mmd_linear``: the linear-time unbiased MMD^2 (Gretton et al. 2012) with a Gaussian kernel (median
  bandwidth) for representation drift.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def _paired(a, b, name="loss"):
    """Two one-dimensional vectors of the same length (no broadcasting: an unpaired comparison is refused)."""
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError(f"{name}: paired one-dimensional vectors of equal length required, got {x.shape} and {y.shape}")
    return x, y


def pesaran_timmermann(pred, actual) -> dict:
    """Pesaran & Timmermann (1992) test of directional accuracy: H0 the predicted and realised signs are independent.

    ``P`` = hit rate of sign(pred) vs sign(actual) (zero counts as down), ``P*`` = the hit rate expected under
    independence from the two marginal up-shares, ``PT = (P - P*) / sqrt(Var(P) - Var(P*))`` and the one-sided
    p-value of N(0, 1) (skill: PT > 0).  Unlike the raw hit rate it does not reward a forecast that is always "up" in
    a rising market.  A one-signed forecast or outcome (no variation) has no test: ``pt`` / ``p`` are None.
    Observations are taken as independent (for overlapping h > 1 outcomes use the result as descriptive)."""
    x, y = _paired(pred, actual, "pesaran_timmermann")
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok] > 0, y[ok] > 0
    n = int(len(x))
    out = {"n": n, "hit_rate": None, "p_star": None, "pt": None, "p": None}
    if n < 2:
        return out
    p_hat = float((x == y).mean())
    py, px = float(y.mean()), float(x.mean())
    p_star = py * px + (1.0 - py) * (1.0 - px)
    out.update(hit_rate=p_hat, p_star=p_star)
    if px in (0.0, 1.0) or py in (0.0, 1.0):
        return out
    v_p = p_star * (1.0 - p_star) / n
    v_ps = ((2 * py - 1) ** 2 * px * (1 - px) / n + (2 * px - 1) ** 2 * py * (1 - py) / n
            + 4 * py * px * (1 - py) * (1 - px) / n ** 2)
    den = v_p - v_ps
    if not den > 0:
        return out
    pt = (p_hat - p_star) / math.sqrt(den)
    out.update(pt=float(pt), p=float(stats.norm.sf(pt)))
    return out


def _nw_var(d, lag: int) -> float:
    d = d - d.mean()
    n = len(d)
    v = float(d @ d) / n
    for k in range(1, lag + 1):
        v += 2.0 * (1.0 - k / (lag + 1)) * float(d[k:] @ d[:-k]) / n
    return max(v, 1e-300)


def diebold_mariano(loss_a, loss_b, *, h: int = 1, lag: int | None = None, blocks=None) -> dict:
    """d = loss_a - loss_b (negative mean: A is better)."""
    la, lb = _paired(loss_a, loss_b, "diebold_mariano")
    if isinstance(h, bool) or int(h) != h or h < 1:
        raise ValueError("h must be an integer >= 1")
    if lag is not None and (isinstance(lag, bool) or int(lag) != lag or lag < 0):
        raise ValueError("lag must be an integer >= 0")
    if blocks is not None and np.asarray(blocks).shape != la.shape:
        raise ValueError("blocks must give one cluster label per loss row")
    d = la - lb
    ok = np.isfinite(d)
    d = d[ok]
    n = len(d)
    if lag is not None and n >= 2 and lag >= n:
        raise ValueError(f"lag {lag} must be < n = {n}")
    if n < 2 or (blocks is None and h >= n):
        return {"mean_diff": float(d.mean()) if n else 0., "stat": 0., "p_value": 1., "n": n}
    if blocks is not None:
        b = np.asarray(blocks)[ok]
        _, inv = np.unique(b, return_inverse=True)
        s = np.bincount(inv, weights=d - d.mean())
        G = len(s)
        if G < 2:                                # one cluster: no variance estimate, no evidence either way
            return {"mean_diff": float(d.mean()) if n else float("nan"), "stat": 0.0, "p_value": 1.0, "n": n}
        var = (G / (G - 1)) * float(s @ s) / n / n           # cluster-robust with the finite-G correction
        if var <= 0.0:
            return {"mean_diff": float(d.mean()), "stat": None, "p_value": None, "n": n,
                    "status": "UNRESOLVED_ZERO_VARIANCE"}
        dof = G - 1
        hln = 1.0
    else:
        lag = min(max(h - 1, int(math.floor(4 * (n / 100.0) ** (2 / 9)))), n - 1) if lag is None else int(lag)
        var = _nw_var(d, lag) / n
        dof = n - 1
        hln = math.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-12))
    if float(np.ptp(d)) == 0.0:                  # constant differential: no variance, no p-value to report
        return {"mean_diff": float(d.mean()), "stat": None, "p_value": None, "n": n, "status": "UNRESOLVED_CONSTANT"}
    stat = hln * d.mean() / math.sqrt(max(var, 1e-300))
    p = 2.0 * stats.t.sf(abs(stat), df=max(dof, 1))
    return {"mean_diff": float(d.mean()), "stat": float(stat), "p_value": float(p), "n": n}


def giacomini_white(loss_a, loss_b, instruments=None, *, h: int = 1) -> dict:
    if isinstance(h, bool) or int(h) != h or h < 1:
        raise ValueError("h must be an integer >= 1")
    h = int(h)
    la, lb = _paired(loss_a, loss_b, "giacomini_white")
    d = la - lb
    if instruments is None:
        if len(d) <= h:
            raise ValueError(f"giacomini_white: {len(d)} loss differentials, at least h + 1 = {h + 1} needed")
        H = np.c_[np.ones(len(d) - h), d[:-h]]
        y = d[h:]
    else:
        H = np.asarray(instruments, dtype=np.float64)
        H = H.reshape(len(H), -1)
        if len(H) != len(d):
            # positional tail alignment silently paired instruments with the wrong losses (V3 BUG-08): the caller
            # must pass one instrument row per loss row, already lagged on its own time keys
            raise ValueError(f"giacomini_white: {len(H)} instrument rows for {len(d)} loss rows (key-aligned rows "
                             "required)")
        y = d
    ok = np.isfinite(y) & np.isfinite(H).all(1)
    Z = H[ok] * y[ok, None]
    n, q = Z.shape
    if n <= q:
        raise ValueError(f"giacomini_white: {n} usable rows for {q} instruments")
    zbar = Z.mean(0)
    Zc = Z - zbar
    omega = Zc.T @ Zc / n
    for k in range(1, h):                       # HAC: the h-step loss differentials overlap (MA(h - 1))
        g = Zc[k:].T @ Zc[:-k] / n
        omega += (1.0 - k / h) * (g + g.T)
    ev = np.linalg.eigvalsh(0.5 * (omega + omega.T))
    if ev.min() <= 1e-12 * max(ev.max(), 1e-300) or ev.max() <= 0:
        # a rank-deficient HAC covariance has no Wald statistic: pinv would report stat 0 / p 1 (V4-B09)
        return {"stat": None, "p_value": None, "n": int(n), "q": int(q), "status": "UNRESOLVED_SINGULAR",
                "rank": int(np.sum(ev > 1e-12 * max(ev.max(), 1e-300)))}
    stat = float(n * zbar @ np.linalg.solve(omega, zbar))
    return {"stat": stat, "p_value": float(stats.chi2.sf(stat, q)), "n": int(n), "q": int(q)}


def _block_idx(n, block, rng):
    """Circular block bootstrap (Politis & Romano 1992): every start is equally likely, blocks wrap around."""
    k = int(math.ceil(n / block))
    starts = rng.integers(0, n, size=k)
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n


def model_confidence_set(losses, *, alpha: float = 0.1, block: int = 21, n_boot: int = 1000, seed: int = 0) -> dict:
    """losses [T, M] (lower is better) -> {"included": [...], "p_values": [...], "eliminated_order": [...]}."""
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    for k, v, lo in (("block", block, 1), ("n_boot", n_boot, 100)):
        if isinstance(v, bool) or int(v) != v or v < lo:
            raise ValueError(f"{k} must be an integer >= {lo}")
    L = np.asarray(losses, dtype=np.float64)
    if L.ndim != 2 or L.shape[1] == 0:
        raise ValueError("expected a nonempty matrix of model losses")
    L = L[np.isfinite(L).all(1)]
    T, M = L.shape
    if T < 2:
        raise ValueError("need at least two finite paired rows for model comparison")
    rng = np.random.default_rng(seed)
    idx = np.stack([_block_idx(T, block, rng) for _ in range(n_boot)])
    alive = list(range(M))
    pvals = np.ones(M)
    order = []
    p_run = 0.0
    while len(alive) > 1:
        sub = L[:, alive]
        dbar_i = sub.mean(0) - sub.mean()                                     # mean relative loss
        boot = np.stack([sub[i].mean(0) - sub[i].mean() for i in idx])        # [B, m]
        var = ((boot - dbar_i) ** 2).mean(0)
        t = dbar_i / np.sqrt(np.maximum(var, 1e-300))
        tmax = t.max()
        tb = ((boot - dbar_i) / np.sqrt(np.maximum(var, 1e-300))).max(1)
        p = float((tb >= tmax).mean())
        p_run = max(p_run, p)
        if p >= alpha:
            break
        worst = alive[int(np.argmax(t))]
        pvals[worst] = p_run
        order.append(worst)
        alive.remove(worst)
    for a in alive:
        pvals[a] = 1.0 if len(alive) == 1 else p_run
    return {"included": alive, "p_values": pvals.tolist(), "eliminated_order": order}


def psi(reference, recent, bins: int = 10) -> float:
    r = np.asarray(reference, dtype=np.float64)
    c = np.asarray(recent, dtype=np.float64)
    r, c = r[np.isfinite(r)], c[np.isfinite(c)]
    if not r.size or not c.size:
        raise ValueError("PSI needs observations in both windows")
    if np.ptp(r) == 0.0:          # constant reference: bins {== value, != value}
        v = r[0]
        pr = np.array([1.0, 0.0]) + 1e-6
        f = float(np.mean(c == v))
        pc = np.array([f, 1.0 - f]) + 1e-6
        return float(((pc - pr) * np.log(pc / pr)).sum())
    if bins < 2:
        raise ValueError("PSI needs at least two bins")
    edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)))
    values = np.unique(r)
    if len(values) <= bins or len(edges) <= 2:
        # Keep a boundary even for rare binary events. Adjacent floats may have no midpoint.
        cuts = np.arange(1, len(values)) if len(values) <= bins else np.array([len(values) // 2])
        lo, hi = values[cuts - 1], values[cuts]
        mids = np.maximum(.5 * lo + .5 * hi, np.nextafter(lo, hi))
        edges = np.r_[-np.inf, mids, np.inf]
    edges[0], edges[-1] = -np.inf, np.inf
    pr = np.histogram(r, edges)[0] / max(len(r), 1) + 1e-6
    pc = np.histogram(c, edges)[0] / max(len(c), 1) + 1e-6
    return float(((pc - pr) * np.log(pc / pr)).sum())


def mmd_linear(x, y, bandwidth: float | None = None) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
    y = np.asarray(y, dtype=np.float64).reshape(len(y), -1)
    n = (min(len(x), len(y)) // 2) * 2
    x, y = x[:n], y[:n]
    if bandwidth is None:
        z = np.r_[x[:200], y[:200]]
        dd = ((z[:, None, :] - z[None, :, :]) ** 2).sum(-1)
        bandwidth = math.sqrt(max(np.median(dd[dd > 0]) / 2.0, 1e-12)) if (dd > 0).any() else 1.0
    k = lambda a, b: np.exp(-((a - b) ** 2).sum(-1) / (2 * bandwidth ** 2))   # noqa: E731
    x1, x2, y1, y2 = x[0::2], x[1::2], y[0::2], y[1::2]
    return float((k(x1, x2) + k(y1, y2) - k(x1, y2) - k(x2, y1)).mean())


def deflated_sharpe(sr: float, n_obs: int, sr_trials, *, skew: float = 0.0, kurt: float = 3.0) -> dict:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014): P(true SR > SR0) where SR0 is the expected maximum of
    the trials' Sharpe ratios under the null (per-period units throughout)."""
    t = np.asarray(sr_trials, dtype=np.float64)
    n = max(len(t), 2)
    g = 0.5772156649
    sd = float(t.std(ddof=1)) if len(t) > 1 else 0.0
    sr0 = sd * ((1 - g) * stats.norm.ppf(1 - 1.0 / n) + g * stats.norm.ppf(1 - 1.0 / (n * math.e)))
    den = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4.0 * sr * sr, 1e-12))
    z = (sr - sr0) * math.sqrt(max(n_obs - 1, 1)) / den
    return {"sr0": float(sr0), "dsr": float(stats.norm.cdf(z))}


def pbo(perf, n_splits: int = 8) -> dict:
    """Probability of backtest overfitting by combinatorially symmetric cross-validation (Bailey et al. 2017):
    perf [T, N] per-period performance of N configurations (higher is better)."""
    from itertools import combinations
    P = np.asarray(perf, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] < 2:
        raise ValueError("pbo needs perf [T, N] with N >= 2 configurations")
    if isinstance(n_splits, bool) or int(n_splits) != n_splits or n_splits < 2 or n_splits % 2 or n_splits > len(P):
        raise ValueError(f"n_splits must be an even integer in [2, T = {len(P)}]")
    if not np.isfinite(P).all():
        raise ValueError("pbo needs finite performance values")
    blocks = np.array_split(np.arange(len(P)), n_splits)
    logits = []
    for ins in combinations(range(n_splits), n_splits // 2):
        i_idx = np.concatenate([blocks[i] for i in ins])
        o_idx = np.concatenate([blocks[i] for i in range(n_splits) if i not in ins])
        best = int(np.argmax(P[i_idx].mean(0)))
        oos = P[o_idx].mean(0)
        w = (stats.rankdata(oos)[best]) / (P.shape[1] + 1)
        logits.append(math.log(w / (1 - w)))
    lg = np.asarray(logits)
    # a tie at the out-of-sample median (logit exactly 0, e.g. identical configurations) counts half
    return {"pbo": float((lg < 0).mean() + 0.5 * (lg == 0).mean()), "n_combinations": len(lg)}


def cpcv_splits(n: int, n_groups: int = 6, k_test: int = 2, embargo: int = 0, purge: int = 0) -> list[dict]:
    """Combinatorial purged CV (Lopez de Prado 2018): every choice of k_test of n_groups contiguous groups is a test
    set; training rows within ``purge`` rows before a test group (labels that reach into it: the label horizon in rows)
    and within ``embargo`` rows after it are dropped."""
    from itertools import combinations
    for k, v, lo in (("n", n, 2), ("n_groups", n_groups, 2), ("k_test", k_test, 1), ("embargo", embargo, 0),
                     ("purge", purge, 0)):
        if isinstance(v, bool) or int(v) != v or v < lo:
            raise ValueError(f"{k} must be an integer >= {lo}")
    if n_groups > n or k_test >= n_groups:
        raise ValueError("cpcv needs n_groups <= n and k_test < n_groups")
    groups = np.array_split(np.arange(n), n_groups)
    out = []
    for test in combinations(range(n_groups), k_test):
        te = np.concatenate([groups[g] for g in test])
        ban = np.zeros(n, dtype=bool)
        ban[te] = True
        for g in test:
            start, end = groups[g][0], groups[g][-1]
            ban[max(0, start - int(purge)):start] = True
            ban[end + 1:min(n, end + 1 + embargo)] = True
        out.append({"test_groups": list(test), "train": np.flatnonzero(~ban), "test": te})
    return out
