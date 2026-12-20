"""Independent direction readout. No parent network parameters, gradients, predicted scales or PIT values enter its fit.

For f = P(flat), q = P(up | move), the three-class log loss is exactly
BCE(flat, f) + 1[move] BCE(up, q). The two logistic regressions see the same
mature training anchors, with the sign regression restricted to moves. All
coefficients, including the forward shrinkage, are learned before validation.

Optional horizon cells carry the immediate sign to longer closes with no fitted
slope: if only the next bar is predictable, a sum of h unit-variance bars moves
its mean by the same amount and its spread by sqrt(h), so the centred log odds
shrink by 1/sqrt(h). Each cell adds its own tie head and a base rate shrunk by
the number of non-overlapping horizons it was measured on.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

_VERSION = 1
_CLOSE_VERSION = 2
_REGIME_VERSION = 3
_SELF_VERSION = 4
_SELF_WIDTH = {"self_lags": 2, "self_gap": 5}
_MAX_ROWS = 32768
# Dims are part of the versioned artifact contract.
_FLAT, _OWN, _PEERS = 7, 9, 3
_REGIME_WIDTH = 2 + 3 * _PEERS
_HORIZON_KEYS = {"base", "flat", "flat_alpha", "prior"}
_SLOPE_MAX = 3.                     # train.ternary_horizon_fit="slope": fitted transport slope range [0, 3]


def _transition(sign, obs):
    """Centered transition slope with 8 pseudo-observations of no persistence."""
    prev, nxt = sign[:, :-1], sign[:, 1:]
    pairs = obs[:, :-1] & obs[:, 1:] & (prev != 0) & (nxt != 0)
    mean = (prev * pairs).sum(1) / pairs.sum(1).clip(min=1)
    centered = (prev - mean[:, None]) * pairs
    beta = (centered * nxt).sum(1) / (8. + (centered ** 2).sum(1))
    last = sign[:, -1]
    return np.where(last != 0, beta * (last - mean), 0.)


def reversal_support(x, valid):
    """Positive only when previous completed, nonzero price moves show enough reversals."""
    s = np.sign(np.where(valid & np.isfinite(x), x, 0.))
    # Positions of the preceding nonzero returns, reset after every missing observation.
    col = np.arange(s.shape[1])
    index = np.maximum.accumulate(np.where((s != 0) | ~valid, col, -1), axis=1)[:, :-1]
    prev = np.take_along_axis(s, index.clip(min=0), axis=1)
    pairs = np.where(index >= 0, prev * s[:, 1:], 0.)
    n = (pairs != 0).sum(1)
    excess = -pairs.sum(1)
    # One-sided margin on the signed excess. This is shrinkage, not a statistical guarantee.
    return np.clip(1. - 1.645 * np.sqrt(n) / np.maximum(excess, 1.), 0., 1.) * (excess > 0) * valid[:, -1]


def features(batch, data, *, peers, close_position=False, price_regime=False, self_gap=False):
    """The same as-of columns for training and prediction, one row per anchor."""
    x = np.asarray(batch["tgt_x"], dtype=np.float64)
    mask = np.asarray(batch["tgt_mask"], bool) & np.isfinite(x[:, :, 0])
    z = np.where(mask, x[:, :, 0], 0.)
    s = np.sign(z)
    last = z[:, -1]
    n = mask.sum(1)
    flat = mask & (s == 0)
    ties = flat.sum(1)
    state = np.asarray(batch["tgt_scale_state"], float).reshape(-1)
    state = np.where(mask[:, -1] & np.isfinite(state), state, 0.)
    recent = flat[:, -8:].sum(1) / mask[:, -8:].sum(1).clip(min=1)
    vol_ok = mask & (x[:, :, 5] > 0) & np.isfinite(x[:, :, 4])
    volume = np.where(vol_ok, np.tanh(x[:, :, 4] / 2), 0.)
    flat_x = np.column_stack((np.ones_like(last), np.log((ties + .5) / (n - ties + .5)),
                              recent, flat[:, -1], np.tanh(abs(last)), np.tanh(state), volume[:, -1]))
    prev = np.tanh(z[:, -6:-1].sum(1) / np.sqrt(5.))
    slow = np.tanh(z[:, -24:-6].sum(1) / np.sqrt(18.))
    sign_mean = s.sum(1) / n.clip(min=1)
    nv = vol_ok.sum(1)
    avg = (s * vol_ok).sum(1) / nv.clip(min=1)
    participation = ((s - avg[:, None]) * volume).sum(1) / (nv + 8.)
    # No instrument identifier or arbitrary intercept: reflecting prices reverses the logit.
    own = np.column_stack((np.tanh(last), s[:, -1], prev, slow, sign_mean, _transition(s, mask),
                           participation, np.tanh(last) * np.tanh(state), s[:, -1] * recent))
    if close_position or price_regime:
        cl = np.asarray(batch["close_position"], dtype=np.float64)
        cl = np.where(mask[:, -1] & (x[:, -1, 6] > 0) & np.isfinite(cl), cl, 0.)
        tie_rate = ties / (8. + n)
        span = np.where(cl != 0., x[:, -1, 1], 0.)
        own = np.column_stack((own, cl, cl * tie_rate, cl * volume[:, -1], cl * np.tanh(span),
                               reversal_support(z, mask)))
    if price_regime or self_gap:
        present = mask & (x[:, :, 6] > 0) & np.isfinite(x[:, :, 3])
        gap = np.tanh(np.abs(np.where(present, x[:, :, 3], 0.))).sum(1) / present.sum(1).clip(min=1)
        own = np.column_stack((own, gap, n))
    rel = np.zeros((len(z), _PEERS))
    if peers and "xs_stat" in batch:
        cols = tuple(data.xs_stat_names)
        if all(k in cols for k in ("ret", "breadth", "f9")):
            ret, breadth, f9 = np.asarray(batch["xs_stat"], float)[:, [cols.index(k) for k in ("ret", "breadth", "f9")]].T
            count = np.asarray(batch["xs_n"], float)
            floor = max(int(data.xs_min_peers), 1)
            good = (mask[:, -1] & np.isfinite(count) & (count >= floor)
                    & np.isfinite(ret) & np.isfinite(breadth) & np.isfinite(f9))
            # Soft reliability depends on support, agreement and relative variance regime.
            # Ineligible peers contribute exactly zero, even in a mixture of supported rows.
            r, b, k = np.tanh(ret[good]), breadth[good].clip(-1, 1), count[good]
            trust = (k / (k + floor)) * np.exp(-.5 * abs(f9[good] - state[good])) * (.5 + .5 * r * b)
            rel[good] = trust[:, None] * np.column_stack((r, b, np.tanh(ret[good] - last[good])))
    return flat_x, own, rel


def _logistic(x, target, weight, penalty, offset=0.):
    """Small convex, ridge-regularized Bernoulli fit. Newton steps with monotone backtracking."""
    coef = np.zeros(x.shape[1])
    if not len(x):
        return coef
    reg = np.broadcast_to(np.asarray(penalty, float), coef.shape)
    def objective(beta):
        score = offset + x @ beta
        return (weight @ np.logaddexp(0., (1. - 2. * target) * score)
                + .5 * (reg * beta) @ beta)
    for _ in range(20):
        p = expit(offset + x @ coef)
        grad = x.T @ (weight * (p - target)) + reg * coef
        hess = (x.T * (weight * p * (1. - p))) @ x + np.diag(reg)
        step = np.linalg.solve(hess, grad)
        if np.max(abs(step)) < 1e-8:
            break
        old = objective(coef)
        for _ in range(16):
            proposal = coef - step
            if objective(proposal) <= old:
                coef = proposal
                break
            step *= .5
        else:
            break
    return coef


def _self_design(x, basis):
    """Odd in returns. The gap and tie rate can modulate a sign, never supply one."""
    flat, own, _ = x
    ret, sign, prior = own[:, :3].T
    if basis == "self_lags":
        return np.column_stack((ret, prior))
    if basis != "self_gap" or own.shape[1] not in (_OWN + 2, _OWN + 7):
        raise ValueError("missing SELF gap features")
    gap, ties = own[:, -2], expit(flat[:, 1])
    return np.column_stack((sign * gap, ret * gap, sign * ties, ret * ties, prior))


def _fit_heads(x, y, w, *, compact=False):
    f, own, _ = x
    moving = y != 0
    # Preserve original cohort weights on removing ties. Do not overweight a time
    # with one moving instrument by normalizing its conditional subsample again.
    scale = max(w.sum(), 1.)
    flat = _logistic(f, y == 0, w, [0.05] + [max(1., .0005 * scale)] * (_FLAT - 1))
    if compact:
        # Scale each penalty by the feature's observed energy on non-ties.
        v = w * moving
        return flat, _logistic(own, y > 0, v, np.maximum(12., .125 * (v @ (own * own))))
    up, weights = y[moving] > 0, w[moving]
    direct = _logistic(own[moving], up, weights, max(4., .025 * scale))
    return flat, direct


def _fit_context(x, y, w, direct, alpha):
    _, own, peer = x
    moving = y != 0
    if not peer[moving].any():
        return np.zeros(_PEERS)
    base = .5 + alpha * (expit(own[moving] @ direct) - .5)
    offset = np.log(base.clip(min=1.e-12)) - np.log((1. - base).clip(min=1.e-12))
    return _logistic(peer[moving], y[moving] > 0, w[moving], max(1., .0015 * w.sum()), offset)


def _conditional(x, direct, alpha, context):
    base = .5 + alpha * (expit((x[1] * direct).sum(axis=1)) - .5)
    shift = (x[2] * context).sum(axis=1)
    odds = np.exp(np.clip(shift, -40., 40.))
    moved = base * odds / (1. - base + base * odds)
    return base, np.where(shift == 0., base, moved)


def _shrink(evidence):
    """Brier-optimal slope with block uncertainty and train-to-forward optimism penalty."""
    if len(evidence) < 2:
        return 0.
    a, b, gap = np.mean(evidence, axis=0)
    se = np.std(evidence, axis=0, ddof=1) / np.sqrt(len(evidence))
    return float(np.clip((a - se[0]) / max(b + se[1] + max(0., gap), 1.e-12), 0., 1.))


def _audit(audit, target, p, ref, train, test, weights):
    def moments(m):
        d = p[m] - ref[m]
        a = np.average((target[m] - ref[m]) * d, weights=weights[m])
        b = np.average(d * d, weights=weights[m])
        return a, b, 2 * a - b
    a, b, gain = moments(test)
    audit.append((a, b, moments(train)[2] - gain))


def _weights(times, bar_ns, seed, diverse):
    # One total unit per market bar (including all its targets). Normalize to
    # mean 1 before randomization so short histories retain the same ridge floor.
    bars = times // bar_ns
    _, inv, counts = np.unique(bars, return_inverse=True, return_counts=True)
    weights = len(times) / (len(counts) * counts[inv])
    if diverse:
        # Private, stratified block bootstrap. No global RNG, label or asset dependence.
        blocks = bars // 32
        _, ix = np.unique(blocks, return_inverse=True)
        rng = np.random.default_rng(int(seed))
        n = int(ix.max()) + 1
        w = np.ones(n)
        w[:3 * (n // 3)] = np.tile([.65, 1., 1.35], n // 3)
        weights *= rng.permutation(w)[ix]
    return weights


def _folds(times, exits, bars):
    """Both sides mature before the next fold. Do not split simultaneous peers."""
    blocks = np.array_split(np.unique(bars), 4)
    for i in range(1, len(blocks)):
        test = (bars >= blocks[i][0]) & (bars <= blocks[i][-1])
        cutoff = times[test].min()
        train = (times < cutoff) & (exits < cutoff)
        if i + 1 < len(blocks):
            test &= exits < times[bars == blocks[i + 1][0]].min()
        yield train, test


def fit_cell(x, y, times, exits, *, bar_ns, seed, diverse=True, shrink=True, self_basis=None):
    """Fit one supported (delay, horizon). Inner folds are purged by actual exit publication."""
    times, exits, y = np.asarray(times), np.asarray(exits), np.asarray(y)
    if len(y) < 96 or np.unique(times // bar_ns).size < 16 or not np.isfinite(y).all():
        return None, {"status": "insufficient_support"}
    compact = self_basis is not None
    if compact:
        x = x[0], _self_design(x, self_basis), x[2]
    weights = _weights(times, bar_ns, seed, diverse)
    ref = float((weights @ (y == 0) + .5) / (weights.sum() + 1.))
    folds, peers, flat_folds = [], [], []
    bars = times // bar_ns
    live_peer = np.any(x[2] != 0, axis=1) & (y != 0)
    for train, test in _folds(times, exits, bars):
        if train.sum() < 32 or np.unique(bars[test]).size < 8:
            continue
        # Count peers only after purging each side. Keep ties in these counts
        # so the conditional sign audit retains the original cohort weights.
        measure = np.zeros(len(times))
        measure[train] = _weights(times[train], bar_ns, seed, False)
        measure[test] = _weights(times[test], bar_ns, seed, False)
        w = _weights(times[train], bar_ns, seed, diverse)
        inputs = tuple(v[train] for v in x)
        flat, direct = _fit_heads(inputs, y[train], w, compact=compact)
        prior = (w @ (y[train] == 0) + .5) / (w.sum() + 1.)
        _audit(flat_folds, y == 0, expit(x[0] @ flat), np.full(len(y), prior), train, test, measure)
        a, b = train & (y != 0), test & (y != 0)
        if min(np.unique(bars[a]).size, np.unique(bars[b]).size) < 8:
            continue
        if not compact:
            # Peer evidence uses only the shrinkage known at the beginning of this fold.
            prev_alpha = _shrink(folds) if shrink else 1.
            context = _fit_context(inputs, y[train], w, direct, prev_alpha)
            base, moved = _conditional(x, direct, prev_alpha, context)
            if min(np.unique(bars[a & live_peer]).size, np.unique(bars[b & live_peer]).size) >= 8:
                _audit(peers, y > 0, moved, base, a, b, measure)
        _audit(folds, y > 0, expit(x[1] @ direct), np.full(len(y), .5), a, b, measure)
    flat_alpha = _shrink(flat_folds) if shrink else 1.
    flat, direct = _fit_heads(x, y, weights, compact=compact)
    stats = {"n": len(y), "moves": int((y != 0).sum()), "flat_prior": ref, "flat_alpha": flat_alpha,
             "bars": int(np.unique(bars).size), "peer_bars": int(np.unique(bars[live_peer]).size),
             "peer_folds": len(peers), "folds": len(folds), "optimism": float(np.mean(folds, axis=0)[2]) if folds else None}
    if compact:
        return {"basis": self_basis, "flat_alpha": flat_alpha, "flat": flat.tolist(), "move": direct.tolist()}, stats
    alpha = _shrink(folds) if shrink else 1.
    trust = _shrink(peers) if shrink else 1.
    coeff = flat, direct, _fit_context(x, y, weights, direct, alpha)
    return ({"coeff": [v.tolist() for v in coeff], "alpha": alpha, "trust": trust,
             "flat_alpha": flat_alpha, "prior": ref}, dict(stats, alpha=alpha, trust=trust))


def _fit_flat(f, y, times, exits, *, bar_ns, seed):
    """The tie head of fit_cell alone, with the same purged forward shrinkage."""
    weights = _weights(times, bar_ns, seed, True)
    bars = times // bar_ns
    folds = []
    for train, test in _folds(times, exits, bars):
        if train.sum() < 32 or np.unique(bars[test]).size < 8:
            continue
        measure = np.zeros(len(times))
        measure[train] = _weights(times[train], bar_ns, seed, False)
        measure[test] = _weights(times[test], bar_ns, seed, False)
        w = _weights(times[train], bar_ns, seed, diverse=True)
        coef = _logistic(f[train], y[train] == 0, w, [0.05] + [max(1., .0005 * max(w.sum(), 1.))] * (_FLAT - 1))
        prior = (w @ (y[train] == 0) + .5) / (w.sum() + 1.)
        _audit(folds, y == 0, expit(f @ coef), np.full(len(y), prior), train, test, measure)
    coef = _logistic(f, y == 0, weights, [0.05] + [max(1., .0005 * max(weights.sum(), 1.))] * (_FLAT - 1))
    return coef, _shrink(folds), float((weights @ (y == 0) + .5) / (weights.sum() + 1.))


def horizon_base(y, times, *, bar_ns, h):
    """Log odds of an up move given a move, shrunk to even by its sampling variance.

    Simultaneous rows share one unit per bar, and h-bar labels overlap, so the
    sample holds about bars / h independent observations. Positive-part
    James-Stein shrinkage of a single log odds keeps a structural skew (a
    relative-return median below zero) and removes a drift measured on a few
    independent horizons.
    """
    moving = y != 0
    w = _weights(times, bar_ns, 0, False)[moving]
    if not moving.any():
        return 0.
    p = float((w @ (y[moving] > 0) + .5) / (w.sum() + 1.))
    n = max(np.unique(times[moving] // bar_ns).size / float(h), 1.)
    base = float(logit(p))
    var = 1. / (n * p * (1. - p))
    return base * max(0., 1. - var / base ** 2) if base else 0.


def fit_horizon_cell(f, y, times, exits, *, bar_ns, seed, h):
    """One transported (0, h) cell: tie head and base rate, no direction slope."""
    times, exits, y = np.asarray(times), np.asarray(exits), np.asarray(y)
    if len(y) < 96 or np.unique(times // bar_ns).size < 16 or not np.isfinite(y).all():
        return None, {"status": "insufficient_support"}
    flat, flat_alpha, prior = _fit_flat(f, y, times, exits, bar_ns=bar_ns, seed=seed)
    base = horizon_base(y, times, bar_ns=bar_ns, h=h)
    cell = {"base": base, "flat": flat.tolist(), "flat_alpha": flat_alpha, "prior": prior}
    return cell, {"n": len(y), "moves": int((y != 0).sum()), "bars": int(np.unique(times // bar_ns).size),
                  "transport": "0,1", "base": base, "flat_alpha": flat_alpha, "flat_prior": prior}


def _transported_logit(x, spec, h):
    """The immediate cell's up-given-move log odds on ``x``, divided by sqrt(h) (the no-slope transport)."""
    src = predict_cell(x, spec["cells"]["0,1"])
    move = src[:, 0] + src[:, 2]
    q1 = np.where(move > 0., src[:, 2] / np.maximum(move, 1.e-300), .5)
    return logit(q1.clip(1.e-12, 1. - 1.e-12)) / np.sqrt(float(h))


def fit_horizon_slope(z, y, times, *, bar_ns, base):
    """Fitted (0, h) slope ``kappa`` on the transported log odds ``z``: q = expit(base + kappa z).

    The fit is the weighted up-given-move logistic regression of ``kappa - 1`` (ridge toward the transport, so a
    thin or noisy horizon keeps kappa = 1), clipped to [0, 3]. No network output enters it."""
    moving = y != 0
    if moving.sum() < 32:
        return 1.
    w = _weights(times, bar_ns, 0, False)[moving]
    zm = z[moving]
    delta = _logistic(zm[:, None], (y[moving] > 0).astype(float), w, max(1., .0005 * float(w.sum())),
                      offset=base + zm)
    return float(np.clip(1. + delta[0], 0., _SLOPE_MAX))


def _oof_slope(rows01, x, y, times, h, *, bar_ns, seed, basis, base, close, regime):
    """Out-of-fold slope: the immediate cell is REFITTED on the (0, 1) rows whose label is published before the later
    half of the horizon rows starts, and the slope is fitted on that later half only (no row scores the cell that was
    fitted on it). Too few rows on either side: the transport (slope 1)."""
    inputs, y01, t01, ex01, full = rows01
    cut = int(np.median(times)) if len(times) else 0
    early = ex01 < cut
    late = times >= cut
    if early.sum() < 96 or late.sum() < 64:
        return 1., {"status": "insufficient_support"}
    sub_in = tuple(a[early] for a in inputs)
    cell, st = fit_cell(sub_in, y01[early], t01[early], ex01[early], bar_ns=bar_ns, seed=seed, self_basis=basis)
    if cell is None:
        return 1., {"status": "insufficient_support"}
    if close:                                    # the close / regime heads of the refitted cell, exactly as in fit()
        w = _weights(t01[early], bar_ns, seed, True)
        own_e = full[1][early]
        cell["close_coeff"] = _fit_close(sub_in, y01[early], w, cell, own_e[:, _OWN:_OWN + 4]).tolist()
        if regime:
            cell["regime_coeff"] = _fit_regime(tuple(a[early] for a in full), y01[early], w, cell,
                                               st["peer_folds"]).tolist()
    spec_early = {"cells": {"0,1": cell}}
    xl = tuple(a[late] for a in x)
    z = _transported_logit(xl, spec_early, h)
    k = fit_horizon_slope(z, y[late], times[late], bar_ns=bar_ns, base=base)
    return k, {"status": "ok", "fit_rows": int(late.sum()), "cell_rows": int(early.sum()), "cut_ns": cut}


def predict_horizon(x, spec, key):
    """Carry the immediate up-given-move log odds to an h-bar close: base + slope * logit(q1) / sqrt(h)
    (``slope`` = 1, the transport, unless the cell carries a fitted one)."""
    cell = spec["horizons"]["cells"][key]
    q = expit(cell["base"] + float(cell.get("slope", 1.)) * _transported_logit(x, spec, key.split(",")[1]))
    flat = cell["prior"] + cell["flat_alpha"] * (expit((x[0] * cell["flat"]).sum(axis=1)) - cell["prior"])
    return np.column_stack(((1. - flat) * (1. - q), flat, (1. - flat) * q))


def _validate_horizons(spec, number):
    hz = spec["horizons"]
    if (not isinstance(hz, dict) or set(hz) != {"cells"} or not isinstance(hz["cells"], dict) or not hz["cells"]
            or "0,1" not in spec["cells"]):
        raise ValueError("invalid horizon direction header")
    for key, cell in hz["cells"].items():
        parts = key.split(",") if isinstance(key, str) else []
        if (len(parts) != 2 or parts[0] != "0" or not parts[1].isascii() or not parts[1].isdecimal()
                or len(parts[1]) > 19 or str(int(parts[1])) != parts[1] or int(parts[1]) < 2 or key in spec["cells"]
                or not isinstance(cell, dict) or set(cell) - {"slope"} != _HORIZON_KEYS
                or ("slope" in cell and (not number(cell["slope"]) or not 0. <= cell["slope"] <= _SLOPE_MAX))
                or not number(cell["base"]) or abs(cell["base"]) > 10.
                or any(not number(cell[k]) or not 0 <= cell[k] <= 1 for k in ("flat_alpha", "prior"))
                or not isinstance(cell["flat"], list) or len(cell["flat"]) != _FLAT or not all(map(number, cell["flat"]))):
            raise ValueError("invalid horizon direction cell")


def _fit_close(x, y, weights, cell, pressure):
    moving = y != 0
    if moving.sum() < 96:
        return np.zeros(4)
    _, b, c = cell["coeff"]
    base, moved = _conditional(x, b, cell["alpha"], c)
    q = (base + cell["trust"] * (moved - base))[moving]
    offset = np.log(q.clip(min=1.e-12)) - np.log((1. - q).clip(min=1.e-12))
    a = pressure[moving]
    w = weights[moving]
    penalty = np.maximum(4., .125 * (w @ np.square(a)))
    return _logistic(a, y[moving] > 0, w, penalty, offset)


def _regime_basis(x):
    """Odd features for the conditional sign, with strictly as-of price discreteness proxies."""
    flat, own, peer = x
    ties = expit(flat[:, 1])  # (flat_count + .5) / (observed + 1)
    cl, gap = own[:, _OWN], own[:, _OWN + 5]
    return np.column_stack((cl * ties**2, cl * gap**2, peer, peer * gap[:, None], peer * ties[:, None]))


def _fit_regime(x, y, weights, cell, peer_folds):
    """Fit residual log odds, holding the three original fits and the reversal correction fixed."""
    moving = y != 0
    if moving.sum() < 96 or peer_folds < 2:
        return np.zeros(_REGIME_WIDTH)
    p = predict_cell(x, cell)[moving]
    q = p[:, 2] / np.maximum(p[:, 0] + p[:, 2], 1.e-12)
    a = _regime_basis(x)[moving]
    w = weights[moving]
    penalty = np.maximum(4., .015 * (w @ np.square(a)))
    return _logistic(a, y[moving] > 0, w, penalty, logit(q.clip(1.e-12, 1. - 1.e-12)))


def validate_order(digest):
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid distribution order key")


def validate_spec(spec):
    """Validate every fitted horizon before serving any row, including inactive cells."""
    def number(value):
        return type(value) in (int, float) and abs(value) <= 1.e6

    if (not isinstance(spec, dict) or set(spec) - {"law_order", "horizons", "dic_sign"} != {"version", "peers", "cells"}
            or type(spec["version"]) is not int or spec["version"] not in (_VERSION, _CLOSE_VERSION, _REGIME_VERSION, _SELF_VERSION)
            or type(spec["peers"]) is not bool or not isinstance(spec["cells"], dict) or not spec["cells"]):
        raise ValueError("invalid ternary direction header")
    if "dic_sign" in spec:
        head = spec["dic_sign"]
        widths = {"w1": (8, _OWN + _FLAT + (_PEERS if spec["peers"] else 0)), "b1": (8,),
                  "w2": (8, 8), "b2": (8,), "out": (8,)}
        if ("0,1" not in spec["cells"] or not isinstance(head, dict) or set(head) != set(widths) | {"version"}
                or type(head["version"]) is not int or head["version"] != 1):
            raise ValueError("invalid DIC sign header")
        for name, shape in widths.items():
            a = np.asarray(head[name])
            if a.shape != shape or a.dtype.kind not in "fiu" or not np.all(np.abs(a.astype(float)) <= 1.e6):
                raise ValueError("invalid DIC sign parameters")
    if "law_order" in spec:
        validate_order(spec["law_order"])
    if "horizons" in spec:
        _validate_horizons(spec, number)
    if spec["version"] == _SELF_VERSION:
        cell = spec["cells"].get("0,1")
        if (spec["peers"] or len(spec["cells"]) != 1 or not isinstance(cell, dict)
                or set(cell) != {"basis", "flat_alpha", "flat", "move"}
                or not isinstance(cell["basis"], str) or cell["basis"] not in _SELF_WIDTH
                or not number(cell["flat_alpha"]) or not 0 <= cell["flat_alpha"] <= 1
                or any(not isinstance(v, list) or len(v) != n or not all(map(number, v))
                       for v, n in ((cell["flat"], _FLAT), (cell["move"], _SELF_WIDTH[cell["basis"]])))):
            raise ValueError("invalid SELF direction cell")
        return
    regime = spec["version"] == _REGIME_VERSION
    close = regime or spec["version"] == _CLOSE_VERSION
    if close and set(spec["cells"]) != {"0,1"}:
        raise ValueError("close position requires the immediate close")
    keys = {"coeff", "alpha", "trust", "flat_alpha", "prior"}
    if close:
        keys.add("close_coeff")
    if regime:
        keys.add("regime_coeff")
    for key, cell in spec["cells"].items():
        parts = key.split(",") if isinstance(key, str) else []
        if (len(parts) != 2 or any(not s.isascii() or not s.isdecimal() or len(s) > 19 or int(s) >= 2 ** 63 or str(int(s)) != s for s in parts)
                or int(parts[1]) == 0 or not isinstance(cell, dict) or set(cell) != keys
                or any(not number(cell[k]) or not 0 <= cell[k] <= 1 for k in ("alpha", "trust", "flat_alpha", "prior"))):
            raise ValueError("invalid ternary direction cell")
        if close and (not isinstance(cell["close_coeff"], list) or len(cell["close_coeff"]) != 4
                      or not all(map(number, cell["close_coeff"]))):
            raise ValueError("invalid range coefficients")
        if regime:
            v = cell["regime_coeff"]
            if (not isinstance(v, list) or len(v) != _REGIME_WIDTH or not all(map(number, v))
                    or (not spec["peers"] and any(v))):
                raise ValueError("invalid price regime coefficients")
        coeff = cell["coeff"]
        if (not isinstance(coeff, list) or len(coeff) != 3
                or any(not isinstance(v, list) or len(v) != n or not all(map(number, v))
                       for v, n in zip(coeff, (_FLAT, _OWN, _PEERS)))
                or (not spec["peers"] and any(coeff[2]))):
            raise ValueError("invalid ternary direction coefficients")


def predict_cell(x, cell):
    if "basis" in cell:
        # A global tie frequency does not transfer across instruments with different tick sizes.
        prior = expit(x[0][:, 1])
        flat = prior + cell["flat_alpha"] * (expit((x[0] * cell["flat"]).sum(1)) - prior)
        q = expit((_self_design(x, cell["basis"]) * cell["move"]).sum(1))
        return np.column_stack(((1. - flat) * (1. - q), flat, (1. - flat) * q))
    a, b, c = cell["coeff"]
    prior = cell["prior"]
    regime = any(cell.get("regime_coeff", ()))
    if regime and cell["flat_alpha"] > 0.:
        # Shrink toward the target's causal tie frequency, retaining the fitted fold weight.
        prior = np.where(x[1][:, _OWN + 6] >= 16, expit(x[0][:, 1]), prior)
    flat = prior + cell["flat_alpha"] * (expit((x[0] * a).sum(axis=1)) - prior)
    core = x[0], x[1][:, :_OWN], x[2]
    base, moved = _conditional(core, b, cell["alpha"], c)
    q = base + cell["trust"] * (moved - base)
    if "close_coeff" in cell:
        shift = (x[1][:, _OWN:_OWN + 4] * cell["close_coeff"]).sum(1) * x[1][:, _OWN + 4]
        odds = np.exp(np.clip(shift, -40., 40.))
        q = np.where(shift == 0., q, q * odds / (1. - q + q * odds))
    if regime:
        shift = (_regime_basis(x) * cell["regime_coeff"]).sum(axis=1)
        q = np.where(shift == 0., q, expit(logit(q.clip(1.e-12, 1. - 1.e-12)) + shift))
    return np.column_stack(((1. - flat) * (1. - q), flat, (1. - flat) * q))


def _dic_inputs(x, peers):
    flat, own, rel = x
    odd = own[:, :_OWN]
    return (np.column_stack((odd, rel)) if peers else odd), flat


def _dic_probability(head, odd, even):
    # The odd residual cancels the output bias. The single cell adapter
    # is folded into the last row of weights when exporting the model.
    def branch(o):
        x = np.column_stack((o, even))
        h = np.tanh(x @ np.asarray(head["w1"]).T + head["b1"])
        h = np.tanh(h @ np.asarray(head["w2"]).T + head["b2"])
        return h @ head["out"]

    return expit(branch(odd) - branch(-odd))


def _dic_blend(parent, q):
    # Keep the fitted tie probability and the canonical GMM unchanged.
    move = 1. - parent[:, 1]
    up = .75 * parent[:, 2] + .25 * move * q
    return np.column_stack((np.maximum(0., move - up), parent[:, 1], up))


def _export_dic(net):
    import torch
    with torch.no_grad():
        out = net.out.weight[0] * (1. + net.cell_a[0] @ net.cell_b)
        return dict(version=1, w1=net.g1.weight.tolist(), b1=net.g1.bias.tolist(),
                    w2=net.g2.weight.tolist(), b2=net.g2.bias.tolist(), out=out.tolist())


def _fit_dic(x, y, times, exits, *, bar_ns, seed, peers, fit_parent):
    """Train, select epoch and gate on three disjoint parts of the mature training window."""
    import torch
    from .direction_intelligence import DICNet, fit_dic

    bars = times // bar_ns
    unique = np.unique(bars)
    if unique.size < 80:
        return None, {"status": "insufficient_support"}
    split, gate = unique[3 * len(unique) // 5], unique[4 * len(unique) // 5]
    first = times[bars == split].min()
    last = times[bars == gate].min()
    train = (bars < split) & (exits < first)
    select = (bars >= split) & (bars < gate) & (exits < last)
    audit = bars >= gate
    # As in fit_cell, distinct issue bars must survive both purging and tie
    # removal. A wide cross-section on one date is not temporal support.
    support = {}
    for name, mask in (("train", train), ("select", select), ("audit", audit)):
        active = mask & (y != 0)
        moves = y[active]
        support[name] = int(np.unique(bars[active]).size)
        if (support[name] < 8 or len(moves) < 32
                or not (np.any(moves > 0) and np.any(moves < 0))):
            return None, dict(status="insufficient_support", split=name, move_bars=support)
    baseline = fit_parent(train)
    if baseline is None:
        return None, {"status": "insufficient_support"}
    odd, even = _dic_inputs(x, peers)

    def data(mask):
        n = int(mask.sum())
        return dict(xo=torch.tensor(odd[mask], dtype=torch.float32), xe=torch.tensor(even[mask], dtype=torch.float32),
                    cell=torch.zeros(n, dtype=torch.long), base_q=torch.zeros(n),
                    up=torch.from_numpy(y[mask] > 0), moved=torch.from_numpy(y[mask] != 0))

    # This classifier owns no parent tensors or RNG state.
    with torch.random.fork_rng(devices=[]):
        net = DICNet(odd.shape[1], even.shape[1], hidden=8, asym=False, seed=seed, sign_bias=False)
    history = fit_dic(net, data(train), data(select), mode="sign", epochs=8, patience=3,
                      batch=512, lr=.01, seed=seed)
    head = _export_dic(net)
    before = predict_cell(tuple(v[audit] for v in x), baseline)
    after = _dic_blend(before, _dic_probability(head, odd[audit], even[audit]))
    # Weight each issue time equally so a large peer cohort cannot dominate.
    weights = _weights(times[audit], bar_ns, seed, False)
    weights /= weights.sum()
    label = np.sign(y[audit]).astype(int) + 1

    def scores(p):
        brier = weights @ ((p[:, 2] - (label == 2)) ** 2)
        nll = -weights @ np.log(np.maximum(p[np.arange(len(label)), label], 1.e-12))
        return float(brier), float(nll)

    b0, l0 = scores(before)
    b1, l1 = scores(after)
    best = next(e["epoch"] for e in history if e["selected"])
    checks = {"trained": best > 0, "brier": b0 - b1 > 1.e-5, "logloss": l0 - l1 > 1.e-5}
    use = all(checks.values())
    stats = dict(status="accepted" if use else "rejected", best_epoch=best, rows=int(audit.sum()),
                 move_bars=support, brier_before=b0, brier_after=b1, logloss_before=l0, logloss_after=l1)
    if not use:
        stats["failed_checks"] = [name for name, ok in checks.items() if not ok]
    return head if use else None, stats


def ensemble(specs, batch, data, delays, horizons):
    """Average member probabilities, never logits. Omit unsupported or mixed cells."""
    if not specs or any(s is None for s in specs):
        return {}
    for spec in specs:
        validate_spec(spec)
    x = features(batch, data, peers=any(s["peers"] for s in specs),
                 close_position=any(s["version"] == _CLOSE_VERSION for s in specs),
                 price_regime=any(s["version"] == _REGIME_VERSION for s in specs),
                 self_gap=any(s["cells"].get("0,1", {}).get("basis") == "self_gap" for s in specs))
    def cell(spec, key):
        if key in spec["cells"]:
            parent = predict_cell(x, spec["cells"][key])
            if key == "0,1" and "dic_sign" in spec:
                return _dic_blend(parent, _dic_probability(spec["dic_sign"], *_dic_inputs(x, spec["peers"])))
            return parent
        return predict_horizon(x, spec, key)

    def covered(spec, key):
        return key in spec["cells"] or key in spec.get("horizons", {}).get("cells", {})

    result = {}
    for j, (d, h) in enumerate(zip(delays, horizons)):
        key = f"{int(d)},{int(h)}"
        if all(covered(s, key) for s in specs):
            result[j] = np.mean([cell(s, key) for s in specs], axis=0)
    return result


def _uses_peers(r):
    return bool(getattr(r, "allow_peers", True) and getattr(r, "rel_policy", None) is None
                and r.ncfg.mode != "self" and r.dcfg.xs_stats and r.ncfg.rel == "xs"
                and set(("ret", "breadth", "f9")).issubset(r.dcfg.xs_stat_names))


def training_rows(r, queries, *, close_position=False, price_regime=False, self_gap=False):
    """Bound data volume separately from optimizer steps. Respect restricted training sets."""
    from . import trainer
    from .calibration import stack_label_available
    items = r.train_items0 if r.explicit_items is not None else trainer.anchor_arrays(
        r.prep, r.panel, r.train_start, r.train_end, r.dcfg, stride=1, mode="target_close")
    items = trainer.AnchorArray.from_items(items)
    if len(items) > _MAX_ROWS:
        # Fixed shared subset across seeds. Time-block variation is applied in _weights.
        ix = np.random.default_rng(19123).choice(len(items), _MAX_ROWS, replace=False)
        items = items.subset(ix)
    items = items.subset(np.argsort(items.asof, kind="stable"))
    d, h = np.asarray(queries, dtype=np.int64).T
    peers = _uses_peers(r)
    rng = np.random.default_rng(r.eval_seed)
    chunks = []
    for start in range(0, len(items), 256):
        trainer.CTL.poll("finalize")
        batch = trainer.build_batch(
            r.prep, items[start:start + 256], r.panel, d, h, r.dcfg,
            exit_before_ns=r.train_end, rng=rng, augment=False, placebo=r.placebo,
            with_labels=True, label_cfg=r.lcfg, split_start_ns=r.train_start,
            need=frozenset(("xs_stat", "xs_n") if peers else ()))
        times = batch["asof"]
        if not len(times):
            continue
        exits = stack_label_available(r.prep, np.repeat(batch["target_sid"], len(d)),
                                      np.repeat(times, len(d)), np.tile(d, len(times)),
                                      np.tile(h, len(times))).reshape(len(times), -1)
        eligible = times[:, None] >= r.train_start
        if r.explicit_items is not None:
            # update.py can explicitly authorize replay from the parent's training span.
            update = getattr(r, "lin", {}).get("scope", {}).get("update", {})
            replay = update.get("spans", {}).get("replay")
            if replay is not None:
                lo, hi = replay
                eligible = eligible | ((times[:, None] >= lo) & (times[:, None] < hi) & (exits < hi))
        valid = (batch["y_valid"] & np.isfinite(batch["y"]) & (exits > times[:, None])
                 & (exits < r.train_end) & eligible)
        x = features(batch, r.dcfg, peers=peers, close_position=close_position, price_regime=price_regime,
                     self_gap=self_gap)
        chunks.append((*x, batch["y"], valid, times, exits))
    if not chunks:
        return None
    return tuple(np.concatenate(v) for v in zip(*chunks))


def fit(r, mode, horizons=False, horizon_fit="transport", *, dic_sign=False):
    dic_head = None
    regime = mode == "price_regime"
    close = regime or mode == "close_position"
    basis = mode if mode in _SELF_WIDTH else None
    if basis and r.ncfg.mode != "self":
        raise ValueError("compact direction requires SELF")
    if not close and not basis and mode not in ("immediate", "grid"):
        raise ValueError("unknown ternary direction mode")
    scope = [tuple(map(int, dh)) for dh in r.dcfg.eval_dh
             if mode == "grid" or tuple(dh) == (0, 1)]
    info, cells, rows01 = {}, {}, None
    scope = list(dict.fromkeys(scope))
    for start in range(0, len(scope), 32):
        block = scope[start:start + 32]
        rows = training_rows(r, block, close_position=close, price_regime=regime, self_gap=mode == "self_gap")
        if rows is None:
            continue
        f, own, peer, ys, valid, t, exits = rows
        for j, (d, h) in enumerate(block):
            m = valid[:, j]
            inputs = f[m], own[m, :_OWN] if close else own[m], peer[m]
            bar_ns = round(r.panel.bar_seconds * 1.e9)
            full = f[m], own[m], peer[m]
            target, times, available = ys[m, j], t[m], exits[m, j]

            def fit_base(mask):
                xx = tuple(v[mask] for v in inputs)
                cell, stats = fit_cell(xx, target[mask], times[mask], available[mask],
                                       bar_ns=bar_ns, seed=r.seed, self_basis=basis)
                if close and cell is not None:
                    weights = _weights(times[mask], bar_ns, r.seed, True)
                    ext = tuple(v[mask] for v in full)
                    cell["close_coeff"] = _fit_close(xx, target[mask], weights, cell, ext[1][:, _OWN:_OWN + 4]).tolist()
                    if regime:
                        cell["regime_coeff"] = _fit_regime(ext, target[mask], weights, cell, stats["peer_folds"]).tolist()
                return cell, stats

            cell, stats = fit_base(slice(None))
            if (d, h) == (0, 1):
                if horizon_fit == "slope":
                    rows01 = (inputs, target, times, available, full)
                if dic_sign and cell is not None:
                    dic_head, stats["dic_sign"] = _fit_dic(
                        full, target, times, available, bar_ns=bar_ns, seed=r.seed,
                        peers=_uses_peers(r), fit_parent=lambda mask: fit_base(mask)[0])
            info[f"{d},{h}"] = stats
            if cell is not None:
                cells[f"{d},{h}"] = cell
    version = _SELF_VERSION if basis else _REGIME_VERSION if regime else _CLOSE_VERSION if close else _VERSION
    spec = {"version": version, "cells": cells,
            "peers": _uses_peers(r)}
    if dic_head is not None:
        spec["dic_sign"] = dic_head
    if horizons and "0,1" in cells:
        far = list(dict.fromkeys((0, int(h)) for d, h in r.dcfg.eval_dh if int(d) == 0 and int(h) > 1
                                 and f"0,{int(h)}" not in cells))
        moved = {}
        for start in range(0, len(far), 32):
            block = far[start:start + 32]
            slope = horizon_fit == "slope" and rows01 is not None
            # with the slope the rows carry the mode's own layout, the one the immediate cell reads (every mode)
            rows = (training_rows(r, block, close_position=close, price_regime=regime, self_gap=mode == "self_gap")
                    if slope else training_rows(r, block))
            if rows is None:
                continue
            f, own, peer, ys, valid, t, exits = rows
            bar_ns = round(r.panel.bar_seconds * 1.e9)
            for j, (d, h) in enumerate(block):
                m = valid[:, j]
                cell, stats = fit_horizon_cell(f[m], ys[m, j], t[m], exits[m, j], bar_ns=bar_ns, seed=r.seed, h=h)
                if slope and cell is not None:
                    x = (f[m], own[m], peer[m])          # the serving layout (predict_cell reads the close columns)
                    k, oof = _oof_slope(rows01, x, ys[m, j], t[m], h, bar_ns=bar_ns, seed=r.seed, basis=basis,
                                        base=cell["base"], close=close, regime=regime)
                    cell["slope"], stats["slope"], stats["slope_oof"] = k, k, oof
                info[f"{d},{h}"] = stats
                if cell is not None:
                    moved[f"{d},{h}"] = cell
        if moved:
            spec["horizons"] = {"cells": moved}
    return (spec if cells else None), info


def set_law_order(cfg, configs, scope, tensors, calibration, lineage, schema, v2):
    order = law_order_key(cfg, configs, scope, tensors, calibration, lineage, schema, v2)
    if "ternary" in configs:
        configs["ternary"]["law_order"] = order
    else:  # unsupported grid or a negative control with no supplementary output
        configs["ternary_order"] = order


def law_order_key(cfg, configs, scope, tensors, calibration, lineage, schema, v2):
    """Keep the exact pre-classifier floating-point reduction order, never the public model ID."""
    from .artifact import SCHEMAS, KIND_NET, compute_model_id, identity_extra
    from .config import config_hash
    base = dict(configs)
    base.pop("ternary", None)
    if cfg["train"].get("ternary_direction") in ("close_position", "price_regime") and configs["feature"].get("close_position"):
        base["feature"] = dict(configs["feature"])
        base["feature"].pop("close_position")
    base["train"] = dict(configs["train"])
    base["train"].pop("dic_sign", None)
    base["train"].pop("ternary_direction", None)
    base["train"].pop("ternary_horizons", None)
    base["train"].pop("ternary_horizon_fit", None)
    base["config_hash"] = config_hash({**cfg, "train": {**cfg["train"], "ternary_direction": "off", "dic_sign": False, "ternary_horizons": False,
                                                        "ternary_horizon_fit": "transport"}})
    return compute_model_id(KIND_NET, tensors, base, scope.get("supported", []), calibration,
                            lineage.get("parent_model_id"), lineage.get("update_kind", "train"),
                            extra=identity_extra(SCHEMAS[schema], scope, v2))
