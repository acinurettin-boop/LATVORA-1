"""Cohort-relative location head (``rmf.relative_head``): as-of inputs, guarded fit, coherent shift, document."""
from __future__ import annotations

import numpy as np
import pytest

from rmf.calibration import CalibratedMixture
from rmf.forecast_distribution import PITPool
from rmf.quantile_calibration import CalibrationError
from rmf.relative_head import (RelativeLocationHead, SPANS, fit_relative_head, relative_innovations)

LEVELS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
Z = np.array([-1.6448536, -1.2815516, -0.6744898, 0.0, 0.6744898, 1.2815516, 1.6448536])
BAR = 14_400_000_000_000


def _prices(t=900, n=16, seed=0):
    rng = np.random.default_rng(seed)
    market = rng.normal(0, 0.01, (t, 1))
    lc = np.cumsum(market * rng.uniform(0.5, 1.5, (1, n)) + rng.normal(0, 0.01, (t, n)), axis=0)
    lc[rng.uniform(size=lc.shape) < 0.01] = np.nan
    return lc


def test_inputs_use_no_later_bar_and_are_centred_over_the_cohort():
    lc = _prices()
    x, valid = relative_innovations(lc)
    assert x.shape == lc.shape + (len(SPANS),) and valid[:257].sum() == 0 and valid[-100:].mean() > 0.5
    t = 700
    later = lc.copy()
    later[t + 1:] += np.random.default_rng(1).normal(0, 0.2, later[t + 1:].shape)
    x2, valid2 = relative_innovations(later)
    np.testing.assert_array_equal(x[:t + 1], x2[:t + 1])
    np.testing.assert_array_equal(valid[:t + 1], valid2[:t + 1])
    rows = valid.sum(1) >= 8
    np.testing.assert_allclose((x * valid[..., None]).sum(1)[rows], 0.0, atol=1e-12)
    assert not np.any(x[~valid])


def _reversal_rows(times, coef, seed=0, n=20):
    rng = np.random.default_rng(seed)
    t = np.repeat(np.arange(times), n)
    x = rng.uniform(-1, 1, (len(t), 3))
    x -= np.stack([np.bincount(t, weights=x[:, k])[t] / n for k in range(3)], 1)
    sd = 0.03
    y = rng.normal(0, sd, len(t))[np.zeros(len(t), int)] * 0 + np.log1p(x @ np.asarray(coef) / 1e4) \
        + rng.normal(0, 1, times)[t] * 0.01 + rng.normal(0, sd, len(t))
    q = np.broadcast_to(Z * np.hypot(sd, 0.01), (len(t), len(Z))).copy()
    return x, q, y, (t * BAR).astype(np.int64)


def test_fit_recovers_a_reversal_and_refuses_noise():
    x, q, y, asof = _reversal_rows(900, (-40.0, -80.0, -60.0))
    head, rep = fit_relative_head(x, q, y, asof, levels=LEVELS)
    assert head.admitted and rep["status"] == "ADMITTED"
    assert head.check_pinball_head_bps < head.check_pinball_none_bps
    th = np.asarray(head.theta)                              # the ridge (1e-4) shrinks, never flips, the coefficients
    assert np.all(th < 0) and np.all(th > np.array([-40.0, -80.0, -60.0]) * 1.1) and th[1] < th[2] < th[0]
    refused = 0
    for seed in range(1, 6):
        x, q, y, asof = _reversal_rows(300, (0.0, 0.0, 0.0), seed=seed)
        h, r = fit_relative_head(x, q, y, asof, levels=LEVELS)
        refused += not h.admitted
        assert h.admitted or (r["status"] == "REFUSED_HELD_OUT_WORSE" and not any(h.theta))
        assert max(abs(v) for v in h.theta) < 25.0
    assert refused >= 1
    few, rep = fit_relative_head(x[:100], q[:100], y[:100], asof[:100], levels=LEVELS)
    assert rep["status"] == "TOO_FEW_ROWS" and not few.admitted
    with pytest.raises(CalibrationError):
        fit_relative_head(x, q[:, :3], y, asof, levels=LEVELS)


def test_apply_moves_the_whole_law_by_the_shift_in_any_space():
    rng = np.random.default_rng(4)
    n, k = 50, 3
    w = rng.dirichlet(np.ones(k), n)
    loc, scale = rng.normal(0, 0.3, (n, k)), rng.uniform(0.5, 1.5, (n, k))
    u = np.linspace(0, 1, 9)
    g = np.sort(np.clip(u + rng.normal(0, 0.03, (n, 9)), 0, 1), axis=1)
    g[:, 0], g[:, -1] = 0.0, 1.0
    law = CalibratedMixture(w, loc, scale, u, g)
    head = RelativeLocationHead(theta=(-30.0, -60.0, -50.0), levels=LEVELS, admitted=True, rows=1000, times=100,
                                check_pinball_none_bps=50.0, check_pinball_head_bps=49.9)
    x = rng.uniform(-1, 1, (n, 3))
    s = rng.uniform(0.01, 0.05, n)                          # z-space law: log return = z * s
    delta = head.shift(x)
    shifted = head.apply(law, x, s)
    np.testing.assert_allclose(shifted.quantile(LEVELS) * s[:, None], law.quantile(LEVELS) * s[:, None] + delta[:, None],
                               atol=1e-9)
    pool = head.apply(PITPool([law, law]), x, s)
    assert isinstance(pool, PITPool)
    np.testing.assert_allclose(pool.cdf(1.0 + delta / s), PITPool([law, law]).cdf(np.ones(n)), atol=1e-10)
    off = RelativeLocationHead(theta=(0.0, 0.0, 0.0), levels=LEVELS, admitted=False, rows=1, times=1,
                               check_pinball_none_bps=0.0, check_pinball_head_bps=0.0)
    np.testing.assert_array_equal(off.apply(law, x, s).loc, law.loc)


def test_document_round_trip_and_tamper():
    head = RelativeLocationHead(theta=(-3.0, -6.0, -6.5), levels=LEVELS, admitted=True, rows=5000, times=500,
                                check_pinball_none_bps=47.7, check_pinball_head_bps=47.6)
    doc = head.as_document()
    assert RelativeLocationHead.from_document(doc).revision == head.revision
    bad = dict(doc, theta=[-3.0, -6.0, -7.0])
    with pytest.raises(CalibrationError) as e:
        RelativeLocationHead.from_document(bad)
    assert e.value.code == "CALIBRATION_HASH_MISMATCH"
    with pytest.raises(CalibrationError):
        RelativeLocationHead(theta=(1.0, 0.0, 0.0), levels=LEVELS, admitted=False, rows=1, times=1,
                             check_pinball_none_bps=0.0, check_pinball_head_bps=0.0)
