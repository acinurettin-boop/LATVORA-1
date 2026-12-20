"""Narrow raw spreads keep their Platt slope, Venn-Abers is exact and fast, evidence reports week concentration."""
import time

import numpy as np

from rmf import decision as D, isotonic


def _reference_venn_abers(p_cal, y_cal, p_test):
    p0, p1 = np.empty(len(p_test)), np.empty(len(p_test))
    for i, s in enumerate(p_test):
        pp = np.r_[p_cal, s]
        for lab, dst in ((0.0, p0), (1.0, p1)):
            xs, ys = isotonic._iso_fit(pp, np.r_[y_cal, lab])
            dst[i] = ys[np.searchsorted(xs, s)]
    return p0, p1, p1 / (1.0 - p0 + p1)


def test_platt_large_n_narrow_spread_recovers_the_slope():
    rng = np.random.default_rng(3)
    n = 50_000
    truth = rng.uniform(.30, .62, n)
    raw = .39 + (truth - .30) * (.08 / .32)          # the same ranking squeezed into [0.39, 0.47]
    y = (rng.random(n) < truth).astype(float)
    a, b = D._fit_platt(raw, y, D.PLATT_RIDGE)
    p = D._sigmoid(D._platt_affine(a, b, raw))
    assert b > 3. and np.quantile(p, .9) >= .53
    test = (rng.random(n) < truth).astype(float)
    assert np.mean((p - test) ** 2) < np.mean((test.mean() - test) ** 2) - 1e-3
    # Few rows keep the prior's pull towards identity.
    a_small, b_small = D._fit_platt(raw[:40], y[:40], D.PLATT_RIDGE)
    assert 0. <= b_small <= D.PLATT_SLOPE_MAX


def test_venn_abers_fast_equivalence():
    rng = np.random.default_rng(5)
    p_cal = np.round(rng.uniform(.3, .7, 3000), 3)
    y_cal = (rng.random(3000) < p_cal).astype(float)
    p_test = np.r_[np.round(rng.uniform(.25, .75, 40), 3), p_cal[:5], .0, 1.]
    for got, want in zip(isotonic.venn_abers(p_cal, y_cal, p_test), _reference_venn_abers(p_cal, y_cal, p_test)):
        np.testing.assert_array_equal(got, want)
    big = rng.uniform(.3, .7, 50_000)
    start = time.perf_counter()
    isotonic.venn_abers(np.round(big, 3), (rng.random(big.size) < big).astype(float), np.linspace(.3, .7, 65))
    assert time.perf_counter() - start < 3.


def test_profitability_dispersion_diagnostics():
    week = D.WEEK_NS
    issue = np.r_[np.full(80, 0), np.arange(1, 21) * week].astype(np.int64)
    actions = np.ones(issue.size, dtype=np.int64)
    ev = D._profitability(issue, issue + 1, actions, np.full(issue.size, 50.), 27., 1, 10, True)
    assert ev["max_block_row_share"] == .8
    assert ev["effective_blocks"] == 100 ** 2 / (80 ** 2 + 20)
    assert ev["active_blocks"] == 21


def test_platt_prior_counts_days_not_rows():
    rng = np.random.default_rng(9)
    days, per_day = 4, 2000
    times = np.repeat(np.arange(days), per_day) * D.DAY_NS
    raw = rng.uniform(.35, .55, days * per_day)
    shock = np.repeat(rng.normal(0., 1.2, days), per_day)       # a day-level move the score does not know
    y = (rng.random(raw.size) < 1. / (1. + np.exp(-(np.log(raw / (1 - raw)) + shock)))).astype(float)
    assert D._design_effect(times) == per_day and D._design_effect(None) == 1.
    _, b_rows = D._fit_platt(raw, y, D.PLATT_RIDGE)
    _, b_days = D._fit_platt(raw, y, D.PLATT_RIDGE, D._design_effect(times))
    assert abs(b_days - 1.) < abs(b_rows - 1.)


def test_selection_cap_scales_with_the_slice():
    from rmf.trainer import selection_cap, training_options
    assert selection_cap(2048, 100_000, "sqrt") == 14_310 and selection_cap(2048, 100_000) == 2048
    assert selection_cap(2048, 1000, "sqrt") == 2048 and selection_cap(0, 10**6, "sqrt") == 0
    import pytest
    with pytest.raises(Exception):
        training_options({"selection_rows_scale": "linear"})


def test_ledger_daily_width_counts_rows_only_once_recorded():
    from rmf import daily_width as DW
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    pool = PITPool([CalibratedMixture([[1.]], [[0.]], [[.02]])])
    day = 86_400_000_000_000
    n = 120
    issue = np.arange(n, dtype=np.int64) * day
    avail = issue + 5 * day
    outcome = np.full(n, .05)                                    # every outcome far outside +-0.0256
    kw = dict(outcome=outcome, lower80=np.full(n, -.0256), upper80=np.full(n, .0256), issue_ns=issue,
              label_available_ns=avail)
    asof = int(issue[-1] + day)
    wide, width = DW.apply_ledger_daily_width(pool, horizon=5, delay=1, asof_ns=asof, **kw)
    assert width.scale > 1. and width.support_days > 0 and wide is not pool
    late, none = DW.apply_ledger_daily_width(pool, horizon=5, delay=1, asof_ns=asof,
                                             recorded_ns=np.full(n, asof + day), **kw)
    assert late is pool and none.scale == 1.
    for h, d in ((3, 1), (5, 2)):
        same, _ = DW.apply_ledger_daily_width(pool, horizon=h, delay=d, asof_ns=asof, **kw)
        assert same is pool
