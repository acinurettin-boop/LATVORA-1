import numpy as np
import pytest
from rmf.calibration import CalibratedMixture
from rmf.daily_width import apply_daily_width, daily_width_at, interval_ratios
from rmf.forecast_distribution import PITPool

DAY = 86_400_000_000_000


def test_support_and_strict_maturity():
    issues = np.arange(18, dtype=np.int64)*DAY
    maturity = issues + 21*DAY
    ratios = np.full(len(issues), 1.4)
    assert daily_width_at(34*DAY, issues, maturity, ratios).scale == 1
    got = daily_width_at(35*DAY, issues, maturity, ratios)
    assert got.support_days == 14 and got.scale == pytest.approx(1.4**.25)
    ratios[14:] = np.nan
    assert daily_width_at(35*DAY, issues, maturity, ratios) == got
    assert daily_width_at(200*DAY, issues, maturity, ratios).support_days == 0


def test_repeated_assets_do_not_multiply_a_day():
    issued = np.arange(20,dtype=np.int64)*DAY
    maturity = issued + 21*DAY
    ratios = np.r_[np.full(17, 0.85), np.full(3, 1.5)]
    expected = daily_width_at(42*DAY, issued, maturity, ratios)
    assert expected.scale < 1
    indices = np.r_[np.arange(20), np.full(100,19)]
    assert daily_width_at(42*DAY, issued[indices], maturity[indices], ratios[indices]) == expected


def test_ratio_support_and_input_shape():
    y = [-3., 4., 0., np.nan, 1.]
    r = interval_ratios(y, [-2., -2., -1., -3., .2], [1., 2., 3., 2., .7])
    np.testing.assert_allclose(r, [1.5, 2., 0., np.nan, np.nan], equal_nan=True)
    with pytest.raises(ValueError):
        interval_ratios([1.], [], [1.])
    assert daily_width_at(0, [], [], []).scale == 1
    with pytest.raises(ValueError):
        daily_width_at(0, [1.], [2.], [1.])


def test_rescaling_preserves_direction_quantiles_and_wire():
    base=PITPool([CalibratedMixture([[1.]], [[.2]], [[1.3]], np.array([0.,.4,1.]), np.array([[0.,.3,1.]]))])
    assert apply_daily_width(base,1.) is base
    m=1.35
    new=apply_daily_width(base,m)
    levels=np.array([[.025,.1,.5,.9,.975]])
    np.testing.assert_allclose(new.quantiles_rows(levels),m*base.quantiles_rows(levels),rtol=1e-11)
    np.testing.assert_allclose(new.prob_above(np.zeros(1)),base.prob_above(np.zeros(1)),atol=2e-15)
    restored=PITPool.from_dict(new.as_dict())
    y=np.array([-.17])
    np.testing.assert_allclose(restored.crps(y),m*base.crps(y/m),rtol=1e-10)
    np.testing.assert_allclose(restored.nll(y),base.nll(y/m)+np.log(m),atol=1e-12)
    with pytest.raises(ValueError):
        apply_daily_width(base, np.nan)


def test_exact_quantile_boundary_survives_equal_replication():
    issued = np.arange(20, dtype=np.int64) * DAY
    maturity = issued + 21 * DAY
    ratios = np.r_[np.full(16, .8), np.full(4, 1.5)]
    expected = daily_width_at(42 * DAY, issued, maturity, ratios)
    assert expected.scale == pytest.approx(.8 ** (20 / 62))

    repeat = np.repeat(np.arange(20), 5)
    actual = daily_width_at(42 * DAY, issued[repeat], maturity[repeat], ratios[repeat])
    assert actual == expected


def test_quantile_with_large_coprime_day_sizes():
    sizes = [17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73,
             79, 83, 89, 97, 101]
    issued = np.repeat(np.arange(20, dtype=np.int64) * DAY, sizes)
    ratios = np.where(issued < 16 * DAY, .8, 1.5)
    expected = .8 ** (20 / 62)
    assert daily_width_at(42 * DAY, issued, issued + 21 * DAY, ratios).scale == pytest.approx(expected)
    ratios[0] = 1.5
    assert daily_width_at(42 * DAY, issued, issued + 21 * DAY, ratios).scale > 1


def test_validated_horizon_policy():
    from rmf.daily_width import VALIDATED_HORIZONS, daily_width_for
    assert VALIDATED_HORIZONS == (5, 21)
    issued = np.arange(30, dtype=np.int64) * DAY
    ratios = np.full(30, .7)
    for h in (5, 21):
        maturity = issued + h * DAY
        expected = daily_width_at(60 * DAY, issued, maturity, ratios)
        assert expected.scale < 1 and daily_width_for(h, 60 * DAY, issued, maturity, ratios) == expected
    assert daily_width_for(1, 60 * DAY, issued, issued + DAY, ratios).scale == 1
    for bad in (0, True, 5.0):
        with pytest.raises(ValueError):
            daily_width_for(bad, 60 * DAY, issued, issued + DAY, ratios)
