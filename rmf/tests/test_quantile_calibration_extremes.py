"""Float64 boundaries for residual quantiles and guarded admission."""
from fractions import Fraction

import numpy as np
import pytest

from rmf import quantile_calibration as qc

LARGE = 1.2e308
MAX = float(np.finfo(np.float64).max)
SUBNORMAL = float.fromhex("0x0.0000000000001p-1022")


def test_opposite_finite_residuals_interpolate_to_zero():
    forecasts = np.array([LARGE] * 25 + [0.] * 25)[:, None]
    observed = np.array([0.] * 25 + [LARGE] * 25)
    with np.errstate(all="raise"):
        cal = qc.fit_offsets([.5], forecasts, observed, minimum_rows=50)
        guarded, report = qc.fit_offsets_guarded([.5], forecasts, observed, np.arange(50), minimum_rows=50)
    assert cal.offsets_bps == guarded.offsets_bps == (0.,)
    assert cal.coverage_before == cal.coverage_after == (.5,)
    assert not report["admitted"]
    assert report["check_pinball_none_bps"] == LARGE / 2
    assert report["check_pinball_offsets_bps"] == report["check_pinball_none_bps"]


def test_guard_fit_interpolates_opposite_residuals_before_applying_offset():
    forecasts = np.array([LARGE] * 25 + [0.] * 35)[:, None]
    observed = np.array([0.] * 25 + [LARGE] * 25 + [0.] * 10)
    with np.errstate(all="raise"):
        cal, report = qc.fit_offsets_guarded([.5], forecasts, observed, np.arange(60), holdout=1/6,
                                             z_crit=0, shrink=0, block_ns=1, minimum_rows=50)
    assert report["fit_rows"] == 50
    assert report["check_offsets_bps"] == [0.]
    assert cal.offsets_bps == (0.,)


def test_guard_can_shrink_an_out_of_range_residual_before_rounding():
    forecasts = np.array([-LARGE] * 25 + [0.] * 25)[:, None]
    observed = np.full(50, LARGE)
    with np.errstate(all="raise"):
        cal, report = qc.fit_offsets_guarded([.5], forecasts, observed, np.arange(50), holdout=.5,
                                             shrink=25., block_ns=1, minimum_rows=50)
    assert report["admitted"]
    assert cal.offsets_bps == (LARGE,)
    assert report["check_pinball_none_bps"] == LARGE / 2
    assert report["check_pinball_offsets_bps"] == 0.


def test_interpolation_preserves_subnormal_after_cancelling_large_residuals():
    forecasts = np.array([LARGE] * 25 + [-LARGE] * 25)[:, None]
    observed = np.array([0.] * 25 + [2 * SUBNORMAL] * 25)
    with np.errstate(all="raise"):
        cal = qc.fit_offsets([.5], forecasts, observed, minimum_rows=50)
    assert cal.offsets_bps == (SUBNORMAL,)


def test_subnormal_order_statistics_survive_unselected_overflowing_residuals():
    forecasts = np.array([-LARGE] * 24 + [0.] * 2 + [LARGE] * 24)[:, None]
    observed = np.array([LARGE] * 24 + [SUBNORMAL] * 2 + [-LARGE] * 24)
    with np.errstate(all="raise"):
        cal = qc.fit_offsets([.5], forecasts, observed, minimum_rows=50)
    assert cal.offsets_bps == (SUBNORMAL,)


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("operation", ["offset", "shift"])
def test_rejects_unrepresentable_calibration_values(guarded, operation):
    if operation == "offset":
        forecasts = np.full((50, 1), -LARGE)
        observed = np.full(50, LARGE)
    else:
        forecasts = np.array([0.] * 25 + [LARGE] * 25)[:, None]
        observed = np.array([LARGE] * 25 + [LARGE] * 25)
    with np.errstate(all="raise"), pytest.raises(qc.CalibrationError) as err:
        if guarded:
            qc.fit_offsets_guarded([.5], forecasts, observed, np.arange(50), holdout=.5, block_ns=1,
                                   shrink=0, minimum_rows=50)
        else:
            qc.fit_offsets([.5], forecasts, observed, minimum_rows=50)
    assert err.value.code == "CALIBRATION_EVIDENCE_INVALID"
    message = "residual quantile offset" if operation == "offset" else "adjusted forecast quantile"
    assert message in err.value.detail


def test_pinball_uses_exact_fallback_with_small_and_large_rows_in_strict_mode():
    forecasts = np.array([[-MAX], [0.]])
    observed = [MAX, 1.]
    expected = float(Fraction(SUBNORMAL) * (2 * Fraction(MAX) + 1) / 2)
    with np.errstate(all="raise"):
        score = qc.mean_pinball_loss([SUBNORMAL], forecasts, observed)
    assert score == expected
    with np.errstate(all="raise"), pytest.raises(qc.CalibrationError) as err:
        qc.mean_pinball_loss([.75], forecasts[:1], observed[:1])
    assert err.value.code == "CALIBRATION_EVIDENCE_INVALID"


def test_pinball_fallback_rejects_a_score_past_max_even_when_rounded_back():
    level = .5 + 2.**-53
    actual = MAX - 3 * float.fromhex("0x1p971")
    exact = Fraction(level) * (Fraction(actual) + Fraction(MAX))
    assert exact > MAX and float(exact) == MAX
    with np.errstate(all="raise"), pytest.raises(qc.CalibrationError) as err:
        qc.mean_pinball_loss([level], [[-MAX]], [actual])
    assert err.value.code == "CALIBRATION_EVIDENCE_INVALID"


def test_fit_rejects_a_shift_past_max_even_when_rounded_back():
    forecasts = np.array([0.] * 25 + [MAX] * 25)[:, None]
    observed = np.array([2 * SUBNORMAL] * 25 + [MAX] * 25)
    with np.errstate(all="raise"), pytest.raises(qc.CalibrationError) as err:
        qc.fit_offsets([.5], forecasts, observed, minimum_rows=50)
    assert err.value.code == "CALIBRATION_EVIDENCE_INVALID"
    assert "adjusted forecast quantile" in err.value.detail


def test_guard_keeps_coverage_signal_at_subnormal_level():
    with np.errstate(all="raise"):
        cal, report = qc.fit_offsets_guarded([SUBNORMAL], np.zeros((50, 1)), np.ones(50), np.arange(50),
                                             holdout=.5, shrink=0, block_ns=1, minimum_rows=50)
    assert report["fit_level_z"] == [-5.]
    assert report["admitted"]
    assert cal.offsets_bps == (1.,)


def test_normal_quantiles_and_pinball_match_the_previous_numpy_path_bitwise():
    levels = np.array([.03, .17, .5, .82, .98])
    rng = np.random.default_rng(47)
    forecasts = np.sort(rng.normal(size=(100, len(levels))), axis=1)
    observed = rng.normal(size=100)
    err = observed[:, None] - forecasts
    offsets = np.array([np.quantile(err[:, j], level, method="linear") for j, level in enumerate(levels)])
    pinball = np.mean(np.maximum(levels * err, (levels - 1) * err))
    with np.errstate(all="raise"):
        cal = qc.fit_offsets(levels, forecasts, observed)
        actual = qc.mean_pinball_loss(levels, forecasts, observed)
    np.testing.assert_array_equal(np.array(cal.offsets_bps).view(np.uint64), offsets.view(np.uint64))
    assert actual.hex() == float(pinball).hex()


def test_normal_guard_matches_the_previous_numpy_path_bitwise():
    levels = np.array([.2, .5, .8])
    forecasts = np.tile([-1., 0., 1.], (100, 1))
    observed = np.linspace(2., 4., 100)
    fit = 67
    shrink = 8.
    weight = fit / (fit + shrink)
    expected = np.array([weight * float(np.quantile(observed[:fit] - forecasts[:fit, j], q, method="linear"))
                         for j, q in enumerate(levels)])
    with np.errstate(all="raise"):
        cal, report = qc.fit_offsets_guarded(levels, forecasts, observed, np.arange(100), block_ns=1, shrink=shrink)
    assert report["admitted"] and report["fit_rows"] == fit
    np.testing.assert_array_equal(np.array(cal.offsets_bps).view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("levels,forecasts,observed", [
    (["wrong"], [[0.]], [0.]),
    ([10**1000], [[0.]], [0.]),
    ([.5], [["wrong"]], [0.]),
    ([.5], [[0.]], [object()]),
    ([.5], [[10**1000]], [0.]),
    ([.5], [[0.]], [10**1000]),
])
def test_invalid_numeric_evidence_always_uses_the_calibration_error_code(levels, forecasts, observed):
    with np.errstate(all="raise"), pytest.raises(qc.CalibrationError) as err:
        qc.fit_offsets(levels, forecasts, observed, minimum_rows=1)
    assert err.value.code == "CALIBRATION_EVIDENCE_INVALID"
