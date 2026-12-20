"""Regressions for uncertainty whose variance reaches the float64 subnormal range."""

import math
from unittest.mock import patch

import numpy as np
import pytest

from rmf import _mapped_moments, api
from rmf._mapped_moments import UnresolvedMoment
from rmf.calibration import CalibratedMixture
from rmf.forecast_distribution import PITPool


MIN_SUBNORMAL = math.ulp(0.)
TINY_WIDTH = 3 * 2.**-539


def _pool(locations, scales, weights, active_row=None):
    loc = np.asarray(locations)[:, None]
    scale = np.asarray(scales)[:, None]
    knots = maps = None
    if active_row is not None:
        knots = [0., .5, 1.]
        maps = np.tile(knots, (len(loc), 1))
        maps[active_row, 1] = .25
    mix = CalibratedMixture(np.ones_like(loc), loc, scale, knots, maps)
    return PITPool([mix] * len(weights), weights)


def test_plain_serving_std_before_subnormal_variance_projection():
    # For these tiny widths, std(expm1(X)) = exp(mu) * sigma to float64
    # relative precision. The omitted multiplicative correction is O(sigma**2).
    loc = np.array([.03125, 0., 0., 350., -350.])[:, None]
    width = np.array([.0625, TINY_WIDTH, 2.**-538, TINY_WIDTH, TINY_WIDTH])[:, None]
    lw = np.log(np.array([1., 2.**-200, 1., 2.**200, 1.]))[:, None]
    query = api.Query(0, 1)
    rows = api.numbers_rows(lw, loc, width, query.confidence)
    ordinary = api.numbers_rows(lw[:1], loc[:1], width[:1], query.confidence)
    assert "return_std_bps" not in ordinary
    assert rows["return_std_bps"][0].tobytes() == (1e4 * np.sqrt(ordinary["arith_var"][0])).tobytes()
    assert rows["arith_var"][1] == MIN_SUBNORMAL
    assert rows["arith_var"][2] == 0.
    assert rows["arith_var"][3] >= np.finfo(np.float64).tiny
    assert rows["arith_var"][4] == 0.
    for i in range(1, len(loc)):
        expected = math.exp(float(loc[i, 0])) * (1e4 * float(width[i, 0]))
        scalar = api._numbers(lw[i], loc[i], width[i], query)
        batch = api.numbers_row_dict(rows, i, query)
        assert scalar["return_std_bps"] == pytest.approx(expected, rel=2e-12, abs=0.)
        assert batch["return_std_bps"] == pytest.approx(expected, rel=2e-12, abs=0.)


@pytest.mark.parametrize("weights", [(1.,), (.5, .5), (8., 8.)])
def test_pool_serving_std_and_raw_arithmetic_variance(weights):
    query = api.Query(0, 1)
    pool = _pool([.75], [TINY_WIDTH], weights)
    # Exact within-law variance is exp(1.5 + q) * expm1(q), q = 9t/16.
    # Therefore it is about 2.521t and rounds to 3t, t = min positive float64.
    assert pool.arithmetic_moments()[1][0] == 3 * MIN_SUBNORMAL
    std = api._pit_pool_numbers(pool, [query])[0]["return_std_bps"]
    assert std == pytest.approx(math.exp(.75) * (1e4 * TINY_WIDTH), rel=2e-12, abs=0.)


@pytest.mark.parametrize("arithmetic", [False, True], ids=["log", "arithmetic"])
def test_only_subnormal_plain_pool_variance_uses_new_checked_route(arithmetic):
    if arithmetic:
        field = "arithmetic"
        tiny_loc, tiny_width = .75, TINY_WIDTH
        zero_loc, zero_width = .125, 2.**-537
    else:
        field = "log"
        tiny_loc, tiny_width = 0., 7 * 2.**-539  # Square = 49t/16.
        zero_loc, zero_width = 0., TINY_WIDTH
    loc = [.03125, .125, tiny_loc, zero_loc]
    width = [.0625, .5, tiny_width, zero_width]
    pool = _pool(loc, width, (.5, .5), active_row=1)
    ordinary = pool.take([0])._moment_dispatch(arithmetic)
    mapped = pool.take([1])._moment_dispatch(arithmetic)
    mean_field, var_field = f"{field}_mean", f"{field}_variance"
    # Capture the previous plain arithmetic independently of the new route.
    with np.errstate(under="ignore"):
        pairs = tuple(mix._plain([2])._plain_moments(arithmetic) for mix in pool.members)
        previous_mean, previous_variance = pool._moments(pairs)
    assert previous_variance[0] == 4 * MIN_SUBNORMAL

    with patch.object(pool, "_checked_moments", wraps=pool._checked_moments) as checked:
        mean, variance = pool._moment_dispatch(arithmetic)
    calls = [(call.args[0], call.args[1].tolist()) for call in checked.call_args_list]
    assert calls == [((mean_field, var_field), [3]), ((var_field,), [2]), ((mean_field, var_field), [1])]
    assert mean[2:3].tobytes() == previous_mean.tobytes()
    np.testing.assert_array_equal(variance[2:].view(np.uint64), [3, 1])
    for i, reference in enumerate((ordinary, mapped)):
        assert all(
            values[i:i + 1].tobytes() == expected.tobytes()
            for values, expected in zip((mean, variance), reference, strict=True)
        )


def test_subnormal_pool_variance_respects_checked_piece_limit(monkeypatch):
    pool = _pool([0.], [7 * 2.**-539], (.5, .5))
    monkeypatch.setattr(_mapped_moments, "MAX_PIECES", 1)
    with pytest.raises(UnresolvedMoment, match="PIECE_WORK_LIMIT") as exc:
        pool._moment_dispatch(False)
    assert exc.value.row == 0


def test_subnormal_pool_keeps_existing_typed_refusals():
    query = api.Query(0, 1)
    with pytest.raises(UnresolvedMoment, match="LOG_VARIANCE_NOT_REPRESENTED"):
        _pool([0.], [2.**-538], (.5, .5))._moment_dispatch(False)
    with pytest.raises(UnresolvedMoment, match="ARITHMETIC_VARIANCE_NOT_REPRESENTED"):
        _pool([0.], [27.], (.5, .5)).arithmetic_moments()
    with pytest.raises(api.ApiError, match="ARITHMETIC_MEAN_NOT_REPRESENTED"):
        api._pit_pool_numbers(_pool([0.], [TINY_WIDTH], (.5, .5)), [query])
    for loc, width in [(-760., .5), (0., 27.)]:
        with pytest.raises(api.ApiError, match="ARITHMETIC_STD_BPS_NOT_REPRESENTED"):
            api._pit_pool_numbers(_pool([loc], [width], (1.,)), [query])


@pytest.mark.parametrize(
    ("width", "weights", "variance_steps"),
    [(TINY_WIDTH, (1.,), 1), (7 * 2.**-539, (.5, .5), 3)],
    ids=["single", "repeated"],
)
def test_pool_log_std_uses_the_width_before_variance_rounding(width, weights, variance_steps):
    pool = _pool([0.], [width], weights)
    assert pool._moment_dispatch(False)[1][0] == variance_steps * MIN_SUBNORMAL
    with patch.object(pool, "_checked_moments", wraps=pool._checked_moments) as checked:
        metrics = pool.metrics([0.])
    assert metrics["std"][0] == pytest.approx(width, rel=2e-12, abs=0.)
    assert [(c.args[0], c.args[1].tolist()) for c in checked.call_args_list] == [
        (("log_variance",), [0]), (("log_log_variance",), [0]),
    ]


def test_pool_log_std_projects_only_the_subnormal_row():
    loc = np.array([[.25], [0.], [-.125]])
    widths = np.array([[.25], [TINY_WIDTH], [.5]])
    knots = [0., .25, .5, .75, 1.]
    maps = [knots, knots, [0., .125, .5, .875, 1.]]
    member = CalibratedMixture(np.ones_like(loc), loc, widths, knots, maps)
    pool = PITPool([member])
    outcomes = np.array([.125, 0., 0.])
    mean, variance = pool._moment_dispatch(False)
    with patch.object(pool, "_checked_moments", wraps=pool._checked_moments) as checked:
        metrics = pool.metrics(outcomes)
    assert [(c.args[0], c.args[1].tolist()) for c in checked.call_args_list] == [
        (("log_variance",), [1]), (("log_mean", "log_variance"), [2]), (("log_log_variance",), [1]),
    ]
    assert set(metrics) == {"crps", "mean", "nll", "p_up", "pit", "std"}
    assert metrics["std"][1] == pytest.approx(TINY_WIDTH, rel=2e-12, abs=0.)
    for row in (0, 2):
        assert metrics["std"][row].tobytes() == np.sqrt(variance[row]).tobytes()
    assert metrics["mean"].tobytes() == mean.tobytes()
    assert metrics["crps"].tobytes() == pool.crps(outcomes).tobytes()
    assert metrics["nll"].tobytes() == (-member.logpdf(outcomes)).tobytes()
    assert metrics["pit"].tobytes() == pool.cdf(outcomes).tobytes()
    assert metrics["p_up"].tobytes() == pool.prob_above(np.zeros(3)).tobytes()


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("width", [2.**-538, 2.**520], ids=["variance-underflow", "variance-overflow"])
def test_pool_log_std_retains_dimensional_variance_refusal(width):
    pool = _pool([0.], [width], (1.,))
    with patch.object(pool, "_checked_moments", wraps=pool._checked_moments) as checked:
        with pytest.raises(UnresolvedMoment, match="LOG_VARIANCE_NOT_REPRESENTED") as exc:
            pool.metrics([0.])
    assert exc.value.row == 0
    assert [(c.args[0], c.args[1].tolist()) for c in checked.call_args_list] == [
        (("log_mean", "log_variance"), [0]),
    ]
