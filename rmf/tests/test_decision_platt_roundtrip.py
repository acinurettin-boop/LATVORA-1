"""A stored Platt map retains its probabilities when applied live."""
from decimal import Decimal, localcontext
import json

import numpy as np
import pytest

from rmf import decision


def live_roundtrip(a, b, *, p_min=.5):
    cost = 27.
    long = decision.NetProbabilityCalibration("long", cost, "platt", {"a": a, "b": b}, 100, {"platt": .1})
    expected = decision.ExpectedReturnCalibration(cost, "identity", {}, 100, {"identity": 1.})
    evidence = {"long": {"status": "ENABLED", "reason": None, "rows": 100, "active_blocks": 10,
                         "mean_net_bps": 15., "ci95_bps": [10., 20.]}}
    calibration = decision.DecisionCalibration(long, None, expected, sides="LONG_ONLY", p_min=p_min, profitability=evidence,
                                              available_from_ns=100)
    document = json.loads(json.dumps(calibration.as_document(), allow_nan=False))
    restored = decision.DecisionCalibration.from_document(document)
    assert restored.as_document() == document
    return restored


@pytest.mark.parametrize("slope,probability,actions", [
    (1e308, [0., .5, 1.], [0, 1, 1]),
    (-1e308, [1., .5, 0.], [1, 1, 0]),
])
def test_live_platt_roundtrip_saturates_without_a_float_exception(slope, probability, actions):
    calibration = live_roundtrip(0., slope)
    raw = decision.surface([.1, .5, .9], [.9, .5, .1], [60., 60., 60.], 27.)
    with np.errstate(all="raise"):
        calibrated = calibration.apply(raw)
        got = decision.decide(calibrated, sides="LONG_ONLY", asof=[101, 101, 101])
    np.testing.assert_array_equal(calibrated["p_long"], probability)
    np.testing.assert_array_equal(got, actions)


def test_live_platt_roundtrip_preserves_ordinary_probability_bytes():
    a, b = -.4, 1.25
    calibration = live_roundtrip(a, b)
    probability = np.array([0., 1e-4, .1, .5, .9, 1.])
    raw = decision.surface(probability, 1. - probability, np.full(len(probability), 60.), 27.)
    clipped = np.clip(probability, 1e-6, 1. - 1e-6)
    affine = a + b * (np.log(clipped) - np.log1p(-clipped))
    odds = np.exp(-np.abs(affine))
    tail = odds / (1. + odds)
    reference = np.where(affine < 0., tail, 1. - tail)
    with np.errstate(all="raise"):
        predicted = calibration.apply(raw)["p_long"]
    np.testing.assert_array_equal(predicted.view(np.uint64), reference.view(np.uint64))


def exact_probability(a, b, probability):
    with localcontext() as ctx:
        ctx.prec = 400
        bounded = min(1. - decision.P_CLIP, max(decision.P_CLIP, float(probability)))
        p = Decimal.from_float(bounded)
        affine = Decimal.from_float(a) + Decimal.from_float(b) * (p / (1 - p)).ln()
        if abs(affine) > 800:
            return float(affine > 0)
        return float(1 / (1 + (-affine).exp()))


@pytest.mark.parametrize("center,slope", [(.8, 1e308), (.2, -1e308), (.8, 2e15)])
def test_large_platt_cancellation_uses_the_stored_float_parameters(center, slope):
    a = -float(slope * decision._logit([center])[0])
    p = np.array([np.nextafter(center, 0.), center, np.nextafter(center, 1.)])
    expected = [exact_probability(a, slope, x) for x in p]
    assert expected[1] != .5
    calibration = live_roundtrip(a, slope, p_min=.75)
    member = decision.NetProbabilityCalibration.from_document(json.loads(json.dumps(calibration.long.as_document())))
    raw = decision.surface(p, 1. - p, np.full(len(p), 60.), 27.)
    with np.errstate(all="raise"):
        direct = member.apply(p)
        scalar = member.apply(center)
        served = calibration.apply(raw)
        actions = decision.decide(served, p_min=.75, sides="LONG_ONLY", asof=[101] * len(p))
    np.testing.assert_allclose(direct, expected, rtol=0., atol=1e-15)
    assert scalar == direct[1]
    np.testing.assert_array_equal(served["p_long"], direct)
    np.testing.assert_array_equal(actions, np.asarray(expected) >= .75)


@pytest.mark.parametrize("center,edge", [(decision.P_CLIP, 0.), (1. - decision.P_CLIP, 1.)])
def test_large_platt_cancellation_preserves_binary64_clip_endpoints(center, edge):
    slope = 1e307
    a = -float(slope * decision._logit([center])[0])
    p = np.array([edge, np.nextafter(center, 0.), center, np.nextafter(center, 1.)])
    calibration = live_roundtrip(a, slope)
    raw = decision.surface(p, 1. - p, np.full(len(p), 60.), 27.)
    with np.errstate(all="raise"):
        got = calibration.apply(raw)["p_long"]
    expected = [exact_probability(a, slope, x) for x in p]
    assert expected[0] == expected[2] != .5
    np.testing.assert_array_equal(got, expected)


def test_large_platt_cancellation_can_reverse_the_intermediate_overflow_sign():
    p = np.array([.9409412443684386])
    a = -float(np.finfo(np.float64).max)
    b = 6.493739968000489e307
    assert exact_probability(a, b, p[0]) == 0.
    calibration = live_roundtrip(a, b)
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(calibration.long.apply(p), [0.])
