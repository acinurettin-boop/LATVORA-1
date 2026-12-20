"""Plain bps uncertainty without an intermediate rounded variance."""

import math

import numpy as np
import pytest

from rmf import api


_TINY_WIDTH = float.fromhex("0x1.8p-538")
_MIN_SUBNORMAL = math.ulp(0.)
_OVERFLOW_VARIANCE_WIDTH = math.sqrt(500.)


def _ref_overflow_variance_std():
    # The relative correction sqrt(1-exp(-sigma²)) is below float64 precision.
    return 1e4 * math.exp(_OVERFLOW_VARIANCE_WIDTH ** 2)


def _batch_inputs():
    location = np.array([.03125, 0., 0., 0., 0., 350., -350., 0., -760., 0.])[:, None]
    width = np.array([.0625, _TINY_WIDTH, _TINY_WIDTH, _TINY_WIDTH, float.fromhex("0x1.6p-538"),
                      _TINY_WIDTH, _TINY_WIDTH, _OVERFLOW_VARIANCE_WIDTH, .5, 27.])[:, None]
    logits = np.log([1., 1., 2.**-200, 2.**200, 1., 2.**200, 1., 1., 1., 1.])[:, None]
    confidence = np.array([.9, .8, .9, .5, .9, .9, .9, .8, .75, .9])
    threshold = np.array([np.nan, 30., np.nan, np.nan, -20., 50., np.nan, np.nan, 25., np.nan])
    return logits, location, width, confidence, threshold


def _queries(module, confidence, threshold):
    return [module.Query(0, 1, confidence=float(c), threshold_bps=None if np.isnan(t) else float(t))
            for c, t in zip(confidence, threshold, strict=True)]


# The subnormal and shifted values are rounded 80-digit analytic references
# from the independent subnormal standard deviation investigation.
@pytest.mark.parametrize(
    ("location", "width", "variance", "expected"),
    [
        (0., _TINY_WIDTH, _MIN_SUBNORMAL, float.fromhex("0x1.d4c0000000000p-525")),
        (0., float.fromhex("0x1.6p-538"), 0., float.fromhex("0x1.adb0000000000p-525")),
        (-350., _TINY_WIDTH, 0., float.fromhex("0x0.01e78d29ce334p-1022")),
        (0., _OVERFLOW_VARIANCE_WIDTH, math.inf, _ref_overflow_variance_std()),
    ],
    ids=["positive-subnormal-variance", "zero-variance", "positive-subnormal-bps-std", "infinite-variance"],
)
def test_plain_std_can_be_representable_when_the_variance_loses_information(location, width, variance, expected):
    lw, mu, scale = np.array([0.]), np.array([location]), np.array([width])
    q = api.Query(0, 1)
    scalar = api._numbers(lw, mu, scale, q)
    rows = api.numbers_rows(lw[None, :], mu[None, :], scale[None, :], q.confidence)
    assert rows["arith_var"][0] == variance
    for got in (scalar, api.numbers_row_dict(rows, 0, q), api.numbers_dicts(rows, [q])[0]):
        assert got["return_std_bps"] == pytest.approx(expected, rel=2e-12, abs=0.)


def test_plain_tiny_two_component_std_keeps_within_and_between_contributions():
    lw = np.log([.25, .75])
    location = np.array([-_TINY_WIDTH, _TINY_WIDTH])
    width = np.array([_TINY_WIDTH, _TINY_WIDTH])
    expected = float.fromhex("0x1.360c8a11a86a3p-524")
    q = api.Query(0, 1)
    result = api._numbers(lw, location, width, q)
    assert result["return_std_bps"] == pytest.approx(expected, rel=2e-12, abs=0.)


def test_mixed_plain_rows_keep_ordinary_bits_and_both_serializers():
    lw, loc, width, confidence, threshold = _batch_inputs()
    queries = _queries(api, confidence, threshold)
    rows = api.numbers_rows(lw, loc, width, confidence, threshold)
    assert "return_std_bps" in rows
    reference = float.fromhex("0x1.d4c0000000000p-525")
    np.testing.assert_allclose(rows["return_std_bps"][1:4], reference, rtol=2e-12, atol=0.)
    for i in (0, 5):
        normal = api.numbers_rows(lw[i:i + 1], loc[i:i + 1], width[i:i + 1], confidence[i], threshold[i])
        assert "return_std_bps" not in normal
        assert rows["return_std_bps"][i].tobytes() == (1e4 * np.sqrt(normal["arith_var"][0])).tobytes()
    assert rows["return_std_bps"][5] == pytest.approx(float.fromhex("0x1.c2ac724ade990p-20"), rel=2e-12, abs=0.)
    bulk = api.numbers_dicts(rows, queries)
    assert bulk == [api.numbers_row_dict(rows, i, q) for i, q in enumerate(queries)]
    assert bulk == [api._numbers(lw[i], loc[i], width[i], q) for i, q in enumerate(queries)]


@pytest.mark.parametrize(("location", "width", "expected"), [(-760., .5, 0.), (0., 27., math.inf)])
def test_plain_unrepresentable_bps_std_keeps_existing_zero_or_infinity(location, width, expected):
    lw, mu, scale = np.array([0.]), np.array([location]), np.array([width])
    q = api.Query(0, 1)
    rows = api.numbers_rows(lw[None, :], mu[None, :], scale[None, :], q.confidence)
    assert api._numbers(lw, mu, scale, q)["return_std_bps"] == expected
    assert api.numbers_row_dict(rows, 0, q)["return_std_bps"] == expected
    assert api.numbers_dicts(rows, [q])[0]["return_std_bps"] == expected


def test_empty_plain_batch_has_no_optional_std_column():
    rows = api.numbers_rows(np.empty((0, 1)), np.empty((0, 1)), np.empty((0, 1)), .8)
    assert "return_std_bps" not in rows
    assert all(column.shape == (0,) for column in rows.values())
    assert api.numbers_dicts(rows, []) == []
