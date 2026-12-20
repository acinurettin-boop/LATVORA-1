"""Calibration hardening: fail-closed inputs and exact behaviour of the corrected paths."""
import math

import numpy as np
import pytest

from rmf import calibration as C


def _knot(coef, x_mean, x_sd, a=0.1, b=1.0):
    return {"a": a, "b": b, "coef": coef, "x_mean": x_mean, "x_sd": x_sd}


def test_stack_dropped_column_cannot_poison_and_finite_rows_are_unchanged():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, 3))
    k = _knot([0.2, 0.0, -0.1], [0.1, 0.0, 0.3], [1.5, 1.0, 0.7])
    lsn = rng.normal(size=6)
    ref = np.clip(0.1 + ((x - np.array(k["x_mean"])) / np.array(k["x_sd"])) @ np.array(k["coef"]),
                  math.log(.25), math.log(4.))
    got = C._stack_log_mult(k, lsn, x, (.25, 4.))
    assert np.array_equal(got, ref)
    x_bad = x.copy()
    x_bad[:, 1] = np.nan
    k_bad = dict(k, x_mean=[0.1, float("nan"), 0.3])
    assert np.array_equal(C._stack_log_mult(k_bad, lsn, x_bad, (.25, 4.)), ref)


def test_stack_non_finite_snet_is_not_clipped_to_a_bound():
    k = _knot([0.0], [0.0], [1.0], a=0.0, b=1.5)
    lsn = np.array([0.1, np.inf, -np.inf, np.nan])
    out = C._stack_log_mult(k, lsn, np.zeros((4, 1)), (.25, 4.))
    assert math.isfinite(out[0]) and np.isnan(out[1:]).all()


def test_stack_multiplier_refuses_misshaped_log_snet():
    cal = {"stack": {"features": ["a"]}, "knots": [], "bounds": [.25, 4.]}
    with pytest.raises(C.CalibrationError):
        C.stack_multiplier_array(cal, np.zeros(3, int), np.ones(3, int), np.zeros((3, 1)), np.zeros((3, 1)))


def _mix(n):
    return {"weights": np.ones((n, 1)), "loc": np.zeros((n, 1)), "scale": np.ones((n, 1)),
            "d": np.ones(n, int), "h": np.ones(n, int)}


def test_calendar_grouped_calibration_fails_closed_without_groups():
    knot = {"d": 1, "h": 1, "scale": 1.2}
    cal = {"method": "sigma_scale", "knots": [knot], "bounds": [.5, 2.], "weights_version": "w",
           "group_by": "calendar", "groups": {"A": {"method": "sigma_scale", "knots": [dict(knot, scale=0.9)]},
                                              "B": {"method": "sigma_scale", "knots": [knot]}}}
    with pytest.raises(C.CalibrationError, match="groups"):
        C.apply_calibration(_mix(4), "sigma_scale", cal)
    cm = C.apply_calibration({**_mix(2), "groups": np.array(["A", "B"])}, "sigma_scale", cal)
    assert cm.scale[:, 0].tolist() == [0.9, 1.2]


def test_conformal_maps_of_an_empty_batch():
    uk = np.linspace(0, 1, 5)
    cal = {"knots": [{"d": 1, "h": 1, "pit_u": uk.tolist(), "pit_g": uk.tolist()}]}
    u, G = C.conformal_maps_array(cal, np.zeros(0, int), np.zeros(0, int))
    assert np.array_equal(u, uk) and G.shape == (0, 5)


def test_pit_maps_need_two_knots():
    with pytest.raises(C.CalibrationError, match="n_knots"):
        C.pit_ecdf_map(np.array([.5]), 1, 10.)


def test_equal_eval_weights_weigh_panels_equally():
    w = C.EqualEvalWeights()
    cells = {("A", 1, h): .1 for h in (1, 2, 3)} | {("B", 1, h): .4 for h in range(1, 7)}
    assert w.balanced(cells) == pytest.approx(.25)
    one = {("A", 1, 1): .1, ("A", 1, 2): .2, ("A", 2, 1): 9.}
    assert w.balanced(one) == C.ProtocolWeights.balanced(w, one)


def test_zero_length_label_windows_at_one_instant_count_once():
    assert C.independent_blocks([100] * 5, [100] * 5) == 1
    assert C.independent_blocks([0, 10, 20], [10, 20, 30]) == 3


def test_loc_shrink_refuses_a_non_finite_baseline():
    w = np.ones((4, 1))
    mu = np.array([[.5], [np.nan], [.2], [.1]])
    with pytest.raises(C.CalibrationError):
        C._fit_loc_scale_slice(w, mu, np.ones((4, 1)), np.array([.1, -.2, .3, .4]))
