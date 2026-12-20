"""Synthetic coverage, CRPS, Brier and NLL disagreements on the same check rows."""

import json
import math

import numpy as np
import pytest
from scipy.special import ndtri

from rmf import calibration as cal
from rmf.artifact import load_artifact, save_artifact


def _fit_raw(outcomes, *, n_blocks, fit_fraction, n_knots, prior_count, maturity=None, levels=(.5, .8, .95)):
    n = len(outcomes)
    asof = 10 * np.arange(n, dtype=np.int64)
    weights = np.ones((n, 1))
    return cal.fit_conformal_quantile(
        weights, np.zeros_like(weights), weights, outcomes, asof * 0, asof * 0 + 1, asof, [(0, 1)],
        base="raw", n_blocks=n_blocks, fit_fraction=fit_fraction, min_rows=10,
        n_knots=n_knots, prior_count=prior_count, label_avail=maturity, fit_span=[0, n * 10], levels=levels,
    )


def _nll_regression(poison=(0.01, 0.99)):
    fit = np.r_[np.repeat([0.375, 0.625], 19), poison]
    check = np.r_[np.ones(16) * 0.5, np.repeat([0.24, 0.76], 2)]
    maturity = 10 * np.arange(60, dtype=np.int64) + 5
    maturity[38:40] = 400  # Exactly at check_start, so neither outcome can fit the check map.
    return _fit_raw(ndtri(np.r_[fit, check]), n_blocks=3, fit_fraction=2 / 3, n_knots=5,
                    prior_count=1, maturity=maturity, levels=(.5, .8))


def test_selection_coverage_follows_the_winner_instead_of_the_rejected_pit_candidate():
    from rmf.trainer import _selection_coverage_err
    cal = _nll_regression()
    # NLL rejects an apparently better candidate. HPO must not credit it.
    assert _selection_coverage_err(cal) == pytest.approx(.5)
    # Nor may a poor discarded candidate disqualify a sound base.
    rejected = dict(accepted=False, coverage_err_before=.02, coverage_err_after=.31)
    accepted = dict(accepted=True, coverage_err_before=.27, coverage_err_after=.04)
    assert _selection_coverage_err({"knots": [rejected, accepted]}) == pytest.approx(.04)
    assert _selection_coverage_err({"knots": [dict(rejected, coverage_err_before=None)]}) is None
    # Fitting an extra diagnostic candidate cannot change the HPO constraint
    # on the configured primary forecast.
    assert _selection_coverage_err({"method": "sigma_scale", "alternatives": {cal["method"]: cal}}) is None


def test_conformal_rejects_nll_regression_after_the_other_three_checks_improve():
    result = _nll_regression()
    knot = result["knots"][0]
    assert (knot["check_start"], knot["n_fit"], knot["n_check"]) == (400, 38, 20)
    # Isolate the NLL guard: the original fixture also regressed at 95%.
    # The separate level-guard tests retain all 50/80/95 coverage conditions.
    assert knot["coverage_err_before"] == pytest.approx(0.5)
    assert knot["coverage_err_after"] == pytest.approx(0.3)
    assert knot["holdout_crps_after"] is None
    assert knot["holdout_crps_skipped"] == "check_slice_nll_regression"
    check_z = ndtri(np.r_[np.ones(16)*.5, np.repeat([.24,.76], 2)])
    w = np.ones((20, 1))
    before = cal.CalibratedMixture(w, w*0, w)
    uk, g = cal.pit_ecdf_map(np.repeat([.375,.625], 19), 5, 1.)
    after = cal.CalibratedMixture(w, w*0, w, uk, np.tile(g, (20, 1)))
    assert after.crps(check_z).mean() < before.crps(check_z).mean()
    assert knot["holdout_brier_after"] == knot["holdout_brier_before"] == 0.25
    assert not knot["accepted"] and knot["fallback"] == "check_slice_nll_regression"
    assert knot["pit_g"] == knot["pit_u"]
    # Outer PIT segments have slope 1/39 and the two centre segments 77/39.
    expected_delta = math.log(39) - 0.8 * math.log(77)
    assert knot["holdout_nll_after"] - knot["holdout_nll_before"] == pytest.approx(expected_delta, abs=1e-12)
    assert knot["holdout_nll_delta"] == pytest.approx(expected_delta, abs=1e-12)
    assert knot["holdout_nll_after"] > knot["holdout_nll_before"]
    json.dumps(result, allow_nan=False)

    changed_fit_tail = _nll_regression(poison=(0.98, 0.99))["knots"][0]
    for name in ("coverage_err_before", "coverage_err_after", "holdout_crps_before", "holdout_crps_after",
                 "holdout_brier_before", "holdout_brier_after", "holdout_nll_before", "holdout_nll_after",
                 "holdout_nll_delta"):
        assert knot[name] == changed_fit_tail[name]
    assert changed_fit_tail["fallback"] == knot["fallback"]


def test_paired_nll_guard_keeps_the_log_slope_difference_when_score_means_round_equal(monkeypatch):
    monkeypatch.setattr(cal.CalibratedMixture, "nll", lambda mix, y: np.full(y.shape, 1e20))
    knot = _nll_regression()["knots"][0]
    assert knot["holdout_nll_before"] == knot["holdout_nll_after"]
    assert knot["holdout_nll_delta"] > 0
    assert not knot["accepted"] and knot["fallback"] == "check_slice_nll_regression"


@pytest.mark.parametrize("improves_nll", [False, True], ids=["exact-tie", "lower-nll"])
def test_conformal_accepts_coverage_crps_gains_with_non_regressing_nll(improves_nll):
    fit = np.r_[np.repeat([0.109375, 0.484375, 0.515625, 0.890625], 2),
                np.repeat([0.453125, 0.546875], 28)]
    check = np.r_[np.full(60, 0.5), np.repeat([0.109375, 0.890625], 2)]
    if improves_nll:
        check[:2] = [0.453125, 0.546875]
    result = _fit_raw(ndtri(np.r_[fit, check]), n_blocks=2, fit_fraction=0.5, n_knots=33, prior_count=64)
    knot = result["knots"][0]
    assert knot["coverage_err_after"] < knot["coverage_err_before"]
    assert knot["holdout_crps_after"] < knot["holdout_crps_before"]
    assert knot["holdout_brier_after"] == knot["holdout_brier_before"]
    if improves_nll:
        # The two moved observations are in segments with slope 7.5, all others have slope 1.
        expected_delta = -2 * math.log(7.5) / 64
        assert knot["holdout_nll_after"] - knot["holdout_nll_before"] == pytest.approx(expected_delta, abs=1e-12)
        assert knot["holdout_nll_delta"] == pytest.approx(expected_delta, abs=1e-12)
    else:
        assert knot["holdout_nll_after"] == knot["holdout_nll_before"]
        assert knot["holdout_nll_delta"] == 0.0
    assert knot["accepted"] and knot["fallback"] is None


@pytest.mark.parametrize("legacy_failure", ["coverage", "crps", "brier"])
def test_finite_score_failures_are_reported_when_reached(monkeypatch, legacy_failure):
    if legacy_failure == "coverage":
        monkeypatch.setattr(cal, "coverage_of_pit", lambda u, levels: np.asarray(levels))
        expected = "check_slice_no_gain"
    elif legacy_failure == "crps":
        # A passing cheap NLL check is required to reach expensive integration.
        monkeypatch.setattr(cal, "_holdout_pit_nll", lambda *_: (1., .9, -.1))
        monkeypatch.setattr(cal.CalibratedMixture, "crps",
                            lambda mix, y: np.full(y.shape, 2.0 if mix.has_recal else 1.0))
        expected = "check_slice_crps_no_gain"
    else:
        monkeypatch.setattr(cal.CalibratedMixture, "brier_up",
                            lambda mix, y: np.full(y.shape, 0.36 if mix.has_recal else 0.25))
        expected = "check_slice_brier_regression"
    knot = _nll_regression()["knots"][0]
    assert (knot["holdout_nll_after"] < knot["holdout_nll_before"]) == (legacy_failure == "crps")
    assert knot["fallback"] == expected and not knot["accepted"]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_conformal_refuses_nonfinite_base_nll_before_integration(monkeypatch, bad):
    monkeypatch.setattr(cal.CalibratedMixture, "nll", lambda mix, y: np.full(y.shape, bad))
    monkeypatch.setattr(cal.CalibratedMixture, "crps", lambda *args: pytest.fail("CRPS must not run"))
    result = _nll_regression()
    knot = result["knots"][0]
    assert not knot["accepted"] and knot["fallback"] == "check_slice_nll_nonfinite"
    assert knot["holdout_nll_before"] is None and knot["holdout_nll_after"] is None and knot["holdout_nll_delta"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 0.0])
def test_conformal_refuses_unresolved_mapped_density_before_integration(monkeypatch, bad):
    with np.errstate(invalid="ignore", divide="ignore"):
        bad_log_slope = np.log(bad)
    monkeypatch.setattr(cal.CalibratedMixture, "_log_map_slope", lambda mix, y, u: np.full(u.shape, bad_log_slope))
    monkeypatch.setattr(cal.CalibratedMixture, "crps", lambda *args: pytest.fail("CRPS must not run"))
    result = _nll_regression()
    knot = result["knots"][0]
    assert not knot["accepted"] and knot["fallback"] == "check_slice_nll_nonfinite"
    assert math.isfinite(knot["holdout_nll_before"])
    assert knot["holdout_nll_after"] is None and knot["holdout_nll_delta"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("metric", ["coverage", "crps", "brier"])
def test_conformal_refuses_nonfinite_legacy_scores_with_json_safe_diagnostics(monkeypatch, metric):
    if metric == "coverage":
        monkeypatch.setattr(cal, "coverage_of_pit", lambda u, levels: np.full(len(levels), np.nan))
        field = "coverage_err_after"
    elif metric == "crps":
        monkeypatch.setattr(cal, "_holdout_pit_nll", lambda *_: (1., .9, -.1))
        monkeypatch.setattr(cal.CalibratedMixture, "crps",
                            lambda mix, y: np.full(y.shape, np.inf if mix.has_recal else 1.0))
        field = "holdout_crps_after"
    else:
        monkeypatch.setattr(cal.CalibratedMixture, "brier_up",
                            lambda mix, y: np.full(y.shape, np.nan if mix.has_recal else 0.25))
        field = "holdout_brier_after"
    result = _nll_regression()
    knot = result["knots"][0]
    assert (knot["holdout_nll_after"] < knot["holdout_nll_before"]) == (metric == "crps")
    assert knot["fallback"] == "check_slice_nonfinite_score" and not knot["accepted"]
    assert knot[field] is None
    json.dumps(result, allow_nan=False)


def test_conformal_artifact_without_nll_diagnostics_still_loads_and_replays(tmp_path):
    older = {"method": cal.CONFORMAL,
             "conformal": {"base": "raw", "integration_points": 256, "integration_sigmas": 8.0},
             "knots": [{"d": 0, "h": 1, "scale": 1.0, "pit_u": [0.0, 0.5, 1.0], "pit_g": [0.0, 0.4, 1.0]}]}
    path = tmp_path / "legacy-conformal.rmf"
    model_id = save_artifact(path, kind="self", tensors={"fixture": np.array([1.0], dtype=np.float32)},
                             configs={}, scope={"supported": []}, calibration=older)
    artifact = load_artifact(path)
    assert artifact.model_id == model_id and artifact.calibration == older
    weights = np.ones((1, 1))
    mix = cal.apply_calibration({"weights": weights, "loc": np.zeros_like(weights), "scale": weights,
                                 "d": np.array([0]), "h": np.array([1])}, cal.CONFORMAL, artifact.calibration)
    np.testing.assert_array_equal(mix.cdf(np.array([0.0])), [0.4])
