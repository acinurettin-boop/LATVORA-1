"""A centre fit must not buy CRPS gain by breaking long-horizon tail coverage."""
import numpy as np
import pytest

from rmf import calibration as cal
from rmf.calibration import fit_conformal_quantile


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_default_ecdf_rejects_tail_regression_even_when_all_proper_scores_improve(seed):
    # Symmetric centre fit; the next chronological block has a wider tail.
    # Sign probability stays exactly 1/2, so this isolates the coverage guard.
    rng = np.random.default_rng(seed)
    fit = rng.normal(0, .45, 200)
    check = rng.normal(0, .45, 200)
    check[:20] = rng.normal(0, 2.5, 20)
    y = np.r_[fit, -fit, check, -check]
    asof = 10 * np.arange(y.size, dtype=np.int64)
    w = np.ones((y.size, 1))
    result = fit_conformal_quantile(
        w, w * 0, w, y, asof * 0, asof * 0 + 21, asof, [(0, 21)],
        base="raw", n_blocks=2, fit_fraction=.5, min_rows=200,
        label_avail=asof + 1, fit_span=[0, 8000],
    )
    knot = result["knots"][0]
    assert knot["n_fit"] == knot["n_check"] == 400
    assert knot["coverage_err_after"] < knot["coverage_err_before"]
    assert abs(knot["coverage_check_after"][2] - .95) > abs(knot["coverage_check_before"][2] - .95)
    assert knot["holdout_crps_after"] is None
    assert knot["holdout_crps_skipped"] == "check_slice_level_coverage_regression"
    # Independently establish the CRPS tradeoff without requiring the fitter
    # to integrate a candidate already refused by its tail coverage.
    before = cal.CalibratedMixture(w[400:], w[400:]*0, w[400:])
    uk, g = cal.pit_ecdf_map(before.pit(y[:400]), 41, 50.)
    after = cal.CalibratedMixture(w[400:], w[400:]*0, w[400:], uk, np.tile(g, (400, 1)))
    assert after.crps(y[400:]).mean() < before.crps(y[400:]).mean()
    assert knot["holdout_nll_delta"] < 0
    assert knot["holdout_brier_after"] == knot["holdout_brier_before"] == .25
    assert not knot["accepted"]
    assert knot["fallback"] == "check_slice_level_coverage_regression"
    # Keep the base calibration. The conformal method itself stays active.
    assert result["method"] == "conformal_quantile"
    assert knot["pit_g"] == knot["pit_u"]
