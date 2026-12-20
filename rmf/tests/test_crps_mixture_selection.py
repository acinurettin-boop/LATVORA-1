"""Analytical CRPS weight selection and strict causal-input contract tests."""
from __future__ import annotations

import numpy as np
import pytest

from rmf import dist
from rmf.crps_mixture_selection import (
    quadratic_terms, score_at_weight, fit_crps_weight,
)
from rmf.research_ensemble import blend_gaussian_mixtures


def _forecasts():
    n = 64
    y = np.linspace(-2, 2, n)
    self_ = (np.zeros((n, 1)), np.full((n, 1), -0.17),
             np.full((n, 1), .85))
    har = (np.zeros((n, 2)), np.zeros((n, 2)),
           np.broadcast_to([.60, 1.2], (n, 2)).copy())
    return self_, har, y


def test_quadratic_formula_matches_real_gaussian_mixture_crps_to_floating_precision():
    neural, har, y = _forecasts()
    a = dist.gmm_crps_np(*neural, y)
    b = dist.gmm_crps_np(*har, y)
    m = dist.gmm_crps_np(*blend_gaussian_mixtures(neural, har, har_weight=.5), y)
    terms = quadratic_terms(a, b, m)
    assert np.all(terms[2] >= 0)
    for w in (0, .1, .25, .5, .75, .9, 1):
        actual = dist.gmm_crps_np(*blend_gaussian_mixtures(
            neural, har, har_weight=w), y)
        np.testing.assert_allclose(score_at_weight(terms, w), actual,
                                   rtol=0, atol=5e-14)


def test_selection_is_bounded_and_conservatively_shrunk():
    neural, har, y = _forecasts()
    vals = [dist.gmm_crps_np(*model, y) for model in
            (neural, har, blend_gaussian_mixtures(neural, har, har_weight=.5))]
    result = fit_crps_weight(*vals, min_rows=50, shrink=.75)
    assert .05 <= result["raw_weight"] <= .95
    assert np.isclose(result["weight"], .5 + .25*(result["raw_weight"]-.5))
    assert result["validation_gain_vs_prior"] >= -1e-12
    assert result["n"] == len(y)
    assert fit_crps_weight(*vals, min_rows=50, shrink=1)["weight"] == .5


def test_input_validation_and_curvature_safety():
    a = np.ones(110)
    for args in ((a, a[:30], a), (a, a, a*2), (a, a, np.full_like(a, np.nan))):
        with pytest.raises(ValueError):
            fit_crps_weight(*args)
    with pytest.raises(ValueError, match="enough matured"):
        fit_crps_weight(a[:3], a[:3], a[:3])
    for invalid in (-.1, 1.1, np.nan, True):
        with pytest.raises(ValueError):
            score_at_weight((a, a, a), invalid)
    flat = fit_crps_weight(a, a, a)
    assert flat["weight"] == .5 and flat["raw_weight"] == .5




