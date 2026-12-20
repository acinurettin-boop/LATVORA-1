"""A loose global PDF maximum must not reject an otherwise accurate moment."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from rmf import _mapped_moments as M
from rmf.calibration import CalibratedMixture
from rmf.forecast_distribution import PITPool


def _case():
    data = json.loads((Path(__file__).parent / "fixtures/pit_mean_local_bound.json").read_bytes())
    mix = CalibratedMixture(data["weights"], data["loc"], data["scale"], data["recal_u"], data["recal_g"])
    return mix, float(data["oracle_mean"])


@pytest.mark.parametrize("pool", [False, True])
def test_real_mean_matches_high_precision_oracle(pool):
    mix, oracle = _case()
    dist = PITPool([mix, mix, mix]) if pool else mix
    got = dist.metrics(np.array([0.]))["mean"][0]
    assert got == pytest.approx(oracle, rel=1e-8, abs=0.)


@pytest.mark.parametrize("exponent", [-500, -200, -50, 50, 200, 500])
def test_refined_mean_preserves_units_across_extreme_scales(exponent):
    mix, oracle = _case()
    scaled = CalibratedMixture(mix.weights, np.ldexp(mix.loc, exponent),
                               np.ldexp(mix.scale, exponent), mix.recal_u, mix.recal_g)
    mean, = M.moment_arrays((scaled._moment_member(),), ("log_mean",))
    assert mean[0] == pytest.approx(math.ldexp(oracle, exponent), rel=1e-8, abs=0.)


def test_refinement_is_lazy_for_an_ordinary_resolved_mean(monkeypatch):
    mix, _ = _case()
    shifted = CalibratedMixture(mix.weights, mix.loc + 2., mix.scale, mix.recal_u, mix.recal_g)

    def unexpected(*args):
        raise AssertionError("ordinary means must keep the original fast path")

    monkeypatch.setattr(M, "_refined_knot_bound", unexpected)
    assert np.isfinite(PITPool([shifted]).metrics(np.array([0.]))["mean"]).all()


def test_unresolved_refinement_keeps_the_existing_refusal(monkeypatch):
    mix, _ = _case()
    monkeypatch.setattr(M, "_refined_knot_bound", lambda *args: math.log(1.))
    with pytest.raises(M.UnresolvedMoment, match="UNRESOLVED_LOG_MEAN_KNOT_BOUNDS"):
        PITPool([mix]).metrics(np.array([0.]))


def test_local_pdf_envelope_bounds_high_precision_component_maxima():
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng(47)
    cases = [([0.], [0.], [1.], -1., 1.),
             ([0.], [-1e308], [5e-324], 1e308, np.finfo(float).max),
             ([0.], [0.], [5e-324], 0., 5e-324),
             ([0.], [0.], [1.], 40., 41.)]
    for _ in range(80):
        scale = 10. ** rng.uniform(-100, 100)
        weights = rng.dirichlet(np.ones(4))
        mu = rng.normal(0, 2, 4) * scale
        sigma = rng.uniform(.01, 3, 4) * scale
        lo = float(rng.normal() * scale)
        hi = lo + float(rng.uniform(.001, 1) * scale)
        cases.append((np.log(weights), mu, sigma, lo, hi))
    with mp.workdps(85):
        for log_w, mu, sig, lo, hi in cases:
            upper = M._local_log_density_upper(log_w, mu, sig, lo, hi)
            terms = []
            for w, m, s in zip(log_w, mu, sig, strict=True):
                w, m, s = map(mp.mpf, (float(w), float(m), float(s)))
                nearest = max(mp.mpf(lo), min(m, mp.mpf(hi)))
                terms.append(w - mp.log(s) - ((nearest-m)/s)**2/2 - mp.log(2*mp.pi)/2)
            largest = max(terms)
            exact = largest + mp.log(mp.fsum(mp.exp(t-largest) for t in terms))
            assert mp.mpf(upper) >= exact
