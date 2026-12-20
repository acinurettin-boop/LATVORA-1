"""Mapped moments and PIT CRPS hardening: refusals and exact equivalences."""
import json
import math
from pathlib import Path
import warnings

import numpy as np
import pytest

from rmf import _mapped_moments as M
from rmf import _pit_crps as P
from rmf.calibration import CalibratedMixture


def _two_members():
    a = CalibratedMixture(np.array([[.6, .4]]), np.array([[-.01, .02]]), np.array([[.03, .05]]))
    b = CalibratedMixture(np.array([[1.]]), np.array([[.005]]), np.array([[.04]]))
    return a._moment_member(), b._moment_member()


def test_raw_pool_default_weights_are_equal_and_must_sum_to_one():
    members = _two_members()
    fields = ("log_mean", "log_variance", "arithmetic_mean", "arithmetic_variance")
    default = M.moment_arrays(members, fields, None, preserve_outer=True)
    half = M.moment_arrays(members, fields, (.5, .5), preserve_outer=True)
    assert all(np.array_equal(x, y) for x, y in zip(default, half))
    with pytest.raises(ValueError, match="summing to one"):
        M.moment_arrays(members, fields, (1., 1.), preserve_outer=True)


def test_refined_knot_bound_of_exact_roots_is_zero():
    case = json.loads((Path(__file__).parent / "fixtures/pit_mean_cut_radius.json").read_text())["cases"][0]
    law = CalibratedMixture(case["weights"], case["loc"], case["scale"], case["recal_u"], case["recal_g"])
    member = law._moment_member()
    origin = float(law.loc[0, np.argmax(law.weights[0])])
    used = M._knot_enclosures((member,), (np.array([origin]),), 0)[0][0][0]
    assert M._refined_knot_bound(member, 0, origin, 0., (used, used.copy(), used.copy())) == -math.inf


def test_gk21_rejected_halves_raise_no_warning():
    # Zero scale puts every node at l1, so all panels have a -inf peak and are rejected.
    ps = M._PieceSet(*(np.array([v]) for v in (0., 0., .3, 0., -1., 1., M._log_p(-1., 1.))))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ok, _ = M._gk21_exp_variance_pieces(ps, .3, M._Counters())
    assert not ok.any()


def test_unresolved_bound_refuses_nan():
    with pytest.raises(M.UnresolvedMoment):
        M._check_unresolved_bound([0.], math.nan, "X")
    M._check_unresolved_bound([-100.], 0., "X")


def test_hermite_tail_envelopes_match_polyval_bitwise():
    z = np.concatenate([np.linspace(0., 40., 997), [math.sqrt(5.), 1023.9, 1024., 5e3]])
    old = []
    zz = np.minimum(z, 1024.)
    tail = zz >= math.sqrt(5.)
    for coefficients, constant in zip(P._HERMITE_COEFFICIENTS, P._LOG_HERMITE_BOUNDS):
        bound = constant - .25 * zz * zz
        zt = zz[tail]
        bound[tail] = np.minimum(bound[tail], -.5 * zt * zt - P._LOG_NORMALIZER
                                 + np.log(np.polynomial.polynomial.polyval(zt, coefficients)))
        old.append(bound)
    assert all(np.array_equal(a, b) for a, b in zip(P._density_derivative_logs(z), old, strict=True))


def test_one_sided_gaussian_tail_matches_selection():
    rng = np.random.default_rng(3)
    z = rng.normal(scale=3., size=(40, 5, 3))
    z[0, 0, 0], z[1, 1, 1] = 0., -0.
    p = rng.dirichlet(np.ones(3), size=40)[:, None, :]
    left = rng.random(40) < .5
    cdf, sf = P._gaussian_tails(z, p)
    assert np.array_equal(P._gaussian_side(z, p, left), np.where(left[:, None], cdf, sf))


def test_mapped_crps_refuses_bad_pools():
    mix = CalibratedMixture(np.ones((1, 1)), np.zeros((1, 1)), np.ones((1, 1)))
    with pytest.raises(ValueError, match="member"):
        P.mapped_crps((), (), np.zeros(1))
    with pytest.raises(ValueError, match="masses"):
        P.mapped_crps((mix,), (.5, .5), np.zeros(1))
