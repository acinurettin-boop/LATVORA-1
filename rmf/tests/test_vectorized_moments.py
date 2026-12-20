"""Numerical parity, work-budget, and contract tests for vectorized checked PIT moments."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import logsumexp

from rmf import _mapped_moments as MM
from rmf._quantile_batch import Member


def test_fast_logsumexp_helpers_match_scipy_bit_for_bit():
    rng = np.random.default_rng(11)
    cases = [
        np.array([0.0]),
        np.array([-1.2, -1.5, -1.5, -1.2]),  # exact ties at max (symmetric GMM weights)
        np.array([-10.0, -10.0, -10.0, -10.0]),
        np.array([-np.inf, -5.0, -5.0, -800.0]),
        np.array([-np.inf, -np.inf]),
        rng.uniform(-700.0, 700.0, size=164),
    ]
    for arr in cases:
        got = MM._lse1d(arr)
        want = float(logsumexp(arr))
        assert np.float64(got).tobytes() == np.float64(want).tobytes(), (arr[:4], got, want)
    assert MM._lse1d(np.empty(0, dtype=np.float64)) == -math.inf

    for width in (1, 2, 4, 8, 17):
        mat = rng.uniform(-700.0, 700.0, size=(41, width))
        mat[0, :] = -2.5  # all tied at max
        if width >= 2:
            mat[1, 0] = mat[1, -1] = 1.25
        mat[2, :] = -np.inf
        got2 = MM._lse_axis1(mat)
        want2 = logsumexp(mat, axis=1)
        assert got2.tobytes() == want2.tobytes(), width


def test_log_p_array_matches_scalar_log_p_within_roundoff():
    rng = np.random.default_rng(23)
    a = np.concatenate([
        np.array([-np.inf, -35.0, -10.0, -0.5, -0.2, 0.0, 0.2, 5.0, 2.0]),
        rng.uniform(-25.0, 25.0, size=200),
    ])
    b = np.concatenate([
        np.array([-10.0, -1.0, 0.0, 0.4, 2.0, np.inf, 10.0, 25.0, 1.0]),
        a[9:] + rng.uniform(-0.5, 8.0, size=200),
    ])
    got = MM._log_p_array(a, b)
    want = np.array([MM._log_p(float(ai), float(bi)) for ai, bi in zip(a, b, strict=True)], dtype=np.float64)
    # Scalar libm and SIMD log/exp can differ in the final mantissa bits.
    assert got.dtype == want.dtype and got.shape == want.shape
    valid = a < b
    assert np.all(np.isneginf(got[~valid]))
    assert np.all(np.isfinite(got[valid])) and np.all(got[valid] <= 0)
    # Subtraction in log space can amplify rounding (five ULPs on Linux).
    np.testing.assert_array_max_ulp(got[valid], want[valid], maxulp=8)
    # Independently check intervals spanning zero via the Gaussian CDF.
    cross = (a < 0) & (b > 0)
    ref = [0.5 * (math.erf(hi / math.sqrt(2)) - math.erf(lo / math.sqrt(2)))
           for lo, hi in zip(a[cross], b[cross], strict=True)]
    np.testing.assert_allclose(np.exp(got[cross]), ref, rtol=0, atol=2 * np.finfo(np.float64).eps)


def test_exact_reflection_lazy_short_circuit_matches_full_fraction_check():
    # Exact dyadic grid so a + b == 1 holds in exact binary Fraction arithmetic
    u_sym = np.linspace(0.0, 1.0, 17)
    g_half = np.array([0.0, 0.03125, 0.09375, 0.15625, 0.21875, 0.28125, 0.34375, 0.4375, 0.5])
    g_sym_ni = np.concatenate([g_half, 1.0 - g_half[-2::-1]])
    # Near-symmetric within 1e-13 (must NOT be accepted by float pre-check!)
    g_near = g_sym_ni.copy()
    g_near[1] += 1e-13
    # Clearly asymmetric
    g_asym = u_sym ** 1.15

    w = np.array([[0.3, 0.2, 0.2, 0.3]])
    mu = np.array([[-0.01, -0.002, 0.002, 0.01]])
    sig = np.array([[0.02, 0.01, 0.01, 0.02]])
    for g_row, expected in ((g_sym_ni, True), (g_near, False), (g_asym, False)):
        m = Member(w, mu, sig, u_sym, g_row[None, :])
        assert MM._exact_reflection((m,), 0, (1.0,)) is expected


@pytest.mark.parametrize("preserve_outer", [False, True])
def test_gk21_small_sigma_arithmetic_variance_matches_quad_and_respects_work_limit(monkeypatch, preserve_outer):
    rng = np.random.default_rng(47)
    u = np.linspace(0.0, 1.0, 41)
    # Small 1m-like scale (sigma ~ 2e-4) forces _exp_moments into the local quadrature variance path.
    members = []
    for pwr in (0.92, 1.08, 1.14):
        w = rng.dirichlet(np.ones(4), size=6)
        mu = rng.normal(0.0, 1e-4, size=(6, 4))
        sg = rng.uniform(1e-4, 4e-4, size=(6, 4))
        g = np.broadcast_to(u ** pwr, (6, 41)).copy()
        members.append(Member(w, mu, sg, u, g))
    members = tuple(members)
    fields = ("log_mean", "log_log_variance", "arithmetic_mean", "log_arithmetic_variance")
    fast = MM.moment_arrays(members, fields, preserve_outer=preserve_outer)

    # Compare against pure scalar scipy.integrate.quad fallback (GK21 disabled)
    monkeypatch.setattr(
        MM, "_gk21_exp_variance_pieces",
        lambda ps, l1, counters: (np.zeros(len(ps), dtype=bool), np.full(len(ps), -np.inf)),
    )
    quad_ref = MM.moment_arrays(members, fields, preserve_outer=preserve_outer)
    for f, a, b in zip(fields, fast, quad_ref, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-15, err_msg=f)

    # Work-budget enforcement: MAX_QUAD_EVALS must still stop oversized GK21 requests
    monkeypatch.undo()
    monkeypatch.setattr(MM, "MAX_QUAD_EVALS", 10)
    with pytest.raises(MM.UnresolvedMoment, match="QUADRATURE_WORK_LIMIT"):
        MM.moment_arrays(members[:1], ("log_arithmetic_variance",), preserve_outer=preserve_outer)
