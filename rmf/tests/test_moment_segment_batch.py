"""Batching PIT mass checks preserves the scalar reduction and refusal policy."""
import math

import numpy as np
import pytest
from scipy.special import logsumexp

from rmf import _mapped_moments as M
from rmf._quantile_batch import Member


@pytest.mark.parametrize("width", [1, 2, 4, 8, 17, 64])
def test_component_axis_preserves_scalar_mass_bits(width):
    rng = np.random.default_rng(47)
    terms = rng.uniform(-740, 700, (83, width))
    terms[0] = 0.
    terms[1] = -np.inf
    scalar = np.array([logsumexp(row.tolist()) for row in terms])
    batched = logsumexp(terms.tolist(), axis=1)
    assert scalar.tobytes() == batched.tobytes()


def _scalar_check(terms, expected):
    for values, target in zip(terms, expected, strict=True):
        if abs(float(logsumexp(values)) - target) > M.MASS_TOL:
            raise M.UnresolvedMoment("PIT_SEGMENT_MASS_MISMATCH")


@pytest.mark.parametrize("seed", [11, 23, 47])
@pytest.mark.parametrize("preserve_outer", [False, True])
def test_complete_moments_match_scalar_mass_checks(monkeypatch, seed, preserve_outer):
    rng = np.random.default_rng(seed)
    u = np.linspace(0, 1, 11)
    members = tuple(Member(rng.dirichlet(np.ones(4), 5), rng.normal(.02, .015, (5, 4)),
                           rng.uniform(.01, .03, (5, 4)), u, np.broadcast_to(u ** power, (5, 11)))
                    for power in [.9, 1.1, 1.2])
    fields = ("log_mean", "log_log_variance", "arithmetic_mean", "log_arithmetic_variance")
    batched = M.moment_arrays(members, fields, preserve_outer=preserve_outer)
    monkeypatch.setattr(M, "_check_segment_masses", _scalar_check)
    scalar = M.moment_arrays(members, fields, preserve_outer=preserve_outer)
    assert all(a.tobytes() == b.tobytes() for a, b in zip(batched, scalar, strict=True))


def test_mass_gate_is_not_relaxed():
    M._check_segment_masses([], [])
    M._check_segment_masses([[0.], [-100.]], [0., -100. + M.MASS_TOL / 2])
    with pytest.raises(M.UnresolvedMoment, match="PIT_SEGMENT_MASS_MISMATCH"):
        M._check_segment_masses([[0.], [-100.]], [0., -100. + 2 * M.MASS_TOL])


def test_earlier_mass_failure_keeps_priority_over_later_interval_collapse(monkeypatch):
    member = Member(np.ones((1, 1)), np.zeros((1, 1)), np.ones((1, 1)),
                    np.array([0., .5, 1.]), np.array([[0., .5, 1.]]))
    # Force a mapped two-interval row, then a bad first mass and a collapsed second interval.
    monkeypatch.setattr(M, "_mapped", lambda *args: True)
    values = iter([-1., -math.inf])
    monkeypatch.setattr(M, "_log_p", lambda *args: next(values))
    with pytest.raises(M.UnresolvedMoment, match="PIT_SEGMENT_MASS_MISMATCH"):
        M._component_pieces(member, 0, 0., 0., M._Counters(),
                            (np.array([0.]), np.array([0.]), np.array([0.])))
