"""Native PIT CRPS regressions against analytic and split-quadrature references."""

import math

import numpy as np
import pytest

from rmf._pit_crps import PITCRPSNumericalError
from rmf.calibration import CalibratedMixture
from rmf.forecast_distribution import PITPool


_KNOTS = [0., .5, 1.]
_MAP = [0., .2, 1.]


def _mixture(weights, loc, scale, knots=_KNOTS, mapped=_MAP, **kwargs):
    return CalibratedMixture([weights], [loc], [scale], knots, [mapped], **kwargs)


@pytest.mark.parametrize(
    "mass, distance, remote_scale, reference",
    [
        (1e-12, .4, 1e-4, 3.178251690683553e-5),
        (2e-4, 1e3, 1e-4, 1.342106405060616e-4),
        (1e-10, 0., 1e12, 3.178569516288023e-5),
    ],
)
def test_mapped_crps_resolves_narrow_components_and_keeps_positive_mass(mass, distance, remote_scale, reference):
    # Independent QUADPACK split at the PIT knot, outcome and Gaussian scales.
    # The moderate mass case's wide plateau contributes about 1e-4 on its own.
    mixture = _mixture([1. - mass, mass], [0., distance], [1e-4, remote_scale])
    pool = PITPool([mixture])
    y = [0.]
    assert mixture.crps(y)[0] == pytest.approx(reference, abs=1e-10, rel=0.)
    assert pool.crps(y)[0] == mixture.crps(y)[0]
    assert pool.metrics(y)["crps"][0] == pool.crps(y)[0]
    if distance:
        assert pool.prob_above([distance * .5])[0] == pytest.approx(1.6 * mass, rel=1e-12, abs=0.)


def test_normalized_score_does_not_lose_the_amplified_subnormal_tail():
    mass, wide = math.ldexp(1., -1074), math.ldexp(1., 220)
    law = _mixture([1., mass], [0., -32. * wide], [1., wide],
                   [0., math.ldexp(1., -960), .5, 1.], [0., .25, .5, 1.])
    # In x < -64, its rare tilted component contributes
    # 2^-12 integral_{-inf}^32 Phi(z)^2 dz = 2^-12(32 - 1/sqrt(pi)).
    # [−64, 0] was integrated by split QUADPACK; [0, inf) is analytic.
    core = 2.402105603285393 + 1. / math.sqrt(2. * math.pi) - .5 / math.sqrt(math.pi)
    reference = core + math.ldexp(32. - 1. / math.sqrt(math.pi), -12)
    assert PITPool([law]).crps([0.])[0] == pytest.approx(reference, abs=1e-8, rel=0.)


def test_upper_tail_near_one_knot_resolves_a_large_gap():
    mass, wide = math.ldexp(1., -1074), math.ldexp(1., 220)
    law = _mixture([1., mass], [0., 32. * wide], [1., wide],
                   [0., .5, np.nextafter(1., 0.), 1.], [0., .5, .75, 1.])
    # Split-quadrature score of the dominant component; the upper-tail
    # contribution of the subnormal weight is below 1e-100 in this geometry.
    assert PITPool([law]).crps([0.])[0] == pytest.approx(.7626172166063098, abs=1e-8, rel=0.)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_long_interior_plateau_checks_float64_sensitivity(sign):
    mass, distance = math.ldexp(1., -56), math.ldexp(1., 20)
    knots = np.array([0., .25 - math.ldexp(1., -22), .25 + math.ldexp(1., -22), 1.])
    mapped = np.array([0., .125, .625, 1.])
    if sign < 0.:
        knots, mapped = 1. - knots[::-1], 1. - mapped[::-1]
    law = _mixture([.75, .25, mass], [0., -sign * distance, -sign * distance], [1., 1., 1.], knots, mapped)
    # Rounding the base CDF on this plateau changes the exact integral by ~8.6e-6.
    with pytest.raises(PITCRPSNumericalError, match="plateau sensitivity"):
        PITPool([law]).crps([0.])


def test_long_inter_component_gap_can_be_scored_with_a_well_conditioned_map():
    mass, distance = math.ldexp(1., -56), math.ldexp(1., 20)
    law = _mixture([.75, .25, mass], [0., -distance, -distance], [1., 1., 1.])
    assert law.crps([0.])[0] == pytest.approx(10485.975063702004, abs=1e-8, rel=0.)


@pytest.mark.parametrize("major, subnormals", [(2., 1), (7., 3), (np.finfo(np.float64).max, 1)])
def test_score_refuses_positive_weights_unrepresentable_after_normalization(major, subnormals):
    tiny = math.ldexp(1., -1074)
    mix = _mixture([major, subnormals * tiny], [0., 0.], [1., 1.])
    with pytest.raises(PITCRPSNumericalError, match="positive component"):
        mix.crps([0.])
    one = _mixture([1.], [0.], [1.])
    # Pool construction rejects an unrepresentable positive mass before CRPS.
    with pytest.raises(ValueError, match="positive after normalization"):
        PITPool([one, one], [2., tiny]).crps([0.])


def test_mapped_crps_row_order_and_moment_settings_are_independent():
    y = np.array([-.2, 0., .125, 2.], dtype=np.float32)
    weights = [[1.]] * len(y)
    loc, scale = [[0.]] * len(y), [[.125]] * len(y)
    maps = [_MAP, _KNOTS, _MAP, [0., .8, 1.]]
    mixture = CalibratedMixture(weights, loc, scale, _KNOTS, maps)
    pool = PITPool([mixture])
    order = [3, 1, 0, 2]
    scores = pool.crps(y)
    np.testing.assert_array_equal(pool.take(order).crps(y[order]), scores[order])
    row_by_row = [pool.take([i]).crps(y[[i]])[0] for i in range(len(y))]
    np.testing.assert_array_equal(row_by_row, scores)
    joint_crps, joint_mean = mixture.crps_and_mean(y)
    np.testing.assert_array_equal(joint_crps, mixture.crps(y))
    np.testing.assert_array_equal(joint_mean, mixture.mean())

    configured = _mixture([1.], [0.], [.125], n_grid=16, n_sigmas=2., chunk_cells=8192)
    configured_pool = PITPool([configured])
    wire = configured_pool.as_dict()
    decoded = PITPool.from_dict(wire)
    assert decoded.as_dict() == wire
    np.testing.assert_array_equal(decoded.crps(y[:1]), scores[:1])
    np.testing.assert_array_equal(decoded.metrics(y[:1])["mean"], configured.mean())
    np.testing.assert_array_equal(configured.mean(), mixture.mean()[:1])


@pytest.mark.parametrize("identity_offset", [0., 5e-13])
def test_pool_mixed_pit_activity_is_independent_of_batch_and_cell_partition(identity_offset):
    from rmf._pit_crps import mapped_crps

    knots = np.linspace(0., 1., 41)
    bend = knots * (1. - knots)
    first = CalibratedMixture(
        [[1.], [1.]], [[-.35], [-.13]], [[.7], [.95]], knots,
        np.array([knots + identity_offset * bend, knots - .35 * bend]), chunk_cells=16_384,
    )
    second = CalibratedMixture(
        [[1.], [1.]], [[.2], [.28]], [[1.2], [.85]], knots,
        np.tile(knots + .25 * bend, (2, 1)), chunk_cells=16_384,
    )
    pool = PITPool([first, second], [.625, .375])
    y = np.array([.17, -.26])
    assert first.active_recal.tolist() == [False, True]
    scores = pool.crps(y)
    diagnostics = mapped_crps(pool.members, pool.weights, y)
    cases = [([0], 16_384), ([1], 16_384), ([1, 0], 16_384), ([0, 1], 8192)]
    for rows, cells in cases:
        subset = pool.take(rows)
        assert subset.weights == pool.weights
        for member in subset.members:
            member.chunk_cells = cells
        np.testing.assert_array_equal(subset.crps(y[rows]), scores[rows])
        for actual, expected in zip(mapped_crps(subset.members, subset.weights, y[rows]), diagnostics, strict=True):
            np.testing.assert_array_equal(actual, expected[rows])


def test_inactive_pit_rows_are_not_subject_to_active_map_geometry_checks():
    knots = np.array([0., .25, .5, .5 + 1e-14, .75, 1.])
    first_map = knots.copy()
    first_map[2] += 5e-13
    mapped = knots + .25 * knots * (1. - knots)
    first = CalibratedMixture([[1.], [1.]], [[0.], [0.]], [[1.], [1.]], knots, [first_map, mapped])
    second = CalibratedMixture([[1.], [1.]], [[0.], [0.]], [[1.], [1.]], knots, [mapped, mapped])
    y = np.array([.17, -.26])
    pool = PITPool([first, second])
    assert first.active_recal.tolist() == [False, True]
    assert first_map[2] > first_map[3]
    np.testing.assert_array_equal(pool.crps(y)[:1], pool.take([0]).crps(y[:1]))

    first_map[2] = knots[2] + 2e-12
    invalid = CalibratedMixture([[1.], [1.]], [[0.], [0.]], [[1.], [1.]], knots, [first_map, mapped])
    pool = PITPool([invalid, second])
    assert invalid.active_recal.tolist() == [True, True]
    for rows in ([0], [0, 1]):
        with pytest.raises(PITCRPSNumericalError, match="PIT knot geometry"):
            pool.take(rows).crps(y[rows])


def test_mapped_crps_cell_budget_counts_component_anchors():
    n = 100
    limited = _mixture([1. / n] * n, [0.] * n, [1.] * n, chunk_cells=500)
    with pytest.raises(PITCRPSNumericalError, match="integration cell budget"):
        limited.crps([0.])


@pytest.mark.parametrize("mapped", [[0., 0., 1.], [0., 1., 1.]])
def test_transient_flat_pit_map_has_a_crps_but_cannot_be_issued_on_wire(mapped):
    law = _mixture([1.], [0.], [1.], mapped=mapped)
    pool = PITPool([law])
    # The two maps truncate opposite halves of a standard Gaussian.
    reference = 4. * (1. / math.sqrt(2. * math.pi) - .5 / math.sqrt(math.pi))
    assert pool.crps([0.])[0] == pytest.approx(reference, abs=1e-8, rel=0.)
    with pytest.raises(ValueError, match="PIT knots must increase strictly"):
        PITPool.from_dict(pool.as_dict())


def test_width_enclosure_rounds_outward_with_subnormal_width_and_near_unit_masses():
    from fractions import Fraction

    from rmf._pit_crps import _width_enclosure

    starts = np.array([0., -.25])
    ends = np.array([math.ulp(0.), -.125])
    masses = (.5, math.nextafter(.5, 1.))
    midpoint, radius = _width_enclosure(starts, ends, masses)
    mass = sum(Fraction(m) for m in masses)
    for a, b, j, e in zip(starts, ends, midpoint, radius, strict=True):
        upper = (Fraction(float(b)) - Fraction(float(a))) * mass ** 2
        j, e = Fraction(float(j)), Fraction(float(e))
        assert j - e <= 0
        assert upper <= j + e



def test_padded_and_reordered_positive_components_have_identical_crps():
    base = _mixture([.625, .375], [-.125, .25], [.0625, .125])
    padded = _mixture([0., .375, 0., .625, 0.],
                      [1e100, .25, -1e100, -.125, 0.],
                      [1e120, .125, 1e-120, .0625, 1e100])
    for y in ([-.125], [0.], [.25]):
        np.testing.assert_array_equal(base.crps(y), padded.crps(y))
        np.testing.assert_array_equal(PITPool([base]).crps(y), PITPool([padded]).crps(y))



def test_checked_smooth_mask_handles_overlap_incomplete_rows_and_clipped_brackets():
    from rmf._pit_crps import _checked_smooth_panels

    row = np.repeat(np.arange(3), 5)
    start = np.tile(np.arange(5, dtype=np.float64), 3)
    end = start + 1.
    first = np.array([[[1., 3.]], [[1., 3.]], [[-1., 3.]]])
    second = np.array([[[2., 4.]], [[np.nan, np.nan]], [[2., 4.]]])
    actual = _checked_smooth_panels(row, start, end, np.zeros(3), np.full(3, 5.),
                                   [first, second], np.array([True, False, True]))
    expected = np.array([True, False, False, False, True] + [False] * 10)
    np.testing.assert_array_equal(actual, expected)


def test_unresolved_seed_for_one_knot_disables_smooth_shortcuts_for_its_row(monkeypatch):
    from rmf import _pit_crps as core

    knots = np.linspace(0., 1., 41)
    mapped = knots + .04 * knots * (1. - knots)
    law = CalibratedMixture([[1.], [1.]], [[0.], [0.]], [[1.], [1.]], knots,
                            np.tile(mapped, (2, 1)))
    solve = core._seed_member
    evaluate = core._evaluate_smooth
    fast_rows = []

    def missing(member, selected, levels):
        brackets = solve(member, selected, levels)
        brackets[selected == 0, 0] = np.nan
        return brackets

    def record(members, row, start, end, truth, cells):
        fast_rows.extend(row)
        return evaluate(members, row, start, end, truth, cells)

    monkeypatch.setattr(core, "_seed_member", missing)
    monkeypatch.setattr(core, "_evaluate_smooth", record)
    assert np.isfinite(law.crps([0., 0.])).all()
    assert set(fast_rows) == {1}


def test_revised_rule_uses_width_smooth_and_full_paths_with_frozen_budget(monkeypatch):
    from rmf import _pit_crps as core

    law = _mixture([1.], [0.], [1.])
    scaled, _, _, truth, _ = core._prepare((law,), (1.,), np.array([0.]))
    row = np.zeros(4, dtype=np.intp)
    start = np.array([-10., -1., 0., -1e-9])
    end = np.array([-5., -.99, 1e-20, 1e-9])
    tol = np.array([1e-8])
    calls = {}

    def full(members, rr, aa, bb, yy, cells):
        calls["full"] = aa
        return np.ones(len(rr)), np.zeros(len(rr)), np.zeros(len(rr)), np.zeros(len(rr), dtype=bool)

    def fast(members, rr, aa, bb, yy, cells):
        calls["smooth"] = aa
        return np.full(len(rr), .25)

    monkeypatch.setattr(core, "_evaluate_blocked", full)
    monkeypatch.setattr(core, "_evaluate_smooth", fast)
    value, error, guard, _ = core._evaluate_revised(scaled, row, start, end, truth, 1000, tol, np.ones(4, dtype=bool))
    np.testing.assert_array_equal(calls["full"], start[[0, 3]])
    np.testing.assert_array_equal(calls["smooth"], start[[1]])
    assert value[1] == .25 and 0. < error[1] + guard[1] < tol[0] / (4 * len(row))
    assert 0. < value[2] <= 1e-20 and 0. < error[2] <= tol[0] / 16.
