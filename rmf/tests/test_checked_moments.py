"""Independent regressions of the native PIT summaries and their wire adapter."""

from fractions import Fraction
import math
from statistics import NormalDist

import numpy as np
import pytest

from rmf import api, dist
from rmf._mapped_moments import UnresolvedMoment, _Mean, _raw_pool_field, moments_rows
from rmf.calibration import CalibratedMixture, IDENTITY_TOL
from rmf.forecast_distribution import PITPool


def _normal(mu, scale, middle=None):
    return CalibratedMixture([[1.]], [[mu]], [[scale]], None if middle is None else [0., .5, 1.],
                             None if middle is None else [[0., middle, 1.]])


def test_plain_variance_when_legacy_intermediates_are_zero_and_infinity():
    np.testing.assert_allclose(dist.gmm_arith_var_np([0.], [-1000.], [30.]), math.exp(-200.), rtol=2e-12, atol=0.)
    assert _normal(-1000., 30.).arithmetic_moments()[1][0] == pytest.approx(math.exp(-200.), rel=2e-12, abs=0.)
    with pytest.raises(UnresolvedMoment, match="ARITHMETIC_MEAN_NOT_REPRESENTED"):
        _normal(0., 1e-170).arith_mean()
    assert _normal(-.5, 1.).arith_mean()[0] == 0.


def test_ordinary_plain_variance_retains_original_float_operations():
    w = np.array([[.2, .8], [.7, .3]])
    mu = np.array([[-.01, .02], [.06, .05]])
    scale = np.array([[.03, .02], [.02, .1]])
    lw = dist._np_log_weights(w)
    normalized = dist._np_log_softmax(lw)
    x1 = dist._sp.logsumexp(normalized + mu + .5 * scale ** 2, axis=-1)
    x2 = dist._sp.logsumexp(normalized + 2 * mu + 2 * scale ** 2, axis=-1)
    old = np.exp(2. * x1) * np.expm1(x2 - 2. * x1)
    np.testing.assert_array_equal(dist.gmm_arith_var_np(lw, mu, scale), old)


def test_raw_pool_keeps_hidden_local_between_variance_and_inert_wire_drift():
    scale = 1e-20
    left, right = _normal(1., scale, .25), _normal(1., scale, .75)
    within = scale * scale * (1 - 1 / (2 * math.pi))
    for pool, expected in ((PITPool([left, left]), within), (PITPool([left, right]), scale * scale)):
        mean, variance = pool._moment_dispatch(False)
        assert mean[0] == 1.
        assert variance[0] == pytest.approx(expected, rel=5e-8, abs=0.)
        arith_mean, arith_variance = pool.arithmetic_moments()
        assert arith_mean[0] == pytest.approx(math.expm1(1.), rel=5e-15, abs=0.)
        assert arith_variance[0] == pytest.approx(math.exp(2.) * expected, rel=5e-8, abs=0.)

    doc = PITPool([left, left]).as_dict()
    for m, weight in zip(doc["members"], [1., 2.**-54], strict=True):
        m["weight"] = weight
    pool = PITPool.from_dict(doc)
    assert pool.as_dict() == doc
    assert pool.take([0]).as_dict() == doc
    assert pool._moment_dispatch(False)[1][0] == pytest.approx(within, rel=5e-8, abs=0.)


@pytest.mark.parametrize("drift", [-2.**-51, 2.**-51])
def test_visible_raw_wire_drift_preserves_rounded_center(drift):
    wire = PITPool([_normal(1., 1e-20, .25)]).as_dict()
    wire["members"][0]["weight"] += drift
    pool = PITPool.from_dict(wire)
    assert pool.as_dict() == wire
    mean, var = pool._moment_dispatch(False)
    assert mean[0] == 1. + drift
    within = 1e-40 * (1 - 1 / (2 * math.pi))
    local = 1e-20 / math.sqrt(2 * math.pi)
    expected = (1. + drift) * (within + (drift * (1. + local)) ** 2)
    assert var[0] == pytest.approx(expected, rel=5e-8, abs=0.)


@pytest.mark.parametrize("local", [(1e-22, 0.), (.4 * math.ulp(1.), .125 * math.ulp(.5))])
def test_pool_mean_residue_excludes_the_offset_already_rounded_into_value(local):
    measured = [_Mean.from_value(x, y) for x, y in zip((1., -.5), local, strict=True)]
    mean, _ = _raw_pool_field([{"mean": m, "var": None} for m in measured], [.5, .5], "mean", "var")
    expected = sum((Fraction(m.value) + Fraction(m.residue)) / 2 for m in measured)
    assert Fraction(mean.value) + Fraction(mean.residue) == expected


def test_serving_std_survives_unrepresentable_requested_variance():
    scale = math.sqrt(500.)
    mix = _normal(0., scale, .25)
    pool = PITPool([mix])
    with pytest.raises(UnresolvedMoment, match="ARITHMETIC_VARIANCE_NOT_REPRESENTED"):
        pool.arithmetic_moments()
    result = api._pit_pool_numbers(pool, [api.Query(0, 1)])[0]
    assert result["return_std_bps"] == pytest.approx(math.sqrt(1.5) * math.exp(scale ** 2) * 1e4, rel=2e-12, abs=0.)
    plain = api._numbers(np.array([0.]), np.array([0.]), np.array([scale]), api.Query(0, 1))
    assert plain["return_std_bps"] == pytest.approx(math.exp(scale ** 2) * 1e4, rel=2e-12, abs=0.)


def test_identity_threshold_and_legacy_integration_fields():
    u = 2.**-50
    boundary = u + IDENTITY_TOL
    g = np.array([np.nextafter(boundary, 0.), boundary, np.nextafter(boundary, 1.)])
    assert (g - u < IDENTITY_TOL).tolist() == [True, False, False]
    assert g[1] - u == IDENTITY_TOL
    mix = CalibratedMixture([[1.]]*3, [[0.]]*3, [[1.]]*3, [0., u, 1.],
                             np.column_stack((np.zeros(3), g, np.ones(3))), n_grid=45, n_sigmas=4.7)
    assert mix.active_recal.tolist() == [False, False, True]
    means = mix.mean()
    np.testing.assert_array_equal(means[:2], [0., 0.])
    assert means[2] < 0.
    doc = PITPool([mix.take([2])]).as_dict()
    assert doc["members"][0]["integration_points"] == 45
    assert doc["members"][0]["integration_sigmas"] == 4.7
    assert PITPool.from_dict(doc).as_dict() == doc


def test_requested_field_failures_are_chunked_and_use_original_row_index():
    n, last = 131, 130
    g = np.tile([0., .25, 1.], (n, 1))
    g[1] = [0., .5, 1.]
    means = np.zeros((n, 1))
    means[last, 0] = 1000.
    mix = CalibratedMixture(np.ones_like(means), means, np.ones_like(means), [0., .5, 1.], g)
    assert len(mix.mean()) == n
    with pytest.raises(UnresolvedMoment) as err:
        mix.arith_mean()
    assert err.value.reason == "ARITHMETIC_MEAN_NOT_REPRESENTED"
    assert err.value.row == last
    with pytest.raises(UnresolvedMoment) as err:
        PITPool([mix]).arithmetic_moments()
    assert err.value.row == last
    empty = mix.take([])
    assert empty.mean().shape == (0,)
    assert empty.arith_mean().shape == (0,)
    assert all(x.shape == (0,) for x in PITPool([empty]).arithmetic_moments())


@pytest.mark.parametrize("mapped", [False, True])
def test_harmless_raw_weight_rounding_does_not_hide_unrepresentable_mean(mapped):
    base = (CalibratedMixture([[1.]], [[0.]], [[1.]], [0., .25, .5, .75, 1.], [[0., .125, .5, .875, 1.]])
            if mapped else _normal(0., 1.))
    tiny = math.ulp(0.)
    positive = _normal(.25, 1.)
    pool = PITPool([base, _normal(1e-100, 1.)], [1., 1e-250])
    with pytest.raises(UnresolvedMoment, match="LOG_MEAN_NOT_REPRESENTED") as err:
        pool._moment_dispatch(False)
    assert err.value.row == 0
    assert pool._checked_moments(("log_variance",))[0][0] > 0.
    combined = PITPool([base, positive, positive, positive], [1., tiny, tiny, tiny])
    assert combined._moment_dispatch(False)[0][0] == tiny
    canceled = PITPool([base, positive, _normal(-.25, 1.)], [1., tiny, tiny])
    assert canceled._moment_dispatch(False)[0][0] == 0.


def test_plain_pool_reports_arithmetic_mean_underflow_for_the_requested_field():
    tiny = math.ulp(0.)
    pool = PITPool([_normal(-.5, 1.), _normal(math.log1p(.25) - .5, 1.)], [1., tiny])
    with pytest.raises(UnresolvedMoment, match="ARITHMETIC_MEAN_NOT_REPRESENTED"):
        pool.arithmetic_moments()
    assert pool._checked_moments(("arithmetic_variance",))[0][0] > 0.


def _reflection_fixture(origin, height=.125):
    return CalibratedMixture([[1.]], [[origin]], [[.25]], [0., .25, .5, .75, 1.],
                             [[0., height, .5, .875, 1.]])


@pytest.mark.parametrize("origin", [0., 1., -1., 2.**-100, -2.**-100])
def test_symmetric_pit_translation_preserves_exact_mean_and_log_variance(origin):
    mix = _reflection_fixture(origin)
    normal = NormalDist()
    q = normal.inv_cdf(.75)
    expected_var = .25**2 * (1 - 2 * q * normal.pdf(q))
    member = mix._moment_member()
    for preserve_outer in (False, True):
        variance = moments_rows((member, member), [.25, .75], fields={"log_variance"},
                                preserve_outer=preserve_outer)[0].log_variance
        assert variance == pytest.approx(expected_var, rel=2e-12, abs=0.)
        result = moments_rows((member, member), [.25, .75], fields={"log_mean", "log_variance"},
                              preserve_outer=preserve_outer)[0]
        assert result.log_mean == origin
        assert result.log_variance == pytest.approx(expected_var, rel=2e-12, abs=0.)

    mean_only = mix.mean()[0]
    if abs(origin) < 1.:
        assert mean_only == origin
    else:
        # Mean-only near unit location does not need the exact reflection rescue.
        assert mean_only == pytest.approx(origin, rel=2e-12, abs=0.)
    for mean, variance in (mix.log_moments(), PITPool([mix, mix], [.25, .75])._moment_dispatch(False)):
        assert mean[0] == origin
        assert variance[0] == pytest.approx(expected_var, rel=2e-12, abs=0.)


def test_translated_origin_does_not_snap_noncomplementary_map():
    origin, delta = 1., 2.**-30
    mix = _reflection_fixture(origin, .125 + delta)
    normal = NormalDist()
    q = normal.inv_cdf(.75)
    expected_shift = .25 * 4 * delta * (normal.pdf(0.) - 2 * normal.pdf(q))
    assert expected_shift < 0.
    mean = mix.mean()[0]
    assert mean != origin
    assert mean == pytest.approx(origin + expected_shift, rel=0., abs=32 * math.ulp(origin))
    try:
        log_mean, log_variance = mix.log_moments()
    except UnresolvedMoment as exc:
        assert exc.reason == "UNRESOLVED_LOG_MEAN_CANCELLATION"
    else:
        assert log_mean[0] == mean
        assert log_variance[0] > 0.


def test_reflection_certificate_uses_exact_weights_scales_and_locations():
    from rmf._mapped_moments import _exact_reflection

    z, uh = [0., .25, .5, .75, 1.], [[0., .125, .5, .875, 1.]]

    def member(weights, locations, scales):
        return CalibratedMixture([weights], [locations], [scales], z, uh)._moment_member()

    assert _exact_reflection((member([.5, .5], [.75, 1.25], [.25, .25]),), 0, (1.,), 1.)
    assert not _exact_reflection((member([.25, .75], [.75, 1.25], [.25, .25]),), 0, (1.,), 1.)
    assert not _exact_reflection((member([.5, .5], [.75, 1.25], [.25, .5]),), 0, (1.,), 1.)
    assert not _exact_reflection((_reflection_fixture(1., .125 + 2.**-30)._moment_member(),), 0, (1.,), 1.)

    origin = 2.**-100
    assert -1. - origin == -1. and 1. - origin == 1.
    assert not _exact_reflection((member([.5, .5], [-1., 1.], [.25, .25]),), 0, (1.,), origin)


def test_translated_reflection_certificate_is_lazy(monkeypatch):
    from rmf import _mapped_moments

    exact = _mapped_moments._exact_reflection
    attempted = []

    def tracked(members, row, pool_weights, origin=0.):
        if origin:
            attempted.append(origin)
        return exact(members, row, pool_weights, origin)

    monkeypatch.setattr(_mapped_moments, "_exact_reflection", tracked)
    mix = _reflection_fixture(1.)
    assert mix.mean()[0] == pytest.approx(1., rel=2e-12, abs=0.)
    assert attempted == []
    assert mix.log_moments()[0][0] == 1.
    assert attempted == [1.]


def _pool_input(means, weights):
    variances = [math.log(.0625)] * len(means)
    parts = [{"mean": m, "log_var": v} for m, v in zip(means, variances, strict=True)]
    coarse = 0.
    for w, m in zip(weights, means, strict=True):
        coarse += w * m.value
    rho = math.fsum(w * m.residue for w, m in zip(weights, means, strict=True))
    exact = sum(Fraction(w) * (Fraction(m.value) + Fraction(m.residue))
                for w, m in zip(weights, means, strict=True))
    centered = [math.fsum([m.value, -coarse, m.residue, -rho]) for m in means]
    terms = [math.log(w) + np.logaddexp(v, -math.inf if d == 0 else 2 * math.log(abs(d)))
             for w, v, d in zip(weights, variances, centered, strict=True)]
    return parts, coarse, rho, exact, float(dist._sp.logsumexp(terms))


@pytest.mark.parametrize("tail", [0., 2.**-200, -2.**-200, -2.**-100])
def test_checked_pool_mean_recovers_zero_nonzero_and_wrong_sign_cancellation(tail):
    weights = [.25] * 4
    means = [_Mean.from_value(x) for x in (1., 2.**-100, -1., tail)]
    parts, coarse, rho, exact, old_variance = _pool_input(means, weights)
    assert math.fsum([coarse, rho]) != float(exact)
    mean, log_variance = _raw_pool_field(parts, weights, "mean", "log_var")
    assert mean.value == float(exact)
    assert Fraction(mean.value) + Fraction(mean.residue) == exact
    assert mean.sign == (1 if exact > 0 else -1 if exact < 0 else 0)
    assert log_variance.hex() == old_variance.hex()


def test_checked_pool_mean_exact_rescue_uses_stored_weights_and_hidden_residue():
    weights = [.5, .5 + 2.**-51, 2.**-51]
    means = [_Mean.from_value(1., 2.**-101), _Mean.from_value(-1.), _Mean.from_value(2.5)]
    parts, _, _, exact, old_variance = _pool_input(means, weights)
    mass = sum(map(Fraction, weights))
    assert mass > 1 and float(exact / mass) != float(exact)
    mean, log_variance = _raw_pool_field(parts, weights, "mean", "log_var")
    assert mean.value == float(exact)
    assert Fraction(mean.value) + Fraction(mean.residue) == exact
    assert log_variance.hex() == old_variance.hex()


def test_checked_pool_mean_fast_projection_preserves_old_bytes(monkeypatch):
    from rmf import _mapped_moments

    def unexpected_exact(*args):
        raise AssertionError("ordinary and source-zero means must keep the inexpensive projection")

    monkeypatch.setattr(_mapped_moments, "_exact_stored_pool_mean", unexpected_exact)
    weights = [1., 2.**-54]
    for means in ([_Mean.from_value(.8, 2.**-100), _Mean.from_value(-.1)],
                  [_Mean.from_value(0.), _Mean.from_value(0.)]):
        parts, coarse, rho, _, old_variance = _pool_input(means, weights)
        old_mean = math.fsum([coarse, rho])
        old_residue = math.fsum([coarse, rho, -old_mean])
        mean, log_variance = _raw_pool_field(parts, weights, "mean", "log_var")
        assert (mean.value.hex(), mean.residue.hex()) == (old_mean.hex(), old_residue.hex())
        assert log_variance.hex() == old_variance.hex()


@pytest.mark.parametrize("exponent", [-700, 0, 700])
def test_stored_pool_rounding_bound_is_scale_safe(exponent):
    from rmf._mapped_moments import _stored_pool_mean_is_safe

    weights = [.5, .5]
    for gap, should_certify in ((2.**-18, True), (2.**-23, False)):
        means = [_Mean.from_value(math.ldexp(x, exponent)) for x in (1., -1. + gap)]
        _, value, _, exact, _ = _pool_input(means, weights)
        products = [w * m.value for w, m in zip(weights, means, strict=True)]
        k = len(means) + 12
        ku = Fraction(k, 2**53)
        bound = (ku / (1-ku)) * sum(Fraction(abs(p)) for p in products) + (4*len(means) + 16) * Fraction(math.ulp(0.))
        assert (bound <= Fraction(abs(value)) / 2**28) is should_certify
        assert _stored_pool_mean_is_safe(value, means, products, [0., 0.]) is should_certify
        if should_certify:
            assert abs(Fraction(value) - exact) <= abs(exact) / (2**28 - 1)


def test_checked_mixed_pool_projects_rescued_mean_without_recentered_variance():
    normal = [_normal(mu, .25) for mu in (1., 2.**-100, -1.)]
    pool = PITPool([*normal, _reflection_fixture(0.)])
    mean, variance = pool._moment_dispatch(False)
    assert mean[0] == 2.**-102
    assert pool._checked_moments(("log_mean",))[0][0] == mean[0]
    assert pool._checked_moments(("log_variance",))[0][0].hex() == variance[0].hex()


def test_checked_mixed_pool_exact_subnormal_mean_and_requested_underflow():
    tiny = math.ulp(0.)
    zero = _reflection_fixture(0.)
    normal = _normal(.25, .25)
    pool = PITPool([zero, normal, normal, normal], [1., tiny, tiny, tiny])
    assert pool._moment_dispatch(False)[0][0] == tiny
    underflow = PITPool([zero, normal], [1., tiny])
    with pytest.raises(UnresolvedMoment, match="LOG_MEAN_NOT_REPRESENTED") as exc:
        underflow._checked_moments(("log_mean",))
    assert exc.value.row == 0
    assert underflow._checked_moments(("log_variance",))[0][0] > 0.


def _plain_summary_before_repair(pool, arithmetic):
    pairs = tuple(m._plain_moments(arithmetic) for m in pool.members)
    return pool._moments(pairs), tuple(m for m, _ in pairs)


def _normal_for_stored_mean(value, arithmetic):
    if not arithmetic:
        return _normal(value, .25)
    if value == -1.:
        return _normal(-100., .25)
    if value == 0.:
        return _normal(-.5, 1.)
    scale = 2.**-50
    if abs(value) == math.ulp(0.):
        scale = 2.**-530
    elif abs(value) < 2.**-110:
        scale = 2.**-300
    return _normal(math.log1p(value) - .5 * scale**2, scale)


@pytest.mark.parametrize("tail", [0., 2.**-200, -2.**-200, -2.**-100])
def test_plain_log_pool_mean_repairs_cancellation_without_recenter(tail):
    values = (1., 2.**-100, -1., tail)
    pool = PITPool([_normal(x, .25) for x in values])
    (old_mean, old_variance), member = _plain_summary_before_repair(pool, False)
    assert tuple(v[0] for v in member) == values
    exact = float(sum(map(Fraction, values)) / 4)
    assert old_mean[0] == tail / 4 and old_mean[0] != exact
    mean, variance = pool._moment_dispatch(False)
    assert mean[0] == exact
    np.testing.assert_array_equal(variance.view(np.uint64), old_variance.view(np.uint64))


def test_plain_arithmetic_pool_mean_repairs_cancellation_without_recenter():
    values = (1., 2.**-100, -1., -2.**-200)
    pool = PITPool([_normal_for_stored_mean(x, True) for x in values])
    (old_mean, old_variance), member = _plain_summary_before_repair(pool, True)
    assert tuple(v[0] for v in member) == values
    assert old_mean[0] == -2.**-202
    mean, variance = pool.arithmetic_moments()
    assert mean[0] == 2.**-102
    np.testing.assert_array_equal(variance.view(np.uint64), old_variance.view(np.uint64))


def test_plain_pool_cancellation_keeps_wire_weight_mass():
    values = [1., -1., 2.5]
    weights = [.5, .5 + 2.**-51, 2.**-51]
    wire = PITPool([_normal(x, .25) for x in values]).as_dict()
    for m, w in zip(wire["members"], weights, strict=True):
        m["weight"] = w
    pool = PITPool.from_dict(wire)
    assert pool.as_dict() == wire and pool.weights == tuple(weights)
    exact = sum(Fraction(w) * Fraction(m) for w, m in zip(weights, values, strict=True))
    mass = sum(map(Fraction, weights))
    (_, old_var), _ = _plain_summary_before_repair(pool, False)
    assert mass > 1 and float(exact / mass) != float(exact)
    mean, variance = pool._moment_dispatch(False)
    assert mean[0] == float(exact)
    np.testing.assert_array_equal(variance.view(np.uint64), old_var.view(np.uint64))


def test_plain_pool_ordinary_projection_is_byte_equal():
    pool = PITPool([_normal(.008, .021), _normal(.017, .043)], [.25, .75])
    for arithmetic in (False, True):
        old, _ = _plain_summary_before_repair(pool, arithmetic)
        for before, after in zip(old, pool._moment_dispatch(arithmetic), strict=True):
            np.testing.assert_array_equal(before.view(np.uint64), after.view(np.uint64))


def test_plain_pool_recovers_signed_subnormal_mean_without_recenter():
    tiny = math.ulp(0.)
    pool = PITPool([_normal(x, .25) for x in (1., 12 * tiny, -1., -4 * tiny)])
    (old_mean, old_var), _ = _plain_summary_before_repair(pool, False)
    assert old_mean[0] == -tiny
    mean, variance = pool._moment_dispatch(False)
    assert mean[0] == 2 * tiny
    np.testing.assert_array_equal(variance.view(np.uint64), old_var.view(np.uint64))


def test_plain_pool_mean_screen_respects_precise_guard_beyond_mapped_member_cap(monkeypatch):
    from rmf import _mapped_moments

    n = 8193
    weights = [.5] + [2.**-14] * (n - 1)
    first = np.array([2., 2.])
    negligible = np.array([2.**-40, 0.])
    columns = [first, np.array([2.**-40, 2.**-100])] + [negligible] * (n - 3)
    columns.append(np.array([2.**-40, -16384.]))
    legacy = sum(w * m for w, m in zip(weights, columns, strict=True))
    assert legacy.tolist() == [1., 0.] and len(columns) == n
    assert not _mapped_moments._plain_pool_mean_screen(legacy, columns, weights).any()
    exact = _mapped_moments._exact_stored_pool_mean
    rescues = []

    def tracked(means, raw_weights):
        rescues.append(len(means))
        return exact(means, raw_weights)

    monkeypatch.setattr(_mapped_moments, "_exact_stored_pool_mean", tracked)
    _mapped_moments._repair_plain_pool_mean(legacy, columns, weights, np.arange(2), np.ones(2, dtype=bool), "log_mean")
    assert legacy.tolist() == [1., 2.**-114]
    assert rescues == [n]


@pytest.mark.parametrize("arithmetic", [False, True])
@pytest.mark.parametrize("sign", [-1., 1.])
def test_plain_pool_cancellation_underflow_reports_original_mixed_row(arithmetic, sign):
    from rmf._mapped_moments import PLAIN_MEAN_SCREEN_ROWS

    last = PLAIN_MEAN_SCREEN_ROWS + 2
    n = last + 1
    tiny = math.ulp(0.)
    targets = (1., 2.**-100, -1., -2.**-99, sign * tiny)
    weights = [.25, .25, .25, .125, .125]
    members = []
    for i, value in enumerate(targets):
        base = _normal_for_stored_mean(value, arithmetic)
        loc = np.full((n, 1), .01)
        scale = np.full((n, 1), .25)
        loc[last], scale[last] = base.loc[0], base.scale[0]
        u = np.array([0., .5, 1.])
        mapped = np.broadcast_to(u, (n, 3)).copy() if i == 0 else None
        if mapped is not None:
            mapped[1, 1] = .25
        members.append(CalibratedMixture(np.ones_like(loc), loc, scale, u if mapped is not None else None, mapped))
    pool = PITPool(members, weights)
    # The last row was erroneously nonzero in the old reduction, so the old zero/subnormal check did not catch it.
    (old, _), stored = _plain_summary_before_repair(PITPool([m._plain([last]) for m in members], weights), arithmetic)
    assert tuple(v[0] for v in stored) == targets
    assert old[0] == -2.**-102
    field = "ARITHMETIC" if arithmetic else "LOG"
    with pytest.raises(UnresolvedMoment, match=f"{field}_MEAN_NOT_REPRESENTED") as exc:
        pool._moment_dispatch(arithmetic)
    assert exc.value.row == last
    variance_field = "arithmetic_variance" if arithmetic else "log_variance"
    assert pool._checked_moments((variance_field,), np.array([last]))[0][0] > 0.
