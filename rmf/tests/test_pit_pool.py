"""Exact serving of independently mapped seed CDFs and aligned resolution pools."""
from dataclasses import replace
import hashlib
import json
import sqlite3

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.special import ndtr

from rmf import api, dist
from rmf import bundle as B
from rmf.artifact import load_artifact, save_artifact, schema_key_of, v2_fields_of
from rmf.calibration import CalibratedMixture
from rmf.forecast import ForecastSchemaError
from rmf.forecast_distribution import PITPool, PIT_POOL_TYPE
from rmf.ledger import (CLASS_RETRO, LEDGER_SCHEMA, LEDGER_SCHEMA_V2, ForecastKeyConflict, IssueRejected, Ledger, _ddl)
from test_api_pool import ASOF, DAY, HALF, ISSUED, w  # noqa: F401


def test_serving_uncertainty_uses_calibrated_members_and_their_weights():
    from types import SimpleNamespace
    from rmf.forecast_extras import apply_serving
    sigma = .01
    left, right = [CalibratedMixture([[1]], [[0]], [[sigma]], [0, .5, 1], [[0, q, 1]])
                   for q in (.25, .75)]
    pool = PITPool([left, right], [1, 3])
    f = SimpleNamespace(pit_pool=pool, weights=None, asof=1, last_target_event_time=1)
    numbers = {"interval": {"lower_bps": -150, "upper_bps": 160}, "median_return_bps": 0.}
    p = SimpleNamespace(forecast=f, numbers=numbers)
    apply_serving([p], members=[[([1.], [0.], [sigma])] * 2])
    actual = numbers["serving"]["uncertainty"]
    mu = sigma / np.sqrt(2 * np.pi)
    assert actual["mean"] == pytest.approx(-.5 * mu)
    assert actual["aleatoric_var"] == pytest.approx(sigma**2 - mu**2)
    assert actual["epistemic_var"] == pytest.approx(.75 * mu**2)
    assert actual["total_var"] == pytest.approx(pool.log_moments()[1][0])
    # F1 - F2 = +/- Phi(-|x|/sigma). Integrate independently from the scoring code.
    distance = 2 * sigma * quad(lambda z: ndtr(-z)**2, 0., np.inf)[0]
    assert actual["crps_disagreement"] == pytest.approx(.25 * .75 * distance, abs=1e-12)


def test_calibrated_disagreement_resolves_narrow_central_component():
    from types import SimpleNamespace
    def forecast(q):
        m = CalibratedMixture([[1 - 1e-8, 1e-8]], [[0., 0.]], [[1e-4, 1.]],
                              [0., .5, 1.], [[0., q, 1.]])
        return SimpleNamespace(pit_pool=PITPool([m]))
    out = B._calibrated_disagreement([forecast(.25), forecast(.75)])
    def delta(x):
        return ((1 - 1e-8) * ndtr(-x / 1e-4) + 1e-8 * ndtr(-x)) ** 2
    expected = 2 * (quad(delta, 0., .001, epsabs=1e-15)[0] + quad(delta, .001, 12., epsabs=1e-18)[0])
    assert out["mean"] == pytest.approx(expected, rel=1e-7)


def test_online_quantiles_match_the_reported_tail_levels():
    from types import SimpleNamespace
    from rmf.forecast_extras import _law_quantiles, sqf_quantiles
    from scipy.special import ndtri
    levels = np.array([1e-10, .5, 1 - 1e-10])
    f = SimpleNamespace(weights=[1.], loc=[0.], scale=[1.], pit_pool=None)
    for pool in (None, PITPool([CalibratedMixture([[1.]], [[0.]], [[1.]])])):
        f.pit_pool = pool
        np.testing.assert_allclose(_law_quantiles(f, levels), ndtri(levels), atol=1e-9)
    sq = dict(tau=[.25, .75], log_return=[-.5, .5], xi_lower=0., xi_upper=0.)
    assert sqf_quantiles(sq, levels)[0] == pytest.approx(-.5 + .5 * np.log(levels[0] / .25))


def test_plain_uncertainty_and_risk_preserve_small_numbers_and_ignore_empty_components():
    from rmf.forecast_extras import enrich
    from rmf.uncertainty import decompose
    m = ([[1.]], [[.1]], [[1e-10]])
    assert decompose([m, m])["total_var"][0] == pytest.approx(1e-20, rel=1e-12, abs=0.)
    clean = enrich([1.], [-.09], [.01])
    assert clean == enrich([1., 0.], [-.09, 1000.], [.01, .01])
    assert clean["p_up_after_cost"] == pytest.approx(ndtr(-9.), rel=1e-10, abs=0.)


def test_touch_probability_and_integral_do_not_drop_a_component_or_a_tail():
    from rmf.tailrisk import expected_drawdown, gmm_touch_prob
    from scipy.special import erfcx
    w, scale = np.array([1.-1e-9, 1e-9]), np.array([1e-4, 1.])
    assert expected_drawdown(w, [0., 0.], scale) == pytest.approx(np.sqrt(2/np.pi) * (w @ scale), rel=1e-12)
    assert gmm_touch_prob([1.], [-40.], [1.], 40.) == pytest.approx(.5 + .5*erfcx(80 / np.sqrt(2.)))
    for drift in (-3., -1e-12, .25, 4.):
        ref = quad(lambda b: ndtr(-b-drift) + np.exp(-2*b*drift)*ndtr(drift-b), 0, 16)[0]
        assert expected_drawdown([1.], [drift], [1.]) == pytest.approx(ref, abs=1e-12)


def _wire_cdf(record, x):
    result = 0.0
    for m in record["members"]:
        u = float(np.dot(m["weights"], ndtr((x - np.asarray(m["loc"])) / m["scale"])))
        if "pit_u" in m:
            u = np.interp(u, m["pit_u"], m["pit_g"])
        result += m["weight"] * u
    return result




def test_pit_crps_keeps_the_cdf_grid_when_realized_return_is_far_outside():
    m = CalibratedMixture([[1]], [[0]], [[0.01]], [0, 0.5, 1], [[0, 0.25, 1]])
    pool = PITPool([m])
    grid = pool.as_dict()
    y = 100.0
    want = quad(lambda x: _wire_cdf(grid, x)**2, -0.2, 0.2, points=[0.0])[0] + (y - 0.2)
    assert pool.metrics([y])["crps"][0] == pytest.approx(want, abs=1e-7)


def test_identity_cell_has_exact_crps_next_to_mapped_cell():
    a = CalibratedMixture([[1], [1]], [[-0.01], [-0.02]], [[0.03], [0.04]],
                          [0, 0.5, 1], [[0, 0.5, 1], [0, 0.3, 1]])
    b = CalibratedMixture([[1], [1]], [[0.02], [0.01]], [[0.02], [0.03]])
    pool = PITPool([a, b], [0.25, 0.75])
    obs = np.array([0.005, -0.007])
    exact = CalibratedMixture([[0.25, 0.75]], [[-0.01, 0.02]], [[0.03, 0.02]])
    assert pool.crps(obs)[0] == exact.crps(obs[:1])[0]
    assert pool.metrics(obs)["crps"][1] == pool.take([1]).crps(obs[1:])[0]


def test_mapped_upper_tail_keeps_probability_below_cdf_precision():
    mixture = CalibratedMixture([[1], [1]], [[0], [0]], [[1], [1]], [0, 0.5, 1],
                                [[0, 0.25, 1], [0, 0.5, 1]])
    pool = PITPool([mixture])
    threshold = np.array([12.0, 12.0])
    assert (pool.cdf(threshold) == 1.0).all()
    expected = ndtr(-threshold) * np.array([1.5, 1.0])
    np.testing.assert_allclose(pool.prob_above(threshold), expected, atol=0.0, rtol=1e-13)
    grid = np.array([[-1.0, 12.0], [-1.0, 12.0]])
    expected_grid = np.array([[1.0 - 0.5 * ndtr(-1.0), expected[0]], [ndtr(1.0), expected[1]]])
    np.testing.assert_allclose(pool.prob_above(grid), expected_grid, atol=0.0, rtol=1e-13)


@pytest.mark.parametrize(("key", "bad"), [
    ("integration_points", 15), ("integration_points", 16.0), ("integration_points", True),
    ("integration_sigmas", 0.0), ("integration_sigmas", "2.0"), ("integration_sigmas", True),
    ("integration_sigmas", float("nan")), ("integration_sigmas", float("inf")),
])
def test_pit_wire_rejects_invalid_integration_settings(key, bad):
    mix = CalibratedMixture([[1]], [[0]], [[1]], [0, 0.5, 1], [[0, 0.25, 1]])
    wire = PITPool([mix]).as_dict()
    wire["members"][0][key] = bad
    with pytest.raises(ValueError, match=key):
        PITPool.from_dict(wire)


def test_pit_wire_checks_override_work_budget_before_creating_mixture():
    mix = CalibratedMixture([[0.5, 0.5]], [[-0.1, 0.1]], [[0.2, 0.2]], [0, 0.5, 1], [[0, 0.25, 1]])
    wire = PITPool([mix]).as_dict()
    # A legacy payload uses the fixed defaults regardless of the explicit-overrides budget.
    assert PITPool.from_dict(wire, max_integration_cells=1).as_dict() == wire
    wire["members"][0]["integration_points"] = 10**100
    with pytest.raises(ValueError, match="exceeds max_integration_cells"):
        PITPool.from_dict(wire)
    wire["members"][0]["integration_points"] = 16
    with pytest.raises(ValueError, match="exceeds max_integration_cells"):
        PITPool.from_dict(wire, max_integration_cells=31)
    with pytest.raises(ValueError, match="positive integer"):
        PITPool.from_dict(wire, max_integration_cells=True)
    assert PITPool.from_dict(wire, max_integration_cells=32).as_dict() == wire


def test_identity_member_needs_no_pit_integration_settings():
    mix = CalibratedMixture([[1]], [[0]], [[1]], [0, 0.5, 1], [[0, 0.5, 1]], n_grid=16, n_sigmas=2)
    wire = PITPool([mix]).as_dict()
    assert wire["members"][0] == {"weight": 1.0, "weights": [1.0], "loc": [0.0], "scale": [1.0]}
    assert PITPool.from_dict(wire).as_dict() == wire
    wire["members"][0]["integration_sigmas"] = 2.0
    with pytest.raises(ValueError, match="require map knots"):
        PITPool.from_dict(wire)


@pytest.mark.parametrize("total", [0.999999, 1.000001])
@pytest.mark.parametrize("mapped", [False, True])
def test_pit_wire_normalizes_small_outer_mass_drift(total, mapped):
    u, g = ([0., .5, 1.], [[0., .2, 1.]]) if mapped else (None, None)
    a = CalibratedMixture([[1.]], [[-.02]], [[.01]], u, g)
    b = CalibratedMixture([[1.]], [[.035]], [[.02]])
    canonical = PITPool([a, b], [.25, .75])
    wire = canonical.as_dict()
    for member in wire["members"]:
        member["weight"] *= total
    restored = PITPool.from_dict(wire)
    np.testing.assert_allclose(restored.weights, canonical.weights, atol=2e-16, rtol=0.)
    x = np.array([[-100., 0., 100.]])
    np.testing.assert_allclose(restored.cdf(x), canonical.cdf(x), atol=2e-15, rtol=0.)
    np.testing.assert_allclose(restored.prob_above(x), canonical.prob_above(x), atol=2e-15, rtol=0.)
    np.testing.assert_allclose(restored.cdf(x) + restored.prob_above(x), 1., atol=2e-15, rtol=0.)
    levels = np.array([[.05, .5, .9999995]])
    np.testing.assert_allclose(restored.quantiles_rows(levels), canonical.quantiles_rows(levels),
                               atol=1e-10, rtol=0.)
    metrics = restored.metrics([.012])
    for name, value in canonical.metrics([.012]).items():
        np.testing.assert_allclose(metrics[name], value, atol=2e-15, rtol=0.)
    doc = restored.as_dict()
    assert PITPool.from_dict(doc).as_dict() == doc


def test_pit_wire_preserves_rounding_only_weights_and_rejects_outside_tolerance():
    mix = CalibratedMixture([[1.]], [[0.]], [[1.]])
    wire = PITPool([mix]).as_dict()
    wire["members"][0]["weight"] = float(np.nextafter(1., 0.))
    assert PITPool.from_dict(wire).as_dict() == wire
    for weight in (1.00002, .99998):
        wire["members"][0]["weight"] = weight
        with pytest.raises(ValueError, match="weights must sum to one"):
            PITPool.from_dict(wire)


def _check_summary(numbers, doc):
    for label, p in (("lower_bps", 0.1), ("upper_bps", 0.9)):
        x = np.log1p(numbers["interval"][label] / 1e4)
        assert _wire_cdf(doc, x) == pytest.approx(p, abs=1e-12)
    assert _wire_cdf(doc, np.log1p(numbers["median_return_bps"] / 1e4)) == pytest.approx(0.5, abs=1e-12)
    assert numbers["p_up"] == pytest.approx(1.0 - _wire_cdf(doc, 0.0), abs=1e-12)
    if numbers["threshold_bps"] is not None:
        x = np.log1p(numbers["threshold_bps"] / 1e4)
        assert numbers["p_above_threshold"] == pytest.approx(1.0 - _wire_cdf(doc, x), abs=1e-12)


def _with_map(source, path, middle, accepted_h=1, *, integration_points=1024, integration_sigmas=8.0):
    art = load_artifact(source)
    knots = []
    for d, h in art.scope["supported"][0]["dh"]:
        knots.append({"d": d, "h": h, "scale": 1.0, "pit_u": [0.0, 0.5, 1.0],
                      "pit_g": [0.0, middle if (d, h) == (0, accepted_h) else 0.5, 1.0]})
    calibration = {"method": "conformal_quantile", "knots": knots,
                   "conformal": {"integration_points": integration_points, "integration_sigmas": integration_sigmas}}
    save_artifact(path, kind=art.kind, tensors=art.tensors, configs=art.configs, scope=art.scope,
                  calibration=calibration, schema=schema_key_of(art), v2=v2_fields_of(art))
    return path


def test_weighted_resolution_pool_keeps_inner_seed_weights_and_identity(w, tmp_path):
    first = _with_map(w.d_arts[0], tmp_path/"first.rmf", .3)
    groups = [([first, w.d_arts[1]], w.day), ([w.h_art], w.half)]
    def predict(weights, gs=groups):
        return api.predict_pool(gs, ["ASY00"], asof=ASOF, issued_at=ISSUED, device="cpu",
                                horizon_seconds=[DAY], member_weights=weights)[0]
    a, b = predict([9.,1.]), predict([1.,9.])
    assert a.status == b.status == "OK"
    np.testing.assert_allclose(sorted(a.pit_pool.weights), [.1,.45,.45])
    assert a.model_id != b.model_id and a.fields["forecast_key"] != b.fields["forecast_key"]
    same = predict([1.,9.], groups[::-1])
    assert a.fields["forecast_key"] == same.fields["forecast_key"] and a.model_id == same.model_id
    assert a.pooling_rule == B.WEIGHTED_RULE
    p = [g.prediction.numbers["p_up"] for g in a.groups]
    assert a.numbers["p_up"] == pytest.approx(.9*p[0]+.1*p[1], abs=1e-12)
    assert predict([0.,1.]).numbers["p_up"] == pytest.approx(p[1], abs=1e-12)
    for bad in ([0.,0.], [-1.,1.], [1.], [1.,2.,3.], [1.,np.nan], [True,1.]):
        with pytest.raises(api.ApiError):
            predict(bad)
    manifest = tmp_path/"weighted.rmf"
    B.make_bundle([g[0] for g in groups], manifest, rule=B.WEIGHTED_RULE, member_weights=[9.,1.])
    row = B.predict_bundle(manifest, {DAY:w.day, HALF:w.half}, ["ASY00"], asof=ASOF,
                           horizon_seconds=[DAY], device="cpu", issued_at=ISSUED)[0]
    assert row.numbers["p_up"] == pytest.approx(a.numbers["p_up"], abs=1e-12)
    assert row.disagreement["pool_gain_crps"] == pytest.approx(.09*row.disagreement["mean"])


def test_serving_and_bundle_preserve_maps_and_identity_fallback(w, tmp_path):
    first = _with_map(w.d_arts[0], tmp_path / "first.rmf", 0.3, integration_points=16, integration_sigmas=2.0)
    second = _with_map(w.d_arts[1], tmp_path / "second.rmf", 0.6)
    coarse_seeds = [first, second, w.d_arts[0]]
    store = w.day
    preds = api.predict(coarse_seeds, store, ["ASY00@86400.0"], None, asof=ASOF, device="cpu",
                        issued_at=ISSUED, queries=[api.Query(0, 1, threshold_bps=50), api.Query(0, 3)])
    hit, identity = preds
    assert hit.status == identity.status == "OK"
    mapped, plain = api.predict(coarse_seeds, store, ["ASY00@86400.0"], None, asof=ASOF, device="cpu",
                                issued_at=ISSUED, queries=[api.Query(0, 1), api.Query(0, 3)], serving={})
    stats = mapped.numbers["serving"]["uncertainty"]
    expected = mapped.forecast.pit_pool.log_moments()
    assert stats["mean"] == pytest.approx(expected[0][0], abs=1e-10)
    assert stats["total_var"] == pytest.approx(expected[1][0], abs=1e-10)
    assert plain.numbers["serving"]["uncertainty"]["total_var"] > 0
    serialized = hit.to_dict(include_distribution=True)["distribution"]
    assert serialized["type"] == PIT_POOL_TYPE
    assert len(serialized["members"]) == 3
    assert sum("pit_g" in x for x in serialized["members"]) == 2
    settings = [(m.get("integration_points"), m.get("integration_sigmas")) for m in serialized["members"]]
    assert settings.count((16, 2.0)) == 1 and settings.count((None, None)) == 2
    assert PITPool.from_dict(serialized).as_dict() == serialized
    restored = api._pit_pool_numbers(PITPool.from_dict(serialized), [api.Query(0, 1, threshold_bps=50)])[0]
    assert restored == hit.numbers
    assert "distribution" not in hit.to_dict()
    _check_summary(hit.numbers, serialized)
    assert hit.forecast.weights is None
    assert api.PIT_MAP_IDENTITY not in hit.warnings
    assert api.PIT_MAP_IDENTITY in identity.warnings
    assert identity.to_dict(include_distribution=True)["distribution"]["type"] == "gmm_v1"
    assert identity.forecast.to_row()["weights"]
    with pytest.raises(ForecastSchemaError, match="record schema"):
        hit.forecast.to_row()

    manifest = tmp_path / "bundle.rmf"
    B.make_bundle([coarse_seeds, [w.h_art]], manifest)
    rows = B.predict_bundle(manifest, {DAY: store, HALF: w.half}, ["ASY00"], asof=ASOF,
                            horizon_seconds=[DAY], device="cpu", issued_at=ISSUED, threshold_bps=50)
    row = rows[0]
    assert row.status == "OK" and len(row.contributors) == 2
    wire = row.to_dict(include_distribution=True)["distribution"]
    np.testing.assert_allclose(sorted(m["weight"] for m in wire["members"]), [1/6, 1/6, 1/6, 0.5])
    _check_summary(row.numbers, wire)
    assert row.to_prediction().to_dict(include_distribution=True)["distribution"] == wire
    assert B.pooled_pit(row, 0.0) == pytest.approx(_wire_cdf(wire, 0.0), abs=1e-12)
    assert row.disagreement["mean"] > 0
    json.dumps(row.to_dict(include_distribution=True), allow_nan=False)

    path = tmp_path / "ledger.sqlite"
    with Ledger(path) as ledger:
        assert ledger.schema_version == LEDGER_SCHEMA
        ref = ledger.issue(row, issued_mode=api.ISSUED_RETRO)
        plain = ledger.issue(identity)
        mapped = ledger.issue(hit)
        record = row.to_forecast()
        pool = record.pit_pool
        legacy = pool.as_dict()
        for member in legacy["members"]:
            member.pop("integration_points", None)
            member.pop("integration_sigmas", None)
        assert ledger.issue(replace(record, pit_pool=PITPool.from_dict(legacy)), issued_mode=api.ISSUED_RETRO) == ref
        permuted = PITPool(tuple(reversed(pool.members)), tuple(reversed(pool.weights)))
        assert ledger.issue(replace(record, pit_pool=permuted), issued_mode=api.ISSUED_RETRO) == ref
        changed = PITPool(pool.members)
        with pytest.raises(ForecastKeyConflict):
            ledger.issue(replace(record, pit_pool=changed), issued_mode=api.ISSUED_RETRO)
        ledger.settle(plain, store)
        ledger.settle(mapped, store)
        truth = ledger.settle(ref, w.half)

    with Ledger(path, must_exist=True) as ledger:
        got = ledger.forecast(ref)
        assert got.forecast.distribution_dict() == wire
        restored = api._pit_pool_numbers(got.forecast.pit_pool, [api.Query(0, 1, threshold_bps=50)])[0]
        assert restored == row.numbers
        assert got.pool["bundle_id"] == row.bundle_id
        assert ledger.pending() == []
        cells = ledger.settled_rows(evidence=CLASS_RETRO)
        assert (record.d, record.h) not in cells
        mapped_cell = cells[(hit.forecast.d, hit.forecast.h)]
        assert mapped_cell["n_components"].tolist() == [0]
        assert mapped_cell["pit_distribution"][0] == serialized
        assert cells[(0, 3)]["n_components"][0] > 0
        assert "pit_distribution" not in ledger.settled_rows(evidence=CLASS_RETRO,
                                                            model_id=identity.forecast.model_id)[(0, 3)]
        quality = ledger.metrics(model_id=row.bundle_id)
        assert quality["classes"][CLASS_RETRO]["overall"]["n"] == 0
        assert quality["event_alignment"]["counts"] == {"UNVERIFIED": 1, "LEGACY_UNVERIFIED": 0}
        diagnostic = ledger.metrics(model_id=row.bundle_id, include_unverified_pool=True)
        assert diagnostic["event_alignment"]["included_as_finest_settlement_proxy"]
        data = diagnostic["classes"][CLASS_RETRO]["overall"]
        assert data["n"] == 1
        y = truth.realized_log_return
        cdf = lambda x: _wire_cdf(wire, x)
        expected_crps = quad(lambda x: cdf(x)**2, -2, y)[0] + quad(lambda x: (1-cdf(x))**2, y, 2)[0]
        assert data["crps"] == pytest.approx(expected_crps, abs=1e-7)
        assert data["pit"] == pytest.approx([cdf(y)], abs=1e-12)
        assert data["dir_brier"] == pytest.approx((1-cdf(0.0)-(y > 0))**2, abs=1e-12)
        density = (cdf(y + 1e-7) - cdf(y - 1e-7)) / 2e-7
        assert data["nll"] == pytest.approx(-np.log(density), abs=1e-6)
        early = ledger.metrics(truth.exit_due, model_id=row.bundle_id, include_unverified_pool=True)
        assert early["classes"][CLASS_RETRO]["overall"]["n"] == 0

    old = tmp_path / "legacy-v2.sqlite"
    schema = _ddl(LEDGER_SCHEMA_V2)
    normalized = {k: " ".join(v.split()) for k, v in schema.items()}
    assert hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest() == (
        "99c489b8cdf337313a146e356d873070061e865c435c2948848fe2fb72e05353"
    )
    with sqlite3.connect(old) as con:
        for ddl in schema.values():
            con.execute(ddl)
        con.execute("INSERT INTO ledger_meta VALUES ('schema_version', ?)", (LEDGER_SCHEMA_V2,))
    with Ledger(old, must_exist=True) as ledger:
        assert ledger.keyed and ledger.schema_version == LEDGER_SCHEMA_V2
        with pytest.raises(IssueRejected, match="PIT pool forecasts require a v3 ledger"):
            ledger.issue(row)
        old_ref = ledger.issue(identity)
        assert ledger.forecast(old_ref).forecast == identity.forecast


def test_mapped_crps_ignores_zero_mass_components_in_each_row():
    bins, warped = [0., .5, 1.], [[0., .2, 1.], [0., .2, 1.]]
    base = PITPool([CalibratedMixture([[1.], [1.]], [[0.], [0.]], [[.0001], [.0001]], bins, warped)])
    padded = PITPool([CalibratedMixture([[1., 0.], [0., 1.]], [[0., .4], [-.4, 0.]],
                                         [[.0001, .0001], [.0001, .0001]], bins, warped)])
    competitor = PITPool([CalibratedMixture([[1.], [1.]], [[0.], [0.]], [[.00011], [.00011]], bins, warped)])
    y = np.zeros(2)
    probes = np.array([[-.0002, 0., .0002], [-.0002, 0., .0002]])
    np.testing.assert_array_equal(padded.cdf(probes), base.cdf(probes))
    np.testing.assert_array_equal(padded.prob_above(probes), base.prob_above(probes))
    np.testing.assert_array_equal(padded.crps(y), base.crps(y))
    assert (padded.crps(y) < competitor.crps(y)).all()
    member, baseline = padded.members[0], base.members[0]
    np.testing.assert_array_equal(member.crps(y), baseline.crps(y))
    member_score, member_mean = member.crps_and_mean(y)
    np.testing.assert_array_equal(member_score, baseline.crps(y))
    np.testing.assert_array_equal(member_mean, member.mean())
    np.testing.assert_array_equal(member_mean, baseline.mean())
    np.testing.assert_array_equal(member.log_moments(), baseline.log_moments())
    np.testing.assert_array_equal(member.arithmetic_moments(), baseline.arithmetic_moments())
    np.testing.assert_array_equal(padded.arithmetic_moments(), base.arithmetic_moments())
    assert (member_score < competitor.members[0].crps(y)).all()
    for i in range(2):
        wire = padded.take([i]).as_dict()
        restored = PITPool.from_dict(wire)
        np.testing.assert_array_equal(restored.crps(y[i:i+1]), base.crps(y)[i:i+1])
        assert restored.as_dict() == wire


def test_mapped_pool_keeps_arbitrarily_small_positive_component_support():
    # The weight is small but real, so the numerical bracket and the right-tail law must retain it.
    tiny = CalibratedMixture([[1. - 1e-12, 1e-12]], [[0., .4]], [[.0001, .0001]],
                            [0., .5, 1.], [[0., .2, 1.]])
    low, high = tiny._positive_support_bounds(10.)
    assert low[0] == -.001 and high[0] == .401
    assert PITPool([tiny]).prob_above(np.array([.2]))[0] == pytest.approx(1.6e-12, rel=1e-12, abs=0.)



def test_finite_log_weights_keep_support_even_if_softmax_underflows(monkeypatch):
    observed = []
    brackets = dist._component_support_bounds_np

    def capture(loc, scale, sigmas, present):
        observed.append(present.copy())
        return brackets(loc, scale, sigmas, present)

    monkeypatch.setattr(dist, "_component_support_bounds_np", capture)
    logits, loc, scale = np.array([[0., -800., -np.inf]]), np.array([[0., .002, .4]]), np.array([[.0001] * 3])
    assert dist._np_softmax(logits)[0, 1] == 0.
    dist.gmm_quantile_np(logits, loc, scale, .5)
    np.testing.assert_array_equal(observed[0], [[True, True, False]])
    tiny = np.nextafter(0., 1.)
    np.testing.assert_array_equal(dist._np_log_weights([1., 0., tiny]), [0., -np.inf, np.log(tiny)])

def test_quantile_support_broadcasts_shared_component_parameters():
    loc, scale = np.array([[0., .002]]), np.array([[.0001, .0002]])
    logits = np.array([[0., -np.inf], [-np.inf, 0.]])
    levels = [.1, .5, .9]
    expected = np.vstack([dist.gmm_quantile_np(logits[i], loc[0], scale[0], levels) for i in range(2)])
    np.testing.assert_array_equal(dist.gmm_quantile_np(logits, loc, scale, levels), expected)
    actual = dist.gmm_quantile(*(torch.from_numpy(a) for a in (logits, loc, scale)), levels)
    individual = [dist.gmm_quantile(*(torch.from_numpy(a) for a in (m, loc[0], scale[0])), levels) for m in logits]
    assert torch.equal(actual, torch.stack(individual))


def test_take_keeps_pool_weights_and_probabilities_exact_after_repeated_row_selection():
    knots = [0., .5, 1.]
    maps = [[0., .2, 1.], knots, [0., .7, 1.]]
    members = [CalibratedMixture([[1.]] * 3, [[-.03 + i * .001], [0.], [.04]],
                                 [[.01], [.02], [.03]], knots, maps) for i in range(15)]
    pool = PITPool(members)
    y = np.array([-.012, 0., .025])
    order = np.array([2, 0, 2])
    again = np.array([1, 2, 0])
    sliced = pool.take(order)
    nested = sliced.take(again)
    final = order[again]
    assert sliced.weights == nested.weights == pool.weights
    np.testing.assert_array_equal(nested.cdf(y[final]), pool.cdf(y)[final])
    np.testing.assert_array_equal(nested.prob_above(y[final]), pool.prob_above(y)[final])
    np.testing.assert_array_equal(nested.crps(y[final]), pool.crps(y)[final])


def test_take_preserves_rounding_only_outer_weights_from_wire():
    first = CalibratedMixture([[1.]], [[-.03]], [[.01]], [0., .5, 1.], [[0., .2, 1.]])
    second = CalibratedMixture([[1.]], [[.01]], [[.02]])
    wire = PITPool([first, second]).as_dict()
    wire["members"][1]["weight"] = .5 + np.finfo(np.float64).eps
    pool = PITPool.from_dict(wire)
    assert pool.as_dict() == wire
    sliced = pool.take([0, 0]).take([1, 0, 1])
    assert sliced.weights == pool.weights == tuple(m["weight"] for m in wire["members"])
    y = np.array([-.012])
    np.testing.assert_array_equal(sliced.cdf(np.repeat(y, 3)), np.repeat(pool.cdf(y), 3))
    np.testing.assert_array_equal(sliced.prob_above(np.repeat(y, 3)), np.repeat(pool.prob_above(y), 3))
