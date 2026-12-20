"""Bundle (rmf/bundle.py, rmf/scripts/predict.py ``bundle`` /
``make-bundle``).  The world of ``test_api_pool`` (two synthetic async panels, 1 day and 12 hours; CPU; tiny nets): its pool
cases are reproduced through the bundle, plus the manifest, routing, the canonical record in the ledger and the closed forms.
"""
from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import erf

from rmf import api
from rmf import bundle as B
from rmf import dist as D
from rmf import forecast_key as FK
from rmf.api import ApiError, Query, predict, predict_pool
from rmf.artifact import file_sha256, load_artifact
from rmf.bundle import BundleError, BundlePrediction, load_bundle, make_bundle, predict_bundle
from rmf.config import iso_to_ns
from rmf.evaluate import ensemble_model_id
from rmf.forecast import WARNING_CODES
from rmf.ledger import CLASS_RETRO, IssueRejected, Ledger
from test_api_pool import (ASOF, DAY, HALF, ISSUED, NUM_KEYS, _day_store, _half_store, _same, _script,  # noqa: F401
                           w)

WIDE = [{"bar_seconds": DAY, "h_min_seconds": 1.0, "h_max_seconds": 1e9},
        {"bar_seconds": HALF, "h_min_seconds": 1.0, "h_max_seconds": 1e9}]
# the bundle's own identity fields (forecast_key, 1.1: the bundle's key over its member keys, rmf.forecast_key.pool_key)
IDENTITY = ("forecast_id", "forecast_key", "model_id", "selection_method", "selection_hash", "context_contract")


@pytest.fixture(scope="module")
def b(w):
    root = w.root / "bundles"
    both, wide, one, lim = (root / f"{n}.rmf" for n in ("both", "wide", "one", "lim"))
    ids = SimpleNamespace(
        both=make_bundle([w.d_arts, w.h_art], both),                    # default routing: what each member can serve
        wide=make_bundle([w.d_arts, w.h_art], wide, routing=WIDE),      # every member is asked for every horizon
        one=make_bundle([w.d_arts], one),
        lim=make_bundle([w.d_arts, w.h_art], lim, routing=[
            {"bar_seconds": DAY, "h_min_seconds": 3 * DAY, "h_max_seconds": 3 * DAY},
            {"bar_seconds": HALF, "h_min_seconds": HALF, "h_max_seconds": DAY}]))
    return SimpleNamespace(root=root, both=both, wide=wide, one=one, lim=lim, ids=ids, data={DAY: w.day, HALF: w.half},
                           groups=[(w.h_art, w.half), (w.d_arts, w.day)])       # the bundle's member order: finest first


def _bundle(b, which="wide", **kw):
    args = dict(data=b.data, targets=["ASY00"], asof=ASOF, horizon_seconds=[DAY], device="cpu")
    args.update(kw)
    return predict_bundle(getattr(b, which), args.pop("data"), args.pop("targets"), **args)


def _mix(f):
    return (np.asarray(f.weights), np.asarray(f.loc), np.asarray(f.scale))


def _crps(m, y):
    wt, loc, scl = (np.asarray(x, dtype=np.float64) for x in m)
    return float(D.gmm_crps_np(np.log(wt)[None], loc[None], scl[None], np.array([y]))[0])


def _cdf(m, x):
    wt, loc, scl = (np.asarray(t, dtype=np.float64) for t in m)
    return sum(a * 0.5 * (1.0 + erf((x - c) / (s * np.sqrt(2.0)))) for a, c, s in zip(wt, loc, scl))


def _numeric_cramer(a, b, n=4_000_001):
    lo = min((np.asarray(m[1]) - 14 * np.asarray(m[2])).min() for m in (a, b))
    hi = max((np.asarray(m[1]) + 14 * np.asarray(m[2])).max() for m in (a, b))
    x = np.linspace(lo, hi, n)
    return float(np.trapezoid((_cdf(a, x) - _cdf(b, x)) ** 2, x))


def _same_as_pool(p, ref):
    """A bundle row carries the pool row's numbers, mixture, warnings and per-member answers unchanged."""
    assert isinstance(p, BundlePrediction) and p.status == ref.status and p.numbers == ref.numbers
    assert p.weights == ref.weights and p.loc == ref.loc and p.scale == ref.scale and p.warnings == ref.warnings
    key = lambda g: (g.bar_seconds, g.model_id, g.status, g.skip, g.reason, g.d, g.h, g.contributed)   # noqa: E731
    assert [key(g) for g in p.groups] == [key(g) for g in ref.groups]
    assert p.pool_model_id == ref.model_id and p.fields.get("reason") == ref.fields.get("reason")


def _blank(p, status, bundle_id):
    assert p.status == status and p.numbers is None and p.weights is None and p.disagreement is None
    d = p.to_dict(include_distribution=True)
    assert all(d[k] is None for k in NUM_KEYS) and "distribution" not in d and d["pool_model_ids"] == []
    rec = p.to_forecast()
    assert rec.status == status and rec.model_id == bundle_id == d["model_id"] and rec.weights is None
    rec.validate()
    json.dumps(d)


# ----------------------------------------------------------------------------------------------------- closed forms
def test_disagreement_equals_the_numerical_integral_of_the_squared_cdf_difference():
    rng = np.random.default_rng(3)
    for _ in range(6):
        ka, kb = rng.integers(1, 7, size=2)
        a = (rng.dirichlet(np.ones(ka)), 0.02 * rng.standard_normal(ka), 0.004 + 0.03 * rng.random(ka))
        c = (rng.dirichlet(np.ones(kb)), 0.02 * rng.standard_normal(kb), 0.004 + 0.03 * rng.random(kb))
        got = B.cramer_distance(a, c)
        assert got == pytest.approx(_numeric_cramer(a, c), abs=1e-6, rel=1e-6)
        assert got == pytest.approx(B.cramer_distance(c, a), rel=1e-12) and got > 0
        assert B.cramer_distance(a, a) == pytest.approx(0.0, abs=1e-15)
    # two single Gaussians: a wide scale so that the 1e-6 tolerance is a real test of the formula, not of small numbers
    a, c = ([1.0], [0.0], [1.0]), ([1.0], [0.7], [2.0])
    assert B.cramer_distance(a, c) == pytest.approx(_numeric_cramer(a, c), abs=1e-6)
    assert B.disagreement([a]) is None
    with pytest.raises(BundleError):
        B.cramer_distance(([1.0], [0.0], [0.0]), a)


def test_pool_crps_is_the_member_mean_minus_the_disagreement_term():
    rng = np.random.default_rng(5)
    for g in (2, 3, 4):
        ms = [(rng.dirichlet(np.ones(3)), 0.01 * rng.standard_normal(3), 0.005 + 0.02 * rng.random(3)) for _ in range(g)]
        dis = B.disagreement(ms)
        pairs = [(i, j) for i in range(g) for j in range(i + 1, g)]
        assert [(p["a"], p["b"]) for p in dis["pairs"]] == pairs and dis["n_members"] == g
        assert dis["mean"] == pytest.approx(np.mean([B.cramer_distance(ms[i], ms[j]) for i, j in pairs]), rel=1e-12)
        assert dis["max"] == max(p["value"] for p in dis["pairs"])
        assert dis["pool_gain_crps"] == pytest.approx((g - 1) / (2 * g) * dis["mean"], rel=1e-12)
        union = (np.concatenate([m[0] / g for m in ms]), np.concatenate([m[1] for m in ms]),
                 np.concatenate([m[2] for m in ms]))
        for y in (-0.05, 0.0, 0.013):                     # the identity holds for every outcome
            assert _crps(union, y) == pytest.approx(np.mean([_crps(m, y) for m in ms]) - dis["pool_gain_crps"], abs=1e-13)
            assert B.pooled_pit(union, y) == pytest.approx(np.mean([_cdf(m, y) for m in ms]), abs=1e-13)


def test_dispersion_diagnostics_of_pit_values():
    u = (np.arange(1000) + 0.5) / 1000                    # an exactly uniform PIT sample
    d = B.dispersion_diagnostics(u)
    assert d["n"] == 1000 and d["pit_mean"] == pytest.approx(0.5) and d["pit_var_ratio"] == pytest.approx(1.0, abs=1e-5)
    assert d["exceedance"]["0.01"] == {"lower": 0.01, "upper": 0.01, "two_sided": 0.02}
    assert d["exceedance"]["0.05"]["two_sided"] == pytest.approx(0.10)
    over = B.dispersion_diagnostics(0.5 + 0.5 * (u - 0.5))      # an over-dispersed forecast: PITs crowd the centre
    assert over["pit_var_ratio"] == pytest.approx(0.25, abs=1e-5) and over["exceedance"]["0.05"]["two_sided"] == 0.0
    empty = B.dispersion_diagnostics([])
    assert empty["n"] == 0 and empty["pit_var"] is None and empty["exceedance"]["0.01"]["lower"] is None
    for bad in ([1.2], [float("nan")]):
        with pytest.raises(BundleError):
            B.dispersion_diagnostics(bad)
    with pytest.raises(BundleError):
        B.dispersion_diagnostics(u, levels=[0.6])


# ----------------------------------------------------------------------------------------------------- manifest
def test_manifest_content_identity_and_integrity(w, b, tmp_path):
    man = json.loads(b.both.read_text(encoding="utf-8"))
    assert man["schema"] == "rmf-bundle/v1" and man["pool_rule"] == "equal_weight_union_v1" and man["variant"] == "REL"
    assert man["bundle_id"] == b.ids.both and len(man["bundle_id"]) == 64 and man["core_version"] == "latvora-core/1"
    assert [m["bar_seconds"] for m in man["members"]] == [HALF, DAY]                    # stored by bar size
    day = man["members"][1]
    arts = [load_artifact(p) for p in w.d_arts]
    assert day["model_ids"] == sorted(a.model_id for a in arts) and len(day["artifacts"]) == 2
    assert day["model_id"] == ensemble_model_id([SimpleNamespace(art=a) for a in arts]) == B.group_model_id(day["model_ids"])
    assert man["members"][0]["model_id"] == load_artifact(w.h_art).model_id            # one seed: the artifact's own id
    for a in day["artifacts"]:
        assert not a["path"].startswith("/") and ":" not in a["path"]                   # relative to the manifest
        assert file_sha256((b.both.parent / a["path"]).resolve()) == a["sha256"]
    assert day["requires"]["bar_seconds"] == DAY and sorted(day["requires"]["dh"]) == [[0, 1], [0, 3], [1, 1]]
    # default routing = every horizon the member can serve
    assert man["routing"] == [{"bar_seconds": HALF, "h_min_seconds": HALF, "h_max_seconds": 6 * HALF},
                              {"bar_seconds": DAY, "h_min_seconds": DAY, "h_max_seconds": 3 * DAY}]
    bun = load_bundle(b.both)
    assert bun.bundle_id == b.ids.both and [m.bar_seconds for m in bun.members] == [HALF, DAY] and bun.routing == man["routing"]
    assert bun.members[1].routed(DAY) and bun.members[1].routed(3 * DAY) and not bun.members[1].routed(HALF)
    info = B.inspect_bundle(b.both)
    assert info["ok"] and info["bundle_id_ok"] and [m["n_seeds"] for m in info["members"]] == [1, 2]
    # the id: stable under member and seed order, independent of the variant label and of where the manifest lives ...
    again = make_bundle([w.h_art, w.d_arts[::-1]], tmp_path / "sub" / "again.rmf", variant="X")
    assert again == b.ids.both
    other = json.loads((tmp_path / "sub" / "again.rmf").read_text(encoding="utf-8"))
    assert other["variant"] == "X" and [m["model_ids"] for m in other["members"]] == [m["model_ids"] for m in man["members"]]
    # ... and it changes with the routing, the rule and the members
    assert len({b.ids.both, b.ids.wide, b.ids.lim, b.ids.one}) == 4
    ids = [m["model_id"] for m in man["members"]]
    assert B.compute_bundle_id(ids, man["pool_rule"], man["routing"]) == b.ids.both
    assert B.compute_bundle_id(ids[::-1], man["pool_rule"], man["routing"][::-1]) == b.ids.both
    assert B.compute_bundle_id(ids, "another_rule_v1", man["routing"]) != b.ids.both
    assert B.compute_bundle_id(ids[:1], man["pool_rule"], man["routing"]) != b.ids.both
    # never overwritten; malformed requests
    before = b.both.read_bytes()
    with pytest.raises(FileExistsError):
        make_bundle([w.d_arts, w.h_art], b.both)
    assert b.both.read_bytes() == before and sorted(p.name for p in b.root.iterdir()) == ["both.rmf", "lim.rmf", "one.rmf",
                                                                                         "wide.rmf"]      # no temp file left
    for kw in ({"members": []}, {"members": "x.rmf"}, {"members": [w.d_arts, [w.d_arts[0]]]},               # same bar twice
               {"members": [[w.d_arts[0], w.h_art]]},                                                       # mixed bar sizes
               {"members": [[w.d_arts[0], w.d_arts[0]]]}, {"rule": "fitted_weights_v1"},
               {"routing": [{"bar_seconds": 3600.0, "h_min_seconds": 1.0, "h_max_seconds": 2.0}]},           # no such member
               {"routing": [{"bar_seconds": DAY, "h_min_seconds": 2 * DAY, "h_max_seconds": DAY}]},
               {"routing": [{"bar_seconds": DAY, "h_min_seconds": DAY}]}):
        args = {"members": [w.d_arts, w.h_art], **kw}
        with pytest.raises(BundleError):
            make_bundle(args.pop("members"), tmp_path / "bad.rmf", **args)
    assert not (tmp_path / "bad.rmf").exists()


def test_an_edited_manifest_or_a_changed_member_file_is_refused(w, tmp_path):
    arts = []
    for i, src in enumerate([*w.d_arts, w.h_art]):
        dst = tmp_path / f"m{i}.rmf"
        dst.write_bytes(src.read_bytes())
        arts.append(dst)
    path = tmp_path / "b.rmf"
    bid = make_bundle([arts[:2], arts[2]], path)
    assert load_bundle(path).bundle_id == bid
    man = json.loads(path.read_text(encoding="utf-8"))
    edited = tmp_path / "edited.rmf"
    for change in (lambda m: m["routing"][0].update(h_max_seconds=1e9), lambda m: m.update(pool_rule="x"),
                   lambda m: m["members"][0].update(model_id="0" * 64), lambda m: m.update(schema="rmf-bundle/v0"),
                   lambda m: m["members"].pop()):
        m2 = json.loads(json.dumps(man))
        change(m2)
        edited.write_text(json.dumps(m2), encoding="utf-8")
        with pytest.raises(BundleError):
            load_bundle(edited)
    # a member file that changed after the bundle was made
    raw = bytearray(arts[2].read_bytes())
    raw[-40] ^= 1
    arts[2].write_bytes(bytes(raw))
    with pytest.raises(BundleError, match="digest"):
        load_bundle(path)
    with pytest.raises(BundleError, match="digest"):
        predict_bundle(path, {DAY: w.day, HALF: w.half}, ["ASY00"], asof=ASOF, horizon_seconds=[DAY], device="cpu")
    info = B.inspect_bundle(path)
    assert not info["ok"] and info["bundle_id_ok"]
    assert [a["digest_ok"] for m in info["members"] for a in m["artifacts"]] == [False, True, True]
    arts[2].unlink()
    with pytest.raises(BundleError, match="missing"):
        load_bundle(path)
    assert load_bundle(path, verify=False).bundle_id == bid                 # the manifest itself is intact


# ----------------------------------------------------------------------------------------------------- one member
def test_single_member_bundle_equals_predict(w, b):
    sids = [f"ASY0{i}@86400.0" for i in range(4)] + ["NOPE@86400.0"]
    cases = [(0.0, [DAY, 3 * DAY, 2 * DAY], [Query(0, 1, 50.0, confidence=0.5), Query(0, 3, 50.0, confidence=0.5),
                                              Query(0, 2, 50.0, confidence=0.5)]),
             (DAY, [DAY], [Query(1, 1, 50.0, confidence=0.5)])]
    n_ok = 0
    for delay, hs, qs in cases:
        ref = predict(w.d_arts, w.day, sids, None, asof=ASOF, queries=qs, device="cpu", issued_at=ISSUED)
        got = predict_bundle(b.one, {DAY: w.day}, sids, asof=ASOF, horizon_seconds=hs, delay_seconds=delay,
                             threshold_bps=50.0, confidence=0.5, device="cpu", issued_at=ISSUED)
        assert len(got) == len(ref) == len(sids) * len(hs)
        for p, r in zip(got, ref):
            a, d = p.to_dict(include_distribution=True), r.to_dict(include_distribution=True)
            rec, f = p.to_forecast(), r.forecast
            assert a["model_id"] == b.ids.one == rec.model_id and a["bundle_id"] == b.ids.one
            assert a["pool_model_id"] == f.model_id and p.disagreement is None and a["pooling_rule"] == api.POOL_RULE
            if r.status != "OK":
                _blank(p, r.status, b.ids.one)
                assert _same({k: a[k] for k in d if k not in IDENTITY}, {k: v for k, v in d.items() if k not in IDENTITY})
                continue
            n_ok += 1
            # the numbers and the distribution are predict's, bit for bit; only the identity is the bundle's
            assert p.numbers == r.numbers and p.weights == f.weights and p.loc == f.loc and p.scale == f.scale
            assert _same({k: a[k] for k in d if k not in IDENTITY}, {k: v for k, v in d.items() if k not in IDENTITY})
            assert a["forecast_id"] == rec.forecast_id == api.forecast_id(b.ids.one, f.data_version, f.target_stream, f.asof,
                                                                         f.d, f.h)
            # the bundle's own key: the bundle id over the member key (rmf.forecast_key.pool_key), not the member's
            assert FK.is_key(rec.forecast_key) and rec.forecast_key != f.forecast_key and FK.is_key(f.forecast_key)
            assert rec.forecast_key == FK.pool_key("bundle", b.ids.one, [f.forecast_key], 0.0 if f.d == 0 else DAY,
                                                   f.h * DAY, extra=f"settle={f.target_stream}:{f.d}:{f.h}")
            want = dataclasses.replace(
                f, forecast_id=rec.forecast_id, forecast_key=rec.forecast_key, model_id=b.ids.one,
                scope_version=rec.scope_version,
                calibration_version=rec.calibration_version, selection_method="equal_weight_union_v1",
                selection_hash=rec.selection_hash, context_contract="bundle-v1:86400;rule=equal_weight_union_v1;settle=86400")
            assert rec == want and a["context_contract"] == rec.context_contract
            pr = p.to_prediction()
            assert pr.forecast is rec and pr.issued_mode == r.issued_mode == "retrospective" and pr.numbers == r.numbers
            assert pr.extra_warnings == r.extra_warnings and pr.warnings == r.warnings
    assert n_ok == 4 * 3
    with pytest.raises(BundleError):                                        # data must hold exactly the members' bar sizes
        predict_bundle(b.one, {DAY: w.day, HALF: w.half}, ["ASY00"], asof=ASOF, horizon_seconds=[DAY], device="cpu")


# ----------------------------------------------------------------------------------------------------- two members
@pytest.mark.parametrize("delay,hsec,dq,hq", [(0.0, DAY, (0, 1), (0, 2)), (0.0, 3 * DAY, (0, 3), (0, 6)),
                                              (DAY, DAY, (1, 1), (2, 2))])
def test_two_member_bundle_is_the_equal_weight_union_with_a_canonical_record(w, b, delay, hsec, dq, hq):
    for sid in ("ASY00", "ASY02"):                                    # venue A: both members' last bars close at the as-of
        pd_ = predict(w.d_arts, w.day, [sid + "@86400.0"], None, asof=ASOF, queries=[Query(*dq, 50.0)], device="cpu")[0]
        ph = predict(w.h_art, w.half, [sid + "@43200.0"], None, asof=ASOF, queries=[Query(*hq, 50.0)], device="cpu",
                     issued_at=ISSUED)[0]
        kw = dict(targets=[sid], horizon_seconds=[hsec], delay_seconds=delay, threshold_bps=50.0, issued_at=ISSUED)
        ref = predict_pool(b.groups, [sid], asof=ASOF, device="cpu", horizon_seconds=[hsec], delay_seconds=delay,
                           threshold_bps=50.0, issued_at=ISSUED)[0]
        for which in ("both", "wide"):                                # default routing and "ask everyone" agree here
            p = _bundle(b, which, **kw)[0]
            bid = getattr(b.ids, which)
            _same_as_pool(p, ref)
            assert p.status == "OK" and p.pool_model_id.startswith("pool:") and p.model_id == bid
            # the hand-computed union, members in ascending bar size
            wt = np.concatenate([np.asarray(ph.forecast.weights) / 2, np.asarray(pd_.forecast.weights) / 2])
            loc = np.concatenate([ph.forecast.loc, pd_.forecast.loc])
            scl = np.concatenate([ph.forecast.scale, pd_.forecast.scale])
            np.testing.assert_array_equal(p.weights, wt)
            np.testing.assert_array_equal(p.loc, loc)
            np.testing.assert_array_equal(p.scale, scl)
            assert p.numbers["p_up"] == pytest.approx((pd_.numbers["p_up"] + ph.numbers["p_up"]) / 2, rel=1e-12)
            # disagreement of the two member mixtures, and what it means for the pool's CRPS (closed forms)
            dis = p.disagreement
            assert dis["n_members"] == 2 and [(x["a"], x["b"]) for x in dis["pairs"]] == [(HALF, DAY)]
            assert dis["mean"] == dis["max"] == dis["pairs"][0]["value"]
            assert dis["mean"] == pytest.approx(B.cramer_distance(_mix(ph.forecast), _mix(pd_.forecast)), rel=1e-12)
            assert dis["mean"] == pytest.approx(_numeric_cramer(_mix(ph.forecast), _mix(pd_.forecast)), abs=1e-6)
            assert dis["mean"] > 0 and dis["pool_gain_crps"] == pytest.approx(dis["mean"] / 4, rel=1e-12)
            for y in (-0.03, 0.0, 0.02):
                union_crps = _crps((p.weights, p.loc, p.scale), y)
                members = (_crps(_mix(pd_.forecast), y) + _crps(_mix(ph.forecast), y)) / 2
                assert union_crps == pytest.approx(members - dis["pool_gain_crps"], abs=1e-13)
                assert B.pooled_pit(p, y) == pytest.approx((_cdf(_mix(pd_.forecast), y) + _cdf(_mix(ph.forecast), y)) / 2,
                                                           abs=1e-13)
            # the canonical record: the bundle's identity on the settlement member's stream (the finest contributor)
            rec, f = p.to_forecast(), ph.forecast
            rec.validate()
            assert rec.model_id == bid and rec.target_stream == sid + "@43200.0" and (rec.d, rec.h) == hq
            assert rec.forecast_id == f"{bid[:12]}:{sid}@43200.0:{iso_to_ns(ASOF)}:{hq[0]}:{hq[1]}"
            assert rec.weights == p.weights and rec.loc == p.loc and rec.scale == p.scale and rec.status == "OK"
            assert rec.reference_price == f.reference_price and rec.reference_time == f.reference_time == iso_to_ns(ASOF)
            assert rec.data_version == f.data_version == w.half.data_version and rec.label_version == f.label_version
            assert rec.asof == iso_to_ns(ASOF) and rec.issued_at == iso_to_ns(ISSUED) and rec.currency == f.currency
            assert rec.horizon_nominal_seconds == hsec and rec.return_start == f.return_start
            assert rec.selection_method == "equal_weight_union_v1"
            assert rec.context_contract == "bundle-v1:43200,86400;rule=equal_weight_union_v1;settle=43200"
            assert (rec.n_context_pooled, rec.n_context_attended) == (f.n_context_pooled, f.n_context_attended)
            assert rec.warnings == [x for x in ref.warnings if x in WARNING_CODES] and "UNVALIDATED_COMBINATION" in rec.warnings
            assert p.extra_warnings == [x for x in ref.warnings if x not in WARNING_CODES]
            assert api.POOL_REFERENCE_MISMATCH in p.extra_warnings
            d = p.to_dict(include_distribution=True)
            assert d["model_id"] == d["bundle_id"] == bid and d["forecast_id"] == rec.forecast_id
            assert (d["target_stream"], d["d"], d["h"], d["data_version"]) == (rec.target_stream, *hq, rec.data_version)
            assert d["pool_model_ids"] == [ph.forecast.model_id, pd_.forecast.model_id] and d["disagreement"] == dis
            assert d["warnings"] == ref.warnings and api.POOL_GROUP_SKIPPED not in d["warnings"]
            assert d["distribution"]["weights"] == p.weights and d["reference_price"] == rec.reference_price
            json.dumps(d)


# ----------------------------------------------------------------------------------------------------- skips / statuses
def test_pool_skip_codes_and_statuses_are_kept_when_every_member_is_asked(w, b):
    def both(**kw):
        p = _bundle(b, "wide", **kw)[0]
        args = dict(targets=["ASY00"], asof=ASOF, horizon_seconds=[DAY], device="cpu")
        args.update(kw)
        data = args.pop("data", b.data)
        groups = [(w.h_art, data[HALF]), (w.d_arts, data[DAY])]
        _same_as_pool(p, predict_pool(groups, args.pop("targets"), **args)[0])
        return p

    # 12 hours: half a daily bar -> the daily member is skipped; the 12-hour member answers (0, 1) alone
    p = both(horizon_seconds=[HALF], issued_at=ISSUED)
    ref = predict(w.h_art, w.half, ["ASY00@43200.0"], None, asof=ASOF, queries=[Query(0, 1)], device="cpu",
                  issued_at=ISSUED)[0]
    assert p.status == "OK" and p.numbers == ref.numbers and p.weights == ref.forecast.weights and p.disagreement is None
    assert [(g.bar_seconds, g.contributed, g.skip, g.status) for g in p.groups] == [
        (HALF, True, None, "OK"), (DAY, False, api.SKIP_HORIZON, "UNSUPPORTED_SCOPE")]
    assert p.warnings == ref.warnings + [api.POOL_GROUP_SKIPPED]
    assert p.extra_warnings == ref.extra_warnings + [api.POOL_GROUP_SKIPPED] and p.to_forecast().warnings == ref.forecast.warnings
    assert p.to_forecast().target_stream == "ASY00@43200.0" and p.pool_model_id == ref.forecast.model_id
    assert p.to_forecast().context_contract == "bundle-v1:43200;rule=equal_weight_union_v1;settle=43200"
    # a 12-hour delay cannot be expressed in daily bars either
    assert both(delay_seconds=HALF).groups[1].skip == api.SKIP_DELAY
    # 2 days: an integer in both bar sizes, in neither member's served cells -> each member's own scope status
    s = both(horizon_seconds=[2 * DAY])
    _blank(s, "UNSUPPORTED_SCOPE", b.ids.wide)
    assert [g.skip for g in s.groups] == [api.SKIP_STATUS, api.SKIP_STATUS] and s.fields["reason"] == "dh"
    # 1.5 days: not a daily multiple, and (0, 3) half-day bars is not served
    n = both(horizon_seconds=[1.5 * DAY])
    _blank(n, "UNSUPPORTED_SCOPE", b.ids.wide)
    assert [g.skip for g in n.groups] == [api.SKIP_STATUS, api.SKIP_HORIZON] and n.fields["reason"] == "dh"
    _blank(both(targets=["NOPE"]), "UNKNOWN_TARGET", b.ids.wide)
    # malformed queries never reach a member, whatever the routing
    for which in ("wide", "both", "lim"):
        for kw in ({"horizon_seconds": [0.0]}, {"horizon_seconds": [-DAY]}, {"horizon_seconds": [float("nan")]},
                   {"delay_seconds": -1.0}, {"confidence": 1.0}, {"threshold_bps": float("inf")}):
            q = _bundle(b, which, **kw)[0]
            _blank(q, "UNSUPPORTED_QUERY", getattr(b.ids, which))
            assert len(q.groups) == 2 and all(g.prediction is None and g.skip == api.SKIP_QUERY for g in q.groups)
    # both stores are older than their staleness limits at this as-of
    late = max(int(st.data(s).available[-1]) for st in (w.day, w.half) for s in st.streams) + 3 * int(DAY * 1e9) + 1
    _blank(both(asof=late), "STALE_DATA", b.ids.wide)
    # mixed request keeps the good rows, in request order
    mixed = _bundle(b, "wide", targets=["ASY00", "NOPE"], horizon_seconds=[DAY, 1.5 * DAY])
    assert [m.status for m in mixed] == ["OK", "UNSUPPORTED_SCOPE", "UNKNOWN_TARGET", "UNKNOWN_TARGET"]
    assert [(m.target, m.horizon_seconds) for m in mixed] == [("ASY00", DAY), ("ASY00", 1.5 * DAY), ("NOPE", DAY),
                                                              ("NOPE", 1.5 * DAY)]
    # venue B at midnight: the daily bar closed at 12:00, the 12-hour bar at 18:00 -> the freshest member only
    v = both(targets=["ASY01"])
    assert v.status == "OK" and [g.skip for g in v.groups] == [None, api.SKIP_REFERENCE]
    assert api.POOL_GROUP_SKIPPED in v.warnings and v.fields["reference_time"] == "2015-11-19T18:00:00+00:00"
    assert v.to_forecast().target_stream == "ASY01@43200.0" and v.to_forecast().reference_time == iso_to_ns(
        "2015-11-19T18:00:00+00:00")
    # a member whose target is not current is skipped; the record then settles on the remaining member's stream
    half_gap = _half_store(drop=("ASY00", iso_to_ns("2015-11-10T00:00:00+00:00")))
    t = both(data={DAY: w.day, HALF: half_gap}, issued_at=ISSUED)
    assert [(g.bar_seconds, g.status, g.skip) for g in t.groups] == [(HALF, "TARGET_NOT_CURRENT", api.SKIP_STATUS),
                                                                     (DAY, "OK", None)]
    one = predict(w.d_arts, w.day, ["ASY00@86400.0"], None, asof=ASOF, queries=[Query(0, 1)], device="cpu",
                  issued_at=ISSUED)[0]
    assert t.numbers == one.numbers and t.to_forecast().target_stream == "ASY00@86400.0"
    assert (t.to_forecast().d, t.to_forecast().h) == (0, 1) and t.to_forecast().reference_price == one.forecast.reference_price
    day_gap = _day_store(drop=("ASY00", iso_to_ns("2015-11-10T00:00:00+00:00")))
    _blank(both(data={DAY: day_gap, HALF: half_gap}), "TARGET_NOT_CURRENT", b.ids.wide)


def test_request_errors_are_raised(w, b):
    for kw in ({"targets": "ASY00"}, {"targets": []}, {"horizon_seconds": []}, {"issued_at": "2015-11-19T00:00:00+00:00"},
               {"asof": 1.5}):
        with pytest.raises(ApiError):
            _bundle(b, **kw)
    for data in ({DAY: w.day}, {DAY: w.day, HALF: w.half, 3600.0: w.day}, {DAY: w.day, HALF: 5}, [w.day, w.half],
                 {"day": w.day, HALF: w.half}):
        with pytest.raises(BundleError):
            _bundle(b, data=data)
    with pytest.raises(BundleError):
        predict_bundle(b.root / "missing.rmf", b.data, ["ASY00"], asof=ASOF, horizon_seconds=[DAY], device="cpu")


def test_pinned_bundle_matches_path_without_reloading_seed_artifacts(b, monkeypatch):
    args = dict(asof=ASOF, issued_at=ISSUED, horizon_seconds=[HALF, DAY], device="cpu")
    expected = predict_bundle(b.wide, b.data, ["ASY00"], **args)
    pinned = load_bundle(b.wide, device="cpu")

    def refuse_reload(*args, **kwargs):
        pytest.fail("a pinned bundle reopened an artifact")

    monkeypatch.setattr(api, "load_member", refuse_reload)
    for _ in range(2):
        got = predict_bundle(pinned, b.data, ["ASY00"], **args)
        assert [r.to_dict(include_distribution=True) for r in got] == [
            r.to_dict(include_distribution=True) for r in expected
        ]
    with pytest.raises(BundleError, match="bundle is loaded on 'cpu'"):
        predict_bundle(pinned, b.data, ["ASY00"], **{**args, "device": "cuda"})


def test_bundle_expands_context_symbols_to_each_resolution(b):
    pinned = load_bundle(b.wide, device="cpu")
    args = dict(asof=ASOF, issued_at=ISSUED, horizon_seconds=[DAY], device="cpu")
    symbols = predict_bundle(pinned, b.data, ["ASY00"], context=["ASY01"], **args)[0]
    exact = predict_bundle(pinned, b.data, ["ASY00"], context=["ASY01@86400.0", "ASY01@43200.0"], **args)[0]
    assert {g.bar_seconds for g in symbols.groups if g.prediction is not None} == {DAY, HALF}
    assert all(g.prediction.forecast.n_context_pooled == 1 for g in symbols.groups)
    assert symbols.to_dict(include_distribution=True) == exact.to_dict(include_distribution=True)


# ----------------------------------------------------------------------------------------------------- routing
def test_native_rule_routes_only_exact_supported_query_cells(w, tmp_path, monkeypatch):
    path = tmp_path / "native.json"
    B.make_bundle([w.d_arts, w.h_art], path, rule=B.COARSEST_NATIVE_RULE, routing=WIDE)
    calls = []
    original = api.predict

    def watch(artifacts, *args, queries, **kwargs):
        bar = artifacts[0].art.scope["supported"][0]["target_bar_seconds"]
        calls.append((bar, [(q.d, q.h) for q in queries]))
        return original(artifacts, *args, queries=queries, **kwargs)

    monkeypatch.setattr(api, "predict", watch)
    data = {DAY: w.day, HALF: w.half}
    rows = B.predict_bundle(path, data, ["ASY00"], asof=ASOF, issued_at=ISSUED,
                            horizon_seconds=[DAY, HALF, DAY, 2 * DAY], device="cpu")
    assert calls == [(HALF, [(0, 1)]), (DAY, [(0, 1)])]
    assert [[g.bar_seconds for g in r.contributors] for r in rows] == [[DAY], [HALF], [DAY], []]
    assert rows[3].status == "UNSUPPORTED_SCOPE" and rows[3].fields["reason"] == "dh"
    assert rows[0].pool_record()["pool_rule"] == B.COARSEST_NATIVE_RULE
    for row, artifacts, store, bar in ((rows[0], w.d_arts, w.day, DAY), (rows[1], w.h_art, w.half, HALF)):
        native = original(artifacts, store, [f"ASY00@{float(bar)}"], None, asof=ASOF, issued_at=ISSUED,
                          queries=[Query(0, 1)], device="cpu")[0]
        assert row.numbers == native.numbers
        assert row.weights == native.forecast.weights


def test_routing_decides_which_member_is_asked(w, b, monkeypatch):
    asked = []
    real = api.predict

    def spy(artifacts, store, targets, context, **kw):
        asked.append((targets[0].rpartition("@")[2], [(int(q.d), int(q.h)) for q in kw["queries"]]))
        return real(artifacts, store, targets, context, **kw)

    monkeypatch.setattr(api, "predict", spy)
    # lim: the 12-hour member answers 12 h .. 1 day, the daily member 3 days only
    hs = [HALF, DAY, 3 * DAY, 6 * DAY]
    # This test deliberately changes the number of query columns between equivalent requests.
    rows = _bundle(b, "lim", horizon_seconds=hs, issued_at=ISSUED, stable_cpu=True)
    assert sorted(asked) == [("43200.0", [(0, 1), (0, 2)]), ("86400.0", [(0, 3)])]
    assert [r.status for r in rows] == ["OK", "OK", "OK", "UNSUPPORTED_SCOPE"] and [r.horizon_seconds for r in rows] == hs
    for r in rows:
        assert [g.bar_seconds for g in r.groups] == [HALF, DAY] and [g.group for g in r.groups] == [0, 1]
        assert api.POOL_GROUP_SKIPPED not in r.warnings              # a routed-out member is the design, not a failure
    monkeypatch.undo()
    half_rows = predict(w.h_art, w.half, ["ASY00@43200.0"], None, asof=ASOF, queries=[Query(0, 1), Query(0, 2)], device="cpu",
                        issued_at=ISSUED, stable_cpu=True)
    day_row = predict(w.d_arts, w.day, ["ASY00@86400.0"], None, asof=ASOF, queries=[Query(0, 3)], device="cpu",
                      issued_at=ISSUED, stable_cpu=True)[0]
    for r, ref in zip(rows[:2], half_rows):                          # 12 h and 1 day: the 12-hour member alone
        assert r.numbers == ref.numbers and r.weights == ref.forecast.weights and r.disagreement is None
        assert [(g.contributed, g.skip, g.status, g.reason) for g in r.groups] == [
            (True, None, "OK", None), (False, B.SKIP_ROUTING, "UNSUPPORTED_SCOPE", B.SKIP_ROUTING)]
        assert r.groups[1].prediction is None and r.to_forecast().target_stream == "ASY00@43200.0"
    r = rows[2]                                                      # 3 days: the daily member alone, although the
    assert r.numbers == day_row.numbers and r.weights == day_row.forecast.weights      # 12-hour member serves (0, 6)
    assert [(g.contributed, g.skip) for g in r.groups] == [(False, B.SKIP_ROUTING), (True, None)]
    assert r.to_forecast().target_stream == "ASY00@86400.0" and (r.to_forecast().d, r.to_forecast().h) == (0, 3)
    r = rows[3]                                                      # 6 days: nobody is routed -> no number, nobody asked
    _blank(r, "UNSUPPORTED_SCOPE", b.ids.lim)
    assert r.fields["reason"] == B.SKIP_ROUTING and all(g.skip == B.SKIP_ROUTING and g.prediction is None for g in r.groups)
    assert r.fields["issued_at"] == ISSUED and r.fields["issued_mode"] == "retrospective" and r.fields["asof"] == ASOF
    # default routing: 12 hours is below the daily member's range -> it is not asked (wide routing: skipped by the pool)
    d = _bundle(b, "both", horizon_seconds=[HALF], issued_at=ISSUED, stable_cpu=True)[0]
    assert d.numbers == half_rows[0].numbers and [g.skip for g in d.groups] == [None, B.SKIP_ROUTING]
    assert d.warnings == half_rows[0].warnings and d.extra_warnings == half_rows[0].extra_warnings
    # the same query through every routing gives the same union when the same members answer
    x = _bundle(b, "both", issued_at=ISSUED, stable_cpu=True)[0]
    y = _bundle(b, "wide", issued_at=ISSUED, stable_cpu=True)[0]
    assert x.weights == y.weights and x.numbers == y.numbers and x.model_id != y.model_id
    assert x.to_forecast().forecast_id != y.to_forecast().forecast_id


# ----------------------------------------------------------------------------------------------------- ledger
class Clock:
    def __init__(self, now):
        self.now = int(now)

    def __call__(self):
        return self.now


def _realised(store, sid, asof_ns, d, h):
    sd = store.data(sid)
    k = int(np.searchsorted(sd.available, asof_ns, side="right")) - 1
    return float(np.log(sd.ohlcv[k + d + h, 3]) - np.log(sd.ohlcv[k + d, 3]))


def test_bundle_rows_issue_and_settle_in_the_ledger_and_are_scored(w, b, tmp_path):
    clock = Clock(iso_to_ns("2016-02-01T00:00:00+00:00"))
    rows = _bundle(b, "both", targets=["ASY00", "ASY02", "ASY01", "NOPE"], horizon_seconds=[DAY, 3 * DAY], issued_at=ISSUED)
    ok = [r for r in rows if r.status == "OK"]
    assert len(ok) == 6 and [len(r.contributors) for r in ok] == [2, 2, 2, 2, 1, 1]
    day_only = _bundle(b, "lim", horizon_seconds=[3 * DAY], issued_at=ISSUED)[0]          # settles on the daily stream
    member = predict(w.h_art, w.half, ["ASY00@43200.0"], None, asof=ASOF, queries=[Query(0, 2)], device="cpu",
                     issued_at=ISSUED)[0]
    with Ledger(tmp_path / "ledger.sqlite", clock=clock) as led:
        ids = [led.issue(r) for r in ok]                          # keyed rows (1.1): the reference is the key
        assert ids == [r.to_forecast().forecast_key for r in ok] and len(set(ids)) == 6
        assert all(led.forecast(r.to_forecast().forecast_id).ref == i for r, i in zip(ok, ids))
        got = led.forecast(ids[0])
        assert got.forecast == ok[0].to_forecast() and got.forecast.model_id == b.ids.both
        assert got.issued_mode == "retrospective" and list(got.extra_warnings) == ok[0].extra_warnings
        # refusals: another distribution under a recorded key, a row without numbers, a bare pool row (no canonical
        # record); the same row again is not a refusal: it writes nothing
        assert led.issue(ok[0]) == ids[0] and led.forecast(ids[0]) == got
        with pytest.raises(IssueRejected) as e:
            led.issue(dataclasses.replace(ok[0].to_forecast(), scale=[2 * x for x in ok[0].scale]),
                      issued_mode="retrospective")
        assert e.value.reason == "forecast_key_conflict"
        with pytest.raises(IssueRejected) as e:
            led.issue(rows[-1])
        assert e.value.reason == "status_not_ok"
        with pytest.raises(IssueRejected) as e:
            led.issue(predict_pool(b.groups, ["ASY00"], asof=ASOF, horizon_seconds=[DAY], device="cpu", issued_at=ISSUED)[0])
        assert e.value.reason == "invalid_forecast"
        # a member forecast and another bundle's row share the ledger
        assert led.issue(member) == member.forecast.forecast_key and \
            led.issue(day_only) == day_only.to_forecast().forecast_key
        assert len(led.pending()) == 8
        # settlement: by bar identity on the record's stream, from the store of that bar size
        res = led.settle_due(w.half)
        assert sorted(res["settled"]) == sorted(ids + [member.forecast.forecast_key]) and res["rejected"] == {}
        assert res["no_evidence"] == [day_only.to_forecast().forecast_key] and res["not_due"] == []
        assert led.settle_due(w.day)["settled"] == [day_only.to_forecast().forecast_key] and led.pending() == []
        ys = {}
        for r in ok + [day_only]:
            rec = r.to_forecast()
            o = led.outcome(rec.forecast_id)
            store = w.half if rec.target_stream.endswith("@43200.0") else w.day
            ys[rec.forecast_id] = _realised(store, rec.target_stream, rec.asof, rec.d, rec.h)
            assert o.realized_log_return == pytest.approx(ys[rec.forecast_id], rel=1e-12, abs=1e-15)
            assert o.ref_bar_close == rec.reference_time and o.ref_close == pytest.approx(rec.reference_price, rel=1e-9)
            assert o.bar_seconds == float(rec.target_stream.rpartition("@")[2])
            assert o.exit_bar_close - o.entry_bar_close == int(rec.horizon_nominal_seconds * 1e9)    # the pooled interval
        # the same outcome as the member forecast of the same stream and cell (ASY00, 1 day = (0, 2) at 12 hours)
        assert led.outcome(ids[0]).truth() == led.outcome(member.forecast.forecast_id).truth()
        ordinary = led.metrics(model_id=b.ids.both)
        assert ordinary["classes"][CLASS_RETRO]["overall"]["n"] == 2
        assert ordinary["event_alignment"] == {"counts": {"UNVERIFIED": 4, "LEGACY_UNVERIFIED": 0},
                                                "included_as_finest_settlement_proxy": False}
        assert got.pool["event_alignment"] == "UNVERIFIED"
        assert {(member["event"]["target_stream"], member["event"]["d"], member["event"]["h"])
                for member in got.pool["members"] if member["contributed"]} == {
                    ("ASY00@43200.0", 0, 2), ("ASY00@86400.0", 0, 1)}
        # The explicit diagnostic scores the issued mixture against the finest settlement member.
        m = led.metrics(model_id=b.ids.both, include_unverified_pool=True)
        assert m["event_alignment"]["included_as_finest_settlement_proxy"]
        assert m["model_id"] == b.ids.both and m["counts"]["issued"] == {"live": 0, "retrospective": 6}
        cell = m["classes"][CLASS_RETRO]["overall"]
        crps = [_crps((r.weights, r.loc, r.scale), ys[r.to_forecast().forecast_id]) for r in ok]
        pit = [B.pooled_pit(r, ys[r.to_forecast().forecast_id]) for r in ok]
        assert cell["n"] == 6 and cell["crps"] == pytest.approx(np.mean(crps), rel=1e-12)
        np.testing.assert_allclose(np.sort(cell["pit"]), np.sort(pit), rtol=1e-12)
        assert m["classes"]["live"]["overall"]["n"] == 0
        assert sorted((c["d"], c["h"], c["n"]) for c in m["classes"][CLASS_RETRO]["by_dh"]) == [(0, 2, 3), (0, 6, 3)]
        assert B.dispersion_diagnostics(cell["pit"])["n"] == 6
        # ... and for a two-member row that score is the member mean minus the disagreement term
        for r in ok[:4]:
            y = ys[r.to_forecast().forecast_id]
            members = np.mean([_crps(_mix(g.prediction.forecast), y) for g in r.contributors])
            assert _crps((r.weights, r.loc, r.scale), y) == pytest.approx(members - r.disagreement["pool_gain_crps"], abs=1e-13)
        # the filter separates what shares the ledger; no filter = every row, as before
        assert led.metrics(model_id=member.forecast.model_id)["classes"][CLASS_RETRO]["overall"]["n"] == 1
        assert led.metrics(model_id=b.ids.lim)["classes"][CLASS_RETRO]["overall"]["n"] == 1
        full = led.metrics()
        assert full["classes"][CLASS_RETRO]["overall"]["n"] == 4 and "model_id" not in full
        assert led.metrics(include_unverified_pool=True)["classes"][CLASS_RETRO]["overall"]["n"] == 8
        cells = led.settled_rows(evidence=CLASS_RETRO, model_id=b.ids.both)
        assert sorted(cells) == [(0, 2), (0, 6)] and set(cells[(0, 2)]["model_id"]) == {b.ids.both}
        assert sum(len(c["y"]) for c in led.settled_rows(evidence=CLASS_RETRO).values()) == 4
        np.testing.assert_allclose(np.sort(np.concatenate([c["crps"] for c in cells.values()])), np.sort(crps[-2:]), rtol=1e-12)
    # a live issue (no issued_at): the record carries the pool's issue time to the nanosecond
    live = _bundle(b, "both")[0]
    assert live.issued_mode == "live" and live.to_prediction().issued_mode == "live"
    assert B._iso(live.to_forecast().issued_at) == live.fields["issued_at"]
    with Ledger(tmp_path / "live.sqlite") as led:
        assert led.issue(live) == live.to_forecast().forecast_key == live.fields["forecast_key"]
        assert live.to_forecast().forecast_id == live.fields["forecast_id"]
        assert led.forecast(live.fields["forecast_id"]).forecast == live.to_forecast()


# ----------------------------------------------------------------------------------------------------- CLI
def test_cli_make_bundle_and_bundle(w, tmp_path, capsys):
    mod = _script()
    man, out = tmp_path / "cli.rmf", tmp_path / "rows.json"
    make = ["make-bundle", "--member", *map(str, w.d_arts), "--member", str(w.h_art)]
    assert mod.run(make + ["--out", str(man)]) == 0
    text = capsys.readouterr().out
    bid = load_bundle(man).bundle_id
    assert bid in text and "member 43200s" in text and "seeds 2" in text
    assert mod.run(make + ["--out", str(man)]) == 2                                            # never overwritten
    assert mod.run(make + ["--out", str(tmp_path / "r.rmf"), "--route", "86400=86400:86400", "--variant", "X"]) == 0
    routed = load_bundle(tmp_path / "r.rmf")
    assert routed.bundle_id != bid and routed.variant == "X" and routed.members[1].h_max_seconds == DAY
    assert mod.run(make + ["--out", str(tmp_path / "bad.rmf"), "--route", "3600=1:2"]) == 2    # no such member
    capsys.readouterr()
    base = ["bundle", "--bundle", str(man), "--store", f"86400={w.root / 'day'}", "--store", f"43200={w.root / 'half'}",
            "--targets", "ASY00", "ASY01@86400.0", "NOPE", "--horizon-seconds", "86400", "43200", "--threshold-bps", "50",
            "--device", "cpu"]
    rc = mod.run(base + ["--asof", ASOF, "--json", str(out), "--include-distribution"])
    text = capsys.readouterr().out
    assert rc == 0 and "E[ret]" in text and "skip(routing)" in text and "UNKNOWN_TARGET" in text and "disagreement" in text
    rows = json.loads(out.read_text(encoding="utf-8"))
    assert [(r["target"], r["horizon_seconds"], r["status"]) for r in rows] == [
        ("ASY00", DAY, "OK"), ("ASY00", HALF, "OK"), ("ASY01", DAY, "OK"), ("ASY01", HALF, "OK"),
        ("NOPE", DAY, "UNKNOWN_TARGET"), ("NOPE", HALF, "UNKNOWN_TARGET")]
    assert all(r["model_id"] == r["bundle_id"] == bid for r in rows)
    assert rows[0]["disagreement"]["mean"] > 0 and rows[1]["disagreement"] is None and len(rows[0]["pool_model_ids"]) == 2
    assert rows[0]["target_stream"] == "ASY00@43200.0" and (rows[0]["d"], rows[0]["h"]) == (0, 2)
    api_row = predict_bundle(man, {DAY: w.root / "day", HALF: w.root / "half"}, ["ASY00"], asof=ASOF, horizon_seconds=[DAY],
                             threshold_bps=50.0, device="cpu")[0]
    assert rows[0]["p_up"] == pytest.approx(api_row.numbers["p_up"], rel=1e-6)                 # batch of 3 targets vs 1
    assert rows[0]["disagreement"]["mean"] == pytest.approx(api_row.disagreement["mean"], rel=1e-4)
    assert rows[0]["forecast_id"] == api_row.to_forecast().forecast_id
    assert mod.run(base + ["--asof", "latest"]) == 0
    capsys.readouterr()
    # request errors
    assert mod.run(base + ["--asof", ASOF, "--json", str(out)]) == 2                           # never overwritten
    assert mod.run(base[:5] + base[7:] + ["--asof", ASOF]) == 2                                # a member without a store
    assert mod.run(["bundle", "--bundle", str(man), "--targets", "ASY00"]) == 2
    capsys.readouterr()
    assert mod.run(["bundle", "--bundle", str(man), "--inspect"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["ok"] and info["manifest"]["bundle_id"] == bid
    # the other commands are unchanged
    assert mod.run(["inspect", "--artifact", str(w.h_art)]) == 0
    assert json.loads(capsys.readouterr().out)["supported"][0]["target_bar_seconds"] == HALF
