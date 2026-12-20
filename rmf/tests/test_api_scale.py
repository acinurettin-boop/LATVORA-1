"""Inference at any N (rmf/api.py): the vectorised derived numbers against the scalar reference
``api._numbers`` (bit-equal), target chunking against the single batch, the ``SCALE_CLAMPED`` / ``CONTEXT_TRUNCATED``
warnings, per-group horizon routing of ``predict_pool`` and the single-call ``predict_bundle``.  Synthetic panels; CPU;
tiny nets."""
from __future__ import annotations

import json

import numpy as np
import pytest

from rmf import api, bundle, trainer
from rmf import dist as D
from rmf.api import ApiError, Query, _numbers, numbers_row_dict, numbers_rows, predict, predict_pool, quantile_rows
from rmf.bars import validate_bars
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import make_async_bars
from test_latvora_v2 import DAY, PILOT_V2, WEIGHTS, _train_cfg

ASOF = "2015-11-20T00:00:00+00:00"
QS = [Query(0, 1), Query(1, 1, threshold_bps=50.0), Query(0, 3, confidence=0.5), Query(0, 2), Query(0, 1, confidence=0.95)]
N_INST = 12


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("api_scale")
    bars, inst = make_async_bars(N_INST, 340, DAY, 7)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    store = Store.build(bars, MetaTable.from_dict(inst), name="api_scale")
    arts = {}
    # "rel" and "cap" read the context arrays (the context cap S3 bounds them): the pilot network, asked for explicitly;
    # the SELF members are the release network
    for name, kw in (("rel", {"shape": PILOT_V2}), ("self", {"mode": "self"}), ("self23", {"mode": "self", "train__seed": 23}),
                     ("clamp", {"mode": "self", "net__sigma_term_clip": 1e-4}),
                     ("cap", {"shape": PILOT_V2, "data__context_max": 2})):
        rep = trainer.train(_train_cfg(epochs=1, **kw), root / name, device="cpu", weights=WEIGHTS, store=store)
        arts[name] = root / name / "model.rmf"
        arts[name + "_report"] = rep
    return root, store, inst["truth"], arts


def _rows(preds):
    out = []
    for p in preds:
        d = p.to_dict(include_distribution=True)
        d["extra"] = list(p.extra_warnings)
        out.append(d)
    return out


# ------------------------------------------------------------------------------------------- vectorised numbers
@pytest.mark.parametrize("K", [1, 3, 4, 9, 12, 17])
def test_numbers_rows_are_bit_equal_to_the_scalar_reference(K):
    rng = np.random.default_rng(K)
    n = 300
    w = rng.dirichlet(np.ones(K), size=n)
    w[::7] = np.eye(K)[rng.integers(0, K, size=w[::7].shape[0])]            # degenerate weights (log of 0 -> floor)
    loc = 0.01 * rng.standard_normal((n, K))
    scl = 0.02 * np.exp(rng.standard_normal((n, K)))
    conf = rng.choice([0.5, 0.8, 0.9, 0.99], size=n)
    thr = np.where(rng.random(n) < 0.5, np.nan, 100.0 * rng.standard_normal(n))
    lw = np.log(np.maximum(w, 1e-300))
    rows = numbers_rows(lw, loc, scl, conf, thr)
    qs = [Query(0, 1, threshold_bps=None if np.isnan(thr[i]) else float(thr[i]), confidence=float(conf[i])) for i in range(n)]
    want = [_numbers(lw[i], loc[i], scl[i], qs[i]) for i in range(n)]                  # the scalar reference, row by row
    for i in range(n):
        assert numbers_row_dict(rows, i, qs[i]) == want[i]                             # every float: the same bits
    assert api.numbers_dicts(rows, qs) == want                                         # ... and what predict builds


def test_quantile_rows_equal_the_bisection_of_dist_row_by_row():
    rng = np.random.default_rng(3)
    n, K = 200, 5
    lw = rng.standard_normal((n, K))                                       # unnormalised log weights
    mu, sg = rng.standard_normal((n, K)), np.exp(rng.standard_normal((n, K)))
    p = rng.uniform(0.001, 0.999, size=(n, 3))
    got = quantile_rows(lw, mu, sg, p)
    for i in range(n):
        want = D.gmm_quantile_np(lw[i][None, :], mu[i][None, :], sg[i][None, :], p[i])[0]
        np.testing.assert_array_equal(got[i], want)
    with pytest.raises(ValueError):
        quantile_rows(lw, mu, sg, np.ones((n, 1)))
    assert numbers_rows(np.zeros((0, K)), np.zeros((0, K)), np.ones((0, K)), 0.8)["q_med"].shape == (0,)


# ------------------------------------------------------------------------------------------- target chunking
@pytest.mark.parametrize("name", ["self", "rel"])
def test_chunked_predict_equals_the_single_batch(world, name):
    root, store, truth, arts = world
    sids = list(truth["sids"])
    targets = sids + [sids[3], "NOPE:X:USD@86400.0", sids[0]]              # duplicates and an unknown target
    qs = QS + [Query(0, 99), {"d": 0, "h": 1, "event": "touch"}]          # an out-of-scope cell and a malformed query
    kw = dict(asof=ASOF, queries=qs, device="cpu", issued_at=ASOF, stable_cpu=True)
    one = _rows(predict(arts[name], store, targets, None, **kw))          # 15 targets <= budget.target_chunk: one batch
    assert len(one) == len(targets) * len(qs) and sum(r["status"] == "OK" for r in one) >= 3 * len(sids)
    for chunk in (1, 5, 11, 10_000):
        got = _rows(predict(arts[name], store, targets, None, target_chunk=chunk, **kw))
        assert [(r["target_stream"], r["d"], r["h"], r["status"], r["warnings"]) for r in got] == \
               [(r["target_stream"], r["d"], r["h"], r["status"], r["warnings"]) for r in one]
        # every row -- identity, status, warnings, mixture, numbers -- is the single batch's row, bit for bit
        assert json.dumps(got, sort_keys=True) == json.dumps(one, sort_keys=True)
    for bad in (0, -3, 2.5, True):
        with pytest.raises(ApiError, match="target_chunk"):
            predict(arts[name], store, sids[:1], None, target_chunk=bad, **kw)
    assert api.default_target_chunk() == 256
    # The legacy FP32 path remains unchanged and fast. Its batch-dependent GEMM
    # roundoff is tiny, but ledger-grade bit reproducibility uses stable_cpu.
    fast_kw = {k: v for k, v in kw.items() if k != "stable_cpu"}
    legacy = _rows(predict(arts[name], store, targets, None, target_chunk=1, **fast_kw))
    assert [x["status"] for x in legacy] == [x["status"] for x in one]
    for fixed, quick in zip(one, legacy):
        if fixed["status"] != "OK":
            continue
        # A precision choice is not new market information and must not create
        # a second evidence identity in the immutable forecast ledger.
        assert fixed["forecast_key"] == quick["forecast_key"]
        for field in ("weights", "loc", "scale"):
            np.testing.assert_allclose(fixed["distribution"][field], quick["distribution"][field],
                                       rtol=1e-5, atol=1e-7)
    with pytest.raises(ApiError, match="stable_cpu must be bool"):
        predict(arts[name], store, targets[:1], None, stable_cpu=1, **fast_kw)


def test_numbers_of_predict_are_the_scalar_reference_of_its_mixture(world):
    root, store, truth, arts = world
    preds = predict([arts["self"], arts["self23"]], store, truth["sids"], None, asof=ASOF, queries=QS, device="cpu")
    n = 0
    for p, q in zip(preds, QS * len(truth["sids"])):
        if p.status != "OK":
            continue
        f = p.forecast
        w, loc, scl = np.asarray(f.weights), np.asarray(f.loc), np.asarray(f.scale)
        assert p.numbers == _numbers(np.log(np.maximum(w, 1e-300)), loc, scl, q)
        f.validate()
        n += 1
    assert n >= 3 * len(truth["sids"])


# ------------------------------------------------------------------------------------------- warnings
def test_scale_clamped_warning_and_the_saturation_report(world):
    root, store, truth, arts = world
    sids = truth["sids"][:4]
    ok = predict(arts["self"], store, sids, None, asof=ASOF, queries=QS[:2], device="cpu")
    assert all(api.SCALE_CLAMPED not in p.warnings for p in ok)
    # net.sigma_term_clip = 1e-4: after one epoch the scale term sits at the clamp on (nearly) every row
    cl = predict(arts["clamp"], store, sids, None, asof=ASOF, queries=QS[:2], device="cpu")
    flagged = [p for p in cl if p.status == "OK" and api.SCALE_CLAMPED in p.extra_warnings]
    assert flagged and all(api.SCALE_CLAMPED not in p.forecast.warnings for p in cl)     # outside the canonical list
    assert all(p.status == "OK" for p in flagged) and json.dumps(flagged[0].to_dict())
    # an ensemble flags a row when any member is at the clamp
    ens = predict([arts["clamp"], arts["self"]], store, sids, None, asof=ASOF, queries=QS[:2], device="cpu")
    assert [api.SCALE_CLAMPED in p.warnings for p in ens] == [api.SCALE_CLAMPED in p.warnings for p in cl]
    # training.json: per (d, h) cell the fraction of selection rows at the clamp
    sat = arts["clamp_report"]["scale_saturation"]
    on_disk = json.loads((root / "clamp" / "training.json").read_text(encoding="utf-8"))["scale_saturation"]
    assert sat == on_disk and sat["clip"] == 1e-4 and set(sat["per_dh"]) == {"0,1", "0,3", "1,1"}
    counts = arts["clamp_report"]["selection"]["counts"]
    for key, cell in sat["per_dh"].items():
        assert cell["rows"] == counts[key] and 0 <= cell["clamped"] <= cell["rows"]
        assert cell["fraction"] == pytest.approx(cell["clamped"] / cell["rows"])
    assert sat["fraction"] > 0.5 and sat["rows"] == sum(counts.values())
    free = arts["self_report"]["scale_saturation"]
    assert free["clip"] == 1.0 and free["fraction"] == 0.0 and free["clamped"] == 0


def test_context_truncated_warning_follows_the_batch_flag(world, monkeypatch):
    root, store, truth, arts = world
    sids = truth["sids"][:3]
    base = predict(arts["rel"], store, sids, None, asof=ASOF, queries=QS[:1], device="cpu")
    assert all("CONTEXT_TRUNCATED" not in p.warnings for p in base)        # no cap configured: the batch has no flag
    real = api.build_batch

    def flagged(*a, **k):
        b = real(*a, **k)
        b["ctx_truncated"] = np.array([s == sids[1] for s in b["target_sid"]])
        return b

    monkeypatch.setattr(api, "build_batch", flagged)
    got = predict(arts["rel"], store, sids, None, asof=ASOF, queries=QS[:1], device="cpu")
    assert ["CONTEXT_TRUNCATED" in p.forecast.warnings for p in got] == [False, True, False]   # a canonical warning
    assert all(p.status == "OK" for p in got) and [p.numbers for p in got] == [p.numbers for p in base]


def test_context_cap_of_the_sampler_reaches_the_api(world):
    """``data.context_max = 2`` on a universe of 12 streams: every row's context is cut -> CONTEXT_TRUNCATED; with a
    context that fits there is no cut and no warning; the rows do not depend on the chunk."""
    root, store, truth, arts = world
    sids = list(truth["sids"])
    kw = dict(asof=ASOF, queries=QS[:2], device="cpu", issued_at=ASOF, stable_cpu=True)
    cut = predict(arts["cap"], store, sids, None, **kw)
    ok = [p for p in cut if p.status == "OK"]
    assert len(ok) >= 12 and all("CONTEXT_TRUNCATED" in p.forecast.warnings for p in ok)
    assert all(p.forecast.n_context_pooled <= 2 for p in ok) and len({p.forecast.selection_hash for p in ok}) > 1
    fits = predict(arts["cap"], store, sids, sids[:2], **kw)
    assert all("CONTEXT_TRUNCATED" not in p.warnings for p in fits) and any(p.status == "OK" for p in fits)
    assert json.dumps(_rows(predict(arts["cap"], store, sids, None, target_chunk=5, **kw)), sort_keys=True) == \
        json.dumps(_rows(cut), sort_keys=True)


# ------------------------------------------------------------------------------------------- pool routing
def test_predict_pool_routes_groups_by_horizon(world):
    root, store, truth, arts = world
    inst = [s.split("@")[0] for s in truth["sids"][:2]]
    hs = [DAY, 3 * DAY, 50 * DAY]
    kw = dict(asof=ASOF, horizon_seconds=hs, device="cpu", issued_at=ASOF, stable_cpu=True)
    g_a, g_b = (arts["self"], store, []), (arts["self23"], store, [])
    both = predict_pool([g_a, g_b], inst, **kw)
    only_a = predict_pool([g_a], inst, **kw)
    # group b answers horizons of at most one day; group a everything up to three days
    routed = predict_pool([g_a + ((DAY, 3 * DAY),), g_b + ((0.0, DAY),)], inst, **kw)
    assert len(routed) == len(both) == len(inst) * len(hs)
    for i, (r, b2, a1) in enumerate(zip(routed, both, only_a)):
        hsec = hs[i % len(hs)]
        skips = {g.group: g.skip for g in r.groups}
        assert [g.group for g in r.groups] == [0, 1]
        if hsec == DAY:                                       # both routed: the row of the unrouted pool
            assert r.to_dict(True) == b2.to_dict(True) and skips == {0: None, 1: None}
        elif hsec == 3 * DAY:                                 # b routed out: the row of a pool of a alone, no skip warning
            assert skips == {0: None, 1: api.SKIP_ROUTING} and r.status == "OK"
            assert api.POOL_GROUP_SKIPPED not in r.warnings
            want, got = a1.to_dict(True), r.to_dict(True)
            assert got.pop("pool_groups")[1]["reason"] == api.SKIP_ROUTING and want.pop("pool_groups")
            assert got == want
            assert r.groups[1].prediction is None and r.groups[1].status == "UNSUPPORTED_SCOPE"
        else:                                                 # nobody routed
            assert r.status == "UNSUPPORTED_SCOPE" and r.fields["reason"] == api.SKIP_ROUTING and r.numbers is None
            assert skips == {0: api.SKIP_ROUTING, 1: api.SKIP_ROUTING} and r.fields["model_id"] is None
    # an unrouted group that cannot serve the horizon is still a skipped group (unchanged)
    assert api.POOL_GROUP_SKIPPED not in both[0].warnings and both[2].status == "UNSUPPORTED_SCOPE"
    for bad in ((3.0,), (5.0, 1.0), ("a", "b"), (-1.0, 2.0)):
        with pytest.raises(ApiError, match="routing"):
            predict_pool([g_a + (bad,)], inst, **kw)
    # scope_mode is handed to every group's predict
    with pytest.raises(ApiError, match="scope_mode"):
        predict_pool([g_a], inst, scope_mode="nonsense", **kw)


def test_predict_bundle_is_one_pool_call_and_passes_sources(world, monkeypatch):
    root, store, truth, arts = world
    path = root / "bundle.rmf"
    bundle.make_bundle([[str(arts["self"]), str(arts["self23"])]], path,
                       routing=[{"bar_seconds": DAY, "h_min_seconds": DAY, "h_max_seconds": DAY}])
    calls = []
    real = api.predict_pool

    def spy(groups, targets, **kw):
        calls.append((len(groups), [g[3] for g in groups], kw.get("sources"), list(kw["horizon_seconds"])))
        return real(groups, targets, **kw)

    monkeypatch.setattr(api, "predict_pool", spy)
    inst = [truth["sids"][0].split("@")[0]]
    src = {900.0: store}                                       # not a ladder artifact: handed on, read by nobody
    rows = bundle.predict_bundle(path, {DAY: store}, inst, asof=ASOF, horizon_seconds=[DAY, 3 * DAY, DAY],
                                 device="cpu", context=[], sources=src, stable_cpu=True)
    assert calls == [(1, [(DAY, DAY)], src, [DAY, 3 * DAY, DAY])]
    assert [r.status for r in rows] == ["OK", "UNSUPPORTED_SCOPE", "OK"]
    assert rows[1].fields["reason"] == bundle.SKIP_ROUTING and rows[1].groups[0].skip == bundle.SKIP_ROUTING
    assert all(api.POOL_GROUP_SKIPPED not in r.warnings for r in rows)
    # the member's seeds in the manifest's (sorted) order: the union mixture has the same component order
    direct = api.predict(list(bundle.load_bundle(path).members[0].paths), store, [truth["sids"][0]], [], asof=ASOF,
                         queries=[Query(0, 1)], device="cpu", stable_cpu=True)
    assert rows[0].numbers == direct[0].numbers == rows[2].numbers


def test_stable_cpu_does_not_mutate_a_caller_owned_member(world):
    _, store, truth, arts = world
    member = api.load_member(arts["self"], api.resolve_device("cpu"))
    original_dtype = next(member.net.parameters()).dtype
    sid = truth["sids"][0]
    opts = dict(asof=ASOF, queries=[Query(0, 1)], device="cpu", issued_at=ASOF)
    stable = predict(member, store, [sid], None, stable_cpu=True, **opts)
    assert next(member.net.parameters()).dtype == original_dtype
    legacy = predict(member, store, [sid], None, **opts)
    assert stable[0].status == legacy[0].status == "OK"
    assert stable[0].forecast.forecast_key == legacy[0].forecast.forecast_key
    assert next(member.net.parameters()).dtype == original_dtype


def test_ledger_rejects_two_precisions_of_the_same_evidence(world, tmp_path):
    from rmf.ledger import ForecastKeyConflict, Ledger

    _, store, truth, arts = world
    opts = dict(asof=ASOF, queries=[Query(0, 1)], device="cpu", issued_at=ASOF)
    sids = list(truth["sids"])
    fast = predict(arts["self"], store, sids, None, stable_cpu=False, **opts)
    stable = predict(arts["self"], store, sids, None, stable_cpu=True, **opts)
    pairs = [(a, b) for a, b in zip(fast, stable) if a.status == b.status == "OK" and
             json.dumps(a.to_dict(include_distribution=True), sort_keys=True) !=
             json.dumps(b.to_dict(include_distribution=True), sort_keys=True)]
    assert pairs, "the independent FP32 and stable arithmetic should differ on at least one row"
    a, b = pairs[0]
    assert a.forecast.forecast_key == b.forecast.forecast_key
    with Ledger(tmp_path / "precision-ledger.sqlite") as ledger:
        ledger.issue(a)
        with pytest.raises(ForecastKeyConflict):
            ledger.issue(b)
