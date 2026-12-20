"""Prediction API and CLI (rmf/api.py; rmf/cli.py).  Synthetic panels; CPU; tiny nets."""
from __future__ import annotations

import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from rmf import api, cli, trainer
from rmf import dist as D
from rmf.api import ApiError, Query, predict
from rmf.bars import validate_bars
from rmf.config import iso_to_ns
from rmf.evaluate import write_records
from rmf.features import FeatureConfig, prepare
from rmf.forecast import ns_column
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import make_async_bars, make_synthetic_bars
from test_latvora_v2 import DAY, DAY_NS, PANEL, PILOT_V2, SPLIT, WEIGHTS, _train_cfg

ASOF = "2015-11-20T00:00:00+00:00"          # a venue-A close of the async panel (venue B closes at 12:00)
QS = [Query(0, 1), Query(1, 1, threshold_bps=50.0), Query(0, 3, confidence=0.5)]
# The world of this file is a RELATIONAL panel read through the context arrays (n_context_pooled, context order and
# selection, the context contract of another bar size): the pilot network of test_latvora_v2, asked for explicitly.  The
# release REL network reads its peers through the xs statistics instead; re-basing this world onto it (SELF trainer.train +
# relational.train_relational) and re-deriving the context numbers is open work (purge phase 2 report).
WORLD_SHAPE = PILOT_V2


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("api")
    bars, inst = make_async_bars(4, 340, DAY, 7)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    store = Store.build(bars, MetaTable.from_dict(inst), name="api")
    store.save(root / "store")
    arts = {}
    for name, kw in (("rel11", {}), ("rel23", {"train__seed": 23}), ("self", {"mode": "self"})):
        trainer.train(_train_cfg(epochs=1, shape=WORLD_SHAPE, **kw), root / name, device="cpu", weights=WEIGHTS, store=store)
        arts[name] = root / name / "model.rmf"
    return root, store, inst["truth"], arts


def _one(world, **kw):
    root, store, truth, arts = world
    args = dict(artifacts=arts["rel11"], store=store, targets=[truth["sids"][0]], context=None, asof=ASOF, queries=[Query(0, 1)],
                device="cpu")
    args.update(kw)
    return predict(args.pop("artifacts"), args.pop("store"), args.pop("targets"), args.pop("context"), **args)


# ----------------------------------------------------------------------------------------------------- happy path
def test_predict_returns_one_row_per_target_and_query_with_consistent_numbers(world):
    root, store, truth, arts = world
    sids = truth["sids"][:2]
    preds = predict(arts["rel11"], store, sids, None, asof=ASOF, queries=QS, device="cpu")
    assert [(p.forecast.target_stream, p.forecast.d, p.forecast.h) for p in preds] == [(s, q.d, q.h) for s in sids for q in QS]
    for p, q in zip(preds, QS * 2):
        f = p.forecast
        assert p.status == "OK" and f.asof == iso_to_ns(ASOF) and f.issued_at >= f.asof and p.issued_mode == "live"
        assert f.last_target_event_time <= f.asof and f.reference_time == f.last_target_event_time
        ps = store.data(f.target_stream)
        k = int(np.searchsorted(ps.available, f.asof, side="right") - 1)
        assert f.reference_price == pytest.approx(ps.ohlcv[k, 3]) and f.currency == "USD"
        assert f.return_start == ("close of bar k" if q.d == 0 else "close of bar k+1")
        assert f.horizon_nominal_seconds == DAY * q.h and f.n_context_pooled == 3
        n = p.numbers
        lw, loc, s = np.log(np.asarray(f.weights)), np.asarray(f.loc), np.asarray(f.scale)
        rng = np.random.default_rng(0)
        comp = rng.choice(len(loc), size=400_000, p=np.asarray(f.weights))
        r = loc[comp] + s[comp] * rng.standard_normal(400_000)                  # Monte Carlo from the SAME mixture
        assert n["expected_return_bps"] == pytest.approx(1e4 * np.expm1(r).mean(), abs=3.0)
        assert n["p_up"] == pytest.approx((r > 0).mean(), abs=5e-3) and n["p_up"] + n["p_down"] == pytest.approx(1.0)
        assert n["median_return_bps"] == pytest.approx(1e4 * np.expm1(np.median(r)), abs=3.0)
        iv = n["interval"]
        cover = ((1e4 * np.expm1(r) >= iv["lower_bps"]) & (1e4 * np.expm1(r) <= iv["upper_bps"])).mean()
        assert iv["confidence"] == q.confidence and cover == pytest.approx(q.confidence, abs=5e-3)
        assert iv["lower_bps"] < n["median_return_bps"] < iv["upper_bps"]
        assert n["return_std_bps"] == pytest.approx(1e4 * np.expm1(r).std(), rel=0.02)
        if q.threshold_bps is None:
            assert n["p_above_threshold"] is None
        else:
            assert n["p_above_threshold"] == pytest.approx((np.expm1(r) > q.threshold_bps / 1e4).mean(), abs=5e-3)
            assert n["p_above_threshold"] < n["p_up"]
        assert "UNVALIDATED_COMBINATION" in p.warnings and "NO_CONTEXT" not in p.warnings
        d = p.to_dict(include_distribution=True)
        assert d["distribution"]["type"] == "gmm_v1" and d["asof"] == ASOF and json.dumps(d)
        assert "distribution" not in p.to_dict()


def test_predict_equals_evaluate_records(world, tmp_path):
    root, store, truth, arts = world
    cfg = _train_cfg(epochs=1, shape=WORLD_SHAPE)
    prep = prepare(store, FeatureConfig.from_config(cfg))
    out = tmp_path / "rec.parquet"
    write_records([arts["rel11"], arts["rel23"]], None, None, start="2015-11-16T00:00:00+00:00",
                  end="2015-11-22T00:00:00+00:00", dh=None, out_parquet=out, system="D2-rel", variant="ens", seed=-1, fold="T",
                  panel=PANEL, device="cpu", prepared=prep)
    tab = pq.read_table(out)
    asof, tgt = ns_column(tab, "asof"), np.array(tab.column("target_stream").to_pylist(), dtype=object)
    d, h = tab.column("d").to_numpy(), tab.column("h").to_numpy()
    n = 0
    for t in np.unique(asof)[:6]:                               # close AND event-time anchors
        rows = np.flatnonzero(asof == t)
        sids = sorted(set(tgt[rows].tolist()))
        preds = predict([arts["rel11"], arts["rel23"]], store, sids, None, asof=int(t),
                        queries=[Query(0, 1), Query(0, 3), Query(1, 1)], device="cpu")
        for p in preds:
            f = p.forecast
            i = rows[(tgt[rows] == f.target_stream) & (d[rows] == f.d) & (h[rows] == f.h)]
            assert len(i) == 1 and p.status == tab.column("status")[int(i[0])].as_py() == "OK"
            for name in ("weights", "loc", "scale"):
                np.testing.assert_allclose(getattr(f, name), tab.column(name)[int(i[0])].as_py(), rtol=1e-5, atol=1e-9)
            assert f.model_id == tab.column("model_id")[int(i[0])].as_py()
            assert f.forecast_id == tab.column("forecast_id")[int(i[0])].as_py()
            n += 1
    assert n >= 12


def test_future_data_never_changes_a_forecast_and_a_store_directory_gives_the_same_result(world):
    root, store, truth, arts = world
    sid = truth["sids"][0]
    a = predict(arts["rel11"], store, [sid], None, asof=ASOF, queries=QS, device="cpu")
    b = predict(arts["rel11"], root / "store", [sid], None, asof=ASOF, queries=QS, device="cpu")
    bars, inst = make_async_bars(4, 340, DAY, 7)
    cut = iso_to_ns(ASOF)
    late = bars["available_at"] > cut
    bars.loc[late, ["open", "high", "low", "close"]] *= 1.37           # rewrite everything after the as-of
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    c = predict(arts["rel11"], Store.build(bars, MetaTable.from_dict(inst), name="api2"), [sid], None, asof=ASOF, queries=QS,
                device="cpu")
    for x, y, z in zip(a, b, c):
        for name in ("weights", "loc", "scale"):
            assert getattr(x.forecast, name) == getattr(y.forecast, name) == getattr(z.forecast, name)
        assert x.numbers == y.numbers == z.numbers


def test_context_order_does_not_matter_and_selected_context_is_the_only_context(world):
    root, store, truth, arts = world
    sids = truth["sids"]
    a = _one(world, context=[sids[1], sids[2], sids[3]])
    b = _one(world, context=[sids[3], sids[1], sids[2]])
    c = _one(world, context=None)
    assert a[0].forecast.loc == b[0].forecast.loc == c[0].forecast.loc and a[0].forecast.n_context_pooled == 3
    one = _one(world, context=[sids[1]])
    assert one[0].forecast.n_context_pooled == 1 and one[0].status == "OK"
    # the target itself (and nothing else) in the list: excluded as its own context
    own = _one(world, context=[sids[0]])
    assert own[0].forecast.n_context_pooled == 0 and "NO_CONTEXT" in own[0].warnings
    # targets are independent rows: a batch equals the single calls
    both = predict(arts["rel11"], store, [sids[0], sids[2]], None, asof=ASOF, queries=[Query(0, 1)], device="cpu")
    single = _one(world, targets=[sids[2]])
    np.testing.assert_allclose(both[1].forecast.loc, single[0].forecast.loc, rtol=1e-5, atol=1e-9)
    np.testing.assert_allclose(both[0].forecast.loc, c[0].forecast.loc, rtol=1e-5, atol=1e-9)


def test_no_context_request_and_self_model(world):
    root, store, truth, arts = world
    nc = _one(world, context=[])
    assert nc[0].status == "OK" and "NO_CONTEXT" in nc[0].warnings and nc[0].forecast.n_context_pooled == 0
    s1 = _one(world, artifacts=arts["self"])
    s2 = _one(world, artifacts=arts["self"], context=[truth["sids"][1]])
    s3 = _one(world, artifacts=arts["self"], context=[])
    assert s1[0].forecast.loc == s2[0].forecast.loc == s3[0].forecast.loc          # a self model never reads context
    assert s1[0].forecast.selection_method == "self" and "NO_CONTEXT" not in s1[0].warnings   # by design, no warning


def test_preloaded_member_cannot_change_inference_mode_under_the_same_id(world):
    member = api.load_members(world[3]["rel11"], api.resolve_device("cpu"))[0]
    assert _one(world, artifacts=member)[0].status == "OK"
    with member.net.mode_context("pooled"):
        with pytest.raises(api.ApiError, match="mode"):
            _one(world, artifacts=member)
    assert _one(world, artifacts=member)[0].status == "OK"


def test_ensemble_calibration_labels_are_per_grouping_rule(world):
    from rmf import calibration as C
    import copy
    _, store, truth, arts = world
    members = api.load_members([arts["rel11"], arts["rel23"]], api.resolve_device("cpu"))
    prep = prepare(store, FeatureConfig(**members[0].art.configs["feature"]))
    expected = []
    for m, kind, factor in zip(members, ("calendar","regime"), (.75,1.5)):
        g = C.row_groups(kind, prep, truth["sids"][:1], [iso_to_ns(ASOF)])[0]
        rec = m.art.calibration
        assert rec["method"] == "sigma_scale"
        sub = copy.deepcopy(rec)
        for knot in sub["knots"]:
            knot["scale"] = factor
        rec.update(group_by=kind, groups={g:sub})
        expected.extend(_one(world, artifacts=m)[0].forecast.scale)
    for order in (members, members[::-1]):
        actual = _one(world, artifacts=order)[0].forecast.scale
        np.testing.assert_array_equal(actual, expected)


def test_ensemble_is_the_equal_weight_union_of_its_members(world):
    root, store, truth, arts = world
    a, b = _one(world, artifacts=arts["rel11"])[0].forecast, _one(world, artifacts=arts["rel23"])[0].forecast
    e = _one(world, artifacts=[arts["rel11"], arts["rel23"]])[0]
    swapped = _one(world, artifacts=[arts["rel23"], arts["rel11"]])[0]
    a, b = sorted((a, b), key=lambda f: f.model_id)
    assert e.forecast.model_id == swapped.forecast.model_id
    for field in ("weights", "loc", "scale", "forecast_id"):
        assert getattr(e.forecast, field) == getattr(swapped.forecast, field)
    np.testing.assert_allclose(e.forecast.weights, [w / 2 for w in a.weights] + [w / 2 for w in b.weights], rtol=1e-9)
    np.testing.assert_allclose(e.forecast.loc, a.loc + b.loc, rtol=1e-12)
    assert e.forecast.model_id not in (a.model_id, b.model_id)
    with pytest.raises(ApiError):
        _one(world, artifacts=[arts["rel11"], arts["self"]])                         # incompatible members


# ----------------------------------------------------------------------------------------------------- statuses
def _assert_blank(p, status):
    assert p.status == status and p.numbers is None
    f = p.forecast
    assert f.weights is None and f.loc is None and f.scale is None
    d = p.to_dict(include_distribution=True)
    for k in ("expected_return_bps", "median_return_bps", "p_up", "p_down", "p_above_threshold", "interval", "return_std_bps",
              "reference_price"):
        assert d[k] is None
    assert "distribution" not in d and d["status"] == status and d["target_stream"] == f.target_stream and d["asof"]


def test_every_status_code_has_a_scenario_and_carries_no_number(world):
    root, store, truth, arts = world
    sid = truth["sids"][0]
    _assert_blank(_one(world, targets=["NOPE@86400.0"])[0], "UNKNOWN_TARGET")
    for bad in (Query(0, 0), Query(-1, 1), Query(0, 1, event="touch"), Query(0, 1, confidence=1.0),
                Query(0, 1, threshold_bps=float("nan")), Query(0, 1, threshold_bps=10**400),
                Query(0, 1, confidence=10**400)):
        _assert_blank(_one(world, queries=[bad])[0], "UNSUPPORTED_QUERY")
    _assert_blank(_one(world, queries=[Query(0, 1, clock="wall_time")])[0], "UNSUPPORTED_CLOCK")
    p = _one(world, queries=[Query(0, 7)])[0]
    _assert_blank(p, "UNSUPPORTED_SCOPE")
    assert p.reason == "dh" and p.supported_ref and p.to_dict()["reason"] == "dh"
    p = _one(world, history_bars=64)[0]
    _assert_blank(p, "UNSUPPORTED_SCOPE")
    assert p.reason == "history_bars"
    assert _one(world, history_bars=16)[0].status == "OK"                           # the trained window, given explicitly
    # the target is three bars old at this as-of (limit: 2 bars; the panel has no gaps, so no slack)
    late = max(int(store.data(x).available[-1]) for x in store.streams) + 3 * DAY_NS + 1
    _assert_blank(_one(world, asof=late)[0], "STALE_DATA")
    # ... the same age with a fresh store (another stream kept publishing): the target is the stale one
    bars, inst = make_async_bars(4, 340, DAY, 7)
    drop = (bars["instrument_id"] == "ASY00") & (bars["bar_close"] > iso_to_ns("2015-11-10T00:00:00+00:00"))
    bars2, _ = validate_bars(bars[~drop].reset_index(drop=True), ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    st2 = Store.build(bars2, MetaTable.from_dict(inst), name="gap")
    _assert_blank(_one(world, store=st2)[0], "TARGET_NOT_CURRENT")
    assert _one(world, store=st2, targets=[truth["sids"][2]])[0].status == "OK"
    # warm-up: too few observed bars in the window
    _assert_blank(_one(world, asof="2015-01-12T00:00:00+00:00")[0], "INSUFFICIENT_HISTORY")
    # order: a malformed query on an unknown target is UNKNOWN_TARGET; an out-of-scope query on a stale target is scope
    assert _one(world, targets=["NOPE@86400.0"], queries=[Query(0, 0)])[0].status == "UNKNOWN_TARGET"
    assert _one(world, store=st2, queries=[Query(0, 7)])[0].status == "UNSUPPORTED_SCOPE"
    # a mixed request keeps the good rows
    mixed = predict(arts["rel11"], store, [sid, "NOPE@86400.0"], None, asof=ASOF, queries=[Query(0, 1), Query(0, 7)], device="cpu")
    assert [p.status for p in mixed] == ["OK", "UNSUPPORTED_SCOPE", "UNKNOWN_TARGET", "UNKNOWN_TARGET"]


def test_no_context_unsupported_when_the_artifact_does_not_support_self_only(world, monkeypatch):
    root, store, truth, arts = world
    m = api.load_members(arts["rel11"], "cpu")[0]
    m.art.scope["self_only_supported"] = False
    _assert_blank(_one(world, artifacts=m, context=[])[0], "NO_CONTEXT_UNSUPPORTED")
    assert _one(world, artifacts=m)[0].status == "OK"


def test_context_of_another_bar_size_is_out_of_scope(world):
    root, store, truth, arts = world
    h_bars, h_inst = make_synthetic_bars("null", 1, 24 * 330, 3600.0, 3, prefix="HR")
    d_bars, d_inst = make_async_bars(4, 340, DAY, 7)
    import pandas as pd
    bars, _ = validate_bars(pd.concat([d_bars, h_bars], ignore_index=True), ohlc_tol=1e-6, allow_close_only=True,
                            build_cutoff_ns=None)
    st = Store.build(bars, MetaTable.from_dict({"instruments": d_inst["instruments"] + h_inst["instruments"]}), name="mix")
    hourly = [s for s in st.streams if s.endswith("@3600.0")][0]
    p = _one(world, store=st, context=[truth["sids"][1], hourly])[0]
    _assert_blank(p, "UNSUPPORTED_SCOPE")
    assert p.reason == "context_contract"
    ok = _one(world, store=st, context=None)[0]                      # default context = only what the contract admits
    assert ok.status == "OK" and ok.forecast.n_context_pooled == 3
    _assert_blank(_one(world, store=st, targets=[hourly])[0], "UNSUPPORTED_SCOPE")


def test_weekend_gaps_of_the_stream_itself_do_not_make_it_stale(world):
    root, store, truth, arts = world
    bars, inst = make_async_bars(4, 340, DAY, 7)
    wd = ((bars["bar_close"] // DAY_NS) + 3) % 7
    bars5, _ = validate_bars(bars[wd < 5].reset_index(drop=True), ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    st5 = Store.build(bars5, MetaTable.from_dict(inst), name="wk")
    sid = truth["sids"][0]
    # Monday 2015-11-16 morning, before the Monday close: the last bar is Friday's close
    p = _one(world, store=st5, asof="2015-11-16T09:00:00+00:00")[0]
    assert p.status == "OK" and "CALENDAR_UNKNOWN" in p.warnings and "CALENDAR_UNKNOWN" not in p.forecast.warnings
    # ... but a full week of silence is beyond what the stream ever showed
    drop = (bars5["instrument_id"] == "ASY00") & (bars5["bar_close"] > iso_to_ns("2015-11-07T00:00:00+00:00"))
    st_gap = Store.build(bars5[~drop].reset_index(drop=True), MetaTable.from_dict(inst), name="wk2")
    assert _one(world, store=st_gap, asof="2015-11-16T09:00:00+00:00")[0].status == "TARGET_NOT_CURRENT"
    assert "CALENDAR_UNKNOWN" not in _one(world)[0].warnings          # a gap-free stream needs no slack


def test_request_errors_are_raised_not_returned(world):
    root, store, truth, arts = world
    for kw in ({"targets": "ASY00@86400.0"}, {"queries": []}, {"asof": 1.5}, {"queries": [{"d": 0, "h": 1, "x": 1}]},
               {"issued_at": "2015-11-19T00:00:00+00:00"}, {"store": None}):
        with pytest.raises(ApiError):
            _one(world, **kw)
    retro = _one(world, issued_at="2016-01-01T00:00:00+00:00")[0]
    assert retro.issued_mode == "retrospective" and retro.status == "OK"
    early = _one(world, asof="2015-07-01T00:00:00+00:00")[0]          # before the artifact's information horizon
    assert early.status == "OK" and "RETROSPECTIVE" in early.warnings


# ----------------------------------------------------------------------------------------------------- variable history
POOLED_KW = dict(net__head_shape="pooled", net__loc_mode="structured", net__head_scale="unit")


@pytest.fixture(scope="module")
def pooled(world):
    """A pooled-head artifact (relational, cross channel on: it reads the pair arrays and the window's observed fraction)."""
    root, store, truth, arts = world
    trainer.train(_train_cfg(epochs=1, shape=WORLD_SHAPE, **POOLED_KW), root / "pooled", device="cpu", weights=WEIGHTS,
                  store=store)
    return root / "pooled" / "model.rmf"


def _short_store(n_visible: int, sid_index: int = 0):
    """The async panel with the first bars of one stream removed: ``n_visible`` of its bars are visible at ``ASOF``."""
    bars, inst = make_async_bars(4, 340, DAY, 7)
    iid = sorted(set(bars["instrument_id"]))[sid_index]
    rows = bars[(bars["instrument_id"] == iid) & (bars["available_at"] <= iso_to_ns(ASOF))].sort_values("bar_close")
    first = int(rows["bar_close"].iloc[-n_visible])
    keep = ~((bars["instrument_id"] == iid) & (bars["bar_close"] < first))
    b2, _ = validate_bars(bars[keep].reset_index(drop=True), ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    st = Store.build(b2, MetaTable.from_dict(inst), name=f"short{n_visible}")
    sid = [s for s in st.streams if s.startswith(iid + "@")][0]
    assert int(np.searchsorted(st.data(sid).available, iso_to_ns(ASOF), side="right")) == n_visible
    return st, sid


def test_pooled_artifact_records_a_history_free_scope_and_the_model_id_ignores_it(world, pooled):
    root, store, truth, arts = world
    a = api.load_members(pooled, "cpu")[0].art
    wu = FeatureConfig(**a.configs["feature"]).vol_warmup_bars
    assert a.scope["history_free"] is True and a.scope["min_history_bars"] == wu + 2 == 12
    assert a.scope["supported"][0]["history_bars"] == 16                         # the trained window is still recorded
    c = api.load_members(arts["rel11"], "cpu")[0].art                             # an encoder network: no such fields
    assert "history_free" not in c.scope and "min_history_bars" not in c.scope
    from rmf.artifact import compute_model_id
    assert compute_model_id(a.kind, a.tensors, a.configs, a.scope["supported"], a.calibration, a.parent_model_id,
                            a.update_kind) == a.model_id                          # scope.supported only: fields id-neutral


def test_the_pooled_network_reads_no_window_position_but_the_last(world, pooled):
    """Proof that the numbers cannot depend on the window length: with the query scalars (``tgt_q``, which carry the observed
    fraction) and the pair arrays held fixed, every earlier position of ``tgt_x`` / ``tgt_mask`` is scrambled and the
    network's output stays bit-identical; the last position is read (changing it changes the output)."""
    import torch

    from rmf.sampler import PanelSpec, build_batch
    from rmf.trainer import batch_to_torch

    root, store, truth, arts = world
    m = api.load_members(pooled, "cpu")[0]
    dcfg = api._dcfg_of(m.art)
    prep = trainer.truncate_prepared(prepare(store, FeatureConfig(**m.art.configs["feature"])), iso_to_ns(ASOF) + 1)
    sids = truth["sids"]
    items = [(s, int(prep.streams[s].available.shape[0] - 1), iso_to_ns(ASOF)) for s in sids]
    batch = build_batch(prep, items, PanelSpec("api", sids, sids, DAY), np.array([0, 1]), np.array([1, 1]), dcfg,
                        exit_before_ns=None, with_labels=False)
    tb = batch_to_torch(batch, torch.device("cpu"))
    with torch.no_grad():
        o0 = m.net(tb)
        g = torch.Generator().manual_seed(3)
        tb2 = dict(tb)
        x = tb["tgt_x"].clone()
        x[:, :-1] = 5.0 * torch.randn(x[:, :-1].shape, generator=g)
        mk = tb["tgt_mask"].clone()
        mk[:, :-1] = ~mk[:, :-1]
        tb2["tgt_x"], tb2["tgt_mask"] = x, mk
        o1 = m.net(tb2)
        tb3 = dict(tb)
        x3 = tb["tgt_x"].clone()
        x3[:, -1] += 1.0
        tb3["tgt_x"] = x3
        o3 = m.net(tb3)
    for k in ("logits", "mu", "sigma", "scale_mult"):
        assert torch.equal(o0[k], o1[k]), k
    assert not torch.equal(o0["scale_mult"], o3["scale_mult"])


def test_pooled_artifact_serves_shorter_history_bars_with_the_same_numbers(world, pooled):
    root, store, truth, arts = world
    full = _one(world, artifacts=pooled, queries=QS)
    assert all(p.status == "OK" and api.SHORT_HISTORY not in p.warnings for p in full)
    for hb in (12, 14, 16, 64):
        got = _one(world, artifacts=pooled, queries=QS, history_bars=hb)
        for p, f in zip(got, full):
            assert p.status == "OK", hb
            for name in ("weights", "loc", "scale"):
                assert getattr(p.forecast, name) == getattr(f.forecast, name), (hb, name)
            assert p.numbers == f.numbers and p.forecast.forecast_id == f.forecast.forecast_id
            assert (api.SHORT_HISTORY in p.warnings) == (hb < 16) and api.SHORT_HISTORY not in p.forecast.warnings
    p = _one(world, artifacts=pooled, history_bars=11)[0]                     # below the minimum: out of scope
    _assert_blank(p, "UNSUPPORTED_SCOPE")
    assert p.reason == "history_bars"
    # an encoder (conditional-head) artifact keeps today's rule exactly
    for hb in (12, 14):
        q = _one(world, history_bars=hb)[0]
        _assert_blank(q, "UNSUPPORTED_SCOPE")
        assert q.reason == "history_bars"


def test_pooled_artifact_forecasts_a_target_with_a_short_history(world, pooled):
    root, store, truth, arts = world
    for n, ok in ((14, True), (12, True), (11, False)):
        st, sid = _short_store(n)
        p = _one(world, artifacts=pooled, store=st, targets=[sid], queries=QS)
        for row in p:
            if ok:
                assert row.status == "OK" and api.SHORT_HISTORY in row.warnings, n
                assert np.isfinite(row.forecast.loc).all() and min(row.forecast.scale) > 0
                assert np.isfinite(row.numbers["expected_return_bps"]) and 0.0 < row.numbers["p_up"] < 1.0
            else:
                _assert_blank(row, "INSUFFICIENT_HISTORY")
        # the encoder artifact keeps today's window rule (data.min_observed = 8 observed bars in its 16-bar window)
        _assert_blank(_one(world, store=st, targets=[sid])[0], "INSUFFICIENT_HISTORY")
    # 19 visible bars: 8 observed in the 16-bar window, so the encoder artifact forecasts too; the history is not shorter
    # than the trained window, so the pooled artifact does not warn
    st, sid = _short_store(19)
    assert _one(world, store=st, targets=[sid])[0].status == "OK"
    r = _one(world, artifacts=pooled, store=st, targets=[sid])[0]
    assert r.status == "OK" and api.SHORT_HISTORY not in r.warnings


def test_old_pooled_artifacts_without_the_scope_fields_behave_as_before(world, pooled):
    root, store, truth, arts = world
    m = api.load_members(pooled, "cpu")[0]
    for key in ("history_free", "min_history_bars"):
        del m.art.scope[key]
    p = _one(world, artifacts=m, history_bars=12)[0]
    _assert_blank(p, "UNSUPPORTED_SCOPE")
    assert p.reason == "history_bars"
    st, sid = _short_store(14)
    _assert_blank(_one(world, artifacts=m, store=st, targets=[sid])[0], "INSUFFICIENT_HISTORY")
    ok = _one(world, artifacts=m)[0]
    assert ok.status == "OK" and api.SHORT_HISTORY not in ok.warnings
    assert ok.forecast.loc == _one(world, artifacts=pooled)[0].forecast.loc


# ----------------------------------------------------------------------------------------------------- CLI
def test_cli_predict_and_inspect(world, tmp_path, capsys):
    root, store, truth, arts = world
    sid = truth["sids"][0]
    out = tmp_path / "pred.json"
    rc = cli.main(["predict", "--artifact", str(arts["rel11"]), str(arts["rel23"]), "--store", str(root / "store"),
                   "--targets", sid, "NOPE@86400.0", "--asof", "latest", "--query", "0,1", "--query", "1,1,50", "--query", "0,9",
                   "--device", "cpu", "--json", str(out), "--include-distribution"])
    text = capsys.readouterr().out
    assert rc == 0 and "E[ret]" in text and "UNSUPPORTED_SCOPE (dh)" in text and "UNKNOWN_TARGET" in text
    rows = json.loads(out.read_text())
    assert [r["status"] for r in rows] == ["OK", "OK", "UNSUPPORTED_SCOPE", "UNKNOWN_TARGET", "UNKNOWN_TARGET", "UNKNOWN_TARGET"]
    latest = max(int(store.data(s).available[-1]) for s in store.streams)
    assert iso_to_ns(rows[0]["asof"]) == latest and rows[1]["p_above_threshold"] is not None and "distribution" in rows[0]
    api_rows = predict([arts["rel11"], arts["rel23"]], store, [sid], None, asof=latest, queries=[Query(0, 1)], device="cpu")
    assert rows[0]["expected_return_bps"] == pytest.approx(api_rows[0].numbers["expected_return_bps"], rel=1e-6)
    assert cli.main(["predict", "--artifact", str(arts["rel11"]), "--store", str(root / "store"), "--targets", sid, "--asof",
                     "latest", "--query", "0,1", "--device", "cpu", "--json", str(out)]) == 2          # never overwritten
    assert cli.main(["predict", "--artifact", str(arts["rel11"]), "--store", str(root / "store"), "--targets", sid, "--asof",
                     "latest", "--query", "0", "--device", "cpu"]) == 2
    capsys.readouterr()
    assert cli.main(["inspect", "--artifact", str(arts["rel11"])]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["cross_channel"] is True and info["anchor_mode"] == "event" and info["supported"][0]["history_bars"] == 16

def test_ensemble_uses_all_member_provenance_and_not_first_only(world):
    import copy
    from rmf.evaluate import load_member
    members=sorted([load_member(world[3][name],"cpu") for name in ("rel11","rel23")],key=lambda x:x.art.model_id)
    a,b=members
    t=iso_to_ns(ASOF)
    sid=world[2]["sids"][0]
    a.art.scope=copy.deepcopy(a.art.scope);b.art.scope=copy.deepcopy(b.art.scope)
    a.art.scope["available_from"]=t-1
    b.art.scope["available_from"]=t+1
    a.art.scope["validated"]=copy.deepcopy(a.art.scope["supported"])
    b.art.scope["validated"]=[]
    b.art.scope["seen_economic_ids"]=[]
    f=_one(world,artifacts=members)[0]
    assert f.status=="OK"
    assert {"RETROSPECTIVE","UNVALIDATED_COMBINATION","UNSEEN_TARGET"}<=set(f.warnings)

def test_ensemble_refuses_duplicate_members_and_mismatched_supported_scope(world):
    import copy
    from rmf.evaluate import load_member
    a,b=[load_member(world[3][name],"cpu") for name in ("rel11","rel23")]
    with pytest.raises(ApiError,match="distinct|duplicate"):
        _one(world,artifacts=[a,a])
    b.art.scope=copy.deepcopy(b.art.scope)
    b.art.scope["supported"][0]["dh"]=[[0,1]]
    with pytest.raises(ApiError,match="supported"):
        _one(world,artifacts=[a,b])
