"""Record writer and the canonical Forecast schema (§14)."""
from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from rmf import artifact as art
from rmf import dist as D
from rmf import evaluate as ev
from rmf import forecast as fc
from rmf import trainer
from rmf.calibration import sigma_multiplier
from rmf.config import iso_to_ns
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars

from test_trainer import PANEL, SPLIT, WEIGHTS, build_store, make_cfg

START, END = SPLIT["test_start"], SPLIT["test_end"]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d, store = build_store(tmp_path_factory, name="evsyn")
    return d, store


@pytest.fixture(scope="module")
def arts(world, tmp_path_factory):
    d, _ = world
    root = tmp_path_factory.mktemp("evmodels")
    out = {}
    for key, kw in {"rel11": dict(mode="relational", seed=11), "rel23": dict(mode="relational", seed=23),
                    "self11": dict(mode="self", seed=11), "plc11": dict(mode="placebo", seed=11),
                    "A_self": dict(family="A", mode="self"), "A_ctx": dict(family="A", mode="relational")}.items():
        cfg = make_cfg(d, epochs=1, family=kw.get("family", "B"), mode=kw["mode"], seed=kw.get("seed", 11))
        trainer.train(cfg, root / key, device="cpu", weights=WEIGHTS)
        out[key] = root / key / "model.rmf"
    return out


def _write(arts_, world, names, tmp_path, name="rec", **kw):
    d, _ = world
    args = dict(start=START, end=END, dh=None, out_parquet=tmp_path / f"{name}.parquet", system="B-rel", variant="s11",
                seed=11, fold="T1", panel=PANEL, device="cpu")
    args.update(kw)
    return ev.write_records([arts_[n] for n in names], d, None, **args)


def test_record_schema_is_exact_and_rows_cover_anchors_times_queries(world, arts, tmp_path):
    rep = _write(arts, world, ["rel11"], tmp_path)
    t = pq.read_table(tmp_path / "rec.parquet")
    fc.check_table_schema(t)                                              # names, order and arrow types
    assert t.schema.names == fc.RECORD_SCHEMA.names
    assert t.num_rows == rep["n_anchors"] * 3 == rep["n_rows"]
    assert "y" not in t.schema.names and not any("realised" in n or "label" == n for n in t.schema.names)
    asof = fc.ns_column(t, "asof")
    assert asof.min() >= iso_to_ns(START) and asof.max() < iso_to_ns(END)
    assert set(t.column("status").to_pylist()) == {"OK"}
    assert set(zip(t.column("d").to_pylist(), t.column("h").to_pylist())) == {(1, 1), (1, 3), (0, 1)}
    w = np.array([sum(x) for x in t.column("weights").to_pylist()])
    np.testing.assert_allclose(w, 1.0, atol=1e-12)
    assert all(min(s) > 0 for s in t.column("scale").to_pylist())
    assert set(t.column("clock").to_pylist()) == {"target_bars"}
    assert set(t.column("system").to_pylist()) == {"B-rel"} and set(t.column("seed").to_pylist()) == {11}
    # nominal horizon = h bars; return_start text follows d; issued_at == asof; last event never after asof
    hs = np.array(t.column("h").to_pylist()) * 86400.0
    np.testing.assert_allclose(np.array(t.column("horizon_nominal_seconds").to_pylist()), hs)
    assert (fc.ns_column(t, "last_target_event_time") <= asof).all() and (fc.ns_column(t, "issued_at") == asof).all()
    assert set(t.column("return_start").to_pylist()) == {"close of bar k", "close of bar k+1"}
    assert all(r > 0 for r in t.column("reference_price").to_pylist())
    assert t.column("reference_price").to_pylist() == t.column("ref_close").to_pylist()
    # context trace is always present
    assert set(t.column("selection_method").to_pylist()) <= {"full_scan", "pool_all"}
    assert max(t.column("n_context_pooled").to_pylist()) == 3
    assert rep["max_available_loaded"] < iso_to_ns(END)


def test_records_use_only_the_last_bar_of_a_batched_publication(world, arts, tmp_path):
    _, store = world
    sid = store.streams[0]
    stream = store.data(sid)
    i = int(np.searchsorted(stream.available, iso_to_ns(START))) + 5
    delayed = stream.available.copy()
    delayed[i:i + 3] = delayed[i + 3]
    streams = {s: store.data(s) for s in store.streams}
    streams[sid] = replace(stream, available=delayed, first_avail=delayed.copy())
    directory = tmp_path / "delayed-store"
    Store("delayed", store.meta, streams).save(directory)
    _write(arts, (directory, None), ["rel11"], tmp_path, stride=1)
    records = pq.read_table(tmp_path / "rec.parquet")
    target = np.asarray(records["target_stream"].to_pylist()) == sid
    issued = target & (fc.ns_column(records, "asof") == delayed[i + 3])
    assert issued.sum() == 3  # one forecast per supported query
    assert (fc.ns_column(records, "last_target_event_time")[issued] == stream.close_time[i + 3]).all()


def test_extending_an_event_export_keeps_forecasts_already_issued(world, tmp_path):
    directory, store = world
    sid = store.streams[0]
    stream = store.data(sid)
    i = int(np.searchsorted(stream.available, iso_to_ns(START))) + 5
    lo, first, second, last = map(int, stream.available[i:i + 4])
    delayed = stream.available.copy()
    delayed[i+1:i+3] = last
    streams = {s:store.data(s) for s in store.streams}
    streams[sid] = replace(stream, available=delayed, first_avail=delayed.copy())
    source = tmp_path / "outage"
    Store("outage", store.meta, streams).save(source)
    cfg = make_cfg(directory, epochs=1, mode="relational")
    cfg["data"].update(anchor_mode="event", event_anchor_max=1)
    trainer.train(cfg, tmp_path / "fit", device="cpu", weights=WEIGHTS)
    def issue(end, name, **options):
        records = tmp_path / (name + ".parquet")
        result = ev.write_records([tmp_path/"fit"/"model.rmf"], source, {"target_streams":[sid], "context_streams":store.streams},
                                  start=lo, end=end, dh=None, out_parquet=records, system="B", variant="rel", seed=11,
                                  fold="T", panel=PANEL, device="cpu", stride=1, **options)
        return set(fc.ns_column(pq.read_table(records), "asof")), result
    prefix, _ = issue(first+1, "prefix")
    extended, report = issue(last+1, "extended")
    assert prefix == {lo, first}
    assert {t for t in extended if t <= first} == prefix
    assert second not in extended
    assert report["anchor_mode"] == "event_causal"
    retrospective, report = issue(last+1, "replay", replay_event_schedule=True)
    assert first not in retrospective and second in retrospective
    assert report["anchor_mode"] == "event"


def test_mixture_equals_calibrated_network_output(world, arts, tmp_path):
    _write(arts, world, ["rel11"], tmp_path)
    t = pq.read_table(tmp_path / "rec.parquet")
    a = art.load_artifact(arts["rel11"])
    from rmf.features import FeatureConfig, prepare
    from rmf.sampler import DataConfig, build_batch
    from rmf.models.net import Net, NetConfig

    cfgd = a.configs
    dcfg = DataConfig(**{**cfgd["data"], "eval_dh": tuple(tuple(x) for x in cfgd["data"]["eval_dh"]),
                         "delays": tuple(cfgd["data"]["delays"]), "placebo_match_keys": tuple(cfgd["data"]["placebo_match_keys"])})
    net = Net(NetConfig.from_dict(cfgd["net"]), lookback=16)
    net.load_state_dict(a.state_dict())
    net.eval()
    st = trainer.load_store_cut(world[0], iso_to_ns(END))
    prep = prepare(st, FeatureConfig(**cfgd["feature"]))
    panel = trainer.panel_from_dict(cfgd["panel"])
    sid = t.column("target_stream")[5].as_py()
    asof = fc.ns_column(t, "asof")[5]
    ps = prep.streams[sid]
    k = int(np.searchsorted(ps.available, asof, side="right") - 1)
    d_q = np.array([1, 1, 0]); h_q = np.array([1, 3, 1])
    b = build_batch(prep, [(sid, k, int(asof))], panel, d_q, h_q, dcfg, exit_before_ns=None, with_labels=False)
    with torch.no_grad():
        out = net({kk: torch.from_numpy(np.ascontiguousarray(b[kk])) for kk in trainer.TORCH_BATCH_KEYS})
    w = torch.softmax(out["logits"].double(), -1)[0].numpy()
    mu, sg = out["mu"].double()[0].numpy(), out["sigma"].double()[0].numpy()
    scale = b["scale"][0].astype(np.float64)
    rows = [i for i in range(t.num_rows) if t.column("target_stream")[i].as_py() == sid and fc.ns_column(t, "asof")[i] == asof]
    assert len(rows) == 3
    for r in rows:
        d, h = t.column("d")[r].as_py(), t.column("h")[r].as_py()
        q = [(1, 1), (1, 3), (0, 1)].index((d, h))
        cal = sigma_multiplier(a.calibration, d, h)
        # float32 network, different batch composition -> agreement at float32 level (1e-5 as in the API<->evaluate rule)
        np.testing.assert_allclose(t.column("weights")[r].as_py(), w[q], rtol=1e-5)
        np.testing.assert_allclose(t.column("loc")[r].as_py(), mu[q] * scale[q], rtol=1e-4, atol=1e-9)
        np.testing.assert_allclose(t.column("scale")[r].as_py(), sg[q] * cal * scale[q], rtol=1e-5)


def test_ensemble_is_the_union_of_per_member_calibrated_mixtures(world, arts, tmp_path):
    _write(arts, world, ["rel11"], tmp_path, name="m1", variant="s11", seed=11)
    _write(arts, world, ["rel23"], tmp_path, name="m2", variant="s23", seed=23)
    rep = _write(arts, world, ["rel11", "rel23"], tmp_path, name="ens", variant="ens", seed=-1)
    t1, t2, te = (pq.read_table(tmp_path / f"{n}.parquet") for n in ("m1", "m2", "ens"))
    t1, t2 = sorted((t1, t2), key=lambda t: t.column("model_id")[0].as_py())
    assert rep["member_model_ids"] == [t.column("model_id")[0].as_py() for t in (t1, t2)]
    assert te.num_rows == t1.num_rows == t2.num_rows
    assert te.column("target_stream").to_pylist() == t1.column("target_stream").to_pylist()
    assert fc.ns_column(te, "asof").tolist() == fc.ns_column(t1, "asof").tolist()
    assert set(te.column("seed").to_pylist()) == {-1} and set(te.column("variant").to_pylist()) == {"ens"}
    for r in (0, 7, te.num_rows - 1):
        w1, w2, we = (x.column("weights")[r].as_py() for x in (t1, t2, te))
        l1, l2, le = (x.column("loc")[r].as_py() for x in (t1, t2, te))
        s1, s2, se = (x.column("scale")[r].as_py() for x in (t1, t2, te))
        assert len(we) == len(w1) + len(w2)
        np.testing.assert_allclose(we, [x / 2 for x in w1] + [x / 2 for x in w2], rtol=1e-12)
        np.testing.assert_allclose(le, l1 + l2, rtol=1e-12)
        np.testing.assert_allclose(se, s1 + s2, rtol=1e-12)
        assert sum(we) == pytest.approx(1.0, abs=1e-12)
    assert te.column("model_id")[0].as_py().startswith("ens:") and len(rep["member_model_ids"]) == 2
    # a mixture-of-mixtures CDF equals the average of the member CDFs
    y = 0.01
    cdf = lambda t_, r: D.gmm_cdf_np(np.log(np.array(t_.column("weights")[r].as_py())), np.array(t_.column("loc")[r].as_py()),
                                      np.array(t_.column("scale")[r].as_py()), np.array(y))
    assert cdf(te, 3) == pytest.approx(0.5 * (cdf(t1, 3) + cdf(t2, 3)), rel=1e-12)
    with pytest.raises(ev.EvaluationError):                                           # mixed modes cannot be an ensemble
        _write(arts, world, ["rel11", "self11"], tmp_path, name="bad", variant="ens", seed=-1)


def test_placebo_audit_budget_counts_empty_batches_without_changing_records(world, arts, tmp_path):
    def run(name, limit):
        return _write(arts, world, ["plc11"], tmp_path, name=name, system="B-placebo",
                      placebo=True, batch_size=8, max_audit_batches=limit)

    full = run("full", 10000)
    n = full["n_anchors"]
    limit = (n + 7) // 8 - 1
    assert limit >= 2
    capped = run("capped", limit)
    audit = capped["placebo_audit"]
    assert audit["n_items"] + audit["n_no_donor"] == n - 8
    assert full["placebo_audit"]["n_no_donor"] == full["n_placebo_no_donor"]
    assert full["placebo_audit"]["n_items"] + full["n_placebo_no_donor"] == n
    assert (tmp_path / "capped.parquet").read_bytes() == (tmp_path / "full.parquet").read_bytes()


def test_self_model_has_no_context_trace_and_placebo_path_flags_and_audits(world, arts, tmp_path):
    _write(arts, world, ["self11"], tmp_path, name="self", system="B-self")
    ts = pq.read_table(tmp_path / "self.parquet")
    assert set(ts.column("n_context_pooled").to_pylist()) == {0} and set(ts.column("selection_method").to_pylist()) == {"self"}
    assert all("PLACEBO_MODEL" not in w for w in ts.column("warnings").to_pylist())
    # placebo model + placebo batches: warning, audit, dropped anchors are counted (never silent)
    rep = _write(arts, world, ["plc11"], tmp_path, name="plc", system="B-placebo",
                 placebo=True, placebo_split_start=SPLIT["validation_start"], audit_path=tmp_path / "audit.json")
    tp = pq.read_table(tmp_path / "plc.parquet")
    assert all(w == ["PLACEBO_MODEL"] for w in tp.column("warnings").to_pylist())
    assert tp.num_rows == (rep["n_anchors"] - rep["n_placebo_no_donor"]) * 3
    aud = json.loads((tmp_path / "audit.json").read_text())
    for k in ("ks_ret", "miss_diff", "weekday_tv", "hour_tv", "vr_bucket_tv", "coverage", "valid", "checks"):
        assert k in aud
    assert rep["placebo_audit"]["n_items"] > 0
    # with the strict in-window split the early anchors lose their donors: more drops than with the wider donor pool
    rep2 = _write(arts, world, ["plc11"], tmp_path, name="plc2", system="B-placebo", placebo=True)
    assert rep2["n_placebo_no_donor"] > rep["n_placebo_no_donor"]
    # the placebo records differ from real-context records of the same weights (context was swapped)
    tr = pq.read_table(tmp_path / "plc2.parquet")
    assert tr.num_rows < ts.num_rows


def test_records_do_not_depend_on_data_after_the_window_end(world, arts, tmp_path_factory, tmp_path):
    d, _ = world
    _write(arts, world, ["rel11"], tmp_path, name="a")
    bars, inst = make_synthetic_bars("leadlag", 4, 360, 86400.0, 1)
    end = iso_to_ns(END)
    late = bars["available_at"].to_numpy() >= end                                   # bars available only after END
    rng = np.random.default_rng(0)
    bars2 = bars.copy()
    for c in ("open", "high", "low", "close"):
        bars2.loc[late, c] = bars2.loc[late, c].to_numpy() * np.exp(rng.standard_normal(int(late.sum())) * 0.3)
    bars2.loc[late, "high"] = bars2.loc[late, ["open", "high", "low", "close"]].max(axis=1).to_numpy()
    bars2.loc[late, "low"] = bars2.loc[late, ["open", "high", "low", "close"]].min(axis=1).to_numpy()
    meta = MetaTable.from_dict(inst)
    d2 = Path(tmp_path_factory.mktemp("perturbed")) / "store"
    Store.build(bars2, meta, name="evsyn").save(d2)
    ev.write_records([arts["rel11"]], d2, None, start=START, end=END, dh=None, out_parquet=tmp_path / "b.parquet",
                     system="B-rel", variant="s11", seed=11, fold="T1", panel=PANEL, device="cpu")
    ta, tb = pq.read_table(tmp_path / "a.parquet"), pq.read_table(tmp_path / "b.parquet")
    # only bars with available >= END differ -> every record is identical (data_version included: store is cut at END)
    assert ta.equals(tb)


def test_family_a_records_are_single_gaussians(world, arts, tmp_path):
    for key, sys_ in (("A_self", "A-self"), ("A_ctx", "A-ctx")):
        rep = _write(arts, world, [key], tmp_path, name=key, system=sys_, variant="det", seed=0, device="cpu")
        t = pq.read_table(tmp_path / f"{key}.parquet")
        fc.check_table_schema(t)
        assert {len(x) for x in t.column("weights").to_pylist()} == {1}
        assert set(t.column("status").to_pylist()) == {"OK"}
        if key == "A_self":
            assert set(t.column("n_context_pooled").to_pylist()) == {0}
        else:
            assert max(t.column("n_context_pooled").to_pylist()) == 3
        assert t.num_rows == rep["n_anchors"] * 3


def test_write_records_guards(world, arts, tmp_path):
    _write(arts, world, ["rel11"], tmp_path, name="x")
    with pytest.raises(FileExistsError):
        _write(arts, world, ["rel11"], tmp_path, name="x")
    with pytest.raises(ev.EvaluationError):
        _write(arts, world, ["rel11"], tmp_path, name="y", dh=[(1, 2)])           # not in the artifact scope
    with pytest.raises(ev.EvaluationError):
        _write(arts, world, ["rel11"], tmp_path, name="z", start=END, end=START)
    with pytest.raises(ev.EvaluationError):                                   # inside the seal but beyond the data: no anchors
        _write(arts, world, ["rel11"], tmp_path, name="w", start="2016-03-01T00:00:00+00:00", end="2016-04-01T00:00:00+00:00")
    with pytest.raises(trainer.SealViolation):                                # a window beyond the seal is never loaded
        _write(arts, world, ["rel11"], tmp_path, name="w2", start="2030-01-01T00:00:00+00:00", end="2030-02-01T00:00:00+00:00")
    # subset of (d,h) is allowed when inside the scope
    rep = _write(arts, world, ["rel11"], tmp_path, name="sub", dh=[(1, 3)])
    assert rep["n_rows"] == rep["n_anchors"]


def test_forecast_dataclass_enforces_ok_only_numbers():
    base = dict(forecast_id="f", model_id="m", data_version="d", label_version="l", scope_version="s",
                calibration_version="c", target_stream="X@86400.0", asof=1, issued_at=1, last_target_event_time=1,
                reference_price=100.0, reference_time=1, currency="USD", return_start=fc.return_start_text(1), d=1, h=1,
                horizon_nominal_seconds=86400.0, clock="target_bars")
    ok = fc.Forecast(status="OK", weights=[0.5, 0.5], loc=[0.0, 0.01], scale=[0.01, 0.02], **base)
    assert ok.to_row()["weights"] == [0.5, 0.5]
    for bad in (dict(weights=[0.5, 0.4], loc=[0, 0], scale=[1, 1]), dict(weights=[1.0], loc=[0.0], scale=[0.0]),
                dict(weights=None, loc=None, scale=None)):
        with pytest.raises(fc.ForecastSchemaError):
            fc.Forecast(status="OK", **bad, **base).to_row()
    na = fc.Forecast(status="UNSUPPORTED_SCOPE", **base)
    assert na.to_row()["weights"] is None
    with pytest.raises(fc.ForecastSchemaError):
        fc.Forecast(status="UNSUPPORTED_SCOPE", weights=[1.0], loc=[0.0], scale=[1.0], **base).to_row()
    with pytest.raises(fc.ForecastSchemaError):
        fc.Forecast(status="NOPE", **base).to_row()
    tbl = fc.rows_to_table([{**ok.to_row(), "ref_close": 100.0, "system": "x", "variant": "v", "seed": 0, "fold": "f",
                             "panel": "p"}])
    fc.check_table_schema(tbl)
    assert fc.forecast_id("m", "d", "s", 5, 1, 1) == fc.forecast_id("m", "d", "s", 5, 1, 1)
    assert fc.forecast_id("m", "d", "s", 5, 1, 1) != fc.forecast_id("m", "d", "s", 5, 1, 5)

def test_output_published_without_overwriting_a_racing_writer(world, arts, tmp_path, monkeypatch):
    # Another completed writer wins after our initial existence check.
    target=tmp_path/"race.parquet"
    original=ev.pq.ParquetWriter
    def competing_writer(path,*args,**kwargs):
        target.write_bytes(b"other writer's completed output")
        return original(path,*args,**kwargs)
    monkeypatch.setattr(ev.pq,"ParquetWriter",competing_writer)
    with pytest.raises(FileExistsError):
        _write(arts,world,["rel11"],tmp_path,name="race")
    assert target.read_bytes()==b"other writer's completed output"
    assert sorted(p.name for p in tmp_path.iterdir())==["race.parquet"]

def test_record_metadata_is_asof_not_window_start(world, arts, tmp_path, monkeypatch):
    original=MetaTable.as_of
    cut=iso_to_ns(START)+(iso_to_ns(END)-iso_to_ns(START))//2
    def revised(self,instrument_id,asof_ns):
        m=original(self,instrument_id,asof_ns)
        if m is None:return None
        import dataclasses
        return dataclasses.replace(m,quote_currency="EUR" if asof_ns>=cut else "USD")
    monkeypatch.setattr(MetaTable,"as_of",revised)
    _write(arts,world,["rel11"],tmp_path,name="currency")
    t=pq.read_table(tmp_path/"currency.parquet")
    a=fc.ns_column(t,"asof")
    assert (a<cut).any() and (a>=cut).any()
    assert t.column("currency").to_pylist()==["EUR" if v>=cut else "USD" for v in a]

def test_flat_return_inputs_follow_each_record_chunk(world, tmp_path, monkeypatch):
    from rmf import flat_return
    cfg = make_cfg(world[0], family="B", mode="self", epochs=1,
                   calibration__method="conformal_quantile", calibration__conformal_min_rows=5,
                   calibration__issued_flat_pit=True)
    trainer.train(cfg, tmp_path / "fit", device="cpu", weights=WEIGHTS)
    seen = []
    original = flat_return.attach_flat_rates

    def check(params, prepared, sids, asof, span, cache):
        original(params, prepared, sids, asof, span, cache)
        expected = flat_return.flat_rates(prepared, sids, asof, params["h"], span)
        np.testing.assert_array_equal(params["flat_rates"], expected)
        seen.append(len(expected))

    monkeypatch.setattr(flat_return, "attach_flat_rates", check)
    paths = {"self": tmp_path / "fit" / "model.rmf"}
    _write(paths, world, ["self"], tmp_path, batch_size=37)
    assert len(seen) > 1 and seen[-1] < seen[0]


def test_location_shrink_records_match_native_calibrated_law(world, arts, tmp_path, monkeypatch):
    from rmf import calibration as cal
    # api binds evaluate.load_member at import time. Import it before patching,
    # or later SELF tests in the same interpreter will load this REL fixture.
    from rmf.api import predict, Query
    # Force a real nonidentity location calibrator with a known valid law.
    member=ev.load_member(arts["rel11"],"cpu")
    member.art.calibration=copy.deepcopy(member.art.calibration)
    for knot in member.art.calibration["knots"]:
        knot["loc_scale"]=.25
    monkeypatch.setattr(ev,"load_member",lambda *a:member)
    original=cal.apply_calibration
    called=[]
    def capture(params,method,record):
        cm=original(params,method,record)
        called.append((np.asarray(params["loc"]).copy(),cm.loc.copy()))
        return cm
    monkeypatch.setattr(ev,"apply_calibration",capture)
    _write(arts,world,["rel11"],tmp_path,name="shrunk")
    table=pq.read_table(tmp_path/"shrunk.parquet")
    assert any(not np.array_equal(a,b) for a,b in called)
    t=int(fc.ns_column(table,"asof")[0])
    sid=table.column("target_stream")[0].as_py()
    d,h=table.column("d")[0].as_py(),table.column("h")[0].as_py()
    got=predict(member,world[1],[sid],None,asof=t,queries=[Query(d,h)],device="cpu")[0]
    assert got.status=="OK"
    np.testing.assert_allclose(table.column("loc")[0].as_py(),got.forecast.loc,rtol=1e-5,atol=1e-9)
