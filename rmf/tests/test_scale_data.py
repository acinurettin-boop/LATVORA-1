"""Data scale and memory (rmf/bartable.py, the sampler's flat index, api's cold path, rmf/scripts/bench_scale.py).

Under test:
* ``bartable.prepare_streaming`` (a store directory read one stream at a time; rows in RAM or in a memory-mapped table)
  gives ``features.prepare``'s ``Prepared``: every column of every stream bit-equal, the same ``data_version`` and
  ``feature_hash`` -- uncut and cut, with the L26 intraday store, the L31 funding table and an L35 source; the sampler's
  flat index over the table is a VIEW of it (no second copy) with every array equal to the one over the RAM data, and a
  training batch built from either is the same batch (the random stream included);
* ``prepare_streaming(block_rows=...)`` (a stream in blocks) and ``FeatureState.from_store(block_rows=...)`` give the same
  rows as the one-pass versions;
* the inference-only row-wise prefix sums of the flat index over a FeatureState snapshot equal the per-stream loop;
* the cold path of a history-free artifact (through a FeatureState) gives the rows of the prepare path, also for an
  in-memory store holding bars after the as-of; an encoder artifact keeps the prepare path;
* 300-second bars (no versioned profile names this bar size) end to end at the data level: store -> prepare -> state
  (one bar at a time) -> streaming table -> batch, with the time-of-day slot layout of 288 slots;
* anchors of bars published together (``visible_only``), and the anchors as array columns (``anchor_columns``);
* a pinned cheap case of ``bench_scale.py`` (irregular: two calendars, staggered starts, gaps, late bars).
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rmf import api, bartable
from rmf import features as FT
from rmf.api import Query, predict
from rmf.bartable import StoreDir, load_prepared, prepare_streaming
from rmf.config import load_config
from rmf.features import SLOT_KEY, FeatureConfig, prepare
from rmf.ids import MetaTable
from rmf.labels import LabelConfig
from rmf.sampler import (SNAPSHOT_KEY, DataConfig, PanelSpec, _Flat, _get_flat, adjacent_view, anchor_columns, anchors,
                         build_batch,
                         last_visible_mask, sample_queries)
from rmf.state import FeatureState
from rmf.state import SNAPSHOT_KEY as STATE_SNAPSHOT_KEY
from rmf.store import Store, StreamData
from rmf.synthetic import T0_NS
from rmf.trainer import load_store_cut, truncate_prepared
from test_state import H_NS, NAMES, Q, _compare, _cut, _fcfg, models, world  # noqa: F401  (fixtures)

FLAT_ARRAYS = ("X", "ss", "har", "rv", "ladder", "fund", "obs", "close", "avail", "vol", "off", "bar_s", "econ_code")


def _same(a, b, name=""):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape, (name, a.dtype, b.dtype, a.shape, b.shape)
    eq = ((a == b) | ((a != a) & (b != b))) if a.dtype.kind == "f" else (a == b)
    assert eq.all(), (name, int((~eq).sum()))


def _same_prepared(a, b):
    assert set(a.streams) == set(b.streams)
    for sid, ps in a.streams.items():
        assert ps.close_time.shape == b.streams[sid].close_time.shape, sid
    _compare(a, b)
    assert a.data_version == b.data_version and a.feature_hash == b.feature_hash
    for f in ("seasonality", "calendar_har", "rv_state", "rv_data_version", "slot_season", "funding_state",
              "funding_data_version", "ladder", "ladder_halflife_seconds", "ladder_data_versions", "slot_layout"):
        assert getattr(a, f) == getattr(b, f), f


def _same_flat(fa, fb):
    for name in FLAT_ARRAYS:
        x, y = getattr(fa, name), getattr(fb, name)
        if x is None or y is None:
            assert x is None and y is None, name
            continue
        _same(x, y, name)
    for name in ("cs_s", "cq_s", "cn_s", "close_s", "avail_s"):
        assert len(getattr(fa, name)) == len(getattr(fb, name))
        for i, (x, y) in enumerate(zip(getattr(fa, name), getattr(fb, name))):
            _same(x, y, f"{name}[{i}]")
    assert fa.sids == fb.sids and fa.inst == fb.inst


def _dcfg():
    return DataConfig.from_config(load_config(overrides=["label.span_slack_seconds=0"]))


def _lcfg():
    return LabelConfig.from_config(load_config(overrides=["label.span_slack_seconds=0"]))


def _batch(prep, items, panel, seed, end):
    rng = np.random.default_rng(seed)
    dcfg = _dcfg()
    d, h = sample_queries(dcfg, rng)
    return build_batch(prep, items, panel, d, h, dcfg, exit_before_ns=end, rng=rng, augment=True, label_cfg=_lcfg()), rng


def _same_batch(a, b):
    assert set(a) == set(b)
    for k in a:
        if isinstance(a[k], np.ndarray):
            _same(a[k], b[k], k)
        elif k != "meta":
            assert a[k] == b[k], k


# ===================================================================================================== streaming prepare
def test_prepare_streaming_is_prepare(world, tmp_path):  # noqa: F811
    fcfg = _fcfg(world, "yang_zhang", rv=True, funding=True)     # L26 (directory), L31, L35 (source), L24, L29
    world["hourly"].save(tmp_path / "hourly")
    hdir, fdir = tmp_path / "hourly", world["fine_dir"]
    ref = prepare(Store.load(hdir), fcfg, sources={Q: world["fine"]})
    for src in ({Q: fdir}, {Q: StoreDir(fdir)}, {Q: world["fine"]}):
        _same_prepared(ref, prepare_streaming(hdir, fcfg, sources=src))
    tab = prepare_streaming(StoreDir(hdir), fcfg, sources={Q: fdir}, out_dir=tmp_path / "table")
    _same_prepared(ref, tab)
    _same_prepared(ref, load_prepared(tmp_path / "table"))
    x = tab.streams[sorted(tab.streams)[0]].X
    assert isinstance(x, np.memmap) and not x.flags.writeable                   # read-only, on disk
    # the flat index over the table is a VIEW of it, and equal to the one over the RAM data, array by array
    fl_tab, fl_ref = _get_flat(tab), _get_flat(ref)
    assert np.shares_memory(fl_tab.X, x) and np.shares_memory(fl_tab.avail, tab.streams[sorted(tab.streams)[-1]].available)
    assert not np.shares_memory(fl_ref.X, ref.streams[sorted(ref.streams)[0]].X)  # a separate-buffer Prepared: a copy
    _same_flat(fl_tab, fl_ref)
    # ... so a training batch is the same batch, and the generator leaves in the same state
    sids = sorted(ref.streams)
    panel = PanelSpec("P", sids, sids, 3600.0)
    end = world["tmax"] - 100 * H_NS
    items = anchors(ref, panel, end - 400 * H_NS, end)[::7][:64]
    (ba, ra), (bb, rb) = _batch(ref, items, panel, 5, end), _batch(tab, items, panel, 5, end)
    _same_batch(ba, bb)
    assert ra.random() == rb.random()
    # a cut directory = load_store_cut of it (the trainer's loader), the source cut alike
    cut = world["tmax"] - 300 * H_NS
    want = prepare(load_store_cut(hdir, cut, allow_sealed=True), fcfg,
                   sources={Q: load_store_cut(fdir, cut, allow_sealed=True)})
    _same_prepared(want, prepare_streaming(hdir, fcfg, sources={Q: StoreDir(fdir, cut)}, max_available_ns=cut))
    _same_prepared(want, prepare_streaming(StoreDir(hdir, cut), fcfg, sources={Q: StoreDir(fdir, cut)},
                                           out_dir=tmp_path / "cut"))
    # one stream in blocks (the state's recursions; finer bars fed before the block that can see them): the same rows
    _same_prepared(ref, prepare_streaming(hdir, fcfg, sources={Q: fdir}, block_rows=97))
    _same_prepared(ref, prepare_streaming(hdir, fcfg, sources={Q: fdir}, block_rows=500, out_dir=tmp_path / "blocks"))
    early = T0_NS + 260 * H_NS
    _same_prepared(prepare(load_store_cut(hdir, early, allow_sealed=True), fcfg,
                           sources={Q: load_store_cut(fdir, early, allow_sealed=True)}),
                   prepare_streaming(hdir, fcfg, sources={Q: StoreDir(fdir, early)}, max_available_ns=early, block_rows=1))
    # refusals
    with pytest.raises(FileExistsError):
        prepare_streaming(hdir, fcfg, out_dir=tmp_path / "table")
    with pytest.raises(ValueError, match="cuts a store DIRECTORY"):
        prepare_streaming(world["hourly"], fcfg, max_available_ns=cut)
    man = json.loads((hdir / "manifest.json").read_text(encoding="utf-8"))
    (tmp_path / "edited").mkdir()
    for p in hdir.iterdir():
        (tmp_path / "edited" / p.name).write_bytes(p.read_bytes())
    man["data_version"] = "0" * 64
    (tmp_path / "edited" / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match its recorded data_version"):
        prepare_streaming(tmp_path / "edited", fcfg)


def test_adjacent_view_only_for_back_to_back_pieces_of_one_array():
    base = np.arange(40, dtype=np.float32).reshape(20, 2)
    v = adjacent_view([base[0:3], base[3:10], base[10:10], base[10:20]])
    assert v is not None and np.shares_memory(v, base) and v.shape == (20, 2)
    assert adjacent_view([base[0:3], base[4:10]]) is None                          # a hole
    assert adjacent_view([base[3:10], base[0:3]]) is None                          # another order
    assert adjacent_view([base[0:3], base[3:10].copy()]) is None                   # another buffer
    assert adjacent_view([base[:, 0], base[:, 1]]) is None                         # not contiguous


def test_state_from_store_in_blocks_is_from_store(world):  # noqa: F811
    from test_state import N_H

    fcfg = _fcfg(world, "yang_zhang", rv=True, funding=True)
    prep = prepare(world["hourly"], fcfg, sources={Q: world["fine"]})
    one = FeatureState.from_store(world["hourly"], fcfg, sources={Q: world["fine"]}, tail_bars=N_H)
    sids = sorted(prep.streams)
    d, h = np.array([0, 1, 0]), np.array([1, 1, 24])
    for block in (1000, 97):
        st = FeatureState.from_store(world["hourly"], fcfg, sources={Q: world["fine"]}, tail_bars=N_H, block_rows=block)
        _compare(prep, st.snapshot())
        assert st.data_version == one.data_version and st.feature_hash == one.feature_hash and st.head_ns == one.head_ns
        np.testing.assert_array_equal(st.slot_log_g(sids, d, h), one.slot_log_g(sids, d, h))
    with pytest.raises(Exception, match="block_rows"):
        FeatureState.from_store(world["hourly"], fcfg, block_rows=0)


# ===================================================================================================== warm flat index
def test_snapshot_flat_prefix_sums_equal_the_per_stream_loop(world):  # noqa: F811
    assert SNAPSHOT_KEY == STATE_SNAPSHOT_KEY
    fcfg = _fcfg(world, "yang_zhang")
    st = FeatureState.from_store(world["hourly"], fcfg, sources={Q: world["fine"]}, tail_bars=64)
    for bars in (40, None):                       # equal lengths (the warm path), and the whole tail (64 .. 128 rows)
        snap = st.snapshot(None, bars=bars, slot_state=False)
        assert snap._cache.get(SNAPSHOT_KEY) is True
        plain = dataclasses.replace(snap, _cache={})                 # the same data without the snapshot flag
        _same_flat(_get_flat(snap), _Flat(plain))


# ===================================================================================================== cold path
def test_cold_path_of_a_history_free_artifact_equals_the_prepare_path(world, models, monkeypatch, tmp_path):  # noqa: F811
    calls = SimpleNamespace(state=0, prepare=0)
    real_from_store, real_prepare = FeatureState.from_store.__func__, api.prepare

    def from_store(cls, *a, **kw):
        calls.state += 1
        return real_from_store(cls, *a, **kw)

    def counted_prepare(*a, **kw):
        calls.prepare += 1
        return real_prepare(*a, **kw)

    monkeypatch.setattr(FeatureState, "from_store", classmethod(from_store))
    monkeypatch.setattr(api, "prepare", counted_prepare)
    art = models["pooled"]
    fcfg = FeatureConfig(**api.load_members(art, api.resolve_device("cpu"))[0].art.configs["feature"])
    asof = world["tmax"] - 3 * H_NS
    targets = [f"{n}@3600.0" for n in NAMES] + ["NOPE:X:USD@3600.0"]
    kw = dict(asof=asof, queries=[Query(0, 1), Query(1, 1, threshold_bps=25.0), Query(0, 4, confidence=0.5)],
              device="cpu", issued_at=asof)

    def js(rows):
        # ``forecast_key`` (1.1.0, ``latvora-forecast-key/v1``) is built only on the store and state paths; a
        # ``prepared=`` request has no key by contract -- it is checked separately below
        return json.dumps([{**{k: v for k, v in p.to_dict(include_distribution=True).items() if k != "forecast_key"},
                            "extra": list(p.extra_warnings)} for p in rows], sort_keys=True)

    def keyed(rows) -> bool:
        return all((p.to_dict()["forecast_key"] is not None) == (p.status == "OK") for p in rows)

    def unkeyed(rows) -> bool:
        return all(p.to_dict()["forecast_key"] is None for p in rows)

    cut_h = Store.build(_cut(world["dfh"], -1, asof), world["meta"], name="h")
    cut_f = Store.build(_cut(world["dff"], -1, asof), world["meta"], name="f")
    for store, src in ((cut_h, cut_f), (world["hourly"], world["fine"])):    # cut, and with bars after the as-of
        for ctx in (None, [], [f"{NAMES[1]}@3600.0"]):
            n0 = calls.state
            cold = predict(art, store, targets, ctx, sources={Q: src}, **kw)
            assert calls.state == n0 + 1                                     # through a FeatureState
            p0 = calls.prepare
            ref = predict(art, None, targets, ctx, prepared=truncate_prepared(real_prepare(store, fcfg, sources={Q: src}),
                                                                             asof + 1), **kw)
            assert calls.prepare == p0
            assert js(cold) == js(ref) and sum(p.status == "OK" for p in cold) >= 9
            assert keyed(cold) and unkeyed(ref)
    world["hourly"].save(tmp_path / "h")
    a = predict(art, tmp_path / "h", targets, None, sources={Q: world["fine_dir"]}, **kw)
    b = predict(art, None, targets, None, prepared=real_prepare(load_store_cut(tmp_path / "h", asof + 1, allow_sealed=True),
                                                              fcfg, sources={Q: load_store_cut(world["fine_dir"], asof + 1,
                                                                                               allow_sealed=True)}), **kw)
    assert js(a) == js(b) and keyed(a) and unkeyed(b)
    # an encoder artifact (reads windows and pair series) keeps the prepare path
    n0, p0 = calls.state, calls.prepare
    predict(models["encoder"], cut_h, targets, None, **kw)
    assert calls.state == n0 and calls.prepare == p0 + 1


# ===================================================================================================== 300-second bars
def _bars_300(n_streams=4, days=30, seed=3):
    rng = np.random.default_rng(seed)
    b_ns = 300 * 10 ** 9
    n = days * 288
    names = [f"SYN:F{i}:USD" for i in range(n_streams)]
    meta = MetaTable.from_dict({"instruments": [
        {"instrument_id": i, "economic_id": i, "asset_class": "crypto", "quote_currency": "USD", "venue": "SYN",
         "calendar_id": "24x7", "volume_kind": "base", "price_adjustment": "none", "roll_policy": None,
         "effective_from_ns": int(T0_NS), "effective_to_ns": None, "available_at_ns": int(T0_NS), "revision_id": 0}
        for i in names]})
    streams = {}
    for j, iid in enumerate(names):
        ct = T0_NS + (np.arange(n, dtype=np.int64) + 1) * b_ns
        keep = rng.random(n) > 0.03
        keep[: j * 500] = False                                            # staggered starts
        ct = ct[keep]
        m = ct.shape[0]
        tod = (ct % (86_400 * 10 ** 9)) / (86_400 * 10 ** 9)
        c = 50.0 * np.exp(np.cumsum(0.001 * (1 + np.sin(2 * np.pi * tod)) * rng.standard_normal(m)))
        o = np.concatenate([[c[0]], c[:-1]])
        ov = np.column_stack([o, np.maximum(o, c) * 1.0004, np.minimum(o, c) * 0.9996, c, np.exp(rng.standard_normal(m))])
        av = ct + rng.integers(0, 60, m) * 10 ** 9                         # published within a minute of the close
        streams[f"{iid}@300.0"] = StreamData(iid, 300.0, ct, av, np.zeros(m, dtype=np.int32), ov, np.ones(m, dtype=bool),
                                             False, av.copy())
    return Store("b300", meta, streams)


def test_300_second_bars_end_to_end_at_the_data_level(tmp_path):
    store = _bars_300()
    base = FeatureConfig.from_config(load_config(overrides=["label.span_slack_seconds=0"]))
    fcfg = dataclasses.replace(base, slot_season=True, calendar_har=True, seasonality=True, extra_scale_features=True,
                               vol_estimator="yang_zhang")
    assert FT.slot_layout(300.0, "auto") == ("time_of_day", 288)
    prep = prepare(store, fcfg)
    # the state: built a week before the end, then every availability instant appended on its own
    t_end = max(int(store.data(s).available[-1]) for s in store.streams)
    t0 = t_end - 7 * 86_400 * 10 ** 9

    def part(lo, hi):
        out = {}
        for s in store.streams:
            sd = store.data(s)
            m = (sd.available > lo) & (sd.available <= hi)
            if m.any():
                out[s] = StreamData(sd.instrument_id, 300.0, sd.close_time[m], sd.available[m], sd.revision[m],
                                    sd.ohlcv[m], sd.ohlc_present[m], False, sd.available[m].copy())
        return Store("p", store.meta, out)

    st = FeatureState.from_store(part(-1, t0), fcfg, tail_bars=4000)
    times = np.unique(np.concatenate([store.data(s).available for s in store.streams]))
    prev = t0
    for t in times[times > t0][:600]:
        st.append(part(prev, int(t)))
        prev = int(t)
    st.append(part(prev, t_end))
    _compare(prep, st.snapshot())
    store.save(tmp_path / "s")
    _same_prepared(prep, prepare_streaming(tmp_path / "s", fcfg, out_dir=tmp_path / "t"))
    # a batch: the 288-slot factor of the label window, equal to the state's
    sids = store.streams
    panel = PanelSpec("P300", sids, sids, 300.0)
    dcfg = _dcfg()
    items = [(s, prep.streams[s].close_time.shape[0] - 1, int(prep.streams[s].available[-1])) for s in sids]
    d, h = np.array([0, 1, 0]), np.array([1, 12, 288])
    batch = build_batch(prep, items, panel, d, h, dcfg, exit_before_ns=None, with_labels=False)
    g = batch[SLOT_KEY]
    assert g.shape == (len(sids), 3) and np.isfinite(g).all() and np.abs(g).max() > 0.01
    np.testing.assert_array_equal(st.slot_log_g(batch["target_sid"], d, h), g)
    tr = anchors(prep, panel, int(times[0]), t0, stride=5)
    b, _ = _batch(prep, tr[:128], panel, 2, t0)
    assert b["tgt_x"].shape[0] == 128 and np.isfinite(b["y"][b["y_valid"]]).all()


# ===================================================================================================== bars published together
def test_visible_only_anchors_leave_out_bars_published_together():
    av = np.array([10, 20, 20, 20, 30, 45, 45, 50], dtype=np.int64)
    np.testing.assert_array_equal(last_visible_mask(av), [1, 0, 0, 1, 1, 0, 1, 1])
    store = _bars_300(n_streams=2, days=4)
    sd = store.data(store.streams[0])
    late = sd.available.copy()
    late[100:110] = late[110]                                               # ten bars published with bar 110
    streams = {store.streams[0]: dataclasses.replace(sd, available=late, first_avail=late.copy()),
               store.streams[1]: store.data(store.streams[1])}
    tied = Store("tied", store.meta, streams)
    base = FeatureConfig.from_config(load_config(overrides=["label.span_slack_seconds=0"]))
    prep = prepare(tied, base)
    panel = PanelSpec("P", tied.streams, tied.streams, 300.0)
    lo, hi = int(late[20]), int(late[-5])
    every = anchors(prep, panel, lo, hi)
    vis = anchors(prep, panel, lo, hi, visible_only=True)
    gone = set(every) - set(vis)
    assert {(s, k) for s, k, _ in gone} == {(store.streams[0], k) for k in range(100, 110)} and len(vis) == len(every) - 10
    assert [x for x in every if x not in gone] == vis                       # otherwise the same list, in order
    names, si, kk, aa = anchor_columns(prep, panel, lo, hi, visible_only=True)     # the same anchors as columns
    assert si.dtype == np.int32 and kk.dtype == aa.dtype == np.int64
    assert list(zip([names[i] for i in si.tolist()], kk.tolist(), aa.tolist())) == vis
    with pytest.raises(ValueError, match="not the last bar visible"):
        build_batch(prep, [x for x in every if x in gone][:4], panel, np.array([0]), np.array([1]), _dcfg(),
                    exit_before_ns=None, with_labels=False)
    build_batch(prep, vis[:64], panel, np.array([0]), np.array([1]), _dcfg(), exit_before_ns=None, with_labels=False)
    plain = _bars_300(n_streams=2, days=4)                                   # no ties: the same list as before
    p2 = prepare(plain, base)
    assert anchors(p2, panel, lo, hi, visible_only=True, stride=3) == anchors(p2, panel, lo, hi, stride=3)


# ===================================================================================================== bench_scale (pinned)
def test_bench_scale_irregular_case_is_pinned(tmp_path):
    import torch

    path = Path(__file__).resolve().parents[1] / "scripts" / "bench_scale.py"
    spec = importlib.util.spec_from_file_location("bench_scale_test", path)
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)
    args = SimpleNamespace(scratch=str(tmp_path), mem_limit_gb=0, stages=None, years=3.0, batches=4, batch=128,
                           targets=6, list_max=5_000_000, df_max=1_000_000)
    threads = torch.get_num_threads()
    try:
        rows = bs.run_case("irr:6", args)
    finally:
        torch.set_num_threads(threads)
    by = {r["stage"]: r for r in rows if "stage" in r}
    assert by["generate"]["bars"] == 71791 and by["generate"]["bars_sharing_availability"] == 1362
    # the list of every observed bar holds the tied bars; the trainer's anchors (trainer.anchor_arrays) are
    # the visible bars only, so its batches build (before the fix they stopped at "not the last bar visible")
    assert by["anchors_list"]["anchors"] == 53825
    assert by["anchors_array"]["anchors"] == by["batches_visible_only"]["anchors"] == 52780
    assert "error" not in by["batches"] and "error" not in by["batches_visible_only"]
    assert by["prepare_stream"]["equal_to_prepare"] is True
    assert by["flat"]["flat_is_view"] is False and by["flat_table"]["flat_is_view"] is True
    assert by["predict_cold"]["equal_to_prepare_path"] is True and by["predict_warm"]["equal_to_cold"] is True
    assert by["state_build_blocks"]["equal_to_one_pass"] is True and by["store_build_dataframe"]["same_data_version"] is True
    assert all("error" not in r for k, r in by.items() if k not in ("batches", "batches_table"))
