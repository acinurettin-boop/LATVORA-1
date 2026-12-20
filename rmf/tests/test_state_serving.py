"""Serving from incremental feature states (rmf/state.py, rmf/api.py ``predict_pool(state=...)``, rmf/bundle.py
``predict_bundle(data={bar: FeatureState})``).  CPU, synthetic data, tiny networks.

Under test:
* a two-resolution pool and a bundle served from one ``FeatureState`` per member resolution give the rows of the store
  path, field by field (JSON equality; ``data_version`` included for states built from the same cut stores, excluded for
  states that were appended to), also with one member from a state and the other from its store;
* a REL (``net.rel="xs"``) artifact through the state: equal to the store path after appends of new bars for several
  streams at as-ofs where some markets have closed and others not (the peer statistics read every stream's last bar),
  after save / load, and at an as-of before the state's head;
* a snapshot before the head: every column equal to ``prepare`` on the stores cut at that as-of, the L29 factor equal to
  the sampler's, the stream length and the head at the as-of; the refusals beyond the tail; a state file written before
  the slot history existed (serving at the head unchanged, the slot rewind refused with its cause);
* ``add_streams``: a stream that first appears after the state was built, with bound finer sources, added from its whole
  history -- the state then equals ``prepare`` on the whole store, also after further appends.
"""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from rmf import api
from rmf import trainer
from rmf.api import ApiError, Query, predict, predict_pool
from rmf.bars import validate_bars
from rmf.bundle import BundleError, predict_bundle
from rmf.config import iso_to_ns, load_config
from rmf.features import SLOT_KEY, FeatureConfig, prepare
from rmf.ids import MetaTable
from rmf.sampler import DataConfig, PanelSpec, build_batch
from rmf.state import FeatureState, StateError
from rmf.store import Store, StreamData
from rmf.trainer import load_store_cut
from test_api_pool import ASOF, DAY, HALF, ISSUED, w  # noqa: F401  (fixture)
from test_bundle import b  # noqa: F401  (fixture)
from test_relational_training import DAY_NS, MIN_PEERS, WEIGHTS as REL_WEIGHTS, build_store, planted_parts, rel_cfg, \
    self_cfg
from test_relational_training import ASOF as REL_ASOF
from test_relational_training import H_NS as REL_H_NS
from test_relational_training import sid as rel_sid
from test_state import H_NS, NAMES, Q, _append, _compare, _cut, _fcfg, _state_at, world  # noqa: F401  (fixture)

CPU = api.resolve_device("cpu")


def _fc(art) -> FeatureConfig:
    return FeatureConfig(**api.load_members(art, CPU)[0].art.configs["feature"])


def _drop(obj, keys=("data_version",)):
    """``obj`` with every key of ``keys`` removed at any depth (the data identity of an appended state differs)."""
    if isinstance(obj, dict):
        return {k: _drop(v, keys) for k, v in obj.items() if k not in keys}
    if isinstance(obj, list):
        return [_drop(v, keys) for v in obj]
    return obj


def _js(rows, drop=()) -> str:
    out = []
    for p in rows:
        d = p.to_dict(include_distribution=True)
        if hasattr(p, "extra_warnings"):
            d["extra"] = list(p.extra_warnings)
        if hasattr(p, "to_forecast"):
            d["record"] = dataclasses.asdict(p.to_forecast())
        out.append(_drop(d, drop) if drop else d)
    return json.dumps(out, sort_keys=True, default=str)


def _part(store: Store, lo: int, hi: int, name: str) -> Store:
    """The rows of ``store`` with ``lo < available <= hi`` (streams without such rows are left out)."""
    out = {}
    for s in store.streams:
        sd = store.data(s)
        m = (sd.available > lo) & (sd.available <= hi)
        if m.any():
            out[s] = StreamData(sd.instrument_id, sd.bar_seconds, sd.close_time[m], sd.available[m], sd.revision[m],
                                sd.ohlcv[m], sd.ohlc_present[m], False, sd.available[m].copy())
    return Store(name, store.meta, out)


# ===================================================================================================== pool and bundle
def test_pool_and_bundle_served_from_states_equal_the_store_path(w, b):  # noqa: F811
    a = iso_to_ns(ASOF)
    cut_day = load_store_cut(w.root / "day", a + 1, allow_sealed=True)
    cut_half = load_store_cut(w.root / "half", a + 1, allow_sealed=True)
    st_day = FeatureState.from_store(cut_day, _fc(w.d_arts[0]), tail_bars=96)
    st_half = FeatureState.from_store(cut_half, _fc(w.h_art), tail_bars=96)
    targets = ["ASY00", "ASY01", "ASY02", "ASY03", "NOPE"]
    hs = [HALF, DAY, 3 * DAY, 2 * DAY, 1.5 * DAY]
    kw = dict(asof=ASOF, horizon_seconds=hs, threshold_bps=50.0, device="cpu", issued_at=ISSUED)
    for delay in (0.0, DAY):
        ref = predict_pool([(w.d_arts, cut_day), (w.h_art, cut_half)], targets, delay_seconds=delay, **kw)
        assert sum(p.status == "OK" for p in ref) == (12 if delay == 0.0 else 4)
        assert any(len(p.contributors) == 2 for p in ref) and any(len(p.contributors) == 1 for p in ref)
        got = predict_pool([(w.d_arts, None), (w.h_art, None)], targets, delay_seconds=delay,
                           state={DAY: st_day, HALF: st_half}, **kw)
        assert _js(got) == _js(ref)                                    # every field, data_version included
        mixed = predict_pool([(w.d_arts, cut_day), (w.h_art, None)], targets, delay_seconds=delay, state={HALF: st_half},
                             **kw)
        assert _js(mixed) == _js(ref)
    # the bundle: one FeatureState per member resolution, or a state for one member and the store for the other
    bkw = dict(asof=ASOF, horizon_seconds=hs, threshold_bps=50.0, device="cpu", issued_at=ISSUED)
    for which in ("both", "wide", "lim"):
        bundle = getattr(b, which)
        ref = predict_bundle(bundle, {DAY: cut_day, HALF: cut_half}, targets, **bkw)
        assert _js(predict_bundle(bundle, {DAY: st_day, HALF: st_half}, targets, **bkw)) == _js(ref)
        assert _js(predict_bundle(bundle, {DAY: cut_day, HALF: st_half}, targets, **bkw)) == _js(ref)
    assert any(p.status == "OK" for p in ref)
    # states built 20 days earlier and advanced day by day (12-hour member: twice a day): the same rows but the identity
    d_old = FeatureState.from_store(load_store_cut(w.root / "day", a - 20 * int(DAY * 1e9) + 1, allow_sealed=True),
                                    _fc(w.d_arts[0]), tail_bars=96)
    h_old = FeatureState.from_store(load_store_cut(w.root / "half", a - 20 * int(DAY * 1e9) + 1, allow_sealed=True),
                                    _fc(w.h_art), tail_bars=96)
    step = int(HALF * 1e9)
    for t in range(a - 20 * int(DAY * 1e9), a, step):
        d_old.append(_part(w.day, t, t + step, "dd"))
        h_old.append(_part(w.half, t, t + step, "hd"))
    assert d_old.head_ns == st_day.head_ns and d_old.data_version != st_day.data_version
    ref = predict_pool([(w.d_arts, cut_day), (w.h_art, cut_half)], targets, **kw)
    got = predict_pool([(w.d_arts, None), (w.h_art, None)], targets, state={DAY: d_old, HALF: h_old}, **kw)
    assert _js(got, drop=("data_version",)) == _js(ref, drop=("data_version",)) and _js(got) != _js(ref)
    rb = predict_bundle(b.both, {DAY: cut_day, HALF: cut_half}, targets, **bkw)
    gb = predict_bundle(b.both, {DAY: d_old, HALF: h_old}, targets, **bkw)
    assert _js(gb, drop=("data_version",)) == _js(rb, drop=("data_version",))
    # request errors
    groups = [(w.d_arts, None), (w.h_art, None)]
    for kws, match in (({"state": {DAY: st_day}}, "no store and no state"),
                       ({"state": {DAY: st_day, HALF: st_half, 3600.0: FeatureState(_fc(w.h_art), w.half.meta)}},
                        "no group serves"),
                       ({"state": {DAY: st_half, HALF: st_day}}, "holds streams of bar sizes"),
                       ({"state": {DAY: st_day, HALF: object()}}, "must be a rmf.state.FeatureState"),
                       ({"state": [st_day, st_half]}, "mapping")):
        with pytest.raises(ApiError, match=match):
            predict_pool(groups, targets, **kws, **kw)
    with pytest.raises(ApiError, match="were both given"):
        predict_pool([(w.d_arts, cut_day), (w.h_art, None)], targets, state={DAY: st_day, HALF: st_half}, **kw)
    with pytest.raises(BundleError, match="FeatureState"):
        predict_bundle(b.both, {DAY: st_day, HALF: object()}, targets, **bkw)


# ===================================================================================================== REL through the state
@pytest.fixture(scope="module")
def rel(tmp_path_factory):
    """The planted multi-market daily panel of test_relational_training (markets closing at 21, 15, 9 and 3 h UTC), a
    one-epoch SELF artifact and its REL (``net.rel="xs"``) artifact."""
    root = tmp_path_factory.mktemp("rel_state")
    frames, recs = planted_parts()
    store = build_store(frames, recs)
    spath = str(store.save(root / "store"))
    one = {"train.max_epochs": 1}
    trainer.train(self_cfg(spath, **one), root / "self", device="cpu", weights=REL_WEIGHTS)
    api.train_relational(root / "self" / "model.rmf", rel_cfg(spath, **one), root / "rel", device="cpu",
                         weights=REL_WEIGHTS)
    bars, _ = validate_bars(pd.concat(frames, ignore_index=True), ohlc_tol=1e-6, allow_close_only=True,
                            build_cutoff_ns=None)
    return {"store": store, "bars": bars, "meta": MetaTable.from_dict({"instruments": recs}),
            "art": root / "rel" / "model.rmf", "self": root / "self" / "model.rmf"}


def _rel_cut(rel, lo, hi, name="cut"):
    df = rel["bars"]
    return Store.build(df[(df["available_at"] > lo) & (df["available_at"] <= hi)], rel["meta"], name=name)


def test_rel_artifact_through_the_state_equals_the_store_path(rel, tmp_path):
    art = rel["art"]
    assert api.load_members(art, CPU)[0].net.cfg.rel == "xs"
    fcfg = _fc(art)
    targets = [rel_sid(x) for x in ("XA0", "XA5", "XB3", "XC5", "XT1")]
    ctx = [rel_sid(x) for x in ("XA1", "XA2", "XA3", "XB0", "XB1", "XB2", "XB4", "XC0")]
    qs = [Query(0, 1), Query(1, 1, threshold_bps=20.0), Query(0, 3, confidence=0.5)]
    t_build = REL_ASOF - 12 * DAY_NS

    def both(state, t, context=None, drop=("data_version",)):
        kw = dict(asof=t, queries=qs, device="cpu", issued_at=t)
        cold = predict(art, _rel_cut(rel, -1, t), targets, context, **kw)
        warm = predict(art, None, targets, context, state=state, **kw)
        assert _js(warm, drop=drop) == _js(cold, drop=drop), (t, context)
        return cold

    st = FeatureState.from_store(_rel_cut(rel, -1, t_build), fcfg, tail_bars=64)
    first = both(st, t_build, drop=())                              # not appended: data_version included
    assert sum(p.status == "OK" for p in first) >= 12
    # every 5 hours: the four markets close at 21, 15, 9 and 3 h, so most appends bring new bars for some streams only
    step, n_ok, n_term, loaded = 5 * REL_H_NS, 0, 0, None
    t = t_build
    k = 0
    while t < REL_ASOF + 2 * DAY_NS:
        nxt = t + step
        delta = _rel_cut(rel, t, nxt, "delta")
        got = st.append(delta if delta.streams else {})
        if loaded is not None:
            loaded.append(delta if delta.streams else {})
        t, k = nxt, k + 1
        assert got["bars"] == sum(delta.data(s).n_rows for s in delta.streams)
        if k % 4 == 0 or t >= REL_ASOF:
            for s in ([st] if loaded is None else [st, loaded]):
                rows = both(s, t)
                n_ok += sum(p.status == "OK" for p in rows)
                n_term += sum(p.status == "OK" and p.forecast.n_context_pooled >= MIN_PEERS
                              and p.forecast.selection_method == "xs_market" for p in rows)
                both(s, t, ctx)                                    # an explicit context list (fewer peers for XA0)
                both(s, t, [])                                     # no context: the SELF parent's numbers
        if k == 20:                                                # a serving process restarts warm from its file
            loaded = FeatureState.load(st.save(tmp_path / "rel_state.npz"))
            assert loaded.data_version == st.data_version and loaded.head_ns == st.head_ns
    assert n_ok > 100 and n_term > 50                              # the relational term was on in most OK rows
    # an as-of before the head (between two market closes): the state's rows available then
    for back in (2 * REL_H_NS, 7 * REL_H_NS + 1, 30 * REL_H_NS):
        both(st, st.head_ns - back)
        both(loaded, loaded.head_ns - back, ctx)


# ===================================================================================================== snapshot before the head
def _slot_factor(prep, d, h):
    dcfg = DataConfig.from_config(load_config(overrides=["label.span_slack_seconds=0"]))
    sids = sorted(prep.streams)
    items = [(s, prep.streams[s].close_time.shape[0] - 1, int(prep.streams[s].available[-1])) for s in sids]
    return sids, np.concatenate([build_batch(prep, [it], PanelSpec("p", sids, [], 3600.0), d, h, dcfg, exit_before_ns=None,
                                             with_labels=False, need=frozenset())[SLOT_KEY] for it in items])


def test_snapshot_before_the_head_equals_prepare_on_the_cut_stores(world, tmp_path):  # noqa: F811
    fcfg = _fcfg(world, "yang_zhang", rv=True, funding=True)
    t0 = world["tmax"] - 150 * H_NS
    st = _state_at(world, fcfg, t0, tail_bars=48)
    rng = np.random.default_rng(4)
    t = t0
    while t < world["tmax"]:                                        # blocks of 1 .. 9 hours: the held rows vary 48 .. 96
        nxt = min(t + int(rng.integers(1, 10)) * H_NS, world["tmax"])
        _append(world, st, t, nxt)
        t = nxt
    d, h = np.array([0, 1, 0, 0]), np.array([1, 1, 24, 168])
    head = st.head_ns
    for back in (0, 1, H_NS, 7 * H_NS + 20 * 60 * 10**9, 19 * H_NS, 41 * H_NS):
        a = head - back
        cut_h = Store.build(_cut(world["dfh"], -1, a), world["meta"], name="ch")
        prep = prepare(cut_h, fcfg, sources={Q: Store.build(_cut(world["dff"], -1, a), world["meta"], name="cf")})
        _compare(prep, st.snapshot(a))                              # every column of every stream
        _compare(prep, st.snapshot(a, bars=5))
        assert st.head_at(a) == max(int(p.available[-1]) for p in prep.streams.values())
        assert all(st.n_bars(s, a) == p.close_time.shape[0] for s, p in prep.streams.items())
        sids, want = _slot_factor(prep, d, h)
        np.testing.assert_array_equal(st.slot_log_g(sids, d, h, asof=a), want)
    assert np.abs(want).max() > 0.05
    # refusals: beyond the held rows, and a window longer than the rows held at the as-of
    with pytest.raises(StateError, match="before the state's head .* by more than the tail"):
        st.snapshot(head - 200 * H_NS)
    with pytest.raises(StateError, match="are asked and older bars are no longer held"):
        st.snapshot(head - 10 * H_NS, bars=2 * st.tail_bars)
    # a state file written before the slot history (``slot_prev``) existed: the head is served as before, the rows held
    # at an earlier as-of too, but the slot levels cannot be rewound into those rows -- a clear refusal
    path = st.save(tmp_path / "state.npz")
    with np.load(path, allow_pickle=False) as z:
        packed = {k: z[k] for k in z.files if not k.startswith("tail.slot_prev")}
    header = json.loads(bytes(packed["__header__"]).decode("utf-8"))
    for ent in header["streams"]:
        ent["scalars"].pop("slot_hist_from")
    packed["__header__"] = np.frombuffer(json.dumps(header, sort_keys=True).encode("utf-8"), dtype=np.uint8)
    with open(tmp_path / "old.npz", "wb") as fh:
        np.savez(fh, **packed)
    old = FeatureState.load(tmp_path / "old.npz")
    prep_all = prepare(world["hourly"], fcfg, sources={Q: world["fine"]})
    _compare(prep_all, old.snapshot())
    sids, want = _slot_factor(prep_all, d, h)
    np.testing.assert_array_equal(old.slot_log_g(sids, d, h), want)
    _compare(prepare(Store.build(_cut(world["dfh"], -1, head - 5 * H_NS), world["meta"], name="c5"), fcfg,
                     sources={Q: Store.build(_cut(world["dff"], -1, head - 5 * H_NS), world["meta"], name="f5")}),
             old.snapshot(head - 5 * H_NS))                         # the rows themselves are held
    with pytest.raises(StateError, match="saved without the slot history"):
        old.slot_log_g(sids, d, h, asof=head - 5 * H_NS)


# ===================================================================================================== one-bar appends
@pytest.mark.parametrize("est,kw", [
    ("close", dict(funding=True)),                                         # ladder on without a bound source
    ("yang_zhang", dict(ladder=False, slot_layout="time_of_day")),
    ("yang_zhang", dict(funding=True, vol_warmup_bars=3, har_halflife_days=(0.5, 1.0, 7.0, 30.0, 90.0))),
    ("close", dict(rv=True)),                                              # L26 bound: only the stream without one
])
def test_one_bar_appends_across_streams_are_bit_equal_to_prepare(world, monkeypatch, est, kw):  # noqa: F811
    """The batched one-bar advance (``state._advance_one_bar``: one new bar for each of many streams that read no bound
    finer stream) against ``prepare``: every availability instant appended on its own, every column bit-equal."""
    import rmf.state as S

    calls = []
    real = S._advance_one_bar

    def counted(cfg, ss, *a):
        calls.append(len(ss))
        return real(cfg, ss, *a)

    monkeypatch.setattr(S, "_advance_one_bar", counted)
    fcfg = _fcfg(world, est, **{k: v for k, v in kw.items() if k != "ladder"})
    if "ladder" in kw:
        fcfg = dataclasses.replace(fcfg, ladder=kw["ladder"])
    t0 = world["tmax"] - 120 * H_NS
    hourly0 = Store.build(_cut(world["dfh"], -1, t0), world["meta"], name="h0")
    st = FeatureState.from_store(hourly0, fcfg, tail_bars=200)
    times = np.unique(world["dfh"]["available_at"].to_numpy())
    prev = t0
    for t in times[times > t0]:
        st.append(Store.build(_cut(world["dfh"], prev, int(t)), world["meta"], name="hd"))
        prev = int(t)
    _compare(prepare(world["hourly"], fcfg), st.snapshot())
    assert sum(calls) > 100 and max(calls) == (1 if kw.get("rv") else len(NAMES))


# ===================================================================================================== add_streams
def test_a_stream_that_first_appears_later_is_added_from_its_whole_history(world):  # noqa: F811
    fcfg = _fcfg(world, "yang_zhang", rv=True, funding=True)
    late_inst = NAMES[1]
    late = f"{late_inst}@3600.0"
    dfh, dff = world["dfh"], world["dff"]
    t0 = world["tmax"] - 400 * H_NS
    t1 = world["tmax"] - 150 * H_NS
    others = dfh[dfh["instrument_id"] != late_inst]
    st = FeatureState.from_store(Store.build(_cut(others, -1, t0), world["meta"], name="h0"), fcfg,
                                 sources={Q: Store.build(_cut(dff, -1, t0), world["meta"], name="f0")}, tail_bars=2400)
    for a in range(t0, t1, 24 * H_NS):                             # the state runs without the stream for a while
        b_ = min(a + 24 * H_NS, t1)
        st.append(Store.build(_cut(others, a, b_), world["meta"], name="hd"),
                  sources={Q: Store.build(_cut(dff, a, b_), world["meta"], name="fd")})
    whole = Store.build(_cut(dfh[dfh["instrument_id"] == late_inst], -1, t1), world["meta"], name="late")
    with pytest.raises(StateError, match="first appears .* add_streams"):
        st.append(whole, sources={Q: Store.build(_cut(dff, t1 - H_NS, t1), world["meta"], name="fx")})
    before = st.data_version
    got = st.add_streams(whole, sources={Q: Store.build(_cut(dff, -1, t1), world["meta"], name="fall")})
    assert got["bars"] == whole.data(late).n_rows and got["ladder"] > 0 and got["rv"] > 0
    assert late in st.streams and st.data_version != before
    cut = Store.build(_cut(dfh, -1, t1), world["meta"], name="c1")
    _compare(prepare(cut, fcfg, sources={Q: Store.build(_cut(dff, -1, t1), world["meta"], name="cf")}), st.snapshot())
    for a in range(t1, world["tmax"], 7 * H_NS):                   # then every stream advances together
        _append(world, st, a, min(a + 7 * H_NS, world["tmax"]))
    _compare(prepare(world["hourly"], fcfg, sources={Q: world["fine"]}), st.snapshot())
    with pytest.raises(StateError, match="new streams only"):
        st.add_streams(whole)
    assert st.add_streams({}) == {"bars": 0, "rv": 0, "ladder": 0}
