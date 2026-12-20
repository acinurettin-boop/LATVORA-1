"""Incremental feature state (F11; rmf/state.py).

Synthetic hourly streams built from a 15-minute path, with missing bars, bars without OHLC, late-available bars on both
resolutions, very late fine bars, an instrument whose fine data begins later and one without fine data.  Contract under
test: every column of ``PreparedStream`` held by the state is bit-equal to ``features.prepare`` on the same bars -- built in
one pass, appended in blocks, appended one bar at a time, and after a save / load round trip -- for the close and the
Yang-Zhang estimator with calendar HAR (L24), the intraday RV store (L26), slot seasonality (L29), the funding table (L31)
and the ladder with a bound finer source (L35); the as-of rules (a finer bar an appended target bar could have seen is
refused; a snapshot before the head is served from the held rows, and refused beyond the tail); ``api.predict(state=...)``
equals ``api.predict`` through the store.
"""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import release_shape as RS
from rmf import api, trainer
from rmf.api import ApiError, Query, predict
from rmf.calibration import ProtocolWeights
from rmf.config import load_config
from rmf.features import SLOT_KEY, FeatureConfig, prepare
from rmf.ids import MetaTable
from rmf.sampler import DataConfig, PanelSpec, build_batch
from rmf.state import DEFAULT_TAIL_BARS, FeatureState, StateError, load_store_since
from rmf.store import Store
from rmf.synthetic import T0_NS

Q, H = 900.0, 3600.0
Q_NS, H_NS = int(Q * 1e9), int(H * 1e9)
N_H = 100 * 24                                  # hourly bars per instrument (100 days)
NAMES = ("SYN:I0:USD", "SYN:I1:USD", "SYN:I2:USD", "SYN:I3:USD", "SYN:I4:USD")
NO_FINE = "SYN:I4:USD"                         # no 15-minute stream at all
LATE_FINE = "SYN:I3:USD"                       # its 15-minute data begins after a third of the history
PANEL = "P-STATE"
SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-03-01T00:00:00+00:00",
         "validation_start": "2015-03-01T00:00:00+00:00", "validation_end": "2015-03-25T00:00:00+00:00"}
WEIGHTS = ProtocolWeights({(PANEL, 0, 1): 1.0, (PANEL, 0, 4): 1.0, (PANEL, 1, 1): 1.0})
COLS = ("close_time", "available", "logc", "vol", "X", "obs", "ohlc_present", "scale_state", "vol_fallback", "vol_ref",
        "har_state", "rv_state", "slot_state", "funding_state", "ladder_state")
QS = [Query(0, 1), Query(1, 1, threshold_bps=25.0), Query(0, 4, confidence=0.5)]


def _records(ids):
    return {"instruments": [
        {"instrument_id": i, "economic_id": i, "asset_class": "crypto", "quote_currency": "USD", "venue": "SYN",
         "calendar_id": "24x7", "volume_kind": "base", "price_adjustment": "none", "roll_policy": None,
         "effective_from_ns": int(T0_NS), "effective_to_ns": None, "available_at_ns": int(T0_NS), "revision_id": 0}
        for i in ids]}


def _frames(seed=3):
    """(hourly frame, 15-minute frame): the hourly bars are aggregated from the 15-minute path."""
    rng = np.random.default_rng(seed)
    fine, coarse = [], []
    for i, name in enumerate(NAMES):
        n = N_H * 4
        ct = T0_NS + (np.arange(n, dtype=np.int64) + 1) * Q_NS
        hour = (ct % (24 * H_NS)) // H_NS
        sig = 0.002 * np.where((hour >= 12) & (hour < 18), 2.5, 1.0) * np.exp(0.4 * np.sin(2 * np.pi * np.arange(n) / 700.0 + i))
        c = 100.0 * (i + 1) * np.exp(np.cumsum(sig * rng.standard_normal(n)))
        o = np.concatenate([[c[0]], c[:-1]]) * np.exp(0.0002 * rng.standard_normal(n))
        hi = np.maximum(o, c) * np.exp(np.abs(0.0005 * rng.standard_normal(n)))
        lo = np.minimum(o, c) * np.exp(-np.abs(0.0005 * rng.standard_normal(n)))
        v = np.exp(rng.standard_normal(n)) * 10.0
        v[rng.random(n) < 0.03] = 0.0
        av = ct.copy()
        av[rng.random(n) < 0.02] += 20 * 60 * 10**9          # late: after the hourly bar a 4th quarter closes in
        av[rng.random(n) < 0.004] += 5 * H_NS                # very late: after several later hourly bars
        av = np.maximum.accumulate(av)
        keep = rng.random(n) >= 0.03                         # missing 15-minute bars
        if name == LATE_FINE:
            keep[: n // 3] = False
        f = pd.DataFrame({"instrument_id": name, "bar_seconds": Q, "bar_close": ct, "available_at": av, "open": o,
                          "high": hi, "low": lo, "close": c, "volume": v})
        f.loc[rng.random(n) < 0.02, ["open", "high", "low"]] = np.nan      # close-only bars
        if name != NO_FINE:
            fine.append(f[keep])
        hct = T0_NS + (np.arange(N_H, dtype=np.int64) + 1) * H_NS
        hav = hct.copy()
        hav[rng.random(N_H) < 0.02] += 10 * 60 * 10**9       # late hourly bars
        hav = np.maximum.accumulate(hav)
        g = pd.DataFrame({"instrument_id": name, "bar_seconds": H, "bar_close": hct, "available_at": hav,
                          "open": o.reshape(N_H, 4)[:, 0], "high": hi.reshape(N_H, 4).max(1),
                          "low": lo.reshape(N_H, 4).min(1), "close": c.reshape(N_H, 4)[:, 3],
                          "volume": v.reshape(N_H, 4).sum(1)})
        g.loc[rng.random(N_H) < 0.02, ["open", "high", "low"]] = np.nan
        hkeep = rng.random(N_H) >= 0.04                      # missing hourly bars
        hkeep[-30:] = True                                   # ... but every stream is current at the end
        coarse.append(g[hkeep])
    return pd.concat(coarse, ignore_index=True), pd.concat(fine, ignore_index=True)


def _funding_frame():
    rng = np.random.default_rng(8)
    rows = []
    for name in NAMES[:2]:                                   # two instruments have a perpetual
        t = T0_NS + (np.arange(3 * 60, dtype=np.int64) + 1) * 8 * H_NS      # every 8 hours for 60 days (then it stops)
        rows.append(pd.DataFrame({"instrument_id": name, "funding_time": t, "available_at": t + 60 * 10**9,
                                  "funding_interval_hours": 8.0, "funding_rate": 1e-4 * rng.standard_normal(t.shape[0])}))
    return pd.concat(rows, ignore_index=True)


def _cut(df, lo, hi):
    return df[(df["available_at"] > lo) & (df["available_at"] <= hi)]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("state")
    dfh, dff = _frames()
    meta = MetaTable.from_dict(_records(NAMES))
    fine = Store.build(dff, meta, name="fine")
    fine.save(root / "fine")
    hourly = Store.build(dfh, meta, name="hourly")
    _funding_frame().to_parquet(root / "funding.parquet")
    return {"root": root, "dfh": dfh, "dff": dff, "meta": meta, "fine": fine, "hourly": hourly,
            "fine_dir": (root / "fine").as_posix(), "funding": (root / "funding.parquet").as_posix(),
            "tmax": int(max(dfh["available_at"].max(), dff["available_at"].max()))}


def _fcfg(world, est="close", rv=False, funding=False, **kw) -> FeatureConfig:
    base = FeatureConfig.from_config(load_config(overrides=["label.span_slack_seconds=0"]))
    return replace(base, calendar_har=True, slot_season=True, seasonality=True, ladder=True, extra_scale_features=True,
                   vol_estimator=est, rv_store=world["fine_dir"] if rv else "",
                   funding_table=world["funding"] if funding else "", **kw)


def test_rejected_append_keeps_all_target_rows_and_metadata(make_world):
    data = make_world(n_streams=2, n_bars=60)
    sids = data.store.streams
    limit = data.store.data(sids[0]).available[49]
    initial = Store.build(data.bars[data.bars["available_at"] <= limit], data.meta, name="prefix")
    next_rows = Store.build(data.bars[(data.bars["available_at"] > limit) &
                                     (data.bars["available_at"] <= limit + 2 * 86_400_000_000_000)],
                            data.meta, name="update")
    st = FeatureState.from_store(initial, data.fcfg)
    late = next_rows.data(sids[1])
    bad_times = late.available.copy()
    bad_times[0] = bad_times[1] + 1
    bad_rows = {sids[0]: next_rows.data(sids[0]), sids[1]: replace(late, available=bad_times)}
    before = (st.head_ns, st.data_version, st.meta, [st.n_bars(s) for s in sids])

    with pytest.raises(StateError, match="availability must not decrease"):
        st.append(bad_rows, meta=MetaTable.from_dict({"instruments": []}))
    assert (st.head_ns, st.data_version, st.meta, [st.n_bars(s) for s in sids]) == before
    assert st.n_appends == 0
    assert st.append(next_rows)["bars"] == 4
    expected = FeatureState.from_store(initial, data.fcfg)
    expected.append(next_rows)
    assert st.data_version == expected.data_version
    for sid in sids:
        for actual, want in zip(st.stream_identity(sid), expected.stream_identity(sid), strict=True):
            np.testing.assert_array_equal(actual, want)


def test_rejected_ladder_source_leaves_earlier_pending_sources_untouched(world):
    st = FeatureState.from_store(world["hourly"], _fcfg(world))
    future = world["dff"].iloc[[0]].copy()
    future[["bar_close", "available_at"]] = st.head_ns + Q_NS
    past = world["dff"].loc[world["dff"]["instrument_id"] == NAMES[1]].iloc[[0]]
    sources = Store.build(pd.concat([future, past]), world["meta"], name="ladder-update")
    with pytest.raises(StateError, match="cannot be added afterwards"):
        st.append({}, sources={Q: sources})
    assert st.source_heads() == {}
    assert st.ladder_data_versions == {}
    assert st.n_appends == 0
    valid_source = Store.build(future, world["meta"], name="ladder-update")
    assert st.append({}, sources={Q: valid_source})["ladder"] == 1


def test_append_cannot_publish_bar_before_its_close(make_world):
    data = make_world(n_streams=2, n_bars=60)
    sid = data.store.streams[0]
    stream = data.store.data(sid)
    limit = stream.available[49]
    initial = Store.build(data.bars[data.bars["available_at"] <= limit], data.meta, name="prefix")
    st = FeatureState.from_store(initial, data.fcfg)
    n = slice(50, 51)
    premature = replace(stream, close_time=stream.close_time[n], available=stream.close_time[n] - 1,
                        ohlcv=stream.ohlcv[n], ohlc_present=stream.ohlc_present[n])
    with pytest.raises(StateError, match="availability precedes bar close"):
        st.append({sid: premature})
    assert st.head_ns == limit and st.n_bars(sid) == 50


def _same(a, b, name):
    if a is None or b is None:
        assert a is None and b is None, name
        return
    assert a.dtype == b.dtype and a.shape == b.shape, (name, a.dtype, b.dtype, a.shape, b.shape)
    eq = ((a == b) | ((a != a) & (b != b))) if a.dtype.kind == "f" else (a == b)
    assert eq.all(), (name, int((~eq).sum()))


def _compare(prep, snap):
    """Every column of every stream: the snapshot's rows are the LAST rows of ``prepare``'s, bit for bit."""
    assert set(snap.streams) == set(prep.streams)
    for sid, ps in prep.streams.items():
        ss = snap.streams[sid]
        m = ss.close_time.shape[0]
        assert m == min(ps.close_time.shape[0], m)
        for col in COLS:
            a, b = getattr(ps, col), getattr(ss, col)
            _same(None if a is None else a[len(a) - m:], b, f"{sid}:{col}")


def _state_at(world, fcfg, t0, **kw):
    return FeatureState.from_store(Store.build(_cut(world["dfh"], -1, t0), world["meta"], name="h0"), fcfg,
                                   sources={Q: Store.build(_cut(world["dff"], -1, t0), world["meta"], name="f0")}, **kw)


def _append(world, st, lo, hi, with_sources=True):
    nb, nf = _cut(world["dfh"], lo, hi), _cut(world["dff"], lo, hi)
    kw = {}
    if with_sources and len(nf):
        kw["sources"] = {Q: Store.build(nf, world["meta"], name="fd")}
    return st.append(Store.build(nb, world["meta"], name="hd") if len(nb) else {}, **kw)


# ----------------------------------------------------------------------------------------------------- equality
@pytest.mark.parametrize("est,rv,funding", [("close", False, False), ("close", True, True), ("yang_zhang", False, True),
                                            ("yang_zhang", True, False)])
def test_state_rows_are_bit_equal_to_prepare(world, est, rv, funding):
    fcfg = _fcfg(world, est, rv, funding)
    prep = prepare(world["hourly"], fcfg, sources={Q: world["fine"]})
    # the cases the definition is about are present in the data
    lad = np.concatenate([p.ladder_state for p in prep.streams.values()])
    assert 0.2 < lad[:, -1].mean() < 0.95 and (prep.streams[f"{NO_FINE}@3600.0"].ladder_state[:, -1] == 0).all()
    assert any(np.isfinite(p.slot_state[:, 0]).sum() > 1000 for p in prep.streams.values())
    if rv:
        assert all((p.rv_state[:, -1] > 0).mean() > 0.3 for s, p in prep.streams.items() if NO_FINE not in s)
    if funding:
        assert (prep.streams[f"{NAMES[0]}@3600.0"].funding_state[:, 3] > 0).mean() > 0.3
    # ---- one pass over the whole history
    full = FeatureState.from_store(world["hourly"], fcfg, sources={Q: world["fine"]}, tail_bars=N_H)
    _compare(prep, full.snapshot())
    assert full.data_version == world["hourly"].data_version and full.feature_hash == prep.feature_hash
    assert full.head_ns == max(int(p.available[-1]) for p in prep.streams.values())
    assert all(full.n_bars(s) == p.close_time.shape[0] for s, p in prep.streams.items())
    # ---- a state at an earlier time, advanced in blocks of availability (1 hour .. 40 hours; sources in the same call)
    t0 = T0_NS + 700 * H_NS
    st = _state_at(world, fcfg, t0, tail_bars=N_H)
    rng = np.random.default_rng(1)
    edges = [t0]
    while edges[-1] < world["tmax"]:
        edges.append(edges[-1] + int(rng.choice([1, 1, 1, 2, 7, 40])) * H_NS)
    for a, b in zip(edges[:-1], edges[1:]):
        _append(world, st, a, b)
    _compare(prep, st.snapshot())
    assert st.head_ns == full.head_ns and st.data_version != full.data_version and st.n_appends == len(edges) - 1
    # the default tail: the last rows only, the same bits
    small = _state_at(world, fcfg, t0)
    _append(world, small, t0, world["tmax"])
    snap = small.snapshot()
    assert all(p.close_time.shape[0] <= 2 * DEFAULT_TAIL_BARS for p in snap.streams.values())
    _compare(prep, snap)
    _compare(prep, small.snapshot(bars=7))
    sid0 = f"{NAMES[0]}@3600.0"
    sub = small.snapshot(bars=7, streams=[sid0, "NOPE@3600.0", sid0], copy=True)        # unknown ids are left out
    assert list(sub.streams) == [sid0] and sub.streams[sid0].X.shape == (7, fcfg.n_features)
    _same(prep.streams[sid0].X[-7:], sub.streams[sid0].X, "subset")
    bare = small.snapshot(slot_state=False)                  # without the L29 columns (api.predict takes the factor apart)
    assert not bare.slot_season and all(p.slot_state is None for p in bare.streams.values())
    _same(prep.streams[sid0].ladder_state[-bare.streams[sid0].X.shape[0]:], bare.streams[sid0].ladder_state, "bare")


@pytest.mark.parametrize("kw", [
    dict(har_halflife_days=(0.5, 1.0, 7.0, 30.0, 90.0), rv_halflife_bars=(2.0, 8.0)),      # list lengths
    dict(slot_layout="time_of_day"),                                                       # an explicit layout (#23)
    dict(ladder_halflife_seconds=(900.0, 7200.0, 86400.0), slot_halflife_days=3.0, vol_warmup_bars=3),
])
def test_state_follows_the_feature_config(world, kw):
    fcfg = _fcfg(world, "yang_zhang", rv=True, funding=True, **kw)
    prep = prepare(world["hourly"], fcfg, sources={Q: world["fine"]})
    t0 = T0_NS + 900 * H_NS
    st = _state_at(world, fcfg, t0, tail_bars=N_H)
    for a in range(t0, world["tmax"], 13 * H_NS):
        _append(world, st, a, min(a + 13 * H_NS, world["tmax"]))
    _compare(prep, st.snapshot())
    assert st.snapshot().n_q == prep.n_q


def test_state_appended_one_bar_at_a_time_and_saved_in_between(world, tmp_path):
    fcfg = _fcfg(world, "yang_zhang", rv=True, funding=True)
    prep = prepare(world["hourly"], fcfg, sources={Q: world["fine"]})
    t0 = world["tmax"] - 150 * H_NS
    st = _state_at(world, fcfg, t0, tail_bars=64)
    times = np.unique(np.concatenate([world["dfh"]["available_at"].to_numpy(), world["dff"]["available_at"].to_numpy()]))
    times = times[times > t0]
    half = len(times) // 2
    prev = t0
    for t in times[:half]:                       # every availability instant on its own: 15-minute and hourly arrivals
        _append(world, st, prev, int(t))
        prev = int(t)
    path = st.save(tmp_path / "state.npz")
    with pytest.raises(FileExistsError):
        st.save(path)
    st.save(path, overwrite=True)
    back = FeatureState.load(path)               # a serving process restarts warm
    assert back.data_version == st.data_version and back.head_ns == st.head_ns and back.streams == st.streams
    assert back.feature_hash == st.feature_hash and back.tail_bars == 64
    for t in times[half:]:
        for s in (st, back):
            _append(world, s, prev, int(t))
        prev = int(t)
    _compare(prep, st.snapshot())
    _compare(prep, back.snapshot())
    assert back.data_version == st.data_version
    with np.load(path, allow_pickle=False) as z:                                   # numeric arrays + one JSON header
        assert all(z[k].dtype.kind in "iufb" for k in z.files)
        assert json.loads(bytes(z["__header__"]).decode("utf-8"))["format"] == "rmf-feature-state/v1"


def test_store_delta_loader_feeds_append(world, tmp_path):
    fcfg = _fcfg(world)
    world["hourly"].save(tmp_path / "hourly")
    t0 = world["tmax"] - 60 * H_NS
    st = _state_at(world, fcfg, t0, tail_bars=128)
    heads = st.source_heads()                    # the earliest "latest available" of the bound 15-minute streams
    assert set(heads) == {Q} and 0 < heads[Q] <= t0 and 0 < st.head_ns <= t0
    got = st.append(load_store_since(tmp_path / "hourly", st.head_ns),
                    sources={Q: load_store_since(world["fine_dir"], heads[Q])})
    assert got["bars"] == len(_cut(world["dfh"], t0, world["tmax"])) > 0 and got["ladder"] > 0
    _compare(prepare(world["hourly"], fcfg, sources={Q: world["fine"]}), st.snapshot())
    # appending the whole store again adds nothing (rows the state holds are skipped)
    assert st.append(world["hourly"], sources={Q: world["fine"]}) == {"bars": 0, "rv": 0, "ladder": 0}


def test_ladder_source_version_changes_only_when_a_role_adds_rows(world):
    cutoff = T0_NS + 40 * H_NS
    state = _state_at(world, _fcfg(world), cutoff, tail_bars=64)
    fine = Store.build(_cut(world["dff"], -1, cutoff), world["meta"], name="fine-prefix")
    future = Store.build(_cut(world["dff"], cutoff, cutoff + H_NS), world["meta"], name="new-fine")

    hashes = (state.feature_hash, dict(state.ladder_data_versions))
    assert state.append({}, sources={Q: fine})["ladder"] == 0
    assert (state.feature_hash, state.ladder_data_versions) == hashes

    assert state.append({}, sources={Q: future, 60.0: fine})["ladder"] > 0
    assert state.feature_hash != hashes[0]
    assert state.ladder_data_versions[Q] != hashes[1][Q]
    assert 60.0 not in state.ladder_data_versions


# ----------------------------------------------------------------------------------------------------- as-of rules
def test_out_of_order_and_ahead_of_asof_are_refused(world):
    fcfg = _fcfg(world)
    t0 = world["tmax"] - 80 * H_NS
    t1 = t0 + 30 * H_NS
    st = _state_at(world, fcfg, t0, tail_bars=64)
    _append(world, st, t0, t1, with_sources=False)           # the target bars first, WITHOUT their finer bars ...
    with pytest.raises(StateError, match="visible at an already appended target bar"):
        st.append({}, sources={Q: Store.build(_cut(world["dff"], t0, t1), world["meta"], name="late")})
    # an as-of before the head is served from the rows held at it (test_state_serving.py); beyond the tail it is refused
    assert st.snapshot(st.head_ns - 1).streams
    with pytest.raises(StateError, match="before the state's head .* by more than the tail"):
        st.snapshot(st.head_ns - 300 * H_NS)       # 2 * tail_bars rows at most are held
    assert st.snapshot(st.head_ns).streams and st.snapshot("2030-01-01T00:00:00+00:00").streams
    with pytest.raises(StateError, match="feature.ladder is off"):
        FeatureState.from_store(world["hourly"], replace(fcfg, ladder=False)).append({}, sources={Q: world["fine"]})
    with pytest.raises(StateError, match="strictly increase"):
        bad = world["hourly"].data(f"{NAMES[0]}@3600.0")
        s2 = FeatureState(fcfg, world["meta"])
        s2.append({f"{NAMES[0]}@3600.0": replace(bad, close_time=bad.close_time[::-1].copy())})
    with pytest.raises(StateError, match="tail_bars"):
        FeatureState(fcfg, world["meta"], tail_bars=1)
    # a stream that first appears after the state was built: its finer-source history cannot be replayed
    new = replace(world["hourly"].data(f"{NAMES[0]}@3600.0"), instrument_id="SYN:NEW:USD")
    with pytest.raises(StateError, match="first appears"):
        _state_at(world, fcfg, t0, tail_bars=64).append({"SYN:NEW:USD@3600.0": new})
    plain = FeatureState.from_store(world["hourly"], replace(fcfg, ladder=False), tail_bars=64)     # no finer source at all
    assert plain.append({"SYN:NEW:USD@3600.0": new})["bars"] == new.n_rows and plain.n_bars("SYN:NEW:USD@3600.0") == new.n_rows
    one = prepare(Store("one", world["meta"], {"SYN:NEW:USD@3600.0": new}), replace(fcfg, ladder=False))
    _same(one.streams["SYN:NEW:USD@3600.0"].X[-64:], plain.snapshot().streams["SYN:NEW:USD@3600.0"].X, "new stream")


def test_slot_log_g_is_the_samplers_factor_whatever_the_tail(world):
    fcfg = _fcfg(world)
    prep = prepare(world["hourly"], fcfg, sources={Q: world["fine"]})
    cfg = load_config(overrides=["label.span_slack_seconds=0"])
    dcfg = DataConfig.from_config(cfg)
    sids = sorted(prep.streams)
    d, h = np.array([0, 1, 0, 0]), np.array([1, 1, 24, 168])
    items = [(s, prep.streams[s].close_time.shape[0] - 1, int(prep.streams[s].available[-1])) for s in sids]
    want = np.concatenate([build_batch(prep, [it], PanelSpec("p", sids, [], H), d, h, dcfg, exit_before_ns=None,
                                       with_labels=False, need=frozenset())[SLOT_KEY] for it in items])
    assert np.abs(want).max() > 0.05
    for tail in (8, 64, N_H):                    # 8 bars: far fewer than the 168 hour-of-week slots
        st = FeatureState.from_store(world["hourly"], fcfg, sources={Q: world["fine"]}, tail_bars=tail)
        np.testing.assert_array_equal(st.slot_log_g(sids, d, h), want)


# ----------------------------------------------------------------------------------------------------- the API
def _train_cfg(world, **extra):
    exp = {
        "schema_version": "rmf-config/v1",
        "data": {"lookback": 16, "context_lookback": 16, "pair_window": 32, "min_observed": 8, "horizon_max": 4,
                 "eval_dh": [[0, 1], [0, 4], [1, 1]], "batch": 32, "horizons_per_step": 2, "delays": [0, 1],
                 "row_stride": 6, "placebo": {"shift_min_bars": 5, "shift_max_bars": 40}},
        "feature": {"slot_season": True, "calendar_har": True, "seasonality": True, "ladder": True,
                    "vol_estimator": "yang_zhang", "extra_scale_features": True},
        "net": {**RS.net_section("self"), "mixture_k": 3},         # the release network (purge phase 2 re-base)
        "train": {"max_epochs": 1, "patience": 5, "warmup_steps": 5, "seed": 11, "deterministic": True},
        "label": {"span_slack_seconds": 0.0},
        "artifact": {"schema": "v2"},
        "device": {"name": "cpu"},
        "panels": [{"name": PANEL, "path": "<memory>", "bar_seconds": H,
                    "sources": [{"bar_seconds": Q, "path": world["fine_dir"]}]}],
        "split": SPLIT,
    }
    for k, v in extra.items():
        sec, key = k.split("__")
        exp.setdefault(sec, {})[key] = v
    return load_config(exp, command="train")


@pytest.fixture(scope="module")
def models(world):
    root = world["root"]
    trainer.train(_train_cfg(world), root / "pooled", device="cpu", weights=WEIGHTS, store=world["hourly"])
    # the ENCODER network (pilot: family D relational, conditional head, free location / scale / drift; removed in the
    # network phase), asked for explicitly with every key it had before the release re-base of _train_cfg
    enc = _train_cfg(world, net__mode="relational", net__head_shape="conditional", net__loc_mode="free",
                     net__head_scale="free", net__drift_mode="free", net__scale_skip="none", net__shape_state=False,
                     net__loc_own=False, net__d_model=16, net__heads=2, net__layers=2, net__r_latent=4, net__pair_min_obs=8,
                     net__dropout=0.0, feature__ladder=False)
    enc["panels"][0].pop("sources")
    trainer.train(enc, root / "encoder", device="cpu", weights=WEIGHTS, store=world["hourly"])
    return {"pooled": root / "pooled" / "model.rmf", "encoder": root / "encoder" / "model.rmf"}


def _dicts(preds, drop=("data_version",)):
    out = []
    for p in preds:
        d = p.to_dict(include_distribution=True)
        d["extra"] = list(p.extra_warnings)
        out.append({k: v for k, v in d.items() if k not in drop})
    return json.dumps(out, sort_keys=True)


def test_predict_through_the_state_equals_predict_through_the_store(world, models):
    art = models["pooled"]
    fcfg = FeatureConfig(**api.load_members(art, api.resolve_device("cpu"))[0].art.configs["feature"])
    asof = world["tmax"] - 3 * H_NS
    cut_h = Store.build(_cut(world["dfh"], -1, asof), world["meta"], name="h")
    cut_f = Store.build(_cut(world["dff"], -1, asof), world["meta"], name="f")
    targets = [f"{n}@3600.0" for n in NAMES] + ["NOPE:X:USD@3600.0", f"{NAMES[0]}@3600.0"]
    qs = QS + [Query(0, 99)]
    kw = dict(asof=asof, queries=qs, device="cpu", issued_at=asof)
    cold = predict(art, cut_h, targets, None, sources={Q: cut_f}, **kw)
    assert sum(p.status == "OK" for p in cold) >= 9 and all(api.SOURCE_MISSING not in p.warnings for p in cold)
    # (1) a state built from the same cut stores: the same rows, data_version included
    st = FeatureState.from_store(cut_h, fcfg, sources={Q: cut_f}, tail_bars=64)
    warm = predict(art, None, targets, None, state=st, **kw)
    assert _dicts(warm, drop=()) == _dicts(cold, drop=())
    # (2) a state built 200 hours earlier and advanced bar by bar: every number and field, except the data identity
    old = _state_at(world, fcfg, asof - 200 * H_NS, tail_bars=64)
    for a in range(200):
        _append(world, old, asof - (200 - a) * H_NS, asof - (199 - a) * H_NS)
    inc = predict(art, None, targets, None, state=old, **kw)
    assert _dicts(inc) == _dicts(cold) and inc[0].forecast.data_version != cold[0].forecast.data_version
    assert [p.forecast.forecast_id for p in inc] == [p.forecast.forecast_id for p in cold]
    # (3) stable CPU inference is bit-equal across chunk sizes; default FP32 may round differently.
    stable_cold = predict(art, cut_h, targets, None, sources={Q: cut_f}, stable_cpu=True, **kw)
    stable_chunked = predict(art, None, targets, None, state=old, target_chunk=2, stable_cpu=True, **kw)
    assert _dicts(stable_chunked) == _dicts(stable_cold)
    # Explicit context and no context still agree across warm and cold paths in default precision.
    for ctx in ([], targets[:2]):
        assert _dicts(predict(art, None, targets, ctx, state=old, **kw)) == \
               _dicts(predict(art, cut_h, targets, ctx, sources={Q: cut_f}, **kw))
    # (4) a later as-of without new bars: freshness statuses come out the same
    late = dict(kw, asof=asof + 30 * H_NS, issued_at=asof + 30 * H_NS)
    a, b = predict(art, None, targets, None, state=old, **late), predict(art, cut_h, targets, None, sources={Q: cut_f}, **late)
    assert _dicts(a) == _dicts(b) and {p.status for p in a} <= {"STALE_DATA", "TARGET_NOT_CURRENT", "UNKNOWN_TARGET",
                                                               "UNSUPPORTED_SCOPE"}
    # (5) a state without the ladder source: the no-source rows and SOURCE_MISSING, as through the store
    bare = FeatureState.from_store(cut_h, fcfg, tail_bars=64)
    a, b = predict(art, None, targets, None, state=bare, **kw), predict(art, cut_h, targets, None, **kw)
    assert _dicts(a, drop=()) == _dicts(b, drop=()) and any(api.SOURCE_MISSING in p.warnings for p in a)
    # (6) an as-of before the state's head: the rows of the stores cut at that as-of (test_state_serving.py: in depth)
    early = dict(kw, asof=asof - H_NS, issued_at=asof)
    cut_h1 = Store.build(_cut(world["dfh"], -1, asof - H_NS), world["meta"], name="h1")
    cut_f1 = Store.build(_cut(world["dff"], -1, asof - H_NS), world["meta"], name="f1")
    assert _dicts(predict(art, None, targets, None, state=old, **early)) == \
           _dicts(predict(art, cut_h1, targets, None, sources={Q: cut_f1}, **early))
    # ---- refusals
    with pytest.raises(ApiError, match="before the state's head .* by more than the tail"):
        predict(art, None, targets, None, state=old, **dict(kw, asof=asof - 300 * H_NS, issued_at=asof))
    with pytest.raises(ApiError, match="tail_bars"):
        predict(art, None, targets, None, state=FeatureState.from_store(cut_h, fcfg, sources={Q: cut_f}, tail_bars=8), **kw)
    with pytest.raises(ApiError, match="state or prepared"):
        predict(art, None, targets, None, state=old, prepared=prepare(cut_h, fcfg, sources={Q: cut_f}), **kw)
    with pytest.raises(ApiError, match="different feature config"):
        predict(art, None, targets, None, state=FeatureState.from_store(cut_h, replace(fcfg, calendar_har=False),
                                                                        sources={Q: cut_f}, tail_bars=64), **kw)
    with pytest.raises(ApiError, match="FeatureState"):
        predict(art, None, targets, None, state=object(), **kw)


def test_encoder_artifact_through_the_state(world, models):
    """An encoder network reads windows and pair series; from the tail they are the same values (the pair series are
    prefix-sum differences from another origin: equal up to float64 summation order -- module docstring of rmf.state)."""
    art = models["encoder"]
    fcfg = FeatureConfig(**api.load_members(art, api.resolve_device("cpu"))[0].art.configs["feature"])
    asof = world["tmax"] - 3 * H_NS
    cut_h = Store.build(_cut(world["dfh"], -1, asof), world["meta"], name="h")
    targets = [f"{n}@3600.0" for n in NAMES]
    kw = dict(asof=asof, queries=QS, device="cpu", issued_at=asof)
    cold = predict(art, cut_h, targets, None, **kw)
    st = FeatureState.from_store(cut_h, fcfg, tail_bars=48)
    warm = predict(art, None, targets, None, state=st, **kw)
    assert [p.status for p in warm] == [p.status for p in cold] and sum(p.status == "OK" for p in cold) >= 9
    for a, b in zip(warm, cold):
        assert a.warnings == b.warnings and a.forecast.n_context_pooled == b.forecast.n_context_pooled
        if a.status != "OK":
            continue
        for name in ("weights", "loc", "scale"):
            np.testing.assert_allclose(getattr(a.forecast, name), getattr(b.forecast, name), rtol=1e-5, atol=1e-10)
        assert a.numbers["expected_return_bps"] == pytest.approx(b.numbers["expected_return_bps"], rel=1e-5, abs=1e-6)


# ----------------------------------------------------------------------------------------------------- CLI plumbing
def test_cli_source_option_binds_the_ladder_source(world, models, tmp_path, capsys):
    from rmf import cli

    assert cli.parse_sources(["900=a/b", "3600.0=c"]) == {900.0: "a/b", 3600.0: "c"} and cli.parse_sources([]) is None
    for bad in (["900"], ["x=a"], ["900=a", "900.0=b"], ["0=a"], ["900="]):
        with pytest.raises(Exception, match="--source expects"):
            cli.parse_sources(bad)
    world["hourly"].save(tmp_path / "hourly")
    sid = f"{NAMES[0]}@3600.0"
    base = ["predict", "--artifact", str(models["pooled"]), "--store", str(tmp_path / "hourly"), "--targets", sid, "--asof",
            "latest", "--query", "0,1", "--device", "cpu"]
    assert cli.main(base + ["--source", f"900={world['fine_dir']}", "--json", str(tmp_path / "with.json")]) == 0
    assert cli.main(base + ["--json", str(tmp_path / "without.json")]) == 0
    capsys.readouterr()
    a = json.loads((tmp_path / "with.json").read_text(encoding="utf-8"))[0]
    b = json.loads((tmp_path / "without.json").read_text(encoding="utf-8"))[0]
    assert a["status"] == b["status"] == "OK" and api.SOURCE_MISSING not in a["warnings"] and api.SOURCE_MISSING in b["warnings"]
    assert a["return_std_bps"] != b["return_std_bps"]                    # the fine rungs reach the forecast
    assert cli.main(base + ["--source", "900"]) == 2                     # a malformed option is a request error

def test_quiet_increments_after_shock_survive_streaming_and_restart(tmp_path):
    name = NAMES[0]
    meta = MetaTable.from_dict(_records([name]))
    n = 112
    log_fine = .75 + 1.e-9 * np.arange(n * 4, dtype=np.float64)
    log_fine[:4] = 0.
    fine_price = np.exp(log_fine)

    def bars(seconds, step, price, lag_last=False):
        t = T0_NS + (np.arange(price.size, dtype=np.int64) + 1) * step
        a = t.copy()
        if lag_last:
            a[-1] += step // 2
        return pd.DataFrame({"instrument_id": name, "bar_seconds": seconds,
                             "bar_close": t, "available_at": a,
                             "open": price, "high": price, "low": price, "close": price, "volume": 1.})

    fine = Store.build(bars(Q, Q_NS, fine_price, lag_last=True), meta, name="fine-rv")
    rv_path = fine.save(tmp_path / "fine_rv")
    coarse = bars(H, H_NS, fine_price[3::4])
    target = Store.build(coarse, meta, name="target-rv")
    cfg = replace(FeatureConfig.from_config(load_config()), rv_store=str(rv_path),
                  vol_estimator="close", vol_warmup_bars=1, vol_halflife_bars=1.,
                  rv_halflife_bars=(1.,), vol_floor=1e-12)
    sid = f"{name}@{H}"
    expected = prepare(target, cfg).streams[sid].rv_state
    assert -2. < expected[-1, 0] < -.5  # four fine returns vs one coarse return, with partial coverage
    full = FeatureState.from_store(target, cfg, block_rows=7, tail_bars=n)
    np.testing.assert_array_equal(full.snapshot().streams[sid].rv_state, expected)
    first = Store.build(coarse.iloc[:90], meta, name="first-rv")
    state = FeatureState.from_store(first, cfg, tail_bars=n)
    restored = FeatureState.load(state.save(tmp_path / "pending_rv.npz"))
    remainder = Store.build(coarse.iloc[90:], meta, name="last-rv")
    restored.append(remainder)
    np.testing.assert_array_equal(restored.snapshot().streams[sid].rv_state, expected)
