"""store.py: build / save / load, data_version, availability prefix property, vintage as-of views."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from rmf import config as C
from conftest import DAY_S, HOUR_S, mk_bars, meta_for
from rmf.bars import validate_bars
from rmf.features import FeatureConfig, prepare
from rmf.ids import MetaTable, stream_id
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars

NS_DAY = 86_400 * 10**9
T0 = 1_600_000_000 * 10**9


def synth_store(n_streams=3, n_bars=120, bar_seconds=DAY_S, seed=3, **kw):
    bars, inst = make_synthetic_bars("null", n_streams, n_bars, bar_seconds, seed, **kw)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=False, build_cutoff_ns=None)
    meta = MetaTable.from_dict(inst)
    return bars, inst, meta, Store.build(bars, meta, name="s")


def test_grid_exact_integer_ns():
    """Bar grid must be exact integer arithmetic (trap: float arange on ns grids)."""
    bars, _, _, store = synth_store(2, 500, HOUR_S)
    for sid in store.streams:
        sd = store.data(sid)
        assert sd.close_time.dtype == np.int64 and sd.available.dtype == np.int64
        assert (np.diff(sd.close_time) == 3_600 * 10**9).all()


def test_build_layout_and_sorting():
    bars, inst, meta, store = synth_store(3, 50)
    assert store.streams == sorted(store.streams) == [stream_id(f"SYN0{i}", DAY_S) for i in range(3)]
    sid = store.streams[1]
    sd = store.data(sid)
    assert sd.close_time.shape == sd.available.shape == (50,)
    assert sd.revision.dtype == np.int32 and sd.ohlcv.shape == (50, 5) and sd.ohlcv.dtype == np.float64
    assert sd.ohlc_present.dtype == bool and sd.ohlc_present.all()
    assert store.bar_seconds(sid) == DAY_S and store.instrument_id(sid) == "SYN01"
    assert store.asof_latest(sid) == int(sd.available.max())
    assert len(store.data_version) == 64
    with pytest.raises(KeyError):
        store.data("nope@1.0")


def test_input_row_order_does_not_matter():
    bars, inst, meta, store = synth_store(3, 60)
    shuffled = bars.sample(frac=1.0, random_state=5).reset_index(drop=True)
    store2 = Store.build(shuffled, meta, name="other-name")  # the name is a label, not data
    assert store2.data_version == store.data_version
    for sid in store.streams:
        assert np.array_equal(store.data(sid).ohlcv, store2.data(sid).ohlcv)


def test_close_only_bars_flagged():
    ct = T0 + (np.arange(6, dtype=np.int64) + 1) * NS_DAY
    df = mk_bars([100, 101, 102, 101, 103, 104], ct)
    df.loc[[2, 3], ["open", "high", "low"]] = np.nan
    df, _ = validate_bars(df, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    store = Store.build(df, meta_for("X"), name="co")
    assert store.data(stream_id("X", DAY_S)).ohlc_present.tolist() == [True, True, False, False, True, True]


def test_save_load_roundtrip_bit_exact(tmp_path):
    bars, inst, meta, store = synth_store(3, 80)
    out = store.save(tmp_path / "store")
    loaded = Store.load(out)
    assert loaded.data_version == store.data_version and loaded.name == store.name
    assert loaded.streams == store.streams
    assert loaded.meta.digest() == store.meta.digest() and loaded.meta.vocab == store.meta.vocab
    for sid in store.streams:
        a, b = store.data(sid), loaded.data(sid)
        for fld in ("close_time", "available", "revision", "ohlc_present", "first_avail"):
            assert np.array_equal(getattr(a, fld), getattr(b, fld)), fld
        assert a.ohlcv.tobytes() == b.ohlcv.tobytes()
    with pytest.raises(FileExistsError):
        store.save(out)  # never overwrite
    # tampering is detected through data_version
    import pyarrow as pa
    import pyarrow.parquet as pq

    f = next(out.glob("stream_00000.parquet"))
    t = pq.read_table(f).to_pydict()
    t["close"][3] = t["close"][3] * 1.0001
    pq.write_table(pa.table(t), f)
    with pytest.raises(ValueError, match="data_version"):
        Store.load(out)


def test_save_load_preserves_nan_volume_and_close_only(tmp_path):
    ct = T0 + (np.arange(5, dtype=np.int64) + 1) * NS_DAY
    df = mk_bars([100, 101, 102, 101, 103], ct, ohlc=False)  # close-only, no volume
    df, _ = validate_bars(df, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    store = Store.build(df, meta_for("X"), name="co")
    loaded = Store.load(store.save(tmp_path / "s"))
    sd = loaded.data(stream_id("X", DAY_S))
    assert np.isnan(sd.ohlcv[:, [0, 1, 2, 4]]).all() and not sd.ohlc_present.any()
    assert loaded.data_version == store.data_version


def test_data_version_changes_with_any_bar_revision_or_metadata():
    bars, inst, meta, store = synth_store(3, 60)
    v0 = store.data_version
    assert Store.build(bars.copy(), meta, name="again").data_version == v0
    versions = {v0}

    def build(df, m=meta):
        return Store.build(df, m, name="x").data_version

    # a price changes (no revision bump on purpose: the data_version must still notice)
    b1 = bars.copy()
    b1.loc[10, "close"] = b1.loc[10, "close"] * 1.0001
    b1.loc[10, "high"] = max(b1.loc[10, "high"], b1.loc[10, "close"])
    versions.add(build(b1))
    # a volume changes
    b2 = bars.copy()
    b2.loc[20, "volume"] = b2.loc[20, "volume"] + 1.0
    versions.add(build(b2))
    # availability of one bar changes
    b3 = bars.copy()
    b3.loc[30, ["available_at", "received_at"]] += 5
    versions.add(build(b3))
    # a revision row is added
    rev = bars.iloc[[15]].copy()
    rev["revision_id"] = np.int32(1)
    rev["available_at"] = rev["available_at"] + 100 * NS_DAY
    rev["received_at"] = rev["available_at"]
    rev["close"] = rev["close"] * 1.0002
    rev["high"] = rev["high"] * 1.001
    versions.add(build(pd.concat([bars, rev], ignore_index=True)))
    # a bar is removed
    versions.add(build(bars.drop(index=[40]).reset_index(drop=True)))
    # metadata changes (any field / revision)
    recs = copy.deepcopy(inst["instruments"])
    recs[0]["asset_class"] = "something_else"
    versions.add(build(bars, MetaTable.from_records(recs)))
    recs2 = copy.deepcopy(inst["instruments"]) + [dict(recs[0], revision_id=1, available_at_ns=recs[0]["available_at_ns"] + 1,
                                                      asset_class="equity")]
    versions.add(build(bars, MetaTable.from_records(recs2)))
    assert len(versions) == 8  # base + 7 distinct changes


def test_old_output_survives_vintage_change():
    """A later restatement creates a *new* store/data_version; the old store and its features are untouched."""
    bars, inst, meta, store = synth_store(2, 80)
    cfg_f = FeatureConfig.from_config(C.load_config())
    before = prepare(store, cfg_f)
    x_before = {s: p.X.copy() for s, p in before.streams.items()}
    rev = bars.iloc[[30]].copy()
    rev["revision_id"] = np.int32(1)
    rev["available_at"] = rev["available_at"] + 200 * NS_DAY
    rev["received_at"] = rev["available_at"]
    rev["close"] = rev["close"] * 1.01
    rev["high"] = rev["high"] * 1.02
    new_store = Store.build(pd.concat([bars, rev], ignore_index=True), meta, name="restated")
    assert new_store.data_version != store.data_version
    assert before.data_version == store.data_version  # recorded with the artifact
    for s, p in before.streams.items():
        assert np.array_equal(p.X, x_before[s])
    # 1.36.0: a revised stream is prepared at its first-release vintage, so the restatement changes no feature
    after = prepare(new_store, cfg_f)
    for s, p in after.streams.items():
        assert np.array_equal(p.X, x_before[s])


def test_availability_prefix_property_and_visible_count():
    # stream with irregular lag but monotone availability
    n = 200
    ct = T0 + (np.arange(n, dtype=np.int64) + 1) * NS_DAY
    rng = np.random.default_rng(0)
    lag = np.maximum.accumulate(rng.integers(0, 5 * NS_DAY, size=n))  # non-decreasing lag => monotone availability
    avail = ct + lag
    avail = np.maximum.accumulate(avail)
    df = mk_bars(100 + np.cumsum(rng.standard_normal(n)) * 0.1 + 50, ct)
    df["available_at"] = avail
    df["received_at"] = avail
    df, _ = validate_bars(df, ohlc_tol=1e-6, allow_close_only=False, build_cutoff_ns=None)
    store = Store.build(df, meta_for("X"), name="p")
    sid = stream_id("X", DAY_S)
    sd = store.data(sid)
    for asof in rng.integers(T0, T0 + (n + 8) * NS_DAY, size=200):
        n_vis = store.visible_count(sid, int(asof))
        brute = int((sd.available <= asof).sum())
        assert n_vis == brute
        assert (sd.available[:n_vis] <= asof).all() and (sd.available[n_vis:] > asof).all()  # prefix
    # boundaries are inclusive
    a = int(sd.available[17])
    assert store.visible_count(sid, a) == int((sd.available <= a).sum()) >= 18
    assert store.visible_count(sid, a - 1) == int((sd.available <= a - 1).sum())
    assert store.visible_count(sid, T0) == 0 and store.visible_count(sid, 2**62) == n


def test_nonmonotone_availability_rejected_by_build():
    n = 10
    ct = T0 + (np.arange(n, dtype=np.int64) + 1) * NS_DAY
    df = mk_bars(np.linspace(100, 110, n), ct, available_lag_ns=3 * NS_DAY)
    df.loc[6, "available_at"] = df.loc[3, "available_at"]  # bar 6 'available' before bar 4/5
    with pytest.raises(ValueError):
        Store.build(df, meta_for("X"), name="bad")


def test_view_window_right_aligned_padding_and_mask():
    bars, inst, meta, store = synth_store(2, 30)
    sid = store.streams[0]
    sd = store.data(sid)
    asof = int(sd.available[9])  # bars 0..9 visible
    view = store.view(asof)
    assert sid in view.streams()
    w = view.window(sid, 16)
    assert w.mask.tolist() == [False] * 6 + [True] * 10
    assert w.close_time.shape == (16,) and w.ohlcv.shape == (16, 5)
    assert np.array_equal(w.close_time[6:], sd.close_time[:10])
    assert np.array_equal(w.ohlcv[6:], sd.ohlcv[:10])
    assert np.isnan(w.ohlcv[:6]).all() and not w.ohlc_present[:6].any()  # padding is never a fake price
    w4 = view.window(sid, 4)
    assert np.array_equal(w4.close_time, sd.close_time[6:10]) and w4.mask.all()
    ws = view.window(sid, span_seconds=3 * DAY_S)
    assert ws.close_time.shape == (3,) and (ws.close_time > asof - 3 * NS_DAY).all()
    with pytest.raises(ValueError):
        view.window(sid)
    lb = view.last_bar(sid)
    assert (lb.sid, lb.k, lb.close_time, lb.available) == (sid, 9, int(sd.close_time[9]), int(sd.available[9]))
    assert store.view(0).last_bar(sid) is None and sid not in store.view(0).streams()


def test_context_visibility_late_availability():
    """A bar whose available_at is after asof never appears in the view."""
    n = 20
    ct = T0 + (np.arange(n, dtype=np.int64) + 1) * NS_DAY
    df = mk_bars(np.linspace(100, 120, n), ct, available_lag_ns=int(2.5 * NS_DAY))
    df, _ = validate_bars(df, ohlc_tol=1e-6, allow_close_only=False, build_cutoff_ns=None)
    store = Store.build(df, meta_for("X"), name="late")
    sid = stream_id("X", DAY_S)
    sd = store.data(sid)
    asof = int(sd.close_time[10]) + NS_DAY  # bar 10 closed one day ago but is available only 2.5 days after close
    w = store.view(asof).window(sid, 8)
    assert w.mask.all()
    assert (w.available <= asof).all()
    assert w.close_time[-1] == sd.close_time[8]  # bars 9 and 10 have closed but are not yet available
    assert store.view(asof + 2 * NS_DAY).window(sid, 1).close_time[0] == sd.close_time[10]


def test_operational_availability_survives_store_reads_and_cuts(tmp_path):
    from rmf.bartable import StoreDir
    from rmf.state import load_store_since
    from rmf.trainer import load_store_cut
    from rmf.update import cut_store

    ct = T0 + np.arange(1, 4, dtype=np.int64) * NS_DAY
    bars = mk_bars([100., 101., 102.], ct)
    sid = stream_id("X", DAY_S)
    meta = meta_for("X")
    legacy = Store.build(bars.drop(columns="received_at"), meta, name="legacy")
    assert Store.build(bars, meta, name="equal").data_version == legacy.data_version
    bars.loc[1, "received_at"] = receipt = int(ct[1]) + NS_DAY // 4
    store = Store.build(bars, meta, name="late")
    directory = store.save(tmp_path / "late")
    assert store.data_version != legacy.data_version
    for source in (store, Store.load(directory)):
        assert source.data_version == store.data_version
        np.testing.assert_array_equal(source.data(sid).published, ct)
        assert source.visible_count(sid, receipt - 1) == 1
        assert source.view(receipt - 1)._forecast_snapshot().data(sid).n_rows == 1
        assert source.view(receipt).last_bar(sid).available == receipt
    assert StoreDir(directory).data_version == store.data_version
    assert load_store_cut(directory, receipt).data(sid).n_rows == 1
    assert load_store_cut(directory, receipt).data_version == cut_store(store, receipt).data_version
    assert load_store_cut(directory, receipt + 1).data_version == cut_store(store, receipt + 1).data_version
    assert load_store_since(directory, ct[1]).data(sid).available.tolist() == [receipt, ct[2]]


def test_store_rejects_out_of_order_first_receipt():
    ct = T0 + np.arange(1, 3, dtype=np.int64) * NS_DAY
    bars = mk_bars([100., 101.], ct)
    bars.loc[0, "received_at"] = ct[1] + 1
    with pytest.raises(ValueError, match="operational availability order"):
        Store.build(bars, meta_for("X"), name="late-first")


def test_late_older_vintage_never_replaces_a_visible_newer_vintage(tmp_path):
    ct = T0 + np.arange(1, 3, dtype=np.int64) * NS_DAY
    bars = mk_bars([100., 101.], ct)
    bars.loc[1, "received_at"] = older_receipt = int(ct[1]) + NS_DAY // 2
    newest_receipt = int(ct[1]) + NS_DAY // 4
    newest = bars.iloc[[1]].assign(revision_id=1, available_at=int(ct[1]) + NS_DAY // 8,
                                  received_at=newest_receipt, close=103., high=104.)
    rows, _ = validate_bars(pd.concat([bars, newest]), ohlc_tol=1e-6, allow_close_only=False, build_cutoff_ns=None)
    store = Store.build(rows, meta_for("X"), name="reversed-receipts")
    reloaded = Store.load(store.save(tmp_path / "vintages"))
    sid = stream_id("X", DAY_S)
    assert reloaded.visible_count(sid, newest_receipt - 1) == 1
    for asof in (newest_receipt, older_receipt):
        assert reloaded.visible_count(sid, asof) == 2
        assert reloaded.view(asof).window(sid, 1).ohlcv[0, 3] == 103.
        assert reloaded.view(asof).last_bar(sid).available == newest_receipt


def test_vintage_asof_view_picks_highest_available_revision():
    n = 12
    ct = T0 + (np.arange(n, dtype=np.int64) + 1) * NS_DAY
    df = mk_bars(np.linspace(100, 111, n), ct)
    base_close = float(df.loc[4, "close"])
    rev = df.iloc[[4]].copy()
    rev["revision_id"] = np.int32(1)
    rev["available_at"] = rev["available_at"] + 5 * NS_DAY  # restated 5 days later
    rev["received_at"] = rev["available_at"]
    rev["close"] = base_close + 0.5
    rev["high"] = rev["high"] + 1.0
    full = pd.concat([df, rev], ignore_index=True)
    full, rep = validate_bars(full, ohlc_tol=1e-6, allow_close_only=False, build_cutoff_ns=None)
    assert rep["vintage_available"]
    store = Store.build(full, meta_for("X"), name="v")
    sid = stream_id("X", DAY_S)
    sd = store.data(sid)
    assert sd.has_revisions and sd.n_rows == n + 1
    t_old = int(df.loc[7, "available_at"])  # before the restatement became available (it lands with bar 9)
    t_new = int(rev["available_at"].iloc[0])
    w_old = store.view(t_old).window(sid, n)
    sel_old = w_old.close_time == df.loc[4, "bar_close"]
    assert sel_old.sum() == 1 and w_old.ohlcv[sel_old][0, 3] == base_close
    assert store.visible_count(sid, t_old) == 8
    w_new = store.view(t_new).window(sid, n)
    sel_new = w_new.close_time == df.loc[4, "bar_close"]
    assert sel_new.sum() == 1 and w_new.ohlcv[sel_new][0, 3] == base_close + 0.5  # highest available revision
    assert store.visible_count(sid, t_new) == 10 and w_new.mask.sum() == 10  # one bar, not two
    assert (np.diff(w_new.close_time[w_new.mask]) > 0).all()
    assert store.view(t_new).last_bar(sid).k == 9
    # the same as-of in the future shows the same restated bar; the earlier as-of is unchanged by the restatement
    assert np.array_equal(store.view(t_old).window(sid, n).ohlcv[w_old.mask], w_old.ohlcv[w_old.mask], equal_nan=True)
