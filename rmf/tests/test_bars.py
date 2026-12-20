"""bars.py: validation rules, with counts for every action."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from conftest import DAY_S, meta_for, mk_bars
from rmf.bars import BAR_COLUMNS, validate_bars
from rmf.config import ConfigError, iso_to_ns
from rmf.store import Store

NS_DAY = 86_400 * 10**9
T0 = 1_600_000_000 * 10**9


def clean(n=30, iid="X", bar_seconds=DAY_S, **kw):
    ct = T0 + (np.arange(n, dtype=np.int64) + 1) * int(bar_seconds * 1e9)
    c = 100 * np.exp(np.cumsum(0.01 * np.sin(np.arange(n))))
    return mk_bars(c, ct, iid=iid, bar_seconds=bar_seconds, volume=np.full(n, 1000.0), **kw)


def run(df, **over):
    kw = dict(ohlc_tol=1e-6, allow_close_only=False, build_cutoff_ns=None)
    kw.update(over)
    return validate_bars(df, **kw)


def test_clean_table_passes_with_zero_counts():
    df = pd.concat([clean(iid="B"), clean(iid="A")], ignore_index=True).sample(frac=1.0, random_state=1)
    out, rep = run(df)
    assert list(out.columns) == list(BAR_COLUMNS)
    assert rep["n_input"] == rep["n_output"] == 60 and rep["n_streams"] == 2 and rep["n_bars"] == 60
    for k in ("unclosed_dropped", "exact_duplicates_dropped", "ohlc_repaired_high", "ohlc_repaired_low",
              "close_only_rows", "volume_missing_rows"):
        assert rep[k] == 0, k
    assert rep["vintage_available"] is False and rep["received_assumed"] is False
    # sorted by (instrument, bar_seconds, bar_close, revision)
    assert out["instrument_id"].tolist() == ["A"] * 30 + ["B"] * 30
    assert (np.diff(out["bar_close"].to_numpy()[:30]) > 0).all()
    assert out["revision_id"].dtype == np.int32 and out["bar_close"].dtype == np.int64


@pytest.mark.parametrize(("value", "ns"), [
    ("1970-01-01T00:00:00.000000001Z", 1),
    ("1969-12-31T23:59:59.999999999Z", -1),
    ("1970-01-01T03:00:00.000000700+03:00", 700),
    ("1970-01-01T03:00:00,000000900+03:00:00.000000100", 800),
    ("1970-01-01T00:00:00-00:00:00.000000001", 1),
    ("1677-09-21T00:12:43.145224193Z", -(1 << 63) + 1),
    ("2262-04-11T23:47:16.854775807Z", (1 << 63) - 1),
])
def test_iso_cutoff_preserves_nanoseconds(value, ns):
    assert iso_to_ns(value) == ns


@pytest.mark.parametrize("cut", [
    "1677-09-21T00:12:43.145224192Z",
    "2262-04-11T23:47:16.854775808Z",
])
def test_iso_cutoff_rejects_out_of_range(cut):
    with pytest.raises(ConfigError, match="outside the int64 nanosecond range"):
        iso_to_ns(cut)


def test_span_and_unsigned_ingest_do_not_wrap():
    frame = clean(n=1)
    frame["bar_open"] = np.array([-8_000_000_000_000_000_000])
    for name in ("bar_close", "available_at", "received_at"):
        frame[name] = np.array([8_000_000_000_000_000_000])
    with pytest.raises(ValueError, match="bar_close - bar_open"):
        run(frame)
    frame = clean(n=1)
    frame["available_at"] = np.array([2**63], dtype=np.uint64)
    with pytest.raises(ValueError, match="int64"):
        run(frame)


def test_missing_columns_and_dtypes():
    df = clean()
    with pytest.raises(ValueError, match="missing columns"):
        run(df.drop(columns=["close"]))
    bad = df.copy()
    bad["bar_close"] = bad["bar_close"].astype(float)
    with pytest.raises(ValueError, match="integer"):
        run(bad)
    bad = df.copy()
    bad["available_at"] = pd.to_datetime(bad["available_at"], unit="ns")
    with pytest.raises(ValueError, match="integer"):
        run(bad)


def test_unclosed_bars_dropped_and_counted():
    df = clean(10)
    cutoff = int(df["bar_close"].iloc[6])  # bars 0..6 closed at/before cutoff
    out, rep = run(df, build_cutoff_ns=cutoff)
    assert rep["unclosed_dropped"] == 3 and len(out) == 7
    # a bar that is closed but not yet available at the cutoff is also dropped
    df2 = clean(10, available_lag_ns=2 * NS_DAY)
    out2, rep2 = run(df2, build_cutoff_ns=cutoff)
    assert rep2["unclosed_dropped"] == 5 and len(out2) == 5  # available <= cutoff only for bars 0..4
    # A published bar is still excluded before its recorded receipt.
    df["received_at"] += 2 * NS_DAY
    out3, rep3 = run(df, build_cutoff_ns=cutoff)
    assert rep3["unclosed_dropped"] == 5 and len(out3) == 5


def test_duplicates_exact_dropped_conflicting_rejected():
    df = clean(8)
    dup = pd.concat([df, df.iloc[[2, 3]]], ignore_index=True)
    out, rep = run(dup)
    assert rep["exact_duplicates_dropped"] == 2 and len(out) == 8
    conflict = df.copy()
    extra = df.iloc[[3]].copy()
    extra["close"] = extra["close"] * 1.01
    extra["high"] = extra["high"] * 1.02
    with pytest.raises(ValueError, match="conflicting duplicate"):
        run(pd.concat([conflict, extra], ignore_index=True))


def test_time_contract_violations():
    df = clean(6)
    for col, delta, msg in [
        ("bar_open", NS_DAY * 2, "bar_open >= bar_close"),  # open after close
        ("available_at", -1, "bar_close > available_at"),
        ("received_at", -(10**9), "available_at > received_at"),
    ]:
        bad = df.copy()
        bad.loc[2, col] = bad.loc[2, col] + delta
        with pytest.raises(ValueError, match=msg):
            run(bad)
    bad = df.copy()
    bad.loc[2, "bar_open"] = bad.loc[2, "bar_close"] - NS_DAY - 1  # span longer than bar_seconds
    with pytest.raises(ValueError, match="bar_seconds"):
        run(bad)
    # a shortened session bar is allowed
    ok = df.copy()
    ok.loc[2, "bar_open"] = ok.loc[2, "bar_close"] - NS_DAY // 4
    run(ok)


def test_timestamp_precision_fractional_seconds():
    """Decimal-second bars must not be truncated (trap: float seconds)."""
    n = 5
    bs = 0.25
    ct = T0 + (np.arange(n, dtype=np.int64) + 1) * 250_000_000
    df = mk_bars(np.linspace(100, 101, n), ct, bar_seconds=bs)
    run(df)
    bad = df.copy()
    bad.loc[1, "bar_open"] = bad.loc[1, "bar_close"] - 250_000_001  # 1 ns too long
    with pytest.raises(ValueError):
        run(bad)


def test_ohlc_repair_within_tol_counted_and_beyond_tol_rejected():
    df = clean(10)
    d = df.copy()
    d.loc[3, "high"] = max(d.loc[3, "open"], d.loc[3, "close"]) * (1 - 5e-7)  # inside 1e-6
    d.loc[4, "low"] = min(d.loc[4, "open"], d.loc[4, "close"]) * (1 + 5e-7)
    out, rep = run(d, ohlc_tol=1e-6)
    assert rep["ohlc_repaired_high"] == 1 and rep["ohlc_repaired_low"] == 1
    o = out.sort_values("bar_close").reset_index(drop=True)
    assert o.loc[3, "high"] >= max(o.loc[3, "open"], o.loc[3, "close"])
    assert o.loc[4, "low"] <= min(o.loc[4, "open"], o.loc[4, "close"])
    for col, factor in (("high", 0.99), ("low", 1.01)):
        b = df.copy()
        ref = max(b.loc[3, "open"], b.loc[3, "close"]) if col == "high" else min(b.loc[3, "open"], b.loc[3, "close"])
        b.loc[3, col] = ref * factor
        with pytest.raises(ValueError, match="OHLC"):
            run(b)


def test_close_only_and_partial_ohlc():
    df = clean(8)
    co = df.copy()
    co.loc[[1, 2], ["open", "high", "low"]] = np.nan
    with pytest.raises(ValueError, match="close-only"):
        run(co, allow_close_only=False)
    out, rep = run(co, allow_close_only=True)
    assert rep["close_only_rows"] == 2 and out[["open", "high", "low"]].isna().all(axis=1).sum() == 2
    part = df.copy()
    part.loc[1, "high"] = np.nan
    with pytest.raises(ValueError, match="partially"):
        run(part, allow_close_only=True)


def test_prices_and_volume():
    df = clean(8)
    for col, val in [("close", 0.0), ("close", np.nan), ("close", -1.0), ("open", -5.0), ("low", 0.0)]:
        b = df.copy()
        b.loc[3, col] = val
        with pytest.raises(ValueError):
            run(b)
    b = df.copy()
    b.loc[2, "volume"] = -1.0
    with pytest.raises(ValueError, match="volume"):
        run(b)
    b = df.copy()
    b.loc[2, "volume"] = np.inf
    with pytest.raises(ValueError, match="volume"):
        run(b)
    b = df.copy()
    b.loc[[2, 3], "volume"] = np.nan
    b.loc[4, "volume"] = 0.0  # zero is allowed
    out, rep = run(b)
    assert rep["volume_missing_rows"] == 2


def test_received_and_revision_defaults():
    df = clean(5).drop(columns=["received_at", "revision_id"])
    out, rep = run(df)
    assert rep["received_assumed"] is True
    assert (out["received_at"] == out["available_at"]).all() and (out["revision_id"] == 0).all()
    assert rep["vintage_available"] is False


def test_revisions_ordering_and_vintage_flag():
    df = clean(6)
    rev = df.iloc[[2]].copy()
    rev["revision_id"] = np.int32(1)
    rev["available_at"] = rev["available_at"] + 10 * NS_DAY  # restated much later
    rev["received_at"] = rev["available_at"]
    rev["close"] = rev["close"] * 1.0005
    rev["high"] = rev["high"] * 1.001
    out, rep = run(pd.concat([df, rev], ignore_index=True))
    assert rep["vintage_available"] is True and rep["n_bars"] == 6 and rep["n_output"] == 7
    # the later revision may not become available earlier than its predecessor
    dfl = clean(6, available_lag_ns=NS_DAY)
    early = dfl.iloc[[2]].copy()
    early["revision_id"] = np.int32(1)
    early["available_at"] = early["bar_close"] + NS_DAY // 2  # before revision 0 became available
    early["received_at"] = early["available_at"]
    with pytest.raises(ValueError, match="decreases across revisions"):
        run(pd.concat([dfl, early], ignore_index=True))
    neg = df.copy()
    neg.loc[1, "revision_id"] = -1
    with pytest.raises(ValueError, match="revision_id"):
        run(neg)


@pytest.mark.parametrize("bad_id", [1.5, 2**31, 2**32, np.uint64(2**64 - 1)])
def test_invalid_revision_ids_are_rejected_before_narrowing(bad_id):
    bars = clean(2)
    bars["revision_id"] = bad_id
    with pytest.raises(ValueError, match="revision_id"):
        run(bars)
    with pytest.raises(ValueError, match="revision_id"):
        Store.build(bars, meta_for("X"), name="bad-revision")


def test_maximum_revision_id_round_trips_through_the_store(tmp_path):
    bars = clean(2)
    bars["revision_id"] = np.iinfo(np.int32).max
    validated, report = run(bars)
    assert report["vintage_available"]
    store = Store.build(validated, meta_for("X"), name="maximum-revision")
    loaded = Store.load(store.save(tmp_path / "store"))
    assert loaded.data(loaded.streams[0]).revision.tolist() == [np.iinfo(np.int32).max] * 2


def test_availability_must_be_non_decreasing_per_stream():
    df = clean(8, available_lag_ns=3 * NS_DAY)
    bad = df.copy()
    bad.loc[5, "available_at"] = bad.loc[3, "available_at"] - 1  # bar 5 became available before bar 3 did
    bad.loc[5, "received_at"] = bad.loc[5, "available_at"] + 1
    with pytest.raises(ValueError, match="non-decreasing"):
        run(bad)
    ties = df.copy()
    ties.loc[4, "available_at"] = ties.loc[5, "available_at"]
    ties.loc[[4, 5], "received_at"] = ties.loc[5, "available_at"]
    run(ties)  # equal availability is fine (non-decreasing)
    # different streams do not constrain each other
    run(pd.concat([df, clean(8, iid="Y", available_lag_ns=3 * NS_DAY)], ignore_index=True))


def test_bar_seconds_must_be_positive_finite():
    df = clean(4)
    df["bar_seconds"] = 0.0
    with pytest.raises(ValueError, match="bar_seconds"):
        run(df)


def _et_close_utc_ns(y, m, d, hour=16):
    dt = datetime(y, m, d, hour, 0, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
    return ((dt - datetime(1970, 1, 1, tzinfo=timezone.utc)) // timedelta(microseconds=1)) * 1000


def test_dst_example_us_close_times_validate():
    """US cash close is 21:00Z in winter and 20:00Z in summer; the table keeps exact integer UTC ns."""
    days = [(2024, 3, 6), (2024, 3, 7), (2024, 3, 8), (2024, 3, 11), (2024, 3, 12)]  # DST starts 2024-03-10
    ct = np.array([_et_close_utc_ns(*d) for d in days], dtype=np.int64)
    hours = [(c % NS_DAY) // (3600 * 10**9) for c in ct]
    assert hours == [21, 21, 21, 20, 20]
    c = np.linspace(100, 104, 5)
    df = mk_bars(c, ct, available_lag_ns=15 * 60 * 10**9)
    df["bar_open"] = ct - int(6.5 * 3600 * 1e9)  # shortened session (6.5 h) is allowed
    out, rep = run(df)
    assert rep["n_output"] == 5
    assert (out["available_at"] - out["bar_close"] == 15 * 60 * 10**9).all()
    gaps_h = np.diff(ct) / 3.6e12
    assert list(gaps_h) == [24.0, 24.0, 71.0, 24.0]  # Fri -> Mon across the DST switch = 71 h
