"""Input contract ``latvora-bars/v1`` (``rmf.bars_contract``): every typed refusal, the minimum history derived from the
config, and the same validator behind an integrating application adapter and the facade (``rmf.latvora.validate_bars`` /
``validate_store`` / ``minimum_history``).  Synthetic data only; nothing is trained here.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import numpy as np
import pytest

from rmf import bars_contract as BC
from rmf import latvora as L

H = 3600.0
T0 = 1_750_000_000 * 10 ** 9 - (1_750_000_000 * 10 ** 9) % (3600 * 10 ** 9)


def bars(n=20, inst="X", start=T0, step=H, delay=10**9):
    out = []
    for k in range(n):
        c = 100.0 + k
        close = start + int((k + 1) * step * 1e9)
        out.append({"instrument_id": inst, "bar_close": close, "available_at": close + delay, "open": c - 0.5,
                    "high": c + 1.0, "low": c - 1.0, "close": c, "volume": 10.0})
    return out


def reason(rows, **kw):
    with pytest.raises(BC.BarsRefusal) as e:
        BC.validate_bars(rows, bar_seconds=kw.pop("bar_seconds", H), **kw)
    assert e.value.reason in BC.REASONS and str(e.value).startswith(e.value.reason)
    return e.value


def test_a_valid_table_passes_unchanged_and_reports():
    rows = bars()
    res = BC.validate_bars(rows, bar_seconds=H, ordered=True)
    assert res.report["n_rows"] == 20 and res.report["close_only_rows"] == 0
    assert res.frame["close"].tolist() == [r["close"] for r in rows]           # nothing repaired, nothing reordered
    df = pd.DataFrame(bars(5))
    df["bar_close"] = pd.to_datetime(df["bar_close"], utc=True)                 # tz-aware times are instants
    assert BC.validate_bars(df, bar_seconds=H).frame["bar_close"].tolist() == [r["bar_close"] for r in bars(5)]
    close_only = [{**r, "open": None, "high": None, "low": None, "volume": None} for r in bars(4)]
    assert BC.validate_bars(close_only, bar_seconds=H).report["close_only_rows"] == 4
    # gaps are allowed (weekends, halts) and a daylight-saving shift of a daily close too
    gap = bars(3) + bars(3, start=T0 + int(10 * H * 1e9))
    BC.validate_bars(gap, bar_seconds=H, ordered=True)
    day = bars(2, step=86400.0) + bars(1, start=T0 + int(2 * 86400e9 - 3600e9), step=86400.0)
    BC.validate_bars(sorted(day, key=lambda r: r["bar_close"]), bar_seconds=86400.0, ordered=True)


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_timezone_columns_convert_to_nanoseconds(unit):
    frame = pd.DataFrame(bars(4))
    expected = frame[["bar_close", "available_at"]].copy()
    for name in expected:
        frame[name] = pd.to_datetime(frame[name], unit="ns", utc=True).dt.as_unit(unit)
    out = BC.validate_bars(frame, bar_seconds=H, decision_time=int(expected["available_at"].iloc[-1])).frame
    pd.testing.assert_frame_equal(out[list(expected.columns)], expected)


def test_nullable_integer_time_refuses_the_missing_row():
    frame = pd.DataFrame(bars(2))
    frame["bar_close"] = pd.Series([T0 + 123, pd.NA], dtype="Int64")
    e = reason(frame)
    assert (e.reason, e.row, e.column) == ("BARS_NOT_FINITE", 1, "bar_close")


def test_later_receipts_preserve_publication_order_contract():
    rows = bars(2)
    rows[0]["available_at"] = rows[1]["available_at"] + 1
    for row in rows:
        row["received_at"] = rows[0]["available_at"] + 1
    assert reason(rows).column == "available_at"


def test_operational_receipt_at_decision_cutoff_and_in_stream_order():
    rows = [{**r, "received_at": r["available_at"] + 10} for r in bars(2)]
    receipt = rows[-1]["received_at"]
    assert reason(rows, decision_time=receipt - 1).column == "received_at"
    result = BC.validate_bars(rows, bar_seconds=H, decision_time=receipt)
    assert result.frame["received_at"].tolist() == [row["received_at"] for row in rows]
    rows[0]["received_at"] = receipt + 1
    refusal = reason(rows)
    assert (refusal.reason, refusal.row, refusal.column) == ("BARS_AVAILABLE_NOT_MONOTONE", 1, "received_at")
    rows[0]["received_at"] = rows[0]["available_at"] - 1
    refusal = reason(rows)
    assert (refusal.reason, refusal.row, refusal.column) == ("BARS_RECEIVED_BEFORE_AVAILABLE", 0, "received_at")


def test_missing_and_out_of_range_times_have_typed_refusals():
    frame = pd.DataFrame(bars(2))
    frame["bar_close"] = pd.to_datetime(frame["bar_close"], unit="ns", utc=True)
    frame.loc[1, "bar_close"] = pd.NaT
    e = reason(frame)
    assert (e.reason, e.row, e.column) == ("BARS_NOT_FINITE", 1, "bar_close")
    raw = pd.DataFrame(bars(2))
    raw["bar_close"] = np.array([T0, 2**63], dtype=np.uint64)
    e = reason(raw)
    assert (e.reason, e.row, e.column) == ("BARS_DTYPE", 1, "bar_close")
    with pytest.raises(BC.BarsRefusal, match="BARS_DTYPE"):
        BC.to_ns("2500-01-01T00:00:00Z", column="decision_time")


def test_every_refusal_has_its_typed_reason_row_and_column():
    good = bars(6)
    e = reason([])
    assert e.reason == "BARS_EMPTY"
    e = reason([{k: v for k, v in r.items() if k != "available_at"} for r in good])
    assert (e.reason, e.column) == ("BARS_COLUMN_MISSING", "available_at")
    assert reason([{**r, "spread": 1.0} for r in good]).reason == "BARS_COLUMN_UNKNOWN"
    rows = [dict(r) for r in good]
    rows[3]["instrument_id"] = ""
    assert (reason(rows).reason, reason(rows).row) == ("BARS_DTYPE", 3)
    rows = [dict(r) for r in good]
    rows[2]["close"] = "101"
    assert reason(rows).reason == "BARS_DTYPE"
    rows = [dict(r) for r in good]
    rows[2]["bar_close"] = datetime(2025, 7, 1, 12)                             # naive
    assert reason(rows).reason == "BARS_TIME_NAIVE"
    rows = [dict(r) for r in good]
    rows[1]["bar_close"] = 1.75e18                                              # a float is not a time
    assert reason(rows).reason == "BARS_DTYPE"
    rows = [dict(r) for r in good]
    rows[4]["close"] = float("nan")
    assert (reason(rows).reason, reason(rows).row, reason(rows).column) == ("BARS_NOT_FINITE", 4, "close")
    rows = [dict(r) for r in good]
    rows[4]["close"] = 0.0
    assert reason(rows).reason == "BARS_PRICE_NOT_POSITIVE"
    rows = [dict(r) for r in good]
    rows[0]["volume"] = -1.0
    assert reason(rows).reason == "BARS_VOLUME_NEGATIVE"
    rows = [dict(r) for r in good]
    rows[5]["low"] = None
    assert (reason(rows).reason, reason(rows).column) == ("BARS_OHLC_PARTIAL", "low")
    rows = [dict(r) for r in good]
    rows[5]["high"] = rows[5]["close"] - 1e-9                                   # no tolerance: nothing is repaired
    assert (reason(rows).reason, reason(rows).column) == ("BARS_OHLC_INCONSISTENT", "high")
    rows = [dict(r) for r in good]
    rows[5]["low"] = rows[5]["open"] + 1e-9
    assert (reason(rows).reason, reason(rows).column) == ("BARS_OHLC_INCONSISTENT", "low")
    rows = [dict(r) for r in good]
    rows[2]["available_at"] = rows[2]["bar_close"] - 1
    assert reason(rows).reason == "BARS_AVAILABLE_BEFORE_CLOSE"
    e = reason(good, decision_time=good[3]["available_at"])
    assert (e.reason, e.row) == ("BARS_AVAILABLE_AFTER_DECISION", 4)
    assert reason([{**r, "bar_seconds": 900.0} for r in good]).reason == "BARS_BAR_SECONDS_MISMATCH"
    rows = good + [dict(good[2])]
    assert reason(rows).reason == "BARS_DUPLICATE"
    rows = [good[1], good[0]] + good[2:]
    assert reason(rows, ordered=True).reason == "BARS_NOT_ORDERED"
    BC.validate_bars(rows, bar_seconds=H)                                       # unordered input is fine when allowed
    half = bars(4, step=H / 2)                                                  # 30-minute bars sent as hourly
    assert reason(half).reason == "BARS_IRREGULAR"
    rows = [dict(r) for r in good]
    rows[2]["available_at"] = rows[4]["available_at"] + 1                       # known after a later bar
    assert reason(rows).reason == "BARS_AVAILABLE_NOT_MONOTONE"
    with pytest.raises(BC.BarsRefusal) as e:
        BC.check_channels(("open", "high"))
    assert e.value.reason == "BARS_CHANNELS"
    with pytest.raises(BC.BarsRefusal) as e:
        BC.check_calendars(["A", "B"], {"A": "XNYS", "B": "UNKNOWN"})
    assert e.value.reason == "BARS_CALENDAR_MISSING" and "['B']" in str(e.value)
    with pytest.raises(BC.BarsRefusal) as e:
        BC.check_history({"A": 33, "B": 40}, 34, what="fit")
    assert e.value.reason == "BARS_HISTORY_TOO_SHORT" and "A has 33" in str(e.value)
    with pytest.raises(KeyError):
        BC.BarsRefusal("NOT_A_REASON", "x")


def test_minimum_history_is_derived_from_the_config_at_every_bar_size():
    # predict = feature.vol_warmup_bars + 2; fit = predict + max(data.delays) + data.horizon_max (default profile)
    want = {60.0: (12, 1453), 300.0: (12, 301), 900.0: (12, 109), 3600.0: (12, 61), 14400.0: (12, 55),
            86400.0: (12, 34), 604800.0: (12, 26)}
    for bar, (p, f) in want.items():
        for v in ("SELF", "REL"):
            m = BC.minimum_history_for_profile(v, bar)
            assert (m["predict_bars"], m["fit_bars"]) == (p, f), (v, bar)
            assert m["fit_bars"] == m["predict_bars"] + m["inputs"]["max(data.delays)"] + m["inputs"]["data.horizon_max"]
    assert L.minimum_history("SELF", 900, preset="core")["fit_bars"] == 109
    assert L.minimum_history("SELF", 900)["fit_bars"] == 27 + 1 + 96
    # a scale encoder reads the target's window (the trainer then writes no scope.history_free): the API's window rule,
    # vol_warmup_bars + 1 + data.min_observed = 10 + 1 + 16
    enc = BC.minimum_history_for_profile("SELF", 3600.0, size=40_000, policy="balanced")
    assert enc["history_free"] is False and enc["predict_bars"] == 27 and enc["fit_bars"] == 27 + 1 + 48
    assert BC.minimum_history_for_profile("SELF", 3600.0)["history_free"] is True
    cfg = {"feature": {"vol_warmup_bars": 20}, "data": {"delays": [0, 2], "horizon_max": 10}}
    assert BC.minimum_history_for_config(cfg)["fit_bars"] == 22 + 2 + 10
    assert L.minimum_history(config=cfg)["predict_bars"] == 22
    with pytest.raises(L.LatvoraError):
        L.minimum_history()


def test_the_facade_validates_tables_and_stores_with_the_same_rules(tmp_path):
    from rmf.ids import MetaTable
    from rmf.store import Store
    from rmf.synthetic import make_synthetic_bars

    rows = bars(52, "A") + bars(52, "B")                             # exactly the fresh hourly fit bound
    rep = L.validate_bars(rows, H, need="fit")
    assert rep["ok"] is True and rep["n_instruments"] == 2 and rep["minimum_history"]["fit_bars"] == 52
    assert rep["minimum_history"]["preset"] == "full-hybrid"
    with pytest.raises(BC.BarsRefusal, match="a fit needs at least 61"):
        L.validate_bars(rows, H, need="fit", preset="core")
    with pytest.raises(BC.BarsRefusal) as e:
        L.validate_bars(bars(70, "A") + bars(30, "B"), H, need="fit")
    assert e.value.reason == "BARS_HISTORY_TOO_SHORT"
    with pytest.raises(BC.BarsRefusal) as e:
        L.validate_bars(rows, H, variant="REL", instruments={"A": {"calendar_id": "X"}})
    assert e.value.reason == "BARS_CALENDAR_MISSING"
    L.validate_bars(rows, H, variant="REL", instruments={"A": {"calendar_id": "X"}, "B": {"calendar_id": "X"}})
    b, inst = make_synthetic_bars("leadlag", 3, 200, H, 5)
    st = Store.build(b, MetaTable.from_dict(inst), name="syn")
    st.save(tmp_path / "s")
    rep = L.validate_store(tmp_path / "s", need="predict")
    assert rep["ok"] is True and rep["n_streams"] == 3 and rep["by_bar_seconds"]["3600.0"]["n_rows"] == 600
    assert rep["by_bar_seconds"]["3600.0"]["minimum_history"]["predict_bars"] == 27
    core = L.validate_store(st, need="fit", preset="core")["by_bar_seconds"]["3600.0"]["minimum_history"]
    assert core["fit_bars"] == 61 and core["history_free"]


