"""Section A gaps: execution labels, session calendars, retrieval / budget, first-release vintages."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from rmf import budget, calendars as CAL, labels as L
from rmf.models import retrieval as R
from rmf.store import StreamData, first_release

NS = 1_000_000_000
H = 3600 * NS


def _ps(n=30, bar=3600.0):
    from types import SimpleNamespace
    ct = (np.arange(1, n + 1) * int(bar * NS)).astype(np.int64)
    return SimpleNamespace(close_time=ct, available=ct + 5 * NS, logc=np.cumsum(np.full(n, .01)),
                           ohlc_present=np.ones(n, bool), bar_seconds=bar)


def test_execution_label_open_and_close_entries_and_purge():
    ps, cfg = _ps(), L.LabelConfig(1.5, 0.0)
    log_open = ps.logc - .005
    asof = int(ps.close_time[4])                          # the as-of bar closes at k = 4
    op = L.execution_label(ps, asof, 2, cfg, L.ExecutionConfig(60.0, "open"), log_open=log_open)
    # trade time 60 s after the close: bar 6 opens at close[5], the first open at or after asof + 60 s
    assert op["entry_k"] == 6 and op["exit_k"] == 8 and op["fill_approx"]
    assert op["y"] == pytest.approx(ps.logc[8] - log_open[6])
    cl = L.execution_label(ps, asof, 2, cfg, L.ExecutionConfig(60.0, "close"))
    assert cl["entry_k"] == 5 and cl["y"] == pytest.approx(ps.logc[7] - ps.logc[5])
    purged = L.execution_label(ps, asof, 2, cfg, L.ExecutionConfig(60.0, "close"),
                               exit_before_ns=int(ps.available[7]))
    assert not purged["valid"]
    ps.ohlc_present[6] = False
    assert not L.execution_label(ps, asof, 2, cfg, L.ExecutionConfig(60.0, "open"), log_open=log_open)["valid"]
    with pytest.raises(ValueError):
        L.execution_label(ps, asof, 2, cfg, L.ExecutionConfig(60.0, "open"))
    assert L.ExecutionConfig.from_config({"label": {"execution_latency_seconds": 30, "execution_price": "close"}}) == \
        L.ExecutionConfig(30.0, "close")


def _ns(text):
    return int(pd.Timestamp(text).value)


def test_session_calendars_expected_last_close_and_scalars():
    # NYSE: Friday 2024-07-05 15:10 New York (19:10 UTC) on 1h bars -> the 14:30 bar close; after the close -> 16:00
    assert CAL.expected_last_close("XNYS", 3600, _ns("2024-07-05T19:10Z")) == _ns("2024-07-05T18:30Z")
    assert CAL.expected_last_close("XNYS", 3600, _ns("2024-07-05T21:00Z")) == _ns("2024-07-05T20:00Z")
    # Independence Day closed, weekend closed: Monday morning still points at Friday's close
    assert CAL.expected_last_close("XNYS", 86400, _ns("2024-07-08T12:00Z")) == _ns("2024-07-05T20:00Z")
    assert dt.date(2024, 7, 4) in CAL._nyse_holidays(2024) and dt.date(2024, 3, 29) in CAL._nyse_holidays(2024)
    # BIST national holiday 2024-10-29 (Tuesday): the daily close is the Monday session's
    assert CAL.expected_last_close("XIST", 86400, _ns("2024-10-29T16:00Z")) == _ns("2024-10-28T15:00Z")
    assert CAL.expected_last_close("CRYPTO_24X7", 3600, _ns("2024-07-05T19:10Z")) == _ns("2024-07-05T19:00Z")
    assert CAL.expected_last_close("NOPE", 3600, 0) is None
    s = CAL.session_scalars("XNYS", _ns("2024-07-05T16:45Z"))            # 12:45 New York: half way
    assert s[1] == 1 and s[0] == pytest.approx(.5)
    assert CAL.session_scalars("XNYS", _ns("2024-07-06T16:45Z"))[2] == 1
    assert CAL.session_scalars("CRYPTO_24X7", 0)[3] == 1 and CAL.session_scalars(None, 0)[4] == 1
    CAL.register_calendar({"id": "TEST_X", "tz": "UTC", "open": "08:00", "close": "16:00", "holidays": ["2024-07-05"]})
    assert CAL.expected_last_close("TEST_X", 86400, _ns("2024-07-05T17:00Z")) == _ns("2024-07-04T16:00Z")


def test_retrieval_full_scan_budget_and_order_invariance():
    rng = np.random.default_rng(0)
    n = 400
    w = rng.random((n, 8))
    ids = np.arange(1000, 1000 + n)
    full = R.RetrievalBudget(k_full=500, C_visit=64, bucket_cap=16, cross_bucket_share=.25)
    v, rep = R.visit_set(w[0], w, ids, full)
    assert rep["full_scan"] and np.array_equal(v, np.arange(n))
    b = R.RetrievalBudget(k_full=100, C_visit=64, bucket_cap=16, cross_bucket_share=.25)
    v, rep = R.visit_set(w[0], w, ids, b, r_target=2)
    assert not rep["full_scan"] and v.size <= 64 and rep["visited"] == v.size
    perm = rng.permutation(n)
    v2, _ = R.visit_set(w[0], w[perm], ids[perm], b, r_target=2)
    assert set(ids[v]) == set(ids[perm][v2])                                # order invariant
    rho0 = rng.normal(size=v.size)
    pick = R.select_contexts(rho0, np.zeros((v.size, 2)), v, ids, 5)
    assert set(pick) == set(v[np.argsort(-np.abs(rho0))[:5]])


def test_budget_chunks_and_capacity_audit():
    assert budget.plan_chunks(1000, 10_000, 1_000_000, safety_factor=1.25) == 800
    with pytest.raises(MemoryError):
        budget.plan_chunks(10**7, 5, 1000)
    cfg = {"budget": {"capacity_grid": {"N": [4, 8], "L": [16]}}, "label": {"execution_latency_seconds": 60.0}}
    rep = budget.run_capacity_audit(lambda n, l: {"recall": 1.0}, cfg, 3600.0, repeats=1)
    assert len(rep["cells"]) == 2 and rep["latency_pass"] and rep["latency_limit_s"] == 60.0
    assert all(c["status"] == "measured" for c in rep["cells"])


def test_first_release_vintage_never_leaks_a_later_correction():
    ct = np.array([1, 2, 2, 3], dtype=np.int64) * H
    av = np.array([1, 2, 5, 3], dtype=np.int64) * H + NS            # bar 2 corrected at hour 5
    ohlcv = np.tile([1., 1., 1., 1., 1.], (4, 1)); ohlcv[2] = [9.] * 5
    sd = StreamData("X", 3600., ct, av, np.array([0, 0, 1, 0], np.int32), ohlcv, np.ones(4, bool), True,
                    np.array([1, 2, 3], np.int64) * H + NS)
    fr = first_release(sd)
    assert not fr.has_revisions and fr.close_time.tolist() == [H, 2 * H, 3 * H]
    assert (fr.ohlcv[:, 3] == 1.).all()                               # the hour-5 correction is not used
    from rmf.features import funding_table_from_frame
    df = pd.DataFrame({"instrument_id": ["A", "A", "A"],
                       "funding_time": pd.to_datetime([0, 0, 8 * H], utc=True),
                       "available_at": pd.to_datetime([NS, 9 * H, 8 * H + NS], utc=True),
                       "funding_interval_hours": [8., 8., 8.], "funding_rate": [1e-4, 9e-4, 2e-4],
                       "revision_id": [0, 1, 0]})
    a = funding_table_from_frame(df)
    b = funding_table_from_frame(df.iloc[[0, 2]].assign(revision_id=0))
    ea, eb = a.events["A"], b.events["A"]                             # the correction is not used
    for f in vars(ea) if hasattr(ea, "__dict__") else ea._fields if hasattr(ea, "_fields") else range(len(ea)):
        x, y = (getattr(ea, f), getattr(eb, f)) if not isinstance(f, int) else (ea[f], eb[f])
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
