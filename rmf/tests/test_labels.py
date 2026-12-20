"""labels.py: y = logc[k+d+h] - logc[k+d] on the target's own bar counter, span censoring, purge."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import DAY_S, meta_for, mk_bars
from rmf import config as C
from rmf.bars import validate_bars
from rmf.features import FeatureConfig, prepare
from rmf.ids import stream_id
from rmf.labels import LabelConfig, label, labels_batch
from rmf.store import Store

NS_DAY = 86_400 * 10**9
T0 = 1_600_000_000 * 10**9
CLOSES = [100, 102, 101, 105, 104, 110, 108, 107, 111, 115, 114, 118, 120, 119, 121]
# bars 0..5 on consecutive days, then a 5-day closure (bars 6.. start 5 days after bar 5)
DAYS = [1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16, 17, 18, 19]


def make(lag_ns=0, closes=CLOSES, days=DAYS):
    ct = T0 + np.array(days, dtype=np.int64) * NS_DAY
    df = mk_bars(closes, ct, available_lag_ns=lag_ns)
    df, _ = validate_bars(df, ohlc_tol=1e-6, allow_close_only=False, build_cutoff_ns=None)
    store = Store.build(df, meta_for("X"), name="l")
    ps = prepare(store, FeatureConfig.from_config(C.load_config())).streams[stream_id("X", DAY_S)]
    return ps


def lc(slack=0.0, factor=3.0):
    return LabelConfig(max_span_factor=factor, span_slack_seconds=slack)


def test_batch_label_does_not_accept_a_wrapped_elapsed_span():
    times = np.array([-8_000_000_000_000_000_000, 8_000_000_000_000_000_000], dtype=np.int64)
    ps = SimpleNamespace(logc=np.array([0., 1.]), close_time=times, available=times, bar_seconds=DAY_S)
    assert not label(ps, 0, 0, 1, lc())[1]
    y, valid = labels_batch(ps, [0], [0], [1], lc(), None)
    assert not valid.item()
    assert y.item() == 0.


def test_hand_example_on_the_bar_counter():
    ps = make()
    y, ok, ex = label(ps, 2, 1, 2, lc())  # entry bar 3 (105), exit bar 5 (110)
    assert ok and abs(y - math.log(110 / 105)) < 1e-12 and ex == int(ps.available[5])
    y, ok, _ = label(ps, 4, 0, 1, lc())  # reference bar 4 (104) -> bar 5 (110)
    assert ok and abs(y - math.log(110 / 104)) < 1e-12
    y, ok, _ = label(ps, 0, 3, 4, lc())  # entry bar 3, exit bar 7
    assert abs(y - math.log(107 / 105)) < 1e-12
    # d > 0: the label does not involve C[k] (unknowable start is not filled / referenced)
    other = make(closes=[100 * 1.5] + CLOSES[1:])
    assert label(other, 0, 2, 3, lc())[0] == label(ps, 0, 2, 3, lc())[0]
    assert label(other, 0, 0, 3, lc())[0] != label(ps, 0, 0, 3, lc())[0]  # d = 0 starts at C[k]


def test_missing_bars_are_not_bars_and_span_rule_censors():
    ps = make()
    # bars 5 -> 6 are 5 days apart (4 missing days): the counter skips them
    y, ok, _ = label(ps, 5, 0, 1, lc())
    assert abs(y - math.log(108 / 110)) < 1e-12
    assert not ok  # span 5 days > 3 * 1 * 1 day
    assert label(ps, 5, 0, 1, lc(slack=2 * 86400.0))[1]  # 3 + 2 days of slack admits it
    assert not label(ps, 5, 0, 1, lc(slack=2 * 86400.0 - 1))[1]
    # exact boundary is inclusive: bars 4 -> 6 over (d+h)=2 => limit 6 days, span exactly 6 days
    assert label(ps, 4, 1, 1, lc())[1]
    assert not label(ps, 4, 1, 1, lc(factor=2.999))[1]
    # a window entirely inside the gap-free stretch is fine
    assert label(ps, 7, 0, 2, lc())[1]


def test_out_of_range_exit_is_invalid_not_filled():
    ps = make()
    y, ok, ex = label(ps, 13, 1, 2, lc())
    assert math.isnan(y) and not ok and ex == -1
    y, ok, ex = label(ps, 12, 1, 1, lc())  # exit bar 14 is the last bar: exists
    assert ok and abs(y - math.log(121 / 119)) < 1e-12
    assert not label(ps, 13, 0, 2, lc())[1]
    assert not label(ps, -1, 0, 1, lc())[1]


def test_purge_uses_availability_of_the_exit_bar_strictly():
    ps = make(lag_ns=15 * 60 * 10**9)  # available = close + 15 min
    k, d, h = 1, 0, 2
    av = int(ps.available[k + d + h])
    assert label(ps, k, d, h, lc(), exit_before_ns=av)[1] is False  # available[exit] < split_end is strict
    assert label(ps, k, d, h, lc(), exit_before_ns=av + 1)[1] is True
    # a split ending after the exit bar's *close* but before its availability must not admit the label
    close = int(ps.close_time[k + d + h])
    assert close < av
    assert label(ps, k, d, h, lc(), exit_before_ns=close + 60 * 10**9)[1] is False
    # no purge requested
    assert label(ps, k, d, h, lc(), exit_before_ns=None)[1] is True


def test_invalid_arguments_and_clock():
    ps = make()
    with pytest.raises(ValueError):
        label(ps, 3, -1, 1, lc())
    with pytest.raises(ValueError):
        label(ps, 3, 0, 0, lc())
    with pytest.raises(ValueError, match="UNSUPPORTED_CLOCK"):
        LabelConfig(3.0, 0.0, horizon_clock="calendar")
    assert LabelConfig.from_config(C.load_config(overrides=["label.span_slack_seconds=60"])) == LabelConfig(3.0, 60.0)


def test_labels_batch_matches_scalar_label():
    ps = make(lag_ns=15 * 60 * 10**9)
    rng = np.random.default_rng(0)
    ks = np.arange(-1, 17)
    d = np.array([0, 1, 0, 2, 1, 0], dtype=np.int64)
    h = np.array([1, 1, 3, 2, 5, 9], dtype=np.int64)
    for cfg in (lc(), lc(slack=3 * 86400.0)):
        for eb in (None, int(ps.available[9]), int(ps.available[9]) + 1):
            y, v = labels_batch(ps, ks, d, h, cfg, eb)
            assert y.shape == v.shape == (len(ks), len(d)) and y.dtype == np.float32 and v.dtype == bool
            for i, k in enumerate(ks):
                for q in range(len(d)):
                    ys, vs, _ = label(ps, int(k), int(d[q]), int(h[q]), cfg, exit_before_ns=eb)
                    assert v[i, q] == vs, (k, d[q], h[q])
                    assert y[i, q] == (np.float32(ys) if vs else 0.0)  # invalid entries are zero, never NaN
    with pytest.raises(ValueError):
        labels_batch(ps, ks, np.array([0]), np.array([0]), lc(), None)


def test_purge_leaves_only_matured_labels():
    ps = make()
    ks = np.arange(0, 15)
    d = np.array([0], dtype=np.int64)
    h = np.array([2], dtype=np.int64)
    split_end = int(ps.available[9])
    y, v = labels_batch(ps, ks, d, h, lc(slack=3 * 86400.0), split_end)
    exit_av = np.where(ks + 2 < 15, ps.available[np.minimum(ks + 2, 14)], 2**62)
    assert (v[:, 0] == ((exit_av < split_end) & (ks + 2 < 15))).all()
    assert v[:, 0].sum() == 7  # exits at bars 2..8 mature before bar 9 becomes available

@pytest.mark.parametrize("factor,slack",[(0.,0.),(-1.,0.),(np.nan,0.),(np.inf,0.),(3.,-1.),(3.,np.nan),(3.,np.inf),(True,0.)])
def test_invalid_label_span_config(factor,slack):
    with pytest.raises(ValueError):
        LabelConfig(factor,slack)

@pytest.mark.parametrize("ks,d,h",[
    ([1.9],[0],[1]), ([1],[.9],[1]), ([1],[0],[1.9]),
    ([1],[0,1],[1]), ([1],[0],[1,2]), ([[1]],[0],[1]),
    ([1],[True],[1]), ([1],[0],np.array([2**63+1],dtype=np.uint64)),
])
def test_label_batch_refuses_ambiguous_query_vectors(ks,d,h):
    with pytest.raises(ValueError):
        labels_batch(make(),ks,d,h,lc(),None)

def test_scalar_label_rejects_boolean_indices():
    with pytest.raises((ValueError,TypeError)):
        label(make(),True,0,1,lc())


@pytest.mark.parametrize("offset", [-1, 0, 1, 2])
def test_long_calendar_span_is_exact_to_one_nanosecond(offset):
    # The maximum is 180 days for a 60-bar query with the ordinary factor of three.
    times = np.linspace(0, 180 * NS_DAY, 61, dtype=np.int64)
    times[-1] += offset
    ps = SimpleNamespace(logc=np.arange(61.), close_time=times, available=times, bar_seconds=DAY_S)
    assert label(ps, 0, 0, 60, lc())[1] == (offset <= 0)
    _, valid = labels_batch(ps, [0], [0], [60], lc(), None)
    assert valid.item() == (offset <= 0)


def test_calendar_span_limits_cover_full_timestamp_range_and_broadcast():
    from rmf.labels import valid_label_spans

    ends = np.array([2**63 - 1, 180 * NS_DAY + 1], dtype=np.int64)
    starts = np.array([-2**63, 0], dtype=np.int64)
    caps = np.array([1.e300, 60.])
    np.testing.assert_array_equal(valid_label_spans(ends, starts, caps, lc(), DAY_S), [True, False])
    np.testing.assert_array_equal(valid_label_spans(starts, ends, caps, lc(), DAY_S), [False, False])
