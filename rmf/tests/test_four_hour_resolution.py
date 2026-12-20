from dataclasses import replace

import numpy as np
import pytest

from rmf.policy import RESEARCH_SEAL_HOURLY_NS, research_seal_ns
from rmf.profiles import FULL_HYBRID_PRESET, MEASURED_BARS, preset_overrides, release_profile
from rmf.resample import HOUR_NS, four_hour_stream
from rmf.store import StreamData


def hourly(hours, *, lag=0):
    prices = np.asarray(hours, dtype=float) + 10.
    close_time = np.asarray(hours, dtype=np.int64) * HOUR_NS
    avail = close_time + lag
    candles = np.column_stack((prices, prices + 1., prices - 2., prices + .5, prices - 9.))
    return StreamData("A", 3600., close_time, avail, np.zeros(len(hours), dtype=np.int32),
                      candles, np.ones(len(hours), dtype=bool), False, avail.copy())


def test_full_hybrid_four_hours_are_intraday_for_both_variants():
    for variant in ("SELF", "REL"):
        profile = {**release_profile(variant, 14400.),
                   **preset_overrides(FULL_HYBRID_PRESET, variant, 14400.)}
        assert profile["data.eval_dh"] == [[d, h] for d in (1, 0) for h in (1, 3, 6)]
        assert profile["data.horizon_max"] == 6
        assert profile["feature.calendar_har"]
    assert 14400. not in MEASURED_BARS
    assert research_seal_ns(14400.) == RESEARCH_SEAL_HOURLY_NS


def test_ohlcv_alignment_availability_and_input_integrity():
    original = hourly(range(1, 10), lag=1000)
    expected = original.ohlcv.copy()
    aggregated = four_hour_stream(original)
    assert aggregated.bar_seconds == 14400.
    np.testing.assert_array_equal(aggregated.close_time, HOUR_NS * np.array([4, 8]))
    np.testing.assert_array_equal(aggregated.available, aggregated.close_time + 1000)
    np.testing.assert_array_equal(aggregated.first_avail, aggregated.available)
    np.testing.assert_array_equal(aggregated.ohlcv, [[11., 15., 9., 14.5, 14.], [15., 19., 13., 18.5, 30.]])
    np.testing.assert_array_equal(original.ohlcv, expected)


def test_partial_gap_and_missing_components_are_retained_as_missing():
    source = hourly([2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17])
    source.ohlc_present[4] = False
    source.ohlcv[4, :3] = np.nan
    source.ohlcv[5, 4] = np.nan
    bars = four_hour_stream(source)
    np.testing.assert_array_equal(bars.close_time, HOUR_NS * np.array([8, 16]))
    np.testing.assert_array_equal(bars.ohlc_present, [False, True])
    assert bars.ohlcv[0, 3] == 18.5
    assert np.isnan(bars.ohlcv[0, [0, 1, 2, 4]]).all()
    assert four_hour_stream(hourly([])).n_rows == 0


def test_aggregation_is_prefix_consistent_with_delayed_availability():
    original = hourly(range(1, 10))
    original.available[3] = 5 * HOUR_NS + 10
    original.available[4] = 5 * HOUR_NS + 20
    all_bars = four_hour_stream(original)
    n = 3
    prefix = replace(original, close_time=original.close_time[:n], available=original.available[:n],
                     revision=original.revision[:n], ohlcv=original.ohlcv[:n],
                     ohlc_present=original.ohlc_present[:n], first_avail=original.first_avail[:n])
    assert four_hour_stream(prefix).n_rows == 0
    assert all_bars.available[0] == 5 * HOUR_NS + 10


def test_aggregation_refuses_revisions_instead_of_using_future_knowledge():
    source = hourly(range(1, 5))
    with pytest.raises(ValueError, match="unrevised"):
        four_hour_stream(replace(source, has_revisions=True))
    with pytest.raises(ValueError, match="UTC-aligned"):
        four_hour_stream(replace(source, close_time=source.close_time - 1))
