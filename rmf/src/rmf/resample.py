"""Aggregate complete, UTC-aligned hourly bars into four-hour bars."""

from __future__ import annotations

import numpy as np

from .store import StreamData

HOUR_NS = 3_600_000_000_000
FOUR_HOUR_SECONDS = 14_400.0


def four_hour_stream(source: StreamData) -> StreamData:
    """Build (T-4h, T] bars for UTC multiples of four hours.

    A missing hourly bar leaves a gap. Availability is the last component's
    availability. A window with close-only data remains close-only, and volume
    stays missing if any component's volume is missing.
    """
    if source.bar_seconds != 3600.0:
        raise ValueError("four-hour aggregation requires hourly bars")
    if source.has_revisions or np.any(source.revision != 0):
        raise ValueError("four-hour aggregation requires unrevised source bars")

    close, available = source.close_time, source.available
    if (np.any(close % HOUR_NS != 0) or np.any(close[1:] <= close[:-1])
            or np.any(available[1:] < available[:-1]) or np.any(available < close)):
        raise ValueError("hourly bars must be UTC-aligned, close-ordered, and causally available")

    end = np.flatnonzero(close % (4 * HOUR_NS) == 0)
    end = end[end >= 3]
    # With strictly increasing UTC hourly closes, a three-hour span across
    # four records is equivalent to mutual hourly adjacency.
    end = end[(close[end] - close[end - 3]) == 3 * HOUR_NS]
    parts = end[:, None] - np.arange(3, -1, -1)
    candle = source.ohlcv[parts]
    present = source.ohlc_present[parts].all(axis=1)
    values = np.column_stack((candle[:, 0, 0], candle[:, :, 1].max(axis=1),
                              candle[:, :, 2].min(axis=1), candle[:, -1, 3],
                              candle[:, :, 4].sum(axis=1)))
    values[~present, :3] = np.nan
    if np.isinf(values[:, 4]).any():
        raise ValueError("aggregate volume overflows")

    visible = available[end]
    return StreamData(source.instrument_id, FOUR_HOUR_SECONDS, close[end], visible,
                      np.zeros(end.size, dtype=np.int32), values, present, False, visible.copy())
