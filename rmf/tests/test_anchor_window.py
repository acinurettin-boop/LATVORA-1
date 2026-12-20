"""Windowed event enumeration preserves asynchronous availability and boundaries."""
import numpy as np
import pytest
from rmf.sampler import PanelSpec, anchors
from test_limits_sampler import anchors_reference, async_times, light_prepared


@pytest.mark.parametrize('seed', [11, 23, 47])
@pytest.mark.parametrize('bar_seconds', [60., 300., 900., 3600., 86400.])
def test_event_windows_preserve_ties_and_boundary_events(seed, bar_seconds):
    times = async_times(8, 800, bar_seconds, seed, shared=2, ragged=True)
    prep = light_prepared(times, bar_seconds)
    sids = sorted(times)
    bar_ns = int(bar_seconds * 1e9)
    lo = int(times[sids[0]][300])
    for contexts in (sids, sids[1:], [sids[0]], [], sids + [sids[1]]):
        panel = PanelSpec('window', sids[:3], contexts, bar_seconds)
        for shift in (-1, 0, 1):
            for width in (0, 1, 7 * bar_ns):
                start, end = lo + shift, lo + shift + width
                opts = dict(mode='event', stride=3, event_max=3,
                            offsets={s: i % 3 for i, s in enumerate(sids[:3])})
                assert anchors(prep, panel, start, end, **opts) == anchors_reference(prep, panel, start, end, **opts)
    # Arbitrarily many evaluation windows must not retain a separate time array each.
    assert not prep._cache
