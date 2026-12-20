"""An issue once observed must survive appending bars or peer notifications."""
from types import SimpleNamespace

import numpy as np
import pytest

from rmf.ids import MetaTable
from rmf.sampler import PanelSpec, anchors

TARGET = "asset@1.0"
ALIAS = "asset@2.0"
PEER = "peer@1.0"
BILLION = 1_000_000_000


def decisions(stop, cap=1, *, duplicate=True, masked=True, mode="event_causal"):
    data = {TARGET: (1, 11, 31), PEER: (6, 8, 9, 19, 23, 34), ALIAS: (3, 6, 12, 19, 32)}
    streams = {}
    for sid, values in data.items():
        ticks = np.array([v * BILLION for v in values if v < stop], dtype=np.int64)
        streams[sid] = SimpleNamespace(available=ticks, obs=np.ones(len(ticks), bool),
                                       bar_seconds=2. if sid == ALIAS else 1.)
    prep = SimpleNamespace(streams=streams, meta=MetaTable([]))
    ctx = [TARGET, PEER] + ([ALIAS] if duplicate else [])
    panel = PanelSpec("test", [TARGET], ctx, 1., exclude_same_economic_id=masked)
    return [(k, a // BILLION) for _, k, a in
            anchors(prep, panel, 0, stop * BILLION, mode=mode, event_max=cap, visible_only=True)]


@pytest.mark.parametrize("cap", [1, 2, 12])
def test_event_decisions_survive_physical_truncation_at_every_issue(cap):
    complete = decisions(40, cap)
    for end in range(2, 41):
        assert decisions(end, cap) == [row for row in complete if row[1] < end]
    assert decisions(40, cap, duplicate=False) == complete
    assert (0, 6) in complete and (1, 19) in complete and (2, 34) in complete
    assert (0, 3) not in complete
    assert (0, 3) in decisions(40, cap, masked=False)
    assert [a for k, a in complete if k == 0] == [1, 6, 8, 9][:cap + 1]


def test_retrospective_event_policy_remains_explicitly_available():
    from rmf.config import load_config
    from rmf.sampler import DataConfig

    cfg = load_config(overrides=["data.anchor_mode=event_causal"])
    assert DataConfig.from_config(cfg).anchor_mode == "event_causal"
    assert (0, 9) in decisions(40, mode="event")
    assert (0, 6) in decisions(40)


def test_online_schedule_collapses_simultaneous_backfilled_target_closes():
    stream = SimpleNamespace(available=np.array([1, 2, 2, 3]), obs=np.ones(4, bool), bar_seconds=1.)
    prep = SimpleNamespace(streams={TARGET: stream}, meta=MetaTable([]))
    panel = PanelSpec("test", [TARGET], [], 1.)
    assert anchors(prep, panel, 0, 4, mode="event_causal") == [(TARGET, 0, 1), (TARGET, 2, 2), (TARGET, 3, 3)]
