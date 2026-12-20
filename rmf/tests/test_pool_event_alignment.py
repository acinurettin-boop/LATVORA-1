"""Mixed-bar member clocks can refer to different realized returns."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from conftest import meta_for, mk_bars
from test_ledger import v1_ledger_file
from rmf import api, bundle
from rmf.config import iso_to_ns, load_defaults
from rmf.features import FeatureConfig, prepare
from rmf.forecast import Forecast, POOL_EVENT_ALIGNMENT_UNVERIFIED
from rmf.ids import stream_id
from rmf.labels import LabelConfig, label
from rmf.ledger import CLASS_LIVE, IssueRejected, Ledger
from rmf.store import Store


HOUR, DAY, HOUR_NS = 3600, 86400, 3_600_000_000_000
REFERENCE = iso_to_ns("2026-11-16T17:00:00Z")


def fixed_group(meta, store, iid, group, bar, h, nominal):
    sid = stream_id(iid, bar)
    forecast = Forecast(
        forecast_id=f"forecast-{bar}", model_id=f"fixed-{bar}", data_version=store.data_version,
        label_version="lv", scope_version="sv", calibration_version="cv", target_stream=sid,
        asof=REFERENCE, issued_at=REFERENCE, last_target_event_time=REFERENCE, reference_price=100.,
        reference_time=REFERENCE, currency="USD", return_start="close of bar k", d=0, h=h,
        horizon_nominal_seconds=nominal, clock="target_bars", status="OK",
        weights=[1.], loc=[0.01 * (group + 1)], scale=[0.025])
    prediction = api.Prediction(forecast, api.ISSUED_LIVE)
    prediction._target_meta = meta.as_of(iid, REFERENCE)
    return api.PoolGroupRow(group, forecast.model_id, bar, 1, sid, 0, h, "OK", prediction=prediction)


@pytest.mark.parametrize("hours,exit_hour", [
    ([0, *[24 * day + slot for day in range(1, 5) for slot in range(-7, 1)]], 72),
    (list(range(97)), 24),
    ([hour for hour in range(97) if hour != 13], 25),
], ids=("complete_sessions", "complete_continuous", "missing_hour"))
def test_mixed_bar_pool_preserves_settlement_and_marks_unverified_event(hours, exit_hour):
    iid = "SYNTH"
    meta = meta_for(iid)
    prices = {0: 100., 24: 101., 25: 104., 72: 102.}
    frames = [mk_bars([prices.get(k, 100.) for k in offsets], REFERENCE + HOUR_NS * np.array(offsets),
                      bar_seconds=bar, iid=iid) for bar, offsets in ((DAY, [0, 24, 48, 72, 96]), (HOUR, hours))]
    store = Store.build(pd.concat(frames, ignore_index=True), meta, name="pool-event")
    prepared = prepare(store, FeatureConfig.from_config(load_defaults()))
    groups, labels = [], {}
    for group, (bar, h, slack) in enumerate(((DAY, 1, 5 * DAY), (HOUR, 24, 6 * HOUR))):
        sid = stream_id(iid, bar)
        groups.append(fixed_group(meta, store, iid, group, bar, h, DAY))
        y, valid, exit_at = label(prepared.streams[sid], 0, 0, h, LabelConfig(3.0, slack))
        assert valid
        labels[bar] = (y, exit_at)
    assert labels[DAY][1] == REFERENCE + 24 * HOUR_NS
    assert labels[HOUR][1] == REFERENCE + exit_hour * HOUR_NS
    assert (labels[DAY][0] == labels[HOUR][0]) == (exit_hour == 24)

    model_id = api.pool_model_id([g.model_id for g in groups])
    pooled = api._pool_row(iid, DAY, 0., groups, api.Query(0, 1), REFERENCE, REFERENCE, api.ISSUED_LIVE, model_id, 2)
    assert pooled.status == "OK" and pooled.event_alignment == "UNVERIFIED"
    assert pooled.warnings == [POOL_EVENT_ALIGNMENT_UNVERIFIED]
    assert pooled.weights == [.5, .5] and pooled.loc == [.02, .01]
    events = [g["event"] for g in pooled.to_dict()["pool_groups"]]
    assert [(event["d"], event["h"], event["clock"]) for event in events] == [
        (0, 1, "target_bars"), (0, 24, "target_bars")]
    assert all(event["reference_time_ns"] == REFERENCE and event["label_version"] == "lv" for event in events)

    pack = bundle.Bundle(None, "test-bundle", None, api.POOL_RULE, bundle.CORE_VERSION, ())
    row = bundle._wrap(pack, pooled, iid, REFERENCE)
    forecast = row.to_forecast()
    assert forecast.target_stream == stream_id(iid, HOUR) and forecast.h == 24
    assert POOL_EVENT_ALIGNMENT_UNVERIFIED in forecast.warnings

    legacy = replace(forecast, forecast_id="legacy", warnings=[])
    now = REFERENCE
    with Ledger(":memory:", clock=lambda: now) as ledger:
        result_ref = ledger.issue(row)
        with pytest.raises(IssueRejected, match="already recorded"):
            ledger.issue(row)
        legacy_ref = ledger.issue(legacy, issued_mode=api.ISSUED_LIVE)
        stored = ledger.forecast(result_ref)
        assert stored.pool["event_alignment"] == "UNVERIFIED"
        assert [g["event"] for g in stored.pool["members"]] == events
        now = REFERENCE + 96 * HOUR_NS
        for ref in (result_ref, legacy_ref):
            outcome = ledger.settle(ref, store)
            assert (outcome.realized_log_return, outcome.exit_bar_close) == labels[HOUR]
        assert ledger.settled_rows() == {}
        quality = ledger.metrics()
        proxy = ledger.metrics(include_unverified_pool=True)
        assert quality["classes"][CLASS_LIVE]["overall"]["n"] == 0
        assert proxy["classes"][CLASS_LIVE]["overall"]["n"] == 2
        assert quality["event_alignment"] == {"counts": {"UNVERIFIED": 1, "LEGACY_UNVERIFIED": 1},
                                               "included_as_finest_settlement_proxy": False}
        assert proxy["event_alignment"]["included_as_finest_settlement_proxy"]


def test_v1_legacy_pool_with_rounded_equal_nominal_bar_sizes_is_unverified(tmp_path):
    iid, coarse, fine = "SYNTH", 3600.0000001, 3600.
    meta = meta_for(iid)
    frames = [
        mk_bars([100., close], REFERENCE + HOUR_NS * np.array([0, exit_hour]), bar_seconds=bar, iid=iid)
        for bar, close, exit_hour in [(coarse, 102., 2), (fine, 101., 1)]
    ]
    store = Store.build(pd.concat(frames, ignore_index=True), meta, name="rounded-legacy-pool")
    groups = [fixed_group(meta, store, iid, group, bar, api._bar_multiple(HOUR, bar), HOUR)
              for group, bar in enumerate((coarse, fine))]
    model_id = api.pool_model_id([g.model_id for g in groups])
    pooled = api._pool_row(iid, HOUR, 0., groups, api.Query(0, 1), REFERENCE, REFERENCE, api.ISSUED_LIVE, model_id, 2)
    assert len(pooled.contributors) == 2 and pooled.event_alignment == "UNVERIFIED"
    pack = bundle.Bundle(None, "rounded-bundle", None, api.POOL_RULE, bundle.CORE_VERSION, ())
    current = bundle._wrap(pack, pooled, iid, REFERENCE).to_forecast()
    assert current.context_contract.startswith("bundle-v1:3600,3600;")
    legacy = replace(current, warnings=[])

    path = tmp_path / "ledger-v1.sqlite"
    v1_ledger_file(path)
    now = REFERENCE
    with Ledger(path, must_exist=True, clock=lambda: now) as ledger:
        ref = ledger.issue(legacy, issued_mode=api.ISSUED_LIVE)
        assert not ledger.keyed and ledger.forecast(ref).pool is None
        now += 2 * HOUR_NS
        assert ledger.settle(ref, store).exit_bar_close == REFERENCE + HOUR_NS
        assert ledger.settled_rows() == {}
        quality = ledger.metrics()
        proxy = ledger.metrics(include_unverified_pool=True)
        assert quality["event_alignment"]["counts"] == {"UNVERIFIED": 0, "LEGACY_UNVERIFIED": 1}
        assert quality["classes"][CLASS_LIVE]["overall"]["n"] == 0
        assert proxy["classes"][CLASS_LIVE]["overall"]["n"] == 1
