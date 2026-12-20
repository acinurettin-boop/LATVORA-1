"""UTC timestamp round trips across the Unix epoch."""
from dataclasses import replace

import numpy as np
import pytest

from rmf import api, bundle, relational, update
from rmf.config import iso_to_ns
from rmf.forecast import CLOCK_TARGET_BARS, Forecast


def test_negative_forecast_times_remain_dates_and_unknown_target_remains_null():
    f = Forecast(forecast_id="witness", model_id="m", data_version="d", label_version="l",
                 scope_version="s", calibration_version="c", target_stream="S@60.0",
                 asof=-1, issued_at=-1, last_target_event_time=-1, reference_time=-1,
                 reference_price=1., currency="USD", return_start="target_close", d=0, h=1,
                 horizon_nominal_seconds=60., clock=CLOCK_TARGET_BARS, status="OK")
    row = api.Prediction(f, api.ISSUED_RETRO).to_dict()
    for key in ("asof", "issued_at", "last_target_event_time", "reference_time"):
        assert row[key] == "1969-12-31T23:59:59.999999999+00:00"
    refused = api.Prediction(replace(f, status="UNKNOWN_TARGET"), api.ISSUED_RETRO).to_dict()
    assert refused["asof"] == row["asof"]
    assert refused["last_target_event_time"] is None and refused["reference_time"] is None
    refused = api.Prediction(replace(f, status="UNSUPPORTED_QUERY"), api.ISSUED_RETRO).to_dict()
    assert refused["last_target_event_time"] == row["last_target_event_time"]


@pytest.mark.parametrize("format_time", [api._iso, bundle._iso, update._iso, relational._ns_iso])
def test_utc_formatter_retains_microseconds_on_both_sides_of_epoch(format_time):
    for ns in (-1_234_000, 0, 1_234_000):
        assert iso_to_ns(format_time(ns)) == ns


@pytest.mark.parametrize("value", [True, np.bool_(True), -(2**63), 2**63, np.uint64(2**63)])
def test_integer_api_timestamps_refuse_values_outside_the_iso_contract(value):
    for to_ns in (api._to_ns, bundle._to_ns):
        with pytest.raises(api.ApiError):
            to_ns(value)
