"""Fresh daily HAR cells use their own physical labels and causal fit cutoff."""
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from probabilistic_references.har import fit_har, native_daily_laws  # noqa: E402
from probabilistic_references.inputs import FeatureRows, TrainingRows  # noqa: E402
from rmf.har_reference import FEATURES, SCHEMA, record_digest  # noqa: E402


DAY_NS = 86_400_000_000_000
FIT_ANCHORS = 144


@pytest.fixture(scope="module")
def daily_tape():
    day = np.arange(FIT_ANCHORS + 5, dtype=np.int64)
    available_ns = (day + 1) * DAY_NS + 1_000_000_000
    # The observed day's scale is known at publication. The next return's
    # innovation is independent of it, while the scale alternates predictably.
    observed_scale = np.where(day % 2 == 0, 0.016, 0.004)
    innovation = np.random.default_rng(37).standard_normal(len(day) - 1)
    log_close = np.r_[0.0, np.cumsum(observed_scale[:-1] * innovation)]

    x = np.zeros((len(day), len(FEATURES)))
    x[:, FEATURES.index("log_vol")] = np.log(observed_scale)
    inputs = FeatureRows(x, available_ns, available_ns, np.full(len(day), 0.01))
    return log_close, inputs


def training_rows(log_close, inputs, delay, *, anchors=FIT_ANCHORS):
    entry = np.arange(anchors) + delay
    exit_ = entry + 1
    prefix = FeatureRows(inputs.x[:anchors], inputs.asof_ns[:anchors],
                         inputs.feature_available_ns[:anchors], inputs.protocol_scale[:anchors])
    y_log = log_close[exit_] - log_close[entry]
    maturity = np.maximum(inputs.feature_available_ns[entry], inputs.feature_available_ns[exit_])
    return TrainingRows(prefix, y_log, maturity)


@pytest.fixture(scope="module")
def fitted_daily(daily_tape):
    log_close, inputs = daily_tape
    cutoff = int(inputs.asof_ns[FIT_ANCHORS])
    result = {}
    for delay in (0, 1):
        rows = training_rows(log_close, inputs, delay)
        fit = fit_har(rows, fit_end_ns=cutoff, delay=delay, horizon=1, bar_seconds=86400)
        result[delay] = rows, fit
    return result, cutoff


@pytest.mark.parametrize("delay", [0, 1])
def test_fresh_daily_har_fits_its_physical_cell(daily_tape, fitted_daily, delay):
    _, inputs = daily_tape
    fits, cutoff = fitted_daily
    _, fit = fits[delay]
    assert (fit.delay, fit.horizon, fit.fit_end_ns) == (delay, 1, cutoff)
    assert fit.name == "HAR-native-kernels-daily"
    assert fit.feature_names == FEATURES and fit.n_train == FIT_ANCHORS - delay - 1
    assert fit.shape_optimizer["iterations"] > 0 and fit.scale_optimizer["iterations"] > 0
    with pytest.raises(FrozenInstanceError):
        fit.delay = 1 - delay

    after = slice(FIT_ANCHORS, FIT_ANCHORS + 2)
    forecast_rows = FeatureRows(inputs.x[after], inputs.asof_ns[after],
                               inputs.feature_available_ns[after], inputs.protocol_scale[after])
    first, second = fit.predict(forecast_rows, delay=delay, horizon=1)
    wide, narrow = (first, second) if delay == 0 else (second, first)
    assert np.all(wide.scale > narrow.scale)
    assert wide.sf(0.0) == pytest.approx(0.5)
    assert np.isfinite(wide.crps(0.005))
    with pytest.raises(ValueError, match="fitted target-bar cell"):
        fit.predict(forecast_rows, delay=1 - delay, horizon=1)
    with pytest.raises(ValueError, match="fitted target-bar cell"):
        fit.predict(forecast_rows, delay=delay, horizon=2)


@pytest.mark.parametrize("delay", [0, 1])
def test_daily_har_fit_ignores_labels_unavailable_at_cutoff(daily_tape, fitted_daily, delay):
    log_close, inputs = daily_tape
    fits, cutoff = fitted_daily
    rows, fit = fits[delay]
    assert np.count_nonzero(rows.label_available_ns == cutoff) == 1
    withheld = rows.label_available_ns >= cutoff
    altered = replace(rows, y_log=np.where(withheld, np.nan, rows.y_log))
    replay = fit_har(altered, fit_end_ns=cutoff, delay=delay, horizon=1, bar_seconds=86400)

    for field in ("mean", "std", "keep", "coef", "weights", "shape"):
        np.testing.assert_array_equal(getattr(replay, field), getattr(fit, field))
    assert (replay.intercept, replay.fit_scrps, replay.n_train) == (fit.intercept, fit.fit_scrps, fit.n_train)

    held_out = training_rows(log_close, inputs, delay, anchors=FIT_ANCHORS + 1)
    with pytest.raises(ValueError, match="anchor at/after the fit boundary"):
        fit_har(held_out, fit_end_ns=cutoff, delay=delay, horizon=1, bar_seconds=86400)


def test_legacy_daily_har_record_remains_bound_to_delay_one(daily_tape, fitted_daily):
    _, inputs = daily_tape
    fits, cutoff = fitted_daily
    _, fit = fits[1]
    record = {
        "schema": SCHEMA,
        "parent_model_id": "synthetic",
        "train_end_ns": cutoff,
        "bar_seconds": 86400,
        "feature_names": list(FEATURES),
        "feature_mean": fit.mean.tolist(),
        "feature_std": fit.std.tolist(),
        "feature_keep": fit.keep.tolist(),
        "cells": {"1": {"weights": fit.weights.tolist(), "sigmas": fit.shape.tolist(),
                        "coef": fit.coef.tolist(), "intercept": fit.intercept}},
    }
    record["digest"] = record_digest(record)
    after = slice(FIT_ANCHORS, FIT_ANCHORS + 1)
    forecast_rows = FeatureRows(inputs.x[after], inputs.asof_ns[after],
                               inputs.feature_available_ns[after], inputs.protocol_scale[after])
    current, = fit.predict(forecast_rows, delay=1, horizon=1)
    legacy, = native_daily_laws(record, forecast_rows, delay=1, horizon=1, parent_model_id="synthetic")
    np.testing.assert_allclose(legacy.scale, current.scale, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(legacy.weights, current.weights, rtol=1e-13, atol=0.0)
    with pytest.raises(ValueError, match="delay=1 only"):
        native_daily_laws(record, forecast_rows, delay=0, horizon=1, parent_model_id="synthetic")
