"""Point-in-time inputs to the research references.

The caller builds each matrix from the authoritative snapshot and native target-bar labels.
Timestamps are UTC nanoseconds. A timestamp records information availability, not candle close.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np


def timestamp(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or not -(1 << 63) <= value < 1 << 63:
        raise ValueError("timestamps must be signed int64 nanoseconds")
    return int(value)


def query(delay, horizon):
    if (isinstance(delay, bool) or not isinstance(delay, Integral) or delay < 0
            or isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon < 1):
        raise ValueError("target-bar query needs integer delay >= 0 and horizon >= 1")
    return int(delay), int(horizon)


def ns_vector(value, n):
    array = np.asarray(value)
    if array.shape != (n,) or array.dtype.kind != "i" or array.dtype.itemsize > 8:
        raise ValueError("timestamps must be an aligned signed-integer vector")
    return array.astype(np.int64, copy=False)


def row_vector(value, n):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (n,) or not np.isfinite(array).all():
        raise ValueError("numeric inputs must be finite aligned row vectors")
    return array


@dataclass(frozen=True)
class FeatureRows:
    x: np.ndarray
    asof_ns: np.ndarray
    feature_available_ns: np.ndarray
    protocol_scale: np.ndarray

    def arrays(self):
        x = np.asarray(self.x, dtype=np.float64)
        if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError("features must be a finite [rows, columns] matrix")
        n = len(x)
        asof = ns_vector(self.asof_ns, n)
        known = ns_vector(self.feature_available_ns, n)
        scale = row_vector(self.protocol_scale, n)
        if (known > asof).any() or (scale <= 0.).any():
            raise ValueError("features must be known at as-of and protocol scale must be positive")
        return x, asof, scale


@dataclass(frozen=True)
class TrainingRows:
    inputs: FeatureRows
    y_log: np.ndarray
    label_available_ns: np.ndarray

    def arrays(self, fit_end_ns):
        x, asof, scale = self.inputs.arrays()
        labels = np.asarray(self.y_log, dtype=np.float64)
        if labels.shape != (len(x),):
            raise ValueError("log-return labels must align with training rows")
        maturity = ns_vector(self.label_available_ns, len(x))
        cutoff = timestamp(fit_end_ns)
        if (asof >= cutoff).any():
            raise ValueError("training input includes an anchor at/after the fit boundary")
        if (maturity <= asof).any():
            raise ValueError("labels must mature after the forecast as-of")
        mature = maturity < cutoff
        if not np.isfinite(labels[mature]).all():
            raise ValueError("mature training labels must be finite")
        return x, asof, scale, np.where(mature, labels, 0.), maturity, mature


def predict_arrays(rows, fit_end_ns, width):
    x, asof, scale = rows.arrays()
    if (asof < fit_end_ns).any():
        raise ValueError("forecast as-of precedes the frozen fit boundary")
    if x.shape[1] != width:
        raise ValueError("forecast feature columns do not match the fitted model")
    return x, scale
