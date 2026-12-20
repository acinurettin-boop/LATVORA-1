"""Causal research HAR references wrapping the existing native HAR kernels."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rmf.features import season_scalars
from rmf.har_reference import FEATURES, checked_record, feature_matrix, predict_cell

from .inputs import predict_arrays, query, timestamp
from .laws import GaussianMixture, NumericalRefusal


SEASON_FEATURES = ("sin_hour", "cos_hour", "sin_weekday", "cos_weekday")


def har_features(prepared, items, *, bar_seconds):
    """Use native HAR predictors; add native as-of season columns for intraday bars."""
    if not np.isfinite(bar_seconds) or not 0 < bar_seconds <= 86400:
        raise ValueError("HAR reference supports positive intraday or daily bars")
    if not prepared.calendar_har:
        raise ValueError("HAR reference needs a causal preparation with calendar_har enabled")
    items = tuple(items)
    for sid, k, asof in items:
        stream = prepared.streams[sid]
        if (stream.bar_seconds != bar_seconds or not 0 <= k < len(stream.available)
                or not stream.obs[k] or stream.available[k] > asof or stream.har_state is None or stream.X.shape[1] < 12):
            raise ValueError("HAR anchor must match a visible observed bar on this resolution")
    base = feature_matrix(prepared, items)
    if bar_seconds < 86400:
        return np.concatenate((base, season_scalars([it[2] for it in items])), axis=1)
    return base


def native_daily_laws(record, rows, *, delay, horizon, parent_model_id=None):
    """Adapt an existing validated daily d=1 native HAR artifact without refitting."""
    d, h = query(delay, horizon)
    if d != 1:
        raise ValueError("native daily HAR record supports delay=1 only")
    record = checked_record(record, parent_model_id=parent_model_id)
    x, scale = predict_arrays(rows, record["train_end_ns"], len(FEATURES))
    if not len(x):
        return []
    horizons = np.full(len(x), h, dtype=np.int64)
    logits, loc, sigma = predict_cell(record, horizons, x, scale)
    return [GaussianMixture(w, mu, s) for w, mu, s in zip(np.exp(logits), loc, sigma)]


@dataclass(frozen=True)
class FittedHAR:
    name: str
    delay: int
    horizon: int
    fit_end_ns: int
    feature_names: tuple
    n_train: int
    mean: np.ndarray
    std: np.ndarray
    keep: np.ndarray
    intercept: float
    coef: np.ndarray
    weights: np.ndarray
    shape: np.ndarray
    fit_scrps: float
    shape_optimizer: dict
    scale_optimizer: dict

    def predict(self, rows, *, delay, horizon):
        if query(delay, horizon) != (self.delay, self.horizon):
            raise ValueError("HAR law must use the fitted target-bar cell")
        x, scale = predict_arrays(rows, self.fit_end_ns, len(self.feature_names))
        norm = (x[:, self.keep] - self.mean[self.keep]) / self.std[self.keep]
        with np.errstate(over="ignore", under="ignore"):
            multipliers = np.exp(self.intercept + norm @ self.coef) * scale
            scales = multipliers[:, None] * self.shape
        if not np.isfinite(scales).all() or (scales <= 0.).any():
            raise NumericalRefusal("HAR predictive scale overflow or underflow")
        loc = np.zeros_like(self.shape)
        return [GaussianMixture(self.weights, loc, s) for s in scales]


def fit_har(rows, *, fit_end_ns, delay, horizon, bar_seconds, min_rows=100) -> FittedHAR:
    """Fit one zero-location K=3 HAR cell from its own causal labels.

    Fresh daily fits use the supplied (delay, horizon), including delay zero.
    The legacy native daily record format remains tied to delay one.
    """
    from .har_fit import fit_const_shape, fit_gauss0, fit_linear_scale

    d, h = query(delay, horizon)
    cutoff = timestamp(fit_end_ns)
    if not np.isfinite(bar_seconds) or not 0 < bar_seconds <= 86400:
        raise ValueError("HAR reference supports positive intraday or daily bars")
    if type(min_rows) is not int or min_rows < 2:
        raise ValueError("invalid HAR training support floor")
    features = FEATURES + SEASON_FEATURES if bar_seconds < 86400 else FEATURES
    x, _, scale, y, _, valid = rows.arrays(cutoff)
    if x.shape[1] != len(features):
        raise ValueError("HAR input columns must match the chosen resolution")
    if valid.sum() < min_rows:
        raise ValueError(f"HAR needs at least {min_rows} mature training labels")
    # Native normalizer uses training anchors (features are already known), not only mature labels.
    mean, std = x.mean(0), x.std(0)
    keep = std > 1e-12 * np.maximum(np.abs(mean), 1.)
    if not keep.any():
        raise ValueError("no variable HAR predictors")
    norm = (x[valid][:, keep] - mean[keep]) / std[keep]
    z = y[valid] / scale[valid]
    sigma = fit_gauss0(z)
    if not np.isfinite(sigma) or sigma <= 0.:
        raise NumericalRefusal("cannot fit HAR Gaussian initialization")
    shape_trace, scale_trace = {}, {}
    shape = fit_const_shape(z, sigma, diagnostics=shape_trace)
    weights, sigmas = shape["weights"], shape["sigmas"]
    fit = fit_linear_scale(norm, z, weights, sigmas, diagnostics=scale_trace)
    coef, intercept = fit["coef"], fit["intercept"]
    if (not all(np.isfinite(v).all() for v in (weights, sigmas, coef, intercept, fit["train_crps"]))
            or (weights <= 0.).any() or (sigmas <= 0.).any()):
        raise NumericalRefusal("non-finite or degenerate HAR fitted parameters")
    name = "HAR-native-kernels-daily" if bar_seconds == 86400 else "HAR-seasonal-intraday"
    for array in (mean, std, keep, coef, weights, sigmas):
        array.setflags(write=False)
    return FittedHAR(name, d, h, cutoff, features, int(valid.sum()), mean, std, keep,
                     intercept, coef, weights, sigmas, fit["train_crps"], shape_trace, scale_trace)
