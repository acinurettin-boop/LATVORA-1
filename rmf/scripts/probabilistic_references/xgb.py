"""Pure XGBoost conditional-location Gaussian reference in protocol z units."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .inputs import predict_arrays, query, timestamp
from .laws import GaussianMixture, NumericalRefusal


class ReferenceUnavailable(RuntimeError):
    """The requested reference backend is not importable; no substitute is fit."""


@dataclass(frozen=True)
class XGBPlan:
    stop_start_ns: int
    seed: int
    max_trees: int = 160
    early_stopping_rounds: int = 12
    min_rows: int = 50
    sigma_floor_z: float = 1e-6

    def __post_init__(self):
        timestamp(self.stop_start_ns)
        if (type(self.seed) is not int or not 0 <= self.seed < (1 << 31)
                or type(self.max_trees) is not int or self.max_trees < 1
                or type(self.early_stopping_rounds) is not int or self.early_stopping_rounds < 1
                or type(self.min_rows) is not int or self.min_rows < 2
                or not isfinite(self.sigma_floor_z) or self.sigma_floor_z <= 0.):
            raise ValueError("invalid XGBoost plan")


@dataclass(frozen=True)
class FittedXGB:
    regressor: object
    delay: int
    horizon: int
    fit_end_ns: int
    n_features: int
    backend_version: str
    best_trees: int
    n_inner_fit: int
    n_inner_stop: int
    n_final_fit: int
    sigma_train_z: float

    def predict(self, rows, *, delay, horizon):
        if query(delay, horizon) != (self.delay, self.horizon):
            raise ValueError("XGBoost law must use the fitted target-bar cell")
        x, b = predict_arrays(rows, self.fit_end_ns, self.n_features)
        if not len(x):
            return []
        location = np.asarray(self.regressor.predict(x), dtype=np.float64) * b
        sigma = self.sigma_train_z * b
        if not np.isfinite(location).all() or not np.isfinite(sigma).all() or (sigma <= 0.).any():
            raise NumericalRefusal("non-finite XGBoost Gaussian law")
        return [GaussianMixture([1.], [mu], [s]) for mu, s in zip(location, sigma)]


def fit_xgb_gaussian(rows, *, fit_end_ns, delay, horizon, plan: XGBPlan) -> FittedXGB:
    """Select tree count on prior, purged stop rows; refit using all mature training rows.

    The scale is the Gaussian MLE residual RMS in z space on the refit training
    rows, with a recorded positive floor. The external as-of scale b then maps
    this law to actual log returns. No ridge admission/fallback is used.
    """
    try:
        from xgboost import XGBRegressor, __version__
    except ImportError as exc:
        raise ReferenceUnavailable("the pure XGBoost reference requires an importable xgboost") from exc

    d, h = query(delay, horizon)
    cutoff = timestamp(fit_end_ns)
    if plan.stop_start_ns >= cutoff:
        raise ValueError("XGBoost early-stop start must precede final training cutoff")
    x, asof, scale, y, maturity, mature = rows.arrays(cutoff)
    fit = (asof < plan.stop_start_ns) & (maturity < plan.stop_start_ns)
    stop = (asof >= plan.stop_start_ns) & mature
    if min(fit.sum(), stop.sum()) < plan.min_rows:
        raise ValueError("too few purged XGBoost fitting or stopping rows")
    z = y / scale
    kw = dict(tree_method="hist", max_depth=2, min_child_weight=50,
              learning_rate=0.035, subsample=0.8, colsample_bytree=0.85,
              reg_lambda=20.0, reg_alpha=1.0, random_state=plan.seed,
              n_jobs=1, device="cpu", objective="reg:squarederror", eval_metric="rmse")
    inner = XGBRegressor(**kw, n_estimators=plan.max_trees, early_stopping_rounds=plan.early_stopping_rounds)
    inner.fit(x[fit], z[fit], eval_set=[(x[stop], z[stop])], verbose=False)
    trees = int(inner.best_iteration) + 1
    final = XGBRegressor(**kw, n_estimators=trees)
    final.fit(x[mature], z[mature], verbose=False)
    fitted = np.asarray(final.predict(x[mature]), dtype=np.float64)
    rms = float(np.sqrt(np.mean((z[mature] - fitted) ** 2)))
    if not isfinite(rms):
        raise NumericalRefusal("non-finite XGBoost training residual scale")
    return FittedXGB(final, d, h, cutoff, x.shape[1], __version__, trees, int(fit.sum()),
                     int(stop.sum()), int(mature.sum()), max(rms, plan.sigma_floor_z))
