# Probabilistic research references

These adapters compare continuous laws for the realized native target-bar log return
`log C[k+d+h] - log C[k+d]`. Import with `rmf/scripts` and `rmf/src` on the
research runner's module path. They run as research scripts against the existing RMF package.

## Inputs and time

- The panel runner supplies one immutable as-of snapshot and common native label
  per key, including panel, stream, bar seconds, data and label versions, UTC
  as-of and reference, and integer target-bar delay and horizon. Compare exact
  matching keys. Pool fitted seeds into a single law before scoring.
- A `FeatureRows` batch is for one resolution and design. Its information time
  is the latest availability of any used input, no later than the row's as-of.
  Construct the features from the actual as-of snapshot. The adapter checks
  timestamp order. The runner verifies each vintage.
- `TrainingRows` adds actual log returns and the later of entry and exit
  availability. Training anchors must precede the fit boundary.
  Fitting uses labels matured strictly before the boundary. The runner may
  pass `NaN` for the unavailable labels in an otherwise causal train batch.
  `protocol_scale` is the common causal standardizer, in log-return units.
- Keep all policies for data access, tests and market periods in the campaign
  runner. The adapters receive prepared arrays from that runner.

## Reference fits

- `har.fit_har` fits one cell with native HAR predictors, CRPS-optimal centered
  Gaussian scale initialization, K=3 centered mixture shape and a log-linear
  scale multiplier. The original `dense_diagnostic` fitting kernels are shared.
  Daily uses native d=1 features with no seasonal append. Intraday is labelled
  HAR-seasonal-intraday and appends the four UTC season features. The prepared
  input for `har_features` must enable calendar HAR and the extended scale
  predictors. `native_daily_laws` also wraps a valid previously fitted native
  record for d=1. The runner binds the record to the training period. The
  adapter checks its digest and optional model identity. HAR
  diagnostics report L-BFGS iteration and function budgets and final gradient.
  Interpret early termination using its reported gradient and budgets.
- `xgb.fit_xgb_gaussian` trains one pure CPU XGBRegressor per cell on
  `z = y / protocol_scale`, with a preselected chronological early-stop cut.
  Train and stop sets enforce their respective maturity boundaries. The chosen
  tree count is refitted using all mature training rows. The positive Gaussian
  scale is the train residual root mean square in z units, then the whole law
  is converted to log returns using the row scale. This can be underdispersed.
  Missing XGBoost raises `ReferenceUnavailable` without fitting a substitute.
  The synthetic tree test used the existing UI environment XGBoost 3.4.1.
- `garch.fit_garch_t` fits stationary constant-mean GARCH(1,1) per stream by
  Student-t likelihood using visible log closes. The caller supplies the
  training start and authoritative as-of vintages. The innovation uses scale
  `sqrt((df-2)/df)` for unit variance. For d=0,h=1 the forecast has one analytic
  t component. Otherwise a predeclared scrambled Sobol prefix evolves
  volatility and sums only the h target returns. Each path integrates its
  terminal t innovation analytically. When d>0, the initial d simulated returns
  update state before entry. The clock advances over observed bars only.
  Comparisons use log returns. Continuous Student t has a divergent exponential
  moment, so its arithmetic return has no finite mean.

## From-scratch GRU-GMM reference

`gru.row_from_prepared` builds one `latvora-gru-native-target-history/v1` row
from the exact cutoff snapshot supplied by the caller. It requires the latest
visible observable bar to match the requested reference. It takes up to the
last 64 published bar positions, then keeps native observable positions in that
window. The row has between 1 and 64 usable tokens after filtering. Missing
candles have no position, and elapsed time includes their gaps. The feature
contract names the nine native target OHLCV-derived columns, log observed close
gap in bar units, and log first-publication lag in bar units. Native relative
volume is known when a positive current volume and the prior positive-volume
baseline are available. Close-only candles keep native zero values and the
OHLC presence flag. The two presence flags pass through the fit scaler. Native
causal EWMA features can summarize observations older than the GRU window.
The campaign runner retains the snapshot identity and assures the common scale
was available at the forecast as-of.

`gru.fit_gru` fits one model per resolution and seed with a shared head for the
declared target-bar cells. It keeps the last true state of a packed unidirectional
two-layer 64-unit GRU. A 64-unit SiLU head takes that state, log delay/horizon
features and four native UTC as-of season scalars. Its four Gaussian components
share one distribution for all scores. The model has 45,068 trainable
parameters, seeded PyTorch default GRU and Linear initialization, and a fixed
0.05 standardized component scale floor above softplus. The label scale maps
both location and scale to physical log returns.

The frozen `GRUPlan` states the fit boundaries, cells and budget. Fitting rows
and labels mature before the early-stop cutoff. The scaler uses only tokens
from those rows. Stop anchors start at that cutoff and their labels mature
strictly before the final fit boundary. Every declared cell needs support in
both slices. Their weights are equal within each slice. CPU AdamW uses
standardized GMM NLL, and the earliest minimum stop-NLL checkpoint is selected
within the epoch, update and patience budget. `FittedGRU` records both slices'
support, optimizer update counts, stopping trace, selected checkpoint, Torch
version and actual CPU thread count.

`FittedGRU.predict` returns the ordinary `GaussianMixture` for each supplied
row. Keep per-seed outputs for the paired evaluator. To inspect the ensemble
directly, `predict_gru_ensemble` combines the laws from seeds 11, 23 and 47
with equal weight before scoring. The runner can view these exact Gaussian
laws in the native scorer by wrapping their weights, locations and scales in
a plain `CalibratedMixture` with no PIT map and a singleton `PITPool`.

Synthetic fit and timing checks are in `tests/test_probabilistic_gru.py`.

## Scores and numerical evidence

`GaussianMixture` and `StudentTMixture` provide `cdf(x)`, stable `sf(x)`,
`logpdf(x)` and `crps(y)` from one law. Use `sf(0)` for up probability,
`cdf(y)` for PIT and coverage, `CRPS_y / b` for sCRPS and
`-logpdf(y) - log(b)` for standardized NLL. The per-family `union(groups)`
retains the distribution of each equally weighted seed.

Gaussian CRPS uses the native analytic RMF implementation. Student-t singleton
CRPS uses the analytic formula in the Student-t section of the
[scoringRules distribution reference](https://scoringrules.readthedocs.io/en/latest/forecast_dists.html#student-s-t-distribution).
For a finite t mixture, `crps_result` supplies a bounded work count, numerical
quadrature estimate and an analytic omitted-tail envelope. The quadrature estimate describes numerical integration only.
In a GARCH path prediction `path_approximations` records the size, steps, query
and scramble of the finite simulation, also after seed pooling. This law is a
deterministic finite approximation to the model forecast once the randomized
Sobol plans are frozen. The integration-tail envelope applies to the frozen finite law. Before market comparisons that depend on GARCH scores,
lock matched development-only sensitivity checks with higher nested path counts
and independent scrambles and measure score changes. Refuse uncertified
comparisons and cap total work in the campaign runner.

See [arch forecasting](https://arch.readthedocs.io/en/stable/univariate/forecasting.html)
for the distinction between analytical variance and simulated forecast paths,
and [XGBoost's estimator API](https://xgboost.readthedocs.io/en/stable/python/python_api.html)
for the early-stop estimator contract.

Run synthetic validation from `rmf` in a runtime with the declared dependencies.

```powershell
python -B -m pytest -q tests/test_probabilistic_references.py
```
