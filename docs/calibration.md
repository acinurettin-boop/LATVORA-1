# Calibration

## Conformal quantile calibration (default)

After training, the Full Hybrid member fits a conformal quantile calibration on the selection period. It maps the raw
mixture's probability integral transform (PIT) through fitted knots per cell, which corrects systematic over- or
under-dispersion. Support and acceptance checks decide whether a cell's map is used; if every map is the identity, the
forecast is serialised as a plain mixture with the warning `PIT_MAP_IDENTITY`.

Forecasts with an active map carry `gmm_pit_pool_v1`: seed mixtures with their own PIT knots. Probabilities and
quantiles use the weighted sum of the member CDFs; moments of mapped members use numerical integration.

## Output recalibration

`rmf.quantile_calibration` fits a per-level quantile-offset document (`quantile-calibration/v1`) on later evidence.
It changes the quantiles only; the mean, direction, standard deviation, interval and mixture stay the model's.

## Feedback from settled forecasts

`L.feedback(parent, ledger, out_path, asof=...)` refits the sigma multipliers from the model's own settled forecasts.
A child artifact is written only if it helps forward in time; no network weight is touched.

## Decision surface (opt-in)

`rmf.decision` turns a forecast into `P(R > c)`, `P(R < -c)` and an expected net return after a cost `c`. A decision
calibration must be fitted out of time on independent calibration data; without it, or before its evidence matures,
`decide` returns HOLD. The decision policy requires a positive lower bound of the block-bootstrapped mean net return
on a reserved final partition. This is a statistical gate, not evidence of future profit.
