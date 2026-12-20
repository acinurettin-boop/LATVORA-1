# Architecture

LATVORA-1 maps the recent bars of a target instrument (and, for REL, the latest bars of its same-market peers) to a
predictive distribution of the target's future log return for each requested (delay `d`, horizon `h`) cell.

## Inputs

* **Target block**: a lookback window of per-bar features of the target (returns, range and volume features,
  realised-volatility estimators such as Yang-Zhang, HAR-style volatility state, calendar and intraday-slot
  seasonality). All features are computed as of the decision time; a bar is visible only after its `available_at`.
* **Query scalars**: the (delay, horizon) cell, encoded with a Fourier basis, and the term structure of the scale.
* **Category codes**: asset class, quote currency, calendar (market), volume kind, price adjustment. Unknown values
  map to an `UNKNOWN` code.
* **REL only**: same-market statistics of the peers at the same decision time (dispersion, breadth, relative strength
  and related quantities), with a minimum peer count below which the statistics are zero.

## Network (Full Hybrid default)

| Block | Role |
|---|---|
| TCN encoder | Temporal convolution over the lookback window; produces the location / shape representation |
| Transformer scale encoder | Attention over volatility features; produces a bounded scale, location and shape correction |
| Scale branch | Explicit linear skip over the last bar and the query scalars, plus an MLP over pooled volatility statistics |
| Latent fusion | Combines the encoder and scale-encoder states into a shared latent |
| Structured location | A bounded, zero-initialised location (signed expected return), trained with a reduced learning rate |
| Hybrid shape head | State-dependent mixture shape with a unit-variance core |
| Relational block (REL) | Peer statistics -> per-market loadings and a hidden readout; a cross-channel block mixes target and peer channels |
| Output | Gaussian mixture of the log return (4 components; 8 at 1 m), one per query cell |

The historical pooled profile (`preset="core"`) is still available for reproducing earlier runs. Its network is
smaller and has no scale encoder.

## Training

* **Point-in-time sampling**: anchors are decision times; labels are the realised log returns after the delay. The
  label span is purged at split boundaries, so no training label overlaps the selection period.
* **Loss**: a weighted sum of CRPS, a soft-capped negative log-likelihood, a direction Brier term and a small ranking
  term across same-market targets.
* **Selection**: the epoch with the best balanced sCRPS on the selection window is kept (exponential moving average
  of the weights; patience-based stopping).
* **Calibration**: a conformal quantile calibration is fitted on the selection period after training (see
  [calibration.md](calibration.md)).
* **Determinism**: on CPU with `train.deterministic=true`, the same config and data give the same model id. Training
  can be interrupted and resumed from step checkpoints.
* **REL**: trained jointly by default (`train.rel_stage="joint"`). A frozen-base relational stage and a per-market
  forward admission gate are available as options.

## Lifecycle

* **Fine-tune** (`fine_tune`): more training on the parent's own spans; a child is written only if it beats the
  parent.
* **Incremental update** (`update`): warm start on new data with replay of old data and an acceptance gate. The parent
  file is never changed.
* **Registry**: append-only; promotion and rollback are explicit acts.
* **Ledger and monitor**: forecasts are recorded with a `forecast_key` (the identity of the information used), settled
  against realised bars, and monitored for drift.
* **Bundles and pools**: members of several bar sizes can be served together as an equal-weight pool.

## Code map

| Path | Content |
|---|---|
| `rmf/src/rmf/latvora.py` | the public facade |
| `rmf/src/rmf/profiles.py`, `config.py` | release profiles and the config schema |
| `rmf/src/rmf/trainer.py` | training |
| `rmf/src/rmf/sampler.py`, `features.py`, `policy.py` | data sampling, features, as-of rules |
| `rmf/src/rmf/models/` | network blocks |
| `rmf/src/rmf/calibration.py` | calibration |
| `rmf/src/rmf/forecast_distribution.py`, `_mapped_moments.py` | distribution and PIT moments |
| `rmf/src/rmf/relational.py` | relational stage |
| `rmf/tests/` | test suite |
