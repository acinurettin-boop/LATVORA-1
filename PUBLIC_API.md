# LATVORA-1 public API (release line 1.x)

This is the public surface an integrating application may call. Section 2 defines its 1.x
compatibility rules. Other parts of `rmf` are internal. The machine-readable form is
`rmf/src/rmf/_data/public_api.json` (shipped inside the package; written by
`rmf.public_api`); `rmf/tests/test_public_api_contract.py` fails when the code and that file disagree.

    python rmf/scripts/public_api.py --check     # does the committed snapshot equal the code?
    python rmf/scripts/public_api.py --write     # regenerate it after a reviewed change

## 1. Public modules and names

The public names are the `__all__` list of each module below; the snapshot records each function's parameters (names,
kinds, defaults), each class's constructor and public methods, and each constant's value.

| module | what it is |
|---|---|
| `rmf.latvora` | the facade: train / resume / fine-tune / update / predict / bundle / registry / ledger / feedback / contracts |
| `rmf.bars_contract` | the input contract `latvora-bars/v1` (validator, typed reasons, minimum history) |
| `rmf.quantile_calibration` | the per-level quantile-offset calibrator (output recalibration document) |
| `rmf.deprecation` | the deprecation marker and registry |
| `rmf.controls` | training controls (progress events, cooperative cancel, step checkpoints) |
| `rmf.decision` | the cost-aware decision surface `latvora-decision/v1` (P(R > c), P(R < -c), location-driven expected net return), its out-of-time calibration and `decide` (since 1.9) |
| `rmf.relative_head` | the opt-in cohort-relative location head `latvora-relative-head/v1`: as-of inputs `relative_innovations`, guarded `fit_relative_head`, and `RelativeLocationHead.apply`, which shifts a calibrated law or pool coherently (Unreleased) |

### `rmf.latvora` facade

`profile`, `hpo_space`, `fine_tune_space`, `plan`, `protocol_weights`, `train`, `resume`, `train_relational`,
`fine_tune`, `update`, `continuation_keys`, `predict`, `make_bundle`, `predict_bundle`, `inspect`, `register`,
`promote`, `rollback`, `settle`, `monitor`, `feedback`, `minimum_history`, `validate_bars`, `validate_store`,
`evidence`; `LatvoraError`, `RELEASE`, `VARIANTS`. Every return value is JSON-able. The command line
`rmf/scripts/latvora.py` has one sub-command per function (plus `fine-tune-space`, `min-history`, `validate-store`,
`evidence`, `feedback`).

For a joint XS REL recipe or run, `profile`, `plan`, the training response, and its `training.json` summary in
`inspect` expose `inactive_train_options`. The mapping gives the saved values of the Stage C options that the joint
optimizer skips. The full training report and the saved config still contain their original values.

| Keys | Stage C consumer |
|---|---|
| `train.rel_l2`, `train.rel_hidden_l2` | Ridge on the fitted loadings and the optional hidden readout override. |
| `train.rel_min_group_rows`, `train.rel_min_group_days` | Market support thresholds for fitting loadings. |
| `train.rel_fit_horizon` | Optional query mask for the loading fit. |
| `train.rel_gate_blocks`, `train.rel_gate_se_mult`, `train.rel_gate_block_days` | Forward admission block count, error multiplier and block length. |
| `train.rel_gate_schedule`, `train.rel_gate_placebo_days` | Forward admission split schedule and holdout placebo delay. |

Joint scratch training still refuses active frozen-base gates. The field describes optimization use after validation.

## Decision profitability

Fit DecisionCalibration on ordered CALIBRATION-role inputs. Pass UTC nanoseconds for issue time and label availability,
the gross simple realised returns in bps, and the same cost and probability threshold the serving rule will use.
Use sides="LONG_ONLY" for spot, or sides="BOTH" for the default. LONG_ONLY fits and records the long tail only.

The final chronological partition is reserved for profitability. Brier and squared error select the probability and
return mappings entirely before that partition. The recorded decision policy uses the mean net return after cost and a
95% percentile interval from 2,000 whole seven-day UTC block resamples. Each side needs min_trade_rows (default 100),
ten active blocks and a positive lower bound. The decision calibration document records the threshold, mode, evidence
cutoff, row counts and side status. Return labels must be observable within one block. The issuer is responsible for
passing an independent calibration set and its actual publication clocks.

Standalone NetProbabilityCalibration.fit and ExpectedReturnCalibration.fit accept the optional keyword
label_available in UTC nanoseconds. With these clocks, their chronological selection fits each mapping using only
outcomes published strictly before the first check issue. They subsequently refit the chosen method on the supplied
matured calibration rows. Callers using the standalone mappings must ensure these rows have matured before serving.

All three decision calibration fits require a positive integer `min_rows`. Python and NumPy integer scalars are accepted.
Invalid counts raise `DecisionError` with `code="DECISION_CALIBRATION_INVALID"`. The distribution fitters
`fit_sigma_scale`, `fit_conformal_quantile` and `fit_stack_loglinear` impose the same requirement and raise
`CalibrationError` with `code="LATVORA_CALIBRATION_INVALID"`.

Read saved documents with DecisionCalibration.from_document. Apply the trusted calibration to the native surface and
call decide with the same sides, p_min and the actual decision timestamps (asof in UTC nanoseconds). Any decision at or
before the latest evidence maturity yields HOLD. Threshold, cost and mode must match the fitted policy. Canonical
revisions check the received JSON body before field conversion, including the original mapping bodies in legacy bundles.
Eligible decisions require aligned finite probability and net-return vectors.
JSON arrays and NumPy arrays follow the same row order. Malformed dimensions and values raise DecisionError.
A supplied `calibrated` marker must be boolean or null. In `decide`, a false, null or omitted marker yields HOLD.
A true marker with a missing or null calibration document also yields HOLD. Non-boolean markers and documents with
missing required fields raise `DecisionError` with `code="DECISION_CALIBRATION_INVALID"`. Altered revision hashes
raise `DECISION_CALIBRATION_HASH_MISMATCH`.
An unrepresentable centered arithmetic mean in `surface_from_pool` raises `DecisionError` with
`code="DECISION_VALUE_INVALID"`. The underlying moment error is available as the exception cause.
Artifact identity and forecast provenance are verified by the integrating application.

## 2. Compatibility and deprecation rule

* **PATCH** (1.0.x): fixes; no public name, signature, schema name or refusal code changes.
* **MINOR** (1.x.0): additions only -- a new name, a new optional keyword parameter with a default that keeps the old
  behaviour, a new output field, a new refusal / reason code, a new optional input extension.
* **Fresh-default exception in 1.2.0 and 1.3.0**: 1.2.0 introduced Full Hybrid for the native CLI and
  plain facade scratch calls. As of 1.3.0, a fresh facade fit with no preset uses Full Hybrid, including
  calls with configuration overrides. Fresh profile discovery and training HPO follow that default. Use
  `preset="core"` on the facade to select the historical pooled profile and its
  size planner. Full Hybrid capacity uses explicit network dimensions. Stored configs, artifacts, checkpoints and
  continuations retain their recorded architecture and settings.
* **Decision default in 1.11.0**: entries from the decision helper require matched profitability
  evidence. Existing probability and expected-return calibration documents remain readable. A legacy document or raw
  surface yields HOLD until a new decision calibration is fitted. The forecast and model artifact contracts are separate.
* **MAJOR** (2.0.0): the only release that may remove or change a public name, and only one that was marked deprecated
  in an EARLIER release with `rmf.deprecation.deprecated(since=..., remove_in="2.0.0", replacement=...)` (functions and
  classes) or `deprecate_name(...)` (constants). The marker emits `DeprecationWarning` on every use, keeps the
  signature, enters `rmf.deprecation.REGISTRY` and with it the snapshot; it refuses a `remove_in` that is not a later
  MAJOR. No name is deprecated in 1.0.0.
* **Schema names never change meaning**: a new version is a new name (`.../v2`); the old reader stays.
* **1.5.0 observation eligibility:** mixed-bar forecasts with unverified event alignment remain available as forecasts
  and can settle on the finest contributing stream. Default ledger quality and recalibration exclude those rows.
  `Ledger.metrics(include_unverified_pool=True)` exposes the finest-member settlement diagnostic. This also applies
  to recognizable legacy mixed bundles.
* **Old artifacts keep loading**: artifacts `rmf-artifact/v1` and `/v2` written by earlier 1.x releases load in every
  later 1.x release.
* The forecast ledger separates sCRPS measurements by their recorded standardisation rule. When an ensemble holds more
  than one rule, the common `scrps` is null and `scrps_by_standardiser_rule` gives the separate results.
  `settlement_standardiser_rule` is the rule used for new results. Past rows are not changed.

## 3. Input contract `latvora-bars/v1`

One validator (`rmf.bars_contract.validate_bars`) is offered by the facade (`validate_bars`, `validate_store`). Nothing is repaired, filled, sorted or dropped: a violation
is refused with a typed reason (`BarsRefusal.reason`, the offending row and column named).

**Bars table**: `instrument_id` (non-empty text), `bar_close` and `available_at` (instants: int64 UTC ns or tz-aware;
a naive time is refused), optional `received_at` (same time types), `close` (finite, > 0), optional `open`/`high`/`low` (all or none; > 0;
`low <= min(open, close)`, `high >= max(open, close)` with no tolerance), optional `volume` (>= 0), optional
`bar_seconds` (= the request's).

The bar must satisfy `bar_close <= available_at <= received_at` when `received_at` is provided. The decision and
chronology checks use `received_at` when present and fall back to `available_at` otherwise.

**Rules** (reason codes): `BARS_EMPTY`, `BARS_COLUMN_MISSING`, `BARS_COLUMN_UNKNOWN`, `BARS_DTYPE`, `BARS_TIME_NAIVE`,
`BARS_NOT_FINITE`, `BARS_PRICE_NOT_POSITIVE`, `BARS_VOLUME_NEGATIVE`, `BARS_OHLC_PARTIAL`, `BARS_OHLC_INCONSISTENT`,
`BARS_AVAILABLE_BEFORE_CLOSE` (a bar is never known before it closes), `BARS_RECEIVED_BEFORE_AVAILABLE`,
`BARS_AVAILABLE_AFTER_DECISION` (never after the
decision time), `BARS_BAR_SECONDS_MISMATCH`, `BARS_DUPLICATE`, `BARS_NOT_ORDERED` (rows of an instrument in increasing
close order as given), `BARS_IRREGULAR` (consecutive closes more than half a bar apart; gaps allowed and never filled; a
daylight-saving shift of a daily close allowed), `BARS_AVAILABLE_NOT_MONOTONE`, `BARS_PEER_CONFLICT`, `BARS_CHANNELS`,
`BARS_FRAMES_MISMATCH`, `BARS_METADATA`, `BARS_CALENDAR_MISSING` (REL needs `calendar_id` for every target; code
`LATVORA_HYPERPARAMETERS`), `BARS_HISTORY_TOO_SHORT`, `BARS_FINE_INVALID`, `BARS_FINE_OUTSIDE_BAR`.

**Minimum history** (bars per target, derived from the selected recipe or supplied config, `minimum_history`).
Full Hybrid reads a history window, so `predict_bars = feature.vol_warmup_bars + 1 + data.min_observed`. The
history-free pooled core uses `feature.vol_warmup_bars + 2`. Both use `fit_bars = predict_bars + max(data.delays) +
data.horizon_max`, the lower bound for one row with a complete label at the longest trained cell. Saved artifacts
report the history requirements of their recorded model.

| bar size | 1 m | 5 m | 15 m | 1 h | 4 h | 1 d | 1 w |
|---|---|---|---|---|---|---|---|
| Full Hybrid predict_bars | 27 | 27 | 27 | 27 | 27 | 27 | 27 |
| Full Hybrid fit_bars | 88 | 100 | 124 | 52 | 70 | 49 | 41 |
| Core predict_bars | 12 | 12 | 12 | 12 | 12 | 12 | 12 |
| Core fit_bars | 1453 | 301 | 109 | 61 | 55 | 34 | 26 |

The one-minute Full Hybrid recipe has a 60-bar maximum horizon. The historical one-minute core has a 1,440-bar
maximum. The table gives history lower bounds for each recipe's own horizon range.

Training needs at least eight distinct decision times for the train and selection split. The default rank loss needs
valid pairs of targets with distinct economic identities, the same known calendar and the same decision time.

Native `profile`, `plan`, `hpo_space`, `minimum_history`, and the history checks in `validate_bars` and
`validate_store` accept `preset`. Full Hybrid's `plan` reports counts from a CPU-built network. Its pooled
closed-form count is null. `build=False` skips construction and leaves the built count null as well. The CLI exposes
`--preset core` for historical discovery and sizing.

## 4. Output contract

| schema | what |
|---|---|
| `latvora-forecast/v1` | `forecast()` dict: `quantile_levels`, `quantiles_bps` (calibrated if the payload is), `raw_quantiles_bps`, `quantile_calibration`, `interval` (central interval of `confidence`), `median_return_bps`, SIGNED `expected_return_bps` (`E[exp r] - 1`; can be negative), `p_up` = P(log return > 0), `p_down`, `return_std_bps`, `threshold_bps` / `p_above_threshold`, `mixture` (log-return distribution, see distribution types below), `d`, `h`, `horizon_seconds`, `reference_time_ns`, `reference_price`, `warnings`, `finer_sources`, `pool`, `status`; since 1.1 (additive) `forecast_key` (below) and `pool.members[].forecast_key` |
| `latvora-forecast-key/v1` | `forecast_key` (`rmf.forecast_key`): `fk1-<40 hex>:<d>:<h>` (a pool: `...:<delay>s:<horizon>s`) = the identity of the information the mixture was made from -- full model ids, label / scope / feature-config / calibration versions, as-of, the target's visible bars, the bound finer bars its last bar can read, the realised context (REL: the peer set), the cell. Not in it: confidence, threshold, quantile levels, the quantile calibration layer. Same visible information = same key (every path); a revised bar, another finer binding or peer set = another key. `forecast_id` (core API) is unchanged and does not identify the information |
| `latvora-bars/v1` | input (section 3) |
| `latvora-evidence/v1` | evidence declaration |
| `latvora1-hpo-space/v1`, `latvora1-fine-tune-space/v1` | published search spaces |
| `quantile-calibration/v1` (method `PER_LEVEL_RESIDUAL_QUANTILE_OFFSET.v1`) | output recalibration document |
| `latvora-progress/v1` | training progress events (`rmf.controls`) |
| `latvora1-facade/v1`, `latvora1-profile/v1`, `rmf-feedback/v1`, `latvora-public-api/v1` | facade reports, profiles, ledger feedback, this snapshot |

Forecasts carry no BUY / SELL instruction. Numbers are gross (no cost). The opt-in decision surface (`rmf.decision`)
returns HOLD unless a matched decision calibration admits a side.

### Predictive distribution types

`p_up`, `p_down` and `p_above_threshold` are probabilities in `[0, 1]`. At the extremes, each relevant tail is
computed from its own mass so a representable probability survives even when the opposite tail rounds to one.

`gmm_v1` carries the Gaussian mixture arrays in log-return units. For a forecast with an active Conformal PIT map,
`gmm_pit_pool_v1` carries a list of seed mixtures. Each member carries its linear `weight`, Gaussian parameters,
and its own `pit_u` and `pit_g` knots when its PIT map changes the CDF. The reported probabilities and quantiles
use the weighted sum of these member CDFs. Members with the same analytically resolved median retain that median when pooled, including after a median-preserving PIT map. Eligible resolution groups receive equal weight. The moments of mapped
members use numerical integration. An all-identity PIT result is serialized as `gmm_v1` with warning
`PIT_MAP_IDENTITY`, and it can still carry its fitted scale multipliers.

This type is available as `distribution` in the core prediction JSON.

`rmf.forecast.check_mixture(weights, loc, scale)` validates one Gaussian mixture. Each field is a nonempty,
one-dimensional vector of the same length. Locations are finite, scales are finite and strictly positive, and
component weights are finite and nonnegative with a total within `1e-5` of one. `rmf.forecast_distribution.PITPool.from_dict`
reads a single `gmm_pit_pool_v1` distribution. It requires a nonempty list of members with strictly positive scalar
weights within the same total tolerance. Supplied `pit_u` and `pit_g` are paired finite vectors of equal length
with at least two entries each, increasing strictly from zero to one. The decoder preserves the established weight
normalization, numeric coercions and the work budget for explicit legacy integration settings.

Malformed distributions raise `rmf.forecast.ForecastSchemaError`, a `ValueError` subclass. Its `.code` identifies
the failure and the message gives the affected field or member where applicable. Other forecast record schema violations use `LATVORA_FORECAST_SCHEMA_INVALID`.

| `.code` | Meaning |
|---|---|
| `FORECAST_DISTRIBUTION_SHAPE_INVALID` | Required field missing, invalid container or scalar shape, or incompatible vector lengths |
| `FORECAST_DISTRIBUTION_VALUE_INVALID` | Invalid tag, non-real parameter, invalid weight or scale, or invalid knot order, endpoints or setting |
| `FORECAST_DISTRIBUTION_NONFINITE` | A parameter is NaN or infinite |
| `FORECAST_DISTRIBUTION_UNREPRESENTABLE` | A parameter exceeds the finite float64 range during conversion |
| `FORECAST_DISTRIBUTION_BUDGET_EXCEEDED` | Explicit legacy integration settings exceed the decoder's cell budget |

New ledger files use rmf-ledger/v3 and preserve PIT pools alongside Gaussian mixtures. Settlement and metrics use
the recorded CDF, with numerical CRPS and moment integration for PIT pools. Metrics include dir_brier.
Existing v1 and v2 databases open in their original format and accept Gaussian forecasts. Use a new v3 file
to record PIT pools. Legacy Arrow forecast records continue to accept Gaussian mixtures.

**Forecast identity** (1.1): a learning example (an outcome settled against a forecast) is tied to `forecast_key`.
The core ledger (`rmf.ledger`) is idempotent on it: the same key with the same mixture is recorded once; the same key
with another mixture is refused (`forecast_key_conflict`); another key is another row even under the same
`forecast_id`. A ledger file written by 1.0.0 (`rmf-ledger/v1`) opens unchanged with its v1 rules (rows without key).

**Multi-horizon**. A range-capable payload serves integer `(d, h)` within its trained range (`data.delays` x
`[data.horizon_min, data.horizon_max]`). A cell-specific calibration such as Full Hybrid conformal additionally
requires the cell in the trained `data.eval_dh` grid. Outside the configured range, a request is refused with `LATVORA_HORIZON_OUT_OF_RANGE`. A cell outside the
required calibration grid returns `LATVORA_UNSUPPORTED_SCOPE`. Forecasts outside the supported
scope also return `LATVORA_UNSUPPORTED_SCOPE`.

**Status rule**: a model status other than OK is a refusal `LATVORA_<status>` (`LATVORA_INSUFFICIENT_HISTORY`,
`LATVORA_UNSUPPORTED_SCOPE`, `LATVORA_STALE_DATA`, ...); no number is produced.

## 5. Finer source and cross-resolution pool

A member can be trained with finer bars of its own instruments bound by role (`feature.ladder`, or the finer realised
variance `feature.rv_store`), and several resolutions can be served as an equal-weight pool
(`equal_weight_union_v1`, `rmf.api.predict_pool`). Without finer bars at prediction, the ladder's no-source rows carry
a `SOURCE_MISSING` warning and a pool member is listed `NO_DATA` -- never a silent zero.

For a cross-resolution pool, successful members that disagree on a known economic identity, asset class, venue, calendar,
price adjustment or roll policy produce `UNSUPPORTED_SCOPE` with reason `target_contract`. The check uses
metadata available at the query's as-of. Unknown values are ignored. An omitted economic identity defaults to
the instrument ID, as in the input metadata contract.
Matching metadata and reference times alone cannot establish the actual future closing bar.
Each trained resolution also checks the physical delay and horizon against its own bar clock and supported cells.
The pool reports when an unsupported member is skipped.

## 6. Search spaces, calibrator, use ceiling

Full Hybrid is the default for fresh training. REL trains jointly. Continuation uses the saved network and configuration. Full Hybrid
fits the model's conformal calibration on the selection period with the calibration support and acceptance checks.
`preset="core"` retains the historical pooled recipe and its calibration policy.

* Training space `hpo_space` defaults to Full Hybrid and keeps its architectural branches fixed.  `preset="core"` selects the
  historical pooled search, with the frozen stage for REL. For CLI HPO, use `--preset core` for that historical search.
* Fine-tune space (`fine_tune_space`; schema `latvora1-fine-tune-space/v1`): searchable `update.lr` [1e-5, 1e-2] log,
  `update.epochs` [1, 20], `train.patience` [1, 10], `update.anchor_l2`
  [0, 1], `update.replay_fraction` [0, 1], `train.weight_decay` [0, 0.1], `train.ema_decay` [0, 0.9999],
  `train.warmup_steps` [0, 1000], `train.grad_clip` [0.1, 10], `update.trainable` {all, core}; accepted unsearched:
  the update gate keys, `update.validation_fraction`, `train.deterministic`, `train.ckpt_every_steps` (REL: the stage-C
  keys); fixed by the base: `net.*`, `feature.*`, `label.*`, `data.*`, `calibration.*`, and `train.lr` /
  `train.max_epochs` (they would be overwritten). Bounds are documented choices; no fine-tune search was run.
* Output recalibration (`rmf.quantile_calibration`): a per-level quantile-offset document (`quantile-calibration/v1`)
  fitted on later evidence. The reader checks the revision of the original JSON fields before numeric conversion. It
  changes the quantiles only; mean, direction, standard deviation, interval and mixture use the core distribution.
* Use ceiling: not set by the package; the user decides. The package declares `evidence()`: no weights shipped,
  pretraining NONE, profitability not shown, out-of-regime direction skill not shown, forward performance not measured.

## 7. Training controls (`rmf.controls`)

    TrainControls(on_progress=None, should_stop=None, checkpoint_every_steps=None, progress_every_steps=1, created_at=None)

Passed as `controls=` to `rmf.latvora.train` / `resume` / `fine_tune` / `update` / `train_relational`. Progress events are plain dicts of
schema `latvora-progress/v1` with the keys `schema, phase, epoch, step, step_in_epoch, steps_per_epoch, stage,
train_loss, selection_score, best_score, elapsed_s, checkpoint_written, checkpoint, out_dir` (HPO adds `trial`). A stop
raises `TrainingStopped`: `TrainingCancelled` (`LATVORA_CANCELLED`) or `ControlCallbackError`
(`LATVORA_CONTROL_CALLBACK_FAILED`); nothing is stored. An unusable checkpoint on resume is `trainer.CheckpointError`
(`LATVORA_CHECKPOINT_INVALID`). Determinism: on CPU with `train.deterministic` the same config gives the same model id;
with `created_at` pinned the artifact bytes are identical across processes. Without controls a call runs exactly as
before.

Trainer checkpoints preserve the ordered `train_items` when a run uses explicit anchors. Resume restores those
anchors and checks the order if the caller supplies the list again. Supply the original explicit list when
resuming an older checkpoint that predates this record.

A serialized Platt map accepts finite slope and intercept coefficients. Applying the restored map to a bounded input preserves the signed logit, including extreme coefficients whose product overflows binary64 before the intercept is added.

A supplied decision calibration label clock must identify a known exit. The maximum signed 64-bit integer encodes a missing exit in `stack_label_available`. Fitting and evaluating with that label clock raises `DECISION_VALUE_INVALID`; loading it as the stored evidence cutoff raises `DECISION_CALIBRATION_INVALID`. A decision issue time may itself use the maximum integer after a valid earlier cutoff.

Decision calibration accepts a native surface or its own calibrated output. Reapplying the same revision preserves the calibrated vectors. Held-out evaluation accepts both forms. A stamped surface must carry the matching calibration document and cost, and any supplied net returns must agree with its signed excess and cost. The document revision identifies the mapping used by a trusted caller.

## 8. Refusal codes

During training, `LATVORA_TRAINING_PREDICTION_INVALID` identifies an invalid distribution on a mature label.
Nonfinite loss, gradient and selection scores carry `LATVORA_TRAINING_LOSS_NONFINITE`,
`LATVORA_TRAINING_GRADIENT_NONFINITE` and `LATVORA_TRAINING_SCORE_NONFINITE`, respectively.
The ranking loss reports an invalid scale with `LATVORA_TRAINING_SCALE_INVALID`. Collection for the ridge
location readout reports `LATVORA_READOUT_SCALE_INVALID` if a mature observation lacks a valid normalization.

`LATVORA_<status>` for every non-OK model status,
`rmf.bars_contract.REASONS`, the calibrator's codes and the training controls' (`LATVORA_CANCELLED`,
`LATVORA_CONTROL_CALLBACK_FAILED`, `LATVORA_CHECKPOINT_INVALID`); the complete list is `codes` in the snapshot.
