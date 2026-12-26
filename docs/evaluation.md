# Evaluation

This page states what was measured and what was not. Apart from the crypto 4 h benchmark, the numbers come
from development runs on private data that is not distributed, so they cannot be reproduced from this repository alone. Treat them as indications, not as
guarantees.

## How models were compared

* **Primary score**: the balanced scaled CRPS (sCRPS) of the predictive distribution, standardised by a reference
  volatility, averaged with fixed weights over the evaluation cells.
* **Secondary scores**: negative log-likelihood, direction Brier score, PIT calibration and interval coverage.
* **Reference**: a linear HAR volatility model with the same standardisation.
* **Splits**: chronological development folds with purged labels. Held-out periods were kept sealed during model
  selection.
* **Significance**: paired differences with block-bootstrap or fold-level standard errors. A difference counts as
  resolved only when it exceeds about two standard errors.

Code comments, profile documents and reports refer to sections of the internal evaluation protocol (for example
"PROTOCOL §8" is the balanced sCRPS with its volatility standardisation). Those
documents are not published; the rules that matter for users are summarised on this page.

## What was measured

* **Crypto, 4 h bars (reproducible)**: the published example weights were compared with five simple methods on 120,733
  unseen forecasts. They did not beat HAR or GARCH overall and were worse at 24 h. The 80 % interval held 79.4 % of
  outcomes. No direction skill was shown. See [benchmarks/crypto_4h](../benchmarks/crypto_4h).
* **Intraday distribution quality**: the 15-minute and 1-hour members scored a lower sCRPS than the linear HAR
  reference in two development periods each. These measurements were made on earlier model generations; the current
  Full Hybrid default was selected by paired comparisons against them.
* **Daily distribution quality**: the daily member beat the reference in one of three periods. In the other two the
  difference was not resolved.

## Negative and unresolved results

* **Direction**: in a five-year rolling-origin evaluation over three markets and 69 blocks, the daily direction AUC
  was 0.508-0.515, which is indistinguishable from chance. For some horizons in the US equity and crypto panels it was
  significantly below 0.5. A risk-extrapolation objective (V-REx) did not fix this and was rejected.
* **Relational gain**: REL ships the capability, but a resolved gain of REL over SELF was not shown.
* **Size**: no gain from larger network sizes was measured.
* **Profitability**: not measured as a property of the model. The decision surface only gates trades on calibrated
  evidence; it does not establish profit.
* **Forward performance**: no live or forward-in-time performance is claimed.
* **Untested bar sizes**: 1 m and 5 m members follow the class rules of the measured sizes and were not
  separately validated. Validate on your own data before use.
* **Devices**: this release was verified on CPU. AMD ROCm (Windows) was used during development; CUDA was not
  verified.

The package states the same in code: `rmf.latvora.evidence()` returns the declaration `latvora-evidence/v1`.

## Reproducing on your data

1. Build a store from your bars ([data_format.md](data_format.md)).
2. Train SELF (and REL if you have same-market peers) with the default profile.
3. Score forecasts with `python rmf/scripts/score.py` against a reference on a held-out period you did not use for
   any choice.
