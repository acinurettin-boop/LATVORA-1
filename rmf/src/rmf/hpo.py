"""Hyper-parameter optimisation.

``run_study(config, *, device, out_dir, folds, seeds, ...)`` runs (or continues) one Optuna study and returns the path of
the leaderboard parquet.  One trial = one set of config overrides sampled from ``hpo.space`` (keys are the canonical
config paths), validated through the normal config schema, trained once per (fold, seed) cell with
``trainer.train`` and scored on the SELECTION slices only:

* the split handed to the trainer never carries ``test_start`` / ``test_end``; the trainer physically cuts the data at
  ``validation_end``; every finished cell is checked again here (``anchors.max_available_loaded < validation_end``), a
  breach aborts the study (``HPOIntegrityError``).  Sealed folds and folds beyond the seal are refused before any trial.
* objective = mean over the cells of ``OBJECTIVES[name](report, run_dir)``.  The default (pilot) objective is
  ``selection.calibrated_score``: the trainer's PROTOCOL §8 balanced sCRPS on the selection slice after the calibration
  stage.  It is NOT ``sel_score_forward`` (``rolling_origin_k3``): that forward rule is not implemented
  anywhere yet; asking for it raises.  The objective is a plug-in, the search does not change when the rule arrives.
  The release objective ``sel_dense_forward`` is described at the end of this text.
* constraints ``hpo.constraints.*``: a violating trial is ``infeasible`` and is never ranked.  Ranking of the complete
  trials: objective, then lower parameter count, then lower config hash (§18), then lower trial number.
  ``hpo.constraints.max_params=0`` means NO parameter limit: the schema default stays
  5 000 000 (the ``hpo`` section is part of every stored config hash), so a study of this objective over networks above
  it sets the key to 0 or to its own limit; a sized release profile above the default sets 0 itself (``rmf.profiles``).
* epoch pruning (``hpo.pruner``) through the trainer hook ``epoch_end(epoch, entry)``.
* a study is restartable: finished trials are never re-run, an interrupted trial keeps its number and parameters, its
  finished cells are reused and an interrupted cell continues from the trainer checkpoint.  The sampler is re-seeded per
  trial from ``(study_seed, trial number)``, so a continued study samples exactly what an uninterrupted one would.
* an invalid sampled combination, an exception, a non-finite loss or an out-of-memory error ends the TRIAL (recorded with
  its reason); the study continues.

Layout of ``out_dir``: ``study.json`` (identity + what is / is not implemented), ``study.db`` (Optuna storage),
``trial_<n>/trial.json`` (the trial record), ``trial_<n>/<fold>/s<seed>/`` (trainer output), ``leaderboard.parquet``,
``leaderboard.json``.  Nothing that exists is overwritten: a foreign directory is refused, a study with another identity
is refused, an existing study is continued only with ``resume=True``.

(The items of this list describe the pilot objective; the constraint and ranking rules of ``sel_dense_forward`` are
stated in its own section below.)

``NOT_IMPLEMENTED`` lists the §18 / §11 clauses this module does not provide for the pilot objective (forward objective,
resource-recovery ladder, clean-rerank gate, multi-process workers, register).  A study of the pilot objective never
presents a finalist: ``finalist()`` raises ``FinalistRuleError``; the summary carries the best feasible trial, labelled as
not clean-reranked.

Objective ``sel_dense_forward`` (LATVORA1_DESIGN section 3.12; the release search, ``rmf.profiles.hpo_space``)
----------------------------------------------------------------------------------------------------------------
``run_study(..., objective="sel_dense_forward")``; everything above applies, plus:

* The base config must have ``train.selection_stride=1``: the trainer then selects its epoch on, and reports the score
  of, EVERY observed target bar of the selection slice as a close anchor (``train.selection_max_rows`` may cap them).
  Cell score = ``training.json: selection.raw_score`` -- the PROTOCOL §8 balanced sCRPS of those dense rows at the
  selected weights, uncalibrated.  Trial value = the mean over the (fold, seed) cells.  "Forward" = the selection slice
  lies after the training span of its fold; it is still the slice the epoch was selected on (the same mild optimism for
  every trial), and it is not ``sel_score_forward`` (``rolling_origin_k3``), which stays unimplemented.
* Per cell the per-row sCRPS of that dense pass is condensed to per-(UTC day, cell) sums (:func:`dense_table`, written
  as ``dense_selection.json`` next to ``training.json`` through the trainer hook ``selection_rows``).  Two trials are
  compared on the SAME rows: per fold the seeds' tables are averaged, the paired balanced difference and its
  block-clustered standard error follow the estimator of ``update.paired_block_stat`` (blocks of ``block_days`` days:
  7 below a daily bar, 21 from a daily bar on, unless given), and influences from different folds in the same
  calendar block are combined before squaring -- :func:`paired_trials`. The SE is the sampling error of
  the selection rows; seed-to-seed variance is averaged, not estimated.
* Every finished trial records its paired difference to the incumbent (the best complete trial before it).
* Winner = the SIMPLEST complete trial within one standard error of the best (``diff <= se_mult * SE``, default 1.0;
  a trial without a usable SE is not a candidate) -- :func:`one_se_selection`, ``leaderboard.json: one_se_rule``.
  Simplicity order (:func:`complexity_key`): fewer parameters; then fewer searched keys that differ from the base
  config; then, key by key in sorted key order, the value's position in its ``choices`` list (the base value first) or
  its distance from the base value on the range's scale; then the config hash and the trial number.
* ``inactive`` rules (``rmf.profiles.hpo_space()["inactive"]``): a sampled key that has no effect under a condition is
  set to its neutral value before the config is built, so two trials that are the same model are the same config.
* Constraints: none unless given (``constraints={"max_params": N, ...}``).  Capacity is a searched dimension, not a cap
 ; the ``hpo.constraints.*`` defaults of the config are read by the pilot objective only
  (they cannot be changed without changing the config hash of every stored run).
* Freezing: :func:`rerank_clean` re-trains the top three trials -- plus the study's one-standard-error winner and the
  release core control (the base config) when they are not among them (:data:`RERANK_SET_RULE`; the
  simplest candidate is never left out of the re-rank) -- with NEW seeds into ``rerank/``, applies the same rule to the
  clean runs and writes ``rerank.json``; only then ``finalist()`` returns a trial.
* Selection hygiene (options; default = the behaviour above): :func:`inner_outer_folds` cuts each selection slice into an
  inner slice (the study's folds: every epoch and every trial is selected there) and a later outer window;
  ``rerank_clean(..., outer=windows)`` scores the clean re-runs, unchanged, on the outer windows (:func:`outer_table`)
  and applies the rule there.  ``leaderboard.json`` / ``rerank.json: candidates_tried`` records how many candidates the
  selection looked at (:func:`candidates_tried`).
* Variant REL (frozen base): refused here (:data:`REL_REFUSAL`); ``rmf.hpo_rel.run_rel_study`` searches the SELF base,
  re-ranks it and runs the real stage C on the frozen finalist.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import re
import shutil
import socket
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import optuna
import torch
from optuna.trial import TrialState

from . import __version__
from . import controls as CTL
from .training_runtime import preserve_torch_runtime
from . import dist as D
from . import trainer
from .calibration import EqualAllWeights
from .config import ConfigError, config_hash, iso_to_ns, load_config, validate_config
from .device import DeviceError, resolve_device
from .policy import SealPolicy
from .hpo_keys import NON_SEARCHABLE, SIMPLICITY_ORDER, non_searchable_reason  # noqa: F401  (NON_SEARCHABLE: re-export)

STUDY_SCHEMA = "rmf-hpo-study/v1"
TRIAL_SCHEMA = "rmf-hpo-trial/v1"
LEADERBOARD_SCHEMA = "rmf-hpo-leaderboard/v1"

OBJECTIVE_PILOT = "selection.calibrated_score"
OBJECTIVE_FORWARD = "sel_score_forward"
OBJECTIVE_DENSE = "sel_dense_forward"                  # the dense selection score with the one-SE rule
DENSE_SCHEMA = "rmf-hpo-dense/v1"
DENSE_FILE = "dense_selection.json"                    # per (UTC day, cell) sCRPS sums of a cell's dense selection pass
RERANK_SCHEMA = "rmf-hpo-rerank/v1"
RERANK_DIR, RERANK_FILE = "rerank", "rerank.json"
RERANK_TOP_K = 3
CONTROL_TRIAL, CONTROL_DIR = -1, "core"                # the release core control of the re-rank when no trial is it
OUTER_FILE = "outer_selection.json"                    # dense table of a clean re-run on its fold's outer window
DAY_NS = 86_400 * 1_000_000_000
REL_REFUSAL = ("a frozen-base REL config (net.rel != 'none', train.rel_stage='frozen_base') is not searched by run_study: "
               "trainer.train refuses its train.dedupe_bars for a network that reads the xs keys, and without that key it "
               "would train the REL network jointly instead of running stage C (the procedure the profile describes). "
               "Use rmf.hpo_rel.run_rel_study (scripts/hpo.py --profile REL): the SELF search on "
               "profiles.self_base_config, the clean re-rank, then stage C on the frozen SELF finalist")

STATE_COMPLETE, STATE_INFEASIBLE, STATE_FAILED, STATE_PRUNED = "complete", "infeasible", "failed", "pruned"
FINAL_STATES = (STATE_COMPLETE, STATE_INFEASIBLE, STATE_FAILED, STATE_PRUNED)

SAMPLERS = ("tpe", "random")
PRUNERS = ("median", "none", "asha")
CONSTRAINT_KEYS = ("max_params", "max_vram_bytes", "max_coverage_err")
TIE_BREAK = ["objective (lower is better)", "n_params (lower)", "config_hash (lower)", "trial number (lower)"]
BEST_LABEL = "best feasible trial of the study; NOT clean-reranked; not a finalist (clean-rerank gate missing)"

# keys that may not be searched, with the reason: ``NON_SEARCHABLE`` (rmf/hpo_keys.py -- one table for this module and
# rmf.profiles.hpo_space; a searched key must leave the scored record set and the metric equal for every trial)

NOT_IMPLEMENTED = [
    "objective sel_score_pilot scores the selection slice after calibration (the calibration is fitted on the same "
    "slice); the forward rule is the separate objective sel_score_forward (train.selection_forward_blocks, K = 3: one "
    "forward block, not the full rolling-origin average over K - 1 origins)",
    "hpo.constraints.max_coverage_err: every training report carries `selection.coverage_err` (the chronological PIT "
    "check of a conformal calibration, otherwise the raw law's central coverage error on the selection rows, "
    "`selection.coverage_err_source`); older reports without it record the constraint as not evaluated",
    "resource-recovery ladder: an out-of-memory cell is retried OOM_LADDER_STEPS times with half "
    "data.batch and twice train.accum_steps (the trainer accumulates consecutive batches: the same rows per Adam update) "
    "in a sibling run dir, then a bf16 autocast rung (train.amp; skipped on DirectML) and a gradient checkpointing rung "
    "(train.grad_checkpoint), recorded as cell.oom_retries; hpo.max_resource_retries caps the rungs; a cell that still "
    "runs out of memory is pruned (reason PRUNED_OOM) and the study continues",
    "clean-rerank gate (hpo.rerank_top_k, kind=rerank_clean): not available for this objective (it exists "
    "for sel_dense_forward: hpo.rerank_clean), so no finalist is presented (finalist() raises FinalistRuleError)",
    "hpo.workers > 1 runs one spawned process per worker on hpo.storage='journal' (inter-process ask lock, locked "
    "study.json / leaderboard / trial-log writes); hpo.safety_factor admission, a device lock and WAITING_FOR_RESOURCES "
    "are not provided (sqlite: one worker)",
    "top_k_register registers the best feasible trials' artifacts as registry candidates (no promotion): they are NOT "
    "clean-reranked finalists",
]
DENSE_NOT_IMPLEMENTED = [
    "sel_dense_forward is the dense selection-slice score (the slice the epoch was selected on), compared pairwise with "
    "block standard errors; the isolated forward-block rule is the objective sel_score_forward",
    "seed variance: the paired standard error is the sampling error of the selection rows (seeds are averaged)",
    NOT_IMPLEMENTED[1], NOT_IMPLEMENTED[2], NOT_IMPLEMENTED[4], NOT_IMPLEMENTED[5],
]


class HPOError(RuntimeError):
    """The study cannot be run as requested (bad space / settings / directory, or an unimplemented clause)."""


class HPOIntegrityError(HPOError):
    """A training touched data at/after its fold's selection end, or the study records contradict each other."""


class FinalistRuleError(HPOError):
    """A finalist was asked for although the clean-rerank gate has not been passed."""


# =================================================================================================
# folds, objective, search space
# =================================================================================================
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class FoldSplit:
    """Train / selection boundaries of one development fold (tz-aware ISO-8601 strings).  The evaluation window is
    deliberately not a field: nothing of it can reach a trial."""

    name: str
    train_start: str
    train_end: str
    validation_start: str
    validation_end: str
    sealed: bool = False

    def split(self) -> dict:
        return {"train_start": self.train_start, "train_end": self.train_end,
                "validation_start": self.validation_start, "validation_end": self.validation_end}

    @classmethod
    def from_mapping(cls, name: str, m: Mapping) -> "FoldSplit":
        """Accepts the four ``split`` keys (``test_start`` / ``test_end`` and any other key are dropped)."""
        try:
            return cls(str(name), m["train_start"], m["train_end"], m["validation_start"], m["validation_end"],
                       bool(m.get("sealed", False)))
        except KeyError as exc:
            raise HPOError(f"fold {name!r}: missing {exc.args[0]}") from None


def selection_calibrated_score(report: Mapping, run_dir: Path | None = None) -> float:
    """Pilot objective of one cell: PROTOCOL §8 balanced sCRPS of the selection slice after the calibration stage
    (``training.json: selection.calibrated_score``).  Not the forward score (``rolling_origin_k3``)."""
    return float(report["selection"]["calibrated_score"])


def selection_dense_score(report: Mapping, run_dir: Path | None = None) -> float:
    """``sel_dense_forward`` objective of one cell: PROTOCOL §8 balanced sCRPS of the DENSE selection slice
    (``train.selection_stride=1``, required of the base config by the runner) at the selected weights, uncalibrated
    (``training.json: selection.raw_score``)."""
    return float(report["selection"]["raw_score"])


def selection_forward_score(report: Mapping, run_dir: Path | None = None) -> float:
    """``sel_score_forward`` objective of one cell: balanced sCRPS of the last of K selection time blocks
    (``train.selection_forward_blocks``), scored once with the weights chosen on the earlier blocks
    (``training.json: selection.forward_score``); no epoch or calibration choice has seen these rows."""
    v = (report.get("selection") or {}).get("forward_score")
    if v is None:
        raise HPOError("training report carries no selection.forward_score (train.selection_forward_blocks < 2)")
    return float(v)


# name -> fn(report, run_dir) -> float (lower is better).
OBJECTIVES: dict[str, Callable[[Mapping, Path | None], float]] = {OBJECTIVE_PILOT: selection_calibrated_score,
                                                                  OBJECTIVE_DENSE: selection_dense_score,
                                                                  OBJECTIVE_FORWARD: selection_forward_score}


def coverage_error_from_report(report: Mapping) -> float | None:
    """Coverage error of one cell if the training report carries it (``selection.coverage_err``), else None."""
    v = (report.get("selection") or {}).get("coverage_err")
    return None if v is None else float(v)


def _is_primitive(v) -> bool:
    return v is None or isinstance(v, (bool, int, float, str))


def check_space(space: Mapping) -> None:
    """Checks beyond the schema's shape check: searchable keys, integral int bounds, positive log bounds, distinct choices."""
    if not isinstance(space, Mapping) or not space:
        raise HPOError("hpo.space is empty: nothing to search")
    for key, spec in space.items():
        why = non_searchable_reason(key)
        if why is not None:
            raise HPOError(f"hpo.space.{key}: not searchable ({why})")
        if "choices" in spec:
            enc = [json.dumps(c, sort_keys=True) for c in spec["choices"]]
            if len(set(enc)) != len(enc):
                raise HPOError(f"hpo.space.{key}: duplicate choices")
            continue
        lo, hi = spec["low"], spec["high"]
        if spec["type"] == "int" and not (float(lo).is_integer() and float(hi).is_integer()):
            raise HPOError(f"hpo.space.{key}: int bounds must be integral")
        if spec.get("log", False) and lo <= 0:
            raise HPOError(f"hpo.space.{key}: log scale needs low > 0")


def _encode_choice(spec: Mapping, value):
    """Value of a ``choices`` parameter as Optuna stores it (non-primitive choices are stored as canonical JSON)."""
    if all(_is_primitive(c) for c in spec["choices"]):
        return value
    return json.dumps(value, sort_keys=True)


def sample_overrides(trial, space: Mapping) -> dict:
    """Draw one value per ``hpo.space`` key from ``trial`` -> ``{canonical config path: value}`` (keys in sorted order)."""
    out: dict[str, Any] = {}
    for key in sorted(space):
        spec = space[key]
        if "choices" in spec:
            if all(_is_primitive(c) for c in spec["choices"]):
                out[key] = trial.suggest_categorical(key, list(spec["choices"]))
            else:
                out[key] = json.loads(trial.suggest_categorical(key, [json.dumps(c, sort_keys=True) for c in spec["choices"]]))
        elif spec["type"] == "int":
            out[key] = int(trial.suggest_int(key, int(spec["low"]), int(spec["high"]), log=bool(spec.get("log", False))))
        else:
            out[key] = float(trial.suggest_float(key, float(spec["low"]), float(spec["high"]), log=bool(spec.get("log", False))))
    return out


def _train_base(config: Mapping) -> dict:
    """The part of the study config that describes a training: no ``hpo`` section (a cell config then hashes like the
    plain training config with the same settings) and no ``split`` (set per fold)."""
    base = copy.deepcopy(dict(config))
    base.pop("hpo", None)
    base.pop("split", None)
    return base


def _sets(overrides: Mapping) -> list[str]:
    return [f"{k}={json.dumps(v)}" for k, v in overrides.items()]


def cell_config(config: Mapping, overrides: Mapping, *, fold: FoldSplit, seed: int, device: str) -> dict:
    """Validated training config of one (fold, seed) cell of a trial; raises ``ConfigError`` for an invalid combination."""
    exp = _train_base(config)
    exp["split"] = fold.split()
    exp.setdefault("device", {})["name"] = device
    return load_config(exp, overrides=_sets(overrides) + [f"train.seed={int(seed)}"], command="train")


def trial_config_hash(config: Mapping, overrides: Mapping) -> str:
    """Identity of a trial's settings (fold- and seed-independent): hash of the validated base + overrides."""
    return config_hash(load_config(_train_base(config), overrides=_sets(overrides)))


def evaluate_constraints(constraints: Mapping, *, n_params, peak_vram_bytes, coverage_err) -> dict:
    """``hpo.constraints.*`` against measured values.  A value that was not measured leaves its constraint unevaluated
    (never silently passed as measured): ``evaluated[name]`` says which ones were applied."""
    measured = {"max_params": n_params, "max_vram_bytes": peak_vram_bytes, "max_coverage_err": coverage_err}
    out = {"limits": {}, "measured": measured, "evaluated": {}, "violations": {}, "violated": []}
    for name in CONSTRAINT_KEYS:
        limit, value = constraints.get(name), measured[name]
        out["limits"][name] = limit
        ok = limit is not None and value is not None
        out["evaluated"][name] = ok
        # relative excess over the limit (> 0 = violated); 0.0 when the limit itself is 0 and met
        out["violations"][name] = (float(value) - float(limit)) / max(abs(float(limit)), 1e-300) if ok else None
        if ok and float(value) > float(limit):
            out["violated"].append(name)
    out["feasible"] = not out["violated"]
    return out


def rank_key(rec: Mapping) -> tuple:
    """§18 order of complete trials: objective, parameter count, config hash (then trial number)."""
    n = rec.get("n_params")
    return (float(rec["value"]), math.inf if n is None else int(n), str(rec.get("config_hash") or ""), int(rec["trial"]))


# =================================================================================================
# sel_dense_forward: dense tables, paired comparison, one-standard-error rule (pure functions)
# =================================================================================================
ONE_SE_RULE = ("winner = the simplest complete trial whose paired difference to the best trial is <= se_mult standard "
               "errors (clustered by calendar block across folds, seeds averaged); a trial without a usable "
               "standard error is not a candidate; the best trial always is")
RERANK_SET_RULE = ("re-ranked = the top_k complete trials of the study ranking, plus the study's one-standard-error winner "
                   "and the release core control (the base config: every searched key at the base value) when they are "
                   "not among them; the core control is the study trial with the base config's hash, or (none was run) a "
                   f"control trained for the re-rank alone (trial {CONTROL_TRIAL}, directory {RERANK_DIR}/{CONTROL_DIR})")
CANDIDATES_STATEMENT = ("every trial of the study is a candidate the selection looked at: the more candidates, the larger "
                        "the expected optimism of the winner's selection score (selection bias); the clean re-rank re-scores "
                        "the finalists with new seeds -- on the same selection slices unless outer windows are given")


def candidates_tried(records: Sequence[Mapping]) -> dict:
    """How many candidates the study's selection looked at (``leaderboard.json`` / ``rerank.json``: ``candidates_tried``):
    every trial, the distinct configurations among them (a duplicate trial is the same model), the ranked ones."""
    hashes = {r.get("config_hash") for r in records if r.get("config_hash")}
    return {"trials": len(records), "distinct_configs": len(hashes), "ranked": len(ranked(records)),
            "by_state": {s: sum(r["state"] == s for r in records) for s in FINAL_STATES}, "statement": CANDIDATES_STATEMENT}


def rerank_set(records: Sequence[Mapping], *, top_k: int, one_se_winner: int | None, control_hash: str | None) -> list:
    """The trials of the clean re-rank (:data:`RERANK_SET_RULE`): ``[(record or None, reasons)]`` -- the ``top_k`` best
    complete trials in ranking order, then the one-standard-error winner, then the core control (the complete trial whose
    ``config_hash`` is ``control_hash``; ``None`` when no complete trial has it: the caller trains a control).  A trial in
    several roles appears once with every reason.  A control whose study trial exists but did not complete is left out
    (the re-rank record states it: ``rerank.json: core_control``)."""
    order = ranked(records)
    out: list = []
    where: dict[int, int] = {}

    def add(rec, reason):
        n = None if rec is None else int(rec["trial"])
        if n is not None and n in where:
            out[where[n]][1].append(reason)
            return
        if n is not None:
            where[n] = len(out)
        out.append((rec, [reason]))

    for r in order[:int(top_k)]:
        add(r, "top_k")
    if one_se_winner is not None:
        add(next(r for r in order if int(r["trial"]) == int(one_se_winner)), "one_se_winner")
    if control_hash is not None:
        ctrl = next((r for r in order if r.get("config_hash") == control_hash), None)
        if ctrl is not None:
            add(ctrl, "core_control")
        elif not any(r.get("config_hash") == control_hash for r in records):
            add(None, "core_control")
    return out


def default_block_days(bar_seconds: float, horizon: int = 1) -> int:
    """Paired standard-error block length in days, covering at least 1.5 nominal forecast horizons."""
    from .signal_significance import block_length
    return max(7 if float(bar_seconds) < 86400.0 else 21, block_length(horizon, bar_seconds))


def dense_table(rows: Mapping | None, weights, panel_name: str) -> dict | None:
    """Condense the per-row arrays of a selection pass (``trainer.selection_pass(...)["rows"]``: mixture ``w / mu /
    sigma`` in the PROTOCOL §8 units, standardised outcome ``z``, cell ``d / h``, ``asof``) to per-(UTC day, cell) sums of
    the per-row sCRPS and row counts, for the cells with a protocol weight > 0.  ``None`` without rows or weighted cells.
    The balanced score and every block-clustered paired statistic are functions of this table."""
    if rows is None:
        return None
    lg = D._np_log_weights(rows["w"])
    crps = D.gmm_crps_np(lg, rows["mu"], rows["sigma"], rows["z"])
    d, h = np.asarray(rows["d"], dtype=np.int64), np.asarray(rows["h"], dtype=np.int64)
    day = np.asarray(rows["asof"], dtype=np.int64) // DAY_NS
    cells = [c for c in sorted({(int(a), int(b)) for a, b in zip(d, h)}) if weights.weight(panel_name, c[0], c[1]) > 0]
    if not cells:
        return None
    if isinstance(weights, EqualAllWeights) and cells != weights.cells(panel_name):
        # Do not rank an incomplete strict grid on its easier surviving horizons.
        return None
    days = np.unique(day)
    di = np.searchsorted(days, day)
    S = np.zeros((len(days), len(cells)))
    N = np.zeros((len(days), len(cells)), dtype=np.int64)
    scored = np.zeros(day.shape, dtype=bool)
    for j, c in enumerate(cells):
        m = (d == c[0]) & (h == c[1])
        scored |= m
        S[:, j] = np.bincount(di[m], weights=crps[m], minlength=len(days))
        N[:, j] = np.bincount(di[m], minlength=len(days))
    t = {"schema": DENSE_SCHEMA, "panel": str(panel_name), "days": [int(x) for x in days],
         "cells": [list(c) for c in cells], "weights": [float(weights.weight(panel_name, c[0], c[1])) for c in cells],
         "sum": S.tolist(), "n": N.tolist(), "rows": int(N.sum())}
    if "sid" in rows:
        # Counts alone would pair different assets, intraday times or realised
        # outcomes. Hash the multiset so row ordering and model predictions
        # cannot affect membership, and repeated observations keep their count.
        ids, code = np.unique(np.asarray(rows["sid"])[scored].astype(str), return_inverse=True)
        times = np.asarray(rows["asof"], dtype=np.int64)[scored]
        delays, horizons = d[scored], h[scored]
        outcomes = np.asarray(rows["z"], dtype=np.float64)[scored] + 0.0
        order = np.lexsort((outcomes, horizons, delays, times, code))
        digest = hashlib.sha256(json.dumps([str(panel_name), ids.tolist()], ensure_ascii=False).encode("utf-8"))
        for column in (code, times, delays, horizons):
            digest.update(column[order].astype("<i8", copy=False).tobytes())
        digest.update(outcomes[order].astype("<f8", copy=False).tobytes())
        t["row_sha256"] = digest.hexdigest()
    t["score"] = table_score(t)
    return t


def _table_arrays(t: Mapping):
    return (np.asarray(t["days"], dtype=np.int64), np.asarray(t["weights"], dtype=np.float64),
            np.asarray(t["sum"], dtype=np.float64).reshape(len(t["days"]), len(t["cells"])),
            np.asarray(t["n"], dtype=np.int64).reshape(len(t["days"]), len(t["cells"])))


def table_score(t: Mapping) -> float:
    """PROTOCOL §8 balanced sCRPS of a dense table (weights renormalised over the weighted cells that hold a row)."""
    _, w, S, N = _table_arrays(t)
    nc = N.sum(0)
    use = (w > 0) & (nc > 0)
    if not use.any():
        return float("nan")
    return float((w[use] / w[use].sum() * (S.sum(0)[use] / nc[use])).sum())


def _same_rows(a: Mapping, b: Mapping) -> bool:
    return (a.get("row_sha256") is not None and a["row_sha256"] == b.get("row_sha256")
            and a["days"] == b["days"] and a["cells"] == b["cells"] and a["n"] == b["n"]
            and a["weights"] == b["weights"])


def mean_tables(tables: Sequence[Mapping]) -> dict:
    """Seed average of the dense tables of ONE fold (the same rows are required: days, cells, counts, weights)."""
    if not tables:
        raise HPOError("no dense table to average")
    first = tables[0]
    for t in tables[1:]:
        if not _same_rows(first, t):
            raise HPOIntegrityError("the dense selection rows of one fold differ between seeds (they must be the same rows)")
    S = np.mean([np.asarray(t["sum"], dtype=np.float64) for t in tables], axis=0)
    out = {**first, "sum": S.tolist(), "seeds": len(tables)}
    out["score"] = table_score(out)
    return out


def _stat(diff=None, se=None, clusters=0, rows=0, comparable=False, **extra) -> dict:
    ok = diff is not None and math.isfinite(diff)
    se_ok = se is not None and math.isfinite(se)
    return {"diff": float(diff) if ok else None, "se": float(se) if se_ok else None,
            "t": float(diff / se) if ok and se_ok and se > 0 else None, "clusters": int(clusters), "rows": int(rows),
            "comparable": bool(comparable), **extra}


def paired_tables(a: Mapping, b: Mapping, block_days: int) -> dict:
    """Paired difference A - B of two dense tables of the same fold with its block-clustered standard error (the
    estimator of ``update.paired_block_stat``, computed from the per-day sums): ``diff = sum_c w_c mean_c(delta)``,
    day influence ``psi_g = sum_c w_c (S_gc - mean_c n_gc) / N_c``, ``SE^2 = G / (G - 1) sum_blocks (sum psi)^2`` over
    blocks of ``block_days`` consecutive days (no SE with fewer than two blocks).  Tables that do not hold the same rows
    are not comparable."""
    return _paired_table_stat(a, b, block_days, {})


def _paired_table_stat(a, b, block_days, joint):
    bd = max(int(block_days), 1)
    if not _same_rows(a, b):
        return _stat(block_days=bd)
    days, w, sa, n = _table_arrays(a)
    sb = _table_arrays(b)[2]
    nc = n.sum(0)
    use = (w > 0) & (nc > 0)
    if not use.any():
        return _stat(block_days=bd)
    wn = w[use] / w[use].sum()
    s = (sa - sb)[:, use]
    mc = s.sum(0) / nc[use]
    psi = ((s - mc * n[:, use]) / nc[use]) @ wn
    live = n[:, use].sum(axis=1) > 0
    blocks, inv = np.unique(days[live] // bd, return_inverse=True)
    bs = np.bincount(inv, weights=psi[live])
    g = int(bs.size)
    # Retain each fold's own finite-cluster correction. A duplicated fold
    # changes neither the block count nor the standard error of its mean.
    for block, influence in zip(blocks, bs, strict=True):
        joint.setdefault(int(block), 0.)
        if g >= 2:
            joint[int(block)] += math.sqrt(g / (g - 1.)) * float(influence)
    se = math.sqrt(g / (g - 1.0) * float((bs ** 2).sum())) if g >= 2 else None
    return _stat(float((wn * mc).sum()), se, g, int(n[:, use].sum()), True, block_days=bd)


def paired_trials(a: Mapping[str, Mapping] | None, b: Mapping[str, Mapping] | None, block_days: int) -> dict:
    """Paired difference A - B of two trials: ``{fold: seed-averaged dense table}`` each.  Per fold :func:`paired_tables`;
    the mean of the folds uses a common calendar-block cluster for shared dates. Not
    comparable (no numbers) when a side has no tables, the folds differ, or a fold's rows differ."""
    bd = max(int(block_days), 1)
    if not a or not b or sorted(a) != sorted(b):
        return _stat(block_days=bd, folds={})
    joint = {}
    per = {f: _paired_table_stat(a[f], b[f], bd, joint) for f in sorted(a)}
    if not all(v["comparable"] for v in per.values()):
        return _stat(block_days=bd, folds=per)
    diff = float(np.mean([v["diff"] for v in per.values()]))
    ses = [v["se"] for v in per.values()]
    se = math.hypot(*joint.values()) / len(per) if all(x is not None for x in ses) else None
    return _stat(diff, se, len(joint), sum(v["rows"] for v in per.values()), True,
                 block_days=bd, folds=per)


def _same_value(v, b) -> bool:
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)       # noqa: E731
    if num(v) and num(b):
        return float(v) == float(b)
    return json.dumps(v, sort_keys=True) == json.dumps(b, sort_keys=True)


def check_inactive(rules, space: Mapping) -> list[dict]:
    """Validate ``inactive`` rules: ``[{"key": searched key, "when": {config key: [values]}, "value": neutral value}]``."""
    out = []
    for r in rules or ():
        if not isinstance(r, Mapping) or not {"key", "when", "value"} <= set(r) or not isinstance(r["when"], Mapping):
            raise HPOError(f"inactive rule must be {{key, when: {{key: [values]}}, value}}, got {r!r}")
        if r["key"] not in space:
            raise HPOError(f"inactive rule: {r['key']} is not a key of hpo.space")
        if not r["when"] or not all(isinstance(v, (list, tuple)) and v for v in r["when"].values()):
            raise HPOError(f"inactive rule {r['key']}: `when` maps config keys to non-empty value lists")
        out.append({"key": str(r["key"]), "when": {str(k): list(v) for k, v in r["when"].items()}, "value": r["value"]})
    return out


def apply_inactive(overrides: Mapping, rules, base: Mapping | None = None) -> dict:
    """The overrides with every inactive key set to its neutral value: a rule fires when each ``when`` key (its sampled
    value, else its value in ``base`` = dotted key -> value of the base config) is one of the listed values."""
    out = dict(overrides)
    for r in rules or ():
        if r["key"] not in out:
            continue
        cur = lambda k: out[k] if k in out else (base or {}).get(k)               # noqa: E731
        if all(any(_same_value(cur(k), a) for a in allowed) for k, allowed in r["when"].items()):
            out[r["key"]] = copy.deepcopy(r["value"])
    return out


def complexity_key(rec: Mapping, space: Mapping, base: Mapping) -> tuple:
    """Simplicity order of a trial (:data:`SIMPLICITY_ORDER`; lower = simpler).  ``base``: dotted key -> value of the
    base config for every searched key."""
    n = rec.get("n_params")
    ov = rec.get("overrides") or {}
    ranks, changed = [], 0
    for key in sorted(space):
        spec, b = space[key], base.get(key)
        v = ov.get(key, b)
        same = _same_value(v, b)
        changed += 0 if same else 1
        if same:
            r = 0.0
        elif "choices" in spec:
            pos = [i for i, c in enumerate(spec["choices"]) if _same_value(v, c)]
            r = 1.0 + float(pos[0] if pos else len(spec["choices"]))
        elif isinstance(v, (int, float)) and isinstance(b, (int, float)) and not isinstance(v, bool) and not isinstance(b, bool):
            r = abs(math.log(v / b)) if spec.get("log") and v > 0 and b > 0 else abs(float(v) - float(b))
        else:
            r = math.inf
        ranks.append(r)
    return (math.inf if n is None else int(n), changed, tuple(ranks), str(rec.get("config_hash") or ""), int(rec["trial"]))


def one_se_selection(records: Sequence[Mapping], tables_of: Callable[[Mapping], Mapping | None], *, space: Mapping,
                     base: Mapping, block_days: int, se_mult: float = 1.0) -> dict | None:
    """The one-standard-error rule (:data:`ONE_SE_RULE`) over the complete trials of ``records``.  ``tables_of(record)``
    -> ``{fold: seed-averaged dense table}`` or None.  Returns None without a complete trial."""
    order = ranked(records)
    if not order:
        return None
    best = order[0]
    tb = tables_of(best)
    rows, cands = [], []
    for r in order:
        if r is best:
            st, ok = _stat(0.0, 0.0, 0, 0, True, block_days=int(block_days)), True
        else:
            st = paired_trials(tables_of(r), tb, block_days)
            st.pop("folds", None)
            ok = st["se"] is not None and st["diff"] is not None and st["diff"] <= float(se_mult) * st["se"]
        key = complexity_key(r, space, base)
        rows.append({"trial": int(r["trial"]), "value": r["value"], "n_params": r.get("n_params"),
                     "paired_vs_best": st, "within_one_se": bool(ok), "changed_keys": int(key[1]),
                     "overrides": r["overrides"]})
        if ok:
            cands.append(r)
    win = min(cands, key=lambda r: complexity_key(r, space, base))
    return {"rule": ONE_SE_RULE, "simplicity_order": SIMPLICITY_ORDER, "se_mult": float(se_mult),
            "block_days": int(block_days), "best_trial": int(best["trial"]), "winner_trial": int(win["trial"]),
            "winner": {"trial": int(win["trial"]), "value": win["value"], "overrides": win["overrides"],
                       "config_hash": win.get("config_hash"), "n_params": win.get("n_params")},
            "candidates": [int(r["trial"]) for r in cands], "trials": rows}


def trial_tables(study_dir, rec: Mapping, file: str = DENSE_FILE) -> dict | None:
    """``{fold: seed-averaged dense table}`` of a trial record from the ``dense_selection.json`` files of its cells
    (``cells[].run_dir`` relative to the study directory; ``file``: another table name, e.g. :data:`OUTER_FILE`); None
    when a complete cell has no table."""
    by_fold: dict[str, list] = {}
    for c in rec.get("cells") or ():
        if c.get("state") != "complete":
            return None
        path = Path(study_dir) / c["run_dir"] / file
        if not path.exists():
            return None
        by_fold.setdefault(str(c["fold"]), []).append(json.loads(path.read_text(encoding="utf-8")))
    return {f: mean_tables(ts) for f, ts in by_fold.items()} if by_fold else None


# =================================================================================================
# inner / outer selection slices (option)
# =================================================================================================
def _iso_ns(ns: int) -> str:
    """Keep old whole-microsecond spellings while preserving finer boundaries."""
    from datetime import timedelta

    us, remainder = divmod(int(ns), 1000)
    instant = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(microseconds=us)
    if not remainder:
        return instant.isoformat()
    return instant.strftime("%Y-%m-%dT%H:%M:%S.%f") + f"{remainder:03d}+00:00"


def inner_outer_folds(folds: Sequence[FoldSplit], outer_fraction: float) -> tuple[list[FoldSplit], dict]:
    """Cut each fold's selection slice ``[validation_start, validation_end)`` into an INNER slice (the first
    ``1 - outer_fraction`` of its calendar length, the cut moved back to a UTC midnight) and the OUTER window after it.
    Returns ``(inner folds, {fold: [outer start ISO, outer end ISO]})``: a study run on the inner folds selects every
    epoch and ranks every trial on the inner slices; :func:`rerank_clean` with ``outer=`` confirms the finalists on the
    outer windows.  Nothing outside the fold's own selection slice is read (its evaluation window stays closed)."""
    f = float(outer_fraction)
    if not (0.0 < f < 1.0):
        raise HPOError(f"outer_fraction must be in (0, 1), got {outer_fraction!r}")
    inner, windows = [], {}
    for fold in folds:
        a, b = iso_to_ns(fold.validation_start), iso_to_ns(fold.validation_end)
        cut = (a + int((b - a) * (1.0 - f))) // DAY_NS * DAY_NS
        if not (a < cut < b):
            raise HPOError(f"fold {fold.name}: the selection slice is too short to cut at outer_fraction={f} on a UTC day")
        inner.append(FoldSplit(fold.name, fold.train_start, fold.train_end, fold.validation_start, _iso_ns(cut), fold.sealed))
        windows[fold.name] = [_iso_ns(cut), fold.validation_end]
    return inner, windows


@preserve_torch_runtime()
def outer_table(run_dir, start, end, *, device: str, weights) -> dict | None:
    """The dense table (:func:`dense_table`) of a FINISHED training run on ``[start, end)``, nothing refitted: the run's
    ``config.json`` with the selection slice moved to the window, the data prepared by the trainer's own set-up
    (``trainer.prepare_run``: cut and physically truncated at ``end``, the seal guard of the run's policy; nothing is
    written), the artifact ``model.rmf`` (its selected weights), the trainer's selection rows of that window (the run's
    ``train.selection_*`` rule; labels purged at ``end``) and its selection pass.  None without a scored row."""
    from .evaluate import bind_artifact_vocab, load_member

    run = Path(run_dir)
    a, b = (int(x) if isinstance(x, (int, np.integer)) else iso_to_ns(str(x)) for x in (start, end))
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    cfg["split"] = {k: v for k, v in cfg["split"].items() if k in ("train_start", "train_end")}
    cfg["split"].update(validation_start=_iso_ns(a), validation_end=_iso_ns(b))
    r = trainer.prepare_run(cfg, run, device=device, weights=weights)
    mem = load_member(run / "model.rmf", r.dev)
    prep = bind_artifact_vocab(r.prep, [mem])
    loaded = trainer.max_available(prep)
    if loaded >= b:
        raise HPOIntegrityError(f"{run}: data at/after the outer window end were loaded (max_available={loaded})")
    items, _ = trainer.selection_items(prep, r.panel, a, b, r.dcfg, r.tcfg)
    if not items:
        return None
    sel = trainer.selection_pass(mem.net, prep, r.panel, items, r.dcfg, r.lcfg, exit_before_ns=b, split_start_ns=r.train_start,
                                 device=r.dev, placebo=mem.mode == "placebo", eval_seed=r.eval_seed,
                                 batch_size=4 * int(cfg["data"]["batch"]), collect=True,
                                 external=trainer._ensure_ext_feed(r))
    table = dense_table(sel["rows"], r.wts, r.panel.name)
    if table is None:
        return None
    table.update(window=[a, b], max_available_loaded=int(loaded), model_id=mem.art.model_id, anchors=len(items))
    return table


# =================================================================================================
# small file helpers
# =================================================================================================
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _jd(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=_jd), encoding="utf-8")
    os.replace(tmp, path)


class _FileLock:
    """Inter-process lock on ``path`` (Optuna's ``JournalFileOpenLock``: an O_EXCL lock file, no symlink privilege
    needed on Windows). Used by hpo.workers > 1 for every shared write (study.json, leaderboard, trial log, ask)."""

    def __init__(self, path):
        from optuna.storages.journal import JournalFileOpenLock
        self._lock = JournalFileOpenLock(str(path))

    def __enter__(self):
        self._lock.acquire()
        return self

    def __exit__(self, *exc):
        self._lock.release()


def _append_jsonl(path, line: Mapping) -> None:
    if path is None:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with _FileLock(str(p) + ".lock"), open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, sort_keys=True, default=_jd) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_jd).encode("utf-8")).hexdigest()


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.GetExitCodeProcess.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = k32.OpenProcess(0x1000, False, pid)             # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5                   # ERROR_ACCESS_DENIED: it exists
        try:
            code = wintypes.DWORD()
            return bool(k32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259   # STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class _StudyLock:
    """One process per study directory (``hpo.storage='sqlite'`` => one worker).  A lock left by a dead process of this
    host is taken over; a live owner, or an owner on another host (cannot be checked), is refused."""

    def __init__(self, study_dir: Path):
        self.path = study_dir / "study.lock"
        self.taken_over: dict | None = None

    def __enter__(self) -> "_StudyLock":
        me = {"pid": os.getpid(), "host": socket.gethostname(), "started": _now()}
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    owner = json.loads(self.path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    owner = {}
                if owner.get("host") == me["host"] and not _pid_alive(int(owner.get("pid", -1))):
                    self.taken_over = owner
                    self.path.unlink()
                    continue
                raise HPOError(f"study directory is in use (lock {self.path}: {owner}); one process per study. "
                               f"If that process no longer exists, delete the lock file.") from None
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(me))
            return self
        raise HPOError(f"could not take the study lock {self.path}")

    def __exit__(self, *exc) -> None:
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass


# =================================================================================================
# Optuna pieces
# =================================================================================================
def _trial_seed(study_seed: int, number: int) -> int:
    return int.from_bytes(hashlib.sha256(f"rmf-hpo:{int(study_seed)}:{int(number)}".encode()).digest()[:4], "big")


def _make_sampler(name: str, seed: int):
    if name == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    if name == "tpe":                    # reads the constraint values a trial carries (Trial.set_constraint, see _tell)
        return optuna.samplers.TPESampler(seed=seed)
    raise HPOError(f"hpo.sampler={name!r}: supported {list(SAMPLERS)}")


class _PruningHistory:
    """Read-only trial filter for Optuna's median and successive-halving comparisons."""
    def __init__(self, study):
        self.study = study

    def __getattr__(self, name):
        return getattr(self.study, name)

    def get_trials(self, *args, **kwargs):
        return [t for t in self.study.get_trials(*args, **kwargs) if not t.user_attrs.get("rmf_pruning_invalidated")]


class _RetryAwarePruner(optuna.pruners.BasePruner):
    def __init__(self, inner):
        self.inner = inner

    def prune(self, study, trial):
        if trial.user_attrs.get("rmf_pruning_invalidated"):
            return False
        return self.inner.prune(_PruningHistory(study), trial)


def _make_pruner(name: str, startup_trials: int | None, warmup_steps: int | None):
    if name == "none":
        return optuna.pruners.NopPruner()
    if name == "median":
        kw = {}
        if startup_trials is not None:
            kw["n_startup_trials"] = int(startup_trials)
        if warmup_steps is not None:
            kw["n_warmup_steps"] = int(warmup_steps)
        return optuna.pruners.MedianPruner(**kw)
    if name == "asha":                   # asynchronous successive halving (Li et al. 2020): rungs over the epoch reports
        return optuna.pruners.SuccessiveHalvingPruner(min_resource=max(1, int(warmup_steps or 1)), reduction_factor=3)
    raise HPOError(f"hpo.pruner={name!r}: supported {list(PRUNERS)}")


def _failure_kind(exc: BaseException) -> str:
    if isinstance(exc, FloatingPointError):
        return "non_finite"
    oom = getattr(torch, "OutOfMemoryError", None)
    if isinstance(exc, MemoryError) or (oom is not None and isinstance(exc, oom)) or (
            isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()):
        return "out_of_memory"
    return "error"


OOM_LADDER_STEPS = 4       # OOM retries: data.batch / 2, / 4 (accum x2, x4), bf16 autocast, gradient checkpointing
PRUNED_OOM = "PRUNED_OOM"  # reason recorded when every rung ran out of memory


def _pruning_score(entry: Mapping, varying_brier: bool) -> float:
    # A trial cannot gain an advantage by searching a smaller additive Brier weight.
    if varying_brier and "selection_scrps" in entry:
        score, probe = float(entry["selection_scrps"]), entry.get("best_probe_scrps")
    else:
        score, probe = float(entry["selection_score"]), entry.get("best_probe_score")
    return score if probe is None else min(float(probe), score)


def oom_ladder_config(cfg: Mapping, step: int, device: str | None = None) -> dict | None:
    """The step-th rung of the OOM ladder (1, 2, ...): half the batch, twice the gradient accumulation, so one Adam
    update still sees the same number of rows; rung 3 adds bf16 autocast (skipped on DirectML, which has none), rung 4
    gradient checkpointing (train.grad_checkpoint). None when the batch cannot be halved."""
    out = copy.deepcopy(dict(cfg))
    b = int(out["data"]["batch"])
    acc = int(out["train"].get("accum_steps", 1))
    f = 2 ** min(int(step), 2)
    if b // f < 1 or acc * f > 64:
        return None
    out["data"]["batch"] = b // f
    out["train"]["accum_steps"] = acc * f
    dml = str(device or "").lower() in ("directml", "dml") or str(device or "").startswith("privateuseone")
    if int(step) >= 3 and not dml:        # third rung: bf16 autocast of the forward on top of the smaller batch
        out["train"]["amp"] = "bf16"
    if int(step) >= 4:                    # fourth rung: recompute the forward in backward (activation memory)
        out["train"]["grad_checkpoint"] = True
    return out


# =================================================================================================
# the study
# =================================================================================================
class _Runner:
    def __init__(self, config, *, device, out_dir, folds, seeds, n_trials, study_seed, weights, trials_path, objective,
                 resume, meta, enqueue, pruner_startup_trials, pruner_warmup_steps, train_fn, constraints=None,
                 inactive=None, block_days=None, se_mult=1.0):
        self._init_kwargs = dict(config=config, device=device, out_dir=str(out_dir), folds=folds, seeds=seeds,
                                 n_trials=n_trials, study_seed=study_seed, weights=weights, trials_path=trials_path,
                                 objective=objective, resume=resume, meta=meta, enqueue=enqueue,
                                 pruner_startup_trials=pruner_startup_trials, pruner_warmup_steps=pruner_warmup_steps,
                                 train_fn=train_fn, constraints=constraints, inactive=inactive, block_days=block_days,
                                 se_mult=se_mult)
        self.device = str(device)
        self.dir = Path(out_dir)
        self.resume = bool(resume)
        self.trials_path = trials_path
        self.meta = dict(meta or {})
        self.train_fn = train_fn if train_fn is not None else trainer.train
        self.study_seed = int(study_seed)
        self.pruner_args = {"startup_trials": pruner_startup_trials, "warmup_steps": pruner_warmup_steps}

        # ---- config -------------------------------------------------------------------------------------------
        try:
            self.cfg = validate_config(config, command="hpo" if folds is None else None)
        except ConfigError as exc:
            raise HPOError(f"study config: {exc}") from exc
        if (str(self.cfg["net"].get("rel", "none")) != "none"
                and str(self.cfg["train"].get("rel_stage", "frozen_base")) == "frozen_base"):
            raise HPOError(REL_REFUSAL)
        hcfg = self.cfg.get("hpo", {})
        missing = [k for k in ("panels", "hpo.space") if (k not in self.cfg if k == "panels" else "space" not in hcfg)]
        if missing:
            raise HPOError(f"study config lacks {missing}")
        self.space = copy.deepcopy(hcfg["space"])
        check_space(self.space)
        cfg_dev = self.cfg.get("device", {}).get("name")
        if cfg_dev not in (None, self.device):
            raise HPOError(f"device argument {self.device!r} != config device.name {cfg_dev!r}")
        resolve_device(self.device)                               # no silent fallback: a missing device stops the study
        if hcfg["storage"] not in ("sqlite", "journal") or (int(hcfg["workers"]) != 1 and hcfg["storage"] != "journal"):
            raise HPOError(f"hpo.storage={hcfg['storage']!r} / hpo.workers={hcfg['workers']}: sqlite runs one worker; "
                           f"hpo.workers > 1 needs hpo.storage='journal'")
        self.storage_kind = hcfg["storage"]
        self.workers = int(hcfg["workers"])
        # hpo.max_resource_retries: how many rungs of the OOM ladder a cell may climb (0 = prune at the first OOM)
        self.max_resource_retries = min(int(hcfg.get("max_resource_retries", OOM_LADDER_STEPS)), OOM_LADDER_STEPS)
        self._is_worker = False
        if not hasattr(optuna.trial.Trial, "set_constraint"):
            raise HPOError(f"Optuna {optuna.__version__} has no Trial.set_constraint (needed to tell the sampler about "
                           f"hpo.constraints violations); Optuna >= 5.0 is required")
        self.sampler_name, self.pruner_name = hcfg["sampler"], hcfg["pruner"]
        _make_sampler(self.sampler_name, 0)
        _make_pruner(self.pruner_name, pruner_startup_trials, pruner_warmup_steps)
        if objective == OBJECTIVE_FORWARD and int(self.cfg["train"].get("selection_forward_blocks", 0)) < 2:
            # the forward rule: train.selection_forward_blocks = K cuts the selection slice in K time blocks; epochs
            # are chosen on blocks 1..K-1 and the trial is scored on block K only (rolling_origin_k3 with K = 3)
            self.cfg = copy.deepcopy(self.cfg)
            self.cfg["train"]["selection_forward_blocks"] = 3
        if objective not in OBJECTIVES:
            raise HPOError(f"unknown objective {objective!r}; available {sorted(OBJECTIVES)}")
        self.objective_name, self.objective_fn = objective, OBJECTIVES[objective]
        self.dense = objective == OBJECTIVE_DENSE
        self.selection_stride_base = int(self.cfg["train"].get("selection_stride", 0))
        if self.dense and self.selection_stride_base > 1:
            # A thinned selection slice (the Full Hybrid profiles: round(14400 / bar)) is made dense for the search: the
            # dense objective scores every selection row. The base value is kept in the study for the record.
            self.cfg = copy.deepcopy(self.cfg)
            self.cfg["train"]["selection_stride"] = 1
        if self.dense and int(self.cfg["train"].get("selection_stride", 0)) != 1:
            raise HPOError(f"objective {OBJECTIVE_DENSE} needs train.selection_stride=1 in the base config (the dense "
                           f"selection slice is what is scored); it is {self.cfg['train'].get('selection_stride', 0)}")
        if not self.dense and (inactive or block_days is not None):
            raise HPOError(f"inactive / block_days belong to the objective {OBJECTIVE_DENSE}")
        if hcfg["objective_weights"] != self.cfg["calibration"]["weights_version"]:
            raise HPOError(f"hpo.objective_weights={hcfg['objective_weights']!r} != calibration.weights_version="
                           f"{self.cfg['calibration']['weights_version']!r} (§18: the same table)")
        if constraints is not None:
            bad = sorted(set(constraints) - set(CONSTRAINT_KEYS))
            if bad:
                raise HPOError(f"unknown constraints {bad}; supported {list(CONSTRAINT_KEYS)}")
            self.constraints = {k: constraints.get(k) for k in CONSTRAINT_KEYS}
        elif self.dense:                 # capacity is a dial, not a cap: no limit unless the caller gives one
            self.constraints = {k: None for k in CONSTRAINT_KEYS}
        else:
            self.constraints = {k: hcfg.get("constraints", {}).get(k) for k in CONSTRAINT_KEYS}
            if self.constraints.get("max_params") == 0:  # hpo.constraints.max_params=0: no parameter limit (the default,
                self.constraints["max_params"] = None    # 5 000 000, is unchanged: it is part of every stored config hash)
        self.n_target = int(n_trials if n_trials is not None else hcfg["n_trials"])
        if self.n_target < 1:
            raise HPOError("n_trials must be >= 1")
        if len(self.cfg["panels"]) != 1:
            raise HPOError("the trainer supports exactly one panel per run")
        self.panel = self.cfg["panels"][0]
        self.wts = trainer.load_weights(weights, self.cfg["calibration"]["weights_version"])
        if isinstance(self.wts, EqualAllWeights):
            self.wts.bind(self.panel["name"], self.cfg["data"]["eval_dh"])
        if not self.wts.cells(self.panel["name"]):
            raise HPOError(f"protocol weights carry no cell with weight > 0 for panel {self.panel['name']!r}")

        # ---- folds x seeds ------------------------------------------------------------------------------------
        if folds is None:
            fold_list = [FoldSplit.from_mapping("split", self.cfg["split"])]
        else:
            fold_list = [f if isinstance(f, FoldSplit) else FoldSplit.from_mapping(f["name"], f) for f in folds]
        if not fold_list:
            raise HPOError("no folds")
        seed_list = [int(s) for s in (seeds if seeds is not None else [self.cfg["train"]["seed"]])]
        if not seed_list or len(set(seed_list)) != len(seed_list):
            raise HPOError(f"seeds must be a non-empty list of distinct integers, got {seed_list}")
        names = [f.name for f in fold_list]
        if len(set(names)) != len(names) or not all(_NAME_RE.match(n) for n in names):
            raise HPOError(f"fold names must be distinct and match {_NAME_RE.pattern}: {names}")
        # the seal of the study's policy (protocol.seal_policy / seal_daily / seal_intraday; rmf.policy): the research
        # dates by default (the earlier check exactly); under "external" the trainer measures, nothing is refused here
        policy = SealPolicy.from_config(self.cfg)
        seal = policy.seal_ns_for(self.panel["bar_seconds"])
        for f in fold_list:
            if f.sealed:
                raise HPOError(f"fold {f.name} is sealed: closed to HPO")
            try:
                cell_config(self.cfg, {}, fold=f, seed=seed_list[0], device=self.device)
            except ConfigError as exc:
                raise HPOError(f"base config is invalid for fold {f.name}: {exc}") from exc
            if policy.enforced and iso_to_ns(f.validation_end) > seal:
                raise trainer.SealViolation(f"fold {f.name}: selection end {f.validation_end} is beyond the seal")
        self.folds, self.seeds = fold_list, seed_list
        self.cells = [(f, s) for f in fold_list for s in seed_list]

        # A and B both emit global epoch numbers. Reserve both ranges for every cell.
        self.epoch_bound = 0
        for key in ("max_epochs", "stage_a_epochs"):
            bounds = [int(self.cfg["train"].get(key, 0))]
            sp = self.space.get(f"train.{key}")
            if sp is not None:
                bounds += [int(c) for c in sp["choices"]] if "choices" in sp else [int(sp["high"])]
            self.epoch_bound += max(bounds)

        self.enqueue = [dict(e) for e in (enqueue or [])]
        for e in self.enqueue:
            for k, v in e.items():
                spec = self.space.get(k)
                if spec is None:
                    raise HPOError(f"enqueue: {k} is not a key of hpo.space")
                integral = type(v) is int or (type(v) is float and v.is_integer())
                if spec.get("type") == "int" and not integral:
                    raise HPOError(f"enqueue: {k}={v!r} must be an integer for its integer range")
                inside = (any(json.dumps(v, sort_keys=True) == json.dumps(c, sort_keys=True) for c in spec["choices"])
                          if "choices" in spec else
                          isinstance(v, (int, float)) and not isinstance(v, bool) and spec["low"] <= v <= spec["high"])
                if not inside:
                    raise HPOError(f"enqueue: {k}={v!r} is outside hpo.space.{k}")

        self.name = self.dir.name
        self.identity = {
            "base_config_hash": config_hash(_train_base(self.cfg)), "space": self.space,
            "folds": [{"name": f.name, **{k: iso_to_ns(v) for k, v in f.split().items()}} for f in fold_list],
            "seeds": seed_list, "study_seed": self.study_seed, "sampler": self.sampler_name, "pruner": self.pruner_name,
            "pruner_args": self.pruner_args, "epoch_bound": self.epoch_bound, "objective": self.objective_name,
            "constraints": self.constraints, "weights_version": self.wts.version,
            "weights_hash": _sha(sorted((f"{p}|{d}|{h}", w) for (p, d, h), w in self.wts.table.items())),
            "enqueue": self.enqueue, "device": self.device,
        }
        self.varying_brier = "train.selection_brier_weight" in self.space
        if (self.varying_brier or (objective in (OBJECTIVE_DENSE, OBJECTIVE_FORWARD)
                                   and self.cfg["train"].get("selection_brier_weight", 0.0))):
            # Older reports included the checkpoint Brier penalty in raw/forward sCRPS.
            # Do not rank their completed trials alongside scores in the corrected units.
            self.identity["objective_units"] = "balanced_scrps"
        if self.dense:
            self.inactive = check_inactive(inactive, self.space)
            self.block_days = int(block_days) if block_days is not None else default_block_days(
                self.panel["bar_seconds"], max(h for _, h in self.cfg["data"]["eval_dh"]))
            self.se_mult = float(se_mult)
            if self.block_days < 1 or not (math.isfinite(self.se_mult) and self.se_mult >= 0):
                raise HPOError("block_days must be >= 1 and se_mult a finite number >= 0")
            self.base_values = {k: _get_dotted(self.cfg, k) for k in self.space}
            for r in self.inactive:
                self.base_values.update({k: _get_dotted(self.cfg, k) for k in r["when"]})
            self.identity["dense"] = {"block_days": self.block_days, "se_mult": self.se_mult, "inactive": self.inactive}
            # A changed one-SE rule can change the winner. Do not mix archived
            # independent-fold selections with a comparison of shared blocks.
            span = self.block_days * DAY_NS
            ranges = sorted((iso_to_ns(f.validation_start) // span, (iso_to_ns(f.validation_end)-1) // span)
                            for f in fold_list)
            if any(b[0] <= a[1] for a, b in zip(ranges, ranges[1:])):
                self.identity["dense"]["cluster_rule"] = "joint_calendar_blocks_v1"
        self.fingerprint = _sha(self.identity)
        self.records: dict[int, dict] = {}
        self.study = None
        self.storage = None

    # ---------------------------------------------------------------------------------------- directory / storage
    def _metadata(self) -> dict:
        meta = self._metadata_pilot()
        if self.dense:
            meta["objective"] = {
                "name": self.objective_name, "direction": "minimize", "aggregation": "mean over the (fold, seed) cells",
                "is_sel_score_forward": False,
                "selection_anchor_policy": {"mode": "target_close", "stride": 1,
                                            "max_rows": int(self.cfg["train"]["selection_max_rows"])},
                "statement": "dense selection score: PROTOCOL §8 balanced sCRPS of eligible close anchors at stride one "
                             "in each fold's SELECTION slice, deterministically capped if configured, at the selected weights, uncalibrated "
                             "(training.json selection.raw_score). The selection slice lies after the fold's training "
                             "span and is the slice the epoch was selected on. It is not sel_score_forward "
                             "(rolling_origin_k3), which is not implemented.",
            }
            meta["one_se_rule"] = {"rule": ONE_SE_RULE, "simplicity_order": SIMPLICITY_ORDER, "se_mult": self.se_mult,
                                   "block_days": self.block_days, "inactive": self.inactive,
                                   "paired": "per fold: seed-averaged per-(day, cell) sCRPS sums of the dense rows "
                                             f"({DENSE_FILE}); SE clustered by calendar block across folds"}
            meta["rerank"] = {"function": "rmf.hpo.rerank_clean", "top_k": RERANK_TOP_K, "file": RERANK_FILE,
                              "set": RERANK_SET_RULE,
                              "statement": "a finalist exists only after the top trials were re-trained with new seeds"}
            meta["not_implemented"] = DENSE_NOT_IMPLEMENTED
            meta["output_kind"] = {
                "kind": "self_hyperparameters" if str(self.cfg["net"].get("rel", "none")) == "none" else
                "joint_trainer_hyperparameters",
                "statement": "every cell is one trainer.train run of the base config's network. A joint REL config "
                             "trains the REL network per cell. The historical frozen-base search records its separate "
                             "procedure in rel_study.json (rmf.hpo_rel)."}
        return meta

    def _metadata_pilot(self) -> dict:
        return {
            "schema": STUDY_SCHEMA, "study": self.name, "created": _now(), "fingerprint": self.fingerprint,
            "identity": self.identity, "package_version": __version__, "optuna_version": optuna.__version__,
            "panel": self.panel["name"], "meta": self.meta,
            "objective": {
                "name": self.objective_name, "direction": "minimize", "aggregation": "mean over the (fold, seed) cells",
                "is_sel_score_forward": False,
                "statement": "pilot selection score: PROTOCOL §8 balanced sCRPS of each fold's SELECTION slice after the "
                             "calibration stage (training.json selection.calibrated_score). It is not sel_score_forward "
                             "(rolling_origin_k3), which is not implemented.",
            },
            "data_boundary": "trainings receive only train/selection boundaries; the trainer cuts the data at each fold's "
                             "validation_end and every cell is re-checked (anchors.max_available_loaded < validation_end); "
                             "evaluation windows and sealed data are never read",
            "pruning": {
                "pruner": self.pruner_name, "args": self.pruner_args, "level": "epoch",
                "hook": "trainer.train(hooks={'epoch_end': fn(epoch, entry)})",
                "intermediate_value": "running mean over the cells seen so far of the best-so-far epoch selection score "
                                      "(epoch end and any interim probes on the selection slice, BEFORE calibration)",
                "step": f"cell_index * {self.epoch_bound} + epoch - 1",
                "note": "a network-free family (no epochs) is never pruned",
            },
            "tie_break": TIE_BREAK,
            "reproducibility": "sampler re-seeded per trial from (study_seed, trial number); a continued study samples what "
                               "an uninterrupted one would; bit-equal scores need train.deterministic=true on CPU",
            "not_implemented": NOT_IMPLEMENTED, "clean_reranked": False, "finalist": None, "runs": [],
        }

    def _open(self) -> None:
        d = self.dir
        meta_path = d / "study.json"
        fresh = not (d.exists() and any(d.iterdir()))
        if not fresh:
            if not meta_path.exists():
                raise FileExistsError(f"{d} exists, is not empty and is not an HPO study (existing output is never "
                                      f"overwritten)")
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if old.get("fingerprint") != self.fingerprint:
                mine = json.loads(json.dumps(self.identity, default=_jd))
                diff = sorted(k for k in set(old.get("identity", {})) | set(mine) if old.get("identity", {}).get(k) != mine.get(k))
                raise HPOError(f"{d} holds another study (differs in {diff}); a study is continued only with the same "
                               f"config, space, folds, seeds, study seed, sampler, pruner, objective and device")
            if not self.resume:
                raise FileExistsError(f"study {d} exists; pass resume=True (--skip-existing) to continue it")
            self.metadata = old
        else:
            d.mkdir(parents=True, exist_ok=True)
            self.metadata = self._metadata()
            _atomic_json(meta_path, self.metadata)
        for p in sorted(d.glob("trial_*/trial.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            self.records[int(rec["trial"])] = rec

    def _open_storage(self) -> None:
        journal = getattr(self, "storage_kind", "sqlite") == "journal"
        db = self.dir / ("study.journal" if journal else "study.db")
        if self.records and not db.exists():
            raise HPOIntegrityError(f"{db} is missing although {len(self.records)} trial records exist")
        existed = db.exists()
        if journal:                          # hpo.storage='journal': append-only file log (Optuna JournalStorage)
            from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
            path = str(db.resolve())          # open-file lock: the default symlink lock needs a privilege on Windows
            self.storage = optuna.storages.JournalStorage(JournalFileBackend(path, lock_obj=JournalFileOpenLock(path)))
        else:
            self.storage = optuna.storages.RDBStorage(url="sqlite:///" + db.resolve().as_posix())
        self.study = optuna.create_study(
            storage=self.storage, study_name=self.name, direction="minimize", load_if_exists=existed,
            sampler=_make_sampler(self.sampler_name, _trial_seed(self.study_seed, 0)),
            pruner=_RetryAwarePruner(_make_pruner(self.pruner_name, **self.pruner_args)))
        if not self.study.get_trials(deepcopy=False):
            for e in self.enqueue:
                self.study.enqueue_trial({k: _encode_choice(self.space[k], v) if "choices" in self.space[k] else v
                                          for k, v in e.items()})
        # records and storage must tell the same story
        for t in self.study.get_trials(deepcopy=False):
            rec = self.records.get(t.number)
            if t.state.is_finished() and rec is None:
                raise HPOIntegrityError(f"trial {t.number} is finished in the storage but has no trial.json")
            if rec is not None and t.state == TrialState.RUNNING and not self._is_worker:   # stopped between record and tell
                self._tell(optuna.trial.Trial(self.study, t._trial_id), rec)
        extra = set(self.records) - {t.number for t in self.study.get_trials(deepcopy=False)}
        if extra:
            raise HPOIntegrityError(f"trial records {sorted(extra)} are unknown to the storage")

    def _close_storage(self) -> None:
        if self.storage is not None:
            try:
                self.storage.remove_session()
                self.storage.engine.dispose()
            except Exception:  # noqa: BLE001 - closing must not hide the real error
                pass
        self.storage = self.study = None

    # ---------------------------------------------------------------------------------------------- trial loop
    def run(self) -> Path:
        if self.workers > 1 and not self._is_worker:
            return self._run_parallel()
        self._open()
        with _StudyLock(self.dir) as lock:
            try:
                self._open_storage()
                run_entry = {"started": _now(), "n_trials_target": self.n_target, "pid": os.getpid(),
                             "trials_before": len(self.records), "stale_lock_taken_over": lock.taken_over}
                self.metadata.setdefault("runs", []).append(run_entry)
                _atomic_json(self.dir / "study.json", self.metadata)
                self._write_leaderboard()
                while len(self.records) < self.n_target:
                    trial, resumed = self._next_trial()
                    rec = self._run_trial(trial, resumed)
                    self._finalize(trial, rec)
                run_entry.update(finished=_now(), trials_after=len(self.records))
                _atomic_json(self.dir / "study.json", self.metadata)
                return self._write_leaderboard()
            finally:
                self._close_storage()

    # ---- hpo.workers > 1 (journal storage): one process per worker -----------------------------------------------
    def _run_parallel(self) -> Path:
        """Resume interrupted trials alone (same numbers, same parameters), then ``workers`` spawned processes ask /
        train / tell on the shared journal under an inter-process lock; trial numbers and sampler seeds stay the
        function of the trial number, every shared file is written under a lock, the leaderboard at the end."""
        import multiprocessing as mp
        self._open()
        with _StudyLock(self.dir):
            try:
                self._open_storage()
                running = [t for t in self.study.get_trials(deepcopy=False) if t.state == TrialState.RUNNING]
                for _ in running:
                    trial, resumed = self._next_trial()
                    self._finalize(trial, self._run_trial(trial, resumed))
            finally:
                self._close_storage()
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_hpo_worker, args=(self._init_kwargs, w)) for w in range(self.workers)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        bad = [p.exitcode for p in procs if p.exitcode != 0]
        self._reload_records()
        self._open_storage()
        try:
            with _FileLock(self.dir / "study.json.lock"):
                self.metadata.setdefault("runs", []).append({"finished": _now(), "workers": self.workers,
                                                             "trials_after": len(self.records), "worker_exitcodes": bad})
                _atomic_json(self.dir / "study.json", self.metadata)
            out = self._write_leaderboard()
        finally:
            self._close_storage()
        if bad:
            raise HPOError(f"{len(bad)} HPO worker(s) failed (exit codes {bad}); finished trials are kept")
        return out

    def _run_worker(self) -> None:
        self._open()
        self._open_storage()
        try:
            while True:
                with _FileLock(self.dir / "ask.lock"):
                    trials = self.study.get_trials(deepcopy=False)
                    number = sum(1 for t in trials if t.state != TrialState.WAITING)
                    if number >= self.n_target:
                        return
                    self.study.sampler = _make_sampler(self.sampler_name, _trial_seed(self.study_seed, number))
                    trial = self.study.ask()
                    if trial.number != number:
                        raise HPOIntegrityError(f"trial number {trial.number} != expected {number}")
                    self._reload_records()       # duplicate detection sees the other workers' finished trials
                self._finalize(trial, self._run_trial(trial, False))
        finally:
            self._close_storage()

    def _reload_records(self) -> None:
        for p in sorted(self.dir.glob("trial_*/trial.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            self.records[int(rec["trial"])] = rec

    def _next_trial(self):
        trials = self.study.get_trials(deepcopy=False)
        running = sorted((t for t in trials if t.state == TrialState.RUNNING), key=lambda t: t.number)
        if running:                                              # interrupted trial: same number, same parameters
            ft = running[0]
            self.study.sampler = _make_sampler(self.sampler_name, _trial_seed(self.study_seed, ft.number))
            return optuna.trial.Trial(self.study, ft._trial_id), True
        number = sum(1 for t in trials if t.state != TrialState.WAITING)
        self.study.sampler = _make_sampler(self.sampler_name, _trial_seed(self.study_seed, number))
        trial = self.study.ask()
        if trial.number != number:
            raise HPOIntegrityError(f"trial number {trial.number} != expected {number} (is another process using the study?)")
        return trial, False

    def _new_record(self, number: int, overrides: Mapping, resumed: bool) -> dict:
        return {
            "schema": TRIAL_SCHEMA, "study": self.name, "trial": int(number), "state": None, "reason": None,
            "failure_kind": None, "traceback": None, "objective": self.objective_name, "value": None, "partial_value": None,
            "raw_value": None, "overrides": dict(overrides), "config_hash": None, "n_params": None,
            "peak_vram_bytes": None, "peak_ram_bytes": None, "coverage_err": None, "constraints": None, "cells": [],
            "wall_s": None, "duplicate_of": None, "resource_regime": None, "clean_reranked": False, "pruned_at": None,
            "resumed_trial": bool(resumed), "device": self.device, "started": _now(), "finished": None,
            "family": self.cfg["net"]["family"], "mode": self.cfg["net"]["mode"], "encoder": self.cfg["net"].get("encoder"),
        }

    def _run_trial(self, trial, resumed: bool) -> dict:
        t0 = time.time()
        overrides = sample_overrides(trial, self.space)
        sampled = None
        if self.dense and self.inactive:
            sampled, overrides = overrides, apply_inactive(overrides, self.inactive, self.base_values)
        rec = self._new_record(trial.number, overrides, resumed)
        if self.dense:
            rec.update(sampled_overrides=sampled if sampled is not None else dict(overrides), paired_vs_incumbent=None)
        print(f"[hpo] {self.name} trial {trial.number}{' (continued)' if resumed else ''}: {json.dumps(overrides)}", flush=True)
        CTL.poll("hpo_trial")                # rmf.controls (no-op without): before the trial's first cell
        CTL.emit("hpo_trial", trial=int(trial.number), out_dir=str(self.dir))
        try:
            try:
                cfgs = [cell_config(self.cfg, overrides, fold=f, seed=s, device=self.device) for f, s in self.cells]
                rec["config_hash"] = trial_config_hash(self.cfg, overrides)
            except ConfigError as exc:
                rec.update(state=STATE_INFEASIBLE, reason=f"invalid_config: {exc}")
                return rec
            rec.update(family=cfgs[0]["net"]["family"], mode=cfgs[0]["net"]["mode"], encoder=cfgs[0]["net"].get("encoder"))
            dup = next((r for n, r in sorted(self.records.items())
                        if r["state"] in (STATE_COMPLETE, STATE_INFEASIBLE) and r["overrides"] == rec["overrides"]
                        and r["config_hash"] == rec["config_hash"]), None)
            if dup is not None:                                  # same settings, same cells: the result is the same
                for k in ("state", "reason", "value", "partial_value", "raw_value", "n_params", "peak_vram_bytes",
                          "peak_ram_bytes", "coverage_err", "constraints", "cells", "resource_regime"):
                    rec[k] = copy.deepcopy(dup[k])
                rec["duplicate_of"] = dup["duplicate_of"] if dup["duplicate_of"] is not None else dup["trial"]
                return rec
            self._run_cells(trial, rec, cfgs)
        except optuna.TrialPruned as exc:
            rec.update(state=STATE_PRUNED, reason=str(exc))
        except (trainer.SealViolation, DeviceError, HPOIntegrityError):
            raise                                                # the study itself is wrong: stop, do not burn the budget
        except CTL.TrainingStopped:
            raise                                                # rmf.controls: a stop, not a failure (the trial stays open)
        except Exception as exc:  # noqa: BLE001 - recorded, the study continues
            rec.update(state=STATE_FAILED, failure_kind=_failure_kind(exc), reason=f"{type(exc).__name__}: {exc}",
                       traceback=traceback.format_exc())
            for c in rec["cells"]:
                if c["state"] == "running":
                    c["state"] = "failed"
        finally:
            # wall time = this invocation + the recorded time of cells finished by an earlier invocation of this trial
            earlier = 0.0 if rec["duplicate_of"] is not None else sum(
                float(c.get("wall_s") or 0.0) for c in rec["cells"] if c["state"] == "complete" and c.get("reused"))
            rec["wall_s"] = (time.time() - t0) + earlier
            rec["finished"] = _now()
            if rec["resource_regime"] is None:                   # (a duplicate carries the regime of its original)
                rec["resource_regime"] = ("checkpoint_resumed" if any(c.get("resumed") for c in rec["cells"])
                                          else "uninterrupted")
        return rec

    @staticmethod
    def _discard_oom_history(trial, cell, epoch_scores):
        # Optuna keeps the first report at a step forever. This includes
        # successive-halving rungs even when no retry fits in memory.
        if stale := epoch_scores.pop(cell["key"], None):
            trial.set_user_attr("rmf_pruning_invalidated", True)
            trial.set_user_attr("rmf_epoch_scores", epoch_scores)
            cell.setdefault("failed_epoch_scores", []).append(stale)

    def _run_cells(self, trial, rec: dict, cfgs: Sequence[dict]) -> None:
        tdir = self.dir / f"trial_{trial.number}"
        epoch_scores: dict[str, dict[str, float]] = dict(trial.user_attrs.get("rmf_epoch_scores") or {})
        keys = [f"{f.name}/s{s}" for f, s in self.cells]
        rec["cells"] = [{"key": k, "fold": f.name, "seed": int(s), "state": "not_run", "config_hash": config_hash(c),
                         "run_dir": f"trial_{trial.number}/{f.name}/s{s}"}
                        for k, (f, s), c in zip(keys, self.cells, cfgs)]
        for ci, ((fold, seed), cfg, cell) in enumerate(zip(self.cells, cfgs, rec["cells"])):
            run_dir = tdir / fold.name / f"s{seed}"
            action, rep = self._prepare_run_dir(run_dir, cfg)
            cell.update(state="running", reused=(action == "reuse"), resumed=(action == "resume"))
            t_cell = time.time()
            if action != "reuse":
                length = int(cfg["train"]["max_epochs"]) + int(cfg["train"].get("stage_a_epochs", 0))
                hook = self._epoch_hook(trial, rec, ci, keys, length, epoch_scores)
                hooks = {"epoch_end": hook}
                if self.dense:
                    hooks["selection_rows"] = self._dense_hook(run_dir)
                meta_c = {**self.meta, "fold": fold.name, "study": self.name, "trial": trial.number, "kind": "hpo"}
                try:
                    last = None
                    try:
                        rep = self.train_fn(cfg, run_dir, device=self.device, resume=(action == "resume"),
                                            weights=self.wts, meta=meta_c, hooks=hooks)
                    except Exception as exc:       # OOM ladder: smaller batch, more accumulation, fresh sibling dir
                        if _failure_kind(exc) != "out_of_memory":
                            raise
                        # Leave the handler before collecting. The exception's traceback owns
                        # the failed fit's frames (including its model and training tensors).
                        rep, last = None, str(exc)
                    if last is not None:
                        self._discard_oom_history(trial, cell, epoch_scores)
                        for step in range(1, self.max_resource_retries + 1):
                            c2 = oom_ladder_config(cfg, step, self.device)
                            if c2 is None:
                                break
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            rd2 = run_dir.with_name(run_dir.name + f"_oom{step}")
                            a2, rep = self._prepare_run_dir(rd2, c2)
                            cell.setdefault("oom_retries", []).append(
                                {"step": step, "batch": c2["data"]["batch"], "accum_steps": c2["train"]["accum_steps"],
                                 "run_dir": str(rd2.relative_to(self.dir)) if rd2.is_relative_to(self.dir) else str(rd2)})
                            if a2 == "reuse":
                                break
                            if self.dense:
                                hooks["selection_rows"] = self._dense_hook(rd2)
                            try:
                                rep = self.train_fn(c2, rd2, device=self.device, resume=(a2 == "resume"),
                                                    weights=self.wts, meta=meta_c, hooks=hooks)
                                break
                            except Exception as exc2:
                                if _failure_kind(exc2) != "out_of_memory":
                                    raise
                                rep, last = None, str(exc2)
                            self._discard_oom_history(trial, cell, epoch_scores)
                        if rep is None:          # every rung ran out of memory: a pruned trial, not a failure
                            cell["state"], cell["reason"] = "pruned", PRUNED_OOM
                            raise optuna.TrialPruned(f"{PRUNED_OOM}: {last}")
                        run_dir, cfg, action = rd2, c2, a2
                        cell.update(run_dir=run_dir.relative_to(self.dir).as_posix(), config_hash=config_hash(cfg),
                                    reused=(action == "reuse"), resumed=(action == "resume"))
                except optuna.TrialPruned:
                    cell["state"] = "pruned"
                    raise
                finally:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                if not isinstance(rep, Mapping) or rep.get("interrupted"):
                    raise HPOError(f"training of {cell['key']} returned no report")
            loaded = (rep.get("anchors") or {}).get("max_available_loaded")
            if loaded is None or int(loaded) >= iso_to_ns(fold.validation_end):
                raise HPOIntegrityError(f"trial {trial.number} {cell['key']}: data at/after the selection end "
                                        f"{fold.validation_end} was loaded (max_available_loaded={loaded})")
            score = float(self.objective_fn(rep, run_dir))
            if not math.isfinite(score):
                raise FloatingPointError(f"non-finite objective for {cell['key']}")
            hist = rep.get("history") or []
            if hist:
                epoch_scores[cell["key"]] = {str(h["epoch"]): _pruning_score(h, self.varying_brier) for h in hist}
                if trial.user_attrs.get("rmf_pruning_invalidated"):
                    trial.set_user_attr("rmf_epoch_scores", epoch_scores)
            sel = rep.get("selection") or {}
            cell.update(
                state="complete", score=score, raw_score=sel.get("raw_score"), best_epoch=rep.get("best_epoch"),
                epochs_run=rep.get("epochs_run"), n_params=rep.get("n_params"), peak_vram_bytes=rep.get("peak_vram_bytes"),
                peak_ram_bytes=rep.get("peak_ram_bytes"), coverage_err=coverage_error_from_report(rep),
                data_version=rep.get("data_version"), model_id=rep.get("model_id"),
                wall_s=(rep.get("timings") or {}).get("wall_s") if action == "reuse" else time.time() - t_cell,
                n_selection_anchors=(rep.get("anchors") or {}).get("selection"), max_available_loaded=int(loaded),
                validation_end_ns=iso_to_ns(fold.validation_end))
            if self.dense:               # the per-(day, cell) sums of the dense pass (None: the training gave no rows)
                cell["dense"] = DENSE_FILE if (run_dir / DENSE_FILE).exists() else None
            if action != "reuse":
                self._log_cell(trial.number, rec, cell, cfg, sel)
            done = [c for c in rec["cells"] if c["state"] == "complete"]

            def _max(key):
                vals = [c[key] for c in done if c.get(key) is not None]
                return max(vals) if vals else None

            rec.update(n_params=_max("n_params"), peak_vram_bytes=_max("peak_vram_bytes"),
                       peak_ram_bytes=_max("peak_ram_bytes"), coverage_err=_max("coverage_err"),
                       partial_value=float(np.mean([c["score"] for c in done])))
            rec["constraints"] = evaluate_constraints(self.constraints, n_params=rec["n_params"],
                                                      peak_vram_bytes=rec["peak_vram_bytes"],
                                                      coverage_err=rec["coverage_err"])
            if not rec["constraints"]["feasible"]:                # cannot win any more: the remaining cells are not trained
                rec.update(state=STATE_INFEASIBLE,
                           reason="constraint: " + ", ".join(
                               f"{n} (measured {rec['constraints']['measured'][n]} > limit {rec['constraints']['limits'][n]})"
                               for n in rec["constraints"]["violated"]))
                break
        done = [c for c in rec["cells"] if c["state"] == "complete"]
        if len(done) == len(rec["cells"]):
            rec["value"] = float(np.mean([c["score"] for c in done]))
            raws = [c["raw_score"] for c in done]
            rec["raw_value"] = float(np.mean(raws)) if all(r is not None for r in raws) else None
            if rec["state"] is None:
                rec["state"] = STATE_COMPLETE

    def _prepare_run_dir(self, run_dir: Path, cfg: Mapping):
        """reuse a finished run / resume a checkpointed one / start fresh (an unusable leftover is moved aside)."""
        tj = run_dir / "training.json"
        if tj.exists():
            rep = json.loads(tj.read_text(encoding="utf-8"))
            if rep.get("config_hash") != config_hash(cfg):
                raise HPOIntegrityError(f"{run_dir} holds a finished run of another config (never overwritten)")
            return "reuse", rep
        if run_dir.exists() and any(run_dir.iterdir()):
            if (run_dir / "last.pt").exists() and (run_dir / "config.json").exists():
                return "resume", None
            aside = run_dir.with_name(run_dir.name + f".incomplete-{int(time.time())}")
            n = 0
            while aside.exists():
                n += 1
                aside = run_dir.with_name(run_dir.name + f".incomplete-{int(time.time())}-{n}")
            shutil.move(str(run_dir), str(aside))
        return "fresh", None

    def _dense_hook(self, run_dir: Path):
        """Trainer hook ``selection_rows``: the rows of the dense selection pass at the selected weights ->
        ``dense_selection.json`` in the cell's run directory (written before ``training.json``, replaced atomically)."""
        def hook(rows) -> None:
            table = dense_table(rows, self.wts, self.panel["name"])
            if table is not None:
                Path(run_dir).mkdir(parents=True, exist_ok=True)
                _atomic_json(Path(run_dir) / DENSE_FILE, table)

        return hook

    def _tables(self, rec: Mapping) -> dict | None:
        return trial_tables(self.dir, rec)

    def _one_se(self, records: Sequence[Mapping]) -> dict | None:
        return one_se_selection(records, self._tables, space=self.space, base=self.base_values,
                                block_days=self.block_days, se_mult=self.se_mult)

    def _epoch_hook(self, trial, rec: dict, ci: int, keys: Sequence[str], max_epochs: int, epoch_scores: dict):
        key, last_cell = keys[ci], ci == len(keys) - 1

        def hook(epoch: int, entry: Mapping) -> None:
            epoch_scores.setdefault(key, {})[str(int(epoch))] = _pruning_score(entry, self.varying_brier)
            if trial.user_attrs.get("rmf_pruning_invalidated"):
                trial.set_user_attr("rmf_epoch_scores", epoch_scores)
                return
            value = float(np.mean([min(epoch_scores[k].values()) for k in keys[:ci + 1] if epoch_scores.get(k)]))
            step = ci * self.epoch_bound + int(epoch) - 1
            trial.report(value, step)
            trial.set_user_attr("rmf_epoch_scores", epoch_scores)
            if self.pruner_name == "none" or (last_cell and int(epoch) >= max_epochs):
                return                                            # nothing left to save by pruning the very last epoch
            if trial.should_prune():
                rec["pruned_at"] = {"cell": key, "epoch": int(epoch), "step": step, "value": value}
                raise optuna.TrialPruned(f"pruned by {self.pruner_name} at {key} epoch {int(epoch)} "
                                         f"(intermediate value {value:.6g})")

        return hook

    # ------------------------------------------------------------------------------------------------ records
    def _log_cell(self, number: int, rec: Mapping, cell: Mapping, cfg: Mapping, sel: Mapping) -> None:
        _append_jsonl(self.trials_path, {
            "system": self.meta.get("system") or f"{cfg['net']['family']}-{cfg['net']['mode']}",
            "family": cfg["net"]["family"], "mode": cfg["net"]["mode"], "encoder": cfg["net"].get("encoder"),
            "panel": self.panel["name"], "fold": cell["fold"], "seed": cell["seed"], "config_hash": cell["config_hash"],
            "data_version": cell.get("data_version"), "selection_score": cell["score"],
            "components": sel.get("per_dh_calibrated"), "wall_s": cell.get("wall_s"), "device": self.device,
            "peak_vram": cell.get("peak_vram_bytes"), "model_id": cell.get("model_id"), "kind": "hpo",
            "study": self.name, "trial": int(number), "objective": self.objective_name, "overrides": rec["overrides"]})

    def _tell(self, trial, rec: Mapping) -> None:
        trial.set_user_attr("rmf_state", rec["state"])
        if rec["reason"]:
            trial.set_user_attr("rmf_reason", str(rec["reason"])[:1000])
        con = rec.get("constraints")
        if con is not None:                                       # > 0 = violated; only constraints that were evaluated
            known = trial.constraints
            for k in CONSTRAINT_KEYS:
                if con["violations"][k] is not None and k not in known:
                    trial.set_constraint(k, float(con["violations"][k]))
        told = rec["value"] if rec["value"] is not None else rec.get("partial_value")
        if rec["state"] == STATE_COMPLETE or (rec["state"] == STATE_INFEASIBLE and told is not None):
            self.study.tell(trial.number, float(told))            # infeasible: the sampler sees the constraint violation
        elif rec["state"] == STATE_PRUNED and not trial.user_attrs.get("rmf_pruning_invalidated"):
            self.study.tell(trial.number, state=TrialState.PRUNED)
        else:
            # Keep PRUNED_OOM in the RMF report. TPE uses the last intermediate
            # of a PRUNED fit, so a failed run with stale reports must be FAIL here.
            self.study.tell(trial.number, state=TrialState.FAIL)

    def _finalize(self, trial, rec: dict) -> None:
        tdir = self.dir / f"trial_{rec['trial']}"
        tdir.mkdir(parents=True, exist_ok=True)
        path = tdir / "trial.json"
        if path.exists():
            raise HPOIntegrityError(f"{path} exists (a finished trial is never rewritten)")
        if self.dense and rec["state"] == STATE_COMPLETE:        # paired difference to the best complete trial before it
            order = ranked(list(self.records.values()))
            if order:
                st = paired_trials(self._tables(rec), self._tables(order[0]), self.block_days)
                st.pop("folds", None)
                rec["paired_vs_incumbent"] = {"incumbent_trial": int(order[0]["trial"]), "incumbent_value": order[0]["value"], **st}
        _atomic_json(path, rec)
        self.records[int(rec["trial"])] = rec
        _append_jsonl(self.trials_path, {
            "system": self.meta.get("system") or f"{rec['family']}-{rec['mode']}", "family": rec["family"],
            "mode": rec["mode"], "encoder": rec["encoder"], "panel": self.panel["name"], "fold": None, "seed": None,
            "config_hash": rec["config_hash"], "data_version": None, "selection_score": rec["value"],
            "components": {c["key"]: c.get("score") for c in rec["cells"]}, "wall_s": rec["wall_s"], "device": self.device,
            "peak_vram": rec["peak_vram_bytes"], "model_id": None, "kind": "hpo_trial", "study": self.name,
            "trial": rec["trial"], "state": rec["state"], "reason": rec["reason"], "objective": self.objective_name,
            "overrides": rec["overrides"], "n_params": rec["n_params"], "duplicate_of": rec["duplicate_of"]})
        self._tell(trial, rec)
        val = "-" if rec["value"] is None else f"{rec['value']:.6f}"
        print(f"[hpo] {self.name} trial {rec['trial']} {rec['state']} {self.objective_name}={val}"
              f"{'' if not rec['reason'] else ' (' + str(rec['reason'])[:200] + ')'} [{len(self.records)}/{self.n_target}]",
              flush=True)
        self._write_leaderboard()

    def _write_leaderboard(self) -> Path:
        if self.workers > 1:                 # other processes' trials too, written under the lock
            with _FileLock(self.dir / "leaderboard.lock"):
                self._reload_records()
                return self._write_leaderboard_unlocked()
        return self._write_leaderboard_unlocked()

    def _write_leaderboard_unlocked(self) -> Path:
        recs = list(self.records.values())
        extra = None
        if self.dense:
            extra = {"one_se_rule": self._one_se(recs), "not_implemented": DENSE_NOT_IMPLEMENTED}
        return write_leaderboard(self.dir, recs, objective=self.objective_name, n_trials_target=self.n_target,
                                 constraints=self.constraints, study=self.name, extra=extra)

    # ------------------------------------------------------------------------------------------- clean re-rank
    def rerank(self, rerank_seeds: Sequence[int], top_k: int = RERANK_TOP_K, outer: Mapping | None = None) -> dict:
        """Design 3.12 "the top three are re-run clean (new seeds) before one is frozen": the trials of
        :data:`RERANK_SET_RULE` (the ``top_k`` best complete trials, the study's one-standard-error winner and the release
        core control) are re-trained on every fold with ``rerank_seeds`` (none of the study's seeds) into
        ``rerank/trial_<n>/<fold>/s<seed>`` (a core control no trial was: ``rerank/core/...``), the one-standard-error
        rule is applied to the clean runs and the result is written to ``rerank.json`` (never overwritten; an
        interrupted re-rank continues: finished cells are reused).

        ``outer`` (default None = the clean runs are scored on their fold's selection slice, as the study):
        ``{fold name: (start, end)}`` -- a later confirmation window per fold (tz-aware ISO or UTC ns), at/after the fold's
        selection end.  The clean runs still select their epoch on the fold's selection slice (the inner slice); each is
        then scored, unchanged, on the dense rows of its outer window (:func:`outer_table`, ``outer_selection.json``), and
        the rule is applied to those scores.  :func:`inner_outer_folds` cuts a selection slice into the two."""
        if not self.dense:
            raise HPOError(f"the clean re-rank exists for the objective {OBJECTIVE_DENSE} only")
        seeds = [int(x) for x in rerank_seeds]
        if not seeds or len(set(seeds)) != len(seeds) or set(seeds) & set(self.seeds):
            raise HPOError(f"re-rank seeds must be distinct and NEW (none of the study's seeds {self.seeds}), got {seeds}")
        if int(top_k) < 1:
            raise HPOError("top_k must be >= 1")
        windows = self._outer_windows(outer)
        if not (self.dir / "study.json").exists():
            raise HPOError(f"{self.dir} holds no study to re-rank")
        self.resume = True
        self._open()
        out_path = self.dir / RERANK_FILE
        confirmation = ({"slice": "selection", "windows": None} if windows is None else
                        {"slice": "outer", "windows": {f: [_iso_ns(a), _iso_ns(b)] for f, (a, b) in windows.items()}})
        if out_path.exists():
            old = json.loads(out_path.read_text(encoding="utf-8"))
            _check_outer_rule(old)
            if (old.get("fingerprint") == self.fingerprint
                    and old.get("study_trial_count") == len(self.records) == self.n_target
                    and (old.get("rerank_set") or {}).get("rule") == RERANK_SET_RULE
                    and "core_control" in old
                    and old.get("seeds") == seeds and old.get("top_k") == int(top_k)
                    and (old.get("confirmation") or {}).get("windows") == confirmation["windows"]):
                return old
            raise FileExistsError(f"{out_path} exists (a clean re-rank is never overwritten)")
        if len(self.records) < self.n_target:
            raise HPOError(f"the study is not complete ({len(self.records)} of {self.n_target} trials): finish the search "
                           "before the clean re-rank")
        recs = list(self.records.values())
        order = ranked(recs)
        if not order:
            raise HPOError("the study has no complete trial to re-rank")
        study_rule = self._one_se(recs)
        control_ov = apply_inactive({k: copy.deepcopy(self.base_values[k]) for k in sorted(self.space)}, self.inactive,
                                    self.base_values)
        control_hash = trial_config_hash(self.cfg, control_ov)
        chosen = rerank_set(recs, top_k=int(top_k), one_se_winner=None if study_rule is None else study_rule["winner_trial"],
                            control_hash=control_hash)
        ctrl_rec = next((r for r in recs if r.get("config_hash") == control_hash), None)
        core = {"overrides": control_ov, "config_hash": control_hash,
                "study_trial": None if ctrl_rec is None else int(ctrl_rec["trial"]),
                "included": any("core_control" in why for _, why in chosen),
                "note": None if ctrl_rec is None or ctrl_rec["state"] == STATE_COMPLETE else
                f"left out: its study trial {ctrl_rec['trial']} ended {ctrl_rec['state']}"}
        tables_file = DENSE_FILE if windows is None else OUTER_FILE
        with _StudyLock(self.dir):
            clean = []
            for src, why in chosen:
                n = CONTROL_TRIAL if src is None else int(src["trial"])
                ov = control_ov if src is None else src["overrides"]
                tag = CONTROL_DIR if src is None else f"trial_{n}"
                cells = []
                for fold in self.folds:
                    for seed in seeds:
                        cells.append(self._rerank_cell(n, ov, tag, fold, seed, windows))
                nps = [c["n_params"] for c in cells if c["n_params"] is not None]
                vram = [c["peak_vram_bytes"] for c in cells if c.get("peak_vram_bytes") is not None]
                rec = {"trial": n, "state": STATE_COMPLETE, "value": float(np.mean([c["score"] for c in cells])),
                       "study_value": None if src is None else src["value"], "overrides": ov,
                       "config_hash": control_hash if src is None else src["config_hash"],
                       "n_params": max(nps) if nps else (None if src is None else src.get("n_params")), "cells": cells,
                       "reasons": list(why), "core_control": "core_control" in why}
                rec["coverage_err"] = max((c["coverage_err"] for c in cells if c.get("coverage_err") is not None),
                                          default=None)
                con = evaluate_constraints(self.constraints, n_params=rec["n_params"],
                                           peak_vram_bytes=max(vram) if vram else None,
                                           coverage_err=rec["coverage_err"])
                rec["constraints"] = con
                if not con["feasible"]:                 # (only with constraints given: none by default)
                    rec["state"] = STATE_INFEASIBLE
                clean.append(rec)
            sel = one_se_selection(clean, lambda r: trial_tables(self.dir, r, tables_file), space=self.space,
                                   base=self.base_values, block_days=self.block_days, se_mult=self.se_mult)
            if sel is None:
                raise HPOError("no clean re-run is feasible under the study's constraints: no finalist")
            win = next(c for c in clean if c["trial"] == sel["winner_trial"])
            result = {
                "schema": RERANK_SCHEMA, "kind": "rerank_clean", "study": self.name, "created": _now(),
                **({"outer_rule": OUTER_RULE} if windows and len(windows) > 1 else {}),
                "fingerprint": self.fingerprint, "objective": self.objective_name, "study_seeds": self.seeds, "seeds": seeds,
                "top_k": int(top_k), "study_trial_count": len(self.records), "study_ranking": [int(r["trial"]) for r in order[:int(top_k)]],
                "rerank_set": {"rule": RERANK_SET_RULE, "trials": [c["trial"] for c in clean],
                               "reasons": {str(c["trial"]): c["reasons"] for c in clean},
                               "study_one_se_winner": None if study_rule is None else study_rule["winner_trial"]},
                "core_control": core, "confirmation": confirmation,
                "candidates_tried": {**candidates_tried(recs), "re_ranked": len(clean)},
                "trials": clean, "one_se_rule": sel,
                "finalist": {"label": "finalist of the study: the simplest of the clean re-runs within one standard error of "
                                      "the best clean re-run (development folds, "
                                      + ("selection slices only" if windows is None else
                                         "epochs selected on the inner selection slices, scored on the outer windows")
                                      + "; not an evaluation)",
                             "trial": win["trial"], self.objective_name: win["value"], "study_value": win["study_value"],
                             "overrides": win["overrides"], "config_hash": win["config_hash"], "n_params": win["n_params"],
                             "core_control": win["core_control"], "confirmation": confirmation["slice"],
                             "clean_reranked": True},
                "clean_reranked": True,
            }
            _atomic_json(out_path, result)
            return json.loads(out_path.read_text(encoding="utf-8"))

    def _outer_windows(self, outer: Mapping | None) -> dict | None:
        """``{fold: (start_ns, end_ns)}`` of the outer confirmation windows, checked: one per fold, starting at/after the
        fold's selection end, non-empty, not beyond the seal of the study's policy."""
        if outer is None:
            return None
        names = [f.name for f in self.folds]
        if sorted(outer) != sorted(names):
            raise HPOError(f"outer windows must be given for exactly the study's folds {names}, got {sorted(outer)}")
        policy = SealPolicy.from_config(self.cfg)
        seal = policy.seal_ns_for(self.panel["bar_seconds"])
        out = {}
        for f in self.folds:
            a, b = (int(x) if isinstance(x, (int, np.integer)) else iso_to_ns(str(x)) for x in outer[f.name])
            if a < iso_to_ns(f.validation_end) or b <= a:
                raise HPOError(f"outer window of {f.name}: it must start at/after the selection end {f.validation_end} and "
                               f"be non-empty, got [{_iso_ns(a)}, {_iso_ns(b)})")
            if policy.enforced and b > seal:
                raise trainer.SealViolation(f"fold {f.name}: the outer window end {_iso_ns(b)} is beyond the seal")
            out[f.name] = (a, b)
        # A common shortlist has used every inner slice, not just this fold's.
        if min(a for a, _ in out.values()) < max(iso_to_ns(f.validation_end) for f in self.folds):
            raise HPOError("outer windows must start after all folds' inner selection periods")
        return out

    def _rerank_cell(self, n: int, overrides: Mapping, tag: str, fold: FoldSplit, seed: int, windows) -> dict:
        """One clean re-run (train or reuse) and its score: the dense selection table, or the outer-window table."""
        cfg = cell_config(self.cfg, overrides, fold=fold, seed=seed, device=self.device)
        rel = f"{RERANK_DIR}/{tag}/{fold.name}/s{seed}"
        run_dir = self.dir / rel
        action, rep = self._prepare_run_dir(run_dir, cfg)
        t0 = time.time()
        if action != "reuse":
            try:
                rep = self.train_fn(cfg, run_dir, device=self.device, resume=(action == "resume"), weights=self.wts,
                                    meta={**self.meta, "fold": fold.name, "study": self.name, "trial": n,
                                          "kind": "rerank_clean"},
                                    hooks={"epoch_end": lambda epoch, entry: None,
                                           "selection_rows": self._dense_hook(run_dir)})
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if not isinstance(rep, Mapping) or rep.get("interrupted"):
                raise HPOError(f"re-rank training of trial {n} {fold.name}/s{seed} returned no report")
        loaded = (rep.get("anchors") or {}).get("max_available_loaded")
        if loaded is None or int(loaded) >= iso_to_ns(fold.validation_end):
            raise HPOIntegrityError(f"re-rank trial {n} {fold.name}/s{seed}: data at/after the selection end "
                                    f"{fold.validation_end} was loaded (max_available_loaded={loaded})")
        outer_info = None
        if windows is None:
            score = float(self.objective_fn(rep, run_dir))
        else:
            a, b = windows[fold.name]
            path = run_dir / OUTER_FILE
            table = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            if table is None or table.get("window") != [int(a), int(b)] or table.get("model_id") != rep.get("model_id"):
                table = outer_table(run_dir, a, b, device=self.device, weights=self.wts)
                if table is None:
                    raise HPOError(f"re-rank trial {n} {fold.name}/s{seed}: no scored row in the outer window "
                                   f"[{_iso_ns(a)}, {_iso_ns(b)})")
                _atomic_json(path, table)
            score = float(table["score"])
            outer_info = {"window": [_iso_ns(a), _iso_ns(b)], "rows": table["rows"],
                          "max_available_loaded": table["max_available_loaded"], "selection_score": rep.get(
                              "selection", {}).get("raw_score")}
        if not math.isfinite(score):
            raise FloatingPointError(f"non-finite objective in the re-rank of trial {n} {fold.name}/s{seed}")
        cell = {"key": f"{fold.name}/s{seed}", "fold": fold.name, "seed": int(seed), "state": "complete",
                "score": score, "run_dir": rel, "config_hash": config_hash(cfg),
                "coverage_err": coverage_error_from_report(rep),
                "best_epoch": rep.get("best_epoch"), "n_params": rep.get("n_params"),
                "peak_vram_bytes": rep.get("peak_vram_bytes"), "model_id": rep.get("model_id"), "reused": action == "reuse",
                "dense": DENSE_FILE if (run_dir / DENSE_FILE).exists() else None, "wall_s": time.time() - t0}
        if outer_info is not None:
            cell["outer"] = outer_info
        if action != "reuse":
            _append_jsonl(self.trials_path, {
                "system": self.meta.get("system") or f"{cfg['net']['family']}-{cfg['net']['mode']}",
                "family": cfg["net"]["family"], "mode": cfg["net"]["mode"], "panel": self.panel["name"],
                "fold": fold.name, "seed": int(seed), "config_hash": cell["config_hash"],
                "selection_score": score, "device": self.device, "model_id": cell["model_id"],
                "kind": "rerank_clean", "study": self.name, "trial": n, "objective": self.objective_name,
                "overrides": dict(overrides)})
        return cell

# =================================================================================================
# leaderboard
# =================================================================================================
def ranked(records: Sequence[Mapping]) -> list[dict]:
    """Complete (feasible) trials in §18 order; everything else can never win and is not ranked."""
    return sorted((r for r in records if r["state"] == STATE_COMPLETE and r["value"] is not None), key=rank_key)


def write_leaderboard(study_dir, records: Sequence[Mapping], *, objective: str, n_trials_target: int | None = None,
                      constraints: Mapping | None = None, study: str | None = None, extra: Mapping | None = None) -> Path:
    """Write ``leaderboard.parquet`` (one row per trial: ranked trials first, then the others by number) and the
    ``leaderboard.json`` summary; both are replaced atomically.  ``extra``: entries added to (or replacing entries of)
    the summary (the ``sel_dense_forward`` objective: ``one_se_rule``, its own ``not_implemented`` list)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    d = Path(study_dir)
    order = ranked(records)
    rank = {r["trial"]: i + 1 for i, r in enumerate(order)}
    rows = order + sorted((r for r in records if r["trial"] not in rank), key=lambda r: r["trial"])
    schema = pa.schema([
        ("trial", pa.int64()), ("state", pa.string()), ("rank", pa.int64()), ("feasible", pa.bool_()),
        ("objective", pa.string()), (objective, pa.float64()), ("selection.raw_score", pa.float64()),
        ("reason", pa.string()), ("failure_kind", pa.string()), ("overrides", pa.string()), ("config_hash", pa.string()),
        ("n_params", pa.int64()), ("peak_vram_bytes", pa.int64()), ("peak_ram_bytes", pa.int64()),
        ("coverage_err", pa.float64()), ("constraints", pa.string()), ("cell_keys", pa.list_(pa.string())),
        ("cell_states", pa.list_(pa.string())), ("cell_scores", pa.list_(pa.float64())),
        ("best_epochs", pa.list_(pa.int64())), ("epochs_run", pa.list_(pa.int64())), ("n_cells", pa.int64()),
        ("n_cells_done", pa.int64()), ("cells", pa.string()), ("wall_s", pa.float64()), ("duplicate_of", pa.int64()),
        ("resource_regime", pa.string()), ("clean_reranked", pa.bool_()), ("pruned_at", pa.string()),
        ("resumed_trial", pa.bool_()), ("device", pa.string()), ("started", pa.string()), ("finished", pa.string()),
    ])

    def col(fn):
        return [fn(r) for r in rows]

    def cells(r, key):
        return [c.get(key) for c in r["cells"]]

    data = {
        "trial": col(lambda r: int(r["trial"])), "state": col(lambda r: r["state"]), "rank": col(lambda r: rank.get(r["trial"])),
        "feasible": col(lambda r: r["state"] == STATE_COMPLETE), "objective": col(lambda r: r["objective"]),
        objective: col(lambda r: r["value"]), "selection.raw_score": col(lambda r: r["raw_value"]),
        "reason": col(lambda r: r["reason"]), "failure_kind": col(lambda r: r["failure_kind"]),
        "overrides": col(lambda r: json.dumps(r["overrides"], sort_keys=True)), "config_hash": col(lambda r: r["config_hash"]),
        "n_params": col(lambda r: r["n_params"]), "peak_vram_bytes": col(lambda r: r["peak_vram_bytes"]),
        "peak_ram_bytes": col(lambda r: r["peak_ram_bytes"]), "coverage_err": col(lambda r: r["coverage_err"]),
        "constraints": col(lambda r: None if r["constraints"] is None else json.dumps(r["constraints"], sort_keys=True)),
        "cell_keys": col(lambda r: cells(r, "key")), "cell_states": col(lambda r: cells(r, "state")),
        "cell_scores": col(lambda r: cells(r, "score")), "best_epochs": col(lambda r: cells(r, "best_epoch")),
        "epochs_run": col(lambda r: cells(r, "epochs_run")), "n_cells": col(lambda r: len(r["cells"])),
        "n_cells_done": col(lambda r: sum(c["state"] == "complete" for c in r["cells"])),
        "cells": col(lambda r: json.dumps(r["cells"], sort_keys=True, default=_jd)), "wall_s": col(lambda r: r["wall_s"]),
        "duplicate_of": col(lambda r: r["duplicate_of"]), "resource_regime": col(lambda r: r["resource_regime"]),
        "clean_reranked": col(lambda r: bool(r["clean_reranked"])),
        "pruned_at": col(lambda r: None if r["pruned_at"] is None else json.dumps(r["pruned_at"], sort_keys=True)),
        "resumed_trial": col(lambda r: bool(r["resumed_trial"])), "device": col(lambda r: r["device"]),
        "started": col(lambda r: r["started"]), "finished": col(lambda r: r["finished"]),
    }
    table = pa.table({name: pa.array(data[name], type=schema.field(name).type) for name in schema.names}, schema=schema)
    out = d / "leaderboard.parquet"
    tmp = out.with_name(out.name + ".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, out)

    counts = {s: sum(r["state"] == s for r in records) for s in FINAL_STATES}
    anchors: dict[str, set] = {}
    for r in records:
        for c in r["cells"]:
            if c["state"] == "complete" and c.get("n_selection_anchors") is not None:
                anchors.setdefault(c["key"], set()).add(int(c["n_selection_anchors"]))
    best = order[0] if order else None
    not_eval = sorted({k for r in records if r["constraints"] for k, v in r["constraints"]["evaluated"].items() if not v})
    summary = {
        "schema": LEADERBOARD_SCHEMA, "study": study or d.name, "updated": _now(), "leaderboard": out.name,
        "objective": {"name": objective, "direction": "minimize", "aggregation": "mean over the (fold, seed) cells",
                      "is_sel_score_forward": objective == OBJECTIVE_FORWARD},
        "tie_break": TIE_BREAK, "n_trials_target": n_trials_target,
        "counts": {"total": len(records), **counts, "duplicates": sum(r["duplicate_of"] is not None for r in records)},
        "study_complete": None if n_trials_target is None else len(records) >= int(n_trials_target),
        "ranking": [r["trial"] for r in order],
        "best_feasible_trial": None if best is None else {
            "label": BEST_LABEL, "trial": best["trial"], objective: best["value"], "selection.raw_score": best["raw_value"],
            "overrides": best["overrides"], "config_hash": best["config_hash"], "n_params": best["n_params"],
            "peak_vram_bytes": best["peak_vram_bytes"], "cell_scores": {c["key"]: c.get("score") for c in best["cells"]},
            "best_epochs": {c["key"]: c.get("best_epoch") for c in best["cells"]}, "resource_regime": best["resource_regime"],
            "clean_reranked": False},
        "finalist": None, "clean_reranked": False,
        "constraints": {"limits": dict(constraints or {}), "not_evaluated_in_some_trial": not_eval},
        "selection_anchor_counts": {k: sorted(v) for k, v in sorted(anchors.items())},
        "selection_set_consistent": all(len(v) == 1 for v in anchors.values()) if anchors else None,
        "candidates_tried": candidates_tried(records),
        "not_implemented": NOT_IMPLEMENTED,
    }
    summary.update(extra or {})
    _atomic_json(d / "leaderboard.json", summary)
    return out


def load_records(study_dir) -> list[dict]:
    """Every finished trial record of a study directory, by trial number."""
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in Path(study_dir).glob("trial_*/trial.json")]
    return sorted(recs, key=lambda r: r["trial"])


def top_k_register(study_dir, registry_dir, k: int, *, variant: str | None = None, actor: str = "hpo") -> list[dict]:
    """Register the artifacts of the ``k`` best feasible trials (§18 order) as registry CANDIDATES.

    Every cell artifact (``cells[].run_dir/model.rmf``) of a ranked trial is registered once; nothing is promoted and
    the entries say they are not clean-reranked. Returns the registry entries in rank order."""
    from .registry import Registry
    if int(k) < 1:
        raise HPOError(f"top_k_register: k must be >= 1, got {k}")
    reg, out = Registry(registry_dir), []
    for rank, rec in enumerate(ranked(load_records(study_dir))[:int(k)], 1):
        for cell in rec.get("cells") or ():
            path = Path(study_dir) / cell["run_dir"] / "model.rmf"
            if path.is_file():
                out.append(reg.register(path, variant=variant, actor=actor,
                                        note=f"hpo trial {rec['trial']} rank {rank} (not clean-reranked)"))
    return out


def best_feasible_trial(study_dir) -> dict | None:
    """Record of the best complete trial (§18 order), or None.  It is NOT a finalist: nothing was clean-reranked."""
    order = ranked(load_records(study_dir))
    return order[0] if order else None


OUTER_RULE = "all_inner_before_outer_joint_calendar_v1"


def _check_outer_rule(record):
    windows = (record.get("confirmation") or {}).get("windows")
    if windows and len(windows) > 1 and record.get("outer_rule") != OUTER_RULE:
        raise FinalistRuleError("multi-fold outer windows predate the shared selection and calendar checks; rerun")


def finalist(study_dir) -> dict:
    """A development finalist exists only after the clean-rerank gate.  A study of the objective
    ``sel_dense_forward`` passes it with :func:`rerank_clean` (``rerank.json``): its finalist record is returned.  Every
    other study has none: this raises; use :func:`best_feasible_trial` for the (not clean-reranked) study winner."""
    path = Path(study_dir) / RERANK_FILE
    if path.exists():
        res = json.loads(path.read_text(encoding="utf-8"))
        if res.get("clean_reranked") and res.get("finalist"):
            _check_outer_rule(res)
            return res["finalist"]
    raise FinalistRuleError(f"{study_dir}: no finalist - the clean-rerank gate has not been passed (hpo.rerank_clean, objective "
                            f"{OBJECTIVE_DENSE} only; the forward objective sel_score_forward is not implemented); "
                            f"best_feasible_trial() returns the best trial of the study, which is not clean-reranked")


def _get_dotted(cfg: Mapping, path: str):
    cur = cfg
    for part in path.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    return cur


def one_se_rule(study_dir) -> dict | None:
    """The one-standard-error selection of a ``sel_dense_forward`` study as written to ``leaderboard.json`` (None for a
    study of another objective or one without a complete trial)."""
    path = Path(study_dir) / "leaderboard.json"
    return json.loads(path.read_text(encoding="utf-8")).get("one_se_rule") if path.exists() else None


def run_study(config: Mapping, *, device: str, out_dir, folds: Sequence[FoldSplit | Mapping] | None = None,
              seeds: Sequence[int] | None = None, n_trials: int | None = None, study_seed: int = 0, weights=None,
              trials_path=None, objective: str = OBJECTIVE_PILOT, resume: bool = False, meta: Mapping | None = None,
              enqueue: Sequence[Mapping] | None = None, pruner_startup_trials: int | None = None,
              pruner_warmup_steps: int | None = None, train_fn: Callable | None = None,
              constraints: Mapping | None = None, inactive: Sequence[Mapping] | None = None,
              block_days: int | None = None, se_mult: float = 1.0, controls=None) -> Path:
    """Run or continue one study; returns the path of ``leaderboard.parquet``.

    ``controls`` (``rmf.controls.TrainControls``; None = the study of before): the controls of every trial's trainings
    (also a ``train_fn`` that takes none: it runs inside them) plus an ``hpo_trial`` event per trial.  A stop
    (``rmf.controls.TrainingStopped``) is NOT a failed trial: it ends the call, the running trial stays open in the
    storage and ``resume=True`` continues it from its cells' checkpoints (the same numbers as an uninterrupted study on
    deterministic CPU).

    ``config``: merged config with ``hpo.*`` (``hpo.space`` required), ``panels`` (one), ``label.span_slack_seconds``.
    ``folds``: development folds (``FoldSplit`` or mappings with ``name`` + the four split keys); None = the config's own
    ``split`` as the single fold.  ``seeds``: None = ``[train.seed]``.  ``n_trials``: total trial budget of the study
    (every state counts), default ``hpo.n_trials``; a continued study runs only what is missing.  ``study_seed`` fixes the
    sampler.  ``enqueue``: override dicts (subsets of the space) evaluated first, e.g. the current preset.
    ``pruner_startup_trials`` / ``pruner_warmup_steps``: median pruner settings (None = Optuna's defaults).
    ``trials_path``: trial log; one ``kind="hpo"`` line per trained cell, one ``kind="hpo_trial"`` per trial.
    ``train_fn``: replacement for ``trainer.train`` with the same call signature (diagnostics / tests).
    ``constraints``: ``{"max_params" | "max_vram_bytes" | "max_coverage_err": limit}`` replacing ``hpo.constraints`` (None =
    the config's for the pilot objective; NO constraint for ``sel_dense_forward``).  ``inactive`` / ``block_days`` /
    ``se_mult``: the ``sel_dense_forward`` objective only (module docstring)."""
    with preserve_torch_runtime(), CTL.session(controls):
        return _Runner(config, device=device, out_dir=out_dir, folds=folds, seeds=seeds, n_trials=n_trials,
                       study_seed=study_seed, weights=weights, trials_path=trials_path, objective=objective, resume=resume,
                       meta=meta, enqueue=enqueue, pruner_startup_trials=pruner_startup_trials,
                       pruner_warmup_steps=pruner_warmup_steps, train_fn=train_fn, constraints=constraints,
                       inactive=inactive, block_days=block_days, se_mult=se_mult).run()


def rerank_clean(config: Mapping, *, device: str, out_dir, rerank_seeds: Sequence[int], top_k: int = RERANK_TOP_K,
                 folds: Sequence[FoldSplit | Mapping] | None = None, seeds: Sequence[int] | None = None,
                 n_trials: int | None = None, study_seed: int = 0, weights=None, trials_path=None,
                 meta: Mapping | None = None, enqueue: Sequence[Mapping] | None = None,
                 pruner_startup_trials: int | None = None, pruner_warmup_steps: int | None = None,
                 train_fn: Callable | None = None, constraints: Mapping | None = None,
                 inactive: Sequence[Mapping] | None = None, block_days: int | None = None, se_mult: float = 1.0,
                 controls=None, outer: Mapping | None = None) -> dict:
    """The clean re-rank of a finished ``sel_dense_forward`` study: the trials of :data:`RERANK_SET_RULE`
    (the ``top_k`` best, the study's one-standard-error winner, the release core control) are re-trained with
    ``rerank_seeds`` (new seeds), the one-standard-error rule is applied to the clean runs, ``rerank.json`` is written and
    returned; afterwards :func:`finalist` returns the frozen trial.  ``outer`` (default None: the selection slices, as
    before): ``{fold: (start, end)}`` confirmation windows after each fold's selection end (``_Runner.rerank``;
    :func:`inner_outer_folds`).  Every other argument is the study's (the same values as in :func:`run_study`: the
    study identity is checked).  ``controls``: as in :func:`run_study`."""
    with preserve_torch_runtime(), CTL.session(controls):
        return _Runner(config, device=device, out_dir=out_dir, folds=folds, seeds=seeds, n_trials=n_trials,
                       study_seed=study_seed, weights=weights, trials_path=trials_path, objective=OBJECTIVE_DENSE,
                       resume=True, meta=meta, enqueue=enqueue, pruner_startup_trials=pruner_startup_trials,
                       pruner_warmup_steps=pruner_warmup_steps, train_fn=train_fn, constraints=constraints,
                       inactive=inactive, block_days=block_days, se_mult=se_mult).rerank(rerank_seeds, top_k, outer)


def _hpo_worker(init_kwargs: Mapping, worker: int) -> None:
    """Entry of one spawned hpo.workers process: the same study, resume mode, ask / train / tell until the budget."""
    r = _Runner(**{**dict(init_kwargs), "resume": True})
    r._is_worker = True
    r.meta = {**r.meta, "hpo_worker": int(worker)}
    with preserve_torch_runtime():
        r._run_worker()
