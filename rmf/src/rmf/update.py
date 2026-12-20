"""Incremental update of a trained model.

``incremental_update(parent, config, out_dir, *, device, new_start, new_end, old_eval_start, old_eval_end)`` continues the
training of a finished artifact on a NEWER period and measures what happened to the old period.  It is not a checkpoint
resume (``trainer.train(..., resume=True)`` continues the SAME interrupted run) and it is not ``adapt`` (new streams / new
data kinds; not implemented in this module).

What one call does, in order:

1. Loads the parent artifact (integrity verified, SHA-256 of the file recorded) and refuses anything that is not an honest
   continuation: a different feature config, label config, network architecture, data window / query grid, panel bar size or
   context contract, a category vocabulary of another size, a placebo control or a family A reference.
2. Loads the data physically cut at ``new_end`` (``available < new_end``; an in-memory ``store=`` is cut the same way before
   any feature is computed), so nothing at or after ``new_end`` can influence the result.  Sealed periods stay closed
   (``trainer.SealViolation``) on every data path under the default ``protocol.seal_policy="research"``; under
   ``"external"`` (``rmf.policy``) the research seal is not enforced and the child carries ``scope.research_evidence=false``.
   A schema-v2 parent's category vocabulary is the child's (codes are mapped through it, not through the store's lists).
3. Splits the new period ``[new_start, new_end)`` by TIME: the chronologically last ``update.validation_fraction`` is the
   validation block ``[validation_start, new_end)``, the rest is the new training block.  Every training label (new and
   replay) must be available before ``validation_start`` -- the one common purge boundary -- so no training label overlaps the
   validation block.
4. Replay: a fixed, seeded sample (without replacement) of anchors of the parent's own training span. The grid and endpoint
   labels must be valid, with their latest exit available before the parent's train end. Its size makes replay
   ``update.replay_fraction`` of the mixed training set (``n_replay = round(n_new * f / (1 - f))``, capped by the pool).
5. Trains with the trainer's own loop (``trainer.train``: same loss, selection metric, EMA, checkpoints) starting from the
   parent's weights with a fresh optimizer (``update.lr``, ``update.epochs``).  Epoch 0 = the parent itself scored on the
   validation block; an epoch replaces it only if its selection score is strictly lower.
6. If some epoch won: the calibration is re-fitted on the validation block and a child artifact ``<out_dir>/model.rmf`` is
   written with ``parent_model_id``, ``update_kind="incremental"``, its own ``model_id``, ``scope.validated == []`` and the
   parent's validated list as ``scope.parent_validated`` (history only).
   If no epoch won: the outcome is ``"parent_kept"`` and NO artifact is written -- nothing was learned, and minting a new
   model id for the parent's weights with another calibration would present a recalibration as an update.
7. Regression (forgetting) check: parent and child are scored on the OLD block ``[old_eval_start, old_eval_end)`` and on the
   new validation block with the trainer's selection scoring (the evaluation balanced sCRPS; raw = the selection metric, and
   with each model's own calibration).  These numbers are DIAGNOSTICS, not test results: the validation block selected and
   calibrated the child, and the old block may have been seen by the parent.  ``scope.validated`` stays empty.
8. Verifies that the parent file is byte-identical (SHA-256) and writes ``<out_dir>/update.json``.

Nothing is registered or promoted here: updating a model and putting it to use are separate, auditable steps.

Structure and options (every option off by default, and then the update is the earlier
one bit for bit).  The data set-up (determinism switches, the cut store, features, panel, seal guard, weights) is the
trainer's first step ``trainer.prepare_run``; the fit is ``trainer.train`` warm-started from the parent, with the gate as
its ``before_finalize`` hook (after the last epoch, before anything final is written).

* ``update.gate="se"``: the epoch the trainer selected is only a CANDIDATE.  Its per-row sCRPS is paired with the parent's
  on the new validation block and on the old block (:func:`paired_block_stat`: the balanced mean difference with a standard
  error clustered in time blocks, ``update.gate_block_days``); it is promoted iff ``mean delta_new < -update.gate_se_mult *
  SE_new`` and ``mean delta_old <= +update.forget_tol_se * SE_old`` (:func:`se_gate`).  A refused candidate leaves NO
  artifact (``outcome="parent_kept"``); both statistics are written to ``update.json`` (``gate``).
* ``update.gate="se_bound"``: the same new-block rule, but the old-block rule is the upper one-sided bound
  ``mean delta_old + forget_tol_se * SE_old <= update.forget_max`` (a pre-declared tolerance; ``se``'s rule accepts a larger
  mean degradation the more uncertain the old block is); a block with fewer than ``update.gate_min_blocks`` time blocks
  gives the decision ``"inconclusive"`` and the parent is kept (:func:`bound_gate`).  ``update.accept_fraction > 0``
  (with ``se`` / ``se_bound``): the last part of the validation block is an ACCEPTANCE block -- the trainer selects the
  epoch and fits the calibration on ``[validation_start, acc_start)``, the gate's new side is scored on
  ``[acc_start, new_end)``.  Both off by default (the update of before).
* a REL parent (``rmf.rel_acceptance``): its acceptance policy pins the relational rows of every market it does
  not admit through the update; the child carries the policy.
* ``update.trainable="core"``: only the explicit blocks train (``trainer.explicit_param_names``); every other tensor of the
  child is byte-equal to the parent's.
* ``update.anchor_l2``: the explicit blocks are anchored to the parent (``anchor_l2 * ||theta - theta_parent||^2``).

Growth of a trained model (Model growth; both keys false by default):

* ``update.extend_range=true``: the child may be trained on a WIDER query range than its parent -- a larger
  ``data.horizon_max``, a smaller ``data.horizon_min``, more ``data.delays`` (:func:`range_extension`: the child's range
  must cover the parent's).  Nothing else of the data contract may differ; ``data.eval_dh`` (``scope.supported[].dh``, the
  grid parent and child are compared on) stays the parent's, so the epoch-0 rule / the gate still decide on the cells the
  parent was measured on.  A schema-v2 child's ``scope.dh_range`` is its own (wider) range; the cells off the grid are
  served under ``forecast.scope_mode="range"`` as ``UNVALIDATED_COMBINATION``.
* ``update.grow=true``: the child's network may have ADDITIONAL blocks (the ``net.*`` keys of :data:`GROW_NET_KEYS`:
  ``net.scale_encoder``, ``net.rel="xs"`` with the mode / pool setting it needs, ``net.shape_state``, ``net.scale_class``,
  ``net.scale_har_skip``, ``net.scale_skip``, ``net.loc_own``, ``net.loc_funding``).  The parent's tensors are loaded by
  name, the new tensors keep their initial values (:func:`grown_tensors`), and the grown network must give the SAME rows
  as the parent's own network on the validation block and on the old block, number for number, before the first step
  (:func:`same_rows`; refused otherwise) -- so epoch 0 is the parent and the usual rule / gate applies.  More mixture
  components or a deeper MLP are not covered (the parent's function cannot be kept).
  A WIDER scale MLP is covered: ``net.scale_hidden``
  raised, with the parent's width listed in ``net.scale_hidden_splits``.  The parent's tensors are the leading block of
  the child's (``GROW_WIDEN_PREFIXES``); the new units of a layer start with ZERO outgoing weights (the output weights
  and the old units' weights on the new inputs of the layer below), so the function is the parent's; and the child
  evaluates its MLP block-wise at the parent's width (``models/scale_branch.py``), so the parent's units are computed by
  the parent's own operations and the start is bit-equal -- a single product over the wider layer is the same sum in
  another order and differs from the parent in the last bit for some batch shapes (measured on CPU and on the GPU).  The
  equality proof above runs as for every growth.  A parent that was itself widened keeps its blocks: the child's splits
  begin with the parent's splits followed by the parent's width (32 -> 64 with ``[32]`` -> 96 with ``[32, 64]``), else the
  growth is refused; ``update.grow_trainable="new"`` is refused with a widening (a widened tensor is neither a parent
  tensor nor a new one).
  ``update.grow_trainable="new"``: only the tensors the parent did not have train; every parent tensor is byte-equal in
  the child.  The growth (changed keys, new tensors, the equality proof) is ``UpdateReport.growth`` / ``update.json``.

Registry: ``UpdateReport.registry_entry`` is the entry ``rmf.registry.Registry.register`` would record for the child
(``rmf.registry.candidate_entry``); ``--register <registry dir>`` registers the child as a CANDIDATE.  Nothing promotes.

CLI: ``python -m rmf.update --parent runs/x/model.rmf --config exp.json --out runs/x_u1 --device cpu --new-start <ISO>
--new-end <ISO> --old-eval-start <ISO> --old-eval-end <ISO> [--set a.b=v ...] [--weights w.json] [--resume]
[--register <registry dir> [--actor <name>]]`` (``rmf/scripts/update.py`` is the launcher that works without installing
the package).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from . import dist as D
from . import rel_acceptance as RA
from .artifact import KIND_NET, Artifact, file_sha256, load_artifact
from .calibration import ProtocolWeights
from .config import config_hash, iso_to_ns, load_config, validate_config
from .device import device_report
from .features import FeatureConfig, Prepared
from .labels import LabelConfig, mature_label_mask
from .models.net import NetConfig
from .models.scale_branch import SCALE_HIDDEN
from .policy import SealPolicy, is_research_evidence
from .registry import candidate_entry, register_candidate
from .sampler import DAY_NS, XS_DATA_FIELDS, DataConfig, anchors_for
from .store import Store, StreamData
from .training_runtime import preserve_torch_runtime
from . import trainer
from .trainer import (SealViolation, balanced_score, calibrated_per_dh, context_contract, load_store_cut,  # noqa: F401
                      load_weights, max_available, net_config_from, panel_from_config, seal_ns_for, selection_pass)

UPDATE_KIND = "incremental"
OUTCOME_UPDATED = "updated"
OUTCOME_PARENT_KEPT = "parent_kept"
OUTCOME_INTERRUPTED = "interrupted"
REPORT_FILE = "update.json"
ARTIFACT_FILE = "model.rmf"
REPLAY_SEED_TAG = 0x7265706C            # "repl": the replay sample has its own stream, independent of the training RNG
GATES = ("strict", "se", "se_bound")    # update.gate (F9; "se_bound")
SE_GATES = ("se", "se_bound")           # the gates that pair the candidate with the parent row by row
GATE_REPORT_KEY = "update_gate"         # the gate statistics inside the trainer's training.json (read back on resume)
GATE_PROMOTED, GATE_REJECTED, GATE_INCONCLUSIVE = "promoted", "rejected", "inconclusive"   # update.gate="se_bound" decisions
# update.* keys with their defaults (a config written before them reads as the defaults = the
# earlier update exactly)
UPDATE_DEFAULTS = {"gate": "strict", "gate_se_mult": 2.0, "forget_tol_se": 2.0, "gate_block_days": 0, "trainable": "all",
                   "anchor_l2": 0.0,
                   # Model growth: growth of a trained model, a wider trained range
                   "grow": False, "grow_trainable": "all", "extend_range": False,
                   # the pre-declared forgetting tolerance of update.gate="se_bound", the fewest
                   # time blocks a decision needs, and the acceptance block kept apart from the epoch selection
                   "forget_max": 0.0, "gate_min_blocks": 2, "accept_fraction": 0.0,
                   # 1.24.0 (opt-in): EWC pull to the parent (diagonal Fisher) and LoRA deltas on the parent's Linears
                   "ewc_lambda": 0.0, "lora_rank": 0, "readout": "inherit",
                   "peft_mode": "lora"}       # opt-in: "dora" = weight-decomposed LoRA (rmf.adapt_layers.LoRAHooks)
GROW_TRAINABLE = ("all", "new")         # update.grow_trainable

# data.* keys that define what the network was trained to read and answer; they must equal the parent's.  The remaining
# data.* keys (batch, row_stride, the augmentation rates, placebo settings) only steer the optimisation and may differ.
DATA_CONTRACT_KEYS = ("lookback", "context_lookback", "pair_window", "min_observed", "horizon_min", "horizon_max", "delays",
                      "eval_dh", "fresh_pairs", "anchor_mode", "event_anchor_max", "context_max")
XS_CONTRACT_KEYS = (*XS_DATA_FIELDS, "xs_target_peers_only", "xs_peer_universe")
# the contract keys ``update.extend_range`` lets the child WIDEN (the trained query range ``delays x [h_min, h_max]``);
# ``eval_dh`` -- the grid the parent and the child are compared on, = ``scope.supported[].dh`` -- never changes
RANGE_KEYS = ("horizon_min", "horizon_max", "delays")
# net.* keys that only regularise training (they change no tensor name or shape and are off at inference)
NET_TRAINING_ONLY_KEYS = ("dropout", "context_dropout",
                          # the regularisers of the scale MLP, the scale encoder and the relational
                          # hidden term (no tensor name or shape depends on them; they are off at inference)
                          "scale_dropout", "scale_encoder_dropout", "scale_encoder_drop_path", "rel_dropout")
# net.* keys ``update.grow`` lets the child change: each one switches on a block whose output is exactly 0 at its
# initial value (or selects the mode / pool setting that block needs).  The key list is only the first filter: the
# tensors must fit (:func:`grown_tensors`) and the grown network must reproduce the parent on the comparison blocks
# value for value before any step is taken (:func:`same_rows`), else the update is refused.
GROW_NET_KEYS = ("mode", "context_pool", "rel", "rel_stats", "rel_group", "rel_min_peers", "rel_fresh_bars",
                 "scale_encoder", "scale_encoder_width", "scale_encoder_depth", "scale_patch_size", "scale_encoder_bound", "scale_encoder_shape",
                 "scale_encoder_dropout", "shape_state", "scale_class", "scale_har_skip", "scale_skip", "loc_own",
                 "loc_funding",
                 # the remaining sizes of the scale encoder (L34), the relational hidden term
                 # (L36; its tensors are new ``xs.*`` tensors) and the widening of the scale MLP (L37)
                 "scale_encoder_heads", "scale_encoder_ff_mult", "scale_encoder_ff_dim", "scale_encoder_latents",
                 "scale_encoder_kernel", "scale_encoder_drop_path", "scale_encoder_pool_scales",
                 "scale_encoder_shape_bound", "rel_hidden", "rel_layers", "rel_bound", "rel_dropout",
                 # Addition-only signed location modules: old outputs remain bit-exact at init.
                 "rel_loc", "rel_loc_bound", "rel_loc_own", "rel_hidden_loc",
                 "scale_encoder_loc", "scale_encoder_loc_bound", "scale_encoder_dir_feats",
                 "rel_norm_readout", "rel_structured_mask", "cross_loc_bound", "cross_loc_mass_floor",
                 "scale_encoder_alibi", "scale_encoder_rough_vol", "hybrid_loc", "hybrid_loc_bound",
                 "scale_encoder_norm_readout", "hybrid_norm_readout", "xs_linear_norm",
                 # the zero-initialised observability term of L25 (loc_own.miss_weight)
                 "loc_own_obs")
# the widening of the scale MLP (L37) is admitted only when the child DECLARES it: a non-empty ``net.scale_hidden_splits``
# (the block-wise evaluation that makes the start bit-equal).  Without the declaration a wider ``net.scale_hidden`` is
# refused exactly as before
GROW_WIDEN_KEYS = ("scale_hidden", "scale_hidden_splits")
# tensors that may grow by zero ROWS appended after the parent's (``scale_skip``: "termstruct" -> "termstruct_q" appends
# the query-scalar rows of ``skip_w``); every other parent tensor must keep its shape
GROW_PAD_ROWS = ("scale_branch.skip_w",)
# tensors of the scale MLP that may WIDEN (L37): the parent's tensor is the leading block of the child's; for the parent's
# rows the new columns are set to exactly zero (the old units read nothing from the new units below them; the output
# layer's weights on the new units are zero), the new rows keep the fresh network's initial values
GROW_WIDEN_PREFIXES = ("scale_branch.mlp.", "scale_branch.out.")
WIDEN_WIDTH_TENSOR = "scale_branch.mlp.0.weight"        # its row count is the MLP's hidden width
WIDEN_NEEDS_ALL = ("update.grow_trainable='new' is refused with a widened scale MLP (net.scale_hidden_splits): a widened "
                   "tensor holds the parent's units AND the new ones -- frozen, the new units could never act (their "
                   "outgoing weights start at zero); trained, it is no parent tensor that stays byte-equal.  Use "
                   "update.grow_trainable='all'")
ROW_KEYS = ("w", "mu", "sigma", "z", "d", "h", "asof")      # the per-row arrays of a selection pass that must agree
SCORE_NOTE = ("PROTOCOL §8 balanced sCRPS on the block (lower is better): 'score' is uncalibrated = the trainer's selection "
              "metric; 'score_calibrated' applies the model's own artifact calibration")


class UpdateError(RuntimeError):
    """The request is not an honest incremental update (incompatible config, bad spans, nothing to train or score)."""


# =================================================================================================
# report
# =================================================================================================
@dataclass
class UpdateReport:
    """Result of :func:`incremental_update` (also written to ``<out_dir>/update.json``).

    ``outcome``: ``"updated"`` (a child artifact was written), ``"parent_kept"`` (no epoch beat the parent on the validation
    block: no artifact, ``child_model_id`` is None and the ``after`` numbers are the parent's) or ``"interrupted"`` (only via
    the ``stop_after_epoch`` hook; resumable).

    ``old_block_regression_check`` and ``new_validation_block`` each hold ``before`` (parent) and ``after`` (child) scores
    and their difference.  Both are diagnostics, NOT test results (``is_test_set`` is False in both): the new validation
    block selected the best epoch and fitted the child's calibration, and the old block is only as held-out as the caller
    chose it (see ``overlaps_parent_train_span``).  Evidence for the child comes only from its own forward period.
    """
    kind: str
    outcome: str
    parent_model_id: str
    parent_path: str
    parent_sha256: str
    parent_unchanged: bool
    child_model_id: str | None
    artifact_path: str | None
    out_dir: str
    spans: dict                     # int64 UTC ns, half-open [start, end)
    spans_iso: dict                 # the same spans as ISO-8601 text (for people)
    anchors: dict
    settings: dict
    epochs_run: int
    best_epoch: int
    history: list
    old_block_regression_check: dict | None
    new_validation_block: dict | None
    duration_s: float
    timings: dict
    data_version: str
    max_available_loaded: int
    config_hash: str | None
    device_report: dict
    weights_version: str
    validated: list = field(default_factory=list)          # always empty: an update proves nothing by itself
    parent_validated: list = field(default_factory=list)   # the parent's evidence, history only
    registered: bool = False                               # this module never registers ...
    promoted: bool = False                                 # ... and never promotes
    warnings: list = field(default_factory=list)
    # update.gate="se" only (None under the default "strict" gate, and then absent from update.json): the paired
    # statistics of the candidate against the parent on the new validation block and on the old block, and the decision
    gate: dict | None = None
    # update.grow only (None otherwise, and then absent from update.json): the net keys that changed, the tensors the
    # parent did not have, the padded rows and the proof that the grown network started as the parent on both blocks
    growth: dict | None = None
    # the entry ``Registry.register`` would record for the child (``rmf.registry.candidate_entry``; None when the parent
    # was kept).  Carried by the returned object and by ``to_dict(with_registry=True)``; NOT written to update.json (the
    # file stays the earlier one) -- registering is a separate act (``scripts/update.py --register <registry dir>``)
    registry_entry: dict | None = None

    def to_dict(self, with_registry: bool = False) -> dict:
        d = asdict(self)
        for k in ("gate", "growth"):         # the defaults: update.json is the earlier file exactly
            if d.get(k) is None:
                d.pop(k, None)
        if not with_registry:
            d.pop("registry_entry", None)
        return _clean(d)


def _clean(o):
    """JSON-able copy (numpy scalars -> python, non-finite floats -> None, tuples -> lists)."""
    if isinstance(o, Mapping):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, Path):
        return str(o)
    return o


# =================================================================================================
# small helpers
# =================================================================================================
def _ns(x, name: str) -> int:
    if isinstance(x, (bool, np.bool_)):
        raise UpdateError(f"{name}: expected a tz-aware ISO-8601 string or int64 UTC ns")
    if isinstance(x, (int, np.integer)):
        v = int(x)
    elif isinstance(x, str):
        v = iso_to_ns(x)
    else:
        raise UpdateError(f"{name}: expected a tz-aware ISO-8601 string or int64 UTC ns, got {type(x).__name__}")
    if v % 1000:
        raise UpdateError(f"{name}: must be a whole microsecond (it is recorded as ISO-8601 in the child's config)")
    return v


def _iso(ns: int) -> str:
    s, frac = divmod(int(ns), 1_000_000_000)
    base = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(s))
    text = f"{base}.{frac // 1000:06d}+00:00" if frac else f"{base}+00:00"
    if iso_to_ns(text) != int(ns):
        raise UpdateError(f"time {ns} ns is not representable as ISO-8601")
    return text


def _norm(o):
    """Canonical JSON view (tuples == lists) for config comparisons."""
    return json.loads(json.dumps(o, sort_keys=True))


def _diff_keys(a: Mapping, b: Mapping, ignore: Sequence[str] = ()) -> list[str]:
    a, b = _norm(a), _norm(b)
    return sorted(k for k in set(a) | set(b) if k not in ignore and a.get(k, "<absent>") != b.get(k, "<absent>"))


def validation_start_ns(new_start_ns: int, new_end_ns: int, validation_fraction: float) -> int:
    """Start of the validation block: the chronologically last ``validation_fraction`` of ``[new_start, new_end)`` by time
    (exact integer arithmetic, floored to a whole microsecond)."""
    span = int(new_end_ns) - int(new_start_ns)
    v = int(new_end_ns) - int(Fraction(str(float(validation_fraction))) * span)
    return v - (v % 1000)


def max_label_bars(dcfg: DataConfig) -> int:
    """Longest label, in target bars, that training or selection can ask of an anchor: ``max(d + h)``."""
    return trainer.mature_query_spans(dcfg)[-1]


def _loss_rows(res: Mapping) -> dict:
    """The paired gate uses the same structural mixture support as selection."""
    rows = res["rows"]
    return {"loss": D.gmm_crps_np(D._np_log_weights(rows["w"]), rows["mu"], rows["sigma"], rows["z"]),
            **{name: rows[name] for name in ("sid", "asof", "d", "h", "z")}}


def _paired_gate_delta(candidate: Mapping, parent: Mapping) -> np.ndarray:
    """Subtract losses only after verifying the forecast and outcome row identity."""
    keys = ("sid", "asof", "d", "h", "z")
    if candidate["loss"].shape != parent["loss"].shape or any(
        not np.array_equal(candidate[key], parent[key]) for key in keys
    ):
        raise UpdateError("internal inconsistency: parent and candidate were scored on different rows")
    return candidate["loss"] - parent["loss"]


def matured_anchors(prepared: Prepared, items: Sequence[tuple], span_bars: int, end_ns: int, *,
                    label_cfg: LabelConfig | None = None, required_spans: tuple[int, ...] = ()) -> list[tuple]:
    """Replay anchors whose required labels are admissible and available before the cutoff."""
    if label_cfg is not None:
        arr = trainer.AnchorArray.from_items(items)
        spans = tuple(sorted({span_bars, *required_spans}))
        order = np.argsort(arr.sidx, kind="stable")
        edges = np.r_[0, np.bincount(arr.sidx, minlength=len(arr.sids)).cumsum()]
        keep = np.zeros(len(arr), dtype=bool)
        for sid, lo, hi in zip(arr.sids, edges[:-1], edges[1:]):
            rows = order[lo:hi]
            keep[rows] = mature_label_mask(prepared.streams[sid], arr.k[rows], spans, label_cfg, end_ns)
        return arr.take(np.flatnonzero(keep))

    # Rebuild selections made before replay validated the label spans.
    out = []
    for sid, k, asof in items:
        av = prepared.streams[sid].available
        ke = int(k) + int(span_bars)
        if ke < av.shape[0] and int(av[ke]) < int(end_ns):
            out.append((sid, int(k), int(asof)))
    return out


def replay_sample(pool: Sequence[tuple], n_new: int, replay_fraction: float, seed: int) -> list[tuple]:
    """Fixed replay set: ``round(n_new * f / (1 - f))`` anchors (so replay is the fraction ``f`` of the mixed training set),
    capped by the pool, drawn without replacement with a dedicated seeded generator; returned in canonical order."""
    f = float(replay_fraction)
    if not (0.0 <= f < 1.0):
        raise UpdateError("update.replay_fraction must be < 1 (with 1 no new data would be trained: that is not an update)")
    n = min(len(pool), int(round(n_new * f / (1.0 - f))))
    if n <= 0:
        return []
    rng = np.random.default_rng([int(seed), REPLAY_SEED_TAG])
    idx = np.sort(rng.choice(len(pool), size=n, replace=False))
    return [pool[int(i)] for i in idx]


def update_options(ucfg: Mapping) -> dict:
    """``update.gate`` / ``gate_se_mult`` / ``forget_tol_se`` / ``gate_block_days`` / ``trainable`` / ``anchor_l2`` with their
    defaults (``UPDATE_DEFAULTS``)."""
    o = {k: ucfg.get(k, v) for k, v in UPDATE_DEFAULTS.items()}
    if o["gate"] not in GATES:
        raise UpdateError(f"update.gate must be one of {GATES}, got {o['gate']!r}")
    if o["trainable"] not in trainer.TRAINABLE:
        raise UpdateError(f"update.trainable must be one of {trainer.TRAINABLE}, got {o['trainable']!r}")
    for k in ("gate_se_mult", "forget_tol_se", "anchor_l2", "forget_max", "ewc_lambda"):
        o[k] = float(o[k])
        if not (o[k] >= 0.0 and math.isfinite(o[k])):
            raise UpdateError(f"update.{k} must be a finite number >= 0, got {o[k]}")
    o["gate_block_days"] = int(o["gate_block_days"])
    if o["gate_block_days"] < 0:
        raise UpdateError("update.gate_block_days must be >= 0")
    o["gate_min_blocks"] = int(o["gate_min_blocks"])
    if o["gate_min_blocks"] < 2:
        raise UpdateError("update.gate_min_blocks must be >= 2 (a standard error needs two time blocks)")
    o["accept_fraction"] = float(o["accept_fraction"])
    if not (0.0 <= o["accept_fraction"] < 1.0):
        raise UpdateError(f"update.accept_fraction must lie in [0, 1), got {o['accept_fraction']}")
    if o["accept_fraction"] > 0.0 and o["gate"] not in SE_GATES:
        raise UpdateError("update.accept_fraction > 0 sets an acceptance block apart from the epoch selection; it is read "
                          f"by the paired gates {SE_GATES} only (update.gate={o['gate']!r} accepts on the selection score)")
    for k in ("grow", "extend_range"):
        if not isinstance(o[k], (bool, np.bool_)):
            raise UpdateError(f"update.{k} must be a bool, got {o[k]!r}")
        o[k] = bool(o[k])
    if o["readout"] not in ("inherit", "ridge", "recursive"):
        raise UpdateError(f"update.readout must be inherit / ridge / recursive, got {o['readout']!r}")
    if o["grow_trainable"] not in GROW_TRAINABLE:
        raise UpdateError(f"update.grow_trainable must be one of {GROW_TRAINABLE}, got {o['grow_trainable']!r}")
    if o["grow_trainable"] != "all" and not o["grow"]:
        raise UpdateError("update.grow_trainable='new' needs update.grow=true (without growth there is no new tensor)")
    if o["grow_trainable"] != "all" and o["trainable"] != "all":
        raise UpdateError("update.grow_trainable='new' and update.trainable='core' name two different trainable sets")
    lr_ = o.get("lora_rank", 0)
    if isinstance(lr_, bool) or not isinstance(lr_, int) or not 0 <= lr_ <= 64:
        raise UpdateError(f"update.lora_rank must be an int in [0, 64], got {lr_!r}")
    if o.get("peft_mode", "lora") not in ("lora", "dora"):
        raise UpdateError(f"update.peft_mode must be lora or dora, got {o.get('peft_mode')!r}")
    if lr_ == 0 and o.get("peft_mode", "lora") != "lora":
        raise UpdateError("update.peft_mode='dora' needs update.lora_rank > 0")
    if lr_ > 0 and (o["trainable"] != "all" or o["grow_trainable"] != "all"):
        raise UpdateError("update.lora_rank > 0 trains low-rank deltas on every Linear; it cannot be combined with "
                          "update.trainable='core' or update.grow_trainable='new'")
    return o


def trained_range(dcfg: Mapping) -> dict:
    """``{"delays", "h_min", "h_max"}`` of a data config (dict form): the trained query range, as ``scope.dh_range``."""
    return {"delays": sorted(int(d) for d in dcfg["delays"]), "h_min": int(dcfg["horizon_min"]),
            "h_max": int(dcfg["horizon_max"])}


def range_extension(parent: Mapping, child: Mapping) -> dict:
    """``update.extend_range``: the child's trained range must COVER the parent's (every parent delay, ``h_min`` not
    larger, ``h_max`` not smaller).  ``parent`` / ``child``: data configs in dict form.  Returns ``{"parent", "child",
    "widened"}``; a child range that drops part of the parent's is an ``UpdateError`` (that is a narrower model, not an
    extension)."""
    p, c = trained_range(parent), trained_range(child)
    lost = sorted(set(p["delays"]) - set(c["delays"]))
    if lost or c["h_min"] > p["h_min"] or c["h_max"] < p["h_max"]:
        raise UpdateError(f"update.extend_range: the child's trained range {c} does not cover the parent's {p} "
                          f"(delays dropped: {lost}); the range can only be widened")
    return {"parent": p, "child": c, "widened": c != p}


def grown_tensors(net, parent: Mapping) -> tuple[dict, dict]:
    """``update.grow``: the initial tensors of the grown network ``net`` (freshly built, at its initial values).

    Every parent tensor must exist in ``net`` under its name with the same dtype and shape and is copied; a tensor of
    :data:`GROW_PAD_ROWS` may have MORE rows than the parent's, and then the parent's rows are copied and the appended
    rows -- which must be exactly zero in the fresh network -- stay.  Every tensor the parent lacks keeps its initial
    value.  A parent tensor the network does not have, another shape or dtype (a wider hidden layer, more mixture
    components) is refused: only added blocks are function-preserving here.  A tensor of the scale MLP
    (:data:`GROW_WIDEN_PREFIXES`) may be WIDER in every axis when the child's ``net.scale_hidden_splits`` names the
    parent's width: the parent's tensor becomes the leading block, the new columns of the parent's rows are set to zero
    and the new rows keep their initial values (without that declaration a wider tensor is refused as before).  Returns
    ``(tensors, {"new_tensors": [...], "padded_rows": {name: [rows before, rows after]}})``, plus ``"widened": {name:
    [parent shape, child shape]}`` when a tensor was widened."""
    own = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
    gone = sorted(set(parent) - set(own))
    if gone:
        raise UpdateError(f"update.grow: the parent holds tensors the child network does not have ({gone[:5]}); growth "
                          "only ADDS blocks")
    out, new, padded, widened = {}, [], {}, {}
    # L37: the child declares the widening by evaluating its MLP block-wise at the parent's width
    splits = tuple(int(x) for x in getattr(getattr(net, "scale_branch", None), "splits", ()))
    w0 = int(np.asarray(parent[WIDEN_WIDTH_TENSOR]).shape[0]) if WIDEN_WIDTH_TENSOR in parent else None
    may_widen = w0 is not None and w0 in splits
    for k, v in own.items():
        if k not in parent:
            new.append(k)
            out[k] = v
            continue
        p = np.asarray(parent[k])
        if p.dtype == v.dtype and p.shape == v.shape:
            out[k] = np.array(p, copy=True)
        elif (k in GROW_PAD_ROWS and p.dtype == v.dtype and p.ndim == v.ndim and p.shape[1:] == v.shape[1:]
              and p.shape[0] < v.shape[0] and not v[p.shape[0]:].any()):
            g = v.copy()
            g[:p.shape[0]] = p
            out[k] = g
            padded[k] = [int(p.shape[0]), int(v.shape[0])]
        elif (may_widen and k.startswith(GROW_WIDEN_PREFIXES) and p.dtype == v.dtype and p.ndim == v.ndim
              and p.ndim in (1, 2) and all(a <= b for a, b in zip(p.shape, v.shape))):
            g = v.copy()
            if p.ndim == 2:
                g[:p.shape[0], :] = 0.0                  # the parent's units: zero weight on every new input ...
                g[:p.shape[0], :p.shape[1]] = p          # ... and the parent's weights on the old ones
            else:
                g[:p.shape[0]] = p
            out[k] = g
            widened[k] = [[int(x) for x in p.shape], [int(x) for x in v.shape]]
        else:
            raise UpdateError(f"update.grow: parent tensor {k!r} {tuple(p.shape)}/{p.dtype} does not fit the child's "
                              f"{tuple(v.shape)}/{v.dtype}: only new zero-output blocks and appended zero rows of "
                              f"{GROW_PAD_ROWS} are function-preserving (a wider layer or more mixture components are "
                              "a new training)"
                              + (f"; a wider scale MLP is grown with net.scale_hidden_splits naming the parent's width "
                                 f"({w0}): the child's is {list(splits)}" if k.startswith(GROW_WIDEN_PREFIXES) else ""))
    info = {"new_tensors": new, "padded_rows": padded}
    if widened:
        info["widened"] = widened
    return out, info


def same_rows(a: Mapping | None, b: Mapping | None) -> dict:
    """Do two selection passes (``selection_pass(...)["rows"]``) hold the same rows with the same numbers?  ``{"equal",
    "rows", "max_abs_diff"}``; ``equal`` is exact IEEE equality of every array of :data:`ROW_KEYS` (the mixture weights,
    means and widths in the evaluation units, the standardised outcome, the cell and the as-of of every row)."""
    if a is None or b is None:
        return {"equal": a is None and b is None, "rows": 0, "max_abs_diff": None}
    if any(a[k].shape != b[k].shape for k in ROW_KEYS):
        return {"equal": False, "rows": int(a["z"].shape[0]), "max_abs_diff": None}
    diff = max((float(np.abs(a[k] - b[k]).max()) for k in ("w", "mu", "sigma", "z") if a[k].size), default=0.0)
    return {"equal": bool(all(np.array_equal(a[k], b[k]) for k in ROW_KEYS)), "rows": int(a["z"].shape[0]),
            "max_abs_diff": diff}


def gate_cluster_ids(asof_ns, block_days: int = 0) -> np.ndarray:
    """Time block of every row: the UTC calendar day of its as-of (``block_days`` 0 or 1), or blocks of ``block_days``
    consecutive days (``update.gate_block_days``)."""
    return (np.asarray(asof_ns, dtype=np.int64) // DAY_NS) // max(int(block_days), 1)


def paired_block_stat(delta, d, h, asof, weights: ProtocolWeights, panel_name: str, block_days: int = 0) -> dict:
    """Paired difference of two models on one block with a cluster-robust standard error.

    ``delta [R]``: per-row loss differences (child - parent sCRPS) of the rows valid for BOTH models, ``d`` / ``h [R]`` the
    row's query cell, ``asof [R]`` its as-of.  The statistic is the evaluation balanced difference
    ``mean = sum_c w_c * mean_c(delta)`` (weights renormalised over the weighted cells that hold a row) -- exactly
    ``score(child) - score(parent)`` of the selection metric -- and its standard error from the row influences
    ``psi_i = w_c(i) * (delta_i - mean_c(i)) / N_c(i)`` summed inside time blocks (:func:`gate_cluster_ids`):
    ``SE^2 = G / (G - 1) * sum_g (sum_{i in g} psi_i)^2`` (the estimator of ``scripts/dense_diagnostic.cells_score_se``;
    ``nan`` with fewer than two blocks).  Returns ``{"mean_delta", "se", "clusters", "rows"}``."""
    delta = np.asarray(delta, dtype=np.float64)
    d, h = np.asarray(d, dtype=np.int64), np.asarray(h, dtype=np.int64)
    cl = gate_cluster_ids(asof, block_days)
    out = {"mean_delta": float("nan"), "se": float("nan"), "clusters": 0, "rows": 0}
    cells = sorted({(int(a), int(b)) for a, b in zip(d, h)})
    w = {c: float(weights.weight(panel_name, c[0], c[1])) for c in cells}
    tot = sum(v for v in w.values() if v > 0)
    if tot <= 0:
        return out
    psi = np.zeros(delta.shape[0])
    use = np.zeros(delta.shape[0], dtype=bool)
    mean = 0.0
    for c in cells:
        if w[c] <= 0:
            continue
        m = (d == c[0]) & (h == c[1])
        mc = float(delta[m].mean())
        mean += w[c] / tot * mc
        psi[m] = w[c] / tot * (delta[m] - mc) / int(m.sum())
        use |= m
    _, inv = np.unique(cl[use], return_inverse=True)
    s = np.bincount(inv, weights=psi[use])
    g = int(s.size)
    out.update(mean_delta=float(mean), clusters=g, rows=int(use.sum()),
               se=math.sqrt(g / (g - 1.0) * float((s ** 2).sum())) if g >= 2 else float("nan"))
    return out


def se_gate(new: Mapping, old: Mapping, *, se_mult: float, forget_tol_se: float) -> dict:
    """``update.gate="se"`` (F9): promote iff ``mean delta_new < -se_mult * SE_new`` on the new validation block
    AND ``mean delta_old <= +forget_tol_se * SE_old`` on the old block (``new`` / ``old``: :func:`paired_block_stat`).  A
    statistic without a standard error (fewer than two time blocks) cannot pass.  Returns the two statistics with their
    thresholds and ``promoted``."""
    def side(st: Mapping, thr_mult: float, strict: bool) -> dict:
        ok_se = st["se"] is not None and math.isfinite(st["se"]) and math.isfinite(st["mean_delta"])
        thr = (-thr_mult if strict else thr_mult) * st["se"] if ok_se else float("nan")
        passed = bool(ok_se and (st["mean_delta"] < thr if strict else st["mean_delta"] <= thr))
        return {**st, "threshold": thr, "pass": passed}

    n = side(new, float(se_mult), True)
    o = side(old, float(forget_tol_se), False)
    return {"new": n, "old": o, "promoted": bool(n["pass"] and o["pass"])}


def bound_gate(new: Mapping, old: Mapping, *, se_mult: float, forget_tol_se: float, forget_max: float,
               min_blocks: int = 2) -> dict:
    """``update.gate="se_bound"``: the candidate is promoted iff it is better on the new block,
    ``mean delta_new < -se_mult * SE_new``, AND its forgetting is SHOWN to stay within the pre-declared tolerance,
    ``mean delta_old + forget_tol_se * SE_old <= forget_max`` (the upper one-sided bound -- not ``se``'s
    ``mean delta_old <= +forget_tol_se * SE_old``, which admits a larger mean degradation as the uncertainty grows).
    A side with fewer than ``min_blocks`` time blocks or no finite standard error cannot decide: the decision is then
    ``"inconclusive"`` and the parent is kept (a typed outcome, never an exception).  Returns both statistics with their
    thresholds / bounds, ``decision`` (``"promoted"`` / ``"rejected"`` / ``"inconclusive"``) and ``promoted``."""
    def decided(st: Mapping) -> bool:
        return (st["se"] is not None and math.isfinite(st["se"]) and math.isfinite(st["mean_delta"])
                and int(st["clusters"]) >= int(min_blocks))

    n_ok, o_ok = decided(new), decided(old)
    n_thr = -float(se_mult) * new["se"] if n_ok else float("nan")
    n = {**new, "threshold": n_thr, "decided": n_ok, "pass": bool(n_ok and new["mean_delta"] < n_thr)}
    bound = old["mean_delta"] + float(forget_tol_se) * old["se"] if o_ok else float("nan")
    o = {**old, "upper_bound": bound, "forget_max": float(forget_max), "decided": o_ok,
         "pass": bool(o_ok and bound <= float(forget_max))}
    decision = (GATE_INCONCLUSIVE if not (n_ok and o_ok) else
                GATE_PROMOTED if (n["pass"] and o["pass"]) else GATE_REJECTED)
    return {"new": n, "old": o, "min_blocks": int(min_blocks), "decision": decision,
            "promoted": decision == GATE_PROMOTED}


def cut_store(store: Store, cut_ns: int, *, enforce_seal: bool = True, seal_policy: SealPolicy | None = None) -> Store:
    """In-memory twin of ``trainer.load_store_cut``: a new Store holding only rows with ``available < cut_ns`` (copies), with
    its own ``data_version``.  A cut beyond the seal of a stream's bar size is refused (``enforce_seal=False``: the
    ``"external"`` seal policy of ``rmf.policy``, like ``load_store_cut(allow_sealed=True)``).  ``seal_policy``: the
    seal dates (``protocol.seal_daily`` / ``seal_intraday``; None = the research dates, as before)."""
    cut = int(cut_ns)
    streams = {}
    for sid in store.streams:
        sd = store.data(sid)
        seal = seal_ns_for(sd.bar_seconds) if seal_policy is None else seal_policy.seal_ns_for(sd.bar_seconds)
        if enforce_seal and cut > seal:
            raise SealViolation(f"{sid}: cut {cut} is beyond the seal {seal} (bar_seconds={sd.bar_seconds})")
        keep = sd.available < cut
        if not keep.any():
            continue
        ct, av, rv = sd.close_time[keep].copy(), sd.available[keep].copy(), sd.revision[keep].copy()
        ov = sd.ohlcv[keep].copy()
        present = np.isfinite(ov[:, :3]).all(axis=1)
        if np.unique(ct).size == ct.size:
            has_rev, first_av = False, av.copy()
        else:
            has_rev = True
            o2 = np.lexsort((rv, av, ct))
            ct2, av2 = ct[o2], av[o2]
            first_av = av2[np.r_[True, ct2[1:] != ct2[:-1]]]
        published = sd.published[keep].copy() if sd.published is not None else None
        streams[sid] = StreamData(sd.instrument_id, float(sd.bar_seconds), ct, av, rv, ov, present, has_rev, first_av,
                                  published)
    return Store(f"{store.name}@<{cut}", store.meta, streams)


def _data_config_of(art: Artifact) -> DataConfig:
    d = dict(art.configs["data"])
    return DataConfig(**{**d, "eval_dh": tuple(tuple(int(v) for v in x) for x in d["eval_dh"]), "delays": tuple(d["delays"]),
                         "placebo_match_keys": tuple(d["placebo_match_keys"])})


def check_compatible(art: Artifact, cfg: Mapping) -> None:
    """Everything that can be checked from the parent artifact and the config alone (before any data is read)."""
    if art.kind != KIND_NET:
        raise UpdateError(f"incremental update needs a neural artifact; the parent is of kind {art.kind!r} "
                          "(the family A ridge reference is refitted, not updated)")
    if art.configs["net"].get("mode") == "placebo":
        raise UpdateError("a placebo control is retrained with its system, it is not updated")
    if art.is_v2 and trainer.artifact_schema_of(cfg) != "v2":
        raise UpdateError("the parent is a schema-v2 artifact (it owns its category vocabulary and trained range); its child "
                          "must be one too: set artifact.schema=v2")
    if cfg["net"]["family"] == "A":
        raise UpdateError("net.family 'A' cannot be updated incrementally")
    if len(art.scope.get("supported") or []) != 1:
        raise UpdateError("the parent's scope must hold exactly one supported entry")
    if len(cfg["panels"]) != 1:
        raise UpdateError("incremental update supports exactly one panel per run (like the trainer)")
    try:
        f_new, f_old = FeatureConfig.from_config(cfg), FeatureConfig(**art.configs["feature"])
    except (TypeError, ValueError) as exc:
        raise UpdateError(f"cannot read the feature configs: {exc}") from exc
    if f_new != f_old or f_new.hash() != f_old.hash():
        raise UpdateError(f"feature config differs from the parent's in {_diff_keys(asdict(f_new), asdict(f_old))}: the "
                          "network would read other inputs than it was trained on")
    l_new, l_old = LabelConfig.from_config(cfg), LabelConfig(**art.configs["label"])
    if l_new != l_old:
        raise UpdateError(f"label config differs from the parent's in {_diff_keys(asdict(l_new), asdict(l_old))}: the label "
                          "version must stay the same")
    d_new, d_old = asdict(DataConfig.from_config(cfg)), asdict(_data_config_of(art))
    if d_old["xs_stats"]:
        keys = DATA_CONTRACT_KEYS + XS_CONTRACT_KEYS
        d_new["xs_peer_universe"] = sorted(d_new["xs_peer_universe"])
        d_old["xs_peer_universe"] = sorted(d_old["xs_peer_universe"])
    elif (cfg.get("update") or {}).get("grow", False):
        keys = DATA_CONTRACT_KEYS                # growth may introduce a neutral XS branch
    else:
        keys = DATA_CONTRACT_KEYS + ("xs_stats",)
    bad = [k for k in keys if _norm(d_new[k]) != _norm(d_old[k])]
    if bad and bool((cfg.get("update") or {}).get("extend_range", False)):
        # update.extend_range: exactly the trained query range may differ, and only by covering the parent's
        range_extension(d_old, d_new)
        bad = [k for k in bad if k not in RANGE_KEYS]
    if bad:
        raise UpdateError(f"data.{bad} differ from the parent's: the window / query / peer contract cannot change "
                          "in an incremental update"
                          + (" (a wider data.horizon_max / more data.delays: update.extend_range=true)"
                             if set(bad) <= set(RANGE_KEYS) else ""))
    pe, pp = cfg["panels"][0], art.configs["panel"]
    if abs(float(pe["bar_seconds"]) - float(pp["bar_seconds"])) > 1e-9:
        raise UpdateError(f"panel bar_seconds {pe['bar_seconds']} != the parent's {pp['bar_seconds']}")
    if str(pe["name"]) != str(pp["name"]):
        raise UpdateError(f"panel name {pe['name']!r} != the parent's {pp['name']!r} (the name selects the PROTOCOL §8 "
                          "weights; parent and child must be scored with the same ones)")
    # the parent's fitted calibration names the weight table it was selected and calibrated with (also for artifacts
    # whose configs still carry the default version); the child is looked up by the config's version
    p_wv = (art.calibration or {}).get("weights_version")
    c_wv = (cfg.get("calibration") or {}).get("weights_version")
    if p_wv is not None and c_wv is not None and c_wv != p_wv:
        raise UpdateError(f"calibration.weights_version {c_wv!r} != the parent's "
                          f"{p_wv!r} (parent and child must be scored with the same PROTOCOL §8 weights; set "
                          f"calibration.weights_version and --weights to the parent's table)")


def _check_net(art: Artifact, cfg: Mapping, prep: Prepared, *, grow: bool = False) -> NetConfig:
    """The network the trainer will build from ``cfg`` and this data must be the parent's (same tensors, same meaning).
    ``grow`` (``update.grow``): the keys of :data:`GROW_NET_KEYS` may differ (:func:`net_growth_keys` names them)."""
    try:
        ncfg = net_config_from(cfg["net"], prep.meta, n_features=prep.n_features, n_q=prep.n_q,
                               slot_season=prep.slot_season, funding_state=prep.funding_state)
    except ValueError as exc:
        raise UpdateError(f"invalid net config: {exc}") from exc
    new, old = ncfg.to_dict(), dict(art.configs["net"])
    if _norm(new.get("cat_vocab_sizes")) != _norm(old.get("cat_vocab_sizes")):
        raise UpdateError(f"the store's category vocabulary sizes {new.get('cat_vocab_sizes')} differ from the parent's "
                          f"{old.get('cat_vocab_sizes')}: new categories are a new data kind (adapt), not an incremental update")
    widen = GROW_WIDEN_KEYS if grow and new.get("scale_hidden_splits") else ()      # L37: declared by the child
    bad = _diff_keys(new, old, ignore=NET_TRAINING_ONLY_KEYS + (GROW_NET_KEYS if grow else ()) + widen)
    if bad:
        raise UpdateError(f"net config differs from the parent's in {bad}: the architecture must be identical"
                          + (f" (update.grow admits only {GROW_NET_KEYS})" if grow else
                             " (blocks ADDED to the parent's network: update.grow=true)"))
    if widen:
        # the child's blocks must CONTAIN the parent's evaluation: the parent's own splits, then the parent's width
        o_w, n_w = int(old.get("scale_hidden", SCALE_HIDDEN)), int(new.get("scale_hidden", SCALE_HIDDEN))
        o_s = [int(x) for x in old.get("scale_hidden_splits", [])]
        n_s = [int(x) for x in new.get("scale_hidden_splits", [])]
        if (o_w, o_s) != (n_w, n_s) and not (n_w > o_w and n_s[:len(o_s) + 1] == o_s + [o_w]):
            raise UpdateError(f"update.grow: a wider scale MLP must keep the parent's block structure -- net.scale_hidden "
                              f"above the parent's {o_w} (got {n_w}) and net.scale_hidden_splits beginning with the "
                              f"parent's splits followed by its width, {o_s + [o_w]} (got {n_s}): only then are the "
                              "parent's units computed by the parent's own operations")
    return ncfg


def net_growth_keys(art: Artifact, ncfg: NetConfig) -> list[str]:
    """The ``net.*`` keys in which the child's network differs from the parent's (training-only keys aside)."""
    return _diff_keys(ncfg.to_dict(), dict(art.configs["net"]), ignore=NET_TRAINING_ONLY_KEYS)


# =================================================================================================
# main entry
# =================================================================================================
def settle_stop(out: Path, exc, *, finished_file: str) -> None:
    """``rmf.controls``: what a stopped update / fine-tune leaves.  ``exc.checkpoint`` = the newest complete checkpoint of
    the trainer run in ``out`` (None: the fit had not begun); ``exc.resumable`` = the call with ``resume=True`` continues
    (a checkpoint exists, or the trainer's ``training.json`` is written and only this module's report is missing; never
    when ``finished_file`` -- this module's own report -- exists, which a stop never leaves behind)."""
    exc.out_dir = str(out)
    ck = trainer.newest_checkpoint(out) if out.is_dir() else None
    exc.checkpoint = None if ck is None else str(ck)
    exc.resumable = bool(out.is_dir() and not (out / finished_file).exists()
                         and (ck is not None or (out / "training.json").exists()))
    if out.is_dir():
        for p in out.glob("*.tmp"):
            p.unlink(missing_ok=True)


def incremental_update(parent, config: Mapping, out_dir, *, device: str, new_start, new_end, old_eval_start, old_eval_end,
                       weights: ProtocolWeights | str | os.PathLike | None = None, store: Store | None = None,
                       hooks: Mapping[str, Callable] | None = None, meta: Mapping | None = None,
                       trials_path: str | os.PathLike | None = None, resume: bool = False,
                       controls=None) -> UpdateReport:
    """:func:`_incremental_update` (the update itself, below) under ``controls`` (``rmf.controls.TrainControls``; None =
    the update of before, bit for bit): progress events, a cooperative cancel (also inside the parent / child scoring
    passes) and the step-checkpoint cadence of the training.  A stop raises ``rmf.controls.TrainingStopped`` with
    ``resumable`` / ``checkpoint`` (:func:`settle_stop`); no child artifact, report or registry entry is left."""
    from . import controls as CTL

    with preserve_torch_runtime(), CTL.session(controls):
        try:
            return _incremental_update(parent, config, out_dir, device=device, new_start=new_start, new_end=new_end,
                                       old_eval_start=old_eval_start, old_eval_end=old_eval_end, weights=weights,
                                       store=store, hooks=hooks, meta=meta, trials_path=trials_path, resume=resume)
        except CTL.TrainingStopped as exc:
            settle_stop(Path(out_dir), exc, finished_file=REPORT_FILE)
            raise


def _incremental_update(parent, config: Mapping, out_dir, *, device: str, new_start, new_end, old_eval_start,
                        old_eval_end, weights: ProtocolWeights | str | os.PathLike | None = None,
                        store: Store | None = None, hooks: Mapping[str, Callable] | None = None,
                        meta: Mapping | None = None, trials_path: str | os.PathLike | None = None,
                        resume: bool = False) -> UpdateReport:
    """Continue the training of the artifact ``parent`` on ``[new_start, new_end)`` (see the module docstring).

    ``parent``: path of the parent ``model.rmf``.  ``config``: the full merged config (``load_config(..., command="update")``);
    it must describe the parent's features / labels / network / data window, its ``panels[0]`` names the store (or pass an
    in-memory ``store=``), its ``update.*`` keys set the learning rate, epochs, replay and validation fractions, and its
    ``train.*`` keys the rest of the loop (``train.lr`` / ``train.max_epochs`` are replaced by ``update.lr`` /
    ``update.epochs``; ``split`` is replaced by the spans derived here).  Times: tz-aware ISO-8601 or int64 UTC ns.

    Span rules: ``old_eval_end <= new_start`` (the old block is old); ``new_start >=`` the parent's training end (replay and
    new data are disjoint); the validation block starts at or after the end of the parent's selection span (the parent never
    used it, so the epoch-0 comparison is fair).  Recommended old block: the parent's own selection span (held out from the
    parent's weights and never replayed).

    ``hooks``: the trainer's hooks (``anchors(kind, items)`` also receives ``"replay"`` and ``"old_eval"``),
    ``stop_after_epoch``, ``epoch_end``.  ``resume=True`` continues an interrupted update in the same ``out_dir``.
    Existing non-empty output directories are refused.  Nothing is registered or promoted.
    """
    t_start = time.time()
    hooks = dict(hooks or {})
    out = Path(out_dir)
    parent_path = Path(parent)
    if resume:
        if not (out.exists() and any(out.iterdir())):
            raise FileNotFoundError(f"nothing to resume in {out}")
        if (out / REPORT_FILE).exists():
            raise UpdateError(f"{out} holds a finished update ({REPORT_FILE}); it is never extended")
    elif out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty (runs are never overwritten)")
    if not parent_path.is_file():
        raise FileNotFoundError(f"parent artifact not found: {parent_path}")
    parent_sha = file_sha256(parent_path)
    art = load_artifact(parent_path)                               # verifies the digest and the model id

    cfg = validate_config(json.loads(json.dumps(config)), command="update")
    trainer.pin_parent_semantics(cfg["net"], art.configs["net"])
    if cfg.get("device", {}).get("name") not in (None, device):
        raise UpdateError(f"device argument {device!r} != config device.name {cfg['device']['name']!r}")
    ucfg = cfg["update"]
    opts = update_options(ucfg)
    check_compatible(art, cfg)

    # ---- spans ----------------------------------------------------------------------------------------------
    ns0, ns1 = _ns(new_start, "new_start"), _ns(new_end, "new_end")
    os0, os1 = _ns(old_eval_start, "old_eval_start"), _ns(old_eval_end, "old_eval_end")
    if ns1 <= ns0:
        raise UpdateError("empty new period (new_end <= new_start)")
    if os1 <= os0:
        raise UpdateError("empty old evaluation block (old_eval_end <= old_eval_start)")
    if os1 > ns0:
        raise UpdateError("the old evaluation block must end at or before new_start (it measures the OLD period)")
    p_train = [int(v) for v in art.scope["train_span"]]
    p_sel = [int(v) for v in (art.scope.get("selection_span") or art.scope["validation_span"])]
    if ns0 < p_train[1]:
        raise UpdateError(f"new_start {_iso(ns0)} lies inside the parent's training span (ends {_iso(p_train[1])}): the new "
                          "period must start at or after it (older data enters only as replay)")
    val_start = validation_start_ns(ns0, ns1, float(ucfg["validation_fraction"]))
    if not (ns0 < val_start < ns1):
        raise UpdateError("the new period is too short to split into a training and a validation block")
    from .artifact import information_end
    previous_end = information_end(art.scope)
    if val_start < previous_end:
        raise UpdateError(f"the validation block would start at {_iso(val_start)}, before the end of the parent's selection "
                          f"span {_iso(previous_end)}: the parent has already used that data, so comparing it with the child "
                          "there would not be fair (move new_end later or lower update.validation_fraction)")
    # (update.accept_fraction > 0): the chronologically last part of the validation block ACCEPTS, the rest
    # SELECTS the epoch -- the trainer's selection slice ends at acc_start (labels purged there), so the acceptance
    # statistic is taken on rows that neither selected the epoch nor fitted the child's calibration
    acc_start = None
    if opts["accept_fraction"] > 0.0:
        acc_start = validation_start_ns(val_start, ns1, opts["accept_fraction"])
        if not (val_start < acc_start < ns1):
            raise UpdateError("update.accept_fraction: the validation block is too short to split into a selection and an "
                              "acceptance block")
    sel_end = ns1 if acc_start is None else acc_start               # the end of the trainer's selection slice

    # ---- data: physically cut at new_end (the trainer's own set-up, rmf.trainer.prepare_run, on the update's spans) ----
    tcfg = cfg["train"]
    pe = cfg["panels"][0]
    # protocol.seal_policy (rmf.policy): "research" (default) = the refusals below, unchanged; "external" = no research
    # seal (the trainer still measures sealed_data_used and marks the child scope.research_evidence=false)
    seal_policy = SealPolicy.from_config(cfg)
    seal = seal_policy.seal_ns_for(float(pe["bar_seconds"]))    # the policy's dates (default: the research dates)
    if seal_policy.enforced and ns1 > seal:
        raise SealViolation(f"new_end {_iso(ns1)} is beyond the seal {_iso(seal)} of bar_seconds={pe['bar_seconds']}")
    # the config the trainer runs: the update's learning rate / epochs / spans; a staged fit is a training from scratch
    # (off here), the anchor is the parent (update.anchor_l2)
    eff = json.loads(json.dumps(cfg))
    eff["train"]["lr"] = float(ucfg["lr"])
    eff["train"]["max_epochs"] = int(ucfg["epochs"])
    eff["train"]["stage_a_epochs"], eff["train"]["stage_a_lr"] = 0, 0.0
    eff["train"]["anchor_l2"] = opts["anchor_l2"]
    eff["train"]["ewc_lambda"] = float(opts.get("ewc_lambda", 0.0))
    eff["train"]["lora_rank"] = int(opts.get("lora_rank", 0))
    if str(opts.get("peft_mode", "lora")) != "lora":          # default omitted: the train config stays hash-equal
        eff["train"]["peft_mode"] = str(opts["peft_mode"])
    if opts.get("readout", "inherit") != "inherit":      # the location read-out refit after the update's fine-tune:
        eff["train"]["loc_readout"] = opts["readout"]    # "recursive" = forgetting-factor RLS (adapt_layers.RecursiveRidge)
    eff["split"] = {"train_start": _iso(ns0), "train_end": _iso(val_start), "validation_start": _iso(val_start),
                    "validation_end": _iso(sel_end)}
    # the data reach new_end in every case (the acceptance block is scored here; the trainer cuts its copy at sel_end)
    eff_data = eff if acc_start is None else {**eff, "split": dict(eff["split"], validation_end=_iso(ns1))}
    t0 = time.time()
    # determinism switches, the store cut at new_end (an in-memory store is cut here, before any feature is computed),
    # features, the panel, the seal guard and the evaluation weights: the trainer's own first step
    # (trainer.prepare_run; nothing is written, the output directory is not touched), so this set-up exists once.  A
    # schema-v2 parent's category vocabulary replaces the store's lists (a value the parent never
    # saw is UNKNOWN; the child records the same vocabulary).  The training below (trainer.train) is given this data.
    run = trainer.prepare_run(eff_data, out, device=device, resume=resume, meta=meta, weights=weights,
                              store=None if store is None else cut_store(store, ns1, enforce_seal=seal_policy.enforced,
                                                                         seal_policy=seal_policy),
                              cat_vocab=art.cat_vocab, t_start=t_start)
    prep, panel, dcfg, lcfg, wts, dev = run.prep, run.panel, run.dcfg, run.lcfg, run.wts, run.dev
    loaded_max = run.loaded_max
    if loaded_max >= ns1:
        raise UpdateError("data at/after new_end was loaded (cut failed)")
    ncfg = _check_net(art, cfg, prep, grow=opts["grow"])
    warnings: list[str] = []
    contract = context_contract(panel, prep)
    if contract != art.scope["supported"][0]["context_contract"]:
        raise UpdateError(f"context contract {contract!r} != the parent's {art.scope['supported'][0]['context_contract']!r}: "
                          "context streams of another bar size are a new data kind (adapt), not an incremental update")
    vocab = prep.meta.vocab
    # the vocabulary the parent records: the v2 header field, else the one an earlier update child wrote into its configs
    parent_vocab = art.cat_vocab if art.cat_vocab is not None else art.configs.get("cat_vocab")
    if parent_vocab is not None:
        if _norm(parent_vocab) != _norm(vocab):
            raise UpdateError("the store's category vocabulary differs from the one the parent was trained with (the "
                              "category codes would point at other embeddings)")
    else:
        warnings.append("the parent artifact does not record its category vocabulary: only the vocabulary SIZES could be "
                        "checked against the store; the child records the vocabulary it was updated with")

    # ---- anchors ---------------------------------------------------------------------------------------------
    seed = int(tcfg["seed"])
    train_stride = int(tcfg.get("row_stride", 0)) or None
    # (a bar that is not the last one visible at its own availability -- bars published at the same instant -- is no anchor:
    # build_batch refuses it; the trainer's own anchors follow the same rule)
    new_items = anchors_for(prep, panel, ns0, val_start, dcfg, stride=train_stride, visible_only=True)
    # the blocks models are compared on follow the trainer's selection rule (train.selection_stride / selection_max_rows;
    # default: data.row_stride with the data anchor mode, as before) -- the validation block IS the trainer's selection slice
    val_items, _ = trainer.selection_items(prep, panel, val_start, sel_end, dcfg, eff["train"])
    val_items, sel_end, _ = trainer._selection_prefix(val_items, sel_end, eff["train"])
    old_items, _ = trainer.selection_items(prep, panel, os0, os1, dcfg, eff["train"])
    acc_items = []                           # the acceptance block (update.accept_fraction > 0)
    if acc_start is not None:
        acc_items, _ = trainer.selection_items(prep, panel, acc_start, ns1, dcfg, eff["train"])
        if not acc_items:
            raise UpdateError("no anchors in the acceptance block (update.accept_fraction)")
    span_bars = max_label_bars(dcfg)
    replay_candidates = trainer.anchor_arrays(prep, panel, p_train[0], p_train[1], dcfg, stride=train_stride)
    pool = matured_anchors(prep, replay_candidates, span_bars, p_train[1], label_cfg=lcfg,
                           required_spans=trainer.mature_query_spans(dcfg))
    if not new_items:
        raise UpdateError("no training anchors in the new training block")
    if not val_items:
        raise UpdateError("no anchors in the validation block")
    if not old_items:
        raise UpdateError("no anchors in the old evaluation block")
    f_req = float(ucfg["replay_fraction"])
    replay_items = replay_sample(pool, len(new_items), f_req, seed)
    if resume and any((out / name).is_file() for name in ("last.pt", trainer.LAST_PREV_FILE)):
        record = trainer.load_last_checkpoint(out).get("explicit_anchors")
        saved = None if record is None else trainer.AnchorArray.from_checkpoint_record(record).tolist()
        if saved is None or saved != sorted(replay_items + new_items, key=lambda t: (t[2], t[0], t[1])):
            legacy_pool = matured_anchors(prep, replay_candidates, span_bars, p_train[1])
            legacy = replay_sample(legacy_pool, len(new_items), f_req, seed)
            if saved is None or saved == sorted(legacy + new_items, key=lambda t: (t[2], t[0], t[1])):
                pool, replay_items = legacy_pool, legacy
    n_want = int(round(len(new_items) * f_req / (1.0 - f_req)))
    if len(replay_items) < n_want:
        warnings.append(f"the replay pool holds {len(pool)} matured anchors, fewer than the {n_want} that "
                        f"update.replay_fraction={f_req} asks for; all of them are replayed")
    train_items = sorted(replay_items + new_items, key=lambda t: (t[2], t[0], t[1]))
    if "anchors" in hooks:
        hooks["anchors"]("replay", list(replay_items))
        hooks["anchors"]("old_eval", list(old_items))
    if os0 < p_train[1] and os1 > p_train[0]:
        warnings.append("the old evaluation block overlaps the parent's training span: the parent was trained on it and "
                        "replay samples may come from it, so the regression check understates forgetting there")
    t_data = time.time() - t0

    # ---- lineage of the child ---------------------------------------------------------------------------------
    spans = {"new": [ns0, ns1], "new_train": [ns0, val_start], "validation": [val_start, ns1], "replay": p_train,
             "old_eval": [os0, os1], "parent_train": p_train, "parent_selection": p_sel, "purge_boundary": val_start,
             "max_label_bars": span_bars}
    if acc_start is not None:                # (absent at the default: the spans of before)
        spans.update(selection=[val_start, acc_start], acceptance=[acc_start, ns1])
    settings = {"lr": float(ucfg["lr"]), "epochs": int(ucfg["epochs"]), "replay_fraction": f_req,
                "validation_fraction": float(ucfg["validation_fraction"]), "seed": seed}
    # the non-default update options are part of the child's identity (configs["update"]); at the defaults the settings
    # are the earlier ones exactly
    if opts["gate"] != "strict":
        settings["gate"] = {"mode": opts["gate"], "se_mult": opts["gate_se_mult"], "forget_tol_se": opts["forget_tol_se"],
                            "block_days": opts["gate_block_days"]}
        if opts["gate"] == "se_bound":       # the pre-declared tolerance and the fewest blocks of a decision
            settings["gate"].update(forget_max=opts["forget_max"], min_blocks=opts["gate_min_blocks"])
    if acc_start is not None:
        settings["accept_fraction"] = opts["accept_fraction"]
    if opts["trainable"] != "all":
        settings["trainable"] = opts["trainable"]
    if opts["anchor_l2"] > 0.0:
        settings["anchor_l2"] = opts["anchor_l2"]
    if opts["extend_range"]:                 # the parent's and the child's trained range (the child's covers the parent's)
        settings["extend_range"] = range_extension(asdict(_data_config_of(art)), asdict(dcfg))
    lineage = {
        "parent_model_id": art.model_id, "update_kind": UPDATE_KIND,
        "scope": {"parent_validated": list(art.scope.get("validated") or []), "train_span": [p_train[0], val_start],
                  **({"acceptance_span": [acc_start, ns1], "available_from": int(loaded_max)}
                     if acc_start is not None else {}),
                  "seen_economic_ids": art.scope["seen_economic_ids"],
                  "data_versions": {"train": prep.data_version, "parent_train": (art.scope.get("data_versions") or {}).get("train")},
                  # (scope.versions of the child is the running code's -- trainer.finalize; the parent's code versions
                  # are kept here, outside the model id)
                  "update": {"kind": UPDATE_KIND, "parent_model_id": art.model_id, "spans": spans,
                             "parent_versions": copy.deepcopy(art.scope.get("versions") or {})},
                  # a parent that is not research-protocol evidence (rmf.policy) never has a child that is
                  **({} if is_research_evidence(art.scope) else {"research_evidence": False})},
        "configs": {"update": {"kind": UPDATE_KIND, "parent_model_id": art.model_id, "settings": settings, "spans": spans},
                    "cat_vocab": vocab},
        "meta": {"update_kind": UPDATE_KIND, "parent_model_id": art.model_id, "n_new_train": len(new_items),
                 "n_replay": len(replay_items)},
    }

    # ---- scoring (the trainer's selection scoring; the same network build as the trainer's) -----------------
    bsz = int(dcfg.batch)
    eval_seed = seed + 1_000_003
    net = trainer.build_net(ncfg, dcfg, eff, dev)
    # the weights the fit starts from: the parent's own tensors; with update.grow the parent's tensors inside the grown
    # network (new blocks at their zero-output initial values) -- the SAME function, proven below on both blocks
    init_tensors, growth, grown_rows = art.tensors, None, {}
    if opts["grow"]:
        init_tensors, growth = grown_tensors(net, art.tensors)
        growth["net_keys"] = net_growth_keys(art, ncfg)
        if opts["grow_trainable"] == "new" and not growth["new_tensors"]:
            raise UpdateError("update.grow_trainable='new': the child's network has no tensor the parent lacks")
        if opts["grow_trainable"] == "new" and growth.get("widened"):
            raise UpdateError(WIDEN_NEEDS_ALL)
        settings["grow"] = {"net_keys": list(growth["net_keys"]), "new_tensors": list(growth["new_tensors"]),
                            "padded_rows": dict(growth["padded_rows"]), "trainable": opts["grow_trainable"]}
        if growth.get("widened"):                # L37 (absent without a widened tensor: the earlier settings exactly)
            settings["grow"]["widened"] = dict(growth["widened"])

    from .external_signals import feed_from_config
    feeds = {}

    def external_at(end_ns):
        if end_ns not in feeds:
            feeds[end_ns] = feed_from_config(eff, split_end_ns=end_ns)
        return feeds[end_ns]

    def rows_of(tensors: Mapping, items: Sequence[tuple], start_ns: int, end_ns: int) -> dict:
        """The trainer's selection pass of ``tensors`` on a block."""
        trainer.load_init_tensors(net, tensors)
        return selection_pass(net, prep, panel, items, dcfg, lcfg, exit_before_ns=end_ns, split_start_ns=start_ns,
                              device=dev, placebo=False, eval_seed=eval_seed, batch_size=bsz * 4, collect=True,
                              external=external_at(end_ns))

    parent_rows: dict[str, dict] = {}                              # update.gate="se": the parent's per-row losses

    def score(model: Artifact, items: Sequence[tuple], start_ns: int, end_ns: int, keep_as: str | None = None,
              tensors: Mapping | None = None) -> dict:
        res = rows_of(model.tensors if tensors is None else tensors, items, start_ns, end_ns)
        # the trainer's selection score (train.selection_spread), so the epoch-0 check compares like with like
        raw = balanced_score(wts, panel.name, trainer.spread_adjusted_per_dh(
            str(eff["train"].get("selection_spread", "raw")), res["rows"], res["per_dh"], prep, (start_ns, end_ns)))
        if res["rows"] is None or not math.isfinite(raw):
            raise UpdateError(f"no scorable label in the block [{_iso(start_ns)}, {_iso(end_ns)})")
        if keep_as is not None and opts["gate"] in SE_GATES:
            parent_rows[keep_as] = _loss_rows(res)
        if keep_as is not None and growth is not None:
            grown_rows[keep_as] = res["rows"]
        per_cal = calibrated_per_dh(res["rows"], model.calibration, prepared=prep)
        out = ({"score_unadjusted": balanced_score(wts, panel.name, res["per_dh"])}
               if str(eff["train"].get("selection_spread", "raw")) != "raw" else {})
        return {**out, "model_id": model.model_id, "score": raw, "score_calibrated": balanced_score(wts, panel.name, per_cal),
                "per_dh": {f"{d},{h}": v for (d, h), v in res["per_dh"].items()},
                "per_dh_calibrated": {f"{d},{h}": v for (d, h), v in per_cal.items()},
                "rows": {f"{d},{h}": v for (d, h), v in res["counts"].items()}, "n_anchors": len(items)}

    t0 = time.time()
    from . import controls as CTL

    CTL.emit("update_scoring", out_dir=str(out))
    before_old = score(art, old_items, os0, os1, keep_as="old", tensors=init_tensors)
    before_new = score(art, val_items, val_start, sel_end, keep_as="new", tensors=init_tensors)
    if acc_start is not None:                # the parent on the acceptance block (the gate's new side)
        score(art, acc_items, acc_start, ns1, keep_as="accept", tensors=init_tensors)
    if growth is not None:
        # update.grow: the grown network at its start must BE the parent -- the parent's own network (its own config and
        # tensors) and the grown one give the same rows on both comparison blocks, number for number; else no update
        p_net = trainer.build_net(NetConfig.from_dict(art.configs["net"]), dcfg, eff, dev)
        trainer.load_init_tensors(p_net, art.tensors)
        growth["epoch0_equals_parent"] = {}
        for name, items, lo, hi in (("new", val_items, val_start, sel_end), ("old", old_items, os0, os1)):
            ref = selection_pass(p_net, prep, panel, items, dcfg, lcfg, exit_before_ns=hi, split_start_ns=lo, device=dev,
                                 placebo=False, eval_seed=eval_seed, batch_size=bsz * 4, collect=True,
                                 external=external_at(hi))["rows"]
            chk = same_rows(ref, grown_rows[name])
            growth["epoch0_equals_parent"][name] = chk
            if not chk["equal"]:
                raise UpdateError(f"update.grow: the grown network does not reproduce the parent on the {name} block "
                                  f"({chk['rows']} rows, max |difference| {chk['max_abs_diff']}); net keys changed: "
                                  f"{growth['net_keys']}, new tensors: {growth['new_tensors'][:8]}.  Only blocks whose "
                                  "output is exactly 0 at their initial value can be added to a trained model")
        del p_net
        grown_rows.clear()
    t_before = time.time() - t0

    # the gate's new side: the validation block (= the trainer's selection slice) or, with update.accept_fraction, the
    # acceptance block after it
    new_side = ("new", val_items, val_start, sel_end) if acc_start is None else ("accept", acc_items, acc_start, ns1)

    def se_gate_hook(fit_run) -> dict:
        """``update.gate="se"`` / ``"se_bound"`` (the trainer's ``before_finalize`` hook: the fit is complete, nothing is
        written yet): the epoch the trainer selected is the candidate; it is promoted only through :func:`se_gate` /
        :func:`bound_gate`."""
        bounded = opts["gate"] == "se_bound"
        rep_ = {"mode": opts["gate"], "se_mult": opts["gate_se_mult"], "forget_tol_se": opts["forget_tol_se"],
                "block_days": opts["gate_block_days"], "candidate_epoch": int(fit_run.state["best_epoch"]),
                "statistic": "PROTOCOL section 8 balanced mean of the paired per-row sCRPS differences candidate - parent; "
                             "SE clustered in time blocks of the as-of"}
        if bounded:
            rep_.update(forget_max=opts["forget_max"], min_blocks=opts["gate_min_blocks"])
        if acc_start is not None:
            rep_.update(selection_block=[val_start, acc_start], acceptance_block=[acc_start, ns1])
        reject = None
        if fit_run.state["best_epoch"] > 0:                        # the candidate: the epoch the trainer selected
            cand, _ = trainer.selected_candidate(fit_run)
            stats = {}
            for name, items, lo, hi in (new_side, ("old", old_items, os0, os1)):
                c, p = _loss_rows(rows_of(cand, items, lo, hi)), parent_rows[name]
                stats[name] = paired_block_stat(_paired_gate_delta(c, p), p["d"], p["h"], p["asof"], wts, panel.name,
                                                opts["gate_block_days"])
            if bounded:
                rep_.update(bound_gate(stats[new_side[0]], stats["old"], se_mult=opts["gate_se_mult"],
                                       forget_tol_se=opts["forget_tol_se"], forget_max=opts["forget_max"],
                                       min_blocks=opts["gate_min_blocks"]))
            else:
                rep_.update(se_gate(stats[new_side[0]], stats["old"], se_mult=opts["gate_se_mult"],
                                    forget_tol_se=opts["forget_tol_se"]))
            if bounded and rep_["decision"] == GATE_INCONCLUSIVE:
                reject = ("update.gate='se_bound': inconclusive -- fewer than update.gate_min_blocks time blocks (or no "
                          "finite standard error) on the new or the old block; the parent is kept")
                rep_["reason"] = reject
            elif bounded and not rep_["promoted"]:
                reject = ("update.gate='se_bound': the candidate is not better than the parent by gate_se_mult standard "
                          "errors on the new block" if not rep_["new"]["pass"] else
                          "update.gate='se_bound': the upper bound of the old-block degradation (mean + forget_tol_se * "
                          "SE) exceeds update.forget_max")
                rep_["reason"] = reject
            elif not rep_["promoted"]:
                reject = ("update.gate='se': the candidate is not better than the parent by gate_se_mult standard "
                          "errors on the validation block" if not rep_["new"]["pass"] else
                          "update.gate='se': the candidate is worse than the parent by more than forget_tol_se "
                          "standard errors on the old block")
                rep_["reason"] = reject
        else:
            rep_.update(new=None, old=None, promoted=False,
                        reason="no epoch scored below the parent on the validation block")
            if bounded:
                rep_["decision"] = GATE_REJECTED
        return {"reject": reject, "report_extra": {GATE_REPORT_KEY: _clean(rep_)}}

    # ---- training: the trainer's loop, warm-started from the parent (the gate runs before its final step) -----
    t0 = time.time()
    if resume and (out / "training.json").exists():                # crashed between the trainer's report and ours
        tr = json.loads((out / "training.json").read_text(encoding="utf-8"))
    else:
        fit_hooks = dict(hooks)
        if opts["gate"] in SE_GATES:
            fit_hooks["before_finalize"] = se_gate_hook
        if opts["trainable"] != "all":
            lineage["trainable"] = opts["trainable"]
        if growth is not None and opts["grow_trainable"] == "new":     # only the tensors the parent did not have train
            lineage["trainable"], lineage["new_tensors"] = "new", list(growth["new_tensors"])
            if (art.is_v2 and art.variant == "SELF" and ncfg.mode != "self"
                    and all(n.startswith("xs.") for n in growth["new_tensors"])):
                # a relational term trained on top of a byte-equal SELF parent: the header names that base
                lineage["v2"] = {"base_model_id": art.model_id}
        # (rmf.rel_acceptance): a REL parent's acceptance policy pins the rows of every market it does not
        # admit through the update (also on resume: the lineage is rebuilt the same way), and the child carries it
        RA.attach(lineage, art)
        tr = trainer.train(eff, out, device=device, resume=resume, meta=meta, weights=wts, trials_path=trials_path,
                           hooks=fit_hooks, prepared=prep, init_tensors=init_tensors, train_items=train_items,
                           lineage=lineage)
    gate_rep = tr.get(GATE_REPORT_KEY)
    t_train = time.time() - t0

    n_new, n_rep = len(new_items), len(replay_items)
    anchors_rep = {"new_train": n_new, "replay": n_rep, "replay_pool": len(pool), "validation": len(val_items),
                   "old_eval": len(old_items), "train_total": len(train_items),
                   "replay_fraction_realised": n_rep / max(n_new + n_rep, 1), "train_stride": train_stride or dcfg.row_stride,
                   "eval_stride": dcfg.row_stride}
    common = dict(kind=UPDATE_KIND, parent_model_id=art.model_id, parent_path=str(parent_path), parent_sha256=parent_sha,
                  out_dir=str(out), spans=spans, anchors=anchors_rep, settings=settings, data_version=prep.data_version,
                  spans_iso={k: [_iso(v[0]), _iso(v[1])] for k, v in spans.items() if isinstance(v, list)},
                  max_available_loaded=int(loaded_max), device_report=device_report(dev), weights_version=wts.version,
                  parent_validated=list(art.scope.get("validated") or []), warnings=warnings)
    if tr.get("interrupted"):                                      # stop_after_epoch hook: nothing is final, resumable
        return UpdateReport(outcome=OUTCOME_INTERRUPTED, parent_unchanged=file_sha256(parent_path) == parent_sha,
                            child_model_id=None, artifact_path=None, epochs_run=int(tr["epoch"]), best_epoch=-1, history=[],
                            old_block_regression_check=None, new_validation_block=None, duration_s=time.time() - t_start,
                            timings={"data_s": t_data, "before_s": t_before, "train_s": t_train}, config_hash=None, **common)

    ep0 = tr["epoch0"].get("scrps", tr["epoch0"]["selection_score"])
    if not math.isclose(ep0, before_new["score"], rel_tol=1e-9, abs_tol=1e-12):
        raise UpdateError(f"internal inconsistency: the trainer's epoch-0 score {ep0!r} != the parent's score on the "
                          f"validation block {before_new['score']!r}")
    t0 = time.time()
    CTL.emit("update_scoring", out_dir=str(out), checkpoint=str(out / "last.pt"))
    if tr.get("initial_kept"):
        outcome, child_id, child_path = OUTCOME_PARENT_KEPT, None, None
        after_old, after_new = dict(before_old), dict(before_new)
        if (out / ARTIFACT_FILE).exists():
            raise UpdateError("internal inconsistency: an artifact was written although the parent was kept")
    else:
        outcome, child_path = OUTCOME_UPDATED, out / ARTIFACT_FILE
        child = load_artifact(child_path)
        child_id = child.model_id
        if (child.parent_model_id != art.model_id or child.update_kind != UPDATE_KIND or child.scope["validated"] != []
                or child_id == art.model_id or child_id != tr["model_id"]):
            raise UpdateError("internal inconsistency: the child artifact does not carry the expected lineage")
        after_old = score(child, old_items, os0, os1)
        after_new = score(child, val_items, val_start, sel_end)
        if not math.isclose(after_new.get("score_unadjusted", after_new["score"]), tr["selection"]["raw_score"],
                            rel_tol=1e-9, abs_tol=1e-12):
            raise UpdateError("internal inconsistency: the child's validation score differs from the trainer's")
    t_after = time.time() - t0

    def block(span, before, after, extra: Mapping) -> dict:
        ch, chc = after["score"] - before["score"], after["score_calibrated"] - before["score_calibrated"]
        return {"span": list(span), "is_test_set": False, "scoring": SCORE_NOTE, "before": before, "after": after,
                "change": ch, "change_calibrated": chc, "relative_change": ch / before["score"] if before["score"] else None,
                **extra}

    old_block = block((os0, os1), before_old, after_old, {
        "purpose": "regression (forgetting) diagnostic: the same old block scored with the parent (before) and with the "
                   "resulting model (after); it is not a new test set and proves nothing about future performance",
        "regressed": bool(after_old["score"] > before_old["score"]),
        "overlaps_parent_train_span": bool(os0 < p_train[1] and os1 > p_train[0]),
        "overlaps_parent_selection_span": bool(os0 < p_sel[1] and os1 > p_sel[0])})
    new_block = block((val_start, sel_end), before_new, after_new, {
        "purpose": "the validation block of the update: it selected the best epoch (epoch 0 = the parent) and fitted the "
                   "child's calibration, so the child's numbers here are optimistic; it is not a test set",
        "used_for_selection": True, "child_calibration_fitted_here": outcome == OUTCOME_UPDATED,
        "improved": bool(after_new["score"] < before_new["score"])})

    parent_unchanged = file_sha256(parent_path) == parent_sha
    if not parent_unchanged:
        raise UpdateError(f"the parent artifact {parent_path} changed during the update (SHA-256 mismatch)")
    history = [{"epoch": 0, "candidate": "parent", **tr["epoch0"]}] + list(tr["history"])
    rep = UpdateReport(outcome=outcome, parent_unchanged=True, child_model_id=child_id,
                       artifact_path=None if child_path is None else str(child_path), epochs_run=int(tr["epochs_run"]),
                       best_epoch=int(tr["best_epoch"]), history=history, old_block_regression_check=old_block,
                       new_validation_block=new_block, duration_s=time.time() - t_start,
                       timings={"data_s": t_data, "before_s": t_before, "train_s": t_train, "after_s": t_after},
                       config_hash=tr.get("config_hash", config_hash(eff)), gate=gate_rep, growth=growth,
                       registry_entry=None if child_path is None else candidate_entry(child_path), **common)
    tmp = out / (REPORT_FILE + ".tmp")
    tmp.write_text(json.dumps(rep.to_dict(), indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, out / REPORT_FILE)
    return rep


def register_report(report, registry_dir, *, actor: str | None = None, note: str | None = None) -> dict | None:
    """Register the child of a finished update / fine-tune as a CANDIDATE in the registry at ``registry_dir``
    (``rmf.registry``; never promoted).  ``report``: an :class:`UpdateReport` or a report dict with ``artifact_path``.
    Returns the registry entry, or None when the parent was kept (there is no child to register).  The run directory is
    not touched: the registry's own append-only log is the record."""
    path = report.artifact_path if isinstance(report, UpdateReport) else report.get("artifact_path")
    if path is None:
        return None
    return register_candidate(registry_dir, path, actor=actor, note=note)


# =================================================================================================
# CLI
# =================================================================================================
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rmf.update", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parent", required=True, help="parent model.rmf")
    ap.add_argument("--config", required=True, help="experiment config (merged with the defaults; update.* keys apply)")
    ap.add_argument("--out", required=True, help="new output directory (never overwritten)")
    ap.add_argument("--device", required=True, choices=["cpu", "cuda", "directml"])
    ap.add_argument("--new-start", required=True, help="start of the new period (tz-aware ISO-8601)")
    ap.add_argument("--new-end", required=True, help="end of the new period, exclusive; nothing at or after it is loaded")
    ap.add_argument("--old-eval-start", required=True, help="start of the old block of the regression check")
    ap.add_argument("--old-eval-end", required=True, help="end of the old block (<= --new-start)")
    ap.add_argument("--set", action="append", default=[], dest="overrides")
    ap.add_argument("--weights", default=None, help="PROTOCOL §8 weights file (default: configs/protocol_weights.json)")
    ap.add_argument("--tag", action="append", default=[], help="bookkeeping key=value (system, fold, ...)")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted update in --out")
    ap.add_argument("--register", default=None, metavar="REGISTRY_DIR",
                    help="register the child as a CANDIDATE in this registry directory (rmf.registry; never promoted; "
                         "nothing is registered when the parent is kept)")
    ap.add_argument("--actor", default=None, help="who registers (recorded in the registry log; with --register)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, overrides=args.overrides + [f"device.name={args.device}"], command="update")
    code = 0
    try:
        rep = incremental_update(args.parent, cfg, args.out, device=args.device, new_start=args.new_start,
                                 new_end=args.new_end, old_eval_start=args.old_eval_start, old_eval_end=args.old_eval_end,
                                 weights=args.weights, meta=dict(t.split("=", 1) for t in args.tag), resume=args.resume)
        d = rep.to_dict()
        line = {"outcome": d["outcome"], "parent_model_id": d["parent_model_id"],
                "child_model_id": d["child_model_id"], "artifact_path": d["artifact_path"],
                "best_epoch": d["best_epoch"], "epochs_run": d["epochs_run"],
                "old_block": {k: d["old_block_regression_check"][k] for k in ("change", "regressed")},
                "new_validation_block": {k: d["new_validation_block"][k] for k in ("change", "improved")},
                "duration_s": d["duration_s"], "report": str(Path(args.out) / REPORT_FILE)}
        if args.register is not None:        # candidate only; the champion pointers are never touched here
            entry = register_report(rep, args.register, actor=args.actor,
                                    note=f"update of {rep.parent_model_id[:16]} ({rep.outcome})")
            line["registry"] = None if entry is None else {"dir": str(args.register), "id": entry["id"],
                                                           "status": entry["status"], "variant": entry["variant"],
                                                           "slot": entry["slot"]}
        print(json.dumps(line))
    except BaseException:  # noqa: BLE001 - report, keep a non-zero code, still shut down in order
        import traceback

        traceback.print_exc()
        code = 1
    return trainer.finish(code, force_exit=bool(cfg.get("device", {}).get("force_exit_on_hang", False)))


if __name__ == "__main__":
    sys.exit(main())
