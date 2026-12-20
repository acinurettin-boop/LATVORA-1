"""Fine-tuning and adaptation of a finished model (``adapt``).

Four cases, one function each.  Every one starts from a FINISHED artifact, never touches it (SHA-256 checked where a
training runs), writes a new immutable child or nothing, and registers / promotes nothing.

(a) ``fine_tune(parent, config, out_dir, *, device, what_is_new, trainable="all", ...)`` -- continue on the SAME spans
    (more epochs, another learning rate / optimiser setting).  The parent's own training and selection spans
    (``configs["split"]`` of the artifact) are used again; the parent's weights are the warm start AND the epoch-0
    candidate (``trainer.train(init_tensors=...)``): an epoch replaces them only with a strictly lower selection score
    (``update.gate="strict"``) or, with ``update.gate="se"``, when the paired, time-clustered difference on the selection
    block is below ``-update.gate_se_mult`` standard errors (``update.paired_block_stat``; there is no old block: the data
    are the parent's).  No winner -> ``outcome="parent_kept"`` and NO artifact.  The child carries
    ``update_kind="fine_tune"``, ``parent_model_id``, ``scope.validated == []`` and the parent's validated list as
    ``scope.parent_validated``.  This is how "more training" of a finished run is done -- the finished run directory is
    never extended (``trainer`` refuses that), a new run directory is written.
    Learning rate and epochs are ``update.lr`` / ``update.epochs`` (as in ``rmf.update``); the other ``train.*`` keys
    apply as given; ``update.anchor_l2`` anchors the explicit blocks to the parent; ``update.grow`` /
    ``update.extend_range`` work as in ``rmf.update`` (the comparison block is the selection block).
    ``trainable``: ``"all"``, ``"core"`` (the explicit blocks, ``trainer.explicit_param_names``) or ``"rel"`` (the
    relational block ``xs.*`` only); every tensor outside the set is byte-equal in the child (checked).
    ``rows={field: [category values]}`` narrows the set further to THOSE ROWS of the code-indexed tensors the set holds
    (``scale_branch.class_w`` by asset class, ``xs.B`` by market group, the encoder's category embeddings): every other
    tensor and every other row is byte-equal in the child -- case (c)'s "train only the new market".
(b) ``unseen_targets(parent, targets, store)`` -- new instruments in known markets need NO training (the model has no
    instrument identity).  The helper names, without running the model, which requested targets the API will mark
    ``UNSEEN_TARGET`` (the API's own rule: the instrument's economic id is not in ``scope.seen_economic_ids``) and which
    carry a category value the artifact's vocabulary does not hold (served with code 0 = UNKNOWN: case (c)).
(c) ``extend_vocabulary(parent, out_path, *, add | store, what_is_new)`` -- a new market (an unknown calendar / asset
    class / other category value), schema-v2 artifacts only.  The new values are APPENDED to the artifact's vocabulary
    (existing codes unchanged) and every tensor indexed by a category code grows by one row per new value
    (:func:`vocab_indexed_tensors`).  ``init="unknown"`` (default): the new row is a copy of the UNKNOWN row (index 0) of
    that tensor, and exactly zero for ``xs.B`` (the UNKNOWN market has no relational term; a zero loading is that) -- so
    the child gives EVERY target, known or of the new market, the parent's numbers: the new market is served exactly
    as before (as UNKNOWN) until its rows are trained.  ``init="zero"``: zero rows throughout (the design's wording;
    identical whenever the UNKNOWN row is zero, i.e. always for ``xs.B`` and for a ``class_w`` that never saw an
    UNKNOWN-class training row).  Under ``"zero"`` a previously known target keeps the parent's numbers as long as no
    stream of a NEW value is read on its behalf: a target of the new market, and a known target of an encoder network
    whose context holds such a stream (its category embedding is read there), get the zero row instead of the UNKNOWN
    row.  No training; ``update_kind="vocab_extension"``.  Afterwards: ``fine_tune(child, ..., trainable="rel" |
    "core", rows={...})`` trains only the new market's rows with the parent anchor (``update.anchor_l2``); the child's
    calibration is re-fitted on its selection block as in every training (``trainer.finalize``).
(d) ``init_from_resolution(parents, config, ...)`` -- a new resolution is a new member trained by the normal trainer.
    The helper builds the new member's network from ``config`` and copies the EXPLICIT core (shape per query, the
    scale skip, the slot / class terms, the relational loadings) from the parent of the nearest bar size whose
    feature schema (ordered feature and query-scalar column names, query basis) is the new member's; a tensor of
    another shape or indexed by another vocabulary is left at its initial value and listed.  No parent with the same
    schema -> ``AdaptError`` naming the differing columns.  The result holds ``init_tensors`` and ``lineage`` for
    ``trainer.train``; :func:`train_new_resolution` is that call.

CLI: ``python -m rmf.adapt {fine-tune | unseen | extend-vocab | new-resolution} ...`` (``rmf/scripts/adapt.py`` is the
launcher that works without installing the package).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import torch

from . import rel_acceptance as RA
from . import trainer
from . import update as U
from .artifact import KIND_NET, Artifact, file_sha256, load_artifact, save_artifact, v2_fields_of
from .calibration import ProtocolWeights
from .config import config_hash, iso_to_ns, load_config, validate_config
from .device import device_report
from .ids import CATEGORY_FIELDS, MetaTable, split_stream_id
from .models.net import Net, NetConfig
from .policy import is_research_evidence
from .registry import candidate_entry, register_candidate
from .store import Store
from .training_runtime import preserve_torch_runtime
from .trainer import balanced_score, calibrated_per_dh, context_contract, selection_pass
from .update import UpdateError
from .xs import group_field as xs_group_field

KIND_FINE_TUNE = "fine_tune"
KIND_VOCAB = "vocab_extension"
KIND_RESOLUTION = "resolution_init"
OUTCOME_FINE_TUNED = "fine_tuned"
OUTCOME_EXTENDED = "extended"
OUTCOME_PARENT_KEPT = U.OUTCOME_PARENT_KEPT
OUTCOME_INTERRUPTED = U.OUTCOME_INTERRUPTED
REPORT_FILE = "fine_tune.json"
ARTIFACT_FILE = U.ARTIFACT_FILE
TRAINABLE = ("all", "core", "rel")
ROW_INITS = ("unknown", "zero")
SPLIT_KEYS = ("train_start", "train_end", "validation_start", "validation_end")
_EMB = re.compile(r"encoder\.cat_emb\.(\d+)\.weight")
XS_LOADINGS = "xs.B"
XS_READOUT = "xs.R"                     # the per-market read-out of the relational hidden term (L36)
XS_CODE_INDEXED = (XS_LOADINGS, XS_READOUT, "xs.loc_B", "xs.loc_C", "xs.loc_R")
# Both signed-location heads are market-indexed just like xs.B: a new category must
# start with zero relational influence, not copy the UNKNOWN row or fail the extension.
CLASS_OFFSETS = "scale_branch.class_w"


class AdaptError(UpdateError):
    """The request is not an honest fine-tune / adaptation (incompatible parent, nothing to do, schema mismatch)."""


# =================================================================================================
# small helpers
# =================================================================================================
def _text(x, what: str) -> str:
    if not isinstance(x, str) or not x.strip():
        raise AdaptError(f"{what} is required: a non-empty text saying what is new (it is recorded in the child)")
    return x.strip()


def _vocab_of(art: Artifact) -> dict | None:
    """The vocabulary the artifact records: the v2 header field, else the one an update child wrote into its configs."""
    v = art.cat_vocab if art.cat_vocab is not None else art.configs.get("cat_vocab")
    return None if v is None else {f: list(v[f]) for f in CATEGORY_FIELDS}


def _meta_of(source) -> MetaTable:
    """``Store`` | ``MetaTable`` | store directory -> its metadata table (a directory: ``meta.json`` only, no bar is read)."""
    if isinstance(source, MetaTable):
        return source
    if isinstance(source, Store):
        return source.meta
    mj = json.loads((Path(source) / "meta.json").read_text(encoding="utf-8"))
    return MetaTable.from_records(mj["records"], vocab=mj["vocab"])


def vocab_indexed_tensors(names, net_cfg: Mapping) -> dict[str, str]:
    """``{tensor name: category field}`` of the tensors whose FIRST axis is indexed by a category code (row 0 = UNKNOWN):
    ``scale_branch.class_w`` (asset class; L30), ``xs.B`` and ``xs.R`` (the market group ``net.rel_group``; L33
    / L36) and the encoder's category embeddings ``encoder.cat_emb.<i>.weight`` (field ``i`` of ``ids.CATEGORY_FIELDS``)."""
    out = {}
    for n in names:
        m = _EMB.fullmatch(n)
        if n == CLASS_OFFSETS:
            out[n] = CATEGORY_FIELDS[0]
        elif n in XS_CODE_INDEXED:
            out[n] = xs_group_field(str(net_cfg.get("rel_group", "calendar")))
        elif m:
            out[n] = CATEGORY_FIELDS[int(m.group(1))]
    return out


def _fresh_net(ncfg: NetConfig, lookback: int) -> Net:
    """A network of ``ncfg`` built without moving the global random stream (only its tensor names / shapes / initial
    values are read)."""
    state = torch.get_rng_state()
    try:
        return Net(ncfg, lookback=int(lookback))
    finally:
        torch.set_rng_state(state)


# =================================================================================================
# (b) new instruments in known markets: nothing is trained
# =================================================================================================
def new_category_values(parent, source) -> dict[str, list[str]]:
    """Category values present in ``source`` (a ``Store``, ``MetaTable`` or store directory) that the artifact's
    vocabulary does not hold, per field, sorted.  ``AdaptError`` for an artifact that records no vocabulary (schema v1
    without an update child's copy)."""
    art = parent if isinstance(parent, Artifact) else load_artifact(parent)
    vocab = _vocab_of(art)
    if vocab is None:
        raise AdaptError("the artifact records no category vocabulary (schema v1): its codes are the store's own")
    have = _meta_of(source).vocab
    return {f: sorted(set(have[f]) - set(vocab[f])) for f in CATEGORY_FIELDS if set(have[f]) - set(vocab[f])}


def unseen_targets(parent, targets: Sequence[str], source, *, asof=None) -> dict:
    """Case (b): which of ``targets`` (stream ids or instrument ids) are new to the model -- nothing is trained, no
    tensor is computed.

    ``unseen`` uses the rule of ``api.predict``'s ``UNSEEN_TARGET`` warning exactly (the instrument's economic id is not
    in ``scope.seen_economic_ids``); such a target is served as it is, with that warning.  ``unknown_categories`` lists
    the category values of the target (metadata as known at ``asof``; default: the latest bar availability of a
    ``Store``, else now) that the artifact's vocabulary does not hold -- they are served with code 0 (UNKNOWN); adding
    them is case (c), :func:`extend_vocabulary`.  ``source``: a ``Store``, a ``MetaTable`` or a store directory."""
    art = parent if isinstance(parent, Artifact) else load_artifact(parent)
    meta = _meta_of(source)
    if asof is None:
        asof_ns = time.time_ns()
        if isinstance(source, Store):
            asof_ns = max((int(source.data(s).available[-1]) for s in source.streams
                           if source.data(s).available.shape[0]), default=asof_ns)
    else:
        asof_ns = int(asof) if isinstance(asof, (int, np.integer)) else iso_to_ns(str(asof))
    seen = set(art.scope.get("seen_economic_ids") or [])
    vocab = _vocab_of(art)
    rows, new_values = [], {}
    for t in targets:
        inst = split_stream_id(t)[0] if "@" in str(t) else str(t)
        m = meta.as_of(inst, asof_ns)
        unknown = {} if (m is None or vocab is None) else {f: getattr(m, f) for f in CATEGORY_FIELDS
                                                           if getattr(m, f) not in vocab[f]}
        for f, v in unknown.items():
            new_values.setdefault(f, set()).add(v)
        unseen = meta.economic_id(inst) not in seen
        rows.append({"target": str(t), "economic_id": meta.economic_id(inst), "unseen": bool(unseen),
                     "metadata_known": m is not None, "unknown_categories": unknown,
                     "case": ("c_new_market" if unknown else "b_new_instrument" if unseen else "seen")})
    return {"parent_model_id": art.model_id, "asof": int(asof_ns), "trained": False,
            "rule": "unseen = the instrument's economic id is not in scope.seen_economic_ids (api.predict warns "
                    "UNSEEN_TARGET for exactly these); unknown_categories = values outside the artifact's vocabulary "
                    "(served as UNKNOWN, code 0)",
            "vocabulary_recorded": vocab is not None, "targets": rows,
            "unseen_targets": [r["target"] for r in rows if r["unseen"]],
            "new_market_targets": [r["target"] for r in rows if r["unknown_categories"]],
            "new_values": {f: sorted(v) for f, v in sorted(new_values.items())},
            "action": {"b_new_instrument": "none: served with the UNSEEN_TARGET warning; optionally fine_tune (a)",
                       "c_new_market": "served as UNKNOWN until extend_vocabulary + optional fine_tune(rows=...)"}}


# =================================================================================================
# (c) new market: vocabulary extension (no training)
# =================================================================================================
def extend_vocabulary(parent, out_path, *, what_is_new: str, add: Mapping[str, Sequence[str]] | None = None,
                      store=None, init: str = "unknown") -> dict:
    """Case (c), step 1 (module docstring): a child artifact at ``out_path`` (a new file) whose vocabulary is the
    parent's plus the new values -- ``add = {field: [values]}``, or every value of ``store`` (a ``Store`` / ``MetaTable``
    / store directory) the parent does not hold -- with the code-indexed tensors grown by one row per value.

    Returns a report dict; ``outcome`` is ``"extended"`` or, when there is nothing to add, ``"parent_kept"`` (no file).
    The parent file is only read.  Function preservation (tests: ``test_adapt.py``): with ``init="unknown"`` the
    predictions for EVERY target -- previously known or of the new market, whatever its context -- are bit-equal to the
    parent's; with ``init="zero"`` those of a previously known target whose context holds no stream of a new value."""
    what = _text(what_is_new, "what_is_new")
    if init not in ROW_INITS:
        raise AdaptError(f"init must be one of {ROW_INITS}, got {init!r}")
    out = Path(out_path)
    if out.exists():
        raise FileExistsError(f"{out} exists (artifacts are never overwritten)")
    parent_path = Path(parent)
    sha = file_sha256(parent_path)
    art = load_artifact(parent_path)
    if art.kind != KIND_NET:
        raise AdaptError(f"vocabulary extension needs a neural artifact; the parent is of kind {art.kind!r}")
    if not art.is_v2:
        raise AdaptError("vocabulary extension needs a schema-v2 parent (artifact.schema=v2): only a v2 artifact owns its "
                         "category vocabulary; a v1 artifact reads the store's codes and cannot be extended safely")
    if (add is None) == (store is None):
        raise AdaptError("give exactly one of add={field: [values]} and store=...")
    old = {f: list(art.cat_vocab[f]) for f in CATEGORY_FIELDS}
    if add is None:
        add = new_category_values(art, store)
    bad = sorted(set(add) - set(CATEGORY_FIELDS))
    if bad:
        raise AdaptError(f"unknown category field(s) {bad}; the fields are {CATEGORY_FIELDS}")
    added: dict[str, list[str]] = {}
    for f in CATEGORY_FIELDS:
        vals = list(add.get(f) or [])
        if any(not isinstance(v, str) or not v for v in vals):
            raise AdaptError(f"{f}: category values are non-empty strings")
        fresh = [v for i, v in enumerate(vals) if v not in old[f] and v not in vals[:i]]
        if fresh:
            added[f] = fresh
    base = {"kind": KIND_VOCAB, "what_is_new": what, "parent_model_id": art.model_id, "parent_path": str(parent_path),
            "parent_sha256": sha, "init": init, "trained": False, "registered": False, "promoted": False}
    if not added:
        return {**base, "outcome": OUTCOME_PARENT_KEPT, "child_model_id": None, "artifact_path": None, "added": {},
                "grown": {}, "registry_entry": None, "parent_unchanged": file_sha256(parent_path) == sha,
                "note": "the artifact's vocabulary already holds every value: nothing to extend, no file written"}
    vocab = {f: old[f] + added.get(f, []) for f in CATEGORY_FIELDS}       # appended: every existing code is unchanged
    ncfg_old = NetConfig.from_dict(art.configs["net"])
    if [int(v) for v in ncfg_old.cat_vocab_sizes] != [len(old[f]) + 1 for f in CATEGORY_FIELDS]:
        raise AdaptError("the parent's net.cat_vocab_sizes do not match its vocabulary (damaged artifact)")
    ncfg = ncfg_old.replace(cat_vocab_sizes=tuple(len(vocab[f]) + 1 for f in CATEGORY_FIELDS)).validate()
    lookback = int(art.configs["data"]["lookback"])
    shapes = {k: tuple(v.shape) for k, v in _fresh_net(ncfg, lookback).state_dict().items()}
    table = vocab_indexed_tensors(art.tensors, art.configs["net"])
    if set(shapes) != set(art.tensors):
        raise AdaptError("internal: the network of the extended vocabulary has other tensors than the parent")
    tensors, grown = {}, {}
    for name, t in art.tensors.items():
        want = shapes[name]
        if tuple(t.shape) == want:
            tensors[name] = np.array(t, copy=True)
            continue
        f = table.get(name)
        if (f is None or tuple(t.shape[1:]) != want[1:] or int(t.shape[0]) != len(old[f]) + 1
                or want[0] != len(vocab[f]) + 1):
            raise AdaptError(f"tensor {name!r} changes shape {tuple(t.shape)} -> {want} with the vocabulary but is not a "
                             "code-indexed tensor this module knows (vocab_indexed_tensors): refusing to guess its rows")
        n_new = want[0] - int(t.shape[0])
        # xs.B / xs.R: the UNKNOWN market has NO relational term (its row is never read), so "as UNKNOWN" is a zero row
        from_unknown = init == "unknown" and name not in XS_CODE_INDEXED
        rows = np.repeat(t[:1], n_new, axis=0) if from_unknown else np.zeros((n_new,) + tuple(t.shape[1:]), dtype=t.dtype)
        tensors[name] = np.concatenate([t, rows], axis=0)
        grown[name] = {"field": f, "rows_before": int(t.shape[0]), "rows_after": int(want[0]),
                       "new_rows": "copy_of_unknown_row" if from_unknown else "zero",
                       "new_rows_all_zero": bool(not rows.any())}
    configs = copy.deepcopy(art.configs)
    configs["net"] = ncfg.to_dict()
    if "cat_vocab" in configs:                          # an update child's own copy of the vocabulary
        configs["cat_vocab"] = copy.deepcopy(vocab)
    configs[KIND_VOCAB] = {"kind": KIND_VOCAB, "parent_model_id": art.model_id, "what_is_new": what,
                           "added": copy.deepcopy(added), "init": init}
    scope = copy.deepcopy(art.scope)
    scope["parent_validated"] = copy.deepcopy(art.scope.get("validated") or [])
    scope["validated"] = []                             # a new model id proves nothing by itself (section 17)
    scope[KIND_VOCAB] = {"parent_model_id": art.model_id, "added": copy.deepcopy(added)}
    fields = dict(v2_fields_of(art), cat_vocab=copy.deepcopy(vocab))
    meta = {**copy.deepcopy(art.meta or {}), "update_kind": KIND_VOCAB, "parent_model_id": art.model_id}
    child_id = save_artifact(out, kind=art.kind, tensors=tensors, configs=configs, scope=scope,
                             calibration=copy.deepcopy(art.calibration), meta=meta, parent_model_id=art.model_id,
                             update_kind=KIND_VOCAB, schema="v2", v2=fields)
    child = load_artifact(out)                          # read back: integrity, and the tensors fit their own network
    _fresh_net(NetConfig.from_dict(child.configs["net"]), lookback).load_state_dict(child.state_dict())
    if file_sha256(parent_path) != sha:
        raise AdaptError(f"the parent artifact {parent_path} changed during the extension (SHA-256 mismatch)")
    return {**base, "outcome": OUTCOME_EXTENDED, "child_model_id": child_id, "artifact_path": str(out), "added": added,
            "vocabulary": vocab, "grown": grown, "parent_unchanged": True, "validated": [],
            "parent_validated": scope["parent_validated"], "registry_entry": candidate_entry(out),
            "note": "no row of a previously known code changed; the new values are served " + (
                "exactly as before (as UNKNOWN) until their rows are trained: every prediction is the parent's"
                if init == "unknown" else
                "from zero rows until they are trained: a prediction that reads no stream of a new value is the parent's")}


# =================================================================================================
# (a) fine-tune on the parent's own spans
# =================================================================================================
def short_history_streams(prep, rows: Mapping[str, Sequence[str]], min_bars: int, end_ns: int,
                          *, with_named: bool = False):
    """``{stream: bars}`` of the prepared streams whose category values are named in ``rows`` and that have fewer than
    ``min_bars`` bars AVAILABLE before ``end_ns`` (``update.min_history_bars``; publication time, not close time, so a
    late bar is not counted). ``with_named``: also return the number of named streams."""
    out, named = {}, 0
    for sid, ps in prep.streams.items():
        iid = split_stream_id(sid)[0] if "@" in sid else sid
        rec = prep.meta.as_of(iid, int(end_ns))
        if rec is None or not any(getattr(rec, f, None) in set(v) for f, v in rows.items()):
            continue
        named += 1
        n = int((np.asarray(getattr(ps, "available", ps.close_time)) < int(end_ns)).sum())
        if n < int(min_bars):
            out[sid] = n
    return (out, named) if with_named else out


def adapt(parent, config: Mapping, out_dir, *, device: str, what_is_new: str, kind: str = "fine_tune", **kw) -> dict:
    """The single ``adapt`` entry: ``kind`` = ``"fine_tune"`` (:func:`fine_tune`),
    ``"vocab_extension"`` (:func:`extend_vocabulary`, ``out_dir`` = the child artifact path) or ``"new_resolution"``
    (:func:`train_new_resolution`, ``parent`` = the parent list). Every path writes a new child or nothing."""
    if kind == "fine_tune":
        return fine_tune(parent, config, out_dir, device=device, what_is_new=what_is_new, **kw)
    if kind == "vocab_extension":
        return extend_vocabulary(parent, out_dir, what_is_new=what_is_new, **kw)
    if kind == "new_resolution":
        return train_new_resolution(parent, config, out_dir, device=device, **kw)
    raise AdaptError(f"kind must be 'fine_tune', 'vocab_extension' or 'new_resolution', got {kind!r}")


def one_sided_gate(stat: Mapping, se_mult: float) -> dict:
    """``update.gate="se"`` of a fine-tune: promote iff ``mean delta < -se_mult * SE`` on the selection block (``stat``:
    ``update.paired_block_stat``).  A statistic without a standard error cannot pass."""
    ok = stat["se"] is not None and math.isfinite(stat["se"]) and math.isfinite(stat["mean_delta"])
    thr = -float(se_mult) * stat["se"] if ok else float("nan")
    return {**stat, "threshold": thr, "pass": bool(ok and stat["mean_delta"] < thr)}


def _row_masks(net_cfg: Mapping, tensors: Mapping, names: Sequence[str], rows: Mapping[str, Sequence[str]],
               vocab: Mapping) -> dict:
    """``{tensor name: bool[rows]}`` (True = the row trains) for the code-indexed tensors among ``names`` whose field is
    named in ``rows``; values are mapped through the artifact's vocabulary (an unknown value is refused).  ``tensors``:
    the initial tensors of the fit (their first axis is the vocabulary of the field, UNKNOWN included)."""
    bad = sorted(set(rows) - set(CATEGORY_FIELDS))
    if bad:
        raise AdaptError(f"rows: unknown category field(s) {bad}; the fields are {CATEGORY_FIELDS}")
    table = vocab_indexed_tensors(names, net_cfg)
    masks = {}
    for name, f in table.items():
        if f not in rows:
            continue
        miss = [v for v in rows[f] if v not in vocab[f]]
        if miss:
            raise AdaptError(f"rows[{f!r}]: {miss} are not in the artifact's vocabulary (extend_vocabulary first)")
        m = np.zeros(int(np.asarray(tensors[name]).shape[0]), dtype=bool)
        m[[vocab[f].index(v) + 1 for v in rows[f]]] = True
        masks[name] = m
    if not masks:
        raise AdaptError(f"rows={dict(rows)}: the trainable set holds no tensor indexed by these fields "
                         f"(code-indexed tensors of the set: {table})")
    return masks


def _pin_hooks(hooks: dict, masks: Mapping[str, np.ndarray], init: Mapping) -> dict:
    """Trainer hooks that keep every row with ``mask == False`` at its initial bytes: the gradient of those rows is
    zeroed (they do not enter the gradient-norm clip) and, after every optimizer step and at the start / resume of the
    fit, the rows of the network AND of the EMA shadow are restored from ``init`` (weight decay and the moving average
    cannot move them).  The caller's own ``fit_start`` / ``step_end`` hooks still run."""
    user_start = hooks.get("fit_start")
    box: dict = {}

    def restore() -> None:
        run = box["run"]
        with torch.no_grad():
            for name, (param, frozen, ref) in box["pins"].items():
                param[frozen] = ref[frozen]
                if run.ema is not None:
                    run.ema.shadow[name][frozen] = ref[frozen].to(run.ema.shadow[name].device)

    def fit_start(run) -> None:
        params = dict(run.net.named_parameters())
        box["run"], box["pins"] = run, {}
        for name, m in masks.items():
            p = params[name]
            keep = torch.from_numpy(m).to(p.device)
            ref = torch.from_numpy(np.array(init[name], copy=True)).to(device=p.device, dtype=p.dtype)
            shape = (-1,) + (1,) * (p.dim() - 1)
            p.register_hook(lambda g, k=keep.view(shape): g * k.to(g.dtype))
            box["pins"][name] = (p, ~keep, ref)
        restore()
        if user_start is not None:
            user_start(run)

    return {**hooks, "fit_start": fit_start, "_restore_pinned_rows": restore}


def fine_tune(parent, config: Mapping, out_dir, *, device: str, what_is_new: str, trainable: str = "all",
              store: Store | None = None, weights: ProtocolWeights | str | os.PathLike | None = None,
              hooks: Mapping[str, Callable] | None = None, meta: Mapping | None = None,
              trials_path: str | os.PathLike | None = None, resume: bool = False,
              rows: Mapping[str, Sequence[str]] | None = None, controls=None,
              preserve_parent_calibration: bool = True) -> dict:
    """:func:`_fine_tune` (below) under ``controls`` (``rmf.controls.TrainControls``; None = the fine-tune of before, bit
    for bit): progress events, a cooperative cancel (also inside the parent / child scoring passes) and the training's
    step-checkpoint cadence.  A stop raises ``rmf.controls.TrainingStopped`` (``update.settle_stop``: ``resumable`` /
    ``checkpoint``); no child artifact or report is left."""
    from . import controls as CTL

    with preserve_torch_runtime(), CTL.session(controls):
        try:
            return _fine_tune(parent, config, out_dir, device=device, what_is_new=what_is_new, trainable=trainable,
                              store=store, weights=weights, hooks=hooks, meta=meta, trials_path=trials_path,
                              resume=resume, rows=rows, preserve_parent_calibration=preserve_parent_calibration)
        except CTL.TrainingStopped as exc:
            U.settle_stop(Path(out_dir), exc, finished_file=REPORT_FILE)
            raise


def _fine_tune(parent, config: Mapping, out_dir, *, device: str, what_is_new: str, trainable: str = "all",
               store: Store | None = None, weights: ProtocolWeights | str | os.PathLike | None = None,
               hooks: Mapping[str, Callable] | None = None, meta: Mapping | None = None,
               trials_path: str | os.PathLike | None = None, resume: bool = False,
               rows: Mapping[str, Sequence[str]] | None = None, preserve_parent_calibration: bool = True) -> dict:
    """Case (a) (module docstring): continue the training of the finished artifact ``parent`` on its OWN spans.

    ``config``: the full merged config (``load_config(..., command="adapt")``); it must describe the parent's features,
    labels, network and data contract (as for ``rmf.update``; ``split`` is ignored -- the parent's spans are used).
    ``update.lr`` / ``update.epochs`` / ``update.anchor_l2`` / ``update.gate*`` / ``update.grow`` /
    ``update.extend_range`` apply; ``trainable`` (argument; ``"all"`` falls back to ``update.trainable``) and ``rows``:
    module docstring.  ``store``: an in-memory store (used like ``trainer.train(store=...)``); else the panel path.
    ``hooks``: the trainer's.  ``resume=True`` continues an interrupted fine-tune in ``out_dir``.

    Returns the report (also ``<out_dir>/fine_tune.json``): ``outcome`` (``"fine_tuned"`` / ``"parent_kept"`` /
    ``"interrupted"``), ids, the selection block before / after, the history (epoch 0 = the parent), ``same_data``,
    ``registry_entry`` (``rmf.registry.candidate_entry`` of the child; None when the parent was kept)."""
    t_start = time.time()
    what = _text(what_is_new, "what_is_new")
    if trainable not in TRAINABLE:
        raise AdaptError(f"trainable must be one of {TRAINABLE}, got {trainable!r}")
    hooks = dict(hooks or {})
    out, parent_path = Path(out_dir), Path(parent)
    if resume:
        if not (out.exists() and any(out.iterdir())):
            raise FileNotFoundError(f"nothing to resume in {out}")
        if (out / REPORT_FILE).exists():
            raise AdaptError(f"{out} holds a finished fine-tune ({REPORT_FILE}); it is never extended")
    elif out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty (runs are never overwritten)")
    if not parent_path.is_file():
        raise FileNotFoundError(f"parent artifact not found: {parent_path}")
    parent_sha = file_sha256(parent_path)
    art = load_artifact(parent_path)

    cfg = validate_config(json.loads(json.dumps(config)), command="adapt")
    trainer.pin_parent_semantics(cfg["net"], art.configs["net"])
    if cfg.get("device", {}).get("name") not in (None, device):
        raise AdaptError(f"device argument {device!r} != config device.name {cfg['device']['name']!r}")
    ucfg = cfg["update"]
    opts = U.update_options(ucfg)
    if opts["gate"] == "se_bound" or opts["accept_fraction"] > 0.0:
        raise AdaptError("update.gate='se_bound' and update.accept_fraction belong to rmf.update (an old block and a new "
                         "period); a fine-tune has neither -- its gate is 'strict' or 'se' on the parent's selection block")
    mode = trainable if trainable != "all" else opts["trainable"]
    if opts["grow_trainable"] == "new" and (mode != "all" or rows):
        raise AdaptError("update.grow_trainable='new' cannot be combined with trainable / rows (two trainable sets)")
    if (opts["lora_rank"] or cfg["train"].get("lora_rank")) and (mode != "all" or rows or opts["grow_trainable"] == "new"):
        raise AdaptError("lora_rank applies to every Linear and cannot preserve a restricted trainable set")
    U.check_compatible(art, cfg)

    # ---- spans: the parent's own (what its trainer run used) --------------------------------------------------
    p_split = art.configs.get("split") or {}
    if any(k not in p_split for k in SPLIT_KEYS):
        raise AdaptError("the parent artifact does not record its training / selection spans (configs['split'])")
    eff = json.loads(json.dumps(cfg))
    eff["train"]["lr"] = float(ucfg["lr"])
    eff["train"]["max_epochs"] = int(ucfg["epochs"])
    eff["train"]["stage_a_epochs"], eff["train"]["stage_a_lr"] = 0, 0.0     # a staged fit is a training from scratch
    eff["train"]["anchor_l2"] = opts["anchor_l2"]
    for key in ("lora_rank", "ewc_lambda"):
        if opts[key]:
            eff["train"][key] = opts[key]
    if opts["lora_rank"]:
        eff["train"]["peft_mode"] = opts["peft_mode"]
    eff["split"] = {k: p_split[k] for k in SPLIT_KEYS}
    ts, te, vs, ve = (iso_to_ns(p_split[k]) for k in SPLIT_KEYS)
    p_train = [int(v) for v in art.scope["train_span"]]
    p_sel = [int(v) for v in (art.scope.get("selection_span") or art.scope["validation_span"])]

    t0 = time.time()
    # the trainer's own first step on the parent's spans (determinism, data cut at validation_end, features, panel, seal
    # guard, weights); a schema-v2 parent's vocabulary replaces the store's lists
    run = trainer.prepare_run(eff, out, device=device, resume=resume, meta=meta, weights=weights, store=store,
                              cat_vocab=art.cat_vocab, t_start=t_start)
    prep, panel, dcfg, lcfg, wts, dev = run.prep, run.panel, run.dcfg, run.lcfg, run.wts, run.dev
    ncfg = U._check_net(art, cfg, prep, grow=opts["grow"])
    warnings: list[str] = []
    contract = context_contract(panel, prep)
    if contract != art.scope["supported"][0]["context_contract"]:
        raise AdaptError(f"context contract {contract!r} != the parent's {art.scope['supported'][0]['context_contract']!r}")
    vocab = prep.meta.vocab
    parent_vocab = _vocab_of(art)
    if parent_vocab is not None:
        if U._norm(parent_vocab) != U._norm(vocab):
            raise AdaptError("the store's category vocabulary differs from the one the parent was trained with (the "
                             "category codes would point at other rows); a new market is extend_vocabulary")
    else:
        warnings.append("the parent artifact does not record its category vocabulary: only the vocabulary SIZES could be "
                        "checked against the store; the child records the vocabulary it was fine-tuned with")
    p_dv = (art.scope.get("data_versions") or {}).get("train")
    same_data = bool(p_dv is not None and p_dv == prep.data_version)
    if not same_data:
        warnings.append(f"the data version {prep.data_version} differs from the parent's {p_dv}: the spans are the "
                        "parent's but the store is not the one the parent was trained on (new streams, revised bars)")
    sel_items, _ = trainer.selection_items(prep, panel, vs, ve, dcfg, eff["train"])
    sel_items, ve, _ = trainer._selection_prefix(sel_items, ve, eff["train"])
    if not sel_items:
        raise AdaptError("no anchors in the parent's selection span")
    t_data = time.time() - t0

    # ---- the start: the parent's tensors (inside the grown network with update.grow) ---------------------------
    seed = int(eff["train"]["seed"])
    bsz, eval_seed = int(dcfg.batch), seed + 1_000_003
    net = trainer.build_net(ncfg, dcfg, eff, dev)
    init_tensors, growth = art.tensors, None
    if opts["grow"]:
        init_tensors, growth = U.grown_tensors(net, art.tensors)
        growth["net_keys"] = U.net_growth_keys(art, ncfg)
        if opts["grow_trainable"] == "new" and not growth["new_tensors"]:
            raise AdaptError("update.grow_trainable='new': the child's network has no tensor the parent lacks")
        if opts["grow_trainable"] == "new" and growth.get("widened"):
            raise AdaptError(U.WIDEN_NEEDS_ALL)

    # ---- the trainable set ------------------------------------------------------------------------------------
    own = [n for n, _ in net.named_parameters()]
    if growth is not None and opts["grow_trainable"] == "new":
        names = [n for n in own if n in set(growth["new_tensors"])]
    elif mode == "core":
        names = trainer.explicit_param_names(net)
    elif mode == "rel":
        names = [n for n in own if n.startswith("xs.")]
    else:
        names = list(own)
    if not names:
        raise AdaptError(f"trainable={mode!r}: this network has no such tensor"
                         + (" (the relational block needs net.rel='xs')" if mode == "rel" else ""))
    masks = None
    if rows:
        if parent_vocab is None:
            raise AdaptError("rows=... needs an artifact that records its vocabulary (schema v2)")
        masks = _row_masks(ncfg.to_dict(), init_tensors, names, rows, parent_vocab)
        short, named = short_history_streams(prep, rows, int(ucfg["min_history_bars"]), te, with_named=True)
        if short and len(short) == named:               # a new stream needs update.min_history_bars
            raise AdaptError(f"update.min_history_bars={int(ucfg['min_history_bars'])}: every new stream {short} has "
                             "fewer bars before the end of the training span")
        if short:                                       # one newly listed stream does not block the market's fine-tune
            warnings.append(f"update.min_history_bars: short new streams {sorted(short)} (their anchors stay; "
                            "the market has enough history elsewhere)")
        names = [n for n in own if n in masks]              # only the code-indexed tensors of the named fields train
    restricted = len(names) != len(own) or masks is not None

    from .external_signals import feed_from_config
    external = feed_from_config(eff, split_end_ns=ve)

    def rows_of(net_, tensors: Mapping) -> dict:
        """The trainer's selection pass of ``tensors`` on the selection block (its own arguments)."""
        trainer.load_init_tensors(net_, tensors)
        return selection_pass(net_, prep, panel, sel_items, dcfg, lcfg, exit_before_ns=ve, split_start_ns=ts, device=dev,
                              placebo=False, eval_seed=eval_seed, batch_size=bsz * 4, collect=True, external=external)

    spread = str(eff["train"].get("selection_spread", "raw"))

    def score(model_id: str, calibration: Mapping, res: Mapping) -> dict:
        # the trainer's selection score (train.selection_spread), so the epoch-0 check compares like with like
        raw = balanced_score(wts, panel.name, trainer.spread_adjusted_per_dh(spread, res["rows"], res["per_dh"], prep,
                                                                             (vs, ve)))
        if res["rows"] is None or not math.isfinite(raw):
            raise AdaptError("no scorable label in the parent's selection span")
        per_cal = calibrated_per_dh(res["rows"], calibration, prepared=prep)
        out = {"score_unadjusted": balanced_score(wts, panel.name, res["per_dh"])} if spread != "raw" else {}
        return {**out, "model_id": model_id, "score": raw, "score_calibrated": balanced_score(wts, panel.name, per_cal),
                "per_dh": {f"{d},{h}": v for (d, h), v in res["per_dh"].items()},
                "per_dh_calibrated": {f"{d},{h}": v for (d, h), v in per_cal.items()},
                "rows": {f"{d},{h}": v for (d, h), v in res["counts"].items()}, "n_anchors": len(sel_items)}

    t0 = time.time()
    res0 = rows_of(net, init_tensors)
    before = score(art.model_id, art.calibration, res0)
    parent_loss = U._loss_rows(res0) if opts["gate"] == "se" else None
    if growth is not None:                                  # the grown network at its start IS the parent (else refused)
        p_net = trainer.build_net(NetConfig.from_dict(art.configs["net"]), dcfg, eff, dev)
        chk = U.same_rows(rows_of(p_net, art.tensors)["rows"], res0["rows"])
        growth["epoch0_equals_parent"] = {"selection": chk}
        if not chk["equal"]:
            raise AdaptError(f"update.grow: the grown network does not reproduce the parent on the selection block "
                             f"({chk['rows']} rows, max |difference| {chk['max_abs_diff']}); net keys changed: "
                             f"{growth['net_keys']}, new tensors: {growth['new_tensors'][:8]}")
        del p_net
    del res0
    t_before = time.time() - t0

    # ---- lineage ----------------------------------------------------------------------------------------------
    spans = {"train": [ts, te], "selection": [vs, ve], "parent_train": p_train, "parent_selection": p_sel}
    settings = {"lr": float(ucfg["lr"]), "epochs": int(ucfg["epochs"]), "seed": seed, "trainable": mode}
    if opts["gate"] != "strict":
        settings["gate"] = {"mode": opts["gate"], "se_mult": opts["gate_se_mult"], "block_days": opts["gate_block_days"]}
    if opts["anchor_l2"] > 0.0:
        settings["anchor_l2"] = opts["anchor_l2"]
    if rows:
        settings["rows"] = {f: list(v) for f, v in sorted(rows.items())}
    if opts["extend_range"]:
        settings["extend_range"] = U.range_extension(asdict(U._data_config_of(art)), asdict(dcfg))
    if growth is not None:
        settings["grow"] = {"net_keys": list(growth["net_keys"]), "new_tensors": list(growth["new_tensors"]),
                            "padded_rows": dict(growth["padded_rows"]), "trainable": opts["grow_trainable"]}
        if growth.get("widened"):                # L37 (absent without a widened tensor)
            settings["grow"]["widened"] = dict(growth["widened"])
    lineage = {
        "parent_model_id": art.model_id, "update_kind": KIND_FINE_TUNE,
        "scope": {"parent_validated": list(art.scope.get("validated") or []),
                  "available_from": max(int(trainer.max_available(prep)), int(art.scope.get("available_from") or trainer.max_available(prep))),
                  "train_span": [min(p_train[0], ts), max(p_train[1], te)], "seen_economic_ids": art.scope["seen_economic_ids"],
                  "data_versions": {"train": prep.data_version, "parent_train": p_dv},
                  # (the child's scope.versions is the running code's -- trainer.finalize; the parent's are kept here,
                  # outside the model id)
                  KIND_FINE_TUNE: {"kind": KIND_FINE_TUNE, "parent_model_id": art.model_id, "what_is_new": what,
                                   "same_data": same_data, "spans": spans,
                                   "parent_versions": copy.deepcopy(art.scope.get("versions") or {})},
                  **({} if is_research_evidence(art.scope) else {"research_evidence": False})},
        "configs": {KIND_FINE_TUNE: {"kind": KIND_FINE_TUNE, "parent_model_id": art.model_id, "what_is_new": what,
                                     "settings": settings, "spans": spans},
                    "cat_vocab": vocab},
        "meta": {"update_kind": KIND_FINE_TUNE, "parent_model_id": art.model_id},
    }
    if restricted:
        if masks is None and mode == "core" and growth is None:
            lineage["trainable"] = "core"                    # the trainer's own explicit set
        else:
            lineage["trainable"], lineage["new_tensors"] = "new", list(names)     # an explicit list of tensor names
        if art.is_v2 and art.base_model_id is not None and all(n.startswith("xs.") for n in names):
            lineage["v2"] = {"base_model_id": art.base_model_id}               # the base tensors stay byte-equal
    # (rmf.rel_acceptance): the parent's REL acceptance policy -- the rows of every market it does not admit
    # stay at their stored values (zero) through the fit, and the child carries the policy; a REL parent only
    rel_policy = RA.attach(lineage, art)
    if rel_policy is not None and masks is not None:
        values = list(vocab[xs_group_field(str(ncfg.rel_group))])
        pinned = RA.check_rows_request(rel_policy, values, masks)
        if pinned:
            raise AdaptError(f"rows=...: the markets {pinned} are not admitted by the parent's REL acceptance policy "
                             f"(source {rel_policy['source']!r}), so their relational loadings stay at their stored values; "
                             "admitting a market is a new stage-C run with the forward gate (rmf.relational."
                             "train_relational, train.rel_forward_gate=true), never a fine-tune")

    def se_gate_hook(fit_run) -> dict:
        rep_ = {"mode": "se", "se_mult": opts["gate_se_mult"], "block_days": opts["gate_block_days"],
                "candidate_epoch": int(fit_run.state["best_epoch"]),
                "statistic": "PROTOCOL section 8 balanced mean of the paired per-row sCRPS differences candidate - parent "
                             "on the parent's selection block; SE clustered in time blocks of the as-of"}
        reject = None
        if fit_run.state["best_epoch"] > 0:
            cand, _ = trainer.selected_candidate(fit_run)
            c = U._loss_rows(rows_of(net, cand))
            try:
                delta = U._paired_gate_delta(c, parent_loss)
            except UpdateError as exc:
                raise AdaptError(str(exc)) from exc
            st = U.paired_block_stat(delta, parent_loss["d"], parent_loss["h"],
                                     parent_loss["asof"], wts, panel.name, opts["gate_block_days"])
            side = one_sided_gate(st, opts["gate_se_mult"])
            rep_.update(selection=side, promoted=side["pass"])
            if not side["pass"]:
                reject = ("update.gate='se': the candidate is not better than the parent by gate_se_mult standard "
                          "errors on the selection block")
                rep_["reason"] = reject
        else:
            rep_.update(selection=None, promoted=False, reason="no epoch scored below the parent on the selection block")
        return {"reject": reject, "report_extra": {U.GATE_REPORT_KEY: U._clean(rep_)}}

    # ---- the fit: the trainer's loop, warm-started from the parent (epoch 0 = the parent) -----------------------
    t0 = time.time()
    if resume and (out / "training.json").exists():        # crashed between the trainer's report and ours
        tr = json.loads((out / "training.json").read_text(encoding="utf-8"))
    else:
        fit_hooks = dict(hooks)
        if opts["gate"] == "se":
            fit_hooks["before_finalize"] = se_gate_hook
        if masks is not None:
            fit_hooks = _pin_hooks(fit_hooks, masks, init_tensors)
            if preserve_parent_calibration:
                # only the named rows train: the child carries the parent's calibration verbatim, so a known target's
                # published numbers stay the parent's (its tensor rows are byte-equal too)
                fit_hooks["fixed_calibration"] = lambda run: art.calibration
        tr = trainer.train(eff, out, device=device, resume=resume, meta=meta, weights=wts, trials_path=trials_path,
                           hooks=fit_hooks, prepared=prep, init_tensors=init_tensors, lineage=lineage)
    t_train = time.time() - t0
    trainable_rep = {"mode": mode, "tensors": list(names), "all_tensors": not restricted,
                     "rows": None if masks is None else {n: np.flatnonzero(m).tolist() for n, m in masks.items()},
                     "parent_calibration_kept": bool(masks is not None and preserve_parent_calibration)}
    common = {"kind": KIND_FINE_TUNE, "what_is_new": what, "parent_model_id": art.model_id,
              "parent_path": str(parent_path), "parent_sha256": parent_sha, "out_dir": str(out), "spans": spans,
              "spans_iso": {k: [U._iso(v[0]), U._iso(v[1])] for k, v in spans.items()}, "settings": settings,
              "trainable": trainable_rep, "same_data": same_data, "data_version": prep.data_version,
              "parent_data_version": p_dv, "anchors": {"selection": len(sel_items)}, "device_report": device_report(dev),
              "weights_version": wts.version, "validated": [], "parent_validated": list(art.scope.get("validated") or []),
              "registered": False, "promoted": False, "warnings": warnings, "growth": growth}
    if rel_policy is not None:                              # absent for a parent without the relational block
        common["rel_acceptance"] = RA.report(rel_policy, list(vocab[xs_group_field(str(ncfg.rel_group))]))
    if tr.get("interrupted"):
        return U._clean({**common, "outcome": OUTCOME_INTERRUPTED, "parent_unchanged": file_sha256(parent_path) == parent_sha,
                         "child_model_id": None, "artifact_path": None, "epochs_run": int(tr["epoch"]), "best_epoch": -1,
                         "history": [], "selection_block": None, "gate": None, "registry_entry": None,
                         "duration_s": time.time() - t_start,
                         "timings": {"data_s": t_data, "before_s": t_before, "train_s": t_train}, "config_hash": None})

    ep0 = tr["epoch0"].get("scrps", tr["epoch0"]["selection_score"])
    if not math.isclose(ep0, before["score"], rel_tol=1e-9, abs_tol=1e-12):
        raise AdaptError(f"internal inconsistency: the trainer's epoch-0 score {ep0!r} != the parent's selection score "
                         f"{before['score']!r}")
    t0 = time.time()
    if tr.get("initial_kept"):
        outcome, child_id, child_path, after = OUTCOME_PARENT_KEPT, None, None, dict(before)
        if (out / ARTIFACT_FILE).exists():
            raise AdaptError("internal inconsistency: an artifact was written although the parent was kept")
    else:
        outcome, child_path = OUTCOME_FINE_TUNED, out / ARTIFACT_FILE
        child = load_artifact(child_path)
        child_id = child.model_id
        if (child.parent_model_id != art.model_id or child.update_kind != KIND_FINE_TUNE or child.scope["validated"] != []
                or child_id == art.model_id or child_id != tr["model_id"]):
            raise AdaptError("internal inconsistency: the child artifact does not carry the expected lineage")
        after = score(child_id, child.calibration, rows_of(net, child.tensors))
        if not math.isclose(after.get("score_unadjusted", after["score"]), tr["selection"]["raw_score"],
                            rel_tol=1e-9, abs_tol=1e-12):
            raise AdaptError("internal inconsistency: the child's selection score differs from the trainer's")
        if restricted:                                      # everything outside the trainable set / rows is the parent's
            for k, v in child.tensors.items():
                ref = np.asarray(init_tensors[k])
                if k not in names:
                    same = v.tobytes() == ref.tobytes()
                elif masks is not None:
                    same = v[~masks[k]].tobytes() == ref[~masks[k]].tobytes()
                else:
                    same = True
                if not same:
                    raise AdaptError(f"internal inconsistency: tensor {k!r} moved outside the trainable set")
    t_after = time.time() - t0
    ch = after["score"] - before["score"]
    block = {"span": [vs, ve], "is_test_set": False, "scoring": U.SCORE_NOTE, "before": before, "after": after,
             "change": ch, "change_calibrated": after["score_calibrated"] - before["score_calibrated"],
             "relative_change": ch / before["score"] if before["score"] else None, "used_for_selection": True,
             "child_calibration_fitted_here": outcome == OUTCOME_FINE_TUNED, "improved": bool(ch < 0),
             "purpose": "the parent's own selection block: it selected the parent, selects the child (epoch 0 = the "
                        "parent) and fits the child's calibration, so the child's numbers here are optimistic; it is "
                        "not a test set"}
    if file_sha256(parent_path) != parent_sha:
        raise AdaptError(f"the parent artifact {parent_path} changed during the fine-tune (SHA-256 mismatch)")
    rep = U._clean({**common, "outcome": outcome, "parent_unchanged": True, "child_model_id": child_id,
                    "artifact_path": None if child_path is None else str(child_path), "epochs_run": int(tr["epochs_run"]),
                    "best_epoch": int(tr["best_epoch"]),
                    "history": [{"epoch": 0, "candidate": "parent", **tr["epoch0"]}] + list(tr["history"]),
                    "selection_block": block, "gate": tr.get(U.GATE_REPORT_KEY),
                    "registry_entry": None if child_path is None else candidate_entry(child_path),
                    "duration_s": time.time() - t_start,
                    "timings": {"data_s": t_data, "before_s": t_before, "train_s": t_train, "after_s": t_after},
                    "config_hash": tr.get("config_hash", config_hash(eff))})
    tmp = out / (REPORT_FILE + ".tmp")
    tmp.write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, out / REPORT_FILE)
    return rep


# =================================================================================================
# (d) new resolution: the explicit core of the nearest-resolution parent as the start of a new member
# =================================================================================================
def schema_mismatch(art: Artifact, schema: Mapping, basis_version: str) -> list[str]:
    """Why ``art`` cannot seed a member with this feature schema (empty list = it can)."""
    if not art.is_v2 or art.feature_schema is None:
        return ["the parent is a schema-v1 artifact: it does not name its feature / query-scalar columns"]
    if art.kind != KIND_NET:
        return [f"the parent is of kind {art.kind!r}"]
    why = []
    for part in ("features", "query_scalars"):
        a, b = list(art.feature_schema[part]), list(schema[part])
        if a != b:
            why.append(f"{part} differ: only in the parent {[x for x in a if x not in b]}, only in the new member "
                       f"{[x for x in b if x not in a]}" + ("" if set(a) != set(b) else " (same columns, another order)"))
    if art.basis_version != basis_version:
        why.append(f"query basis {art.basis_version!r} != the new member's {basis_version!r}")
    return why


def _is_explicit(name: str) -> bool:
    """The explicit blocks by NAME (``trainer.EXPLICIT_*``), without the zero-initialised output weights of an encoder
    block (they mean nothing without the encoder body, which is not transferred).  Likewise the relational hidden term
   its body ``xs.trunk.*`` is no explicit block (``trainer.EXPLICIT_BODY_PREFIXES``) and
    its read-out ``xs.R`` means nothing without that body, so neither is transferred -- the linear loading ``xs.B`` is."""
    if name.startswith(trainer.EXPLICIT_BODY_PREFIXES) or name == XS_READOUT:
        return False
    return (name in trainer.EXPLICIT_NAMES or name.startswith(trainer.EXPLICIT_PREFIXES)
            or name.split(".", 1)[0] in trainer.EXPLICIT_ROOTS)


def init_from_resolution(parents, config: Mapping, *, device: str = "cpu", store: Store | None = None,
                         prepared=None, controls=None) -> dict:
    """:func:`_init_from_resolution` (below) under ``controls`` (``rmf.controls``: a cancel is polled while the data are
    prepared; nothing is written either way)."""
    from . import controls as CTL

    with preserve_torch_runtime(), CTL.session(controls):
        return _init_from_resolution(parents, config, device=device, store=store, prepared=prepared)


def _init_from_resolution(parents, config: Mapping, *, device: str = "cpu", store: Store | None = None,
                          prepared=None) -> dict:
    """Case (d) (module docstring).  ``parents``: one artifact path or several (the candidates; the one of the nearest
    bar size, ``|log(bar_parent / bar_new)|`` smallest, among those with the new member's feature schema is used).
    ``config``: the NEW member's full training config (``command="train"``; its panel names the new resolution's store,
    or pass ``store=`` / ``prepared=``).  Nothing is written.

    Returns ``{"init_tensors": {name: array}, "lineage": {...}, "report": {...}}``: the new network's initial tensors with
    the explicit core replaced by the parent's (same name and shape; a code-indexed tensor only when the vocabularies
    of its field are equal), the lineage for ``trainer.train`` (``update_kind="resolution_init"``, ``parent_model_id``)
    and what was copied / left / why.  ``AdaptError`` when no candidate has the schema, or nothing could be copied."""
    cfg = validate_config(json.loads(json.dumps(config)), command="train")
    paths = [Path(p) for p in ([parents] if isinstance(parents, (str, os.PathLike)) else list(parents))]
    if not paths:
        raise AdaptError("no parent artifact given")
    run = trainer.prepare_run(cfg, "unused", device=device, store=store, prepared=prepared)
    prep, dcfg = run.prep, run.dcfg
    try:
        ncfg = trainer.net_config_from(cfg["net"], prep.meta, n_features=prep.n_features, n_q=prep.n_q,
                                       slot_season=prep.slot_season, funding_state=prep.funding_state)
    except ValueError as exc:
        raise AdaptError(f"invalid net config: {exc}") from exc
    schema = trainer.feature_schema(prep)
    basis = ncfg.basis_version               # == trainer.BASIS_VERSIONS[query_basis] at the default basis settings
    bar_new = float(run.panel.bar_seconds)
    cands, refused = [], {}
    for p in paths:
        a = load_artifact(p)
        why = schema_mismatch(a, schema, basis)
        cutoff = a.scope.get("available_from")
        if cutoff is not None and run.seal_policy.enforced and int(cutoff) >= run.seal_policy.seal_ns_for(bar_new):
            why = list(why) + ["parent information reaches the target resolution seal"]
        if why:
            refused[str(p)] = why
        else:
            bar = float(a.scope["supported"][0]["target_bar_seconds"])
            cands.append((abs(math.log(bar / bar_new)), bar, a.model_id, p, a))
    if not cands:
        raise AdaptError("no parent has the new member's feature schema, so no tensor can be transferred (train the "
                         "member from scratch, or give it the parent's features): "
                         + "; ".join(f"{p}: {' / '.join(w)}" for p, w in refused.items()))
    _, bar_p, _, path, art = min(cands, key=lambda c: c[:3])
    net = trainer.build_net(ncfg, dcfg, cfg, run.dev)
    init = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
    table = vocab_indexed_tensors(init, ncfg.to_dict())
    vocab = prep.meta.vocab
    copied, left = [], {}
    for name in init:
        if not _is_explicit(name):
            continue
        if name not in art.tensors:
            left[name] = "the parent has no such tensor"
        elif art.tensors[name].shape != init[name].shape or art.tensors[name].dtype != init[name].dtype:
            left[name] = f"shape {tuple(art.tensors[name].shape)} != the new member's {tuple(init[name].shape)}"
        elif name in table and list(art.cat_vocab[table[name]]) != list(vocab[table[name]]):
            left[name] = f"indexed by {table[name]} codes of another vocabulary"
        else:
            init[name] = np.array(art.tensors[name], copy=True)
            copied.append(name)
    if not copied:
        raise AdaptError(f"the schema matches but no explicit tensor of the parent fits the new member: {left}")
    info = {"kind": KIND_RESOLUTION, "parent_model_id": art.model_id, "parent_bar_seconds": bar_p,
            "bar_seconds": bar_new, "copied": copied}
    report = {**info, "parent_path": str(path), "left_at_initial_value": left, "refused_parents": refused,
              "candidates": [{"path": str(c[3]), "model_id": c[2], "bar_seconds": c[1]} for c in sorted(cands, key=lambda c: c[:3])],
              "feature_schema": schema, "basis_version": basis, "trained": False,
              "note": "horizons are counted in bars: the transferred coefficients are a starting point of the new "
                      "resolution, not a validated model; trainer.train(init_tensors=...) scores them as its epoch-0 "
                      "candidate and writes an artifact only if an epoch beats them"}
    lineage = {"parent_model_id": art.model_id, "update_kind": KIND_RESOLUTION,
               "scope": {"available_from": max(int(trainer.max_available(prep)),
                                                int(art.scope.get("available_from") or trainer.max_available(prep))),
                         KIND_RESOLUTION: {**copy.deepcopy(info),
                                           "parent_versions": copy.deepcopy(art.scope.get("versions") or {})},
                         **({} if is_research_evidence(art.scope) else {"research_evidence": False})},
               "configs": {KIND_RESOLUTION: copy.deepcopy(info)},
               "meta": {"update_kind": KIND_RESOLUTION, "parent_model_id": art.model_id}}
    if XS_LOADINGS in init:
        # (rmf.rel_acceptance): the parent's REL decisions hold in the new member by market VALUE (its
        # vocabulary may differ): a market the parent does not admit keeps a zero loading through the new training
        pol = RA.attach(lineage, art)
        if pol is not None:
            report["rel_acceptance"] = RA.report(pol, list(vocab[xs_group_field(str(ncfg.rel_group))]))
    return {"init_tensors": init, "lineage": lineage, "report": report}


def train_new_resolution(parents, config: Mapping, out_dir, *, device: str, store: Store | None = None,
                         weights=None, hooks: Mapping[str, Callable] | None = None, meta: Mapping | None = None,
                         trials_path=None, controls=None) -> dict:
    """Case (d) end to end: :func:`init_from_resolution`, then the normal trainer warm-started from it
    (``trainer.train(config, out_dir, init_tensors=..., lineage=...)``).  The trainer's warm-start rule applies: the
    transferred start is the epoch-0 candidate, and ``initial_kept=True`` (no artifact) is reported when no epoch beats
    it.  ``train.stage_a_epochs > 0`` is refused by the trainer together with a warm start.  Returns the training report
    with ``"resolution_init"`` = the transfer report and ``"registry_entry"``."""
    from . import controls as CTL

    with preserve_torch_runtime(), CTL.session(controls):              # (``controls``: rmf.controls; the trainer's stop rules apply)
        seed = init_from_resolution(parents, config, device=device, store=store)
        rep = trainer.train(json.loads(json.dumps(config)), out_dir, device=device, weights=weights, hooks=hooks,
                            meta=meta, trials_path=trials_path, store=store, init_tensors=seed["init_tensors"],
                            lineage=seed["lineage"])
    art_path = Path(out_dir) / ARTIFACT_FILE
    return {**rep, KIND_RESOLUTION: seed["report"], "artifact_path": str(art_path) if art_path.exists() else None,
            "registry_entry": candidate_entry(art_path) if art_path.exists() else None}


# =================================================================================================
# CLI
# =================================================================================================
def _pairs(items: Sequence[str], what: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for it in items or []:
        if "=" not in it:
            raise AdaptError(f"{what}: expected field=value, got {it!r}")
        f, v = it.split("=", 1)
        out.setdefault(f, []).append(v)
    return out


def _register(args, path, note: str) -> dict | None:
    if getattr(args, "register", None) is None or path is None:
        return None
    e = register_candidate(args.register, path, actor=args.actor, note=note)        # candidate only; never promoted
    return {"dir": str(args.register), "id": e["id"], "status": e["status"], "variant": e["variant"], "slot": e["slot"]}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rmf.adapt", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def reg(p):
        p.add_argument("--register", default=None, metavar="REGISTRY_DIR",
                       help="register the child as a CANDIDATE in this registry directory (never promoted)")
        p.add_argument("--actor", default=None, help="who registers (recorded in the registry log)")

    ft = sub.add_parser("fine-tune", help="(a) continue a finished model on its own spans")
    ft.add_argument("--parent", required=True)
    ft.add_argument("--config", required=True, help="experiment config (merged with the defaults; update.* keys apply)")
    ft.add_argument("--out", required=True, help="new output directory (never overwritten)")
    ft.add_argument("--device", required=True, choices=["cpu", "cuda", "directml"])
    ft.add_argument("--what-is-new", required=True, help="what this fine-tune changes (recorded in the child)")
    ft.add_argument("--trainable", default="all", choices=list(TRAINABLE))
    ft.add_argument("--rows", action="append", default=[], metavar="FIELD=VALUE",
                    help="train only these rows of the code-indexed tensors (repeatable), e.g. calendar_id=XNYS")
    ft.add_argument("--set", action="append", default=[], dest="overrides")
    ft.add_argument("--weights", default=None)
    ft.add_argument("--tag", action="append", default=[])
    ft.add_argument("--resume", action="store_true")
    reg(ft)

    un = sub.add_parser("unseen", help="(b) which targets are new to the model (nothing is trained)")
    un.add_argument("--parent", required=True)
    un.add_argument("--store", required=True, help="store directory (only meta.json is read)")
    un.add_argument("--targets", required=True, nargs="+")
    un.add_argument("--asof", default=None, help="metadata knowledge time (tz-aware ISO-8601; default now)")

    ev = sub.add_parser("extend-vocab", help="(c) add new category values to a schema-v2 artifact (no training)")
    ev.add_argument("--parent", required=True)
    ev.add_argument("--out", required=True, help="path of the NEW child artifact (must not exist)")
    ev.add_argument("--what-is-new", required=True)
    ev.add_argument("--store", default=None, help="add every category value of this store the parent does not hold")
    ev.add_argument("--add", action="append", default=[], metavar="FIELD=VALUE", help="explicit values (repeatable)")
    ev.add_argument("--init", default="unknown", choices=list(ROW_INITS))
    reg(ev)

    nr = sub.add_parser("new-resolution", help="(d) train a new member started from the nearest-resolution parent")
    nr.add_argument("--parents", required=True, nargs="+")
    nr.add_argument("--config", required=True, help="the NEW member's training config")
    nr.add_argument("--out", required=True)
    nr.add_argument("--device", required=True, choices=["cpu", "cuda", "directml"])
    nr.add_argument("--set", action="append", default=[], dest="overrides")
    nr.add_argument("--weights", default=None)
    nr.add_argument("--tag", action="append", default=[])
    reg(nr)

    args = ap.parse_args(argv)
    code, force = 0, False
    try:
        if args.cmd == "unseen":
            print(json.dumps(unseen_targets(args.parent, args.targets, args.store, asof=args.asof), indent=1))
            return 0
        if args.cmd == "extend-vocab":
            rep = extend_vocabulary(args.parent, args.out, what_is_new=args.what_is_new,
                                    add=_pairs(args.add, "--add") if args.add else None, store=args.store, init=args.init)
            rep["registry"] = _register(args, rep["artifact_path"], f"vocabulary extension of {rep['parent_model_id'][:16]}")
            print(json.dumps(rep, indent=1))
            return 0
        cfg = load_config(args.config, overrides=args.overrides + [f"device.name={args.device}"],
                          command="adapt" if args.cmd == "fine-tune" else "train")
        force = bool(cfg.get("device", {}).get("force_exit_on_hang", False))
        tags = dict(t.split("=", 1) for t in args.tag)
        if args.cmd == "fine-tune":
            rep = fine_tune(args.parent, cfg, args.out, device=args.device, what_is_new=args.what_is_new,
                            trainable=args.trainable, weights=args.weights, meta=tags, resume=args.resume,
                            rows=_pairs(args.rows, "--rows") or None)
            line = {k: rep[k] for k in ("outcome", "parent_model_id", "child_model_id", "artifact_path", "best_epoch",
                                        "epochs_run", "same_data", "duration_s")}
            if rep["selection_block"] is not None:
                line["selection_block"] = {k: rep["selection_block"][k] for k in ("change", "improved")}
            line["report"] = str(Path(args.out) / REPORT_FILE)
            line["registry"] = _register(args, rep["artifact_path"], f"fine-tune of {rep['parent_model_id'][:16]}")
        else:
            rep = train_new_resolution(args.parents, cfg, args.out, device=args.device, weights=args.weights, meta=tags)
            line = {"model_id": rep.get("model_id"), "initial_kept": rep.get("initial_kept", False),
                    "artifact_path": rep["artifact_path"], "best_epoch": rep.get("best_epoch"),
                    "parent_model_id": rep[KIND_RESOLUTION]["parent_model_id"], "copied": rep[KIND_RESOLUTION]["copied"]}
            line["registry"] = _register(args, rep["artifact_path"],
                                         f"new resolution from {rep[KIND_RESOLUTION]['parent_model_id'][:16]}")
        print(json.dumps(line))
    except BaseException:  # noqa: BLE001 - report, keep a non-zero code, still shut down in order
        import traceback

        traceback.print_exc()
        code = 1
    return trainer.finish(code, force_exit=force)


if __name__ == "__main__":
    sys.exit(main())
