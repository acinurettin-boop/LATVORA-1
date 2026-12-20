"""Training loop, checkpoint/resume, selection metric, calibration, artifact.

``train(config, out_dir, *, device)`` trains one model (family B/C network, or family A ridge) on one panel:

* train anchors  = ``anchors(prepared, panel, train_start, train_end)``       labels purged at ``train_end``
* selection      = anchors in ``[validation_start, validation_end)``          labels purged at ``validation_end``
* NOTHING at or after ``validation_end`` is ever touched: the Prepared object is physically truncated to
  ``available < validation_end`` before the first anchor is built (``test_start/test_end`` of the split are ignored).
* the epoch metric is the evaluation weighted sCRPS (``configs/protocol_weights.json``) over ``eval_queries`` on all
  selection anchors; early stopping ``train.patience``; ``last.pt``/``best.pt`` (atomic) hold model, optimizer,
  scheduler, RNG states, epoch/step, history, config hash and data_version.
* after training: sigma_scale calibration on the selection slice only, ``model.rmf`` artifact, ``training.json`` and one
  line in ``results/trials.jsonl``.

Structure (training lifecycle): a neural training is ``prepare_run`` (config, device, seeds, data, panel,
seal, weights) -> ``prepare_fit`` (anchors, network, optimizer) -> ``fit_loop`` (resume, epochs, checkpoints) ->
``finalize`` (calibration, artifact, report) on one ``TrainRun``; ``train`` is that sequence and ``rmf.update`` uses
``prepare_run`` for its own data set-up and ``train`` for the fit.  Options, every one off by default and then the run is the earlier one bit for bit: dense selection
(``train.selection_stride`` / ``selection_max_rows`` / ``selection_weights``), step checkpoints
(``train.ckpt_every_steps``; ``last.pt`` is then kept in two generations), parameter groups and anchoring
(``train.param_groups`` / ``train.anchor_l2``), the staged fit (``train.stage_a_epochs`` / ``stage_a_lr``).  The anchors
are held as arrays (``AnchorArray``).

CLI: ``python -m rmf.trainer --config exp.json --out runs/x --device cuda [--set a.b=v ...] [--resume]
[--tag system=B-rel --tag fold=F1 ...] [--trials results/trials.jsonl]``
"""
from __future__ import annotations

from statistics import NormalDist

import argparse
import collections
import contextlib
import copy
import dataclasses
import gc
import hashlib
import json
import math
import os
import queue
import random
import shutil
import subprocess
import sys
import threading
import time
import warnings
import zlib
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch

from . import __version__
from . import controls as CTL
from .training_runtime import fit_optimizer, preserve_torch_runtime, set_determinism
from . import dist as D
from . import rel_acceptance as RA
from .artifact import CORE_VERSION, KIND_A, KIND_NET, make_scope, save_artifact
from . import calibration as cal_mod
from .calibration import (ProtocolWeights, calibration_version, fit_sigma_scale, identity_calibration,
                          sigma_multiplier_array)
from .config import (HASH_NEUTRAL_DEFAULTS, config_hash, is_joint_xs_rel, iso_to_ns, joint_rel_config_diagnostics,
                     load_config, resolve_data_file)
from .device import device_report, reset_peak_memory, resolve_device
from .directml_optim import DirectMLAdamW
from .features import FeatureConfig, Prepared, PreparedStream, prepare, F, S_QUERY, prepared_feature_hash
from .forecast import short_hash
from .ids import CATEGORY_FIELDS, split_stream_id
from .labels import LabelConfig, _index_vector, mature_label_mask, valid_label_spans
from .loss_options import (LOSS_DEFAULTS, ROBUST_NLL_DEFAULTS, LossOptionError, loss_options, reference_ratio,
                           robust_nll_options, temper_nll_z)
from .models.net import Net, NetConfig, effective_scale
from .models.net import batch_need as net_batch_need
from .models.xs import BoundedBranchTerms
from .rank_loss import beta_neutral_target, cohort_lambdarank_ic_loss, cohort_rank_loss, preserve_rank_pair
from .horizon_loss import horizon_loss_mean
from .gradient_clip import TrainingLossError, TrainingPredictionError, TrainingScaleError, clip_grad_norm_stable_
from .loss_domain import loss_inputs, mixture_domain
from .chronological_spread import forward_spread_per_dh
from .training_schedule import ValidationCosineLR, effective_patience
from .policy import RESEARCH as RESEARCH_POLICY
from .policy import RESEARCH_SEAL_DAILY_NS, RESEARCH_SEAL_HOURLY_NS, SealPolicy, SealViolation  # noqa: F401 (re-exported)
from .sampler import (CTX_ANY_KEY, CTX_NEED_KEYS, FRESH_KEYS, SLOT_KEY, DataConfig, PanelSpec, anchor_columns, anchors,
                      build_batch, data_config_dict, eval_queries, placebo_audit,
                      rotate_offsets, rotate_sync_offsets, sample_queries)
from .store import Store, _stream_from_table

from .features import source_checkout_root  # noqa: E402

# the repository root in a source checkout (src/rmf/trainer.py -> rmf/ -> the repository root); None for an INSTALLED package, whose
# ``parents[3]`` is some directory of the environment, never a repository (features.source_checkout_root)
_REPO = source_checkout_root(__file__)
WEIGHTS_FILE = "protocol_weights.json"
# source-tree locations first (exactly the earlier lookup); an installed copy has no repository candidate and resolves
# to the package data ``rmf/_data/protocol_weights.json`` (F4; ``config.resolve_data_file``)

def _artifact_provenance(cfg, seed, *, split_ns=None) -> dict:
    """Artifact provenance (meta, outside the model id). One source of truth for the code: ``code_identity`` (own
    repository only, dirty flag and diff digest; None when installed). The split bounds are the RESOLVED ones of the
    run (``split_ns``: train/validation start/end in ns) -- never config keys that may not exist. Missing pieces make
    ``status`` "incomplete"; nothing here proves data content (the store data_version is in the scope)."""
    from ._version import __version__
    ci = code_identity()
    sec = cfg.get("calibration") if isinstance(cfg, dict) else None
    out = {"code": ci, "version": __version__, "seed": seed,
           "weights_version": sec.get("weights_version") if isinstance(sec, dict) else None,
           "split_ns": dict(split_ns) if split_ns else None}
    missing = []
    if not ci.get("git_commit"):
        missing.append("git_commit")
    if ci.get("git_dirty") is not False:            # unknown dirtiness is not a clean tree (V4-B12)
        missing.append("clean_tree")
    need = ("train_start", "train_end", "selection_start", "selection_end")
    sp = split_ns or {}
    if any(not isinstance(sp.get(k), (int, np.integer)) for k in need):
        missing.append("split_bounds")
    elif not (sp["train_start"] < sp["train_end"] and sp["selection_start"] < sp["selection_end"]):
        missing.append("split_order")
    out["status"] = "complete" if not missing else "incomplete"
    out["missing"] = missing
    return out


def weights_table_path(name: str = WEIGHTS_FILE) -> Path:
    """Path of an evaluation weight table by file name (``protocol_weights.json``, ``protocol_weights_m15.json``, ...): the
    source-tree file when it exists, else the package-data copy."""
    cands = () if _REPO is None else (_REPO / "configs" / name, _REPO / "rmf" / "configs" / name)
    return resolve_data_file(name, cands)


DEFAULT_WEIGHTS_PATH = weights_table_path(WEIGHTS_FILE)
CONTEXT_CONTRACT_PREFIX = "ctx-v1"
TORCH_BATCH_KEYS = (
    "tgt_x", "tgt_mask", "tgt_q", "tgt_cat", "ctx_x", "ctx_mask", "ctx_valid", "ctx_q", "ctx_cat", "ctx_dt", "ctx_bar",
    "pair_z", "pair_obs", "tgt_pair_z", "tgt_pair_obs", "queries", "y", "y_valid", "scale", "econ_excl",
    "ctx_scale_state", "tgt_scale_state",
)


class TrainingError(RuntimeError):
    code = "LATVORA_TRAINING_INVALID"


class _NonFiniteSelectionScore(FloatingPointError):
    code = "LATVORA_TRAINING_SCORE_NONFINITE"


class _EmptyTrainingFold(TrainingError):
    code = "LATVORA_TRAINING_EMPTY_FOLD"


class CheckpointError(TrainingError):
    """A checkpoint cannot be resumed from: truncated / unreadable, not a trainer checkpoint, or written by another run
    (config hash, data version, stage, warm start).  Raised before anything of it is loaded into the run."""
    code = "LATVORA_CHECKPOINT_INVALID"


# the keys every trainer checkpoint holds (``_save_ckpt``); a file without one of them is not a trainer checkpoint
CKPT_REQUIRED_KEYS = ("model", "optimizer", "scheduler", "rng", "state", "config_hash", "data_version")
CKPT_STATE_KEYS = ("epoch", "step", "history", "best", "best_epoch", "bad", "finished")
COHORT_ANCHOR_VERSION = 2


# =================================================================================================
# shared helpers (also used by evaluate.py)
# =================================================================================================
def truncate_prepared(prep: Prepared, max_asof_ns: int) -> Prepared:
    """Physical truncation: keep only bars with ``available < max_asof_ns`` (a prefix: availability is monotone)
    and COPY them, so nothing at/after the bound is referenced.  Causal features of the prefix are unchanged.

    When no bar of any stream lies at/after the bound (the data was already cut there, e.g. by ``load_store_cut`` or a
    streamed table), ``prep`` itself is returned: there is nothing to drop, and a copy would only double the memory."""
    bound = int(max_asof_ns)
    if all(ps.available.shape[0] == 0 or int(ps.available[-1]) < bound for ps in prep.streams.values()):
        return prep
    streams = {}
    for sid, ps in prep.streams.items():
        n = int(np.searchsorted(ps.available, bound, side="left"))
        streams[sid] = PreparedStream(
            sid=ps.sid, bar_seconds=ps.bar_seconds, close_time=ps.close_time[:n].copy(), available=ps.available[:n].copy(),
            logc=ps.logc[:n].copy(), vol=ps.vol[:n].copy(), X=ps.X[:n].copy(), obs=ps.obs[:n].copy(),
            ohlc_present=ps.ohlc_present[:n].copy(),
            scale_state=None if ps.scale_state is None else ps.scale_state[:n].copy(),
            vol_fallback=None if ps.vol_fallback is None else ps.vol_fallback[:n].copy(),
            vol_ref=None if ps.vol_ref is None else ps.vol_ref[:n].copy(),
            har_state=None if ps.har_state is None else ps.har_state[:n].copy(),
            rv_state=None if ps.rv_state is None else ps.rv_state[:n].copy(),
            slot_state=None if ps.slot_state is None else ps.slot_state[:n].copy(),
            funding_state=None if ps.funding_state is None else ps.funding_state[:n].copy(),
            ladder_state=None if ps.ladder_state is None else ps.ladder_state[:n].copy(),
            rough_state=None if getattr(ps, "rough_state", None) is None else ps.rough_state[:n].copy(),
            close_position=None if getattr(ps, "close_position", None) is None else ps.close_position[:n].copy())
    return Prepared(streams, prep.data_version, prep.feature_hash, prep.meta, seasonality=prep.seasonality,
                    calendar_har=prep.calendar_har, rv_state=prep.rv_state, rv_data_version=prep.rv_data_version,
                    slot_season=prep.slot_season, funding_state=prep.funding_state,
                    funding_data_version=prep.funding_data_version, ladder=prep.ladder,
                    ladder_halflife_seconds=tuple(prep.ladder_halflife_seconds),
                    ladder_data_versions=dict(prep.ladder_data_versions),
                    slot_layout=getattr(prep, "slot_layout", "auto"),
                    rough_vol_features=bool(getattr(prep, "rough_vol_features", False)))


# The research seal lives in ``rmf.policy`` (F1); these names are aliases of the same values and
# of the same exception class, so every earlier import keeps working.
SEAL_DAILY_NS = RESEARCH_SEAL_DAILY_NS     # the evaluation protocol: FS and everything after
SEAL_HOURLY_NS = RESEARCH_SEAL_HOURLY_NS   # HS and everything after


def seal_ns_for(bar_seconds: float) -> int:
    """Research seal of a bar size (the dates ``sealed_data_used`` is measured against under every seal policy)."""
    return SEAL_DAILY_NS if float(bar_seconds) >= 86_400.0 else SEAL_HOURLY_NS


def _panel_stream_seals(prep: Prepared, panel: PanelSpec, policy: SealPolicy = RESEARCH_POLICY) -> dict[str, int]:
    """Seal of every stream the panel can touch (targets and contexts): the earlier of the seal of the stream's own bar
    size and the seal of the panel's (target) bar size -- a context of another bar size is closed from the panel's seal on
    as well, because its bars enter the panel's anchors there.  The dates are the policy's (``protocol.seal_daily`` /
    ``protocol.seal_intraday``; default = the research dates = :func:`seal_ns_for`)."""
    ps_seal = policy.seal_ns_for(panel.bar_seconds)
    return {sid: min(ps_seal, policy.seal_ns_for(prep.streams[sid].bar_seconds))
            for sid in sorted(set(panel.target_streams) | set(panel.context_streams)) if sid in prep.streams}


def sealed_data_used(prep: Prepared, panel: PanelSpec, policy: SealPolicy = RESEARCH_POLICY) -> bool:
    """MEASURED: True iff some stream the panel can touch holds a bar whose ``available`` is at or
    after its seal (:func:`_panel_stream_seals`) in ``prep`` -- the data training / selection can read after the physical
    truncation at ``validation_end``."""
    seals = _panel_stream_seals(prep, panel, policy)
    return any(prep.streams[s].available.shape[0] > 0 and int(prep.streams[s].available[-1]) >= seal
               for s, seal in seals.items())


def check_seal(prep: Prepared, panel: PanelSpec, cut_ns: int, policy: SealPolicy = RESEARCH_POLICY) -> bool:
    """The seal guard of EVERY training data path (disk, ``store=``, ``prepared=``; authority matrix,
    ``research_train``).  ``prep`` is the data after the physical truncation at ``cut_ns`` (= ``validation_end``).  Refused
    with ``SealViolation``, exactly as :func:`load_store_cut` refuses a disk load: a cut beyond the seal of a touched stream,
    or any touched bar at/after its seal.  There is no bypass (``allow_sealed`` exists for the sealed evaluation load only).
    Returns the measured :func:`sealed_data_used` (False whenever it returns).

    ``policy`` (``protocol.seal_policy``, ``rmf.policy``; default = the research policy = the text above, unchanged).  Under
    the ``"external"`` policy nothing is refused; the return value is still the MEASURED :func:`sealed_data_used` (True when
    the data reach the research seal), and the caller marks the artifact ``scope.research_evidence = false``."""
    if not policy.enforced:
        return sealed_data_used(prep, panel, policy)
    for sid, seal in _panel_stream_seals(prep, panel, policy).items():
        if int(cut_ns) > seal:
            raise SealViolation(f"{sid}: validation_end {int(cut_ns)} is beyond the seal {seal} "
                                f"(bar_seconds={prep.streams[sid].bar_seconds}, panel bar_seconds={panel.bar_seconds})")
    used = sealed_data_used(prep, panel, policy)
    if used:
        raise SealViolation("the training data holds bars at/after the seal of their bar size (in-memory data path)")
    return used


def load_store_cut(directory, max_available_ns: int | None, *, allow_sealed: bool = False,
                   seal_policy: SealPolicy | None = None) -> Store:
    """Load a Store keeping only rows with ``available < max_available_ns`` (parquet filter: later rows are never
    materialised).  The cut store has its own ``data_version`` (it identifies exactly the data that was used).

    Sealed periods (daily: from 2025-01-01, hourly: from 2025-07-01) are refused: a cut beyond the seal, or no cut on a
    store whose files hold rows at/after the seal (checked from parquet statistics, nothing is read), raises
    ``SealViolation``.  ``allow_sealed=True`` is reserved for the single sealed re-evaluation."""
    from .bartable import read_parquet_filtered
    from .ids import MetaTable

    d = Path(directory)
    man = check_store_seal(d, max_available_ns, allow_sealed=allow_sealed, seal_policy=seal_policy)
    if max_available_ns is None:
        return Store.load(directory)
    mj = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    meta = MetaTable.from_records(mj["records"], vocab=mj["vocab"])
    streams = {}
    for e in man["streams"]:
        t = read_parquet_filtered(d / e["file"], available_op="<", available_ns=int(max_available_ns))
        if t.num_rows == 0:
            continue
        streams[e["sid"]] = _stream_from_table(t, e["instrument_id"], e["bar_seconds"])
    return Store(man["name"] + f"@<{int(max_available_ns)}", meta, streams)


def check_store_seal(directory, max_available_ns: int | None, *, allow_sealed: bool = False,
                     seal_policy: SealPolicy | None = None) -> dict:
    """The seal refusal of :func:`load_store_cut` on a store DIRECTORY, without loading any bar (the streamed data path,
    ``data.prepare_mode="streaming"``, uses it before ``bartable.StoreDir``): a cut beyond the seal of a stream's bar size,
    or no cut on a store whose files hold rows at/after the seal (parquet statistics), raises ``SealViolation``; nothing
    is checked with ``allow_sealed``.  Returns the store's manifest."""
    import pyarrow.parquet as pq

    d = Path(directory)
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if not allow_sealed:
        for e in man["streams"]:
            # the seal dates of the run's policy (protocol.seal_daily / seal_intraday); None = the research dates
            seal = seal_ns_for(e["bar_seconds"]) if seal_policy is None else seal_policy.seal_ns_for(e["bar_seconds"])
            if max_available_ns is not None:
                if int(max_available_ns) > seal:
                    raise SealViolation(f"{e['sid']}: cut {int(max_available_ns)} is beyond the seal {seal} "
                                        f"(bar_seconds={e['bar_seconds']})")
                continue
            md = pq.ParquetFile(d / e["file"]).metadata
            col = md.schema.to_arrow_schema().get_field_index("available")
            if col < 0:
                raise SealViolation(f"{e['sid']}: store file has no 'available' column; the seal cannot be checked "
                                    "without a cut")
            mx = None
            for i in range(md.num_row_groups):
                rg = md.row_group(i)
                if rg.num_rows == 0:
                    continue
                stats = rg.column(col).statistics
                if stats is None or not stats.has_min_max or stats.max is None:
                    raise SealViolation(f"{e['sid']}: row group {i} has no 'available' statistics; the seal cannot be "
                                        "checked without a cut")
                mx = int(stats.max) if mx is None else max(mx, int(stats.max))
            if mx is not None and mx >= seal:
                raise SealViolation(f"{e['sid']}: store holds rows at/after the seal and no cut was requested")
    return man


def _training_store(store: Store, end_ns: int) -> Store:
    # Otherwise an unpublished revision can veto the whole preparation.
    # Keep declared but not yet published peers as empty streams, exactly
    # as truncate_prepared does for a single-vintage in-memory panel.
    if any(store.data(s).has_revisions for s in store.streams):
        return store._raw_prefix(end_ns, keep_empty=True)
    return store


def max_available(prep: Prepared) -> int:
    """Latest availability across nonempty streams, or -1 when there are no rows."""
    return max((int(ps.available[-1]) for ps in prep.streams.values() if ps.available.shape[0]), default=-1)


def panel_from_config(entry: Mapping, prepared: Prepared) -> PanelSpec:
    """``panels[]`` entry -> PanelSpec.  Targets default to all streams with the panel's bar_seconds, contexts to all
    streams; ``exclude_streams`` are removed from both."""
    bs = float(entry["bar_seconds"])
    excl = set(entry.get("exclude_streams") or [])
    avail = sorted(prepared.streams)
    tgt = entry.get("target_streams")
    if tgt is None:
        tgt = [s for s in avail if abs(prepared.streams[s].bar_seconds - bs) < 1e-9]
    ctx = entry.get("context_streams")
    if ctx is None:
        ctx = avail
    tgt = sorted(s for s in tgt if s not in excl and s in prepared.streams)
    ctx = sorted(s for s in ctx if s not in excl and s in prepared.streams)
    if not tgt:
        raise TrainingError(f"panel {entry.get('name')}: no target streams")
    return PanelSpec(name=str(entry["name"]), target_streams=tgt, context_streams=ctx, bar_seconds=bs)


def panel_to_dict(panel: PanelSpec) -> dict:
    return {"name": panel.name, "bar_seconds": float(panel.bar_seconds), "target_streams": list(panel.target_streams),
            "context_streams": list(panel.context_streams)}


def _fitted_economic_ids(prep: Prepared, panel: PanelSpec, *, target_only: bool) -> set[str]:
    streams = set(panel.target_streams)
    if not target_only:
        streams.update(panel.context_streams)
    return {prep.meta.economic_id(split_stream_id(s)[0]) for s in streams
            if s in prep.streams and len(prep.streams[s].available)}


def panel_from_dict(d: Mapping) -> PanelSpec:
    return PanelSpec(name=d["name"], target_streams=list(d["target_streams"]), context_streams=list(d["context_streams"]),
                     bar_seconds=float(d["bar_seconds"]))


def pin_parent_semantics(net: dict, parent: Mapping) -> None:
    """Keep the feature definition of an already trained gate on continuation."""
    if parent.get("dir_core_skew_mode") == "shash_mc":
        net["shash_projected"] = bool(parent.get("shash_projected", False))
    for component, key in (("crash_tail", "crash_drawdown_origin"), ("tail_regimes", "tail_query_gate")):
        if parent.get(component):
            net[key] = bool(parent.get(key, False))


def net_config_from(cfg_net: Mapping, meta, n_features: int = F, n_q: int = S_QUERY,
                    slot_season: bool = False, funding_state: bool | None = None) -> NetConfig:
    """``slot_season`` (L29, from the prepared data): the scale branch reads ``tgt_slot_g``; the key enters the
    net config only when True (default configurations keep their serialised form).  ``funding_state`` (L31,
    ``Prepared.funding_state``; ``None`` = not checked): ``net.loc_funding`` reads the LAST four query scalars, so it is
    refused on prepared data without the funding columns."""
    if cfg_net.get("loc_funding") and funding_state is not None and not funding_state:
        raise ValueError("net.loc_funding=true needs feature.funding_table (the prepared data has no funding columns)")
    vocab = meta.vocab
    sizes = tuple(len(vocab[f]) + 1 for f in CATEGORY_FIELDS)     # index 0 = UNKNOWN
    d = dict(cfg_net)
    if d.get("dir_core_skew_mode") == "shash_mc":
        d.setdefault("shash_projected", True)
    spec = tuple(float(v) for v in (d.get("crash_tail_spec") or ()))
    if d.get("crash_tail"):
        from .models.tailguard import CRASH_V1
        d["crash_tail_spec"] = spec or CRASH_V1         # net.crash_tail_spec = [] (default): the V1 crash component
        d.setdefault("crash_drawdown_origin", True)
    elif not spec:
        d.pop("crash_tail_spec", None)
    if d.get("tail_regimes", 0) >= 2:
        d.setdefault("tail_query_gate", True)
    d["cat_vocab_sizes"] = list(sizes)
    d["n_features"] = int(n_features)
    d["n_q"] = int(n_q)
    if slot_season:
        d["slot_season"] = True
    return NetConfig.from_dict(d)


def context_contract(panel: PanelSpec, prepared: Prepared) -> str:
    bars = sorted({float(prepared.streams[s].bar_seconds) for s in panel.context_streams if s in prepared.streams})
    return f"{CONTEXT_CONTRACT_PREFIX}:{','.join(str(int(b) if float(b).is_integer() else b) for b in bars)};pair=anchor-v1"


# ---- artifact schema v2 ---------------------------------------------
# ordered column names of the per-bar feature matrix (features.py module docstring: f0..f8, f9..f11 with
# feature.extra_scale_features) and of the query scalars (S_QUERY base columns, then L1 / L24 / L26 / L31 in sampler order)
FEATURE_NAMES_BASE = ("ret", "range", "body", "gap", "relvol", "vol_present", "ohlc_present", "gap_obs", "vol_ratio")
FEATURE_NAMES_EXTRA = ("vr_fast_mid", "vr_mid_slow", "gk_ratio")
QUERY_NAMES_BASE = ("age", "avail_lag", "log_bar_seconds", "log_annualised_vol", "window_observed_fraction")
QUERY_NAMES_SEASON = ("sin_hour", "cos_hour", "sin_weekday", "cos_weekday")
QUERY_NAMES_HAR = ("har_day", "har_week", "har_month")
QUERY_NAMES_RV = ("rv_1", "rv_2", "rv_3", "rv_present")
QUERY_NAMES_FUNDING = ("funding_rate", "funding_ewma_3d", "funding_ewma_30d", "funding_present")
BASIS_VERSIONS = {"fourier": "fourier-v1", "termstruct": "termstruct-v1", "termstruct_ortho": "termstruct-ortho-v1"}     # models/fourier.py (net.query_basis)
VARIANT_OF_MODE = {"self": "SELF", "relational": "REL"}                         # other modes (pooled, placebo): null


def artifact_schema_of(cfg: Mapping) -> str:
    """``artifact.schema`` of a merged config; a config without the key (written before it existed) is ``"v1"``."""
    return str((cfg.get("artifact") or {}).get("schema", "v1"))


def feature_schema(prep: Prepared) -> dict:
    """``{"features": [...], "query_scalars": [...]}``: the ordered names of the columns ACTUALLY present in the prepared
    data (the last-bar feature columns of ``X`` and the query-scalar columns of ``tgt_q`` / ``ctx_q``).  The lengths are
    checked against ``prep.n_features`` / ``prep.n_q`` (a mismatch means a column this table does not know: refused)."""
    feats = list(FEATURE_NAMES_BASE)
    if prep.n_features == len(FEATURE_NAMES_BASE) + len(FEATURE_NAMES_EXTRA):
        feats += list(FEATURE_NAMES_EXTRA)
    qs = list(QUERY_NAMES_BASE)
    if prep.seasonality:
        qs += list(QUERY_NAMES_SEASON)
    from .features import ROUGH_NAMES, har_query_names, rv_query_names

    if prep.calendar_har:                        # QUERY_NAMES_HAR for the default three rungs (any list length: features)
        qs += list(har_query_names(prep.har_width))
    if getattr(prep, "rough_vol_features", False):
        qs += list(ROUGH_NAMES)
    if prep.rv_state:                            # QUERY_NAMES_RV for the default three half-lives
        qs += list(rv_query_names(prep.rv_width))
    if prep.ladder:                              # L35: ``ladder_<T>s`` per rung + ``ladder_fine_present`` (rmf.ladder)
        from .ladder import ladder_column_names

        qs += list(ladder_column_names(prep.ladder_halflife_seconds))
    if prep.funding_state:
        qs += list(QUERY_NAMES_FUNDING)
    if len(feats) != prep.n_features or len(qs) != prep.n_q:
        raise TrainingError(f"feature schema: {prep.n_features} feature / {prep.n_q} query-scalar columns are present but "
                            f"{len(feats)} / {len(qs)} names are known (artifact schema v2 names every column)")
    return {"features": feats, "query_scalars": qs}


def artifact_v2_fields(cfg: Mapping, ncfg: NetConfig, dcfg: DataConfig, prep: Prepared) -> tuple[dict, dict]:
    """``(header fields, scope entries)`` of a schema-v2 artifact (``artifact.V2_HEADER_FIELDS`` / ``V2_SCOPE_FIELDS``).

    ``cat_vocab`` is the vocabulary the category codes of this training were built from (``prep.meta.vocab``: field ->
    ordered values, code = position + 1).  ``predict_limits`` are the ``data.max_age_bars`` / ``data.max_store_age_bars``
    of the merged config.  ``scope.dh_range`` is the trained range ``data.delays x [data.horizon_min, data.horizon_max]``."""
    fields = {
        "cat_vocab": {f: list(prep.meta.vocab[f]) for f in CATEGORY_FIELDS},
        "feature_schema": feature_schema(prep),
        "basis_version": ncfg.basis_version,     # == BASIS_VERSIONS[query_basis] at the default basis settings
        "core_version": CORE_VERSION,
        "variant": VARIANT_OF_MODE.get(ncfg.mode),
        "base_model_id": None,
        "predict_limits": {"max_age_bars": float(cfg["data"]["max_age_bars"]),
                           "max_store_age_bars": float(cfg["data"]["max_store_age_bars"])},
    }
    scope = {"dh_range": {"delays": sorted(int(d) for d in dcfg.delays), "h_min": int(dcfg.horizon_min),
                          "h_max": int(dcfg.horizon_max)},
             "scope_mode": str((cfg.get("forecast") or {}).get("scope_mode", "grid"))}
    return fields, scope


def panel_sources(entry: Mapping, fcfg: FeatureConfig, cut_ns: int | None, *, allow_sealed: bool = False,
                  seal_policy: SealPolicy | None = None) -> dict:
    """The ``sources`` argument of ``features.prepare`` for a run (data binding by role):
    ``{bar_seconds: Store}`` of the panel entry's ``sources = [{"bar_seconds", "path"}]``, each loaded through
    :func:`load_store_cut` at ``cut_ns`` like the panel's own store (same physical cut, same seal refusal).  ``{}`` when the
    entry binds none or ``feature.ladder`` is off (nothing is opened)."""
    from .features import source_stores

    if not fcfg.ladder or not entry.get("sources"):
        return {}
    return source_stores(entry["sources"], lambda p: load_store_cut(p, cut_ns, allow_sealed=allow_sealed,
                                                                    seal_policy=seal_policy), end_ns=cut_ns)


def ladder_scope_entries(prep: Prepared, target_bar_seconds: float) -> dict:
    """Scope entries of a run with ``feature.ladder``, ``{}``
    when the ladder is off (the scope is then exactly the earlier one): ``requires`` = one ``{"role": "ladder",
    "bar_seconds": f, "optional": true}`` per bound source that can feed a rung of the target bar size (``[]`` = trained
    without a source) and ``source_data_versions = {"ladder": {"<f>": data_version}}`` of every bound source.  No path."""
    if not prep.ladder:
        return {}
    from .ladder import LADDER_ROLE, ladder_requirements

    vers = dict(prep.ladder_data_versions)
    return {"requires": ladder_requirements(float(target_bar_seconds), list(vers), prep.ladder_halflife_seconds),
            "source_data_versions": {LADDER_ROLE: {f"{float(f):g}": str(v) for f, v in sorted(vers.items())}}}


def batch_to_torch(batch: Mapping, device) -> dict:
    """Move the tensors of a batch dictionary to ``device``.  A reduced batch (``build_batch(need=...)``) lacks the context
    arrays its consumer does not read: only the keys that exist are moved (no placeholder is created); every other key of
    ``TORCH_BATCH_KEYS`` is required as before."""
    dev = torch.device(device)
    items: list[tuple[str, object]] = []
    for k in TORCH_BATCH_KEYS:
        if k not in batch and k in CTX_NEED_KEYS:
            continue
        items.append((k, batch[k]))
    # xs_stat / xs_n (rmf.xs.XS_KEYS): only with data.xs_stats
    if "mae" in batch:                          # train.w_mae path label (sampler.PATH_LABELS)
        items.append(("mae", batch["mae"]))
    if "ext" in batch:                          # external signals (sampler.EXTERNAL, net.external_families)
        items.append(("ext", batch["ext"]))
    for k in FRESH_KEYS + (CTX_ANY_KEY, SLOT_KEY, "xs_stat", "xs_n"):  # fresh_*: only with data.fresh_pairs (L11);
        if k in batch:                       # ctx_any: only in a reduced batch that asked for it; tgt_slot_g: L29 only
            items.append((k, batch[k]))
    if dev.type == "cuda":
        # Coalesce per-dtype CPU tensors into a small number of contiguous H2D transfers (exact dtypes & values).
        by_dtype: dict[torch.dtype, list[tuple[str, tuple, int, torch.Tensor]]] = {}
        for k, v in items:
            arr = v if (isinstance(v, np.ndarray) and v.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(v)
            t = torch.from_numpy(arr)
            by_dtype.setdefault(t.dtype, []).append((k, tuple(t.shape), t.numel(), t.reshape(-1)))
        out = {}
        for group in by_dtype.values():
            if len(group) == 1:
                k, shape, _, flat = group[0]
                out[k] = flat.to(dev, non_blocking=True).view(shape)
            else:
                parts = [g[3] for g in group]
                size = sum(g[2] for g in group)
                cpu_packed = None
                if size * parts[0].element_size() >= 1024 * 1024:
                    # Large CUDA/ROCm batches otherwise stage a pageable allocation
                    # during .to(). Pack directly into pinned memory; PyTorch's
                    # pinned allocator tracks the asynchronous copy lifetime.
                    # No persistent user buffer is reused while a copy is live.
                    try:
                        cpu_packed = torch.empty(size, dtype=parts[0].dtype, pin_memory=True)
                    except RuntimeError:
                        pass  # Pinning unavailable/resource-limited: retain the original transfer.
                if cpu_packed is None:
                    cpu_packed = torch.cat(parts)
                else:
                    torch.cat(parts, out=cpu_packed)
                packed = cpu_packed.to(dev, non_blocking=True)
                offset = 0
                for k, shape, n, _ in group:
                    out[k] = packed[offset:offset + n].view(shape)
                    offset += n
        return out
    out = {}
    for k, v in items:
        arr = v if (isinstance(v, np.ndarray) and v.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(v)
        out[k] = torch.from_numpy(arr).to(dev)
    return out


def load_weights(weights, version: str | None = None) -> ProtocolWeights:
    """the evaluation weight table (object, path or the default file).  ``version`` (the config's
    ``calibration.weights_version``) is checked for every source, a ready object included.  A table read from a file
    carries the file's SHA-256 as ``source_sha256`` (an object built in memory has none: :func:`weights_sha256` -> None).
    ``version = "equal_eval_dh"`` without ``weights`` is the built-in rule table (``calibration.EqualEvalWeights``; no file)."""
    if isinstance(weights, ProtocolWeights):
        # Binding a rule to a run mutates its table and diagnostics. A reused
        # caller object must retain its original grid and HPO fingerprint.
        w = copy.deepcopy(weights) if isinstance(weights, cal_mod.EqualEvalWeights) else weights
    elif weights is None and version == cal_mod.EQUAL_EVAL_DH:
        # the built-in rule table: equal weights over the d = 1 cells of the run's evaluation grid, any
        # panel name -- no file (calibration.EqualEvalWeights; ``check_weights`` binds the panel's grid)
        w = cal_mod.EqualEvalWeights()
    elif weights is None and version == cal_mod.EQUAL_EVAL_DH_D0H1:
        w = cal_mod.EqualEvalWeightsD0H1()   # the rule with the trained (0, 1) cell in the selection score (opt-in)
    elif weights is None and version == cal_mod.EQUAL_ALL_DH:
        w = cal_mod.EqualAllWeights()        # every grid cell weighted (opt-in)
    else:
        path = Path(weights) if weights is not None else DEFAULT_WEIGHTS_PATH
        if not path.exists():
            raise TrainingError(f"protocol weights file not found: {path} (needed for the PROTOCOL §8 selection metric)")
        raw = path.read_bytes()
        w = ProtocolWeights.from_obj(json.loads(raw))
        w.source_sha256 = hashlib.sha256(raw).hexdigest()
    if version is not None and w.version != version:
        raise TrainingError(f"protocol weights version {w.version!r} != calibration.weights_version {version!r}")
    return w


def weights_sha256(w: ProtocolWeights) -> str | None:
    """SHA-256 of the file the table was read from (None for a table built in memory)."""
    return getattr(w, "source_sha256", None)


def _selection_metric(wts: ProtocolWeights, panel: str, eval_dh) -> dict:
    """The effective cell weights and their existing checkpoint fingerprint."""
    cells = [[int(d), int(h), wts.weight(panel, d, h)] for d, h in sorted(set(map(tuple, eval_dh)))]
    encoded = json.dumps([wts.version, panel, cells], allow_nan=False, separators=(",", ":")).encode()
    return {"panel": panel, "version": wts.version, "cells": cells, "sha256": hashlib.sha256(encoded).hexdigest()}


def _selection_weights_sha256(r: TrainRun) -> str:
    return _selection_metric(r.wts, r.panel.name, r.dcfg.eval_dh)["sha256"]


def check_weights(wts: ProtocolWeights, panel_name: str, eval_dh) -> None:
    """The weight-table check of a run, BEFORE its first training step (called by :func:`train` right
    after :func:`prepare_run`, and by the family-A path): the table must give a weight
    > 0 to at least one cell of the panel, and to at least one cell of the run's evaluation grid ``data.eval_dh`` -- else
    the selection score is undefined.  (Without this check the first case surfaced in :func:`balanced_score` and the
    second as a non-finite score, both only at the first selection pass, i.e. after a whole epoch.)  The built-in table
    ``equal_eval_dh`` is bound to the panel's grid here."""
    cells = sorted({(int(d), int(h)) for d, h in eval_dh})
    if isinstance(wts, cal_mod.EqualEvalWeights):
        wts.bind(panel_name, cells)
        if not wts.cells(panel_name):
            raise TrainingError(f"calibration.weights_version={cal_mod.EQUAL_EVAL_DH!r} weights the d = "
                                f"{cal_mod.PRIMARY_DELAY} cells of data.eval_dh equally, but the grid {cells} of panel "
                                f"{panel_name!r} has none (add a d = {cal_mod.PRIMARY_DELAY} cell, or pass a weight file)")
        return
    if not wts.cells(panel_name):
        raise TrainingError(f"protocol weights carry no cell with weight > 0 for panel {panel_name!r} "
                            f"(panels in the table: {sorted({p for p, _, _ in wts.table})}); write a weight file for the "
                            f"panel or set calibration.weights_version={cal_mod.EQUAL_EVAL_DH!r} (equal weights over the "
                            "d = 1 cells of data.eval_dh)")
    if not any(wts.weight(panel_name, d, h) > 0 for d, h in cells):
        raise TrainingError(f"protocol weights {wts.version!r} give weight 0 to every cell of data.eval_dh {cells} for "
                            f"panel {panel_name!r} (weighted cells: {wts.cells(panel_name)}): the selection score would "
                            "be undefined")


SCALE_CLAMP_TOL = 1e-6      # |log scale_mult| >= net.sigma_term_clip - tol counts as "at the clamp" (float32 exp / log)


def scale_saturated(net, out: Mapping) -> np.ndarray | None:
    """``bool[B, Q]``: the scale term ``f_sigma`` of each (row, query) sits at ``+-net.sigma_term_clip`` (``scale_mult =
    exp(clip(f_sigma))``, models/scale_branch.py), read from the network output; None for a network without the family-D
    scale branch (``scale_mult == 1``, no clamp).  Limits."""
    clip = getattr(getattr(net, "cfg", None), "sigma_term_clip", None)
    if clip is None or getattr(net, "scale_branch", None) is None:
        return None
    m = out["scale_mult"]
    m = m.detach().cpu().double().numpy() if torch.is_tensor(m) else np.asarray(m, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(np.log(m)) >= float(clip) - SCALE_CLAMP_TOL


def saturation_report(sel: Mapping, clip) -> dict | None:
    """``training.json["scale_saturation"]`` from a selection pass: per ``(d, h)`` cell the selection rows, the rows whose
    scale term is at the clamp and their fraction (None for a network without the clamp)."""
    sat = sel.get("scale_clamped")
    if sat is None:
        return None
    per, rows, hit = {}, 0, 0
    for (d, h), n in sel["counts"].items():
        c = int(sat.get((d, h), 0))
        per[f"{d},{h}"] = {"rows": int(n), "clamped": c, "fraction": (c / n if n else None)}
        rows, hit = rows + int(n), hit + c
    return {"clip": float(clip), "tol": SCALE_CLAMP_TOL, "rows": rows, "clamped": hit,
            "fraction": (hit / rows if rows else None), "per_dh": per}


_CODE_IDENTITY: dict | None = None


def code_identity(*, refresh: bool = False) -> dict:
    """Git identity of the working tree this code was loaded from, read once per process (the code a process runs is
    the code it imported): ``{"git_commit", "git_dirty", "git_diff_sha256"}``.  ``git_dirty`` = tracked files differ from
    HEAD (untracked files are not counted), ``git_diff_sha256`` = first 16 hex of sha256(``git diff HEAD``).  Any failure
    (no git, not a repository, timeout) gives ``None`` values; it never fails a training.  Record-keeping only: these
    keys enter neither the config hash nor the model id."""
    global _CODE_IDENTITY
    if _CODE_IDENTITY is not None and not refresh:
        return dict(_CODE_IDENTITY)
    ident = {"git_commit": None, "git_dirty": None, "git_diff_sha256": None}
    if _REPO is None:                        # an installed package: no repository of its own (rmf.__version__ says it)
        _CODE_IDENTITY = ident
        return dict(ident)
    try:
        def git(*args, cwd):
            r = subprocess.run(["git", "--no-optional-locks", *args], cwd=str(cwd), input=b"",
                               capture_output=True, timeout=60, check=True)
            return r.stdout

        root = git("rev-parse", "--show-toplevel", cwd=Path(__file__).resolve().parent).decode("utf-8").strip()
        if not _is_own_repository(root):
            # the package is installed inside ANOTHER repository (a consumer's checkout, a virtual environment in it):
            # that repository's commit says nothing about this code -- no git identity; the version is rmf.__version__
            # (scope.versions.code)
            _CODE_IDENTITY = ident
            return dict(ident)
        commit = git("rev-parse", "HEAD", cwd=root).decode("ascii").strip()
        diff = git("diff", "HEAD", "--no-color", "--no-ext-diff", cwd=root)
        status = git("status", "--porcelain", "--untracked-files=no", cwd=root)
        ident = {"git_commit": commit, "git_dirty": bool(status.strip()),
                 "git_diff_sha256": hashlib.sha256(diff).hexdigest()[:16]}
    except Exception:  # noqa: BLE001 - record keeping must never fail a training
        pass
    _CODE_IDENTITY = ident
    return dict(ident)


def _is_own_repository(root) -> bool:
    """True iff the git working tree at ``root`` is the one this package is loaded from: its ``rmf/src/rmf/__init__.py``
    is this module's own ``__init__.py`` (an installed copy inside some other repository is not)."""
    try:
        own = (Path(__file__).resolve().parent / "__init__.py").resolve()
        cand = Path(root) / "rmf" / "src" / "rmf" / "__init__.py"
        return cand.is_file() and cand.resolve() == own
    except OSError:
        return False


def child_versions(parent_versions: Mapping | None, **updates) -> dict:
    """``scope.versions`` of a child artifact derived from a parent's (relational stage, recalibration, ...): the parent's
    entries, with ``code`` and the git identity of the code RUNNING now (``rmf.__version__``, :func:`code_identity`), the
    parent's ``code`` / ``code_commit`` kept as ``parent_code`` / ``parent_code_commit``, then ``updates``.
    ``scope.versions`` is outside the model id, so this never moves an id."""
    pv = dict(parent_versions or {})
    ci = code_identity()
    out = {**pv, "code": __version__, "code_commit": ci["git_commit"], "code_dirty": ci["git_dirty"],
           "code_diff_sha256": ci["git_diff_sha256"], "parent_code": pv.get("code"),
           "parent_code_commit": pv.get("code_commit")}
    out.update(updates)
    return out


def _package_source_digest(root: Path) -> str | None:
    """Path-independent fallback for a Python package unpacked without Git."""
    digest = hashlib.sha256()
    try:
        files = sorted((p for p in root.rglob("*.py") if not p.is_symlink() and p.is_file()),
                       key=lambda p: p.relative_to(root).as_posix())
        for path in files:
            digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    except (OSError, ValueError):
        return None  # an inaccessible source tree must never abort training
    return digest.hexdigest() if files else None


def _report_provenance(wts: ProtocolWeights, panel: str, eval_dh) -> dict:
    """Additive training.json keys (record keeping; outside the config hash and the model id)."""
    identity = code_identity()
    result = {"weights_sha256": weights_sha256(wts), "code_identity": identity,
              "selection_metric": _selection_metric(wts, panel, eval_dh)}
    if identity["git_commit"] is None:
        result["package_source_sha256"] = _package_source_digest(Path(__file__).resolve().parent)
    return result


def _policy_report(policy: SealPolicy) -> dict:
    """Additive training.json keys of a non-default seal policy: nothing under ``"research"`` (the report is the earlier
    one); under ``"external"`` the policy name and ``research_evidence = false`` (next to the measured
    ``sealed_data_used``)."""
    if policy.research_evidence:
        return {}
    return {"seal_policy": policy.name, "research_evidence": False}


def _provenance(wts: ProtocolWeights, panel: str, eval_dh) -> dict:
    """Additive keys of the artifact's ``scope.versions`` (scope.versions does not enter the model id)."""
    ci = code_identity()
    return {"weights_sha256": weights_sha256(wts), "selection_weights_sha256": _selection_metric(wts, panel, eval_dh)["sha256"],
            "code_commit": ci["git_commit"], "code_dirty": ci["git_dirty"],
            "code_diff_sha256": ci["git_diff_sha256"]}


def peak_ram_bytes() -> int | None:
    """Peak resident set of this process in bytes (Windows: PeakWorkingSetSize; POSIX: ru_maxrss, which macOS reports in
    bytes and Linux / the other POSIX systems in KiB)."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            fn = k32.K32GetProcessMemoryInfo
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            fn.restype = wintypes.BOOL
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return int(pmc.PeakWorkingSetSize)
        except Exception:  # noqa: BLE001
            return None
        return None
    try:
        import resource

        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return rss if sys.platform == "darwin" else rss * 1024
    except Exception:  # noqa: BLE001
        return None


def _write_synced(obj, tmp: Path) -> None:
    """``torch.save`` into ``tmp``, synced to disk; on any failure the partial file is removed."""
    try:
        torch.save(obj, tmp)
        with open(tmp, "r+b") as f:
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    _write_synced(obj, tmp)
    os.replace(tmp, path)


def _atomic_text(path: Path, text: str) -> None:
    """Write a text file atomically (tmp synced to disk + replace): a reader sees the whole earlier file or the whole new
    one, also after a power loss."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _rng_state_copy(state: dict) -> dict:
    """An independent copy of a bit-generator state. PCG64 holds only ints, so copying its two dict levels suffices;
    any other generator falls back to ``copy.deepcopy``."""
    inner = state.get("state")
    if state.get("bit_generator") == "PCG64" and isinstance(inner, dict) and all(
            type(v) is int for v in inner.values()):
        out = dict(state)
        out["state"] = dict(inner)
        return out
    return copy.deepcopy(state)


def _rng_state_json(rng: np.random.Generator) -> str:
    return json.dumps(rng.bit_generator.state)


def _rng_from_json(s: str) -> np.random.Generator:
    st = json.loads(s)
    bg = np.random.PCG64()
    bg.state = st
    return np.random.Generator(bg)


def _capture_rng(rng: np.random.Generator) -> dict:
    st = random.getstate()
    return {
        "numpy": _rng_state_json(rng),
        "torch": torch.get_rng_state(),
        # get_rng_state_all eagerly creates a GPU context. A CPU-only run has
        # no live GPU RNG to checkpoint; preserve any already initialized one.
        "cuda": [s for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else [],
        "python": json.dumps([st[0], list(st[1]), st[2]]),
    }


def _restore_rng(state: Mapping) -> np.random.Generator:
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    p = json.loads(state["python"])
    random.setstate((p[0], tuple(p[1]), p[2]))
    return _rng_from_json(state["numpy"])


def _time_ns(cfg_split: Mapping, key: str) -> int:
    return iso_to_ns(cfg_split[key])


# =================================================================================================
# selection pass (network)
# =================================================================================================
def _mixture_arrays(out: Mapping, batch: Mapping) -> tuple[np.ndarray, ...]:
    """Network output -> numpy float64 (weights [B,Q,K], mu, sigma)."""
    # DirectML does not reliably support f64 softmax or f64 GPU->CPU readback.
    # These are inference-only score arrays: move f32 to CPU first, then cast.
    logits = out["logits"].detach().cpu().double()
    w = torch.softmax(logits, dim=-1).numpy()
    return (w, out["mu"].detach().cpu().double().numpy(),
            out["sigma"].detach().cpu().double().numpy())


def _selection_cpu_output(out: Mapping) -> Mapping:
    """Copy CUDA/ROCm score inputs once, keeping their exact dtype and values.

    The score arithmetic, including float64 CPU softmax, remains unchanged.
    CPU, DirectML and unusual/mixed output dtypes retain the original path.
    """
    keys = ("logits", "mu", "sigma", "scale_mult")
    values = tuple(out.get(k) for k in keys)
    if not all(torch.is_tensor(v) for v in values):
        return out
    first = values[0]
    if first.device.type != "cuda" or first.dtype not in (torch.float32, torch.float64):
        return out
    if any(v.device != first.device or v.dtype != first.dtype or v.layout != torch.strided for v in values):
        return out
    packed = torch.cat([v.detach().reshape(-1) for v in values]).cpu()
    copied = dict(out)
    offset = 0
    for key, value in zip(keys, values):
        size = value.numel()
        copied[key] = packed[offset:offset + size].view(value.shape)
        offset += size
    return copied


def _accum_selection_batch(model: Net, batch: Mapping, out: Mapping, d_q: np.ndarray, h_q: np.ndarray,
                           y: np.ndarray, sc_model: np.ndarray, sc: np.ndarray,
                           sums: np.ndarray, cnts: np.ndarray, sat_cnt: np.ndarray | None,
                           cols: dict[str, list] | None, collect: bool,
                           tb: Mapping[str, torch.Tensor] | None = None,
                           sc_t: torch.Tensor | None = None,
                           deferred_reds: list[torch.Tensor] | None = None) -> None:
    """Score one forward output ``out`` on a selection batch and accumulate CRPS/saturation stats."""
    logits = out["logits"]
    if not collect and tb is not None and torch.is_tensor(logits) and logits.device.type == "cuda":
        dev = logits.device
        sc_dev = sc_t if sc_t is not None else torch.from_numpy(np.ascontiguousarray(sc)).to(device=dev, dtype=torch.float64)
        sc_m_dev = tb["scale"].double()
        ok_s = (sc_dev > 0) & (sc_m_dev > 0) & torch.isfinite(sc_dev) & torch.isfinite(sc_m_dev)
        eff = sc_m_dev * out["scale_mult"].detach().double()
        ratio = torch.where(ok_s, eff / torch.where(ok_s, sc_dev, torch.ones_like(sc_dev)), torch.ones_like(sc_dev))
        mu_d = out["mu"].detach().double() * ratio.unsqueeze(-1)
        sg_d = out["sigma"].detach().double() * ratio.unsqueeze(-1)
        lg_d = logits.detach().double()
        observed = tb["y_valid"]
        valid_t = observed & ok_s
        z_t = torch.where(valid_t, tb["y"].double() / torch.where(sc_dev > 0, sc_dev, torch.ones_like(sc_dev)),
                          torch.zeros_like(sc_dev))
        domain = (ok_s & torch.isfinite(eff) & (eff > 0.) & torch.isfinite(z_t) &
                  torch.isfinite(ratio) & (ratio > 0.) & mixture_domain(lg_d, mu_d, sg_d))
        live = observed & domain
        crps_t = D.gmm_crps(torch.where(live.unsqueeze(-1), lg_d, torch.zeros_like(lg_d)),
                            torch.where(live.unsqueeze(-1), mu_d, torch.zeros_like(mu_d)),
                            torch.where(live.unsqueeze(-1), sg_d, torch.ones_like(sg_d)),
                            torch.where(live, z_t, torch.zeros_like(z_t)))
        # A broken mature forecast must remain an error after asynchronous
        # reductions; otherwise ProtocolWeights could omit that nonfinite
        # cell and report an artificially improved balanced validation score.
        per = torch.where(observed & ~domain, torch.full_like(crps_t, torch.nan),
                          torch.where(live, crps_t, torch.zeros_like(crps_t)))
        vf = observed.double()
        reductions = [per.sum(dim=0), vf.sum(dim=0)]
        if sat_cnt is not None:
            clip = getattr(getattr(model, "cfg", None), "sigma_term_clip", None)
            if clip is not None and getattr(model, "scale_branch", None) is not None:
                m_t = out["scale_mult"].detach().double()
                sat_t = (torch.abs(torch.log(m_t)) >= float(clip) - SCALE_CLAMP_TOL) & valid_t
                reductions.append(sat_t.sum(dim=0))
        packed_gpu = torch.stack([value.view(torch.uint8) for value in reductions])
        if deferred_reds is not None:
            deferred_reds.append(packed_gpu)
            return
        # One host transfer for the per-query reductions. Reinterpret bytes to keep the float64 and int64 values exact.
        packed = packed_gpu.cpu().numpy()
        sums += packed[0].view(np.float64)
        cnts += packed[1].view(np.float64)
        if len(reductions) == 3:
            sat_cnt += packed[2].view(np.int64)
        return
    del tb, sc_t
    out = _selection_cpu_output(out)
    w, mu, sg = _mixture_arrays(out, batch)
    # family D: the mixture lives in the z-space of scale*scale_mult; rescale it to the volatility standardisation
    # y/scale (a positive rescaling of a Gaussian mixture is exact), so CRPS here IS the sCRPS and rows stay comparable.
    # B/C: scale_mult == 1, a bit-exact no-op.
    ok_s = (sc > 0) & (sc_model > 0) & np.isfinite(sc) & np.isfinite(sc_model)
    eff = effective_scale({"scale": sc_model}, out)               # the model's own standardiser (scale * scale_mult)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        ratio = np.where(ok_s, eff / np.where(ok_s, sc, 1.0), 1.0)
        mu, sg = mu * ratio[..., None], sg * ratio[..., None]
        valid = batch["y_valid"]
        z = np.where(valid, y / np.where(sc > 0, sc, 1.0), 0.0)
    # Validate raw logits as well as normalized masses: a finite very
    # negative logit can round to zero mass without being structurally absent.
    # The CPU and GPU paths must admit exactly the same model domain.
    raw_logits = out["logits"].detach().cpu().double().numpy()
    active = raw_logits != -np.inf
    finite_logits = np.isfinite(raw_logits)
    mix_ok = ((finite_logits | ~active).all(-1) & finite_logits.any(-1) &
              np.isfinite(w).all(-1) & (w >= 0.).all(-1) & (w > 0.).any(-1) &
              ((~active) | (np.isfinite(mu) & np.isfinite(sg) & (sg > 0.))).all(-1))
    domain = ok_s & np.isfinite(eff) & (eff > 0.) & np.isfinite(ratio) & (ratio > 0.) & np.isfinite(z) & mix_ok
    if (valid & ~domain).any():
        raise _NonFiniteSelectionScore("invalid prediction or scale on a mature selection label")
    # Invalid label cells never enter calibration/selection statistics.
    live = valid[..., None]
    w = np.where(live, w, 1.)
    mu = np.where(live, mu, 0.)
    sg = np.where(live, sg, 1.)
    lg = D._np_log_weights(w)
    crps = D.gmm_crps_np(lg, mu, sg, z)                          # [B,Q] z-space == sCRPS
    for q in range(len(d_q)):
        v = valid[:, q]
        sums[q] += float(crps[v, q].sum())
        cnts[q] += float(v.sum())
    if sat_cnt is not None:              # selection rows whose scale term is at +-net.sigma_term_clip
        sat = scale_saturated(model, out)
        if sat is not None:
            sat_cnt += (sat & valid).sum(0)
    if collect and cols is not None:
        bi, qi = np.nonzero(valid)
        cols["w"].append(w[bi, qi])
        cols["mu"].append(mu[bi, qi])
        cols["sigma"].append(sg[bi, qi])
        cols["z"].append(z[bi, qi])
        if "return_scale" in cols:
            cols["return_scale"].append(sc[bi, qi])
        cols["d"].append(d_q[qi])
        cols["h"].append(h_q[qi])
        cols["asof"].append(batch["asof"][bi])
        cols["sid"].append(np.asarray(batch["target_sid"], dtype=object)[bi])     # stack_loglinear inputs (anchor bar)
        if ("xs_stat" in batch and model.cfg.mode != "self" and model.cfg.rel == "xs"
                and "ret" in model.cfg.rel_stats):
            signal = cal_mod.peer_reversal_signal(batch, model.cfg.rel_stats, model.cfg.rel_min_peers)
            cols.setdefault("peer_reversal", []).append(signal[bi])


def _finalize_selection(d_q: np.ndarray, h_q: np.ndarray, sums: np.ndarray, cnts: np.ndarray,
                        sat_cnt: np.ndarray | None, n_no_donor: int, cols: dict[str, list] | None,
                        collect: bool) -> dict:
    # No-score cells (count=0) may be omitted by the protocol. A cell
    # with real outcomes and a nonfinite score is not a no-score cell.
    bad = (cnts > 0) & ~np.isfinite(sums)
    if bad.any():
        cells = [(int(d), int(h)) for d, h, v in zip(d_q, h_q, bad) if v]
        raise _NonFiniteSelectionScore(f"non-finite selection score on mature labels: {cells}")
    res = {"per_dh": {(int(d), int(h)): (sums[i] / cnts[i] if cnts[i] > 0 else float("nan"))
                      for i, (d, h) in enumerate(zip(d_q, h_q))},
           "counts": {(int(d), int(h)): int(cnts[i]) for i, (d, h) in enumerate(zip(d_q, h_q))},
           "n_no_donor": n_no_donor}
    if sat_cnt is not None:
        res["scale_clamped"] = {(int(d), int(h)): int(sat_cnt[i]) for i, (d, h) in enumerate(zip(d_q, h_q))}
    if collect and cols is not None and cols["z"]:
        res["rows"] = {k: np.concatenate(v) for k, v in cols.items()}
    else:
        res["rows"] = None
    return res


_BRANCH_NEAR_BOUND_RATIO = 0.9
# Per-row means of the opt-in state modules (net.crash_tail / conditional_skew / regime_head), averaged over the selection
# rows and stored per epoch as history[i]["model_diag"]: the gate / mixture state a run has learned.
MODEL_DIAG_KEYS = ("crash_tail_pi_mean", "conditional_skew_gamma_mean", "regime_head_pi_mean")


def _accum_model_diag(acc: dict, out: Mapping, n_rows: int) -> None:
    dg = out.get("diag") if isinstance(out, Mapping) else None
    if not dg or n_rows <= 0:
        return
    for k in MODEL_DIAG_KEYS:
        v = dg.get(k)
        if torch.is_tensor(v):
            x = v.detach().double().reshape(-1).cpu().numpy() * n_rows
            s, n = acc.get(k, (np.zeros_like(x), 0))
            acc[k] = (s + x, n + n_rows)


class _BoundedBranchStats:
    """Accumulate per-query summaries of the supported selection cells for one bounded branch."""

    def __init__(self, bound: float, n_queries: int):
        self.bound = bound
        self.supported = np.zeros(n_queries, dtype=np.int64)
        self.finite = np.zeros_like(self.supported)
        self.near_bound = np.zeros_like(self.supported)
        self.total = np.zeros(n_queries, dtype=np.float64)
        self.max_abs = np.zeros_like(self.total)

    def update(self, values: np.ndarray, supported: np.ndarray) -> None:
        if values.shape[0] == 0:                 # an empty batch adds nothing (max over zero rows is undefined)
            return
        finite = supported & np.isfinite(values)
        clean = np.where(finite, values, 0.0)
        abs_values = np.abs(clean)
        self.supported += supported.sum(axis=0)
        self.finite += finite.sum(axis=0)
        self.near_bound += (abs_values > _BRANCH_NEAR_BOUND_RATIO * self.bound).sum(axis=0)
        self.total += clean.sum(axis=0)
        np.maximum(self.max_abs, abs_values.max(axis=0), out=self.max_abs)

    @staticmethod
    def _entry(eligible, supported, finite, near_bound, total, max_abs) -> dict:
        return {
            "eligible_cells": int(eligible), "supported_cells": int(supported), "finite_cells": int(finite),
            "nonfinite_cells": int(supported - finite), "near_bound_cells": int(near_bound),
            "near_bound_fraction": float(near_bound / finite) if finite else None,
            "mean": float(total / finite) if finite else None,
            "max_abs": float(max_abs) if finite else None,
        }

    def report(self, d_q: np.ndarray, h_q: np.ndarray, eligible: np.ndarray) -> dict:
        totals = self._entry(eligible.sum(), self.supported.sum(), self.finite.sum(), self.near_bound.sum(),
                             self.total.sum(), self.max_abs.max(initial=0.0))
        cells = {f"{d},{h}": self._entry(eligible[i], self.supported[i], self.finite[i], self.near_bound[i],
                                       self.total[i], self.max_abs[i])
                 for i, (d, h) in enumerate(zip(d_q, h_q, strict=True))}
        return {"bound": self.bound, **totals, "per_dh": cells}


def _accum_bounded_branches(stats: dict[str, _BoundedBranchStats], terms: BoundedBranchTerms, batch: Mapping,
                            sc_model: np.ndarray, sc: np.ndarray) -> None:
    valid = batch["y_valid"] & (sc_model > 0) & (sc > 0)
    for name, (output, active, bound) in terms.items():
        support = batch["tgt_mask"].any(axis=1) if active is None else active.detach().cpu().numpy()
        if name not in stats:
            stats[name] = _BoundedBranchStats(bound, valid.shape[1])
        values = output.detach().cpu().double().numpy()
        stats[name].update(values, valid & support[:, None])


def _accumulate_packed_reds(all_packed: np.ndarray, sums: np.ndarray, cnts: np.ndarray,
                            sat_cnt: np.ndarray | None) -> None:
    """Add host copies of packed per-query reductions (rows: float64 sums, float64 counts, optional int64 saturation
    counts, each stored as int64 bytes) in batch order; the byte views keep the values exact."""
    for packed in all_packed:
        sums += packed[0].view(np.float64)
        cnts += packed[1].view(np.float64)
        if packed.shape[0] == 3 and sat_cnt is not None:
            sat_cnt += packed[2].view(np.int64)


def _flush_deferred_selection_reds(deferred_reds: list[torch.Tensor], sums: np.ndarray, cnts: np.ndarray,
                                   sat_cnt: np.ndarray | None) -> None:
    if not deferred_reds:
        return
    _accumulate_packed_reds(torch.stack(deferred_reds).cpu().numpy(), sums, cnts, sat_cnt)


def _prefetch_put(q: queue.Queue, stop: threading.Event, item) -> bool:
    """Deliver one FIFO packet unless the consumer has cancelled.

    Error and end-of-stream packets obey the same bounded-wait rule as
    data packets. This avoids a producer hanging forever after cancellation
    when its consumer has already abandoned a full queue.
    """
    while not stop.is_set():
        try:
            q.put(item, timeout=0.05)
            return True
        except queue.Full:
            continue
    return False


class _Prefetch:
    """The items of ``produce()`` built in a daemon thread at most ``maxsize`` ahead and delivered in order (FIFO).

    The producer checks for cancellation before it builds each item. ``next`` re-raises a producer exception;
    :meth:`close` (also on leaving a ``with`` block) cancels the producer, drains the queue and joins the thread (2 s).
    The items are the ones the same loop would build inline: only where they are built moves."""
    _END = object()

    def __init__(self, produce: Callable[[], Iterable], maxsize: int = 3):
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._done = False
        self._thread = threading.Thread(target=self._run, args=(produce,), daemon=True)
        self._thread.start()

    def _run(self, produce) -> None:
        try:
            it = iter(produce())
            while not self._stop.is_set():
                try:
                    item = next(it)
                except StopIteration:
                    break
                if not _prefetch_put(self._q, self._stop, (item, None)):
                    return
        except BaseException as exc:  # noqa: BLE001
            _prefetch_put(self._q, self._stop, (None, exc))
        finally:
            _prefetch_put(self._q, self._stop, (self._END, None))

    def __iter__(self):
        return self

    def __next__(self):
        if self._done:
            raise StopIteration
        item, exc = self._q.get()
        if exc is not None:
            self._done = True
            raise exc
        if item is self._END:
            self._done = True
            raise StopIteration
        return item

    def close(self) -> None:
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=2.0)

    def __enter__(self) -> "_Prefetch":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _items_asof(items) -> np.ndarray:
    return items.asof if isinstance(items, AnchorArray) else np.fromiter((it[2] for it in items), dtype=np.int64,
                                                                         count=len(items))


def _prepopulate_xs_table(prepared: Prepared, panel: PanelSpec, dcfg: DataConfig, items) -> None:
    """Extend the cached cross-sectional table once with the decision times of ``items`` (while it stays under the
    cache budget), so batches avoid repeated sorting and reallocation. Values are unchanged."""
    from .sampler import XS_TABLE_CACHE_BYTES, _get_flat, _get_panel_ctx, _xs_table
    fl_ = _get_flat(prepared)
    pc_ = _get_panel_ctx(prepared, fl_, panel)
    tab_ = _xs_table(prepared, pc_, panel, dcfg)
    if tab_.nbytes < XS_TABLE_CACHE_BYTES:
        ut = np.unique(_items_asof(items))
        est_bytes = int(ut.size) * int(tab_.n_groups) * (len(tab_._aggregate_stats) * 8 + 4)
        if tab_.nbytes + est_bytes < XS_TABLE_CACHE_BYTES:
            tab_.extend(ut)


def _validate_xs_groups(batch: Mapping, xs_col: int, n_groups: int) -> None:
    """The host-side group-code check that lets the CUDA forward skip its device synchronising one."""
    g_cpu = batch["tgt_cat"][:, xs_col]
    if g_cpu.size and (int(g_cpu.min()) < 0 or int(g_cpu.max()) >= n_groups):
        raise ValueError(f"group codes must lie in [0, {n_groups})")


def _selection_batches(prepared: Prepared, items, panel: PanelSpec, d_q, h_q, dcfg: DataConfig, lcfg: LabelConfig, *,
                       exit_before_ns: int, split_start_ns: int, rng: np.random.Generator, placebo: bool, need,
                       batch_size: int, external=None) -> Iterator[tuple]:
    """``(batch, model scale, protocol scale)`` of consecutive ``batch_size`` chunks of ``items``, in order."""
    for a in range(0, len(items), batch_size):
        batch = build_batch(prepared, items[a:a + batch_size], panel, d_q, h_q, dcfg, exit_before_ns=exit_before_ns,
                            rng=rng, augment=False, placebo=placebo, with_labels=True, label_cfg=lcfg,
                            split_start_ns=split_start_ns, need=need, external=external)
        sc_model = batch["scale"].astype(np.float64)
        yield batch, sc_model, protocol_scale(prepared, batch, h_q, sc_model)


@torch.no_grad()
def selection_pass(net: Net, prepared: Prepared, panel: PanelSpec, items: Sequence[tuple], dcfg: DataConfig,
                   lcfg: LabelConfig, *, exit_before_ns: int, split_start_ns: int, device, placebo: bool,
                   eval_seed: int, batch_size: int, collect: bool = True, capture_bounded_branches: bool = False,
                   _prebuilt_batches: Sequence[tuple] | None = None, external=None, collect_return_scale=False) -> dict:
    """Run the network over ``items`` with eval_queries; returns raw per-row arrays and per-(d,h) sCRPS sums.

    Placebo donors (``placebo=True``) are drawn from ``[split_start_ns + Lc bars, asof - shift_min)``; the trainer passes the
    TRAINING start for the selection pass (donor contexts are past data only) because the strict in-split rule gives
    ~50 % donor coverage on a one-year daily selection split (measured), far below the evaluation protocol gate of 90 %.

    The batches hold only the context arrays the network reads in its mode (``Net.batch_need``; the full batch for
    placebo); the scores are bit-identical to the ones from full batches. Bounded-branch summaries count only scored
    cells with branch support. Near-bound fractions use finite supported cells and strict abs(value) > ratio * bound."""
    net.eval()
    need = net.batch_need(placebo=placebo)
    d_q, h_q = eval_queries(dcfg)
    rng = np.random.default_rng(eval_seed)
    cols: dict[str, list] = {k: [] for k in ("w", "mu", "sigma", "z", "d", "h", "asof", "sid")}
    if collect_return_scale:
        cols["return_scale"] = []
    sums = np.zeros(len(d_q))
    cnts = np.zeros(len(d_q))
    sat_cnt = np.zeros(len(d_q), dtype=np.int64) if getattr(net, "scale_branch", None) is not None else None
    branch_stats: dict[str, _BoundedBranchStats] | None = {} if capture_bounded_branches else None
    n_no_donor = 0
    dev_t = torch.device(device)
    is_cuda = dev_t.type == "cuda"
    xs_live = getattr(net, "_xs_live", lambda: False)()
    xs_n_groups = net.xs.n_groups if xs_live else 0
    if dcfg.xs_stats and xs_live and not placebo and len(items):
        _prepopulate_xs_table(prepared, panel, dcfg, items)

    def _iter_batches():
        if _prebuilt_batches is not None:
            yield from _prebuilt_batches
            return

        def produce():
            return _selection_batches(prepared, items, panel, d_q, h_q, dcfg, lcfg, exit_before_ns=exit_before_ns,
                                      split_start_ns=split_start_ns, rng=rng, placebo=placebo, need=need,
                                      batch_size=batch_size, external=external)
        if not is_cuda or len(items) <= 2 * batch_size:
            yield from produce()
            return
        with _Prefetch(produce) as pf:
            yield from pf

    deferred_reds: list[torch.Tensor] | None = [] if (is_cuda and not collect) else None
    diag_acc: dict = {}
    for batch, sc_model, sc in _iter_batches():
        CTL.poll("selection")                # rmf.controls: a cooperative cancel between two batches (no-op without)
        n_no_donor += int(batch["meta"]["placebo_no_donor"])
        if batch["tgt_x"].shape[0] == 0:
            continue
        if is_cuda and xs_live:
            _validate_xs_groups(batch, net.xs_col, xs_n_groups)
        tb = batch_to_torch(batch, device)
        terms: BoundedBranchTerms | None = {} if branch_stats is not None else None
        if terms is None:
            out = net(tb, _check_xs_group=False) if (is_cuda and xs_live) else net(tb)
        else:
            out = net(tb, branch_terms=terms, _check_xs_group=False) if (is_cuda and xs_live) else net(tb, branch_terms=terms)
        y = batch["y"].astype(np.float64)
        _accum_model_diag(diag_acc, out, int(batch["tgt_x"].shape[0]))
        _accum_selection_batch(net, batch, out, d_q, h_q, y, sc_model, sc, sums, cnts, sat_cnt, cols, collect,
                               tb=tb, deferred_reds=deferred_reds)
        if branch_stats is not None and terms:
            _accum_bounded_branches(branch_stats, terms, batch, sc_model, sc)
    if deferred_reds is not None:
        _flush_deferred_selection_reds(deferred_reds, sums, cnts, sat_cnt)
    result = _finalize_selection(d_q, h_q, sums, cnts, sat_cnt, n_no_donor, cols, collect)
    if diag_acc:
        result["model_diag"] = {k: [float(x) for x in s / n] for k, (s, n) in diag_acc.items()}
    if branch_stats:
        result["bounded_branch_diagnostics"] = {
            "near_bound_ratio": _BRANCH_NEAR_BOUND_RATIO,
            "near_bound_rule": "abs(value) > near_bound_ratio * bound",
            "near_bound_denominator": "finite_supported_cells",
            "branches": {name: stats.report(d_q, h_q, cnts) for name, stats in branch_stats.items()},
        }
    return result


def protocol_scale(prepared: Prepared, batch: Mapping, h_q: np.ndarray, default: np.ndarray) -> np.ndarray:
    """``vol_ref_k * sqrt(h)`` [B,Q] float64, the volatility standardiser of sCRPS, for batches of streams whose features use
    a non-protocol volatility estimator (``PreparedStream.vol_ref``); ``default`` (the batch scale) for the others, so the
    close estimator (families B and C) is untouched."""
    sids = batch["target_sid"]
    if all(prepared.streams[s].vol_ref is None for s in set(sids)):   # the common case: no row index needed
        return default
    by_sid: dict[str, list[int]] = {}
    for i, s in enumerate(sids):
        by_sid.setdefault(s, []).append(i)
    out = np.array(default, dtype=np.float64, copy=True)
    asof = np.asarray(batch["asof"], dtype=np.int64)
    sq = np.sqrt(np.asarray(h_q, dtype=np.float64))[None, :]
    for s, idxs in by_sid.items():
        ps = prepared.streams[s]
        if ps.vol_ref is None:
            continue
        rows = np.asarray(idxs, dtype=np.int64)
        k = np.searchsorted(ps.available, asof[rows], side="right") - 1
        # A decision before a stream's first visible bar has no reference
        # scale. Index -1 would read the LAST bar and leak future volatility.
        v = np.zeros(len(rows), dtype=np.float64)
        has = k >= 0
        v[has] = np.asarray(ps.vol_ref[k[has]], dtype=np.float64)
        out[rows] = np.where((np.isfinite(v) & (v > 0.))[:, None] & (default[rows] > 0), v[:, None] * sq, 0.0)
    return out


def light_audit_batch(batch: Mapping) -> dict:
    """Memory-light copy of a placebo batch (only what ``placebo_audit`` reads)."""
    return {"meta": batch["meta"], "ctx_x": np.ascontiguousarray(batch["ctx_x"][..., :1]), "ctx_mask": batch["ctx_mask"],
            "econ_excl": batch["econ_excl"], "asof": batch["asof"], "placebo_asof": batch["placebo_asof"]}


def placebo_batch_indices(n_batches: int, max_batches: int) -> tuple[int, ...]:
    """Sample at most the budget, spanning both endpoints when two or more batches fit."""
    if max_batches < 1:
        raise ValueError("max_batches must be positive")
    count = min(n_batches, max_batches)
    return tuple(i * (n_batches - 1) // max(count - 1, 1) for i in range(count))


def placebo_audit_split(prepared: Prepared, panel: PanelSpec, items: Sequence[tuple], dcfg: DataConfig, *,
                        split_start_ns: int, seed: int, batch_size: int, max_batches: int = 30) -> dict:
    """the evaluation protocol placebo validity metrics on up to ``max_batches`` evenly spaced batches of ``items`` (own RNG)."""
    rng = np.random.default_rng(seed)
    d_q, h_q = eval_queries(dcfg)
    n_batches = (len(items) + batch_size - 1) // batch_size
    batches = []
    for bi in placebo_batch_indices(n_batches, max_batches):
        CTL.poll("calibration")
        chunk = items[bi * batch_size:(bi + 1) * batch_size]
        b = build_batch(prepared, chunk, panel, d_q, h_q, dcfg, exit_before_ns=None, rng=rng, augment=False, placebo=True,
                        with_labels=False, split_start_ns=split_start_ns, audit=True)
        batches.append(light_audit_batch(b))
    aud = placebo_audit(batches)
    aud["n_batches_audited"] = len(batches)
    aud["n_batches_total"] = n_batches
    return aud


def balanced_score(weights: ProtocolWeights, panel_name: str, per_dh: Mapping) -> float:
    if not weights.cells(panel_name):
        raise TrainingError(f"protocol weights carry no cell with weight > 0 for panel {panel_name!r} "
                            f"(panels in the table: {sorted({p for p, _, _ in weights.table})})")
    return weights.balanced_single_panel(panel_name, per_dh)


def calibrated_per_dh(rows: Mapping, cal: Mapping, *, prepared: Prepared | None = None) -> dict:
    """Per-(d,h) mean sCRPS of the stored calibration. Use the decision-time features when callers collect raw rows."""
    groups = rows.get("cal_group")
    if groups is None and prepared is not None and cal.get("group_by") not in (None, "none"):
        groups = cal_mod.row_groups(cal["group_by"], prepared, rows["sid"], rows["asof"])
    if cal.get("method") in (cal_mod.CONFORMAL, cal_mod.STACK):
        stack_x = rows.get("stack_x")
        if stack_x is None and prepared is not None and cal["method"] == cal_mod.STACK:
            stack_x = cal_mod.stack_feature_matrix(prepared, rows["sid"], rows["asof"], cal["stack"]["season"])
        inputs = {"weights": rows["w"], "loc": rows["mu"], "scale": rows["sigma"], "d": rows["d"],
                  "h": rows["h"], "stack_x": stack_x, "groups": groups}
        if span := cal.get("conformal", {}).get("flat_return_span"):
            from .flat_return import flat_rates
            if prepared is None:
                raise TrainingError("one-bar flat-return scoring requires the prepared target series")
            inputs["flat_rates"] = flat_rates(prepared, rows["sid"], rows["asof"], rows["h"], span)
        if cal.get("conformal", {}).get("peer_reversal"):
            inputs["peer_reversal"] = rows["peer_reversal"]
        if cal.get("conformal", {}).get("recent_interval"):
            inputs["recent_interval"] = (prepared, rows["sid"], rows["asof"], None)
        cm = cal_mod.apply_calibration(inputs, cal["method"], cal)
        crps = cm.crps(rows["z"])
    else:
        mu_cal = cal_mod.apply_loc_scale_array(rows["w"], rows["mu"], cal, rows["d"], rows["h"], groups=groups)
        mult = sigma_multiplier_array(cal, rows["d"], rows["h"], groups=groups)
        lg = D._np_log_weights(rows["w"])
        crps = D.gmm_crps_np(lg, mu_cal, rows["sigma"] * mult[:, None], rows["z"])
    out = {}
    dh = np.column_stack((np.asarray(rows["d"]).reshape(-1), np.asarray(rows["h"]).reshape(-1)))
    if dh.shape[0] == 0:
        return out
    cells, inverse = np.unique(dh, axis=0, return_inverse=True)       # lexicographic, as sorted (d, h) tuples
    inverse = inverse.reshape(-1)
    for j, (d, h) in enumerate(cells):
        out[(int(d), int(h))] = float(crps[inverse == j].mean())
    return out


def _fit_one_calibration(method: str, ccfg: Mapping, rows, eval_dh, wts: ProtocolWeights, fit_span, data_version,
                         sigma_cal: dict | None = None, *, label_cfg: LabelConfig | None = None) -> dict:
    eval_dh = tuple(eval_dh)
    if method == "none" or rows is None:
        return identity_calibration(eval_dh, method="none", weights_version=wts.version, fit_span=fit_span,
                                    data_version=data_version)
    bounds = tuple(ccfg["bounds"])
    fo = calibration_fit_options(ccfg)
    group_by = str(ccfg.get("group_by", "none"))
    loc_shrink = bool(ccfg.get("loc_shrink", False))
    support_shrink = float(ccfg.get("support_shrink", 0.0))
    groups = rows.get("cal_group")

    def sigma() -> dict:
        if sigma_cal is not None:
            return sigma_cal
        if fo["forward_gate"] and rows.get("label_avail") is None:
            raise TrainingError("calibration.forward_gate needs the rows' label availability (trainer.attach_gate_inputs)")
        return fit_sigma_scale(
            rows["w"], rows["mu"], rows["sigma"], rows["z"], rows["d"], rows["h"], eval_dh, bounds=bounds,
            weights_version=wts.version, fit_span=fit_span, data_version=data_version, loss=fo["fit_loss"],
            forward_gate=fo["forward_gate"], asof=rows.get("asof"), label_avail=rows.get("label_avail"),
            rows=fo["fit_rows"], group_by=group_by, groups=groups, loc_shrink=loc_shrink,
            support_shrink=support_shrink,
            forward_gate_brier_tol=(float(ccfg.get("forward_gate_brier_tol", 0.0))
                                    if bool(ccfg.get("forward_gate_brier", False)) else None))

    if method == "sigma_scale":
        return sigma()
    if method == cal_mod.STACK:
        if rows.get("stack_x") is None:
            raise TrainingError("stack_loglinear needs the per-row stack inputs (trainer.attach_stack_inputs)")
        return cal_mod.fit_stack_loglinear(
            rows["w"], rows["mu"], rows["sigma"], rows["z"], rows["d"], rows["h"], rows["asof"], rows["stack_x"],
            rows["label_avail"], eval_dh, season=bool(rows["stack_season"]), window_days=ccfg["stack_window_days"],
            min_rows=ccfg["stack_min_rows"], bounds=tuple(ccfg["stack_mult_bounds"]), check_blocks=ccfg["stack_check_blocks"],
            fit_span=fit_span, weights_version=wts.version, data_version=data_version)
    if method == cal_mod.CONFORMAL:
        if rows.get("label_avail") is None:
            raise TrainingError("conformal_quantile needs label availability (trainer.attach_gate_inputs)")
        base = ccfg["conformal_base"]
        shape = str(ccfg.get("conformal_shape", "ecdf"))
        guard_raw = bool(ccfg.get("conformal_guard_raw", False))
        if base == "sigma_scale" and guard_raw:
            # Only fit the earlier calibration subset inside the guarded
            # conformal routine. Its base record provides policy, not
            # parameters estimated using the later check rows.
            base_record = identity_calibration(eval_dh, method="sigma_scale",
                                               weights_version=wts.version, fit_span=fit_span,
                                               data_version=data_version)
            base_record["bounds"] = list(bounds)
            base_record["fit"] = {"loss": fo["fit_loss"], "rows": fo["fit_rows"],
                                  "forward_gate": fo["forward_gate"], "loc_shrink": loc_shrink}
            if fo["forward_gate"] and ccfg.get("forward_gate_brier", False):
                base_record["fit"]["forward_gate_brier_tol"] = float(ccfg.get("forward_gate_brier_tol", 0.))
            if support_shrink > 0:
                base_record["fit"]["support_shrink"] = support_shrink
        else:
            base_record = sigma() if base == "sigma_scale" else None
        fitted = cal_mod.fit_conformal_quantile(
            rows["w"], rows["mu"], rows["sigma"], rows["z"], rows["d"], rows["h"], rows["asof"], eval_dh,
            base_cal=base_record, base=base, n_knots=ccfg["conformal_knots"],
            n_blocks=ccfg["conformal_blocks"], fit_fraction=ccfg["conformal_fit_fraction"],
            prior_count=ccfg["conformal_prior_count"], min_rows=ccfg["conformal_min_rows"], levels=ccfg["coverage_levels"],
            bounds=bounds, integration_points=ccfg["integration_points"], integration_sigmas=ccfg["integration_sigmas"],
            weights_version=wts.version, fit_span=fit_span, data_version=data_version, label_avail=rows["label_avail"],
            conformal_shape=shape, group_by=group_by, groups=groups, guard_raw=guard_raw,
            pit_support={int(h): support_shrink for h in ccfg.get("pit_support_horizons", ()) if support_shrink > 0},
            pit_center_limit=float(ccfg.get("pit_center_limit", 0.0)),
            preserve_zero_prob=bool(ccfg.get("preserve_zero_prob", False)))
        horizons = ccfg.get("sparse_interval_horizons", ())
        if horizons and base == "sigma_scale" and group_by == "none" and not guard_raw and not fo["forward_gate"]:
            factors = cal_mod.sparse_interval_scales(fitted, base_record, horizons)
            if factors:
                fitted["conformal"]["sparse_interval_scales"] = factors
        if ccfg.get("direction_confidence", False) and not ccfg.get("preserve_zero_prob", False):
            fitted["conformal"]["direction_tilt"] = "confidence"
        if ccfg.get("peer_reversal", False) and not ccfg.get("preserve_zero_prob", False):
            if "peer_reversal" not in rows:
                raise TrainingError("calibration.peer_reversal needs a REL model with ret in net.rel_stats")
            fitted["conformal"]["peer_reversal"] = True
        if ccfg.get("recent_interval", False):
            fitted["conformal"]["recent_interval"] = True
        if ccfg.get("issued_flat_pit", False):
            if label_cfg is None:
                raise TrainingError("one-bar flat-return calibration needs the target label span rules")
            fitted["conformal"]["flat_return_span"] = {"max_span_factor": label_cfg.max_span_factor,
                                                       "span_slack_seconds": label_cfg.span_slack_seconds}
            if ccfg.get("flat_residual", False):
                if any(ccfg.get(k) for k in ("flat_local", "flat_delayed", "preserve_zero_prob")):
                    raise TrainingError("residual flat correction is incompatible with local or anchored zero maps")
                fitted["conformal"]["flat_return_span"]["residual"] = True
            if ccfg.get("flat_immediate_only", False):
                fitted["conformal"]["flat_return_span"]["immediate_only"] = True
            elif ccfg.get("flat_delayed", False) and not ccfg.get("preserve_zero_prob", False):
                fitted["conformal"]["flat_return_span"]["delayed"] = True
            if ccfg.get("flat_local", False) and not ccfg.get("preserve_zero_prob", False):
                fitted["conformal"]["flat_return_span"]["local"] = True
            span = fitted["conformal"]["flat_return_span"]
            if span.get("local") or span.get("delayed"):
                span["continuous"] = True
        return fitted
    raise TrainingError(f"unknown calibration method {method!r}")


def calibration_methods(ccfg: Mapping) -> list[str]:
    """``calibration.method`` followed by the extra ``calibration.candidates`` (the order ``fit_calibrations`` fits them)."""
    return [ccfg["method"]] + [m for m in ccfg.get("candidates", []) if m != ccfg["method"]]


def calibration_fit_options(ccfg: Mapping) -> dict:
    """``calibration.fit_rows`` / ``fit_loss`` / ``forward_gate`` (a config written before the keys
    existed reads as the defaults ``anchors`` / ``nll`` / ``false``, the earlier contract)."""
    fo = {"fit_rows": str(ccfg.get("fit_rows", "anchors")), "fit_loss": str(ccfg.get("fit_loss", "nll")),
          "forward_gate": bool(ccfg.get("forward_gate", False))}
    if fo["fit_rows"] not in cal_mod.FIT_ROWS:
        raise TrainingError(f"calibration.fit_rows must be one of {cal_mod.FIT_ROWS}, got {fo['fit_rows']!r}")
    if fo["fit_loss"] not in cal_mod.FIT_LOSSES:
        raise TrainingError(f"calibration.fit_loss must be one of {cal_mod.FIT_LOSSES}, got {fo['fit_loss']!r}")
    return fo


def calibration_dense_items(prepared: Prepared, panel: PanelSpec, sel_start: int, sel_end: int, *, stride: int = 1) -> list:
    """Visible close anchors in the selection slice, with an optional sample stride in bars.
    Ordered by ``(asof, sid, k)`` on dense wide-context panels (``stride == 1``) so multi-target batches share context
    timestamps and peer-TCN evaluation deduplication while strided panels preserve per-stream cache locality."""
    items = anchors(prepared, panel, int(sel_start), int(sel_end), stride=stride, mode="target_close", visible_only=True)
    if stride == 1 and len(panel.context_streams) >= 32 and len(panel.target_streams) >= 4 and len(items) > 1:
        items.sort(key=lambda it: (it[2], it[0], it[1]))
    return items


def attach_gate_inputs(prepared: Prepared, rows: dict | None, ccfg: Mapping) -> None:
    """Attach the label exit availability and optional Mondrian market group for calibration checks."""
    if rows is None:
        return
    if str(ccfg.get("group_by", "none")) != "none" and rows.get("cal_group") is None:
        rows["cal_group"] = cal_mod.row_groups(str(ccfg["group_by"]), prepared, rows["sid"], rows["asof"])
    if rows.get("label_avail") is not None:
        return
    if (not calibration_fit_options(ccfg)["forward_gate"] and cal_mod.CONFORMAL not in calibration_methods(ccfg)
            and ccfg.get("online_method", "none") == "none" and not float(ccfg.get("support_shrink", 0.0)) > 0):
        return
    rows["label_avail"] = cal_mod.stack_label_available(prepared, rows["sid"], rows["asof"], rows["d"], rows["h"])


def attach_stack_inputs(prepared: Prepared, panel: PanelSpec, rows: dict | None, ccfg: Mapping) -> None:
    """Add the ``stack_loglinear`` inputs (``calibration.stack_inputs``: raw reference features of the anchor bar, the label
    exit's availability, the season flag) to the selection rows -- only when that method is configured; otherwise the rows
    (and everything fitted from them) stay exactly as before."""
    if rows is None or cal_mod.STACK not in calibration_methods(ccfg):
        return
    rows.update(cal_mod.stack_inputs(prepared, rows["sid"], rows["asof"], rows["d"], rows["h"],
                                     cal_mod.stack_season_for(panel.bar_seconds)))


# calibration.stack_* keys: written into an artifact's configs["calibration"] only when not at their default,
# so artifacts of the default flow keep their model_id (test_records golden check)
CAL_ARTIFACT_NEUTRAL = {"stack_window_days": 365.0, "stack_min_rows": 200, "stack_mult_bounds": [0.25, 4.0],
                        "stack_check_blocks": 3, "fit_rows": "anchors", "fit_stride": 1, "fit_loss": "nll", "forward_gate": False,
                        "conformal_shape": "ecdf", "group_by": "none", "loc_shrink": False,
                        "conformal_guard_raw": False, "support_shrink": 0.0, "sparse_interval_horizons": [],
                        "pit_center_limit": 0.0,
                        "pit_support_horizons": [],
                        "issued_flat_pit": False, "flat_immediate_only": False, "flat_local": False, "flat_residual": False,
                        "direction_confidence": False, "flat_delayed": False, "peer_reversal": False, "recent_interval": False,
                        "preserve_zero_prob": False, "forward_gate_brier": False,
                        "forward_gate_brier_tol": 0.0, "online_method": "none"}


def artifact_calibration_config(ccfg: Mapping) -> dict:
    """``configs["calibration"]`` of an artifact: ``ccfg`` without the stack keys that hold their default."""
    return {k: v for k, v in ccfg.items() if not (k in CAL_ARTIFACT_NEUTRAL and v == CAL_ARTIFACT_NEUTRAL[k])}


def _none_if_nan(x):
    return None if x is None or not math.isfinite(x) else float(x)


def _report_check_support(rows, cells):
    """Count non-overlapping check intervals. A cross-section alone is not temporal replication."""
    for cell in cells:
        start = cell["check_start"]
        if start is None:
            continue
        mask = ((rows["d"] == cell["d"]) & (rows["h"] == cell["h"])
                & np.isfinite(rows["z"]) & (rows["asof"] >= start))
        a, e = rows["asof"][mask], rows["label_avail"][mask]
        cell["check_independent_blocks"] = cal_mod.independent_blocks(a, e)
        cell["check_issues_after_first_maturity"] = int(np.count_nonzero(a > e.min())) if e.size else 0


def fit_calibrations(ccfg: Mapping, rows, eval_dh, wts: ProtocolWeights, panel_name: str, fit_span, data_version, *,
                     raw_per_dh: Mapping, prepared: Prepared | None = None,
                     label_cfg: LabelConfig | None = None) -> tuple[dict, dict]:
    """Fit ``calibration.method`` (the artifact's primary calibration) and every extra ``calibration.candidates`` method on the
    selection-slice rows; returns ``(calibration dict, comparison report)``.

    With extra candidates the primary dict also carries ``alternatives`` (the other fitted dicts, usable through
    ``apply_calibration(..., method, ...)``) and ``selection`` (the evaluation protocol selection-window balanced sCRPS of each method
    and the method with the lowest one).  Which dict is primary stays the configured ``calibration.method``; the winner is only
    recorded.  Without candidates the result is exactly the single configured calibration (earlier behaviour)."""
    primary = ccfg["method"]
    methods = calibration_methods(ccfg)
    sigma_cal = None
    cals: dict[str, dict] = {}
    for m in methods:
        if m == "sigma_scale" and rows is not None:
            sigma_cal = cals[m] = _fit_one_calibration(m, ccfg, rows, eval_dh, wts, fit_span, data_version)
    for m in methods:
        if m not in cals:
            cals[m] = _fit_one_calibration(m, ccfg, rows, eval_dh, wts, fit_span, data_version, sigma_cal=sigma_cal, label_cfg=label_cfg)
    raw_score = balanced_score(wts, panel_name, raw_per_dh)
    comp: dict = {"rule": "lowest selection-window balanced sCRPS (PROTOCOL §8, calibration slice only)",
                  "primary": primary, "raw_score": raw_score, "methods": {}}
    for m in methods:
        per = calibrated_per_dh(rows, cals[m], prepared=prepared) if rows is not None else dict(raw_per_dh)
        sc = balanced_score(wts, panel_name, per)
        entry = {"raw_score": raw_score, "calibrated_score": sc, "change": sc - raw_score,
                 "per_dh_raw": {f"{d},{h}": v for (d, h), v in raw_per_dh.items()},
                 "per_dh_calibrated": {f"{d},{h}": v for (d, h), v in per.items()}}
        fit_rec = cals[m].get("fit") if cals[m].get("method") == "sigma_scale" else None
        if fit_rec is not None:
            entry["fit"] = fit_rec
        if fit_rec is not None and fit_rec.get("forward_gate"):
            # calibration.forward_gate: the held-out view of the gate (rolling_origin_k3 blocks of the fit rows)
            gk = [kn for kn in cals[m]["knots"] if kn.get("gate") and kn["gate"].get("holdout_crps_before") is not None]
            hb = {(kn["d"], kn["h"]): kn["gate"]["holdout_crps_before"] for kn in gk}
            ha = {(kn["d"], kn["h"]): kn["gate"]["holdout_crps_after"] for kn in gk}
            hr = {(kn["d"], kn["h"]): kn["gate"]["holdout_crps_after" if kn["gate"]["kept"] else "holdout_crps_before"]
                  for kn in gk}
            entry["gate_cells"] = [{"d": kn["d"], "h": kn["h"], "scale_fitted": kn.get("scale_fitted"),
                                    "scale": kn["scale"], "fallback": kn.get("fallback"),
                                    **({k: kn["gate"].get(k) for k in ("kept", "decision", "n_check", "holdout_crps_before",
                                                                       "holdout_crps_after")} if kn.get("gate") else {})}
                                   for kn in cals[m]["knots"]]
            entry["heldout_check"] = {
                "rule": fit_rec["gate_rule"],
                "balanced_before": _none_if_nan(wts.balanced_single_panel(panel_name, hb)) if hb else None,
                "balanced_after": _none_if_nan(wts.balanced_single_panel(panel_name, ha)) if ha else None,
                "balanced_after_with_rule": _none_if_nan(wts.balanced_single_panel(panel_name, hr)) if hr else None,
                "per_dh_before": {f"{d},{h}": v for (d, h), v in hb.items()},
                "per_dh_after": {f"{d},{h}": v for (d, h), v in ha.items()}}
        if cals[m].get("method") == cal_mod.STACK:
            # in-sample above (3 + F parameters per cell on these rows); the forward check gives the held-out view
            hb = {(kn["d"], kn["h"]): kn["holdout_crps_before"] for kn in cals[m]["knots"]
                  if kn.get("holdout_crps_before") is not None}
            ha = {(kn["d"], kn["h"]): kn["holdout_crps_after"] for kn in cals[m]["knots"]
                  if kn.get("holdout_crps_after") is not None}
            entry["stack_cells"] = [{k: kn.get(k) for k in ("d", "h", "n", "n_window", "a", "b", "fallback", "crps_before",
                                                              "crps_after", "n_check", "holdout_crps_before",
                                                              "holdout_crps_after")} for kn in cals[m]["knots"]]
            entry["heldout_check"] = {
                "rule": "forward blocks of the selection slice (fit blocks <= j, labels available before the block end; "
                        "score block j+1); uncalibrated network vs stack fitted on the fit blocks",
                "balanced_before": _none_if_nan(wts.balanced_single_panel(panel_name, hb)) if hb else None,
                "balanced_after": _none_if_nan(wts.balanced_single_panel(panel_name, ha)) if ha else None,
                "per_dh_before": {f"{d},{h}": v for (d, h), v in hb.items()},
                "per_dh_after": {f"{d},{h}": v for (d, h), v in ha.items()}}
        if cals[m].get("method") == cal_mod.CONFORMAL:
            entry["conformal_cells"] = [{k: kn.get(k) for k in ("d", "h", "n", "n_fit", "n_check", "accepted", "fallback",
                                                                  "coverage_err_before", "coverage_err_after", "ks_before",
                                                                  "ks_after", "check_start", "check_scale", "pit_shape",
                                                                  "holdout_crps_before", "holdout_crps_after", "holdout_crps_skipped",
                                                                  "holdout_brier_before", "holdout_brier_after",
                                                                  "holdout_nll_before", "holdout_nll_after", "holdout_nll_delta")}
                                        for kn in cals[m]["knots"]]
            if rows is not None and "label_avail" in rows:
                _report_check_support(rows, entry["conformal_cells"])
            # the calibrated_score above is IN-SAMPLE (the map is fitted on these very rows, 40 parameters per cell against
            # one for sigma_scale); the check blocks give the held-out view: balanced sCRPS of the base mixture vs the
            # mixture recalibrated by the map fitted on the first blocks only (cells with a check slice)
            hb = {(kn["d"], kn["h"]): kn["holdout_crps_before"] for kn in cals[m]["knots"] if kn.get("holdout_crps_before") is not None}
            ha = {(kn["d"], kn["h"]): kn["holdout_crps_after"] for kn in cals[m]["knots"] if kn.get("holdout_crps_after") is not None}
            hr = {(kn["d"], kn["h"]): (kn["holdout_crps_after"] if kn["accepted"] else kn["holdout_crps_before"])
                  for kn in cals[m]["knots"] if kn.get("holdout_crps_before") is not None}
            if cals[m].get("conformal", {}).get("guard_raw"):
                # Distinguish the raw-law comparison from the conditional
                # incremental PIT comparison below. Only matched check
                # cells are included, and the after score is of the law
                # actually admitted, not a refit on the check period.
                raw_check = {}
                deployed_check = {}
                entry["raw_base_guard_cells"] = []
                for kn in cals[m]["knots"]:
                    g = kn.get("raw_base_guard") or {}
                    key = (kn["d"], kn["h"])
                    entry["raw_base_guard_cells"].append({"d": key[0], "h": key[1], **g})
                    if key in hr:
                        before_raw = g.get("crps_before") if g.get("n_check") else hb.get(key)
                        if before_raw is not None:
                            raw_check[key] = before_raw
                            deployed_check[key] = hr[key]
                entry["raw_guard_check"] = {
                    "rule": "raw forecast vs exact admitted law on later calibration check rows; no refit on check",
                    "cells": len(raw_check),
                    "balanced_raw": _none_if_nan(wts.balanced_single_panel(panel_name, raw_check)) if raw_check else None,
                    "balanced_deployed": _none_if_nan(wts.balanced_single_panel(panel_name, deployed_check)) if deployed_check else None,
                }
            common = hb.keys() & ha.keys()
            hb_scored = {k: hb[k] for k in common}
            ha_scored = {k: ha[k] for k in common}
            entry["heldout_check"] = {
                "balanced_before": _none_if_nan(wts.balanced_single_panel(panel_name, hb)) if hb else None,
                "balanced_after": (_none_if_nan(wts.balanced_single_panel(panel_name, ha))
                                   if ha and ha.keys() == hb.keys() else None),
                "balanced_before_scored_candidates": (_none_if_nan(wts.balanced_single_panel(panel_name, hb_scored))
                                                       if common else None),
                "balanced_after_scored_candidates": (_none_if_nan(wts.balanced_single_panel(panel_name, ha_scored))
                                                      if common else None),
                "crps_check_cells": len(hb), "crps_candidate_scored_cells": len(common),
                # ... with the acceptance rule applied (a cell that kept the identity map keeps its "before" value)
                "balanced_after_with_rule": _none_if_nan(wts.balanced_single_panel(panel_name, hr)) if hr else None,
                "per_dh_before": {f"{d},{h}": v for (d, h), v in hb.items()},
                "per_dh_after": {f"{d},{h}": v for (d, h), v in ha.items()}}
        comp["methods"][m] = entry
    finite = {m: e["calibrated_score"] for m, e in comp["methods"].items() if math.isfinite(e["calibrated_score"])}
    comp["selected"] = min(finite, key=lambda m: (finite[m], m != primary)) if finite else primary
    cal = dict(cals[primary])
    if len(methods) > 1:
        cal["alternatives"] = {m: cals[m] for m in methods[1:]}
        cal["selection"] = {"rule": comp["rule"], "selected": comp["selected"],
                            "scores": {m: e["calibrated_score"] for m, e in comp["methods"].items()}}
    om = str(ccfg.get("online_method", "none"))
    if om != "none" and rows is not None and rows.get("label_avail") is not None:
        comp["online_coverage"] = online_coverage_report(rows, eval_dh, om, tuple(ccfg["coverage_levels"]))
    return cal, comp


def online_coverage_report(rows: Mapping, eval_dh, method: str, levels) -> dict:
    """``calibration.online_method``: causal replay (online_calibration.replay_online_coverage) of the online interval
    tracker over the calibration-slice rows of each cell, against the static coverage of the raw network.  A report
    only: the artifact and its calibration are unchanged."""
    from . import online_calibration as OC
    pit = np.clip(D.gmm_cdf_np(D._np_log_weights(rows["w"]),
                               np.asarray(rows["mu"], dtype=np.float64), np.asarray(rows["sigma"], dtype=np.float64),
                               np.asarray(rows["z"], dtype=np.float64)), 0.0, 1.0)
    targets = tuple(sorted(float(x) for x in levels if 0.5 < float(x) < 1.0)) or (0.8,)
    # The live MultiQT tracker projects all these levels jointly. A
    # suppressed report column must not change that projection.
    tracked = tuple(sorted({.5, .8, .95, *targets})) if method in ("multiqt", "multiqt_phase") else targets
    out = {"method": method, "rule": "rows in as-of order; a row is scored with the state of the rows whose label was "
                                     "available at its as-of " + ("(unit weight within each d+h phase)"
                                                                  if method == "multiqt_phase" else "(weight 1/h)"), "cells": {}}
    d, h = np.asarray(rows["d"]), np.asarray(rows["h"])
    for dd, hh in eval_dh:
        m = (d == int(dd)) & (h == int(hh)) & np.isfinite(pit)
        if m.sum() < 10:
            continue
        rep = OC.replay_online_coverage(pit[m], np.asarray(rows["asof"])[m], np.asarray(rows["label_avail"])[m],
                                        h[m], d=d[m], method=method, targets=tracked)
        out["cells"][f"{int(dd)},{int(hh)}"] = {
            "n": rep["n"], "static": {t: rep["coverage_static"][t] for t in targets},
            "online": {t: rep["coverage_online"][t] for t in targets}}
    return out


# =================================================================================================
# main entry
# =================================================================================================
def _lr_lambda(warmup: int, total: int, schedule: str = "cosine", stable_frac: float = 0.3, *,
               epoch_steps: int | None = None):
    """Linear warm-up, then cosine to 0 (``train.lr_schedule="cosine"``) or warmup-stable-decay (``"wsd"``): the peak
    LR for ``train.wsd_stable_frac`` of the post-warm-up steps, then a 1 - sqrt decay to 0.
    ``exposure_cosine`` retains the first pass and warmup, then reduces
    the amplitude with repeated exposure to the same training window.
    """
    if schedule == "exposure_cosine" and (epoch_steps is None or epoch_steps <= 0):
        raise TrainingError("exposure_cosine requires a positive planned optimizer step count")

    def f(step: int) -> float:
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        if total <= warmup:
            if schedule == "exposure_cosine":    # no cosine room left; the repeated-exposure backoff still applies
                return 1.0 / (1. + 3. * max(0., step - max(epoch_steps, warmup)) / epoch_steps)
            return 1.0
        prog = min(max((step - warmup) / max(total - warmup, 1), 0.0), 1.0)
        if schedule == "wsd":
            if prog <= stable_frac:
                return 1.0
            return max(0.0, 1.0 - math.sqrt((prog - stable_frac) / max(1.0 - stable_frac, 1e-12)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
        if schedule == "exposure_cosine":
            # Smooth backoff to 1/4 after one repeated pass. The usual
            # validation controller still decides on actual rejections.
            repeated = max(0., step - max(epoch_steps, warmup))
            return cosine / (1. + 3. * repeated / epoch_steps)
        return cosine
    return f


class WeightEMA:
    """Exponential moving average of the trainable parameters.

    ``shadow <- d_t * shadow + (1 - d_t) * theta`` after every optimizer step with the warm-up decay
    ``d_t = min(decay, (1 + n) / (10 + n))`` (n = updates so far), so the average is not anchored to the random
    initialisation.  Buffers are not averaged (the network has none that train).  The state is part of the checkpoint."""

    def __init__(self, net: torch.nn.Module, decay: float):
        self.decay = float(decay)
        self.n = 0
        self.shadow = {k: p.detach().clone() for k, p in net.named_parameters()}
        self._cache_key: tuple | None = None
        self._cache_pairs: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None = None

    @torch.no_grad()
    def update(self, net: torch.nn.Module, extra: Mapping | None = None, *,
               location_names=frozenset(), location_decay: float = 0.) -> None:
        """``extra``: name -> tensor averaged in place of the parameter of that name (LoRA: the merged weight of a
        frozen wrapped Linear). ``location_names`` use ``min(location_decay, decay)``: the default 0 copies the raw
        location weights into the shadow (``train.ema_direction_mode="raw_loc"``, by design)."""
        d = min(self.decay, (1.0 + self.n) / (10.0 + self.n))
        self.n += 1
        extra = extra or {}
        if location_names:
            decay = min(location_decay, d)
            for k, p in net.named_parameters():
                if k in location_names and (p.requires_grad or k in extra):
                    value = extra.get(k, p).detach().to(self.shadow[k].dtype)
                    if decay == 0.:
                        self.shadow[k].copy_(value)
                    else:
                        self.shadow[k].lerp_(value, 1. - decay)
        for k, v in extra.items():
            if k not in location_names:
                self.shadow[k].mul_(d).add_(v.detach().to(self.shadow[k].dtype), alpha=1.0 - d)
        if self.shadow and next(iter(self.shadow.values())).device.type in ("cuda", "cpu"):
            params = list(net.named_parameters())
            # assign=True loads, Parameter replacement and .data changes may keep
            # the module and trainability mask unchanged while replacing storage.
            # Metadata reads do not synchronize the GPU.
            cache_key = (id(net), location_names, tuple(extra), tuple((k, id(p), p.data_ptr(), p.dtype, p.device,
                                        p.shape, p.stride(), p.requires_grad, self.shadow[k].data_ptr())
                                       for k, p in params))
            if cache_key != self._cache_key:
                self._cache_key = cache_key
                self._cache_pairs = None
                pairs = [(self.shadow[k], p.detach()) for k, p in params if p.requires_grad and k not in location_names and k not in extra]
                if pairs:
                    device = pairs[0][0].device
                    if device.type in ("cuda", "cpu") and all(
                        s.device == p.device == device and s.dtype == p.dtype == torch.float32
                        and s.shape == p.shape and s.is_contiguous() and p.is_contiguous()
                        for s, p in pairs
                    ):
                        shadows, live = zip(*pairs)
                        self._cache_pairs = (shadows, live)
            if self._cache_pairs is not None:
                shadows, live = self._cache_pairs
                # Keep the same two FP32 operations as the scalar loop; CUDA also covers ROCm.
                torch._foreach_mul_(shadows, d)
                torch._foreach_add_(shadows, live, alpha=1.0 - d)
                return
        for k, p in net.named_parameters():
            if not p.requires_grad or k in location_names or k in extra:  # a frozen tensor (stage A / update.trainable="core"): its shadow stays byte-equal
                continue
            self.shadow[k].mul_(d).add_(p.detach(), alpha=1.0 - d)

    def state_dict(self) -> dict:
        return {"n": self.n, "decay": self.decay, "shadow": {k: v.clone() for k, v in self.shadow.items()}}

    def load_state_dict(self, st: Mapping) -> None:
        # A wrong-shaped EMA shadow may broadcast on copy_ and silently
        # change checkpoint selection. Validate the complete state before
        # replacing any live fields.
        if not isinstance(st, Mapping):
            raise ValueError("EMA state must be a mapping")
        n, decay, saved = st.get("n"), st.get("decay"), st.get("shadow")
        if (type(n) is not int or n < 0 or isinstance(decay, bool)
                or not isinstance(decay, (int, float)) or not math.isfinite(decay)
                or not 0.0 <= decay < 1.0):
            raise ValueError("EMA count or decay is invalid")
        if not isinstance(saved, Mapping) or set(saved) != set(self.shadow):
            raise ValueError("EMA shadow parameter names differ")
        for k, old in self.shadow.items():
            v = saved[k]
            if (not torch.is_tensor(v) or v.layout != torch.strided
                    or v.shape != old.shape or v.dtype != old.dtype
                    or not bool(torch.isfinite(v).all())):
                raise ValueError(f"EMA shadow {k!r}: invalid tensor shape, dtype or value")
        restored = {k: saved[k].detach().clone().to(v.device) for k, v in self.shadow.items()}
        self.n, self.decay, self.shadow = n, float(decay), restored
        self._cache_key = None
        self._cache_pairs = None

    @torch.no_grad()
    def swap_in(self, net: torch.nn.Module) -> dict:
        """Load the averaged weights into ``net``; returns the raw weights for :meth:`restore`."""
        raw = {k: p.detach().clone() for k, p in net.named_parameters()}
        for k, p in net.named_parameters():
            p.copy_(self.shadow[k])
        return raw

    @staticmethod
    @torch.no_grad()
    def restore(net: torch.nn.Module, raw: Mapping) -> None:
        for k, p in net.named_parameters():
            p.copy_(raw[k])


def load_init_tensors(net: torch.nn.Module, tensors: Mapping) -> None:
    """Load ``tensors`` (name -> numpy array or torch tensor, e.g. ``Artifact.tensors``) into ``net``, strictly: the names,
    shapes and dtypes must be exactly the network's own.  Used to warm-start a training from a finished model."""
    own = net.state_dict()
    missing, extra = sorted(set(own) - set(tensors)), sorted(set(tensors) - set(own))
    if missing or extra:
        raise TrainingError(f"initial tensors do not match the network (missing {missing[:5]}, unexpected {extra[:5]})")
    sd = {}
    for k, v in own.items():
        t = tensors[k]
        t = t.detach().clone() if torch.is_tensor(t) else torch.from_numpy(np.array(t, copy=True))
        if tuple(t.shape) != tuple(v.shape) or t.dtype != v.dtype:
            raise TrainingError(f"initial tensor {k!r}: {tuple(t.shape)}/{t.dtype} != the network's {tuple(v.shape)}/{v.dtype}")
        sd[k] = t.to(v.device)
    net.load_state_dict(sd, strict=True)


ANCHOR_PHASES = ("fixed", "rotate", "rotate_sync")                     # train.anchor_phase
# train keys of L23 that the artifact's ``configs["train"]`` leaves out at their default, so a default training
# keeps the artifact bytes and the model id of the code before the keys existed (the run's config.json keeps them)
TRAIN_ARTIFACT_NEUTRAL = {"dedupe_bars": False, "anchor_phase": "fixed"}


def artifact_train_config(tcfg: Mapping) -> dict:
    """``configs["train"]`` of an artifact: ``tcfg`` without the L23 keys that hold their default."""
    return {k: v for k, v in tcfg.items() if not (k in TRAIN_ARTIFACT_NEUTRAL and v == TRAIN_ARTIFACT_NEUTRAL[k])}


def _train_anchor_policy(tcfg: Mapping, ncfg: NetConfig, dcfg: DataConfig, train_stride: int | None, *,
                         explicit: bool) -> dict:
    """``train.dedupe_bars`` / ``train.anchor_phase`` -> ``{"dedupe", "rotate", "stride"}``.

    De-duplication is admitted only for a network whose batch need is the EMPTY set (it reads no context array: ``self``
    mode): there an event anchor on bar ``k`` has the label and the inputs of the close anchor except the age scalar.  A
    network that reads context sees different context information at an event anchor (the anchors are not duplicates):
    refused.  A rotating phase needs a training stride > 1 (nothing to rotate otherwise). With explicit ``train_items``
    (the update path draws its own anchors) the rotation does not apply and the items are used as given."""
    dedupe = bool(tcfg.get("dedupe_bars", False))
    phase = str(tcfg.get("anchor_phase", "fixed"))
    if phase not in ANCHOR_PHASES:
        raise TrainingError(f"train.anchor_phase must be one of {ANCHOR_PHASES}, got {phase!r}")
    rotate = phase != "fixed"
    stride = int(train_stride or dcfg.row_stride)
    if rotate and explicit:
        # the update / continuation path chooses its own anchors: the rotation of the (inherited) training profile
        # does not apply to them -- they are used as given (the full-hybrid 1h/4h/1d defaults rotate since 1.36.1)
        rotate = False
    if rotate and stride == 1:
        raise TrainingError("train.anchor_phase='rotate' needs a training stride > 1 (train.row_stride or data.row_stride)")
    if dedupe:
        need = net_batch_need(ncfg, placebo=ncfg.mode == "placebo")
        if need is None or len(need) > 0:
            raise TrainingError(f"train.dedupe_bars=true needs a network that reads no context array (batch need = the "
                                f"empty set, i.e. net.mode='self'); this network (mode {ncfg.mode!r}) reads "
                                f"{'the full batch' if need is None else sorted(need)}, and there an event anchor carries "
                                "different context information than the close anchor of the same bar (not a duplicate)")
    cap = int(tcfg.get("anchor_max_rows", 0))
    if cap < 0 or (cap and phase == "rotate"):
        raise TrainingError("train.anchor_max_rows needs a nonnegative cap and fixed or rotate_sync anchor phase")
    cap_mode = tcfg.get("anchor_cap_mode", "hash")
    if cap_mode not in ("hash", "day_balanced", "epoch_disjoint") or (cap_mode != "hash" and not cap):
        raise TrainingError("train.anchor_cap_mode requires hash, day_balanced or epoch_disjoint with a positive cap")
    if cap and phase == "rotate_sync" and cap_mode != "hash":
        raise TrainingError("capped rotate_sync requires the default train.anchor_cap_mode")
    return {"dedupe": dedupe, "rotate": rotate, "phase": phase, "stride": stride,
            "cap": 0 if explicit else cap, "cap_mode": cap_mode}


def pooled_min_history_bars(fcfg: FeatureConfig) -> int:
    """``scope.min_history_bars`` of a pooled-head network (``net.head_shape="pooled"``).

    Such a network has no encoder: of the target's window it reads bar ``k`` only (features ``X[k]`` and the mask bit
    ``obs[k]`` via ``tgt_x[:, -1]`` / ``tgt_mask[:, -1]``, ``tgt_scale_state``, the scale ``vol_k``, the query scalars of bar
    ``k``) plus -- depending on the configuration -- the observed fraction of the window (``tgt_q[..., 4]``) and the
    anchor-aligned pair arrays, which carry their own masks and are defined for any history.  Every one of these is
    defined exactly when bar ``k`` is observable: features.py sets ``obs[k] = (k - 1) >= vol_warmup_bars`` (the previous
    bar's volatility ``prev_k = vol_{k-1}`` is past the warm-up; ``vol_k`` itself is defined from ``k = vol_warmup_bars``).
    The first observable bar is ``k = vol_warmup_bars + 1``, i.e. ``vol_warmup_bars + 2`` visible bars.  ``data.min_observed``
    does not enter: it is the validity threshold of CONTEXT windows and the section 14 rule for a target window that an
    encoder reads; the pooled network reads no such window."""
    return int(fcfg.vol_warmup_bars) + 2


def _check_out_dir(out_dir: Path, resume: bool) -> None:
    if out_dir.exists() and not out_dir.is_dir():
        raise NotADirectoryError(f"{out_dir} exists and is not a directory (the run directory must be a directory)")
    if out_dir.exists() and any(out_dir.iterdir()):
        if not resume:
            raise FileExistsError(f"{out_dir} exists and is not empty (runs are never overwritten; use --resume)")
    elif resume:
        raise FileNotFoundError(f"nothing to resume in {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)


# =================================================================================================
# Training options: dense selection, parameter groups, anchoring, staged fit, step checkpoints.
# Every key below is read with its default, so a config written before the keys existed trains exactly as before.
# =================================================================================================
SELECTION_WEIGHTS = ("best_of", "ema")                  # train.selection_weights
SELECTION_ROWS_SCALES = ("fixed", "sqrt")               # train.selection_rows_scale
PARAM_GROUPS = ("single", "structured")                 # train.param_groups
TRAINABLE = ("all", "core")                             # update.trainable (prepare_fit(trainable=...))
# further trainable sets of a warm-started run (rmf.adapt / update.grow; prepare_fit(trainable=...), never a config value
# of update.trainable): "rel" = the relational block (every ``xs.*`` tensor), "new" = the tensors the parent did not have
# (``lineage["new_tensors"]``).  Every other tensor of the child stays byte-equal, as with "core".
TRAINABLE_WARM = TRAINABLE + ("rel", "new", "scale_encoder")
# "scale_encoder" (scale_encoder.freeze_base as a training stage): a warm start from a
# trained base trains only the scale encoder tensors on the frozen base; the warm run's epoch-0 candidate is the base
# itself, so an encoder that does not beat it on the selection slice leaves the base weights (residual_kept=False).
SCALE_ENCODER_PREFIXES = ("scale_encoder.", "patch_scale_encoder.")
# train.* keys for optional training features: left out of an artifact's ``configs["train"]`` at their default, like the
# L23 keys of ``TRAIN_ARTIFACT_NEUTRAL`` (kept as a separate table: ``artifact_train_config`` and its two keys are pinned
# by earlier tests).  A new train.* key that must not move the model id of a default training is added HERE.
TRAIN_OPTION_DEFAULTS = {"selection_stride": 0, "selection_max_rows": 0, "selection_weights": "best_of",
                      "selection_rows_scale": "fixed",
                      "ckpt_every_steps": 0, "param_groups": "single", "anchor_l2": 0.0, "stage_a_epochs": 0,
                      "stage_a_lr": 0.0}                # the optional keys this module reads (training_options)
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS = dict(TRAIN_OPTION_DEFAULTS)
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS["anchor_max_rows"] = 0
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS["anchor_cap_mode"] = "hash"
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS["cold_start_bars"] = 0             # opt-in cold-start exclusion (_train_items_for)
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS["ternary_horizon_fit"] = "transport"  # opt-in fitted (0, h) direction slope (ternary)
# Stage C keys (read by rmf.relational.train_relational only): the same rule
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS.update({"rel_stage": "frozen_base", "rel_l2": 0.001, "rel_min_group_rows": 20000})
# the ridge of the relational hidden term's read-out (L36; read by train_relational only): the same rule
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS.update({"rel_hidden_l2": 0.0})
# REL v2 forward-validated admission gate (see the documentation; read by rmf.relational.train_relational only): the same rule
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS.update({"rel_forward_gate": False, "rel_gate_blocks": 3, "rel_gate_se_mult": 1.0,
                                   "rel_gate_block_days": 21, "rel_gate_direction": "off", "rel_selection_guard": "off",
                                   "rel_fit_horizon": 0, "rel_gate_placebo_days": 0, "rel_gate_schedule": "equal"})
# the holdout admission and the independent-days support rule (rmf.relational): the same rule
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS.update({"rel_gate_holdout": 0.0, "rel_min_group_days": 0})
# training-objective options (rmf.loss_options; read by train and train_relational): the
# same rule
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS.update(LOSS_DEFAULTS)
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS.update(ROBUST_NLL_DEFAULTS)
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS.update({"w_rank": 0.0, "horizon_loss_power": 0.0, "horizon_support_cap": 0.0, "loc_lr_mult": 1.0, "decay_loc": True, "loc_mean_l2": 0.0, "joint_rel_l2": 0.0})  # opt-in, default model ID neutral
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS["rank_batch_repair"] = False
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS["temporal_batches"] = False
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS["repeated_time_lr"] = False
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS["xs_peer_dropout"] = 0.0
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS["loc_mean_unbiased"] = False
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS["ema_half_life_epochs"] = 0.0


def _selection_coverage_err(cal) -> float | None:
    """Worst chronological check error of the chosen PIT branch, not a post-refit test estimate."""
    vals = []

    def walk(x):
        if isinstance(x, Mapping):
            # The diagnostic 'after' belongs to the proposed map even on
            # rejection. The retained law then uses the pre-map check score.
            field = "coverage_err_before" if x.get("accepted") is False else "coverage_err_after"
            v = x.get(field)
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                vals.append(abs(float(v)))
            for key, y in x.items():
                if key != "alternatives":  # diagnostics do not define the primary forecast's HPO constraint
                    walk(y)
        elif isinstance(x, (list, tuple)):
            for y in x:
                walk(y)
    walk(cal)
    return max(vals) if vals else None


def _cs_groups(asof, valid, device, calendar=None, economic_ids=None):
    """Cohort ids and eligibility, both [B, Q]. Each known calendar and issue time admits
    the first mature listing of each economic id independently for each query."""
    a = np.asarray(asof, dtype=np.int64)
    c = np.zeros_like(a) if calendar is None else np.asarray(calendar, dtype=np.int64).reshape(-1)
    _, inv = np.unique(np.stack([a, c], 1), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    keep = valid.bool().clone()
    if calendar is not None:
        keep &= torch.as_tensor(c > 0, device=device)[:, None]
    if economic_ids is not None:
        aliases = {}
        for i, key in enumerate(zip(inv.tolist(), economic_ids)):
            aliases.setdefault(key, []).append(i)
        for indices in aliases.values():
            if len(indices) > 1:
                live = keep[indices]
                keep[indices] = live & (live.int().cumsum(0) == 1)
    q = valid.shape[-1]
    g = torch.as_tensor(inv, device=device).unsqueeze(-1) * q + torch.arange(q, device=device)
    return g, int(g.max().item()) + 1, keep


def _group_sd(x, g, ng):
    """Per-cohort population sd of the flat x [N] with cohort ids g [N] -> [N] (each row gets its cohort's sd)."""
    one = torch.ones_like(x)
    n = torch.zeros(ng, dtype=x.dtype, device=x.device).index_add(0, g, one).clamp_min(1.0)
    m = torch.zeros(ng, dtype=x.dtype, device=x.device).index_add(0, g, x) / n
    v = torch.zeros(ng, dtype=x.dtype, device=x.device).index_add(0, g, (x - m[g]) ** 2) / n
    return torch.sqrt(v)[g]


def _group_demean(x, vf, gid, ng):
    s = torch.zeros(ng, dtype=x.dtype, device=x.device).index_add(0, gid.reshape(-1), (x * vf).reshape(-1))
    n = torch.zeros(ng, dtype=x.dtype, device=x.device).index_add(0, gid.reshape(-1), vf.reshape(-1))
    return (x - (s / n.clamp_min(1.0))[gid]) * vf


def _ic_term(pm, y, vf, gid=None, ng=None):
    """``1 - IC``: Pearson IC of the mixture mean with y over valid rows; with cohort ids (train.ic_cross_section) both
    are demeaned within cohorts first (the market-neutral, cross-sectional IC)."""
    if gid is not None:
        pc, yc = _group_demean(pm, vf, gid, ng), _group_demean(y, vf, gid, ng)
    else:
        nvf = vf.sum().clamp_min(1.0)
        pc = (pm - (pm * vf).sum() / nvf) * vf
        yc = (y - (y * vf).sum() / nvf) * vf
    energy = (yc * yc).sum()
    return (energy > 0).to(pc.dtype) * (1.0 - (pc * yc).sum() / torch.sqrt((pc * pc).sum() * energy + 1e-24))


def _listnet(score, target, vf, gid, ng):
    """Top-one ListNet: cross entropy of softmax(target / sd) vs softmax(score / sd) per cohort (valid rows only)."""
    keep = vf.reshape(-1) > 0
    g = gid.reshape(-1)[keep]
    sd_t = _group_sd(target.reshape(-1)[keep].detach(), g, ng).clamp_min(1e-12)       # per cohort, not per batch
    sd_s = _group_sd(score.reshape(-1)[keep].detach(), g, ng).clamp_min(1e-12)
    s = score.reshape(-1)[keep] / sd_s
    t = (target.reshape(-1)[keep] / sd_t).detach()

    def log_softmax(v):
        mx = torch.full((ng,), -torch.inf, dtype=v.dtype, device=v.device).scatter_reduce(
            0, g, v.detach(), "amax", include_self=True)
        e = torch.exp(v - mx[g])
        zs = torch.zeros(ng, dtype=v.dtype, device=v.device).index_add(0, g, e)
        return v - mx[g] - torch.log(zs[g])

    cnt = torch.zeros(ng, dtype=s.dtype, device=s.device).index_add(0, g, torch.ones_like(s))
    multi = (cnt[g] > 1).to(s.dtype)
    ce = -(torch.exp(log_softmax(t)) * log_softmax(s) * multi).sum()
    return ce / (cnt > 1).sum().clamp_min(1)


OPTIONAL_TRAIN_ARTIFACT_DEFAULTS.update({"w_twcrps": 0.0, "twcrps_side": "both", "twcrps_tail_q": 0.05, "accum_steps": 1,
                                   "selection_forward_blocks": 0, "w_fz0": 0.0, "fz0_alpha": 0.05, "w_ic": 0.0,
                                   "w_termstruct": 0.0, "ic_cross_section": False, "w_listnet": 0.0,
                                   "w_cost_brier": 0.0, "cost_bps": 10.0, "sam_rho": 0.0, "amp": "", "grad_checkpoint": False, "lora_rank": 0, "ewc_lambda": 0.0,
                                   "ewc_batches": 8, "w_sqf": 0.0,
                                   "w_mae": 0.0, "external_dir": "", "optimizer": "adamw", "muon_momentum": 0.95,
                                   "muon_ns_steps": 5, "muon_min_dim": 16, "w_cosdir": 0.0, "w_gmadl": 0.0,
                                   "gmadl_a": 5.0, "gmadl_b": 1.0, "dir_uncertainty_weighting": False,
                                   "peft_mode": "lora", "muon_variant": "muon", "w_grpo_dir": 0.0,
                                   "grpo_beta": 2.0, "grpo_margin": 0.15, "w_regime_balance": 0.0,
                                   "eval_every_fraction": 1.0, "lr_schedule": "cosine", "wsd_stable_frac": 0.3,
                                   "loss_shock_huber_z": 0.0, "scale_branch_lr_mult": 1.0})
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS["selection_spread"] = "raw"
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS["fusion_output_init"] = "zero"
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS["loss_diagnostics"] = False
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS["loss_horizon_diagnostics"] = False
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS.update(validation_stall_limit=0, validation_min_delta=0., plateau_lr_patience=0,
                                   plateau_lr_factor=0.5, plateau_restart_best=False, context_augmentation=True,
                                   decay_encoder_readout=False, nll_detach_scale=False, null_direction_flip=False,
                                   brier_detach_scale=False, dir_loss_strict_detach=False, cosdir_eps=1e-2,
                                   cosdir_mode="cross_section", dir_uw_joint=False, rnad_temp=0.05,
                                   gmadl_demean=False, nll_beta=0.0, selection_brier_weight=0.0,
                                   loc_readout_include_own=False, loc_readout_bounded=False, rank_detach_scale=False,
                                   faithful_loc_scale_split=False, split_grad_clip=False, w_lambdarank_ic=0.0,
                                   lambdarank_temperature=1.0, lambdarank_beta_neutral=False, w_bce_dir=0.0, w_rnad_dir=0.0, rnad_noise_z=0.25,
                                   null_label_shuffle="off", rank_require_cohorts=False, dir_stage_epochs=0,
                                   ema_dir_mode="shared", dir_stage_lr=0.0, ema_loc_decay=0.9, w_branch_cons=0.0,
                                   w_factor_cl=0.0, factor_cl_shift=5, factor_cl_temperature=0.2,
                                   w_nrm_kl=0.0, w_diff_sharpe=0.0, w_rev_stability=0.0, activity_sample_power=0.0,
                                   selection_direction_metrics=False, loc_readout_accept_metric="scrps",
                                   rel_fit_direction_lbfgs=False,
                                   cross_loc_lr_mult=False, cohort_lr_ref=0.0,
                                   warmup_epoch_fraction=0.0, warmup_max_fraction=0.0,
                                   exposure_warmup_guard=False, sparse_day_backoff=False, scale_readout_lr_mult=1.0,
                                   scale_readout_scope="scale_encoder", loc_readout="off", ternary_direction="off",
                                   ternary_horizons=False, dic_sign=False)
# These optional controls used to be absent from defaults.json. Preserve the
# original serialized training section when the explicit value is neutral.
OPTIONAL_TRAIN_ARTIFACT_DEFAULTS.update({
    k: HASH_NEUTRAL_DEFAULTS[f"train.{k}"] for k in (
        "day_cluster_weight", "dir_core_cool_epochs", "dir_core_deferred", "dir_core_ema_decay",
        "dir_core_ema_lock", "dir_core_tsga", "dir_core_tsga_alpha", "dir_core_tsga_tau",
        "dir_core_tsga_warmup", "dir_core_wd", "dir_pcgrad", "dir_stage_lr_policy",
        "dir_stage_on_stop", "fixed_probe_rows", "plateau_restart_warmup_steps",
        "selection_pareto_tol", "shape_core_detach", "shape_lr_mult", "stream_select", "stream_select_tol",
    )
})
LAST_PREV_FILE = "last.prev.pt"                         # the previous generation of last.pt
# the explicit core trained in stage A: shape per query + the log-linear scale skip + the slot factor
STAGE_A_CORE = ("head.shape_lin.weight", "head.shape_lin.bias", "scale_branch.skip_w", "scale_branch.slot_w")
# the explicit blocks (F8): linear, zero-initialised terms whose coefficients ARE the model -- no weight decay, anchored
# (``loc_own.own_weight``, the signed own-return location shift of the release profiles, an
# explicit zero-initialised term of the structured location -- trained under update.trainable="core", transferred across
# resolutions; for its weight decay / anchor see EXPLICIT_DECAYED)
EXPLICIT_NAMES = ("scale_branch.skip_w", "scale_branch.slot_w", "scale_branch.class_w", "loc_own.own_weight",
                  "loc_own.miss_weight")       # (miss_weight: net.loc_own_obs, G13; treated like own_weight)
# explicit tensors that nevertheless keep the AdamW weight decay under train.param_groups="structured" and are not
# anchored (train.anchor_l2).  ``loc_own.own_weight``: decay towards 0 is the shrinkage of the signed location towards a
# zero mean return -- the prior of that term (a location coefficient is not a scale coefficient fitted on every row);
# and the sized profiles' trainings pinned by tests/test_release_identity.py (structured groups + anchor) were taken
# with the tensor decayed and unanchored, so moving it would change their tensors.
EXPLICIT_DECAYED = ("loc_own.own_weight", "loc_own.miss_weight",
                    "scale_encoder.loc_w", "scale_encoder.loc_dir_w", "hybrid_loc.weight")
EXPLICIT_PREFIXES = ("head.shape_lin.", "head.shape_state_")
EXPLICIT_ROOTS = ("xs",)                                # any ``xs.*`` tensor (the relational block) ...
# ... but the BODY of its hidden term (the trunk the per-market read-out ``xs.R`` reads).  The
# trunk is an ordinary network body like an encoder's: weight decay applies to its matrices and it is neither anchored nor
# part of ``update.trainable="core"``; the loading ``xs.B`` and the zero-initialised read-out ``xs.R`` stay explicit
EXPLICIT_BODY_PREFIXES = ("xs.trunk.",)


def artifact_train_section(tcfg: Mapping) -> dict:
    """``configs["train"]`` as written into an artifact: :func:`artifact_train_config` without the LATVORA-1 keys that hold
    their default (``OPTIONAL_TRAIN_ARTIFACT_DEFAULTS``), so a default training keeps its artifact bytes and model id."""
    return {k: v for k, v in artifact_train_config(tcfg).items()
            if not (k in OPTIONAL_TRAIN_ARTIFACT_DEFAULTS and v == OPTIONAL_TRAIN_ARTIFACT_DEFAULTS[k])}


def training_options(tcfg: Mapping) -> dict:
    """Optional ``train.*`` keys with their defaults (a config written before them reads as the defaults)."""
    o = {k: tcfg.get(k, v) for k, v in TRAIN_OPTION_DEFAULTS.items()}
    for k in ("selection_stride", "selection_max_rows", "ckpt_every_steps", "stage_a_epochs"):
        o[k] = int(o[k])
        if o[k] < 0:
            raise TrainingError(f"train.{k} must be >= 0, got {o[k]}")
    for k in ("anchor_l2", "stage_a_lr"):
        o[k] = float(o[k])
        if not (o[k] >= 0.0 and math.isfinite(o[k])):
            raise TrainingError(f"train.{k} must be a finite number >= 0, got {o[k]}")
    if o["selection_rows_scale"] not in SELECTION_ROWS_SCALES:
        raise TrainingError(f"train.selection_rows_scale must be one of {SELECTION_ROWS_SCALES}, "
                            f"got {o['selection_rows_scale']!r}")
    if o["selection_weights"] not in SELECTION_WEIGHTS:
        raise TrainingError(f"train.selection_weights must be one of {SELECTION_WEIGHTS}, got {o['selection_weights']!r}")
    if o["param_groups"] not in PARAM_GROUPS:
        raise TrainingError(f"train.param_groups must be one of {PARAM_GROUPS}, got {o['param_groups']!r}")
    return o


# ---- anchors as arrays  ---------------------------------------------------------------------------
class AnchorArray:
    """Anchors ``(target_sid, k, asof)`` held as three arrays instead of a Python list of tuples (about 20 bytes per anchor
    against about 140; 1e7 - 1e8 training rows fit in memory).  It reads like the list it replaces -- ``len``, iteration,
    ``a[i]`` (a tuple), ``a[i:j]`` and ``a.take(idx)`` (lists of tuples: what ``sampler.build_batch`` takes) -- and holds the
    same anchors in the same order, so every batch built from it is the batch built from the list (tested)."""
    __slots__ = ("sids", "sidx", "k", "asof")

    def __init__(self, sids: Sequence[str], sidx, k, asof):
        self.sids = list(sids)                               # stream ids the codes of ``sidx`` point at
        self.sidx = np.ascontiguousarray(sidx, dtype=np.int32)
        self.k = np.ascontiguousarray(k, dtype=np.int64)
        self.asof = np.ascontiguousarray(asof, dtype=np.int64)
        if not (self.sidx.shape == self.k.shape == self.asof.shape and self.k.ndim == 1):
            raise ValueError("AnchorArray: sidx, k and asof must be 1-d arrays of one length")

    @classmethod
    def from_items(cls, items) -> "AnchorArray":
        """From a sequence of ``(target_sid, k, asof)`` tuples (an ``AnchorArray`` is returned as it is)."""
        if isinstance(items, cls):
            return items
        n = len(items)
        sids = sorted({i[0] for i in items})
        pos = {sid: j for j, sid in enumerate(sids)}
        return cls(sids, np.fromiter((pos[i[0]] for i in items), dtype=np.int32, count=n),
                   np.fromiter((i[1] for i in items), dtype=np.int64, count=n),
                   np.fromiter((i[2] for i in items), dtype=np.int64, count=n))

    def __len__(self) -> int:
        return int(self.k.shape[0])

    def take(self, idx) -> list:
        """The anchors at the positions ``idx`` as a list of ``(target_sid, k, asof)`` tuples (python ``str, int, int``)."""
        idx = np.asarray(idx)
        sids = self.sids
        return [(sids[a], b, c) for a, b, c in zip(self.sidx[idx].tolist(), self.k[idx].tolist(), self.asof[idx].tolist())]

    def __getitem__(self, i):
        if isinstance(i, slice):
            r = range(len(self))[i]
            return self.take(np.arange(r.start, r.stop, r.step, dtype=np.int64))
        if isinstance(i, (int, np.integer)):
            return (self.sids[int(self.sidx[i])], int(self.k[i]), int(self.asof[i]))
        return self.take(i)

    def __iter__(self):
        for a in range(0, len(self), 65536):
            yield from self[a:a + 65536]

    def tolist(self) -> list:
        return self[:]

    def subset(self, idx) -> "AnchorArray":
        idx = np.asarray(idx)
        return AnchorArray(self.sids, self.sidx[idx], self.k[idx], self.asof[idx])

    def max_asof(self) -> int:
        if self.asof.shape[0] == 0:
            raise ValueError("max_asof of an empty AnchorArray: there is no anchor")
        return int(self.asof.max())

    def checkpoint_record(self) -> dict:
        """Compact ordered columns readable with the weights-only checkpoint loader."""
        return {"sids": self.sids, "sidx": torch.from_numpy(self.sidx),
                "k": torch.from_numpy(self.k), "asof": torch.from_numpy(self.asof)}

    @classmethod
    def from_checkpoint_record(cls, record) -> "AnchorArray":
        invalid = "resume: invalid explicit training anchors in checkpoint"
        if not isinstance(record, dict):
            raise CheckpointError(invalid)
        sids = record.get("sids")
        if (not isinstance(sids, list) or not sids or any(not isinstance(s, str) or not s for s in sids)
                or len(set(sids)) != len(sids)):
            raise CheckpointError(invalid)
        columns = []
        for name, dtype in (("sidx", torch.int32), ("k", torch.int64), ("asof", torch.int64)):
            t = record.get(name)
            if (not torch.is_tensor(t) or t.dtype != dtype or t.device.type != "cpu"
                    or t.layout != torch.strided or t.ndim != 1):
                raise CheckpointError(invalid)
            columns.append(t.detach().numpy())
        sidx, k, asof = columns
        if (not len(sidx) or sidx.shape != k.shape or sidx.shape != asof.shape
                or sidx.min() < 0 or sidx.max() >= len(sids) or k.min() < 0):
            raise CheckpointError(invalid)
        return cls(sids, sidx, k, asof)

    def coverage(self) -> dict:
        """Actual anchor counts and as-of range per represented target, with memory linear in the stream count."""
        n = np.zeros(len(self.sids), dtype=np.int64)
        first = np.full_like(n, np.iinfo(np.int64).max)
        last = np.full_like(n, np.iinfo(np.int64).min)
        np.add.at(n, self.sidx, 1)
        np.minimum.at(first, self.sidx, self.asof)
        np.maximum.at(last, self.sidx, self.asof)
        return {sid: {"count": int(n[i]), "min_asof": int(first[i]), "max_asof": int(last[i])}
                for i, sid in enumerate(self.sids) if n[i]}

    def dedupe_bars(self) -> "AnchorArray":
        """``sampler.dedupe_bar_anchors`` on arrays: one anchor per ``(stream, bar)`` -- the earliest as-of (the first in the
        list among equal ones) -- in the order of the list."""
        n = len(self)
        if n == 0:
            return self
        order = np.lexsort((np.arange(n), self.asof, self.k, self.sidx))     # (stream, bar) groups; earliest as-of first
        s, k = self.sidx[order], self.k[order]
        first = np.r_[True, (s[1:] != s[:-1]) | (k[1:] != k[:-1])]
        return self.subset(np.sort(order[first]))


def anchor_arrays(prepared: Prepared, panel: PanelSpec, start_ns: int, end_ns: int, dcfg: DataConfig, *,
                  stride: int | None = None, offsets: Mapping[str, int] | None = None, mode: str | None = None) -> AnchorArray:
    """``sampler.anchors`` (``anchors_for`` with ``mode=None``: the anchor policy of ``dcfg``) as an :class:`AnchorArray`:
    the same anchors in the same order, built as columns by ``sampler.anchor_columns`` (both anchor modes; no Python
    object per anchor).

    Only bars that are the LAST bar visible at their own availability are eligible (``sampler.last_visible_mask``, decided
    BEFORE the stride: ``anchor_columns(visible_only=True)``).  Bars published at the same instant (a backfill after an
    outage, a feed releasing late bars together) share one ``available``; at that as-of only the last of them is the
    stream's bar, and an anchor on an earlier one is refused by ``build_batch`` ("k is not the last bar visible at asof"),
    which used to stop the first batch of the training.  On a stream without such ties the anchors are the earlier ones."""
    s = int(dcfg.row_stride if stride is None else stride)
    mode = dcfg.anchor_mode if mode is None else mode
    sids, sidx, ks, asof = anchor_columns(prepared, panel, int(start_ns), int(end_ns), stride=s, mode=mode,
                                          event_max=int(dcfg.event_anchor_max), offsets=offsets, visible_only=True)
    return AnchorArray(sids, sidx, ks, asof)


# ---- dense selection (F7) -----------------------------------------------------------------------------------------
_U64 = np.uint64


def _mix64(x: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser on a uint64 array (wrapping integer arithmetic: the same on every platform)."""
    x = np.array(x, dtype=np.uint64, copy=True)
    x ^= x >> _U64(30)
    x *= _U64(0xBF58476D1CE4E5B9)
    x ^= x >> _U64(27)
    x *= _U64(0x94D049BB133111EB)
    x ^= x >> _U64(31)
    return x


def anchor_hashes(items: Sequence[tuple]) -> np.ndarray:
    """uint64 hash of every anchor ``(target_sid, k, asof)``: a pure function of the anchor (crc32 of the stream id, the
    bar index and the as-of through splitmix64), independent of the list it stands in."""
    a = AnchorArray.from_items(items)
    crc = np.array([zlib.crc32(str(sid).encode("utf-8")) for sid in a.sids], dtype=np.uint64)
    s = crc[a.sidx] if len(a) else np.zeros(0, dtype=np.uint64)
    return _mix64(_mix64(_mix64(s) + a.k.astype(np.uint64)) + a.asof.astype(np.uint64))


def thin_items(items, max_rows: int, *, reserve=None):
    """Deterministic hash-thinning cap (``train.selection_max_rows``): the ``max_rows`` anchors with the smallest
    :func:`anchor_hashes` (ties by position), in their original order.  Whether an anchor is kept depends only on its own
    hash against the ``max_rows``-th smallest one -- no random draw, no dependence on the run's seed.  ``max_rows <= 0`` or
    a list that already fits: the list itself.  A list gives a list, an :class:`AnchorArray` an ``AnchorArray``."""
    n = len(items)
    if int(max_rows) <= 0 or n <= int(max_rows):
        return items
    keep = np.sort(np.argsort(anchor_hashes(items), kind="stable")[:int(max_rows)])
    if reserve is not None:
        keep = reserve(AnchorArray.from_items(items), keep)
    if isinstance(items, AnchorArray):
        return items.subset(keep)
    return [items[int(i)] for i in keep]


def thin_items_day_balanced(items, max_rows: int, *, reserve=None):
    """Fixed-budget UTC-day stratification, without reading features or labels.

    Fill one anchor per represented day before a second, etc. Hash within
    each day; for the final partial round spread the remaining budget evenly
    over chronological eligible days. Preserve input order and container type.
    This balances issue days, not independent labels or market regimes.
    """
    cap = int(max_rows)
    n = len(items)
    if cap <= 0 or n <= cap:
        return items
    a = AnchorArray.from_items(items)
    days = a.asof // 86_400_000_000_000
    position = np.arange(n, dtype=np.int64)
    order = np.lexsort((position, anchor_hashes(a), days))
    sorted_days = days[order]
    starts = np.maximum.accumulate(np.where(
        np.r_[True, sorted_days[1:] != sorted_days[:-1]], position, 0))
    ranks = position - starts
    last_rank = np.partition(ranks, cap - 1)[cap - 1]
    complete = order[ranks < last_rank]
    partial = order[ranks == last_rank]  # one per day, chronological
    remaining = cap - len(complete)
    offsets = ((2 * np.arange(remaining, dtype=np.int64) + 1)
               * len(partial)) // (2 * remaining)
    keep = np.sort(np.concatenate((complete, partial[offsets])))
    if reserve is not None:
        keep = reserve(a, keep)
    if isinstance(items, AnchorArray):
        return items.subset(keep)
    return [items[int(i)] for i in keep]


def _cyclic_anchor_indices(order: np.ndarray, cap: int, epoch: int) -> np.ndarray:
    """Take the next cap rows of a frozen order; wrap only after exhausting it."""
    n = len(order)
    if epoch < 0:
        raise ValueError("epoch must be nonnegative")
    start = (int(epoch) * cap) % n
    end = start + cap
    chosen = order[start:end] if end <= n else np.concatenate((order[start:], order[:end-n]))
    return np.sort(chosen)


def thin_items_epoch_disjoint(items, max_rows: int, epoch: int):
    """Hash-ordered, equal-budget rotating training rows; epoch 0 is legacy hash.

    Selection depends only on the immutable eligible anchor pool and epoch.
    Each complete traversal sees every anchor once before reusing an anchor.
    A partial last cohort wraps without duplicate rows within an epoch.
    """
    cap = int(max_rows)
    n = len(items)
    if cap <= 0 or n <= cap:
        return items
    order = np.argsort(anchor_hashes(items), kind="stable")
    keep = _cyclic_anchor_indices(order, cap, epoch)
    if isinstance(items, AnchorArray):
        return items.subset(keep)
    return [items[int(i)] for i in keep]


def anchor_asof_cohort_size(items: AnchorArray) -> float:
    """Effective number of training rows per decision time: ``N * sum_t (n_t / N)^2`` (>= 1).

    One row per time gives 1; a panel of C series all observed at every time gives C.  ``train.cohort_lr_ref``
    scales the learning rate by ``sqrt(ref / C)`` above ``ref``: rows of one decision time share one market shock,
    so a wide cross-section takes many correlated steps on the same event."""
    n = len(items)
    if n <= 1:
        return 1.0
    _, counts = np.unique(items.asof, return_counts=True)
    shares = counts.astype(np.float64) / n
    return max(1.0, float(n) * float(np.sum(shares * shares)))


def anchor_time_support(items: AnchorArray) -> dict:
    """UTC issue-day support, not an estimate of independent labels.

    Equal-budget training can otherwise conceal that thousands of anchors
    describe only a handful of highly correlated market days. The effective
    count is the inverse concentration of anchor mass across issue days.
    """
    n = len(items)
    if not n:
        return {"anchors": 0, "unique_issue_days": 0, "effective_issue_days": 0.,
                "largest_day_share": 0., "streams": 0}
    days, counts = np.unique(items.asof // 86_400_000_000_000, return_counts=True)
    shares = counts.astype(np.float64) / n
    return {"anchors": n, "unique_issue_days": int(len(days)),
            "effective_issue_days": float(1. / np.sum(shares * shares)),
            "largest_day_share": float(shares.max()),
            "streams": int(len(np.unique(items.sidx)))}


def temporal_learning_diagnostics(items: AnchorArray, dcfg: DataConfig, bar_seconds: float,
                                  policy: Mapping, *, source_pool_rows: int | None = None) -> dict:
    """Describe the first epoch's temporal support without changing training.

    Counts are anchor concentration diagnostics, NOT independent observations
    or effective sample size of the dependent return process. Nominal label
    spans are in target bars; missing bars can extend their wall-clock span.
    """
    stats = anchor_time_support(items)
    nominal_bars = max(max(dcfg.delays) + dcfg.horizon_max,
                       max((d + h for d, h in dcfg.eval_dh), default=0))
    span_seconds = ((int(items.asof.max()) - int(items.asof.min())) / 1e9
                    if len(items) else 0.)
    nominal_seconds = float(nominal_bars * bar_seconds)
    steps = (len(items) + int(dcfg.batch) - 1) // int(dcfg.batch)
    cap = int(policy["cap"])
    disjoint = cap > 0 and policy.get("cap_mode", "hash") == "epoch_disjoint"
    exhausted = source_pool_rows is not None and cap > 0 and source_pool_rows <= cap
    fixed = (policy["phase"] == "fixed" and (not disjoint or exhausted)
             or policy["phase"] == "rotate_sync" and exhausted)
    # A long calendar span can hide synchronized subsampling. E.g. five
    # days at stride six cover 24 elapsed days but only five market states.
    # Compare counts only on daily data. Intraday rows would be collapsed
    # into dates and long bars would have different clock units.
    concentrated = (bar_seconds == 86400. and bool(len(items))
                    and stats["effective_issue_days"] + 1.e-9 < nominal_bars
                    and steps > stats["unique_issue_days"])
    return {"first_epoch": stats, "first_epoch_issue_span_seconds": span_seconds,
            "concentrated_daily_issues": concentrated,
            "longest_nominal_label_span_bars": int(nominal_bars),
            "longest_nominal_label_span_seconds": nominal_seconds,
            "issue_span_shorter_than_label_span": bool(len(items) and span_seconds < nominal_seconds),
            "planned_first_epoch_steps": steps,
            "planned_steps_per_issue_day": steps / max(1, stats["unique_issue_days"]),
            "fixed_anchor_pool_repeated": bool(fixed), "effective_train_stride": int(policy["stride"]),
            "data_row_stride": int(dcfg.row_stride), "anchor_phase": policy["phase"],
            "anchor_cap": int(policy["cap"]),
            "interpretation": "issue-day concentration only; not independent label sample size"}


def horizon_support(temporal: Mapping, dcfg: DataConfig, bar_seconds: float, cap: float) -> tuple[float, float] | None:
    """train.horizon_support_cap: ``(span_bars, cap)`` of :func:`rmf.horizon_loss.support_weights`, or None (the plain
    loss mean) when the cap is off or every trained horizon already has ``cap`` independent label windows.

    The span is the first epoch's issue span in bars, end points included. Overlapping labels of a few weeks repeat one
    market path; equal row weights then let the longer horizons learn that path's level and width."""
    if cap <= 0.0:
        return None
    span = 1.0 + float(temporal["first_epoch_issue_span_seconds"]) / float(bar_seconds)
    h_max = max([int(dcfg.horizon_max)] + [int(h) for _, h in dcfg.eval_dh])
    return None if span / h_max >= cap else (span, float(cap))


def selection_anchors(prepared: Prepared, panel: PanelSpec, start_ns: int, end_ns: int, dcfg: DataConfig,
                      tcfg: Mapping) -> tuple[AnchorArray, dict]:
    """The anchors a model is selected on in ``[start_ns, end_ns)`` and the report entries of the non-default options.

    ``train.selection_stride = 0`` (default): ``anchors_for`` at ``data.row_stride`` with the data anchor mode -- the
    earlier selection anchors.  ``> 0``: CLOSE anchors of every ``selection_stride``-th observed target bar (no event
    anchors); with 1 this is every observed target bar of the slice = ``dense_diagnostic.dense_anchors``.
    ``train.selection_max_rows > 0`` caps the number of anchors by :func:`thin_items`."""
    o = training_options(tcfg)
    info: dict = {}
    if o["selection_stride"] > 0:
        items = anchor_arrays(prepared, panel, int(start_ns), int(end_ns), dcfg, stride=o["selection_stride"],
                              mode="target_close")
        info["selection_stride"] = o["selection_stride"]
    else:
        items = anchor_arrays(prepared, panel, start_ns, end_ns, dcfg)
    if o["selection_max_rows"] > 0:
        cap = selection_cap(o["selection_max_rows"], len(items), o["selection_rows_scale"])
        info.update(selection_max_rows=cap, selection_before_cap=len(items))
        if o["selection_rows_scale"] != "fixed":
            info["selection_rows_scale"] = o["selection_rows_scale"]
        items = thin_items(items, cap)
    return items, info


def selection_cap(max_rows: int, n: int, scale: str = "fixed") -> int:
    """The selection anchor cap. ``"fixed"``: ``max_rows``. ``"sqrt"``: the geometric mean of ``max_rows`` and the
    slice's anchor count (never below ``max_rows``), so the checkpoint score's noise keeps falling as the data grow
    while its cost grows only with the square root (2048 of 100k anchors -> 14.3k)."""
    max_rows, n = int(max_rows), int(n)
    if scale == "sqrt" and n > max_rows > 0:
        return max(max_rows, int(math.isqrt(max_rows * n)))
    return max_rows


def selection_items(prepared: Prepared, panel: PanelSpec, start_ns: int, end_ns: int, dcfg: DataConfig,
                    tcfg: Mapping) -> tuple[list, dict]:
    """:func:`selection_anchors` with the anchors as a list of ``(target_sid, k, asof)`` tuples."""
    items, info = selection_anchors(prepared, panel, start_ns, end_ns, dcfg, tcfg)
    return items.tolist(), info


# ---- parameter groups and anchoring (F8) --------------------------------------------------------------------------
def _module_params(net: torch.nn.Module, method: str, only: tuple | None = None) -> set:
    """ids of the parameters returned by ``method()`` of every submodule that has it (``ScaleEncoder.zero_init_params`` /
    ``no_decay_params``); empty for a network without such a block. ``only``: restrict to these module types."""
    out: set = set()
    for mod in net.modules():
        fn = getattr(mod, method, None)
        if mod is not net and callable(fn) and (only is None or isinstance(mod, only)):
            out |= {id(p) for p in fn()}
    return out


def explicit_param_names(net: torch.nn.Module) -> list[str]:
    """Names of the EXPLICIT blocks of ``net`` (F8), in ``named_parameters`` order: the pooled shape
    ``head.shape_lin.*``, the scale skip ``scale_branch.skip_w``, the slot factor ``scale_branch.slot_w``, the class offset
    ``scale_branch.class_w``, the state-dependent shape ``head.shape_state_*``, every ``xs.*`` tensor and the
    zero-initialised output weights of an encoder block (``zero_init_params()`` of a submodule).  The trunk of the
    relational hidden term (``xs.trunk.*``, L36) is a network body, not an explicit block.  A network without
    any of them (the conditional head without a scale skip) has none."""
    zero_out = _module_params(net, "zero_init_params")
    return [n for n, p in net.named_parameters()
            if n in EXPLICIT_NAMES or n.startswith(EXPLICIT_PREFIXES)
            or (n.split(".", 1)[0] in EXPLICIT_ROOTS and not n.startswith(EXPLICIT_BODY_PREFIXES))
            or id(p) in zero_out]


def anchored_param_names(net: torch.nn.Module) -> list[str]:
    """The explicit blocks that are anchored (``train.anchor_l2`` / ``update.anchor_l2``) and not decayed: the explicit
    names without :data:`EXPLICIT_DECAYED`."""
    return [n for n in explicit_param_names(net) if n not in EXPLICIT_DECAYED]


def stage_a_param_names(net: torch.nn.Module) -> list[str]:
    """The explicit core trained in stage A: the members of ``STAGE_A_CORE`` this network has."""
    return [n for n, _ in net.named_parameters() if n in STAGE_A_CORE]


ENCODER_READOUTS = ("scale_encoder.scale_w", "scale_encoder.scale_rough_w", "scale_encoder.shape_w")
SCALE_READOUTS = ("scale_encoder.scale_w", "scale_encoder.scale_rough_w")      # train.scale_readout_lr_mult
SCALE_READOUT_SCOPES = ("scale_encoder", "all")                                # train.scale_readout_scope


def readout_names(net: torch.nn.Module, names: Sequence[str], scope: str = "scale_encoder") -> tuple[str, ...]:
    """The read-outs ``train.scale_readout_lr_mult`` / ``train.decay_encoder_readout`` act on (``names`` are written for
    ``scale_encoder``: :data:`SCALE_READOUTS` / :data:`ENCODER_READOUTS`).  ``train.scale_readout_scope``:
    ``"scale_encoder"`` -- ``names`` exactly (the earlier set: the patch encoder of ``net.scale_patch_size`` keeps the
    base rate and its group); ``"all"`` -- the same read-outs of every scale encoder of the network
    (``scale_encoder`` and ``patch_scale_encoder``), whose scale terms add into the one log-scale."""
    if scope == "scale_encoder":
        return tuple(names)
    if scope != "all":
        raise TrainingError(f"train.scale_readout_scope must be one of {SCALE_READOUT_SCOPES}, got {scope!r}")
    from .models.scale_encoder import ScaleEncoder

    suffixes = [n.split(".", 1)[1] for n in names]
    params = dict(net.named_parameters())
    return tuple(f"{m}.{x}" for m, mod in net.named_modules() if isinstance(mod, ScaleEncoder)
                 for x in suffixes if f"{m}.{x}" in params)


SHAPE_LR_PREFIXES = ("head.shape_lin.", "head.fc2.", "head.shape_mlp_", "head.shape_state", "hybrid_shape.")


def split_lr_group(groups, net: torch.nn.Module, names: Sequence[str], mult: float, lr: float) -> list[dict]:
    """``train.scale_readout_lr_mult``: the parameters ``names`` leave their AdamW group for a copy of it whose learning
    rate is ``mult`` times the group's (weight decay and every other setting kept).  ``groups`` as built by
    :func:`optimizer_param_groups` (a parameter iterator is one group at ``lr``)."""
    ids = {id(p) for n, p in net.named_parameters() if n in set(names)}
    if isinstance(groups, list) and groups and isinstance(groups[0], dict):
        src = [dict(g) for g in groups]
    else:
        src = [{"params": list(groups)}]
    out = []
    for g in src:
        params = list(g["params"])
        keep = [p for p in params if id(p) not in ids]
        moved = [p for p in params if id(p) in ids]
        base = float(g.get("lr", lr))
        if keep:
            out.append({**g, "params": keep, "lr": base})
        if moved:
            out.append({**g, "params": moved, "lr": base * float(mult)})
    return out


def no_decay_param_names(net: torch.nn.Module, decay_loc: bool = True, *, legacy: bool = False,
                         decay_encoder_readout: bool = False, readout_scope: str = "scale_encoder") -> list[str]:
    """``train.param_groups="structured"``: the parameters WITHOUT weight decay -- the explicit blocks (except
    :data:`EXPLICIT_DECAYED` when ``decay_loc=True``), every bias and other vector / scalar parameter (``ndim < 2``: biases, the drift,
    normalisation gains) and what an encoder block names in ``no_decay_params()``."""
    explicit = set(explicit_param_names(net) if not decay_loc else anchored_param_names(net))
    # embeddings / learned queries (set fusion Z and inducing points, patch positions, categorical embeddings) are not
    # decayed; a legacy optimizer layout (resumed old checkpoint) keeps the former set (scale encoder only)
    from .models.scale_encoder import ScaleEncoder
    extra = _module_params(net, "no_decay_params", only=(ScaleEncoder,) if legacy else None)
    if decay_encoder_readout:
        # train.decay_encoder_readout: the scale encoder's zero-initialised output projections are decayed toward 0,
        # i.e. toward the model without the encoder term
        readouts = set(readout_names(net, ENCODER_READOUTS, readout_scope))
        explicit -= readouts
        readout_ids = {id(p) for n, p in net.named_parameters() if n in readouts}
        extra = {i for i in extra if i not in readout_ids}
    return [n for n, p in net.named_parameters()
            if n in explicit or p.ndim < 2 or id(p) in extra or (not legacy and not decay_loc and _is_loc_param(n))]


LOSS_WINDOW_STEPS = 50                     # train_step events: train_loss_recent window


def _is_loc_param(name: str, *, legacy: bool = False, cross_loc: bool = False) -> bool:
    """Explicit location learning-rate group; Cross-Channel location keeps the base rate.

    Extending this group to ``cross.loc.*`` changes both training and saved optimizer groups. The three-seed
    development comparison did not pass the CRPS/Brier gate, so that extension is not a default correction.
    """
    return ("loc_own" in name or "loc_signals" in name or (not legacy and "loc_funding" in name) or "rel_loc" in name
            or name.startswith(("xs.loc", "scale_encoder.loc_", "hybrid_loc."))
            or (not legacy and name.startswith("dir_core."))       # net.dir_core (absent from release nets)
            or (not legacy and name.startswith(("regime_mod.loc_experts.", "regime_mod.dir_lin.")))   # location-only
            or (cross_loc and not legacy and name.startswith("cross.loc.")))     # train.cross_loc_lr_mult


def optimizer_param_groups(net: torch.nn.Module, mode: str, weight_decay: float,
                           lr: float | None = None, loc_lr_mult: float = 1.0, decay_loc: bool = True,
                           *, legacy: bool = False, decay_encoder_readout: bool = False, cross_loc_lr: bool = False,
                           readout_scope: str = "scale_encoder"):
    """What AdamW is built from.  ``"single"`` with every parameter trainable: ``net.parameters()`` (the earlier single
    group, exactly); with frozen parameters: the trainable ones.  ``"structured"``: ``[{decay}, {no decay}]`` over the
    trainable parameters (a group without a member is left out). When ``loc_lr_mult != 1.0``, the legacy location
    parameters identified by ``_is_loc_param`` form groups with the scaled learning rate; ``cross.loc`` is excluded.
    ``legacy`` rebuilds the parameter ordering written by older releases of the trainer."""
    named = list(net.named_parameters())
    trainable = [(n, p) for n, p in named if p.requires_grad]
    if not trainable:
        raise TrainingError("no trainable parameter")
    loc_names = {n for n, _ in trainable if _is_loc_param(n, legacy=legacy, cross_loc=cross_loc_lr)}
    if mode == "single":
        need_loc_lr = not legacy and lr is not None and loc_lr_mult != 1.0
        if (decay_loc and not need_loc_lr) or not loc_names:
            return net.parameters() if len(trainable) == len(named) else [p for _, p in trainable]
        loc_params = [p for n, p in trainable if n in loc_names]
        other_params = [p for n, p in trainable if n not in loc_names]
        loc_wd = float(weight_decay) if decay_loc else 0.0
        groups = []
        if other_params:
            groups.append({"params": other_params, "weight_decay": float(weight_decay), **({"lr": float(lr)} if lr is not None else {})})
        if loc_params:
            mult = loc_lr_mult if lr is not None else 1.0
            groups.append({"params": loc_params, "weight_decay": loc_wd, **({"lr": float(lr * mult)} if lr is not None else {})})
        return groups
    if mode != "structured":
        raise TrainingError(f"train.param_groups must be one of {PARAM_GROUPS}, got {mode!r}")
    nd = set(no_decay_param_names(net, decay_loc=decay_loc, legacy=legacy, decay_encoder_readout=decay_encoder_readout,
                                  readout_scope=readout_scope))
    decay_params = [p for n, p in trainable if n not in nd]
    if lr is not None and loc_lr_mult != 1.0:
        loc_dec = [p for n, p in trainable if n not in nd and n in loc_names]
        other_dec = [p for n, p in trainable if n not in nd and n not in loc_names]
        loc_nd = [p for n, p in trainable if n in nd and n in loc_names]
        other_nd = [p for n, p in trainable if n in nd and n not in loc_names]
        groups = []
        if other_dec:
            groups.append({"params": other_dec, "weight_decay": float(weight_decay), "lr": float(lr)})
        if loc_dec:
            groups.append({"params": loc_dec, "weight_decay": float(weight_decay), "lr": float(lr * loc_lr_mult)})
        if other_nd:
            groups.append({"params": other_nd, "weight_decay": 0.0, "lr": float(lr)})
        if loc_nd:
            groups.append({"params": loc_nd, "weight_decay": 0.0, "lr": float(lr * loc_lr_mult)})
        return [g for g in groups if g["params"]]
    groups = [{"params": decay_params, "weight_decay": float(weight_decay)},
              {"params": [p for n, p in trainable if n in nd], "weight_decay": 0.0}]
    return [g for g in groups if g["params"]]


def anchor_penalty(net: torch.nn.Module, anchor: Mapping[str, torch.Tensor]):
    """``sum_name ||theta_name - anchor_name||^2`` over the anchored tensors that train (frozen ones contribute nothing);
    ``None`` when there is none.  Its gradient with the coefficient ``lambda`` is ``2 * lambda * (theta - anchor)``."""
    return _anchor_penalty_of(_anchor_pairs(net, anchor))


def _anchor_pairs(net: torch.nn.Module, anchor: Mapping[str, torch.Tensor]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The (trainable parameter, anchor on its device and dtype) pairs of :func:`anchor_penalty`, in anchor order.
    Valid while the set of trainable parameters stays fixed (one training stage)."""
    params = dict(net.named_parameters())
    pairs = []
    for name, a in anchor.items():
        p = params[name]
        if p.requires_grad:
            pairs.append((p, a.to(device=p.device, dtype=p.dtype)))
    return pairs


def _anchor_penalty_of(pairs: Sequence[tuple[torch.Tensor, torch.Tensor]]):
    total = None
    for p, a in pairs:
        term = ((p - a) ** 2).sum()
        total = term if total is None else total + term
    return total


def _anchor_from(tensors: Mapping, names: Sequence[str], device) -> dict:
    out = {}
    for n in names:
        t = tensors[n]
        t = t.detach().clone() if torch.is_tensor(t) else torch.from_numpy(np.array(t, copy=True))
        out[n] = t.to(device)
    return out


# ---- checkpoints (F5) ---------------------------------------------------------------------------------------------
def _save_last(obj, path: Path) -> None:
    """``last.pt`` with two generations (used with ``train.ckpt_every_steps > 0`` -- without step
    checkpoints the run directory holds the single ``last.pt`` of before): the new file is written and synced beside the
    old one, the old one becomes ``last.prev.pt``, then the new one takes its name.  At every instant a complete checkpoint
    exists under one of the two names; :func:`load_last_checkpoint` reads the newest readable one."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    _write_synced(obj, tmp)
    if path.exists():
        os.replace(path, path.with_name(LAST_PREV_FILE))
    os.replace(tmp, path)


def load_checkpoint_file(path, *, map_location=None):
    """Every checkpoint read of the training modules: ``security.load_checkpoint`` -- the zip's structure and size are
    bounded before ``torch.load(weights_only=True)`` runs (raises ``security.UnsafeFile`` / torch's own errors)."""
    from .security import load_checkpoint

    return load_checkpoint(path, map_location=map_location)


def read_checkpoint(path, *, map_location=None) -> dict:
    """:func:`load_checkpoint_file` of a checkpoint the run itself wrote (``best.pt``): any refusal or load failure is a
    :class:`CheckpointError` (``LATVORA_CHECKPOINT_INVALID``)."""
    try:
        ck = load_checkpoint_file(path, map_location=map_location)
    except Exception as exc:  # noqa: BLE001 - an oversized / malformed / unreadable file: the typed refusal
        raise CheckpointError(f"{path}: the checkpoint is refused ({type(exc).__name__}: {exc})") from exc
    if not isinstance(ck, dict) or "model" not in ck:
        raise CheckpointError(f"{path}: not a trainer checkpoint")
    return ck


def checkpoint_problem(ck) -> str | None:
    """Why ``ck`` (what ``torch.load`` returned) is not a complete trainer checkpoint, or None: every key of
    :data:`CKPT_REQUIRED_KEYS` and of the state (:data:`CKPT_STATE_KEYS`), a model state of tensors, the RNG streams."""
    if not isinstance(ck, dict):
        return f"not a checkpoint dictionary ({type(ck).__name__})"
    miss = [k for k in CKPT_REQUIRED_KEYS if k not in ck]
    if miss:
        return f"not a trainer checkpoint (missing {miss})"
    st = ck["state"]
    if not isinstance(st, dict) or any(k not in st for k in CKPT_STATE_KEYS):
        return "the checkpoint's state is incomplete"
    if not isinstance(ck["model"], dict) or not ck["model"] or not all(torch.is_tensor(v) for v in ck["model"].values()):
        return "the checkpoint's model state is not a dictionary of tensors"
    rng = ck["rng"]
    if not isinstance(rng, dict) or any(k not in rng for k in ("numpy", "torch", "python", "cuda")):
        return "the checkpoint's generator states are incomplete"
    if (not isinstance(rng["cuda"], (list, tuple))
            or any(not torch.is_tensor(v) or v.dtype != torch.uint8 or v.ndim != 1 or not v.numel()
                   for v in (rng["torch"], *rng["cuda"]))):
        return "the checkpoint's generator states are malformed"
    if "mid" in st:
        mid = st["mid"]
        if not isinstance(mid, dict) or any(k not in mid for k in ("step_in_epoch", "perm_rng", "loss_sum", "n_rows",
                                                                    "n_skipped", "n_no_donor", "wall_s")):
            return "the checkpoint's in-epoch position is incomplete"
    return None


def load_last_checkpoint(out_dir) -> dict:
    """The newest readable generation of the run's ``last.pt`` (``last.pt``, else ``last.prev.pt``).

    A generation that does not load (a torn / truncated file) or is not a complete trainer checkpoint
    (:func:`checkpoint_problem`) is skipped; when no generation is usable, :class:`CheckpointError` (a ``TrainingError``)
    is raised.  Files are loaded with ``weights_only=True``: a file that is not plain tensors and containers is refused."""
    out = Path(out_dir)
    errors = []
    for name in ("last.pt", LAST_PREV_FILE):
        p = out / name
        if not p.exists():
            errors.append(f"{name}: missing")
            continue
        try:
            ck = load_checkpoint_file(p)
        except Exception as exc:  # noqa: BLE001 - a torn file: fall back to the previous generation
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        why = checkpoint_problem(ck)
        if why is not None:
            errors.append(f"{name}: {why}")
            continue
        return ck
    raise CheckpointError(f"resume: no readable checkpoint in {out} ({'; '.join(errors)})")


def newest_checkpoint(out_dir) -> Path | None:
    """The path of the newest loadable, complete checkpoint generation of a run directory (None: there is none)."""
    out = Path(out_dir)
    for name in ("last.pt", LAST_PREV_FILE):
        p = out / name
        if p.is_file():
            try:
                if checkpoint_problem(load_checkpoint_file(p)) is None:
                    return p
            except Exception:  # noqa: BLE001
                continue
    return None


# =================================================================================================
# one neural training = prepare_run -> prepare_fit -> fit_loop -> finalize
# =================================================================================================
class TrainRun:
    """The state one neural training shares between its steps (attributes are set by the step named):

    * :func:`prepare_run`  -- ``cfg chash dev device meta hooks out resume family seal_policy art_schema tcfg split
      train_start train_end sel_start sel_end opts seed rng eval_seed prep data_version loaded_max dcfg lcfg panel
      sealed_used wts t_start``
    * (the anchors ``train_items`` / ``sel_items`` / ``train_items0`` are :class:`AnchorArray` objects, not lists)
    * :func:`prepare_fit`  -- ``ncfg policy train_items sel_items train_items0 anchors_extra net n_params opt sched ema
      state stage anchor init_tensors lineage trainable t_data resume_checkpoint`` and the loop constants
    * :func:`fit_loop`     -- runs the epochs (``state``, ``last.pt`` / ``best.pt``), sets ``train_s``
    * :func:`finalize`     -- calibration, artifact, ``training.json``

    ``rmf.update`` takes its data set-up from :func:`prepare_run` and runs its fit through :func:`train` (warm start), with
    its gate as the ``before_finalize`` hook between ``fit_loop`` and ``finalize`` -- the set-up exists once."""

    # Static annotations of the main attributes (no class values: an attribute that was never set stays absent, so
    # ``getattr(r, name, default)`` keeps working for the optional ones).
    cfg: dict
    chash: str
    dev: torch.device
    device: str
    meta: dict
    hooks: dict
    out: Path
    resume: bool
    family: str
    tcfg: dict
    split: dict
    train_start: int
    train_end: int
    sel_start: int
    sel_end: int
    seed: int
    rng: np.random.Generator
    eval_seed: int
    prep: Prepared | None
    data_version: str
    dcfg: DataConfig
    lcfg: LabelConfig
    panel: PanelSpec
    sealed_used: bool
    t_start: float
    ncfg: object
    train_items: "AnchorArray"
    sel_items: "AnchorArray"
    train_items0: "AnchorArray"
    anchors_extra: dict
    net: Net
    n_params: int
    opt: torch.optim.Optimizer
    sched: object
    ema: "WeightEMA | None"
    state: dict
    stage: str | None
    anchor: dict | None
    init_tensors: dict | None
    t_data: float
    train_s: float


def _open_config(config: Mapping, device: str) -> tuple:
    """``(private config copy, config hash, resolved device)``; the device argument must be the config's."""
    cfg = json.loads(json.dumps(config))                     # private copy
    if "split" in cfg:
        # Direct Python callers may bypass load_config. Validate the time
        # boundary without rewriting legacy config hashes or overrides.
        from .config import SCHEMA_VERSION, validate_config
        validate_config({"schema_version": SCHEMA_VERSION, "split": cfg["split"]})
    t = cfg.get("train", {})
    if t.get("null_direction_flip") or t.get("null_label_shuffle", "off") != "off":
        if t.get("loc_readout", "off") != "off" or t.get("w_mae", 0.) or cfg.get("net", {}).get("family") == "A":
            raise TrainingError("direction null cannot use a true-label readout, path MAE or family A fit")
    if t.get("ternary_direction", "off") != "off" and cfg.get("net", {}).get("family") == "A":
        raise TrainingError("ternary_direction requires a neural model")
    if t.get("ternary_direction") in ("self_lags", "self_gap") and cfg.get("net", {}).get("mode") != "self":
        raise TrainingError("compact direction requires SELF")
    if t.get("ternary_direction") in ("close_position", "price_regime") and t.get("rel_stage") != "joint":
        raise TrainingError("close_position or price_regime requires train.rel_stage='joint' for neural training")
    chash = config_hash(cfg)
    if cfg.get("device", {}).get("name") not in (None, device):
        raise TrainingError(f"device argument {device!r} != config device.name {cfg['device']['name']!r}")
    return cfg, chash, resolve_device(device)


def _fusion_output_init(tcfg: Mapping) -> str:
    value = tcfg.get("fusion_output_init", "zero")
    if value not in ("zero", "native_uniform"):
        raise TrainingError("train.fusion_output_init must be 'zero' or 'native_uniform'")
    return value


def build_net(ncfg: NetConfig, dcfg: DataConfig, cfg: Mapping, dev, *, retain_fusion_output_draw: bool = False) -> Net:
    """The network of a run (the one constructor call training, update scoring and resume share)."""
    if retain_fusion_output_draw and (ncfg.head_shape != "hybrid" or ncfg.mode not in ("self", "relational")
                                     or (ncfg.hybrid_loc and float(ncfg.hybrid_loc_bound) <= 0.0)):
        raise TrainingError("train.fusion_output_init=native_uniform needs a fresh Full Hybrid SELF or REL fit "
                            "with net.hybrid_loc=false (or explicit net.hybrid_loc_bound > 0)")
    budget = cfg.get("budget", {})
    compact = budget.get("compact_hybrid_context", False)
    if not isinstance(compact, bool):
        raise TrainingError("budget.compact_hybrid_context must be a boolean")
    if compact:
        device_type = torch.device(dev).type
        if device_type not in ("cpu", "cuda", "privateuseone"):
            raise TrainingError("budget.compact_hybrid_context supports CPU, CUDA/ROCm and DirectML only; "
                                f"requested device {dev!s} is unsupported (no fallback)")
        if ncfg.head_shape != "hybrid":
            raise TrainingError("budget.compact_hybrid_context requires net.head_shape=hybrid")
    return Net(ncfg, lookback=dcfg.lookback, encode_chunk=int(budget.get("encode_chunk", 4096)),
               compact_hybrid_context=compact,
               # Selection/calibration often repeat the exact same peer window.
               # The helper verifies all four input tensors and never reuses a
               # training/dropout result or carries states across model updates.
               reuse_cpu_eval_peers=torch.device(dev).type == "cpu" and ncfg.head_shape == "hybrid",
               reuse_rocm_eval_peers=(torch.device(dev).type == "cuda" and torch.version.hip is not None
                                      and ncfg.head_shape == "hybrid"),
               retain_fusion_output_draw=retain_fusion_output_draw).to(dev)


PREPARE_MODES = ("memory", "streaming")              # data.prepare_mode
PREPARED_TABLE_DIR = "prepared_table"               # <run>/prepared_table: the streamed run's memory-mapped feature table


def prepare_options(cfg: Mapping) -> dict:
    """``data.prepare_mode`` / ``data.prepare_block_rows`` (a config written before the keys reads as the memory path).
    Neither key is a ``DataConfig`` field and both are left out of the config hash at EVERY value
    (``config.HASH_EXCLUDED_PATHS``): the streamed path gives the memory path's data bit for bit, so the choice can never
    move a config hash, a model id or a checkpoint's identity."""
    d = cfg.get("data") or {}
    mode = str(d.get("prepare_mode", "memory"))
    if mode not in PREPARE_MODES:
        raise TrainingError(f"data.prepare_mode must be one of {PREPARE_MODES}, got {mode!r}")
    br = d.get("prepare_block_rows", 0)
    if isinstance(br, bool) or not isinstance(br, int) or br < 0:
        raise TrainingError(f"data.prepare_block_rows must be an integer >= 0, got {br!r}")
    return {"mode": mode, "block_rows": int(br) or None}


def _streaming_sources(entry: Mapping, fcfg: FeatureConfig, cut_ns: int, *, allow_sealed: bool,
                       seal_policy: SealPolicy) -> list:
    """:func:`panel_sources` of the streamed path: the entry's ``sources`` as ``[{"bar_seconds", "path": StoreDir}]``,
    each directory cut at ``cut_ns`` and seal-checked like the panel's own store (no stream is read here;
    ``bartable.prepare_streaming`` checks the bindings -- duplicate bar sizes, a store without the bound bar size --
    exactly as ``features.source_stores`` does).  ``[]`` when the entry binds none or ``feature.ladder`` is off."""
    from .bartable import StoreDir
    from .features import resolve_source_store

    if not fcfg.ladder or not entry.get("sources"):
        return []
    out = []
    for e in entry["sources"]:
        val = e["path"]
        if val is not None:
            d = resolve_source_store(val)
            check_store_seal(d, cut_ns, allow_sealed=allow_sealed, seal_policy=seal_policy)
            val = StoreDir(d, cut_ns)
        out.append({"bar_seconds": e["bar_seconds"], "path": val})
    return out


def _table_versions(fcfg: FeatureConfig, target, sources: Sequence[Mapping]) -> tuple[str, str]:
    """``(data_version, feature_hash)`` the streamed preparation of these inputs gives (``bartable.prepare_streaming``):
    every store read one stream at a time, nothing prepared."""
    from . import features as FT
    from .bartable import StoreDir

    rv_v = StoreDir(FT.resolve_rv_store(fcfg.rv_store)).data_version if fcfg.rv_store else ""
    f_v = FT.load_funding_table(fcfg.funding_table).version if fcfg.funding_table else ""
    l_v = ({float(e["bar_seconds"]): str(e["path"].data_version) for e in sources if e["path"] is not None}
           if fcfg.ladder else {})
    return str(target.data_version), FT.prepared_feature_hash(fcfg, rv_v, f_v, l_v)


def _prepare_streamed(pe: Mapping, fcfg: FeatureConfig, cut_ns: int, seal_policy: SealPolicy, popt: Mapping,
                      table_dir) -> Prepared:
    """``data.prepare_mode="streaming"`` on a store DIRECTORY: the seal check of :func:`load_store_cut`
    (:func:`check_store_seal`), then ``bartable.prepare_streaming(StoreDir(path, cut), fcfg, sources)`` -- the store is
    read one stream at a time, and with ``table_dir`` the prepared rows go into a memory-mapped table there (without:
    the rows are held in memory, the store still never whole).  The ``Prepared`` is the memory path's bit for bit (same
    rows, ``data_version``, ``feature_hash``; ``bartable``'s contract, tests).

    A ``table_dir`` holding a finished table (``table.json``: a resumed run) is reused only if it is the table these
    inputs give now -- the cut store's ``data_version`` (which identifies the cut) and the ``feature_hash`` (feature config
    + every source version) are recomputed from the stores and compared; a mismatch is refused (``TrainingError``: the run
    was trained on other data).  An unfinished one (no ``table.json``: a crash while it was written) is removed and
    built again."""
    from .bartable import StoreDir, load_prepared, prepare_streaming

    allow = not seal_policy.enforced
    check_store_seal(pe["path"], cut_ns, allow_sealed=allow, seal_policy=seal_policy)
    target = StoreDir(pe["path"], cut_ns)
    sources = _streaming_sources(pe, fcfg, cut_ns, allow_sealed=allow, seal_policy=seal_policy)
    if table_dir is None:
        return prepare_streaming(target, fcfg, sources, block_rows=popt["block_rows"])
    td = Path(table_dir)
    if (td / "table.json").is_file():
        head = json.loads((td / "table.json").read_text(encoding="utf-8"))
        dv, fh = _table_versions(fcfg, target, sources)
        if head.get("data_version") != dv or head.get("feature_hash") != fh or head.get("feature") != fcfg.to_dict():
            raise TrainingError(f"resume: the prepared table {td} was built from other data than the run's store and "
                                f"sources at the cut give now (data_version {head.get('data_version')} vs {dv}, feature_hash "
                                f"{head.get('feature_hash')} vs {fh})")
        return load_prepared(td)
    if td.exists():
        shutil.rmtree(td)                    # an unfinished table (no table.json): built again from the start
    return prepare_streaming(target, fcfg, sources, out_dir=td, block_rows=popt["block_rows"])


def release_table(r: "TrainRun") -> None:
    """Remove a streamed run's prepared table (``<run>/prepared_table``) once nothing reads it: the ``Prepared`` and its
    sampler cache are dropped and garbage is collected first (Windows does not delete a mapped file).  A table that cannot
    be removed is reported by a warning, never by failing the finished training."""
    r._sel_batches_cache = None
    r._ema_eval_net = None
    td = getattr(r, "table_dir", None)
    if td is None:
        return
    r.prep = None
    gc.collect()
    try:
        shutil.rmtree(td)
        r.table_dir = None
    except OSError as exc:
        warnings.warn(f"the prepared table {td} could not be removed ({exc}); it is not needed any more", RuntimeWarning,
                      stacklevel=2)


def _check_prepared_feature_config(prepared: Prepared, config: Mapping) -> None:
    feature_config = FeatureConfig.from_config(config)
    expected = prepared_feature_hash(feature_config, prepared.rv_data_version, prepared.funding_data_version,
                                     prepared.ladder_data_versions)
    if prepared.feature_hash != expected:
        raise TrainingError("prepared data was built with a different feature config than the training run")


def prepare_run(config: Mapping, out_dir, *, device: str, resume: bool = False, meta: Mapping | None = None,
                weights: ProtocolWeights | str | None = None, hooks: Mapping[str, Callable] | None = None,
                prepared: Prepared | None = None, store: Store | None = None, cat_vocab: Mapping | None = None,
                t_start: float | None = None, table_dir=None) -> TrainRun:
    """Step 1 (neural families): config, device, determinism switches and seeds, the data physically truncated at
    ``validation_end``, the panel, the seal guard and the evaluation weights.  Nothing is written and ``out_dir``
    is not touched.  ``cat_vocab`` (``rmf.update``, schema-v2 parent): the category vocabulary the codes are mapped
    through instead of the store's own lists.

    ``data.prepare_mode="streaming"`` (:func:`prepare_options`; the disk path only -- with ``store=`` / ``prepared=`` the
    data are already in memory and the key has no effect): the store is read one stream at a time
    (:func:`_prepare_streamed`); ``table_dir`` (``train`` passes ``<run>/prepared_table``) holds the memory-mapped rows,
    without it the rows are kept in memory and nothing is written."""
    r = TrainRun()
    r.table_dir = None
    r.hooks = dict(hooks or {})
    r.t_start = time.time() if t_start is None else t_start
    r.out = Path(out_dir)
    r.resume = bool(resume)
    r.device = device
    r.cfg, r.chash, r.dev = _open_config(config, device)
    cfg, dev = r.cfg, r.dev
    r.meta = dict(meta or {})
    r.family = cfg["net"]["family"]
    if r.family == "A":
        raise TrainingError("prepare_run serves the neural families (family A: trainer.train)")
    r.seal_policy = seal_policy = SealPolicy.from_config(cfg)     # protocol.seal_policy (rmf.policy); default "research"
    r.art_schema = artifact_schema_of(cfg)                       # artifact.schema; default "v1" (the earlier file)
    r.tcfg = tcfg = cfg["train"]
    r.split = split = cfg["split"]
    panel_entries = cfg["panels"]
    if len(panel_entries) != 1:
        raise TrainingError("pilot trainer supports exactly one panel per run")
    pe = panel_entries[0]
    r.train_start, r.train_end = _time_ns(split, "train_start"), _time_ns(split, "train_end")
    r.sel_start = _time_ns(split, "validation_start")
    r.sel_end = sel_end = _time_ns(split, "validation_end")
    r.opts = training_options(tcfg)

    if tcfg["deterministic"]:
        set_determinism(True, True)
        if dev.type == "cpu":
            torch.set_num_threads(1)
    r.seed = seed = int(tcfg["seed"])
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    r.rng = np.random.default_rng(seed)
    r.eval_seed = seed + 1_000_003

    # ---- data (physically truncated at validation_end) ----------------------------------------------------
    r.t0_data = time.time()
    popt = prepare_options(cfg)
    CTL.poll("prepare")
    if prepared is None and store is None and popt["mode"] == "streaming":
        fcfg_ = FeatureConfig.from_config(cfg)
        prepared_full = _prepare_streamed(pe, fcfg_, sel_end, seal_policy, popt, table_dir)
        if table_dir is not None:
            r.table_dir = Path(table_dir)
    elif prepared is None:
        # the disk load refuses a sealed cut itself; under the "external" seal policy that refusal is switched off
        st = store if store is not None else load_store_cut(pe["path"], sel_end, allow_sealed=not seal_policy.enforced,
                                                            seal_policy=seal_policy)
        fcfg_ = FeatureConfig.from_config(cfg)
        # L35: the finer stores bound by role (panels[].sources), cut and seal-checked like the panel's own store
        prepared_full = prepare(_training_store(st, sel_end), fcfg_, _rv_end_ns=sel_end,
                                sources=panel_sources(pe, fcfg_, sel_end, allow_sealed=not seal_policy.enforced,
                                                      seal_policy=seal_policy))
        del st
    else:
        _check_prepared_feature_config(prepared, cfg)
        prepared_full = prepared
    CTL.poll("prepare")
    r.fixed_vocab = cat_vocab is not None
    if cat_vocab is not None:
        prepared_full = dataclasses.replace(prepared_full, meta=prepared_full.meta.with_vocab(cat_vocab))
    r.data_version = prepared_full.data_version
    r.loaded_max = max_available(prepared_full)              # before the truncation (rmf.update checks its own cut)
    if store is not None and prepared is None:
        r.loaded_max = max((store.asof_latest(s) for s in store.streams if store.data(s).n_rows), default=-1)
    r.prep = prep = truncate_prepared(prepared_full, sel_end)
    del prepared_full
    assert max_available(prep) < sel_end, "truncation failed"
    r.dcfg = DataConfig.from_config(cfg)
    r.lcfg = LabelConfig.from_config(cfg)
    r.panel = panel_from_config(pe, prep)
    # seal guard on every data path (also store= / prepared=), before any feature or anchor is used; measured, not a constant
    r.sealed_used = check_seal(prep, r.panel, sel_end, seal_policy)
    r.wts = load_weights(weights, cfg["calibration"]["weights_version"])
    if isinstance(r.wts, cal_mod.EqualEvalWeights):          # the built-in table learns the panel's grid here; the
        r.wts.bind(r.panel.name, r.dcfg.eval_dh)             # refusals are ``check_weights`` in ``train`` (this step is
    return r                                                 # also used as a pure data set-up, e.g. rmf.adapt)


def mature_query_spans(dcfg: DataConfig) -> tuple[int, ...]:
    """Exit spans for the evaluation cells and the endpoints of the sampled training range."""
    return tuple(sorted({min(dcfg.delays) + dcfg.horizon_min, max(dcfg.delays) + dcfg.horizon_max,
                         *(d + h for d, h in dcfg.eval_dh)}))


def _mature_cohort_anchors(r: TrainRun) -> AnchorArray:
    """Target closes with a usable evaluation grid and mature endpoint labels."""
    cut = r.train_end
    if r.cohort_anchor_version < 2:
        dh = max(max(r.dcfg.delays) + r.dcfg.horizon_max, max(d + h for d, h in r.dcfg.eval_dh))
        spans = (dh,)
        cut -= round(dh * r.panel.bar_seconds * 1e9)
        if cut <= r.train_start:
            raise TrainingError("synchronized budget: split is shorter than the largest delay and horizon")
    else:
        spans = mature_query_spans(r.dcfg)
    pool = anchor_arrays(r.prep, r.panel, r.train_start, cut, r.dcfg, stride=1, mode="target_close")
    keep = np.zeros(len(pool), dtype=bool)
    if r.cohort_anchor_version == 0:
        # Checkpoints written before stream grouping was corrected replay their original rows.
        order = None
        offsets = np.searchsorted(pool.sidx, np.arange(len(pool.sids) + 1))
    else:
        order = np.argsort(pool.sidx, kind="stable")
        offsets = np.r_[0, np.bincount(pool.sidx, minlength=len(pool.sids)).cumsum()]
    for sid, lo, hi in zip(pool.sids, offsets[:-1], offsets[1:]):
        if lo != hi:
            rows = slice(lo, hi) if order is None else order[lo:hi]
            keep[rows] = mature_label_mask(r.prep.streams[sid], pool.k[rows], spans, r.lcfg, r.train_end)
    pool = pool.subset(np.flatnonzero(keep))
    return pool.dedupe_bars() if r.policy["dedupe"] else pool


def _cohort_rotation(items: AnchorArray, cap: int, phases: int, epoch: int, *,
                     version: int = COHORT_ANCHOR_VERSION) -> AnchorArray:
    """Fixed row budget, spread across past market times rather than individual rows.

    On aligned panels an entire cross-section is selected per time stratum.
    With gaps, fill budget slack from remaining anchors by the existing
    deterministic hash; preserve original row order for seeded batching.
    """
    if len(items) <= cap:
        return items
    _, group, counts = np.unique(items.asof, return_inverse=True, return_counts=True)
    available = np.arange(len(counts))
    n_streams = len(items.sids)
    full = available[counts == n_streams]
    # Use complete cohorts when there are enough to populate all phases.
    # Otherwise include incomplete cohorts so sparse histories still contribute.
    if full.size >= math.ceil(cap / n_streams) * phases:
        available = full
        n_groups = math.ceil(cap / n_streams)
    else:
        n_groups = max(1, cap * len(counts) // len(items))
    phase = epoch % phases
    if version < 2:
        if phase == 0:
            frac = .5
        else:
            edge = ((phase + 1) // 2) / (2 * phases)
            frac = edge if phase % 2 else 1. - edge
        positions = np.floor((np.arange(n_groups) + frac) * len(available) / n_groups).astype(np.int64)
    else:
        # A coprime stride visits all rank buckets and spreads the first epochs across each stratum.
        step = max(1, phases * 5 // 8)
        while math.gcd(step, phases) != 1:
            step -= 1
        rank = (phases // 2 + phase * step) % phases
        edges = (np.arange(n_groups + 1, dtype=np.int64) * len(available)) // n_groups
        widths = np.diff(edges)
        if (2 * rank + 1) * int(widths.max()) <= np.iinfo(np.int64).max and 2 * phases <= np.iinfo(np.int64).max:
            offset = ((2 * rank + 1) * widths) // (2 * phases)
        else:
            offset = np.fromiter(((2 * rank + 1) * int(width) // (2 * phases) for width in widths),
                                 dtype=np.int64, count=n_groups)
        positions = edges[:-1] + offset
    chosen = np.zeros(len(counts), dtype=bool)
    chosen[available[positions]] = True
    keep = np.flatnonzero(chosen[group])
    if len(keep) != cap:
        keys = anchor_hashes(items)
        if len(keep) > cap:
            keep = keep[np.argsort(keys[keep], kind="stable")[:cap]]
        else:
            remaining = np.flatnonzero(~chosen[group])
            extra = remaining[np.argsort(keys[remaining], kind="stable")[:cap - len(keep)]]
            keep = np.concatenate((keep, extra))
        keep.sort()
    return items.subset(keep)


def _targets_without_training_exits(r: TrainRun) -> frozenset[str]:
    """Targets with observed issue bars but no possible published exit in the training slice."""
    if r.dcfg.horizon_sampling == "grid_mix" and r.dcfg.horizons_per_step == 1:
        shortest = min(d + h for d, h in r.dcfg.eval_dh)  # every slot is an evaluation cell
    else:
        shortest = min(r.dcfg.delays) + r.dcfg.horizon_min
    unsupported = []
    for sid in r.panel.target_streams:
        if sid not in r.prep.streams:
            raise ValueError(f"target stream {sid!r} is not in the prepared data")
        stream = r.prep.streams[sid]
        lo, end = map(int, np.searchsorted(stream.available, (r.train_start, r.train_end), side="left"))
        # The exit of any longer horizon is published no earlier. A return
        # at exactly train_end is purged even if that bar exists in Prepared.
        last = end - shortest
        if last > lo and (stream.obs[last - 1] or stream.obs[lo:last].any()):
            continue
        if stream.obs[lo:end].any():
            unsupported.append(sid)
    return frozenset(unsupported)


def _train_items_for(r: TrainRun, epoch: int) -> AnchorArray:
    """:func:`_train_items_all` without the cold-start anchors of ``train.cold_start_bars`` (opt-in, default 0): an
    anchor whose target stream has fewer than that many earlier OBSERVED bars has an unsettled EWMA / HAR state (the prefix
    diagnostic's vol-floor rows), so it is left out of the gradient, never out of selection or calibration."""
    items = _train_items_all(r, epoch)
    n = int((r.cfg.get("train") or {}).get("cold_start_bars", 0))
    if n > 0 and len(items):
        # earlier OBSERVED bars of the target stream (a missing or warm-up bar is no history), cached per stream
        cache = getattr(r, "_cold_obs", None)
        if cache is None:
            cache = r._cold_obs = {}
        seen = np.empty(len(items), dtype=np.int64)
        for code, sid in enumerate(items.sids):
            m = items.sidx == code
            if not m.any():
                continue
            if sid not in cache:
                streams = getattr(getattr(r, "prep", None), "streams", None)
                ps = streams.get(sid) if hasattr(streams, "get") else None
                obs = getattr(ps, "obs", None)
                cache[sid] = None if obs is None else np.concatenate([[0], np.cumsum(np.asarray(obs, dtype=np.int64))])
            seen[m] = items.k[m] if cache[sid] is None else cache[sid][items.k[m]]   # no obs mask: the bar index
        keep = np.flatnonzero(seen >= n)
        if keep.size < len(items):
            items = items.subset(keep)
    return items


def _train_items_all(r: TrainRun, epoch: int) -> AnchorArray:
    """The training anchors of ``epoch``: fixed (the same list every epoch; the earlier contract) or, with
    ``train.anchor_phase="rotate"``, rebuilt from the epoch number alone (deterministic, so resume reproduces it);
    ``train.dedupe_bars`` keeps one anchor per (stream, bar)."""
    # Cache the immutable eligible pool and ordering for fixed-cap rotation.
    # On resume both are reconstructed from the same split and data snapshot.
    if getattr(r, "epoch_cap_pool", None) is not None:
        pool, order = r.epoch_cap_pool, r.epoch_cap_order
        r.raw_len[epoch] = r.raw_len[0]
        cap = r.policy["cap"]
        _keep_rank_pool(r, pool)
        return pool if len(pool) <= cap else pool.subset(_cyclic_anchor_indices(order, cap, epoch))
    if r.policy["phase"] == "rotate_sync" and r.policy["cap"]:
        phase = epoch % r.policy["stride"]
        if phase not in r.cohort_phases:
            if r.cohort_anchors is None:
                r.cohort_anchors = _mature_cohort_anchors(r)
            pool = r.cohort_anchors
            r.before_cap = len(pool)
            r.cohort_phases[phase] = _cohort_rotation(pool, r.policy["cap"], r.policy["stride"], phase,
                                                     version=r.cohort_anchor_version)
        r.raw_len[epoch] = r.before_cap
        _keep_rank_pool(r, r.cohort_anchors if r.cohort_anchors is not None else r.cohort_phases[phase])
        return r.cohort_phases[phase]
    if r.explicit_items is not None:
        items = r.explicit_items
    else:
        phase_fn = rotate_sync_offsets if r.policy["phase"] == "rotate_sync" else rotate_offsets
        offs = phase_fn(r.panel.target_streams, epoch, r.policy["stride"]) if r.policy["rotate"] else None
        items = anchor_arrays(r.prep, r.panel, r.train_start, r.train_end, r.dcfg, stride=r.train_stride, offsets=offs)
    r.raw_len[epoch] = len(items)
    unsupported = getattr(r, "targets_without_exits", ())
    if unsupported and len(items):
        allowed = np.array([sid not in unsupported for sid in items.sids])[items.sidx]
        if allowed.any() and not allowed.all():
            items = items.subset(allowed)
    items = items.dedupe_bars() if r.policy["dedupe"] else items
    _keep_rank_pool(r, items)
    if r.policy.get("cap", 0):
        r.before_cap = len(items)
        cap = r.policy["cap"]
        mode = r.policy.get("cap_mode", "hash")
        if mode == "epoch_disjoint":
            r.epoch_cap_pool = items
            r.epoch_cap_order = (np.argsort(anchor_hashes(items), kind="stable")
                                 if len(items) > cap else None)
            if r.epoch_cap_order is not None:
                items = items.subset(_cyclic_anchor_indices(r.epoch_cap_order, cap, epoch))
        else:
            thinning = thin_items_day_balanced if mode == "day_balanced" else thin_items
            reserve = (lambda pool, keep: _reserve_rank_anchor(r, pool, keep)
                       ) if getattr(r, "rank_anchor_version", 0) else None
            items = thinning(items, cap, reserve=reserve)
    return items


def _keep_rank_pool(r: TrainRun, pool: AnchorArray) -> None:
    """With ``train.w_rank > 0``: keep the epoch's anchor pool BEFORE the row cap.  A pairless epoch is refused only when
    this pool can form a rank pair (the cap removed it: ``train.rank_batch_repair`` restores one); a pool that can never
    form one (one instrument, no calendar metadata) trains with the term marked inapplicable."""
    if float(r.tcfg.get("w_rank", 0.0)) > 0.0:
        r.rank_pool = pool


def _probe_steps(steps: int, fraction: float, *, legacy: bool = False) -> set[int]:
    """First batch at or after each validation fraction, excluding the epoch end."""
    if steps <= 1 or fraction >= 1:
        return set()
    if not 0 < fraction < 1:
        raise ValueError("eval_every_fraction must be in (0, 1]")
    if fraction * steps < 0.5:
        return set(range(1, steps))   # even the old clock visits every batch, without O(1/fraction) work
    if legacy:
        return {math.ceil(k * fraction * steps) for k in range(1, math.ceil(1 / fraction))} - {0, steps}
    # Interpret the configured decimal exactly. ceil(3 * .1 * 10) used to skip step 3.
    from fractions import Fraction
    ratio = Fraction(str(fraction))
    n, d = ratio.numerator * steps, ratio.denominator
    if n <= d:
        return set(range(1, steps))
    return {(k * n + d - 1) // d for k in range(1, (d - 1) // ratio.numerator + 1)} - {steps}


def _stage_steps(r: TrainRun, first_epoch: int, n_epochs: int) -> int:
    """Optimizer steps of the epochs ``[first_epoch, first_epoch + n_epochs)`` (the horizon of the stage's schedule)."""
    # train.accum_steps = A: one update per A batches and one at the epoch end -> ceil(batches / A) per epoch
    acc = max(1, int((getattr(r, "tcfg", None) or {}).get("accum_steps", 1)))
    if r.phase_lens is None:
        return n_epochs * int(math.ceil(int(math.ceil(len(r.train_items0) / r.bsz)) / acc))
    # the epoch list depends on epoch % stride only (rotate_offsets)
    return sum(int(math.ceil(int(math.ceil(r.phase_lens[e % len(r.phase_lens)] / r.bsz)) / acc))
               for e in range(first_epoch, first_epoch + n_epochs))


def _effective_schedule(tcfg, warmup, epoch_steps, *, temporal=None):
    """Guard long warmups unless a wide daily panel repeatedly exposes very few issue dates.

    The optional exception is training-only and leaves the entire first pass intact.
    It needs a completed warmup and at least one update per date after accounting
    for gradient accumulation. Explicit replay and capped runs keep their policy.
    """
    schedule = tcfg.get("lr_schedule", "cosine")
    if (schedule == "exposure_cosine" and tcfg.get("exposure_warmup_guard", False)
            and 0 < epoch_steps <= 2 * warmup):
        if (tcfg.get("sparse_day_backoff", False) and temporal
                and temporal["concentrated_daily_issues"] and temporal["anchor_phase"] == "rotate_sync"
                and not temporal["anchor_cap"] and warmup < epoch_steps
                and epoch_steps > temporal["first_epoch"]["unique_issue_days"]):
            return schedule
        return "cosine"
    return schedule


def _direction_scheduler(r, first_epoch, steps):
    """Start Stage 2 at its requested peak LR and decay over its own optimizer updates."""
    rate = float(r.tcfg["dir_stage_lr"]) or 0.25 * float(r.tcfg["lr"])
    if str(r.tcfg.get("dir_stage_lr_policy", "uniform")) == "proportional":
        # R10-P0-02: scale each group's JOINT peak (location 0.12x, scale readout, repeated-time / cohort factors
        # already inside) by one ratio, instead of flattening every group to the same rate
        peaks = getattr(r, "joint_group_peaks", None)
        if peaks is None or len(peaks) != len(r.opt.param_groups):
            raise TrainingError("dir_stage_lr_policy=proportional: joint group peaks are missing or do not match")
        ratio = rate / float(r.tcfg["lr"])
        for group, pk in zip(r.opt.param_groups, peaks):
            group["lr"] = group["initial_lr"] = pk * ratio
    else:
        for group in r.opt.param_groups:
            group["lr"] = group["initial_lr"] = rate
    schedule = r.tcfg.get("lr_schedule", "cosine")
    fn = _lr_lambda(0, steps, schedule, r.tcfg.get("wsd_stable_frac", 0.3),
                    epoch_steps=_stage_steps(r, first_epoch, 1) if schedule == "exposure_cosine" else None)
    patience = int(r.tcfg.get("plateau_lr_patience", 0))
    sched = (ValidationCosineLR(r.opt, fn, patience=patience, factor=r.tcfg.get("plateau_lr_factor", 0.5))
             if patience else torch.optim.lr_scheduler.LambdaLR(r.opt, fn))
    # LambdaLR does not serialize its closure. Persist its horizon for exact resume.
    sched.direction_stage = (first_epoch, steps)
    return sched


def repeated_time_lr_factor(asof) -> float:
    """Conservative initial step scaling for simultaneous cross-sectional anchors."""
    times = np.asarray(asof)
    if not len(times):
        return 1.0
    return max(0.25, math.sqrt(np.unique(times).size / len(times)))


def _configure_stage(r: TrainRun, stage: str | None, first_epoch: int = 0, *, legacy_optimizer: bool = False) -> None:
    """Trainable set, optimizer, schedule and EMA shadow of a stage (``None`` = the unstaged training: every parameter,
    ``train.lr``, ``train.max_epochs`` -- the earlier set-up exactly).  Stage ``"A"``: the explicit core only,
    ``train.stage_a_lr``, ``train.stage_a_epochs``.  Stage ``"B"``: as unstaged, from epoch ``first_epoch``.
    ``trainable="core"`` (``update.trainable``) restricts the unstaged / stage-B set to the explicit blocks."""
    tcfg = r.tcfg
    if stage == "A":
        names = set(r.core_names)
    elif r.trainable == "core":
        names = set(r.explicit_names)
    elif r.trainable != "all":               # "rel" / "new" (TRAINABLE_WARM; rmf.adapt, update.grow)
        names = set(r.trainable_names)
    else:
        names = None
    for n, p in r.net.named_parameters():
        p.requires_grad_(names is None or n in names)
    lr = float(tcfg["lr"])
    n_epochs = r.max_epochs
    if stage == "A":
        lr = r.opts["stage_a_lr"] or lr
        n_epochs = r.opts["stage_a_epochs"]
    cohort_ref = float(tcfg.get("cohort_lr_ref", 0.0))
    r.cohort_lr = None
    if cohort_ref > 0.0 and stage != "A":
        cohort = anchor_asof_cohort_size(r.train_items0)
        lr_mult = math.sqrt(cohort_ref / cohort) if cohort > cohort_ref else 1.0
        lr = lr * lr_mult
        r.cohort_lr = {"cohort": cohort, "ref": cohort_ref, "lr_mult": lr_mult}
    if tcfg.get("repeated_time_lr", False):
        lr *= repeated_time_lr_factor(r.train_items0.asof)
    r.stage = stage
    r.stage_end = first_epoch + n_epochs                     # exclusive: the stage runs the epochs [first_epoch, stage_end)
    loc_lr_mult = float(tcfg.get("loc_lr_mult", 1.0))
    decay_loc = bool(tcfg.get("decay_loc", True))
    optimizer_type = DirectMLAdamW if r.dev.type == "privateuseone" else fit_optimizer(torch.optim.AdamW)
    opt_groups = optimizer_param_groups(r.net, r.opts["param_groups"], float(tcfg["weight_decay"]),
                                        lr=lr, loc_lr_mult=loc_lr_mult, decay_loc=decay_loc, legacy=legacy_optimizer,
                                        decay_encoder_readout=bool(tcfg.get("decay_encoder_readout", False)),
                                        cross_loc_lr=bool(tcfg.get("cross_loc_lr_mult", False)),
                                        readout_scope=str(tcfg.get("scale_readout_scope", "scale_encoder")))
    readout_mult = float(tcfg.get("scale_readout_lr_mult", 1.0))
    if readout_mult != 1.0:
        opt_groups = split_lr_group(opt_groups, r.net, readout_names(
            r.net, SCALE_READOUTS, str(tcfg.get("scale_readout_scope", "scale_encoder"))), readout_mult, lr)
    sb_mult = float(tcfg.get("scale_branch_lr_mult", 1.0))
    if sb_mult != 1.0:
        # train.scale_branch_lr_mult: the whole f_sigma scale branch (MLP, skip, class / slot terms, HAR) at mult x LR. On
        # the 1h REL short test its epoch-1 -> 2 update carried ~70 % of the selection-score jump (layer transplant,
        # )
        sb_names = [n for n, _ in r.net.named_parameters() if n.startswith("scale_branch.")]
        if sb_names:
            opt_groups = split_lr_group(opt_groups, r.net, sb_names, sb_mult, lr)
    shape_mult = float(tcfg.get("shape_lr_mult", 1.0))
    if shape_mult != 1.0:
        # train.shape_lr_mult (opt-in): the mixture-shape head (component logits / means / widths) and the
        # hybrid shape residual at mult x LR
        sh_names = [n for n, _ in r.net.named_parameters() if n.startswith(SHAPE_LR_PREFIXES)]
        if not sh_names:
            raise TrainingError("train.shape_lr_mult: the network has no mixture-shape parameter")
        opt_groups = split_lr_group(opt_groups, r.net, sh_names, shape_mult, lr)
    v2_core = (getattr(r.net, "dir_core", None) is not None and stage != "A"
               and (float(tcfg.get("dir_core_cool_epochs", 0.0)) > 0.0 or float(tcfg.get("dir_core_wd", 0.0)) > 0.0
                    or str(tcfg.get("dir_core_tsga", "off")) != "off"))
    if v2_core:
        # FLSDA-v2: the direction core in groups of its own (tagged; the ATJA cosine / Post-TSGA act on them)
        core_n = [n for n, _ in r.net.named_parameters() if n.startswith("dir_core.")]
        opt_groups = split_lr_group(opt_groups, r.net, core_n, 1.0, lr)
        core_ids = {id(p) for n, p in r.net.named_parameters() if n.startswith("dir_core.")}
        core_wd_ = float(tcfg.get("dir_core_wd", 0.0))
        tsga_ = str(tcfg.get("dir_core_tsga", "off")) != "off"
        for g in opt_groups:
            if g["params"] and all(id(p) in core_ids for p in g["params"]):
                g["dir_core_group"] = True
                if core_wd_ > 0.0:
                    g["weight_decay"] = 0.0 if tsga_ else core_wd_   # Post-TSGA applies its own gated shrinkage
    if getattr(r, "lora", None) is not None:  # LoRA: the wrapped weights are frozen, their deltas are trained
        r.lora.freeze_base()
        frozen = {id(m.weight) for _, m, _, _ in r.lora.mods}
        opt_groups = list(opt_groups)              # param_groups="single" gives bare parameters: one group
        if opt_groups and not isinstance(opt_groups[0], dict):
            opt_groups = [{"params": opt_groups}]
        opt_groups = [dict(g, params=[p for p in g["params"] if id(p) not in frozen]) for g in opt_groups]
        opt_groups = [g for g in opt_groups if g["params"]]
        opt_groups.append({"params": r.lora.params(), "lr": lr, "weight_decay": 0.0})
    r.legacy_optimizer = legacy_optimizer
    opt_kw = {"lr": lr, "weight_decay": float(tcfg["weight_decay"])}
    r.dir_uw = None
    joint_uw = bool(tcfg.get("dir_uw_joint", False))
    if joint_uw or bool(tcfg.get("dir_uncertainty_weighting", False)) and (
            float(tcfg.get("w_cosdir", 0.0)) > 0.0 or float(tcfg.get("w_gmadl", 0.0)) > 0.0
            or float(tcfg.get("w_grpo_dir", 0.0)) > 0.0):
        # train.dir_uncertainty_weighting: learnable log-variance s of the direction losses (no weight decay)
        r.dir_uw = torch.nn.Parameter(torch.zeros(4 if joint_uw else 3, device=r.dev, dtype=torch.float32))
        opt_groups = list(opt_groups)
        if opt_groups and not isinstance(opt_groups[0], dict):
            opt_groups = [{"params": opt_groups}]
        opt_groups.append({"params": [r.dir_uw], "lr": lr, "weight_decay": 0.0})
    if str(tcfg.get("optimizer", "adamw")) == "muon_hybrid":
        # train.optimizer="muon_hybrid" (rmf.optim_muon): Newton-Schulz orthogonalised momentum on hidden 2-D weights,
        # AdamW on the rest; one LR schedule (the Muon step is RMS-matched to AdamW)
        from .optim_muon import MuonHybrid, split_muon_groups
        r.opt = MuonHybrid(split_muon_groups(opt_groups, r.net, int(tcfg.get("muon_min_dim", 16)),
                                             exclude=tuple(explicit_param_names(r.net))),
                           momentum=float(tcfg.get("muon_momentum", 0.95)),
                           ns_steps=int(tcfg.get("muon_ns_steps", 5)),
                           variant=str(tcfg.get("muon_variant", "muon")), **opt_kw)
    elif r.dev.type == "cuda" and not bool(tcfg.get("deterministic", False)):
        try:
            r.opt = optimizer_type(opt_groups, fused=True, **opt_kw)
        except (TypeError, RuntimeError):
            r.opt = optimizer_type(opt_groups, **opt_kw)
    elif r.dev.type == "cpu" and not bool(tcfg.get("deterministic", False)):
        try:
            r.opt = optimizer_type(opt_groups, foreach=True, **opt_kw)
        except (TypeError, RuntimeError):
            r.opt = optimizer_type(opt_groups, **opt_kw)
    else:
        r.opt = optimizer_type(opt_groups, **opt_kw)
    if r.dir_uw is not None:                 # named outside the module tree (checkpoint optimizer names)
        r.opt.aux_named_params = [("aux:dir_uw_s", r.dir_uw)]
    r.joint_group_peaks = [float(g["lr"]) for g in r.opt.param_groups]   # R10-P0-02: immutable per-group peaks
    warmup = int(tcfg["warmup_steps"])
    warmup_frac = float(tcfg.get("warmup_epoch_fraction", 0.0))
    if warmup_frac > 0.0 and stage != "A":
        # train.warmup_epoch_fraction: the warm-up spans at least that fraction of the stage's first epoch
        warmup = max(warmup, int(round(warmup_frac * _stage_steps(r, first_epoch, 1))))
    total_steps = _stage_steps(r, first_epoch, n_epochs)
    epoch_steps = _stage_steps(r, first_epoch, 1)
    limit = float(tcfg.get("warmup_max_fraction", 0.))
    requested = warmup
    if limit > 0.:
        warmup = min(warmup, int(total_steps * limit))
    r.warmup_steps_eff = warmup
    temporal = None
    if (tcfg.get("sparse_day_backoff", False) and stage is None and r.ncfg.mode == "self"
            and r.explicit_items is None):
        temporal = r.anchors_extra.get("temporal_learning")
    schedule = _effective_schedule(tcfg, warmup, epoch_steps, temporal=temporal)
    r.lr_budget = dict(schedule=tcfg.get("lr_schedule", "cosine"), effective_schedule=schedule,
                       planned_updates=total_steps, first_epoch_updates=epoch_steps,
                       requested_warmup=requested, effective_warmup=warmup,
                       warmup_only=bool(total_steps and warmup >= total_steps))
    lr_fn = _lr_lambda(warmup, total_steps, schedule, float(tcfg.get("wsd_stable_frac", 0.3)),
                       epoch_steps=epoch_steps)
    plateau = int(tcfg.get("plateau_lr_patience", 0))
    r.sched = (ValidationCosineLR(r.opt, lr_fn, patience=plateau,
                                factor=float(tcfg.get("plateau_lr_factor", 0.5)))
               if plateau else torch.optim.lr_scheduler.LambdaLR(r.opt, lr_fn))
    ema_hl = float(tcfg.get("ema_half_life_epochs", 0.0))
    if ema_hl > 0.0:
        # train.ema_half_life_epochs: the same averaging in epochs at every bar size (a fixed per-step decay is about a
        # third of a daily epoch and under 1% of a 1m epoch); clamped to [0.98, 0.9995]
        n_steps = max(1, int(_stage_steps(r, first_epoch, 1)))
        r.ema_decay = min(0.9995, max(0.98, 0.5 ** (1.0 / (ema_hl * n_steps))))
    # LoRA trains tensors outside the network's parameters: the EMA averages the MERGED weights W + s B A of the
    # wrapped Linears (``update(net, extra=lora.merged_weights())``) and is evaluated with the LoRA hooks off
    r.ema = WeightEMA(r.net, r.ema_decay) if r.ema_decay > 0.0 else None


def _selection_prefix(items, end, train):
    """Share the purged epoch-selection prefix with warm-start and fine-tuning checks."""
    k = int(train.get("selection_forward_blocks", 0))
    if k < 2 or not len(items):
        return items, end, None
    if isinstance(items, list):
        span = np.asarray([row[2] for row in items], dtype=np.int64)
    else:
        span = items.asof
    cut = int(np.quantile(span, (k - 1) / k, method="lower"))
    head, tail = np.flatnonzero(span < cut), np.flatnonzero(span >= cut)
    if not len(head) or not len(tail):
        raise _EmptyTrainingFold("selection_forward_blocks: empty epoch-selection or forward block")
    if isinstance(items, list):
        return [items[i] for i in head], cut, [items[i] for i in tail]
    return items.subset(head), cut, items.subset(tail)


def _parent_digest(tensors, parent_id):
    """Bind the warm-start reference (including EWC) without keeping a second copy."""
    if tensors is None:
        return None
    digest = hashlib.sha256(json.dumps(parent_id).encode())
    for name, value in sorted(tensors.items()):
        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
        a = np.ascontiguousarray(value)
        digest.update(json.dumps([name, a.dtype.str, a.shape]).encode())
        digest.update(a.view(np.uint8).reshape(-1))
    return digest.hexdigest()


def _needs_cohorts(tcfg):
    return (any(tcfg.get(k, 0.) > 0 for k in ("w_rank", "w_lambdarank_ic", "w_grpo_dir", "w_listnet"))
            or (tcfg.get("w_cosdir", 0.) > 0 and tcfg.get("cosdir_mode", "cross_section") != "horizon")
            or (tcfg.get("w_gmadl", 0.) > 0 and tcfg.get("gmadl_demean", False))
            or (tcfg.get("w_ic", 0.) > 0 and tcfg.get("ic_cross_section", False)))


def _training_vocab(prep, panel, mode, end):
    """Do not allocate or renumber embeddings from validation-only assets or metadata."""
    # The REL schema covers every known market in the training store,
    # including eligible peers not selected for this particular panel.
    streams = panel.target_streams if mode == "self" else prep.streams
    visible = {split_stream_id(sid)[0] for sid in streams if sid in prep.streams
               and len(prep.streams[sid].available) and prep.streams[sid].available[0] < end}
    known = {f: set() for f in CATEGORY_FIELDS}
    for row in prep.meta.to_records():
        if row["instrument_id"] in visible and max(row["available_at_ns"], row["effective_from_ns"]) < end:
            for f in known:
                known[f].add(row[f])
    vocab = prep.meta.vocab
    fitted = {f: [v for v in values if v in known[f]] for f, values in vocab.items()}
    return prep if fitted == vocab else dataclasses.replace(prep, meta=prep.meta.with_vocab(fitted))


def prepare_fit(r: TrainRun, *, init_tensors: Mapping | None = None, train_items: Sequence[tuple] | None = None,
                lineage: Mapping | None = None, trainable: str = "all") -> TrainRun:
    """Step 2: network config, training / selection anchors, the network (warm-started from ``init_tensors``), the
    stage's optimizer, schedule and EMA.  In memory only: nothing is written (``fit_loop`` opens the run directory).
    ``trainable`` (``update.trainable``): ``"all"`` or ``"core"`` (the explicit blocks only; every other tensor stays
    byte-equal)."""
    cfg, tcfg, dcfg, prep, panel, dev, hooks = r.cfg, r.tcfg, r.dcfg, r.prep, r.panel, r.dev, r.hooks
    if trainable not in TRAINABLE_WARM:
        raise TrainingError(f"trainable must be one of {TRAINABLE_WARM}, got {trainable!r}")
    if trainable != "all" and int(tcfg.get("lora_rank", 0)) > 0:
        raise TrainingError("lora_rank applies to every Linear and cannot preserve a restricted trainable set")
    r.init_tensors, r.lineage, r.lin, r.trainable = init_tensors, lineage, dict(lineage or {}), trainable
    r.ncfg = ncfg = net_config_from(cfg["net"], prep.meta, n_features=prep.n_features, n_q=prep.n_q,     # pure (no random draw)
                                    slot_season=prep.slot_season, funding_state=prep.funding_state)
    # Freeze the same confirmed prefix for training, cached validation and resume checks.
    if ncfg.external_families:
        feed = _ensure_ext_feed(r)
        rows = [(sid, feed.digest_at(sid, r.sel_end - 1)) for sid in sorted(panel.target_streams)
                if sid in prep.streams and len(prep.streams[sid].available)] if feed else None
        r.external_version = short_hash(rows, 64) if feed else "EXTERNAL_MISSING"
    r.parent_digest = _parent_digest(init_tensors, r.lin.get("parent_model_id"))
    r.resume_checkpoint = _check_resume_checkpoint(r) if r.resume else None
    # Warm starts and legacy checkpoints keep their original code space.
    fresh = r.art_schema == "v2" and init_tensors is None and not lineage and not r.fixed_vocab
    r.training_vocab = fresh if not r.resume else r.resume_checkpoint.get("training_vocab", False)
    if type(r.training_vocab) is not bool or (r.training_vocab and not fresh):
        raise CheckpointError("resume: incompatible training vocabulary policy")
    if r.training_vocab:
        fitted = _training_vocab(prep, panel, ncfg.mode, r.train_end)
        if fitted is not prep:
            r.prep = prep = fitted
            r.ncfg = ncfg = net_config_from(cfg["net"], prep.meta, n_features=prep.n_features, n_q=prep.n_q,
                                           slot_season=prep.slot_season, funding_state=prep.funding_state)
    # A resumed fit must retain the objective that produced its optimizer moments.
    r.aux_direction_version = 0
    if any(tcfg.get(k, 0.) > 0. for k in ("w_cost_brier", "w_grpo_dir", "w_gmadl")):
        if not r.resume:
            r.aux_direction_version = 1
        else:
            ck = r.resume_checkpoint
            # The first release with filtered cohorts also introduced the
            # training_vocab marker and rank_maturity_version=3.
            prior = int(ck.get("training_vocab") is True or ck.get("rank_maturity_version") == 3
                        or ck.get("direction_null_version") == 1)
            v = ck.get("aux_direction_version", prior)
            if type(v) is not int or v not in (0, 1):
                raise CheckpointError("resume: unsupported auxiliary direction loss version")
            r.aux_direction_version = v
    r.direction_null_version = 0
    if tcfg.get("null_direction_flip") or tcfg.get("null_label_shuffle", "off") != "off":
        version = 1 if r.resume_checkpoint is None else r.resume_checkpoint.get("direction_null_version", 0)
        if type(version) is not int or version not in (0, 1):
            raise CheckpointError("resume: unsupported direction_null_version")
        r.direction_null_version = version
    r.joint_uw_version = 0
    if tcfg.get("dir_uw_joint", False):
        version = 1 if r.resume_checkpoint is None else r.resume_checkpoint.get("joint_uw_version", 0)
        if type(version) is not int or version not in (0, 1):
            raise CheckpointError("resume: unsupported joint_uw_version in checkpoint")
        r.joint_uw_version = version
    # Event anchors are selected on the original panel. Once the issue times
    # are fixed, unused peer slots must not advance the target query generator.
    isolated = r.ncfg.mode == "self"
    if r.resume_checkpoint is not None:
        checkpoint = r.resume_checkpoint
        isolated = checkpoint.get("isolated_self_batches", checkpoint.get("isolated_self_close", False))
        if type(isolated) is not bool or (isolated and r.ncfg.mode != "self"):
            raise CheckpointError("resume: invalid SELF batch isolation in checkpoint")
        if isolated and "isolated_self_batches" not in checkpoint and r.dcfg.anchor_mode != "target_close":
            raise CheckpointError("resume: isolated_self_close requires target-close anchors")
    r.isolated_self_batches = isolated
    r.causal_peer_context = (r.resume_checkpoint.get("causal_peer_context", False) if r.resume
                             else ncfg.mode != "self")
    if type(r.causal_peer_context) is not bool:
        raise CheckpointError("resume: invalid peer context policy")
    r.scheduler_counts_updates = (True if r.resume_checkpoint is None else
                                  r.resume_checkpoint.get("scheduler_counts_updates", False))
    if type(r.scheduler_counts_updates) is not bool:
        raise CheckpointError("resume: invalid scheduler_counts_updates in checkpoint")
    # Old runs keep their original probe rounding and planned (maximum) stage A length.
    r.epoch_plan_version = 1 if r.resume_checkpoint is None else r.resume_checkpoint.get("epoch_plan_version", 0)
    if type(r.epoch_plan_version) is not int or r.epoch_plan_version not in (0, 1):
        raise CheckpointError("resume: unsupported epoch_plan_version in checkpoint")
    r.explicit_items = _resolve_explicit_items(train_items, r.resume_checkpoint)
    r.targets_without_exits = frozenset()
    if r.explicit_items is None:
        version = r.resume_checkpoint.get("train_target_exit_version", 0) if r.resume_checkpoint is not None else 1
        if type(version) is not int or version not in (0, 1):
            raise CheckpointError(f"resume: unsupported training target exit version {version!r}")
        if version:
            r.targets_without_exits = _targets_without_training_exits(r)
    # train.row_stride > 0 thins ONLY the training anchors (selection / evaluation keep data.row_stride, so their
    # scores stay comparable across values); 0 = data.row_stride (the earlier contract)
    r.train_stride = int(cfg["train"].get("row_stride", 0)) or None
    r.policy = policy = _train_anchor_policy(tcfg, ncfg, dcfg, r.train_stride, explicit=r.explicit_items is not None)
    r.temporal_order_version = 0
    if tcfg.get("temporal_batches", False):
        version = r.resume_checkpoint.get("temporal_order_version", 0) if r.resume_checkpoint is not None else 1
        if type(version) is not int or version not in (0, 1):
            raise CheckpointError(f"resume: unsupported temporal batch order version {version!r}")
        r.temporal_order_version = version
    # Strict cohort requests can use another cross-sectional loss without
    # w_rank. Preserve the old permutation when continuing a pre-fix run.
    r.direction_stage_v2 = (r.resume_checkpoint.get("direction_stage_v2", False) if r.resume
                            else bool(tcfg.get("dir_stage_epochs", 0)))
    if type(r.direction_stage_v2) is not bool:
        raise CheckpointError("resume: invalid direction stage version")
    repair_requested = tcfg.get("rank_batch_repair", False)
    strict = (tcfg.get("rank_require_cohorts", False) and _needs_cohorts(tcfg)
              and (repair_requested or tcfg.get("temporal_batches", False)))
    r.repair_cohorts = bool((repair_requested and tcfg.get("w_rank", 0.) > 0.)
                            or (strict and (not r.resume or "rank_maturity_version" in r.resume_checkpoint)))
    r.rank_quartet = (r.repair_cohorts and tcfg.get("rank_require_cohorts", False)
                      and tcfg.get("w_lambdarank_ic", 0.) > 0.
                      and (not r.resume or r.resume_checkpoint.get("rank_quartet") is True))
    r.rank_maturity_version = 0
    if r.repair_cohorts:
        version = r.resume_checkpoint.get("rank_maturity_version", 0) if r.resume_checkpoint is not None else 3
        if type(version) is not int or version not in (0, 1, 2, 3):
            raise CheckpointError(f"resume: unsupported rank maturity version {version!r}")
        r.rank_maturity_version = version
    r.rank_anchor_version = 0
    if (r.explicit_items is None and policy["cap_mode"] in ("hash", "day_balanced") and policy["cap"] >= 2
            and policy["phase"] != "rotate_sync" and dcfg.batch >= 2
            and r.repair_cohorts):
        version = r.resume_checkpoint.get("rank_anchor_version", 0) if r.resume_checkpoint is not None else 2
        if type(version) is not int or version not in (0, 1, 2) or (version == 1 and policy["cap_mode"] != "day_balanced"):
            raise CheckpointError(f"resume: unsupported rank anchor version {version!r}")
        r.rank_anchor_version = version
    r.cohort_anchor_version = None
    if policy["phase"] == "rotate_sync" and policy["cap"]:
        version = (r.resume_checkpoint.get("cohort_anchor_version", 0)
                   if r.resume_checkpoint is not None else COHORT_ANCHOR_VERSION)
        if type(version) is not int or not 0 <= version <= COHORT_ANCHOR_VERSION:
            raise CheckpointError(f"resume: unsupported cohort anchor version {version!r}")
        r.cohort_anchor_version = version
    r.raw_len = {}                           # epoch -> anchors before de-duplication (report)
    r.epoch_cap_pool = None
    r.cohort_anchors = None
    r.cohort_phases = {}                      # capped rotate_sync retains selected phases, not the dense pool
    r.train_items = _train_items_for(r, 0)
    r.sel_items, sel_info = selection_anchors(prep, panel, r.sel_start, r.sel_end, dcfg, tcfg)
    if not len(r.train_items) or not len(r.sel_items):
        raise _EmptyTrainingFold(f"empty anchor set (train={len(r.train_items)}, selection={len(r.sel_items)})")
    if r.resume_checkpoint is not None and "explicit_anchors" not in r.resume_checkpoint and not policy["rotate"]:
        saved_history = r.resume_checkpoint["state"]["history"]
        history = json.loads(saved_history) if isinstance(saved_history, str) else saved_history
        steps = (len(r.train_items) + dcfg.batch - 1) // dcfg.batch
        if history and history[0].get("steps", steps) != steps:
            raise CheckpointError("resume: legacy checkpoint has a different training batch count; pass the original train_items")
    if r.train_items.max_asof() >= r.train_end:
        raise TrainingError("train anchor at/after train_end")
    if r.sel_items.max_asof() >= r.sel_end:
        raise TrainingError("selection anchor at/after validation_end")       # hard assert: sealed data stays unread
    # train.selection_forward_blocks = K >= 2 (opt-in; hpo objective sel_score_forward,
    # rolling_origin): the selection slice is cut in K equal time blocks; epochs, early stopping and calibration see
    # blocks 1..K-1 only, and the restored best weights are scored once on block K (selection.forward_score).
    r.sel_items, r.sel_eval_end, r.sel_fwd_items = _selection_prefix(r.sel_items, r.sel_end, tcfg)
    r.max_epochs = int(tcfg["max_epochs"])
    r.staged = r.opts["stage_a_epochs"] > 0
    r.total_epochs = r.max_epochs + r.opts["stage_a_epochs"]     # stage A runs BEFORE the train.max_epochs of stage B
    r.phase_lens = None
    if policy["rotate"]:                     # every phase of the cycle: non-empty and inside the split (checked once)
        r.phase_lens = []
        for e in range(min(policy["stride"], r.total_epochs)):
            it = r.train_items if e == 0 else _train_items_for(r, e)
            if not len(it):
                raise _EmptyTrainingFold(f"empty training anchor set in rotation phase {e}")
            if it.max_asof() >= r.train_end:
                raise TrainingError("train anchor at/after train_end")
            r.phase_lens.append(len(it))
        r.cohort_anchors = None
    if "anchors" in hooks:
        hooks["anchors"]("train", r.train_items.tolist())           # hooks (tests / diagnostics) get the list of tuples
        hooks["anchors"]("selection", r.sel_items.tolist())
    r.train_items0 = r.train_items           # the first epoch's list (reports, placebo audit); == train_items when fixed
    r.anchors_extra = {}                     # report entries of the optional training settings; empty (the earlier report) at the defaults
    if r.targets_without_exits:
        r.anchors_extra["train_targets_without_reachable_exit"] = sorted(r.targets_without_exits)
    if r.explicit_items is not None:
        r.anchors_extra["train_stride"] = None
    elif policy["stride"] != dcfg.row_stride:
        r.anchors_extra["train_stride"] = policy["stride"]
    if policy["dedupe"]:
        r.anchors_extra.update(dedupe_bars=True, train_before_dedupe=r.raw_len[0])
    if policy["rotate"]:
        r.anchors_extra.update(anchor_phase=policy["phase"], rotation_stride=policy["stride"], train_per_phase=list(r.phase_lens))
    r.anchors_extra.update(sel_info)
    # Uncapped runs also need temporal support: a large number of coincident
    # coin anchors can conceal a very short sequence of market days.
    temporal = temporal_learning_diagnostics(
        r.train_items, dcfg, panel.bar_seconds, policy,
        source_pool_rows=r.before_cap if policy["cap"] else len(r.train_items))
    r.anchors_extra.update(train_time_support=temporal["first_epoch"],
                           selection_time_support=anchor_time_support(r.sel_items),
                           temporal_learning=temporal)
    r.horizon_support = horizon_support(temporal, dcfg, panel.bar_seconds, float(tcfg.get("horizon_support_cap", 0.0)))
    if r.horizon_support is not None:
        r.anchors_extra["horizon_support"] = {"span_bars": r.horizon_support[0], "cap": r.horizon_support[1]}
    if temporal["issue_span_shorter_than_label_span"]:
        print("[trainer] temporal-support warning: first-epoch issue span "
              "is shorter than the longest nominal label span; "
              f"{temporal['first_epoch']['unique_issue_days']} UTC days, "
              f"{temporal['planned_first_epoch_steps']} planned steps, "
              f"anchor phase={policy['phase']}. Counts are not independent samples.", flush=True)
    elif temporal["concentrated_daily_issues"]:
        print("[trainer] temporal-support warning: "
              f"{temporal['first_epoch']['anchors']} anchors on "
              f"{temporal['first_epoch']['unique_issue_days']} issue days "
              f"({temporal['first_epoch']['effective_issue_days']:.2f} effective), "
              f"longest label span {temporal['longest_nominal_label_span_bars']} bars, "
              f"anchor phase={policy['phase']}.", flush=True)
    if policy["cap"]:
        if policy["phase"] == "rotate_sync":
            r.anchors_extra["train_anchor_budget_unit"] = "mature_same_asof_cohorts"
            r.anchors_extra["train_anchor_version"] = r.cohort_anchor_version
        r.anchors_extra.update(train_anchor_max_rows=policy["cap"], train_before_cap=r.before_cap)
        if policy["cap_mode"] != "hash":
            r.anchors_extra["train_anchor_cap_mode"] = policy["cap_mode"]
        if policy["cap_mode"] == "epoch_disjoint":
            r.anchors_extra["train_anchor_pool_time_support"] = anchor_time_support(r.epoch_cap_pool)
    r.t_data = time.time() - r.t0_data

    # ---- model --------------------------------------------------------------------------------------------
    retain_fusion_output_draw = _fusion_output_init(tcfg) == "native_uniform" and not r.resume and init_tensors is None
    # Warm starts and resumes build the usual scaffold and follow the existing strict restoration path.
    r.net = net = build_net(ncfg, dcfg, cfg, dev, retain_fusion_output_draw=retain_fusion_output_draw)
    if init_tensors is not None:             # warm start (before the optimizer and the EMA shadow are created)
        load_init_tensors(net, init_tensors)
    # Zero is a valid fitted coefficient. Only a fresh run estimates these
    # buffers. Restarts restore the checkpoint and warm starts retain the parent.
    if r.direction_null_version:
        # True-label regressions would bypass both sign randomisation and the within-day shuffle.
        # Clear inherited coefficients even when the parent was fitted outside the null.
        for prior in (net.lag_prior, net.xs_reversal):
            if prior is not None:
                prior.coef.zero_()
    elif init_tensors is None and r.resume_checkpoint is None:
        # net.dir_lag_prior_history="all": a ~0.05 sign effect needs years of bars, not one short training window; every
        # bar used still matures before train_end (the same purge as the default fit).
        prior_start = (np.iinfo(np.int64).min if ncfg.dir_lag_prior_history == "all" else r.train_start)
        if getattr(net, "lag_prior", None) is not None:
            from .models.dir_extras import fit_lag_prior
            coef = fit_lag_prior(prep, panel.target_streams, prior_start, r.train_end, label_cfg=r.lcfg,
                                 lookback=dcfg.lookback, immediate=ncfg.dir_lag_prior_scope == "immediate")
            net.lag_prior.coef.copy_(torch.as_tensor(coef, dtype=net.lag_prior.coef.dtype))
        if getattr(net, "xs_reversal", None) is not None:
            from .models.dir_extras import fit_xs_reversal
            coef = fit_xs_reversal(prep, panel, dcfg, r.lcfg, prior_start, r.train_end)
            net.xs_reversal.coef.copy_(torch.as_tensor(coef, dtype=net.xs_reversal.coef.dtype))
    r.lora = None
    if int(tcfg.get("lora_rank", 0)) > 0:    # update.lora_rank: low-rank deltas on the frozen parent Linears
        if init_tensors is None:
            raise TrainingError("train.lora_rank > 0 applies to a warm start (rmf.update: update.lora_rank)")
        from .adapt_layers import LoRAHooks
        r.lora = LoRAHooks(net, int(tcfg["lora_rank"]), seed=(int(r.seed) * 7919 + 20261206) % (2 ** 31),
                           dora=str(tcfg.get("peft_mode", "lora")) == "dora")
    r.n_params = net.n_params()
    r.bsz = int(dcfg.batch)
    r.placebo = ncfg.mode == "placebo"
    # context arrays the network reads in its mode (None = the full batch): the others are neither built nor moved to the
    # device; values, random draws and therefore the whole run are bit-identical to the full batch (test_batch_need.py)
    r.need = net.batch_need(placebo=r.placebo)
    r.w_nll, r.w_crps = float(tcfg["w_nll"]), float(tcfg["w_crps"])
    try:                                     # G3 / E1 objective options (rmf.loss_options; the defaults: the release loss)
        r.loss_opt = loss_options(tcfg)
        r.robust_nll_opt = robust_nll_options(tcfg)
    except LossOptionError as exc:
        raise TrainingError(str(exc)) from None
    r.ema_decay = float(tcfg.get("ema_decay", 0.0))
    r.gate_l1 = float(tcfg.get("gate_l1", 0.0))
    if r.gate_l1 > 0.0 and net.fusion is None:     # L19: a pooled-head network has no fusion block, hence no gate
        raise TrainingError("train.gate_l1 > 0 needs the context gate of the fusion block; a net.head_shape='pooled' "
                            "network has none")
    r.loc_l2 = float(tcfg.get("loc_l2", 0.0))
    r.loc_mean_l2 = float(tcfg.get("loc_mean_l2", 0.0))
    r.loc_mean_unbiased = bool(tcfg.get("loc_mean_unbiased", False))
    # ---- explicit blocks, staged fit, anchor ----------------------------------------------------------
    r.explicit_names = explicit_param_names(net)
    r.anchored_names = anchored_param_names(net)     # = explicit_names without EXPLICIT_DECAYED
    r.core_names = stage_a_param_names(net)
    if r.staged and init_tensors is not None:
        raise TrainingError("train.stage_a_epochs > 0 is a training from the untrained start; it is refused with "
                            "init_tensors (rmf.update sets it to 0 and uses update.trainable / update.anchor_l2)")
    if r.staged and not r.core_names:
        raise TrainingError("train.stage_a_epochs > 0 needs an explicit core (net.head_shape='pooled' and / or "
                            f"net.scale_skip / feature.slot_season: one of {STAGE_A_CORE}); this network has none")
    if trainable == "core" and not r.explicit_names:
        raise TrainingError("trainable='core' needs an explicit block; this network has none")
    # the tensors a restricted warm start trains ("core": the explicit blocks, as before; TRAINABLE_WARM: "rel" / "new")
    r.trainable_names = list(r.explicit_names)
    if trainable in ("rel", "new", "scale_encoder"):
        if init_tensors is None:
            raise TrainingError(f"trainable={trainable!r} applies to a warm-started run (init_tensors)")
        own = [n for n, _ in net.named_parameters()]
        want = (set(r.lin.get("new_tensors") or ()) if trainable == "new"
                else {n for n in own if n.startswith(SCALE_ENCODER_PREFIXES)} if trainable == "scale_encoder"
                else {n for n in own if n.startswith("xs.")})
        r.trainable_names = [n for n in own if n in want]
        if not r.trainable_names:
            raise TrainingError({"rel": "trainable='rel' needs the relational block (net.rel='xs'); this network has none",
                                 "new": "trainable='new' needs lineage['new_tensors'] naming parameters of this network",
                                 "scale_encoder": "trainable='scale_encoder' needs a scale encoder "
                                                  "(net.scale_encoder); this network has none"}[trainable])
    # (rmf.rel_acceptance): the REL acceptance policy of a warm start's parent (lineage key, set by rmf.adapt /
    # rmf.update) pins the xs rows of every market it does not admit; without the key nothing changes
    r.rel_policy = r.lin.get(RA.LINEAGE_KEY) if init_tensors is not None else None
    if r.rel_policy is not None and getattr(net, "xs", None) is not None:
        r.hooks = RA.pin_hooks(r.hooks, r.rel_policy, list(prep.meta.vocab[CATEGORY_FIELDS[net.xs_col]]))
    r.anchor_l2 = r.opts["anchor_l2"]
    r.anchor = None                          # name -> tensor; stage B: theta_A (set at the stage boundary)
    if r.anchor_l2 > 0.0:
        if not r.anchored_names:
            raise TrainingError("train.anchor_l2 > 0 needs an explicit block to anchor; this network has none")
        if init_tensors is not None:         # warm start (rmf.update): the anchor is the parent
            r.anchor = _anchor_from(init_tensors, r.anchored_names, dev)
        elif not r.staged:
            raise TrainingError("train.anchor_l2 > 0 needs an anchor: train.stage_a_epochs > 0 (the stage-A solution) or "
                                "a warm start (rmf.update: update.anchor_l2, the parent)")
    # step checkpoints: train.ckpt_every_steps, or the run-time TrainControls.checkpoint_every_steps (rmf.controls; outside
    # the config hash and the model id).  Writing a checkpoint draws no random number: the cadence never moves a result.
    r.ckpt_every = CTL.checkpoint_every(r.opts["ckpt_every_steps"])
    r.sel_ema_only = r.opts["selection_weights"] == "ema"
    spread = str(r.tcfg.get("selection_spread", "raw"))
    if spread not in SELECTION_SPREADS:
        raise TrainingError(f"train.selection_spread must be one of {SELECTION_SPREADS}, got {spread!r}")
    r.sel_cv = spread in ("cv", "forward")
    r.sel_spread = spread
    r.sel_brier_w = float(r.tcfg.get("selection_brier_weight", 0.0))
    r.state = {"epoch": 0, "step": 0, "history": [], "best": float("inf"), "best_epoch": -1, "bad": 0, "finished": False}
    if r.staged:
        r.state["stage"] = "A"
    r.mid = None                             # a step checkpoint's position inside its epoch (set on resume)
    _configure_stage(r, "A" if r.staged else None)
    r.last_path, r.best_path = r.out / "last.pt", r.out / "best.pt"
    reset_peak_memory(dev)
    CTL.emit("prepare", stage=r.stage, steps_per_epoch=int(math.ceil(len(r.train_items) / r.bsz)), out_dir=str(r.out))
    return r


_SEL_BATCH_CACHE_BYTES = 384 * 1024 * 1024


def _sel_triplet_bytes(batch: Mapping, sc_model: np.ndarray, sc: np.ndarray) -> int:
    total = int(sc_model.nbytes) + int(sc.nbytes)
    for v in batch.values():
        if isinstance(v, np.ndarray):
            total += int(v.nbytes)
    return total


def _get_or_build_sel_batches(r: TrainRun, need, d_q: np.ndarray, h_q: np.ndarray):
    """Yield ``(batch, sc_model, sc)`` for ``r.sel_items``, caching in RAM when <= ``_SEL_BATCH_CACHE_BYTES``."""
    cached = getattr(r, "_sel_batches_cache", None)
    if cached is not None:
        yield from cached
        return
    items = r.sel_items
    batch_size = r.bsz * 4
    rng = np.random.default_rng(r.eval_seed)
    acc: list | None = [] if getattr(r, "_sel_batches_cache_disabled", False) is False else None
    acc_bytes = 0

    def _record(item):
        nonlocal acc, acc_bytes
        if acc is not None:
            acc_bytes += _sel_triplet_bytes(*item)
            if acc_bytes <= _SEL_BATCH_CACHE_BYTES:
                acc.append(item)
            else:
                acc = None
                r._sel_batches_cache_disabled = True

    def produce():
        return _selection_batches(r.prep, items, r.panel, d_q, h_q, r.dcfg, r.lcfg,
                                  exit_before_ns=getattr(r, "sel_eval_end", r.sel_end),
                                  split_start_ns=r.train_start, rng=rng, placebo=r.placebo, need=need,
                                  batch_size=batch_size, external=getattr(r, "ext_feed", None))

    if len(items) <= 2 * batch_size:
        for trip in produce():
            _record(trip)
            yield trip
        if acc is not None:
            r._sel_batches_cache = acc
        return

    with _Prefetch(produce) as pf:
        for trip in pf:
            _record(trip)
            yield trip
    if acc is not None:                      # reached only when every batch was delivered
        r._sel_batches_cache = acc


SELECTION_SPREADS = ("raw", "cv", "forward")        # train.selection_spread
SPREAD_GRID = np.exp(np.linspace(-0.6, 0.6, 49))     # spread multipliers searched per (d, h) cell
SPREAD_MIN_FOLD_ROWS = 8


def spread_cv_per_dh(rows: Mapping, per_dh: Mapping) -> dict:
    """``train.selection_spread="cv"``: the per-(d, h) sCRPS after a spread refit that calibration can make.

    This historical mode is kept for explicit replays. Either fold can include labels that matured after a scored day.
    The selection rows of a cell are split by the parity of their UTC issue day.  On each fold, the single multiplier of
    every component scale that minimises the mean sCRPS (grid ``SPREAD_GRID``) is fitted; the other fold is scored with
    it, and the cell's score is the mean over both held-out folds.  A model is then not penalised for a spread that the
    post-hoc calibration (a per-cell scale multiplier) corrects, but it gains nothing from the refit on the rows it is
    scored on.  A cell with fewer than ``SPREAD_MIN_FOLD_ROWS`` rows in either fold keeps its raw score."""
    out = dict(per_dh)
    if not rows:
        return out
    w, mu, sg, z = (np.asarray(rows[k], dtype=np.float64) for k in ("w", "mu", "sigma", "z"))
    d, h = np.asarray(rows["d"]), np.asarray(rows["h"])
    fold = (np.asarray(rows["asof"], dtype=np.int64) // 86_400_000_000_000) % 2
    lg = D._np_log_weights(w)
    for key in per_dh:
        cell = (d == key[0]) & (h == key[1])
        parts = [np.flatnonzero(cell & (fold == f)) for f in (0, 1)]
        if min(len(p) for p in parts) < SPREAD_MIN_FOLD_ROWS:
            continue
        total = 0.0
        for fit, test in (parts, parts[::-1]):
            lg_f, mu_f, sg_f, z_f = lg[fit], mu[fit], sg[fit], z[fit]     # gathered once, not per grid point
            loss = [float(D.gmm_crps_np(lg_f, mu_f, sg_f * g, z_f).mean()) for g in SPREAD_GRID]
            g = SPREAD_GRID[int(np.argmin(loss))]
            total += float(D.gmm_crps_np(lg[test], mu[test], sg[test] * g, z[test]).sum())
        out[key] = total / float(sum(len(p) for p in parts))
    return out


def spread_adjusted_per_dh(spread: str, rows, per_dh: Mapping, prepared, fit_span) -> dict:
    """The per-(d, h) selection scores of ``train.selection_spread`` (``"raw"`` unchanged, ``"cv"``
    :func:`spread_cv_per_dh`, ``"forward"`` :func:`forward_spread_per_dh` on ``fit_span``). The trainer's epoch scores and
    the parent scores of ``rmf.adapt`` / ``rmf.update`` use this one function, so a parent's epoch-0 score is its own."""
    if spread == "forward":
        return forward_spread_per_dh(rows, per_dh, prepared, fit_span)
    if spread == "cv":
        return spread_cv_per_dh(rows, per_dh)
    return dict(per_dh)


def _selection_score(r: TrainRun, collect: bool = False, items: Sequence[tuple] | None = None, *,
                     capture_bounded_branches: bool = False, cv: bool = False,
                     exit_before_ns: int | None = None, checkpoint_objective: bool = False) -> tuple[dict, float]:
    """One selection pass of the network's CURRENT weights: ``(selection_pass result, balanced score)``.
    ``cv=True``: the per-(d, h) scores after a spread refit -- ``train.selection_spread="cv"`` two-fold cross-fitted
    (:func:`spread_cv_per_dh`), ``"forward"`` walk-forward from matured outcomes (:func:`forward_spread_per_dh`); the raw
    per-(d, h) scores stay in ``per_dh_raw``."""
    prebuilt = None
    if items is None:
        cached = getattr(r, "_sel_batches_cache", None)
        if cached is not None:
            prebuilt = cached
    eval_end = getattr(r, "sel_eval_end", r.sel_end) if exit_before_ns is None else exit_before_ns
    # The optional Brier term ranks checkpoints. Calibration and HPO report sCRPS in its own units.
    brier_w = float(getattr(r, "sel_brier_w", 0.0)) if checkpoint_objective else 0.0
    dir_metrics = bool((getattr(r, "tcfg", None) or {}).get("selection_direction_metrics", False))
    _tc = getattr(r, "tcfg", None) or {}
    pareto = checkpoint_objective and (float(_tc.get("selection_pareto_tol", 0.0)) > 0.0
                                       or bool(_tc.get("stream_select", False)))
    sel = selection_pass(r.net, r.prep, r.panel, r.sel_items if items is None else items, r.dcfg, r.lcfg,
                         exit_before_ns=eval_end, split_start_ns=r.train_start, device=r.dev, placebo=r.placebo,
                         eval_seed=r.eval_seed, batch_size=r.bsz * 4,
                         collect=collect or cv or brier_w > 0.0 or dir_metrics or pareto,
                         capture_bounded_branches=capture_bounded_branches, _prebuilt_batches=prebuilt,
                         external=getattr(r, "ext_feed", None), collect_return_scale=dir_metrics)
    if cv:
        sel["per_dh_raw"] = dict(sel["per_dh"])
        sel["per_dh"] = spread_adjusted_per_dh(getattr(r, "sel_spread", "cv"), sel["rows"], sel["per_dh"], r.prep,
                                               (r.sel_start, eval_end))
        if not collect and brier_w <= 0.0 and not dir_metrics and not pareto:
            sel["rows"] = None
    if brier_w > 0.0:
        # train.selection_brier_weight: per (d, h) sCRPS + w * Brier(p_up) -- a positive sum of two proper scores, so
        # still proper; the Brier term is the raw mixture's (a selection_spread refit rescales the CRPS only)
        sel["per_dh_crps"] = dict(sel["per_dh"])
        sel["brier_per_dh"] = selection_brier_per_dh(sel["rows"], sel["per_dh"])
        sel["per_dh"] = {k: v + brier_w * sel["brier_per_dh"].get(k, 0.0) for k, v in sel["per_dh"].items()}
        if not collect and not dir_metrics and not pareto:
            sel["rows"] = None
    if pareto:
        # train.selection_pareto_tol: sCRPS and the raw mixture's Brier per (d, h) are kept apart (the score is not
        # changed here; the Pareto rule picks the checkpoint after the run)
        sel.setdefault("per_dh_crps", dict(sel["per_dh"]))
        if "brier_per_dh" not in sel:
            sel["brier_per_dh"] = selection_brier_per_dh(sel["rows"], sel["per_dh"])
        # R9-09: cells WITHOUT rows are missing (NaN), a true Brier of 0 is kept
        b = _brier_cells_with_rows(sel["rows"], sel["brier_per_dh"])
        vals = [v for v in b.values() if math.isfinite(v)]
        b01 = b.get((0, 1), float("nan"))
        sel["pareto_j"] = (float(np.mean(vals)) + 0.5 * b01) if vals and math.isfinite(b01) else float("nan")
        if not collect and not dir_metrics:
            sel["rows"] = None
    if dir_metrics:
        sel["direction"] = selection_direction_report(sel["rows"], sel["per_dh"])
        if not collect:
            sel["rows"] = None
    return sel, balanced_score(r.wts, r.panel.name, sel["per_dh"])


def pcgrad_project(gp, gd):
    """Asymmetric PCGrad on parameter lists: g_d - min(0, <g_d, g_p>) / |g_p|^2 g_p (g_p untouched; exact division,
    a zero g_p leaves g_d as is), so in the Euclidean metric <g_p + result, g_p> >= |g_p|^2 up to float rounding.
    R9-07: this is a statement about the raw gradient, NOT about the optimizer step -- AdamW's preconditioner,
    momentum, weight decay and clipping can still give a step with a negative <step, g_p>."""
    dot = sum((a.double() * b.double()).sum() for a, b in zip(gp, gd))
    nn_ = sum((a.double() * a.double()).sum() for a in gp)
    if float(dot) >= 0.0 or float(nn_) == 0.0:
        return list(gd)
    # The ratio alone may overflow the input dtype even when the projection is finite.
    c = dot / nn_
    return [(b.double() - c * a.double()).to(b.dtype) for a, b in zip(gp, gd)]


def _day_cluster_weights(batch: Mapping, valid: torch.Tensor, cal_col: int) -> torch.Tensor:
    """train.day_cluster_weight: per-row weight 1 / sqrt(n_c), n_c = valid rows of the row's (UTC as-of day,
    calendar) cluster in the BATCH, normalised to mean 1 over valid rows.  R9-08: batch-local by design (the weights
    depend on batch packing), a cluster's total weight grows as sqrt(n_c) -- a damping, not equal-day weighting;
    applied to the BCE / RNAD direction losses (the LambdaRank cohort loss keeps its own cohort mask)."""
    day = np.asarray(batch["asof"], dtype=np.int64) // 86_400_000_000_000
    cal = np.asarray(batch["tgt_cat"][:, cal_col]) if "tgt_cat" in batch else np.zeros_like(day)
    key = day * 1_000_003 + cal.astype(np.int64)
    rows = valid.any(-1).detach().cpu().numpy()
    _, inv = np.unique(key, return_inverse=True)
    n_c = np.bincount(inv, weights=rows.astype(float))
    w = np.where(rows, 1.0 / np.sqrt(np.maximum(n_c[inv], 1.0)), 0.0)
    w = w / max(w[rows].mean(), 1e-12) if rows.any() else w
    return torch.as_tensor(w, device=valid.device).unsqueeze(-1).expand_as(valid)


def _brier_cells_with_rows(rows: Mapping | None, brier: Mapping) -> dict:
    """Brier per (d, h) with NaN for cells that hold no selection row (selection_brier_per_dh writes 0 there)."""
    if rows is None or not len(rows["z"]):
        return {k: float("nan") for k in brier}
    have = set(zip(np.asarray(rows["d"]).astype(np.int64).tolist(), np.asarray(rows["h"]).astype(np.int64).tolist()))
    return {k: (float(v) if (int(k[0]), int(k[1])) in have else float("nan")) for k, v in brier.items()}


def _fixed_probe(r, ema) -> dict | None:
    """R10-P1-04: sCRPS of the fixed train probe for the raw (and EMA) weights; torch / numpy RNG untouched."""
    n = int(r.tcfg.get("fixed_probe_rows", 0))
    if n <= 0:
        return None
    if getattr(r, "_probe_items", None) is None:
        r._probe_items = thin_items_day_balanced(r.train_items0, n)
    if not len(r._probe_items):
        return {"status": "NO_ROWS"}
    out, was = {}, r.net.training
    devs = [r.dev] if r.dev.type == "cuda" else []
    np_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devs):
            r.net.eval()
            sel, sc = _selection_score(r, items=r._probe_items, exit_before_ns=r.train_end)
            out = {"raw": float(sc), "rows": int(sum(sel["counts"].values())),
                   "per_h_raw": {f"{d},{h}": float(v) for (d, h), v in sel["per_dh"].items()}}
            if ema is not None:
                raw_w = ema.swap_in(r.net)
                try:
                    out["ema"] = float(_selection_score(r, items=r._probe_items, exit_before_ns=r.train_end)[1])
                finally:
                    ema.restore(r.net, raw_w)
    finally:
        np.random.set_state(np_state)
        r.net.train(was)
    return out


def _scrps_minimum(history: list) -> tuple:
    return min(((h["selection_scrps"], h["epoch"]) for h in history
                if math.isfinite(h.get("selection_scrps", float("nan")))), default=(None, None))


def _beats_parent(score: float, parent_score: float | None) -> bool:
    # Match the strict checkpoint test in _run_epochs, including its tie margin.
    return math.isfinite(score) and (parent_score is None or score < parent_score - 1e-12)


def pareto_select(history: list, tol: float, *, parent_score: float | None = None) -> int | None:
    """FLSDA checkpoint rule: among epochs whose selection sCRPS is within ``tol`` of the best, the one with the least
    J = Brier_all + 0.5 Brier_(0,1); ties to the earlier epoch.  S* is the best sCRPS over EVERY scored epoch (R9-09:
    an epoch without J cannot loosen the guard); None when no epoch inside the band carries J."""
    s_star, _ = _scrps_minimum(history)
    if s_star is None:
        return None
    ok = [h for h in history if math.isfinite(h.get("selection_scrps", float("nan")))
          and h["selection_scrps"] <= s_star + tol and math.isfinite(h.get("pareto_j", float("nan")))]
    if parent_score is not None:
        # Never widen the sCRPS band by excluding epochs before computing S*.
        ok = [h for h in ok if _beats_parent(h["selection_score"], parent_score)]
    if not ok:
        return None
    return min(ok, key=lambda h: (h["pareto_j"], h["epoch"]))["epoch"]


def _brier_decomposition(p: np.ndarray, y: np.ndarray) -> dict:
    """CORP decomposition of the Brier score (Dimitriadis, Gneiting & Jordan 2021; Gneiting & Resin 2023):
    BS = MCB - DSC + UNC with the PAV (isotonic) recalibration of p: MCB = BS(p) - BS(iso(p)) >= 0 (miscalibration),
    DSC = UNC - BS(iso(p)) >= 0 (discrimination), UNC = ybar (1 - ybar)."""
    from scipy.optimize import isotonic_regression
    bs = float(np.mean((p - y) ** 2))
    ybar = float(y.mean())
    unc = ybar * (1.0 - ybar)
    if np.ptp(p) <= 0.0:
        iso = np.full_like(p, ybar)
    else:
        # PAV is weighted by the number of labels at each distinct forecast.
        # Tied forecasts must receive the same fitted probability.
        _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
        average = np.bincount(inv, weights=y) / counts
        iso = isotonic_regression(average, weights=counts.astype(float)).x[inv]
    bs_iso = float(np.mean((iso - y) ** 2))
    return {"brier": bs, "mcb": bs - bs_iso, "dsc": unc - bs_iso, "unc": unc}


def _raw_coverage_err(rows, levels, cal: Mapping | None = None, prepared=None) -> float | None:
    """Worst absolute central-interval coverage error (``|PIT - 1/2| <= c / 2``) of the PUBLISHED law on the selection rows.

    For a calibration without a chronological PIT check: ``cal`` None / method ``none`` = the raw law; ``sigma_scale`` =
    the raw law with its location and scale multipliers (group overrides included). Any other method returns None (its
    published law is not a rescaled mixture; the constraint stays not evaluated)."""
    if rows is None or not len(rows["z"]):
        return None
    mu, sigma = rows["mu"], rows["sigma"]
    method = "none" if cal is None else cal.get("method", "none")
    if method == "sigma_scale":
        groups = rows.get("cal_group")
        if groups is None and prepared is not None and cal.get("group_by") not in (None, "none"):
            groups = cal_mod.row_groups(cal["group_by"], prepared, rows["sid"], rows["asof"])
        mu = cal_mod.apply_loc_scale_array(rows["w"], mu, cal, rows["d"], rows["h"], groups=groups)
        sigma = sigma * sigma_multiplier_array(cal, rows["d"], rows["h"], groups=groups)[:, None]
    elif method != "none":
        return None
    params = (D._np_log_weights(rows["w"]), mu, sigma)
    pit = D.gmm_cdf_np(*params, np.asarray(rows["z"], dtype=np.float64))
    pit = pit[np.isfinite(pit)]
    if not pit.size:
        return None
    dev = np.abs(pit - .5)
    return float(max(abs(float(np.mean(dev <= c / 2.)) - float(c)) for c in levels))


def _selection_tails(rows):
    """Raw distribution and observations in protocol z units, at fixed 10/90% normal cutoffs."""
    if rows is None or not len(rows["z"]):
        return {}
    from .signal_significance import tail_calibration

    params = (D._np_log_weights(rows["w"]), rows["mu"], rows["sigma"])
    z = np.asarray(rows["z"], dtype=np.float64)
    pit = D.gmm_cdf_np(*params, z)
    out = {}
    for side, threshold in (("lower_tail", -1.2816), ("upper_tail", 1.2816)):
        at = D.gmm_cdf_np(*params, np.full_like(z, threshold))
        out[side] = tail_calibration(pit, at, z, threshold, upper=threshold > 0)
        # Squared error is invariant under complementing both event and forecast.
        out[side]["brier"] = float(np.mean((at - (z <= threshold)) ** 2))
    return out


def _rank_information(x, y, times):
    """Pooled and equal-weighted, same-issue Spearman correlations. Constant inputs have no IC."""
    from scipy import stats

    def ic(a, b):
        if np.ptp(a) == 0. or np.ptp(b) == 0.:
            return None
        return float(stats.spearmanr(a, b).statistic)

    order = np.argsort(times, kind="stable")
    edges = np.r_[0, np.flatnonzero(np.diff(times[order])) + 1, len(order)]
    values = []
    for i in np.flatnonzero(np.diff(edges) >= 3):
        idx = order[edges[i]:edges[i+1]]
        value = ic(x[idx], y[idx])
        if value is not None:
            values.append(value)
    return ic(x, y), float(np.mean(values)) if values else None


def selection_direction_report(rows: Mapping | None, per_dh: Mapping) -> dict:
    """``train.selection_direction_metrics``: per (d, h) cell of the selection pass -- Brier of p_up = P(z > 0) with
    its CORP MCB / DSC / UNC split, AUC of p_up for 1[z > 0], the pooled rank IC of the mixture mean against z and the
    mean same-as-of rank IC. The ic_return_* fields undo protocol standardisation for both predicted and realised
    log returns. These diagnostics do not enter the selection score."""
    from scipy import stats
    out: dict = {}
    if rows is None or not len(rows["z"]):
        return out
    lw = D._np_log_weights(rows["w"])
    p_up = D.gmm_prob_above_np(lw, rows["mu"], rows["sigma"], np.zeros(len(rows["z"])))
    mean = D.gmm_mean_np(lw, rows["mu"], rows["sigma"])
    z = np.asarray(rows["z"], dtype=np.float64)
    d, h = rows["d"].astype(np.int64), rows["h"].astype(np.int64)
    asof = np.asarray(rows["asof"], dtype=np.int64)
    for k in per_dh:
        m = (d == k[0]) & (h == k[1]) & np.isfinite(z)
        if m.sum() < 10:
            continue
        y = (z[m] > 0).astype(np.float64)
        rec = _brier_decomposition(p_up[m], y)
        n1, n0 = int(y.sum()), int((1 - y).sum())
        rec["auc"] = (float(stats.mannwhitneyu(p_up[m][y == 1], p_up[m][y == 0]).statistic / (n1 * n0))
                      if n1 and n0 else None)
        rec["ic_pooled"], rec["ic_within_day"] = _rank_information(mean[m], z[m], asof[m])
        if "return_scale" in rows:
            sc = np.asarray(rows["return_scale"], dtype=np.float64)[m]
            rec["ic_return_pooled"], rec["ic_return_within_asof"] = _rank_information(
                mean[m] * sc, z[m] * sc, asof[m])
        rec["flat_rate"] = float(np.mean(z[m] == 0.))
        rec["strict_down_rate"] = float(np.mean(z[m] < 0.))
        # A high binary AUC can come from predicting ties alone. On moving
        # closes the raw down score must also separate losses from gains.
        down, up = p_up[m][z[m] < 0.], p_up[m][z[m] > 0.]
        rec["down_auc_nonflat"] = (float(stats.mannwhitneyu(up, down).statistic / (up.size * down.size))
                                   if up.size and down.size else None)
        rec.update(_selection_tails({name: rows[name][m] for name in ("z", "w", "mu", "sigma")}))
        rec["n"] = int(m.sum())
        out[f"{k[0]},{k[1]}"] = rec
    return out


def selection_brier_per_dh(rows: Mapping | None, per_dh: Mapping) -> dict:
    """Mean Brier score of p_up = P(z > 0) per (d, h) cell over the collected selection rows (NaN-free: a cell without
    rows keeps 0, matching its NaN / count-0 sCRPS which the balanced score already drops)."""
    out = {k: 0.0 for k in per_dh}
    if rows is None or not len(rows["z"]):
        return out
    b = D.gmm_brier_up_np(D._np_log_weights(rows["w"]), rows["mu"], rows["sigma"], rows["z"])
    d, h = rows["d"].astype(np.int64), rows["h"].astype(np.int64)
    for k in per_dh:
        m = (d == k[0]) & (h == k[1])
        if m.any():
            out[k] = float(b[m].mean())
    return out


READOUT_SCRPS_TOL = 1e-4                  # train.loc_readout_accept_metric="composite": relative sCRPS tolerance


def readout_accept(before: float, after: float, brier_before: float | None = None, brier_after: float | None = None, *,
                   composite: bool = False) -> bool:
    """Acceptance of a location read-out refit: ``after <= before`` (selection sCRPS not worse), or with ``composite``
    an sCRPS within ``READOUT_SCRPS_TOL`` (relative) of the baseline AND a strictly better balanced Brier of p_up."""
    if not composite:
        return bool(after <= before)
    return bool(after <= before * (1.0 + READOUT_SCRPS_TOL) and brier_after is not None and brier_before is not None
                and brier_after < brier_before)
LOC_READOUT_SEED = 0x10C                  # train.loc_readout: the deterministic draw of the TRAIN fit times


def _loc_readout_stage(r: TrainRun, cfg: Mapping) -> dict:
    """``train.loc_readout="ridge"`` (:mod:`rmf.loc_readout`): refit the linear location read-out of the restored best
    weights on TRAIN outcomes; keep it only if the selection score is not worse."""
    from . import loc_readout as LR
    mode = str(r.tcfg.get("loc_readout", "off"))
    if mode not in LR.LOC_READOUT_MODES:
        raise TrainingError(f"train.loc_readout must be one of {LR.LOC_READOUT_MODES}, got {mode!r}")
    net = r.net
    ro = {"include_own": bool(r.tcfg.get("loc_readout_include_own", False)),
          "bounded": bool(r.tcfg.get("loc_readout_bounded", False))}
    targets = LR.readout_targets(net, **ro)
    if not targets:
        return {"mode": mode, "status": "NO_LINEAR_LOCATION_PATH"}
    items = (r.train_items0 if r.explicit_items is not None else
             calibration_dense_items(r.prep, r.panel, r.train_start, r.train_end, stride=1))
    arr = AnchorArray.from_items(items)
    times = np.unique(arr.asof)
    if len(arr) > LR.MAX_ANCHORS and len(times) > 1:       # thin by whole decision times: cohorts stay complete
        keep_n = max(1, int(len(times) * LR.MAX_ANCHORS / len(arr)))
        keep = np.sort(np.random.default_rng(LOC_READOUT_SEED).choice(times, size=keep_n, replace=False))
        items = arr.subset(np.flatnonzero(np.isin(arr.asof, keep)))       # slices read as lists of tuples
    d_q, h_q = eval_queries(r.dcfg)
    need = net.batch_need(placebo=r.placebo)
    rng = np.random.default_rng(r.eval_seed)

    def batches():
        bs = r.bsz * 4
        for a in range(0, len(items), bs):
            batch = build_batch(r.prep, items[a:a + bs], r.panel, d_q, h_q, r.dcfg, exit_before_ns=r.train_end, rng=rng,
                                augment=False, placebo=r.placebo, with_labels=True, label_cfg=r.lcfg,
                                split_start_ns=r.train_start, need=need, external=_ensure_ext_feed(r))
            if batch["tgt_x"].shape[0] == 0:
                continue
            yield batch, batch_to_torch(batch, r.dev), batch["scale"].astype(np.float64)

    rows = LR.collect(net, batches(), prepared=r.prep, queries=(d_q, h_q), **ro)
    if not len(rows["r"]):
        return {"mode": mode, "status": "NO_MATURE_ROWS", "train_anchors": len(items), "rows": 0}
    fitted = LR.fit(rows) if mode == "ridge" else LR.fit(rows, mode=mode)
    trained_beta = LR.beta_table(net, list(zip(d_q.tolist(), h_q.tolist())), **ro)
    fit_doc = {k: {kk: vv for kk, vv in v.items() if kk != "delta"} | {"delta_max_abs": float(np.abs(v["delta"]).max())}
               for k, v in fitted.items()}
    base = {"mode": mode, "train_anchors": int(len(items)), "rows": int(len(rows["r"])), "trained_beta": trained_beta,
            "fit": fit_doc}
    if not any(v["cv_gain"] for v in fitted.values()):      # no out-of-time gain on TRAIN: the network is unchanged
        return base | {"status": "NO_SIGNIFICANT_GAIN", "refit_beta": None}
    composite = str(r.tcfg.get("loc_readout_accept_metric", "scrps")) == "composite"
    sel_b, before = _selection_score(r, collect=True) if composite else _selection_score(r)
    if not np.isfinite(before):
        raise LR.LocationReadoutError("LATVORA_READOUT_NONFINITE", "non-finite baseline selection score")
    old = LR.apply(net, fitted, **ro)
    admitted = False
    try:
        sel_a, after = _selection_score(r, collect=True) if composite else _selection_score(r)
        if not np.isfinite(after):
            raise LR.LocationReadoutError("LATVORA_READOUT_NONFINITE", "non-finite candidate selection score")
        extra = {}
        if composite:
            # train.loc_readout_accept_metric="composite": the sCRPS may worsen by at most READOUT_SCRPS_TOL (relative)
            # and the balanced Brier of p_up must improve (a direction read-out is judged on direction AND law)
            bb = balanced_score(r.wts, r.panel.name, selection_brier_per_dh(sel_b["rows"], sel_b["per_dh"]))
            ba = balanced_score(r.wts, r.panel.name, selection_brier_per_dh(sel_a["rows"], sel_a["per_dh"]))
            ok = readout_accept(before, after, bb, ba, composite=True)
            extra = {"accept_metric": "composite", "brier_before": float(bb), "brier_after": float(ba)}
        else:
            ok = bool(after <= before)
        beta = LR.beta_table(net, list(zip(d_q.tolist(), h_q.tolist())), **ro) if ok else None
        admitted = ok
        return base | extra | {"status": "ADMITTED" if admitted else "REFUSED_SELECTION_WORSE",
                               "selection_before": float(before), "selection_after": float(after), "refit_beta": beta}
    finally:
        if not admitted:
            LR.restore(net, old, **ro)


@torch.no_grad()
def _selection_score_pair(r: TrainRun, ema: WeightEMA) -> tuple[dict, float, dict, float, Net]:
    """Single-pass selection scoring of BOTH raw and EMA weights on shared built batches."""
    net = r.net
    net.eval()
    ema_net = getattr(r, "_ema_eval_net", None)
    if ema_net is None or getattr(r, "_ema_eval_src_id", None) != id(net):
        ema_net = copy.deepcopy(net)
        if getattr(r, "lora", None) is not None:   # the copy holds the merged EMA weights: no LoRA delta on top
            from .adapt_layers import strip_lora_hooks
            strip_lora_hooks(ema_net)
        ema_net.eval()
        r._ema_eval_net = ema_net
        r._ema_eval_src_id = id(net)
    else:
        ema_net.eval()
        for (_, b_dst), (_, b_src) in zip(ema_net.named_buffers(), net.named_buffers()):
            if b_dst.shape == b_src.shape and b_dst.dtype == b_src.dtype:
                b_dst.copy_(b_src)
    dst_params = [p for _, p in ema_net.named_parameters()]
    src_params = [ema.shadow[k] for k, _ in ema_net.named_parameters()]
    if dst_params and r.dev.type in ("cuda", "cpu") and all(
        d.device == s.device and d.dtype == s.dtype == torch.float32 and d.is_contiguous() and s.is_contiguous()
        for d, s in zip(dst_params, src_params)
    ):
        torch._foreach_copy_(dst_params, src_params)
    else:
        for d, s in zip(dst_params, src_params):
            d.copy_(s)
    items = r.sel_items
    need = net.batch_need(placebo=r.placebo)
    d_q, h_q = eval_queries(r.dcfg)
    sums_r, cnts_r = np.zeros(len(d_q)), np.zeros(len(d_q))
    sums_e, cnts_e = np.zeros(len(d_q)), np.zeros(len(d_q))
    has_sb = getattr(net, "scale_branch", None) is not None
    sat_r = np.zeros(len(d_q), dtype=np.int64) if has_sb else None
    sat_e = np.zeros(len(d_q), dtype=np.int64) if has_sb else None
    n_no_donor = 0

    is_cuda = r.dev.type == "cuda"
    xs_live = getattr(net, "_xs_live", lambda: False)()
    xs_n_groups = net.xs.n_groups if xs_live else 0
    if r.dcfg.xs_stats and xs_live and not r.placebo and len(items):
        _prepopulate_xs_table(r.prep, r.panel, r.dcfg, items)

    diag_r, diag_e = {}, {}
    reds_r: list[torch.Tensor] | None = [] if is_cuda else None
    reds_e: list[torch.Tensor] | None = [] if is_cuda else None
    for batch, sc_model, sc in _get_or_build_sel_batches(r, need, d_q, h_q):
        CTL.poll("selection")
        n_no_donor += int(batch["meta"]["placebo_no_donor"])
        if batch["tgt_x"].shape[0] == 0:
            continue
        if is_cuda and xs_live:
            _validate_xs_groups(batch, net.xs_col, xs_n_groups)
        tb = batch_to_torch(batch, r.dev)
        y = batch["y"].astype(np.float64)
        sc_t = None
        if is_cuda:  # The CUDA/ROCm accumulator is the only consumer.
            sc_t = torch.from_numpy(np.ascontiguousarray(sc)).to(device=r.dev, dtype=torch.float64)
        out_r = net(tb, _check_xs_group=False) if (is_cuda and xs_live) else net(tb)
        out_e = ema_net(tb, _check_xs_group=False) if (is_cuda and xs_live) else ema_net(tb)
        for acc, output in ((diag_r, out_r), (diag_e, out_e)):
            # Keep the reductions on device until both passes are finished.
            for key in MODEL_DIAG_KEYS:
                value = (output.get("diag") or {}).get(key)
                if torch.is_tensor(value):
                    total, n = acc.get(key, (0., 0))
                    size = int(batch["tgt_x"].shape[0])
                    acc[key] = (total + value.detach().double().reshape(-1) * size, n + size)
        _accum_selection_batch(net, batch, out_r, d_q, h_q, y, sc_model, sc, sums_r, cnts_r, sat_r, None, False,
                               tb=tb, sc_t=sc_t, deferred_reds=reds_r)
        _accum_selection_batch(ema_net, batch, out_e, d_q, h_q, y, sc_model, sc, sums_e, cnts_e, sat_e, None, False,
                               tb=tb, sc_t=sc_t, deferred_reds=reds_e)
    if is_cuda and reds_r is not None and reds_e is not None and (reds_r or reds_e):
        # Single host transfer for both raw and EMA reductions across all selection batches.
        n_r = len(reds_r)
        combined = torch.stack(reds_r + reds_e).cpu().numpy()
        _accumulate_packed_reds(combined[:n_r], sums_r, cnts_r, sat_r)
        _accumulate_packed_reds(combined[n_r:], sums_e, cnts_e, sat_e)
    sel_r = _finalize_selection(d_q, h_q, sums_r, cnts_r, sat_r, n_no_donor, None, False)
    sel_e = _finalize_selection(d_q, h_q, sums_e, cnts_e, sat_e, n_no_donor, None, False)
    for sel, acc in ((sel_r, diag_r), (sel_e, diag_e)):
        if acc:
            sel["model_diag"] = {k: (s / n).cpu().tolist() for k, (s, n) in acc.items()}
    return sel_r, balanced_score(r.wts, r.panel.name, sel_r["per_dh"]), sel_e, balanced_score(r.wts, r.panel.name, sel_e["per_dh"]), ema_net


def _ckpt_data_versions(r: TrainRun) -> dict:
    """Every data version the run reads, as recorded in a checkpoint and compared at resume: the panel's store, the L26
    intraday store, the L31 funding table and, per bound ladder source (L35; ``panels[].sources``), its bar size ->
    ``data_version`` (``{}`` = no source bound)."""
    prep = r.prep
    extra = {"external": r.external_version} if hasattr(r, "external_version") else {}
    return {**extra, "train": r.data_version, "rv": getattr(prep, "rv_data_version", None),
            "funding": getattr(prep, "funding_data_version", None),
            "ladder": {f"{float(f):g}": str(v)
                       for f, v in sorted((getattr(prep, "ladder_data_versions", None) or {}).items())}}


def _checkpoint_cpu_safe(value):
    """Convert DirectML tensors to CPU before strict weights_only checkpoint saving.

    PyTorch DirectML otherwise serialises via _rebuild_device_tensor_from_numpy,
    which the secure checkpoint reader intentionally refuses.  Never enable
    pickle loading or allowlist device-specific unpicklers.
    """
    if torch.is_tensor(value):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, dict):
        return {k: _checkpoint_cpu_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_checkpoint_cpu_safe(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_checkpoint_cpu_safe(v) for v in value)
    return value


def _save_ckpt(r: TrainRun, path: Path, finished: bool = False, model_state: Mapping | None = None,
               mid: Mapping | None = None, *, candidate: Mapping | None = None) -> None:
    """``last.pt`` / ``best.pt``.  ``mid`` (a step checkpoint, ``train.ckpt_every_steps``): the position inside the
    running epoch -- step, the generator state BEFORE the epoch's permutation, the epoch's partial sums."""
    st = dict(r.state)
    if candidate is not None:
        # A Pareto candidate represents this exact epoch end, even if another
        # epoch or an intra-epoch probe still owns the live patience record.
        st.update(best_epoch=candidate["epoch"], best=candidate["selection_score"],
                  best_weights=candidate.get("selection_weights", "raw"))
        st.pop("best_step", None)
    st["history"] = json.dumps(r.state["history"])
    st["finished"] = finished
    if mid is not None:
        st["mid"] = dict(mid)
    obj = {"model": r.net.state_dict() if model_state is None else model_state, "optimizer": r.opt.state_dict(),
           "scheduler": r.sched.state_dict(),
           "optimizer_parameter_names": _optimizer_parameter_names(r.net, r.opt),
           "rng": _capture_rng(r.rng), "state": st, "config_hash": r.chash, "data_version": r.data_version,
           "device_report": json.dumps(device_report(r.dev)), "package_version": __version__,
           "sealed_data_used": bool(r.sealed_used),
           # record keeping: every data version the run read, and the torch that wrote the file
           "data_versions": json.dumps(_ckpt_data_versions(r)),
           "torch_version": str(torch.__version__)}
    if r.ema is not None:                        # absent when EMA is off
        obj["ema"] = r.ema.state_dict()
    if getattr(r, "lora", None) is not None:     # base weights + deltas: a resume restores this split exactly
        obj["lora_state"] = r.lora.state()
    if getattr(r, "dir_uw", None) is not None:
        obj["dir_uw"] = r.dir_uw.detach().cpu().clone()
        if getattr(r, "joint_uw_version", 0):
            obj["joint_uw_version"] = r.joint_uw_version
    if r.anchor is not None:                     # absent without an anchor
        obj["anchor"] = {k: v.detach().cpu().clone() for k, v in r.anchor.items()}
    if getattr(r.dev, "type", "") == "privateuseone":
        obj = _checkpoint_cpu_safe(obj)
    obj["selection_weights_sha256"] = _selection_weights_sha256(r)
    if getattr(r, "scheduler_counts_updates", False):
        obj["scheduler_counts_updates"] = True
    if r.isolated_self_batches:
        obj["isolated_self_batches"] = True
    if getattr(r, "direction_null_version", 0):
        obj["direction_null_version"] = r.direction_null_version
    if getattr(r, "parent_digest", None) is not None:
        obj["parent_digest"] = r.parent_digest
    if path == r.last_path:
        if getattr(r, "aux_direction_version", 0):
            obj["aux_direction_version"] = r.aux_direction_version
        if getattr(r, "causal_peer_context", False):
            obj["causal_peer_context"] = True
        if getattr(r, "direction_stage_v2", False):
            obj["direction_stage_v2"] = True
        if getattr(r, "training_vocab", False):
            obj["training_vocab"] = True
        if getattr(r, "epoch_plan_version", 0):
            obj["epoch_plan_version"] = r.epoch_plan_version
        obj["explicit_anchors"] = None if r.explicit_items is None else r.explicit_items.checkpoint_record()
        if getattr(r, "targets_without_exits", ()):
            obj["train_target_exit_version"] = 1
        if getattr(r, "temporal_order_version", 0):
            obj["temporal_order_version"] = r.temporal_order_version
        if getattr(r, "rank_quartet", False):
            obj["rank_quartet"] = True
        if getattr(r, "rank_maturity_version", 0):
            obj["rank_maturity_version"] = r.rank_maturity_version
        if getattr(r, "rank_anchor_version", 0):
            obj["rank_anchor_version"] = r.rank_anchor_version
        if r.cohort_anchor_version:
            obj["cohort_anchor_version"] = r.cohort_anchor_version
    if path == r.last_path and r.ckpt_every > 0:
        _save_last(obj, path)                    # step checkpoints: last.pt is kept in two generations
    else:
        _atomic_save(obj, path)


def _verify_secondary_versions(r, ck, source):
    if "parent_digest" in ck and ck["parent_digest"] != getattr(r, "parent_digest", None):
        raise CheckpointError(f"{source}: warm-started run parent changed")
    if "data_versions" not in ck:
        return  # old checkpoints predate secondary source tracking
    now = json.loads(json.dumps(_ckpt_data_versions(r)))
    was = json.loads(ck["data_versions"])
    if "ladder" not in was:
        now.pop("ladder", None)
    if "external" in now and "external" not in was:
        import warnings
        warnings.warn("legacy checkpoint has no external signal digest", RuntimeWarning, stacklevel=2)
        now.pop("external")
    if was != now:
        diff = sorted(k for k in set(was) | set(now) if was.get(k) != now.get(k))
        raise CheckpointError(f"{source}: data_version mismatch (a secondary data source changed: {diff})")


def _check_resume_checkpoint(r: TrainRun) -> dict:
    ck = load_last_checkpoint(r.out)
    # Identity checks precede the use of any checkpoint row or tensor.
    if ck["config_hash"] != r.chash:
        raise CheckpointError("resume: config hash mismatch (the merged config must be identical)")
    if ck["data_version"] != r.data_version:
        raise CheckpointError("resume: data_version mismatch")
    if ("selection_weights_sha256" in ck
            and ck["selection_weights_sha256"] != _selection_weights_sha256(r)):
        raise CheckpointError("resume: protocol selection weights changed")
    _verify_secondary_versions(r, ck, "resume")
    if (r.out / "training.json").exists():
        raise TrainingError("resume: the run is finished and reported; it is never extended")
    return ck


def _resolve_explicit_items(train_items, checkpoint) -> AnchorArray | None:
    supplied = None
    if train_items is not None:
        # Explicit replay anchors may precede the current train_start by
        # design; do not change their order or training population. Reject
        # lossy index/time coercions before the causal batch checks.
        try:
            if isinstance(train_items, AnchorArray):
                supplied = AnchorArray.from_checkpoint_record(train_items.checkpoint_record())
                supplied = AnchorArray(supplied.sids, supplied.sidx.copy(), supplied.k.copy(), supplied.asof.copy())
            else:
                items = list(train_items)
                sids = [s for s, _, _ in items]
                if any(not isinstance(s, str) or not s for s in sids):
                    raise ValueError("stream IDs must be nonempty strings")
                ks = _index_vector([k for _, k, _ in items], "bar index")
                ts = _index_vector([t for _, _, t in items], "asof")
                if (ks < 0).any():
                    raise ValueError("bar indices must be nonnegative")
                supplied = AnchorArray.from_items(list(zip(sids, ks.tolist(), ts.tolist())))
        except (ValueError, TypeError, OverflowError, CheckpointError) as exc:
            raise TrainingError(f"invalid explicit training anchor: {exc}") from exc
    if checkpoint is None or "explicit_anchors" not in checkpoint:
        return supplied
    record = checkpoint["explicit_anchors"]
    if record is None:
        if supplied is not None:
            raise CheckpointError("resume: the checkpoint used automatically selected training anchors")
        return None
    saved = AnchorArray.from_checkpoint_record(record)
    if supplied is not None and (supplied.sids != saved.sids or any(
        not np.array_equal(getattr(supplied, name), getattr(saved, name)) for name in ("sidx", "k", "asof")
    )):
        raise CheckpointError("resume: explicit training anchors differ from the checkpoint (including their order)")
    return saved


def _optimizer_group_layout(groups) -> tuple:
    # The running LR changes during a fit. Compare the stage's initial LR,
    # decay and parameter count to select the ordering expected by AdamW.
    return tuple((len(g["params"]), g.get("initial_lr"), g["weight_decay"]) for g in groups)


def _optimizer_parameter_names(net, opt) -> list[list[str]]:
    """Stable names in actual optimizer order, not network enumeration order."""
    names = {id(p): n for n, p in net.named_parameters()}
    from .adapt_layers import lora_of
    lo = lora_of(net)
    if lo is not None:                           # LoRA tensors live outside the module tree
        names.update({id(p): n for n, p in lo.named_params()})
    names.update({id(p): n for n, p in getattr(opt, "aux_named_params", ())})
    return [[names[id(p)] for p in group["params"]] for group in opt.param_groups]


def _validate_optimizer_state(net, opt, saved, saved_names=None) -> None:
    """Refuse misaligned AdamW state before PyTorch's positional remapping.

    Older checkpoints do not carry names: the known layout and all stored
    moment shapes are verified, but equal-shaped historical permutations
    cannot be proven absent. Newly saved checkpoints have explicit names.
    """
    if not isinstance(saved, Mapping):
        raise ValueError(f"AdamW state must be a mapping, got {type(saved).__name__}")
    missing = {"state", "param_groups"} - set(saved)
    if missing:
        raise ValueError(f"AdamW state lacks {sorted(missing)}")
    groups = saved["param_groups"]
    if not isinstance(groups, (list, tuple)) or any(not isinstance(g, Mapping) or "params" not in g for g in groups):
        raise ValueError("AdamW param_groups must be a list of mappings with params")
    if _optimizer_group_layout(groups) != _optimizer_group_layout(opt.param_groups):
        raise ValueError("AdamW parameter group layout differs")
    if saved_names is not None and saved_names != _optimizer_parameter_names(net, opt):
        raise ValueError("AdamW parameter names/order differ")
    identifiers = [i for g in groups for i in g["params"]]
    if any(type(i) is not int for i in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("invalid or duplicate AdamW parameter identity")
    slots = saved["state"]
    if not isinstance(slots, Mapping) or not set(slots).issubset(identifiers):
        raise ValueError("AdamW state contains unknown parameter identity")
    for sg, cg in zip(groups, opt.param_groups):
        lr, eps, betas = sg["lr"], sg["eps"], sg["betas"]
        if (not math.isfinite(float(lr)) or float(lr) < 0.
                or not math.isfinite(float(eps)) or float(eps) <= 0.
                or len(betas) != 2 or any(not math.isfinite(float(b)) or not 0. <= float(b) < 1. for b in betas)):
            raise ValueError("invalid AdamW group learning rate, epsilon or betas")
        for i, p in zip(sg["params"], cg["params"]):
            state = slots.get(i, {})
            if not isinstance(state, Mapping):
                raise ValueError("invalid AdamW parameter state")
            if not state:  # parameters without gradients can be uninitialized
                continue
            if sg.get("muon", False):            # train.optimizer="muon_hybrid": one momentum buffer per matrix
                buf = state.get("momentum_buffer")
                if (not torch.is_tensor(buf) or tuple(buf.shape) != tuple(p.shape)
                        or not bool(torch.isfinite(buf).all())):
                    raise ValueError("Muon momentum_buffer missing, misshapen or non-finite")
                if cg.get("variant", "muon") == "normuon" or any(k in state for k in ("row_v", "rms_ema", "n")):
                    # NorMuon slots: row second moments [rows], running RMS and the update count (all finite, >= 0)
                    rows = int(p.shape[0])
                    for key, shape, pos in (("row_v", (rows,), False), ("rms_ema", (), False), ("n", (), True)):
                        v = state.get(key)
                        if (not torch.is_tensor(v) or tuple(v.shape) != shape or not bool(torch.isfinite(v).all())
                                or bool((v < 0).any()) or (pos and not bool((v > 0).all()))):
                            raise ValueError(f"NorMuon {key} missing, misshapen, non-finite or negative")
                continue
            required = {"step", "exp_avg", "exp_avg_sq"}
            if sg.get("amsgrad", False):
                required.add("max_exp_avg_sq")
            if not required.issubset(state):
                raise ValueError("incomplete AdamW moment state")
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in state:
                    value = state[key]
                    if (not torch.is_tensor(value) or value.layout != torch.strided
                            or tuple(value.shape) != tuple(p.shape) or not torch.is_floating_point(value)):
                        raise ValueError(f"AdamW {key} shape or dtype differs from parameter")
                    if not bool(torch.isfinite(value).all()) or (key != "exp_avg" and bool((value < 0.).any())):
                        raise ValueError(f"AdamW {key} contains invalid moments")
            step = state["step"]
            if torch.is_tensor(step):
                if step.numel() != 1 or step.dtype == torch.bool:
                    raise ValueError("AdamW step must be scalar")
                step = step.item()
            if (isinstance(step, bool) or not isinstance(step, (int, float))
                    or not math.isfinite(step) or step < 0 or step != int(step)):
                raise ValueError("AdamW step must be a finite nonnegative integer")


def _validate_scheduler_state(clock, groups, *, check_rates: bool) -> None:
    """LambdaLR.load_state_dict accepts malformed clocks that can silently stop updates."""
    if not isinstance(clock, dict) or type(clock.get("last_epoch")) is not int or clock["last_epoch"] < 0:
        raise ValueError("invalid scheduler clock")
    for key in ("base_lrs", "_last_lr"):
        values = clock.get(key)
        if (not isinstance(values, (tuple, list)) or len(values) != len(groups)
                or any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in values)):
            raise ValueError(f"invalid scheduler {key}")
        opt_key = "initial_lr" if key == "base_lrs" else "lr"
        if check_rates and any(rate != group[opt_key] for rate, group in zip(values, groups, strict=True)):
            raise ValueError(f"scheduler {key} disagrees with the optimizer")
    direction = clock.get("direction_stage")
    if direction is not None and (not isinstance(direction, (tuple, list)) or len(direction) != 2
                                  or any(type(v) is not int for v in direction)
                                  or direction[0] < 0 or direction[1] < 1):
        raise ValueError("invalid scheduler direction_stage")
    mult = clock.get("plateau_multiplier", 1.)
    if type(mult) not in (float, int) or not 0 <= mult <= 1:
        raise ValueError("invalid scheduler plateau_multiplier")


def _restore_atja_rates(r, st, clock, groups):
    """Migrate only the exact 1.40.0 pre-envelope scheduler snapshot.
    All other optimizer / scheduler disagreements remain errors.
    """
    v2 = st.get("flsda_v2") or {}
    cool = float(r.tcfg.get("dir_core_cool_epochs", 0.))
    t = v2.get("cool_t", 0)
    if not cool or not t or not isinstance(clock, dict) or "direction_stage" in clock or v2.get("rate_sync"):
        return
    total = max(1, round(cool * r.lr_budget["first_epoch_updates"]))
    if type(t) is not int or not 0 < t <= total or t != clock.get("last_epoch"):
        return
    rates = clock.get("_last_lr")
    if not isinstance(rates, list) or len(rates) != len(groups):
        return
    factor = .5 * (1. + math.cos(math.pi * t / total))
    for i, (rate, group) in enumerate(zip(rates, groups)):
        if group.get("dir_core_group") and type(rate) in (float, int) and rate * factor == group.get("lr"):
            rates[i] = group["lr"]


def _open_fit(r: TrainRun) -> None:
    """Open the run directory: a resume loads the newest ``last.pt`` generation (model, optimizer, schedule, generator
    states, EMA, stage, anchor); a fresh run writes ``config.json`` and, warm-started, scores its epoch-0 candidate."""
    out, net, state = r.out, r.net, r.state
    if r.resume:
        ck = r.resume_checkpoint
        r.resume_checkpoint = None
        st = dict(ck["state"])
        if (st.get("stage") is not None) != r.staged:
            raise CheckpointError("resume: the checkpoint and the config disagree about train.stage_a_epochs")
        if ("epoch0" in st) != (r.init_tensors is not None):
            raise CheckpointError("resume: a warm-started run is resumed with init_tensors, a plain run without them")
        own = net.state_dict()
        if set(ck["model"]) != set(own) or any(tuple(ck["model"][k].shape) != tuple(v.shape) or ck["model"][k].dtype != v.dtype
                                               for k, v in own.items()):
            raise CheckpointError("resume: the checkpoint's model tensors are not this network's (names, shapes, dtypes)")
        if r.ema is not None and "ema" not in ck:
            raise CheckpointError("resume: the run averages weights (train.ema_decay > 0) but the checkpoint has no EMA state")
        if "anchor" in ck:
            r.anchor = {k: v.to(r.dev) for k, v in ck["anchor"].items()}
        stage = st.get("stage")
        first_epoch = int(st["stage_b_start"]) if stage == "B" else 0
        if stage == "B":               # the optimizer / schedule / EMA of stage B before their states load
            _configure_stage(r, stage, first_epoch=first_epoch)
        net.load_state_dict(ck["model"])
        if getattr(r, "lora", None) is not None:
            if "lora_state" not in ck:
                raise CheckpointError("resume: train.lora_rank > 0 but the checkpoint has no LoRA state")
            r.lora.load_state(ck["lora_state"])
        try:
            _restore_atja_rates(r, st, ck["scheduler"], ck["optimizer"]["param_groups"])
            _validate_scheduler_state(ck["scheduler"], ck["optimizer"]["param_groups"],
                                      check_rates=bool(r.epoch_plan_version))
            direction_clock = ck["scheduler"].get("direction_stage")

            def restore_direction_clock():
                if direction_clock is not None:
                    r.sched = _direction_scheduler(r, *direction_clock)
                elif (r.tcfg.get("dir_stage_lr", 0.) > 0 and r.tcfg.get("dir_stage_epochs", 0) > 0
                      and stage != "A" and int(st["epoch"]) >= r.total_epochs - r.tcfg["dir_stage_epochs"]
                      and ck["scheduler"]["base_lrs"] == [r.tcfg["dir_stage_lr"]] * len(r.opt.param_groups)):
                    # Older Stage 2 checkpoints kept the global clock but changed every group's initial LR.
                    for group in r.opt.param_groups:
                        group["initial_lr"] = r.tcfg["dir_stage_lr"]

            restore_direction_clock()
            saved = _optimizer_group_layout(ck["optimizer"]["param_groups"])
            names = ck.get("optimizer_parameter_names")
            if (saved != _optimizer_group_layout(r.opt.param_groups)
                    or (names is not None and names != _optimizer_parameter_names(net, r.opt))):
                _configure_stage(r, stage, first_epoch=first_epoch, legacy_optimizer=True)
                restore_direction_clock()
            _validate_optimizer_state(net, r.opt, ck["optimizer"], names)
            r.opt.load_state_dict(ck["optimizer"])
            r.sched.load_state_dict(ck["scheduler"])
            if r.ema is not None:
                r.ema.load_state_dict(ck["ema"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise CheckpointError(f"resume: incompatible optimizer, scheduler or EMA state ({exc})") from exc
        _restore_dir_uw(r, ck, "resume")
        r.rng = _restore_rng(ck["rng"])
        st["history"] = json.loads(st["history"]) if isinstance(st["history"], str) else st["history"]
        r.mid = st.pop("mid", None)
        r.state = state = st
    else:
        _atomic_text(out / "config.json", json.dumps(r.cfg, indent=1, sort_keys=True))

    _ensure_ext_feed(r)          # before any selection pass: the cached selection batches carry the "ext" key
    if r.init_tensors is not None and not r.resume:
        # epoch 0: the initial weights are the first candidate; a later epoch must beat them
        sel0, score0 = _selection_score(r, cv=r.sel_cv, checkpoint_objective=True)
        if not math.isfinite(score0):
            raise _NonFiniteSelectionScore("non-finite selection score of the initial weights")
        state["best"], state["best_epoch"] = score0, 0
        state["epoch0"] = {"selection_score": float(score0), "selection_rows": int(sum(sel0["counts"].values())),
                           "selection_per_dh": {f"{d},{h}": float(v) for (d, h), v in sel0["per_dh"].items()}}
        if "per_dh_crps" in sel0:
            state["epoch0"]["scrps"] = float(balanced_score(r.wts, r.panel.name, sel0["per_dh_crps"]))
        if r.ema is not None:
            state["best_weights"] = "raw"
        _save_ckpt(r, r.best_path)
        _save_ckpt(r, r.last_path)           # an interrupted warm-started run is resumable from its first moment
    best = state.get("best")
    CTL.emit("fit_start", epoch=int(state["epoch"]) or None, step=int(state["step"]), stage=r.stage, out_dir=str(out),
             best_score=best if best is not None and math.isfinite(best) else None,
             checkpoint_written=r.last_path.exists(), checkpoint=str(r.last_path) if r.last_path.exists() else None)


def _ensure_ext_feed(r: TrainRun):
    """The run's ``external_signals.ExternalFeed`` (net.external_families + train.external_dir; rows at / past the split
    end are never loaded), built once -- before the first selection pass, whose batches are cached."""
    if not hasattr(r, "ext_feed"):
        from .external_signals import feed_from_config
        r.ext_feed = feed_from_config(r.cfg, split_end_ns=r.sel_end)
        if r.ext_feed is not None:
            r.ext_feed.bind_universe(s for s, ps in r.prep.streams.items() if len(ps.available))
    return r.ext_feed


def _check_selection_source(r: TrainRun, ck: Mapping) -> None:
    if ck.get("config_hash") != r.chash or ck.get("data_version") != r.data_version:
        raise CheckpointError("best checkpoint belongs to another configuration or data snapshot")
    _verify_secondary_versions(r, ck, "best checkpoint")
    if "selection_weights_sha256" in ck and ck["selection_weights_sha256"] != _selection_weights_sha256(r):
        raise CheckpointError("best checkpoint used different protocol selection weights")


def _read_epoch_candidate(r: TrainRun, path: Path, entry: Mapping) -> dict:
    """Do not trust the file name alone, especially when replaying a final selection."""
    ck = read_checkpoint(path, map_location="cpu")
    _check_selection_source(r, ck)
    state = ck.get("state")
    if (not isinstance(state, Mapping) or state.get("best_epoch") != entry["epoch"]
            or state.get("epoch") != entry["epoch"] or state.get("best_step") is not None
            or state.get("stage") != entry.get("stage") or state.get("best") != entry["selection_score"]
            or state.get("best_weights", "raw") != entry.get("selection_weights", "raw")):
        raise CheckpointError("candidate checkpoint does not match the scored epoch")
    return ck


def _read_selected_checkpoint(r: TrainRun, *, map_location=None) -> dict:
    """Check that the winning weights belong to the run and epoch about to use them."""
    ck = read_checkpoint(r.best_path, map_location=map_location)
    _check_selection_source(r, ck)
    selected = ck.get("state")
    if not isinstance(selected, Mapping) or selected.get("best_epoch") != r.state["best_epoch"]:
        raise CheckpointError("best checkpoint does not match the selected epoch")
    expected_score = r.state["best"]
    if selected.get("stage") != r.state.get("stage"):
        # Stage B re-scores the winner retained from A. In that case its file
        # still carries the original A score saved at the transition.
        stage_a = r.state.get("stage_a") or {}
        if (r.state.get("stage") != "B" or selected.get("stage") != "A"
                or selected["best_epoch"] != stage_a.get("best_epoch")):
            raise CheckpointError("best checkpoint does not match the selected stage")
        expected_score = stage_a["selection_score"]
    if selected.get("best") != expected_score:
        raise CheckpointError("best checkpoint does not match the selected score")
    return ck


def _enter_stage_b(r: TrainRun) -> None:
    """The A -> B boundary: the network becomes theta_A (the stage-A weights the selection kept), every stage-B parameter
    trains with a fresh optimizer / schedule / EMA, the explicit blocks are anchored to theta_A (``train.anchor_l2``), and
    theta_A is scored as epoch 0 of stage B -- the candidate a stage-B epoch has to beat, so the residual is kept only if it
    improves on the explicit core.  A pure function of ``best.pt`` and the state: a resume at the boundary repeats it."""
    state, net = r.state, r.net
    net.load_state_dict(_read_selected_checkpoint(r)["model"])
    if r.anchor_l2 > 0.0:
        r.anchor = _anchor_from(dict(net.named_parameters()), r.anchored_names, r.dev)
    state["stage_a"] = {"epochs_run": int(state["epoch"]), "best_epoch": int(state["best_epoch"]),
                        "selection_score": float(state["best"])}
    state.update(stage="B", stage_b_start=int(state["epoch"]), bad=0)
    state.pop("patience_reference", None)
    _configure_stage(r, "B", first_epoch=int(state["epoch"]))
    sel0, score0 = _selection_score(r, cv=r.sel_cv, checkpoint_objective=True)
    if not math.isfinite(score0):
        raise _NonFiniteSelectionScore("non-finite selection score of the stage-A model")
    state["best"] = score0                   # best_epoch / best_weights stay: best.pt still holds theta_A
    state["stage_b_epoch0"] = {"selection_score": float(score0), "selection_rows": int(sum(sel0["counts"].values())),
                               "selection_per_dh": {f"{d},{h}": float(v) for (d, h), v in sel0["per_dh"].items()}}
    _save_ckpt(r, r.last_path)               # resumable from the first moment of stage B
    if "stage_boundary" in r.hooks:
        r.hooks["stage_boundary"](r)
    CTL.emit("stage_boundary", epoch=int(state["epoch"]), step=int(state["step"]), stage="B", selection_score=score0,
             checkpoint_written=True, checkpoint=str(r.last_path), out_dir=str(r.out))


def _stage_is_over(r: TrainRun) -> bool:
    """True when the current stage has no epoch left to run (a resume after its last epoch)."""
    state = r.state
    if r.stage == "A":
        return state["epoch"] >= r.stage_end or state["bad"] >= effective_patience(r.tcfg)
    return bool(r.resume and state.get("finished"))


def _rank_anchor_metadata(r: TrainRun, items: AnchorArray, peers: np.ndarray, cal_col: int):
    calendar = np.zeros(len(items), dtype=np.int64)
    economic = np.empty(len(items), dtype=object)
    mature = np.zeros(len(items), dtype=bool)
    spans = mature_query_spans(r.dcfg)
    for number in np.unique(items.sidx[peers]):
        at = peers[items.sidx[peers] == number]
        sid = items.sids[number]
        instrument = split_stream_id(sid)[0]
        calendar[at] = r.prep.meta.category_codes_grid([instrument], items.asof[at])[:, 0, cal_col]
        economic[at] = r.prep.meta.economic_id(instrument)
        stream = r.prep.streams[sid]
        mature[at] = mature_label_mask(stream, items.k[at], spans, r.lcfg, r.train_end)
        if r.rank_maturity_version:
            # Even the shortest possible exit has to be published strictly before train_end.
            # A partially mature row can still rank at a shorter horizon.
            published = np.searchsorted(stream.available, r.train_end, side="left")
            calendar[at[published - items.k[at] <= spans[0]]] = 0
    return calendar, economic, mature


def _rank_partial_pair_usable(r: TrainRun, items: AnchorArray, i: int, j: int) -> bool:
    """Are both exits available and admissible for any query the training sampler can draw?"""
    first, second = (r.prep.streams[items.sids[items.sidx[row]]] for row in (i, j))
    ki, kj = int(items.k[i]), int(items.k[j])
    last = min(int(np.searchsorted(first.available, r.train_end, side="left")) - ki - 1,
               int(np.searchsorted(second.available, r.train_end, side="left")) - kj - 1)

    def common(spans):
        ok = valid_label_spans(first.close_time[ki + spans], first.close_time[ki], spans, r.lcfg, first.bar_seconds)
        spans = spans[ok]
        return bool(valid_label_spans(second.close_time[kj + spans], second.close_time[kj], spans,
                                      r.lcfg, second.bar_seconds).any())

    dcfg = r.dcfg
    if dcfg.horizon_sampling == "grid_mix":
        grid = np.array([d + h for d, h in dcfg.eval_dh if d + h <= last], dtype=np.int64)
        if grid.size and common(grid):
            return True
        if dcfg.horizons_per_step == 1:
            return False
    for delay in dcfg.delays:
        low, high = delay + dcfg.horizon_min, min(last, delay + dcfg.horizon_max)
        for start in range(low, high + 1, 256):
            if common(np.arange(start, min(high + 1, start + 256), dtype=np.int64)):
                return True
    return False


def _reserve_rank_anchor(r: TrainRun, items: AnchorArray, keep: np.ndarray) -> np.ndarray:
    """Keep the row budget. Prefer a single exchange at an already represented time."""
    col = CATEGORY_FIELDS.index("calendar_id")
    if getattr(r, "rank_quartet", False) and len(keep) >= 4 and r.dcfg.batch >= 4:
        # Hash/day caps can discard every usable LambdaRank cohort. Prefer
        # retained rows, then exchange only the missing distinct identities.
        _, code, sizes = np.unique(items.asof, return_inverse=True, return_counts=True)
        peers = np.flatnonzero(sizes[code] >= 4)
        if peers.size:
            cal, econ, full = _rank_anchor_metadata(r, items, peers, col)
            eligible = full & (cal > 0)
            selected_mask = np.zeros(len(items), dtype=bool)
            selected_mask[keep] = True
            groups = {}
            for i in np.r_[keep[eligible[keep]], np.flatnonzero(eligible & ~selected_mask)]:
                group = groups.setdefault((items.asof[i], cal[i]), {})
                group.setdefault(econ[i], i)
                if len(group) == 4:
                    if selected_mask[i]:
                        return keep
                    quartet = list(group.values())
                    remaining = keep[~np.isin(keep, quartet)]
                    return np.sort(np.r_[remaining[:len(keep)-4], quartet])
    selected = items.subset(keep)
    _, group, counts = np.unique(selected.asof, return_inverse=True, return_counts=True)
    repeated = np.flatnonzero(counts[group] > 1)
    if repeated.size:
        calendar, economic, mature = _rank_anchor_metadata(r, selected, repeated, col)
        cohorts = {}
        for i in repeated:
            if r.rank_maturity_version and calendar[i] <= 0:
                continue
            key = (int(selected.asof[i]), int(calendar[i]))
            if r.rank_maturity_version < 2:
                if cohorts.setdefault(key, economic[i]) != economic[i]:
                    return keep
            else:
                group = cohorts.setdefault(key, [])
                if any(economic[j] != economic[i] and ((mature[i] and mature[j]) or
                        (r.rank_maturity_version == 2 and _rank_partial_pair_usable(r, selected, j, i))) for j in group):
                    return keep
                group.append(i)
    # Search for an alternative within an already represented decision time.
    eligible = np.flatnonzero(np.isin(items.asof, selected.asof))
    small = items.subset(eligible)
    _, group, counts = np.unique(small.asof, return_inverse=True, return_counts=True)
    repeated = np.flatnonzero(counts[group] > 1)
    calendar, economic, mature = _rank_anchor_metadata(r, small, repeated, col)
    if r.rank_maturity_version:
        mature &= calendar > 0
    kept = np.isin(eligible, keep)
    first = {}
    for i in np.flatnonzero(mature & kept):
        first.setdefault((int(small.asof[i]), int(calendar[i])), i)
    for i in np.flatnonzero(mature & ~kept):
        key = (int(small.asof[i]), int(calendar[i]))
        j = first.get(key)
        if j is None or economic[i] == economic[j]:
            continue
        # Prefer dropping a row from a day that still has another anchor.
        days = selected.asof // 86_400_000_000_000
        _, day_group, per_day = np.unique(days, return_inverse=True, return_counts=True)
        candidates = keep != eligible[j]
        redundant = candidates & (per_day[day_group] > 1)
        replace = keep[redundant if redundant.any() else candidates]
        pair_time = int(small.asof[i])
        loser = min(replace, key=lambda pos: abs(int(items.asof[pos]) - pair_time))
        return np.sort(np.r_[keep[keep != loser], eligible[i]])
    if getattr(r, "rank_anchor_version", 0) >= 2 and len(keep) >= 2:
        # A sparse cap can miss *every* joint issue time. In that case
        # exchange two rows, never change the budget or draw another seed.
        pair = _first_mature_rank_pair(r, items, col)
        if pair is not None:
            remaining = keep[~np.isin(keep, pair)]
            return np.sort(np.r_[remaining[:len(keep)-2], list(pair)])
    return keep


def _revision_gap(current, scale, valid, teacher, teacher_scale, teacher_valid):
    """Compare only two supported forecasts of the same future interval."""
    ok = (valid & teacher_valid & (teacher_scale > 0) & torch.isfinite(teacher_scale)
          & torch.isfinite(teacher))
    # Mask before dividing so a missing teacher cannot produce a NaN gradient.
    gap = torch.where(ok, current, 0.) - torch.where(ok, teacher, 0.) / torch.where(ok, scale, 1.)
    return gap.square().sum() / ok.sum().clamp_min(1)


_DRAWDOWN_TAUS = (.1, .5, .9)
_REFLECTION_Z = tuple(NormalDist().inv_cdf(t / 2) for t in _DRAWDOWN_TAUS)


def _drawdown_quantiles(logits, mu, sigma, eff):
    """Brownian-reflection drawdown quantiles bounded by terminal returns."""
    from .models.regime_head import gmm_quantiles

    # E[X²] - E[X]² can erase a small conditional variance at a large
    # offset. Use the same positive pair decomposition as the forecast.
    sd = D.gmm_var(logits, mu, sigma).clamp_min(1e-12).sqrt() * eff
    levels = mu.new_tensor(_DRAWDOWN_TAUS)
    terminal = gmm_quantiles(logits, mu, sigma, levels) * eff.unsqueeze(-1)
    reflected = sd.unsqueeze(-1) * mu.new_tensor(_REFLECTION_Z)
    return torch.minimum(reflected, terminal.clamp_max(0.))


def _direction_bce(logits, mu, sigma, target):
    """Log probability of the observed sign, with scale held fixed. Zero is non-positive."""
    dtype = torch.float64 if mu.dtype == torch.float64 else torch.float32
    # Mask before division. A zero-weight padded component may have a zero
    # width or undefined location. Masking the quotient leaves 0 / 0 in backward.
    active = logits != -torch.inf
    z = mu.to(dtype).masked_fill(~active, 0.) / sigma.detach().to(dtype).masked_fill(~active, 1.)
    signed = torch.where((target > 0).unsqueeze(-1), z, -z)
    # In the far tail the usual backward subtracts two nearly equal, huge
    # log probabilities. Factor the Gaussian exponent out before differentiating.
    # Subtract the common Gaussian exponent *before* squaring. Near -10000
    # adjacent fp32 inputs give distinguishable posterior masses, although
    # their absolute log probabilities are already rounded to multiples of 4.
    peak = signed.detach().masked_fill(~active, -torch.inf).amax(-1, keepdim=True)
    anchor = torch.where(peak < -10., peak, 0.)
    tail = signed.clamp_max(-10.)
    residual = torch.log(.5 * torch.special.erfcx(-tail / math.sqrt(2.)))
    relative_tail = residual - (.5 * (tail - anchor)) * (tail + anchor)
    relative = torch.where(signed < -10., relative_tail, torch.special.log_ndtr(signed.clamp_min(-10.)))
    relative = relative.masked_fill(~active, 0.)
    shift = (-.5 * anchor) * anchor
    return -(torch.logsumexp(D.mixture_log_weights(logits.to(dtype)) + relative, -1) + shift.squeeze(-1))


@contextlib.contextmanager
def _sam_perturb(parameters, rho):
    """Undo the perturbation exactly, including when the second pass fails."""
    active = [p for p in parameters if p.grad is not None]
    saved = []
    try:
        with torch.no_grad():
            norm = torch.norm(torch.stack([p.grad.norm() for p in active]))
            factor = rho / (norm + 1e-12)
            for p in active:
                saved.append(p.clone())
                p.add_(p.grad * factor)
        yield
    finally:
        with torch.no_grad():
            for p, original in zip(active, saved):
                p.copy_(original)


def _rnad_direction_loss(mean, target, mask, noise_z, temperature):
    magnitude = target.abs()
    gate = torch.sigmoid((magnitude - noise_z) / (0.5 * noise_z)) * mask
    penalty = torch.nn.functional.softplus(-torch.sign(target) * mean / temperature)
    # |y| / hypot(1, y) rounds to one beyond this point. Avoid both
    # overflowing y**2 and multiplying the penalty by an extreme target.
    # Preserve the original reduction and rounding on ordinary returns.
    saturated = magnitude > 2.0 / math.sqrt(torch.finfo(magnitude.dtype).eps)
    safe = torch.where(saturated, 0., magnitude)
    penalty = torch.where(saturated, penalty, penalty * safe / torch.sqrt(1.0 + safe * safe))
    return (gate * penalty).sum() / gate.sum().clamp_min(1e-6)


def _faithful_mu(logits: torch.Tensor, mu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(mu_scale, mu_loc)`` of train.faithful_loc_scale_split: both equal ``mu`` in value; ``mu_scale`` carries no
    gradient of the mixture mean m, ``mu_loc`` only that of m (the centred shape detached)."""
    m = (torch.softmax(logits, -1) * mu).sum(-1, keepdim=True)
    # Subtract identical values first. (mu - m) + m rounds small signed centres
    # to zero when another component dominates the mean.
    mean_gradient = m - m.detach()
    return mu - mean_gradient, mu.detach() + mean_gradient


def beta_nll_weight(logits, mu, sigma, eff, valid, beta: float) -> torch.Tensor:
    """train.nll_beta (beta-NLL, Seitzer et al. 2022): the per-cell NLL weight sg(v^beta) / mean_valid(sg(v^beta)), v the
    mixture's predictive variance in return units (z-space variance * eff^2). The mean-one normalisation keeps the
    loss level; beta = 1 gives the location gradient of a squared error (no 1 / v damping of high-variance rows)."""
    with torch.no_grad():
        w = torch.softmax(logits, -1)
        act = logits != -torch.inf
        m0 = torch.where(act, mu, torch.zeros_like(mu))
        s0 = torch.where(act, sigma, torch.zeros_like(sigma))
        mean = (w * m0).sum(-1)
        var = ((w * (s0 * s0 + m0 * m0)).sum(-1) - mean * mean).clamp_min(1e-12) * eff.detach().square()
        vb = torch.where(valid, var.clamp_min(1e-30).pow(beta), torch.zeros_like(var))
        den = vb.sum() / valid.sum().clamp_min(1)
        return torch.where(valid, vb / den.clamp_min(1e-30), torch.ones_like(vb))


def direction_flip_signs(target_sid, asof, *, version=1) -> torch.Tensor:
    """Repeatable sign per (target, as-of). The CRC low bit factorises by asset and time on fixed-width keys."""
    from hashlib import blake2b
    import zlib
    keys = (f"{s}:{int(a)}".encode() for s, a in zip(target_sid, np.asarray(asof, dtype=np.int64), strict=True))
    if version == 0:  # Legacy checkpoints keep their training objective.
        bits = [zlib.crc32(k) & 1 for k in keys]
    elif version == 1:
        bits = [blake2b(k, digest_size=1, person=b"rmf-dir-null").digest()[0] & 1 for k in keys]
    else:
        raise ValueError("unsupported direction null version")
    return torch.tensor(bits, dtype=torch.float64).mul_(2.0).sub_(1.0)


def within_day_shuffle_index(target_sid, asof, calendar) -> np.ndarray:
    """``train.null_label_shuffle="within_day"`` (research null, opt-in): for every row, the index of the row whose
    label it receives -- a cyclic shift within each (as-of, calendar) group of the batch, ordered by CRC32 of
    ``"<sid>:<asof>"`` (deterministic, no generator state).  A group of one row keeps its own label."""
    import zlib
    a = np.asarray(asof, dtype=np.int64)
    c = np.zeros_like(a) if calendar is None else np.asarray(calendar, dtype=np.int64).reshape(-1)
    key = np.array([zlib.crc32(f"{s}:{int(x)}".encode()) for s, x in zip(target_sid, a)], dtype=np.int64)
    out = np.arange(len(a))
    groups: dict = {}
    for i, g in enumerate(zip(a.tolist(), c.tolist())):
        groups.setdefault(g, []).append(i)
    for rows in groups.values():
        if len(rows) < 2:
            continue
        rows = sorted(rows, key=lambda i: (key[i], i))
        for k, i in enumerate(rows):
            out[i] = rows[(k + 1) % len(rows)]
    return out


def _null_donors(batch, cal_col):
    """Uniform assignment (including fixed points) among mature, comparable labels.

    A forced derangement anti-correlates a two-asset cohort perfectly. Keep
    unavailable rows in place, and share no RNG state with model training.
    """
    import zlib
    cal = np.asarray(batch["tgt_cat"])[:, cal_col]
    valid = np.asarray(batch["y_valid"], dtype=bool) & (np.asarray(batch["scale"]) > 0.)
    ix = np.broadcast_to(np.arange(len(cal))[:, None], valid.shape).copy()
    groups = {}
    for i, (ts, group) in enumerate(zip(batch["asof"], cal, strict=True)):
        if group > 0:
            groups.setdefault((int(ts), int(group)), []).append(i)
    for (ts, group), indices in groups.items():
        if len(indices) < 2:
            continue
        rows = np.array(sorted(indices, key=lambda i: batch["target_sid"][i]))
        for q in range(valid.shape[1]):
            eligible = rows[valid[rows, q]]
            if len(eligible) > 1:
                seed = zlib.crc32(f"perm:{ts}:{group}:{q}".encode())
                ix[eligible, q] = np.random.default_rng(seed).permutation(eligible)
    return ix


def cohort_activity(asof, calendar, valid=None, economic_ids=None) -> tuple[bool, float]:
    """Report whether two distinct assets share a mature query, as-of and known calendar,
    and the member-weighted mean group size."""
    a = np.asarray(asof, dtype=np.int64)
    c = np.zeros_like(a) if calendar is None else np.asarray(calendar, dtype=np.int64).reshape(-1)
    eligible = np.ones((len(a), 1), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    members = {}
    for i, (ts, cal) in enumerate(zip(a, c)):
        if calendar is not None and cal <= 0:
            continue
        asset = economic_ids[i] if economic_ids is not None else i
        for query in np.flatnonzero(eligible[i]):
            members.setdefault((ts, cal, query), set()).add(asset)
    sizes = np.asarray([len(g) for g in members.values()], dtype=np.float64)
    if not sizes.size:
        return False, 0.
    return bool(sizes.max() >= 2), float(np.square(sizes).sum() / sizes.sum())


def temporal_batch_order(asof: np.ndarray, permutation: np.ndarray, batch_size: int, *,
                         independent_ties: bool = True) -> np.ndarray:
    """Give each full batch a proportional sample from four parts of the training period.

    Preserve the ordinary shuffle's random priority within each stratum and within each batch.
    The incomplete batch keeps its original, uniformly sampled rows. No label or extra RNG draw is used.
    """
    full_batches, _ = divmod(len(permutation), batch_size)
    if full_batches < 2 or batch_size < 2:
        return permutation
    full = full_batches * batch_size
    eligible = permutation[:full]
    times = asof[eligible]
    if times.min() == times.max():
        return permutation
    # A tied issue can straddle two strata. Using its shuffle priority both to
    # choose the stratum and to schedule its batch biases the start of every epoch.
    # Row identity breaks ties only for membership. The epoch shuffle orders each stratum.
    chronological = np.lexsort((eligible, times)) if independent_ties else np.argsort(times, kind="stable")
    parts = []
    boundaries = np.linspace(0, batch_size, min(4, batch_size) + 1, dtype=np.int64)
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        positions = chronological[left * full_batches:right * full_batches]
        parts.append(np.sort(positions).reshape(full_batches, right - left))
    positions = np.sort(np.concatenate(parts, axis=1), axis=1)
    result = permutation.copy()
    result[:full] = eligible[positions.ravel()]
    return result


def _rank_pairs_possible(r: TrainRun, items: AnchorArray, cal_col: int) -> bool:
    return _first_mature_rank_pair(r, items, cal_col) is not None


def _first_mature_rank_pair(r: TrainRun, items: AnchorArray, cal_col: int) -> tuple[int, int] | None:
    """Find an eligible ``train.w_rank`` pair: two mature rows at the same issue
    time and the same known calendar (code > 0) from distinct economic assets (the rule of :func:`_reserve_rank_anchor`).
    ``None`` for a single instrument or for instruments without calendar metadata: the rank term has nothing to rank."""
    _, group, count = np.unique(items.asof, return_inverse=True, return_counts=True)
    peers = np.flatnonzero(count[group] > 1)
    if peers.size == 0:
        return None
    calendar, economic, mature = _rank_anchor_metadata(r, items, peers, cal_col)
    first = {}
    for i in peers[(calendar[peers] > 0) & mature[peers]]:
        key = (int(items.asof[i]), int(calendar[i]))
        j = first.setdefault(key, i)
        if economic[j] != economic[i]:
            return int(j), int(i)
    return None


def _ensure_lambdarank_cohort(perm, asof, calendar, economic, mature, batch):
    """Reserve one fully observed four-asset group without resampling the epoch."""
    if batch < 4:
        return None
    groups, local = {}, {}
    candidate = None
    for pos, row in enumerate(perm):
        if not mature[row] or calendar[row] <= 0:
            continue
        key = (asof[row], calendar[row])
        same_batch = local.setdefault((pos // batch, key), set())
        same_batch.add(economic[row])
        if len(same_batch) >= 4:
            return perm
        if candidate is None:
            positions = groups.setdefault(key, {})
            positions.setdefault(economic[row], pos)
            if len(positions) == 4:
                candidate = list(positions.values())
    if candidate is None:
        return None
    # The earliest member cannot be in a short final batch with <4 slots.
    start = candidate[0] // batch * batch
    end = min(start + batch, len(perm))
    slots = (pos for pos in range(start, end) if pos not in candidate)
    result = perm.copy()
    for source in candidate:
        if source >= end:
            dest = next(slots)
            result[dest], result[source] = result[source], result[dest]
    return result


def _repair_rank_epoch(r: TrainRun, items: AnchorArray, perm: np.ndarray, cal_col: int) -> np.ndarray:
    """Find pair metadata on duplicated decision times in the eligible epoch pool."""
    _, group, count = np.unique(items.asof, return_inverse=True, return_counts=True)
    peers = np.flatnonzero(count[group] > 1)
    calendar, economic, mature = _rank_anchor_metadata(r, items, peers, cal_col)

    if getattr(r, "rank_quartet", False):
        fixed = _ensure_lambdarank_cohort(perm, items.asof, calendar, economic, mature, r.bsz)
        if fixed is not None:
            return fixed

    def partial_pair_usable(i, j):
        # Only v2 treated a *possible* sampled horizon as a guaranteed pair.
        # v3 preserves fully mature pairs. No swap if there is no such pair.
        return r.rank_maturity_version == 2 and _rank_partial_pair_usable(r, items, i, j)

    return preserve_rank_pair(perm, items.asof, calendar, economic, mature, r.bsz,
                              partial_pair_usable=partial_pair_usable if r.rank_maturity_version >= 2 else None)


def _evaluate_epoch_selection(r: TrainRun, ema: WeightEMA | None) -> tuple:
    """The end-of-epoch selection score of the current weights: ``(sel, score, "raw" | "ema", best_state, raw score,
    EMA score)``. With an EMA both weight sets are scored and the better one kept (``train.selection_ema_only``: always
    the EMA); ``best_state`` holds the EMA weights when they win, else None (the live weights are the raw ones)."""
    net = r.net
    sel_weights, best_state, score_raw, score_ema = "raw", None, None, None
    ema_only = ema is not None and r.sel_ema_only
    if (ema is not None and not ema_only and not r.sel_cv and not getattr(r, "sel_brier_w", 0.0)
            and not bool(r.tcfg.get("selection_direction_metrics", False))
            and not float(r.tcfg.get("selection_pareto_tol", 0.0)) > 0.0     # R9-09: Pareto needs its fields
            and not bool(r.tcfg.get("stream_select", False))):
        # L5: score raw and EMA weights together in one pass over shared batches; keep the better one
        sel, score, sel_e, score_ema, ema_net = _selection_score_pair(r, ema)
        try:
            if not math.isfinite(score):
                raise _NonFiniteSelectionScore("non-finite selection score")
            score_raw = score
            if not math.isfinite(score_ema):
                raise _NonFiniteSelectionScore("non-finite EMA selection score")
            if score_ema < score:
                sel, score, sel_weights = sel_e, score_ema, "ema"
                best_state = {k: v.detach().clone() for k, v in ema_net.state_dict().items()}
        finally:
            del ema_net
    else:
        if not ema_only:
            sel, score = _selection_score(r, cv=r.sel_cv, checkpoint_objective=True)
            if not math.isfinite(score):
                raise _NonFiniteSelectionScore("non-finite selection score")
            score_raw = score
        if ema is not None:
            raw_w = ema.swap_in(net)
            lora_off = r.lora.disabled() if getattr(r, "lora", None) is not None else contextlib.nullcontext()
            try:
                with lora_off:               # the shadow holds merged weights: the LoRA hooks must not add again
                    sel_e, score_ema = _selection_score(r, cv=r.sel_cv, checkpoint_objective=True)
                if not math.isfinite(score_ema):
                    raise _NonFiniteSelectionScore("non-finite selection score")
                # ema_only: always the EMA weights; best_of (reached here only with selection_spread="cv" or "forward"):
                # the better of the two, as in the paired pass above
                if ema_only or score_ema < score:
                    sel, score, sel_weights = sel_e, score_ema, "ema"
                    with lora_off if getattr(r, "lora", None) is None else r.lora.disabled():
                        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            finally:
                WeightEMA.restore(net, raw_w)
    return sel, score, sel_weights, best_state, score_raw, score_ema


def _sub_epoch_probe(r: TrainRun, ema: WeightEMA | None, epoch: int, step_in_epoch: int, steps_per_epoch: int) -> None:
    """One ``train.eval_every_fraction`` probe inside epoch ``epoch + 1``: score the current raw / EMA weights; a new best
    updates ``best`` / ``best_epoch`` (the epoch in progress) / ``best_step`` and writes best.pt. Recorded in
    ``state["sub_evals"]``."""
    state = r.state
    sel, score, sel_weights, best_state, _, _ = _evaluate_epoch_selection(r, ema)
    improved = math.isfinite(score) and score < state["best"] - 1e-12
    state.setdefault("sub_evals", []).append({"epoch": epoch + 1, "step_in_epoch": int(step_in_epoch),
                                              "fraction": step_in_epoch / steps_per_epoch, "selection_score": score,
                                              "selection_weights": sel_weights, "improved": bool(improved)})
    if "per_dh_crps" in sel:
        state["sub_evals"][-1]["selection_scrps"] = balanced_score(r.wts, r.panel.name, sel["per_dh_crps"])
    if improved:
        state["best"], state["best_epoch"], state["best_step"] = score, epoch + 1, int(state["step"])
        if ema is not None:
            state["best_weights"] = sel_weights
        _save_ckpt(r, r.best_path, model_state=best_state)
    print(f"[trainer] {r.meta.get('system', '-')}/{r.meta.get('fold', '-')}/s{r.seed} epoch {epoch + 1} "
          f"probe {step_in_epoch}/{steps_per_epoch} selection {score:.5f} best {state['best']:.5f}", flush=True)


@torch.no_grad()
def _restore_dir_uw(r: TrainRun, ck: Mapping, source: str) -> None:
    # These optimizer parameters are not part of net.state_dict().
    if getattr(r, "dir_uw", None) is not None:
        saved = ck.get("dir_uw")
        if (not torch.is_tensor(saved) or saved.shape != r.dir_uw.shape or saved.dtype != r.dir_uw.dtype
                or not bool(torch.isfinite(saved).all())):
            raise CheckpointError(f"{source}: expected dir_uw with {r.dir_uw.numel()} scalars")
        r.dir_uw.copy_(saved)


def _restart_selected(r: TrainRun, ck: Mapping) -> None:
    """Restart Adam and EMA at the winning state, retaining the scheduler and data stream."""
    _restore_dir_uw(r, ck, "best")
    lo = getattr(r, "lora", None)
    averaged = ck["state"].get("best_weights", "raw") == "ema"
    if lo is not None and averaged:
        # A merged load resets B (and DoRA magnitudes), but leaves A in place.
        # Start it at the selected epoch, not the rejected trajectory.
        lo.load_state(ck["lora_state"])
    r.net.load_state_dict(ck["model"])
    r.opt.state.clear()
    if r.ema is not None:
        # Seed the shadow from the merged law before restoring the raw split.
        r.ema = WeightEMA(r.net, r.ema.decay)
    if lo is not None and not averaged:
        lo.load_state(ck["lora_state"])


def _joint_direction_loss(weight, loss, reference, log_variance):
    """Weight the whole likelihood, including its log-variance penalty."""
    return weight * (torch.exp(-log_variance) * loss / reference + 0.5 * log_variance)


def _run_epochs(r: TrainRun) -> dict | None:
    """The epochs of the current stage.  Returns the ``{"interrupted": True, ...}`` dict of the ``stop_after_epoch`` hook,
    else ``None`` (the stage ended: patience or its last epoch)."""
    tcfg, state, net, hooks, dev = r.tcfg, r.state, r.net, r.hooks, r.dev
    prep, panel, dcfg, lcfg, bsz = r.prep, r.panel, r.dcfg, r.lcfg, r.bsz
    if r.isolated_self_batches and panel.context_streams:
        panel = dataclasses.replace(panel, context_streams=[])
    elif r.causal_peer_context:
        # A validation-only peer is always masked, but its empty column can
        # still shift context dropout and all subsequent RNG draws.
        def published(sid):
            ps = prep.streams.get(sid)
            return ps is not None and len(ps.available) and ps.available[0] < r.train_end
        frozen = tuple(s for s in dcfg.xs_peer_universe if published(s))
        if frozen:
            # The artifact and selection retain the original frozen universe.
            dcfg = dataclasses.replace(dcfg, xs_peer_universe=frozen)
        # An entirely unpublished frozen universe must remain empty of
        # observations. Never replace it with unrelated context streams.
        retain = set(dcfg.xs_peer_universe) if not frozen else set()
        panel = dataclasses.replace(panel, context_streams=[
            sid for sid in panel.context_streams if sid in retain or published(sid)])
    opt, sched, ema = r.opt, r.sched, r.ema
    augment_context = bool(tcfg.get("context_augmentation", True))
    xs_peer_dropout = float(tcfg.get("xs_peer_dropout", 0.0)) if (dcfg.xs_stats and not augment_context) else 0.0
    w_nll, w_crps, gate_l1, loc_l2, loc_mean_l2 = r.w_nll, r.w_crps, r.gate_l1, r.loc_l2, r.loc_mean_l2
    w_brier = float(r.loss_opt["w_brier"])
    w_twcrps = float(tcfg.get("w_twcrps", 0.0))
    twcrps_tail_q = float(tcfg.get("twcrps_tail_q", 0.05))
    twcrps_side = tcfg.get("twcrps_side", "both")
    w_fz0 = float(tcfg.get("w_fz0", 0.0))
    fz0_alpha = float(tcfg.get("fz0_alpha", 0.05))
    w_ic = float(tcfg.get("w_ic", 0.0))
    w_termstruct = float(tcfg.get("w_termstruct", 0.0))
    ic_cross_section = bool(tcfg.get("ic_cross_section", False))
    w_listnet = float(tcfg.get("w_listnet", 0.0))
    w_cost_brier = float(tcfg.get("w_cost_brier", 0.0))
    cost_bps = float(tcfg.get("cost_bps", 10.0))
    sam_rho = float(tcfg.get("sam_rho", 0.0))
    amp = str(tcfg.get("amp", "") or "")
    w_sqf = float(tcfg.get("w_sqf", 0.0))
    w_mae = float(tcfg.get("w_mae", 0.0))
    w_cosdir = float(tcfg.get("w_cosdir", 0.0))
    cosdir_mode = tcfg.get("cosdir_mode", "cross_section")
    joint_uw = bool(tcfg.get("dir_uw_joint", False))
    rnad_temp = float(tcfg.get("rnad_temp", 0.05))
    w_gmadl = float(tcfg.get("w_gmadl", 0.0))
    w_grpo_dir = float(tcfg.get("w_grpo_dir", 0.0))
    grpo_beta, grpo_margin = float(tcfg.get("grpo_beta", 2.0)), float(tcfg.get("grpo_margin", 0.15))
    w_regime_balance = float(tcfg.get("w_regime_balance", 0.0))
    shock_z0 = float(tcfg.get("loss_shock_huber_z", 0.0))
    gmadl_a, gmadl_b = float(tcfg.get("gmadl_a", 5.0)), float(tcfg.get("gmadl_b", 1.0))
    if amp == "bf16" and dev.type not in ("cuda", "cpu"):
        raise TrainingError(f"train.amp='bf16' needs a cuda or cpu device, got {dev.type!r} (DirectML has no bf16 "
                            "autocast)")
    grad_ckpt = bool(tcfg.get("grad_checkpoint", False))
    accum_steps = int(tcfg.get("accum_steps", 1))
    _ensure_ext_feed(r)
    ref_max = r.loss_opt["ref_max"]
    nll_soft_cap = float(r.robust_nll_opt["nll_soft_cap"])
    nll_detach_scale = bool(tcfg.get("nll_detach_scale", False))
    null_direction_flip = bool(tcfg.get("null_direction_flip", False))
    brier_detach_scale = bool(tcfg.get("brier_detach_scale", False))
    dir_strict = bool(tcfg.get("dir_loss_strict_detach", False))
    cosdir_eps = float(tcfg.get("cosdir_eps", 1e-2))
    gmadl_demean = bool(tcfg.get("gmadl_demean", False))
    nll_beta = float(tcfg.get("nll_beta", 0.0))
    rank_detach_scale = bool(tcfg.get("rank_detach_scale", False))
    faithful = bool(tcfg.get("faithful_loc_scale_split", False))
    split_clip = bool(tcfg.get("split_grad_clip", False))
    w_lric = float(tcfg.get("w_lambdarank_ic", 0.0))
    lric_temp = float(tcfg.get("lambdarank_temperature", 1.0))
    lric_bn = bool(tcfg.get("lambdarank_beta_neutral", False))
    w_bce_dir = float(tcfg.get("w_bce_dir", 0.0))
    w_rnad = float(tcfg.get("w_rnad_dir", 0.0))
    rnad_tau = float(tcfg.get("rnad_noise_z", 0.25))
    null_shuffle = str(tcfg.get("null_label_shuffle", "off"))
    # FLSDA (opt-in, hash-neutral): asymmetric PCGrad and day-cluster weighting of the direction losses
    dir_pcgrad = bool(tcfg.get("dir_pcgrad", False))
    day_cluster_w = bool(tcfg.get("day_cluster_weight", False))
    if dir_pcgrad and (accum_steps > 1 or sam_rho > 0.0):
        raise TrainingError("train.dir_pcgrad needs train.accum_steps = 1 and train.sam_rho = 0")
    _pc_ref: list = [None]              # the probabilistic data loss of the current batch (train.dir_pcgrad)
    require_cohorts = bool(tcfg.get("rank_require_cohorts", False))
    dir_stage_epochs = int(tcfg.get("dir_stage_epochs", 0))
    ema_dir_mode = str(tcfg.get("ema_dir_mode", "shared"))
    ema_loc_decay = float(tcfg.get("ema_loc_decay", 0.9))
    w_branch_cons = float(tcfg.get("w_branch_cons", 0.0))
    w_factor_cl = float(tcfg.get("w_factor_cl", 0.0))
    factor_cl_shift = int(tcfg.get("factor_cl_shift", 5))
    factor_cl_temp = float(tcfg.get("factor_cl_temperature", 0.2))
    w_nrm_kl = float(tcfg.get("w_nrm_kl", 0.0))
    w_diff_sharpe = float(tcfg.get("w_diff_sharpe", 0.0))
    w_rev_stab = float(tcfg.get("w_rev_stability", 0.0))
    activity_power = float(tcfg.get("activity_sample_power", 0.0))
    if w_nrm_kl > 0.0 and (getattr(net, "scale_extras", None) is None or not net.scale_extras.nrm):
        raise TrainingError("train.w_nrm_kl needs net.scale_nrm_agg=true (family D)")
    if w_nrm_kl > 0.0:
        net.scale_extras.kl_on = True
    dcore = getattr(net, "dir_core", None)
    if (w_branch_cons > 0.0 or w_factor_cl > 0.0) and dcore is None:
        raise TrainingError("train.w_branch_cons / train.w_factor_cl need net.dir_core='dual_stream'")
    if w_factor_cl > 0.0 and dcore.xs is None:
        raise TrainingError("train.w_factor_cl needs net.dir_core_xs='market_gated' in relational / placebo mode")
    if dcore is not None:
        dcore.cons_on = w_branch_cons > 0.0
    # train.shape_core_detach (h21): the scale / shape stream is fitted to the residuals of the BASE location
    # (the direction-core translation subtracted, no gradient); the loss value and the location stream are unchanged.
    # Without it the trunk co-adapts its long-horizon shape to the core's in-sample shift (window-2 h21 kurtosis
    # 4.54 -> 4.13 under E1) and the small-|z| rows lose density out of sample.
    shape_core_detach = bool(tcfg.get("shape_core_detach", False))
    if shape_core_detach and (dcore is None or not faithful or net.cfg.dir_isolated_shift):
        raise TrainingError("train.shape_core_detach needs net.dir_core='dual_stream' (not isolated) and "
                            "train.faithful_loc_scale_split=true")
    if dcore is not None:
        dcore.record_shift = shape_core_detach
    nll_tail_tau = float(r.robust_nll_opt["nll_tail_tau"])
    w_rank = float(tcfg.get("w_rank", 0.0))
    joint_rel_l2 = float(tcfg.get("joint_rel_l2", 0.0))
    h_power = float(tcfg.get("horizon_loss_power", 0.0))
    h_support = getattr(r, "horizon_support", None)
    collect_loss = bool(tcfg.get("loss_diagnostics", False))
    collect_horizon = bool(tcfg.get("loss_horizon_diagnostics", False))
    if collect_horizon and not collect_loss:
        raise ValueError("train.loss_horizon_diagnostics requires train.loss_diagnostics=true")
    grad_clip = float(tcfg["grad_clip"])
    # every trained tensor (LoRA deltas live outside net.parameters()): gradient clipping and SAM see them all
    train_ps = list(net.parameters()) + (r.lora.params() if getattr(r, "lora", None) is not None else [])
    if getattr(r, "dir_uw", None) is not None:
        train_ps.append(r.dir_uw)
    temporal_batches = bool(tcfg.get("temporal_batches", False))
    rank_batch_repair = bool(tcfg.get("rank_batch_repair", False))
    if require_cohorts and not (temporal_batches or rank_batch_repair) and _needs_cohorts(tcfg):
        raise TrainingError("train.rank_require_cohorts: a cross-sectional loss is on but neither train.temporal_batches "
                            "nor train.rank_batch_repair builds same-as-of cohorts (the loss would be ~0 every batch)")
    # train.split_grad_clip: the location / direction parameters and the rest are clipped to grad_clip separately, so
    # a large scale-path gradient does not shrink the small location gradient (the default clips all jointly)
    loc_names = {n for n, _ in net.named_parameters() if _is_loc_param(n) or n.startswith("dir_core.")}
    loc_ps = [p for n, p in net.named_parameters() if n in loc_names]
    if net.cfg.dir_isolated_shift:
        # Keep the base group's clipping norm identical to standard training.
        loc_ps = list(net.dir_core.parameters())
    if split_clip or net.cfg.dir_isolated_shift:
        oth_ps = [p for p in train_ps if all(p is not q for q in loc_ps)]

        def _clip_(ps, gc, **kw):
            # Forward the CUDA step's loss / effective-scale / prediction-validity checks: without them a non-finite
            # loss or an invalid mature prediction with finite gradients would be stepped silently.
            if loc_ps:
                clip_grad_norm_stable_(loc_ps, gc, **kw)
            if oth_ps:
                clip_grad_norm_stable_(oth_ps, gc, **kw)
    else:
        _clip_ = clip_grad_norm_stable_
    # train.ema_dir_mode="raw_loc": the EMA shadow keeps the RAW location / direction weights (they start at 0 and grow;
    # an average lags them towards 0 and the shadow would win selection on scale alone)
    ema_location_names = frozenset(loc_names) if ema_dir_mode in ("raw_loc", "fast_loc") else frozenset()
    trainable0 = {n: p.requires_grad for n, p in net.named_parameters()}
    # Stage membership is distinct from optimizer LR, clipping and EMA groups.
    stage_names = loc_names
    if r.direction_stage_v2:
        stage_names = {n for n in loc_names
                       if not (n.startswith("loc_signals.") and net.mode not in ("relational", "placebo"))
                       and not (n.startswith("xs.") and not net._xs_live())}
        stage_names.update(n for n in trainable0 if n == "head.drift" or n.startswith("ret_drift."))
    stage_adapters = []
    if dir_stage_epochs and r.lora is not None:
        for name, _, a, b in r.lora.mods:
            if name + ".weight" not in stage_names:
                adapters = (a, b, r.lora.mag[name]) if r.lora.dora else (a, b)
                stage_adapters.extend(p for p in adapters if p.requires_grad)

    # ---- FLSDA-v2 (opt-in; hash-neutral) -----------------------------
    # train.dir_core_cool_epochs (ATJA): the direction core trains jointly from step 0 but its group rate follows its own
    # cosine to 0 over that many epochs; then (train.dir_core_ema_lock) its decoupled EMA (train.dir_core_ema_decay) is
    # copied in and the core is frozen while the trunk / shape keep training -- the single checkpoint selection can
    # move past the epoch where the core starts to over-fit.  The direction stage thaws it.
    # train.dir_core_tsga="post_eb" (Post-TSGA): per chronological quarter of the training anchors, an EMA of the
    # core's gradient; the Empirical-Bayes / sign-agreement gate G is applied to the AdamW step AFTER its normalisation
    # (a pre-Adam gradient gate cancels in m / sqrt(v)), and coordinates with G < 1 get extra decoupled shrinkage
    # lr * dir_core_wd * (2 - G) (Kelly, Malamud & Zhou 2024).  train.dir_core_wd alone: AdamW decay of the core group.
    cool_ep = float(tcfg.get("dir_core_cool_epochs", 0.0))
    core_ema_decay = float(tcfg.get("dir_core_ema_decay", 0.0))
    core_ema_lock = bool(tcfg.get("dir_core_ema_lock", False))
    tsga_on = str(tcfg.get("dir_core_tsga", "off")) == "post_eb"
    core_wd = float(tcfg.get("dir_core_wd", 0.0))
    v2_names = [n for n, p in net.named_parameters() if n.startswith("dir_core.") and trainable0[n]]
    if (cool_ep > 0.0 or core_ema_decay > 0.0 or core_ema_lock or tsga_on or core_wd > 0.0) and not v2_names:
        raise TrainingError("train.dir_core_cool_epochs / dir_core_ema_* / dir_core_tsga / dir_core_wd need a "
                            "trainable net.dir_core")
    if core_ema_lock and not (cool_ep > 0.0 and core_ema_decay > 0.0):
        raise TrainingError("train.dir_core_ema_lock needs train.dir_core_cool_epochs > 0 and train.dir_core_ema_decay > 0")
    if (cool_ep > 0.0 or tsga_on) and bool(tcfg.get("dir_core_deferred", False)):
        raise TrainingError("train.dir_core_cool_epochs / dir_core_tsga exclude train.dir_core_deferred")
    if tsga_on and (accum_steps > 1 or sam_rho > 0.0):
        raise TrainingError("train.dir_core_tsga needs train.accum_steps=1 and train.sam_rho=0")
    _named0 = dict(net.named_parameters())
    v2_params = [_named0[n] for n in v2_names]
    v2_live = [True]                  # False inside the direction stage (the stage trains the core as before)
    cool_total = max(1, int(round(cool_ep * float(r.lr_budget["first_epoch_updates"])))) if cool_ep > 0.0 else 0
    if (core_ema_decay > 0.0 or tsga_on) and "flsda_v2" not in state:
        state["flsda_v2"] = {"cool_t": 0, "locked": False, "tsga_t": 0}
    v2 = state.get("flsda_v2")
    if core_ema_decay > 0.0 and "ema" not in v2:
        v2["ema"] = [p.detach().clone() for p in v2_params]
    if r.resume and v2 is not None:
        # Optimizer state is migrated by PyTorch, auxiliary EMAs are our responsibility.
        for buf in [v2.get("ema"), *v2.get("tsga_g", ())]:
            if buf is None:
                continue
            if len(buf) != len(v2_params) or any(x.shape != p.shape for x, p in zip(buf, v2_params)):
                raise CheckpointError("resume: incompatible FLSDA-v2 core state")
            buf[:] = [x.to(p) for x, p in zip(buf, v2_params)]
    tsga_alpha = float(tcfg.get("dir_core_tsga_alpha", 0.12))
    tsga_tau = float(tcfg.get("dir_core_tsga_tau", 1.0))
    tsga_warm = int(tcfg.get("dir_core_tsga_warmup", 5))
    tsga_edges = (np.quantile(np.asarray(r.train_items0.asof, dtype=np.float64), [0.25, 0.5, 0.75])
                  if tsga_on else None)
    _tsga_ref: list = [None]          # (core location and skew outputs, stratum id [B])
    _tsga_gate: list = [None]
    if cool_ep > 0.0 and v2 is None:
        state["flsda_v2"] = v2 = {"cool_t": 0, "locked": False, "tsga_t": 0}
    if tsga_on:
        dcore.keep_raw = True

    def _core_locked() -> bool:
        return bool(v2 is not None and v2.get("locked"))

    def _set_core_frozen(frozen: bool) -> None:
        for n in v2_names:
            _named0[n].requires_grad_(bool(trainable0[n] and not frozen))

    def _tsga_collect(loss) -> None:
        """Post-TSGA: the per-stratum core gradients of this batch's loss, folded into the stratum EMAs; sets the gate."""
        ref, _tsga_ref[0] = _tsga_ref[0], None
        _tsga_gate[0] = None
        if ref is None or not v2_live[0] or _core_locked():
            return
        raw, sid = ref
        live = tuple(x for x in raw if x.requires_grad)
        if not live:
            return
        adjoints = torch.autograd.grad(loss, live, retain_graph=True, allow_unused=True)
        paths = [(x, v) for x, v in zip(live, adjoints) if v is not None]
        if not paths:
            return
        bufs = v2.setdefault("tsga_g", [None] * 4)
        for e_ in range(4):
            m_ = (sid == e_)
            if not bool(m_.any()):
                continue
            # A stratum estimates its mean contribution, irrespective of its batch representation.
            scale = m_.numel() / m_.sum().clamp_min(1)
            grads = [v * m_.to(v.dtype).view(-1, *([1] * (v.ndim - 1))) * scale.to(v.dtype) for _, v in paths]
            ge = torch.autograd.grad([x for x, _ in paths], v2_params, grad_outputs=grads,
                                     retain_graph=True, allow_unused=True)
            ge = [torch.zeros_like(p) if g is None else g.detach() for g, p in zip(ge, v2_params)]
            if bufs[e_] is None:
                bufs[e_] = ge
            else:
                for b_, g_ in zip(bufs[e_], ge):
                    b_.mul_(1.0 - tsga_alpha).add_(g_, alpha=tsga_alpha)
        v2["tsga_t"] = int(v2.get("tsga_t", 0)) + 1
        if v2["tsga_t"] < tsga_warm or any(b is None for b in bufs):
            return
        gate = []
        for i in range(len(v2_params)):
            g4 = torch.stack([bufs[e_][i] for e_ in range(4)])                       # [4, ...]
            mu_g = g4.mean(0)
            sd_g = g4.std(0, unbiased=True)
            w_eb = (1.0 - tsga_tau ** 2 / ((mu_g / sd_g.clamp_min(1e-30)) ** 2 + 1e-12)).clamp_min(0.0)
            agree = (g4 * torch.sign(mu_g)).amin(0) > 0
            gate.append(torch.where(agree, w_eb, torch.zeros_like(w_eb)))
        _tsga_gate[0] = gate

    def _v2_pre_step():
        if _tsga_gate[0] is None or not v2_live[0] or _core_locked():
            return None
        return [p.detach().clone() for p in v2_params]

    def _v2_post_step(snap) -> None:
        if snap is not None:
            lr_of = {}
            for g in r.opt.param_groups:
                for p in g["params"]:
                    lr_of[id(p)] = float(g["lr"])
            with torch.no_grad():
                for p, p0, gt in zip(v2_params, snap, _tsga_gate[0]):
                    if p.grad is None:
                        continue
                    lr_p = lr_of.get(id(p), 0.0)
                    p.copy_(p0 + gt * (p - p0) - lr_p * core_wd * (2.0 - gt) * p0)
        _tsga_gate[0] = None

    def _v2_after_sched() -> None:
        """ATJA: the core group's cosine factor, its EMA, the lock (once)."""
        if v2 is None or not v2_live[0]:
            return
        if _core_locked():
            # The global scheduler just recomputed every group's rate.
            for group in r.opt.param_groups:
                if group.get("dir_core_group"):
                    group["lr"] = 0.0
            r.sched._last_lr = [g["lr"] for g in r.opt.param_groups]
            return
        if core_ema_decay > 0.0:
            with torch.no_grad():
                for e_, p in zip(v2["ema"], v2_params):
                    e_.mul_(core_ema_decay).add_(p.detach(), alpha=1.0 - core_ema_decay)
        if not cool_total:
            return
        v2["cool_t"] = t_ = int(v2["cool_t"]) + 1
        f_ = 0.5 * (1.0 + math.cos(math.pi * min(t_, cool_total) / cool_total))
        for g in r.opt.param_groups:
            if g.get("dir_core_group"):
                g["lr"] = g["lr"] * f_
        v2["rate_sync"] = True
        # Checkpoint the actual post-envelope rates, just as observe() does after a plateau.
        r.sched._last_lr = [g["lr"] for g in r.opt.param_groups]
        if t_ >= cool_total:
            if core_ema_lock:
                with torch.no_grad():
                    for e_, p in zip(v2["ema"], v2_params):
                        p.copy_(e_)
            v2["locked"] = True
            v2["locked_step"] = int(state["step"])
            _set_core_frozen(True)

    def _set_dir_stage(on: bool) -> None:
        """train.dir_stage_epochs: in the last N epochs only location / direction parameters receive gradients."""
        if on and not any(trainable0[n] for n in stage_names):
            raise TrainingError("train.dir_stage_epochs requires trainable location or direction parameters")
        for n, p in net.named_parameters():
            if n not in stage_names and trainable0[n]:
                p.requires_grad_(not on)
        for p in stage_adapters:
            p.requires_grad_(not on)
    plateau_restart_best = bool(tcfg.get("plateau_restart_best", False))
    restart_warm = int(tcfg.get("plateau_restart_warmup_steps", 0))     # (opt-in, hash-neutral 0)
    stall_limit = int(tcfg.get("validation_stall_limit", 0))
    cal_col = CATEGORY_FIELDS.index("calendar_id")
    is_cuda = dev.type == "cuda"
    xs_live = net._xs_live()
    xs_n_groups = net.xs.n_groups if xs_live else 0
    cal_range = (torch.arange(r.ncfg.cat_vocab_sizes[2], device=dev)
                 if loc_mean_l2 > 0.0 and len(r.ncfg.cat_vocab_sizes) > 2 and r.ncfg.cat_vocab_sizes[2] > 1
                 else None)
    econ_of_sid = {sid: prep.meta.economic_id(split_stream_id(sid)[0]) for sid in prep.streams}
    if w_factor_cl > 0:
        econ_index = {key: i for i, key in enumerate(sorted(set(econ_of_sid.values())))}
    stop_after = hooks.get("stop_after_epoch")
    anchor_cache: list = [None, None]     # [(stage, anchor id), anchor_penalty pairs]
    ewc_lambda = float(tcfg.get("ewc_lambda", 0.0))
    ewc_state: list = [None, None]        # [diagonal Fisher of the parent, parent tensors] (update.ewc_lambda)

    def _direction_tails(logits, mu, sigma, upper, lower):
        if r.aux_direction_version:
            return D.gmm_prob_above(logits, mu, sigma, upper), D.gmm_cdf(logits, mu, sigma, lower)
        # Retain the original rounding of optimizer trajectories in legacy runs.
        from .tailrisk import gmm_cdf_pdf
        return 1.0 - gmm_cdf_pdf(logits, mu, sigma, upper)[0], gmm_cdf_pdf(logits, mu, sigma, lower)[0]

    def _forward_train(tb):
        if grad_ckpt and net.training:
            from torch.utils.checkpoint import checkpoint

            def checked_forward(b):
                # Non-reentrant backward may leave the forward early. Keep auxiliary losses in the
                # returned graph, never in a module field after recomputation (EMA clones the net).
                try:
                    out = net(b, _check_xs_group=False) if (is_cuda and xs_live) else net(b)
                    return out, (dcore.last_cons if w_branch_cons else None), (
                        net.scale_extras.last_kl if w_nrm_kl else None)
                finally:
                    if w_branch_cons:
                        dcore.last_cons = None
                    if w_nrm_kl:
                        net.scale_extras.last_kl = None

            out, cons, kl = checkpoint(checked_forward, tb, use_reentrant=False)
            if w_branch_cons:
                dcore.last_cons = cons
            if w_nrm_kl:
                net.scale_extras.last_kl = kl
            return out
        return net(tb, _check_xs_group=False) if (is_cuda and xs_live) else net(tb)

    def _backward_dir(loss):
        """``loss.backward()``; with train.dir_pcgrad the gradient of the direction part g_d = grad(loss - L_prob) is
        projected off the probabilistic gradient g_p = grad(L_prob) when they conflict (<g_d, g_p> < 0; asymmetric
        PCGrad, Yu et al. 2020): g = g_p + g_d - min(0, <g_d, g_p>) / |g_p|^2 g_p.  g_p itself is never changed."""
        if tsga_on:
            _tsga_collect(loss)
        lp = _pc_ref[0]
        _pc_ref[0] = None
        if lp is None or not lp.requires_grad:
            loss.backward()
            return
        ps = [p for p in train_ps if p.requires_grad]
        ld = loss - lp
        if not ld.requires_grad:
            loss.backward()
            return
        gp0 = torch.autograd.grad(lp, ps, retain_graph=True, allow_unused=True)
        gd0 = torch.autograd.grad(ld, ps, allow_unused=True)
        gp = [torch.zeros_like(p) if g is None else g for g, p in zip(gp0, ps)]
        gd = [torch.zeros_like(p) if g is None else g for g, p in zip(gd0, ps)]
        for p, a0, b0, a, b in zip(ps, gp0, gd0, gp, pcgrad_project(gp, gd)):
            # R9-07: a parameter neither loss reaches keeps grad None (no AdamW decay / momentum step from a zero)
            p.grad = None if (a0 is None and b0 is None) else a + b

    def _compute_batch_loss(batch: Mapping, h_q: np.ndarray, *, fisher=False) -> tuple:
        """Forward one training batch and form its loss (data terms, rank term, penalties) without stepping. Returns the
        tensors the step and the loss diagnostics read, and the pair count (a device scalar on CUDA/ROCm).
        Only the primary step counts pairs, never the Fisher probe or SAM replay."""
        if is_cuda and xs_live:
            _validate_xs_groups(batch, net.xs_col, xs_n_groups)
        tb = batch_to_torch(batch, dev)
        if null_direction_flip:
            # train.null_direction_flip (research null, opt-in): every training label of a (target, as-of) row gets one
            # deterministic random sign.  Magnitudes, hence the scale signal, survive; any learnable direction does not.
            # Selection and calibration keep the true labels, so a direction gain over this null is direction learned.
            tb = dict(tb)
            signs = direction_flip_signs(batch["target_sid"], batch["asof"], version=r.direction_null_version)
            tb["y"] = tb["y"] * signs.to(tb["y"])[:, None]
        if null_shuffle == "within_day":
            src = torch.as_tensor(_null_donors(batch, cal_col), device=tb["y"].device)
            tb = dict(tb)
            sc_src = tb["scale"].gather(0, src)
            ok = tb["y_valid"] & tb["y_valid"].gather(0, src) & (sc_src > 0) & (tb["scale"] > 0)
            donor = tb["y"].gather(0, src)
            tb["y"] = torch.where(ok, donor * tb["scale"] / torch.where(ok, sc_src, torch.ones_like(sc_src)),
                                  torch.zeros_like(tb["y"]))
            tb["y_valid"] = ok
        if amp == "bf16":       # train.amp (opt-in): bf16 autocast of the forward; every loss term in float32
            with torch.autocast(device_type=dev.type if hasattr(dev, "type") else str(dev).split(":")[0],
                                dtype=torch.bfloat16):
                out_ = _forward_train(tb)
            out_ = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in out_.items()}
        else:
            out_ = _forward_train(tb)
        if tsga_on and not fisher and "_dir_raw" in out_:
            sid_ = np.searchsorted(tsga_edges, np.asarray(tb["asof"] if "asof" in tb else batch["asof"],
                                                         dtype=np.float64), side="right")
            _tsga_ref[0] = (out_["_dir_raw"], torch.as_tensor(sid_, device=out_["_dir_raw"][0].device))
        dir_score = out_.get("dir_score")
        if dir_score is not None:
            out_["mu"] = out_["dir_base_mu"]
            if "dir_base_q" in out_:
                out_["sqf_q"] = out_["dir_base_q"]
        valid, loss_y, eff, z, mult, logits_, mu_, sigma_, domain_ok = loss_inputs(tb, out_)
        check_now = fisher or not is_cuda or accum_steps > 1 or sam_rho > 0.0
        if check_now and w_rank > 0.0 and not bool(torch.isfinite(eff).all()):
            where = "Fisher probe" if fisher else f"epoch {epoch} step {state['step']}"
            raise TrainingScaleError(f"non-finite effective scale at {where}")
        if check_now and not bool(domain_ok):
            where = "Fisher probe" if fisher else f"epoch {epoch} step {state['step']}"
            raise TrainingPredictionError(f"invalid prediction or scale on a mature label at {where}")
        # The mixture is a density of z = y / eff.  The loss is taken in the standardisation y / scale (the model's
        # own scale; the evaluation protocol one only for the close estimator -- train.loss_scale below): NLL gains the
        # Jacobian log(scale_mult) and CRPS the factor scale_mult.  Without them the loss could be lowered by
        # inflating scale_mult alone.  B/C: scale_mult == 1, log 1 = 0 and *1 are exact.
        # SHASH is projected once in Net.forward. All objectives use that same mixture.
        core_shift = None
        if shape_core_detach and "_dir_shift" in out_:
            core_shift = torch.where(valid, out_["_dir_shift"].to(mu_.dtype), torch.zeros_like(valid, dtype=mu_.dtype))
            core_shift = core_shift.unsqueeze(-1).detach()
        need_w = bool(w_crps or w_brier > 0.0 or w_rank > 0.0 or loc_l2 > 0.0 or loc_mean_l2 > 0.0)
        probs = D.mixture_weights(logits_) if need_w else None
        raw_nll_z = ref = None
        n_pairs = 0
        lambda_pairs = 0
        if w_nll:
            # train.nll_detach_scale: the same NLL value; its gradient reaches the mixture (logits, mu,
            # sigma) but not scale_mult, which CRPS (+ Brier / rank) alone then fits
            mult_nll = mult.detach() if nll_detach_scale else mult
            z_nll = loss_y / eff.detach() if nll_detach_scale else z
            z_loc = loss_y / eff.detach()
            if faithful:
                # train.faithful_loc_scale_split (Stirn et al. 2023): the same value; the scale / shape stream sees the
                # mixture location detached, the location stream sees logits / spreads / eff detached
                mu_sc, mu_lc = _faithful_mu(logits_, mu_)
                nll_z = D.gmm_nll(logits_, mu_sc, sigma_, z_nll)
                if core_shift is not None:
                    nll_b = D.gmm_nll(logits_, mu_sc - core_shift, sigma_, z_nll)
                    nll_z = nll_z.detach() + (nll_b - nll_b.detach())
                nll_l = D.gmm_nll(logits_.detach(), mu_lc, sigma_.detach(), z_loc)
                nll_z = nll_z + (nll_l - nll_l.detach())
            else:
                nll_z = D.gmm_nll(logits_, mu_, sigma_, z_nll)
            if nll_soft_cap > 0.0:
                if loss_diag is not None:
                    raw_nll_z = nll_z.detach()
                nll_z = temper_nll_z(nll_z, nll_soft_cap, nll_tail_tau)
            nll = nll_z + torch.log(mult_nll)
        else:
            nll = None
        if w_crps and faithful:
            mu_sc, mu_lc = _faithful_mu(logits_, mu_)
            crps_l = D.gmm_crps(logits_.detach(), mu_lc, sigma_.detach(), loss_y / eff.detach(),
                                _w=probs.detach()) * mult.detach()
            crps = D.gmm_crps(logits_, mu_sc, sigma_, z, _w=probs) * mult
            if core_shift is not None:
                crps_b = D.gmm_crps(logits_, mu_sc - core_shift, sigma_, z, _w=probs) * mult
                crps = crps.detach() + (crps_b - crps_b.detach())
            crps = crps + (crps_l - crps_l.detach())
        else:
            crps = D.gmm_crps(logits_, mu_, sigma_, z, _w=probs) * mult if w_crps else None
        if ref_max is not None:
            # G3 train.loss_scale="reference" (rmf.loss_options): the loss in the selection's standardisation
            # y / b_ref -- r = b_model / b_ref (point-in-time features, float64, no gradient, clamped):
            # NLL + log r, CRPS * r
            ref = torch.as_tensor(reference_ratio(prep, batch, h_q, ref_max), dtype=mult.dtype,
                                  device=mult.device)
            if nll is not None:
                nll = nll + torch.log(ref)
            if crps is not None:
                crps = crps * ref
        if nll is not None and nll_beta > 0.0:
            nll = nll * beta_nll_weight(logits_, mu_, sigma_, eff, valid, nll_beta)
        if nll is None:
            per = w_crps * crps
        elif crps is None:
            per = w_nll * nll
        else:
            per = w_nll * nll + w_crps * crps
        # Fisher belongs to the fixed parent. Learned loss scales start at
        # zero and a resumed child's values must not change that reference.
        uw = getattr(r, "dir_uw", None)
        if fisher and uw is not None:
            uw = torch.zeros_like(uw)
        if joint_uw:
            # Fixed reference: expected NLL and CRPS of a calibrated standard normal in z units.
            # A batch-dependent divisor would change the relative influence of market regimes.
            base_ref = w_nll * (1 + math.log(2 * math.pi)) / 2 + w_crps / math.sqrt(math.pi)
            base_s = 2.5 * torch.tanh(uw[3] / 2.5)
            per = per * torch.exp(-base_s) / base_ref
        brier_term = None
        if w_brier > 0.0:      # E1 train.w_brier: Brier score of p_up from the same mixture
            # train.brier_detach_scale: the component spreads get no Brier gradient (p_up is moved by the locations
            # and weights only; Brier cannot buy sharpness by shrinking sigma against the NLL / CRPS fit)
            brier_term = w_brier * D.gmm_brier_up(logits_, mu_, sigma_.detach() if brier_detach_scale or dir_strict else sigma_,
                                                  loss_y, _w=probs)
            per = per + brier_term
        if w_twcrps > 0.0:     # train.w_twcrps: threshold-weighted CRPS (dist.gmm_twcrps), z units like CRPS
            # threshold fixed in the base standardisation y / scale (it does not move with the predicted scale_mult)
            # (train.loss_scale="reference": in the selection's standardisation y / b_ref, as CRPS * r)
            base_tw = (eff / mult).detach()                  # the masked-safe base scale
            mtw = mult
            if ref is not None:
                base_tw, mtw = base_tw / ref, mult * ref
            mtw = mtw.unsqueeze(-1)
            per = per + w_twcrps * D.gmm_twcrps(logits_, mu_ * mtw, sigma_ * mtw, loss_y / base_tw,
                                                tail_q=twcrps_tail_q, side=twcrps_side)
        if w_fz0 > 0.0:        # train.w_fz0: two-tailed FZ0 joint (VaR, ES) score of the mixture (rmf.tailrisk)
            from .tailrisk import gmm_fz0
            m_fz = mult
            if ref is not None:
                m_fz = m_fz * ref
            per = per + w_fz0 * gmm_fz0(logits_, mu_, sigma_, z, alpha=fz0_alpha, mult=m_fz)
        if w_sqf > 0.0 and "sqf_q" in out_:
            # train.w_sqf: CRPS of the coherent spline quantile layer (exact O(L) body + GPD tails), z units like CRPS
            from .fast_crps import sqf_gpd_crps
            q, xi, tq = out_["sqf_q"], out_["sqf_xi"], out_["sqf_tau"].to(z.dtype)
            lo_s = tq[0] * (q[..., 1] - q[..., 0]) / (tq[1] - tq[0])
            hi_s = (1 - tq[-1]) * (q[..., -1] - q[..., -2]) / (tq[-1] - tq[-2])
            per = per + w_sqf * sqf_gpd_crps(tq, q, z, lo_s, xi[..., 0], hi_s, xi[..., 1]) * (
                mult if ref is None else mult * ref)
        if shock_z0 > 0.0:
            # train.loss_shock_huber_z = z0: rows whose realised return is beyond z0 base-scale units weigh z0 / |z|
            # (a Huber-like bounded influence of shock bars on the gradient; selection and evaluation unchanged)
            zs = (loss_y / (eff / mult).detach().clamp_min(1e-12)).abs()
            per = per * torch.where(valid, (shock_z0 / zs.clamp_min(1e-12)).clamp(max=1.0), torch.ones_like(zs))
        if activity_power > 0.0:
            # train.activity_sample_power: rows weigh (a / mean a)^p, a = mean over the last 5 observed target bars of
            # max(range, |ret|) in units of the previous bar's vol (as-of information only); mean weight 1 over rows
            ax = tb["tgt_x"][:, -5:]
            am = tb["tgt_mask"][:, -5:] & torch.isfinite(ax[..., 0]) & torch.isfinite(ax[..., 1])
            act = torch.where(am, torch.maximum(ax[..., 1].abs(), ax[..., 0].abs()), torch.zeros_like(ax[..., 0]))
            act = act.sum(-1) / am.sum(-1).clamp_min(1) + 0.1
            rw = valid.any(-1)
            wa = (act / act[rw].mean().clamp_min(1e-6)).pow(activity_power) if bool(rw.any()) else torch.ones_like(act)
            wa = torch.where(rw, wa, torch.zeros_like(wa))
            wa = wa / (wa.sum() / rw.sum().clamp_min(1)).clamp_min(1e-12)
            per = per * wa.detach().to(per.dtype).unsqueeze(-1)
        nv = valid.sum()
        loss = horizon_loss_mean(per, valid, tb["queries"], h_power, h_support)
        if joint_uw:
            loss = loss + 0.5 * base_s * valid.any()
        _pc_ref[0] = loss if dir_pcgrad else None
        if w_mae > 0.0 and "mae" in tb:
            # train.w_mae: pinball loss of the realised intra-horizon drawdown against the Brownian-reflection
            # quantiles of the running minimum implied by the mixture sd: Q_D(tau) = sd * Phi^-1(tau / 2) <= min(0, Q_r)
            vf = valid.to(z.dtype)
            quantiles = _drawdown_quantiles(logits_, mu_, sigma_, eff)
            mae_t = tb["mae"].to(z.dtype)
            pin = 0.0
            for i, tau in enumerate(_DRAWDOWN_TAUS):
                e = mae_t - quantiles[..., i]
                pin = pin + torch.maximum(tau * e, (tau - 1) * e)
            loss = loss + w_mae * (pin / 3 * vf).sum() / vf.sum().clamp_min(1.0)
        if w_ic > 0.0 or w_listnet > 0.0:
            vf = valid.to(z.dtype)
            if dir_strict:
                # train.dir_loss_strict_detach: IC / ListNet on the z-unit mean against the outcome in the detached
                # standardisation -- the risk-adjusted direction; the scale branch cannot raise the IC by ranking eff
                sc_i = eff.detach().clamp_min(1e-12)
                pm = (torch.softmax(logits_, -1) * mu_).sum(-1)
                ic_y = torch.where(valid, loss_y / sc_i, torch.zeros_like(sc_i))
            else:
                pm = (torch.softmax(logits_, -1) * mu_).sum(-1) * eff
                ic_y = loss_y
            gid = ng = None
            if ic_cross_section or w_listnet > 0.0:
                gid, ng, keep_cs = _cs_groups(
                    batch["asof"], valid, z.device,
                    batch["tgt_cat"][:, cal_col] if "tgt_cat" in batch else None,
                    [econ_of_sid[sid] for sid in batch["target_sid"]] if "target_sid" in batch else None)
                vf_cs = vf * keep_cs.to(vf.dtype)
        if w_ic > 0.0:
            # train.w_ic: 1 - Pearson IC of the mixture mean (return units) with y over valid rows; with
            # train.ic_cross_section both are demeaned within (as-of, query) cohorts first: a market-neutral
            # (cohort-mean residual) IC, the cross-sectional direction signal
            loss = loss + w_ic * _ic_term(pm, ic_y, vf_cs if ic_cross_section else vf, gid if ic_cross_section else None, ng)
        if w_listnet > 0.0:    # train.w_listnet: ListNet top-one cross entropy within (as-of, query) cohorts
            loss = loss + w_listnet * _listnet(pm, ic_y, vf_cs, gid, ng)
        if w_cosdir > 0.0 or w_gmadl > 0.0 or w_grpo_dir > 0.0:
            # direction losses on the mixture mean / tail probabilities in the DETACHED standardisation (z units): the
            # scale branch receives no direction gradient (the mean is taken in z units directly: a factor
            # eff / eff.detach() is 1 forward but would pass d m / d eff = m / eff back to the scale branch)
            vf_d = valid.to(z.dtype)
            sc_d = eff.detach().clamp_min(1e-12)
            zero_d = torch.zeros_like(sc_d)
            m_d = torch.where(valid, (torch.softmax(logits_, -1) * mu_).sum(-1), zero_d)
            y_d = torch.where(valid, loss_y / sc_d, zero_d)
            gid_d = ng_d = vf_c = None
            if (w_cosdir > 0.0 and cosdir_mode != "horizon") or w_grpo_dir > 0.0 or (w_gmadl > 0.0 and gmadl_demean):
                gid_d, ng_d, keep_d = _cs_groups(
                    batch["asof"], valid, z.device,
                    batch["tgt_cat"][:, cal_col] if "tgt_cat" in batch else None,
                    [econ_of_sid[sid] for sid in batch["target_sid"]] if "target_sid" in batch else None)
                vf_c = vf_d * keep_d.to(vf_d.dtype)
            dir_terms = []                                   # (index, user weight, loss >= 0, zero-forecast baseline)
            if w_cosdir > 0.0 and cosdir_mode != "horizon":
                # train.w_cosdir: 1 - soft cosine of the (as-of, calendar, query)-cohort-demeaned mean with the
                # demeaned, 3-z-clipped outcome: the common market move cannot be learned as "direction"
                mc = _group_demean(m_d, vf_c, gid_d, ng_d)
                yc = _group_demean(y_d, vf_c, gid_d, ng_d).clamp(-3.0, 3.0)
                den = torch.sqrt(((mc * mc).sum() + cosdir_eps * vf_c.sum()) * (yc * yc).sum() + 1e-12)
                # a batch without a cohort of >= 2 assets (demeaned outcome energy 0) adds exactly nothing, neither
                # to the loss nor to the uncertainty weight (a constant 1 - 0 / eps would pull s with no data)
                cs_on = ((yc * yc).sum() > 0).to(z.dtype)
                cosine_loss = cs_on * (1.0 - (mc * yc).sum() / den)
                cosine_on = cs_on
            if w_cosdir > 0.0 and cosdir_mode != "cross_section":
                from .horizon_loss import horizon_direction_cosine
                # Adjacent cumulative returns must use common return units before differencing.
                hl, h_on = horizon_direction_cosine(m_d * sc_d, loss_y, tb["queries"], valid)
                if cosdir_mode == "both":
                    cosine_loss = (cosine_loss + hl) / (cosine_on + h_on.to(z.dtype)).clamp_min(1)
                    cosine_on = torch.maximum(cosine_on, h_on.to(z.dtype))
                else:
                    cosine_loss, cosine_on = hl, h_on.to(z.dtype)
            if w_cosdir > 0.0:
                dir_terms.append((0, w_cosdir, cosine_loss, 1.0, cosine_on))
            if w_gmadl > 0.0:
                # train.w_gmadl: E[|y|^b sigmoid(-a y m)] >= 0 (the GMADL gradient; |y|^b smoothed at 0 for b < 1)
                # train.gmadl_demean: on the (as-of, calendar, query)-cohort-demeaned mean and outcome (rows outside a
                # cohort of >= 2 assets drop out): the cross-sectional direction, not the common market move
                m_g, y_g, vf_g = m_d, y_d, vf_d
                if gmadl_demean:
                    vf_g = vf_c
                    if r.aux_direction_version:
                        counts = vf_c.new_zeros(ng_d).index_add_(0, gid_d.reshape(-1), vf_c.reshape(-1))
                        vf_g = vf_c * (counts[gid_d] >= 2)
                    m_g, y_g = _group_demean(m_d, vf_g, gid_d, ng_d), _group_demean(y_d, vf_g, gid_d, ng_d)
                ay = (y_g * y_g + 1e-12).pow(0.5 * gmadl_b)
                nv_d = vf_g.sum().clamp_min(1.0)
                lg = (torch.sigmoid(-gmadl_a * y_g * m_g) * ay * vf_g).sum() / nv_d
                on_gm = (vf_g.sum() > 0).to(z.dtype) if gmadl_demean else None
                dir_terms.append((1, w_gmadl, lg, max(float((0.5 * ay * vf_g).sum().detach() / nv_d), 1e-12), on_gm))
            if w_grpo_dir > 0.0:
                # train.w_grpo_dir: cost-aware cross-sectional preference loss on log P(up) - log P(down); its value at
                # equal scores is softplus(margin) (the UW baseline); 0 without a qualifying pair
                from .rank_loss import grpo_simpo_direction_loss
                c_g = cost_bps * 1e-4
                sg_g = sigma_.detach() if dir_strict else sigma_      # strict: the preference moves locations / weights
                p_up, p_dn = _direction_tails(logits_, mu_, sg_g, math.log1p(c_g) / sc_d, math.log1p(-c_g) / sc_d)
                score_g = torch.log(p_up.clamp_min(0.0) + 1e-6) - torch.log(p_dn.clamp_min(0.0) + 1e-6)
                lg_g, on_g = grpo_simpo_direction_loss(
                    score_g, torch.where(valid, loss_y, zero_d), gid_d, vf_c > 0, math.log1p(c_g),
                    beta=grpo_beta, margin=grpo_margin, return_active=True)
                baseline = (math.log1p(math.exp(grpo_margin)) if grpo_margin < 700.
                            else grpo_margin + math.log1p(math.exp(-grpo_margin)))
                dir_terms.append((2, w_grpo_dir, lg_g, baseline, on_g.to(z.dtype)))
            for i_t, w_t, l_t, l0_t, on_t in dir_terms:
                if uw is not None:
                    # Kendall weighting of the baseline-normalised loss with the user weight OUTSIDE (it is kept):
                    # w (exp(-s) L / L0 + s + ln L0) / 2, s = 2.5 tanh(s~ / 2.5) (smooth bound, no dead clamp); a term
                    # with no data in this batch (on_t = 0) leaves s untouched
                    l0_t = max(float(l0_t), 1e-12)
                    s_t = 2.5 * torch.tanh(uw[i_t].to(z.dtype) / 2.5)
                    if joint_uw:
                        if r.joint_uw_version:
                            uw_t = _joint_direction_loss(w_t, l_t, l0_t, s_t)
                        else:  # resumed pre-fix runs only
                            uw_t = w_t * torch.exp(-s_t) * l_t / l0_t + 0.5 * s_t
                        loss = loss + (uw_t if on_t is None else on_t * uw_t)
                    else:
                        uw_t = 0.5 * (torch.exp(-s_t) * l_t / l0_t + s_t + math.log(l0_t))
                        loss = loss + w_t * (uw_t if on_t is None else on_t * uw_t)
                else:
                    loss = loss + w_t * l_t
        if w_regime_balance > 0.0 and "regime_pi" in out_:
            # train.w_regime_balance: E * sum_e (mean_b(pi_e) - 1/E)^2 (0 at uniform use, E - 1 when one expert takes all)
            pi_b = out_["regime_pi"]
            loss = loss + w_regime_balance * pi_b.shape[-1] * ((pi_b.mean(0) - 1.0 / pi_b.shape[-1]) ** 2).sum()
        if w_cost_brier > 0.0:
            # train.w_cost_brier: two-sided Brier at the decision thresholds r > log1p(k c), r < log1p(-k c), k = 1, 2
            # (c = train.cost_bps; the decision rule's own thresholds), thresholds in the DETACHED standardisation (no
            # direction gradient into the scale branch), horizon-weighted like the main loss
            c = cost_bps * 1e-4
            eff_cb = eff.detach().clamp_min(1e-12)
            sigma_cb = sigma_.detach() if dir_strict else sigma_
            cb = 0.0
            for k_c in (1.0, 2.0):
                t_up, t_dn = math.log1p(k_c * c), math.log1p(-k_c * c)
                p_above, p_below = _direction_tails(logits_, mu_, sigma_cb, t_up / eff_cb, t_dn / eff_cb)
                cb = cb + (p_above - (loss_y > t_up).to(z.dtype)) ** 2 + (p_below - (loss_y < t_dn).to(z.dtype)) ** 2
            cb = torch.where(valid, 0.25 * cb, torch.zeros_like(cb))
            loss = loss + w_cost_brier * horizon_loss_mean(cb, valid, tb["queries"], h_power, h_support)
        if w_termstruct > 0.0:  # train.w_termstruct: return-unit variance non-decreasing over horizons (rmf.termstruct_consistency)
            from .termstruct_consistency import termstruct_penalty
            hz = torch.as_tensor(np.asarray(h_q), dtype=z.dtype, device=z.device).expand_as(z)
            # return-unit scale with the model's own scale_mult live (head_scale="unit" moves all scale through it)
            sc_ts = (eff / mult).detach() * mult
            loss = loss + w_termstruct * termstruct_penalty(logits_, mu_, sigma_, hz, valid, sc_ts,
                                                            delays=tb["queries"][..., 0])
        data_loss = loss.detach() if loss_diag is not None else None
        rank_term = None
        if w_rank > 0.0:
            # train.rank_detach_scale: the pairwise score (m_i s_i - m_j s_j) / sqrt(s_i^2 + s_j^2) ranks with the
            # effective scales held fixed -- the scale branch cannot win pairs by stretching s
            eff_rank = eff.detach() if rank_detach_scale or dir_strict else eff
            if is_cuda:
                rank, n_pairs = cohort_rank_loss(
                    logits_, mu_, eff_rank, loss_y, valid,
                    batch["asof"], batch["tgt_cat"][:, cal_col],
                    batch["target_sid"], economic_ids=[econ_of_sid[sid] for sid in batch["target_sid"]],
                    return_tensor_count=True, _check_finite=False, _probs=probs)
                loss = loss + w_rank * rank
            else:
                rank, n_pairs = cohort_rank_loss(
                    logits_, mu_, eff_rank, loss_y, valid,
                    batch["asof"], batch["tgt_cat"][:, cal_col],
                    batch["target_sid"], economic_ids=[econ_of_sid[sid] for sid in batch["target_sid"]],
                    _probs=probs)
                loss = loss + w_rank * rank
        if w_bce_dir > 0.0 or w_rnad > 0.0 or w_lric > 0.0:
            # direction losses, all on the z-unit mixture with sigma / eff detached (no scale gradient)
            vf_n = valid.to(z.dtype)
            if day_cluster_w:
                vf_n = vf_n * _day_cluster_weights(batch, valid, cal_col).to(z.dtype)
            sc_n = eff.detach().clamp_min(1e-12)
            y_n = torch.where(valid, loss_y / sc_n, torch.zeros_like(sc_n))
            m_n = (torch.softmax(logits_, -1) * mu_).sum(-1)
            if w_bce_dir > 0.0:
                # train.w_bce_dir: binary cross-entropy of p_up = 1 - F(0) against 1[y > 0] (strictly proper)
                bce = _direction_bce(logits_, mu_, sigma_, loss_y)
                loss = loss + w_bce_dir * (bce * vf_n).sum() / vf_n.sum().clamp_min(1.0)
            if w_rnad > 0.0:
                # train.w_rnad_dir: noise-gated direction loss -- moves below rnad_noise_z (z units) are faded out by a
                # soft gate, larger ones penalise a wrong-signed mean by softplus(-sign(y) m / rnad_temp) with a bounded
                # (Charbonnier) magnitude weight |y| / sqrt(1 + y^2)
                loss = loss + w_rnad * _rnad_direction_loss(m_n, y_n, vf_n, rnad_tau, rnad_temp)
            if w_lric > 0.0:
                gid_l, _, keep_l = _cs_groups(
                    batch["asof"], valid, z.device,
                    batch["tgt_cat"][:, cal_col] if "tgt_cat" in batch else None,
                    [econ_of_sid[sid] for sid in batch["target_sid"]] if "target_sid" in batch else None)
                v_l = valid & keep_l
                t_l = y_n
                if lric_bn:
                    # train.lambdarank_beta_neutral: rank y - beta_i * cohort mean(y), beta_i from the row's own past
                    # bars against the cohort's mean past bars (history only; shrunk towards 1)
                    _, _, historical = _cs_groups(batch["asof"], torch.ones_like(valid[:, :1]), z.device,
                                                  batch["tgt_cat"][:, cal_col],
                                                  [econ_of_sid[sid] for sid in batch["target_sid"]])
                    t_l = beta_neutral_target(y_n, v_l, gid_l, batch["tgt_pair_z"], batch["tgt_pair_obs"],
                                              history_member=historical[:, 0])
                lric, lambda_pairs = cohort_lambdarank_ic_loss(m_n, t_l, v_l, gid_l, temperature=lric_temp)
                loss = loss + w_lric * lric
        if w_branch_cons > 0.0 and dcore.last_cons is not None:
            # train.w_branch_cons: stop-gradient consistency of the direction core's blocks / experts (dir_core.py)
            loss = loss + w_branch_cons * dcore.last_cons.to(loss.dtype)
            dcore.last_cons = None
        if w_factor_cl > 0.0:
            # train.w_factor_cl: temporal residual contrast of the cross-sectional representation (dir_core.py)
            ids = torch.tensor([econ_index[econ_of_sid[sid]] for sid in batch["target_sid"]], device=dev)
            previous = batch.get("factor_previous")
            if previous is not None:
                loss = loss + w_factor_cl * dcore.factor_contrastive(
                    tb, None, shift=factor_cl_shift, temperature=factor_cl_temp, economic_ids=ids,
                    previous_batch=batch_to_torch(previous, dev),
                    previous_rows=torch.as_tensor(batch["factor_rows"], device=dev)).to(loss.dtype)
        if w_nrm_kl > 0.0 and net.scale_extras.last_kl is not None:
            # train.w_nrm_kl: KL of the learned realised-measure weights to uniform (models/dir_extras.ScaleExtras)
            loss = loss + w_nrm_kl * net.scale_extras.last_kl.to(loss.dtype)
            net.scale_extras.last_kl = None
        if w_diff_sharpe > 0.0:
            # train.w_diff_sharpe: minus the Sharpe ratio of soft positions tanh(2 m) on the 5-z-clipped outcome, m the
            # mixture mean in the detached standardisation (location only).  Positions are demeaned within (as-of,
            # calendar, query) cohorts of >= 2 assets (dollar neutral); without any such cohort, the raw positions.
            sc_s = eff.detach().clamp_min(1e-12)
            m_s = torch.where(valid, (torch.softmax(logits_, -1) * mu_).sum(-1), torch.zeros_like(sc_s))
            y_s = torch.where(valid, loss_y / sc_s, torch.zeros_like(sc_s)).clamp(-5.0, 5.0)
            pos = torch.tanh(2.0 * m_s)
            gid_s, ng_s, keep_s = _cs_groups(
                batch["asof"], valid, z.device, batch["tgt_cat"][:, cal_col] if "tgt_cat" in batch else None,
                [econ_of_sid[sid] for sid in batch["target_sid"]] if "target_sid" in batch else None)
            vf_s = keep_s.to(pos.dtype)
            counts = pos.new_zeros(ng_s).index_add_(0, gid_s.flatten(), vf_s.flatten())
            paired = keep_s & (counts[gid_s] >= 2)
            if bool(paired.any()):
                vf_s = paired.to(pos.dtype)
                pos = _group_demean(pos, vf_s, gid_s, ng_s)
            n_s = vf_s.sum()
            if float(n_s) >= 2.0:
                pnl = pos * y_s * vf_s
                mean_p = pnl.sum() / n_s
                var_p = (((pnl - mean_p) * vf_s) ** 2).sum() / n_s
                loss = loss - w_diff_sharpe * mean_p / torch.sqrt(var_p + 1e-4)
        if w_rev_stab > 0.0 and batch.get("rev_previous") is not None:
            # train.w_rev_stability: forecast revision churn.  The query (d=1, h) issued one bar earlier and (d=0, h)
            # issued now cover the same future bars; the squared gap of their means (return units over the current
            # detached scale) is penalised, the earlier forecast as a fixed teacher (no gradient, no extra backward).
            qd, qh = tb["queries"][0, :, 0], tb["queries"][0, :, 1]
            pairs = [(j, int(k)) for j in range(qd.numel()) if float(qd[j]) == 0.0
                     for k in torch.nonzero((qd == 1.0) & (qh == qh[j])).flatten()[:1]]
            if pairs:
                keep_attrs = (getattr(dcore, "last_cons", None) if dcore is not None else None,
                              getattr(getattr(net, "scale_extras", None), "last_kl", None))
                prev_t = batch_to_torch(batch["rev_previous"], dev)
                teacher_valid = prev_t["y_valid"]
                prev_t["y_valid"] = torch.zeros_like(teacher_valid)
                was_training = net.training
                net.eval()                   # the teacher forecast is the deployed one: no dropout / peer dropout noise
                try:
                    with torch.no_grad():
                        out_p = net(prev_t, _check_xs_group=not (is_cuda and xs_live),
                                    _untranslated=dir_score is not None)
                finally:
                    net.train(was_training)
                if dcore is not None:
                    dcore.last_cons = keep_attrs[0]
                if getattr(net, "scale_extras", None) is not None:
                    net.scale_extras.last_kl = keep_attrs[1]
                # the same law as the current rows: with net.dir_isolated_shift the loss reads the untranslated base
                mean_p = (torch.softmax(out_p["logits"].float(), -1) * out_p["mu"].float()).sum(-1)
                teacher_scale = effective_scale(prev_t, out_p).float()
                mean_p = (mean_p * teacher_scale).to(z.dtype)
                rows = torch.as_tensor(batch["rev_rows"], device=dev)
                sc_r = eff.detach().clamp_min(1e-12)[rows]
                m_r = (torch.softmax(logits_, -1) * mu_).sum(-1)[rows]
                j_c = torch.tensor([a for a, _ in pairs], device=dev)
                j_p = torch.tensor([b for _, b in pairs], device=dev)
                loss = loss + w_rev_stab * _revision_gap(
                    m_r[:, j_c], sc_r[:, j_c], valid[rows][:, j_c],
                    mean_p[:, j_p], teacher_scale[:, j_p], teacher_valid[:, j_p])
        if loss_diag is not None and w_rank > 0.0:
            rank_term = w_rank * rank.detach()
        if gate_l1 > 0.0:                    # L4: penalty on the context gate only (never on the scale path)
            loss = loss + gate_l1 * out_["diag"]["gate"].mean()
        zmean = None
        if loc_l2 > 0.0 or loc_mean_l2 > 0.0:
            zmean = (probs * mu_).sum(dim=-1)
        if loc_l2 > 0.0:                     # L14: shrink the predictive MEAN (z units) towards 0; scale/shape are free
            loss = loss + loc_l2 * ((zmean ** 2) * valid.to(zmean.dtype)).sum() / nv.clamp_min(1)
        if loc_mean_l2 > 0.0:
            # Penalize squared means across valid rows per query and, when enabled, per calendar.
            # The expected squared batch mean includes sampling variance, even for a centered signal.
            if r.loc_mean_unbiased:
                # train.loc_mean_unbiased: the U-statistic (S^2 - sum z^2) / (n (n - 1)) estimates the squared mean
                # without the sampling variance sigma^2 / n of a centred signal (0 for n < 2), clipped at 0.
                def _sq_mean(z, m):
                    mf = m.to(z.dtype)
                    n = mf.sum(dim=0)
                    s = (z * mf).sum(dim=0)
                    q = (z * z * mf).sum(dim=0)
                    est = ((s * s - q) / (n * (n - 1.0)).clamp_min(1.0)).clamp_min(0.0)
                    has = n >= 2.0
                    return (est * has.to(z.dtype)).sum() / has.sum().clamp_min(1)
                drift_pen = _sq_mean(zmean, valid)
                if cal_range is not None and "tgt_cat" in tb and tb["tgt_cat"].shape[1] > 2:
                    cal_oh = tb["tgt_cat"][:, 2:3] == cal_range
                    g_valid = valid.unsqueeze(1) & cal_oh.unsqueeze(-1)
                    drift_pen = 0.5 * drift_pen + 0.5 * _sq_mean(zmean.unsqueeze(1).expand_as(g_valid), g_valid)
            else:
                nv_q = valid.sum(dim=0).clamp_min(1)
                mz = (zmean * valid.to(zmean.dtype)).sum(dim=0) / nv_q
                has_q = valid.any(dim=0)
                drift_pen = ((mz ** 2) * has_q.to(mz.dtype)).sum() / has_q.sum().clamp_min(1)
                if cal_range is not None and "tgt_cat" in tb and tb["tgt_cat"].shape[1] > 2:
                    cal_oh = tb["tgt_cat"][:, 2:3] == cal_range
                    g_valid = valid.unsqueeze(1) & cal_oh.unsqueeze(-1)
                    g_nv = g_valid.sum(dim=0).clamp_min(1)
                    g_mz = (zmean.unsqueeze(1) * g_valid.to(zmean.dtype)).sum(dim=0) / g_nv
                    g_has = g_valid.any(dim=0)
                    g_pen = ((g_mz ** 2) * g_has.to(g_mz.dtype)).sum() / g_has.sum().clamp_min(1)
                    drift_pen = 0.5 * drift_pen + 0.5 * g_pen
            loss = loss + loc_mean_l2 * drift_pen
        if r.anchor is not None and r.anchor_l2 > 0.0:    # F8: anchor_l2 * ||theta_explicit - theta_anchor||^2
            a_key = (r.stage, id(r.anchor))
            if anchor_cache[0] != a_key:      # the trainable set changes only with the stage
                anchor_cache[:] = [a_key, _anchor_pairs(net, r.anchor)]
            pen = _anchor_penalty_of(anchor_cache[1])
            if pen is not None:
                loss = loss + r.anchor_l2 * pen
        if ewc_state[0] is not None:          # update.ewc_lambda: Fisher-weighted pull to the parent (EWC)
            from .adapt_layers import ewc_penalty
            loss = loss + ewc_lambda * ewc_penalty(net, ewc_state[0], ewc_state[1], lora=r.lora)
        if dir_score is not None:
            # Train the direction stream against the residual sign odds. Base-law gradients
            # come exclusively from the standard Full Hybrid losses.
            with torch.no_grad():
                prob = (logits_.softmax(-1) * torch.special.ndtr(mu_ / sigma_)).sum(-1)
                offset = torch.logit(prob, eps=1e-6)
            score = torch.where(valid, dir_score, 0.) + offset
            sign_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                score, (loss_y > 0).to(score.dtype), reduction="none")
            loss = loss + horizon_loss_mean(sign_loss, valid, tb["queries"], h_power, h_support)
        if joint_rel_l2 > 0.0 and xs_live:
            loss = loss + joint_rel_l2 * net.xs.l2_penalty()
        return (tb, loss, nv, valid, eff, z, mult, domain_ok, nll, crps, brier_term, rank_term, data_loss, raw_nll_z,
                ref, n_pairs, lambda_pairs)

    # a run that crashed after its last epoch (flag `finished` in last.pt) only needs the final stage
    first_epoch = r.stage_end if _stage_is_over(r) else state["epoch"]
    # Progress only: run-level cumulative sums at reporting steps give a mean over about the last
    # LOSS_WINDOW_STEPS steps that does not restart at each epoch (train_loss keeps the epoch mean).
    # Include the very first reporting interval. After a resume the checkpoint
    # contains the partial epoch totals, but no within-interval history.
    baseline = r.mid or {}
    loss_window = collections.deque([(int(state["step"]), float(baseline.get("loss_sum", 0.)),
                                      int(baseline.get("n_rows", 0)))])
    del baseline
    finished_loss, finished_rows = 0.0, 0
    loss_diag = None                     # bound before the EWC Fisher pass calls _compute_batch_loss (set per epoch below)
    if ewc_lambda > 0.0 and ewc_state[0] is None:
        # update.ewc_lambda (Kirkpatrick et al. 2017): diagonal Fisher of the PARENT on train.ewc_batches batches of the
        # training rows (own random stream; the global torch stream is forked), then lambda * F (theta - theta_p)^2
        if r.init_tensors is None:
            raise TrainingError("train.ewc_lambda > 0 needs a warm start (the parent is the EWC anchor)")
        from .adapt_layers import fisher_diag
        g_e = np.random.default_rng(int(r.seed) + 7919)
        idx = g_e.permutation(len(r.train_items0))[: int(tcfg.get("ewc_batches", 8)) * r.bsz]
        ewc_batches = []
        for a in range(0, len(idx), r.bsz):
            d_e, h_e = sample_queries(dcfg, g_e)
            ewc_batches.append((build_batch(prep, r.train_items0.take(idx[a:a + r.bsz]), panel, d_e, h_e, dcfg,
                                            exit_before_ns=r.train_end, rng=g_e, augment=False, placebo=r.placebo,
                                            with_labels=True, label_cfg=lcfg, split_start_ns=r.train_start,
                                            need=r.need, path_labels=w_mae > 0.0, external=r.ext_feed), h_e))
        # the Fisher of the PARENT over every parameter: parent tensors loaded temporarily (a resumed run holds trained
        # weights), every requires_grad on (LoRA freezes the wrapped weights), LoRA hooks off; then all restored
        named_e = dict(net.named_parameters())
        bufs_e = dict(net.named_buffers())
        snap_e = {k: t.detach().clone() for k, t in {**named_e, **bufs_e}.items()}
        flags_e = {k: p.requires_grad for k, p in named_e.items()}
        lora_e = r.lora.disabled() if r.lora is not None else contextlib.nullcontext()
        was_training = net.training
        try:
            net.eval()  # the same deterministic parent on a fresh warm start and after resume
            with torch.no_grad():
                for k, t in {**named_e, **bufs_e}.items():
                    if k in r.init_tensors:
                        t.copy_(torch.as_tensor(np.asarray(r.init_tensors[k])).to(t.device, t.dtype))
            for p in named_e.values():
                p.requires_grad_(True)
            with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []), lora_e:
                fis = fisher_diag(net, ewc_batches, lambda m, b: _compute_batch_loss(b[0], b[1], fisher=True)[1])
        finally:
            net.train(was_training)
            with torch.no_grad():
                for k, t in {**named_e, **bufs_e}.items():
                    t.copy_(snap_e[k])
            for k, p in named_e.items():
                p.requires_grad_(flags_e[k])
        net.zero_grad(set_to_none=True)
        par = {k: torch.as_tensor(v).to(dev) for k, v in r.init_tensors.items() if k in fis}
        ewc_state[:] = [{k: v for k, v in fis.items() if k in par}, par]
    min_delta = float(tcfg.get("validation_min_delta", 0.))
    # Stage A can finish early. Count the final direction epochs from the actual end of B.
    dir_start = (r.stage_end if r.epoch_plan_version else r.total_epochs) - dir_stage_epochs
    stage_on_stop = bool(tcfg.get("dir_stage_on_stop", False)) and dir_stage_epochs > 0 and r.stage != "A"
    # train.dir_core_deferred (h21): the direction core is frozen (its zero-init readout: output exactly 0)
    # through the joint epochs and trains only in the direction stage, which starts from the joint stage's SELECTED
    # weights.  Jointly trained, the core over-fits by epoch 3 and pulls the single checkpoint selection one epoch
    # earlier (daily REL: E0 selects epoch 3 in every seed, E1 epoch 2), leaving the long-horizon shape under-trained
    # (window-2 h21 kurtosis 4.54 -> 4.13, the small-|z| rows lose density).  Deferred, the trunk is selected on its
    # own and the core is fitted (and kept only if the selection improves) on top of it.
    core_deferred = bool(tcfg.get("dir_core_deferred", False))
    if core_deferred and (getattr(net, "dir_core", None) is None or dir_stage_epochs <= 0
                          or not bool(tcfg.get("dir_stage_on_stop", False))):
        raise TrainingError("train.dir_core_deferred needs net.dir_core, train.dir_stage_epochs > 0 and "
                            "train.dir_stage_on_stop=true")
    core_names = [n for n, _ in net.named_parameters() if n.startswith("dir_core.")] if core_deferred else []

    def _thaw_core() -> None:          # the stage's exit restores every core flag (train.dir_core_deferred)
        named_ = dict(net.named_parameters())
        for n in core_names:
            named_[n].requires_grad_(trainable0[n])
    if stage_on_stop and state.get("dir_stage_start_on_stop") is not None:     # resume inside a moved stage
        dir_start = int(state["dir_stage_start_on_stop"])
        r.stage_end = min(r.stage_end, dir_start + dir_stage_epochs)
    if dir_stage_epochs > 0 and r.stage != "A":
        # R10-P0-01: phase / budget record -- joint epochs before the direction stage against the anchor rotation
        # cycle (rotate_sync: one epoch sees 1/stride of the anchors); SHORT_JOINT when not one full cycle fits
        cyc = int(r.policy["stride"]) if r.policy["rotate"] else 1
        joint = max(0, dir_start - int(state.get("stage_b_start") or 0))
        state.setdefault("direction_stage_run", {}).update(
            planned_start_epoch=dir_start + 1, joint_epochs=joint, rotation_cycle=cyc,
            full_joint_cycles=joint // cyc, status=("SHORT_JOINT" if joint < cyc else "PLANNED"))
    for epoch in range(first_epoch, r.stage_end):
        te = time.time()
        if min_delta:
            # Capture before any sub-epoch probe can update the exact best.
            state.setdefault("patience_reference", state["best"])
        net.train()
        coh_stats = [0, 0, 0.0]          # batches, potential two-asset cohorts, size sum
        if require_cohorts and w_lric > 0.:
            coh_stats.extend([0, 0])     # active LambdaRank batches and qualifying pairs
        dir_entry = None
        in_dir = dir_stage_epochs > 0 and r.stage != "A" and epoch >= dir_start
        v2_live[0] = not in_dir
        if v2 is not None and v2.get("locked") and dir_stage_epochs <= 0:
            _set_core_frozen(True)
        if dir_stage_epochs > 0:
            _set_dir_stage(in_dir)
            if core_deferred:
                named_ = dict(net.named_parameters())
                for n in core_names:
                    named_[n].requires_grad_(bool(in_dir and trainable0[n]))
            if v2 is not None and v2.get("locked"):
                _set_core_frozen(not in_dir)      # locked in the joint epochs; the direction stage trains it
            entering = (in_dir and epoch == max(dir_start, int(state.get("stage_b_start") or 0)) and r.mid is None)
            if entering and epoch > 0 and r.best_path.exists():
                # stage 2 starts from the stage-1 SELECTED weights (best.pt: raw or EMA), a fresh Adam state and a fresh
                # EMA shadow. _direction_scheduler sets the new group rates using the chosen policy.
                # The restart depends only on best.pt and the epoch:
                # a resume at this boundary repeats it, a resume inside the stage continues from last.pt.
                ck_ = _read_selected_checkpoint(r, map_location="cpu")
                _restart_selected(r, ck_)
                ema = r.ema
                dir_entry = {"from_epoch": int(state.get("best_epoch") or 0)}
                del ck_
            if entering:
                pre = [float(g["lr"]) for g in r.opt.param_groups]
                sched = r.sched = _direction_scheduler(r, epoch, _stage_steps(r, epoch, r.stage_end - epoch))
                # R10: the LR jump at the stage boundary is logged per group (stage peak / last joint LR)
                dir_entry = {**(dir_entry or {}), "lr": sched.base_lrs[0], "group_lrs": list(sched.base_lrs),
                             "policy": str(tcfg.get("dir_stage_lr_policy", "uniform")),
                             "jump_vs_joint_peak": [b / p if p > 0 else None
                                                    for b, p in zip(sched.base_lrs, getattr(r, "joint_group_peaks", pre))]}
                state.setdefault("direction_stage_run", {})["entered_epoch"] = epoch + 1
        if r.policy["rotate"] or r.epoch_cap_pool is not None:  # deterministic epoch schedule, no RNG draw
            r.train_items = _train_items_for(r, epoch)
        train_items = r.train_items
        if dcfg.xs_stats and xs_live and not r.placebo and len(train_items):
            _prepopulate_xs_table(prep, panel, dcfg, train_items)    # this epoch's decision times, once
        steps_per_epoch = int(math.ceil(len(train_items) / bsz))
        if "epoch_anchors" in hooks:
            hooks["epoch_anchors"](epoch, train_items.tolist())
        mid, r.mid = r.mid, None
        if mid is not None:                  # resumed from a step checkpoint: the same permutation, the partial sums
            if require_cohorts and "coh_stats" in mid:
                coh_stats = list(mid["coh_stats"])
            perm_pre = mid["perm_rng"]
            perm = _rng_from_json(perm_pre).permutation(len(train_items))
            loss_sum, n_rows = float(mid["loss_sum"]), int(mid["n_rows"])
            n_skipped, n_no_donor, first_step = int(mid["n_skipped"]), int(mid["n_no_donor"]), int(mid["step_in_epoch"])
            te -= float(mid["wall_s"])
        else:
            # the generator state before the epoch's permutation: the position a step checkpoint (or a stopped run,
            # rmf.controls) records; reading it draws nothing
            perm_pre = _rng_state_json(r.rng)
            perm = r.rng.permutation(len(train_items))
            loss_sum, n_rows, n_skipped, n_no_donor, first_step = 0.0, 0, 0, 0, 0
        if temporal_batches:
            perm = temporal_batch_order(train_items.asof, perm, bsz,
                                        independent_ties=bool(r.temporal_order_version))
        rank_repaired = False
        if r.repair_cohorts:
            repaired = _repair_rank_epoch(r, train_items, perm, cal_col)
            rank_repaired = repaired is not perm
            perm = repaired
        rng = r.rng
        rank_pairs_epoch = int(mid.get("rank_pairs_epoch", 0)) if mid is not None else 0
        # float64 accumulation stays on the device only under CUDA/ROCm; CPU and DirectML (privateuseone, without
        # reliable float64) accumulate on the host
        acc_dev = dev if is_cuda else torch.device("cpu")
        loss_sum_t = torch.zeros((), dtype=torch.float64, device=acc_dev)
        n_rows_t = torch.zeros((), dtype=torch.int64, device=acc_dev)
        rank_pairs_t = torch.zeros((), dtype=torch.int64, device=dev) if (w_rank > 0.0 and is_cuda) else None
        loss_diag = None
        if collect_loss:
            from .loss_diagnostics import NAMES, LossDiagnostics
            if mid is not None and "loss_diagnostics" not in mid:
                raise CheckpointError("loss diagnostics missing from in-epoch checkpoint")
            loss_diag = LossDiagnostics(dev, mid["loss_diagnostics"] if mid is not None else None)
        horizon_diag = None
        if collect_horizon:
            from .horizon_loss_diagnostics import HorizonLossDiagnostics
            if mid is not None and "horizon_loss_diagnostics" not in mid:
                raise CheckpointError("horizon diagnostics missing from in-epoch checkpoint")
            horizon_diag = HorizonLossDiagnostics(mid["horizon_loss_diagnostics"] if mid is not None else None)

        def diag_fields():
            result = {"loss_diagnostics": loss_diag.report(n_rows)} if loss_diag is not None else {}
            if horizon_diag is not None:
                result["horizon_loss_diagnostics"] = horizon_diag.report()
            return result

        def _flush_loss() -> None:
            nonlocal loss_sum, n_rows, rank_pairs_epoch
            n_add = int(n_rows_t.item())
            if n_add:
                loss_sum += float(loss_sum_t.item())
                n_rows += n_add
                loss_sum_t.zero_()
                n_rows_t.zero_()
            if rank_pairs_t is not None:
                rp = int(rank_pairs_t.item())
                if rp:
                    rank_pairs_epoch += rp
                    rank_pairs_t.zero_()

        def mid_at(p: int) -> dict:
            """The in-epoch position after ``p`` steps of this epoch (a step checkpoint's ``mid``)."""
            _flush_loss()
            checkpoint = {"step_in_epoch": int(p), "perm_rng": perm_pre, "loss_sum": loss_sum, "n_rows": n_rows,
                          "n_skipped": n_skipped, "n_no_donor": n_no_donor, "wall_s": time.time() - te}
            if w_rank > 0.0:
                checkpoint["rank_pairs_epoch"] = rank_pairs_epoch
            if require_cohorts:
                checkpoint["coh_stats"] = list(coh_stats)
            if accum_steps > 1 and p % accum_steps:
                # train.accum_steps: inside an accumulation group (a stopped run) the summed gradients of the group's
                # batches so far; the weights have not moved since the group started, so these make the resume exact
                checkpoint["acc_valid"] = acc_valid
                if acc_valid:
                    checkpoint["acc_grads"] = [None if q.grad is None else q.grad.detach().cpu().clone() for q in train_ps]
                if sam_rho > 0.0 and sam_group_rng is not None:
                    checkpoint["sam_group_rng"] = json.dumps(sam_group_rng)
            if loss_diag is not None:
                checkpoint["loss_diagnostics"] = loss_diag.snapshot()
            if horizon_diag is not None:
                checkpoint["horizon_loss_diagnostics"] = horizon_diag.snapshot()
            return checkpoint

        pos, saved_at = first_step, None     # steps of this epoch done; the position of the last step checkpoint written
        # train.eval_every_fraction = f < 1: selection probes after every f of the epoch's steps (not the last; the epoch
        # end scores as before). A probe that beats the best score writes best.pt; patience, the plateau scheduler
        # and the restart still count whole epochs. Deterministic on resume: a probe consumes no training RNG and a
        # resumed epoch repeats only the probes after its step position.
        eval_frac = float(tcfg.get("eval_every_fraction", 1.0))
        probe_at = (set() if r.stage == "A" else
                    _probe_steps(steps_per_epoch, eval_frac, legacy=not r.epoch_plan_version))
        last_rng_state = _rng_state_copy(rng.bit_generator.state)
        use_prefetch = (steps_per_epoch - first_step) > 2

        def build_step(si: int, g: np.random.Generator) -> tuple:
            """The batch of step ``si`` drawn with ``g``, and ``g``'s state after it (one code path for both modes)."""
            d_q, h_q = sample_queries(dcfg, g)
            batch = build_batch(prep, train_items.take(perm[si * bsz:(si + 1) * bsz]), panel, d_q, h_q, dcfg,
                                exit_before_ns=r.train_end, rng=g, augment=augment_context, placebo=r.placebo,
                                with_labels=True, label_cfg=lcfg, split_start_ns=r.train_start, need=r.need,
                                xs_peer_dropout=xs_peer_dropout, _legacy_slot_dropout=not r.causal_peer_context,
                                path_labels=w_mae > 0.0, external=r.ext_feed)
            if w_factor_cl > 0.0:
                # Re-run causal membership and metadata selection at the older as-of.
                # Revisions, missing markets and placebo exclusions can alter the universe.
                old_items, sources = [], {}
                for row, (sid, asof) in enumerate(zip(batch["target_sid"], batch["asof"])):
                    times = prep.streams[sid].available
                    k = int(times.searchsorted(asof, side="right")) - 1 - factor_cl_shift
                    # A publication tie only has one visible anchor: its last bar.
                    if k >= 0 and times[k] >= r.train_start and (k + 1 == len(times) or times[k + 1] > times[k]):
                        when = int(times[k])
                        old_items.append((sid, k, when))
                        sources.setdefault((sid, when), []).append(row)
                if old_items:
                    previous = build_batch(prep, old_items, panel, d_q, h_q, dcfg, exit_before_ns=r.train_end,
                                           rng=g, placebo=r.placebo, with_labels=False, label_cfg=lcfg,
                                           split_start_ns=r.train_start, need={"ctx_cat", "ctx_any", "pair_z", "pair_obs"})
                    rows = [sources[(sid, int(ts))].pop(0) for sid, ts in zip(previous["target_sid"], previous["asof"])]
                    if rows:
                        batch.update(factor_previous=previous, factor_rows=rows)
            if w_rev_stab > 0.0:
                # The earlier (d=1) anchor has its own warmup and maximum span.
                # Keep its eligibility mask, never send realized returns to the teacher.
                old_items, sources = [], {}
                for row, (sid, asof) in enumerate(zip(batch["target_sid"], batch["asof"])):
                    times = prep.streams[sid].available
                    k = int(times.searchsorted(asof, side="right")) - 2
                    if k >= 0 and times[k] >= r.train_start and times[k + 1] > times[k]:
                        old_items.append((sid, k, int(times[k])))
                        sources.setdefault((sid, int(times[k])), []).append(row)
                if old_items:
                    previous = build_batch(prep, old_items, panel, d_q, h_q, dcfg, exit_before_ns=r.train_end,
                                           rng=g, placebo=r.placebo, with_labels=True, label_cfg=lcfg,
                                           split_start_ns=r.train_start, need=r.need, external=r.ext_feed)
                    previous["y"].fill(0.)
                    rows = [sources[(sid, int(ts))].pop(0) for sid, ts in zip(previous["target_sid"], previous["asof"])]
                    if rows:
                        batch.update(rev_previous=previous, rev_rows=rows)
            return batch, d_q, h_q, _rng_state_copy(g.bit_generator.state)

        prefetch: _Prefetch | None = None
        group_pos = first_step % accum_steps
        acc_valid = int((mid or {}).get("acc_valid", group_pos)) if group_pos else 0
        if not 0 <= acc_valid <= group_pos:
            raise CheckpointError("invalid count of accumulated microbatches")
        sam_group = []
        sam_group_rng = None
        if acc_valid:
            saved_grads = (mid or {}).get("acc_grads")
            if (not isinstance(saved_grads, (tuple, list)) or len(saved_grads) != len(train_ps)
                    or all(g is None for g in saved_grads)
                    or any(g is not None and (not torch.is_tensor(g) or g.shape != q.shape or not g.is_floating_point())
                           for g, q in zip(saved_grads, train_ps))):
                raise CheckpointError("resume inside an accumulation group needs the group's saved gradients "
                                      "(mid acc_grads) of the same parameters")
            for q, g in zip(train_ps, saved_grads):
                q.grad = None if g is None else g.to(q.device, q.dtype)
        if sam_rho > 0.0 and group_pos and first_step < steps_per_epoch:
            # SAM's second pass needs the same microbatches as its first pass.
            # Store only the generator state, reconstruct the pending group on resume.
            if "sam_group_rng" in mid:
                replay = _rng_from_json(mid["sam_group_rng"])
            else:  # older checkpoints only saved the epoch's pre-permutation state
                replay = _rng_from_json(perm_pre)
                replay.permutation(len(train_items))
                for j in range(first_step - group_pos):
                    build_step(j, replay)
            sam_group_rng = _rng_state_copy(replay.bit_generator.state)
            for j in range(first_step - group_pos, first_step):
                b, _, hq, _ = build_step(j, replay)
                if b["tgt_x"].shape[0] and b["y_valid"].any():
                    sam_group.append((b, hq))
        if use_prefetch:
            prod_rng = np.random.default_rng()
            prod_rng.bit_generator.state = _rng_state_copy(last_rng_state)
            prefetch = _Prefetch(lambda: ((p_si, *build_step(p_si, prod_rng))
                                          for p_si in range(first_step, steps_per_epoch)))
        try:
            for si in range(first_step, steps_per_epoch):
                pos = si
                CTL.poll("train_step")       # rmf.controls: a cancel before the step (no-op without controls)
                if prefetch is not None:
                    got_si, batch, d_q, h_q, step_rng_after = next(prefetch)
                    assert got_si == si
                else:
                    batch, d_q, h_q, step_rng_after = build_step(si, rng)
                n_no_donor += int(batch["meta"]["placebo_no_donor"])
                group_end = (si + 1) % accum_steps == 0 or si + 1 == steps_per_epoch
                if sam_rho > 0.0 and si % accum_steps == 0:
                    sam_group = []
                    sam_group_rng = last_rng_state
                has_labels = batch["tgt_x"].shape[0] > 0 and batch["y_valid"].any()
                if not has_labels:
                    n_skipped += 1
                    # Progress and step checkpoints count attempted batches. A new
                    # fit spends warmup/cosine steps only when Adam updates weights.
                    if not r.scheduler_counts_updates:
                        sched.step()  # preserve the schedule of an older ongoing fit
                else:
                    (tb, loss, nv, valid, eff, z, mult, domain_ok, nll, crps, brier_term, rank_term, data_loss, raw_nll_z,
                     ref, n_pairs, lambda_pairs) = _compute_batch_loss(batch, h_q)
                    if rank_pairs_t is not None:
                        rank_pairs_t.add_(n_pairs)
                    else:
                        rank_pairs_epoch += n_pairs
                    if require_cohorts:
                        c_on, c_sz = cohort_activity(batch["asof"], batch["tgt_cat"][:, cal_col],
                                                       valid.detach().cpu().numpy(),
                                                       [econ_of_sid[sid] for sid in batch["target_sid"]])
                        coh_stats[0] += 1
                        coh_stats[1] += int(c_on)
                        coh_stats[2] += c_sz
                        # A legacy mid-epoch checkpoint lacks the prefix counters. Don't report a partial epoch.
                        if len(coh_stats) == 5:
                            coh_stats[3] += int(lambda_pairs > 0)
                            coh_stats[4] += lambda_pairs
                    # train.accum_steps (opt-in): sum the gradients of accum consecutive batches, one Adam update per
                    # group (and at the epoch end). accum = 1 is the former step exactly.
                    if in_dir and not loss.requires_grad:
                        raise TrainingError("train.dir_stage_epochs has no active gradient path for this loss")
                    acc_valid += 1
                    if sam_rho > 0.0:
                        sam_group.append((batch, h_q))
                    if accum_steps > 1:
                        if not bool(torch.isfinite(loss)):
                            raise TrainingLossError(f"non-finite loss at epoch {epoch} step {state['step']}")
                        if acc_valid == 1:
                            opt.zero_grad(set_to_none=True)
                        (loss / accum_steps).backward()
                    elif is_cuda:
                        opt.zero_grad(set_to_none=True)
                        _backward_dir(loss)
                        try:
                            _clip_(train_ps, grad_clip, foreach=True, loss=loss,
                                                   effective_scale=eff if w_rank > 0.0 else None,
                                                   prediction_valid=domain_ok)
                        except (FloatingPointError, TrainingScaleError) as exc:
                            raise type(exc)(f"{exc} at epoch {epoch} step {state['step']}") from exc
                    else:
                        if not bool(torch.isfinite(loss)):
                            raise TrainingLossError(f"non-finite loss at epoch {epoch} step {state['step']}")
                        opt.zero_grad(set_to_none=True)
                        _backward_dir(loss)
                        try:
                            _clip_(train_ps, grad_clip, loss=loss, prediction_valid=domain_ok,
                                   effective_scale=eff if w_rank > 0.0 else None)
                        except (FloatingPointError, TrainingScaleError) as exc:
                            raise type(exc)(f"{exc} at epoch {epoch} step {state['step']}") from exc
                trace_step = loss_diag is not None and CTL.wants_step(int(state["step"]) + 1)
                if trace_step:
                    applied_lrs = []
                    restart_left = 0
                if group_end and acc_valid:
                    if accum_steps > 1:
                        # Each backward was divided by the nominal group size. A short
                        # or sparsely labelled group needs the mean over contributing batches.
                        if acc_valid < accum_steps:
                            for p in train_ps:
                                if p.grad is not None:
                                    p.grad.mul_(accum_steps / acc_valid)
                        try:
                            _clip_(train_ps, grad_clip, loss=loss if has_labels else None,
                                   prediction_valid=domain_ok if has_labels else None,
                                   effective_scale=eff if has_labels and w_rank > 0.0 else None)
                        except (FloatingPointError, TrainingScaleError) as exc:
                            raise type(exc)(f"{exc} at epoch {epoch} step {state['step']}") from exc
                    if sam_rho > 0.0:
                        # train.sam_rho (opt-in): sharpness-aware step (Foret et al. 2021): the gradient is taken at
                        # w + rho g / |g| and applied at w (a second forward/backward over the accumulation group)
                        with _sam_perturb(train_ps, sam_rho):
                            opt.zero_grad(set_to_none=True)
                            for b_sam, hq_sam in sam_group:
                                second_loss = _compute_batch_loss(b_sam, hq_sam)[1]
                                if not bool(torch.isfinite(second_loss)):
                                    raise TrainingLossError(f"non-finite SAM loss at epoch {epoch} step {state['step']}")
                                (second_loss / len(sam_group)).backward()
                            _clip_(train_ps, grad_clip)
                    v2_snap = _v2_pre_step() if tsga_on else None
                    warm_left = int(state.get("restart_warmup_left", 0))
                    if trace_step:
                        restart_left = warm_left
                    if warm_left > 0:
                        # train.plateau_restart_warmup_steps: after a best-state restart the fresh Adam state makes
                        # the first updates ~lr * sign(g) per weight (m / sqrt(v) = +-1); ramp the rate (k / N) x lr
                        frac = (restart_warm - warm_left + 1) / restart_warm
                        lrs_ = [g["lr"] for g in opt.param_groups]
                        for g in opt.param_groups:
                            g["lr"] = g["lr"] * frac
                        if trace_step:
                            applied_lrs = [float(g["lr"]) for g in opt.param_groups]
                        opt.step()
                        if tsga_on:
                            _v2_post_step(v2_snap)  # use the actual warmup rate for decoupled shrinkage
                        for g, v in zip(opt.param_groups, lrs_):
                            g["lr"] = v
                        state["restart_warmup_left"] = warm_left - 1
                    else:
                        if trace_step:
                            applied_lrs = [float(g["lr"]) for g in opt.param_groups]
                        opt.step()
                        if tsga_on:
                            _v2_post_step(v2_snap)
                    if ema is not None:
                        ema.update(net, None if r.lora is None else r.lora.merged_weights(),
                                   location_names=ema_location_names,
                                   location_decay=ema_loc_decay if ema_dir_mode == "fast_loc" else 0.)
                    if "_restore_pinned_rows" in hooks:
                        hooks["_restore_pinned_rows"]()  # before probes or checkpoint serialization
                    sched.step()             # after optimizer.step(), once per update (accum groups included)
                    if v2 is not None:
                        _v2_after_sched()
                    acc_valid = 0
                state["step"] += 1
                if has_labels:
                    if loss_diag is not None:
                        with torch.no_grad():
                            zero = loss.detach().new_zeros(())
                            def weighted(x, w):
                                return zero if x is None else horizon_loss_mean(w * x.detach(), valid, tb["queries"], h_power, h_support)
                            rank_value = zero if rank_term is None else rank_term
                            terms = (weighted(nll, w_nll), weighted(crps, w_crps), weighted(brier_term, 1.0),
                                     rank_value, loss.detach() - data_loss - rank_value)
                            loss_diag.observe(terms, loss, nv, valid, z, nll)
                            raw_nll = tempered = None
                            if raw_nll_z is not None:
                                raw_nll = raw_nll_z + torch.log(mult.detach())
                                if ref_max is not None:
                                    raw_nll = raw_nll + torch.log(ref.detach())
                                tempered = raw_nll_z > nll_soft_cap
                                loss_diag.observe_untempered(raw_nll, valid, weighted(raw_nll, w_nll), tempered)
                            if horizon_diag is not None:
                                horizon_diag.observe(d_q, h_q, valid, z, nll, crps, brier_term, w_nll, w_crps,
                                                     raw_nll=raw_nll, tempered=tempered)
                    if is_cuda:
                        loss_sum_t += loss.detach().double() * nv.double()
                        n_rows_t += nv
                    else:
                        loss_sum_t += loss.detach().to(acc_dev).double() * nv.to(acc_dev).double()
                        n_rows_t += nv.to(acc_dev)
                last_rng_state = step_rng_after
                rng.bit_generator.state = last_rng_state
                pos = si + 1
                wrote = False
                if (si + 1) in probe_at and (si + 1) > first_step:
                    # before the step checkpoint of the same step: last.pt then holds the probe's best / best_epoch /
                    # sub_evals (a resume at si + 1 does not repeat this probe)
                    _flush_loss()
                    _sub_epoch_probe(r, ema, epoch, si + 1, steps_per_epoch)
                    net.train()
                if (r.ckpt_every > 0 and si + 1 < steps_per_epoch and state["step"] % r.ckpt_every == 0
                        and (si + 1) % accum_steps == 0):
                    # F5: a step checkpoint (the epoch end writes its own); resume continues this epoch at step si + 1.
                    # train.accum_steps: only at a completed update (no accumulated partial gradient to lose)
                    _save_ckpt(r, r.last_path, mid=mid_at(si + 1))
                    wrote, saved_at = True, si + 1
                if "step_end" in hooks:
                    hooks["step_end"](state["step"])
                if CTL.wants_step(state["step"]):
                    _flush_loss()
                    now = (int(state["step"]), finished_loss + loss_sum, finished_rows + n_rows)
                    loss_window.append(now)
                    while len(loss_window) > 2 and loss_window[1][0] <= now[0] - LOSS_WINDOW_STEPS:
                        loss_window.popleft()
                    ref = loss_window[0]
                    recent = ((now[1] - ref[1]) / (now[2] - ref[2]) if len(loss_window) > 1 and now[2] > ref[2]
                              else (loss_sum / n_rows if n_rows else None))
                    fields = diag_fields()
                    if trace_step:
                        # Current microbatch, not the running epoch average. Only materialize
                        # tensors at requested events. An empty batch can flush a partial group.
                        detail = dict(direction_stage=bool(in_dir), applied_lrs=applied_lrs,
                                      anchor_phase=(epoch % r.policy["stride"] if r.policy["rotate"] else None),
                                      restart_warmup_left=restart_left, valid_labels=0)
                        if has_labels:
                            vals = torch.stack([v.detach().double() for v in (*terms, loss, nv)]).tolist()
                            detail.update(zip(NAMES, vals[:-1]))
                            detail["valid_labels"] = int(vals[-1])
                        fields["loss_diagnostics"]["step"] = detail
                    CTL.emit("train_step", epoch=epoch + 1, step=int(state["step"]), step_in_epoch=si + 1,
                             steps_per_epoch=steps_per_epoch, stage=r.stage, train_loss=loss_sum / n_rows if n_rows else None,
                             train_loss_recent=recent,
                             checkpoint_written=wrote, checkpoint=str(r.last_path) if wrote else None, out_dir=str(r.out),
                             **fields)
            pos = steps_per_epoch
            _flush_loss()
            if prefetch is not None:
                prefetch.close()
                rng.bit_generator.state = last_rng_state
            if n_rows == 0:
                raise _EmptyTrainingFold(f"training epoch {epoch + 1} has no valid, mature labels scored")
            train_loss = loss_sum / n_rows
            finished_loss, finished_rows = finished_loss + loss_sum, finished_rows + n_rows
            # ---- selection metric (uncalibrated) ----
            CTL.emit("selection", epoch=epoch + 1, step=int(state["step"]), step_in_epoch=steps_per_epoch,
                     steps_per_epoch=steps_per_epoch, stage=r.stage, train_loss=train_loss, out_dir=str(r.out),
                     **diag_fields())
            sel, score, sel_weights, best_state, score_raw, score_ema = _evaluate_epoch_selection(r, ema)
        except CTL.TrainingStopped as exc:
            # rmf.controls: the run stops inside this epoch -- a checkpoint of the exact position (pos steps of this epoch
            # done; the generator states as they are now) unless the last step checkpoint is that position already
            if prefetch is not None:
                prefetch.close()
            rng.bit_generator.state = last_rng_state
            if exc.checkpoint is None:
                if saved_at != pos:
                    _save_ckpt(r, r.last_path, mid=mid_at(pos))
                exc.checkpoint = str(r.last_path)
            raise
        except BaseException:
            if prefetch is not None:
                prefetch.close()
            raise
        rank_inapplicable = False
        if w_rank > 0.0 and rank_pairs_epoch == 0:
            pool = getattr(r, "rank_pool", None)
            if _rank_pairs_possible(r, train_items if pool is None else pool, cal_col):
                raise TrainingError("train.w_rank requires distinct same-asof, same-calendar instrument pairs "
                                    "within a training batch; no eligible pairs were seen this epoch")
            # A single instrument, or instruments without calendar metadata, can never form a pair: the auxiliary
            # term contributed exactly 0 and the fit is the fit without it. Recorded instead of refusing the run.
            rank_inapplicable = True
        state["epoch"] = epoch + 1
        entry = {"epoch": epoch + 1, "train_loss": train_loss, "selection_score": score,
                 "selection_per_dh": {f"{d},{h}": v for (d, h), v in sel["per_dh"].items()},
                 "lr": float(opt.param_groups[0]["lr"]), "steps": steps_per_epoch, "skipped_steps": n_skipped,
                 "train_rows": n_rows, "placebo_no_donor_train": n_no_donor, "selection_rows": sum(sel["counts"].values()),
                 "wall_s": time.time() - te}
        if "direction" in sel:
            entry["selection_direction"] = sel["direction"]
        probe = _fixed_probe(r, ema)
        if probe is not None:
            entry["train_fixed_probe"] = probe
        entry["optimizer_updates"] = int(getattr(r.sched, "last_epoch", 0))
        entry["group_lr"] = [float(g["lr"]) for g in opt.param_groups]
        if dir_stage_epochs > 0:
            entry["direction_stage"] = bool(in_dir)
        if sel.get("model_diag"):
            entry["model_diag"] = sel["model_diag"]
        if "per_dh_raw" in sel:
            # The winning weights may be EMA. selection_score_raw, when present, refers to the non-EMA weights.
            entry["selection_unadjusted_score"] = balanced_score(r.wts, r.panel.name, sel["per_dh_raw"])
        if w_rank > 0.0:
            entry["rank_pairs_scored"] = rank_pairs_epoch
            if rank_inapplicable:
                entry["rank_pairs_possible"] = False
        if r.repair_cohorts:
            entry["rank_batch_repaired"] = rank_repaired
        if ema is not None:
            entry.update(selection_score_raw=score_raw, selection_score_ema=score_ema, selection_weights=sel_weights)
        if require_cohorts and coh_stats[0]:
            entry["rank_active_batch_frac"] = coh_stats[1] / coh_stats[0]
            entry["mean_cohort_size"] = coh_stats[2] / coh_stats[0]
            if len(coh_stats) == 5:
                entry["lambdarank_active_batch_frac"] = coh_stats[3] / coh_stats[0]
                entry["lambdarank_pairs"] = coh_stats[4]
        if in_dir:
            entry["dir_stage"] = True
            if dir_entry is not None:
                entry["dir_stage_start"] = dir_entry
        if r.stage is not None:
            entry["stage"] = r.stage
        if loss_diag is not None:
            entry.update(diag_fields())
        state["history"].append(entry)
        improved = score < state["best"] - 1e-12
        probes = [p for p in state.get("sub_evals", ()) if p["epoch"] == epoch + 1 and math.isfinite(p["selection_score"])]
        if "pareto_j" in sel:
            entry["pareto_j"] = sel["pareto_j"]
        if "per_dh_crps" in sel:
            entry["selection_scrps"] = balanced_score(r.wts, r.panel.name, sel["per_dh_crps"])
            probe_scrps = [p["selection_scrps"] for p in probes if "selection_scrps" in p]
            if probe_scrps:
                entry["best_probe_scrps"] = min(probe_scrps)
        if probes:
            entry["best_probe_score"] = min(p["selection_score"] for p in probes)
        if not improved and any(p["improved"] for p in probes):
            # The probe already saved its weights. Count this epoch once for the LR scheduler.
            entry["best_from_probe"] = True
            improved_probe = True
        else:
            improved_probe = False
        if improved:
            state["best"], state["best_epoch"] = score, epoch + 1
            state.pop("best_step", None)
            if ema is not None:
                state["best_weights"] = sel_weights
        # Even a tiny gain still owns best.pt. Only a cumulative, meaningful
        # improvement earns another full patience window. Keep LR decisions exact.
        progress = improved or improved_probe
        if min_delta:
            progress = bool(progress and state["best"] <= state["patience_reference"] - min_delta)
            if progress:
                state["patience_reference"] = state["best"]
            entry["patience_reference"] = state["patience_reference"]
            entry["patience_reset"] = progress
        state["bad"] = 0 if progress else state["bad"] + 1
        if ((float(tcfg.get("selection_pareto_tol", 0.0)) > 0.0 or bool(tcfg.get("stream_select", False)))
                and "pareto_j" in entry):
            # A plateau restart below can overwrite the raw weights just scored.
            _save_ckpt(r, r.out / f"pareto_e{epoch + 1}.pt", model_state=best_state, candidate=entry)
        if isinstance(sched, ValidationCosineLR):
            entry["plateau_lr_reduced"] = sched.observe(improved or improved_probe)
            if (plateau_restart_best and entry["plateau_lr_reduced"]
                    and epoch + 1 < r.stage_end and state["bad"] < effective_patience(tcfg)):
                # Rejection starts a fresh Adam trajectory at the selected raw or EMA weights.
                # Keep the data stream, global step, patience counter and reduced scheduler rate.
                checkpoint = _read_selected_checkpoint(r, map_location="cpu")
                _restart_selected(r, checkpoint)
                ema = r.ema
                del checkpoint
                entry["restarted_from_epoch"] = state["best_epoch"]
                if restart_warm > 0:
                    state["restart_warmup_left"] = restart_warm
            entry["next_lr"] = float(opt.param_groups[0]["lr"])
            entry["plateau_lr_multiplier"] = sched.plateau_multiplier
        if stall_limit > 0:
            entry["validation_bad_epochs"] = int(state["bad"])
            entry["effective_patience"] = effective_patience(tcfg)
        if improved:
            _save_ckpt(r, r.best_path, model_state=best_state)
        print(f"[trainer] {r.meta.get('system', '-')}/{r.meta.get('fold', '-')}/s{r.seed} "
              f"{'' if r.stage is None else 'stage ' + r.stage + ' '}epoch {epoch + 1}/{r.total_epochs} "
              f"loss {train_loss:.4f} selection {score:.5f} best {state['best']:.5f}@{state['best_epoch']} "
              f"{entry['wall_s']:.0f}s", flush=True)
        stage_over = state["bad"] >= effective_patience(tcfg) or (epoch + 1 >= r.stage_end)
        if (stage_on_stop and stage_over and not in_dir and epoch + 1 <= dir_start
                and state["bad"] >= effective_patience(tcfg)):
            # R10-P0-01 (train.dir_stage_on_stop): the joint stage stopped early -- the direction stage would never run
            # at its planned last epochs; it starts now (from best.pt) and the run ends after it
            moved = epoch + 1 < dir_start
            dir_start = epoch + 1
            r.stage_end = min(r.stage_end, dir_start + dir_stage_epochs)
            state["dir_stage_start_on_stop"] = dir_start
            state["bad"] = 0
            joint = max(0, dir_start - int(state.get("stage_b_start") or 0))
            state["direction_stage_run"].update(planned_start_epoch=dir_start + 1, moved_on_stop=moved,
                                                joint_epochs=joint, full_joint_cycles=joint // cyc,
                                                status="SHORT_JOINT" if joint < cyc else "PLANNED")
            stage_over = False
        finished = stage_over and r.stage != "A"             # the end of stage A is not the end of the run
        _save_ckpt(r, r.last_path, finished=bool(finished))
        if "epoch_end" in hooks:
            hooks["epoch_end"](epoch + 1, entry)
        CTL.emit("epoch_end", epoch=epoch + 1, step=int(state["step"]), step_in_epoch=steps_per_epoch,
                 steps_per_epoch=steps_per_epoch, stage=r.stage, train_loss=train_loss, selection_score=score,
                 best_score=state["best"], checkpoint_written=True, checkpoint=str(r.last_path), out_dir=str(r.out),
                 **({k: entry[k] for k in ("loss_diagnostics", "horizon_loss_diagnostics") if k in entry}))
        if finished:
            break
        if stop_after is not None and epoch + 1 >= stop_after:
            if dir_stage_epochs > 0:
                _set_dir_stage(False)
            _thaw_core()
            return {"interrupted": True, "epoch": state["epoch"], "out_dir": str(r.out)}
        if stage_over:
            break
    if dir_stage_epochs > 0:
        _set_dir_stage(False)
    _thaw_core()
    return None


def fit_loop(r: TrainRun) -> dict | None:
    """Step 3: open the run directory (resume / ``config.json`` / the epoch-0 candidate) and run the epochs -- stage A, the
    boundary and stage B with ``train.stage_a_epochs > 0``, else the one unstaged stage.  Returns ``None`` when the fit is
    complete (:func:`finalize` follows) or the ``{"interrupted": True, "epoch", "out_dir"}`` dict of the stop hook."""
    _open_fit(r)
    if "fit_start" in r.hooks:
        r.hooks["fit_start"](r)
    t_train0 = time.time()
    if r.stage == "A":
        res = _run_epochs(r)
        if res is not None:
            return res
        _enter_stage_b(r)
    res = _run_epochs(r)
    if res is not None:
        return res
    _apply_pareto_selection(r)
    _apply_stream_selection(r)
    ds = r.state.get("direction_stage_run")
    if ds is not None and "entered_epoch" not in ds:
        ds["status"] = "NOT_RUN"                 # R10-P0-01: early stop before the planned direction stage
    elif ds is not None:
        ds["status"] = "RAN" if ds.get("status") != "SHORT_JOINT" else "RAN_SHORT_JOINT"
    r.train_s = time.time() - t_train0
    return None


def _apply_pareto_selection(r: TrainRun) -> None:
    """train.selection_pareto_tol > 0: replace best.pt by the Pareto epoch (:func:`pareto_select`).
    The choice and S* are recorded in the run state (``pareto_selection``)."""
    tol = float(r.tcfg.get("selection_pareto_tol", 0.0))
    if tol <= 0.0:
        return
    import shutil
    # Only the retained stage-A winner crosses the boundary as stage B's epoch zero.
    retained = (r.state.get("stage_a") or {}).get("best_epoch")
    history = [h for h in r.state["history"] if h.get("stage") != "A" or h["epoch"] == retained]
    parent_score = (r.state.get("epoch0") or {}).get("selection_score")
    ep = pareto_select(history, tol, parent_score=parent_score)
    s_star, scrps_epoch = _scrps_minimum(history)
    rec = {"tol": tol, "epoch": ep, "scrps_best_epoch": scrps_epoch, "scrps_best": s_star,
           "selection_best_epoch": r.state.get("best_epoch"), "status": "KEPT"}
    if r.state.get("best_epoch") == 0:
        rec["status"] = "KEPT_INITIAL"
    elif ep is None:
        rec["status"] = "UNRESOLVED_NO_CANDIDATE"                     # R9-09: explicit, the sCRPS checkpoint stays
    elif ep != r.state.get("best_epoch") or r.state.get("best_step") is not None:
        cand = r.out / f"pareto_e{ep}.pt"
        if not cand.exists():
            rec["status"] = "UNRESOLVED_MISSING_FILE"
        else:
            tmp = r.best_path.with_suffix(".pareto.tmp")
            ent = next(h for h in history if h["epoch"] == ep)
            try:
                shutil.copyfile(cand, tmp)
                _read_epoch_candidate(r, tmp, ent)
                os.replace(tmp, r.best_path)
            finally:
                tmp.unlink(missing_ok=True)
            r.state["best_epoch"], r.state["best"] = ep, float(ent["selection_score"])
            r.state.pop("best_step", None)
            r.state["best_weights"] = ent.get("selection_weights", "raw")
            rec.update(status="REPLACED", selection_score=r.state["best"])
    r.state["pareto_selection"] = rec


def _apply_stream_selection(r: TrainRun) -> None:
    """train.stream_select: per-stream checkpoint selection.  The trunk (scale / shape, every parameter
    outside ``dir_core.``) stays at the selected epoch; the direction core is taken from the epoch with the best
    direction score (``pareto_j``: mean raw-mixture Brier over the (d, h) cells + 0.5 x the (0, 1) cell).  The merged
    weights are re-scored on the selection set and replace best.pt only if the direction score improves and the
    selection score is no worse than ``train.stream_select_tol`` (default 2e-4); otherwise best.pt is kept.

    Why: one checkpoint serves two streams that peak at different epochs -- daily REL E0 selects epoch 3 in every seed,
    E1 epoch 2 (the jointly trained core over-fits by epoch 3), so the long-horizon shape is under-trained (window-2 h21
    kurtosis 4.54 -> 4.13).  Training the core apart (train.dir_core_deferred) loses its gain; selecting apart keeps the
    joint training.  The core reads batch features only and adds a bounded translation / logit tilt, so the merge is a
    trunk of one epoch with the core of another, each fitted next to the other."""
    if not bool(r.tcfg.get("stream_select", False)) or getattr(r.net, "dir_core", None) is None:
        return
    tol = float(r.tcfg.get("stream_select_tol", 2e-4))
    hist = [h for h in r.state["history"] if math.isfinite(h.get("pareto_j", float("nan")))
            and h.get("stage") != "A"]
    trunk_ep = r.state.get("best_epoch")
    rec = {"trunk_epoch": trunk_ep, "status": "KEPT", "tol": tol}
    r.state["stream_selection"] = rec
    if trunk_ep == 0:
        # Epoch zero is stored separately, never in the trained epoch history.
        rec["status"] = "KEPT_INITIAL"
        return
    if not hist or r.state.get("best_step") is not None:
        rec["status"] = "UNRESOLVED_NO_CANDIDATE"
        return
    direction = min(hist, key=lambda h: (h["pareto_j"], h["epoch"]))
    dir_ep = direction["epoch"]
    rec["direction_epoch"] = dir_ep
    if dir_ep == trunk_ep:
        return
    cand = r.out / f"pareto_e{dir_ep}.pt"
    if not cand.exists():
        rec["status"] = "UNRESOLVED_MISSING_FILE"
        return
    # last.pt describes the pre-merge winner. After a crash before the report
    # best.pt may already contain the merged core and a different score.
    # Replay from the two immutable epoch snapshots, never the merged file.
    trunk_ent = next(h for h in r.state["history"] if h.get("epoch") == trunk_ep)
    if not math.isfinite(trunk_ent.get("pareto_j", float("nan"))):
        rec["status"] = "UNRESOLVED_NO_CANDIDATE"
        return
    trunk_path = r.out / f"pareto_e{trunk_ep}.pt"
    ck = (_read_epoch_candidate(r, trunk_path, trunk_ent) if trunk_path.exists()
          else _read_selected_checkpoint(r, map_location="cpu"))
    core = _read_epoch_candidate(r, cand, direction)["model"]
    merged = {k: (core[k] if k.startswith("dir_core.") else v) for k, v in ck["model"].items()}
    live = {k: v.detach().clone() for k, v in r.net.state_dict().items()}
    try:
        r.net.load_state_dict(merged)
        sel, score = _selection_score(r, cv=r.sel_cv, checkpoint_objective=True)
    finally:
        r.net.load_state_dict(live)
    j = float(sel.get("pareto_j", float("nan")))
    rec.update(merged_score=float(score), merged_pareto_j=j, trunk_score=float(r.state["best"]),
               trunk_pareto_j=float(trunk_ent.get("pareto_j", float("nan"))))
    parent_score = (r.state.get("epoch0") or {}).get("selection_score")
    if not (_beats_parent(score, parent_score) and math.isfinite(j)
            and j < rec["trunk_pareto_j"] and score <= r.state["best"] + tol):
        rec["status"] = "KEPT_NOT_BETTER"
        return
    ck["model"] = merged
    ck["state"]["best"] = float(score)
    if r.state.get("stage") == "B":
        ck["state"]["stage"] = "B"  # even a retained A trunk now carries a B core and score
    tmp = r.best_path.with_suffix(".stream.tmp")
    _atomic_save(ck, tmp)
    os.replace(tmp, r.best_path)
    r.state["best"] = float(score)
    rec["status"] = "MERGED"


def _cleanup_pareto(r: TrainRun) -> None:
    # Until the report commits, resume replays selection from the pre-swap last.pt.
    if "pareto_selection" in r.state or "stream_selection" in r.state:
        for entry in r.state["history"]:
            if "pareto_j" in entry:
                (r.out / f"pareto_e{int(entry['epoch'])}.pt").unlink(missing_ok=True)


def _prefix_context_diagnostics(cfg: Mapping, prep: Prepared, panel: PanelSpec, train_start_ns: int) -> dict:
    """Causal pre-train_start history coverage against ``recommended_training_context_bars`` and HAR 3-halflife warmup."""
    from .bars_contract import recommended_training_context_bars

    rec_bars = int(recommended_training_context_bars(cfg, float(panel.bar_seconds)))
    feat = cfg.get("feature") or {}
    har_bars = (int(math.ceil(3.0 * max(float(x) for x in feat.get("har_halflife_days", [1.0])) * 86400.0 / float(panel.bar_seconds)))
                if feat.get("calendar_har") else 0)
    counts = []
    floor = float(feat.get("vol_floor", 1.e-6))
    floor_rows = floor_targets = at_start = 0
    for sid in panel.target_streams:
        ps = prep.streams.get(sid)
        stop = 0 if ps is None else int(np.searchsorted(ps.available, train_start_ns, side="left"))
        counts.append(stop)
        if stop:
            # Only the pre-training prefix, never the later evaluation data.
            vol = np.asarray(ps.vol[:stop])
            hit = (vol > 0.) & (vol <= np.asarray(floor, dtype=vol.dtype))
            floor_rows += int(hit.sum())
            floor_targets += int(hit.any())
            at_start += int(hit[-1])
    arr = np.asarray(counts, dtype=np.int64)
    return {
        "recommended_ewma_bars": rec_bars,
        "prefix_vol_floor_rows": floor_rows, "prefix_vol_floor_targets": floor_targets,
        "last_prefix_bar_at_vol_floor": at_start,
        "har_3halflife_bars": har_bars,
        "n_targets": len(counts),
        "min_prefix_bars": int(arr.min()) if arr.size else 0,
        "median_prefix_bars": float(np.median(arr)) if arr.size else 0.0,
        "targets_below_recommended_ewma": int((arr < rec_bars).sum()) if arr.size else 0,
        "targets_below_har_3halflife": int((arr < har_bars).sum()) if (arr.size and har_bars > 0) else 0,
    }


def selected_candidate(r: TrainRun) -> tuple[Mapping, dict | None]:
    """Return the exact selected weights for the acceptance check and the artifact."""
    cached = getattr(r, "_readout_candidate", None)
    if cached is not None:
        return cached
    weights = _read_selected_checkpoint(r)["model"]
    if r.tcfg.get("loc_readout", "off") == "off":
        return weights, None
    r.net.load_state_dict(weights)
    report = _loc_readout_stage(r, r.cfg)
    if report["status"] == "ADMITTED":
        # Preserve a snapshot independent of the network used for subsequent scoring.
        weights = {k: t.detach().to("cpu", copy=True) for k, t in r.net.state_dict().items()}
    r._readout_candidate = weights, report
    return r._readout_candidate


def _base_training_report(r: TrainRun, *, kind: str, model_id, wall_s: float, anchor_coverage: Mapping,
                          prefix_diag, timings_extra: Mapping | None = None) -> dict:
    """The ``training.json`` entries every finalised run reports, kept or not (the caller adds its own)."""
    dev_rep = device_report(r.dev)
    train_items0, sel_items, dcfg, panel, split = r.train_items0, r.sel_items, r.dcfg, r.panel, r.split
    # Include the actual fitted or restored buffers, even when exactly zero.
    priors = {}
    for name in ("lag_prior", "xs_reversal"):
        prior = getattr(r.net, name, None)
        if prior is not None:
            priors[f"dir_{name}_coef"] = np.round(prior.coef.detach().cpu().double().numpy(), 5).tolist()
    return {
        "kind": kind, "family": r.family, "mode": r.ncfg.mode, "encoder": r.ncfg.encoder, "panel": panel.name,
        "config": r.cfg, "config_hash": r.chash, "data_version": r.data_version, "model_id": model_id,
        "device_report": dev_rep, "peak_vram_bytes": dev_rep.get("peak_memory_bytes"), "peak_ram_bytes": peak_ram_bytes(),
        "n_params": r.n_params, "params": param_counts(r),
        "timings": {"data_s": r.t_data, "train_s": r.train_s, "wall_s": wall_s, **(timings_extra or {})},
        "split": {"train": [r.train_start, r.train_end], "selection": [r.sel_start, r.sel_end],
                  "test_ignored": [split.get("test_start"), split.get("test_end")]},
        "anchors": {"train": len(train_items0), "selection": len(sel_items),
                    "max_train_asof": train_items0.max_asof(), "max_selection_asof": sel_items.max_asof(),
                    "max_available_loaded": max_available(r.prep), "stride": dcfg.row_stride, **r.anchors_extra, **priors},
        "anchor_coverage": anchor_coverage, "prefix_context_diagnostics": prefix_diag,
        "history": r.state["history"], "epochs_run": r.state["epoch"], "weights_version": r.wts.version,
        "sealed_data_used": bool(r.sealed_used), "meta": r.meta, "seed": r.seed,
        **_report_provenance(r.wts, panel.name, dcfg.eval_dh), **_policy_report(r.seal_policy),
        **joint_rel_config_diagnostics(r.cfg),
    }


def finalize(r: TrainRun, trials_path: str | os.PathLike | None = None, *, reject: str | None = None,
             report_extra: Mapping | None = None) -> dict:
    """Step 4: best weights -> calibration (selection slice only) -> artifact -> ``training.json`` (+ one trials line).

    A warm-started run whose epoch-0 candidate was never beaten writes NO artifact (``initial_kept=True``).  ``reject``
    (``rmf.update``'s gate; a warm-started run only): the reason the selected epoch is not promoted -- the same
    no-artifact report, with ``rejected`` = the reason and ``candidate_epoch`` = the epoch that was refused.
    ``report_extra``: entries added to the report as they are."""
    cfg, tcfg, dcfg, lcfg, prep, panel = r.cfg, r.tcfg, r.dcfg, r.lcfg, r.prep, r.panel
    state, net, ncfg, wts, lin, meta, split, out = r.state, r.net, r.ncfg, r.wts, r.lin, r.meta, r.split, r.out
    family, chash, data_version, seed, sel_items, train_items0 = r.family, r.chash, r.data_version, r.seed, r.sel_items, r.train_items0
    train_start, train_end, sel_start, sel_end = r.train_start, r.train_end, r.sel_start, r.sel_end
    if reject is not None and r.init_tensors is None:
        raise TrainingError("finalize(reject=...) applies to a warm-started run (the initial weights are what is kept)")

    anchor_coverage = {"train_first_epoch": train_items0.coverage(), "selection": sel_items.coverage()}
    prefix_diag = _prefix_context_diagnostics(cfg, prep, panel, int(train_start))

    if r.init_tensors is not None and (state["best_epoch"] == 0 or reject is not None):
        # warm start and no epoch beat the initial weights (or the caller's gate refused the one that did): nothing was
        # learned that is kept, so no artifact is written
        report = _base_training_report(r, kind=lin.get("update_kind", "train"), model_id=None,
                                       wall_s=time.time() - r.t_start, anchor_coverage=anchor_coverage,
                                       prefix_diag=prefix_diag)
        report.update(initial_kept=True, epoch0=state["epoch0"], parent_model_id=lin.get("parent_model_id"), best_epoch=0)
        if reject is not None:
            report.update(rejected=str(reject), candidate_epoch=int(state["best_epoch"]))
        report.update(_training_options_report(r))
        report.update(report_extra or {})
        CTL.emit("finalize", epoch=int(state["epoch"]), step=int(state["step"]), stage=r.stage, out_dir=str(out),
                 checkpoint=str(r.last_path))
        _atomic_text(out / "training.json", json.dumps(report, indent=1, sort_keys=True, default=_json_default))
        _cleanup_pareto(r)
        prep = None
        release_table(r)
        return report

    # ---- best weights -> calibration (selection slice only) -> artifact -------------------------------------
    candidate, loc_readout_report = selected_candidate(r)
    net.load_state_dict(candidate)
    if getattr(r, "lora", None) is not None:  # the candidate is merged already; drop the LoRA hooks before saving
        r.lora.merge()
        r.lora = None
    CTL.emit("calibration", epoch=int(state["epoch"]), step=int(state["step"]), stage=r.stage, out_dir=str(out),
             checkpoint=str(r.last_path))
    selection_collect_start = time.perf_counter()
    sel, raw_score = _selection_score(r, collect=True, capture_bounded_branches=True)
    if "selection_rows" in r.hooks:
        r.hooks["selection_rows"](sel["rows"])
    selection_collect_s = time.perf_counter() - selection_collect_start
    eval_end = int(getattr(r, "sel_eval_end", sel_end))     # selection_forward_blocks: the forward block stays unseen
    fit_span = [int(sel_start), eval_end]
    fit_opts = calibration_fit_options(cfg["calibration"])
    fit_sel, n_dense = sel, None
    fit_stride = int(cfg["calibration"].get("fit_stride", 1))
    calibration_input_start = time.perf_counter()
    if fit_opts["fit_rows"] == "dense":
        # Sample close anchors only from the selection slice and purge labels at its end.
        dense_items = calibration_dense_items(prep, panel, sel_start, eval_end, stride=fit_stride)
        if not dense_items or max(i[2] for i in dense_items) >= eval_end:
            raise TrainingError("calibration.fit_rows='dense': no dense selection anchor before validation_end")
        n_dense = len(dense_items)
        fit_sel, _ = _selection_score(r, collect=True, items=dense_items)
    attach_stack_inputs(prep, panel, fit_sel["rows"], cfg["calibration"])
    attach_gate_inputs(prep, fit_sel["rows"], cfg["calibration"])
    if "calibration_rows" in r.hooks:        # tests/diagnostics: the rows every calibration is fitted on
        r.hooks["calibration_rows"](fit_sel["rows"])
    CTL.poll("calibration")
    calibration_fit_start = time.perf_counter()
    calibration_input_s = calibration_fit_start - calibration_input_start
    if "fixed_calibration" in r.hooks:       # adapt.fine_tune(rows=..., preserve_parent_calibration=True): no refit
        cal = copy.deepcopy(dict(r.hooks["fixed_calibration"](r)))
        cal_comparison = {"fixed": "parent_calibration", "method": cal.get("method", "none")}
    else:
        cal, cal_comparison = fit_calibrations(cfg["calibration"], fit_sel["rows"], dcfg.eval_dh, wts, panel.name,
                                               fit_span, data_version, raw_per_dh=fit_sel["per_dh"],
                                               prepared=prep, label_cfg=lcfg)
    calibration_score_start = time.perf_counter()
    calibration_fit_s = calibration_score_start - calibration_fit_start
    CTL.poll("calibration")
    if n_dense is not None:                  # report the fit rows (the scores below stay on the selection anchors)
        cal_comparison["fit_rows"] = {"rows": "dense", "anchors": n_dense,
                                      "counts": {f"{d},{h}": v for (d, h), v in fit_sel["counts"].items()}}
        if fit_stride != 1:
            cal_comparison["fit_rows"]["stride"] = fit_stride
        del fit_sel
        attach_stack_inputs(prep, panel, sel["rows"], cfg["calibration"])   # the anchor-row score below needs them
        if str(cfg["calibration"].get("group_by", "none")) != "none" and sel["rows"] is not None:
            sel["rows"]["cal_group"] = cal_mod.row_groups(str(cfg["calibration"]["group_by"]), prep,
                                                          sel["rows"]["sid"], sel["rows"]["asof"])
    if n_dense is None and sel["rows"] is not None and cal.get("method") in cal_comparison.get("methods", {}):
        cal_per_dh = {tuple(int(x) for x in k.split(",")): float(v)
                      for k, v in cal_comparison["methods"][cal["method"]]["per_dh_calibrated"].items()}
    else:
        cal_per_dh = (calibrated_per_dh(sel["rows"], cal, prepared=prep)
                      if sel["rows"] is not None else sel["per_dh"])
    cal_score = balanced_score(wts, panel.name, cal_per_dh)
    calibration_score_s = time.perf_counter() - calibration_score_start

    placebo_rep = None
    if r.placebo:    # the evaluation protocol: the placebo control is valid only if its audit passes on every split it is built for
        placebo_rep = {
            "train": placebo_audit_split(prep, panel, train_items0, dcfg, split_start_ns=train_start, seed=r.eval_seed,
                                         batch_size=r.bsz),
            "selection": placebo_audit_split(prep, panel, sel_items, dcfg, split_start_ns=train_start, seed=r.eval_seed + 1,
                                             batch_size=r.bsz)}
        print(f"[trainer] placebo audit valid: train={placebo_rep['train']['valid']} "
              f"selection={placebo_rep['selection']['valid']}", flush=True)
    # Event-mode peers can still supply the issue times even in SELF.
    target_only = r.isolated_self_batches and dcfg.anchor_mode == "target_close"
    econ = sorted(_fitted_economic_ids(prep, panel, target_only=target_only))
    scope = make_scope(target_bar_seconds=panel.bar_seconds, history_bars=dcfg.lookback, dh=dcfg.eval_dh,
                       context_contract=context_contract(panel, prep), train_span=[int(train_start), int(train_end)],
                       selection_span=fit_span, available_from=int(max_available(prep)), seen_economic_ids=econ,
                       data_version=data_version,
                       versions={"feature": prep.feature_hash, "label": short_hash(asdict(lcfg), 12),
                                 "calibration": calibration_version(cal), "code": __version__, **_provenance(wts, panel.name, dcfg.eval_dh)},
                       self_only_supported=True)
    if ncfg.head_shape == "pooled" and getattr(net, "scale_encoder", None) is None:
        # section 14 / 24 L19: the network encodes no target window, so it serves any history of at least the bars that
        # define its inputs (pooled_min_history_bars).  Outside scope.supported: the model id does not change.  A
        # scale encoder (L34) READS the target's window, so a pooled head with one is not history-free.
        scope.update(history_free=True, min_history_bars=pooled_min_history_bars(FeatureConfig.from_config(cfg)))
    configs = {"net": ncfg.to_dict(), "data": data_config_dict(dcfg), "feature": FeatureConfig.from_config(cfg).to_dict(),
               "label": asdict(lcfg), "train": artifact_train_section(tcfg), "calibration": artifact_calibration_config(cfg["calibration"]),
               "panel": panel_to_dict(panel),
               "split": {k: v for k, v in split.items() if k in ("train_start", "train_end", "validation_start", "validation_end")},
               "config_hash": chash}
    v2_fields = None
    if r.art_schema == "v2":                             # vocabulary, column names, trained range
        v2_fields, v2_scope = artifact_v2_fields(cfg, ncfg, dcfg, prep)
        v2_fields.update(lin.get("v2") or {})            # lineage (rmf.adapt: a fine-tuned REL child keeps base_model_id)
        scope.update(v2_scope)
    scope.update(ladder_scope_entries(prep, panel.bar_seconds))   # L35: requires / source versions; {} with the ladder off
    scope.update(lin.get("scope") or {})                 # lineage (rmf.update); without it nothing changes
    if "seen_economic_ids" in (lin.get("scope") or {}):
        scope["seen_economic_ids"] = sorted(set(scope["seen_economic_ids"]).union(econ))
    scope.update(r.seal_policy.scope_entries())          # "external": research_evidence=false (part of the model id)
    configs.update(lin.get("configs") or {})
    ternary_report = None
    configs.pop("ternary_order", None)
    configs.pop("ternary", None)  # never inherit a stale fit on a changed training window
    if tcfg.get("ternary_direction", "off") != "off":
        from . import ternary
        if tcfg.get("null_direction_flip") or tcfg.get("null_label_shuffle", "off") != "off" or r.placebo:
            ternary_report = {"status": "disabled_for_control"}
        else:
            spec, ternary_report = ternary.fit(r, tcfg["ternary_direction"], dic_sign=tcfg.get("dic_sign", False),
                                               horizons=bool(tcfg.get("ternary_horizons", False)),
                                               horizon_fit=str(tcfg.get("ternary_horizon_fit", "transport")))
            if spec is not None:
                configs["ternary"] = spec
    tensors = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    if ternary_report is not None:
        ternary.set_law_order(
            cfg, configs, scope, tensors, cal, lin, r.art_schema, v2_fields)
    # the last moment a stop is honoured: from here on the artifact, training.json and the trials line are written
    CTL.emit("finalize", epoch=int(state["epoch"]), step=int(state["step"]), stage=r.stage, out_dir=str(out),
             selection_score=raw_score, checkpoint=str(r.last_path))
    pinned = CTL.created_at()                            # TrainControls.created_at: identical artifact bytes
    model_id = save_artifact(out / "model.rmf", kind=KIND_NET, tensors=tensors, configs=configs, scope=scope,
                             calibration=cal, meta={"system": meta.get("system"), "fold": meta.get("fold"),
                                                    "best_epoch": state["best_epoch"], "seed": seed,
                                                    **(lin.get("meta") or {}),
                                                    # after the lineage meta: it cannot override provenance
                                                    "provenance": _artifact_provenance(
                                                        cfg, seed, split_ns={"train_start": int(r.train_start),
                                                                             "train_end": int(r.train_end),
                                                                             "selection_start": int(r.sel_start),
                                                                             "selection_end": int(r.sel_end)})},
                             parent_model_id=lin.get("parent_model_id"), update_kind=lin.get("update_kind", "train"),
                             schema=r.art_schema, v2=v2_fields, **({} if pinned is None else {"created_at": pinned}))
    wall = time.time() - r.t_start
    report = _base_training_report(r, kind="train", model_id=model_id, wall_s=wall, anchor_coverage=anchor_coverage,
                                   prefix_diag=prefix_diag,
                                   timings_extra={"selection_collect_s": selection_collect_s,
                                                  "calibration_input_s": calibration_input_s,
                                                  "calibration_fit_s": calibration_fit_s,
                                                  "calibration_score_s": calibration_score_s})
    dev_rep = report["device_report"]
    for k_ in ("direction_stage_run", "pareto_selection", "stream_selection"):      # R10 / R9-09 records in the training report
        if k_ in state:
            report[k_] = state[k_]
    report.update({
        "best_epoch": state["best_epoch"],
        "selection": {"raw_score": raw_score, "calibrated_score": cal_score, "per_dh_raw": {f"{d},{h}": v for (d, h), v in sel["per_dh"].items()},
                      "per_dh_calibrated": {f"{d},{h}": v for (d, h), v in cal_per_dh.items()},
                      "counts": {f"{d},{h}": v for (d, h), v in sel["counts"].items()},
                      "placebo_no_donor": sel["n_no_donor"]},
        "calibration": cal, "calibration_comparison": cal_comparison, "placebo_audit": placebo_rep,
    })
    if sel.get("rows") is not None:
        report["selection"]["raw_tails"] = _selection_tails(sel["rows"])
    if getattr(r, "sel_fwd_items", None) is not None:
        fsel, fscore = _selection_score(r, items=r.sel_fwd_items, exit_before_ns=r.sel_end)
        report["selection"]["forward_score"] = fscore
        report["selection"]["forward_rows"] = int(sum(fsel["counts"].values()))
    cov_err = _selection_coverage_err(cal)
    cov_src = "pit_check"
    if cov_err is None:          # every calibration method: the raw law's coverage on the selection rows
        cov_err = _raw_coverage_err(sel.get("rows"), tuple(r.cfg["calibration"]["coverage_levels"]), cal, prep)
        cov_src = "published_law_selection"
    if cov_err is not None:      # hpo.constraints.max_coverage_err reads selection.coverage_err
        report["selection"]["coverage_err"] = cov_err
        report["selection"]["coverage_err_source"] = cov_src
    if r.art_schema != "v1":
        report["artifact_schema"] = r.art_schema
    sat_rep = saturation_report(sel, ncfg.sigma_term_clip)   # (absent for a network without the clamp)
    if sat_rep is not None:
        report["scale_saturation"] = sat_rep
    if "bounded_branch_diagnostics" in sel:
        report["bounded_branch_diagnostics"] = {
            "scope": "final_selected_weights_selection_anchors",
            "weight_kind": state.get("best_weights", "raw") if r.ema is not None else "raw",
            **sel["bounded_branch_diagnostics"],
        }
    if r.ema is not None:
        report["selection_weights"] = state.get("best_weights", "raw")
    if ternary_report is not None:
        report["ternary_direction"] = ternary_report
    if loc_readout_report is not None:
        report["loc_readout"] = loc_readout_report
    if r.init_tensors is not None:           # warm start: the epoch-0 candidate lost to epoch `best_epoch`
        report.update(initial_kept=False, epoch0=state["epoch0"])
    if r.lineage is not None:
        report.update(kind=lin.get("update_kind", "train"), parent_model_id=lin.get("parent_model_id"))
    report.update(_training_options_report(r))
    report.update(report_extra or {})
    _atomic_text(out / "training.json", json.dumps(report, indent=1, sort_keys=True, default=_json_default))
    _cleanup_pareto(r)
    _append_trial(trials_path, report, meta, family=family, mode=ncfg.mode, encoder=ncfg.encoder, panel=panel.name,
                  seed=seed, selection_score=cal_score, components=report["selection"]["per_dh_calibrated"],
                  wall_s=wall, device=dev_rep.get("name", r.device), peak_vram=report["peak_vram_bytes"], model_id=model_id,
                  data_version=data_version, chash=chash, kind=report["kind"])
    prep = sel = fit_sel = None              # noqa: F841 - nothing of this call may keep the streamed table mapped
    release_table(r)
    return report


def param_counts(r: TrainRun) -> dict:
    """``training.json: params`` -- the REAL parameter counts of the network this run built (``Net.param_report``; never a
    plan's): total, trainable / frozen as the last stage of the fit left the ``requires_grad`` flags, per block and part,
    for a relational network per training stage; with a staged fit also what stage A trained."""
    rep = r.net.param_report()
    if r.staged:
        named = dict(r.net.named_parameters())
        rep["stage_a_trainable"] = int(sum(named[n].numel() for n in r.core_names))
    return rep


def _training_options_report(r: TrainRun) -> dict:
    """Report the optimizer budget and any active training options."""
    out: dict = {}
    state = r.state
    if r.staged:
        a = state.get("stage_a")
        out["stages"] = {"stage_a": a, "stage_b_epoch0": state.get("stage_b_epoch0"),
                         "stage_b_start": state.get("stage_b_start"),
                         # the residual stage is kept only if one of its epochs beat the explicit core (theta_A)
                         "residual_kept": bool(a is not None and state["best_epoch"] > a["best_epoch"]),
                         "stage_a_params": list(r.core_names)}
    if r.opts["param_groups"] != "single":
        decay_loc = bool(r.tcfg.get("decay_loc", True))
        out["param_groups"] = {"mode": r.opts["param_groups"],
                               "no_decay": no_decay_param_names(
                                   r.net, decay_loc=decay_loc, legacy=r.legacy_optimizer,
                                   decay_encoder_readout=bool(r.tcfg.get("decay_encoder_readout", False)),
                                   readout_scope=str(r.tcfg.get("scale_readout_scope", "scale_encoder")))}
    if getattr(r, "cohort_lr", None) is not None:
        out["cohort_lr"] = r.cohort_lr
    if getattr(r, "lr_budget", None) is not None:
        out["lr_budget"] = dict(r.lr_budget)
    if r.tcfg.get("warmup_epoch_fraction", 0.) or r.tcfg.get("warmup_max_fraction", 0.):
        out["warmup_steps_effective"] = int(getattr(r, "warmup_steps_eff", 0))
    if r.anchor is not None:
        out["anchor"] = {"anchor_l2": r.anchor_l2, "tensors": sorted(r.anchor)}
    if r.trainable != "all":
        out["trainable"] = {"mode": r.trainable, "tensors": list(r.trainable_names)}     # "core": the explicit names
        if r.trainable == "scale_encoder":     # the frozen base is the epoch-0 candidate: kept unless beaten
            out["trainable"]["residual_kept"] = bool(state["best_epoch"] > 0)
    if getattr(r, "rel_policy", None) is not None and getattr(r.net, "xs", None) is not None:
        out["rel_acceptance"] = RA.report(r.rel_policy, list(r.prep.meta.vocab[CATEGORY_FIELDS[r.net.xs_col]]))
    return out


def check_new_joint_rel_gates(config: Mapping) -> None:
    """Require frozen-base gates to be inactive before starting a joint XS fit."""
    if not is_joint_xs_rel(config):
        return
    tcfg = config["train"]
    active = [key for key, enabled in (
        ("train.rel_forward_gate", tcfg.get("rel_forward_gate", False)),
        ("train.rel_fit_direction_lbfgs", tcfg.get("rel_fit_direction_lbfgs", False)),
        ("train.rel_selection_guard", tcfg.get("rel_selection_guard", "off") != "off"),
        ("train.rel_gate_direction", tcfg.get("rel_gate_direction", "off") != "off"),
        ("train.rel_gate_holdout", tcfg.get("rel_gate_holdout", 0.0) > 0.0),
    ) if enabled]
    if active:
        raise TrainingError(f"{', '.join(active)} require train.rel_stage='frozen_base'. For a joint fit, set "
                            "train.rel_forward_gate=false, train.rel_fit_direction_lbfgs=false, train.rel_selection_guard=off, "
                            "train.rel_gate_direction=off and train.rel_gate_holdout=0.")


def train(config: dict, out_dir, *, device: str, resume: bool = False, meta: Mapping | None = None,
          weights: ProtocolWeights | str | None = None, trials_path: str | os.PathLike | None = None,
          hooks: Mapping[str, Callable] | None = None, prepared: Prepared | None = None,
          store: Store | None = None, init_tensors: Mapping | None = None,
          train_items: Sequence[tuple] | None = None, lineage: Mapping | None = None,
          controls: "CTL.TrainControls | None" = None) -> dict:
    """Train one model; returns the training report (also written to ``training.json``).

    ``controls`` (``rmf.controls.TrainControls``; default None = the run of before, bit for bit): progress events,
    cooperative cancel, the step-checkpoint cadence and a pinned artifact time.  A stop (:class:`rmf.controls.TrainingStopped`)
    leaves a resumable checkpoint when the fit had begun (``resume=True`` continues it to the uninterrupted result) and
    never a partial artifact / report; before the first checkpoint the directory is left as it was found (empty).

    A neural training is the four steps :func:`prepare_run` -> :func:`prepare_fit` -> :func:`fit_loop` ->
    :func:`finalize` on one :class:`TrainRun`.

    A new joint REL fit requires frozen-base gates to be off. Resuming a checkpoint uses its saved configuration.

    ``train.fusion_output_init="native_uniform"`` retains the fusion output weight's Linear draw on a fresh Full Hybrid
    SELF or REL fit with the signed Hybrid location disabled or with an explicit positive ``net.hybrid_loc_bound``.
    The fusion output bias and the Hybrid shape readout still start at zero. Warm starts and checkpoint resumes use
    their existing tensor restoration path.

    ``meta`` carries bookkeeping that is not a config key (system, fold, ...).  ``hooks`` (tests/diagnostics):
    ``anchors(kind, items)`` (the first epoch's training list), ``epoch_anchors(epoch, items)`` (the training list of every
    epoch run, 0-based), ``stop_after_epoch`` (int), ``epoch_end(epoch, entry)``, ``selection_rows(rows)`` (the rows
    used for the selected checkpoint's raw score), ``calibration_rows(rows)`` (the rows the
    calibration is fitted on: the selection anchors, or the dense selection rows with ``calibration.fit_rows="dense"``),
    ``fit_start(run)`` (once, before the first epoch), ``step_end(step)`` (after every attempted batch and its possible
    step checkpoint), ``stage_boundary(run)`` (after the A -> B boundary), ``before_finalize(run)`` (the fit is complete
    and nothing final is written yet; may return ``{"reject": reason | None, "report_extra": {...}}`` -- :func:`finalize`;
    ``rmf.update`` passes its gate here).

    Every data path (disk, ``store=``, ``prepared=``) passes the same seal guard (:func:`check_seal`) after the physical
    truncation at ``validation_end``; ``sealed_data_used`` in the report and checkpoints is measured from that data.
    Training anchors: ``train.dedupe_bars`` / ``train.anchor_phase`` (both off by default;
    :func:`_train_anchor_policy`).

    Training options (every key off by default; and then the run is the earlier one bit for bit):
    ``train.selection_stride`` / ``selection_max_rows`` / ``selection_weights`` (:func:`selection_items`),
    ``train.ckpt_every_steps`` (step checkpoints; resume continues inside the epoch), ``train.param_groups`` /
    ``train.anchor_l2`` (:func:`optimizer_param_groups`, :func:`anchor_penalty`), ``train.stage_a_epochs`` /
    ``train.stage_a_lr`` (stage A = the explicit core, then stage B = everything with theta_A as its epoch-0 candidate).

    Optional continuation of a finished model (``rmf.update``; neural families only; all three default to None, and then
    the run is exactly the plain training):

    * ``init_tensors``: initial network weights (:func:`load_init_tensors`), with a fresh optimizer.  They are also the
      epoch-0 CANDIDATE: they are scored on the selection slice before the first step and an epoch replaces them only if
      its selection score is strictly lower.  If no epoch does, the report has ``initial_kept=True``, ``model_id=None``
      and NO artifact is written (nothing was learned).
    * ``train_items``: explicit training anchors ``(target_sid, k, asof)`` replacing the ones of ``[train_start,
      train_end)`` (e.g. new data mixed with replay anchors); every asof must still be ``< train_end`` and all labels are
      purged at ``train_end``.  The anchors must index the data given by ``prepared=`` / ``store=`` / the panel path.
      Resume restores the saved ordered anchors. For older checkpoints without an anchor record, pass the original
      explicit sequence if the interrupted run used one.
      Automatic anchors may be capped with train.anchor_max_rows (0 = off); explicit replay lists are never capped.
      train.anchor_cap_mode: hash (historical default), day_balanced (UTC-day stratification), or epoch_disjoint
      (deterministic cyclic hash cohorts; fixed steps per epoch). Selection anchors are never changed by these modes.
      With capped train.anchor_phase="rotate_sync" and the default cap mode, the effective training stride sets the number of phases. The cap applies to
      coordinated target-close groups across the split with strictly mature longest-horizon labels.
    * ``lineage``: ``{"parent_model_id", "update_kind", "scope": {...}, "configs": {...}, "meta": {...}}`` -- the parent
      id and update kind of the artifact, and entries merged into its scope / configs / meta.  Optional
      ``"trainable"`` (``update.trainable``): ``"core"`` trains the explicit blocks only (:func:`prepare_fit`);
      ``"rel"`` / ``"new"`` (``TRAINABLE_WARM``; rmf.adapt, ``update.grow``): the ``xs.*`` tensors / the tensors named
      in ``"new_tensors"``.  Optional ``"v2"``: entries merged into the schema-v2 header fields (``base_model_id``).
    """
    t_start = time.time()
    out = Path(out_dir)
    if not resume:
        check_new_joint_rel_gates(config)
    _check_out_dir(out, resume)
    if config["net"]["family"] == "A":
        if _fusion_output_init(config["train"]) != "zero":
            raise TrainingError("train.fusion_output_init=native_uniform needs a fresh Full Hybrid SELF or REL fit")
        cfg, chash, dev = _open_config(config, device)
        SealPolicy.from_config(cfg)                          # an invalid protocol.seal_policy is refused first, as before
        if init_tensors is not None or train_items is not None or lineage is not None:
            raise TrainingError("init_tensors / train_items / lineage apply to the neural families only")
        return _train_family_a(cfg, out, dev, chash, dict(meta or {}), weights, trials_path, dict(hooks or {}), prepared,
                               store, t_start)
    with preserve_torch_runtime(), CTL.session(controls):
        run = None
        try:
            run = prepare_run(config, out, device=device, resume=resume, meta=meta, weights=weights, hooks=hooks,
                              prepared=prepared, store=store, t_start=t_start, table_dir=out / PREPARED_TABLE_DIR)
            if run.table_dir is None and (out / PREPARED_TABLE_DIR).exists():
                # a run begun streamed and resumed on the memory path (data.prepare_mode is no part of its identity:
                # the data are the same bits): the table is not read by this run, nothing maps it -- it is removed
                shutil.rmtree(out / PREPARED_TABLE_DIR)
            # the weight table is checked BEFORE anchors, network and the first step
            check_weights(run.wts, run.panel.name, run.dcfg.eval_dh)
            prepare_fit(run, init_tensors=init_tensors, train_items=train_items, lineage=lineage,
                        trainable=str((lineage or {}).get("trainable", "all")))
            interrupted = fit_loop(run)
            if interrupted is not None:
                return {**interrupted, **joint_rel_config_diagnostics(run.cfg)}
            verdict = run.hooks["before_finalize"](run) if "before_finalize" in run.hooks else None
            verdict = dict(verdict or {})
            return finalize(run, trials_path, reject=verdict.get("reject"), report_extra=verdict.get("report_extra"))
        except CTL.TrainingStopped as exc:
            settle_stop(out, exc, fresh=not resume, run=run)
            raise


def settle_stop(out: Path, exc: "CTL.TrainingStopped", *, fresh: bool, run: TrainRun | None = None) -> None:
    """The state a stopped training leaves (``rmf.controls``): no temporary file; ``exc.checkpoint`` = the newest complete
    checkpoint generation of ``out`` (None if there is none); ``exc.resumable`` = one exists.  A FRESH run stopped
    before its first checkpoint removes what it wrote (``config.json``, the streamed table), so ``out`` is empty again and
    the same call from scratch is the uninterrupted run.  No artifact or report can exist: the final step is past the
    last point a stop is honoured (:func:`finalize`)."""
    if run is not None:                      # cached selection batches and the EMA evaluation copy are freed at once
        run._sel_batches_cache = None
        run._ema_eval_net = None
    if fresh and (out / PREPARED_TABLE_DIR).exists() and newest_checkpoint(out) is None:
        import traceback

        if run is not None:                  # the table is removed below: nothing may keep it mapped -- also not the
            run.prep = None                  # locals of the finished frames the stop passed through
        traceback.clear_frames(exc.__traceback__)
        gc.collect()
    for p in list(out.glob("*.tmp")) if out.is_dir() else []:
        p.unlink(missing_ok=True)
    ck = newest_checkpoint(out) if out.is_dir() else None
    exc.out_dir = str(out)
    exc.checkpoint = None if ck is None else str(ck)
    exc.resumable = ck is not None
    if ck is None and fresh and out.is_dir():
        (out / "config.json").unlink(missing_ok=True)
        (out / "best.pt").unlink(missing_ok=True)
        if (out / PREPARED_TABLE_DIR).exists():
            try:
                shutil.rmtree(out / PREPARED_TABLE_DIR)
            except OSError as err:
                warnings.warn(f"{out / PREPARED_TABLE_DIR} could not be removed after the stop ({err})", RuntimeWarning,
                              stacklevel=2)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _append_trial(trials_path, report, meta, *, family, mode, encoder, panel, seed, selection_score, components, wall_s,
                  device, peak_vram, model_id, data_version, chash, kind="train") -> None:
    if trials_path is None:
        return
    p = Path(trials_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = {"system": meta.get("system") or (f"{family}-{mode}"), "family": family, "mode": mode, "encoder": encoder,
            "panel": panel, "fold": meta.get("fold"), "seed": seed, "config_hash": chash, "data_version": data_version,
            "selection_score": selection_score, "selection_weights_sha256": report["selection_metric"]["sha256"],
            "components": components, "wall_s": wall_s, "device": device,
            "peak_vram": peak_vram, "model_id": model_id, "kind": kind}
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(line, sort_keys=True, default=_json_default) + "\n")
        f.flush()
        os.fsync(f.fileno())


# =================================================================================================
# family A (ridge reference), no torch training
# =================================================================================================
def collect_a_rows(prepared: Prepared, panel: PanelSpec, items: Sequence[tuple], dcfg: DataConfig, lcfg: LabelConfig,
                   acfg, *, d_q: np.ndarray, h_q: np.ndarray, exit_before_ns: int | None, self_only: bool,
                   with_labels: bool = True, batch_size: int = 256) -> dict:
    """Feature rows for family A / LightGBM: one row per (anchor, query).  Returns arrays plus row bookkeeping."""
    from .models.reference_a import a_features, dh_cell_ids, expand_queries

    rng = np.random.default_rng(0)
    X, Z, V, cells, sidx, qidx, asof, scale, sid = [], [], [], [], [], [], [], [], []
    n_pooled = []
    for a in range(0, len(items), batch_size):
        chunk = items[a:a + batch_size]
        batch = build_batch(prepared, chunk, panel, d_q, h_q, dcfg, exit_before_ns=exit_before_ns, rng=rng,
                            augment=False, placebo=False, with_labels=with_labels, label_cfg=lcfg if with_labels else None)
        Xa = a_features(batch, acfg, self_only=self_only)
        ex = expand_queries(Xa, batch)
        nq = len(d_q)
        X.append(ex["X"])
        cells.append(dh_cell_ids(ex["queries"], list(zip(d_q.tolist(), h_q.tolist()))))
        if with_labels:
            Z.append(ex["z"])
            V.append(ex["valid"])
        sidx.append(a + ex["sample_index"])
        qidx.append(ex["query_index"])
        asof.append(np.repeat(batch["asof"], nq))
        scale.append(np.asarray(batch["scale"], np.float64).reshape(-1))
        sid.extend(np.repeat(np.array(batch["target_sid"], dtype=object), nq).tolist())
        if self_only:
            n_pooled.append(np.zeros(len(chunk) * nq, dtype=np.int64))
        else:
            n_pooled.append(np.repeat((batch["ctx_valid"] & ~batch["econ_excl"]).sum(1), nq))
    out = {"X": np.concatenate(X), "cells": np.concatenate(cells), "sample_index": np.concatenate(sidx),
           "query_index": np.concatenate(qidx), "asof": np.concatenate(asof), "scale": np.concatenate(scale),
           "sid": np.array(sid, dtype=object), "n_pooled": np.concatenate(n_pooled)}
    if with_labels:
        out["z"] = np.concatenate(Z)
        out["valid"] = np.concatenate(V)
    return out


def a_tensors_from_state(st: Mapping) -> tuple[dict, dict]:
    """RidgeA.state() -> (tensors, json-able remainder)."""
    tensors = {"x_mean": np.asarray(st["x_mean"]), "x_std": np.asarray(st["x_std"])}
    cells = []
    for cell, m in st["models"].items():
        for t in ("mean", "scale"):
            tensors[f"c{cell}/{t}/beta"] = np.asarray(m[t]["beta"])
            tensors[f"c{cell}/{t}/b0"] = np.asarray([m[t]["b0"]])
            tensors[f"c{cell}/{t}/lam"] = np.asarray([m[t]["lam"]])
        cells.append(int(cell))
    rest = {k: st[k] for k in ("lambdas", "cv_folds", "eps", "sigma_floor", "sigma_cap", "z_clip")}
    rest["cells"] = sorted(cells)
    return tensors, rest


def a_state_from_tensors(tensors: Mapping, rest: Mapping) -> dict:
    models = {}
    for cell in rest["cells"]:
        models[int(cell)] = {t: {"beta": np.asarray(tensors[f"c{cell}/{t}/beta"]), "b0": float(tensors[f"c{cell}/{t}/b0"][0]),
                                 "lam": float(tensors[f"c{cell}/{t}/lam"][0])} for t in ("mean", "scale")}
    st = dict(rest)
    st["x_mean"], st["x_std"], st["models"] = np.asarray(tensors["x_mean"]), np.asarray(tensors["x_std"]), models
    return st


def _train_family_a(cfg, out: Path, dev, chash, meta, weights, trials_path, hooks, prepared, store, t_start) -> dict:
    from .models.reference_a import ACfg, RidgeA

    split = cfg["split"]
    pe = cfg["panels"][0]
    train_start, train_end = _time_ns(split, "train_start"), _time_ns(split, "train_end")
    sel_start, sel_end = _time_ns(split, "validation_start"), _time_ns(split, "validation_end")
    seed = int(cfg["train"]["seed"])
    for key, default in TRAIN_ARTIFACT_NEUTRAL.items():      # L23 is a neural-trainer option: never ignored silently
        if cfg["train"].get(key, default) != default:
            raise TrainingError(f"train.{key} is implemented for the neural families only")
    for key, default in OPTIONAL_TRAIN_ARTIFACT_DEFAULTS.items():  # Optional training settings: the same rule
        if cfg["train"].get(key, default) != default:
            raise TrainingError(f"train.{key} is implemented for the neural families only")
    if artifact_schema_of(cfg) != "v1":                    # schema v2 describes the network's inputs: never ignored silently
        raise TrainingError("artifact.schema='v2' is implemented for the neural families only")
    seal_policy = SealPolicy.from_config(cfg)                # protocol.seal_policy (see train)
    t0 = time.time()
    if prepared is None:
        st = store if store is not None else load_store_cut(pe["path"], sel_end, allow_sealed=not seal_policy.enforced,
                                                            seal_policy=seal_policy)
        fcfg_ = FeatureConfig.from_config(cfg)
        prepared_full = prepare(_training_store(st, sel_end), fcfg_, _rv_end_ns=sel_end,
                                sources=panel_sources(pe, fcfg_, sel_end, allow_sealed=not seal_policy.enforced,
                                                      seal_policy=seal_policy))
        del st
    else:
        _check_prepared_feature_config(prepared, cfg)
        prepared_full = prepared
    data_version = prepared_full.data_version
    prep = truncate_prepared(prepared_full, sel_end)
    del prepared_full
    assert max_available(prep) < sel_end
    dcfg, lcfg = DataConfig.from_config(cfg), LabelConfig.from_config(cfg)
    panel = panel_from_config(pe, prep)
    sealed_used = check_seal(prep, panel, sel_end, seal_policy)   # the seal guard of every data path (see train)
    wts = load_weights(weights, cfg["calibration"]["weights_version"])
    check_weights(wts, panel.name, dcfg.eval_dh)                 # before the fit
    train_stride = int(cfg["train"].get("row_stride", 0)) or dcfg.row_stride
    train_items = anchors(prep, panel, train_start, train_end, stride=train_stride, visible_only=True)
    sel_items = anchors(prep, panel, sel_start, sel_end, stride=dcfg.row_stride, visible_only=True)
    if not train_items or not sel_items:
        raise _EmptyTrainingFold("empty anchor set")
    if max(i[2] for i in sel_items) >= sel_end or max(i[2] for i in train_items) >= train_end:
        raise TrainingError("anchor at/after the split end")
    if "anchors" in hooks:
        hooks["anchors"]("train", train_items)
        hooks["anchors"]("selection", sel_items)
    if cfg["calibration"]["method"] in (cal_mod.CONFORMAL, cal_mod.STACK) or cfg["calibration"]["candidates"]:
        raise TrainingError("conformal_quantile / stack_loglinear / calibration.candidates are implemented for the neural "
                            "families only")
    fit_opts = calibration_fit_options(cfg["calibration"])
    if fit_opts["fit_rows"] != "anchors" or fit_opts["forward_gate"]:
        raise TrainingError("calibration.fit_rows='dense' / calibration.forward_gate are implemented for the neural families "
                            "only (family A supports calibration.fit_loss)")
    ncfg = net_config_from({**cfg["net"], "family": "B"}, prep.meta)       # only for the A-relevant fields
    acfg = ACfg.from_net(ncfg)
    self_only = cfg["net"]["mode"] == "self"
    d_q, h_q = eval_queries(dcfg)
    tr = collect_a_rows(prep, panel, train_items, dcfg, lcfg, acfg, d_q=d_q, h_q=h_q, exit_before_ns=train_end,
                        self_only=self_only)
    sl = collect_a_rows(prep, panel, sel_items, dcfg, lcfg, acfg, d_q=d_q, h_q=h_q, exit_before_ns=sel_end,
                        self_only=self_only)
    t_data = time.time() - t0
    t1 = time.time()
    m = tr["valid"]
    # blocked CV groups = calendar month of the asof (no leakage across adjacent rows of the same period)
    grp = (tr["asof"][m] // (30 * 86_400 * 1_000_000_000)).astype(np.int64)
    ridge = RidgeA().fit(tr["X"][m], tr["z"][m], groups=grp, cells=tr["cells"][m])
    mu, sg = ridge.predict(sl["X"], cells=sl["cells"])
    v = sl["valid"]
    rows = {"w": np.ones((int(v.sum()), 1)), "mu": mu[v][:, None], "sigma": sg[v][:, None], "z": sl["z"][v],
            "d": d_q[sl["cells"][v]], "h": h_q[sl["cells"][v]]}
    per_dh_raw = calibrated_per_dh(rows, identity_calibration(dcfg.eval_dh))
    raw_score = balanced_score(wts, panel.name, per_dh_raw)
    fit_span = [int(sel_start), int(sel_end)]
    ccfg = cfg["calibration"]
    if ccfg["method"] == "sigma_scale" and ccfg.get("group_by", "none") != "none":
        rows["cal_group"] = cal_mod.row_groups(ccfg["group_by"], prep, sl["sid"][v], sl["asof"][v])
    cal = _fit_one_calibration(ccfg["method"], ccfg, rows, dcfg.eval_dh, wts, fit_span, data_version, label_cfg=lcfg)
    per_dh_cal = calibrated_per_dh(rows, cal, prepared=prep)
    cal_score = balanced_score(wts, panel.name, per_dh_cal)
    train_s = time.time() - t1
    tensors, rest = a_tensors_from_state(ridge.state())
    econ = sorted(_fitted_economic_ids(prep, panel, target_only=self_only))
    scope = make_scope(target_bar_seconds=panel.bar_seconds, history_bars=dcfg.lookback, dh=dcfg.eval_dh,
                       context_contract=context_contract(panel, prep), train_span=[int(train_start), int(train_end)],
                       selection_span=fit_span, available_from=int(max_available(prep)), seen_economic_ids=econ,
                       data_version=data_version,
                       versions={"feature": prep.feature_hash, "label": short_hash(asdict(lcfg), 12),
                                 "calibration": calibration_version(cal), "code": __version__, **_provenance(wts, panel.name, dcfg.eval_dh)},
                       self_only_supported=True)
    net = dict(cfg["net"])
    for key in ("rel_loc", "rel_loc_bound", "rel_loc_own"):
        if net.get(key) == HASH_NEUTRAL_DEFAULTS[f"net.{key}"]:
            net.pop(key)
    configs = {"net": net, "a_state": rest, "data": data_config_dict(dcfg), "feature": FeatureConfig.from_config(cfg).to_dict(),
               "label": asdict(lcfg), "train": artifact_train_section(cfg["train"]), "calibration": artifact_calibration_config(cfg["calibration"]),
               "panel": panel_to_dict(panel),
               "split": {k: v for k, v in split.items() if k in ("train_start", "train_end", "validation_start", "validation_end")},
               "config_hash": chash, "self_only": bool(self_only)}
    scope.update(ladder_scope_entries(prep, panel.bar_seconds))   # L35: requires / source versions; {} with the ladder off
    scope.update(seal_policy.scope_entries())                # "external": research_evidence=false (part of the model id)
    model_id = save_artifact(out / "model.rmf", kind=KIND_A, tensors=tensors, configs=configs, scope=scope, calibration=cal,
                             meta={"system": meta.get("system"), "fold": meta.get("fold"), "seed": seed})
    _atomic_text(out / "config.json", json.dumps(cfg, indent=1, sort_keys=True))
    wall = time.time() - t_start
    dev_rep = device_report(dev)
    report = {
        "kind": "train", "family": "A", "mode": cfg["net"]["mode"], "encoder": None, "panel": panel.name, "config": cfg,
        "config_hash": chash, "data_version": data_version, "model_id": model_id, "device_report": dev_rep,
        "peak_vram_bytes": None, "peak_ram_bytes": peak_ram_bytes(), "n_params": int(sum(np.asarray(t).size for t in tensors.values())),
        "timings": {"data_s": t_data, "train_s": train_s, "wall_s": wall},
        "split": {"train": [train_start, train_end], "selection": [sel_start, sel_end],
                  "test_ignored": [split.get("test_start"), split.get("test_end")]},
        "anchors": {"train": len(train_items), "selection": len(sel_items),
                    "max_train_asof": max(i[2] for i in train_items), "max_selection_asof": max(i[2] for i in sel_items),
                    "max_available_loaded": max_available(prep), "stride": dcfg.row_stride,
                    **({"train_stride": train_stride} if train_stride != dcfg.row_stride else {})},
        "history": [], "best_epoch": 0, "epochs_run": 0,
        "selection": {"raw_score": raw_score, "calibrated_score": cal_score,
                      "per_dh_raw": {f"{d},{h}": v for (d, h), v in per_dh_raw.items()},
                      "per_dh_calibrated": {f"{d},{h}": v for (d, h), v in per_dh_cal.items()},
                      "ridge_lambda_mean": float(np.mean([m_["mean"]["lam"] for m_ in ridge.models_.values()])),
                      "train_rows": int(m.sum()), "selection_rows": int(v.sum())},
        "calibration": cal, "weights_version": wts.version, "sealed_data_used": bool(sealed_used), "meta": meta, "seed": seed,
        **_report_provenance(wts, panel.name, dcfg.eval_dh), **_policy_report(seal_policy),
    }
    _atomic_text(out / "training.json", json.dumps(report, indent=1, sort_keys=True, default=_json_default))
    _append_trial(trials_path, report, meta, family="A", mode=cfg["net"]["mode"], encoder=None, panel=panel.name, seed=seed,
                  selection_score=cal_score, components=report["selection"]["per_dh_calibrated"], wall_s=wall,
                  device="cpu", peak_vram=None, model_id=model_id, data_version=data_version, chash=chash)
    return report


# =================================================================================================
# CLI / orderly shutdown
# =================================================================================================
def finish(code: int, *, force_exit: bool = False) -> int:
    """Orderly shutdown: flush logs, release the device; only when ``device.force_exit_on_hang`` is set (a reproduced
    backend shutdown hang) the process is ended with ``os._exit(code)`` AFTER everything is flushed, keeping the code."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
    gc.collect()
    if torch.cuda.is_initialized():
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    if force_exit:
        os._exit(int(code))
    return int(code)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rmf.trainer", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", required=True, choices=["cpu", "cuda", "directml"])
    ap.add_argument("--set", action="append", default=[], dest="overrides")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tag", action="append", default=[], help="bookkeeping key=value (system, fold, ...)")
    ap.add_argument("--trials", default="results/trials.jsonl")
    ap.add_argument("--weights", default=None)
    args = ap.parse_args(argv)
    bad_tags = [t for t in args.tag if "=" not in t or not t.split("=", 1)[0].strip()]
    if bad_tags:
        ap.error(f"--tag takes key=value with a non-empty key, got {bad_tags!r}")
    meta = dict(t.split("=", 1) for t in args.tag)
    cfg: Mapping | None = None
    code = 0
    try:                                         # a config that cannot be read still ends through finish()
        if args.resume:
            base = json.loads((Path(args.out) / "config.json").read_text(encoding="utf-8"))
            cfg = load_config(base, command="train")
        else:
            cfg = load_config(args.config, overrides=args.overrides + [f"device.name={args.device}"], command="train")
        rep = train(cfg, args.out, device=args.device, resume=args.resume, meta=meta, weights=args.weights,
                    trials_path=args.trials)
        print(json.dumps({k: rep.get(k) for k in ("model_id", "best_epoch", "epochs_run", "n_params")}, default=_json_default))
    except BaseException:  # noqa: BLE001 - report, keep a non-zero code, still shut down in order
        import traceback

        traceback.print_exc()
        code = 1
    return finish(code, force_exit=bool((cfg or {}).get("device", {}).get("force_exit_on_hang", False)))


if __name__ == "__main__":
    sys.exit(main())
