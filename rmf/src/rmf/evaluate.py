"""Forecast record writer: anchors -> calibrated log-return mixtures -> canonical parquet.

``write_records`` is the ONLY producer of record files for the neural families and for the ridge reference A
(LightGBM variants build their rows in scripts/screen_a.py but reuse :func:`record_table`).  Records carry NO realised
values; ``scripts/score.py`` derives labels from the Store.  Rows of an ensemble (several artifacts, ``seed=-1``) hold the
union of the per-member calibrated mixtures (equal member weights by default, or explicit positive ``member_weights``).

Calibration goes through ``calibration.apply_calibration`` (the same entry the API uses).  A ``conformal_quantile``
calibration is not a Gaussian mixture: its records carry the mixture (``weights/loc/scale``, already sigma-scaled by the
conformal base multiplier) PLUS the per-row monotone PIT map in two extra columns ``recal_u`` / ``recal_g`` (the predictive
CDF is ``g o F``) and the integration settings in the parquet schema metadata ``rmf_recal``; ``scripts/score.py`` derives
every metric of such rows from ``g o F``.  Conformal records of an ensemble are refused (no single ``g`` exists).  Placebo
models are evaluated with placebo batches and carry the ``PLACEBO_MODEL`` warning; anchors without an admissible donor are
dropped and counted (never silent).

REL artifacts (``net.rel="xs"``): the artifact's ``configs["data"]`` carries the xs settings, so
``build_batch`` adds ``xs_stat`` / ``xs_n`` (the same-market statistics of the panel's context streams at each anchor's
as-of, market groups through the artifact's vocabulary for schema v2); the records' ``n_context_pooled`` is the peer count
``xs_n`` and ``selection_method`` is ``"xs_market"``.  No code path here is specific to them.

Ladder artifacts (``feature.ladder``): the finer stores the artifact was trained with
(``scope.requires``, role "ladder") are bound with ``write_records(..., sources={bar_seconds: Store | store directory})`` and
loaded cut at ``end`` like the panel's store.  A required source that is not bound is refused (``allow_missing_sources=True``
writes the no-source rows instead, i.e. what ``rmf.api.predict`` serves with ``SOURCE_MISSING``); the report names the bound
sources and their data versions.
"""
from __future__ import annotations

import dataclasses
import json
import os
import tempfile
import threading
from contextlib import nullcontext
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .artifact import KIND_A, KIND_NET, Artifact, load_artifact, _publish_new_file
from .calibration import (CONFORMAL, STACK, apply_calibration, calibration_version, row_groups,
                          select_calibration, mixture_log_std, stack_feature_matrix)
from .config import iso_to_ns
from .device import device_report, resolve_device
from .features import FeatureConfig, Prepared, prepare, prepared_feature_hash, source_stores
from .forecast import RECORD_SCHEMA, columns_to_table, short_hash, return_start_text
from .ids import split_stream_id
from .labels import LabelConfig
from .ladder import LADDER_ROLE, usable_sources
from .models.net import Net, NetConfig, batch_need, effective_scale
from .policy import is_research_evidence
from .sampler import DataConfig, anchors_for, build_batch, placebo_audit
from .trainer import (a_state_from_tensors, batch_to_torch, light_audit_batch, load_store_cut, panel_from_config,
                      panel_from_dict, placebo_batch_indices, truncate_prepared, protocol_scale)

CLOCK = "target_bars"
RECAL_FIELDS = [
    pa.field("recal_u", RECORD_SCHEMA.field("weights").type),
    pa.field("recal_g", RECORD_SCHEMA.field("weights").type),
]
RECORD_SCHEMA_RECAL = pa.schema(list(RECORD_SCHEMA) + RECAL_FIELDS)
RECAL_METADATA_KEY = b"rmf_recal"
_INT32_MAX = int(np.iinfo(np.int32).max)


class EvaluationError(RuntimeError):
    pass


def _ns(x) -> int:
    return int(x) if isinstance(x, (int, np.integer)) else iso_to_ns(str(x))


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, draft = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(draft)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _normalize_member_weights(member_weights: Sequence[float], order: Sequence[int], n_members: int) -> np.ndarray:
    if any(isinstance(w, (bool, np.bool_)) for w in member_weights):
        raise EvaluationError("member_weights requires one finite positive number per artifact")
    try:
        arr = np.asarray(member_weights, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise EvaluationError("member_weights requires one finite positive number per artifact") from exc
    if arr.ndim != 1 or len(arr) != n_members or not np.isfinite(arr).all() or not (arr > 0.0).all():
        raise EvaluationError("member_weights requires one finite positive number per artifact")
    arr = arr[list(order)]
    # w / sum(w), the historical formula (ensemble weights stay bit-identical); only a sum that overflows (e.g. two
    # weights of 1e308) is scaled by the largest weight first.
    with np.errstate(over="ignore", invalid="ignore"):
        total = float(arr.sum())
    if np.isfinite(total) and total > 0.0:
        normalized = arr / total
    else:
        scaled = arr / float(arr.max())
        total = float(scaled.sum())
        if not np.isfinite(total) or total <= 0.0:
            raise EvaluationError("member_weights requires one finite positive number per artifact")
        normalized = scaled / total
    if not np.isfinite(normalized).all() or not (normalized > 0.0).all():
        raise EvaluationError("member_weights must remain positive after normalization")
    return normalized


@dataclass
class Member:
    art: Artifact
    kind: str
    net: Net | None = None
    ridge: object | None = None
    acfg: object | None = None

    @property
    def mode(self) -> str:
        return self.art.configs["net"]["mode"]


_LOAD_RNG_LOCK = threading.RLock()


def member_order_key(member):
    """Canonical law reduction order with a unique tie break for otherwise identical laws."""
    art = member.art
    order = art.configs.get("ternary_order", art.model_id)
    return (art.configs.get("ternary", {}).get("law_order", order), art.model_id)


def _validate_ternary(art, cfg):
    if "ternary_order" in art.configs:
        from .ternary import validate_order
        try:
            validate_order(art.configs["ternary_order"])
            if "ternary" in art.configs or art.configs.get("train", {}).get("ternary_direction") not in ("immediate", "grid", "close_position", "price_regime", "self_lags", "self_gap"):
                raise ValueError("conflicting distribution order")
        except ValueError as exc:
            raise EvaluationError("invalid direction order") from exc
    if "ternary" in art.configs:
        from .ternary import validate_spec
        spec, data = art.configs["ternary"], art.configs["data"]
        try:
            validate_spec(spec)
            scope = {f"{d},{h}" for d, h in data["eval_dh"]}
            train = art.configs["train"]
            mode = train.get("ternary_direction")
            if (mode not in ("immediate", "grid", "close_position", "price_regime", "self_lags", "self_gap") or cfg.mode == "placebo"
                    or (mode in ("self_lags", "self_gap")) != (spec["version"] == 4)
                    or (spec["version"] == 4 and (cfg.mode != "self" or mode != spec["cells"]["0,1"]["basis"]))
                    or (mode == "close_position") != (spec["version"] == 2)
                    or (mode == "price_regime") != (spec["version"] == 3)
                    or (spec["version"] in (2, 3) and not art.configs["feature"].get("close_position"))
                    or train.get("null_direction_flip") or train.get("null_label_shuffle", "off") != "off"
                    or (mode in ("immediate", "close_position") and set(spec["cells"]) != {"0,1"})
                    or not set(spec["cells"]).issubset(scope)
                    or ("dic_sign" in spec and train.get("dic_sign") is not True)
                    or ("horizons" in spec and (not train.get("ternary_horizons") or mode == "grid"
                                                or not set(spec["horizons"]["cells"]).issubset(scope)))
                    or (spec["peers"] and (cfg.mode == "self" or cfg.rel != "xs" or not data.get("xs_stats")
                                            or not {"ret", "breadth", "f9"} <= set(data["xs_stat_names"])))):
                raise ValueError("ternary direction outside model scope")
        except (KeyError, ValueError, TypeError) as exc:
            raise EvaluationError("invalid ternary direction model") from exc


def _load_network(art, dev) -> Net:
    """Load trained tensors without inheriting a caller's default device or reduced precision."""
    cfg = NetConfig.from_dict(art.configs["net"])
    _validate_ternary(art, cfg)
    with _LOAD_RNG_LOCK, torch.device("cpu"), torch.random.fork_rng(devices=[]):
        net = Net(cfg, lookback=int(art.configs["data"]["lookback"])).float()
    net.load_state_dict(art.state_dict())
    return net.to(dev).eval()


def load_member(path, dev) -> Member:
    art = load_artifact(path)
    if art.kind != KIND_NET and "ternary" in art.configs:
        raise EvaluationError("ternary direction requires a neural model")
    if art.kind == KIND_NET:
        if dev is None:
            raise EvaluationError("neural artifacts need a device")
        net = _load_network(art, dev)
        return Member(art, KIND_NET, net=net)
    if art.kind == KIND_A:
        from .models.reference_a import ACfg, RidgeA

        ridge = RidgeA.from_state(a_state_from_tensors(art.tensors, art.configs["a_state"]))
        ncfg = NetConfig.from_dict({**art.configs["net"], "cat_vocab_sizes": [1] * 5, "n_features": 9, "n_q": 5})
        return Member(art, KIND_A, ridge=ridge, acfg=ACfg.from_net(ncfg))
    raise EvaluationError(f"unknown artifact kind {art.kind!r}")


def _check_compatible(members: Sequence[Member]) -> None:
    if not members:
        raise EvaluationError("no artifact given")
    if len({m.art.model_id for m in members}) != len(members):
        raise EvaluationError("ensemble members must have distinct model identities")
    a = members[0].art
    a_label_ver = a.scope.get("versions", {}).get("label", "")
    a_self_only = bool(a.configs.get("self_only", False))
    keys = ("panel", "data", "feature", "label")
    for m in members[1:]:
        for k in keys:
            if m.art.configs[k] != a.configs[k]:
                raise EvaluationError(f"ensemble members disagree on configs[{k!r}]")
        if m.kind != members[0].kind or m.mode != members[0].mode:
            raise EvaluationError("ensemble members must share kind and mode")
        if m.kind == KIND_A and bool(m.art.configs.get("self_only", False)) != a_self_only:
            raise EvaluationError("ensemble members disagree on self_only")
        if m.art.scope["supported"] != a.scope["supported"]:
            raise EvaluationError("ensemble members disagree on scope.supported")
        if m.art.scope["data_versions"] != a.scope["data_versions"]:
            raise EvaluationError("ensemble members were trained on different data_versions")
        if m.art.scope.get("versions", {}).get("label", "") != a_label_ver:
            raise EvaluationError("ensemble members disagree on scope.versions.label")
        # Schema v2: one batch serves every member, so the members must read the same category
        # codes -- all from the store (v1: cat_vocab is None) or all through the same artifact vocabulary
        if m.art.cat_vocab != a.cat_vocab:
            raise EvaluationError("ensemble members carry different category vocabularies (artifact schema v1 / v2 mixed, "
                                  "or v2 artifacts trained with different vocabularies)")


def ensemble_provenance(members: Sequence[Member]) -> tuple[set, int | None]:
    """A forecast has seen a target only if every member has, and is
    retrospective whenever any member used information after the as-of."""
    seen = set.intersection(*(set(m.art.scope["seen_economic_ids"]) for m in members))
    cutoffs = [int(m.art.scope["available_from"]) for m in members
               if m.art.scope.get("available_from") is not None]
    return seen, max(cutoffs, default=None)


def bind_artifact_vocab(prep: Prepared, members: Sequence[Member]) -> Prepared:
    """Category codes of a schema-v2 artifact: the prepared data re-bound to the ARTIFACT's
    vocabulary, so ``tgt_cat`` / ``ctx_cat`` are produced by mapping category VALUES through the vocabulary the model was
    trained with (a value it does not hold -> 0 = UNKNOWN), not through the store's own sorted lists.  A v1 artifact
    (``cat_vocab`` is None) returns ``prep`` itself: its codes come from the store, as before.  Only the metadata table's
    vocabulary changes; streams, features, ``data_version`` and the sampler caches (which hold no code) are shared."""
    vocab = members[0].art.cat_vocab
    if vocab is None:
        return prep
    if prep.meta.vocab == {f: list(v) for f, v in vocab.items()}:
        return prep                                           # the store already uses the artifact's vocabulary
    return dataclasses.replace(prep, meta=prep.meta.with_vocab(vocab))


def check_research_evidence(members: Sequence[Member]) -> None:
    """Provenance guard of the record writer (``rmf.policy``): an artifact trained under ``protocol.seal_policy="external"``
    carries ``scope.research_evidence = false`` and is never written as an evaluation record, the only input of
    ``scripts/score.py`` -- so it can never be scored as evidence of the research protocol."""
    bad = [m.art.model_id[:12] for m in members if not is_research_evidence(m.art.scope)]
    if bad:
        raise EvaluationError(f"artifact(s) {bad} carry scope.research_evidence=false (trained under protocol.seal_policy="
                              "'external'): they are not research-protocol evidence and no evaluation record is written "
                              "for them (forecasts of such a model come from rmf.api.predict)")


def ladder_requires(members: Sequence[Member]) -> dict:
    """``{bar_seconds: optional}`` of the ladder sources an artifact (ensemble) was trained with (``scope.requires`` entries
    of role "ladder"; ``{}`` for an artifact without the ladder or trained without a source).  The members must agree."""
    def of(m):
        return {float(e["bar_seconds"]): bool(e.get("optional", True))
                for e in (m.art.scope.get("requires") or []) if e.get("role") == LADDER_ROLE}
    req = of(members[0])
    if any(of(m) != req for m in members[1:]):
        raise EvaluationError("ensemble members were trained with different ladder sources (scope.requires)")
    return req


def missing_ladder_sources(prepared: Prepared, fcfg: FeatureConfig, req: Mapping, target_bar_seconds: float) -> list:
    """The required ladder sources that are NOT bound in ``prepared`` (sorted bar sizes; ``[]`` with the ladder off).
    Refused: prepared data that binds a usable finer source the artifact was not trained with (its rows would hold states
    the model never saw), or a missing source that the artifact does not declare optional."""
    if not fcfg.ladder:
        return []
    have = {float(f) for f in (getattr(prepared, "ladder_data_versions", None) or {})}
    extra = [f for f in usable_sources(target_bar_seconds, sorted(have), fcfg.ladder_halflife_seconds) if f not in req]
    if extra:
        raise EvaluationError(f"the prepared data binds ladder sources {extra} the artifact was not trained with "
                              f"(scope.requires: {sorted(req)})")
    missing = sorted(f for f in req if f not in have)
    hard = [f for f in missing if not req[f]]
    if hard:
        raise EvaluationError(f"the artifact requires the ladder sources {hard} (scope.requires, optional=false); bind them "
                              "with sources={bar_seconds: store}")
    return missing


def members_batch_need(members: Sequence[Member], *, placebo: bool = False, semantic: bool = False):
    """The ``need`` argument of ``build_batch`` for a batch that every member reads: the union of the members' own
    ``Net.batch_need`` sets; ``None`` (the full batch) as soon as one member needs it -- a network mode that reads the
    context sequences, the ridge reference A (its features read them), placebo batches (the audit reads them)."""
    need = frozenset()
    for m in members:
        n = (batch_need(m.net.cfg, m.net.mode, placebo=placebo, semantic=True) if semantic
             else m.net.batch_need(placebo=placebo)) if m.kind == KIND_NET and m.net is not None else None
        if n is None:
            return None
        need = need | n
    return need


def ensemble_model_id(members: Sequence[Member], member_weights: Sequence[float] | None = None) -> str:
    """Stable ensemble ID; explicit weighted mixtures cannot collide with equal-member ensembles."""
    if len(members) == 1:
        return members[0].art.model_id
    if member_weights is None:
        return "ens:" + short_hash(sorted(m.art.model_id for m in members), 24)
    if len(member_weights) != len(members):
        raise EvaluationError("member_weights must match number of artifacts")
    return "ensw:" + short_hash(sorted((m.art.model_id, float(w))
                                       for m, w in zip(members, member_weights)), 24)


def record_table(*, model_id: str, data_version: str, label_version: str, scope_version: str, calibration_version_: str,
                 target_stream: np.ndarray, asof: np.ndarray, last_event: np.ndarray, ref_price: np.ndarray,
                 currency: np.ndarray, d: np.ndarray, h: np.ndarray, bar_seconds: np.ndarray, status: np.ndarray,
                 n_pooled: np.ndarray, n_attended: np.ndarray, selection_method: Sequence[str],
                 selection_hash: Sequence[str], context_contract_: str, weights: np.ndarray, loc: np.ndarray,
                 scale: np.ndarray, warnings: Sequence[Sequence[str]], system: str, variant: str, seed: int, fold: str,
                 panel: str, recal: tuple | None = None) -> pa.Table:
    """Assemble a record table in the exact canonical schema.  ``weights/loc/scale`` [n,K] log-return mixtures;
    rows with ``status != 'OK'`` get null numbers."""
    n = len(asof)
    weights = np.asarray(weights, dtype=np.float64)
    loc = np.asarray(loc, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    if weights.ndim != 2 or loc.shape != weights.shape or scale.shape != weights.shape or weights.shape[0] != n:
        raise EvaluationError(f"mixture arrays must have shape ({n}, K); got {weights.shape}, {loc.shape}, {scale.shape}")
    status = np.asarray(status, dtype=object)
    ok = status == "OK"
    not_ok_arrow = pa.array(~ok)
    K = weights.shape[1]
    if (n + 1) * K > _INT32_MAX:
        raise EvaluationError(f"record_table chunk too large for Arrow int32 list offsets: n={n}, K={K}")
    offsets = pa.array(np.arange(0, (n + 1) * K, K, dtype=np.int32))

    def lst(a: np.ndarray) -> pa.Array:
        return pa.ListArray.from_arrays(offsets, pa.array(np.ascontiguousarray(a, dtype=np.float64).reshape(-1)),
                                        mask=not_ok_arrow)

    d_i32 = np.asarray(d, dtype=np.int32)
    h_i32 = np.asarray(h, dtype=np.int32)
    asof_list = np.asarray(asof, dtype=np.int64).tolist()
    d_list = d_i32.tolist()
    h_list = h_i32.tolist()
    stream_list = list(target_stream)
    model_prefix = model_id[:12]
    fid = [f"{model_prefix}:{s}:{a}:{dd}:{hh}" for s, a, dd, hh in zip(stream_list, asof_list, d_list, h_list)]
    rs_cache = {dv: return_start_text(dv) for dv in set(d_list)}
    cols = {
        "forecast_id": fid, "model_id": [model_id] * n, "data_version": [data_version] * n,
        "label_version": [label_version] * n, "scope_version": [scope_version] * n,
        "calibration_version": [calibration_version_] * n, "target_stream": stream_list, "asof": asof,
        "issued_at": asof, "last_target_event_time": last_event, "reference_price": ref_price, "reference_time": last_event,
        "currency": list(currency), "return_start": [rs_cache[x] for x in d_list],
        "d": d_i32, "h": h_i32, "horizon_nominal_seconds": h * bar_seconds, "clock": [CLOCK] * n,
        "status": list(status), "n_context_pooled": np.asarray(n_pooled, dtype=np.int32),
        "n_context_attended": np.asarray(n_attended, dtype=np.int32),
        "selection_method": list(selection_method), "selection_hash": list(selection_hash),
        "context_contract": [context_contract_] * n, "weights": lst(weights), "loc": lst(loc), "scale": lst(scale),
        "warnings": [list(w) for w in warnings], "ref_close": ref_price, "system": [system] * n, "variant": [variant] * n,
        "seed": np.full(n, seed, dtype=np.int32), "fold": [fold] * n, "panel": [panel] * n,
    }
    tbl = columns_to_table(cols)
    if recal is not None:                    # (u [P], g [n,P]): the monotone PIT map of every row (null for non-OK rows)
        uk = np.asarray(recal[0], dtype=np.float64)
        G = np.asarray(recal[1], dtype=np.float64)
        P = len(uk)
        if uk.ndim != 1 or G.shape != (n, P):
            raise EvaluationError(f"recal shapes must be ({P},) and ({n}, {P}); got {uk.shape} and {G.shape}")
        if (n + 1) * P > _INT32_MAX:
            raise EvaluationError(f"recal chunk too large for Arrow int32 list offsets: n={n}, P={P}")
        off = pa.array(np.arange(0, (n + 1) * P, P, dtype=np.int32))
        u_mat = np.broadcast_to(uk, (n, P))
        for name, arr in (("recal_u", u_mat), ("recal_g", G)):
            tbl = tbl.append_column(name, pa.ListArray.from_arrays(
                off, pa.array(np.ascontiguousarray(arr, dtype=np.float64).reshape(-1)), mask=not_ok_arrow))
    return tbl


def _ctx_hash(valid_row: np.ndarray) -> str:
    return short_hash(np.flatnonzero(valid_row).tolist(), 8)


def _member_predict(m: Member, batch: Mapping, dev, d_q, h_q, wanted_dh_idx: np.ndarray,
                    *, stable_cpu: bool = False, _torch_batch: Mapping | None = None):
    """-> (logw [B,Q,K], mu, sigma, mult [B,Q], diag): float64 mixture in the z-space of ``scale * mult`` (``mult`` =
    ``scale_mult`` of the network, 1 for B/C and the ridge reference) for the wanted query columns, plus diag dict.

    Opt-in ``stable_cpu`` evaluates the same FP32 weights in FP64 on CPU, then rounds the four
    network outputs once to FP32. This removes CPU GEMM batch-size roundoff from the
    issued mixture without forcing slow one-target calls, and restores the module's original
    dtype afterwards (FP32 -> FP64 -> FP32 is bit-exact). Default remains the exact
    legacy FP32 numerical contract (training / evaluation / existing ledger rows).
    On DirectML the FP32 network runs on the GPU and its four mixture outputs
    transfer to CPU for float64 distribution postprocessing.
    """
    if m.kind == KIND_NET:
        dev_t = torch.device(dev)
        if stable_cpu and dev_t.type != "cpu":
            raise EvaluationError("stable_cpu requires a CPU device")
        tb = dict(_torch_batch) if _torch_batch is not None else batch_to_torch(batch, dev_t)
        orig_dtype = None
        if stable_cpu:
            first_fp = next((t.dtype for t in m.net.parameters() if t.is_floating_point()), None)
            if first_fp is not None and first_fp != torch.float64:
                orig_dtype = first_fp
                m.net.double()
            tb = {key: (value.double() if isinstance(value, torch.Tensor) and value.is_floating_point()
                        else value) for key, value in tb.items()}
        try:
            precision = (torch.autocast(dev_t.type, enabled=False)
                         if dev_t.type in ("cpu", "cuda") else nullcontext())
            with torch.no_grad(), precision:
                out = m.net(tb)
        finally:
            if orig_dtype is not None:
                m.net.to(dtype=orig_dtype)
        if stable_cpu:
            # Convert the FP64 computed network outputs to a fixed FP32 representable
            # grid. Each target then has identical numbers regardless of batch shape.
            logw = torch.log_softmax(out["logits"].double(), dim=-1).float().double().cpu().numpy()
            mu = out["mu"].float().double().cpu().numpy()
            sg = out["sigma"].float().double().cpu().numpy()
            mult = out["scale_mult"].float().double().cpu().numpy()
        else:
            if dev_t.type == "privateuseone":  # DirectML does not support float64 log_softmax.
                host = {k: out[k].cpu() for k in ("logits", "mu", "sigma", "scale_mult")}
                out = {**out, **host}
            # Legacy records normalized the final K logits on CPU. The network
            # still runs on the requested device, and scoring already consumes host arrays.
            logits = out["logits"]
            if getattr(getattr(m.net, "head", None), "legacy_float32", False):
                logits = logits.cpu()
            logw = torch.log_softmax(logits.double(), dim=-1).cpu().numpy()
            mu = out["mu"].double().cpu().numpy()
            sg = out["sigma"].double().cpu().numpy()
            mult = out["scale_mult"].double().cpu().numpy()
        diag = {"n_pooled": out["diag"]["n_pooled"].cpu().numpy(), "n_attended": out["diag"]["n_attended"].cpu().numpy(),
                "selection_method": str(out["diag"]["selection_method"])}
        if "sqf_q" in out:                       # net.sqf_knots: the spline quantile layer (z units of scale * mult)
            diag["sqf_q"] = out["sqf_q"].double().cpu().numpy()[:, wanted_dh_idx]
            diag["sqf_xi"] = out["sqf_xi"].double().cpu().numpy()
            diag["sqf_tau"] = out["sqf_tau"].double().cpu().numpy()
    else:
        from .models.reference_a import a_features, expand_queries, dh_cell_ids

        self_only = bool(m.art.configs.get("self_only", False))
        X = a_features(batch, m.acfg, self_only=self_only)
        ex = expand_queries(X, batch)
        grid = [tuple(x) for x in m.art.scope["supported"][0]["dh"]]
        cells = dh_cell_ids(ex["queries"], grid)
        mu_, sg_ = m.ridge.predict(ex["X"], cells=cells)
        B, Q = batch["queries"].shape[:2]
        mu, sg = mu_.reshape(B, Q, 1), sg_.reshape(B, Q, 1)
        logw = np.zeros((B, Q, 1), dtype=np.float64)
        if self_only:
            npool = np.zeros(B, dtype=np.int64)
        else:
            npool = (batch["ctx_valid"] & ~batch["econ_excl"]).sum(1)
        diag = {"n_pooled": npool, "n_attended": np.zeros(B, dtype=np.int64),
                "selection_method": "self" if self_only else "a_summary"}
        mult = np.ones((B, Q), dtype=np.float64)
    return logw[:, wanted_dh_idx], mu[:, wanted_dh_idx], sg[:, wanted_dh_idx], mult[:, wanted_dh_idx], diag


def write_records(artifact_paths: Sequence[str | os.PathLike], store_dir, universe, *, start, end, dh, out_parquet,
                  system: str, variant: str, seed: int, fold: str, panel: str, device: str, placebo: bool = False,
                  placebo_split_start=None, batch_size: int = 128, prepared: Prepared | None = None,
                  audit_path: str | os.PathLike | None = None, max_audit_batches: int = 40,
                  stride: int | None = None, calibration_method: str | None = None, sources: Mapping | None = None,
                  allow_missing_sources: bool = False,
                  member_weights: Sequence[float] | None = None, replay_event_schedule: bool = False) -> dict:
    """Write the record parquet for anchors with ``start <= available < end``.

    ``universe``: None (use the artifact's panel lists) or a dict/path with ``target_streams`` / ``context_streams`` /
    ``exclude_streams`` / ``bar_seconds`` overriding them.  ``dh``: list of (d, h) or None (= artifact scope).
    ``placebo_split_start``: lower bound of donor times (default ``start``).
    Event exports issue on the first eligible peer publications, using only the arrivals known at issue.
    ``replay_event_schedule=True`` reproduces the retrospective sampling policy recorded by older event artifacts.
    ``calibration_method``: ``None`` = each artifact's primary calibration; else the name of a calibration the artifacts carry
    (their primary one or one of ``alternatives``), e.g. ``"sigma_scale"`` or ``"conformal_quantile"``.
    ``sources``: ``{bar_seconds: Store | store directory}`` (or the ``panels[].sources`` list) = the finer stores of a ladder
    artifact (module docstring; only the bar sizes the artifact requires are opened; with ``prepared`` they are already
    inside it).  ``allow_missing_sources``: write the no-source rows when a required source is not bound (default: refused).
    ``member_weights``: opt-in fixed positive weights per member, in ``artifact_paths`` order.  Must be
    strictly positive and finite and have positive finite sum; normalized before use.  ``None`` preserves the original
    equal-weight member mixture and its model ID exactly.  Never fit weights on this evaluation window."""
    t0 = time.time()
    out_path = Path(out_parquet)
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists (records are never overwritten)")
    if int(batch_size) <= 0:
        raise EvaluationError(f"batch_size must be positive, got {batch_size}")
    batch_size = int(batch_size)
    start_ns, end_ns = _ns(start), _ns(end)
    if end_ns <= start_ns:
        raise EvaluationError("empty evaluation window")
    dev = resolve_device(device) if device else None
    members = [load_member(p, dev) for p in artifact_paths]
    if not members:
        raise EvaluationError("no artifact given")
    _check_compatible(members)
    order = sorted(range(len(members)), key=lambda i: member_order_key(members[i]))
    normalized_member_weights = (
        _normalize_member_weights(member_weights, order, len(members)) if member_weights is not None else None
    )
    # Match API serialization and keep each explicit weight attached to its member.
    members = [members[i] for i in order]
    check_research_evidence(members)                         # before any data is read
    m0 = members[0]
    art0 = m0.art
    members_kind = m0.kind
    if dev is None:
        dev = resolve_device("cpu")
    dcfg = DataConfig(**{**art0.configs["data"], "eval_dh": tuple(tuple(x) for x in art0.configs["data"]["eval_dh"]),
                         "delays": tuple(art0.configs["data"]["delays"]),
                         "placebo_match_keys": tuple(art0.configs["data"]["placebo_match_keys"])})
    LabelConfig(**art0.configs["label"])                     # validate artifact label config schema
    fcfg = FeatureConfig(**art0.configs["feature"])
    eff_stride = int(dcfg.row_stride) if stride is None else int(stride)
    if eff_stride <= 0:
        raise EvaluationError(f"stride must be positive, got {eff_stride}")
    # ---- data: loaded, prepared with the artifact's feature config, physically cut at `end` ----
    req_src = ladder_requires(members)                       # L35: {bar_seconds: optional} the artifacts were trained with
    if prepared is None:
        st = load_store_cut(store_dir, end_ns)
        src = {}
        if fcfg.ladder and sources:                          # only the required sources are opened, cut at `end` as well
            given = dict(sources) if hasattr(sources, "items") else {e["bar_seconds"]: e["path"] for e in sources}
            src = source_stores({float(f): v for f, v in given.items() if float(f) in req_src and v is not None},
                                lambda p: load_store_cut(p, end_ns), end_ns=end_ns)
        prep_full = prepare(st, fcfg, sources=src, _rv_end_ns=end_ns)
        del st, src
    else:
        prep_full = prepared
    if prep_full.feature_hash != prepared_feature_hash(fcfg, getattr(prep_full, "rv_data_version", ""),
                                                       getattr(prep_full, "funding_data_version", ""),
                                                       getattr(prep_full, "ladder_data_versions", None)):
        raise EvaluationError("prepared data was built with a different feature config than the artifact")
    missing_src = missing_ladder_sources(prep_full, fcfg, req_src, float(art0.scope["supported"][0]["target_bar_seconds"]))
    if missing_src and not allow_missing_sources:
        raise EvaluationError(f"the artifact was trained with the ladder sources {missing_src} (scope.requires) and they are "
                              "not bound: pass sources={bar_seconds: store directory} (allow_missing_sources=True writes "
                              "the no-source rows)")
    ladder_versions = dict(getattr(prep_full, "ladder_data_versions", None) or {})
    data_version = prep_full.data_version
    prep = bind_artifact_vocab(truncate_prepared(prep_full, end_ns), members)   # v2: codes through the artifact's vocabulary
    del prep_full
    pdict = dict(art0.configs["panel"])
    if universe is not None:
        u = json.loads(Path(universe).read_text(encoding="utf-8")) if isinstance(universe, (str, os.PathLike)) else dict(universe)
        entry = {"name": pdict["name"], "bar_seconds": u.get("bar_seconds", pdict["bar_seconds"]),
                 "target_streams": u.get("target_streams", pdict["target_streams"]),
                 "context_streams": u.get("context_streams", pdict["context_streams"]),
                 "exclude_streams": u.get("exclude_streams", [])}
        pspec = panel_from_config(entry, prep)
    else:
        pspec = panel_from_dict(pdict)
        pspec.target_streams = [s for s in pspec.target_streams if s in prep.streams]
        pspec.context_streams = [s for s in pspec.context_streams if s in prep.streams]
    # ---- queries ----
    scope_dh = [tuple(int(v) for v in x) for x in art0.scope["supported"][0]["dh"]]
    scope_dh_set = set(scope_dh)
    raw_dh = scope_dh if dh is None else dh
    want = []
    seen_dh = set()
    for x in raw_dh:
        pair = tuple(int(v) for v in x)
        if len(pair) != 2:
            raise EvaluationError(f"invalid (d, h) query {x!r}")
        if pair not in scope_dh_set:
            raise EvaluationError(f"(d,h)={pair} is not in the artifact's supported scope {scope_dh}")
        if pair in seen_dh:
            raise EvaluationError(f"duplicate (d,h)={pair} in evaluation query")
        seen_dh.add(pair)
        want.append(pair)
    if not want:
        raise EvaluationError("empty dh query")
    d_q = np.array([a for a, _ in want], dtype=np.int64)
    h_q = np.array([b for _, b in want], dtype=np.int64)
    full_dh = [tuple(int(v) for v in x) for x in dcfg.eval_dh]
    if members_kind == KIND_A:
        full_dh_idx = {pair: idx for idx, pair in enumerate(full_dh)}
        missing_eval_dh = [pair for pair in want if pair not in full_dh_idx]
        if missing_eval_dh:
            raise EvaluationError(f"(d,h)={missing_eval_dh} not present in data.eval_dh {full_dh}")
        wanted_idx = np.array([full_dh_idx[x] for x in want], dtype=np.int64)
        batch_d_q = np.array([x[0] for x in full_dh], dtype=np.int64)
        batch_h_q = np.array([x[1] for x in full_dh], dtype=np.int64)
    else:
        wanted_idx = np.arange(len(want), dtype=np.int64)
        batch_d_q = d_q
        batch_h_q = h_q
    cal_methods = [calibration_method or m.art.calibration["method"] for m in members]
    selected_cals = [select_calibration(m_.art.calibration, meth) for m_, meth in zip(members, cal_methods)]
    conformal = CONFORMAL in cal_methods
    if conformal and (len(members) > 1 or any(x != CONFORMAL for x in cal_methods)):
        raise EvaluationError("conformal_quantile records are written for one artifact at a time "
                              "(the mixture of recalibrated members is not a single g o F)")
    if conformal and m0.kind != KIND_NET:
        raise EvaluationError("conformal_quantile applies to the neural families only")
    if STACK in cal_methods and m0.kind != KIND_NET:
        raise EvaluationError("stack_loglinear applies to the neural families only")
    # ---- anchors ----
    anchor_cfg = (dataclasses.replace(dcfg, anchor_mode="event_causal")
                  if dcfg.anchor_mode == "event" and not replay_event_schedule else dcfg)
    items = anchors_for(prep, pspec, start_ns, end_ns, anchor_cfg, stride=eff_stride, visible_only=True)
    if not items:
        raise EvaluationError("no anchors in the evaluation window")
    min_anchor_asof = min(i[2] for i in items)
    max_anchor_asof = max(i[2] for i in items)
    if min_anchor_asof < start_ns or max_anchor_asof >= end_ns:
        raise EvaluationError(f"anchor outside evaluation window [{start_ns}, {end_ns}): [{min_anchor_asof}, {max_anchor_asof}]")
    sp_start = _ns(placebo_split_start) if placebo_split_start is not None else start_ns
    meta = prep.meta
    seen, avail_from = ensemble_provenance(members)
    model_id = ensemble_model_id(members, normalized_member_weights)
    label_version = art0.scope["versions"].get("label", "")
    scope_version = short_hash(art0.scope["supported"], 12)
    cal_version = short_hash([calibration_version(sel) for sel in selected_cals], 12)
    ctx_contract = art0.scope["supported"][0]["context_contract"]
    rng = np.random.default_rng(20261029)
    n_batches = (len(items) + batch_size - 1) // batch_size
    audit_indices = (set(placebo_batch_indices(n_batches, max_audit_batches))
                     if placebo and max_audit_batches > 0 else set())
    audit_batches = []
    tables, pending, n_rows, n_no_donor = [], 0, 0, 0
    writer = None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_schema = RECORD_SCHEMA
    if conformal:
        cs = selected_cals[0]["conformal"]
        out_schema = RECORD_SCHEMA_RECAL.with_metadata({RECAL_METADATA_KEY: json.dumps(
            {"n_grid": int(cs["integration_points"]), "n_sigmas": float(cs["integration_sigmas"])}).encode()})
    warn_placebo = bool(placebo) or m0.mode == "placebo"
    warn_source_missing = bool(missing_src)
    uses_stack = STACK in cal_methods
    group_kinds = {sel["group_by"] for sel in selected_cals if sel.get("group_by") not in (None, "none")}
    member_w = (np.full(len(members), 1.0 / len(members), dtype=np.float64)
                if normalized_member_weights is None else normalized_member_weights)
    # Precompute stream-invariant lookup tables outside the hot batch loop.
    stream_base_id = {s: split_stream_id(s)[0] for s in pspec.target_streams}
    unseen_streams = {s for s, base in stream_base_id.items() if meta.economic_id(base) not in seen}
    Q = len(want)
    # Only the context arrays the members read are built (None = the full batch: placebo, family A, fusion modes); the
    # records are bit-identical either way -- ctx_valid / econ_excl (selection_hash) exist in every batch.
    need = members_batch_need(members, placebo=bool(placebo))
    from .external_signals import feed_for_members
    ext_feed = feed_for_members(members, split_end_ns=end_ns)
    if ext_feed is not None:
        ext_feed.bind_universe(s for s, ps in prep.streams.items() if len(ps.available)
                               and (end_ns is None or ps.available[0] < end_ns))
    fd, draft = tempfile.mkstemp(dir=out_path.parent, prefix=f".{out_path.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(draft)
    try:
        for bi, a in enumerate(range(0, len(items), batch_size)):
            chunk = items[a:a + batch_size]
            do_audit = bi in audit_indices
            batch = build_batch(prep, chunk, pspec, batch_d_q, batch_h_q, dcfg,
                                exit_before_ns=None, rng=rng, augment=False, placebo=bool(placebo), with_labels=False,
                                label_cfg=None, split_start_ns=sp_start if placebo else None, audit=do_audit, need=need,
                                external=ext_feed)
            n_no_donor += int(batch["meta"]["placebo_no_donor"])
            if do_audit:
                # Entirely dropped batches still contribute to donor coverage.
                audit_batches.append(light_audit_batch(batch))
            B = batch["tgt_x"].shape[0]
            if B == 0:
                continue
            sids = np.array(batch["target_sid"], dtype=object)
            asof = np.asarray(batch["asof"], dtype=np.int64)
            scale_all = np.asarray(batch["scale"], dtype=np.float64)
            scale_in = scale_all[:, wanted_idx] if members_kind == KIND_A else scale_all
            # Reference bar of each anchor (index k = last visible bar); guard against k < 0 (future lookahead).
            ks = np.empty(B, dtype=np.int64)
            logc_vals = np.empty(B, dtype=np.float64)
            last_ev = np.empty(B, dtype=np.int64)
            bar_s = np.empty(B, dtype=np.float64)
            for i, (s, t) in enumerate(zip(sids, asof)):
                st_s = prep.streams[s]
                k = int(np.searchsorted(st_s.available, int(t), side="right")) - 1
                if k < 0:
                    raise EvaluationError(f"anchor ({s}, asof={int(t)}) has no visible bar (k=-1)")
                ks[i] = k
                logc_vals[i] = st_s.logc[k]
                last_ev[i] = st_s.close_time[k]
                bar_s[i] = st_s.bar_seconds
            ref_price = np.exp(logc_vals)
            rows = B * Q
            sids_r = np.repeat(sids, Q)
            asof_r = np.repeat(asof, Q)
            d_tile = np.tile(d_q, B)
            h_tile = np.tile(h_q, B)
            # Build GPU/CPU torch batch once per batch instead of once per ensemble member.
            shared_tb = batch_to_torch(batch, dev) if members_kind == KIND_NET else None
            # Members -> union mixture in log-return space.
            w_parts, loc_parts, sc_parts = [], [], []
            diag0 = None
            recal = None
            stack_x = {}
            sc_prot = protocol_scale(prep, batch, h_q, scale_in) if uses_stack else None
            # Rates are indexed by the current chunk's streams, issue times and horizons.
            flat_stream_cache: dict = {}
            cal_groups = {kind: np.repeat(row_groups(kind, prep, sids, asof), Q) for kind in group_kinds}
            eff_ok = np.ones((B, Q), dtype=bool)
            for mi, mem in enumerate(members):
                lw, mu, sg, mult, diag = _member_predict(mem, batch, dev, d_q, h_q, wanted_idx, _torch_batch=shared_tb)
                if diag0 is None:
                    diag0 = diag
                elif diag["selection_method"] != diag0["selection_method"]:
                    raise EvaluationError("ensemble members disagreed on selection_method: "
                                          f"{diag0['selection_method']!r} vs {diag['selection_method']!r}")
                K_m = mu.shape[-1]
                raw_w = np.exp(lw)
                cal_in = {"weights": raw_w.reshape(rows, K_m), "loc": mu.reshape(rows, K_m),
                          "scale": sg.reshape(rows, K_m), "d": d_tile, "h": h_tile}
                selected = selected_cals[mi]
                eff = effective_scale({"scale": scale_in}, {"scale_mult": mult})
                eff_ok &= (eff > 0.0) & np.isfinite(eff)
                if cal_methods[mi] == STACK:
                    season = bool(selected["stack"]["season"])
                    if season not in stack_x:
                        stack_x[season] = np.repeat(stack_feature_matrix(prep, sids, asof, season), Q, axis=0)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        lsn = mixture_log_std(raw_w, mu, sg) + np.log(eff) - np.log(sc_prot)
                    cal_in.update(stack_x=stack_x[season], stack_log_snet=lsn.reshape(rows))
                if selected.get("group_by") in cal_groups:
                    cal_in["groups"] = cal_groups[selected["group_by"]]
                if span := selected.get("conformal", {}).get("flat_return_span"):
                    from .flat_return import attach_flat_rates
                    attach_flat_rates(cal_in, prep, sids_r, asof_r, span, flat_stream_cache)
                if selected.get("conformal", {}).get("peer_reversal"):
                    from .calibration import peer_reversal_signal
                    signal = peer_reversal_signal(batch, dcfg.xs_stat_names, dcfg.xs_min_peers)
                    cal_in["peer_reversal"] = np.repeat(signal, Q)
                if selected.get("conformal", {}).get("recent_interval"):
                    cal_in["recent_interval"] = (prep, sids_r, asof_r, mult.reshape(-1))
                cm = apply_calibration(cal_in, cal_methods[mi], mem.art.calibration)
                if cm.has_recal:
                    recal = (cm.recal_u, cm.recal_g)
                cm_w = getattr(cm, "weights", None)
                w_m = raw_w if cm_w is None else np.asarray(cm_w, dtype=np.float64).reshape(B, Q, K_m)
                sgc = np.asarray(cm.scale, dtype=np.float64).reshape(B, Q, K_m)
                w_parts.append(w_m * member_w[mi])
                loc_parts.append(np.asarray(cm.loc, dtype=np.float64).reshape(B, Q, K_m) * eff[:, :, None])
                sc_parts.append(sgc * eff[:, :, None])
            if conformal != (recal is not None):
                raise EvaluationError("conformal calibration schema mismatch: expected recalibrated PIT map")
            w_raw = np.concatenate(w_parts, axis=-1)
            loc = np.concatenate(loc_parts, axis=-1)
            scl = np.concatenate(sc_parts, axis=-1)
            with np.errstate(divide="ignore", invalid="ignore"):
                w_sum = w_raw.sum(-1, keepdims=True)
                w = np.where(w_sum > 0.0, w_raw / w_sum, np.nan)
            ok_row = (
                eff_ok
                & (np.isfinite(ref_price) & (ref_price > 0.0))[:, None]
                & np.isfinite(w_raw).all(-1)
                & (w_raw >= 0.0).all(-1)
                & np.isfinite(w_sum[..., 0])
                & (w_sum[..., 0] > 0.0)
                & np.isfinite(w).all(-1)
                & np.isfinite(loc).all(-1)
                & np.isfinite(scl).all(-1)
                & (scl > 0.0).all(-1)
            )
            if recal is not None:
                recal_u_ok = np.isfinite(recal[0]).all()
                recal_g_ok = np.isfinite(np.asarray(recal[1], dtype=np.float64)).all(-1).reshape(B, Q)
                ok_row &= recal_u_ok & recal_g_ok
            cur = np.empty(B, dtype=object)
            warn = []
            for i in range(B):
                s = sids[i]
                base_id = stream_base_id.get(s)
                if base_id is None:
                    base_id = split_stream_id(s)[0]
                    stream_base_id[s] = base_id
                    if meta.economic_id(base_id) not in seen:
                        unseen_streams.add(s)
                mm = meta.as_of(base_id, int(asof[i]))
                c = mm.quote_currency if mm is not None else "UNKNOWN"
                cur[i] = c
                base_w = []
                if warn_placebo:
                    base_w.append("PLACEBO_MODEL")
                if warn_source_missing:
                    base_w.append("SOURCE_MISSING")
                if s in unseen_streams:
                    base_w.append("UNSEEN_TARGET")
                if avail_from is not None and asof[i] < avail_from:
                    base_w.append("RETROSPECTIVE")
                if c == "UNKNOWN":
                    base_w.append("CURRENCY_UNKNOWN")
                base_w_tuple = tuple(base_w)
                warn.extend([base_w_tuple] * Q)
            valid_rows = batch["ctx_valid"] & ~batch["econ_excl"]
            hashes = [_ctx_hash(valid_rows[i]) for i in range(B)]
            tbl = record_table(
                model_id=model_id, data_version=data_version, label_version=label_version, scope_version=scope_version,
                calibration_version_=cal_version, target_stream=sids_r, asof=asof_r, last_event=np.repeat(last_ev, Q),
                ref_price=np.repeat(ref_price, Q), currency=np.repeat(cur, Q), d=d_tile, h=h_tile,
                bar_seconds=np.repeat(bar_s, Q), status=np.where(ok_row.reshape(-1), "OK", "INSUFFICIENT_HISTORY").tolist(),
                n_pooled=np.repeat(diag0["n_pooled"], Q), n_attended=np.repeat(diag0["n_attended"], Q),
                selection_method=[diag0["selection_method"]] * rows, selection_hash=np.repeat(np.array(hashes, dtype=object), Q),
                context_contract_=ctx_contract, weights=w.reshape(rows, -1), loc=loc.reshape(rows, -1),
                scale=scl.reshape(rows, -1), warnings=warn, system=system, variant=variant, seed=seed, fold=fold, panel=panel,
                recal=recal)
            tables.append(tbl)
            pending += rows
            n_rows += rows
            if pending >= 200_000:
                if writer is None:
                    writer = pq.ParquetWriter(tmp_path, out_schema)
                writer.write_table(pa.concat_tables(tables))
                tables, pending = [], 0
        if tables:
            if writer is None:
                writer = pq.ParquetWriter(tmp_path, out_schema)
            writer.write_table(pa.concat_tables(tables))
        if writer is None:
            raise EvaluationError("no records produced")
        writer.close()
        writer = None
        _publish_new_file(tmp_path, out_path)
    finally:
        try:
            if writer is not None:
                writer.close()
        finally:
            tmp_path.unlink(missing_ok=True)
    report = {"out_parquet": str(out_path), "anchor_mode": anchor_cfg.anchor_mode,
              "n_anchors": len(items), "n_rows": n_rows, "n_placebo_no_donor": n_no_donor,
              "model_id": model_id, "member_model_ids": [m.art.model_id for m in members], "data_version": data_version,
              "window": [start_ns, end_ns], "dh": want, "seconds": time.time() - t0, "system": system, "variant": variant,
              "seed": seed, "fold": fold, "panel": panel, "placebo": bool(placebo),
              **({} if normalized_member_weights is None else
                 {"member_weights": normalized_member_weights.tolist()}),
              "max_anchor_asof": max_anchor_asof, "max_available_loaded": max(
                  (int(p.available[-1]) for p in prep.streams.values() if p.available.shape[0]), default=-1)}
    if members_kind == KIND_NET and dev.type == "privateuseone":
        report["device_report"] = device_report(dev)
        report["distribution_postprocess"] = {"device": "cpu", "dtype": "float64"}
    if fcfg.ladder:                                          # L35: what the ladder columns were computed from
        report["ladder_sources"] = {"bound": {f"{f:g}": v for f, v in sorted(ladder_versions.items())},
                                    "missing": [float(f) for f in missing_src]}
    if placebo and audit_batches:
        aud = placebo_audit(audit_batches)
        aud["n_anchors_total"] = len(items)
        aud["coverage_all_anchors"] = 1.0 - n_no_donor / max(len(items), 1)
        report["placebo_audit"] = aud
        if audit_path is not None:
            _write_text_atomic(Path(audit_path), json.dumps(aud, indent=1, sort_keys=True, default=_jd))
    return report


def _jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
