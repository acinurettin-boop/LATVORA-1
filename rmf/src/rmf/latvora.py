"""LATVORA-1 -- the stable public facade.

The integration API and ``rmf/scripts/latvora.py`` drive the two
release models, LATVORA-1-SELF and LATVORA-1-REL.  Every function here is a THIN wrapper of the module that does the work:
it builds or reads the release config, validates it, calls that module and returns a JSON-able report (plain ``dict`` /
``list`` / numbers / strings; ``json.dumps`` works on every return value).  The wrapped functions keep their own
signatures (``trainer.train``, ``relational.train_relational``, ``adapt.fine_tune``, ``update.incremental_update``,
``api.predict``, ``bundle.make_bundle`` / ``predict_bundle``, ``registry.Registry``, ``monitor.monitor_ledger``).

    profile(variant, bar_seconds, ...)           the release key set of one member (rmf.profiles)
    hpo_space(variant, bar_seconds)              the release search space and the keys that may not be searched
    plan(variant, bar_seconds, size=..., ...)    a size -> explicit keys, with the REAL parameter counts of the network
                                                 built from them (rmf.sizing; per block, per training stage)
    train(variant, bar_seconds, panels=..., split=..., out_dir=..., device=...)
                                                 Fresh Full Hybrid: one SELF or joint REL network. A frozen REL fit
                                                 can use a supplied SELF base or the explicit core preset.
    resume(out_dir, device)                      continue an interrupted ``train``
    train_relational(self_artifact, out_dir=..., device=...)   the relational stage alone, on an existing SELF run
    fine_tune(parent, out_dir=..., device=..., what_is_new=...)   more training on the parent's own spans
    update(parent, out_dir=..., device=..., new_start=..., new_end=..., old_eval_start=..., old_eval_end=...)
                                                 incremental update with new data (replay, gate; the parent is untouched)
    predict(artifacts, data, targets, asof=..., queries=..., device=...)        forecasts of one member
    make_bundle(members, out_path) / predict_bundle(bundle, data, targets, ...) the multi-resolution product
    inspect(path)                                an artifact, a bundle manifest or a run directory
    register / promote / rollback                the model registry (append-only; promotion is always an explicit act)
    settle(ledger, data) / monitor(ledger, model_id)   outcomes into the forecast ledger; the drift monitor on it
    feedback(parent, ledger, out_path, asof=...)  sigma recalibration from the model's own settled forecasts (a child
                                                 artifact only if it helps forward in time; no weight is touched)
    fine_tune_space(variant, bar_seconds)        the published fine-tune search space (continuing from a base)
    minimum_history(...) / validate_bars(...) / validate_store(...)   the input contract latvora-bars/v1
    evidence()                                   what the package declares about its evidence (no use ceiling)

The frozen public surface (names, signatures, schema names, refusal codes) is ``PUBLIC_API.md`` with its machine-readable
snapshot ``rmf/_data/public_api.json`` (``rmf.public_api``).

What the facade decides (and reports) itself
--------------------------------------------
* The config of ``train``: ``profiles.profile_config`` -- the release profile of the bar size, the caller's data binding
  (``panels``, ``split``), ``extra`` overrides last.
* The evaluation weight table (:func:`protocol_weights`): the repository table when it carries the panel
  (``P-GLOBAL``, ``P-C1h``, ``P-C15m``), else equal weights over the ``d = 1`` evaluation cells (all cells when there is
  no ``d = 1`` cell) built in memory -- any panel trains without a hand-written table.  The report says which.
* The config of ``fine_tune`` / ``update`` / ``train_relational``: the parent run's own ``config.json`` (next to the
  artifact) unless ``config`` is given; ``extra`` overrides last (``update.*`` keys, ``train.rel_*`` keys).
* Nothing is promoted, overwritten or deleted by any function; ``register`` makes a candidate only.

Sizes (``rmf.profiles`` "Sizes", ``rmf.sizing``): ``profile`` / ``hpo_space`` / ``plan`` / ``train``
accept ``preset="core"`` for the pooled size planner, with widths such as ``"w1024"`` or target parameter counts such as
``"1m"`` / ``"10m"`` / ``2500000``, ``policy=`` (``"width"`` | ``"balanced"`` | overrides), ``rel_size=`` and
``dims=``. Full Hybrid accepts explicit network dimensions through training overrides. A size is resolved to config keys before anything is
trained; every reported parameter count comes from the built network or the stored tensors (``training.json: params``,
``inspect``), never from the plan.  No gain from size is measured (``profiles.SIZED_MEASUREMENT``).

Honest labels (see the documentation): intraday members beat the linear reference in two periods; the daily
member in one of three; the relational GAIN is not shown (REL ships the capability, admitted per market by its forward
gate); profit is not shown.  No function here states more than that.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import profiles as P
from .config import (ConfigError, SCHEMA, joint_rel_config_diagnostics, load_config, load_defaults, merge, parse_override,
                     validate_config)

RELEASE = P.RELEASE
VARIANTS = P.VARIANTS
FACADE_SCHEMA = "latvora1-facade/v1"
MANIFEST_FILE = "latvora.json"               # the facade's own record of a REL training directory
SELF_DIR, REL_DIR = "self", "rel"
ARTIFACT_FILE = "model.rmf"
EQUAL_PRIMARY = "equal_primary"


class LatvoraError(ValueError):
    """A facade request that cannot be carried out as given (the message says what to change)."""


# ---------------------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------------------
def _jsonable(o: Any):
    """A JSON-able copy of ``o`` (numpy scalars / arrays, paths, tuples, sets, dataclasses; NaN / inf -> None)."""
    import dataclasses

    import numpy as np

    if isinstance(o, Mapping):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, (str, type(None))):
        return o
    if isinstance(o, (Path, os.PathLike)):
        return str(o)
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return _jsonable(dataclasses.asdict(o))
    return str(o)


def _head(action: str, **kw) -> dict:
    return {"schema": FACADE_SCHEMA, "release": RELEASE, "action": action, **kw}


def _apply_extra(cfg: Mapping, extra: Mapping | None, command: str) -> dict:
    out = copy.deepcopy(dict(cfg))
    for k, v in (extra or {}).items():
        if k not in SCHEMA or k in ("panels", "split"):
            raise LatvoraError(f"extra: {k!r} is not a dotted config key")
        path, val = parse_override(f"{k}={json.dumps(v)}")
        cur = out
        parts = path.split(".")
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = val
    try:
        return validate_config(out, command=command)
    except ConfigError as exc:
        raise LatvoraError(f"config: {exc}") from exc


def _parent_path(parent) -> Path:
    """``parent``: a ``model.rmf`` file or a run directory holding one."""
    p = Path(parent)
    if p.is_dir():
        if (p / "self" / ARTIFACT_FILE).is_file():
            p = p / "self" / ARTIFACT_FILE
        elif (p / "rel" / ARTIFACT_FILE).is_file():
            p = p / "rel" / ARTIFACT_FILE
        else:
            p = p / ARTIFACT_FILE
    if not p.is_file():
        raise FileNotFoundError(f"no artifact at {p}")
    return p


def _run_config(parent: Path, config, extra, command: str, *, device: str, store_path: str | None = None,
                path_keys: dict | None = None) -> dict:
    """The config of a continuation of ``parent``: ``config`` (a dict or a JSON file) or the parent run's own
    ``config.json``; then the data location (``store_path`` replaces ``panels[0].path``), the device and ``extra``."""
    if config is None:
        src = parent.parent / "config.json"
        if not src.is_file():
            raise LatvoraError(f"{src} does not exist: pass config= (the merged config the parent was trained with)")
        cfg = json.loads(src.read_text(encoding="utf-8"))
    elif isinstance(config, Mapping):
        cfg = copy.deepcopy(dict(config))
    else:
        cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    if "schema_version" not in cfg:
        raise LatvoraError("config is not a merged rmf config (no schema_version)")
    cfg = load_config(cfg)                                        # defaults for keys added since the parent was trained
    if store_path is not None:
        cfg["panels"][0]["path"] = str(store_path)
    cfg.setdefault("device", {})["name"] = str(device)
    if command in ("adapt", "update"):
        keys = continuation_keys(cfg, extra)
        if path_keys is not None:
            path_keys.update(keys)
        cfg = _apply_extra(cfg, keys, command)
    return _apply_extra(cfg, extra, command)


def continuation_keys(cfg: Mapping, extra: Mapping | None = None) -> dict:
    """The keys a continuation (``fine_tune`` / ``update``) of a model trained with ``cfg`` needs set, unless ``extra``
    sets them itself: ``train.dedupe_bars=false`` for a network that reads context arrays (REL: ``net.mode`` other than
    ``self``).  The trainer admits bar de-duplication only for a network without context input (an event anchor carries
    other context information than the close anchor of the same bar); the release profile switches it on for both
    variants because the REL stage C never reads it -- a REL continuation trains the whole network through the trainer,
    so it must be off there.  ``{}`` for SELF."""
    extra = dict(extra or {})
    out = {}
    if str(cfg.get("net", {}).get("mode", "self")) != "self" and bool(cfg.get("train", {}).get("dedupe_bars", False)) \
            and "train.dedupe_bars" not in extra:
        out["train.dedupe_bars"] = False
    return out


def protocol_weights(config: Mapping, weights=None) -> tuple[Any, dict]:
    """The evaluation weight table of a facade call and where it came from: ``(ProtocolWeights, info)``.

    ``weights`` given (object or file): that table.  Else the repository table of ``calibration.weights_version`` when it
    carries a weighted cell of the panel; else the named immediate/all-cell rule when requested, or the historical
    equal primary rule (every cell when none has d = 1)."""
    from . import trainer
    from .calibration import EqualEvalWeights, panel_selection_weights

    version = str(config["calibration"]["weights_version"])
    panel = str(config["panels"][0]["name"])
    if weights is not None:
        w = trainer.load_weights(weights, version)
        if isinstance(w, EqualEvalWeights):
            w.bind(panel, config["data"]["eval_dh"])
        return w, {"source": "given", "version": w.version, "cells": [list(c) for c in w.cells(panel)]}
    for fname, ver in P.WEIGHT_TABLES:
        if ver != version:
            continue
        path = trainer.weights_table_path(fname)
        if Path(path).exists():
            w = trainer.load_weights(path, version)
            if w.cells(panel):
                return w, {"source": "file", "file": fname, "version": version, "cells": [list(c) for c in w.cells(panel)]}
    w = panel_selection_weights(panel, config["data"]["eval_dh"], version)
    if isinstance(w, EqualEvalWeights):
        return w, {"source": "built_in", "version": version, "cells": [list(c) for c in w.cells(panel)]}
    return w, _primary_info(w, panel)


def _primary_info(w, panel):
    return {"source": EQUAL_PRIMARY, "version": w.version, "cells": [list(c) for c in w.cells(panel)],
            "rule": "equal weights over the d = 1 evaluation cells (every cell when none has d = 1); built in memory"}


def _training_weights(cfg, weights, resume_dir):
    """Keep an interrupted facade run's exact objective. Never bypass the trainer hash check."""
    from . import trainer
    from .calibration import panel_selection_weights

    w, info = protocol_weights(cfg, weights)
    if resume_dir is not None and info["source"] == "built_in":
        panel, grid = str(cfg["panels"][0]["name"]), cfg["data"]["eval_dh"]
        old = panel_selection_weights(panel, grid, w.version, legacy=True)
        digest = trainer.load_last_checkpoint(resume_dir).get("selection_weights_sha256")
        if digest is None or digest == trainer._selection_metric(old, panel, grid)["sha256"]:
            return old, _primary_info(old, panel)
    return w, info


def _param_summary(rep: Mapping) -> dict | None:
    """The real parameter counts a training report carries (``training.json: params``): total, trainable / frozen, per
    block and, for a relational network, per training stage.  ``None`` for a report written before the counts existed."""
    p = rep.get("params")
    if not p:
        return None
    return {k: p[k] for k in ("total", "trainable", "frozen", "blocks", "never_read", "stages", "stage_a_trainable")
            if k in p}


def _train_summary(rep: Mapping, out_dir: Path) -> dict:
    sel = rep.get("selection") or {}
    art = out_dir / ARTIFACT_FILE
    summary = {
        "out_dir": str(out_dir), "artifact": str(art) if art.is_file() else None, "model_id": rep.get("model_id"),
        "config_hash": rep.get("config_hash"), "n_params": rep.get("n_params"), "params": _param_summary(rep),
        "best_epoch": rep.get("best_epoch"), "epochs_run": rep.get("epochs_run"), "selection_score": sel.get("raw_score"),
        "selection_rows": (rep.get("anchors") or {}).get("selection"), "interrupted": bool(rep.get("interrupted")),
        "sealed_data_used": rep.get("sealed_data_used"), "report_file": str(out_dir / "training.json"),
    }
    if "inactive_train_options" in rep:
        summary["inactive_train_options"] = rep["inactive_train_options"]
    return summary


def _rel_summary(rep: Mapping, out_dir: Path) -> dict:
    rel = rep.get("relational") or {}
    groups = rel.get("groups") or {}
    return {"out_dir": str(out_dir), "artifact": str(out_dir / ARTIFACT_FILE), "model_id": rep.get("model_id"),
            "parent_model_id": rep.get("parent_model_id"), "config_hash": rep.get("config_hash"),
            "n_params": rep.get("n_params"), "n_params_added": rep.get("n_params_added"), "params": _param_summary(rep),
            # per market: rows counted for the support rule, supported / admitted by the forward gate, fitted in the end
            "markets": {str(g): {k: v.get(k) for k in ("train_rows_counted", "supported", "admitted", "trained",
                                                       "loading_norm") if k in v} for g, v in groups.items()},
            "markets_fitted": [str(g) for g in rel.get("trained_groups") or []],
            "forward_gate": "gate" in rel, "selection": rep.get("selection"), "statement": P.REL_STATEMENT,
            "report_file": str(out_dir / "training.json")}


# ---------------------------------------------------------------------------------------------------------------------
# profile / search space
# ---------------------------------------------------------------------------------------------------------------------
def _fresh_preset(preset: str | None) -> str:
    return P.FULL_HYBRID_PRESET if preset is None else str(preset).strip().lower()


def _preset_overlay(preset: str | None, variant: str, bar_seconds: float, *, size, rel_size, policy, dims=None) -> dict:
    if preset in P.HYBRID_PRESETS:
        if not P.is_core(size, rel_size):
            raise LatvoraError("full-hybrid accepts explicit dimension overrides; use preset='core' for the pooled size planner")
        if policy is not None or dims is not None:
            from . import sizing as Z

            try:
                if policy is not None:
                    Z.policy_values(policy)
                if dims is not None:
                    if not isinstance(dims, Mapping):
                        raise TypeError("dims must be a mapping")
                    Z.make_dims({}, **dims)
            except (TypeError, ValueError, OverflowError) as exc:
                raise LatvoraError(str(exc)) from None
    overrides = P.preset_overrides(preset, variant, bar_seconds)
    if preset in P.HYBRID_PRESETS or all(x is None for x in (size, rel_size, policy)):
        return overrides
    return {}


def _architecture(net: Mapping) -> dict:
    return {key: net[key] for key in ("head_shape", "encoder", "scale_encoder", "context_fusion", "context_pool",
                                      "scale_class", "scale_har_skip", "cross_channel", "rel", "rel_hidden")}


def _preset_history(variant, bar_seconds, *, size=None, rel_size=None, policy=None, preset=None) -> dict:
    from . import bars_contract as BC

    preset = _fresh_preset(preset)
    overlays = _preset_overlay(preset, variant, bar_seconds, size=size, rel_size=rel_size, policy=policy)
    if not overlays:
        return BC.minimum_history_for_profile(variant, bar_seconds, size=size, rel_size=rel_size, policy=policy)
    prof = {**P.release_profile(variant, bar_seconds, size=size, rel_size=rel_size, policy=policy), **overlays}
    cfg = load_defaults()
    for key, value in prof.items():
        section, _, name = key.partition(".")
        if section in ("data", "net", "feature"):
            cfg[section][name] = value
    return {**BC.minimum_history_for_config(cfg), "variant": P._variant(variant), "bar_seconds": float(bar_seconds),
            "profile": P.profile_name(variant, bar_seconds), "preset": preset}


def profile(variant: str, bar_seconds: float, *, external: bool = False, sources: Mapping | None = None,
            binding: str | None = None, size=None, rel_size=None, policy=None, dims: Mapping | None = None,
            preset: str | None = None) -> dict:
    """Dotted keys of the fresh Full Hybrid recipe, or the requested named preset.

    The core preset retains its measured-member description, inert keys and optional pooled size plan.
    """
    sized = dict(size=size, rel_size=rel_size, policy=policy, dims=dims)
    preset = _fresh_preset(preset)
    overlays = _preset_overlay(preset, variant, bar_seconds, size=size, rel_size=rel_size, policy=policy, dims=dims)
    overrides = P.release_profile(variant, bar_seconds, external=external, sources=dict(sources) if sources else None,
                                  binding=binding, **sized)
    if overlays:
        overrides.update(overlays)
        defaults = load_defaults()
        config = merge(defaults, overrides)
        return _head("profile", name=P.profile_name(variant, bar_seconds), variant=P._variant(variant),
                     bar_seconds=float(bar_seconds), bar_class=P.bar_class(bar_seconds), external=bool(external),
                     preset=preset, measured=False, overrides=overrides, inert_keys=None,
                     describe={"architecture": _architecture(config["net"]), "delays": overrides["data.delays"],
                               "eval_dh": overrides["data.eval_dh"], "horizon_max": overrides["data.horizon_max"],
                                "calibration_method": config["calibration"]["method"],
                                "rel_stage": config["train"]["rel_stage"]},
                     **joint_rel_config_diagnostics(config))
    d = P.describe(variant, bar_seconds, **sized)
    return _head("profile", name=d["name"], variant=d["variant"], bar_seconds=d["bar_seconds"], bar_class=d["bar_class"],
                 external=bool(external), measured=bool(d["evidence"]["measured"]), overrides=overrides,
                 inert_keys=P.inert_keys(variant, bar_seconds), describe=d)


def hpo_space(variant: str, bar_seconds: float, size=None, rel_size=None, policy=None, dims: Mapping | None = None,
              *, preset: str | None = None) -> dict:
    """The search space of the fresh Full Hybrid preset, or of the explicit pooled core."""
    preset = _fresh_preset(preset)
    _preset_overlay(preset, variant, bar_seconds, size=size, rel_size=rel_size, policy=policy, dims=dims)
    if preset in P.HYBRID_PRESETS:
        return _head("hpo_space", **P.full_hybrid_hpo_space(variant, bar_seconds, preset=preset))
    if preset != "core":
        raise LatvoraError("fresh HPO supports preset='full-hybrid' or preset='core'")
    return _head("hpo_space", **P.hpo_space(variant, bar_seconds, size=size, rel_size=rel_size, policy=policy, dims=dims))


def fine_tune_space(variant: str, bar_seconds: float, size=None, rel_size=None, policy=None,
                    dims: Mapping | None = None) -> dict:
    """The published FINE-TUNE search space of one member (``rmf.profiles.fine_tune_space``): what may be searched when
    continuing from a base (bounds and reasons), what a continuation accepts unsearched, what the base fixes, and the
    same space in an integrating application worker-declaration format."""
    return _head("fine_tune_space", **P.fine_tune_space(variant, bar_seconds, size=size, rel_size=rel_size, policy=policy,
                                                        dims=dims))


def minimum_history(variant: str | None = None, bar_seconds: float | None = None, *, config=None, artifact=None,
                    size=None, rel_size=None, policy=None, preset: str | None = None) -> dict:
    """Minimum bars per target for a fresh preset, merged config or trained artifact.

    The fit bound adds the largest delay and horizon to the prediction requirement. A window encoder also
    needs the configured observed bars in its target window.
    """
    from . import bars_contract as BC

    if artifact is not None:
        from .artifact import load_artifact

        out = BC.minimum_history_for_artifact(load_artifact(_reg_path(artifact)))
        return _jsonable(_head("minimum_history", source="artifact", **out))
    if config is not None:
        cfg = dict(config) if isinstance(config, Mapping) else json.loads(Path(config).read_text(encoding="utf-8"))
        return _jsonable(_head("minimum_history", source="config", **BC.minimum_history_for_config(cfg)))
    if variant is None or bar_seconds is None:
        raise LatvoraError("minimum_history needs variant and bar_seconds, a config or an artifact")
    out = _preset_history(variant, bar_seconds, size=size, rel_size=rel_size, policy=policy, preset=preset)
    return _jsonable(_head("minimum_history", source="profile", **out))


def validate_bars(bars, bar_seconds: float, *, variant: str = "SELF", decision_time=None, instruments: Mapping | None = None,
                  ordered: bool = False, need: str | None = None, config=None, preset: str | None = None) -> dict:
    """Check a bars table against the input contract ``latvora-bars/v1`` (``rmf.bars_contract.validate_bars``; the same
    validator an integrating application adapter applies to every request).  ``bars``: a ``pandas.DataFrame`` or a list of
    ``{column: value}``.  ``variant="REL"`` also needs ``instruments[<id>]["calendar_id"]`` for every instrument.
    ``need``: ``"fit"`` | ``"predict"`` checks the minimum history of the fresh preset (or of ``config``). Returns the
    report; a violation raises ``rmf.bars_contract.BarsRefusal`` (``reason``, ``row``, ``column``).  Nothing is changed."""
    from . import bars_contract as BC

    v = P._variant(variant)
    res = BC.validate_bars(bars, bar_seconds=bar_seconds, decision_time=decision_time, ordered=ordered)
    ids = sorted(set(res.frame["instrument_id"]))
    if v == "REL":
        BC.check_calendars(ids, {i: (instruments or {}).get(i, {}).get("calendar_id", "UNKNOWN") for i in ids})
    hist = None
    if need is not None:
        if need not in ("fit", "predict"):
            raise LatvoraError(f"need must be 'fit' or 'predict', got {need!r}")
        hist = (BC.minimum_history_for_config(dict(config)) if config is not None
                else _preset_history(v, bar_seconds, preset=preset))
        counts = res.frame.groupby("instrument_id").size().to_dict()
        BC.check_history(counts, hist[f"{need}_bars"], what=need)
    return _jsonable(_head("validate_bars", variant=v, bar_seconds=float(bar_seconds), ok=True, **res.report,
                           minimum_history=hist))


def validate_store(data, *, variant: str = "SELF", need: str | None = None, config=None, preset: str | None = None) -> dict:
    """:func:`validate_bars` over every stream of a store (a ``Store`` or its directory): the first received revision of each bar,
    one bar size per call (the store's).  Returns one report per bar size."""
    import numpy as np
    import pandas as pd

    from .store import Store

    st = data if isinstance(data, Store) else Store.load(data)
    by_bar: dict[float, list] = {}
    meta = {}
    for sid in st.streams:
        sd = st.data(sid)
        first = np.unique(sd.close_time, return_index=True)[1] if sd.has_revisions else slice(None)
        ohlcv = sd.ohlcv[first]
        present = sd.ohlc_present[first]
        instrument_id = st.instrument_id(sid)
        bar = float(st.bar_seconds(sid))
        if len(sd.available[first]):
            row = st.meta.as_of(instrument_id, int(np.max(sd.available[first])))
            meta.setdefault(bar, {})[instrument_id] = {"calendar_id": row.calendar_id if row else "UNKNOWN"}
        frame = pd.DataFrame({"instrument_id": instrument_id, "bar_close": sd.close_time[first],
                              "available_at": (sd.published if sd.published is not None else sd.available)[first],
                              "received_at": sd.available[first],
                              "open": np.where(present, ohlcv[:, 0], np.nan), "high": np.where(present, ohlcv[:, 1], np.nan),
                              "low": np.where(present, ohlcv[:, 2], np.nan), "close": ohlcv[:, 3], "volume": ohlcv[:, 4]})
        by_bar.setdefault(float(st.bar_seconds(sid)), []).append(frame)
    reports = {}
    for bar, frames in sorted(by_bar.items()):
        reports[str(bar)] = validate_bars(pd.concat(frames, ignore_index=True), bar, variant=variant, instruments=meta.get(bar),
                                          need=need, config=config, preset=preset)
    return _jsonable(_head("validate_store", ok=True, n_streams=len(st.streams), by_bar_seconds=reports))


EVIDENCE_SCHEMA = "latvora-evidence/v1"
EVIDENCE = {
    "schema": EVIDENCE_SCHEMA,
    "pretraining": {"status": "NONE",
                    "reference": "no weights are shipped or pretrained: every weight is fitted on the user's own data"},
    "weights_shipped": False,
    "measured": [
        {"what": "proper-score (sCRPS, NLL) comparisons against linear and empirical references on time-ordered splits",
         "reference": "docs/evaluation.md"},
    ],
    "not_measured": [
        {"what": "profitability", "status": "not shown: no cost-aware check showed profit; no live or paper result exists"},
        {"what": "out-of-regime direction skill", "status": "not shown: daily direction AUC was indistinguishable from "
                                                             "chance in a five-year rolling-origin evaluation"},
        {"what": "forward / live performance", "status": "none: forward evidence can only come from the user's own "
                                                         "forward observation"},
    ],
    "use_ceiling": "not declared by the package: the user decides; not investment advice",
}


def evidence() -> dict:
    """What the package declares about its evidence (``latvora-evidence/v1``): no weights shipped, pretraining NONE,
    what was measured and what was not."""
    ev = copy.deepcopy(EVIDENCE)
    return _jsonable(_head("evidence", evidence_schema=ev.pop("schema"), **ev))


def _built_counts(net_section: Mapping, dims: Mapping) -> dict:
    """The REAL parameter counts of the network ``Net`` builds from a merged config's ``net`` section and the plan's
    dimensions (built on the CPU; parameters only, nothing is run): ``Net.param_report()``."""
    from .ids import CATEGORY_FIELDS
    from .models.net import Net, NetConfig
    from .xs import group_field

    sizes = [2] * len(CATEGORY_FIELDS)                             # UNKNOWN + one value where the plan does not care
    sizes[0] = int(dims["n_classes"])
    sizes[CATEGORY_FIELDS.index(group_field(str(net_section.get("rel_group", "calendar"))))] = int(dims["n_groups"])
    ncfg = NetConfig.from_dict({**net_section, "cat_vocab_sizes": sizes, "n_features": int(dims["n_features"]),
                                "n_q": int(dims["n_q"]), **({"slot_season": True} if dims.get("slot_season") else {})})
    return Net(ncfg, seed=0).param_report()


def plan(variant: str, bar_seconds: float, size=None, *, rel_size=None, policy=None, dims: Mapping | None = None,
         external: bool = False, sources: Mapping | None = None, binding: str | None = None, build: bool = True,
         preset: str | None = None) -> dict:
    """A size -> explicit config keys, with the real counts of the network built from them.

    Full Hybrid has built counts and uses the supplied or nominal vocabulary dimensions. The pooled core report
    holds the size plan (``rmf.sizing``: policy with its reasons, the ``net.*`` keys, the regularisation keys that travel
    with the size, the closed-form counts at the plan's dimensions) and ``built`` = the counts of the network ``Net``
    builds from those keys at those dimensions (total, trainable / frozen, per block and part, for REL per training
    stage) with ``equals_closed_form``.  The vocabulary sizes are nominal unless ``dims`` gives them (``{"n_groups":
    markets + 1}``); a training reports the counts of ITS network (``training.json: params``).  ``build=False`` skips the
    construction (no torch import)."""
    from . import sizing as Z

    v = P._variant(variant)
    src = dict(sources) if sources else None
    sized = dict(size=size, rel_size=rel_size, policy=policy, dims=dims)
    preset = _fresh_preset(preset)
    overlays = _preset_overlay(preset, v, bar_seconds, size=size, rel_size=rel_size, policy=policy, dims=dims)
    prof = P.release_profile(v, bar_seconds, external=external, sources=src, binding=binding, **sized)
    prof.update(overlays)
    net, feat = P._sections(prof)
    d = Z.make_dims(feat, **dict(dims or {}))
    if preset in P.HYBRID_PRESETS:
        return _jsonable(_head(
            "plan", name=P.profile_name(v, bar_seconds), variant=v, bar_seconds=float(bar_seconds), preset=preset,
            size=Z.size_tag(P._size(size)), sized=False, measured=False, dims=d, architecture=_architecture(net),
            closed_form=None, equals_closed_form=None, closed_form_reason="The sizing formula covers pooled heads.",
            built=_built_counts(net, d) if build else None,
            **joint_rel_config_diagnostics(merge(load_defaults(), prof)),
        ))
    pl = P.size_plan(v, bar_seconds, size, external=external, sources=src, binding=binding, rel_size=rel_size,
                     policy=policy, dims=dims)
    closed = Z.net_parts(net, d)
    out = _head("plan", name=P.profile_name(v, bar_seconds, size, rel_size, policy), variant=v,
                bar_seconds=float(bar_seconds), size=Z.size_tag(P._size(size)), sized=pl is not None, measured=False
                if pl is not None or overlays else bool(P.describe(v, bar_seconds)["evidence"]["measured"]),
                dims=d, closed_form={"total": int(sum(closed.values())), "blocks": Z.blocks_of(closed), "parts": closed},
                statement=P.SIZED_MEASUREMENT if pl is not None else "the measured core (size='core'): the release default")
    if overlays:
        out.update(preset=preset, architecture=_architecture(net), statement="parameter counts for the v2 preset")
    if pl is not None:
        info = Z.describe_policy(policy)
        out.update(policy=info["allocation"], good_for=info["good_for"], target_params=pl["target"],
                   deviation=pl["deviation"], within_tolerance=pl["within_tolerance"], keys=pl["keys"],
                   train_keys=pl["train_keys"], base_params=pl["base_params"], rel_params=pl["rel_params"],
                   loading_params=pl["loading_params"], core_params=pl["core_params"],
                   policy_entries=[{k: e[k] for k in ("name", "value", "overridden", "measured", "why")}
                                   for e in info["entries"]])
    if build:
        built = _built_counts(net, d)
        out["built"] = built
        out["equals_closed_form"] = bool(built["total"] == out["closed_form"]["total"] and built["parts"] == closed)
    return _jsonable(out)


# ---------------------------------------------------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------------------------------------------------
def _check_new_dir(out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty (runs are never overwritten; use resume)")


def _fit_network(cfg: Mapping, out: Path, *, device: str, store, weights, hooks, resume: bool,
                 controls=None, init_tensors=None, lineage=None, variant: str = "SELF") -> tuple[dict, dict]:
    from . import trainer

    wts, winfo = _training_weights(cfg, weights, out if resume else None)
    rep = trainer.train(dict(cfg), out, device=device, resume=resume, weights=wts, hooks=hooks, store=store,
                        meta={"system": f"{RELEASE}-{variant}", "fold": "joint" if variant == "REL" else "release"},
                        controls=controls,
                        init_tensors=init_tensors, lineage=lineage)
    return rep, winfo


def _fit_rel(self_artifact: Path, cfg: Mapping, out: Path, *, device: str, store, weights,
             controls=None) -> tuple[dict, dict]:
    from . import relational

    wts, winfo = protocol_weights(cfg, weights)
    rep = relational.train_relational(self_artifact, dict(cfg), out, device=device, store=store, weights=wts,
                                      meta={"system": f"{RELEASE}-REL", "fold": "release"}, controls=controls)
    return rep, winfo


def _resumable_here(exc, out: Path) -> None:
    """A REL directory (``MANIFEST_FILE``) is continued by :func:`resume` at the facade root."""
    exc.out_dir, exc.resumable = str(out), True


def _data_dims(store, panels) -> dict | None:
    """The vocabulary sizes of the training data for a sized plan (``{"n_groups", "n_classes"}`` = values + UNKNOWN), read
    from the in-memory store's metadata or the panel directory's ``meta.json`` (no bar is read); ``None`` when neither
    is at hand (the plan then assumes the nominal sizes and says so)."""
    try:
        if store is not None:
            vocab = store.meta.vocab
        else:
            vocab = json.loads((Path(panels[0]["path"]) / "meta.json").read_text(encoding="utf-8"))["vocab"]
        return {"n_groups": len(vocab["calendar_id"]) + 1, "n_classes": len(vocab["asset_class"]) + 1}
    except Exception:  # noqa: BLE001 - no metadata at hand: nominal sizes
        return None


def train(variant: str, bar_seconds: float, *, panels, split, out_dir, device: str, external: bool = False, seed: int = 11,
          extra: Mapping | None = None, store=None, weights=None, hooks: Mapping | None = None,
          self_artifact=None, size=None, rel_size=None, policy=None, dims: Mapping | None = None,
          controls=None, init_from=None, preset: str | None = None) -> dict:
    """Train one member of a release variant.

    ``controls`` (``rmf.controls.TrainControls``; default None = the training of before): progress events, cooperative
    cancel, step checkpoints, a pinned artifact time -- for both REL steps.  A stop raises ``rmf.controls.TrainingStopped``;
    a REL directory is then always continued by :func:`resume` (``resumable=True``).

    The pooled size planner is available with ``preset="core"``. With a capacity target and ``dims=None``, vocabulary
    sizes are read from store metadata. The report's ``params`` are counts of the network that was built.

    Scratch calls without a preset or parent use Full Hybrid.
    Named ``preset`` overrides are applied before ``extra``. Use ``preset="core"`` for the historical
    core base configuration.

    ``SELF``: one ``trainer.train`` of the profile config into ``out_dir`` (``out_dir/model.rmf``).
    Frozen-base ``REL``: the SELF base into ``out_dir/self`` (the SELF profile with the same binding, seed and
    ``extra``), then ``relational.train_relational`` on its frozen tensors into ``out_dir/rel``; both artifacts are
    returned (``artifacts.self`` / ``artifacts.rel``; ``artifact`` = the REL one).  With ``self_artifact`` (an existing
    SELF ``model.rmf`` or run directory trained with the same profile and binding) only the relational stage runs.
    Full Hybrid defaults to joint REL, which trains one network into ``out_dir/rel`` and returns
    ``artifacts.rel``. The joint stage can resume from its trainer checkpoint.

    ``panels`` / ``split`` / ``extra``: ``profiles.profile_config``.  ``store``: an in-memory ``Store`` instead of the
    panel's path (as ``trainer.train(store=...)``).  ``weights``: :func:`protocol_weights`.  ``hooks``: the trainer's
    (SELF step only).  An interrupted training (hook ``stop_after_epoch``) is continued by :func:`resume`."""
    v = P._variant(variant)
    out = Path(out_dir)
    _check_new_dir(out)
    sized = not P.is_core(size, rel_size)
    if preset is not None or (self_artifact is None and init_from is None):
        preset = _fresh_preset(preset)
    full_hybrid = preset in P.HYBRID_PRESETS
    overrides = _preset_overlay(preset, v, bar_seconds, size=size, rel_size=rel_size, policy=policy, dims=dims)
    if overrides:
        user_extra = P._extra(extra)
        # Explicit cap samplers operate on a fixed pool. Do not inherit an
        # incompatible rotating preset. Explicit conflicts still fail validation.
        if (overrides.get("train.anchor_phase") == "rotate_sync"
                and user_extra.get("train.anchor_cap_mode") in ("day_balanced", "epoch_disjoint")
                and "train.anchor_phase" not in user_extra):
            user_extra = {**user_extra, "train.anchor_phase": "fixed"}
        extra = {**overrides, **user_extra}
    if sized and dims is None:
        dims = _data_dims(store, panels)
    common = dict(panels=panels, split=split, device=device, seed=seed, external=external, extra=extra, size=size,
                  policy=policy, dims=dims)
    if v == "SELF" and not P._no_rel_size(rel_size):
        raise LatvoraError("rel_size belongs to variant REL")
    head = _head("train", variant=v, bar_seconds=float(bar_seconds),
                 profile=P.profile_name(v, bar_seconds, size, rel_size, policy),
                 external=bool(external), seed=int(seed),
                 measured_member=float(bar_seconds) in P.MEASURED_BARS and not sized and not full_hybrid)
    if sized:
        from . import sizing as Z

        head.update(size=Z.size_tag(P._size(size)), policy=Z.policy_name(policy), sized=True, measured=False,
                    statement_size=P.SIZED_MEASUREMENT)
    if v == "SELF":
        cfg_self = P.profile_config("SELF", bar_seconds, **common)
        if cfg_self["net"]["head_shape"] == "hybrid":
            head["measured_member"] = False
        if self_artifact is not None:
            raise LatvoraError("self_artifact belongs to variant REL")
        init_tensors, lineage = None, None
        if init_from is not None:
            from . import adapt
            parent_path = _parent_path(init_from)
            if cfg_self["net"].get("scale_encoder_loc") and float(cfg_self["train"].get("anchor_l2", 0.0)) == 0.0:
                cfg_self["train"]["anchor_l2"] = 0.005
            res = adapt.init_from_resolution(parent_path, cfg_self, device=device, store=store)
            init_tensors = res["init_tensors"]
            lineage = res["lineage"]
        rep, winfo = _fit_network(cfg_self, out, device=device, store=store, weights=weights, hooks=hooks, resume=False,
                                  controls=controls, init_tensors=init_tensors, lineage=lineage)
        return _jsonable({**head, **_train_summary(rep, out), "weights": winfo, "artifacts": {"self": str(out / ARTIFACT_FILE)}
                          if not rep.get("interrupted") else {}})
    cfg_rel = P.profile_config("REL", bar_seconds, rel_size=rel_size, **common)
    if cfg_rel["train"]["rel_stage"] == "joint":
        from .trainer import check_new_joint_rel_gates

        if self_artifact is not None:
            raise LatvoraError("self_artifact requires train.rel_stage='frozen_base'; use init_from for weight transfer")
        if cfg_rel["net"]["rel"] != "xs" or cfg_rel["net"]["mode"] == "self":
            raise LatvoraError("joint REL requires net.rel='xs' and a peer-aware network mode")
        check_new_joint_rel_gates(cfg_rel)
        if "train.dedupe_bars" not in (extra or {}):
            cfg_rel["train"]["dedupe_bars"] = False
        parent = None if init_from is None else str(_parent_path(init_from).resolve())
        if (parent is not None and cfg_rel["net"].get("scale_encoder_loc")
                and float(cfg_rel["train"].get("anchor_l2", 0.0)) == 0.0):
            cfg_rel["train"]["anchor_l2"] = 0.005
        manifest = {"schema": FACADE_SCHEMA, "variant": v, "bar_seconds": float(bar_seconds),
                    "external": bool(external), "seed": int(seed), "init_from": parent, "config_rel": cfg_rel,
                    "profile": head["profile"]}
        out.mkdir(parents=True, exist_ok=True)
        (out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
        return _train_rel_steps(out, manifest, head, device=device, store=store, weights=weights, hooks=hooks,
                                resume=False, controls=controls)
    cfg_rel["train"].update(w_rank=0.0, horizon_loss_power=0.0, horizon_support_cap=0.0)
    # Preserve the standalone SELF allocation while applying optional REL
    # features only to the child.
    rel_only = set(P.REL_EXPERIMENT_KEYS + P.REL_BLOCK_KEYS) | {"net.rel_stats"}
    self_extra = {k: v for k, v in (extra or {}).items() if k not in rel_only}
    cfg_self = P.profile_config("SELF", bar_seconds, **{**common, "extra": self_extra})
    if self_artifact is None:                # (train.rel_gate_holdout > 0): the SELF step never sees the tail
        from . import relational

        cfg_self = relational.holdout_self_config(cfg_self, cfg_rel)
    out.mkdir(parents=True, exist_ok=True)
    init_tensors, lineage = None, None
    if init_from is not None and self_artifact is None:
        from . import adapt
        parent_path = _parent_path(init_from)
        if cfg_self["net"].get("scale_encoder_loc") and float(cfg_self["train"].get("anchor_l2", 0.0)) == 0.0:
            cfg_self["train"]["anchor_l2"] = 0.005
        res = adapt.init_from_resolution(parent_path, cfg_self, device=device, store=store)
        init_tensors = res["init_tensors"]
        lineage = res["lineage"]
    manifest = {"schema": FACADE_SCHEMA, "variant": v, "bar_seconds": float(bar_seconds), "external": bool(external),
                "seed": int(seed), "self_artifact": None if self_artifact is None else str(_parent_path(self_artifact)),
                "init_from": None if init_from is None else str(_parent_path(init_from)),
                "config_self": cfg_self, "config_rel": cfg_rel}
    if sized:                                                # absent for the core: the manifest of before
        manifest["profile"] = head["profile"]
    (out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    return _train_rel_steps(out, manifest, head, device=device, store=store, weights=weights, hooks=hooks, resume=False,
                            controls=controls, init_tensors=init_tensors, lineage=lineage)


def _train_rel_steps(out: Path, manifest: Mapping, head: Mapping, *, device: str, store, weights, hooks, resume: bool,
                     controls=None, init_tensors=None, lineage=None) -> dict:
    from . import controls as CTL

    with CTL.session(controls):
        try:
            return _rel_steps(out, manifest, head, device=device, store=store, weights=weights, hooks=hooks,
                              resume=resume, controls=controls, init_tensors=init_tensors, lineage=lineage)
        except CTL.TrainingStopped as exc:
            _resumable_here(exc, out)
            raise


def _rel_steps(out: Path, manifest: Mapping, head: Mapping, *, device: str, store, weights, hooks, resume: bool,
               controls=None, init_tensors=None, lineage=None) -> dict:
    if manifest["config_rel"]["train"].get("rel_stage") == "joint" and "config_self" not in manifest:
        return _joint_rel_step(out, manifest, head, device=device, store=store, weights=weights, hooks=hooks,
                               resume=resume, controls=controls)
    cfg_self, cfg_rel = manifest["config_self"], manifest["config_rel"]
    steps: dict = {}
    if manifest.get("self_artifact"):
        base = Path(manifest["self_artifact"])
        steps["self"] = {"artifact": str(base), "reused": True}
        winfo = None
    else:
        sdir = out / SELF_DIR
        if (sdir / "training.json").is_file() and (sdir / ARTIFACT_FILE).is_file():
            rep = json.loads((sdir / "training.json").read_text(encoding="utf-8"))
            winfo = None
        else:
            started = sdir.exists() and any(sdir.iterdir())
            if started and not resume:
                raise FileExistsError(f"{sdir} exists and is not empty (use resume)")
            if not started and manifest.get("init_from") and init_tensors is None:
                from . import adapt
                parent_path = _parent_path(manifest["init_from"])
                res = adapt.init_from_resolution(parent_path, cfg_self, device=device, store=store)
                init_tensors, lineage = res["init_tensors"], res["lineage"]
            rep, winfo = _fit_network(cfg_self, sdir, device=device, store=store, weights=weights, hooks=hooks,
                                      resume=started, controls=controls, init_tensors=init_tensors, lineage=lineage)
        steps["self"] = _train_summary(rep, sdir)
        if rep.get("interrupted"):
            return _jsonable({**head, "out_dir": str(out), "interrupted": True, "steps": steps, "weights": winfo,
                              "artifact": None, "artifacts": {}})
        base = sdir / ARTIFACT_FILE
    rdir = out / REL_DIR
    if (rdir / "training.json").is_file() and (rdir / ARTIFACT_FILE).is_file():
        rrep = json.loads((rdir / "training.json").read_text(encoding="utf-8"))
        rinfo = None
    else:
        if rdir.exists() and any(rdir.iterdir()):
            raise LatvoraError(f"{rdir} holds an unfinished relational stage; the stage is deterministic and has no "
                               "checkpoint: remove that directory and call resume again")
        rrep, rinfo = _fit_rel(base, cfg_rel, rdir, device=device, store=store, weights=weights, controls=controls)
    steps["rel"] = _rel_summary(rrep, rdir)
    return _jsonable({**head, "out_dir": str(out), "interrupted": False, "steps": steps, "weights": rinfo or winfo,
                      "model_id": rrep.get("model_id"), "base_model_id": rrep.get("parent_model_id"),
                      "artifact": str(rdir / ARTIFACT_FILE),
                      "artifacts": {"self": str(base), "rel": str(rdir / ARTIFACT_FILE)}, "statement": P.REL_STATEMENT})


def _joint_rel_step(out: Path, manifest: Mapping, head: Mapping, *, device: str, store, weights, hooks,
                    resume: bool, controls=None) -> dict:
    from .trainer import LAST_PREV_FILE, check_new_joint_rel_gates

    cfg, run = manifest["config_rel"], out / REL_DIR
    report = run / "training.json"
    rep = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else None
    winfo = None
    if rep is None or not ((run / ARTIFACT_FILE).is_file() or rep.get("initial_kept")):
        started = any((run / name).is_file() for name in ("last.pt", LAST_PREV_FILE))
        if started and not resume:
            raise FileExistsError(f"{run} has a checkpoint (use resume)")
        if resume and not started:
            check_new_joint_rel_gates(cfg)
        init_tensors, lineage = None, None
        if manifest.get("init_from") is not None:
            from . import adapt

            init = adapt.init_from_resolution(manifest["init_from"], cfg, device=device, store=store, controls=controls)
            init_tensors, lineage = init["init_tensors"], init["lineage"]
        rep, winfo = _fit_network(cfg, run, device=device, store=store, weights=weights, hooks=hooks,
                                  resume=started, controls=controls, init_tensors=init_tensors, lineage=lineage,
                                  variant="REL")
    step = _train_summary(rep, run)
    result = {**head, **step, "out_dir": str(out), "measured_member": False, "rel_stage": "joint",
              "steps": {"rel": step}, "weights": winfo,
              "artifacts": {"rel": step["artifact"]} if step["artifact"] else {}}
    if rep.get("initial_kept"):
        result["initial_kept"] = True
    return _jsonable(result)


def resume(out_dir, device: str, *, store=None, weights=None, hooks: Mapping | None = None, controls=None) -> dict:
    """Continue an interrupted :func:`train` in ``out_dir``: a SELF run from its trainer checkpoint (``last.pt``; the
    run's own ``config.json``), a REL directory from the step that is missing.  A finished run is never extended (more
    training = :func:`fine_tune`; new data = :func:`update`).  ``controls``: as in :func:`train`."""
    out = Path(out_dir)
    if not out.is_dir():
        raise FileNotFoundError(f"nothing to resume in {out}")
    if (out / MANIFEST_FILE).is_file():
        manifest = json.loads((out / MANIFEST_FILE).read_text(encoding="utf-8"))
        cfg = manifest["config_rel"]
        if cfg.get("device", {}).get("name") != device:
            raise LatvoraError(f"device argument {device!r} != the run's device {cfg.get('device', {}).get('name')!r}")
        head = _head("resume", variant=manifest["variant"], bar_seconds=manifest["bar_seconds"],
                     profile=manifest.get("profile") or P.profile_name(manifest["variant"], manifest["bar_seconds"]),
                     external=bool(manifest["external"]), seed=int(manifest["seed"]))
        return _train_rel_steps(out, manifest, head, device=device, store=store, weights=weights, hooks=hooks, resume=True,
                                controls=controls)
    cpath = out / "config.json"
    if not cpath.is_file():
        raise FileNotFoundError(f"{out} holds neither a trainer run (config.json) nor a {MANIFEST_FILE}")
    cfg = json.loads(cpath.read_text(encoding="utf-8"))
    bar = float(cfg["panels"][0]["bar_seconds"])
    rep, winfo = _fit_network(cfg, out, device=device, store=store, weights=weights, hooks=hooks, resume=True,
                              controls=controls)
    return _jsonable({**_head("resume", variant="SELF", bar_seconds=bar, profile=P.profile_name("SELF", bar)),
                      **_train_summary(rep, out), "weights": winfo,
                      "artifacts": {} if rep.get("interrupted") else {"self": str(out / ARTIFACT_FILE)}})


def train_relational(self_artifact, *, out_dir, device: str, config=None, extra: Mapping | None = None, store=None,
                     weights=None, rel_size=None, policy=None, dims: Mapping | None = None, controls=None) -> dict:
    """The relational stage alone: fit the per-market loadings on the frozen tensors of an existing SELF artifact and write
    the REL artifact into ``out_dir``.  ``config``: None = the SELF run's own ``config.json`` with the REL profile's
    relational keys (``profiles.REL_KEYS``: ``net.rel=xs``, the statistics, the forward gate, ...); ``extra`` last.
    ``rel_size`` (default off): also the relational hidden term (L36) -- ``"default"``, a width (``"w64"``)
    or a parameter count -- whatever the size of the SELF base is; its keys are ``profiles.REL_BLOCK_KEYS``."""
    parent = _parent_path(self_artifact)
    out = Path(out_dir)
    _check_new_dir(out)
    base = _run_config(parent, config, None, "train", device=device)
    bar = float(base["panels"][0]["bar_seconds"])
    rel_keys = {k: v for k, v in P.release_profile("REL", bar).items() if k in P.REL_KEYS}
    if not P._no_rel_size(rel_size):                              # the hidden term, planned at the base's own dimensions
        from . import sizing as Z

        d = {**Z.feature_dims(base["feature"]), **(_data_dims(store, base["panels"]) or {}), **dict(dims or {})}
        pl = P.size_plan("REL", bar, P.CORE, rel_size=rel_size, policy=policy, dims=d)
        rel_keys.update({k: v for k, v in {**pl["keys"], **pl["train_keys"]}.items() if k in P.REL_BLOCK_KEYS})
    cfg = _apply_extra(base, {**rel_keys, **dict(extra or {})}, "train")
    if str(cfg["train"].get("rel_stage", "frozen_base")) == "frozen_base":
        if "train.w_rank" not in (extra or {}):
            cfg["train"]["w_rank"] = 0.0
        if "train.horizon_loss_power" not in (extra or {}):
            cfg["train"]["horizon_loss_power"] = 0.0
        if "train.horizon_support_cap" not in (extra or {}):
            cfg["train"]["horizon_support_cap"] = 0.0
    rep, winfo = _fit_rel(parent, cfg, out, device=device, store=store, weights=weights, controls=controls)
    return _jsonable({**_head("train_relational", variant="REL", bar_seconds=bar), **_rel_summary(rep, out),
                      "weights": winfo, "artifacts": {"self": str(parent), "rel": str(out / ARTIFACT_FILE)}})


# ---------------------------------------------------------------------------------------------------------------------
# continuing a trained model
# ---------------------------------------------------------------------------------------------------------------------
def fine_tune(parent, *, out_dir, device: str, what_is_new: str, trainable: str = "all", config=None,
              extra: Mapping | None = None, store=None, store_path: str | None = None, weights=None,
              rows: Mapping | None = None, hooks: Mapping | None = None, resume: bool = False, controls=None) -> dict:
    """More training of a finished artifact on its OWN spans (``adapt.fine_tune``, case (a)): warm start, the parent is the
    epoch-0 candidate, a child is written only if an epoch beats it.  ``what_is_new``: one sentence for the record.
    ``trainable``: ``"all"`` | ``"core"`` (the explicit blocks) | ``"rel"`` (the relational block).  ``extra``: e.g.
    ``{"update.epochs": 3, "update.lr": 0.0003}``.  Returns the fine-tune report (``outcome``: ``fine_tuned`` |
    ``parent_kept`` | ``interrupted``)."""
    from . import adapt

    p = _parent_path(parent)
    path_keys: dict = {}
    cfg = _run_config(p, config, extra, "adapt", device=device, store_path=store_path, path_keys=path_keys)
    wts, winfo = _training_weights(cfg, weights, out_dir if resume else None)
    rep = adapt.fine_tune(p, cfg, out_dir, device=device, what_is_new=what_is_new, trainable=trainable, store=store,
                          weights=wts, rows=rows, hooks=hooks, resume=resume, controls=controls)
    rep = dict(rep)
    rep.pop("config", None)
    return _jsonable({**_head("fine_tune"), "weights": winfo, "path_keys": path_keys, **rep})


def update(parent, *, out_dir, device: str, new_start, new_end, old_eval_start, old_eval_end, config=None,
           extra: Mapping | None = None, store=None, store_path: str | None = None, weights=None,
           hooks: Mapping | None = None, resume: bool = False, controls=None) -> dict:
    """Incremental update of a finished artifact with the data of ``[new_start, new_end)`` (``update.incremental_update``):
    warm start, replay of old rows, the parent as the epoch-0 candidate, the old block scored before and after; a child is
    written only if it passes the gate (``update.gate``), the parent file is never changed.  ``store_path``: the store
    that now holds the new bars (replaces the parent run's panel path); ``store``: an in-memory store.  Returns the update
    report (``outcome``: ``updated`` | ``parent_kept`` | ``interrupted``) with the registry entry of the child."""
    from . import update as U

    p = _parent_path(parent)
    path_keys: dict = {}
    cfg = _run_config(p, config, extra, "update", device=device, store_path=store_path, path_keys=path_keys)
    wts, winfo = _training_weights(cfg, weights, out_dir if resume else None)
    rep = U.incremental_update(p, cfg, out_dir, device=device, new_start=new_start, new_end=new_end,
                               old_eval_start=old_eval_start, old_eval_end=old_eval_end, weights=wts, store=store,
                               hooks=hooks, resume=resume, controls=controls)
    return _jsonable({**_head("update"), "weights": winfo, "path_keys": path_keys, **rep.to_dict(with_registry=True)})


def update_seed_ensemble(parents: Sequence, *, out_dir, device: str, new_start, new_end,
                         old_eval_start, old_eval_end, configs: Sequence | None = None,
                         extra: Mapping | None = None, store=None, store_path: str | None = None,
                         weights=None, resume: bool = False, controls=None) -> dict:
    """Safely update compatible same-resolution seed members; never promote the result.

    Each member uses the native ``update`` warm-start and replay/forgetting gate.
    The manifest is only a CANDIDATE until separately forward-validated as an
    ensemble. ``resume=True`` skips already completed seed members.
    """
    from .seed_update import update_seed_ensemble as _run_seed_update

    return _jsonable(_run_seed_update(
        parents, out_dir=out_dir, device=device, new_start=new_start, new_end=new_end,
        old_eval_start=old_eval_start, old_eval_end=old_eval_end, update_fn=update,
        configs=configs, extra=extra, store=store, store_path=store_path,
        weights=weights, resume=resume, controls=controls))


def validate_seed_ensemble_candidate(manifest, *, old_rows: Sequence[Mapping],
                                     new_rows: Sequence[Mapping], eval_cutoff,
                                     min_blocks: int = 3, block_days: int = 7,
                                     gain_se_mult: float = 1.0,
                                     forget_se_mult: float = 1.0,
                                     forget_max: float = 0.0) -> dict:
    """Independent CRPS/forgetting gate for a finished seed-ensemble candidate.

    Requires separately matured, paired old/new shadow forecast outcomes. Never
    promotes or declares caller-provided data provenance independently verified.
    """
    from .ensemble_gate import validate_seed_ensemble_candidate as _gate

    return _jsonable(_head("validate_seed_ensemble_candidate", **_gate(
        manifest, old_rows=old_rows, new_rows=new_rows, eval_cutoff=eval_cutoff,
        min_blocks=min_blocks, block_days=block_days,
        gain_se_mult=gain_se_mult, forget_se_mult=forget_se_mult,
        forget_max=forget_max)))


def validate_ensemble_from_store(manifest, store, *, old_anchors, new_anchors,
                                 eval_cutoff, device: str = "cpu", context=None,
                                 sources=None, stable_cpu: bool = False,
                                 lookback: int = 20, max_rows: int = 256,
                                 min_blocks: int = 3, block_days: int = 7,
                                 gain_se_mult: float = 1.0,
                                 forget_se_mult: float = 1.0,
                                 forget_max: float = 0.0) -> dict:
    """Native Store -> as-of shadow forecasts -> mature target-bar outcomes -> gate.

    This proves only a bounded retrospective replay. It requires supplied
    disjoint anchor schedules; no registry/production promotion occurs.
    """
    from .ensemble_shadow import validate_ensemble_from_store as _validate

    return _jsonable(_head("validate_ensemble_from_store", **_validate(
        manifest, store, old_anchors=old_anchors, new_anchors=new_anchors,
        eval_cutoff=eval_cutoff, device=device, context=context, sources=sources,
        stable_cpu=stable_cpu, lookback=lookback, max_rows=max_rows,
        min_blocks=min_blocks, block_days=block_days,
        gain_se_mult=gain_se_mult, forget_se_mult=forget_se_mult,
        forget_max=forget_max)))


def make_multires_final(stages: Sequence[Mapping], out_path, *, expected_seeds: int = 3) -> dict:
    """Package existing native resolutions as one protected, routed candidate.

    Each stage is {"id", "self": [seed artifacts], "rel": [seed artifacts]}.
    No network or existing final manifest is overwritten. Stage-C REL needs its
    native acceptance; jointly trained XS REL seeds (the Full Hybrid default) are
    used as REL and need no SELF seeds. The returned candidate is NOT
    quality-promoted.
    """
    from .multires_final import make_multires_final as _make

    return _jsonable(_head("make_multires_final",
                           **_make(stages, out_path, expected_seeds=expected_seeds)))


# ---------------------------------------------------------------------------------------------------------------------
# prediction
# ---------------------------------------------------------------------------------------------------------------------
def _issue(ledger, preds) -> dict | None:
    """Record the OK rows in the forecast ledger (a ``Ledger`` or a ledger file); non-OK rows are never recorded."""
    if ledger is None:
        return None
    from .ledger import IssueRejected, Ledger

    own = not isinstance(ledger, Ledger)
    led = Ledger(ledger) if own else ledger
    out = {"issued": [], "skipped_not_ok": 0, "rejected": {}}
    try:
        for p in preds:
            if p.status != "OK":
                out["skipped_not_ok"] += 1
                continue
            try:
                out["issued"].append(led.issue(p))
            except IssueRejected as exc:
                out["rejected"][str(getattr(p, "fields", {}).get("forecast_id") if hasattr(p, "fields")
                                    else p.forecast.forecast_id)] = str(exc)
    finally:
        if own:
            led.close()
    out["n_issued"] = len(out["issued"])
    return out


def _counts(rows: Sequence[Mapping]) -> dict:
    out: dict = {}
    for r in rows:
        out[r["status"]] = out.get(r["status"], 0) + 1
    return out


def predict(artifacts, data, targets: Sequence[str], *, asof, queries: Sequence, device: str,
            context: Sequence[str] | None = None, sources: Mapping | None = None, history_bars: int | None = None,
            issued_at=None, limits: Mapping | None = None, scope_mode: str | None = None,
            include_distribution: bool = True, ledger=None, stable_cpu: bool = False,
            include_learned_direction: bool = False) -> dict:
    """Forecasts of one member (``api.predict``): one row per target x query, each with its status.  ``artifacts``: a
    ``model.rmf`` or a list (seed ensemble).  ``data``: the store directory (or ``Store``) of the member's bar size.
    ``queries``: ``[d, h]`` / ``[d, h, threshold_bps]`` lists or ``api.Query`` objects.  ``context``: None = every stream
    the artifact's contract admits, ``[]`` = none.  ``sources``: ``{bar_seconds: store}`` of a ladder artifact.
    ``stable_cpu``: opt-in CPU-only, batch-invariant numerics; the faster legacy FP32 path is unchanged by default.
    ``ledger``: a ``Ledger`` or a ledger file -- the OK rows are recorded (append-only).  Rows that are not OK carry no
    numbers."""
    from . import api

    qs = [q if isinstance(q, api.Query) else api.Query(*q) for q in queries]
    preds = api.predict(artifacts, data, list(targets), context, asof=asof, queries=qs, device=device,
                        history_bars=history_bars, issued_at=issued_at, limits=limits, scope_mode=scope_mode,
                        sources=sources, stable_cpu=stable_cpu)
    rows = [p.to_dict(include_distribution=include_distribution, include_learned_direction=include_learned_direction)
            for p in preds]
    return _jsonable(_head("predict", n=len(rows), status=_counts(rows), rows=rows, ledger=_issue(ledger, preds)))


def make_bundle(members, out_path, *, variant: str | None = None, routing: Sequence[Mapping] | None = None) -> dict:
    """Write a bundle manifest (``bundle.make_bundle``; one member per bar size, each a ``model.rmf`` or a list of seeds)
    and return its inspection (``bundle_id``, members, integrity)."""
    from . import bundle as B

    bid = B.make_bundle(members, out_path, variant=variant, routing=routing)
    return _jsonable(_head("make_bundle", bundle_id=bid, path=str(out_path), **{k: v for k, v in B.inspect_bundle(out_path).items()
                                                                               if k != "path"}))


def predict_bundle(bundle, data: Mapping, targets: Sequence[str], *, asof, horizon_seconds, device: str,
                   delay_seconds: float = 0.0, threshold_bps: float | None = None, confidence: float = 0.8,
                   context: Sequence[str] | None = None, issued_at=None, limits: Mapping | None = None,
                   include_distribution: bool = True, ledger=None, stable_cpu: bool = False,
                   sources: Mapping | None = None, scope_mode: str | None = None,
                   include_learned_direction: bool = False, registry=None, require_promoted: bool = False) -> dict:
    """Pooled multi-resolution forecasts (``bundle.predict_bundle``): one row per target x horizon (seconds).  ``data``:
    ``{bar_seconds: store directory | Store | FeatureState}`` with exactly the members' bar sizes. ``context`` can
    contain instrument ids or exact stream ids. ``sources``: ``{bar_seconds: store}`` = the finer stores of ladder members
    (without them such a member's rows stay ``OK`` with ``SOURCE_MISSING``).  ``scope_mode``: ``"grid"`` | ``"range"``,
    handed to every member (as :func:`predict`).  ``ledger``: as :func:`predict`."""
    from . import bundle as B

    preds = B.predict_bundle(bundle, data, list(targets), asof=asof, horizon_seconds=horizon_seconds, device=device,
                             delay_seconds=delay_seconds, threshold_bps=threshold_bps, confidence=confidence,
                             context=context, issued_at=issued_at, limits=limits, sources=sources,
                             scope_mode=scope_mode, stable_cpu=stable_cpu, registry=registry,
                             require_promoted=require_promoted)
    rows = [p.to_dict(include_distribution=include_distribution, include_learned_direction=include_learned_direction)
            for p in preds]
    return _jsonable(_head("predict_bundle", n=len(rows), status=_counts(rows), rows=rows, ledger=_issue(ledger, preds)))


# ---------------------------------------------------------------------------------------------------------------------
# inspection, registry, monitoring
# ---------------------------------------------------------------------------------------------------------------------
def inspect(path) -> dict:
    """What a file or directory is: a ``model.rmf`` artifact (id, variant, lineage, scope, parameter count, calibration,
    integrity verified on load), a bundle manifest (``bundle.inspect_bundle``) or a run directory (its artifact plus the
    headline of its ``training.json`` / ``update.json`` / ``fine_tune.json``)."""
    from . import bundle as B
    from .artifact import MAGIC, load_artifact

    p = Path(path)
    if p.is_dir():
        out = _head("inspect", kind="run_directory", path=str(p), files=sorted(x.name for x in p.iterdir()))
        if (p / MANIFEST_FILE).is_file():
            m = json.loads((p / MANIFEST_FILE).read_text(encoding="utf-8"))
            out.update(variant=m["variant"], bar_seconds=m["bar_seconds"],
                       steps={d: inspect(p / d) for d in (SELF_DIR, REL_DIR) if (p / d).is_dir()})
        for name in ("training.json", "update.json", "fine_tune.json"):
            if (p / name).is_file():
                r = json.loads((p / name).read_text(encoding="utf-8"))
                out[name] = {k: r.get(k) for k in ("kind", "outcome", "model_id", "child_model_id", "parent_model_id",
                                                    "best_epoch", "epochs_run", "n_params", "config_hash",
                                                    "inactive_train_options") if k in r}
        if (p / ARTIFACT_FILE).is_file():
            out["artifact"] = inspect(p / ARTIFACT_FILE)
        return _jsonable(out)
    if not p.is_file():
        raise FileNotFoundError(f"{p}: no such file or directory")
    with open(p, "rb") as fh:
        head = fh.read(len(MAGIC))
    if head != MAGIC:
        return _jsonable(_head("inspect", kind="bundle", **B.inspect_bundle(p)))
    art = load_artifact(p)                                         # verifies the digest and the model id
    e = art.scope["supported"][0]
    net = art.configs.get("net") or {}
    return _jsonable(_head(
        "inspect", kind="artifact", path=str(p), model_id=art.model_id, artifact_kind=art.kind, schema=art.schema,
        variant=B.artifact_variant(art), parent_model_id=art.parent_model_id, base_model_id=art.base_model_id,
        update_kind=art.update_kind, created_at=art.created_at, bar_seconds=float(e["target_bar_seconds"]),
        dh=[[int(d), int(h)] for d, h in e["dh"]], dh_range=art.scope.get("dh_range"), scope_mode=art.scope.get("scope_mode"),
        history_bars=int(e["history_bars"]), min_history_bars=art.scope.get("min_history_bars"),
        context_contract=e["context_contract"], requires=art.scope.get("requires"),
        research_evidence=art.scope.get("research_evidence", True), train_span=art.scope.get("train_span"),
        selection_span=art.scope.get("selection_span"), data_version=art.scope.get("data_version"),
        calibration_method=(art.calibration or {}).get("method"), config_hash=art.configs.get("config_hash"),
        n_params=int(sum(int(t.size) for t in art.tensors.values())), n_tensors=len(art.tensors),
        # the real counts of the stored tensors (rmf.sizing.count_report): per block and part, for a relational
        # artifact per training stage; "trainable" has no meaning for a file and is left out
        params={k: v for k, v in _tensor_counts(art.tensors).items() if k not in ("trainable", "frozen")},
        net={k: net.get(k) for k in ("family", "mode", "head_shape", "shape_state", "loc_mode", "head_scale", "drift_mode",
                                     "scale_skip", "mixture_k", "scale_hidden", "scale_layers", "rel", "context_pool",
                                     "scale_encoder", "scale_encoder_width", "scale_encoder_depth",
                                     *(("scale_patch_size",) if net.get("scale_patch_size") else ()),
                                     "scale_dropout", "scale_hidden_splits", "scale_encoder_heads", "scale_encoder_ff_mult",
                                     "scale_encoder_ff_dim", "scale_encoder_latents", "scale_encoder_kernel",
                                     "scale_encoder_shape", "rel_hidden", "rel_layers") if k in net},
        integrity_ok=True))


def _tensor_counts(tensors: Mapping) -> dict:
    from .sizing import count_report

    return count_report({str(k): tuple(int(s) for s in v.shape) for k, v in tensors.items()})


def register(registry_dir, path, *, variant: str | None = None, actor: str | None = None, note: str | None = None) -> dict:
    """Register an artifact or a bundle manifest as a CANDIDATE in the registry directory (created on first use).  It is
    never promoted here."""
    from .registry import Registry

    return _jsonable(_head("register", registry=str(registry_dir),
                           entry=Registry(registry_dir).register(_reg_path(path), variant=variant, actor=actor, note=note)))


def _reg_path(path) -> Path:
    p = Path(path)
    return p / ARTIFACT_FILE if p.is_dir() else p


def promote(registry_dir, model_id: str, actor: str, reason: str) -> dict:
    """Make a registered candidate the champion of its (variant, bar size) slot.  Always an explicit act with a named
    actor and a reason; nothing in the package calls it."""
    from .registry import Registry

    reg = Registry(registry_dir)
    return _jsonable(_head("promote", registry=str(registry_dir), entry=reg.promote(model_id, actor, reason),
                           champions=reg.champions()))


def rollback(registry_dir, model_id: str, actor: str, reason: str) -> dict:
    """Move the champion pointer of a slot back to an entry registered before the current champion."""
    from .registry import Registry

    reg = Registry(registry_dir)
    return _jsonable(_head("rollback", registry=str(registry_dir), entry=reg.rollback(model_id, actor, reason),
                           champions=reg.champions()))


def _ledger(ledger):
    from .ledger import Ledger

    if isinstance(ledger, Ledger):
        return ledger, False
    return Ledger(ledger, must_exist=True), True


def settle(ledger, data, *, received_at=None) -> dict:
    """Settle every pending forecast of the ledger that is due in ``data`` (the store, or its directory, that holds the
    realised bars): the ledger derives the outcomes itself; nothing else is accepted."""
    from .store import Store

    led, own = _ledger(ledger)
    try:
        st = data if isinstance(data, Store) else Store.load(data)
        rep = led.settle_due(st, received_at)
    finally:
        if own:
            led.close()
    return _jsonable(_head("settle", **{k: (len(v) if isinstance(v, list) else v) for k, v in rep.items()}))


def monitor(ledger, model_id: str, *, asof=None, evidence: str | None = None, artifact=None,
            independent_only: bool = False, **thresholds) -> dict:
    """The drift report of one model or bundle id from the settled rows of the forecast ledger
    (``monitor.monitor_ledger``; Page-Hinkley on the sCRPS, rolling coverage, 1 % / 5 % exceedances with Kupiec and
    Christoffersen tests, PIT variance).  ``evidence``: ``"live"`` (default) | ``"live_unverified"`` | ``"retrospective"``.
    ``artifact``: a ``model.rmf`` whose label span rule is applied to the rows.  The ledger is only read; an alarm
    recommends a refit and changes nothing."""
    from . import monitor as M

    label_cfg = None
    if artifact is not None:
        from .artifact import load_artifact
        from .labels import LabelConfig

        label_cfg = LabelConfig(**load_artifact(_reg_path(artifact)).configs["label"])
    led, own = _ledger(ledger)
    try:
        rep = M.monitor_ledger(led, model_id, asof=asof, evidence=evidence, label_cfg=label_cfg,
                               independent_only=independent_only, **thresholds)
    finally:
        if own:
            led.close()
    return _jsonable(_head("monitor", **rep))


def feedback(parent, ledger, out_path, *, asof=None, evidence: str = "live", metric: str = "scrps",
             min_rows: int | None = None, min_blocks: int | None = None, full_blocks: int | None = None,
             forward_blocks: int | None = None, min_gain: float = 0.0, apply_span_rule: bool = True) -> dict:
    """Recalibrate a model from the realised outcomes of its OWN forecasts in the ledger (``feedback.
    recalibrate_from_ledger``): the ``sigma_scale`` multipliers are re-fitted per (d, h) from the matured rows of this
    model, validated forward in time, and a NEW child artifact is written at ``out_path`` only if a cell's forward score
    improves (``decision``: ``recalibrated`` | ``parent_kept``).  No weight is touched, nothing is registered or promoted,
    the parent file is only read.  ``parent``: a ``model.rmf`` or run directory.  ``asof``: the information cut (None =
    the ledger clock).  ``evidence``: ``"live"`` (default; the only forward evidence) | ``"live_unverified"`` |
    ``"retrospective"`` (diagnostic).  The thresholds default to ``rmf.feedback``'s documented choices."""
    from . import feedback as F

    kw = {k: v for k, v in (("min_rows", min_rows), ("min_blocks", min_blocks), ("full_blocks", full_blocks),
                            ("forward_blocks", forward_blocks)) if v is not None}
    rep = F.recalibrate_from_ledger(_reg_path(parent), ledger, out_path, asof=asof, evidence=evidence, metric=metric,
                                    min_gain=min_gain, apply_span_rule=apply_span_rule, **kw)
    return _jsonable(_head("feedback", **rep))


def feedback_cycle(parent, ledger, candidate_path=None, *, asof=None, independent_only: bool = True,
                   monitor_thresholds: Mapping | None = None,
                   calibration_thresholds: Mapping | None = None,
                   update_request: Mapping | None = None) -> dict:
    """Inspect verified live errors and, on scale drift, propose a forward-tested recalibration.

    Candidate-only: no registration or promotion. The parent stays immutable.
    With update_request, a drift alarm triggers the existing weight-update engine
    with replay and an independent acceptance/forgetting gate. Without it, the
    existing forward-tested recalibration is proposed. Neither route auto-promotes.
    Only ONE artifact is supported, not an ensemble or multi-resolution bundle.
    """
    from . import feedback as F, monitor as M
    from .artifact import file_sha256, load_artifact
    from .config import iso_to_ns
    from .labels import LabelConfig

    path = _parent_path(parent)
    sha_before = file_sha256(path)
    art = load_artifact(path)
    if monitor_thresholds is not None and not isinstance(monitor_thresholds, Mapping):
        raise LatvoraError("monitor_thresholds must be a mapping")
    if calibration_thresholds is not None and not isinstance(calibration_thresholds, Mapping):
        raise LatvoraError("calibration_thresholds must be a mapping")
    if update_request is not None and not isinstance(update_request, Mapping):
        raise LatvoraError("update_request must be a mapping")
    if update_request is not None:
        required = {"out_dir", "device", "new_start", "new_end", "old_eval_start", "old_eval_end"}
        allowed = required | {"config", "extra", "store", "store_path", "weights", "hooks", "resume", "controls"}
        missing, unexpected = required - update_request.keys(), update_request.keys() - allowed
        if missing or unexpected:
            raise LatvoraError(f"update_request missing={sorted(missing)} unexpected={sorted(unexpected)}")
        extra = update_request.get("extra") or {}
        if not isinstance(extra, Mapping):
            raise LatvoraError("update_request.extra must be a mapping")
        if extra.get("update.gate", "se_bound") != "se_bound":
            raise LatvoraError("feedback-triggered weight update requires update.gate=se_bound")
        if not 0 < float(extra.get("update.replay_fraction", 0.25)) < 1:
            raise LatvoraError("feedback-triggered update requires 0 < update.replay_fraction < 1")
        if not 0 < float(extra.get("update.accept_fraction", 0.25)) < 1:
            raise LatvoraError("feedback-triggered update requires 0 < update.accept_fraction < 1")

    led, own = _ledger(ledger)
    try:
        now = led.now()
        if asof is None:
            cut = now
        elif isinstance(asof, str):
            cut = iso_to_ns(asof)
        elif isinstance(asof, int) and not isinstance(asof, bool):
            cut = asof
        else:
            raise LatvoraError("asof must be a timezone-aware ISO-8601 string or int64 UTC ns")
        if cut > now:
            raise LatvoraError("asof is after the ledger clock")

        label_cfg = LabelConfig(**art.configs["label"]) if art.configs.get("label") else None
        drift = M.monitor_ledger(
            led, art.model_id, asof=cut, evidence="live", label_cfg=label_cfg,
            independent_only=independent_only, **dict(monitor_thresholds or {}))
        outcome, calibration, weight_update, candidate = "no_action", None, None, None
        if drift["recommendation"] == M.REC_REFIT:
            if update_request is not None:
                request = dict(update_request)
                request["extra"] = {
                    "update.gate": "se_bound", "update.forget_max": 0.0,
                    "update.replay_fraction": 0.25, "update.accept_fraction": 0.25,
                    **dict(request.get("extra") or {}),
                }
                weight_update = update(path, **request)
                state = weight_update.get("outcome")
                outcome = ("weight_candidate_created" if state == "updated"
                           else "update_interrupted" if state == "interrupted" else "parent_kept")
                candidate = weight_update.get("artifact_path") if state == "updated" else None
            else:
                if candidate_path is None:
                    raise LatvoraError("candidate_path is required for feedback recalibration")
                calibration = F.recalibrate_from_ledger(
                    path, led, candidate_path, asof=cut, evidence="live",
                    **dict(calibration_thresholds or {}))
                outcome = ("candidate_created" if calibration["decision"] == F.RECALIBRATED
                           else "parent_kept")
                candidate = str(candidate_path) if outcome == "candidate_created" else None
        if file_sha256(path) != sha_before:
            raise LatvoraError("parent artifact changed during the feedback cycle")
        return _jsonable(_head(
            "feedback_cycle", decision=outcome, parent_model_id=art.model_id,
            parent_sha256=sha_before, asof=cut, drift=drift, calibration=calibration,
            weight_update=weight_update, candidate_path=candidate,
            promoted=False, parent_weights_changed=False))
    finally:
        if own:
            led.close()


__all__ = ["RELEASE", "VARIANTS", "LatvoraError", "profile", "hpo_space", "plan", "protocol_weights", "train", "resume",
           "train_relational", "fine_tune", "update", "update_seed_ensemble", "validate_seed_ensemble_candidate", "validate_ensemble_from_store", "make_multires_final", "predict", "make_bundle", "predict_bundle", "inspect", "register",
           "promote", "rollback", "settle", "monitor", "feedback", "feedback_cycle", "fine_tune_space", "minimum_history", "validate_bars",
           "validate_store", "evidence", "continuation_keys"]
