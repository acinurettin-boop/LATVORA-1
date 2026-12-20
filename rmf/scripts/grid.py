#!/usr/bin/env python
"""grid.py - matrix, sequential in one process (development folds only).

    panels {pilot_daily (P-GLOBAL), pilot_hourly (P-C1h)}
      x dev folds (F1-F3 / H1-H3) x seeds (11, 23, 47)
      x systems {B-self, B-rel, B-placebo, C-self, C-rel, C-placebo, D-self, D-rel, D-placebo}

For every (fold, system, seed): train on the fold's train/selection split (nothing at or after the selection end is
read), calibrate on the selection slice, write the record parquet of the fold's EVALUATION window; after the seeds: the
seed-ensemble records (variant ``ens``, seed -1).  Family A / LightGBM live in screen_a.py; N0/N1 baselines are written
here per fold (``--baselines``) from the first available record file.  The FS/HS windows, anything at/after
2025-01-01 (daily) or 2025-07-01 (hourly), and sealed folds are refused.

    python scripts/grid.py --panel-set pilot_daily --store data/stores/daily --universe configs/universes/p_global.json \
        --folds configs/folds/daily.json --fold F1 F2 F3 --out runs/pilot --results results/dev/pilot --device cuda \
        --skip-existing

Family D uses the same budget and overrides; its cells additionally set
``feature.vol_estimator=yang_zhang`` and ``feature.extra_scale_features=true`` (``FAMILY_OVERRIDES``).  With
``--d-conformal-compare`` the D-rel cells train with ``calibration.candidates=[sigma_scale, conformal_quantile]`` (both fitted
on the selection slice of the SAME weights; the comparison is in training.json ``calibration_comparison``), the D-rel records
use sigma_scale and an extra record file system ``D-rel-conf`` (same weights, conformal_quantile calibration, per-seed
variants only: a conformal ensemble is not a single ``g o F``) is written for the evaluation window.

systems ``D2-self / D2-rel / D2-placebo`` = family D + ``SYSTEM_OVERRIDES``; run them
together with the v1 systems and the SAME ``--set`` overrides, e.g. the event-time anchors and the low-signal optimiser preset:

    python scripts/grid.py ... --systems D-self D-rel D2-self D2-rel D2-placebo --set data.anchor_mode=event \
        --set data.row_stride=10 --set data.event_anchor_max=1 \
        --set net.dropout=0.3 --set train.lr=0.0003 --set train.ema_decay=0.999 --set net.context_dropout=0.3 --set train.gate_l1=0.001

``data.row_stride`` is NOT set by this script (schema default 1 = every bar): pilot budget used
``--set data.row_stride=10`` (daily) / ``=40`` (hourly); without it an epoch is ~10x longer, and event anchors multiply
the anchor count again by up to ``1 + data.event_anchor_max``.

``--weights <file>`` also sets ``calibration.weights_version`` of every cell to the file's version (config, config hash,
artifact and calibration then name the same table; a contradicting ``--set calibration.weights_version=...`` is refused);
without ``--weights`` the cell configs are unchanged.

``--source <bar_seconds>=<store dir>`` (repeatable) binds a finer store of the same
instruments by role for the variance ladder: it fills ``panels[].sources`` of every cell (the training loads it cut at the
selection end like the panel's store) and is bound again for the record files (cut at the evaluation end).  It needs
``--set feature.ladder=true`` and a bar size finer than the panel's; without ``--source`` the ladder (when on) uses each
stream's own bars only.  Example: ``--set feature.ladder=true --source 900=data/stores/m15``.

A failing cell is recorded in ``grid_summary.json`` and the grid continues.  ``--skip-existing`` makes the run restartable
(finished trainings/records are reused; an interrupted training is resumed from ``last.pt``).
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import torch  # noqa: E402

from rmf import evaluate as ev  # noqa: E402
from rmf import trainer  # noqa: E402
from rmf.config import iso_to_ns, load_config, parse_override  # noqa: E402

DAY_NS = 86_400 * 1_000_000_000


def _load_score():
    key = "_rmf_script_score"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, Path(__file__).resolve().parent / "score.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


SYSTEMS = {
    "B-self": ("B", "self"), "B-rel": ("B", "relational"), "B-placebo": ("B", "placebo"),
    "C-self": ("C", "self"), "C-rel": ("C", "relational"), "C-placebo": ("C", "placebo"),
    "D-self": ("D", "self"), "D-rel": ("D", "relational"), "D-placebo": ("D", "placebo"),
    # LATVORA v2: family D + SYSTEM_OVERRIDES
    "D2-self": ("D", "self"), "D2-rel": ("D", "relational"), "D2-placebo": ("D", "placebo"),
    # "cross-only" (L13): D2 with net.context_fusion=false -- context only through the cross channel
    "D3-self": ("D", "self"), "D3-rel": ("D", "relational"), "D3-placebo": ("D", "placebo"),
}
# system-specific config overrides (after the family overrides, before --set).  Only architecture/data-channel toggles:
# the anchor policy (data.anchor_mode) and the optimiser preset must be equal for every system of a run and are therefore
# given with --set, never here (common record set; equal budget: the evaluation protocol).
_V2 = {"net.cross_channel": True, "data.fresh_pairs": True, "net.scale_pool_stats": ["mean", "p90", "max"]}
_V3 = {**_V2, "net.context_fusion": False}
SYSTEM_OVERRIDES = {"D2-self": _V2, "D2-rel": _V2, "D2-placebo": _V2, "D3-self": _V3, "D3-rel": _V3, "D3-placebo": _V3}
# the systems run when --systems is not given: the original B/C matrix (family D is requested explicitly)
DEFAULT_SYSTEMS = ("B-self", "B-rel", "B-placebo", "C-self", "C-rel", "C-placebo")
# family-specific config overrides (applied before the --set overrides of the command line)
FAMILY_OVERRIDES = {"D": {"feature.vol_estimator": "yang_zhang", "feature.extra_scale_features": True}}
CONF_SYSTEM = "D-rel-conf"
CONF_CANDIDATES = ["sigma_scale", "conformal_quantile"]
PILOT_SEEDS = (11, 23, 47)

# budget (shared by every system) and per-panel settings
BUDGET_OVERRIDES = {
    "train.max_epochs": 30, "train.patience": 5, "data.batch": 32, "data.lookback": 64, "data.context_lookback": 64,
    "data.pair_window": 128, "net.r_latent": 16, "net.k_attend": 32, "train.lr": 1e-3, "train.weight_decay": 1e-2,
    "net.d_model": 64, "net.mixture_k": 4,
}
PILOTS = {
    "pilot_daily": {
        "panel": "P-GLOBAL", "bar_seconds": 86400.0, "seal": "2025-01-01T00:00:00+00:00",
        "overrides": {"data.eval_dh": [[1, 1], [1, 5], [1, 21], [0, 1], [0, 5], [0, 21]], "data.horizon_min": 1,
                      "data.horizon_max": 21, "data.delays": [0, 1], "label.span_slack_seconds": 5 * 86400.0},
    },
    "pilot_hourly": {
        "panel": "P-C1h", "bar_seconds": 3600.0, "seal": "2025-07-01T00:00:00+00:00",
        "overrides": {"data.eval_dh": [[1, 1], [1, 4], [1, 24], [0, 1], [0, 4], [0, 24]], "data.horizon_min": 1,
                      "data.horizon_max": 48, "data.delays": [0, 1], "label.span_slack_seconds": 6 * 3600.0,
                      # hourly placebo donors must match weekday AND hour-of-day -> only shifts that are multiples of one
                      # week qualify; with the schema default 60..400 bars the donor coverage is ~58 % (< 90 % gate,
                      # measured on H1), with 1344 (8 weeks) it is ~93-95 %.  Pilot setting.
                      "data.placebo.shift_max_bars": 1344},
    },
    # P-C15m: same 16 symbols and the same H1-H3/HS folds and seal as hourly (configs/folds/hourly.json);
    # eval cells = the 15m primary cells d=1, h in {4,16,96} + their d=0 mirrors; horizons 1..96 bars; label slack 6 bars.
    "pilot_m15": {
        "panel": "P-C15m", "bar_seconds": 900.0, "seal": "2025-07-01T00:00:00+00:00",
        "overrides": {"data.eval_dh": [[1, 4], [1, 16], [1, 96], [0, 4], [0, 16], [0, 96]], "data.horizon_min": 1,
                      "data.horizon_max": 96, "data.delays": [0, 1], "label.span_slack_seconds": 6 * 900.0,
                      # donors match weekday AND hour-of-day (sampler hour_bucket = UTC hour, not the 15m slot): only
                      # shifts within the same hour of a whole-week multiple qualify (4 per week).  Donor coverage measured
                      # with trainer.placebo_audit_split (CPU, 31 batches, H1 train/selection): default 400 -> 0 %, 1344 ->
                      # 61/71 %, 2688 -> 84/85 %, 5376 (8 weeks = the hourly preset's calendar look-back) -> 94/98 % (H2
                      # 95/99 %, H3 95/95 %; all checks pass).  Pilot setting.
                      "data.placebo.shift_max_bars": 5376},
    },
}


class GridRefusal(RuntimeError):
    pass


def _iso(ns: int) -> str:
    from datetime import datetime, timezone

    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).isoformat()


def load_universe(path_or_obj, panel_name: str | None = None) -> dict | None:
    """Universe JSON -> {target_streams, context_streams, exclude_streams} (tolerant of a few layouts)."""
    if path_or_obj is None:
        return None
    obj = json.loads(Path(path_or_obj).read_text(encoding="utf-8")) if isinstance(path_or_obj, (str, os.PathLike)) else path_or_obj
    if isinstance(obj, list):
        obj = {"streams": obj}
    if "panels" in obj and panel_name:
        sub = obj["panels"]
        if isinstance(sub, dict):
            obj = sub[panel_name]
        else:
            obj = next(p for p in sub if p.get("name") == panel_name or p.get("panel") == panel_name)
    elif panel_name and panel_name in obj and isinstance(obj[panel_name], (dict, list)):
        obj = obj[panel_name] if isinstance(obj[panel_name], dict) else {"streams": obj[panel_name]}
    streams = obj.get("streams") or obj.get("stream_ids")
    out = {"target_streams": obj.get("target_streams", streams), "context_streams": obj.get("context_streams", streams),
           "exclude_streams": obj.get("exclude_streams", [])}
    return out


def parse_sources(specs, bar_seconds: float | None = None) -> dict:
    """``--source <bar_seconds>=<store dir>`` values -> ``{bar_seconds: store dir}`` (insertion order = ascending bar size).
    Refused: a malformed value, a bar size <= 0 or given twice, a directory without a store, and (with ``bar_seconds`` =
    the panel's) a source that is not finer than the panel."""
    from rmf.features import resolve_source_store

    out = {}
    for text in specs or ():
        key, sep, path = str(text).partition("=")
        try:
            f = float(key)
        except ValueError:
            f = float("nan")
        if not sep or not path or not (f > 0 and f < float("inf")):
            raise GridRefusal(f"--source must look like <bar_seconds>=<store dir>, got {text!r}")
        if f in out:
            raise GridRefusal(f"--source: bar_seconds={f:g} is given twice")
        if bar_seconds is not None and f >= float(bar_seconds):
            raise GridRefusal(f"--source {text!r}: the source must be finer than the panel's bar_seconds={bar_seconds:g}")
        try:
            resolve_source_store(path)
        except FileNotFoundError as exc:
            raise GridRefusal(f"--source {text!r}: {exc}") from exc
        out[f] = path
    return dict(sorted(out.items()))


def build_config(*, store_dir, panel_name, bar_seconds, universe, f, overrides: dict, extra_sets, device: str,
                 seed: int, family: str, mode: str, calibration_candidates=None, system: str | None = None,
                 sources: dict | None = None) -> dict:
    entry = {"name": panel_name, "path": str(store_dir), "bar_seconds": float(bar_seconds)}
    if sources:              # data bound by role: the key is absent without --source (cell configs unchanged)
        entry["sources"] = [{"bar_seconds": float(k), "path": str(v)} for k, v in sources.items()]
    if universe:
        for k in ("target_streams", "context_streams", "exclude_streams"):
            if universe.get(k) is not None:
                entry[k] = list(universe[k])
    exp = {
        "schema_version": "rmf-config/v1",
        "panels": [entry],
        "split": {   # the evaluation window is NOT part of the training config (test_start/test_end omitted)
            "train_start": _iso(f.train_start), "train_end": _iso(f.selection_start),
            "validation_start": _iso(f.selection_start), "validation_end": _iso(f.selection_end),
        },
        "device": {"name": device},
    }
    sets = [f"{k}={json.dumps(v)}" for k, v in {**BUDGET_OVERRIDES, **overrides}.items()]
    sets += [f"net.family={json.dumps(family)}", f"net.mode={json.dumps(mode)}", f"train.seed={seed}"]
    sets += [f"{k}={json.dumps(v)}" for k, v in FAMILY_OVERRIDES.get(family, {}).items()]
    sets += [f"{k}={json.dumps(v)}" for k, v in SYSTEM_OVERRIDES.get(system, {}).items()]
    if calibration_candidates:
        sets += [f"calibration.candidates={json.dumps(list(calibration_candidates))}"]
    sets += list(extra_sets or [])
    return load_config(exp, overrides=sets, command="train")


WEIGHTS_VERSION_KEY = "calibration.weights_version"


def weights_version_sets(weights, wts, extra_sets) -> list:
    """The per-cell ``--set`` list: ``extra_sets`` plus, when a weights file is given (``--weights``),
    ``calibration.weights_version=<the file's version>`` -- so the cell config, its hash, the artifact configs and the
    fitted calibration all name the table the cell is selected and calibrated with.  Without ``--weights`` the list is
    ``extra_sets`` unchanged (default flow: the default config version is the default file's version).  A
    ``--set calibration.weights_version=...`` that contradicts the loaded table is refused."""
    sets = list(extra_sets or [])
    for text in sets:
        path, val = parse_override(text)
        if path == WEIGHTS_VERSION_KEY and val != wts.version:
            raise GridRefusal(f"--set {text} contradicts the protocol weights in use (version {wts.version!r}"
                              f"{'' if weights is None else f', file {weights}'})")
    if weights is not None:
        sets.append(f"{WEIGHTS_VERSION_KEY}={json.dumps(wts.version)}")
    return sets


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=trainer._json_default), encoding="utf-8")
    os.replace(tmp, path)


def _condense_audit(a: dict | None) -> dict | None:
    if not a:
        return None
    return {"valid": bool(a.get("valid")), "coverage": a.get("coverage"),
            "failed": sorted(k for k, v in (a.get("checks") or {}).items() if not v)}


def _write_md(summary: dict, path: Path) -> None:
    lines = ["# grid_summary", "", f"started {summary['started']} - finished {summary.get('finished', '-')}", "",
             f"cells ok {len(summary['cells'])}, failures {len(summary['failures'])}", "",
             "| panel | fold | system | seed | best_epoch | epochs | selection (raw) | selection (calibrated) | train s | records |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for c in summary["cells"]:
        lines.append("| {panel} | {fold} | {system} | {seed} | {best_epoch} | {epochs} | {sel_raw:.5f} | {sel_cal:.5f} | {train_s:.0f} | {n_rows} |".format(**c))
    aud = [c for c in summary["cells"] if c.get("placebo_audit_train") or c.get("placebo_audit_selection")
           or c.get("placebo_audit_eval")]
    if aud:
        lines += ["", "## placebo audit (PROTOCOL 7; valid = every check passed)", "",
                  "| fold | system | seed | train | selection | evaluation |", "|---|---|---|---|---|---|"]

        def fmt(a):
            return "-" if not a else (f"valid (cov {a['coverage']:.3f})" if a["valid"] else
                                      f"INVALID {','.join(a['failed'])} (cov {a['coverage']:.3f})")

        for c in aud:
            lines.append(f"| {c['fold']} | {c['system']} | {c['seed']} | {fmt(c.get('placebo_audit_train'))} | "
                         f"{fmt(c.get('placebo_audit_selection'))} | {fmt(c.get('placebo_audit_eval'))} |")
    if summary["failures"]:
        lines += ["", "## failures", ""]
        for f in summary["failures"]:
            lines.append(f"- {f['key']}: {f['error']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_grid(*, store_dir, panel_name: str, bar_seconds: float, universe: dict | None, folds: dict, fold_names: list,
             seeds=PILOT_SEEDS, systems=DEFAULT_SYSTEMS, out_dir, results_dir, device: str, overrides: dict | None = None,
             extra_sets=None, skip_existing: bool = False, trials_path=None, weights=None, seal: str | None = None,
             baselines: bool = True, panel_tag: str | None = None, d_conformal_compare: bool = False,
             sources: dict | None = None) -> dict:
    overrides = dict(overrides or {})
    sources = dict(sources or {})            # {bar_seconds: store dir} bound by role for the ladder (--source)
    if sources and not any(parse_override(t) == ("feature.ladder", True) for t in (extra_sets or [])):
        raise GridRefusal("--source binds a finer store for the variance ladder: add --set feature.ladder=true")
    if d_conformal_compare and "D-rel" not in systems:
        raise GridRefusal("--d-conformal-compare needs the D-rel system (add D-rel to --systems)")
    seal_ns = iso_to_ns(seal) if seal else None
    tag = panel_tag or panel_name
    out_dir, results_dir = Path(out_dir), Path(results_dir)
    rec_dir = results_dir / "records"
    rec_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / tag).mkdir(parents=True, exist_ok=True)
    wts = trainer.load_weights(weights)
    cell_sets = weights_version_sets(weights, wts, extra_sets)
    score = _load_score()
    summary_path = results_dir / "grid_summary.json"
    summary = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "panel": panel_name, "tag": tag, "device": device,
               "folds": list(fold_names), "seeds": list(seeds), "systems": list(systems), "cells": [], "failures": [],
               "weights_version": wts.version, "weights_sha256": trainer.weights_sha256(wts),
               "overrides": {**BUDGET_OVERRIDES, **overrides}, "extra_sets": list(extra_sets or [])}
    if sources:
        summary["sources"] = {f"{k:g}": str(v) for k, v in sources.items()}
    if summary_path.exists() and skip_existing:
        old = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["cells"] = old.get("cells", [])
        summary["started_first"] = old.get("started_first", old.get("started"))
    # ---- seal guards (before any data is touched) ----
    for fn in fold_names:
        f = folds[fn]
        if f.sealed or fn.upper().startswith(("FS", "HS")):
            raise GridRefusal(f"fold {fn} is sealed; the pilot grid never touches FS/HS")
        if seal_ns is not None and f.eval_end > seal_ns:
            raise GridRefusal(f"fold {fn}: evaluation end {_iso(f.eval_end)} is after the seal {seal}")
        if f.selection_end is None or f.selection_start is None or f.train_start is None:
            raise GridRefusal(f"fold {fn}: manifest lacks train/selection boundaries")
        if f.selection_end > f.eval_start:
            raise GridRefusal(f"fold {fn}: selection_end after evaluation_start")

    def done_cells():
        return {(c["fold"], c["system"], c["seed"]) for c in summary["cells"]}

    t_grid = time.time()
    for fn in fold_names:
        f = folds[fn]
        for sysname in systems:
            fam, mode = SYSTEMS[sysname]
            member_dirs = []
            for seed in seeds:
                key = f"{tag}/{fn}/{sysname}/s{seed}"
                run_dir = out_dir / tag / fn / sysname / f"s{seed}"
                rec_path = rec_dir / f"{tag}__{fn}__{sysname}__s{seed}.parquet"
                conf_cmp = bool(d_conformal_compare and sysname == "D-rel")
                try:
                    cfg = build_config(store_dir=store_dir, panel_name=panel_name, bar_seconds=bar_seconds,
                                       universe=universe, f=f, overrides=overrides, extra_sets=cell_sets, device=device,
                                       seed=seed, family=fam, mode=mode, system=sysname, sources=sources,
                                       calibration_candidates=CONF_CANDIDATES if conf_cmp else None)
                    resume = False
                    if run_dir.exists() and not (run_dir / "training.json").exists():
                        if skip_existing and (run_dir / "last.pt").exists():
                            resume = True
                        else:
                            aside = run_dir.with_name(run_dir.name + f".incomplete-{int(time.time())}")
                            shutil.move(str(run_dir), str(aside))
                    if (run_dir / "training.json").exists():
                        if not skip_existing:
                            raise GridRefusal(f"{run_dir} exists; use --skip-existing to reuse finished runs")
                        rep = json.loads((run_dir / "training.json").read_text(encoding="utf-8"))
                    else:
                        if resume:
                            base = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
                            cfg = load_config(base, command="train")
                        rep = trainer.train(cfg, run_dir, device=device, resume=resume,
                                            meta={"system": sysname, "fold": fn, "panel": panel_name},
                                            weights=wts, trials_path=trials_path)
                    member_dirs.append(run_dir)
                    if rec_path.exists():
                        if not skip_existing:
                            raise GridRefusal(f"{rec_path} exists")
                        import pyarrow.parquet as pq

                        er = {"n_rows": pq.ParquetFile(rec_path).metadata.num_rows, "reused": True}
                    else:
                        er = ev.write_records([run_dir / "model.rmf"], store_dir, None, start=f.eval_start, end=f.eval_end, stride=1,
                                              dh=None, out_parquet=rec_path, system=sysname, variant=f"s{seed}", seed=seed,
                                              fold=fn, panel=panel_name, device=device, placebo=(mode == "placebo"),
                                              placebo_split_start=f.train_start,
                                              audit_path=(rec_path.with_suffix(".placebo_audit.json") if mode == "placebo" else None),
                                              calibration_method=("sigma_scale" if conf_cmp else None), sources=sources)
                    summary["cells"] = [c for c in summary["cells"] if (c["fold"], c["system"], c["seed"]) != (fn, sysname, seed)]
                    summary["cells"].append({
                        "panel": tag, "fold": fn, "system": sysname, "seed": seed, "best_epoch": rep["best_epoch"],
                        "epochs": rep["epochs_run"], "sel_raw": rep["selection"]["raw_score"],
                        "sel_cal": rep["selection"]["calibrated_score"], "train_s": rep["timings"]["train_s"],
                        "wall_s": rep["timings"]["wall_s"], "n_params": rep["n_params"], "peak_vram": rep.get("peak_vram_bytes"),
                        "n_rows": er.get("n_rows"), "model_id": rep["model_id"], "records": str(rec_path),
                        "placebo_audit_eval": _condense_audit(er.get("placebo_audit")),
                        "placebo_audit_train": _condense_audit((rep.get("placebo_audit") or {}).get("train")),
                        "placebo_audit_selection": _condense_audit((rep.get("placebo_audit") or {}).get("selection"))})
                    if conf_cmp:
                        conf_path = rec_dir / f"{tag}__{fn}__{CONF_SYSTEM}__s{seed}.parquet"
                        if conf_path.exists():
                            if not skip_existing:
                                raise GridRefusal(f"{conf_path} exists")
                            import pyarrow.parquet as pq

                            cr = {"n_rows": pq.ParquetFile(conf_path).metadata.num_rows, "reused": True}
                        else:
                            cr = ev.write_records([run_dir / "model.rmf"], store_dir, None, start=f.eval_start, end=f.eval_end,
                                                  stride=1, dh=None, out_parquet=conf_path, system=CONF_SYSTEM,
                                                  variant=f"s{seed}", seed=seed, fold=fn, panel=panel_name, device=device,
                                                  calibration_method="conformal_quantile", sources=sources)
                        cmp_ = rep.get("calibration_comparison") or {}
                        summary["cells"] = [c for c in summary["cells"]
                                            if (c["fold"], c["system"], c["seed"]) != (fn, CONF_SYSTEM, seed)]
                        summary["cells"].append({
                            "panel": tag, "fold": fn, "system": CONF_SYSTEM, "seed": seed, "best_epoch": rep["best_epoch"],
                            "epochs": rep["epochs_run"], "sel_raw": rep["selection"]["raw_score"],
                            "sel_cal": ((cmp_.get("methods") or {}).get("conformal_quantile") or {}).get("calibrated_score"),
                            "sel_cal_sigma_scale": ((cmp_.get("methods") or {}).get("sigma_scale") or {}).get("calibrated_score"),
                            "selected_by_selection_score": cmp_.get("selected"), "train_s": rep["timings"]["train_s"],
                            "wall_s": rep["timings"]["wall_s"], "n_params": rep["n_params"], "peak_vram": rep.get("peak_vram_bytes"),
                            "n_rows": cr.get("n_rows"), "model_id": rep["model_id"], "records": str(conf_path),
                            "placebo_audit_eval": None, "placebo_audit_train": None, "placebo_audit_selection": None})
                except Exception as exc:  # noqa: BLE001 - recorded, the grid continues
                    summary["failures"].append({"key": key, "error": f"{type(exc).__name__}: {exc}",
                                                "traceback": traceback.format_exc()})
                    print(f"[grid] FAILED {key}: {type(exc).__name__}: {exc}", flush=True)
                finally:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    summary["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                    _atomic_json(summary_path, summary)
            # ---- seed ensemble ----
            ens_path = rec_dir / f"{tag}__{fn}__{sysname}__ens.parquet"
            if len(member_dirs) >= 2 and not ens_path.exists():
                key = f"{tag}/{fn}/{sysname}/ens"
                try:
                    ev.write_records([d_ / "model.rmf" for d_ in member_dirs], store_dir, None, stride=1, start=f.eval_start,
                                     end=f.eval_end, dh=None, out_parquet=ens_path, system=sysname, variant="ens", seed=-1,
                                     fold=fn, panel=panel_name, device=device, placebo=(mode == "placebo"),
                                     placebo_split_start=f.train_start, sources=sources)
                except Exception as exc:  # noqa: BLE001
                    summary["failures"].append({"key": key, "error": f"{type(exc).__name__}: {exc}",
                                                "traceback": traceback.format_exc()})
                    print(f"[grid] FAILED {key}: {type(exc).__name__}: {exc}", flush=True)
                finally:
                    gc.collect()
                    _atomic_json(summary_path, summary)
        # ---- baselines for the fold (same keys as the first record file) ----
        if baselines:
            tmpl = next(iter(sorted(rec_dir.glob(f"{tag}__{fn}__*__ens.parquet"))), None) or \
                next(iter(sorted(rec_dir.glob(f"{tag}__{fn}__*__s*.parquet"))), None)
            if tmpl is not None:
                try:
                    cfg_b = build_config(store_dir=store_dir, panel_name=panel_name, bar_seconds=bar_seconds, universe=universe,
                                         f=f, overrides=overrides, extra_sets=cell_sets, device=device, seed=0, family="B",
                                         mode="self")
                    truth = score.build_truth(store_dir, cfg_b, max_available_ns=f.eval_end)
                    for kind in ("N0", "N1"):
                        p = rec_dir / f"{tag}__{fn}__{kind}__det.parquet"
                        if not p.exists():
                            score.write_baseline(tmpl, truth, p, kind=kind, folds=folds, fold=fn)
                except Exception as exc:  # noqa: BLE001
                    summary["failures"].append({"key": f"{tag}/{fn}/baselines", "error": f"{type(exc).__name__}: {exc}",
                                                "traceback": traceback.format_exc()})
                    print(f"[grid] FAILED {tag}/{fn}/baselines: {type(exc).__name__}: {exc}", flush=True)
                finally:
                    _atomic_json(summary_path, summary)
    summary["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    summary["wall_s"] = time.time() - t_grid
    _atomic_json(summary_path, summary)
    _write_md(summary, results_dir / "grid_summary.md")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel-set", required=True, choices=sorted(PILOTS))
    ap.add_argument("--store", required=True, help="Store directory of the panel")
    ap.add_argument("--universe", default=None, help="configs/universes/*.json (stream lists of the panel)")
    ap.add_argument("--folds", required=True, nargs="+")
    ap.add_argument("--fold", nargs="+", required=True, help="development folds to run (F1 F2 F3 / H1 H2 H3)")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(PILOT_SEEDS))
    ap.add_argument("--systems", nargs="+", default=list(DEFAULT_SYSTEMS), choices=sorted(SYSTEMS),
                    help="default: the B/C matrix; family D is requested with --systems D-self D-rel D-placebo")
    ap.add_argument("--d-conformal-compare", action="store_true",
                    help="D-rel: fit sigma_scale AND conformal_quantile on the same weights and also write the D-rel-conf records")
    ap.add_argument("--out", required=True, help="runs directory (training outputs; never overwritten)")
    ap.add_argument("--results", required=True, help="results directory (records, grid_summary)")
    ap.add_argument("--device", required=True, choices=["cpu", "cuda", "directml"])
    ap.add_argument("--set", action="append", default=[], dest="sets", help="extra config override a.b=v for every cell")
    ap.add_argument("--source", action="append", default=[], dest="sources", metavar="BAR_SECONDS=STORE_DIR",
                    help="repeatable: a finer store of the same instruments bound by role for the variance ladder "
                         "(fills panels[].sources of every cell; needs --set feature.ladder=true), e.g. 900=data/stores/m15")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--trials", default="results/trials.jsonl")
    ap.add_argument("--weights", default=None)
    args = ap.parse_args(argv)
    spec = PILOTS[args.panel_set]
    score = _load_score()
    folds = score.load_folds(args.folds)
    universe = load_universe(args.universe, spec["panel"]) if args.universe else None
    summary = run_grid(store_dir=args.store, panel_name=spec["panel"], bar_seconds=spec["bar_seconds"], universe=universe,
                       folds=folds, fold_names=args.fold, seeds=args.seeds, systems=args.systems, out_dir=args.out,
                       results_dir=args.results, device=args.device, overrides=spec["overrides"], extra_sets=args.sets,
                       skip_existing=args.skip_existing, trials_path=args.trials, weights=args.weights, seal=spec["seal"],
                       baselines=not args.no_baselines, panel_tag=args.panel_set,
                       d_conformal_compare=args.d_conformal_compare,
                       sources=parse_sources(args.sources, spec["bar_seconds"]))
    print(json.dumps({"cells": len(summary["cells"]), "failures": len(summary["failures"]),
                      "wall_s": summary.get("wall_s")}))
    return trainer.finish(1 if summary["failures"] else 0, force_exit="device.force_exit_on_hang=true" in args.sets)


if __name__ == "__main__":
    sys.exit(main())
