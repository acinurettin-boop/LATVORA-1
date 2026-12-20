#!/usr/bin/env python
"""hpo.py - hyper-parameter search on the SELECTION slices of development folds (rmf.hpo).

    python scripts/hpo.py --store <store dir> (--panel NAME --bar-seconds S | --panel-set PRESET --system SYSTEM)
        [--universe configs/universes/x.json] --folds configs/folds/x.json --fold F1 F2 F3 --seeds 11 23 47
        --space space.json --study-dir runs/hpo/<study> --device cpu|cuda|directml
        [--set a.b=v ...] [--n-trials N] [--study-seed 0] [--enqueue first.json] [--skip-existing]
        [--trials results/trials.jsonl] [--weights configs/protocol_weights.json]

Every trial = one sample of ``--space`` (JSON object: canonical config path -> ``{type, low, high[, log]}`` or
``{choices}``), trained once per (fold, seed) and scored on the selection slices only; evaluation windows are never read.
Objective: ``selection.calibrated_score`` (pilot selection score; ``sel_score_forward`` is not implemented).  The study
writes ``leaderboard.parquet`` / ``leaderboard.json`` into ``--study-dir`` and one line per cell and per trial into
``--trials``.  There is no finalist: the best feasible trial is reported as NOT clean-reranked.

Base config, two ways:
* ``--panel NAME --bar-seconds S``: defaults.json + ``--set`` overrides (nothing else is assumed).
* ``--panel-set PRESET --system SYSTEM``: exactly the per-cell config ``scripts/grid.py`` builds for that preset and system
  (its budget, panel and system overrides, then ``--set``), so a study and a grid run compare like with like.

``hpo.*`` settings (``hpo.sampler``, ``hpo.pruner``, ``hpo.constraints.*``, ...) are ordinary ``--set`` overrides.
``--skip-existing`` continues an existing study (finished trials are never re-run; an interrupted trial continues).

LATVORA-1 release search (``rmf.profiles``):

    python scripts/hpo.py --profile SELF --panel NAME --bar-seconds S --store <store dir> [--universe x.json]
        --folds configs/folds/x.json --fold H1 H2 --seeds 11 23 47 --study-dir runs/hpo/<study> --device cpu|cuda
        [--space space.json] [--max-params N] [--block-days D] [--rerank-seeds 101 103 107] [--skip-existing]

* fresh ``--profile SELF`` and ``--profile REL`` use the Full Hybrid preset of the bar size, then ``--set``;
  explicit ``--preset core`` selects the historical profile. ``--resume`` uses a recorded profile when available;
* ``--space`` omitted uses the profile's search space. Full Hybrid keeps the required modules fixed while searching
  optimizer and capacity settings (``profiles.full_hybrid_hpo_space``);
* objective ``sel_dense_forward`` (default with ``--profile``; ``--objective`` selects it for any base config that has
  ``train.selection_stride=1``): the dense selection score, trials compared pairwise with block standard errors, winner
  = the simplest trial within one standard error of the best (``leaderboard.json: one_se_rule``);
* ``--unmeasured-options`` (historical ``--preset core`` only): also search the profile's ``unmeasured_options`` group (default-off training
  options with no measured gain; never part of the default space);
* no parameter ceiling: a limit applies only with ``--max-params``;
* ``--rerank-seeds`` (new seeds): after the search the top three trials -- plus the one-standard-error winner and the
  base configuration control when they are not among them -- are re-trained clean and the finalist is written to
  ``rerank.json``.  Without it there is no finalist;
* ``--outer-fraction F`` (option; with ``--rerank-seeds``): the last fraction F of each fold's selection slice becomes an
  outer window; the study selects every epoch and trial on the inner slice, the clean re-runs are confirmed on the outer
  window (``rmf.hpo.inner_outer_folds``; the fold's evaluation window stays closed).

Full Hybrid REL runs one joint REL fit per fold and seed. ``--profile REL --preset core``
(``rmf.hpo_rel.run_rel_study``; needs ``--rerank-seeds``) instead runs the historical search on the SELF base
(``profiles.self_base_config``) -- the same study and re-rank as SELF -- and then the real stage C
(``relational.train_relational``, the profile's support rule and forward gate) on the frozen clean SELF finalist, once
per stage-C point (default ``train.rel_l2`` over the profile's value and its decades; ``--stage-c-grid
train.rel_l2=[0.001,0.01]`` replaces it, ``--stage-c-on rerank`` also fits every re-ranked trial).  The point is chosen by
stage C's own REL - SELF evaluation.  ``rel_study.json``: SELF hyper-parameters + the stage-C point
(``output_kind``), the configs of both steps.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import optuna  # noqa: E402

from rmf import hpo, profiles, trainer  # noqa: E402
from rmf.config import load_config, parse_override  # noqa: E402


def _load_grid():
    """scripts/grid.py by path (config presets, universe reader, fold manifest reader), as grid.py loads score.py."""
    key = "_rmf_script_grid"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, Path(__file__).resolve().parent / "grid.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def load_folds(paths) -> dict:
    return _load_grid()._load_score().load_folds(paths)


def _iso(ns: int) -> str:
    return (datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(microseconds=int(ns) // 1000)).isoformat()


def fold_split(f) -> hpo.FoldSplit:
    """Fold manifest entry -> train/selection boundaries.  The evaluation window is not carried over."""
    if f.train_start is None or f.selection_start is None or f.selection_end is None:
        raise hpo.HPOError(f"fold {f.name}: manifest lacks train/selection boundaries")
    if f.selection_end > f.eval_start:
        raise hpo.HPOError(f"fold {f.name}: selection_end after evaluation_start")
    return hpo.FoldSplit(f.name, _iso(f.train_start), _iso(f.selection_start), _iso(f.selection_start),
                         _iso(f.selection_end), sealed=bool(f.sealed))


def _profile_preset(args) -> str | None:
    if args.profile is None or args.preset is not None:
        return args.preset
    if args.resume:
        path = Path(args.study_dir) / "study.json"
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            return (saved.get("meta") or {}).get("profile_preset", "core")
        if (path.parent / "rel_study.json").is_file():
            return "core"
    return profiles.FULL_HYBRID_PRESET


def main(argv=None) -> int:
    grid = _load_grid()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True, help="Store directory of the panel")
    ap.add_argument("--panel", default=None, help="panel name (with --bar-seconds)")
    ap.add_argument("--bar-seconds", type=float, default=None)
    ap.add_argument("--panel-set", default=None, choices=sorted(grid.PILOTS), help="grid.py preset (with --system)")
    ap.add_argument("--system", default=None, choices=sorted(grid.SYSTEMS), help="grid.py system of the preset")
    ap.add_argument("--universe", default=None, help="universe JSON (stream lists of the panel)")
    ap.add_argument("--folds", required=True, nargs="+", help="fold manifest(s)")
    ap.add_argument("--fold", required=True, nargs="+", help="development folds of the study")
    ap.add_argument("--seeds", required=True, nargs="+", type=int)
    ap.add_argument("--set", action="append", default=[], dest="sets", help="base config override a.b=v (every trial)")
    ap.add_argument("--space", default=None, help="search space JSON (becomes hpo.space); optional with --profile")
    ap.add_argument("--profile", default=None, choices=["SELF", "REL"],
                    help="LATVORA-1 release profile as the base config (with --panel NAME --bar-seconds S)")
    ap.add_argument("--preset", choices=(profiles.FULL_HYBRID_PRESET, "core"),
                    help="architecture with --profile (fresh default: full-hybrid; core: historical search)")
    ap.add_argument("--objective", default=None, choices=sorted(hpo.OBJECTIVES),
                    help=f"default: {hpo.OBJECTIVE_DENSE} with --profile, else {hpo.OBJECTIVE_PILOT}")
    ap.add_argument("--max-params", type=int, default=None,
                    help="optional parameter limit (sel_dense_forward: none unless given; capacity is a dial, not a cap)")
    ap.add_argument("--block-days", type=int, default=None, help="block length of the paired standard error (days)")
    ap.add_argument("--se-mult", type=float, default=1.0, help="the one-standard-error rule's multiple")
    ap.add_argument("--rerank-seeds", nargs="+", type=int, default=None,
                    help="NEW seeds of the clean re-rank of the top trials (sel_dense_forward); writes rerank.json")
    ap.add_argument("--rerank-top-k", type=int, default=hpo.RERANK_TOP_K)
    ap.add_argument("--outer-fraction", type=float, default=None,
                    help="option: the last fraction of each selection slice confirms the finalists (with --rerank-seeds)")
    ap.add_argument("--stage-c-grid", action="append", default=[],
                    help="--profile REL: a stage-C key and its values, key=[v1,v2] (repeatable; default train.rel_l2)")
    ap.add_argument("--unmeasured-options", action="store_true",
                    help="--profile without --space: also search the profile's 'unmeasured options' group (off by "
                         "default; no measured gain)")
    ap.add_argument("--stage-c-on", default="finalist", choices=["finalist", "rerank"],
                    help="--profile REL: stage C on the SELF finalist only (default) or on every re-ranked trial")
    ap.add_argument("--study-dir", required=True, help="study directory (never overwritten)")
    ap.add_argument("--device", required=True, choices=["cpu", "cuda", "directml"])
    ap.add_argument("--n-trials", type=int, default=None, help="total trial budget (default hpo.n_trials)")
    ap.add_argument("--study-seed", type=int, default=0)
    ap.add_argument("--enqueue", default=None, help="JSON list of override objects evaluated first")
    ap.add_argument("--pruner-startup-trials", type=int, default=None)
    ap.add_argument("--pruner-warmup-steps", type=int, default=None)
    ap.add_argument("--skip-existing", "--resume", action="store_true", dest="resume", help="continue an existing study")
    ap.add_argument("--trials", default="results/trials.jsonl")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--label", default=None, help="system label of the trial log (default: --system or family-mode)")
    args = ap.parse_args(argv)

    preset = args.panel_set is not None
    if preset == (args.panel is not None) or (preset and args.system is None) or (not preset and args.bar_seconds is None):
        ap.error("give either --panel NAME --bar-seconds S, or --panel-set PRESET --system SYSTEM")
    if not preset and args.system is not None:
        ap.error("--system needs --panel-set")
    if args.profile is not None and preset:
        ap.error("--profile needs --panel NAME --bar-seconds S (not a grid preset)")
    if args.preset is not None and args.profile is None:
        ap.error("--preset needs --profile SELF or REL")
    if args.space is None and args.profile is None:
        ap.error("--space is required without --profile")
    objective = args.objective or (hpo.OBJECTIVE_DENSE if args.profile else hpo.OBJECTIVE_PILOT)
    dense = objective == hpo.OBJECTIVE_DENSE
    if not dense and (args.max_params is not None or args.block_days is not None or args.rerank_seeds
                      or args.outer_fraction is not None):
        ap.error(f"--max-params / --block-days / --rerank-seeds / --outer-fraction belong to --objective "
                 f"{hpo.OBJECTIVE_DENSE}")
    if args.outer_fraction is not None and not args.rerank_seeds:
        ap.error("--outer-fraction confirms the clean re-runs: it needs --rerank-seeds")
    profile_preset = _profile_preset(args)
    if args.profile is not None and profile_preset not in ("core", profiles.FULL_HYBRID_PRESET):
        ap.error(f"unknown recorded HPO preset {profile_preset!r}")
    hybrid = profile_preset == profiles.FULL_HYBRID_PRESET
    legacy_rel = args.profile == "REL" and not hybrid
    if legacy_rel and (not dense or not args.rerank_seeds):
        ap.error(f"--profile REL --preset core runs the SELF search, its clean re-rank and stage C on the finalist: it needs "
                 f"--objective {hpo.OBJECTIVE_DENSE} (the default) and --rerank-seeds")
    if (args.stage_c_grid or args.stage_c_on != "finalist") and not legacy_rel:
        ap.error("--stage-c-grid / --stage-c-on belong to --profile REL --preset core")
    if args.unmeasured_options and (args.profile is None or args.space is not None):
        ap.error("--unmeasured-options extends the profile's own space: it needs --profile and no --space")
    if args.unmeasured_options and hybrid:
        ap.error("--unmeasured-options belongs to the historical --preset core space")
    manifest = load_folds(args.folds)
    missing = [n for n in args.fold if n not in manifest]
    if missing:
        ap.error(f"folds {missing} are not in {args.folds}")
    folds = [fold_split(manifest[n]) for n in args.fold]
    outer = None
    if args.outer_fraction is not None:
        folds, outer = hpo.inner_outer_folds(folds, args.outer_fraction)
    sets = list(args.sets)
    if preset:
        spec = grid.PILOTS[args.panel_set]
        family, mode = grid.SYSTEMS[args.system]
        universe = grid.load_universe(args.universe, spec["panel"]) if args.universe else None
        cfg = grid.build_config(store_dir=args.store, panel_name=spec["panel"], bar_seconds=spec["bar_seconds"],
                                universe=universe, f=manifest[args.fold[0]], overrides=spec["overrides"], extra_sets=sets,
                                device=args.device, seed=args.seeds[0], family=family, mode=mode, system=args.system)
    else:
        entry = {"name": args.panel, "path": str(args.store), "bar_seconds": float(args.bar_seconds)}
        universe = grid.load_universe(args.universe, args.panel) if args.universe else None
        for k in ("target_streams", "context_streams", "exclude_streams"):
            if universe and universe.get(k) is not None:
                entry[k] = list(universe[k])
        if args.profile is not None:
            extra = dict(parse_override(t) for t in sets)
            if hybrid:
                if extra.get("train.selection_stride", 1) != 1:
                    ap.error("Full Hybrid HPO requires train.selection_stride=1")
                extra = {**profiles.preset_overrides(profile_preset, args.profile, args.bar_seconds),
                         **extra, "train.selection_stride": 1}
            try:
                cfg = profiles.profile_config(args.profile, args.bar_seconds, panels=[entry], split=folds[0].split(),
                                              device=args.device, seed=args.seeds[0], extra=extra)
            except profiles.ProfileError as exc:
                if not hybrid:
                    raise
                ap.error(str(exc))
            cfg.pop("split")                               # the folds give the split of every cell
            cfg.setdefault("hpo", {})["objective_weights"] = cfg["calibration"]["weights_version"]
        else:
            cfg = load_config({"schema_version": "rmf-config/v1", "panels": [entry]},
                              overrides=sets + [f"device.name={args.device}"])
    inactive, weights = None, args.weights
    if args.profile is not None:
        from rmf import latvora

        try:
            released = (profiles.full_hybrid_hpo_space(args.profile, args.bar_seconds, config=cfg) if hybrid else
                        profiles.hpo_space(args.profile, args.bar_seconds))
        except profiles.ProfileError as exc:
            ap.error(str(exc))
        if args.space is None:
            cfg.setdefault("hpo", {})["space"] = dict(released["space"])
            if args.unmeasured_options:                    # opt-in only: the default study's space is unchanged
                cfg["hpo"]["space"].update(released["unmeasured_options"]["space"])
            inactive = released["inactive"] if dense else None
        if weights is None:                                # a panel without a table: equal primary weights (reported)
            weights, winfo = latvora.protocol_weights(cfg, None)
            print(f"[hpo] protocol weights: {json.dumps(winfo)}", flush=True)
    if args.space is not None:
        cfg.setdefault("hpo", {})["space"] = json.loads(Path(args.space).read_text(encoding="utf-8"))
        if hybrid:
            try:
                profiles.check_full_hybrid_hpo_space(cfg, released, cfg["hpo"]["space"])
            except profiles.ProfileError as exc:
                ap.error(str(exc))
    enqueue = json.loads(Path(args.enqueue).read_text(encoding="utf-8")) if args.enqueue else None
    label = args.label or args.system
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if label is None and args.profile is not None:
        label = f"LATVORA-1-{args.profile}"
    meta = {"system": label} if label else {}
    if hybrid:
        meta["profile_preset"] = profile_preset
    study_kw = dict(device=args.device, out_dir=args.study_dir, folds=folds, seeds=args.seeds, n_trials=args.n_trials,
                    study_seed=args.study_seed, weights=weights, trials_path=args.trials,
                    meta=meta or None, enqueue=enqueue,
                    pruner_startup_trials=args.pruner_startup_trials, pruner_warmup_steps=args.pruner_warmup_steps)
    if dense:
        study_kw.update(constraints=None if args.max_params is None else {"max_params": args.max_params},
                        inactive=inactive, block_days=args.block_days, se_mult=args.se_mult)
    if legacy_rel:
        from rmf import hpo_rel

        grid = None
        if args.stage_c_grid:
            grid = {}
            for item in args.stage_c_grid:
                k, v = parse_override(item)
                grid[k] = v if isinstance(v, list) else [v]
        res = hpo_rel.run_rel_study(cfg, rerank_seeds=args.rerank_seeds, top_k=args.rerank_top_k, grid=grid,
                                    stage_c_on=args.stage_c_on, outer=outer, resume=args.resume, **study_kw)
        out = {"rel_study": str(Path(args.study_dir) / hpo_rel.REL_STUDY_FILE), "output_kind": res["output_kind"],
               "self_finalist": res["self_study"]["finalist"], "procedure": res["procedure"],
               "candidates_tried": res["self_study"]["candidates_tried"], "finalist": res["self_study"]["finalist"]}
        print(json.dumps(out))
        return trainer.finish(0, force_exit="device.force_exit_on_hang=true" in sets)
    board = hpo.run_study(cfg, objective=objective, resume=args.resume, **study_kw)
    summary = json.loads(board.with_suffix(".json").read_text(encoding="utf-8"))
    best = summary["best_feasible_trial"]
    out = {"leaderboard": str(board), "counts": summary["counts"], "objective": summary["objective"]["name"],
           "best_feasible_trial": None if best is None else {
               "trial": best["trial"], "value": best[summary["objective"]["name"]], "overrides": best["overrides"],
               "label": best["label"]},
           "finalist": None}
    if dense:
        rule = summary.get("one_se_rule")
        out["one_se_rule"] = None if rule is None else {"best_trial": rule["best_trial"], "winner": rule["winner"],
                                                        "candidates": rule["candidates"], "block_days": rule["block_days"]}
        if args.rerank_seeds and best is not None:
            out["finalist"] = hpo.rerank_clean(cfg, rerank_seeds=args.rerank_seeds, top_k=args.rerank_top_k, outer=outer,
                                               **study_kw)["finalist"]
        out["candidates_tried"] = summary.get("candidates_tried")
    print(json.dumps(out))
    return trainer.finish(0 if best is not None else 2, force_exit="device.force_exit_on_hang=true" in sets)


if __name__ == "__main__":
    sys.exit(main())
