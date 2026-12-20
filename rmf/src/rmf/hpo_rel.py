"""The REL hyper-parameter search: the release procedure, not a label.

A LATVORA-1-REL model is trained in two steps -- the SELF base (``rmf.trainer``), then stage C on its FROZEN tensors
(``rmf.relational.train_relational``: the per-market loadings, the support rule and the forward-validated admission
gate).  ``rmf.hpo.run_study`` trains one ``trainer.train`` per cell, so it cannot search that procedure: with the REL
profile's ``train.dedupe_bars=true`` the trainer refuses the network (it reads the xs keys), and without it the trainer
would train the REL network jointly and never run stage C.  ``run_study`` therefore refuses a frozen-base REL config
(``rmf.hpo.REL_REFUSAL``), and this module runs the real procedure::

    run_rel_study(config, *, device, out_dir, folds, seeds, rerank_seeds, ...) -> the record (rel_study.json)

1. SELF base = ``rmf.profiles.self_base_config`` of the REL config (every relational key at the SELF value; the release
   SELF base the REL model is built on).  The SELF search is an ordinary ``sel_dense_forward`` study of it
   (``rmf.hpo.run_study``) in ``out_dir`` -- the same files, resume and integrity checks.
2. Its clean re-rank (``rmf.hpo.rerank_clean``: the top trials, the one-standard-error winner and the release core control,
   new seeds; optionally confirmed on outer windows) freezes the SELF finalist.
3. Stage C, for real: ``rmf.relational.train_relational`` on the frozen clean SELF artifacts of the finalist (every fold x
   re-rank seed; ``stage_c_on="rerank"``: of every re-ranked trial, for the record), once per point of the stage-C grid
   (default: ``train.rel_l2`` over the profile's value and the documented decades, ``profiles.stage_c_values``), with the
   REL config's own support rule and forward gate unchanged.  Files: ``stage_c/<trial>/g<point>/<fold>/s<seed>/``.
4. The grid point is chosen by STAGE C'S OWN evaluation, never by the SELF selection score: per cell the paired
   difference REL - SELF of the stage's report on the dense rows after the training span (``training.json:
   selection.rel_minus_self.block21``; with outer windows: ``relational.score_window`` on the fold's outer window, nothing
   refitted); per fold the seeds are averaged (diff and SE), the folds are combined as independent (``diff = mean_f``,
   ``SE = sqrt(sum_f SE_f^2) / F``); the point with the lowest difference wins, ties go to the earlier point (the profile's
   values come first).  A market that no fold admits keeps a loading of exactly zero, so with nothing admitted every
   point ties at 0 and the profile's value is kept.  The SELF epoch and trial were selected on the same dense selection
   slice (mild optimism, the same for every point) unless outer windows are given.
5. ``rel_study.json``: ``output_kind = "self_hyperparameters_plus_stage_c"`` -- the search outputs SELF hyper-parameters
   (selected by the SELF objective) plus the stage-C point (selected by stage C); NOT a per-trial full-REL objective (no
   trial's score includes stage C; none is offered).  ``procedure`` = the overrides of the full REL procedure with the
   config hashes of both steps; ``trains`` names the two functions that ran.  Never overwritten: a finished record is
   returned when asked again with the same arguments; an interrupted stage C continues (finished cells are reused, an
   unfinished cell -- the stage keeps no checkpoint -- is moved aside and run again).
"""
from __future__ import annotations

import copy
import itertools
import json
import math
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from . import hpo as H
from . import profiles as P
from .config import HASH_NEUTRAL_DEFAULTS, config_hash

REL_STUDY_SCHEMA = "rmf-hpo-rel/v1"
REL_STUDY_FILE = "rel_study.json"
STAGE_C_DIR = "stage_c"
STAGE_C_KEYS = ("net.rel_hidden", "net.rel_layers", "net.rel_loc", "net.rel_loc_bound", "net.rel_loc_own",
                "net.rel_stats",
                "train.rel_hidden_l2", "train.rel_l2", "train.rel_gate_direction", "train.rel_selection_guard")
STAGE_C_ON = ("finalist", "rerank")
CHOICE_RULE = ("stage-C point = the lowest REL - SELF difference of stage C's own evaluation (per cell the stage's paired "
               "difference on the dense rows after the training span, 21-day blocks; seeds averaged per fold, folds "
               "combined as independent); ties: the earlier point of the grid (the profile's values first); a point "
               "without a usable difference is not a candidate")


def check_rel_config(config: Mapping) -> None:
    """A frozen-base REL config (``net.rel="xs"``, ``net.mode="relational"``, ``train.rel_stage="frozen_base"``)."""
    net, tr = config.get("net", {}), config.get("train", {})
    if net.get("rel") != "xs" or net.get("mode") != "relational" or tr.get("rel_stage", "frozen_base") != "frozen_base":
        raise H.HPOError("run_rel_study needs a frozen-base REL config (net.mode='relational', net.rel='xs', "
                         f"train.rel_stage='frozen_base'); got mode {net.get('mode')!r}, rel {net.get('rel')!r}, "
                         f"rel_stage {tr.get('rel_stage')!r}")


def self_base_study_config(config: Mapping, fold: H.FoldSplit) -> dict:
    """The SELF study config of a REL study config: ``profiles.self_base_config`` (the ``hpo`` section is kept, the
    split is the study's per-fold business and is dropped again)."""
    tmp = copy.deepcopy(dict(config))
    tmp["split"] = fold.split()
    base = P.self_base_config(tmp)
    base.pop("split", None)
    return base


def stage_c_grid(config: Mapping, grid: Mapping | None = None) -> list[dict]:
    """The stage-C points: the product of ``grid`` (``{stage-C key: [values]}``; keys of :data:`STAGE_C_KEYS`) in sorted
    key order, the first point = the first value of every list.  Default: ``train.rel_l2`` over
    ``profiles.stage_c_values`` (the config's value first, then the documented decades)."""
    if grid is None:
        grid = {"train.rel_l2": P.stage_c_values("train.rel_l2", float(config["train"]["rel_l2"]))}
    if not isinstance(grid, Mapping) or not grid:
        raise H.HPOError("the stage-C grid must be a non-empty mapping {stage-C key: [values]}")
    for k, vals in grid.items():
        if k not in STAGE_C_KEYS:
            raise H.HPOError(f"stage-C grid: {k!r} is not a stage-C key {STAGE_C_KEYS}")
        enc = [json.dumps(v, sort_keys=True) for v in (vals or [])]
        if not enc or len(set(enc)) != len(enc):
            raise H.HPOError(f"stage-C grid: {k} needs a non-empty list of distinct values")
    keys = sorted(grid)
    points = [dict(zip(keys, combo)) for combo in itertools.product(*(list(grid[k]) for k in keys))]
    # Fail BEFORE launching SELF training for logically inconsistent factor combinations.
    # Silently dropping points would make the HPO budget and chosen configuration misleading.
    for point in points:
        loc = point.get("net.rel_loc", config.get("net", {}).get("rel_loc", False))
        own = point.get("net.rel_loc_own", config.get("net", {}).get("rel_loc_own", False))
        direction = point.get("train.rel_gate_direction",
                              config.get("train", {}).get("rel_gate_direction", "off"))
        forward = config.get("train", {}).get("rel_forward_gate", False)
        if own and not loc:
            raise H.HPOError(f"invalid Stage-C point {point}: net.rel_loc_own requires net.rel_loc=true")
        if direction != "off" and (not loc or not forward):
            raise H.HPOError(f"invalid Stage-C point {point}: direction gate requires REL location and forward gate")
    return points


def _combine(cells: Sequence[Mapping], fold_names: Sequence[str]) -> dict:
    """Per fold the seeds' mean diff / SE, the folds as independent samples (:data:`CHOICE_RULE`)."""
    per = {}
    for f in fold_names:
        cs = [c for c in cells if c["fold"] == f]
        d = [c["diff"] for c in cs]
        s = [c["se"] for c in cs]
        per[f] = {"diff": float(np.mean(d)) if cs and all(x is not None for x in d) else None,
                  "se": float(np.mean(s)) if cs and all(x is not None for x in s) else None, "seeds": len(cs)}
    if not per or any(v["diff"] is None for v in per.values()):
        return {"diff": None, "se": None, "folds": per}
    diff = float(np.mean([v["diff"] for v in per.values()]))
    ses = [v["se"] for v in per.values()]
    se = math.sqrt(sum(x * x for x in ses)) / len(ses) if all(x is not None for x in ses) else None
    return {"diff": diff, "se": se, "folds": per}


def stage_quality(point: Mapping, se_mult: float = 1.96) -> dict:
    """Exploratory improvement evidence, NEVER an independent promotion gate.

    The stage-C grid chooses on its own evaluation rows, so a favourable paired difference
    (even with a nominal 1.96*SE bound) is only a candidate; multiple trial selection, seed
    variability and overlapping horizon labels require new untouched forward confirmation.
    """
    diff, se = point.get("diff"), point.get("se")
    if diff is None or not math.isfinite(float(diff)):
        status = "no_usable_comparison"
        bound = None
    elif diff >= 0:
        status = "no_mean_gain_vs_self"
        bound = None if se is None or not math.isfinite(float(se)) else float(diff) + se_mult * float(se)
    elif se is None or not math.isfinite(float(se)) or se <= 0:
        status = "mean_gain_without_usable_uncertainty"
        bound = None
    else:
        bound = float(diff) + float(se_mult) * float(se)
        status = "candidate_gain_needs_independent_test" if bound < 0 else "gain_not_statistically_resolved"
    return {"status": status, "diff_rel_minus_self": diff, "se": se, "se_mult": float(se_mult),
            "exploratory_upper_bound": bound, "independent_confirmation": False, "production_proven": False}


def choose_point(points: Sequence[Mapping]) -> int | None:
    """Index of the winning stage-C point (:data:`CHOICE_RULE`); None when no point has a usable difference."""
    cand = [(p["diff"], i) for i, p in enumerate(points) if p.get("diff") is not None and math.isfinite(p["diff"])]
    return min(cand)[1] if cand else None


def _input_versions(config: Mapping, cutoff: int) -> dict:
    """Hash the visible store contents through the last scoring boundary."""
    from . import features as F, trainer as T
    from .bartable import StoreDir
    from .policy import SealPolicy

    policy = SealPolicy.from_config(config)
    panel = config["panels"][0]
    feat = F.FeatureConfig.from_config(config)
    paths = {"primary": Path(panel["path"])}
    if feat.ladder:
        for src in panel.get("sources") or ():
            if src["path"] is not None:
                paths[f"ladder:{src['bar_seconds']}"] = F.resolve_source_store(src["path"])
    if feat.rv_store:
        paths["rv"] = F.resolve_rv_store(feat.rv_store)
    versions = {}
    for role, path in paths.items():
        T.check_store_seal(path, cutoff, allow_sealed=not policy.enforced, seal_policy=policy)
        versions[role] = StoreDir(path, cutoff).data_version
    if feat.funding_table:
        from .artifact import file_sha256

        versions["funding"] = file_sha256(F.resolve_funding_table(feat.funding_table))
    return versions


def _prepare_dir(run_dir: Path, chash: str, parent_id: str, study_fingerprint: str):
    """reuse a finished stage-C cell / move an unfinished one aside (the stage keeps no checkpoint) / start fresh."""
    tj = run_dir / "training.json"
    if tj.exists():
        from .artifact import load_artifact

        rep = json.loads(tj.read_text(encoding="utf-8"))
        if (rep.get("config_hash") != chash or rep.get("parent_model_id") != parent_id
                or (rep.get("meta") or {}).get("study_fingerprint") != study_fingerprint
                or not (run_dir / "model.rmf").is_file()):
            raise H.HPOIntegrityError(f"{run_dir} holds a stage C without matching config, parent, inputs or artifact")
        artifact = load_artifact(run_dir / "model.rmf")
        if artifact.model_id != rep.get("model_id") or artifact.parent_model_id != parent_id:
            raise H.HPOIntegrityError(f"{run_dir} holds a stage C artifact that does not match its report")
        return rep
    if run_dir.exists() and any(run_dir.iterdir()):
        aside = run_dir.with_name(run_dir.name + f".incomplete-{int(time.time())}")
        n = 0
        while aside.exists():
            n += 1
            aside = run_dir.with_name(run_dir.name + f".incomplete-{int(time.time())}-{n}")
        shutil.move(str(run_dir), str(aside))
    return None


def _markets(rep: Mapping) -> dict:
    """The markets of a stage-C report: fitted in the final fit (supported and, with the gate, admitted), rejected by the
    forward gate (supported, not admitted) and every market whose loading stayed exactly zero."""
    groups = (rep.get("relational") or {}).get("groups") or {}
    return {"fitted": sorted(g for g, m in groups.items() if m.get("trained")),
            "gate_rejected": sorted(g for g, m in groups.items() if m.get("supported") and m.get("admitted") is False),
            "zero_loading": sorted(g for g, m in groups.items() if not m.get("trained"))}


def run_rel_study(config: Mapping, *, device: str, out_dir, folds: Sequence[H.FoldSplit | Mapping],
                  seeds: Sequence[int], rerank_seeds: Sequence[int], top_k: int = H.RERANK_TOP_K,
                  grid: Mapping | None = None, stage_c_on: str = "finalist", outer: Mapping | None = None,
                  n_trials: int | None = None, study_seed: int = 0, weights=None, trials_path=None,
                  meta: Mapping | None = None, enqueue: Sequence[Mapping] | None = None,
                  pruner_startup_trials: int | None = None, pruner_warmup_steps: int | None = None,
                  train_fn: Callable | None = None, rel_fn: Callable | None = None, constraints: Mapping | None = None,
                  inactive: Sequence[Mapping] | None = None, block_days: int | None = None, se_mult: float = 1.0,
                  resume: bool = False, controls=None) -> dict:
    """Run (or continue) the REL search (module docstring) and return the record written to ``rel_study.json``.

    ``config``: the merged REL config with ``hpo.space`` (the SELF keys searched; ``profiles.hpo_space("REL", ...)``),
    ``panels`` (one) and no ``split``.  ``folds`` / ``seeds`` / ``n_trials`` / ``study_seed`` / ``weights`` / ``enqueue``
    / ``pruner_*`` / ``constraints`` / ``inactive`` / ``block_days`` / ``se_mult`` / ``resume``: the SELF study's
    (``rmf.hpo.run_study``, objective ``sel_dense_forward``).  ``rerank_seeds`` / ``top_k`` / ``outer``: its clean
    re-rank (``rmf.hpo.rerank_clean``).  ``grid``: the stage-C points (:func:`stage_c_grid`).  ``stage_c_on``:
    ``"finalist"`` (default: the SELF finalist only -- the procedure's output depends on nothing else) or ``"rerank"``
    (every re-ranked trial, reported for the record).  ``train_fn``: replacement for ``trainer.train`` (as in
    ``run_study``); ``rel_fn``: replacement for ``relational.train_relational`` with its call signature."""
    from . import relational
    from .artifact import load_artifact
    from .trainer import iso_to_ns

    check_rel_config(config)
    fold_list = [f if isinstance(f, H.FoldSplit) else H.FoldSplit.from_mapping(f["name"], f) for f in folds]
    if not fold_list:
        raise H.HPOError("no folds")
    if stage_c_on not in STAGE_C_ON:
        raise H.HPOError(f"stage_c_on must be one of {STAGE_C_ON}, got {stage_c_on!r}")
    points = stage_c_grid(config, grid)
    rel_fn = rel_fn if rel_fn is not None else relational.train_relational
    out = Path(out_dir)
    self_cfg = self_base_study_config(config, fold_list[0])
    self_folds = fold_list
    holdout = relational.holdout_fraction(config["train"])
    if holdout:
        self_folds = []
        for fold in fold_list:
            cfg = {**config, "split": fold.split()}
            inner = relational.holdout_self_config(cfg, cfg)
            self_folds.append(H.FoldSplit.from_mapping(fold.name, {**inner["split"], "sealed": fold.sealed}))
    runner = H._Runner(self_cfg, device=device, out_dir=out, folds=self_folds, seeds=list(seeds), n_trials=n_trials,
                       study_seed=study_seed, weights=weights, trials_path=trials_path, meta=meta, enqueue=enqueue,
                       pruner_startup_trials=pruner_startup_trials, pruner_warmup_steps=pruner_warmup_steps,
                       train_fn=train_fn, constraints=constraints, inactive=inactive, block_days=block_days,
                       se_mult=se_mult, objective=H.OBJECTIVE_DENSE, resume=resume)
    data_end = max(iso_to_ns(f.validation_end) for f in fold_list)
    if outer is not None:
        windows = runner._outer_windows(outer)
        for fold in fold_list:
            if windows[fold.name][0] < iso_to_ns(fold.validation_end):
                raise H.HPOError(f"outer window of {fold.name} starts before the REL selection end")
        data_end = max(data_end, *(end for _, end in windows.values()))
    runner.identity["rel_inputs"] = _input_versions(config, data_end)
    runner.fingerprint = H._sha(runner.identity)
    rec_path = out / REL_STUDY_FILE
    identity = {"rel_config_hash": config_hash(H._train_base(config)),
                "self_config_hash": config_hash(H._train_base(self_cfg)), "grid": points, "stage_c_on": stage_c_on, "rerank_seeds": [int(s) for s in rerank_seeds],
                "self_study": runner.fingerprint, "folds": [asdict(f) for f in fold_list], "n_trials": runner.n_target,
                "top_k": int(top_k), "outer": None if outer is None else {k: list(v) for k, v in sorted(outer.items())}}
    fingerprint = H._sha(identity)
    if rec_path.exists():
        old = json.loads(rec_path.read_text(encoding="utf-8"))
        if old.get("fingerprint") == fingerprint:
            return old
        raise FileExistsError(f"{rec_path} exists for other arguments (a REL study record is never overwritten)")
    # ---- 1. + 2. the SELF search on the SELF base and its clean re-rank ------------------------------------------------
    with H.CTL.session(controls):
        board = runner.run()
        rr = runner.rerank(rerank_seeds, top_k, None if holdout else outer)
    fin_n = int(rr["finalist"]["trial"])
    targets = [t for t in rr["trials"] if stage_c_on == "rerank" or int(t["trial"]) == fin_n]
    by_fold = {f.name: f for f in fold_list}
    wts = runner.wts
    windows = None if outer is None else {k: tuple(v) for k, v in outer.items()}
    # ---- 3. + 4. stage C, for real, on the frozen clean SELF artifacts ---------------------------------------------------
    stage = {}
    ctl = {} if controls is None else {"controls": controls}
    for t in targets:
        n = int(t["trial"])
        tag = H.CONTROL_DIR if n == H.CONTROL_TRIAL else f"trial_{n}"
        pts = []
        for gi, point in enumerate(points):
            cells = []
            for c in t["cells"]:
                fold = by_fold[c["fold"]]
                rel_cfg = H.cell_config(config, {**t["overrides"], **point}, fold=fold, seed=int(c["seed"]),
                                        device=device)
                parent_dir = out / c["run_dir"]
                base_cfg = relational.holdout_self_config(P.self_base_config(rel_cfg), rel_cfg)
                if config_hash(base_cfg) != c["config_hash"]:
                    raise H.HPOIntegrityError(f"stage C of trial {n} {c['key']}: the SELF base of the REL config is not "
                                              "the config the frozen SELF artifact was trained with")
                rdir = out / STAGE_C_DIR / tag / f"g{gi}" / fold.name / f"s{int(c['seed'])}"
                chash = config_hash(rel_cfg)
                parent_id = load_artifact(parent_dir / "model.rmf").model_id
                if parent_id != c["model_id"]:
                    raise H.HPOIntegrityError(f"{parent_dir} no longer holds the reranked SELF model")
                rep = _prepare_dir(rdir, chash, parent_id, fingerprint)
                if rep is None:
                    rep = rel_fn(parent_dir / "model.rmf", rel_cfg, rdir, device=device, weights=wts,
                                 meta={**dict(meta or {}), "fold": fold.name, "study": out.name, "trial": n,
                                       "kind": "stage_c", "stage_c_point": gi, "study_fingerprint": fingerprint}, **ctl)
                if rep.get("stage") != "frozen_base" or rep.get("kind") != "relational_head":
                    raise H.HPOIntegrityError(f"stage C of trial {n} {c['key']} did not run the frozen-base stage")
                if windows is None:
                    st = rep["selection"]["rel_minus_self"]["block21"]
                    evaluation = "selection"
                else:
                    a, b = windows[fold.name]
                    st = relational.score_window(rdir, parent_dir, a, b, device=device, weights=wts,
                                                 block_days=21)["rel_minus_self"]["block"]
                    evaluation = "outer"
                cells.append({"fold": fold.name, "seed": int(c["seed"]), "key": c["key"],
                              "run_dir": rdir.relative_to(out).as_posix(), "config_hash": chash,
                              "self_run_dir": c["run_dir"], "self_config_hash": c["config_hash"],
                              "model_id": rep.get("model_id"), "parent_model_id": rep.get("parent_model_id"),
                              "evaluation": evaluation, "diff": st.get("diff"), "se": st.get("se"),
                              "rel_score": (rep["selection"].get("rel") or {}).get("score"),
                              "self_score": (rep["selection"].get("self") or {}).get("score"), **_markets(rep)})
            comb = _combine(cells, [f.name for f in fold_list])
            pts.append({"point": point, "diff": comb["diff"], "se": comb["se"], "folds": comb["folds"], "cells": cells})
        win = choose_point(pts)
        stage[str(n)] = {"trial": n, "points": pts, "chosen": win,
                         "chosen_point": None if win is None else pts[win]["point"],
                         "quality": stage_quality(pts[win]) if win is not None else stage_quality({})}
    # ---- 5. the record -----------------------------------------------------------------------------------------------
    fin = stage[str(fin_n)]
    chosen = fin["chosen"] if fin["chosen"] is not None else 0
    point = points[chosen]
    rel_overrides = {**rr["finalist"]["overrides"], **point}
    summary = json.loads(board.with_suffix(".json").read_text(encoding="utf-8"))
    record = {
        "schema": REL_STUDY_SCHEMA, "kind": "rel_study", "study": out.name, "fingerprint": fingerprint,
        "identity": identity, "created": H._now(),
        "output_kind": P.HPO_OUTPUT_REL,
        "statement": ("the search outputs SELF hyper-parameters (selected by the SELF objective on the SELF base: "
                      "sel_dense_forward, one-standard-error rule, clean re-rank) plus the stage-C point (selected by "
                      "stage C's own evaluation); it is NOT a per-trial full-REL objective: no trial's score includes "
                      "stage C"),
        "trains": {"self": "rmf.trainer.train of profiles.self_base_config(REL config) (the SELF study and its clean "
                           "re-rank in this directory)",
                   "rel": "rmf.relational.train_relational (frozen SELF tensors, the REL config's support rule and "
                          f"forward gate) in {STAGE_C_DIR}/"},
        "self_study": {"leaderboard": str(board.name), "candidates_tried": summary.get("candidates_tried"),
                       "rerank": H.RERANK_FILE, "finalist": rr["finalist"], "confirmation": rr.get("confirmation")},
        "stage_c": {"function": "rmf.relational.train_relational", "rule": CHOICE_RULE, "grid": points,
                    "selection_quality": fin["quality"],
                    "deployment_advice": ("REL candidate; independent future/untouched confirmation is mandatory"
                                          if fin["quality"]["status"] == "candidate_gain_needs_independent_test"
                                          else "do not promote REL solely from this study; keep SELF as baseline"),
                    "on": stage_c_on, "evaluation": "selection" if windows is None else "outer",
                    "self_checkpoint_before_admission": bool(holdout),
                    "evaluation_role": "grid_selection",
                    "fixed": {k: config["train"].get(k.split(".", 1)[1], HASH_NEUTRAL_DEFAULTS.get(k)) for k in
                              ("train.rel_stage", "train.rel_min_group_rows", "train.rel_forward_gate",
                               "train.rel_gate_direction",
                               "train.rel_gate_blocks", "train.rel_gate_se_mult", "train.rel_gate_block_days")},
                    "trials": stage},
        "procedure": {"self_overrides": rr["finalist"]["overrides"], "stage_c": point, "rel_overrides": rel_overrides,
                      "stage_c_chosen_by": "stage_c" if fin["chosen"] is not None else "default (no usable difference)",
                      "self_config_hash": H.trial_config_hash(self_cfg, rr["finalist"]["overrides"]),
                      "rel_config_hash": H.trial_config_hash(config, rel_overrides),
                      "self_base": "rmf.profiles.self_base_config"},
    }
    H._atomic_json(rec_path, record)
    return json.loads(rec_path.read_text(encoding="utf-8"))
