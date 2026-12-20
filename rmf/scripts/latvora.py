#!/usr/bin/env python
"""latvora.py - command line of the LATVORA-1 facade (``rmf/src/rmf/latvora.py``).

    python rmf/scripts/latvora.py <command> --help

    train          train LATVORA-1-SELF or LATVORA-1-REL for one bar size from its release profile
    resume         continue an interrupted train
    relational     the relational stage alone, on an existing SELF run (writes the REL artifact)
    fine-tune      more training of a finished model on its own data
    update         incremental update of a finished model with new data (the old model is never changed)
    predict        forecasts of one model (optionally recorded in a forecast ledger)
    bundle         write a bundle manifest (one member per bar size)
    predict-bundle pooled multi-resolution forecasts of a bundle
    inspect        what a model file, a bundle manifest or a run directory is
    profile        the release key set of one member and why each element is on
    hpo-space      the release search space and the keys that may not be searched
    plan           a size -> explicit config keys, with the real parameter counts of the network built from them
    register       register a model / bundle as a candidate
    promote        make a registered candidate the champion of its slot (explicit: actor and reason)
    rollback       move the champion pointer back to an earlier entry
    settle         settle the due forecasts of a ledger against the realised bars
    monitor        drift report of one model from the ledger (changes nothing)
    feedback       sigma recalibration of a model from its own settled forecasts (a child only if it helps)
    fine-tune-space  the published fine-tune search space (continuing from a base)
    min-history    the minimum history a fit and a prediction need (profile, config or artifact)
    validate-store check a store against the input contract latvora-bars/v1
    evidence       what the package declares about its evidence (no use ceiling)

Sizes (opt-in; the default is the measured core): ``--size core | w<N> | <count>`` (``w1024`` = a scale MLP of 1024
hidden units; a count such as ``1m``, ``2.5m``, ``10m``, ``750000``), ``--policy width | balanced`` (how a size is spent),
``--rel-size none | default | w<N> | <count>`` (REL: the relational hidden term) on ``train`` / ``profile`` / ``hpo-space``
/ ``plan``.  A size is turned into explicit config keys before anything runs; no gain from size is measured.

Every command prints ONE JSON report as its last output line (``--json <new file>`` also writes it, indented).  Exit code
0 = done, 2 = the request could not be carried out (the report is ``{"error": ..., "type": ...}``).  Nothing is ever
overwritten, promoted or deleted implicitly.  Works without installing the package (adds ``rmf/src`` to the path).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rmf import latvora as L  # noqa: E402
from rmf import profiles as P  # noqa: E402
from rmf.config import parse_override  # noqa: E402


def _sets(items) -> dict:
    return dict(parse_override(t) for t in items or ())


def _pairs(items, what: str) -> dict:
    out = {}
    for t in items or ():
        k, sep, v = str(t).partition("=")
        if not sep or not v:
            raise ValueError(f"{what} must look like <bar_seconds>=<store directory>, got {t!r}")
        out[float(k)] = v
    return out


def _universe(path, panel: str) -> dict:
    """Stream lists of a universe JSON: ``{"streams": [...]}`` / ``{"target_streams", "context_streams",
    "exclude_streams"}`` / a plain list / the same under the panel's name."""
    if path is None:
        return {}
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(obj, list):
        obj = {"streams": obj}
    if isinstance(obj.get(panel), (dict, list)):
        obj = obj[panel] if isinstance(obj[panel], dict) else {"streams": obj[panel]}
    streams = obj.get("streams") or obj.get("stream_ids")
    out = {"target_streams": obj.get("target_streams", streams), "context_streams": obj.get("context_streams", streams),
           "exclude_streams": obj.get("exclude_streams", [])}       # the panel entry scripts/grid.py builds (same config hash)
    return {k: v for k, v in out.items() if v is not None}


def _query(text: str) -> list:
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) not in (2, 3):
        raise ValueError(f"--query must look like d,h or d,h,threshold_bps, got {text!r}")
    return [int(parts[0]), int(parts[1])] + ([float(parts[2])] if len(parts) == 3 else [])


def _time(text):
    return None if text in (None, "now") else text


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="latvora", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def cmd(name, text):
        p = sub.add_parser(name, help=text, description=text, formatter_class=argparse.RawDescriptionHelpFormatter)
        p.add_argument("--json", default=None, help="also write the report to this NEW file (indented)")
        return p

    def dev(p):
        p.add_argument("--device", required=True, choices=["cpu", "cuda", "directml"],
                       help="explicit device; a device that is not there is an error, never a silent fall-back")
        p.add_argument("--cpu-threads", type=int, default=None, metavar="N",
                       help="opt-in PyTorch CPU intra-op threads (1..CPU count); no model/config/seed change. "
                            "Benchmark on your own dataset; CUDA/DirectML do not accept this flag.")

    def sizes(p, rel=True):
        p.add_argument("--size", default=None,
                       help="core (default: the measured small core) | w<N> (scale MLP of N hidden units, e.g. w1024) | a "
                            "target parameter count of the shared core (1m, 2.5m, 10m, 750000; no upper bound)")
        p.add_argument("--policy", default=None, choices=["width", "balanced"],
                       help="how a size is spent: width (default; the scale MLP's width) | balanced (a scale encoder over "
                            "the target's window)")
        if rel:
            p.add_argument("--rel-size", default=None,
                           help="REL only: the relational hidden term -- none (default) | default | w<N> | a parameter "
                                "count")

    p = cmd("train", "Train one Full Hybrid member of LATVORA-1-SELF or LATVORA-1-REL. REL trains jointly in out/rel.")
    p.add_argument("--variant", required=True, choices=["SELF", "REL", "self", "rel"])
    p.add_argument("--bar-seconds", required=True, type=float, help="bar size of the member (any value > 0)")
    p.add_argument("--store", required=True, help="store directory of the panel's bars")
    p.add_argument("--panel", default=None, help="panel name (default: LATVORA-<bar seconds>)")
    p.add_argument("--universe", default=None, help="universe JSON (stream lists); default: every stream of the store")
    p.add_argument("--train-start", required=True, help="tz-aware ISO-8601")
    p.add_argument("--train-end", required=True)
    p.add_argument("--validation-start", default=None, help="default: --train-end")
    p.add_argument("--validation-end", required=True, help="nothing at or after this time is read")
    p.add_argument("--out", required=True, help="new run directory")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--seeds", default=None,
                   help="comma-separated seeds or 'all' (11,23,47) to run sequentially or in parallel into <out>/s<seed>")
    p.add_argument("--parallel", type=int, default=1,
                   help="number of --seeds workers to run in parallel (default: 1 = sequential)")
    p.add_argument("--external", action="store_true",
                   help="integrating-application profile: no research seal, artifact v2, range scope (the artifact is "
                        "marked research_evidence=false)")
    p.add_argument("--source", action="append", default=[], metavar="BAR_SECONDS=STORE_DIR",
                   help="a finer store of the same instruments (repeatable); bound by path (feature.rv_store) or, with "
                        "--external, by role (feature.ladder)")
    p.add_argument("--init-from", default=None,
                   help="warm-start model from an existing parent artifact or run directory (resolution transfer)")
    p.add_argument("--set", action="append", default=[], dest="sets", help="config override a.b=v applied last")
    p.add_argument("--preset", choices=(P.FULL_HYBRID_PRESET,), help=argparse.SUPPRESS)
    p.add_argument("--weights", default=None, help="PROTOCOL §8 weight table (default: the panel's, else equal primary)")
    dev(p)

    p = cmd("resume", "Continue an interrupted train in its run directory.")
    p.add_argument("--out", required=True)
    dev(p)

    p = cmd("relational", "Fit the relational stage on an existing SELF run and write the REL artifact.")
    p.add_argument("--self", dest="self_artifact", required=True, help="SELF model.rmf or run directory")
    p.add_argument("--out", required=True, help="new directory")
    p.add_argument("--config", default=None, help="merged config of the SELF run (default: its config.json)")
    p.add_argument("--set", action="append", default=[], dest="sets")
    p.add_argument("--weights", default=None)
    p.add_argument("--rel-size", default=None,
                   help="also fit the relational hidden term: none (default) | default | w<N> | a parameter count")
    p.add_argument("--seeds", default=None,
                   help="comma-separated seeds or 'all' (11,23,47) mapped to <self>/s<seed> -> <out>/s<seed>")
    p.add_argument("--parallel", type=int, default=1,
                   help="number of --seeds workers to run in parallel (default: 1 = sequential)")
    dev(p)

    p = cmd("fine-tune", "More training of a finished model on its own spans (a child is written only if it beats the parent).")
    p.add_argument("--parent", required=True, help="model.rmf or run directory")
    p.add_argument("--out", required=True)
    p.add_argument("--what-is-new", required=True, help="one sentence for the record")
    p.add_argument("--trainable", default="all", choices=["all", "core", "rel"])
    p.add_argument("--config", default=None)
    p.add_argument("--store", default=None, help="store directory (default: the parent run's)")
    p.add_argument("--set", action="append", default=[], dest="sets", help="e.g. update.epochs=3, update.lr=0.0003")
    p.add_argument("--resume", action="store_true")
    dev(p)

    p = cmd("update", "Incremental update with new data: warm start, replay, gate; the parent file is never changed.")
    p.add_argument("--parent", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--new-start", required=True, help="start of the new period (>= the parent's training end)")
    p.add_argument("--new-end", required=True)
    p.add_argument("--old-eval-start", required=True, help="old block scored before / after (e.g. the parent's selection span)")
    p.add_argument("--old-eval-end", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--store", default=None, help="store directory that holds the new bars (default: the parent run's)")
    p.add_argument("--set", action="append", default=[], dest="sets", help="e.g. update.gate=se, update.epochs=5")
    p.add_argument("--resume", action="store_true")
    dev(p)

    p = cmd("predict", "Forecasts of one model: one row per target x query, each with a status (numbers only when OK).")
    p.add_argument("--artifact", required=True, nargs="+", help="model.rmf (several = seed ensemble)")
    p.add_argument("--store", required=True)
    p.add_argument("--targets", required=True, nargs="+", help="stream ids (<instrument>@<bar seconds>)")
    p.add_argument("--context", nargs="*", default=None, help="context stream ids (default: every admitted stream)")
    p.add_argument("--no-context", action="store_true", help="no context streams")
    p.add_argument("--asof", required=True, help="information cut (tz-aware ISO-8601)")
    p.add_argument("--issued-at", default=None, help="default: now (a live forecast)")
    p.add_argument("--query", action="append", required=True, help="d,h or d,h,threshold_bps (repeatable)")
    p.add_argument("--source", action="append", default=[], metavar="BAR_SECONDS=STORE_DIR")
    p.add_argument("--ledger", default=None, help="forecast ledger file: the OK rows are recorded (append-only)")
    p.add_argument("--no-distribution", action="store_true")
    dev(p)

    p = cmd("bundle", "Write a bundle manifest: one member per bar size.")
    p.add_argument("--members", required=True, nargs="+", help="model.rmf per member (seeds of one member joined by ',')")
    p.add_argument("--out", required=True, help="new manifest file")
    p.add_argument("--variant", default=None)

    p = cmd("predict-bundle", "Pooled multi-resolution forecasts: one row per target x horizon.")
    p.add_argument("--bundle", required=True)
    p.add_argument("--data", action="append", required=True, metavar="BAR_SECONDS=STORE_DIR", help="one per member")
    p.add_argument("--targets", required=True, nargs="+", help="instrument ids")
    p.add_argument("--asof", required=True)
    p.add_argument("--issued-at", default=None)
    p.add_argument("--horizon-seconds", required=True, nargs="+", type=float)
    p.add_argument("--delay-seconds", type=float, default=0.0)
    p.add_argument("--source", action="append", default=[], metavar="BAR_SECONDS=STORE_DIR",
                   help="a finer store of the ladder members (repeatable)")
    p.add_argument("--ledger", default=None)
    p.add_argument("--no-distribution", action="store_true")
    dev(p)

    p = cmd("inspect", "Describe a model.rmf, a bundle manifest or a run directory (integrity is verified).")
    p.add_argument("path")

    p = cmd("profile", "The effective preset keys of one member. The fresh default is Full Hybrid.")
    p.add_argument("--variant", required=True, choices=["SELF", "REL", "self", "rel"])
    p.add_argument("--bar-seconds", required=True, type=float)
    p.add_argument("--external", action="store_true")
    p.add_argument("--source", action="append", default=[], metavar="BAR_SECONDS=STORE_DIR")
    p.add_argument("--preset", choices=P.PRESETS)
    sizes(p)

    p = cmd("hpo-space", "The release search space (capacity dial included) and the non-searchable keys with reasons.")
    p.add_argument("--variant", required=True, choices=["SELF", "REL", "self", "rel"])
    p.add_argument("--bar-seconds", required=True, type=float)
    p.add_argument("--preset", choices=("core", P.FULL_HYBRID_PRESET))
    sizes(p)

    p = cmd("plan", "A size -> explicit config keys (the plan, its policy and reasons) and the REAL parameter counts of the\n"
                    "network built from those keys: total, per block and part, for REL per training stage.\n"
                    "Nothing is trained and nothing is written; the network is built on the CPU to be counted.")
    p.add_argument("--variant", required=True, choices=["SELF", "REL", "self", "rel"])
    p.add_argument("--bar-seconds", required=True, type=float)
    sizes(p)
    p.add_argument("--preset", choices=P.PRESETS)
    p.add_argument("--external", action="store_true")
    p.add_argument("--source", action="append", default=[], metavar="BAR_SECONDS=STORE_DIR",
                   help="a finer store bound to the member (it adds query-scalar columns, hence parameters)")
    p.add_argument("--n-groups", type=int, default=None,
                   help="market vocabulary size of the data (markets + 1 for UNKNOWN); default: the nominal 4")
    p.add_argument("--no-build", action="store_true", help="skip building the network; closed-form counts are available for pooled heads")

    p = cmd("register", "Register a model.rmf / bundle manifest as a CANDIDATE (never promoted here).")
    p.add_argument("--registry", required=True, help="registry directory")
    p.add_argument("--path", required=True)
    p.add_argument("--variant", default=None)
    p.add_argument("--actor", default=None)
    p.add_argument("--note", default=None)

    for name, text in (("promote", "Make a registered candidate the champion of its (variant, bar size) slot."),
                       ("rollback", "Move the champion pointer back to an entry registered before the current champion.")):
        p = cmd(name, text)
        p.add_argument("--registry", required=True)
        p.add_argument("--model-id", required=True)
        p.add_argument("--actor", required=True)
        p.add_argument("--reason", required=True)

    p = cmd("settle", "Settle every due forecast of a ledger against the realised bars of a store.")
    p.add_argument("--ledger", required=True)
    p.add_argument("--store", required=True)

    p = cmd("monitor", "Drift report of one model / bundle id from the ledger's settled rows (the ledger is only read).")
    p.add_argument("--ledger", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--asof", default="now")
    p.add_argument("--evidence", default="live", choices=["live", "live_unverified", "retrospective"])
    p.add_argument("--artifact", default=None, help="model.rmf whose label span rule is applied")

    p = cmd("feedback", "Re-fit the sigma multipliers of a model from the realised outcomes of its own forecasts in the\n"
                        "ledger; a NEW child artifact is written only if a cell improves forward in time.")
    p.add_argument("--parent", required=True, help="model.rmf or run directory")
    p.add_argument("--ledger", required=True)
    p.add_argument("--out", required=True, help="path of the child artifact (must not exist)")
    p.add_argument("--asof", default="now", help="information cut (tz-aware ISO-8601; default: the ledger clock)")
    p.add_argument("--evidence", default="live", choices=["live", "live_unverified", "retrospective"])
    p.add_argument("--metric", default="scrps", choices=["scrps", "nll"])
    p.add_argument("--min-rows", type=int, default=None)
    p.add_argument("--min-blocks", type=int, default=None)
    p.add_argument("--full-blocks", type=int, default=None)
    p.add_argument("--forward-blocks", type=int, default=None)
    p.add_argument("--min-gain", type=float, default=0.0)

    p = cmd("fine-tune-space", "The published fine-tune search space: searchable keys with bounds and reasons, the\n"
                               "accepted fixed keys, what the base fixes, and the integration declaration.")
    p.add_argument("--variant", required=True, choices=["SELF", "REL", "self", "rel"])
    p.add_argument("--bar-seconds", required=True, type=float)
    sizes(p)

    p = cmd("min-history", "The minimum bars per target a fit and a prediction need, derived from the config.")
    p.add_argument("--variant", default=None, choices=["SELF", "REL", "self", "rel"])
    p.add_argument("--bar-seconds", default=None, type=float)
    p.add_argument("--config", default=None, help="a merged config JSON instead of a profile")
    p.add_argument("--artifact", default=None, help="a model.rmf / run directory instead of a profile")
    p.add_argument("--preset", choices=P.PRESETS, help="preset when deriving history from the fresh configuration")
    sizes(p)

    p = cmd("validate-store", "Check every stream of a store against latvora-bars/v1 (nothing is changed).")
    p.add_argument("--store", required=True)
    p.add_argument("--variant", default="SELF", choices=["SELF", "REL", "self", "rel"])
    p.add_argument("--need", default=None, choices=["fit", "predict"], help="also check the minimum history")
    p.add_argument("--preset", choices=P.PRESETS, help="preset for the minimum-history check")

    cmd("evidence", "What the package declares about its evidence: no weights shipped, pretraining NONE, what was\n"
                    "measured and what was not.  The use ceiling is the integrating application's decision.")
    return ap


DEFAULT_SEEDS = (11, 23, 47)


def _parse_seeds(raw: str) -> list[int]:
    text = str(raw).strip()
    if text.lower() == "all":
        return list(DEFAULT_SEEDS)
    seeds: list[int] = []
    for part in text.split(","):
        p = part.strip()
        if not p:
            continue
        val = int(p)
        if val in seeds:
            raise ValueError(f"duplicate seed {val} in --seeds")
        seeds.append(val)
    if not seeds:
        raise ValueError("--seeds must list at least one integer seed or 'all'")
    return seeds


def _validate_multi_seed(a) -> list[int] | None:
    par = getattr(a, "parallel", 1)
    if par is None or int(par) < 1:
        raise ValueError(f"--parallel must be >= 1, got {par}")
    raw_seeds = getattr(a, "seeds", None)
    if raw_seeds is None:
        if int(par) > 1:
            raise ValueError("--parallel > 1 requires --seeds")
        return None
    return _parse_seeds(raw_seeds)


def _child_thread_budget(a, workers: int) -> tuple[int | None, dict[str, str]]:
    """Compute per-worker PyTorch CPU threads and BLAS env vars without silently altering CPU opt-in."""
    cores = os.cpu_count() or 1
    env = dict(os.environ)
    env["LATROVA_XS_THREADS"] = str(max(1, min(16, cores // max(1, workers))))
    req = getattr(a, "cpu_threads", None)
    if getattr(a, "device", None) == "cpu":
        if req is not None:
            per = max(1, int(req) // max(1, workers))
        elif workers > 1:
            per = max(1, min(12, cores // workers))
        else:
            per = None
        if per is not None:
            for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                env[var] = str(per)
        return per, env
    if workers > 1:
        blas = str(max(1, min(8, cores // workers)))
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[var] = blas
    return None, env


def _resolve_self_for_seed(self_arg: str | None, seed: int) -> str | None:
    if self_arg is None:
        return None
    cand = Path(self_arg) / f"s{seed}"
    return str(cand) if cand.exists() else str(self_arg)


def _child_seed_argv(a, seed: int, seed_out: Path, cpu_threads: int | None) -> list[str]:
    argv = [sys.executable, str(Path(__file__).resolve()), a.command]
    if a.command == "train":
        argv += [
            "--variant", str(a.variant),
            "--bar-seconds", str(a.bar_seconds),
            "--store", str(a.store),
            "--train-start", str(a.train_start),
            "--train-end", str(a.train_end),
            "--validation-end", str(a.validation_end),
            "--out", str(seed_out),
            "--seed", str(seed),
            "--device", str(a.device),
        ]
        for flag, val in (
            ("--panel", a.panel),
            ("--universe", a.universe),
            ("--validation-start", a.validation_start),
            ("--init-from", a.init_from),
            ("--weights", a.weights),
        ):
            if val is not None:
                argv += [flag, str(val)]
        if a.external:
            argv.append("--external")
        for s in (a.source or []):
            argv += ["--source", str(s)]
        for s in (a.sets or []):
            argv += ["--set", str(s)]
    elif a.command == "relational":
        argv += [
            "--self", str(_resolve_self_for_seed(a.self_artifact, seed)),
            "--out", str(seed_out),
            "--device", str(a.device),
        ]
        for flag, val in (("--config", a.config), ("--weights", a.weights), ("--rel-size", a.rel_size)):
            if val is not None:
                argv += [flag, str(val)]
        for s in (a.sets or []):
            argv += ["--set", str(s)]
    else:
        raise ValueError(f"--seeds is only supported on train and relational, not {a.command!r}")
    if cpu_threads is not None:
        argv += ["--cpu-threads", str(cpu_threads)]
    return argv


def _run_seed_subprocess(argv: list[str], env: dict[str, str], seed: int) -> dict:
    proc = subprocess.run(argv, env=env, capture_output=True, text=True)
    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    rep = None
    if lines:
        try:
            rep = json.loads(lines[-1])
        except json.JSONDecodeError:
            rep = None
    if proc.returncode != 0:
        msg = (rep or {}).get("error") if isinstance(rep, dict) else (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
        raise RuntimeError(f"seed {seed} failed (rc={proc.returncode}): {msg}")
    if proc.stderr:
        print(f"[seed {seed}] {proc.stderr.rstrip()}", file=sys.stderr)
    return rep if isinstance(rep, dict) else {"status": "ok"}


def _run_multi_seed(a, seeds: list[int]) -> dict:
    workers = min(int(getattr(a, "parallel", 1)), len(seeds))
    out_root = Path(a.out)
    out_root.mkdir(parents=True, exist_ok=True)
    child_threads, env = _child_thread_budget(a, workers)
    jobs = [(s, _child_seed_argv(a, s, out_root / f"s{s}", child_threads)) for s in seeds]
    results: dict[str, dict] = {}
    if workers <= 1:
        for s, argv in jobs:
            results[str(s)] = _run_seed_subprocess(argv, env, s)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run_seed_subprocess, argv, env, s): s for s, argv in jobs}
            for fut in futs:
                s = futs[fut]
                results[str(s)] = fut.result()
    out = {
        "command": a.command,
        "device": a.device,
        "seeds": seeds,
        "parallel": workers,
        "out": str(out_root),
        "runs": {str(s): results[str(s)] for s in seeds},
        "status": "ok",
    }
    if child_threads is not None:
        out["child_cpu_threads"] = child_threads
    return out


def run(a) -> dict:
    c = a.command
    seeds = _validate_multi_seed(a)
    if seeds is not None:
        return _run_multi_seed(a, seeds)
    if c == "train":
        name = a.panel or f"LATVORA-{a.bar_seconds:g}"
        entry = {"name": name, "path": a.store, "bar_seconds": float(a.bar_seconds), **_universe(a.universe, name)}
        src = _pairs(a.source, "--source")
        if src:
            entry["sources"] = [{"bar_seconds": k, "path": v} for k, v in sorted(src.items())]
        split = {"train_start": a.train_start, "train_end": a.train_end,
                 "validation_start": a.validation_start or a.train_end, "validation_end": a.validation_end}
        extra = _sets(a.sets)
        profile = {**P.release_profile(a.variant, a.bar_seconds),
                   **P.preset_overrides(P.FULL_HYBRID_PRESET, a.variant, a.bar_seconds)}
        fixed = ("net.head_shape", "net.encoder", "net.scale_encoder", "net.context_fusion", "net.context_pool",
                 "net.scale_class", "net.scale_har_skip", "calibration.method", "train.rel_stage",
                 "net.cross_channel", "net.rel_hidden", "data.fresh_pairs", "net.family", "net.mode", "net.rel",
                 "data.xs_stats")
        changed = [key for key in fixed if key in extra and key in profile and extra[key] != profile[key]]
        if changed:
            raise ValueError(f"Full Hybrid architecture keys cannot be changed by train: {', '.join(changed)}")
        return L.train(a.variant, a.bar_seconds, panels=[entry], split=split, out_dir=a.out, device=a.device,
                       external=a.external, seed=a.seed, extra=extra, weights=a.weights, preset=P.FULL_HYBRID_PRESET,
                       init_from=a.init_from)
    if c == "resume":
        return L.resume(a.out, a.device)
    if c == "relational":
        return L.train_relational(a.self_artifact, out_dir=a.out, device=a.device, config=a.config, extra=_sets(a.sets),
                                  weights=a.weights, rel_size=a.rel_size)
    if c == "fine-tune":
        return L.fine_tune(a.parent, out_dir=a.out, device=a.device, what_is_new=a.what_is_new, trainable=a.trainable,
                           config=a.config, extra=_sets(a.sets), store_path=a.store, resume=a.resume)
    if c == "update":
        return L.update(a.parent, out_dir=a.out, device=a.device, new_start=a.new_start, new_end=a.new_end,
                        old_eval_start=a.old_eval_start, old_eval_end=a.old_eval_end, config=a.config,
                        extra=_sets(a.sets), store_path=a.store, resume=a.resume)
    if c == "predict":
        arts = a.artifact[0] if len(a.artifact) == 1 else list(a.artifact)
        return L.predict(arts, a.store, a.targets, context=[] if a.no_context else a.context, asof=a.asof,
                         queries=[_query(q) for q in a.query], device=a.device, issued_at=_time(a.issued_at),
                         sources=_pairs(a.source, "--source") or None, ledger=a.ledger,
                         include_distribution=not a.no_distribution)
    if c == "bundle":
        members = [m.split(",") if "," in m else m for m in a.members]
        return L.make_bundle(members, a.out, variant=a.variant)
    if c == "predict-bundle":
        return L.predict_bundle(a.bundle, _pairs(a.data, "--data"), a.targets, asof=a.asof,
                                horizon_seconds=list(a.horizon_seconds), device=a.device, delay_seconds=a.delay_seconds,
                                issued_at=_time(a.issued_at), sources=_pairs(a.source, "--source") or None,
                                ledger=a.ledger, include_distribution=not a.no_distribution)
    if c == "inspect":
        return L.inspect(a.path)
    if c == "profile":
        return L.profile(a.variant, a.bar_seconds, external=a.external, sources=_pairs(a.source, "--source") or None,
                         size=a.size, rel_size=a.rel_size, policy=a.policy, preset=a.preset)
    if c == "hpo-space":
        return L.hpo_space(a.variant, a.bar_seconds, size=a.size, rel_size=a.rel_size, policy=a.policy, preset=a.preset)
    if c == "plan":
        return L.plan(a.variant, a.bar_seconds, a.size, rel_size=a.rel_size, policy=a.policy,
                      dims=None if a.n_groups is None else {"n_groups": a.n_groups}, external=a.external,
                      sources=_pairs(a.source, "--source") or None, build=not a.no_build, preset=a.preset)
    if c == "register":
        return L.register(a.registry, a.path, variant=a.variant, actor=a.actor, note=a.note)
    if c == "promote":
        return L.promote(a.registry, a.model_id, a.actor, a.reason)
    if c == "rollback":
        return L.rollback(a.registry, a.model_id, a.actor, a.reason)
    if c == "settle":
        return L.settle(a.ledger, a.store)
    if c == "monitor":
        return L.monitor(a.ledger, a.model_id, asof=_time(a.asof), evidence=a.evidence, artifact=a.artifact)
    if c == "feedback":
        return L.feedback(a.parent, a.ledger, a.out, asof=_time(a.asof), evidence=a.evidence, metric=a.metric,
                          min_rows=a.min_rows, min_blocks=a.min_blocks, full_blocks=a.full_blocks,
                          forward_blocks=a.forward_blocks, min_gain=a.min_gain)
    if c == "fine-tune-space":
        return L.fine_tune_space(a.variant, a.bar_seconds, size=a.size, rel_size=a.rel_size, policy=a.policy)
    if c == "min-history":
        return L.minimum_history(a.variant, a.bar_seconds, config=a.config, artifact=a.artifact, size=a.size,
                                 rel_size=a.rel_size, policy=a.policy, preset=a.preset)
    if c == "validate-store":
        return L.validate_store(a.store, variant=a.variant, need=a.need, preset=a.preset)
    if c == "evidence":
        return L.evidence()
    raise ValueError(f"unknown command {c!r}")


def _configure_cpu_threads(a) -> int | None:
    """Set only the execution resource budget, not the LATVORA network, loss or model config.

    Defaults are entirely untouched; the caller must explicitly opt in. Float operations may
    have last-bit CPU reduction differences, so use the paired quality gate before adoption.
    """
    n = getattr(a, "cpu_threads", None)
    if n is None:
        return None
    import os
    if getattr(a, "device", None) != "cpu":
        raise ValueError("--cpu-threads requires --device cpu (no silent GPU downgrade)")
    if n < 1 or n > (os.cpu_count() or 1):
        raise ValueError(f"--cpu-threads must be within [1, {os.cpu_count() or 1}], got {n}")
    import torch
    torch.set_num_threads(n)
    return n


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.json is not None and Path(a.json).exists():
        print(json.dumps({"error": f"{a.json} exists (never overwritten)", "type": "FileExistsError"}))
        return 2
    try:
        threads = _configure_cpu_threads(a)
        rep = run(a)
        if threads is not None and isinstance(rep, dict):
            rep["runtime_cpu_threads"] = threads  # execution provenance only; never included in model/config identity
        code = 0
    except Exception as exc:  # noqa: BLE001 - the report names the refusal; the exit code says the request failed
        rep, code = {"error": str(exc), "type": type(exc).__name__, "command": a.command}, 2
    if a.json is not None:
        Path(a.json).write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(rep, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main())
