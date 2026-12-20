#!/usr/bin/env python
"""monitor.py - drift monitor on the forecast ledger (``rmf.monitor``).

    python rmf/scripts/monitor.py --ledger runs/x/ledger.sqlite --model-id <model or bundle id> \
        [--asof now|<ISO>] [--evidence live] [--artifact runs/x/model.rmf] [--json runs/x/monitor/2026-11-12.json]         [--fail-on-alarm]

Reads the settled rows of ONE model / bundle id (the ledger is only read; no weight, calibration or published number
changes) and prints / writes a JSON report with ``alarms: [...]`` and ``recommendation`` (``"none"`` | ``"core_refit"`` |
``"investigate"``).  Tests (``rmf/src/rmf/monitor.py`` has the definitions): Page-Hinkley on the per-forecast sCRPS,
rolling coverage of the central interval, 1 % / 5 % tail exceedances with Kupiec (unconditional coverage) and
Christoffersen (independence), PIT dispersion against 1/12, and a shadow adaptive-conformal level that is only reported.

Thresholds (defaults = ``rmf.monitor.DEFAULTS``):
    --alpha 0.01             family level of the fixed-sample tests (Bonferroni over the tests that ran)
    --ph-delta 0.5           Page-Hinkley allowance, in reference standard deviations of the sCRPS
    --ph-lambda 25           Page-Hinkley threshold, in reference standard deviations
    --ph-ref-n 200           earliest rows that fix the Page-Hinkley reference (not tested)
    --coverage-level 0.8     central interval whose coverage is tracked
    --coverage-window 250    rows of the rolling coverage window (the last window is tested)
    --exceed-levels 0.01 0.05
    --min-expected 5         Kupiec needs n * p >= this
    --min-exceed 10          Christoffersen needs this many exceedances
    --aci-gamma 0.005        step of the shadow adaptive-conformal tracker
    --min-rows 100           below this nothing is tested

Exit code 0 when the monitor ran (also with alarms), 1 with ``--fail-on-alarm`` and at least one alarm, 2 for a request
that cannot be carried out.  Works without installing the package (adds ``rmf/src`` to the path).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rmf import monitor as M  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="monitor", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger", required=True, help="forecast ledger file (only read)")
    ap.add_argument("--model-id", required=True, help="the model or bundle id to monitor")
    ap.add_argument("--asof", default="now", help="information cut: tz-aware ISO-8601 time or 'now'")
    ap.add_argument("--evidence", default="live", choices=["live", "live_unverified", "retrospective"])
    ap.add_argument("--independent-only", action="store_true",
                    help="run every test on rows whose label windows do not overlap (per target stream and cell)")
    ap.add_argument("--artifact", default=None,
                    help="a model.rmf whose label span rule (configs['label']) is applied to the rows, as the model's own "
                         "evaluation does; without it no row is excluded by span")
    ap.add_argument("--json", default=None, help="write the full report to this (new) file")
    ap.add_argument("--fail-on-alarm", action="store_true", help="exit code 1 when the report holds an alarm")
    d = M.DEFAULTS
    ap.add_argument("--alpha", type=float, default=d["alpha"])
    ap.add_argument("--ph-delta", type=float, default=d["ph_delta"])
    ap.add_argument("--ph-lambda", type=float, default=d["ph_lambda"])
    ap.add_argument("--ph-ref-n", type=int, default=d["ph_ref_n"])
    ap.add_argument("--coverage-level", type=float, default=d["coverage_level"])
    ap.add_argument("--coverage-window", type=int, default=d["coverage_window"])
    ap.add_argument("--exceed-levels", type=float, nargs="+", default=list(d["exceed_levels"]))
    ap.add_argument("--min-expected", type=float, default=d["min_expected"])
    ap.add_argument("--min-exceed", type=int, default=d["min_exceed"])
    ap.add_argument("--aci-gamma", type=float, default=d["aci_gamma"])
    ap.add_argument("--min-rows", type=int, default=d["min_rows"])
    args = ap.parse_args(argv)
    try:
        from rmf.labels import LabelConfig
        from rmf.ledger import Ledger

        if args.json and Path(args.json).exists():
            raise FileExistsError(f"{args.json} exists (outputs are never overwritten)")
        if not Path(args.ledger).is_file():
            raise FileNotFoundError(f"ledger not found: {args.ledger}")
        label_cfg = None
        if args.artifact:
            from rmf.artifact import load_artifact

            label_cfg = LabelConfig(**load_artifact(args.artifact).configs["label"])
        with Ledger(args.ledger) as led:
            rep = M.monitor_ledger(
                led, args.model_id, asof=None if args.asof == "now" else args.asof, evidence=args.evidence,
                label_cfg=label_cfg, independent_only=args.independent_only, alpha=args.alpha, ph_delta=args.ph_delta,
                ph_lambda=args.ph_lambda, ph_ref_n=args.ph_ref_n, coverage_level=args.coverage_level,
                coverage_window=args.coverage_window, exceed_levels=tuple(args.exceed_levels),
                min_expected=args.min_expected, min_exceed=args.min_exceed, aci_gamma=args.aci_gamma,
                min_rows=args.min_rows)
    except (M.MonitorError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"request error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - the ledger / artifact error classes are imported lazily above
        if type(exc).__name__ in ("LedgerError", "ArtifactIntegrityError"):
            print(f"request error: {exc}", file=sys.stderr)
            return 2
        raise
    print(f"model {args.model_id[:16]}  evidence {rep['evidence']}  settled rows {rep['n']} (used {rep['n_used']}, "
          f"non-overlapping {rep['n_non_overlapping']})")
    for c in rep["by_dh"]:
        sc = "-" if c["scrps"] is None else f"{c['scrps']:.4f}"
        print(f"d={c['d']} h={c['h']:<4} n={c['n']:<7} sCRPS {sc}  coverage {c['coverage']:.3f}")
    if rep["aci"] is not None:
        a = rep["aci"]
        print(f"shadow conformal level for {a['target']:g} coverage: {a['level']:.3f} (reported only; realised coverage of "
              f"the fixed interval {a['nominal_coverage']:.3f})")
    for a in rep["alarms"]:
        p = "" if a["p_value"] is None else f"  p={a['p_value']:.2e}"
        print(f"ALARM {a['test']}: {a['detail']}{p}")
    for note in rep["notes"]:
        print(f"note: {note}")
    print(f"recommendation: {rep['recommendation']}  ({len(rep['alarms'])} alarm(s); nothing was changed)")
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(f"wrote {p}")
    return 1 if (args.fail_on_alarm and rep["alarms"]) else 0


if __name__ == "__main__":
    sys.exit(main())
