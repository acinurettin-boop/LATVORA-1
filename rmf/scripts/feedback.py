#!/usr/bin/env python
"""feedback.py - recalibrate a model from the matured outcomes of its own forecasts (``rmf.feedback``).

    python rmf/scripts/feedback.py --artifact runs/x/model.rmf --ledger runs/x/ledger.sqlite \
        --out runs/x/recal/model.rmf --asof now [--json runs/x/recal/report.json]

Reads the parent artifact and the forecast ledger (neither is modified), re-fits the sigma multipliers per (d, h) from the
settled rows of THIS model as known at ``--asof``, validates the re-fit forward in time and writes a new child artifact at
``--out`` only if at least one knot changes (``--out`` and ``--json`` must not exist).  See ``rmf/src/rmf/feedback.py`` for
the rules and the meaning of every threshold.  No tensor is computed, so there is no ``--device``.

Exit code 0 when the step ran (decision ``recalibrated`` or ``parent_kept``), 2 for a request that cannot be carried out.
Works without installing the package (adds ``rmf/src`` to the path).
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rmf import feedback as fb  # noqa: E402
from rmf.artifact import ArtifactIntegrityError  # noqa: E402
from rmf.config import ConfigError  # noqa: E402
from rmf.ledger import EVIDENCE_CLASSES, LedgerError  # noqa: E402


def _iso(ns: int) -> str:
    s, frac = divmod(int(ns), 1_000_000_000)
    base = datetime.fromtimestamp(s, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    return f"{base}.{frac:09d}+00:00" if frac else f"{base}+00:00"


def _num(x, nd: int = 4) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="feedback", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifact", required=True, help="parent model.rmf (only read)")
    ap.add_argument("--ledger", required=True, help="forecast ledger file (only read)")
    ap.add_argument("--out", required=True, help="path of the NEW child artifact (must not exist)")
    ap.add_argument("--asof", required=True, help="information cut: tz-aware ISO-8601 time or 'now'")
    ap.add_argument("--evidence", default=fb.CLASS_LIVE, choices=list(EVIDENCE_CLASSES),
                    help="evidence class of the rows (default: live = verified forward rows)")
    ap.add_argument("--metric", default="scrps", choices=list(fb.METRICS), help="forward acceptance score")
    ap.add_argument("--min-rows", type=int, default=fb.MIN_ROWS_PER_CELL)
    ap.add_argument("--min-blocks", type=int, default=fb.DEFAULT_MIN_BLOCKS)
    ap.add_argument("--full-blocks", type=int, default=fb.DEFAULT_FULL_BLOCKS)
    ap.add_argument("--forward-blocks", type=int, default=fb.DEFAULT_FORWARD_BLOCKS)
    ap.add_argument("--min-gain", type=float, default=0.0)
    ap.add_argument("--no-span-rule", action="store_true", help="do not apply the parent's label span rule")
    ap.add_argument("--json", default=None, help="write the full report to this (new) file")
    args = ap.parse_args(argv)
    try:
        if args.json and Path(args.json).exists():
            raise FileExistsError(f"{args.json} exists (outputs are never overwritten)")
        rep = fb.recalibrate_from_ledger(
            args.artifact, args.ledger, args.out, asof=None if args.asof == "now" else args.asof, evidence=args.evidence,
            metric=args.metric, min_rows=args.min_rows, min_blocks=args.min_blocks, full_blocks=args.full_blocks,
            forward_blocks=args.forward_blocks, min_gain=args.min_gain, apply_span_rule=not args.no_span_rule)
    except (fb.FeedbackError, LedgerError, ArtifactIntegrityError, ConfigError, FileExistsError, FileNotFoundError) as exc:
        print(f"request error: {exc}", file=sys.stderr)
        return 2
    ev = rep["evidence"]
    print(f"parent {rep['parent']['model_id'][:16]}  asof {_iso(rep['asof'])}  evidence {rep['evidence_class']}  "
          f"rows used {ev['rows_used']}  (this model, per class: {ev['model_rows']})")
    for c in rep["cells"]:
        line = (f"d={c['d']} h={c['h']:<3} n={c['n']:<6} blocks={c['blocks']:<5} {_num(c['old_multiplier'])} -> "
                f"{_num(c['new_multiplier'])}  {c['decision']}")
        if c["reason"]:
            line += f" ({c['reason']})"
        if c["forward_before"] is not None:
            line += f"  forward {rep['params']['metric']} {_num(c['forward_before'])} -> {_num(c['forward_after'])}"
        print(line)
    for c in rep["ignored_cells"]:
        print(f"d={c['d']} h={c['h']:<3} n={c['n']:<6} ignored ({c['reason']})")
    for note in rep["notes"]:
        print(f"note: {note}")
    if rep["child"] is None:
        print(f"decision: {rep['decision']} (no artifact written)")
    else:
        print(f"decision: {rep['decision']} -> wrote {rep['child']['path']} (model {rep['child']['model_id'][:16]})")
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
