#!/usr/bin/env python
"""predict.py - thin launcher of ``rmf.cli`` that works without installing the package (adds ``rmf/src`` to the path).

    python rmf/scripts/predict.py predict --artifact runs/v2/pilot_daily/F3/D2-rel/s11/model.rmf --store data/stores/daily \
        --targets "US:SPY:USD@86400.0" --asof latest --query 0,1 --query 1,5 --device cuda
    python rmf/scripts/predict.py inspect --artifact runs/v2/pilot_daily/F3/D2-rel/s11/model.rmf

``--source <bar_seconds>=<dir>`` (repeatable; ``predict``, ``pool`` and ``bundle``) binds the finer stores of ladder artifacts
(``feature.ladder``) by bar size: each model opens only the sources its own artifact requires,
cut at the as-of; a required source that is not given leaves the rows OK with ``SOURCE_MISSING``.

Multi-resolution pool (``rmf.api.predict_pool``), handled here:

    python rmf/scripts/predict.py pool \
        --group runs/full/h2_best/pilot_hourly/H2/D-self/s11/model.rmf .../s23/model.rmf .../s47/model.rmf --store data/stores/hourly \
        --group runs/full/m15h2_best/pilot_m15/H2/D-self/s11/model.rmf ... --store data/stores/m15 \
        --targets BINANCE:BTCUSDT:USDT --asof latest --horizon-seconds 3600 14400 [--delay-seconds 0] [--threshold-bps 25] \
        --device cuda [--json <new file>] [--include-distribution]

Each ``--group`` (model.rmf paths; several = that group's seed ensemble) is paired with the ``--store`` that follows it
(the i-th ``--store`` belongs to the i-th ``--group``).  ``--targets``: instrument ids (a ``@bar_seconds`` suffix is dropped);
each group reads ``<instrument>@<its bar seconds>``.  ``--asof latest`` = the SMALLEST of the stores' latest availability times
(the newest as-of every group's store covers).  Exit code 0 when the command ran (whatever the row statuses), 2 for a
malformed request.

Bundle (``rmf.bundle``), handled here:

    python rmf/scripts/predict.py make-bundle --member <hourly s11 model.rmf> <s23> <s47> --member <m15 s11> <s23> <s47> \
        --out <new bundle.rmf> [--variant SELF] [--route 3600=3600:86400 ...]
    python rmf/scripts/predict.py bundle --bundle <bundle.rmf> --store 3600=data/stores/hourly --store 900=data/stores/m15 \
        --targets BINANCE:BTCUSDT:USDT --asof latest --horizon-seconds 3600 14400 [--delay-seconds 0] [--threshold-bps 25] \
        --device cuda [--json <new file>] [--include-distribution]
    python rmf/scripts/predict.py bundle --bundle <bundle.rmf> --inspect

``make-bundle``: each ``--member`` is one resolution (several paths = its seed ensemble); ``--route BAR=HMIN:HMAX`` (seconds)
replaces that member's default horizon range.  ``bundle``: one ``--store <bar_seconds>=<dir>`` per member; the rows are the
pool rows with the bundle's identity (``model_id`` = bundle id) and the member disagreement; ``--asof latest`` as for ``pool``.

See ``rmf/src/rmf/cli.py`` for the other commands and ``rmf/src/rmf/api.py`` for the contract.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rmf.cli import main  # noqa: E402


def _fmt(x, nd=1) -> str:
    return "-" if x is None else f"{x:+.{nd}f}"


def pool_main(argv) -> int:
    from rmf import api
    from rmf.cli import _latest_asof, parse_sources
    from rmf.trainer import finish

    ap = argparse.ArgumentParser(prog="predict.py pool", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", required=True, action="append", nargs="+", help="model.rmf path(s) of one group; repeatable")
    ap.add_argument("--store", required=True, action="append", help="Store directory of the preceding --group; repeatable")
    ap.add_argument("--targets", required=True, nargs="+", help="instrument ids")
    ap.add_argument("--asof", required=True, help="tz-aware ISO-8601 time or 'latest'")
    ap.add_argument("--horizon-seconds", required=True, nargs="+", type=float, help="horizons in seconds")
    ap.add_argument("--delay-seconds", type=float, default=0.0, help="delay of the return start in seconds (default 0)")
    ap.add_argument("--threshold-bps", type=float, default=None, help="also P(return > threshold) at the horizon end")
    ap.add_argument("--confidence", type=float, default=0.8, help="nominal coverage of the printed interval")
    ap.add_argument("--no-context", action="store_true", help="every group uses the target's own history only")
    ap.add_argument("--source", action="append", default=[], metavar="BAR_SECONDS=DIR",
                    help="finer Store directory of ladder artifacts, bound by bar size; repeatable")
    ap.add_argument("--device", required=True, choices=["cpu", "cuda", "directml"])
    ap.add_argument("--include-distribution", action="store_true", help="add the mixture parameters to the JSON")
    ap.add_argument("--json", default=None, help="write the full records to this (new) file")
    args = ap.parse_args(argv)
    if len(args.group) != len(args.store):
        print(f"request error: {len(args.group)} --group but {len(args.store)} --store (one store per group)", file=sys.stderr)
        return 2
    if args.json and Path(args.json).exists():
        print(f"request error: {args.json} exists (outputs are never overwritten)", file=sys.stderr)
        return 2
    ctx = [] if args.no_context else None
    groups = [(g, s, ctx) for g, s in zip(args.group, args.store)]
    try:
        asof = min(_latest_asof(s) for s in args.store) if args.asof == "latest" else args.asof
        preds = api.predict_pool(groups, args.targets, asof=asof, horizon_seconds=args.horizon_seconds, device=args.device,
                                 delay_seconds=args.delay_seconds, threshold_bps=args.threshold_bps,
                                 confidence=args.confidence, sources=parse_sources(args.source))
    except (api.ApiError, ValueError, argparse.ArgumentTypeError) as exc:
        print(f"request error: {exc}", file=sys.stderr)
        return 2
    rows = [p.to_dict(include_distribution=args.include_distribution) for p in preds]
    if rows:
        print(f"pool {rows[0]['pooling_rule']}  groups {len(groups)}  asof {rows[0]['asof']}  issued {rows[0]['issued_at']} "
              f"({rows[0]['issued_mode']})")
    for r in rows:
        head = f"{r['target']:<24} delay={r['delay_seconds']:g}s horizon={r['horizon_seconds']:g}s {r['status']}"
        used = "  groups " + " ".join(
            f"{g['group']}:{g['bar_seconds']:g}s:" + ("used" if g["contributed"] else f"skip({g['skip']}"
                                                       + (f":{g['status']}" if g["skip"] == "status" else "") + ")")
            for g in r["pool_groups"])
        if r["status"] != "OK":
            print(head + (f" ({r['reason']})" if r.get("reason") else "") + used)
            continue
        iv = r["interval"]
        line = (f"{head}  E[ret] {_fmt(r['expected_return_bps'])} bps  median {_fmt(r['median_return_bps'])} bps  "
                f"P(up) {r['p_up']:.3f}  {int(round(100 * iv['confidence']))}% [{_fmt(iv['lower_bps'])}, {_fmt(iv['upper_bps'])}] bps  "
                f"std {r['return_std_bps']:.1f} bps  ref {r['reference_price']:.6g} {r['currency']} @ {r['reference_time']}  "
                f"model {r['model_id'][:16]}")
        if r["threshold_bps"] is not None:
            line += f"  P(ret > {r['threshold_bps']:g} bps) {r['p_above_threshold']:.3f}"
        if r["warnings"]:
            line += "  [" + ", ".join(r["warnings"]) + "]"
        print(line + used)
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"wrote {p}")
    return finish(0)


def make_bundle_main(argv) -> int:
    from rmf import api, bundle
    from rmf.artifact import ArtifactIntegrityError

    ap = argparse.ArgumentParser(prog="predict.py make-bundle", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--member", required=True, action="append", nargs="+",
                    help="model.rmf path(s) of one resolution (several = its seed ensemble); repeatable")
    ap.add_argument("--out", required=True, help="the manifest to write (a new file)")
    ap.add_argument("--variant", default=None, help="variant label (default: the members' common variant)")
    ap.add_argument("--route", action="append", default=[], metavar="BAR=HMIN:HMAX",
                    help="horizon range in seconds a member answers (default: every horizon it can serve); repeatable")
    args = ap.parse_args(argv)
    try:
        routing = []
        for r in args.route:
            bar, _, rng = r.partition("=")
            lo, _, hi = rng.partition(":")
            routing.append({"bar_seconds": float(bar), "h_min_seconds": float(lo), "h_max_seconds": float(hi)})
        bid = bundle.make_bundle(args.member, args.out, variant=args.variant, routing=routing or None)
    except (bundle.BundleError, api.ApiError, ArtifactIntegrityError, ValueError, OSError) as exc:
        print(f"request error: {exc}", file=sys.stderr)
        return 2
    info = bundle.inspect_bundle(args.out)
    print(f"wrote {args.out}  bundle_id {bid}  variant {info['manifest']['variant']}  rule {info['manifest']['pool_rule']}")
    for m in info["members"]:
        print(f"  member {m['bar_seconds']:g}s  seeds {m['n_seeds']}  horizons [{m['h_min_seconds']:g}, "
              f"{m['h_max_seconds']:g}] s  model {m['model_id'][:20]}")
    return 0


def bundle_main(argv) -> int:
    from rmf import api, bundle
    from rmf.cli import _latest_asof, parse_sources
    from rmf.trainer import finish

    ap = argparse.ArgumentParser(prog="predict.py bundle", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True, help="bundle manifest")
    ap.add_argument("--inspect", action="store_true", help="print the manifest and its integrity report, predict nothing")
    ap.add_argument("--store", action="append", default=[], metavar="BAR_SECONDS=DIR",
                    help="Store directory of the member at this bar size; one per member")
    ap.add_argument("--targets", nargs="+", help="instrument ids")
    ap.add_argument("--asof", help="tz-aware ISO-8601 time or 'latest'")
    ap.add_argument("--horizon-seconds", nargs="+", type=float, help="horizons in seconds")
    ap.add_argument("--delay-seconds", type=float, default=0.0, help="delay of the return start in seconds (default 0)")
    ap.add_argument("--threshold-bps", type=float, default=None, help="also P(return > threshold) at the horizon end")
    ap.add_argument("--confidence", type=float, default=0.8, help="nominal coverage of the printed interval")
    ap.add_argument("--no-context", action="store_true", help="every member uses the target's own history only")
    ap.add_argument("--source", action="append", default=[], metavar="BAR_SECONDS=DIR",
                    help="finer Store directory of ladder members, bound by bar size; repeatable")
    ap.add_argument("--device", choices=["cpu", "cuda", "directml"])
    ap.add_argument("--include-distribution", action="store_true", help="add the mixture parameters to the JSON")
    ap.add_argument("--json", default=None, help="write the full records to this (new) file")
    args = ap.parse_args(argv)
    if args.json and Path(args.json).exists():
        print(f"request error: {args.json} exists (outputs are never overwritten)", file=sys.stderr)
        return 2
    try:
        if args.inspect:
            info = bundle.inspect_bundle(args.bundle)
            print(json.dumps(info, indent=1))
            return 0 if info["ok"] else 2
        missing = [n for n in ("store", "targets", "asof", "horizon_seconds", "device") if not getattr(args, n)]
        if missing:
            raise ValueError("missing --" + ", --".join(n.replace("_", "-") for n in missing))
        data = {}
        for item in args.store:
            bar, sep, d = item.partition("=")
            if not sep or not d or float(bar) in data:
                raise ValueError(f"--store expects <bar_seconds>=<dir>, one per bar size; got {item!r}")
            data[float(bar)] = d
        asof = min(_latest_asof(d) for d in data.values()) if args.asof == "latest" else args.asof
        preds = bundle.predict_bundle(args.bundle, data, args.targets, asof=asof, horizon_seconds=args.horizon_seconds,
                                      device=args.device, delay_seconds=args.delay_seconds, threshold_bps=args.threshold_bps,
                                      confidence=args.confidence, context=[] if args.no_context else None,
                                      sources=parse_sources(args.source))
    except (bundle.BundleError, api.ApiError, ValueError, OSError, argparse.ArgumentTypeError) as exc:
        print(f"request error: {exc}", file=sys.stderr)
        return 2
    rows = [p.to_dict(include_distribution=args.include_distribution) for p in preds]
    if rows:
        print(f"bundle {rows[0]['bundle_id'][:16]}  rule {rows[0]['pooling_rule']}  members {len(rows[0]['pool_groups'])}  "
              f"asof {rows[0]['asof']}  issued {rows[0]['issued_at']} ({rows[0]['issued_mode']})")
    for r in rows:
        head = f"{r['target']:<24} delay={r['delay_seconds']:g}s horizon={r['horizon_seconds']:g}s {r['status']}"
        used = "  members " + " ".join(
            f"{g['bar_seconds']:g}s:" + ("used" if g["contributed"] else f"skip({g['skip']}"
                                         + (f":{g['status']}" if g["skip"] == "status" else "") + ")")
            for g in r["pool_groups"])
        if r["status"] != "OK":
            print(head + (f" ({r['reason']})" if r.get("reason") else "") + used)
            continue
        iv = r["interval"]
        line = (f"{head}  E[ret] {_fmt(r['expected_return_bps'])} bps  median {_fmt(r['median_return_bps'])} bps  "
                f"P(up) {r['p_up']:.3f}  {int(round(100 * iv['confidence']))}% [{_fmt(iv['lower_bps'])}, {_fmt(iv['upper_bps'])}] bps  "
                f"std {r['return_std_bps']:.1f} bps  ref {r['reference_price']:.6g} {r['currency']} @ {r['reference_time']}  "
                f"settle {r['target_stream']} d={r['d']} h={r['h']}")
        if r["threshold_bps"] is not None:
            line += f"  P(ret > {r['threshold_bps']:g} bps) {r['p_above_threshold']:.3f}"
        dis = r["disagreement"]
        line += "  disagreement " + ("-" if dis is None
                                     else f"{1e4 * dis['mean']:.4f} bps (CRPS gain {1e4 * dis['pool_gain_crps']:.4f} bps)")
        if r["warnings"]:
            line += "  [" + ", ".join(r["warnings"]) + "]"
        print(line + used)
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"wrote {p}")
    return finish(0)


def run(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "pool":
        return pool_main(argv[1:])
    if argv and argv[0] == "bundle":
        return bundle_main(argv[1:])
    if argv and argv[0] == "make-bundle":
        return make_bundle_main(argv[1:])
    return main(argv)


if __name__ == "__main__":
    sys.exit(run())
