"""Command line entry point, first commands: ``predict`` and ``inspect``.

    python -m rmf.cli inspect --artifact runs/x/model.rmf
    python -m rmf.cli predict --artifact runs/x/s11/model.rmf runs/x/s23/model.rmf --store data/stores/daily \
        --targets "US:SPY:USD@86400.0" --asof latest --query 0,1 --query 1,5,50 --device cuda [--json out.json]

``predict`` prints one line per (target, query) and optionally writes the full records as JSON.  Several ``--artifact`` paths
form a seed ensemble.  ``--query d,h[,threshold_bps]``: ``d`` = delay and ``h`` = horizon in bars of the target; the optional
threshold asks for P(return > threshold) at the END of the horizon (not a touch event).  ``--asof latest`` = the latest
availability time in the store (the newest information the store holds); otherwise a tz-aware ISO-8601 time.  ``--context``
omitted = every stream of the store the artifact's context contract admits; ``--no-context`` = the target's own history only.
``--source <bar_seconds>=<dir>`` (repeatable) binds the finer stores of a ladder artifact (``feature.ladder``): only the bar sizes the artifact requires are opened, cut at the as-of; a required source that is not given
leaves the rows OK with the ``SOURCE_MISSING`` warning.

Rows whose status is not OK print the status (and the reason for UNSUPPORTED_SCOPE) and no number.  Exit code 0 when the
command ran (whatever the row statuses), 2 for a malformed request.

Further section 22 commands (thin wrappers; each module keeps its own options):

* ``validate-config --command C [--config F] [--set a.b=v ...]``: the schema check of ``rmf.config`` with the command's
  required keys (``config.COMMAND_REQUIRED``); a ``latvora-config/v3`` document is read as its v1 config.
* ``train ...`` / ``resume ...``: ``python -m rmf.trainer`` (``resume`` adds ``--resume``); ``update ...``:
  ``python -m rmf.update``; ``adapt ...``: ``python -m rmf.adapt``.
* ``import-bars --bars F --out G [--config C]``: validate / repair bars (``bars.ohlc_tol``, ``bars.build_cutoff``,
  ``bars.allow_close_only``); ``build-store --bars F --meta M.json --name N --out DIR [--config C]``: the same validation,
  then ``Store.build`` + ``save``.
* ``ledger-issue --ledger F --forecasts J --issued-mode M [--forward-manifest X]``; ``capacity --artifact A --store S
  --bar-seconds B``: ``budget.run_capacity_audit`` over ``budget.capacity_grid`` with the real API.
* ``register --registry DIR --artifact P [--variant V]``, ``promote --registry DIR --model-id ID --reason R``,
  ``champions --registry DIR``: ``rmf.registry`` (roles: ``--actor``, recorded in the registry log).
* ``hpo-register --study DIR --registry DIR --k K``: ``hpo.top_k_register`` (candidates, never promoted).
* ``ledger-settle --ledger F --store DIR``: ``Ledger.settle_due``; ``ledger-metrics --ledger F``: ``Ledger.metrics``.

``hpo`` studies and ``evaluate`` grids stay ``scripts/hpo.py`` / ``scripts/grid.py`` (they bind fold manifests).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .artifact import load_artifact


def _parse_query(text: str, confidence: float) -> dict:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) not in (2, 3):
        raise argparse.ArgumentTypeError(f"--query needs d,h or d,h,threshold_bps, got {text!r}")
    try:
        q = {"d": int(parts[0]), "h": int(parts[1]), "confidence": float(confidence)}
        if len(parts) == 3:
            q["threshold_bps"] = float(parts[2])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--query {text!r}: {exc}") from None
    return q


def parse_sources(items) -> dict | None:
    """``--source <bar_seconds>=<dir>`` options -> ``{bar_seconds: directory}`` (None when none was given)."""
    out: dict = {}
    for item in items or []:
        bar, sep, d = str(item).partition("=")
        try:
            f = float(bar)
        except ValueError:
            f = float("nan")
        if not sep or not d or not f > 0 or f in out:
            raise argparse.ArgumentTypeError(f"--source expects <bar_seconds>=<dir>, one per bar size; got {item!r}")
        out[f] = d
    return out or None


def _latest_asof(store_dir) -> int:
    """Largest ``available`` in the store's stream files, from the parquet statistics (no row is read)."""
    import pyarrow.parquet as pq

    d = Path(store_dir)
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    best = None
    for e in man["streams"]:
        md = pq.ParquetFile(d / e["file"]).metadata
        col = md.schema.to_arrow_schema().get_field_index("available")
        for i in range(md.num_row_groups):
            st = md.row_group(i).column(col).statistics
            if st is not None and st.has_min_max:
                best = st.max if best is None else max(best, st.max)
    if best is None:
        raise SystemExit("the store holds no bars")
    return int(best)


def _fmt(x, nd=1) -> str:
    return "-" if x is None else f"{x:+.{nd}f}"


def cmd_inspect(args) -> int:
    art = load_artifact(args.artifact)
    sc = art.scope
    out = {
        "model_id": art.model_id, "kind": art.kind, "family": art.configs["net"].get("family"),
        "mode": art.configs["net"].get("mode"), "supported": sc["supported"], "validated": sc.get("validated", []),
        "self_only_supported": sc.get("self_only_supported"), "available_from": sc.get("available_from"),
        "train_span": sc.get("train_span"), "n_seen_economic_ids": len(sc.get("seen_economic_ids", [])),
        "calibration_method": art.calibration.get("method"), "versions": sc.get("versions"),
        "feature": art.configs.get("feature"), "anchor_mode": art.configs["data"].get("anchor_mode", "target_close"),
        "cross_channel": bool(art.configs["net"].get("cross_channel", False)),
    }
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
    return 0


def cmd_predict(args) -> int:
    from . import api
    from .trainer import finish

    try:
        asof = _latest_asof(args.store) if args.asof == "latest" else args.asof
        context = [] if args.no_context else (args.context if args.context else None)
        preds = api.predict(args.artifact, args.store, args.targets, context, asof=asof,
                            queries=[_parse_query(q, args.confidence) for q in args.query], device=args.device,
                            history_bars=args.history_bars, sources=parse_sources(getattr(args, "source", None)))
    except (api.ApiError, argparse.ArgumentTypeError) as exc:
        print(f"request error: {exc}", file=sys.stderr)
        return 2
    rows = [p.to_dict(include_distribution=args.include_distribution) for p in preds]
    if rows:
        print(f"model {rows[0]['model_id'][:16]}  asof {rows[0]['asof']}  issued {rows[0]['issued_at']} ({rows[0]['issued_mode']})")
    for r in rows:
        head = f"{r['target_stream']:<28} d={r['d']} h={r['h']:<3} {r['status']}"
        if r["status"] != "OK":
            print(head + (f" ({r['reason']})" if r.get("reason") else "") + (f"  last bar {r['last_target_event_time']}" if r["last_target_event_time"] else ""))
            continue
        iv = r["interval"]
        line = (f"{head}  E[ret] {_fmt(r['expected_return_bps'])} bps  median {_fmt(r['median_return_bps'])} bps  "
                f"P(up) {r['p_up']:.3f}  {int(round(100 * iv['confidence']))}% [{_fmt(iv['lower_bps'])}, {_fmt(iv['upper_bps'])}] bps  "
                f"std {r['return_std_bps']:.1f} bps  ref {r['reference_price']:.6g} {r['currency']} @ {r['reference_time']}  "
                f"start: {r['return_start']}  ctx {r['n_context_pooled']}")
        if r["threshold_bps"] is not None:
            line += f"  P(ret > {r['threshold_bps']:g} bps) {r['p_above_threshold']:.3f}"
        if r["warnings"]:
            line += "  [" + ", ".join(r["warnings"]) + "]"
        print(line)
    if args.json:
        p = Path(args.json)
        if p.exists():
            print(f"request error: {p} exists (outputs are never overwritten)", file=sys.stderr)
            return 2
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"wrote {p}")
    return finish(0)


def _print(obj) -> int:
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))
    return 0


def cmd_validate_config(args) -> int:
    from .config import ConfigError, load_config
    try:
        load_config(args.config, overrides=args.overrides, command=args.command)
    except ConfigError as exc:
        print(f"invalid: {exc}", file=sys.stderr)
        return 2
    print("valid")
    return 0


def _delegate(module: str, extra: Sequence[str] = ()):
    def run(args) -> int:
        import importlib
        return int(importlib.import_module(f".{module}", __package__).main([*extra, *args.rest]) or 0)
    return run


def _bars_cfg(args):
    from .config import load_config
    return load_config(args.config, overrides=args.overrides, command=args.cmd)


def _clean_bars(args, cfg):
    """The bar table validated / repaired with ``bars.ohlc_tol``, ``bars.build_cutoff``, ``bars.allow_close_only``."""
    import pandas as pd
    from .bars import validate_bars_from_config
    return validate_bars_from_config(pd.read_parquet(args.bars), cfg,
                                     allow_close_only=bool(cfg["bars"].get("allow_close_only", False)))


def cmd_import_bars(args) -> int:
    cfg = _bars_cfg(args)
    df, report = _clean_bars(args, cfg)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"{out} exists (never overwritten)")
    df.to_parquet(out, index=False)
    return _print({"bars": str(out), "rows": int(len(df)), "report": report})


def cmd_build_store(args) -> int:
    from .ids import MetaTable
    from .store import Store
    df, report = _clean_bars(args, _bars_cfg(args))
    store = Store.build(df, MetaTable.from_json(args.meta), name=args.name)
    return _print({"store": str(store.save(args.out)), "data_version": store.data_version, "bars_report": report})


def cmd_ledger_issue(args) -> int:
    from .forecast import Forecast
    from .ledger import Ledger
    rows = json.loads(Path(args.forecasts).read_text(encoding="utf-8"))
    with Ledger(args.ledger, forward_manifest=args.forward_manifest) as led:
        return _print([led.issue(Forecast(**r), issued_mode=args.issued_mode) for r in rows])


def cmd_capacity(args) -> int:
    """``budget.run_capacity_audit`` with the real API: N targets of the store x L history bars per grid cell."""
    from . import api, budget
    from .config import load_config
    from .store import Store
    cfg = load_config(args.config, overrides=[*args.overrides, f"device.name={args.device}"], command="capacity")
    store = Store.load(args.store)
    sids = sorted(s for s in store.streams if abs(float(store.data(s).bar_seconds) - args.bar_seconds) < 1e-6)
    asof = _latest_asof(args.store)

    def predict(n, length):
        api.predict(args.artifact, store, sids[:int(n)], None, asof=asof, queries=[{"d": 0, "h": 1}],
                    device=args.device, history_bars=int(length))
        return None
    return _print(budget.run_capacity_audit(predict, cfg, args.bar_seconds, repeats=args.repeats, device=args.device))


def _registry(args):
    from .registry import Registry
    return Registry(args.registry)


def cmd_register(args) -> int:
    return _print(_registry(args).register(args.artifact, variant=args.variant, actor=args.actor, note=args.note))


def cmd_promote(args) -> int:
    return _print(_registry(args).promote(args.model_id, args.actor, args.reason))


def cmd_champions(args) -> int:
    return _print(_registry(args).champions())


def cmd_hpo_register(args) -> int:
    from .hpo import top_k_register
    return _print(top_k_register(args.study, args.registry, args.k, variant=args.variant, actor=args.actor))


def cmd_ledger_settle(args) -> int:
    from .ledger import Ledger
    from .store import Store
    with Ledger(args.ledger, must_exist=True) as led:
        return _print(led.settle_due(Store.load(args.store)))


def cmd_ledger_metrics(args) -> int:
    from .ledger import Ledger
    with Ledger(args.ledger, must_exist=True) as led:
        return _print(led.metrics())


DELEGATED = {"train": ("trainer", ()), "resume": ("trainer", ("--resume",)), "update": ("update", ()),
             "adapt": ("adapt", ())}


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in DELEGATED:                  # the module's own parser reads every further option
        module, extra = DELEGATED[argv[0]]
        return _delegate(module, extra)(argparse.Namespace(rest=argv[1:]))
    ap = argparse.ArgumentParser(prog="rmf", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    from .config import COMMAND_REQUIRED
    pv = sub.add_parser("validate-config", help="schema-check a config for a command")
    pv.add_argument("--command", required=True, choices=sorted(COMMAND_REQUIRED))
    pv.add_argument("--config", default=None)
    pv.add_argument("--set", action="append", default=[], dest="overrides")
    pv.set_defaults(fn=cmd_validate_config)
    for name, (module, extra) in DELEGATED.items():   # listed for --help; dispatched before parsing (below)
        sub.add_parser(name, help=f"python -m rmf.{module} {' '.join(extra)}".strip())
    pi_ = sub.add_parser("import-bars", help="validate / repair a bar parquet with the config's bars.* keys")
    pb = sub.add_parser("build-store", help="bars parquet + instrument JSON -> a saved Store (bars validated)")
    for p_, need in ((pi_, ("--bars", "--out")), (pb, ("--bars", "--meta", "--name", "--out"))):
        for a in need:
            p_.add_argument(a, required=True)
        p_.add_argument("--config", default=None)
        p_.add_argument("--set", action="append", default=[], dest="overrides")
    pi_.set_defaults(fn=cmd_import_bars)
    pb.set_defaults(fn=cmd_build_store)
    pli = sub.add_parser("ledger-issue", help="record forecasts (a JSON list of Forecast fields)")
    pli.add_argument("--ledger", required=True)
    pli.add_argument("--forecasts", required=True)
    pli.add_argument("--issued-mode", required=True, choices=["live", "retrospective"])
    pli.add_argument("--forward-manifest", default=None)
    pli.set_defaults(fn=cmd_ledger_issue)
    pc = sub.add_parser("capacity", help="capacity grid audit (budget.capacity_grid) with the real API")
    pc.add_argument("--artifact", required=True)
    pc.add_argument("--store", required=True)
    pc.add_argument("--bar-seconds", type=float, required=True)
    pc.add_argument("--device", default="cpu", choices=["cpu", "cuda", "directml"])
    pc.add_argument("--repeats", type=int, default=3)
    pc.add_argument("--config", default=None)
    pc.add_argument("--set", action="append", default=[], dest="overrides")
    pc.set_defaults(fn=cmd_capacity)
    for name, fn in (("register", cmd_register), ("promote", cmd_promote), ("champions", cmd_champions),
                     ("hpo-register", cmd_hpo_register)):
        pr = sub.add_parser(name, help=f"registry: {name}")
        pr.add_argument("--registry", required=True)
        pr.add_argument("--actor", default="cli")
        if name == "register":
            pr.add_argument("--artifact", required=True)
            pr.add_argument("--variant", default=None)
            pr.add_argument("--note", default=None)
        elif name == "promote":
            pr.add_argument("--model-id", required=True)
            pr.add_argument("--reason", required=True)
        elif name == "hpo-register":
            pr.add_argument("--study", required=True)
            pr.add_argument("--k", type=int, required=True)
            pr.add_argument("--variant", default=None)
        pr.set_defaults(fn=fn)
    pls = sub.add_parser("ledger-settle", help="settle every due forecast against a store")
    pls.add_argument("--ledger", required=True)
    pls.add_argument("--store", required=True)
    pls.set_defaults(fn=cmd_ledger_settle)
    plm = sub.add_parser("ledger-metrics", help="the ledger's forward metrics")
    plm.add_argument("--ledger", required=True)
    plm.set_defaults(fn=cmd_ledger_metrics)
    pi = sub.add_parser("inspect", help="print an artifact's scope, calibration and versions")
    pi.add_argument("--artifact", required=True)
    pi.set_defaults(fn=cmd_inspect)
    pp = sub.add_parser("predict", help="forecasts for targets x queries at an as-of time")
    pp.add_argument("--artifact", required=True, nargs="+", help="model.rmf path(s); several = seed ensemble")
    pp.add_argument("--store", required=True, help="Store directory")
    pp.add_argument("--targets", required=True, nargs="+", help="target stream ids")
    pp.add_argument("--context", nargs="*", default=None, help="context stream ids (default: all admitted by the artifact)")
    pp.add_argument("--no-context", action="store_true", help="use the target's own history only")
    pp.add_argument("--asof", required=True, help="tz-aware ISO-8601 time or 'latest'")
    pp.add_argument("--query", required=True, action="append", help="d,h[,threshold_bps]; repeatable")
    pp.add_argument("--confidence", type=float, default=0.8, help="nominal coverage of the printed interval")
    pp.add_argument("--history-bars", type=int, default=None, help="default: the artifact's trained window")
    pp.add_argument("--source", action="append", default=[], metavar="BAR_SECONDS=DIR",
                    help="finer Store directory of a ladder artifact, bound by bar size; repeatable")
    pp.add_argument("--device", required=True, choices=["cpu", "cuda", "directml"])
    pp.add_argument("--include-distribution", action="store_true", help="add the mixture parameters to the JSON")
    pp.add_argument("--json", default=None, help="write the full records to this (new) file")
    pp.set_defaults(fn=cmd_predict)
    args = ap.parse_args(argv)
    if getattr(args, "no_context", False) and args.context:
        ap.error("--context and --no-context are mutually exclusive")
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
