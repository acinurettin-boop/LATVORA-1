#!/usr/bin/env python
"""resource_table.py - the measured resource table of LATVORA-1: memory, VRAM, training step time,
prediction latency and artifact size of the default networks and the sized ones, on one device, with the machine and the
conditions written next to the numbers.

    python rmf/scripts/resource_table.py --device cpu --out <new dir> [--cases SELF/core SELF/1m:width ... REL/core+rel]
        [--targets 1 100 1000] [--universe 1000] [--bars 800] [--repeat 3] [--batch 256] [--window 64] [--queries 3]
        [--tail-bars 256] [--min-free-commit-gb 15] [--timeout 3600]
    python rmf/scripts/resource_table.py --device cuda --out <new dir>          # the full table on the GPU

Writes ``<out>/resource_table.json`` (machine, conditions, one row per case, the raw rows of both measurements) and
``<out>/resource_table.md`` (the table).  Nothing else is written outside ``<out>`` except the children's temporary run
directories (``tempfile``; removed).  A measurement script, not a test; a case that fails or is stopped is written as
such, never estimated.  ``--device`` is honoured strictly (``rmf.device.resolve_device``: no fallback).

A case is ``<variant>/<size>[:<policy>][+rel]`` of the release profile at the hourly bar size: ``variant`` SELF | REL,
``size`` ``core`` (the release default) | ``1m`` | ``10m`` | ``w<N>`` | a count, ``policy`` ``width`` | ``balanced``
(``rmf.sizing``), ``+rel`` = REL with the relational hidden term (``rel_size="default"``).  A bare ``<size>[:<policy>]``
is the SELF case.  Each case runs two child processes, one after the other (one process touches the device at a time;
each peak is its own):

1. ``bench_size.py --variant V --sizes <size> [--policy P] [--rel-size default]`` -- the network built from the profile's
   keys at the plan's nominal vocabulary sizes: the real parameter count, the median wall time of one training step
   (forward + loss + backward + one AdamW step on a synthetic batch of ``--batch`` rows x ``--window`` bars x
   ``--queries`` queries) and of one forward pass, the peak resident memory of that process (and
   ``torch.cuda.max_memory_allocated`` on cuda);
2. ``--one-infer <case>`` (this script) -- the same profile and size TRAINED for one epoch on the bundled smoke bars
   (``rmf.smoke``: 8 hourly instruments in 2 markets; REL: the SELF base, then the relational stage) so that a real
   artifact exists: its file size, header size and parameter count; then ``bench_infer.py``'s procedure (``Bench``: cold
   path = ``api.predict`` with the store, warm path = from a ``FeatureState``; median of ``--repeat`` calls after one
   un-timed call; every query of the profile's evaluation grid) on ``bench_infer.synthetic_store(--universe, --bars)``
   for ``--targets`` targets -- SELF without context, REL with context = every stream (its peers; the universe's
   instruments are put in the two trained markets so the relational path reads them) -- plus the peak resident memory
   (and cuda allocator peak) of that process.  The CPU training sets torch's threads to 1 (deterministic mode); the
   thread count is restored before the latencies are measured and is recorded.

Before each case the machine's CPU busy share over one second and the free commit memory are measured and recorded; a
case is not started when the free commit memory is below ``--min-free-commit-gb``, and a running child is stopped when it
would push it below (a watchdog polls every 0.5 s); the row then says so.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
SCHEMA = "rmf-resource-table/v2"
DEFAULT_CASES = ("SELF/core", "SELF/1m:width", "SELF/1m:balanced", "SELF/10m:width", "SELF/10m:balanced",
                 "REL/core", "REL/core+rel", "REL/1m:width", "REL/1m:balanced", "REL/10m:width", "REL/10m:balanced")
BAR = 3600.0
GIB = 2 ** 30


def parse_case(case: str) -> tuple[str, str | None]:
    """``<size>[:<policy>]`` -> ``(size, policy)`` (the core has no policy)."""
    size, _, policy = str(case).partition(":")
    if policy not in ("", "width", "balanced"):
        raise ValueError(f"case {case!r}: the policy must be width or balanced")
    if size == "core" and policy:
        raise ValueError("the core has no policy")
    return size, (policy or None) if size != "core" else None


def parse_spec(case: str) -> dict:
    """``<variant>/<size>[:<policy>][+rel]`` (or a bare SELF ``<size>[:<policy>]``) -> its parts."""
    variant, sep, rest = str(case).partition("/")
    if not sep:
        variant, rest = "SELF", str(case)
    if variant not in ("SELF", "REL"):
        raise ValueError(f"case {case!r}: the variant must be SELF or REL")
    rel = rest.endswith("+rel")
    if rel:
        rest = rest[:-4]
        if variant != "REL":
            raise ValueError(f"case {case!r}: +rel (the relational hidden term) belongs to REL")
    size, policy = parse_case(rest)
    return {"case": case, "variant": variant, "size": size, "policy": policy, "rel_size": "default" if rel else None}


# --------------------------------------------------------------------------------------------------------------------- machine
def _memstatus():
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    return m if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else None


def total_ram_bytes() -> int | None:
    if sys.platform == "win32":
        m = _memstatus()
        return int(m.ullTotalPhys) if m else None
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return None


def free_commit_bytes() -> int | None:
    """Free commit memory (Windows: the commit limit minus the committed bytes; POSIX: available physical memory)."""
    if sys.platform == "win32":
        m = _memstatus()
        return int(m.ullAvailPageFile) if m else None
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return None


def cpu_busy_share(seconds: float = 1.0) -> float | None:
    """The machine's CPU busy share over ``seconds`` (Windows ``GetSystemTimes``; None elsewhere)."""
    if sys.platform != "win32":
        return None
    import ctypes

    def times():
        idle, kern, user = (ctypes.c_ulonglong() for _ in range(3))
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
        return idle.value, kern.value, user.value

    i0, k0, u0 = times()
    time.sleep(seconds)
    i1, k1, u1 = times()
    total = (k1 - k0) + (u1 - u0)                                   # kernel time includes idle time
    return None if total <= 0 else round(1.0 - (i1 - i0) / total, 4)


def machine(device: str) -> dict:
    import numpy as np
    import torch

    import rmf
    from rmf.device import device_report, resolve_device

    dev = resolve_device(device)
    out = {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
           "logical_cpus": os.cpu_count(), "ram_bytes": total_ram_bytes(), "python": platform.python_version(),
           "numpy": np.__version__, "torch": str(torch.__version__), "torch_threads": torch.get_num_threads(),
           "rmf": rmf.__version__, "device": str(dev)}
    if dev.type == "cuda":
        rep = device_report(dev)
        out["device_report"] = {k: rep.get(k) for k in ("device", "name", "hip_version", "cuda_version", "total_memory")
                                if k in rep}
        out["gpu_name"] = torch.cuda.get_device_name(dev)
        out["gpu_total_memory_bytes"] = int(torch.cuda.get_device_properties(dev).total_memory)
    try:
        out["git_commit"] = subprocess.run(["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=str(HERE),
                                           capture_output=True, text=True, timeout=30, check=True).stdout.strip()
        out["git_dirty"] = bool(subprocess.run(["git", "--no-optional-locks", "status", "--porcelain",
                                                "--untracked-files=no"], cwd=str(HERE), capture_output=True, text=True,
                                               timeout=30, check=True).stdout.strip())
    except Exception:  # noqa: BLE001 - not a checkout
        out["git_commit"] = None
    return out


# --------------------------------------------------------------------------------------------------------------------- child 2
def _two_market_store(n: int, bars: int):
    """``bench_infer.synthetic_store`` with the instruments alternately in the two trained markets (SYNA / SYNB), so that
    a REL artifact's relational path reads peers of a known market."""
    import bench_infer as BI
    from rmf.ids import MetaTable
    from rmf.store import Store

    store, sids = BI.synthetic_store(n, bars)
    recs = store.meta.to_records()
    for i, r in enumerate(sorted(recs, key=lambda r: r["instrument_id"])):
        r["calendar_id"] = ("SYNA", "SYNB")[i % 2]
    return Store(store.name, MetaTable.from_records(recs), {s: store.data(s) for s in sids}), sids


def one_infer(args, case: str) -> dict:
    import torch

    import bench_infer as BI
    from rmf import api
    from rmf import latvora as L
    from rmf import smoke as S
    from rmf.features import FeatureConfig
    from rmf.ids import MetaTable
    from rmf.security import check_artifact_file
    from rmf.store import Store
    from rmf.trainer import peak_ram_bytes

    spec = parse_spec(case)
    dev = api.resolve_device(args.device)
    threads = torch.get_num_threads()
    row: dict = {**spec, "device": str(dev)}
    with tempfile.TemporaryDirectory(prefix="rmf-resource-") as tmp:
        bars, inst = S.load_smoke_bars(BAR)
        Store.build(bars, MetaTable.from_dict(inst), name="rmf-resource").save(Path(tmp) / "store")
        split = {"train_start": S.grid_iso(BAR, 0.0), "train_end": S.grid_iso(BAR, 0.6),
                 "validation_start": S.grid_iso(BAR, 0.6), "validation_end": S.grid_iso(BAR, 0.8)}
        extra = {**S.EXTRA, "train.max_epochs": 1, "train.deterministic": dev.type == "cpu"}
        t = time.perf_counter()
        rep = L.train(spec["variant"], BAR, panels=[{"name": S.PANEL, "path": str(Path(tmp) / "store"), "bar_seconds": BAR}],
                      split=split, out_dir=Path(tmp) / "run", device=args.device, extra=extra, external=True,
                      size=None if spec["size"] == "core" else spec["size"], policy=spec["policy"],
                      rel_size=spec["rel_size"], preset="core")
        row["train_one_epoch_s"] = round(time.perf_counter() - t, 2)
        art = Path(rep["artifact"])
        info = check_artifact_file(art)
        row.update(profile=rep["profile"], params=info["n_values"], artifact_bytes=info["file_bytes"],
                   artifact_header_bytes=info["header_bytes"], artifact_tensor_bytes=info["tensor_bytes"])
        if spec["variant"] == "REL":
            row["markets_fitted"] = rep["steps"]["rel"]["markets_fitted"]
        members = api.load_members(str(art), dev)
    torch.set_num_threads(threads)
    row["torch_threads_predict"] = torch.get_num_threads()
    n = max(args.universe, max(args.targets))
    store, sids = _two_market_store(n, args.bars) if spec["variant"] == "REL" else BI.synthetic_store(n, args.bars)
    fcfg = FeatureConfig(**members[0].art.configs["feature"])
    qs = [api.Query(int(d), int(h)) for d, h in members[0].art.configs["data"]["eval_dh"]]
    asof = max(int(store.data(s).available[-1]) for s in sids)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    b = BI.Bench(case, members, store, sids, qs, fcfg, asof, args.repeat, device=args.device,
                 context=None if spec["variant"] == "REL" else ())
    b.build_state(args.tail_bars)
    b.run_sizes(list(args.targets), 0)
    row["latency"] = [{k: r[k] for k in ("case", "targets", "queries", "path", "ms", "note")} for r in b.rows
                      if r["path"].startswith(("cold", "warm"))]
    row["peak_rss_mib"] = (peak_ram_bytes() or 0) / 2 ** 20
    if dev.type == "cuda":
        row["cuda_peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20
    return row


# --------------------------------------------------------------------------------------------------------------------- parent
def run_guarded(cmd, timeout: float, min_free: int) -> tuple[subprocess.CompletedProcess | None, dict]:
    """Run ``cmd``; stop it when the free commit memory falls below ``min_free`` bytes.  Returns ``(result or None,
    {"min_free_commit_bytes", "stopped"})``."""
    p = subprocess.Popen([str(c) for c in cmd], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True)
    seen = {"min_free_commit_bytes": free_commit_bytes(), "stopped": None}
    done = threading.Event()

    def watch():
        while not done.wait(0.5):
            f = free_commit_bytes()
            if f is None:
                continue
            if seen["min_free_commit_bytes"] is None or f < seen["min_free_commit_bytes"]:
                seen["min_free_commit_bytes"] = f
            if f < min_free:
                seen["stopped"] = f"free commit memory fell to {f / GIB:.1f} GB (< {min_free / GIB:.0f} GB): child stopped"
                p.kill()
                return

    th = threading.Thread(target=watch, daemon=True)
    th.start()
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        out, err = p.communicate()
        seen["stopped"] = f"timeout after {timeout:.0f} s: child stopped"
    finally:
        done.set()
        th.join()
    return subprocess.CompletedProcess(p.args, p.returncode, out, err), seen


def _failed(r, seen) -> dict:
    return {"failed": True, "returncode": r.returncode, "stopped": seen["stopped"],
            "stderr": (r.stderr or "").strip().splitlines()[-5:]}


def bench_size_case(args, spec: dict, tmp: Path) -> dict:
    out = tmp / f"bench_size_{spec['case'].replace('/', '_').replace(':', '_').replace('+', '_')}.json"
    cmd = [sys.executable, HERE / "bench_size.py", "--device", args.device, "--sizes", spec["size"], "--variant",
           spec["variant"], "--bar-seconds", str(BAR), "--batch", str(args.batch), "--window", str(args.window),
           "--queries", str(args.queries), "--repeat", str(args.repeat), "--json", out]
    cmd += (["--policy", spec["policy"]] if spec["policy"] else []) + (["--rel-size", spec["rel_size"]] if spec["rel_size"]
                                                                       else [])
    r, seen = run_guarded(cmd, args.timeout, int(args.min_free_commit_gb * GIB))
    if not out.is_file() or seen["stopped"]:
        return {**_failed(r, seen), "min_free_commit_bytes": seen["min_free_commit_bytes"]}
    rows = json.loads(out.read_text(encoding="utf-8"))["rows"]
    return {"baseline": rows[0], "case": rows[-1], "min_free_commit_bytes": seen["min_free_commit_bytes"]}


def infer_case(args, spec: dict) -> dict:
    cmd = [sys.executable, Path(__file__).resolve(), "--device", args.device, "--universe", str(args.universe),
           "--bars", str(args.bars), "--repeat", str(args.repeat), "--tail-bars", str(args.tail_bars),
           "--targets", *[str(n) for n in args.targets], "--one-infer", spec["case"]]
    r, seen = run_guarded(cmd, args.timeout, int(args.min_free_commit_gb * GIB))
    lines = [ln for ln in (r.stdout or "").splitlines() if ln.startswith("RESOURCE ")]
    if r.returncode != 0 or not lines or seen["stopped"]:
        return {**_failed(r, seen), "min_free_commit_bytes": seen["min_free_commit_bytes"]}
    return {**json.loads(lines[-1][len("RESOURCE "):]), "min_free_commit_bytes": seen["min_free_commit_bytes"]}


def latency_of(row: dict, n: int, path: str):
    for r in row.get("latency") or []:
        if r["targets"] == n and r["path"].startswith(path):
            return r["ms"]
    return None


def fmt(v, spec: str = ".1f", none: str = "not measured") -> str:
    return none if v is None else format(v, spec)


def table_rows(rows: list[dict], targets) -> list[list[str]]:
    out = []
    for r in rows:
        bs, inf = r.get("bench_size") or {}, r.get("infer") or {}
        c = bs.get("case") or {}
        bad = [x for x in (bs, c, inf) if x.get("failed")]
        if r.get("skipped") or bad:
            why = r.get("skipped") or "; ".join(str(x.get("stopped") or f"exit {x.get('returncode')}") for x in bad)
            out.append([r["case"], "FAILED" if bad else "NOT RUN", why, *[""] * (5 + 2 * len(targets))])
            continue
        peak = max(c.get("peak_rss_mib") or 0, inf.get("peak_rss_mib") or 0) or None
        vram = [x for x in (c.get("cuda_peak_alloc_mib"), inf.get("cuda_peak_alloc_mib")) if x is not None]
        out.append([r["case"], f"{inf.get('params', c.get('params', 0)):,}", fmt(peak, ".0f"),
                    fmt(max(vram) if vram else None, ".0f", "n/a (cpu)"), fmt(c.get("train_step_ms"), ".2f"),
                    fmt(c.get("forward_ms"), ".2f"), fmt(inf.get("train_one_epoch_s"), ".1f")]
                   + [fmt(latency_of(inf, n, "cold")) for n in targets] + [fmt(latency_of(inf, n, "warm")) for n in targets]
                   + [f"{inf.get('artifact_bytes', 0):,}"])
    return out


def markdown(doc: dict) -> str:
    m, c, targets = doc["machine"], doc["conditions"], doc["conditions"]["targets"]
    head = (["case", "params", "peak process memory MiB", "peak VRAM MiB", "train step ms", "forward ms",
             "1 epoch (smoke bars) s"]
            + [f"predict {n} cold ms" for n in targets] + [f"predict {n} warm ms" for n in targets] + ["artifact bytes"])
    busy = [r.get("cpu_busy_before") for r in doc["rows"] if r.get("cpu_busy_before") is not None]
    nq = next((x["queries"] for r in doc["rows"] for x in ((r.get("infer") or {}).get("latency") or [])), None)
    lines = [f"# LATVORA-1 resource table, device {c['device']} ({doc['created_at']})", "",
             f"Machine: {m['platform']}; {m['processor']}; {m['logical_cpus']} logical CPUs; RAM "
             f"{fmt((m['ram_bytes'] or 0) / GIB if m['ram_bytes'] else None, '.1f')} GiB; Python {m['python']}; "
             f"torch {m['torch']} ({m['torch_threads']} CPU threads); numpy {m['numpy']}; rmf {m['rmf']}; device "
             f"{m['device']}" + (f" ({m.get('gpu_name')}, {m['gpu_total_memory_bytes'] / GIB:.1f} GiB)"
                                 if m.get("gpu_name") else "") + f"; git {m.get('git_commit')}"
             + (" (tracked files modified)" if m.get("git_dirty") else "") + ".", "",
             f"Conditions: hourly release profile; training step on a synthetic batch of {c['batch']} rows x {c['window']} "
             f"bars x {c['queries']} queries (median of {c['repeat']}); one training epoch on the bundled smoke bars "
             f"(8 hourly instruments, 2 markets); prediction on a synthetic universe of {c['universe']} hourly streams x "
             f"{c['bars']} bars, every evaluation query of the profile ({fmt(nq, 'd')} per "
             f"target), SELF without context, REL with every stream as context; median of {c['repeat']} calls; cold "
             "= features over the store, warm = from a FeatureState; peak process memory = the larger of the two child "
             "processes' peak resident sets; params = the trained artifact's tensors (vocabulary of the smoke bars: 2 markets, "
             "so REL = SELF + 60 at the core); peak VRAM = torch.cuda.max_memory_allocated (the allocator's peak, not the "
             f"driver's). The machine was otherwise idle: no other job ran (release lead); measured CPU busy share in the "
             f"second before each case {fmt(min(busy) * 100 if busy else None, '.1f')}-"
             f"{fmt(max(busy) * 100 if busy else None, '.1f')} %. A case is stopped if free commit memory would fall "
             f"below {c['min_free_commit_gb']:.0f} GB.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in table_rows(doc["rows"], targets)]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", required=True, choices=["cpu", "cuda"])
    ap.add_argument("--out", default=None, help="a NEW directory for resource_table.json / .md")
    ap.add_argument("--cases", nargs="+", default=list(DEFAULT_CASES))
    ap.add_argument("--targets", type=int, nargs="+", default=[1, 100, 1000])
    ap.add_argument("--universe", type=int, default=1000)
    ap.add_argument("--bars", type=int, default=800, help="hourly bars per synthetic prediction stream")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--tail-bars", type=int, default=256, help="rows per stream the FeatureState keeps (the release "
                                                                "networks read 130 at the hourly bar size)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--queries", type=int, default=3)
    ap.add_argument("--min-free-commit-gb", type=float, default=15.0)
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds per child process")
    ap.add_argument("--one-infer", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.one_infer:
        print("RESOURCE " + json.dumps(one_infer(args, args.one_infer), sort_keys=True), flush=True)
        return 0
    if not args.out:
        ap.error("--out is required")
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        print(f"request error: {out} exists and is not empty", file=sys.stderr)
        return 2
    specs = [parse_spec(c) for c in args.cases]
    out.mkdir(parents=True, exist_ok=True)
    doc = {"schema": SCHEMA, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "machine": machine(args.device),
           "conditions": {k: getattr(args, k) for k in ("device", "targets", "universe", "bars", "repeat", "batch",
                                                        "window", "queries", "tail_bars", "min_free_commit_gb")}
           | {"bar_seconds": BAR, "cases": args.cases},
           "rows": []}
    print(f"resource_table  device {args.device}  cases {args.cases}  out {out}", flush=True)
    min_free = int(args.min_free_commit_gb * GIB)
    with tempfile.TemporaryDirectory(prefix="rmf-resource-table-") as tmp:
        for spec in specs:
            t = time.perf_counter()
            row = {"case": spec["case"], "spec": spec, "cpu_busy_before": cpu_busy_share(),
                   "free_commit_before_bytes": free_commit_bytes()}
            if row["free_commit_before_bytes"] is not None and row["free_commit_before_bytes"] < min_free:
                row["skipped"] = f"free commit memory {row['free_commit_before_bytes'] / GIB:.1f} GB < {args.min_free_commit_gb:.0f} GB"
            else:
                row["bench_size"] = bench_size_case(args, spec, Path(tmp))
                row["infer"] = infer_case(args, spec)
            row["seconds"] = round(time.perf_counter() - t, 1)
            doc["rows"].append(row)
            ok = not (row.get("skipped") or row.get("bench_size", {}).get("failed") or row.get("infer", {}).get("failed"))
            print(f"  {'done' if ok else 'FAILED/STOPPED'}  {spec['case']}  {row['seconds']:.0f} s  "
                  f"free commit before {(row['free_commit_before_bytes'] or 0) / GIB:.1f} GB", flush=True)
            (out / "resource_table.json").write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8")
    (out / "resource_table.json").write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8")
    (out / "resource_table.md").write_text(markdown(doc), encoding="utf-8")
    print(markdown(doc))
    bad = [r for r in doc["rows"] if r.get("skipped") or r.get("bench_size", {}).get("failed")
           or r.get("infer", {}).get("failed")]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
