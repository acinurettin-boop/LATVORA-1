#!/usr/bin/env python
"""bench_size.py - parameters, step time and peak memory of LATVORA-1 networks of several sizes.

    python rmf/scripts/bench_size.py --device cpu [--sizes core 1m 10m] [--variant SELF] [--policy width]
        [--rel-size default] [--bar-seconds 3600] [--batch 256] [--window 64] [--queries 3] [--repeat 5] [--json <new file>]
    python rmf/scripts/bench_size.py --device cuda --sizes core 1m 10m --repeat 3          # a short smoke on the GPU

A measurement script, not a test.  Nothing is written unless ``--json`` names a NEW file; no data is read (synthetic
batches: ``rmf.synthetic.random_batch``), nothing is trained beyond the timed steps.  It measures COST, not quality: no
gain from size is measured anywhere (``rmf.profiles.SIZED_MEASUREMENT``).

For every size (``core`` | ``w<N>`` | a parameter count such as ``1m`` / ``10m``; ``rmf.sizing``) the release profile of
the member is resolved to explicit keys exactly as a training does (``rmf.profiles.release_profile``), the network is built
at the plan's nominal vocabulary sizes and one synthetic batch of ``--batch`` rows x ``--window`` bars x ``--queries``
queries is run:

* ``params``        the real count of the built network (``Net.param_report``), with the per-block split;
* ``forward``       inference mode, ``torch.no_grad()``: median wall time of ``--repeat`` calls after two un-timed ones;
* ``train step``    training mode (the profile's dropout live): forward + the trainer's loss + backward + one AdamW step
                    (the profile's learning rate and weight decay): median wall time of ``--repeat`` steps after two;
* ``peak memory``   CPU: the peak resident set of a process that imported torch, built THIS network and ran THIS case and
                    nothing else (every size runs in its own child process; ``trainer.peak_ram_bytes``), next to the same
                    number for a process that only imported torch and built the batch (``baseline``);
                    ``cuda``: ``torch.cuda.max_memory_allocated`` of the case (the allocator's peak, not the process).

The times are those of this machine under whatever else it is running; a case that fails is printed as failed, never
estimated.  ``--device`` is honoured strictly (``rmf.device.resolve_device``: no fallback).  One process touches the
device at a time: the children run one after another.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def resolved(net_s) -> dict:
    """The size-bearing keys of a resolved ``net`` section (the encoder's only with an encoder, the hidden term's only
    with one)."""
    out = {k: net_s[k] for k in ("scale_hidden", "scale_layers") if k in net_s}
    if net_s.get("scale_encoder", "none") != "none":
        out.update({k.replace("scale_encoder", "enc"): net_s[k] for k in (
            "scale_encoder", "scale_encoder_width", "scale_encoder_depth", "scale_encoder_heads", "scale_encoder_ff_dim",
            "scale_encoder_latents") if k in net_s})
    if int(net_s.get("rel_hidden", 0)) > 0:
        out.update({k: net_s[k] for k in ("rel_hidden", "rel_layers")})
    return out


def run_case(args, size) -> dict:
    """One size in THIS process: build, time, measure.  ``size=None``: the baseline (torch + the batch only)."""
    import torch

    from rmf import profiles as P
    from rmf import sizing as Z
    from rmf.device import device_report, resolve_device
    from rmf.models.net import Net, NetConfig
    from rmf.synthetic import batch_loss, random_batch
    from rmf.trainer import peak_ram_bytes

    dev = resolve_device(args.device)
    sources = {float(args.source): "fine"} if args.source else None
    rel = None if args.variant == "SELF" or args.rel_size in (None, "none") else args.rel_size
    kw = dict(size=None if size in (None, "core") else size, policy=args.policy, rel_size=rel)
    prof = P.release_profile(args.variant, args.bar_seconds, sources=sources, **kw)
    net_s, feat = P._sections(prof)
    dims = Z.make_dims(feat)
    ncfg = NetConfig.from_dict({**net_s, "cat_vocab_sizes": [dims["n_classes"], 2, dims["n_groups"], 2, 2],
                                "n_features": dims["n_features"], "n_q": dims["n_q"],
                                **({"slot_season": True} if dims.get("slot_season") else {})})
    batch = random_batch(ncfg, args.batch, args.window, args.queries, seed=0, device=dev,
                         pair_window=int(prof.get("data.pair_window", 128)))
    out: dict = {"size": "baseline" if size is None else str(size), "variant": args.variant, "policy": Z.policy_name(args.policy)
                 if size not in (None, "core") else None, "device": str(dev), "batch": args.batch, "window": args.window,
                 "queries": args.queries, "bar_seconds": args.bar_seconds, "torch_threads": torch.get_num_threads()}
    if size is None:
        out["peak_rss_mib"] = (peak_ram_bytes() or 0) / 2 ** 20
        return out

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    def timed(fn) -> float:
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        return 1e3 * (time.perf_counter() - t0)

    torch.manual_seed(11)
    net = Net(ncfg, seed=11).to(dev)
    rep = net.param_report()
    out.update(params=rep["total"], blocks=rep["blocks"], profile=P.profile_name(args.variant, args.bar_seconds, kw["size"], rel,
                                                                                 args.policy),
               net=resolved(net_s),
               lr=float(prof["train.lr"]), weight_decay=float(prof["train.weight_decay"]))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    # ---- forward
    net.eval()

    def forward():
        with torch.no_grad():
            net(batch)

    for _ in range(2):
        forward()
    out["forward_ms"] = statistics.median(timed(forward) for _ in range(args.repeat))
    # ---- one training step
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=out["lr"], weight_decay=out["weight_decay"])
    losses = []

    def step():
        loss, _ = batch_loss(net, batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))

    for _ in range(2):
        step()
    out["train_step_ms"] = statistics.median(timed(step) for _ in range(args.repeat))
    out["loss_first"], out["loss_last"], out["finite"] = losses[0], losses[-1], all(x == x and abs(x) != float("inf")
                                                                                   for x in losses)
    if dev.type == "cuda":
        out["cuda_peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20
        out["device_report"] = {k: v for k, v in device_report(dev).items() if k in ("device", "torch_version", "hip_version")}
    out["peak_rss_mib"] = (peak_ram_bytes() or 0) / 2 ** 20
    out["tensor_mib"] = 4 * rep["total"] / 2 ** 20                    # float32 parameters; AdamW keeps two more copies
    return out


def child(args, size) -> dict:
    """Run one case in its own process (its peak memory is its own) and read its JSON line."""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--device", args.device, "--variant", args.variant,
           "--bar-seconds", str(args.bar_seconds), "--batch", str(args.batch), "--window", str(args.window),
           "--queries", str(args.queries), "--repeat", str(args.repeat), "--one", "baseline" if size is None else str(size)]
    if args.policy:
        cmd += ["--policy", args.policy]
    if args.rel_size:
        cmd += ["--rel-size", args.rel_size]
    if args.source:
        cmd += ["--source", str(args.source)]
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=args.timeout)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("BENCH ")]
    if r.returncode != 0 or not lines:
        return {"size": "baseline" if size is None else str(size), "failed": True, "returncode": r.returncode,
                "stderr": r.stderr.strip().splitlines()[-3:]}
    return json.loads(lines[-1][len("BENCH "):])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", required=True, help="cpu | cuda (honoured strictly, no fallback)")
    ap.add_argument("--sizes", nargs="+", default=["core", "1m", "10m"], help="core | w<N> | a parameter count (1m, 10m, ...)")
    ap.add_argument("--variant", default="SELF", choices=["SELF", "REL"])
    ap.add_argument("--policy", default=None, choices=["width", "balanced"], help="how a size is spent (default: width)")
    ap.add_argument("--rel-size", default=None, help="REL: the relational hidden term (none | default | w<N> | a count)")
    ap.add_argument("--bar-seconds", type=float, default=3600.0)
    ap.add_argument("--source", type=float, default=None, help="bar size of a finer realised-variance source (as the hourly "
                                                                   "pilot: 900); adds its query scalars")
    ap.add_argument("--batch", type=int, default=256, help="rows of the synthetic batch")
    ap.add_argument("--window", type=int, default=64, help="bars per row")
    ap.add_argument("--queries", type=int, default=3, help="(d, h) queries per row")
    ap.add_argument("--repeat", type=int, default=5, help="timed calls per measurement (median)")
    ap.add_argument("--timeout", type=float, default=1800.0, help="seconds per case")
    ap.add_argument("--json", default=None, help="write the rows to this NEW file")
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)       # internal: run this one case here, print its JSON
    args = ap.parse_args(argv)
    if args.one is not None:
        row = run_case(args, None if args.one == "baseline" else args.one)
        print("BENCH " + json.dumps(row, sort_keys=True), flush=True)
        return 0
    if args.json and Path(args.json).exists():
        print(f"{args.json} exists (results are never overwritten)", file=sys.stderr)
        return 2
    print(f"bench_size: variant {args.variant}, bar {args.bar_seconds:g} s, device {args.device}, batch {args.batch} rows x "
          f"{args.window} bars x {args.queries} queries, median of {args.repeat}", flush=True)
    rows = [child(args, None)]
    base = rows[0].get("peak_rss_mib")
    print(f"  baseline (torch + the batch, no network): peak RSS {base:.0f} MiB" if base else f"  baseline FAILED: {rows[0]}",
          flush=True)
    print("  size      params      forward     train step   peak memory                  resolved", flush=True)
    for size in args.sizes:
        r = child(args, size)
        rows.append(r)
        if r.get("failed"):
            print(f"  {size:<8}  FAILED (exit {r['returncode']}): {' | '.join(r['stderr'])}", flush=True)
            continue
        mem = (f"cuda alloc {r['cuda_peak_alloc_mib']:8.1f} MiB" if "cuda_peak_alloc_mib" in r
               else f"RSS {r['peak_rss_mib']:7.0f} MiB (+{r['peak_rss_mib'] - (base or 0):.0f})")
        print(f"  {size:<8}{r['params']:>10,}  {r['forward_ms']:8.2f} ms  {r['train_step_ms']:8.2f} ms   {mem:<27}  {r['net']}"
              + ("" if r["finite"] else "   NON-FINITE LOSS"), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps({"rows": rows}, indent=1, sort_keys=True), encoding="utf-8")
        print(f"  written: {args.json}", flush=True)
    return 1 if any(r.get("failed") or r.get("finite") is False for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
