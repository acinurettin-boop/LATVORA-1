#!/usr/bin/env python
"""bench_infer.py - latency and memory of the inference engine.

    python rmf/scripts/bench_infer.py --device cpu|cuda [--sizes 1 100 1000 5000] [--universe 5000] [--bars 400]
        [--repeat 5] [--before-max 1000] [--no-rel] [--rel-universe 1000] [--rel-bars 400] [--no-real]
        [--real-store data/stores/hourly] [--real-cut 2024-01-01T00:00:00+00:00]
        [--real-artifact runs/full/h1_shprv/pilot_hourly/H1/D-self/s11/model.rmf] [--json <new file>]
    python rmf/scripts/bench_infer.py --device cpu --legacy-src <dir> [--sizes 1 100 1000 5000]

``--device cuda``: the networks run on the GPU (``rmf.device.resolve_device``: no fallback, a missing GPU is an error;
the device report and the GPU's peak memory are printed); features, the state and the numbers stay CPU work.  The tiny
trainings always run on CPU and, being deterministic, set torch's CPU threads to 1 for the process (printed before the
rows).  ``[synthetic REL]``: ``--rel-universe`` daily streams in four markets (``calendar_id`` = market, a common shock
per market), a tiny pooled SELF network on 8 streams per market and its relational head (``net.rel="xs"``,
``api.train_relational``); requests use context None (the peers), so the warm path snapshots every stream.

A measurement script, not a test.  Nothing is written unless ``--json`` names a NEW file; stores and runs are only read.

What is measured (``--device``; the process is warm: artifacts loaded once, one un-timed call before every timed series):

* ``cold``   ``api.predict(members, Store, ...)``: ``features.prepare`` over the whole history of every stream of the store,
             the physical truncation at the as-of, the batch, the model, the numbers;
* ``warm``   ``api.predict(members, None, ..., state=FeatureState)``: the same request served from the last rows of an
             incremental feature state (``rmf.state``) -- no feature pass over the history;
* ``before`` the SAME cold request with ONE batch for all targets and the per-row scalar numbers ``api._numbers`` (the
             reference function kept in ``rmf.api``): an emulation, inside the current code, of the per-row cost the limits
             audit (#5) measured; one call, up to ``--before-max`` targets.  It does NOT bring back the sampler's
             ``[targets, targets, 5]`` category grid (the sampler gathers per row now) -- for the earlier code as it was,
             see ``--legacy-src`` below;
* the state itself: ``FeatureState.from_store`` (once), one ``append`` of one new bar for every stream, save / load.

For every (targets x queries) case: median wall time of ``--repeat`` calls and the peak of the Python / numpy allocations
of ONE call (``tracemalloc``; a separate, un-timed call -- tracing slows Python down; it is not the process RSS and does
not see torch's own allocations).  The warm rows are checked against the cold rows of the same request (every field and
number; ``data_version`` only when the state was not appended to) and the check's result is printed.

Columns of the last table: measured / designed / not tried.  A size that was not run is printed as
"not tried", never estimated.

Synthetic universe: ``--universe`` hourly streams of ``--bars`` bars (one market, 24x7), a tiny pooled SELF network trained
on eight of them (schema-v2 artifact, six evaluation cells); every other stream is an UNSEEN target.  Real data: the store
``--real-store`` loaded cut at ``--real-cut`` (16 streams for ``data/stores/hourly``) with the artifact ``--real-artifact``
(its ``feature.rv_store`` is resolved from the repository root, as ``features.resolve_rv_store`` does); sizes above the
number of streams of the store are "not tried".

``--legacy-src <dir>``: measure ``api.predict`` of ANOTHER source tree on the same synthetic universe (cold path, one
call and one traced call per size) -- the real "before".  ``<dir>`` holds an exported tree, e.g.
``git archive <revision> rmf/src rmf/configs configs | tar -x -C <dir>`` (the working tree is not touched); the child
process imports ``rmf`` from ``<dir>/rmf/src`` only.  Pointing it at the repository root runs the same one-call procedure
on the working tree (the like-for-like "after").  ``--legacy-trace-max`` bounds the sizes whose call is also traced.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

LEGACY_ENV = "RMF_BENCH_LEGACY_SRC"      # set in the child process of --legacy-src: import rmf from that tree instead
sys.path.insert(0, str(Path(os.environ[LEGACY_ENV]) / "rmf" / "src") if os.environ.get(LEGACY_ENV)
                else str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
H = 3600.0
H_NS = int(H * 1e9)
PANEL = "P-BENCH"


# --------------------------------------------------------------------------------------------------------------------
def synthetic_store(n_streams: int, n_bars: int, seed: int = 5):
    """An hourly 24x7 universe built directly as ``StreamData`` (no bars table): ``(Store, stream ids)``."""
    from rmf.ids import MetaTable, stream_id
    from rmf.store import Store, StreamData
    from rmf.synthetic import T0_NS

    rng = np.random.default_rng(seed)
    names = [f"SYN:B{i:05d}:USD" for i in range(n_streams)]
    meta = MetaTable.from_dict({"instruments": [
        {"instrument_id": n, "economic_id": n, "asset_class": "crypto", "quote_currency": "USD", "venue": "SYN",
         "calendar_id": "24x7", "volume_kind": "base", "price_adjustment": "none", "roll_policy": None,
         "effective_from_ns": int(T0_NS), "effective_to_ns": None, "available_at_ns": int(T0_NS), "revision_id": 0}
        for n in names]})
    ct = T0_NS + (np.arange(n_bars, dtype=np.int64) + 1) * H_NS
    hour = (ct % (24 * H_NS)) // H_NS
    sig = 0.004 * np.where((hour >= 12) & (hour < 18), 2.0, 1.0)
    streams = {}
    for i, n in enumerate(names):
        c = 50.0 * (1 + i % 97) * np.exp(np.cumsum(sig * rng.standard_normal(n_bars)))
        o = np.concatenate([[c[0]], c[:-1]])
        ohlcv = np.column_stack([o, np.maximum(o, c) * 1.0003, np.minimum(o, c) * 0.9997, c, np.full(n_bars, 1.0e3)])
        streams[stream_id(n, H)] = StreamData(n, H, ct.copy(), ct.copy(), np.zeros(n_bars, dtype=np.int32), ohlcv,
                                              np.ones(n_bars, dtype=bool), False, ct.copy())
    return Store("bench", meta, streams), sorted(streams)


def train_tiny(store, sids, out_dir: Path, n_bars: int):
    """A tiny pooled SELF network on eight streams of the universe (seconds on CPU); returns the artifact path."""
    from rmf import calibration, trainer
    from rmf.config import load_config
    from rmf.store import Store
    from rmf.synthetic import T0_NS

    def iso(k):
        return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime((T0_NS + k * H_NS) / 1e9))

    small = Store("bench-train", store.meta, {s: store.data(s) for s in sids[:8]})
    a, b = int(n_bars * 0.6), int(n_bars * 0.85)
    grid = [[0, 1], [0, 2], [0, 4], [1, 1], [1, 2], [1, 4]]
    builtin = getattr(calibration, "EQUAL_EVAL_DH", None)       # a panel no weight file names
    weights = None if builtin else calibration.ProtocolWeights({(PANEL, d, h): 1.0 for d, h in grid if d == 1})
    cfg = load_config({
        "schema_version": "rmf-config/v1",
        "data": {"lookback": 16, "context_lookback": 16, "pair_window": 32, "min_observed": 8, "horizon_max": 4,
                 "eval_dh": grid, "batch": 64, "horizons_per_step": 2,
                 "delays": [0, 1], "row_stride": 4, "placebo": {"shift_min_bars": 5, "shift_max_bars": 40}},
        "feature": {"slot_season": True, "calendar_har": True, "seasonality": True, "extra_scale_features": True},
        "net": {"family": "D", "mode": "self", "d_model": 16, "heads": 2, "layers": 2, "r_latent": 4, "mixture_k": 3,
                "pair_min_obs": 8, "dropout": 0.0, "head_shape": "pooled", "loc_mode": "structured", "head_scale": "unit"},
        "train": {"max_epochs": 1, "patience": 5, "warmup_steps": 5, "seed": 11, "deterministic": True},
        **({"calibration": {"weights_version": builtin}} if builtin else {}),
        "label": {"span_slack_seconds": 0.0}, "artifact": {"schema": "v2"}, "device": {"name": "cpu"},
        "panels": [{"name": PANEL, "path": "<memory>", "bar_seconds": H}],
        "split": {"train_start": iso(0), "train_end": iso(a), "validation_start": iso(a), "validation_end": iso(b)},
    }, command="train")
    trainer.train(cfg, out_dir, device="cpu", store=small, weights=weights)
    return out_dir / "model.rmf"


# --------------------------------------------------------------------------------------------------------------------
def timed(fn, repeat: int):
    """``(median ms, last result)`` of ``repeat`` calls after one un-timed call."""
    fn()
    ts, out = [], None
    for _ in range(max(1, repeat)):
        t = time.perf_counter()
        out = fn()
        ts.append(1e3 * (time.perf_counter() - t))
    return statistics.median(ts), out


def peak_mb(fn) -> float:
    """Peak of the Python / numpy allocations of ONE call, in MiB (tracemalloc; not the process RSS)."""
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        fn()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return (peak - base) / 2**20


def rows_json(preds, drop=()) -> str:
    out = []
    for p in preds:
        d = p.to_dict(include_distribution=True)
        d["extra"] = list(p.extra_warnings)
        out.append({k: v for k, v in d.items() if k not in drop})
    return json.dumps(out, sort_keys=True)


def numbers_rows_scalar(lw, loc, scl, confidence, threshold_bps=None):
    """``api.numbers_rows`` computed the EARLIER way: one row at a time through the scalar closed forms / bisection of
    ``api._numbers`` (the same values; the cost the limits audit measured as ~4 ms per row)."""
    from rmf import dist as D

    n = lw.shape[0]
    conf = np.broadcast_to(np.asarray(confidence, dtype=np.float64), (n,))
    thr = np.full(n, np.nan) if threshold_bps is None else np.broadcast_to(np.asarray(threshold_bps, dtype=np.float64), (n,))
    out = {k: np.full(n, np.nan) for k in ("expected_return", "q_lo", "q_med", "q_hi", "p_up", "arith_var", "p_above")}
    for i in range(n):
        a = (lw[i][None, :], loc[i][None, :], scl[i][None, :])
        out["expected_return"][i] = float(D.gmm_arith_mean_np(*a)[0])
        lo_p, hi_p = (1.0 - float(conf[i])) / 2.0, 1.0 - (1.0 - float(conf[i])) / 2.0
        for key, p in (("q_lo", lo_p), ("q_med", 0.5), ("q_hi", hi_p)):
            out[key][i] = float(np.asarray(D.gmm_quantile_np(*a, p)).reshape(-1)[0])
        out["p_up"][i] = float(np.asarray(D.gmm_prob_above_np(*a, np.zeros(1))).reshape(-1)[0])
        out["arith_var"][i] = float(D.gmm_arith_var_np(*a)[0])
        if np.isfinite(thr[i]):
            x = np.full(1, np.log1p(float(thr[i]) / 1e4))
            out["p_above"][i] = float(np.asarray(D.gmm_prob_above_np(*a, x)).reshape(-1)[0])
    return out


def synthetic_rel_store(n_streams: int, n_bars: int, n_markets: int = 4, seed: int = 9):
    """A daily multi-market universe for the relational (REL) case: ``n_markets`` markets (``calendar_id`` = the market,
    the REL group), each closing at its own hour, with a common daily shock per market that scales today's returns and
    the next bar's variance (so the peers' statistics carry information); ``(Store, stream ids)``."""
    from rmf.ids import MetaTable, stream_id
    from rmf.store import Store, StreamData
    from rmf.synthetic import T0_NS

    day_ns = 86_400 * 10**9
    rng = np.random.default_rng(seed)
    names = [f"SYN:R{i:05d}:USD" for i in range(n_streams)]
    market = [f"XM{i % n_markets}" for i in range(n_streams)]
    meta = MetaTable.from_dict({"instruments": [
        {"instrument_id": n, "economic_id": n, "asset_class": "equity", "quote_currency": "USD", "venue": "SYN",
         "calendar_id": m, "volume_kind": "base", "price_adjustment": "none", "roll_policy": None,
         "effective_from_ns": int(T0_NS), "effective_to_ns": None, "available_at_ns": int(T0_NS), "revision_id": 0}
        for n, m in zip(names, market)]})
    shock = rng.standard_normal((n_markets, n_bars))
    streams = {}
    for i, n in enumerate(names):
        g = i % n_markets
        logvar = shock[g] + 0.8 * np.concatenate([[0.0], shock[g, :-1]])
        r = 0.01 * np.exp(0.5 * logvar) * rng.standard_normal(n_bars)
        c = 50.0 * (1 + i % 97) * np.exp(np.cumsum(r))
        o = np.concatenate([[c[0]], c[:-1]])
        wig = np.abs(rng.standard_normal((2, n_bars))) * 0.003
        ct = T0_NS + (np.arange(n_bars, dtype=np.int64) + 1) * day_ns + (3 + 6 * g) * H_NS
        ohlcv = np.column_stack([o, np.maximum(o, c) * np.exp(wig[0]), np.minimum(o, c) * np.exp(-wig[1]), c,
                                 np.full(n_bars, 1.0e3)])
        streams[stream_id(n, 86400.0)] = StreamData(n, 86400.0, ct.copy(), ct.copy(), np.zeros(n_bars, dtype=np.int32),
                                                    ohlcv, np.ones(n_bars, dtype=bool), False, ct.copy())
    return Store("bench-rel", meta, streams), sorted(streams)


def train_tiny_rel(store, sids, out_dir: Path, n_bars: int, n_markets: int = 4):
    """A tiny pooled SELF network on 8 streams per market of the REL universe and its relational (``net.rel="xs"``)
    artifact (``api.train_relational``; seconds on CPU); returns the REL artifact path."""
    from rmf import api, trainer
    from rmf.calibration import ProtocolWeights
    from rmf.config import load_config
    from rmf.store import Store
    from rmf.synthetic import T0_NS

    day_ns = 86_400 * 10**9

    def iso(k):
        return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime((T0_NS + k * day_ns) / 1e9))

    keep = [s for i, s in enumerate(sids) if i < 8 * n_markets]
    small = Store("bench-rel-train", store.meta, {s: store.data(s) for s in keep})
    a, b = int(n_bars * 0.6), int(n_bars * 0.85)
    grid = [[0, 1], [0, 2], [0, 3], [1, 1], [1, 2], [1, 3]]
    panel = PANEL + "-REL"
    weights = ProtocolWeights({(panel, d, h): 1.0 for d, h in grid})

    def cfg(**rel):
        exp = {
            "schema_version": "rmf-config/v1",
            "data": {"lookback": 16, "context_lookback": 16, "pair_window": 32, "min_observed": 8, "horizon_max": 4,
                     "eval_dh": grid, "batch": 64, "horizons_per_step": 2, "delays": [0, 1],
                     "placebo": {"shift_min_bars": 5, "shift_max_bars": 40}},
            "feature": {"extra_scale_features": True, "calendar_har": True},
            "net": {"family": "D", "mode": "self", "d_model": 16, "heads": 2, "layers": 2, "r_latent": 4,
                    "mixture_k": 3, "pair_min_obs": 8, "dropout": 0.0, "head_shape": "pooled",
                    "loc_mode": "structured", "head_scale": "unit"},
            "train": {"max_epochs": 1, "patience": 5, "warmup_steps": 5, "seed": 11, "deterministic": True},
            "label": {"span_slack_seconds": 0.0}, "artifact": {"schema": "v2"}, "device": {"name": "cpu"},
            "panels": [{"name": panel, "path": "<memory>", "bar_seconds": 86400.0}],
            "split": {"train_start": iso(0), "train_end": iso(a), "validation_start": iso(a), "validation_end": iso(b)},
        }
        for k, v in rel.items():
            sec, key = k.split("__")
            exp[sec][key] = v
        return load_config(exp, command="train")

    trainer.train(cfg(), out_dir / "self", device="cpu", store=small, weights=weights)
    api.train_relational(out_dir / "self" / "model.rmf",
                         cfg(net__mode="relational", net__rel="xs", net__context_pool="none", data__xs_stats=True,
                             net__rel_min_peers=3, train__rel_min_group_rows=100),
                         out_dir / "rel", device="cpu", store=small, weights=weights)
    return out_dir / "rel" / "model.rmf"


class Bench:
    def __init__(self, label, members, store, sids, queries, fcfg, asof, repeat, sources=None, device="cpu", context=()):
        self.label, self.members, self.store, self.sids, self.qs = label, members, store, sids, queries
        self.fcfg, self.asof, self.repeat, self.sources = fcfg, asof, repeat, sources
        self.device = device
        self.context = None if context is None else list(context)   # [] = no context (SELF); None = every stream (REL)
        self.rows: list[dict] = []
        self.state = None

    def _kw(self):
        return dict(asof=self.asof, queries=self.qs, device=self.device, issued_at=self.asof)

    def cold(self, targets, **extra):
        from rmf import api

        return api.predict(self.members, self.store, targets, self.context, sources=self.sources, **self._kw(), **extra)

    def warm(self, targets):
        from rmf import api

        return api.predict(self.members, None, targets, self.context, state=self.state, **self._kw())

    def before(self, targets):
        from rmf import api

        keep = api.numbers_rows
        api.numbers_rows = numbers_rows_scalar
        try:
            return self.cold(targets, target_chunk=max(1, len(targets)))
        finally:
            api.numbers_rows = keep

    def add(self, case, n_targets, path, ms, mb, note=""):
        self.rows.append({"data": self.label, "case": case, "targets": n_targets, "queries": len(self.qs), "path": path,
                          "ms": ms, "peak_alloc_mb": mb, "note": note, "device": self.device})
        t = " not tried" if ms is None else f"{ms:10.1f} ms"
        m = ("not tried" if ms is None else "        -") if mb is None else f"{mb:9.1f} MiB"
        print(f"  {case:<26} {n_targets:>6} x {len(self.qs)}  {path:<34} {t:>13}  {m:>13}  {note}", flush=True)

    def build_state(self, tail_bars):
        from rmf.state import FeatureState

        t = time.perf_counter()
        self.state = FeatureState.from_store(self.store, self.fcfg, sources=self.sources, tail_bars=tail_bars)
        ms = 1e3 * (time.perf_counter() - t)
        mb = peak_mb(lambda: FeatureState.from_store(self.store, self.fcfg, sources=self.sources, tail_bars=tail_bars))
        self.add("state build (once)", len(self.sids), "FeatureState.from_store", ms, mb,
                 f"tail_bars={tail_bars}, {sum(self.state.n_bars(s) for s in self.sids)} bars")

    def run_sizes(self, sizes, before_max):
        for n in sizes:
            case = f"{n} target(s)"
            if n > len(self.sids):
                for path in ("cold (prepare over the store)", "warm (FeatureState)", "before (one batch + scalar rows)"):
                    self.add(case, n, path, None, None, f"the store holds {len(self.sids)} streams")
                continue
            targets = self.sids[:n]
            ms_c, cold = timed(lambda: self.cold(targets), self.repeat)
            ok = sum(p.status == "OK" for p in cold)
            self.add(case, n, "cold (prepare over the store)", ms_c, peak_mb(lambda: self.cold(targets)), f"OK rows {ok}/{len(cold)}")
            ms_w, warm = timed(lambda: self.warm(targets), self.repeat)
            same = rows_json(warm) == rows_json(cold)
            self.add(case, n, "warm (FeatureState)", ms_w, peak_mb(lambda: self.warm(targets)),
                     "rows == cold rows: " + ("yes (every field and number)" if same else "NO"))
            if n <= before_max:
                t = time.perf_counter()
                old = self.before(targets)
                ms_b = 1e3 * (time.perf_counter() - t)
                same_b = rows_json(old) == rows_json(cold)
                self.add(case, n, "before (one batch + scalar rows)", ms_b, None,
                         "1 call; rows == cold rows: " + ("yes" if same_b else "NO"))
            else:
                self.add(case, n, "before (one batch + scalar rows)", None, None, f"--before-max {before_max}")


def state_equals_prepare(state, store, fcfg, sources=None) -> tuple[bool, int]:
    """Every column of every stream of the state's tail against ``features.prepare`` (bit-equal?), and the rows compared."""
    from rmf.features import prepare

    prep = prepare(store, fcfg, sources=sources)
    snap = state.snapshot()
    n, ok = 0, True
    for sid, ps in prep.streams.items():
        ss = snap.streams[sid]
        m = ss.close_time.shape[0]
        n += m
        for col in ("close_time", "available", "logc", "vol", "X", "obs", "ohlc_present", "scale_state", "vol_fallback",
                    "vol_ref", "har_state", "rv_state", "slot_state", "funding_state", "ladder_state"):
            a, b = getattr(ps, col), getattr(ss, col)
            if a is None or b is None:
                ok &= a is None and b is None
                continue
            a = a[len(a) - m:]
            eq = ((a == b) | ((a != a) & (b != b))) if a.dtype.kind == "f" else (a == b)
            ok &= bool(eq.all()) and a.dtype == b.dtype
    return ok, n


def bench_append(b: Bench, store, cut_ns: int, label: str):
    """A state built from the store cut one bar earlier, then ONE append of the last bar of every stream; the appended
    state must serve the same rows as the cold path at the head."""
    from rmf.state import FeatureState
    from rmf.store import Store, StreamData

    def part(lo, hi, name):
        out = {}
        for sid in store.streams:
            sd = store.data(sid)
            m = (sd.available > lo) & (sd.available <= hi)
            if m.any():
                out[sid] = StreamData(sd.instrument_id, sd.bar_seconds, sd.close_time[m], sd.available[m], sd.revision[m],
                                      sd.ohlcv[m], sd.ohlc_present[m], False, sd.available[m].copy())
        return Store(name, store.meta, out)

    st = FeatureState.from_store(part(-1, cut_ns, "head-1"), b.fcfg, sources=b.sources, tail_bars=b.state.tail_bars)
    delta = part(cut_ns, np.iinfo(np.int64).max, "delta")
    t = time.perf_counter()
    got = st.append(delta)
    ms = 1e3 * (time.perf_counter() - t)
    keep, b.state = b.state, st
    try:
        same = rows_json(b.warm(b.sids[:min(len(b.sids), 100)]), drop=("data_version",)) == \
            rows_json(b.cold(b.sids[:min(len(b.sids), 100)]), drop=("data_version",))
    finally:
        b.state = keep
    b.add(label, len(store.streams), "FeatureState.append", ms, None,
          f"{got['bars']} new bars; rows after the append == cold rows: " + ("yes" if same else "NO"))


def legacy_main(args) -> int:
    """Child process of ``--legacy-src``: ``rmf`` is the exported tree; its cold ``api.predict`` on the synthetic universe."""
    import rmf
    from rmf import api
    from rmf.api import Query
    from rmf.trainer import peak_ram_bytes

    src = Path(os.environ[LEGACY_ENV]).resolve()
    assert Path(rmf.__file__).resolve().is_relative_to(src), f"rmf was imported from {rmf.__file__}, not from {src}"
    n_uni = max(args.sizes)
    print(f"[legacy] source tree {src}; synthetic universe {n_uni} hourly streams x {args.bars} bars, six queries")
    store, sids = synthetic_store(n_uni, args.bars)
    with tempfile.TemporaryDirectory() as tmp:
        members = api.load_members(train_tiny(store, sids, Path(tmp) / "model", args.bars), api.resolve_device("cpu"))
    qs = [Query(d, h) for d, h in members[0].art.scope["supported"][0]["dh"]][:6]
    asof = max(int(store.data(s).available[-1]) for s in sids)
    for n in args.sizes:
        targets = sids[:n]

        def call():
            return api.predict(members, store, targets, [], asof=asof, queries=qs, device="cpu", issued_at=asof)

        if n <= 100:
            call()
        rss0 = (peak_ram_bytes() or 0) / 2**20
        t = time.perf_counter()
        preds = call()
        ms = 1e3 * (time.perf_counter() - t)
        rss1 = (peak_ram_bytes() or 0) / 2**20
        ok = sum(p.status == "OK" for p in preds)
        # the traced call (Python-level tracing of every allocation) is run only where it takes seconds, not minutes
        mb = f"{peak_mb(call):9.1f} MiB" if n <= args.legacy_trace_max else "        -    "
        print(f"  {str(n) + ' target(s)':<26} {n:>6} x {len(qs)}  {'legacy cold (one call)':<34} {ms:10.1f} ms  {mb}  "
              f"OK rows {ok}/{len(preds)}; process peak RSS {rss0:.0f} -> {rss1:.0f} MiB", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", required=True, choices=["cpu", "cuda"],
                    help="where the networks run (features, state and numbers are CPU work either way); cuda: no "
                         "fallback, a missing GPU is an error")
    ap.add_argument("--sizes", type=int, nargs="+", default=[1, 100, 1000, 5000], help="numbers of targets")
    ap.add_argument("--universe", type=int, default=5000, help="streams of the synthetic universe")
    ap.add_argument("--bars", type=int, default=400, help="hourly bars per synthetic stream")
    ap.add_argument("--repeat", type=int, default=5, help="timed calls per case (median)")
    ap.add_argument("--before-max", type=int, default=1000,
                    help="largest number of targets the 'before' emulation is run for (5000 targets: ~2 minutes)")
    ap.add_argument("--legacy-src", default=None,
                    help="an exported source tree (git archive ... | tar -x): measure ITS api.predict and exit")
    ap.add_argument("--legacy-trace-max", type=int, default=1000,
                    help="largest number of targets whose legacy call is also traced for its allocation peak")
    ap.add_argument("--tail-bars", type=int, default=64, help="rows per stream the FeatureState keeps")
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--no-rel", action="store_true", help="skip the synthetic relational (REL) case")
    ap.add_argument("--rel-universe", type=int, default=1000, help="daily streams of the synthetic REL universe")
    ap.add_argument("--rel-bars", type=int, default=400, help="daily bars per synthetic REL stream")
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--real-store", default="data/stores/hourly")
    ap.add_argument("--real-cut", default="2024-01-01T00:00:00+00:00", help="rows with available < this are loaded")
    ap.add_argument("--real-artifact", default="runs/full/h1_shprv/pilot_hourly/H1/D-self/s11/model.rmf")
    ap.add_argument("--json", default=None, help="write the rows to this NEW file")
    args = ap.parse_args(argv)
    if args.json and Path(args.json).exists():
        print(f"request error: {args.json} exists (outputs are never overwritten)", file=sys.stderr)
        return 2
    if args.legacy_src and args.device != "cpu":
        print("request error: --legacy-src is a CPU measurement", file=sys.stderr)
        return 2
    if args.legacy_src and not os.environ.get(LEGACY_ENV):
        src = Path(args.legacy_src).resolve()
        if not (src / "rmf" / "src" / "rmf" / "api.py").is_file():
            print(f"request error: {src} holds no rmf/src/rmf/api.py", file=sys.stderr)
            return 2
        cmd = [sys.executable, str(Path(__file__).resolve()), "--device", "cpu", "--legacy-src", str(src), "--bars",
               str(args.bars), "--legacy-trace-max", str(args.legacy_trace_max), "--sizes", *[str(x) for x in args.sizes]]
        return subprocess.call(cmd, env={**os.environ, LEGACY_ENV: str(src)})
    if os.environ.get(LEGACY_ENV):
        return legacy_main(args)

    import torch

    from rmf import api
    from rmf.api import Query
    from rmf.config import iso_to_ns
    from rmf.features import FeatureConfig
    from rmf.state import FeatureState

    from rmf.device import device_report

    dev = api.resolve_device(args.device)              # cuda: a DeviceError when there is no usable GPU (no fallback)
    print(f"bench_infer  device {args.device} ({dev})  torch {torch.__version__} threads {torch.get_num_threads()}  "
          f"numpy {np.__version__}")
    if dev.type == "cuda":
        rep = device_report(dev)
        print(f"  device_report: {json.dumps({k: rep.get(k) for k in ('device', 'name', 'hip_version', 'cuda_version')})}")
    print("  case                       targets x q  path                                    wall (median)   peak alloc  note")
    all_rows, checks = [], []

    def threads_note():
        # the tiny trainings are deterministic: on CPU they set torch's intra-op threads to 1 for the whole process
        print(f"  (torch threads during the measurements below: {torch.get_num_threads()})")

    if not args.no_synthetic:
        n_uni = max(args.universe, max(args.sizes))
        print(f"\n[synthetic] {n_uni} hourly streams x {args.bars} bars, tiny pooled SELF network, six queries")
        store, sids = synthetic_store(n_uni, args.bars)
        with tempfile.TemporaryDirectory() as tmp:
            art = train_tiny(store, sids, Path(tmp) / "model", args.bars)
            members = api.load_members(art, dev)
        threads_note()
        fcfg = FeatureConfig(**members[0].art.configs["feature"])
        qs = [Query(d, h) for d, h in members[0].art.scope["supported"][0]["dh"]][:6]
        asof = max(int(store.data(s).available[-1]) for s in sids)
        b = Bench("synthetic", members, store, sids, qs, fcfg, asof, args.repeat, device=args.device)
        b.build_state(args.tail_bars)
        ok, n = state_equals_prepare(b.state, store, fcfg)
        checks.append(f"synthetic: state rows == prepare rows, every column bit-equal: {'yes' if ok else 'NO'} ({n} rows)")
        b.run_sizes(args.sizes, args.before_max)
        bench_append(b, store, asof - 1, "append 1 bar / stream")
        with tempfile.TemporaryDirectory() as tmp:
            t = time.perf_counter()
            p = b.state.save(Path(tmp) / "state.npz")
            ms_s = 1e3 * (time.perf_counter() - t)
            size = p.stat().st_size / 2**20
            t = time.perf_counter()
            FeatureState.load(p)
            ms_l = 1e3 * (time.perf_counter() - t)
        b.add("state save", len(sids), "FeatureState.save (npz)", ms_s, None, f"file {size:.1f} MiB")
        b.add("state load", len(sids), "FeatureState.load", ms_l, None, "")
        all_rows += b.rows
        del store, b

    if not args.no_rel:
        n_rel = args.rel_universe
        print(f"\n[synthetic REL] {n_rel} daily streams in 4 markets x {args.rel_bars} bars, tiny pooled SELF network + "
              "its relational head (net.rel=xs), context = every stream (the peers), six queries")
        store, sids = synthetic_rel_store(n_rel, args.rel_bars)
        with tempfile.TemporaryDirectory() as tmp:
            art = train_tiny_rel(store, sids, Path(tmp), args.rel_bars)
            members = api.load_members(art, dev)
        threads_note()
        assert members[0].net.cfg.rel == "xs"
        fcfg = FeatureConfig(**members[0].art.configs["feature"])
        qs = [Query(d, h) for d, h in members[0].art.scope["supported"][0]["dh"]][:6]
        asof = max(int(store.data(s).available[-1]) for s in sids)
        b = Bench("synthetic REL", members, store, sids, qs, fcfg, asof, args.repeat, device=args.device, context=None)
        b.build_state(args.tail_bars)
        ok, n = state_equals_prepare(b.state, store, fcfg)
        checks.append(f"synthetic REL: state rows == prepare rows, every column bit-equal: {'yes' if ok else 'NO'} "
                      f"({n} rows)")
        b.run_sizes(args.sizes, args.before_max)
        peers = [p.forecast.n_context_pooled for p in b.warm(sids[:min(100, len(sids))]) if p.status == "OK"]
        checks.append(f"synthetic REL: relational term on (xs_n >= rel_min_peers) in "
                      f"{sum(x >= 3 for x in peers)}/{len(peers)} OK rows of 100 targets; median peers "
                      f"{statistics.median(peers) if peers else 'n/a'}")
        bench_append(b, store, asof - 86_400 * 10**9, "append 1 bar / stream")      # the markets close at four hours
        all_rows += b.rows
        del store, b

    if not args.no_real:
        sdir, apath = REPO / args.real_store, REPO / args.real_artifact
        print(f"\n[real] {args.real_store} cut at available < {args.real_cut}, artifact {args.real_artifact}")
        if not (sdir / "manifest.json").is_file() or not apath.is_file():
            print("  not tried: the store or the artifact is not on this machine")
        else:
            from rmf.trainer import load_store_cut

            t = time.perf_counter()
            store = load_store_cut(sdir, iso_to_ns(args.real_cut), allow_sealed=True)
            ms_load = 1e3 * (time.perf_counter() - t)
            members = api.load_members(apath, dev)
            fcfg = FeatureConfig(**members[0].art.configs["feature"])
            sids = sorted(store.streams)
            qs = [Query(d, h) for d, h in members[0].art.scope["supported"][0]["dh"]][:6]
            asof = max(int(store.data(s).available[-1]) for s in sids)
            n_bars = sum(store.data(s).n_rows for s in sids)
            print(f"  {len(sids)} streams, {n_bars} bars, feature.rv_store={fcfg.rv_store!r}; store load (parquet, cut) "
                  f"{ms_load:.0f} ms (not part of the rows below: the Store is open)")
            b = Bench("real", members, store, sids, qs, fcfg, asof, args.repeat, device=args.device)
            b.build_state(max(args.tail_bars, api.state_bars_needed(api._dcfg_of(members[0].art), 0, int(
                members[0].art.scope["supported"][0]["history_bars"]), members[0].art.scope.get("min_history_bars"))))
            ok, n = state_equals_prepare(b.state, store, fcfg)
            checks.append(f"real: state rows == prepare rows, every column bit-equal: {'yes' if ok else 'NO'} ({n} rows of "
                          f"{len(sids)} streams)")
            b.run_sizes(sorted(set(args.sizes) | {len(sids)}), args.before_max)
            bench_append(b, store, asof - 1, "append last bar / stream")
            all_rows += b.rows

    print("\n[checks]")
    for c in checks:
        print("  " + c)
    from rmf.trainer import peak_ram_bytes

    print(f"  process peak RSS of this whole run: {(peak_ram_bytes() or 0) / 2**20:.0f} MiB (stores, states, every call)")
    if dev.type == "cuda":
        rep = device_report(dev)
        checks.append(f"GPU {rep.get('name')} (hip {rep.get('hip_version')}): peak allocated "
                      f"{rep['peak_memory_bytes'] / 2**20:.1f} MiB, peak reserved {rep['peak_reserved_bytes'] / 2**20:.1f} MiB")
        print("  " + checks[-1])
    print("\n[PROTOCOL section 12 columns]")
    print(f"  measured  : every row above that shows a time ({args.device}, this machine, this run)")
    print("  designed  : targets, not measured there -- warm 1 target x 6 queries <= 10 ms; warm 1000 targets <= 200 ms")
    for label in sorted({r["data"] for r in all_rows}):
        for n, lim in ((1, 10.0), (1000, 200.0)):
            hit = [r for r in all_rows if r["data"] == label and r["targets"] == n and r["path"].startswith("warm")]
            if hit and hit[0]["ms"] is not None:
                print(f"              {label}: warm {n} target(s) x {hit[0]['queries']} = {hit[0]['ms']:.1f} ms -> "
                      f"{'within' if hit[0]['ms'] <= lim else 'ABOVE'} the {lim:g} ms target")
            else:
                print(f"              {label}: warm {n} target(s): not tried")
    tried = {"cuda" if dev.type == "cuda" else "cpu"} | ({"rel"} if not args.no_rel else set())
    gaps = ([] if "cuda" in tried else ["the GPU (--device cuda)"]) + ([] if "cpu" in tried else ["the CPU"]) + \
        ([] if "rel" in tried else ["the relational artifact (--no-rel)"])
    print("  not tried : " + "; ".join(gaps + ["an encoder artifact", "a ladder artifact with bound sources",
                                               "the 15-minute and 1-minute stores",
                                               "every row printed as 'not tried' above"]))
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"rows": all_rows, "checks": checks}, indent=1), encoding="utf-8")
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
