#!/usr/bin/env python
"""score.py - the ONLY scoring path for every system.

Reads forecast record parquet files (rmf.evaluate / screen_a / baseline helpers), produces its own labels from
the Store (own-bar clock via ``rmf.labels.label``), its own causal EWMA volatility (halflife 20, warm-up 10) for
sCRPS = CRPS / (vol_k * sqrt(h)), per-record metrics, per system x fold x (d,h) aggregates, the balanced score L
(``protocol_weights.json``), paired comparisons on COMMON records with a moving-block bootstrap over UTC time
blocks, Holm-adjusted one-sided p-values, and decision table.

    python score.py score --store DIR --records FILE_OR_DIR [...] --folds configs/folds/x.json \
        --weights configs/protocol_weights.json --out results/dev/score_x [--block-seconds S] [--holm-group a:b,c:d]
    python score.py n1 --store DIR --folds ... --fold F1 --like records.parquet --out n1.parquet

Refuses (raises ``OutsideEvaluationWindow``) records whose ``asof`` lies outside their fold's evaluation window.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import stats as sps

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:  # allow `python scripts/score.py` without installation
    sys.path.insert(0, str(_SRC))

from rmf import dist as D  # noqa: E402
from rmf.calibration import CalibratedMixture, ProtocolWeights  # noqa: E402
from rmf.forecast import (RECORD_SCHEMA, WEIGHT_SUM_TOL, columns_to_table, ns_column, pool_event_alignment, short_hash)  # noqa: E402

NS = 1_000_000_000
VOL_HALFLIFE = 20.0
VOL_WARMUP = 10
VOL_FLOOR = 1e-6
DEFAULT_RESAMPLES = 2000
DEFAULT_BOOT_SEED = 20261029
COVER_LEVELS = (0.5, 0.8, 0.95)
CHUNK = 20000


class OutsideEvaluationWindow(RuntimeError):
    """A record's asof is outside the evaluation window of its fold (refused before any scoring)."""


class RecordError(RuntimeError):
    pass


# =================================================================================================
# own causal volatility
# =================================================================================================
def ewma_vol(logc: np.ndarray, halflife: float = VOL_HALFLIFE, warmup: int = VOL_WARMUP,
             floor: float = VOL_FLOOR) -> np.ndarray:
    """vol_k = max(sqrt(EWMA_bias_corrected(r^2)), floor), r_k = logc_k - logc_{k-1}; NaN for k < warmup."""
    from scipy.signal import lfilter

    logc = np.asarray(logc, dtype=np.float64)
    n = len(logc)
    out = np.full(n, np.nan)
    if n < 2:
        return out
    r2 = np.zeros(n)
    r2[1:] = np.diff(logc) ** 2
    ret_ok = np.ones(n)
    ret_ok[0] = 0.0
    a = 1.0 - 0.5 ** (1.0 / halflife)
    num = lfilter([1.0], [1.0, -(1.0 - a)], r2)       # sum_i (1-a)^i r2_{k-i}
    den = lfilter([1.0], [1.0, -(1.0 - a)], ret_ok)   # sum_i (1-a)^i 1[ret exists]
    with np.errstate(invalid="ignore", divide="ignore"):
        var = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    vol = np.maximum(np.sqrt(var), floor)
    vol[:warmup] = np.nan                                # k < warmup: fewer than `warmup` returns
    return vol


# =================================================================================================
# record I/O
# =================================================================================================
@dataclass
class RecordSet:
    path: str
    n: int
    stream: np.ndarray          # object (str)
    asof: np.ndarray            # int64 ns
    last_event: np.ndarray      # int64 ns
    d: np.ndarray
    h: np.ndarray
    status: np.ndarray
    system: str
    variant: str
    seed: int
    fold: np.ndarray
    panel: np.ndarray
    data_version: np.ndarray
    weights: np.ndarray         # [n,K] (zero padded; NaN rows for non-OK)
    loc: np.ndarray
    scale: np.ndarray
    ref_close: np.ndarray
    horizon_seconds: np.ndarray
    n_pooled: np.ndarray
    n_attended: np.ndarray
    selection_method: np.ndarray
    n_rejected_weights: int = 0
    n_not_ok: int = 0
    # conformal_quantile records (family D): the predictive CDF is g o F; recal_u [P] shared knots, recal_g [n,P] per row,
    # recal_grid the numerical-integration settings stored in the file's schema metadata
    recal_u: np.ndarray | None = None
    recal_g: np.ndarray | None = None
    recal_grid: dict | None = None


def _list_to_padded(col: pa.ChunkedArray, fill: float) -> np.ndarray:
    arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    n = len(arr)
    lens = pc.fill_null(pc.list_value_length(arr), 0).to_numpy(zero_copy_only=False).astype(np.int64)
    kmax = int(lens.max()) if n else 0
    if n == 0 or kmax == 0:
        return np.full((n, max(kmax, 1)), np.nan)
    flat = pc.list_flatten(arr).to_numpy(zero_copy_only=False).astype(np.float64)
    out = np.full((n, kmax), fill)
    if (lens == kmax).all():
        return flat.reshape(n, kmax)
    rows = np.repeat(np.arange(n), lens)
    starts = np.cumsum(lens) - lens
    cols = np.arange(len(flat)) - np.repeat(starts, lens)
    out[rows, cols] = flat
    return out


def read_record_file(path) -> RecordSet:
    t = pq.read_table(path)
    need = ["target_stream", "asof", "last_target_event_time", "d", "h", "status", "weights", "loc", "scale",
            "ref_close", "system", "variant", "seed", "fold", "panel", "data_version"]
    miss = [c for c in need if c not in t.column_names]
    if miss:
        raise RecordError(f"{path}: missing record columns {miss}")
    event_columns = [c for c in ("warnings", "context_contract") if c in t.column_names]
    if event_columns:
        for batch in t.select(["status", *event_columns]).to_batches(max_chunksize=CHUNK):
            for row in batch.to_pylist():
                if row["status"] == "OK":
                    alignment = pool_event_alignment(row.get("warnings"), row.get("context_contract"))
                    if alignment is not None:
                        raise RecordError(f"{path}: mixed-bar pool event_alignment={alignment}; common-event score refused")
    n = t.num_rows
    status = np.array(t.column("status").to_pylist(), dtype=object)
    sysv = set(t.column("system").to_pylist())
    varv = set(t.column("variant").to_pylist())
    seedv = set(t.column("seed").to_pylist())
    if len(sysv) != 1 or len(varv) != 1 or len(seedv) != 1:
        raise RecordError(f"{path}: a record file must hold exactly one system/variant/seed, got {sysv}/{varv}/{seedv}")
    ok = status == "OK"
    w = _list_to_padded(t.column("weights"), 0.0)
    m = _list_to_padded(t.column("loc"), 0.0)
    s = _list_to_padded(t.column("scale"), 1.0)
    # scale padding must be positive; weights NaN rows (non-OK) stay NaN
    bad_w = np.zeros(n, dtype=bool)
    if ok.any():
        sums = np.nansum(w, axis=1)
        finite = np.isfinite(w).all(axis=1) & np.isfinite(m).all(axis=1) & np.isfinite(s).all(axis=1)
        bad_w = ok & (~finite | (np.abs(sums - 1.0) > WEIGHT_SUM_TOL) | (w < 0).any(axis=1) | (s <= 0).any(axis=1))
        good = ok & ~bad_w
        w[good] = w[good] / sums[good][:, None]     # renormalise within tolerance
    status = np.where(bad_w, "REJECTED_WEIGHTS", status)
    hs = (t.column("horizon_nominal_seconds").to_numpy(zero_copy_only=False).astype(np.float64)
          if "horizon_nominal_seconds" in t.column_names else np.full(n, np.nan))
    npool = (t.column("n_context_pooled").to_numpy(zero_copy_only=False) if "n_context_pooled" in t.column_names
             else np.zeros(n))
    natt = (t.column("n_context_attended").to_numpy(zero_copy_only=False) if "n_context_attended" in t.column_names
            else np.zeros(n))
    selm = (np.array(t.column("selection_method").to_pylist(), dtype=object) if "selection_method" in t.column_names
            else np.array([""] * n, dtype=object))
    recal_u = recal_g = recal_grid = None
    if "recal_g" in t.column_names or "recal_u" in t.column_names:
        if "recal_g" not in t.column_names or "recal_u" not in t.column_names:
            raise RecordError(f"{path}: recal_u and recal_g go together")
        raw_meta = (t.schema.metadata or {}).get(b"rmf_recal")
        if raw_meta is None:
            raise RecordError(f"{path}: recalibrated records without the rmf_recal integration settings")
        recal_grid = json.loads(raw_meta)
        recal_g = _list_to_padded(t.column("recal_g"), np.nan)
        ru = _list_to_padded(t.column("recal_u"), np.nan)
        okr = ok & ~bad_w
        if okr.any():
            first = int(np.flatnonzero(okr)[0])
            if not np.array_equal(ru[okr], np.broadcast_to(ru[first], ru[okr].shape)):
                raise RecordError(f"{path}: the recalibration knots differ between rows")
            recal_u = ru[first].copy()
            if not np.isfinite(recal_g[okr]).all():
                raise RecordError(f"{path}: non-finite recalibration map on an OK row")
        else:
            recal_u = ru[0].copy() if n else np.zeros(0)
    return RecordSet(
        path=str(path), n=n, stream=np.array(t.column("target_stream").to_pylist(), dtype=object),
        asof=ns_column(t, "asof"), last_event=ns_column(t, "last_target_event_time"),
        d=t.column("d").to_numpy(zero_copy_only=False).astype(np.int64),
        h=t.column("h").to_numpy(zero_copy_only=False).astype(np.int64),
        status=status, system=str(next(iter(sysv))), variant=str(next(iter(varv))), seed=int(next(iter(seedv))),
        fold=np.array(t.column("fold").to_pylist(), dtype=object),
        panel=np.array(t.column("panel").to_pylist(), dtype=object),
        data_version=np.array(t.column("data_version").to_pylist(), dtype=object),
        weights=w, loc=m, scale=s,
        ref_close=t.column("ref_close").to_numpy(zero_copy_only=False).astype(np.float64),
        horizon_seconds=hs, n_pooled=np.asarray(npool, dtype=np.int64), n_attended=np.asarray(natt, dtype=np.int64),
        selection_method=selm, n_rejected_weights=int(bad_w.sum()), n_not_ok=int((status != "OK").sum()),
        recal_u=recal_u, recal_g=recal_g, recal_grid=recal_grid)


def expand_record_paths(items) -> list[str]:
    out: list[str] = []
    for it in items:
        p = Path(it)
        if p.is_dir():
            out += sorted(str(x) for x in p.glob("*.parquet"))
        elif any(ch in str(it) for ch in "*?["):
            out += sorted(glob.glob(str(it)))
        else:
            out.append(str(p))
    seen, uniq = set(), []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


# =================================================================================================
# fold manifest
# =================================================================================================
@dataclass
class FoldSpec:
    name: str
    panel: str | None
    train_start: int | None
    selection_start: int | None
    selection_end: int | None
    eval_start: int
    eval_end: int
    sealed: bool = False


def _to_ns(x) -> int | None:
    if x is None:
        return None
    if isinstance(x, (int, np.integer)):
        return int(x)
    import pandas as pd

    ts = pd.Timestamp(x)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.tz_convert("UTC").value)


_KEYS = {
    "train_start": ("train_start",),
    "selection_start": ("selection_start", "train_end", "validation_start"),
    "selection_end": ("selection_end", "validation_end", "evaluation_start", "eval_start", "test_start"),
    "eval_start": ("evaluation_start", "eval_start", "test_start", "selection_end", "validation_end"),
    "eval_end": ("evaluation_end", "eval_end", "test_end"),
}


def _pick(d: dict, key: str):
    for k in _KEYS[key]:
        if k in d and d[k] is not None:
            return d[k]
    return None


_PAIR_KEYS = {"train": ("train_start", "selection_start"), "selection": ("selection_start", "selection_end"),
              "validation": ("selection_start", "selection_end"), "evaluation": ("evaluation_start", "evaluation_end"),
              "test": ("evaluation_start", "evaluation_end")}


def _expand_pairs(f: dict) -> dict:
    """Accept ``selection: [start, end]`` style entries next to the flat ``*_start``/``*_end`` keys."""
    g = dict(f)
    for name, (k0, k1) in _PAIR_KEYS.items():
        v = f.get(name)
        if isinstance(v, (list, tuple)) and len(v) == 2:
            g.setdefault(k0, v[0])
            g.setdefault(k1, v[1])
        elif isinstance(v, dict):
            g.setdefault(k0, v.get("start"))
            g.setdefault(k1, v.get("end"))
    return g


def load_folds(paths) -> dict[str, FoldSpec]:
    """Read one or more fold manifests (configs/folds/*.json) into ``{fold_name: FoldSpec}``."""
    out: dict[str, FoldSpec] = {}
    for p in ([paths] if isinstance(paths, (str, Path)) else paths):
        obj = json.loads(Path(p).read_text(encoding="utf-8"))
        top = _expand_pairs({k: v for k, v in obj.items() if not isinstance(v, (dict, list)) or k in _PAIR_KEYS})
        folds = obj.get("folds", obj)
        if isinstance(folds, list):
            items = [(f.get("name", f.get("fold", f.get("id"))), f) for f in folds]
        else:
            items = [(k, v) for k, v in folds.items() if isinstance(v, dict) and k not in _PAIR_KEYS]
        for name, f in items:
            f = _expand_pairs(f)
            ev_s, ev_e = _pick(f, "eval_start"), _pick(f, "eval_end")
            if ev_s is None or ev_e is None:
                raise ValueError(f"{p}: fold {name} has no evaluation window")
            if name in out:
                raise ValueError(f"duplicate fold name {name}")
            tr_s = _pick(f, "train_start") or top.get("train_start")
            sealed = (bool(f.get("sealed", False)) or str(name).upper().startswith(("FS", "HS"))
                      or str(name) in {str(x) for x in (obj.get("sealed") or []) if isinstance(obj.get("sealed"), list)})
            out[str(name)] = FoldSpec(str(name), f.get("panel", obj.get("panel")), _to_ns(tr_s),
                                      _to_ns(_pick(f, "selection_start")), _to_ns(_pick(f, "selection_end")),
                                      _to_ns(ev_s), _to_ns(ev_e), sealed)
    return out


def check_windows(rs: RecordSet, folds: dict[str, FoldSpec], *, allow_sealed: bool = False) -> None:
    """Refuse records outside their fold's evaluation window (before any label is touched)."""
    for fname in np.unique(rs.fold):
        if fname not in folds:
            raise OutsideEvaluationWindow(f"{rs.path}: fold {fname!r} is not in the fold manifest")
        f = folds[fname]
        if f.sealed and not allow_sealed:
            raise OutsideEvaluationWindow(f"{rs.path}: fold {fname!r} is sealed; pass --allow-sealed (sealed evaluation only)")
        m = rs.fold == fname
        a = rs.asof[m]
        out = (a < f.eval_start) | (a >= f.eval_end)
        if out.any():
            raise OutsideEvaluationWindow(
                f"{rs.path}: {int(out.sum())} of {int(m.sum())} records of fold {fname} have asof outside "
                f"[{f.eval_start}, {f.eval_end}) ns (min {int(a.min())}, max {int(a.max())}); refusing to score")


# =================================================================================================
# truth: labels + own volatility (Store based)
# =================================================================================================
@dataclass
class StreamArrays:
    """Minimal PreparedStream look-alike consumed by ``rmf.labels.labels_batch``."""
    sid: str
    bar_seconds: float
    close_time: np.ndarray
    available: np.ndarray
    logc: np.ndarray


class Truth:
    """Labels and own-vol per (target stream, last_target_event_time, d, h).

    Labels come from ``rmf.labels.labels_batch`` (the vectorised twin of ``rmf.labels.label``, own-bar clock,
    span rule, purge at ``exit_before``); the volatility is this module's own causal EWMA.
    """

    def __init__(self, streams: dict, label_cfg):
        self.streams = streams
        self.label_cfg = label_cfg
        self._vol: dict[str, np.ndarray] = {}

    @classmethod
    def from_store(cls, store, label_cfg) -> "Truth":
        streams = {}
        for sid in store.streams:
            sd = store.data(sid)
            if sd.has_revisions:
                raise NotImplementedError(f"{sid}: stores with bar revisions are not supported by the pilot scorer")
            streams[sid] = StreamArrays(sid, float(sd.bar_seconds), sd.close_time, sd.available,
                                        np.log(sd.ohlcv[:, 3]))
        return cls(streams, label_cfg)

    @classmethod
    def from_arrays(cls, streams: dict, label_cfg) -> "Truth":
        return cls({k: StreamArrays(k, float(v["bar_seconds"]), v["close_time"], v["available"], v["logc"])
                    for k, v in streams.items()}, label_cfg)

    def vol(self, stream: str) -> np.ndarray:
        v = self._vol.get(stream)
        if v is None:
            v = ewma_vol(self.streams[stream].logc)
            self._vol[stream] = v
        return v

    def labels(self, sid: str, ks: np.ndarray, d: int, h: int, exit_before_ns: int | None):
        """(y, valid) for bar indices ``ks`` at one (d,h)."""
        from rmf.labels import labels_batch

        y, ok = labels_batch(self.streams[sid], ks, np.array([d]), np.array([h]), self.label_cfg, exit_before_ns)
        return y[:, 0].astype(np.float64), ok[:, 0]

    def labels_f64(self, sid: str, ks: np.ndarray, d: int, h: int, exit_before_ns: int | None):
        """Same as :meth:`labels` but in float64 (labels_batch returns float32)."""
        ps = self.streams[sid]
        y32, ok = self.labels(sid, ks, d, h, exit_before_ns)
        K = len(ps.logc)
        ke, kn = np.clip(ks + d + h, 0, K - 1), np.clip(ks + d, 0, K - 1)
        y64 = ps.logc[ke] - ps.logc[kn]
        return np.where(ok, y64, 0.0), ok

    def is_event_anchor(self, stream: np.ndarray, last_event: np.ndarray, asof: np.ndarray) -> np.ndarray:
        """bool[n]: the record's as-of is LATER than the availability of the target's last bar (an event-time anchor,
        the evaluation protocol A11); False for a target-close anchor and for unresolvable rows."""
        out = np.zeros(len(stream), dtype=bool)
        for sid in np.unique(stream):
            ps = self.streams.get(sid)
            if ps is None:
                continue
            idx = np.flatnonzero(stream == sid)
            k = np.searchsorted(ps.close_time, last_event[idx])
            inb = k < len(ps.close_time)
            k = np.where(inb, k, 0)
            match = inb & (ps.close_time[k] == last_event[idx])
            out[idx] = match & (asof[idx] > ps.available[k])
        return out

    def resolve(self, stream: np.ndarray, last_event: np.ndarray, d: np.ndarray, h: np.ndarray,
                exit_before: np.ndarray | int | None = None):
        """Return (y, vol, valid) float64/float64/bool arrays aligned with the inputs.

        ``exit_before``: per-record (or scalar) availability bound; the label's exit bar must be available strictly
        before it (maturity within the evaluation window)."""
        n = len(stream)
        y = np.full(n, np.nan)
        vol = np.full(n, np.nan)
        valid = np.zeros(n, dtype=bool)
        eb = (np.full(n, np.iinfo(np.int64).max, dtype=np.int64) if exit_before is None
              else np.broadcast_to(np.asarray(exit_before, dtype=np.int64), (n,)))
        order = np.argsort(stream, kind="stable")
        s_sorted = stream[order]
        bounds = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1], True])
        for a, b in zip(bounds[:-1], bounds[1:]):
            idx = order[a:b]
            sid = s_sorted[a]
            ps = self.streams.get(sid)
            if ps is None:
                continue
            ct = ps.close_time
            k = np.searchsorted(ct, last_event[idx])
            inb = k < len(ct)
            k = np.where(inb, k, 0)
            match = inb & (ct[k] == last_event[idx])
            v = self.vol(sid)
            vol[idx] = np.where(match, v[k], np.nan)
            grp = np.stack([d[idx], h[idx], eb[idx]], axis=1)
            ug, inv = np.unique(grp, axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            for gi, (dd, hh, ee) in enumerate(ug):
                sel = np.flatnonzero(inv == gi)
                yy, ok = self.labels_f64(sid, k[sel], int(dd), int(hh), None if ee == np.iinfo(np.int64).max else int(ee))
                y[idx[sel]] = yy
                valid[idx[sel]] = ok & match[sel] & np.isfinite(v[k[sel]])
        return y, vol, valid


# =================================================================================================
# per-record metrics
# =================================================================================================
def mixture_metrics(weights, loc, scale, y, recal=None) -> dict:
    """Per-record metrics of padded Gaussian mixtures in log-return space (single-code-path: rmf.dist numpy twin).

    ``recal = (u [P], g [n,P], grid {n_grid, n_sigmas})`` marks conformal_quantile records: the predictive CDF is g o F and
    every metric then comes from :class:`rmf.calibration.CalibratedMixture` (numerical integration, same keys)."""
    n = len(y)
    out = {k: np.empty(n) for k in ("crps", "nll", "pit", "p_up", "mean")}
    if recal is not None:
        uk, G, grid = recal
        for a in range(0, n, CHUNK):
            b = min(a + CHUNK, n)
            cm = CalibratedMixture(weights[a:b], loc[a:b], scale[a:b], uk, G[a:b], n_grid=grid["n_grid"],
                                   n_sigmas=grid["n_sigmas"])
            met = cm.metrics(y[a:b])
            for k in out:
                out[k][a:b] = met[k]
        return out
    logits = np.full(weights.shape, -np.inf)
    pos = weights > 0
    logits[pos] = np.log(weights[pos])
    for a in range(0, n, CHUNK):
        b = min(a + CHUNK, n)
        lg, mu, sg, yy = logits[a:b], loc[a:b], scale[a:b], y[a:b]
        out["crps"][a:b] = D.gmm_crps_np(lg, mu, sg, yy)
        out["nll"][a:b] = D.gmm_nll_np(lg, mu, sg, yy)
        out["pit"][a:b] = D.gmm_cdf_np(lg, mu, sg, yy)
        out["p_up"][a:b] = D.gmm_prob_above_np(lg, mu, sg, np.zeros(b - a))
        out["mean"][a:b] = D.gmm_mean_np(lg, mu, sg)
    return out


@dataclass
class Scored:
    """Per-record scores of one (system, variant), sorted by key."""
    system: str
    variant: str
    seed: int
    key: np.ndarray
    fold: np.ndarray
    panel: np.ndarray
    d: np.ndarray
    h: np.ndarray
    asof: np.ndarray
    stream: np.ndarray
    m: dict                       # metric arrays aligned with key
    n_total: int = 0
    n_not_ok: int = 0
    n_rejected_weights: int = 0
    n_label_invalid: int = 0
    n_pooled_mean: float = float("nan")
    n_attended_mean: float = float("nan")
    selection_methods: tuple = ()
    horizon_seconds: np.ndarray | None = None


class KeyCodec:
    """Dense int64 record keys shared by all systems of a run: panel x stream x asof x (d,h)."""

    def __init__(self):
        self.panels: dict = {}
        self.streams: dict = {}
        self.dhs: dict = {}
        self.asofs: np.ndarray | None = None

    def fit(self, recsets: list[RecordSet]):
        panels = sorted({p for r in recsets for p in np.unique(r.panel)})
        streams = sorted({s for r in recsets for s in np.unique(r.stream)})
        dhs = sorted({(int(d), int(h)) for r in recsets for d, h in set(zip(r.d.tolist(), r.h.tolist()))})
        self.panels = {p: i for i, p in enumerate(panels)}
        self.streams = {s: i for i, s in enumerate(streams)}
        self.dhs = {x: i for i, x in enumerate(dhs)}
        self.asofs = np.unique(np.concatenate([r.asof for r in recsets])) if recsets else np.array([], dtype=np.int64)
        return self

    @staticmethod
    def _codes(values: np.ndarray, table: dict) -> np.ndarray:
        u, inv = np.unique(values, return_inverse=True)
        return np.array([table[x] for x in u], dtype=np.int64)[inv.reshape(-1)]

    def encode(self, panel, stream, asof, d, h) -> np.ndarray:
        pi = self._codes(np.asarray(panel, dtype=object), self.panels)
        si = self._codes(np.asarray(stream, dtype=object), self.streams)
        ai = np.searchsorted(self.asofs, asof).astype(np.int64)
        dh = np.asarray(d, dtype=np.int64) * 1_000_000 + np.asarray(h, dtype=np.int64)
        u, inv = np.unique(dh, return_inverse=True)
        di = np.array([self.dhs[(int(x // 1_000_000), int(x % 1_000_000))] for x in u], dtype=np.int64)[inv.reshape(-1)]
        na, nd, ns_ = len(self.asofs), len(self.dhs), len(self.streams)
        return ((pi * ns_ + si) * na + ai) * nd + di


ANCHOR_SLICES = ("all", "close", "event")


def score_recordset(rs: RecordSet, truth: Truth, codec: KeyCodec, folds: dict | None = None, *,
                    anchor_slice: str = "all") -> Scored:
    """Compute per-record metrics for the OK records with a valid label; others are counted and dropped.

    ``anchor_slice``: ``"close"`` keeps only records whose as-of is the availability of the
    target's last bar (the primary slice, H1), ``"event"`` only the event-time anchors (H1-E); ``"all"`` = no filter.

    A label counts only if its exit bar became available before the end of the record's evaluation window
    (maturity inside the window; the sealed periods that follow a development fold are never touched)."""
    ok = rs.status == "OK"
    exit_before = None
    if folds is not None:
        exit_before = np.array([folds[f].eval_end for f in rs.fold], dtype=np.int64)
    y, vol, valid = truth.resolve(rs.stream, rs.last_event, rs.d, rs.h, exit_before)
    use = ok & valid
    if anchor_slice not in ANCHOR_SLICES:
        raise ValueError(f"anchor_slice must be one of {ANCHOR_SLICES}")
    if anchor_slice != "all":
        ev = truth.is_event_anchor(rs.stream, rs.last_event, rs.asof)
        use &= ev if anchor_slice == "event" else ~ev
    n_label_invalid = int((ok & ~valid).sum())
    idx = np.flatnonzero(use)
    key = codec.encode(rs.panel[idx], rs.stream[idx], rs.asof[idx], rs.d[idx], rs.h[idx])
    order = np.argsort(key, kind="stable")
    idx, key = idx[order], key[order]
    if len(key) > 1 and (key[1:] == key[:-1]).any():
        raise RecordError(f"{rs.path}: duplicate (panel, target_stream, asof, d, h) records")
    ys, vs, hs = y[idx], vol[idx], rs.h[idx]
    recal = None if rs.recal_g is None else (rs.recal_u, rs.recal_g[idx], rs.recal_grid)
    m = mixture_metrics(rs.weights[idx], rs.loc[idx], rs.scale[idx], ys, recal=recal)
    denom = vs * np.sqrt(hs.astype(np.float64))
    m["y"] = ys
    m["vol"] = vs
    m["denom"] = denom
    m["scrps"] = m["crps"] / denom
    m["nll_z"] = m["nll"] - np.log(denom)  # PDF Jacobian for z=y/denom: NLL_z=NLL_y−log(denom)
    m["brier_up"] = (m["p_up"] - (ys > 0).astype(np.float64)) ** 2
    m["dir_hit"] = ((m["p_up"] > 0.5) == (ys > 0)).astype(np.float64)
    for lv in COVER_LEVELS:
        lo, hi = (1 - lv) / 2, 1 - (1 - lv) / 2
        m[f"cov{int(round(lv * 100))}"] = ((m["pit"] >= lo) & (m["pit"] <= hi)).astype(np.float64)
    sel = tuple(sorted({str(x) for x in np.unique(rs.selection_method[ok])})) if ok.any() else ()
    return Scored(system=rs.system, variant=rs.variant, seed=rs.seed, key=key, fold=rs.fold[idx], panel=rs.panel[idx],
                  d=rs.d[idx], h=rs.h[idx], asof=rs.asof[idx], stream=rs.stream[idx], m=m, n_total=rs.n,
                  n_not_ok=rs.n_not_ok, n_rejected_weights=rs.n_rejected_weights, n_label_invalid=n_label_invalid,
                  n_pooled_mean=float(rs.n_pooled[ok].mean()) if ok.any() else float("nan"),
                  n_attended_mean=float(rs.n_attended[ok].mean()) if ok.any() else float("nan"),
                  selection_methods=sel, horizon_seconds=rs.horizon_seconds[idx])


def merge_scored(parts: list[Scored]) -> Scored:
    """One ``Scored`` for all record files of a (system, variant): a development campaign writes one file per fold, and
    every paired comparison / decision row must see all of them (keys are unique across folds: the evaluation windows
    are disjoint; a repeated key is an error)."""
    if len(parts) == 1:
        return parts[0]
    key = np.concatenate([p.key for p in parts])
    order = np.argsort(key, kind="stable")
    key = key[order]
    if len(key) > 1 and (key[1:] == key[:-1]).any():
        raise RecordError(f"{parts[0].system}/{parts[0].variant}: the same record appears in two files (overlapping folds)")
    cat = lambda name: np.concatenate([getattr(p, name) for p in parts])[order]  # noqa: E731
    n = [max(p.n_total - p.n_not_ok, 0) for p in parts]

    def wmean(name):
        vals = [(getattr(p, name), w) for p, w in zip(parts, n) if np.isfinite(getattr(p, name)) and w > 0]
        return float(sum(v * w for v, w in vals) / sum(w for _, w in vals)) if vals else float("nan")

    hs = None if any(p.horizon_seconds is None for p in parts) else cat("horizon_seconds")
    return Scored(system=parts[0].system, variant=parts[0].variant, seed=parts[0].seed, key=key, fold=cat("fold"),
                  panel=cat("panel"), d=cat("d"), h=cat("h"), asof=cat("asof"), stream=cat("stream"),
                  m={k: np.concatenate([p.m[k] for p in parts])[order] for k in parts[0].m},
                  n_total=sum(p.n_total for p in parts), n_not_ok=sum(p.n_not_ok for p in parts),
                  n_rejected_weights=sum(p.n_rejected_weights for p in parts),
                  n_label_invalid=sum(p.n_label_invalid for p in parts), n_pooled_mean=wmean("n_pooled_mean"),
                  n_attended_mean=wmean("n_attended_mean"),
                  selection_methods=tuple(sorted({x for p in parts for x in p.selection_methods})), horizon_seconds=hs)


def merged_by_system_variant(scs: list[Scored]) -> dict:
    groups: dict = {}
    for s in scs:
        groups.setdefault((s.system, s.variant), []).append(s)
    return {k: merge_scored(v) for k, v in groups.items()}


def take(sc: Scored, keys: np.ndarray) -> np.ndarray:
    """Indices into ``sc`` of the (sorted) ``keys``; all must be present."""
    ix = np.searchsorted(sc.key, keys)
    return ix


def common_keys(scs: list[Scored], fold: str | None = None) -> np.ndarray:
    ks = None
    for s in scs:
        k = s.key if fold is None else s.key[s.fold == fold]
        ks = k if ks is None else np.intersect1d(ks, k, assume_unique=True)
    return ks if ks is not None else np.array([], dtype=np.int64)


# =================================================================================================
# aggregation, bootstrap
# =================================================================================================
def ks_uniform(pit: np.ndarray) -> float:
    if len(pit) == 0:
        return float("nan")
    return float(sps.kstest(pit, "uniform").statistic)


def aggregate_cell(m: dict, sel: np.ndarray) -> dict:
    n = int(sel.sum())
    if n == 0:
        return {"n": 0}
    g = lambda k: float(np.mean(m[k][sel]))  # noqa: E731
    out = {"n": n, "scrps": g("scrps"), "crps": g("crps"), "nll_z": g("nll_z"), "pit_ks": ks_uniform(m["pit"][sel]),
           "brier_up": g("brier_up"), "dir_acc": g("dir_hit"), "mean_pred": g("mean")}
    for lv in COVER_LEVELS:
        out[f"cov{int(round(lv * 100))}"] = g(f"cov{int(round(lv * 100))}")
    return out


@dataclass
class Stratum:
    """One (panel, fold) slice on a COMMON record set for a list of systems."""
    panel: str
    fold: str
    n: int
    n_cells: int
    ell: int
    G: int
    w_g: np.ndarray                    # [G] normalised cell weights (0 where absent)
    cumC: np.ndarray                   # [n_cells+1, G]
    cumS: dict                         # label -> [n_cells+1, G]
    L_obs: dict
    n_blocks: int = 0

    def boot(self, starts: np.ndarray) -> dict:
        """starts [R, nb] -> {label: L* [R]}"""
        ell = self.ell
        C = (self.cumC[starts + ell] - self.cumC[starts]).sum(axis=1)       # [R, G]
        present = (C > 0) & (self.w_g > 0)
        wsum = (present * self.w_g).sum(axis=1)
        out = {}
        for lab, cs in self.cumS.items():
            S = (cs[starts + ell] - cs[starts]).sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = np.where(C > 0, S / np.where(C > 0, C, 1.0), 0.0)
            out[lab] = (present * self.w_g * mean).sum(axis=1) / np.where(wsum > 0, wsum, np.nan)
        return out


def make_starts(n_cells: int, ell: int, R: int, rng: np.random.Generator) -> np.ndarray:
    ell = max(1, min(ell, n_cells))
    nb = int(math.ceil(n_cells / ell))
    return rng.integers(0, n_cells - ell + 1, size=(R, nb))


def build_stratum(panel: str, fold: str, labels: list, scs: dict, keys: np.ndarray, weights: ProtocolWeights,
                  eval_start: int, eval_end: int, unit_seconds: float, ell: int) -> Stratum:
    """scs: {label: Scored}; ``keys``: common sorted keys (within the fold)."""
    ref = scs[labels[0]]
    ix_ref = np.searchsorted(ref.key, keys)
    asof = ref.asof[ix_ref]
    d, h = ref.d[ix_ref], ref.h[ix_ref]
    dh = sorted({(int(a), int(b)) for a, b in zip(d, h)})
    gcode = {x: i for i, x in enumerate(dh)}
    G = len(dh)
    gi = np.array([gcode[(int(a), int(b))] for a, b in zip(d, h)], dtype=np.int64)
    w_g = np.array([weights.weight(panel, a, b) for a, b in dh], dtype=np.float64)
    unit_ns = int(round(unit_seconds * NS))
    n_cells = max(1, int(math.ceil((eval_end - eval_start) / unit_ns)))
    ci = np.clip((asof - eval_start) // unit_ns, 0, n_cells - 1).astype(np.int64)
    flat = ci * G + gi
    cnt = np.bincount(flat, minlength=n_cells * G).reshape(n_cells, G).astype(np.float64)
    cumC = np.vstack([np.zeros((1, G)), np.cumsum(cnt, axis=0)])
    cumS, L_obs = {}, {}
    for lab in labels:
        sc = scs[lab]
        loss = sc.m["scrps"][np.searchsorted(sc.key, keys)]
        S = np.bincount(flat, weights=loss, minlength=n_cells * G).reshape(n_cells, G)
        cumS[lab] = np.vstack([np.zeros((1, G)), np.cumsum(S, axis=0)])
        tot_c = cumC[-1]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(tot_c > 0, cumS[lab][-1] / np.where(tot_c > 0, tot_c, 1.0), 0.0)
        present = (tot_c > 0) & (w_g > 0)
        L_obs[lab] = float((present * w_g * mean).sum() / w_g[present].sum()) if present.any() else float("nan")
    ell = max(1, min(int(ell), n_cells))
    return Stratum(panel, fold, len(keys), n_cells, ell, G, w_g, cumC, cumS, L_obs, int(math.ceil(n_cells / ell)))


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def _ci(x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    lo, hi = np.nanpercentile(x, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def compare_pair(strata: list[Stratum], a: str, b: str, boots: list[dict]) -> dict:
    """Paired comparison Delta = L_a - L_b (positive => b better) pooled over strata with equal fold weights."""
    La = float(np.mean([s.L_obs[a] for s in strata]))
    Lb = float(np.mean([s.L_obs[b] for s in strata]))
    Ba = np.mean([bt[a] for bt in boots], axis=0)
    Bb = np.mean([bt[b] for bt in boots], axis=0)
    delta = Ba - Bb
    S_b = 1.0 - Bb / Ba
    R = len(delta)
    frac = float(np.mean(delta <= 0))
    p = max(frac, 1.0 / (R + 1))
    lo, hi = _ci(delta)
    slo, shi = _ci(S_b)
    folds_pos = int(sum(1 for s in strata if s.L_obs[a] - s.L_obs[b] > 0))
    return {"L_a": La, "L_b": Lb, "delta": La - Lb, "ci_lo": lo, "ci_hi": hi, "S": 1.0 - Lb / La, "S_lo": slo,
            "S_hi": shi, "p_one_sided": p, "n_folds": len(strata), "folds_pos": folds_pos,
            "n_records": int(sum(s.n for s in strata)), "R": R}


# =================================================================================================
# N0 / N1 baselines
# =================================================================================================
def fit_scale_mixture(z: np.ndarray, k: int = 3, iters: int = 300, tol: float = 1e-10):
    """EM for a zero-location k-component Gaussian scale mixture.  Returns (weights[k], sigma[k]) sorted by sigma."""
    z = np.asarray(z, dtype=np.float64)
    z = z[np.isfinite(z)]
    if len(z) < 10 * k:
        raise ValueError("too few observations for a scale mixture")
    s0 = float(np.sqrt(np.mean(z ** 2)))
    sig = s0 * np.geomspace(0.5, 2.0, k)
    w = np.full(k, 1.0 / k)
    prev = -np.inf
    z2 = z ** 2
    for _ in range(iters):
        lp = np.log(w)[None, :] - np.log(sig)[None, :] - 0.5 * z2[:, None] / sig[None, :] ** 2
        mx = lp.max(axis=1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(lp - mx).sum(axis=1))
        r = np.exp(lp - lse[:, None])
        nk = r.sum(axis=0)
        w = np.maximum(nk / len(z), 1e-8)
        w = w / w.sum()
        sig = np.sqrt(np.maximum((r * z2[:, None]).sum(axis=0) / np.maximum(nk, 1e-12), 1e-8))
        ll = float(lse.mean())
        if abs(ll - prev) < tol:
            break
        prev = ll
    o = np.argsort(sig)
    return w[o], sig[o]


def baseline_records(template: RecordSet, truth: Truth, *, kind: str, train_end_ns: int, train_start_ns: int | None,
                     variant: str = "det", seed: int = 0, max_train_per_cell: int = 400_000) -> dict:
    """Column dict (canonical record schema) for system N0 (EWMA Gaussian) or N1 (3-comp scale mixture fitted on the
    standardised training-window labels, labels purged at ``train_end_ns``).  Rows = rows of ``template``."""
    from rmf.forecast import return_start_text

    assert kind in ("N0", "N1")
    ok = template.status == "OK"
    _, vol, valid = truth.resolve(template.stream, template.last_event, template.d, template.h)
    fits: dict = {}
    if kind == "N1":
        dhs = sorted({(int(a), int(b)) for a, b in zip(template.d.tolist(), template.h.tolist())})
        for dd, hh in dhs:
            zs = []
            for sid, ps in truth.streams.items():
                av = ps.available
                ks = np.flatnonzero(av < train_end_ns)       # purge: the whole label must mature before the split
                if train_start_ns is not None:
                    ks = ks[av[ks] >= train_start_ns]
                if len(ks) == 0:
                    continue
                y, ok_l = truth.labels_f64(sid, ks, dd, hh, train_end_ns)
                v = truth.vol(sid)[ks]
                good = ok_l & np.isfinite(v)
                if good.any():
                    zs.append(y[good] / (v[good] * math.sqrt(hh)))
            z = np.concatenate(zs) if zs else np.array([])
            if len(z) > max_train_per_cell:
                z = z[np.random.default_rng(0).choice(len(z), max_train_per_cell, replace=False)]
            fits[(dd, hh)] = fit_scale_mixture(z) if len(z) else (np.array([1.0]), np.array([1.0]))
    n = template.n
    K = 3 if kind == "N1" else 1
    W = np.full((n, K), np.nan)
    M = np.full((n, K), np.nan)
    S = np.full((n, K), np.nan)
    use = ok & np.isfinite(vol)
    sc_all = vol * np.sqrt(template.h.astype(np.float64))
    if kind == "N0":
        W[use], M[use], S[use, 0] = 1.0, 0.0, sc_all[use]
    else:
        for (dd, hh), (w, sg) in fits.items():
            sel = use & (template.d == dd) & (template.h == hh)
            if not sel.any():
                continue
            ww = np.zeros(K)
            ss = np.ones(K)
            ww[: len(w)] = w
            ss[: len(sg)] = sg
            W[sel] = ww[None, :]
            M[sel] = 0.0
            S[sel] = ss[None, :] * sc_all[sel][:, None]
    status = np.where(use, "OK", np.where(ok, "INSUFFICIENT_HISTORY", template.status))
    cols = {f.name: None for f in RECORD_SCHEMA}
    cols.update({
        "forecast_id": [short_hash([kind, str(template.stream[i]), int(template.asof[i]), int(template.d[i]),
                                    int(template.h[i])], 24) for i in range(n)],
        "model_id": [f"{kind}-baseline"] * n, "data_version": list(template.data_version),
        "label_version": ["label-v1"] * n, "scope_version": ["-"] * n, "calibration_version": ["-"] * n,
        "target_stream": list(template.stream), "asof": template.asof, "issued_at": template.asof,
        "last_target_event_time": template.last_event, "reference_price": template.ref_close,
        "reference_time": template.last_event, "currency": ["UNKNOWN"] * n,
        "return_start": [return_start_text(int(x)) for x in template.d], "d": template.d.astype(np.int32),
        "h": template.h.astype(np.int32), "horizon_nominal_seconds": template.horizon_seconds,
        "clock": ["target_bars"] * n, "status": list(status), "n_context_pooled": np.zeros(n, dtype=np.int32),
        "n_context_attended": np.zeros(n, dtype=np.int32), "selection_method": ["none"] * n,
        "selection_hash": [""] * n, "context_contract": ["none"] * n,
        "weights": [list(map(float, W[i])) if status[i] == "OK" else None for i in range(n)],
        "loc": [list(map(float, M[i])) if status[i] == "OK" else None for i in range(n)],
        "scale": [list(map(float, S[i])) if status[i] == "OK" else None for i in range(n)],
        "warnings": [[] for _ in range(n)], "ref_close": template.ref_close, "system": [kind] * n,
        "variant": [variant] * n, "seed": np.full(n, seed, dtype=np.int32), "fold": list(template.fold),
        "panel": list(template.panel)})
    return cols


def write_baseline(template_path, truth: Truth, out_path, *, kind: str, folds: dict, fold: str):
    rs = read_record_file(template_path)
    f = folds[fold]
    cols = baseline_records(rs, truth, kind=kind, train_end_ns=f.selection_start, train_start_ns=f.train_start)
    tbl = columns_to_table(cols)
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(tbl, out_path)
    return str(out_path)


# =================================================================================================
# the scoring run
# =================================================================================================
FAMILY_MODES = {"B": ("self", "rel", "placebo"), "C": ("self", "rel", "placebo"), "D": ("self", "rel", "placebo"),
                "D2": ("self", "rel", "placebo"),     # systems of grid.py
                "D3": ("self", "rel", "placebo"),     # ... with net.context_fusion=false (L13)
                "A": ("self", "ctx"), "T": ("self", "ctx")}
NEURAL_FAMILIES = ("B", "C", "D", "D2", "D3")


def split_system(name: str) -> tuple[str, str]:
    if "-" in name:
        fam, mode = name.split("-", 1)
        return fam, mode
    return name, ""


def dedupe_recordsets(recsets: list[RecordSet]) -> tuple[list[RecordSet], list[str]]:
    """Two files for the same (system, variant, fold, panel) are an error, except the unconditional references N0/N1
    (their values depend only on the key and the training window, so the first file is kept and the rest are noted)."""
    seen: dict = {}
    keep, notes = [], []
    for rs in recsets:
        ident = (rs.system, rs.variant, tuple(sorted({str(f) for f in np.unique(rs.fold)})),
                 tuple(sorted({str(p) for p in np.unique(rs.panel)})))
        if ident in seen:
            if rs.system in ("N0", "N1"):
                notes.append(f"duplicate {rs.system} records for {ident[2]}: kept {seen[ident]}, ignored {rs.path}")
                continue
            raise RecordError(f"two record files for the same system/variant/fold/panel {ident}: "
                              f"{seen[ident]} and {rs.path}")
        seen[ident] = rs.path
        keep.append(rs)
    return keep, notes


@dataclass
class ScoreResult:
    metrics: list = field(default_factory=list)       # rows (dict) for metrics_long
    paired: list = field(default_factory=list)        # rows for paired.csv
    decision: list = field(default_factory=list)      # rows for the decision table
    context_trace: list = field(default_factory=list)
    scored: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    block_info: dict = field(default_factory=dict)


def _unit_and_ell(recsets_by_panel: dict, block_seconds: float | None):
    info = {}
    for panel, rss in recsets_by_panel.items():
        hz = np.concatenate([r.horizon_seconds / np.maximum(r.h, 1) for r in rss])
        hz = hz[np.isfinite(hz) & (hz > 0)]
        unit = float(np.min(hz)) if len(hz) else 86400.0
        hmax = max(int(r.h.max()) for r in rss)
        bs = float(block_seconds) if block_seconds else 2.0 * hmax * unit
        info[panel] = {"unit_seconds": unit, "block_seconds": bs, "ell": max(1, int(math.ceil(bs / unit))),
                       "max_h": hmax}
    return info


def run_score(recsets: list[RecordSet], truth: Truth, folds: dict, weights: ProtocolWeights, *,
              block_seconds: float | None = None, resamples: int = DEFAULT_RESAMPLES, boot_seed: int = DEFAULT_BOOT_SEED,
              primary_variant: str = "ens", holm_groups: list | None = None, allow_sealed: bool = False,
              extra_pairs: list | None = None, anchor_slice: str = "all",
              expected_grid: dict | None = None, strict_grid: bool = False) -> ScoreResult:
    """``expected_grid``: {panel: [(d, h), ...]} the cells each panel must report (a manifest, never derived from
    the records); with ``equal_all_supported_dh`` a missing cell then makes that panel's ALL score NaN / incomplete."""
    t0 = time.time()
    if strict_grid and not expected_grid:
        raise ValueError("strict grid mode (release / decision) needs an expected grid manifest")
    for rs in recsets:
        check_windows(rs, folds, allow_sealed=allow_sealed)
    recsets, dup_notes = dedupe_recordsets(recsets)
    codec = KeyCodec().fit(recsets)
    res = ScoreResult()
    res.notes.extend(dup_notes)
    scs: list[Scored] = [score_recordset(rs, truth, codec, folds, anchor_slice=anchor_slice) for rs in recsets]
    if anchor_slice != "all":
        res.notes.append(f"anchor slice: {anchor_slice} (PROTOCOL section 3 A11; 'close' = primary H1 slice, 'event' = H1-E)")
    by_panel_rs: dict = {}
    for rs in recsets:
        for p in np.unique(rs.panel):
            by_panel_rs.setdefault(str(p), []).append(rs)
    binfo = _unit_and_ell(by_panel_rs, block_seconds)
    res.block_info = binfo
    res.scored = merged_by_system_variant(scs)
    if getattr(weights, "version", None) == "equal_all_supported_dh":
        for panel, grid in (expected_grid or {}).items():
            cells = [tuple(int(v) for v in c) for c in grid]
            if len(set(cells)) != len(cells):
                raise ValueError(f"expected grid for panel {panel} has duplicate cells")
            if str(panel) in weights._bound:
                if set(weights.cells(str(panel))) != set(cells):
                    raise ValueError(f"panel {panel} is already bound to a different grid than the manifest")
                continue
            weights.bind(str(panel), cells)
            res.notes.append(f"equal_all_supported_dh: panel {panel} bound to the expected grid ({len(grid)} cells)")
        observed: dict = {}                              # fallback: the union over ALL systems, not the first file's
        for s in scs:
            for a, b, c in zip(s.panel, s.d, s.h):
                observed.setdefault(str(a), set()).add((int(b), int(c)))
        for panel in (expected_grid or {}):
            if str(panel) not in observed:
                res.notes.append(f"INCOMPLETE panel {panel}: in the expected grid but no scored rows")
        if strict_grid and set(observed) - {str(p) for p in expected_grid}:
            raise ValueError(f"panels outside the expected grid: {sorted(set(observed) - set(map(str, expected_grid)))}")
        for panel, cells in observed.items():
            if panel not in weights._bound:
                weights.bind(panel, sorted(cells))
                res.notes.append(f"equal_all_supported_dh: panel {panel} has no expected grid; bound to the union of "
                                 f"observed cells over all systems ({len(cells)}) - DIAGNOSTIC ONLY, not for promotion: "
                                 f"a cell no system reports is invisible")

    # ---- long metrics per system x variant x fold x panel x (d,h) --------------------------------
    all_folds = sorted({f for s_ in scs for f in np.unique(s_.fold).tolist()})     # R8-B10: the manifest's fold set
    exp_cells = {str(p): {tuple(int(v) for v in c) for c in g} for p, g in (expected_grid or {}).items()}
    for s in scs:
        for panel in np.unique(s.panel):
            for fold in np.unique(s.fold[s.panel == panel]):
                msk_f = (s.panel == panel) & (s.fold == fold)
                per_dh = {}
                for (dd, hh) in sorted({(int(a), int(b)) for a, b in zip(s.d[msk_f], s.h[msk_f])}):
                    sel = msk_f & (s.d == dd) & (s.h == hh)
                    agg = aggregate_cell(s.m, sel)
                    per_dh[(dd, hh)] = agg.get("scrps", float("nan"))
                    res.metrics.append({"system": s.system, "variant": s.variant, "seed": s.seed, "fold": fold,
                                        "panel": panel, "d": dd, "h": hh, "set": "full", **agg})
                status = "COMPLETE"
                if getattr(weights, "version", None) == "equal_all_supported_dh":
                    # one panel at a time: balanced() over a single panel's cells would flag every OTHER bound panel
                    want = set(weights.cells(str(panel)))
                    have = {c for c, v in per_dh.items() if math.isfinite(v)}
                    rep = set(per_dh)                       # R8-B10: reported cells, finite or not
                    L = float(np.mean([per_dh[c] for c in sorted(want)])) if want <= have else float("nan")
                    if not want <= have:
                        status = "INCOMPLETE"
                        res.notes.append(f"INCOMPLETE {s.system}/{s.variant} fold {fold} panel {panel}: "
                                         f"missing {sorted(want - have)}")
                    if rep - want:                          # cells outside the manifest: reported, never silent
                        res.notes.append(f"EXTRA {s.system}/{s.variant} fold {fold} panel {panel}: cells outside the "
                                         f"grid {sorted(rep - want)} (not in ALL)")
                        if strict_grid:
                            status, L = "INCOMPLETE", float("nan")
                else:
                    L = weights.balanced({(str(panel), dd, hh): v for (dd, hh), v in per_dh.items()})
                    if strict_grid and str(panel) in exp_cells:     # R8-B10: strict status under every policy
                        want = exp_cells[str(panel)]
                        fin = {c for c, v in per_dh.items() if math.isfinite(v)}
                        if not want <= fin or set(per_dh) - want:
                            status, L = "INCOMPLETE", float("nan")
                            res.notes.append(f"INCOMPLETE {s.system}/{s.variant} fold {fold} panel {panel}: missing "
                                             f"{sorted(want - fin)} extra {sorted(set(per_dh) - want)}")
                res.metrics.append({"system": s.system, "variant": s.variant, "seed": s.seed, "fold": fold,
                                    "panel": panel, "d": "ALL", "h": "ALL", "set": "full",
                                    "n": int(msk_f.sum()), "scrps": L, "grid_status": status})
        for panel in (expected_grid or {}):                 # a panel this system never reports: explicit MISSING row
            got = {f for f in np.unique(s.fold[np.asarray([str(x) for x in s.panel]) == str(panel)]).tolist()}
            for fold in sorted(set(all_folds) - got) if got else ():   # R8-B10: panel present, one fold absent
                res.metrics.append({"system": s.system, "variant": s.variant, "seed": s.seed, "fold": fold,
                                    "panel": str(panel), "d": "ALL", "h": "ALL", "set": "full", "n": 0,
                                    "scrps": float("nan"), "grid_status": "MISSING"})
                res.notes.append(f"MISSING {s.system}/{s.variant} fold {fold} panel {panel}: no rows in this fold")
            if str(panel) not in {str(x) for x in np.unique(s.panel)}:
                for fold in all_folds:
                    res.metrics.append({"system": s.system, "variant": s.variant, "seed": s.seed, "fold": fold,
                                        "panel": str(panel), "d": "ALL", "h": "ALL", "set": "full", "n": 0,
                                        "scrps": float("nan"), "grid_status": "MISSING"})
                res.notes.append(f"MISSING {s.system}/{s.variant} panel {panel}: in the expected grid, no rows")
        res.context_trace.append({
            "system": s.system, "variant": s.variant, "n_scored": len(s.key), "n_total": s.n_total,
            "n_not_ok": s.n_not_ok, "n_rejected_weights": s.n_rejected_weights, "n_label_invalid": s.n_label_invalid,
            "n_context_pooled_mean": s.n_pooled_mean, "n_context_attended_mean": s.n_attended_mean,
            "selection_method": "|".join(s.selection_methods)})

    # ---- paired comparisons ---------------------------------------------------------------------
    by_sv = res.scored            # ALL folds of a (system, variant); a plain dict of the files would keep the last one only
    systems = sorted({s.system for s in scs})
    panels = sorted(by_panel_rs)
    pair_specs = []   # (family, name, a_system, b_system)
    for fam in ("B", "C", "D", "D2", "D3", "A", "T"):
        modes = FAMILY_MODES[fam]
        have = {m: f"{fam}-{m}" for m in modes if f"{fam}-{m}" in systems}
        rel = "rel" if fam in NEURAL_FAMILIES else "ctx"
        if rel in have and "self" in have:
            pair_specs.append((fam, f"{fam}:self-{rel}", have["self"], have[rel]))
        if rel in have and "placebo" in have:
            pair_specs.append((fam, f"{fam}:placebo-{rel}", have["placebo"], have[rel]))
    for a, b in (extra_pairs or []):
        pair_specs.append(("X", f"X:{a}-{b}", a, b))

    rng_cache: dict = {}

    def starts_for(panel, fold, n_cells, ell):
        key = (panel, fold, n_cells, ell)
        if key not in rng_cache:
            rng = np.random.default_rng([boot_seed, int(short_hash([panel, fold], 8), 16) % (2 ** 31)])
            rng_cache[key] = make_starts(n_cells, ell, resamples, rng)
        return rng_cache[key]

    all_rows = []   # raw comparison rows before Holm
    variants_all = sorted({s.variant for s in scs})
    for panel in panels:
        fold_names = [f for f in folds if any(((s.panel == panel) & (s.fold == f)).any() for s in scs)]
        binf = binfo[panel]
        for fam, pname, a_sys, b_sys in pair_specs:
            for variant in variants_all:
                # primary variant when present else the only variant of the pair
                sa, sb = by_sv.get((a_sys, variant)), by_sv.get((b_sys, variant))
                if sa is None or sb is None:
                    continue
                strata, boots = [], []
                for fold in fold_names:
                    ca = (sa.panel == panel) & (sa.fold == fold)
                    cb = (sb.panel == panel) & (sb.fold == fold)
                    if not ca.any() or not cb.any():
                        continue
                    keys = np.intersect1d(sa.key[ca], sb.key[cb], assume_unique=True)
                    # triple-common set within the family so L_self/L_rel/L_placebo share records
                    fam_sys = [x for x in systems if split_system(x)[0] == fam and (x, variant) in by_sv]
                    for x in fam_sys:
                        sx = by_sv[(x, variant)]
                        keys = np.intersect1d(keys, sx.key[(sx.panel == panel) & (sx.fold == fold)], assume_unique=True)
                    if len(keys) == 0:
                        continue
                    f = folds[fold]
                    labels = [a_sys, b_sys]
                    st = build_stratum(panel, fold, labels, {a_sys: sa, b_sys: sb}, keys, weights, f.eval_start,
                                       f.eval_end, binf["unit_seconds"], binf["ell"])
                    strata.append(st)
                    boots.append(st.boot(starts_for(panel, fold, st.n_cells, st.ell)))
                if not strata:
                    continue
                row = compare_pair(strata, a_sys, b_sys, boots)
                row.update({"panel": panel, "family": fam, "pair": pname, "a": a_sys, "b": b_sys, "variant": variant,
                            "block_seconds": binf["block_seconds"], "ell_cells": binf["ell"],
                            "n_blocks": strata[0].n_blocks, "level": "dev_mean"})
                all_rows.append(row)
                for st, bt in zip(strata, boots):
                    r1 = compare_pair([st], a_sys, b_sys, [bt])
                    r1.update({"panel": panel, "family": fam, "pair": pname, "a": a_sys, "b": b_sys,
                               "variant": variant, "fold": st.fold, "block_seconds": binf["block_seconds"],
                               "ell_cells": st.ell, "n_blocks": st.n_blocks, "level": "fold"})
                    all_rows.append(r1)

    # ---- Holm: groups of comparisons (default per panel x family on the primary variant, dev_mean level) ----
    def hgroups(rows):
        explicit = [tuple(g) for g in (holm_groups or [])]
        groups: dict = {}
        for i, r in enumerate(rows):
            if r["level"] != "dev_mean":
                continue
            gid = None
            for gi_, g in enumerate(explicit):
                if r["pair"] in g or f"{r['a']}:{r['b']}" in g:
                    gid = ("explicit", gi_, r["panel"], r["variant"])
                    break
            if gid is None:
                gid = ("auto", r["family"], r["panel"], r["variant"])
            groups.setdefault(gid, []).append(i)
        return groups

    for r in all_rows:
        r["p_holm"] = float("nan")
    for gid, idxs in hgroups(all_rows).items():
        adj = holm_adjust([all_rows[i]["p_one_sided"] for i in idxs])
        for i, a in zip(idxs, adj):
            all_rows[i]["p_holm"] = a
            all_rows[i]["holm_family"] = "/".join(str(x) for x in gid[:2])
    res.paired = all_rows

    # ---- N1 skill and decision table ----------------------------------------------------------------
    res.decision = _decision_rows(res, scs, folds, weights, by_sv, panels, binfo, primary_variant)
    res.notes.append(f"scoring wall time {time.time() - t0:.1f}s; resamples={resamples}; boot_seed={boot_seed}")
    return res


def _primary_variant_for(system: str, variants: set, primary: str) -> str | None:
    if primary in variants:
        return primary
    if len(variants) == 1:
        return next(iter(variants))
    for v in ("det", "ens"):
        if v in variants:
            return v
    return sorted(variants)[0] if variants else None


def _decision_rows(res: ScoreResult, scs, folds, weights, by_sv, panels, binfo, primary) -> list:
    pairs = {(r["panel"], r["pair"], r["variant"]): r for r in res.paired if r["level"] == "dev_mean"}
    pairs_fold = {}
    for r in res.paired:
        if r["level"] == "fold":
            pairs_fold.setdefault((r["panel"], r["pair"], r["variant"]), []).append(r)
    variants_of = {}
    for s in scs:
        variants_of.setdefault(s.system, set()).add(s.variant)
    rows = []
    for panel in panels:
        # dev-mean L per system (on its own scored set per fold), equal fold weights
        def Lsys(sysname, variant):
            s = by_sv.get((sysname, variant))
            if s is None:
                return float("nan"), 0
            vals, n = [], 0
            for fold in folds:
                msk = (s.panel == panel) & (s.fold == fold)
                if not msk.any():
                    continue
                per_dh = {}
                for (dd, hh) in sorted({(int(a), int(b)) for a, b in zip(s.d[msk], s.h[msk])}):
                    sel = msk & (s.d == dd) & (s.h == hh)
                    per_dh[(dd, hh)] = float(np.mean(s.m["scrps"][sel]))
                vals.append(weights.balanced_single_panel(panel, per_dh))
                n += int(msk.sum())
            return (float(np.mean(vals)) if vals else float("nan")), n

        for fam in NEURAL_FAMILIES:
            v = _primary_variant_for(f"{fam}-rel", variants_of.get(f"{fam}-rel", set()), primary)
            if v is None:
                continue
            pr_self = pairs.get((panel, f"{fam}:self-rel", v))
            pr_pl = pairs.get((panel, f"{fam}:placebo-rel", v))
            if pr_self is None:
                continue
            row = {"panel": panel, "family": fam, "variant": v, "L_self": pr_self["L_a"], "L_rel": pr_self["L_b"],
                   "L_placebo": pr_pl["L_a"] if pr_pl else float("nan"),
                   "delta_self": pr_self["delta"], "delta_self_lo": pr_self["ci_lo"], "delta_self_hi": pr_self["ci_hi"],
                   "delta_placebo": pr_pl["delta"] if pr_pl else float("nan"),
                   "delta_placebo_lo": pr_pl["ci_lo"] if pr_pl else float("nan"),
                   "delta_placebo_hi": pr_pl["ci_hi"] if pr_pl else float("nan"),
                   "S": pr_self["S"], "S_lo": pr_self["S_lo"], "S_hi": pr_self["S_hi"],
                   "p_self": pr_self["p_one_sided"], "p_self_holm": pr_self["p_holm"],
                   "p_placebo": pr_pl["p_one_sided"] if pr_pl else float("nan"),
                   "p_placebo_holm": pr_pl["p_holm"] if pr_pl else float("nan"),
                   "folds_self_pos": pr_self["folds_pos"], "n_folds": pr_self["n_folds"],
                   "folds_placebo_pos": pr_pl["folds_pos"] if pr_pl else None, "n_records": pr_self["n_records"],
                   "L_family": min(pr_self["L_a"], pr_self["L_b"])}
            rows.append(row)
        for fam in ("A", "T"):
            v = _primary_variant_for(f"{fam}-ctx", variants_of.get(f"{fam}-ctx", set()), primary)
            if v is None:
                continue
            pr = pairs.get((panel, f"{fam}:self-ctx", v))
            if pr is None:
                continue
            rows.append({"panel": panel, "family": fam, "variant": v, "L_self": pr["L_a"], "L_ctx": pr["L_b"],
                         "delta": pr["delta"], "delta_lo": pr["ci_lo"], "delta_hi": pr["ci_hi"], "S": pr["S"],
                         "S_lo": pr["S_lo"], "S_hi": pr["S_hi"], "p": pr["p_one_sided"], "p_holm": pr["p_holm"],
                         "folds_pos": pr["folds_pos"], "n_folds": pr["n_folds"], "n_records": pr["n_records"]})
        # N0/N1-referenced skill of every primary system on the common set with the reference
        for ref in ("N1", "N0"):
            if ref not in variants_of:
                continue
            rv = _primary_variant_for(ref, variants_of[ref], primary)
            for sysname in sorted(variants_of):
                if sysname in ("N0", "N1"):
                    continue
                sv = _primary_variant_for(sysname, variants_of[sysname], primary)
                sa, sb = by_sv[(sysname, sv)], by_sv[(ref, rv)]
                vals_a, vals_b, n = [], [], 0
                for fold in folds:
                    ma = (sa.panel == panel) & (sa.fold == fold)
                    mb = (sb.panel == panel) & (sb.fold == fold)
                    if not ma.any() or not mb.any():
                        continue
                    keys = np.intersect1d(sa.key[ma], sb.key[mb], assume_unique=True)
                    ia, ib = np.searchsorted(sa.key, keys), np.searchsorted(sb.key, keys)
                    dd_, hh_ = sa.d[ia], sa.h[ia]
                    pa_, pb_ = {}, {}
                    for (x, y_) in sorted({(int(p), int(q)) for p, q in zip(dd_, hh_)}):
                        sel = (dd_ == x) & (hh_ == y_)
                        pa_[(x, y_)] = float(np.mean(sa.m["scrps"][ia][sel]))
                        pb_[(x, y_)] = float(np.mean(sb.m["scrps"][ib][sel]))
                    vals_a.append(weights.balanced_single_panel(panel, pa_))
                    vals_b.append(weights.balanced_single_panel(panel, pb_))
                    n += len(keys)
                if vals_a:
                    La, Lb = float(np.mean(vals_a)), float(np.mean(vals_b))
                    rows.append({"panel": panel, "family": f"{sysname} vs {ref}", "variant": sv, "L_sys": La,
                                 "L_ref": Lb, "skill_vs_ref": 1.0 - La / Lb, "n_records": n})
    return rows


# =================================================================================================
# output
# =================================================================================================
def _fmt(x, nd=5):
    if x is None:
        return "-"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, float):
        if not np.isfinite(x):
            return "nan"
        return f"{x:.{nd}f}"
    return str(x)


def _md_table(headers: list, rows: list) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(_fmt(c) for c in r) + " |")
    return "\n".join(out)


def _ci_txt(lo, hi, nd=5):
    return f"[{_fmt(lo, nd)}, {_fmt(hi, nd)}]"


def write_outputs(res: ScoreResult, out_dir: Path, args_info: dict, folds: dict) -> None:
    import pandas as pd

    out_dir = Path(out_dir)
    if (out_dir / "REPORT.md").exists():
        raise FileExistsError(f"{out_dir}/REPORT.md exists; outputs are never overwritten")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res.metrics).to_csv(out_dir / "metrics_long.csv", index=False)
    pd.DataFrame(res.paired).to_csv(out_dir / "paired.csv", index=False)
    pd.DataFrame(res.decision).to_csv(out_dir / "decision.csv", index=False)
    pd.DataFrame(res.context_trace).to_csv(out_dir / "context_trace.csv", index=False)
    lines = ["# Puanlama raporu (score.py)", ""]
    lines.append("Tek kod yolu: etiket ve oynaklik puanlayicinin kendi uretimi (rmf.labels + EWMA halflife 20, warm-up 10); "
                 "sCRPS = CRPS / (vol_k * sqrt(h)); dusuk iyi. Dengeli skor L: protocol_weights.json, mevcut hucrelerde "
                 "yeniden normalize. Bootstrap: hareketli blok, ortak UTC zaman bloklari, tek yonlu p, Holm.")
    lines.append("")
    lines.append(f"Girdi: {args_info.get('n_files')} kayit dosyasi; resamples={args_info.get('resamples')}, "
                 f"boot_seed={args_info.get('boot_seed')}; primary_variant={args_info.get('primary_variant')}; "
                 f"agirliklar={args_info.get('weights_version')}.")
    for p, b in res.block_info.items():
        lines.append(f"- panel {p}: blok suresi {b['block_seconds']:.0f} s ({b['ell']} hucre x {b['unit_seconds']:.0f} s), "
                     f"max h={b['max_h']}")
    lines.append("")
    lines.append("## Decision table (development folds; dev_mean = mean over folds)")
    lines.append("")
    bc = [r for r in res.decision if r["family"] in NEURAL_FAMILIES]
    if bc:
        lines.append("### Aile B / C / D (Delta_self = L_self - L_rel; Delta_placebo = L_placebo - L_rel; S = 1 - L_rel/L_self)")
        hdr = ["panel", "aile", "varyant", "L_self", "L_rel", "L_placebo", "D_self [95% CI]", "D_placebo [95% CI]",
               "S [95% CI]", "p_self(Holm)", "p_plc(Holm)", "kat+ self", "N kayit"]
        rows = [[r["panel"], r["family"], r["variant"], r["L_self"], r["L_rel"], r["L_placebo"],
                 f"{_fmt(r['delta_self'])} {_ci_txt(r['delta_self_lo'], r['delta_self_hi'])}",
                 f"{_fmt(r['delta_placebo'])} {_ci_txt(r['delta_placebo_lo'], r['delta_placebo_hi'])}",
                 f"{_fmt(r['S'])} {_ci_txt(r['S_lo'], r['S_hi'])}",
                 f"{_fmt(r['p_self'], 4)} ({_fmt(r['p_self_holm'], 4)})",
                 f"{_fmt(r['p_placebo'], 4)} ({_fmt(r['p_placebo_holm'], 4)})",
                 f"{r['folds_self_pos']}/{r['n_folds']}", r["n_records"]] for r in bc]
        lines.append(_md_table(hdr, rows))
        lines.append("")
        # family choice and mode rule
        for panel in sorted({r["panel"] for r in bc}):
            cand = [r for r in bc if r["panel"] == panel]
            best = min(cand, key=lambda r: r["L_family"])
            harmless = best["delta_self_lo"] >= 0
            lines.append(f"- {panel}: en dusuk dengeli skor ailesi (min(L_self, L_rel)) = **{best['family']}** "
                         f"(L={_fmt(best['L_family'])}); Delta_self CI alt siniri "
                         f"{_fmt(best['delta_self_lo'])} -> relational "
                         f"{'zararsiz (>= 0): v1 varsayilani relational' if harmless else 'zararsizligi gosterilmedi: v1 varsayilani self, iliskisel katki gosterilmedi'}.")
            ind = (best["delta_self_lo"] > 0 and best["delta_placebo_lo"] > 0 and best["S"] >= 0.005
                   and best["p_self_holm"] < 0.05 and best["p_placebo_holm"] < 0.05)
            lines.append(f"  H1 dev gostergesi (kapali kume karari DEGIL; kat kosulu ayrica): "
                         f"{'saglandi' if ind else 'saglanmadi'} "
                         f"(CI alt > 0 her iki Delta, S >= 0,005, Holm p < 0,05).")
        lines.append("")
    at = [r for r in res.decision if r["family"] in ("A", "T")]
    if at:
        lines.append("### Aile A (ridge) ve T (LightGBM): Delta = L_self - L_ctx")
        hdr = ["panel", "sistem", "varyant", "L_self", "L_ctx", "Delta [95% CI]", "S [95% CI]", "p (Holm)", "kat+",
               "N kayit"]
        rows = [[r["panel"], r["family"], r["variant"], r["L_self"], r["L_ctx"],
                 f"{_fmt(r['delta'])} {_ci_txt(r['delta_lo'], r['delta_hi'])}",
                 f"{_fmt(r['S'])} {_ci_txt(r['S_lo'], r['S_hi'])}", f"{_fmt(r['p'], 4)} ({_fmt(r['p_holm'], 4)})",
                 f"{r['folds_pos']}/{r['n_folds']}", r["n_records"]] for r in at]
        lines.append(_md_table(hdr, rows))
        lines.append("")
    sk = [r for r in res.decision if " vs " in r["family"]]
    if sk:
        lines.append("### Skill against the reference (skill = 1 - L_sys / L_ref, common set)")
        lines.append(_md_table(["panel", "karsilastirma", "varyant", "L_sys", "L_ref", "skill", "N kayit"],
                               [[r["panel"], r["family"], r["variant"], r["L_sys"], r["L_ref"], r["skill_vs_ref"],
                                 r["n_records"]] for r in sk]))
        lines.append("")
    lines.append("## Eslestirilmis karsilastirmalar (paired.csv ozeti; Delta = L_a - L_b, pozitif = b daha iyi)")
    lines.append("")
    pr = [r for r in res.paired if r["level"] == "dev_mean"]
    lines.append(_md_table(["panel", "cift", "varyant", "L_a", "L_b", "Delta [95% CI]", "S", "p", "p_holm", "N kayit",
                            "kat+/kat"],
                           [[r["panel"], r["pair"], r["variant"], r["L_a"], r["L_b"],
                             f"{_fmt(r['delta'])} {_ci_txt(r['ci_lo'], r['ci_hi'])}", r["S"], _fmt(r["p_one_sided"], 4),
                             _fmt(r["p_holm"], 4), r["n_records"], f"{r['folds_pos']}/{r['n_folds']}"] for r in pr]))
    lines.append("")
    pf = [r for r in res.paired if r["level"] == "fold" and r["variant"] in {x["variant"] for x in res.decision}]
    if pf:
        lines.append("## Paired differences per fold (primary variant; consistency of the sign of Delta across folds)")
        lines.append("")
        lines.append(_md_table(["panel", "kat", "cift", "varyant", "L_a", "L_b", "Delta [95% CI]", "S", "N kayit"],
                               [[r["panel"], r["fold"], r["pair"], r["variant"], r["L_a"], r["L_b"],
                                 f"{_fmt(r['delta'])} {_ci_txt(r['ci_lo'], r['ci_hi'])}", r["S"], r["n_records"]]
                                for r in sorted(pf, key=lambda r: (r["panel"], r["pair"], r["variant"], r["fold"]))
                                if r["variant"] == args_info.get("primary_variant") or
                                r["variant"] in ("det",)]))
        lines.append("")
    lines.append("## Dengeli skor L (sistem x varyant x kat; tam kume)")
    lines.append("")
    ml = [r for r in res.metrics if r["d"] == "ALL"]
    lines.append(_md_table(["sistem", "varyant", "panel", "kat", "L", "N"],
                           [[r["system"], r["variant"], r["panel"], r["fold"], r["scrps"], r["n"]] for r in ml]))
    lines.append("")
    lines.append("## Baglam izi ve kayit sayilari (baglam kucultmesi / secim yontemi)")
    lines.append("")
    lines.append(_md_table(["sistem", "varyant", "puanlanan", "toplam", "OK degil", "agirlik ret", "etiket gecersiz",
                            "n_pooled ort", "n_attended ort", "secim yontemi"],
                           [[r["system"], r["variant"], r["n_scored"], r["n_total"], r["n_not_ok"],
                             r["n_rejected_weights"], r["n_label_invalid"], r["n_context_pooled_mean"],
                             r["n_context_attended_mean"], r["selection_method"]] for r in res.context_trace]))
    lines.append("")
    for n in res.notes:
        lines.append(f"- {n}")
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# =================================================================================================
# CLI
# =================================================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("score")
    sc.add_argument("--store", required=True)
    sc.add_argument("--records", nargs="+", required=True)
    sc.add_argument("--folds", nargs="+", required=True)
    sc.add_argument("--weights", required=True)
    sc.add_argument("--expected-grid", help="JSON {panel: [[d, h], ...]}: the cells each panel must report")
    sc.add_argument("--strict-grid", action="store_true", help="release / decision mode: the manifest is mandatory")
    sc.add_argument("--out", required=True)
    sc.add_argument("--block-seconds", type=float, default=None)
    sc.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    sc.add_argument("--boot-seed", type=int, default=DEFAULT_BOOT_SEED)
    sc.add_argument("--primary-variant", default="ens")
    sc.add_argument("--holm-group", action="append", default=[],
                    help="comma separated pair names (e.g. B:self-rel,B:placebo-rel); default: per panel x family")
    sc.add_argument("--pair", action="append", default=[], help="extra pair a:b (Delta = L_a - L_b)")
    sc.add_argument("--anchor-slice", default="all", choices=list(ANCHOR_SLICES),
                    help="PROTOCOL 3 (A11): score only target-close anchors, only event-time anchors, or all records")
    sc.add_argument("--allow-sealed", action="store_true")
    sc.add_argument("--config", default=None, help="experiment/merged config JSON supplying label.* settings")
    sc.add_argument("--label-slack", type=float, default=None, help="label.span_slack_seconds when no --config")
    n1 = sub.add_parser("n1")
    n1.add_argument("--store", required=True)
    n1.add_argument("--folds", nargs="+", required=True)
    n1.add_argument("--fold", required=True)
    n1.add_argument("--like", required=True, help="a record parquet whose rows define the keys")
    n1.add_argument("--kind", default="N1", choices=["N0", "N1"])
    n1.add_argument("--out", required=True)
    n1.add_argument("--config", default=None)
    n1.add_argument("--label-slack", type=float, default=None)
    args = ap.parse_args(argv)
    folds = load_folds(args.folds)
    if args.cmd == "score":
        paths = expand_record_paths(args.records)
        if not paths:
            raise SystemExit("no record files")
        recsets = [read_record_file(p) for p in paths]
        for rs in recsets:
            check_windows(rs, folds, allow_sealed=args.allow_sealed)       # refuse before opening the Store
        weights = ProtocolWeights.load(args.weights)
        cut = max(folds[str(f)].eval_end for rs in recsets for f in np.unique(rs.fold))
        truth = build_truth(args.store, args.config, label_slack=args.label_slack, max_available_ns=cut,
                            allow_sealed=args.allow_sealed)
        extra = [tuple(x.split(":", 1)) for x in args.pair]
        res = run_score(recsets, truth, folds, weights, block_seconds=args.block_seconds, resamples=args.resamples,
                        boot_seed=args.boot_seed, primary_variant=args.primary_variant,
                        holm_groups=[g.split(",") for g in args.holm_group], allow_sealed=args.allow_sealed,
                        extra_pairs=extra, anchor_slice=args.anchor_slice,
                        expected_grid=json.loads(Path(args.expected_grid).read_text()) if args.expected_grid else None,
                        strict_grid=args.strict_grid)
        write_outputs(res, Path(args.out), {"n_files": len(paths), "resamples": args.resamples,
                                            "boot_seed": args.boot_seed, "primary_variant": args.primary_variant,
                                            "weights_version": weights.version}, folds)
        print(f"wrote {args.out}/REPORT.md")
    else:
        truth = build_truth(args.store, args.config, label_slack=args.label_slack, max_available_ns=folds[args.fold].eval_end)
        p = write_baseline(args.like, truth, args.out, kind=args.kind, folds=folds, fold=args.fold)
        print(f"wrote {p}")


def build_truth(store_dir, config=None, *, label_slack: float | None = None, max_span_factor: float | None = None,
                max_available_ns: int | None = None, allow_sealed: bool = False) -> Truth:
    """Truth from a Store directory.  Label settings come from a merged config (dict or experiment path) or explicit
    values.  ``max_available_ns`` physically cuts the store (rows available at/after it are never loaded): scoring
    needs nothing beyond the latest evaluation-window end of the folds in scope."""
    from rmf.config import load_config
    from rmf.labels import LabelConfig
    from rmf.trainer import load_store_cut

    if config is not None:
        cfg = config if isinstance(config, dict) else load_config(config)
        lc = LabelConfig.from_config(cfg)
    else:
        if label_slack is None:
            raise SystemExit("label.span_slack_seconds is required: pass --config or --label-slack")
        lc = LabelConfig(max_span_factor if max_span_factor is not None else 3.0, float(label_slack))
    return Truth.from_store(load_store_cut(store_dir, max_available_ns, allow_sealed=allow_sealed), lc)


if __name__ == "__main__":
    main()
