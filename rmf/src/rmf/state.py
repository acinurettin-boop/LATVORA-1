"""Incremental feature state (fragile contract F11).

``features.prepare`` recomputes every feature of every bar of every stream on each call.  Every feature is a causal
recursion over a stream's own bars (bias-corrected EWMAs, prefix sums, "state of the latest event"), so the state after
bar ``k`` is a handful of numbers per stream and bar ``k + 1`` costs O(1).  :class:`FeatureState` holds that state:

    st = FeatureState.from_store(store, fcfg, sources=None)        # one pass over the history (the cost of ``prepare``)
    st.append(new_bars, sources={900.0: new_fine_bars})            # O(new bars): advance the recursions
    st.add_streams(new_stream_history, sources={900.0: fine_store})   # a stream that first appears later
    prep = st.snapshot(asof)                                       # a ``Prepared`` holding the last bars of every stream
    api.predict(members, None, targets, context, asof=asof, queries=..., device="cpu", state=st)
    st.save(path); st = FeatureState.load(path)                    # npz (numeric arrays + a JSON header; no pickle)

Equality contract (tests: ``rmf/tests/test_state.py``).  For every stream, the rows the state holds are bit-equal to the
rows ``features.prepare`` computes on the same bars -- every column of ``PreparedStream`` (``X``, ``vol``, ``obs``,
``scale_state``, ``vol_ref``, ``har_state`` (L24), ``rv_state`` (L26), ``slot_state`` (L29), ``funding_state`` (L31),
``ladder_state`` (L35), ``logc``, times), whatever the way the bars arrived (all at once, one by one, in blocks).  This holds
by construction, not by tolerance: the recursions are advanced with the SAME floating-point operations in the same order
(``scipy.signal.lfilter`` continued from its own final state ``zi``; ``numpy.cumsum`` continued from its last value;
element-wise expressions copied from ``features.prepare_stream`` / ``ladder.ladder_state_detail`` and evaluated on the new
rows with one carried row in front).

What is kept per stream: the recursion state (a few numbers per EWMA; per calendar slot for L29; per bound finer stream for
L26 / L35 the fine bars that the latest target bar cannot see yet) and a TAIL of the last ``tail_bars`` prepared rows
(``snapshot`` returns views of it).  Nothing grows with the history.

As-of rules.
* The state holds exactly the bars that were appended; ``head_ns`` is the latest ``available`` among them.  A bar must be
  appended only when it is available.  ``snapshot(asof)`` at or after the head gives the last held rows.  BEFORE the
  head it gives every stream's held rows with ``available <= asof`` -- exactly the rows ``prepare`` computes on the stores
  cut at that as-of, because a row depends on its own bar, the earlier ones and the finer bars with ``available`` not
  after its own, never on a later bar -- and :meth:`FeatureState.head_at` / ``n_bars(sid, asof)`` /
  ``slot_log_g(..., asof=)`` give the head, the stream lengths and the L29 factor at that as-of (the slot levels are
  rewound with the level each contributing bar replaced, stored with the bar: ``slot_prev``).  This reaches back as far
  as the tail does (:meth:`FeatureState.rewind`): an as-of at which a stream's visible rows are no longer held, or a
  request of more rows than are held at the as-of while older bars exist, is refused (:class:`StateError`, naming the
  stream and the alternatives: a larger ``tail_bars``, a state built from the stores cut at the as-of, the cold path).
  A state file written before ``slot_prev`` existed serves the head as before; its slot levels cannot be rewound into
  the rows it held when it was loaded (refused with that cause).
* Finer sources (L26 intraday store, L35 ladder sources) are read through their own as-of rule (a fine bar is used at
  target bar k iff ``close <= close_k`` and ``available <= available_k``).  Therefore the fine bars a target bar can see
  must be appended BEFORE (or in the same call as) that target bar: a fine bar that would have been visible at an
  already appended target bar is refused (:class:`StateError`), because the rows already computed could not have used it.
  A LATE fine bar (not available when the target bar it closes in was appended) is accepted afterwards and treated exactly
  as ``prepare`` treats it (weight 0 in the ladder, dropped from the L26 interval).
* The L31 funding table is read from ``feature.funding_table`` when bars are appended (the rows of the new bars use the
  events with ``available <= available_k`` of the table as it is then).
* A stream that first appears after the state was built: ``append`` takes it when no finer source is bound (its first
  rows are its first bars).  With a bound finer source (L26 / L35) ``append`` refuses it -- the state keeps only the
  finer bars the latest target bars cannot see, not the history the new stream's rows need -- and
  :meth:`FeatureState.add_streams` adds it from its WHOLE history and the whole finer stores (what ``from_store``
  computes for it; every stream's rows depend on its own bars and its own instrument's finer bars only), after which it
  is appended to like every other stream.

Cost of ``append``.  Streams that receive ONE new bar and read no bound finer stream (the serving case: the latest bar of
every stream) are advanced together, every expression evaluated on arrays with one element per stream
(``_advance_one_bar``; the same float64 operations as the per-stream path, so the same bits); the other streams go
through the per-stream recursions (``_Stream.advance``).

The tail and the API.  ``api.predict(..., state=st)`` reads windows of the last bars only (target window, context window,
pair anchors, freshness slack); it refuses a state whose ``tail_bars`` is shorter than the window the artifact needs.
Two things are NOT functions of the tail and are supplied by the state itself: the L29 horizon factor (a slot whose
latest contributing bar is older than the tail: :meth:`FeatureState.slot_log_g`) and the stream length (``n_bars``).
The pair-series arrays of an encoder artifact (``pair_z``) are prefix-sum differences; from a tail they are computed from
another origin and can differ from the cold path in the last float64 bits (stated limit; the release path -- pooled head
-- reads no such array and is bit-equal).

``data_version``.  After ``from_store`` it is the store's own ``data_version`` (a forecast through an un-appended state
carries the same identity as one through the store).  Every ``append`` that adds rows chains a digest of the new rows:
``sha256(previous version | rows)`` -- the identity of the data the state has seen, not the hash of a store file.

Forecast key (``rmf.forecast_key``; 1.1).  Per stream the state keeps running content digests: every held row carries the
digest of the stream's bars through that row (``dig``) and of the finer rows (L26 / L35, every bound finer stream) that
row can read (``src_dig``: ``close <= close_k`` and ``available <= available_k``); a finer row that no target bar can read
yet waits with its hash in the finer stream's carry (``dg_*``).  The digests are sums of row hashes, so they do not depend
on how the bars arrived (one pass, blocks, one by one) and equal the store path's (``api.store_identity``) for the same
bars; :meth:`FeatureState.stream_identity` reads them at an as-of inside the tail (O(1), no history re-hash).  A state file
written before 1.1 loads and serves every number as before; its streams have no digest (``stream_identity`` -> None, the
forecasts carry no key) until the state is rebuilt with :meth:`FeatureState.from_store`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping, Sequence

import numpy as np
from scipy.signal import lfilter

from . import features as FT
from . import forecast_key as FK
from . import ladder as _ladder
from ._timestamps import elapsed_ns
from .config import iso_to_ns
from .features import FeatureConfig, Prepared, PreparedStream
from .ids import MetaTable, split_stream_id
from .store import Store, _stream_from_table, first_release

STATE_FORMAT = "rmf-feature-state/v1"
DEFAULT_TAIL_BARS = 512
_MIN = np.iinfo(np.int64).min
_B1 = np.array([1.0])
SNAPSHOT_KEY = "state_snapshot"                     # = sampler.SNAPSHOT_KEY (a snapshot marks its Prepared with it)
_LF_SHORT = 4                      # series of at most this many samples are advanced without the lfilter call (``_lf``)


def _asof_ns(asof) -> int:
    return int(asof) if isinstance(asof, (int, np.integer)) else iso_to_ns(str(asof))


def _layout(cfg) -> str:
    """``feature.slot_layout`` of a feature config (``"auto"`` = the rule by bar size)."""
    return str(getattr(cfg, "slot_layout", "auto"))


class StateError(ValueError):
    """The bars given to a :class:`FeatureState` cannot be appended exactly (out of order, a finer bar that an already
    appended target bar could have seen, a new stream while finer sources are bound), or a snapshot was asked at an
    as-of the held rows do not reach (module docstring, "As-of rules")."""


# --------------------------------------------------------------------------------------------------------------------
# numerics: the recursions of features.py continued from their own state
# --------------------------------------------------------------------------------------------------------------------
def _lf(x: np.ndarray, halflife: float, z: float) -> tuple[np.ndarray, float]:
    """``features._ewma_parts`` for ONE series, continued: ``lfilter([1], [1, -decay], x)`` started from the filter's
    final state ``z`` of the previous call (0 = a fresh filter, exactly the call without ``zi``).

    The filter is the recursion ``y_i = z + x_i``, ``z <- decay * y_i`` (transposed direct form II with ``b = [1]``,
    ``a = [1, -decay]``: the delay is ``0 * x_i - (-decay) * y_i``).  A few samples are advanced with exactly these two
    float64 operations in Python (the call overhead of ``lfilter`` is ~10 us; a one-bar append makes ~20 such calls per
    stream); longer series go through ``lfilter``.  Both give the same bits (tests: block appends against one pass)."""
    decay = 0.5 ** (1.0 / halflife)
    n = x.shape[0]
    if n <= _LF_SHORT:
        y = np.empty(n)
        z = float(z)
        for i in range(n):
            v = z + float(x[i])
            y[i] = v
            z = decay * v
        return y, z
    y, zf = lfilter(_B1, np.array([1.0, -decay]), x, zi=np.array([z]))
    return y, float(zf[0])


def _vol_of(num: np.ndarray, den: np.ndarray, floor: float) -> np.ndarray:
    """The tail of ``features._vol_from_bar_var``: ``max(sqrt(num / den), floor)``, NaN where ``den <= 0``."""
    var = np.full(num.shape[0], np.nan)
    ok = den > 0
    var[ok] = num[ok] / den[ok]
    return np.maximum(np.sqrt(var), floor)


def _cum(x: np.ndarray, carry) -> np.ndarray:
    """``numpy.cumsum`` continued from ``carry`` (the last value of the previous call): the same sequential additions."""
    return np.cumsum(np.concatenate([[carry], x]))[1:]


def _stream_items(obj) -> list:
    """``[(stream id, stream data)]`` of a ``Store`` or a mapping ``{stream id: StreamData-like}``."""
    if obj is None:
        return []
    if isinstance(obj, Store):
        return [(sid, obj.data(sid)) for sid in obj.streams]
    if isinstance(obj, Mapping):
        return [(str(sid), sd) for sid, sd in sorted(obj.items())]
    raise StateError(f"bars must be a Store or a mapping {{stream id: stream data}}, got {type(obj).__name__}")


def _rows_of(sd, after_close: int):
    """The rows of a stream with ``close_time > after_close`` as ``(close, available, ohlcv, ohlc_present)``."""
    if getattr(sd, "has_revisions", False):
        sd = first_release(sd)               # first-release vintage, as features.prepare
    ct = np.asarray(sd.close_time, dtype=np.int64)
    av = np.asarray(sd.available, dtype=np.int64)
    ohl = np.asarray(sd.ohlcv, dtype=np.float64)
    if ct.ndim != 1 or av.shape != ct.shape or ohl.shape != (*ct.shape, 5):
        raise StateError("state input requires aligned close, availability and OHLCV rows")
    i0 = int(np.searchsorted(ct, int(after_close), side="right")) if ct.shape[0] else 0
    ohl = ohl[i0:]
    pres = getattr(sd, "ohlc_present", None)
    if pres is None:
        pres = np.isfinite(ohl[:, :3]).all(axis=1)
    else:
        pres = np.asarray(pres, dtype=bool)
        if pres.shape != ct.shape:
            raise StateError("state input requires one OHLC availability flag per bar")
        pres = pres[i0:]
    return ct[i0:], av[i0:], ohl, pres


def _rows_slice(sd, a: int, b: int):
    """Rows ``a .. b-1`` of a stream (views)."""
    from .store import StreamData

    return StreamData(sd.instrument_id, sd.bar_seconds, sd.close_time[a:b], sd.available[a:b], sd.revision[a:b],
                      sd.ohlcv[a:b], sd.ohlc_present[a:b], bool(sd.has_revisions), sd.first_avail[a:b])


def _upto(sd, last_available: int):
    """The rows of a (single-revision) stream with ``available <= last_available`` (a prefix; views)."""
    return _rows_slice(sd, 0, int(np.searchsorted(sd.available, int(last_available), side="right")))


def _check_order(what: str, ct: np.ndarray, av: np.ndarray, last_ct: int, last_av: int) -> None:
    if ct.shape[0] == 0:
        return
    if (ct[1:] <= ct[:-1]).any() or int(ct[0]) <= int(last_ct):
        raise StateError(f"{what}: bar closes must strictly increase")
    if (av[1:] < av[:-1]).any() or int(av[0]) < int(last_av):
        raise StateError(f"{what}: availability must not decrease")
    if (av < ct).any():
        raise StateError(f"{what}: availability precedes bar close")


# --------------------------------------------------------------------------------------------------------------------
# tail buffer
# --------------------------------------------------------------------------------------------------------------------
class _Tail:
    """The last ``tail`` rows of every column in buffers of capacity ``2 * tail`` (amortised O(1) per appended row)."""

    def __init__(self, tail: int, spec: Mapping):
        self.tail = int(tail)
        self.cap = 2 * self.tail
        self.len = 0
        self.spec = dict(spec)
        self.a = {k: np.zeros((self.cap,) + tuple(shape), dtype=dt) for k, (dt, shape) in self.spec.items()}

    def push(self, rows: Mapping) -> None:
        n = int(next(iter(rows.values())).shape[0])
        if n == 0:
            return
        if n >= self.tail:
            for k, arr in self.a.items():
                arr[:self.tail] = rows[k][n - self.tail:]
            self.len = self.tail
            return
        if self.len + n > self.cap:
            keep = min(self.len, self.tail)
            for arr in self.a.values():
                arr[:keep] = arr[self.len - keep:self.len].copy()
            self.len = keep
        for k, arr in self.a.items():
            arr[self.len:self.len + n] = rows[k]
        self.len += n

    def push_row(self, keys: Sequence[str], cols: Sequence[np.ndarray], i: int) -> None:
        """``push`` of ONE row: row ``i`` of every column ``cols[j]`` (named ``keys[j]``) -- the same buffer contents."""
        if self.len + 1 > self.cap:
            keep = min(self.len, self.tail)
            for arr in self.a.values():
                arr[:keep] = arr[self.len - keep:self.len].copy()
            self.len = keep
        a, n = self.a, self.len
        for k, col in zip(keys, cols):
            a[k][n] = col[i]
        self.len = n + 1

    def view(self, m: int | None = None, end: int | None = None) -> dict:
        """The last ``m`` rows (None = all) of the first ``end`` rows (None = every held row)."""
        e = self.len if end is None else min(int(end), self.len)
        m = e if m is None else min(int(m), e)
        return {k: arr[e - m:e] for k, arr in self.a.items()}

    def visible(self, a: int) -> int:
        """Held rows with ``available <= a`` (a prefix: availability does not decrease within a stream)."""
        if self.len == 0:
            return 0
        av = self.a["available"]
        if int(av[self.len - 1]) <= a:
            return self.len
        return int(np.searchsorted(av[:self.len], a, side="right"))


# --------------------------------------------------------------------------------------------------------------------
# finer streams (as read from ONE target stream)
# --------------------------------------------------------------------------------------------------------------------
class _Fine:
    """Carry of one finer stream: its last appended bar (the previous close of the next bar's return), and for the
    forecast key (``rmf.forecast_key``) the row hashes of the appended finer rows no target bar can read yet
    (``dg_*``: close / availability / hash, in close order)."""
    ARRAYS: tuple = ()
    DG = ("dg_ct", "dg_av", "dg_h")               # forecast-key pending rows (state files before 1.1 do not hold them)
    SCALARS: tuple = ("n", "last_ct", "last_av", "last_present")
    TAG = 0

    def __init__(self, sid: str, bar_seconds: float):
        self.sid = str(sid)
        self.bar_seconds = float(bar_seconds)
        self.n = 0
        self.last_ct = _MIN
        self.last_av = _MIN
        self.last_row = np.full(5, np.nan)
        self.last_present = False
        self.dg_ct = np.zeros(0, dtype=np.int64)
        self.dg_av = np.zeros(0, dtype=np.int64)
        self.dg_h = np.zeros((0, 2), dtype=np.uint64)

    def tag(self) -> int:
        return int(self.TAG)

    def dg_take(self, ct: np.ndarray, av: np.ndarray) -> np.ndarray:
        """``uint64 [n, 2]``: per new target bar ``(ct_j, av_j)`` the sum of the pending finer row hashes it can read
        (``close <= ct_j``, ``available <= av_j``: a prefix of the pending rows, growing with j); those rows leave the
        pending set (the caller adds the last sum to the stream's running finer digest)."""
        n = int(ct.shape[0])
        if self.dg_ct.shape[0] == 0 or n == 0:
            return np.zeros((n, 2), dtype=np.uint64)
        nv = np.minimum(np.searchsorted(self.dg_ct, ct, side="right"), np.searchsorted(self.dg_av, av, side="right"))
        cum = np.concatenate([np.zeros((1, 2), dtype=np.uint64), FK.hcum(self.dg_h, FK.ZERO)])
        out = cum[nv]
        last = int(nv[-1])
        if last:
            self.dg_ct, self.dg_av, self.dg_h = self.dg_ct[last:], self.dg_av[last:], self.dg_h[last:]
        return out

    def _take(self, sd, t_n: int, t_last_ct: int, t_last_av: int):
        ct, av, ohl, pres = _rows_of(sd, self.last_ct)
        _check_order(f"source stream {self.sid}", ct, av, self.last_ct, self.last_av)
        if ct.shape[0] and t_n > 0 and ((ct <= t_last_ct) & (av <= t_last_av)).any():
            raise StateError(f"source stream {self.sid}: a bar that was visible at an already appended target bar "
                             "(close and availability not after it) cannot be added afterwards; append the bars of the "
                             "finer sources before the target bars that can see them")
        return ct, av, ohl, pres

    def _carry(self, ct, av, ohl, pres) -> None:
        if ct.shape[0]:
            self.dg_ct = np.concatenate([self.dg_ct, ct])
            self.dg_av = np.concatenate([self.dg_av, av])
            self.dg_h = np.concatenate([self.dg_h, FK.row_hashes(ct, av, ohl, pres, self.tag())])
            self.n += int(ct.shape[0])
            self.last_ct, self.last_av = int(ct[-1]), int(av[-1])
            self.last_row = ohl[-1].copy()
            self.last_present = bool(pres[-1])


class _RvFine(_Fine):
    """L26: keep each pending fine return until its target interval is closed."""
    ARRAYS = ("last_row", "p_ct", "p_av", "p_r2", "p_ok") + _Fine.DG
    def tag(self) -> int:
        return FK.rv_tag(self.bar_seconds)

    def __init__(self, sid, bar_seconds):
        super().__init__(sid, bar_seconds)
        self.p_ct = np.zeros(0, dtype=np.int64)
        self.p_av = np.zeros(0, dtype=np.int64)
        self.p_r2 = np.zeros(0)
        self.p_ok = np.zeros(0, dtype=bool)

    def feed(self, rows, t_n: int, t_last_ct: int) -> int:
        ct, av, ohl, pres = rows
        n = int(ct.shape[0])
        if n == 0:
            return 0
        bar_ns = float(self.bar_seconds) * 1e9
        off = 1 if self.n > 0 else 0
        e_ohl = np.vstack([self.last_row[None, :], ohl]) if off else ohl
        e_ct = np.concatenate([[self.last_ct], ct]) if off else ct
        r2, ok = FT._rv_returns_squared(e_ct, e_ohl[:, 3], bar_ns)
        self.p_ct = np.concatenate([self.p_ct, ct])
        self.p_av = np.concatenate([self.p_av, av])
        self.p_r2 = np.concatenate([self.p_r2, r2[off:]])
        self.p_ok = np.concatenate([self.p_ok, ok[off:]])
        self._carry(ct, av, ohl, pres)
        if t_n > 0:
            self._fold(t_last_ct)
        return n

    def _fold(self, last_close: int) -> None:
        cnt = int(np.searchsorted(self.p_ct, int(last_close), side="right"))
        if cnt:
            self.p_ct, self.p_av = self.p_ct[cnt:], self.p_av[cnt:]
            self.p_r2, self.p_ok = self.p_r2[cnt:], self.p_ok[cnt:]

    def rv(self, e_ct: np.ndarray, av: np.ndarray, off: int) -> np.ndarray:
        """``features.realised_variance`` of the new target bars (``e_ct`` = their closes with the previous target close in
        front when ``off``): ``RV f64[n]`` (NaN = missing)."""
        n = int(av.shape[0])
        rv = np.full(n, np.nan)
        rows = np.arange(0 if off else 1, n)
        if rows.size:
            ek = rows + off                                   # position of the bar in e_ct; its previous close is ek - 1
            rv[rows], _ = FT._rv_intervals(
                self.p_ct, self.p_av, self.p_r2, self.p_ok,
                e_ct[ek - 1], e_ct[ek], av[rows], float(self.bar_seconds) * 1e9,
            )
        self._fold(int(e_ct[-1]))
        return rv


class _LadFine(_Fine):
    """L35: one finer source of the ladder (``ladder.fine_asof`` + the fine EWMAs), kept from the latest target bar's
    visible prefix on: ``b_*`` are the fine bars that bar cannot see (late ones, and the ones closing after it)."""
    ARRAYS = ("last_row", "z", "nd", "b_ct", "b_av", "b_v") + _Fine.DG
    SCALARS = _Fine.SCALARS + ("lct",)

    def tag(self) -> int:
        return FK.ladder_tag(self.bar_seconds)

    def __init__(self, sid, bar_seconds, n_rungs: int):
        super().__init__(sid, bar_seconds)
        self.z = np.zeros((n_rungs, 2))                 # lfilter state (numerator, denominator) after the visible prefix
        self.nd = np.zeros((n_rungs, 2))                # numerator / denominator at the last visible fine bar
        self.lct = _MIN                                 # close of the latest contributing bar of the visible prefix
        self.b_ct = np.zeros(0, dtype=np.int64)
        self.b_av = np.zeros(0, dtype=np.int64)
        self.b_v = np.zeros(0)

    def feed(self, rows, cfg: FeatureConfig) -> int:
        ct, av, ohl, pres = rows
        n = int(ct.shape[0])
        if n == 0:
            return 0
        off = 1 if self.n > 0 else 0
        e_ohl = np.vstack([self.last_row[None, :], ohl]) if off else ohl
        e_pres = np.concatenate([[self.last_present], pres]) if off else pres
        with np.errstate(invalid="ignore", divide="ignore"):
            v = _ladder.bar_variance(SimpleNamespace(ohlcv=e_ohl, ohlc_present=e_pres, n_rows=int(e_ohl.shape[0])), cfg)[off:]
        self.b_ct = np.concatenate([self.b_ct, ct])
        self.b_av = np.concatenate([self.b_av, av])
        self.b_v = np.concatenate([self.b_v, v])
        self._carry(ct, av, ohl, pres)
        return n


# --------------------------------------------------------------------------------------------------------------------
# one target stream
# --------------------------------------------------------------------------------------------------------------------
def _tail_spec(cfg: FeatureConfig) -> dict:
    R = len(cfg.ladder_halflife_seconds)
    nf = cfg.n_features
    spec = {"close_time": (np.int64, ()), "available": (np.int64, ()), "logc": (np.float64, ()),
            "vol": (np.float32, ()), "X": (np.float32, (nf,)), "obs": (bool, ()), "ohlc_present": (bool, ()),
            "scale_state": (np.float32, ()), "vol_fallback": (bool, ()),
            "dig": (np.uint64, (2,)), "src_dig": (np.uint64, (2,))}
    if cfg.close_position:
        spec["close_position"] = (np.float64, ())
    if cfg.vol_estimator == "yang_zhang":
        spec["vol_ref"] = (np.float32, ())
    if cfg.calendar_har:
        spec["har_state"] = (np.float32, (len(cfg.har_halflife_days),))
    if cfg.rough_vol_features:
        spec["rough_state"] = (np.float32, (FT.S_ROUGH,))
    if cfg.rv_store:
        spec["rv_state"] = (np.float32, (len(cfg.rv_halflife_bars) + 1,))
    if cfg.slot_season:
        spec["slot_state"] = (np.float64, (2,))
        spec["slot_prev"] = (np.float64, ())        # not a Prepared column: the rewind of the slot levels (L29)
    if cfg.funding_table:
        spec["funding_state"] = (np.float32, (FT.S_FUND,))
    if cfg.ladder:
        spec["ladder_state"] = (np.float32, (R + 1,))
    return spec


class _Stream:
    SCALARS = ("n", "last_ct", "last_av", "last_present", "ew_last", "slot_s2", "slot_n", "slot_hist_from", "dig_ok")
    ARRAYS = ("last_row", "vol_z", "vol_last", "ref_z", "volm_z", "har_z", "lad_z", "rve_z", "slot_z", "slot_lvl",
              "dig_total", "src_total")
    DG_ARRAYS = ("dig_total", "src_total")       # forecast key (rmf.forecast_key); state files before 1.1 lack them

    def __init__(self, sid: str, instrument_id: str, bar_seconds: float, cfg: FeatureConfig, tail: int):
        self.sid = str(sid)
        self.instrument_id = str(instrument_id)
        self.bar_seconds = float(bar_seconds)
        self.n = 0
        self.last_ct = _MIN
        self.last_av = _MIN
        self.last_row = np.full(5, np.nan)
        self.last_present = False
        self.vol_z = np.zeros((3, 2))                   # (numerator, denominator) filter states: mid, fast, slow
        self.vol_last = np.full(3, np.nan)              # vol, vol_fast, vol_slow of the last bar (before the blanking)
        self.ref_z = np.zeros(2)                        # yang_zhang: the close-to-close standardiser (vol_ref)
        self.volm_z = np.zeros(2)                       # volume EWMA
        self.ew_last = float("nan")
        self.har_z = np.zeros((len(cfg.har_halflife_days), 2))
        self.rough_z = np.zeros((FT.S_ROUGH, 2))        # 4 Markovian log-vol scales + VoV
        self.rough_last_lv = float("nan")
        R = len(cfg.ladder_halflife_seconds)
        self.lad_z = np.zeros((R, 2))                   # own-stream rungs
        self.rve_z = np.zeros((len(cfg.rv_halflife_bars), 2))
        lay = FT.slot_layout(self.bar_seconds, _layout(cfg)) if cfg.slot_season else None
        S = int(lay[1]) if lay is not None else 0
        self.slot_z = np.zeros((S, 2))
        self.slot_lvl = np.full(S, np.nan)              # m_s: the level of slot s at its latest contributing bar
        self.slot_s2 = 0.0
        self.slot_n = 0.0
        self.slot_hist_from = 0                         # first bar whose tail row holds ``slot_prev`` (0 = every bar)
        self.rv: _RvFine | None = None
        self.lad: dict[float, _LadFine] = {}
        self.sink = None                                # callable(rows) receiving every appended block's rows (not saved)
        # forecast key: running content digests (rmf.forecast_key) of the stream's bars and of the finer rows its bars
        # read; per held row the cumulative value (tail columns ``dig`` / ``src_dig``), so an as-of inside the tail is exact
        self.dig_total = FK.ZERO.copy()
        self.src_total = FK.ZERO.copy()
        self.dig_ok = True                              # False: loaded from a state file written without the digests
        spec = _tail_spec(cfg)
        self.tail = _Tail(tail, spec)

    # ---------------------------------------------------------------------------------------------- advance
    def advance(self, cfg: FeatureConfig, ct: np.ndarray, av: np.ndarray, ohl: np.ndarray, pres: np.ndarray,
                fund_ev) -> None:
        """The expressions of ``features.prepare_stream`` on the new bars (one carried row in front)."""
        n = int(ct.shape[0])
        if n == 0:
            return
        _check_order(f"stream {self.sid}", ct, av, self.last_ct, self.last_av)
        K0 = self.n
        off = 1 if K0 > 0 else 0
        bs = self.bar_seconds
        E = np.vstack([self.last_row[None, :], ohl]) if off else np.ascontiguousarray(ohl)
        e_pres = np.concatenate([[self.last_present], pres]) if off else pres
        e_ct = np.concatenate([[self.last_ct], ct]) if off else ct
        o, h, l_, c, v = (E[:, i] for i in range(5))
        with np.errstate(invalid="ignore", divide="ignore"):
            e_logc = np.log(c)
        logc = e_logc[off:]
        e_r = np.full(n + off, np.nan)
        if n + off > 1:
            e_r[1:] = np.diff(e_logc)
        r = e_r[off:]
        w = np.ones(n)
        if not off:
            w[0] = 0.0
        fallback = np.zeros(n, dtype=bool)
        yz = cfg.vol_estimator == "yang_zhang"
        if yz:
            bv_e, fb_e = FT.yz_bar_variance(o, h, l_, c, e_pres, cfg.k_yz)
            bar_var, fallback = bv_e[off:], fb_e[off:]
        else:
            bar_var = r * r
        xv = np.array(bar_var, dtype=np.float64, copy=True)   # features._vol_from_bar_var: v[0] = 0, v[1:] = bar_var[1:]
        if not off:
            xv[0] = 0.0
        xw = xv * w

        def ewma_vol(halflife: float, z: np.ndarray, x=xw) -> np.ndarray:
            num, z[0] = _lf(x, halflife, z[0])
            den, z[1] = _lf(w, halflife, z[1])
            return _vol_of(num, den, cfg.vol_floor)

        vol_ref = None
        if yz:
            r2 = np.zeros(n)
            sl = slice(0 if off else 1, n)
            r2[sl] = r[sl] * r[sl]
            vol_ref = ewma_vol(cfg.vol_halflife_bars, self.ref_z, r2 * w)
        vol = ewma_vol(cfg.vol_halflife_bars, self.vol_z[0])
        vol_fast = ewma_vol(cfg.vol_fast_halflife, self.vol_z[1])
        vol_slow = ewma_vol(cfg.vol_slow_halflife, self.vol_z[2])
        kk = K0 + np.arange(n)
        obs = (kk - 1) >= cfg.vol_warmup_bars
        prev = np.concatenate([[self.vol_last[0]], vol])[:-1]
        prev_fast = np.concatenate([[self.vol_last[1]], vol_fast])[:-1]
        prev_slow = np.concatenate([[self.vol_last[2]], vol_slow])[:-1]
        present = e_pres[off:]
        on, hn, ln, cn, vn = o[off:], h[off:], l_[off:], c[off:], v[off:]

        X = np.zeros((n, cfg.n_features), dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            ret = r / prev
            rng_ = np.where(present, FT._log_price_ratio(hn, ln), 0.0) / prev
            body = np.where(present, FT._log_price_ratio(cn, on), 0.0) / prev
            e_gap = np.zeros(n + off)
            if n + off > 1:
                e_gap[1:] = np.where(e_pres[1:], FT._log_price_ratio(o[1:], c[:-1]), 0.0)
            gap = e_gap[off:] / prev
            vr = np.log(prev_fast / prev_slow)

            m = np.isfinite(vn) & (vn > 0)
            mw = m.astype(np.float64)
            vnum, self.volm_z[0] = _lf(np.where(m, vn, 0.0) * mw, cfg.volume_halflife_bars, self.volm_z[0])
            vden, self.volm_z[1] = _lf(mw, cfg.volume_halflife_bars, self.volm_z[1])
            ew = FT._volume_ewma(vnum, vden, m, self.ew_last)
            ew_before = np.concatenate([[self.ew_last], ew])[:-1]
            vol_present = m & np.isfinite(ew_before)
            relvol = np.where(vol_present, np.log(np.where(m, vn, 1.0) / ew_before), 0.0)

            e_dt = np.zeros(n + off)
            if n + off > 1:
                e_dt[1:] = elapsed_ns(e_ct[1:], e_ct[:-1]) * 1e-9 / bs
            gap_obs = np.log1p(e_dt[off:] - 1.0)

            lv_fast, lv_mid, lv_slow = np.log(vol_fast), np.log(vol), np.log(vol_slow)
            vr_fast_mid = 2.0 * (lv_fast - lv_mid)
            vr_mid_slow = 2.0 * (lv_mid - lv_slow)
            gk_ratio = np.where(
                present, np.log(np.maximum(FT.gk_bar_variance(on, hn, ln, cn, present), cfg.vol_floor ** 2) / vol ** 2), 0.0)

        X[:, 0] = np.clip(ret, -cfg.clip_ret, cfg.clip_ret)
        X[:, 1] = np.clip(rng_, -cfg.clip_range, cfg.clip_range)
        X[:, 2] = np.clip(body, -cfg.clip_body, cfg.clip_body)
        X[:, 3] = np.clip(gap, -cfg.clip_gap, cfg.clip_gap)
        X[:, 4] = np.clip(relvol, -cfg.clip_vol, cfg.clip_vol)
        X[:, 5] = vol_present
        X[:, 6] = present
        X[:, 7] = gap_obs
        X[:, 8] = np.clip(vr, -cfg.clip_vr, cfg.clip_vr)
        if cfg.extra_scale_features:
            X[:, FT.F] = np.clip(vr_fast_mid, -cfg.clip_vr, cfg.clip_vr)
            X[:, FT.F + 1] = np.clip(vr_mid_slow, -cfg.clip_vr, cfg.clip_vr)
            X[:, FT.F + 2] = np.clip(gk_ratio, -cfg.clip_vr, cfg.clip_vr)
        scale_state = np.clip(vr_fast_mid, -cfg.clip_vr, cfg.clip_vr)
        scale_state = np.where(obs, scale_state, 0.0)
        scale_state = np.nan_to_num(scale_state, nan=0.0, posinf=0.0, neginf=0.0)
        X[~obs] = 0.0
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        rows = {"close_time": ct, "available": av, "logc": logc, "X": X.astype(np.float32), "obs": obs,
                "ohlc_present": present, "scale_state": scale_state.astype(np.float32), "vol_fallback": fallback}
        if cfg.close_position:
            rows["close_position"] = FT.close_position(hn, ln, cn, present)
        with np.errstate(invalid="ignore", divide="ignore"):
            lv = np.log(vol)
        if cfg.calendar_har:                             # features.har_state_series
            out = np.zeros((n, len(cfg.har_halflife_days)), dtype=np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                for j, days in enumerate(cfg.har_halflife_days):
                    vt = ewma_vol(max(1.0, float(days) * 86400.0 / float(bs)), self.har_z[j])
                    out[:, j] = np.clip(2.0 * (np.log(vt) - lv), -cfg.clip_vr, cfg.clip_vr)
            out[~obs] = 0.0
            rows["har_state"] = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if cfg.rough_vol_features:                       # features.rough_vol_state_series
            out = np.zeros((n, FT.S_ROUGH), dtype=np.float64)
            floor2 = FT.rough_floor2(cfg, vol)
            center = FT.rough_center(cfg)
            lv_bar = np.zeros(n, dtype=np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                sl_r = slice(0 if off else 1, n)
                lv_bar[sl_r] = 0.5 * np.log(np.maximum(np.where(np.isfinite(xv[sl_r]), xv[sl_r], 0.0),
                                                       floor2 if np.ndim(floor2) == 0 else floor2[sl_r]))
                for j, hl in enumerate(FT.ROUGH_HALFLIVES):
                    num, self.rough_z[j, 0] = _lf(lv_bar * w, float(hl), self.rough_z[j, 0])
                    den, self.rough_z[j, 1] = _lf(w, float(hl), self.rough_z[j, 1])
                    ok = den > 0
                    e = np.full(n, np.nan)
                    e[ok] = num[ok] / den[ok]
                    out[:, j] = np.clip(2.0 * (e - lv) + center, -cfg.clip_vr, cfg.clip_vr)
                wd = (kk >= 2).astype(np.float64)
                prev_lv = np.concatenate([[self.rough_last_lv], lv_bar])[:-1]
                dlv = np.where(wd > 0, np.abs(lv_bar - prev_lv), 0.0)
                vnum, self.rough_z[4, 0] = _lf(dlv * wd, FT.ROUGH_VOV_HALFLIFE, self.rough_z[4, 0])
                vden, self.rough_z[4, 1] = _lf(wd, FT.ROUGH_VOV_HALFLIFE, self.rough_z[4, 1])
                okv = vden > 0
                ve = np.full(n, np.nan)
                ve[okv] = vnum[okv] / vden[okv]
                out[:, 4] = np.clip(np.log(np.maximum(ve, 1e-4) / 0.5), -cfg.clip_vr, cfg.clip_vr)
            if K0 + n >= 2:
                self.rough_last_lv = float(lv_bar[-1])
            out[~obs] = 0.0
            rows["rough_state"] = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if cfg.rv_store:                                 # features.realised_variance + rv_state_series
            n_rv = len(cfg.rv_halflife_bars)
            if self.rv is None:
                rows["rv_state"] = np.zeros((n, n_rv + 1), dtype=np.float32)
            else:
                rv = self.rv.rv(e_ct, av, off)
                out = np.zeros((n, n_rv + 1), dtype=np.float64)
                rpres = np.isfinite(rv)
                rx = np.where(rpres, rv, 0.0)
                rw = rpres.astype(np.float64)
                seen = np.zeros(n, dtype=bool)
                with np.errstate(invalid="ignore", divide="ignore"):
                    lv2 = 2.0 * np.log(vol)
                    for j, hl in enumerate(cfg.rv_halflife_bars):
                        num, self.rve_z[j, 0] = _lf(rx * rw, float(hl), self.rve_z[j, 0])
                        den, self.rve_z[j, 1] = _lf(rw, float(hl), self.rve_z[j, 1])
                        ok = den > 0
                        seen |= ok
                        e = np.full(n, np.nan)
                        e[ok] = num[ok] / den[ok]
                        out[:, j] = np.clip(np.log(np.maximum(e, cfg.vol_floor ** 2)) - lv2, -cfg.clip_vr, cfg.clip_vr)
                out[:, n_rv] = rpres
                out[~(obs & seen)] = 0.0
                rows["rv_state"] = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if cfg.funding_table:
            rows["funding_state"] = (np.zeros((n, FT.S_FUND), dtype=np.float32) if fund_ev is None
                                     else FT.funding_state_series(av, fund_ev))
        if cfg.ladder:
            rows["ladder_state"] = self._ladder_rows(cfg, ct, av, xw, w, lv, obs, K0)
        if cfg.slot_season:
            f0 = X[:, 0].astype(np.float32).astype(np.float64)
            rows["slot_state"], rows["slot_prev"] = self._slot_rows(cfg, f0, obs, ct, e_ct, off)

        vol_out = vol.copy()
        vol_out[kk < cfg.vol_warmup_bars] = np.nan
        rows["vol"] = vol_out.astype(np.float32)
        if vol_ref is not None:
            vol_ref = vol_ref.copy()
            vol_ref[kk < cfg.vol_warmup_bars] = np.nan
            rows["vol_ref"] = vol_ref.astype(np.float32)
        self._digest_rows(rows, ct, av, ohl, pres)
        if self.sink is not None:
            self.sink(rows)
        self.tail.push(rows)
        self.n = K0 + n
        self.last_ct, self.last_av = int(ct[-1]), int(av[-1])
        self.last_row = np.array(ohl[-1], dtype=np.float64, copy=True)
        self.last_present = bool(pres[-1])
        self.vol_last = np.array([vol[-1], vol_fast[-1], vol_slow[-1]])
        self.ew_last = float(ew[-1])

    def _digest_rows(self, rows: dict, ct, av, ohl, pres) -> None:
        """The forecast-key columns of the new rows (``rmf.forecast_key``): ``dig`` = the running digest of the stream's
        bars through each row, ``src_dig`` = the running digest of the finer rows each row can read (every bound L26 /
        L35 finer stream; ``close <= close_k``, ``available <= available_k``)."""
        rows["dig"] = FK.hcum(FK.row_hashes(ct, av, ohl, pres, FK.TAG_BARS), self.dig_total)
        self.dig_total = rows["dig"][-1].copy()
        src = np.broadcast_to(self.src_total, (int(ct.shape[0]), 2)).copy()
        fines = ([self.rv] if self.rv is not None else []) + [self.lad[f] for f in sorted(self.lad)]
        for fs in fines:
            src = FK.hadd(src, fs.dg_take(ct, av))
        rows["src_dig"] = src
        self.src_total = src[-1].copy()

    def identity(self, end: int) -> tuple | None:
        """``(digest, finer digest)`` (``uint64[2]`` each) through held row ``end - 1``; zeros for ``end == 0``; None when the
        digests are unknown (a state file written without them)."""
        if not self.dig_ok:
            return None
        if end <= 0:
            return FK.ZERO.copy(), FK.ZERO.copy()
        return self.tail.a["dig"][end - 1].copy(), self.tail.a["src_dig"][end - 1].copy()

    # ---------------------------------------------------------------------------------------------- L35
    def _ladder_rows(self, cfg, tc, ta, xw, w, lv, obs, K0) -> np.ndarray:
        """``ladder.ladder_state_detail`` for the new target bars."""
        hl = cfg.ladder_halflife_seconds
        R = len(hl)
        b = self.bar_seconds
        n = int(tc.shape[0])
        out = np.zeros((n, R + 1), dtype=np.float64)
        present = np.zeros(n, dtype=bool)
        b_ns = int(round(float(b) * 1e9))
        old_last = self.last_ct
        with np.errstate(invalid="ignore", divide="ignore"):
            for j, t in enumerate(hl):                  # own-stream rungs: the expressions of features.har_state_series
                if b <= t:
                    hb = max(1.0, t / b)
                    num, self.lad_z[j, 0] = _lf(xw, hb, self.lad_z[j, 0])
                    den, self.lad_z[j, 1] = _lf(w, hb, self.lad_z[j, 1])
                    vt = _vol_of(num, den, cfg.vol_floor)
                    out[:, j] = np.clip(2.0 * (np.log(vt) - lv), -cfg.clip_vr, cfg.clip_vr)
            use = _ladder.usable_sources(b, list(self.lad), hl)
            for f in reversed(use):                     # coarsest first: a finer current source overwrites
                fs = self.lad[f]
                nv = np.minimum(np.searchsorted(fs.b_ct, tc, side="right"), np.searchsorted(fs.b_av, ta, side="right"))
                nlast = int(nv[-1])
                lct = np.array([fs.lct], dtype=np.int64)
                x = wf = None
                if nlast:
                    ctb, avb, vb = fs.b_ct[:nlast], fs.b_av[:nlast], fs.b_v[:nlast]
                    home = np.searchsorted(tc, ctb, side="left")      # first new target bar with close >= the fine close
                    admitted = avb <= ta[home]
                    if K0 > 0:                          # a bar closing in an earlier target bar is late (weight 0)
                        admitted &= ctb > old_last
                    contrib = admitted & np.isfinite(vb)
                    x = np.where(contrib, vb, 0.0)
                    wf = contrib.astype(np.float64)
                    lct = np.maximum.accumulate(np.concatenate([lct, np.where(contrib, ctb, _MIN)]))
                lct_k = lct[nv]
                cur = (lct_k > _MIN) & (lct_k > tc - b_ns)
                unit = math.log(b / f)
                for j, t in enumerate(hl):
                    if f > t:
                        continue
                    num_e, den_e = fs.nd[j, :1], fs.nd[j, 1:]
                    if nlast:
                        hb = max(1.0, t / f)
                        num, fs.z[j, 0] = _lf(x * wf, hb, fs.z[j, 0])
                        den, fs.z[j, 1] = _lf(wf, hb, fs.z[j, 1])
                        num_e, den_e = np.concatenate([num_e, num]), np.concatenate([den_e, den])
                    if cur.any():
                        e = num_e[nv[cur]] / den_e[nv[cur]]
                        vt = np.maximum(np.sqrt(e), cfg.vol_floor)
                        out[cur, j] = np.clip(2.0 * (np.log(vt) - lv[cur]) + unit, -cfg.clip_vr, cfg.clip_vr)
                    fs.nd[j, 0], fs.nd[j, 1] = num_e[-1], den_e[-1]
                present |= cur
                fs.lct = int(lct[-1])
                if nlast:
                    fs.b_ct, fs.b_av, fs.b_v = fs.b_ct[nlast:], fs.b_av[nlast:], fs.b_v[nlast:]
        out[:, R] = present
        out[~obs] = 0.0
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # ---------------------------------------------------------------------------------------------- L29
    def _slot_rows(self, cfg, f0, obs, ct, e_ct, off) -> tuple[np.ndarray, np.ndarray]:
        """``features.slot_state_series`` for the new bars (per-slot EWMAs continued from their own state), and per bar
        the level its slot held BEFORE the bar (NaN: the bar does not contribute, or its slot had no level yet) -- the
        stored value, so that :meth:`FeatureState.slot_log_g` can rewind the levels to an earlier bar exactly."""
        n = int(ct.shape[0])
        out = np.full((n, 2), np.nan, dtype=np.float64)
        prev_lvl = np.full(n, np.nan)
        bs = self.bar_seconds
        lay = _layout(cfg)
        if FT.slot_layout(bs, lay) is None:
            return out, prev_lvl
        slot = FT.slot_of(ct, bs, lay)
        e_obs = np.concatenate([[False], obs]) if off else obs
        contrib = FT.slot_contributes(e_obs, e_ct, bs)[off:]
        hl = FT.slot_halflife_occurrences(bs, cfg.slot_halflife_days, lay)
        a = np.abs(np.asarray(f0, dtype=np.float64))
        e = np.full(n, np.nan)
        initial_levels = self.slot_lvl.copy()
        first = np.zeros(n)
        idx = np.flatnonzero(contrib)
        if idx.size:
            # the per-slot filters of ``_ewma_parts(a[slot's bars], 1, hl)``, every slot advanced together: one vector
            # step per occurrence index (``_lf``'s recursion; occurrence 0 continues the slot's own filter state)
            order = idx[np.argsort(slot[idx], kind="stable")]             # grouped by slot, in time order within a slot
            s_sorted = slot[order]
            starts = np.concatenate([[0], np.flatnonzero(np.diff(s_sorted)) + 1]).astype(np.int64)
            ends = np.concatenate([starts[1:], [order.size]])
            lens = ends - starts
            gs = s_sorted[starts]                                         # the slot of each group
            a_s = a[order] * 1.0
            decay = 0.5 ** (1.0 / hl)
            num, den = np.empty(order.size), np.empty(order.size)
            num[starts] = self.slot_z[gs, 0] + a_s[starts]
            den[starts] = self.slot_z[gs, 1] + 1.0
            longest = int(lens.max())
            if longest > 1:
                rank = np.arange(order.size, dtype=np.int64) - np.repeat(starts, lens)
                by_rank = np.argsort(rank, kind="stable")
                cuts = np.searchsorted(rank[by_rank], np.arange(1, longest + 1))
                for r in range(1, cuts.shape[0]):
                    pos = by_rank[cuts[r - 1]:cuts[r]]                    # the bars with occurrence index r
                    num[pos] = decay * num[pos - 1] + a_s[pos]
                    den[pos] = decay * den[pos - 1] + 1.0
            v = num / den
            e[order] = v
            later = np.ones(order.size, dtype=bool)                       # every bar but the first of its slot's run
            later[starts] = False
            prev_lvl[order[later]] = v[np.flatnonzero(later) - 1]
            prev_lvl[order[starts]] = self.slot_lvl[gs]
            had = np.isfinite(self.slot_lvl[gs])                          # the slot had a level before these bars
            first[order[starts[~had]]] = 1.0
            last = ends - 1
            self.slot_lvl[gs] = v[last]
            self.slot_z[gs, 0] = decay * num[last]
            self.slot_z[gs, 1] = decay * den[last]
        s2 = FT.slot_square_series(slot, e, contrib, len(initial_levels), initial=initial_levels)
        cnt = _cum(first, self.slot_n) if self.n > 0 else np.cumsum(first)
        self.slot_s2, self.slot_n = float(s2[-1]), float(cnt[-1])
        out[:, 0] = e
        ok = cnt > 0
        out[ok, 1] = np.maximum(s2[ok], 0.0) / cnt[ok]
        return out, prev_lvl


def _pairs(prev: np.ndarray, new: np.ndarray) -> np.ndarray:
    """``[prev_0, new_0, prev_1, new_1, ...]``: a function of the features module that reads bar ``i`` and its
    predecessor ``i - 1`` only, evaluated on these pairs, gives at position ``2 s + 1`` exactly its value for stream ``s``
    (the positions ``2 s`` mix two streams and are dropped)."""
    out = np.empty((prev.shape[0], 2), dtype=np.result_type(prev, new))
    out[:, 0], out[:, 1] = prev, new
    return out.reshape(-1)


def _advance_one_bar(cfg: FeatureConfig, ss: Sequence[_Stream], ct: np.ndarray, av: np.ndarray, ohl: np.ndarray,
                     pres: np.ndarray, fevs: Sequence) -> None:
    """:meth:`_Stream.advance` of ONE new bar for each of S streams of one bar size that already hold bars and read no
    bound finer stream (no L26 intraday stream, no L35 source): the case of a serving process appending the latest bar
    of every stream.  Every expression of ``advance`` (with ``n = 1`` and the carried row in front) is evaluated on
    ``[S]`` arrays, one element per stream: the same float64 operations on the same operands in the same order -- element-
    wise numpy operations do not depend on the other elements of their array -- so every row and every carried number
    is bit-equal to S calls of ``advance`` (tests: ``test_state_serving``, one-bar appends against ``prepare``).  The
    recursion step of ``_lf`` for one sample is ``y = z + x``, ``z <- decay * y`` (here on arrays).  The features-module
    functions that read the previous bar (Yang-Zhang variance, slot contribution) are evaluated on (previous, new) pairs
    (:func:`_pairs`); the funding state is read per stream (its events are the stream's own)."""
    S = len(ss)
    s0 = ss[0]
    bs = s0.bar_seconds
    last_ct = np.fromiter((s.last_ct for s in ss), dtype=np.int64, count=S)
    last_av = np.fromiter((s.last_av for s in ss), dtype=np.int64, count=S)
    bad = (ct <= last_ct) | (av < last_av)
    if bad.any():                                       # the message of advance's check, for the first offending stream
        i = int(np.flatnonzero(bad)[0])
        _check_order(f"stream {ss[i].sid}", ct[i:i + 1], av[i:i + 1], ss[i].last_ct, ss[i].last_av)
    K0 = np.fromiter((s.n for s in ss), dtype=np.int64, count=S)
    P = np.stack([s.last_row for s in ss])              # the carried rows (previous bar), [S, 5]
    ppres = np.fromiter((s.last_present for s in ss), dtype=bool, count=S)
    o0, c0 = P[:, 0], P[:, 3]
    o, h, l_, c, v = (np.ascontiguousarray(ohl[:, i]) for i in range(5))
    with np.errstate(invalid="ignore", divide="ignore"):
        logc0, logc = np.log(c0), np.log(c)
    r = logc - logc0
    yz = cfg.vol_estimator == "yang_zhang"
    if yz:
        bv_e, fb_e = FT.yz_bar_variance(_pairs(o0, o), _pairs(P[:, 1], h), _pairs(P[:, 2], l_), _pairs(c0, c),
                                        _pairs(ppres, pres), cfg.k_yz)
        bar_var, fallback = bv_e[1::2], fb_e[1::2]
    else:
        bar_var, fallback = r * r, np.zeros(S, dtype=bool)
    xw = np.array(bar_var, dtype=np.float64, copy=True) * 1.0          # xv * w with w = 1

    def lf1(x, halflife, zcol):
        """``_lf`` of one sample per stream: ``zcol`` [S] is updated in place, the output returned."""
        decay = 0.5 ** (1.0 / halflife)
        y = zcol + x
        zcol[:] = decay * y
        return y

    def ewma_vol(halflife, z, x=xw):                    # z: [S, 2] (numerator, denominator) filter states
        num = lf1(x, halflife, z[:, 0])
        den = lf1(1.0, halflife, z[:, 1])
        return _vol_of(num, den, cfg.vol_floor)

    def gather(name):
        return np.stack([getattr(s, name) for s in ss])

    vol_z = gather("vol_z")                             # [S, 3, 2]
    vz = [np.ascontiguousarray(vol_z[:, j]) for j in range(3)]
    vol_ref = None
    if yz:
        ref_z = gather("ref_z")
        vol_ref = ewma_vol(cfg.vol_halflife_bars, ref_z, (r * r) * 1.0)
    vol = ewma_vol(cfg.vol_halflife_bars, vz[0])
    vol_fast = ewma_vol(cfg.vol_fast_halflife, vz[1])
    vol_slow = ewma_vol(cfg.vol_slow_halflife, vz[2])
    obs = (K0 - 1) >= cfg.vol_warmup_bars
    vol_last = gather("vol_last")
    prev, prev_fast, prev_slow = vol_last[:, 0], vol_last[:, 1], vol_last[:, 2]
    present = pres
    X = np.zeros((S, cfg.n_features), dtype=np.float64)
    volm_z = gather("volm_z")
    ew_last = np.fromiter((s.ew_last for s in ss), dtype=np.float64, count=S)
    with np.errstate(invalid="ignore", divide="ignore"):
        ret = r / prev
        rng_ = np.where(present, FT._log_price_ratio(h, l_), 0.0) / prev
        body = np.where(present, FT._log_price_ratio(c, o), 0.0) / prev
        gap = np.where(present, FT._log_price_ratio(o, c0), 0.0) / prev
        vr = np.log(prev_fast / prev_slow)
        m = np.isfinite(v) & (v > 0)
        mw = m.astype(np.float64)
        vnum = lf1(np.where(m, v, 0.0) * mw, cfg.volume_halflife_bars, volm_z[:, 0])
        vden = lf1(mw, cfg.volume_halflife_bars, volm_z[:, 1])
        ew = FT._volume_ewma(vnum, vden, m, ew_last, parallel=True)
        vol_present = m & np.isfinite(ew_last)
        relvol = np.where(vol_present, np.log(np.where(m, v, 1.0) / ew_last), 0.0)
        gap_obs = np.log1p(elapsed_ns(ct, last_ct) * 1e-9 / bs - 1.0)
        lv_fast, lv_mid, lv_slow = np.log(vol_fast), np.log(vol), np.log(vol_slow)
        vr_fast_mid = 2.0 * (lv_fast - lv_mid)
        vr_mid_slow = 2.0 * (lv_mid - lv_slow)
        gk_ratio = np.where(
            present, np.log(np.maximum(FT.gk_bar_variance(o, h, l_, c, present), cfg.vol_floor ** 2) / vol ** 2), 0.0)
    X[:, 0] = np.clip(ret, -cfg.clip_ret, cfg.clip_ret)
    X[:, 1] = np.clip(rng_, -cfg.clip_range, cfg.clip_range)
    X[:, 2] = np.clip(body, -cfg.clip_body, cfg.clip_body)
    X[:, 3] = np.clip(gap, -cfg.clip_gap, cfg.clip_gap)
    X[:, 4] = np.clip(relvol, -cfg.clip_vol, cfg.clip_vol)
    X[:, 5] = vol_present
    X[:, 6] = present
    X[:, 7] = gap_obs
    X[:, 8] = np.clip(vr, -cfg.clip_vr, cfg.clip_vr)
    if cfg.extra_scale_features:
        X[:, FT.F] = np.clip(vr_fast_mid, -cfg.clip_vr, cfg.clip_vr)
        X[:, FT.F + 1] = np.clip(vr_mid_slow, -cfg.clip_vr, cfg.clip_vr)
        X[:, FT.F + 2] = np.clip(gk_ratio, -cfg.clip_vr, cfg.clip_vr)
    scale_state = np.clip(vr_fast_mid, -cfg.clip_vr, cfg.clip_vr)
    scale_state = np.where(obs, scale_state, 0.0)
    scale_state = np.nan_to_num(scale_state, nan=0.0, posinf=0.0, neginf=0.0)
    X[~obs] = 0.0
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    rows = {"close_time": ct, "available": av, "logc": logc, "X": X.astype(np.float32), "obs": obs,
            "ohlc_present": present, "scale_state": scale_state.astype(np.float32), "vol_fallback": fallback}
    if cfg.close_position:
        rows["close_position"] = FT.close_position(h, l_, c, present)
    with np.errstate(invalid="ignore", divide="ignore"):
        lv = np.log(vol)
    har_z = None
    if cfg.calendar_har:                                 # features.har_state_series
        har_z = gather("har_z")                          # [S, J, 2]
        out = np.zeros((S, len(cfg.har_halflife_days)), dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            for j, days in enumerate(cfg.har_halflife_days):
                vt = ewma_vol(max(1.0, float(days) * 86400.0 / float(bs)), har_z[:, j])
                out[:, j] = np.clip(2.0 * (np.log(vt) - lv), -cfg.clip_vr, cfg.clip_vr)
        out[~obs] = 0.0
        rows["har_state"] = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    rough_z = None
    rough_lv_new = None
    if cfg.rough_vol_features:                           # features.rough_vol_state_series
        rough_z = gather("rough_z")                      # [S, 5, 2]
        prev_lv = np.fromiter((s.rough_last_lv for s in ss), dtype=np.float64, count=S)
        floor2 = FT.rough_floor2(cfg, vol)
        center = FT.rough_center(cfg)
        with np.errstate(invalid="ignore", divide="ignore"):
            lv_bar = 0.5 * np.log(np.maximum(np.where(np.isfinite(bar_var), bar_var, 0.0), floor2))
            out = np.zeros((S, FT.S_ROUGH), dtype=np.float64)
            for j, hl in enumerate(FT.ROUGH_HALFLIVES):
                num = lf1(lv_bar, float(hl), rough_z[:, j, 0])
                den = lf1(1.0, float(hl), rough_z[:, j, 1])
                e = num / np.where(den > 0, den, 1.0)
                out[:, j] = np.clip(2.0 * (e - lv) + center, -cfg.clip_vr, cfg.clip_vr)
            wd = (K0 >= 2).astype(np.float64)
            dlv = np.where(wd > 0, np.abs(lv_bar - prev_lv), 0.0)
            vnum = lf1(dlv * wd, FT.ROUGH_VOV_HALFLIFE, rough_z[:, 4, 0])
            vden = lf1(wd, FT.ROUGH_VOV_HALFLIFE, rough_z[:, 4, 1])
            ve = np.where(vden > 0, vnum / np.where(vden > 0, vden, 1.0), np.nan)
            out[:, 4] = np.clip(np.log(np.maximum(ve, 1e-4) / 0.5), -cfg.clip_vr, cfg.clip_vr)
        out[~obs] = 0.0
        rows["rough_state"] = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        rough_lv_new = lv_bar
    if cfg.rv_store:                                     # no intraday stream bound to these streams: the zero rows
        rows["rv_state"] = np.zeros((S, len(cfg.rv_halflife_bars) + 1), dtype=np.float32)
    if cfg.funding_table:
        rows["funding_state"] = np.concatenate(
            [np.zeros((1, FT.S_FUND), dtype=np.float32) if fev is None else FT.funding_state_series(av[i:i + 1], fev)
             for i, fev in enumerate(fevs)])
    lad_z = None
    if cfg.ladder:                                       # _ladder_rows without a source: the own-stream rungs only
        lad_z = gather("lad_z")                          # [S, R, 2]
        hl = cfg.ladder_halflife_seconds
        R = len(hl)
        out = np.zeros((S, R + 1), dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            for j, t in enumerate(hl):
                if bs <= t:
                    hb = max(1.0, t / bs)
                    num = lf1(xw, hb, lad_z[:, j, 0])
                    den = lf1(1.0, hb, lad_z[:, j, 1])
                    vt = _vol_of(num, den, cfg.vol_floor)
                    out[:, j] = np.clip(2.0 * (np.log(vt) - lv), -cfg.clip_vr, cfg.clip_vr)
        out[~obs] = 0.0
        rows["ladder_state"] = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    slot_upd = None
    if cfg.slot_season:                                  # _slot_rows with n = 1
        sl_out = np.full((S, 2), np.nan, dtype=np.float64)
        prev_lvl = np.full(S, np.nan)
        lay = _layout(cfg)
        if FT.slot_layout(bs, lay) is not None:
            slot = FT.slot_of(ct, bs, lay)
            contrib = FT.slot_contributes(_pairs(np.zeros(S, dtype=bool), obs), _pairs(last_ct, ct), bs)[1::2]
            hlo = FT.slot_halflife_occurrences(bs, cfg.slot_halflife_days, lay)
            f0 = X[:, 0].astype(np.float32).astype(np.float64)
            a = np.abs(np.asarray(f0, dtype=np.float64))
            e = np.full(S, np.nan)
            first = np.zeros(S)
            idx = np.flatnonzero(contrib)
            g = slot[idx]
            z0 = np.array([ss[i].slot_z[k, 0] for i, k in zip(idx.tolist(), g.tolist())], dtype=np.float64)
            z1 = np.array([ss[i].slot_z[k, 1] for i, k in zip(idx.tolist(), g.tolist())], dtype=np.float64)
            lvl = np.array([ss[i].slot_lvl[k] for i, k in zip(idx.tolist(), g.tolist())], dtype=np.float64)
            decay = 0.5 ** (1.0 / hlo)
            num = z0 + a[idx] * 1.0
            den = z1 + 1.0
            vv = num / den
            e[idx] = vv
            prev_lvl[idx] = lvl
            had = np.isfinite(lvl)
            first[idx[~had]] = 1.0
            slot_n = np.fromiter((s.slot_n for s in ss), dtype=np.float64, count=S)
            current = np.stack([s.slot_lvl for s in ss])
            current[idx, g] = vv
            s2 = FT.slot_square_sum(current)
            cnt = slot_n + first
            sl_out[:, 0] = e
            ok = cnt > 0
            sl_out[ok, 1] = np.maximum(s2[ok], 0.0) / cnt[ok]
            slot_upd = (idx, g, vv, decay * num, decay * den, s2, cnt)
        rows["slot_state"], rows["slot_prev"] = sl_out, prev_lvl
    vol_out = vol.copy()
    vol_out[K0 < cfg.vol_warmup_bars] = np.nan
    rows["vol"] = vol_out.astype(np.float32)
    if vol_ref is not None:
        vol_ref = vol_ref.copy()
        vol_ref[K0 < cfg.vol_warmup_bars] = np.nan
        rows["vol_ref"] = vol_ref.astype(np.float32)
    # forecast key (rmf.forecast_key): one row hash per stream, added to each stream's running digest; these streams read
    # no finer stream, so their finer digest stays what it was
    rows["dig"] = FK.hadd(gather("dig_total"), FK.row_hashes(ct, av, ohl, pres, FK.TAG_BARS))
    rows["src_dig"] = gather("src_total")
    # ---- write back: the tail rows and the carried state of every stream
    keys = list(s0.tail.a)
    cols = [rows[k] for k in keys]
    vol_z[:, 0], vol_z[:, 1], vol_z[:, 2] = vz
    vlast = np.stack([vol, vol_fast, vol_slow], axis=1)
    for i, s in enumerate(ss):
        if s.sink is not None:
            s.sink({k: col[i:i + 1] for k, col in zip(keys, cols)})
        s.tail.push_row(keys, cols, i)
        s.n = int(K0[i]) + 1
        s.last_ct, s.last_av = int(ct[i]), int(av[i])
        s.last_row = np.array(ohl[i], dtype=np.float64, copy=True)
        s.last_present = bool(pres[i])
        s.vol_last = vlast[i].copy()
        s.ew_last = float(ew[i])
        s.vol_z = vol_z[i].copy()
        s.volm_z = volm_z[i].copy()
        s.dig_total = rows["dig"][i].copy()
        if yz:
            s.ref_z = ref_z[i].copy()
        if har_z is not None:
            s.har_z = har_z[i].copy()
        if rough_z is not None:
            s.rough_z = rough_z[i].copy()
            s.rough_last_lv = float(rough_lv_new[i])
        if lad_z is not None:
            s.lad_z = lad_z[i].copy()
    if slot_upd is not None:
        idx, g, vv, zn, zd, s2, cnt = slot_upd
        for j, (i, k) in enumerate(zip(idx.tolist(), g.tolist())):
            s = ss[i]
            s.slot_lvl[k] = vv[j]
            s.slot_z[k, 0], s.slot_z[k, 1] = zn[j], zd[j]
        for i, s in enumerate(ss):
            s.slot_s2, s.slot_n = float(s2[i]), float(cnt[i])


class _LevelLookup:
    """Duck type of ``features.SlotLookup`` over the CURRENT slot levels of G streams (``levels [G, slots]``, NaN = the
    slot has no value): the "flat bar index" ``gk`` of ``slot_season_log_g`` is the row of the stream, whose state is the
    state at its last bar."""

    def __init__(self, levels: np.ndarray):
        self.levels = np.asarray(levels, dtype=np.float64)

    def level(self, slot, gk, base):
        return self.levels[np.asarray(gk, dtype=np.int64) - base, np.asarray(slot, dtype=np.int64)]


# --------------------------------------------------------------------------------------------------------------------
# the state
# --------------------------------------------------------------------------------------------------------------------
class FeatureState:
    """See the module docstring.  Build with :meth:`from_store` (or :meth:`load`), advance with :meth:`append`."""

    def __init__(self, fcfg: FeatureConfig, meta: MetaTable, *, tail_bars: int = DEFAULT_TAIL_BARS):
        if not isinstance(fcfg, FeatureConfig):
            raise StateError("fcfg must be a rmf.features.FeatureConfig")
        if isinstance(tail_bars, bool) or int(tail_bars) != tail_bars or int(tail_bars) < 2:
            raise StateError(f"tail_bars must be an integer >= 2, got {tail_bars!r}")
        self.cfg = fcfg
        self.meta = meta
        self.tail_bars = int(tail_bars)
        self._s: dict[str, _Stream] = {}
        self._by_inst: dict[str, list] = {}
        self._rv_sid: dict[str, str] = {}               # instrument -> its stream in the L26 intraday store
        self.data_version = ""
        self.rv_data_version = ""
        self.funding_data_version = ""
        self.ladder_data_versions: dict[float, str] = {}
        self.n_appends = 0
        self._head = -1
        self._epoch = 0                                 # bumped by every change of the held bars (cache of ``rewind``)
        self._rewound = None

    # ---------------------------------------------------------------------------------------------- construction
    @classmethod
    def from_store(cls, store: Store, fcfg: FeatureConfig, sources=None, *, tail_bars: int = DEFAULT_TAIL_BARS,
                   block_rows: int | None = None, _rv_end_ns=None) -> "FeatureState":
        """The state after every bar of ``store`` (and of the bound finer stores), i.e. what ``features.prepare(store,
        fcfg, sources=sources)`` computes, kept as recursion state + the last ``tail_bars`` rows per stream.  ``sources``:
        as ``prepare`` (``{bar_seconds: Store | store directory}``; read only with ``feature.ladder``).  The L26 intraday
        store and the L31 funding table are opened from the feature config, as ``prepare`` opens them.

        ``block_rows`` (None = every stream in one pass): the streams are taken one after the other in blocks of at most
        ``block_rows`` bars, before each block the finer bars with ``available`` not after the block's last bar -- the
        same recursions continued block by block (this module's contract: the same bits), with a transient bounded by
        the block instead of by the longest stream."""
        self = cls(fcfg, store.meta, tail_bars=tail_bars)
        rv_store = FT.load_rv_store(fcfg.rv_store, end_ns=_rv_end_ns) if fcfg.rv_store else None
        lsrc = FT.source_stores(sources) if fcfg.ladder else {}
        if block_rows is None:
            self._ingest(store, rv_store, lsrc, digest=False)
        else:
            if isinstance(block_rows, bool) or int(block_rows) != block_rows or int(block_rows) < 1:
                raise StateError(f"block_rows must be an integer >= 1, got {block_rows!r}")
            self._ingest_blocks(store, rv_store, lsrc, int(block_rows))
        self.data_version = str(store.data_version)
        self.rv_data_version = str(rv_store.data_version) if rv_store is not None else ""
        self.ladder_data_versions = {float(f): str(st.data_version) for f, st in sorted(lsrc.items())}
        self.n_appends = 0
        return self

    # ---------------------------------------------------------------------------------------------- inspection
    @property
    def streams(self) -> list:
        return sorted(self._s)

    @property
    def bar_sizes(self) -> set:
        """The bar sizes (seconds) of the state's streams."""
        return {float(s.bar_seconds) for s in self._s.values()}

    @property
    def head_ns(self) -> int:
        """Latest ``available`` among the appended target bars (-1 for an empty state)."""
        return int(self._head)

    def n_bars(self, sid: str, asof=None) -> int:
        """Bars appended so far for a stream (0 for an unknown stream); with ``asof`` before the head: the stream's bars
        with ``available <= asof`` (module docstring, "As-of rules"; :meth:`rewind`)."""
        s = self._s.get(sid)
        if s is None:
            return 0
        vis = self.rewind(asof)
        return int(s.n) if vis is None else int(s.n) - (int(s.tail.len) - vis[sid])

    def head_at(self, asof=None) -> int:
        """``head_ns`` of the state as it was at ``asof``: the latest ``available`` <= asof among its target bars (the
        head itself for ``asof`` None or not before it; -1 when no bar was available then)."""
        vis = self.rewind(asof)
        if vis is None:
            return self.head_ns
        heads = [int(s.tail.a["available"][vis[sid] - 1]) for sid, s in self._s.items() if vis[sid] > 0]
        return max(heads, default=-1)

    def rewind(self, asof) -> dict | None:
        """None when ``asof`` (ISO string or int64 ns) is None or not before the head; else ``{stream id: held rows with
        available <= asof}`` for EVERY stream of the state.  An as-of the tail cannot reach is refused (:class:`StateError`):
        a stream whose held rows all became available after it while it has older bars (the bars visible at the as-of
        are no longer held, so neither its rows nor the state's head at the as-of are known)."""
        if asof is None:
            return None
        a = _asof_ns(asof)
        if a >= self.head_ns:
            return None
        hit = self._rewound
        if hit is not None and hit[0] == self._epoch and hit[1] == a:
            return hit[2]
        out = {}
        for sid, s in self._s.items():
            v = s.tail.visible(a)
            if v == 0 and int(s.n) > int(s.tail.len):
                raise StateError(f"snapshot asof {a} lies before the state's head {self.head_ns} by more than the tail: "
                                 f"stream {sid} holds {int(s.tail.len)} rows (tail_bars={self.tail_bars}), all available "
                                 "after the as-of; build the state with a larger tail_bars, from a store cut at the as-of, "
                                 "or use the cold path")
            out[sid] = v
        self._rewound = (self._epoch, a, out)
        return out

    def stream_identity(self, sid: str, asof=None) -> tuple | None:
        """The forecast-key identity of a stream at ``asof`` (``rmf.forecast_key``): ``(m, digest, finer digest)`` = the
        number of its bars visible then, the content digest of those bars and of the finer rows its last visible bar can
        read (``uint64[2]`` each) -- the numbers the store path computes from the same bars (tests).  ``(0, 0, 0)`` for
        an unknown stream or one without a bar at the as-of; None when the state was loaded from a file written without
        the digests (rebuild it with :meth:`from_store` to get keys)."""
        s = self._s.get(sid)
        if s is None:
            return 0, FK.ZERO.copy(), FK.ZERO.copy()
        vis = self.rewind(asof)
        end = int(s.tail.len) if vis is None else int(vis[sid])
        got = s.identity(end)
        if got is None:
            return None
        return (int(s.n) if vis is None else int(s.n) - (int(s.tail.len) - end)), got[0], got[1]

    @property
    def feature_hash(self) -> str:
        return FT.prepared_feature_hash(self.cfg, self.rv_data_version, self.funding_data_version,
                                        dict(self.ladder_data_versions))

    def source_heads(self) -> dict:
        """``{"rv" | bar_seconds: latest available}`` of the finer bars the state holds, per role: the EARLIEST such time
        over the target streams that read the role (-1 = a stream has none yet).  A caller that follows growing source
        stores loads the rows after it (``load_store_since``); rows a stream already holds are skipped by ``append``."""
        out: dict = {}
        for s in self._s.values():
            if s.rv is not None:
                out["rv"] = min(out.get("rv", s.rv.last_av), s.rv.last_av)
            for f, fs in s.lad.items():
                out[f] = min(out.get(f, fs.last_av), fs.last_av)
        return {k: (int(v) if v != _MIN else -1) for k, v in out.items()}

    # ---------------------------------------------------------------------------------------------- append
    def append(self, bars, sources=None, *, rv=None, meta: MetaTable | None = None) -> dict:
        """Advance by new bars; O(new bars).  ``bars``: a ``Store`` or ``{stream id: StreamData-like}`` (``close_time,
        available, ohlcv[, ohlc_present, bar_seconds, instrument_id]``); for every stream the rows closing after the
        state's last bar of that stream are taken (rows the state already holds are skipped, so a re-loaded store and a
        store of new rows only are both fine).  ``sources``: ``{bar_seconds: Store | mapping}`` = new bars of the ladder
        sources (L35); ``rv``: new bars of the L26 intraday store.  Finer bars are applied first (module docstring, "As-of
        rules").  ``meta``: replaces the metadata table (default: the ``Store``'s own, when ``bars`` is one).  Returns the
        number of rows taken per role."""
        if meta is None and isinstance(bars, Store):
            meta = bars.meta
        lsrc = {}
        if sources:
            if not self.cfg.ladder:
                raise StateError("sources were given but feature.ladder is off")
            lsrc = {float(f): v for f, v in dict(sources).items() if v is not None}
            try:
                _ladder.check_roles(lsrc)
            except ValueError as exc:
                raise StateError(str(exc)) from exc
        if rv is not None and not self.cfg.rv_store:
            raise StateError("rv bars were given but feature.rv_store is off")
        taken = self._ingest(bars, rv, lsrc)
        if meta is not None:
            self.meta = meta
        self.n_appends += 1
        return taken

    def add_streams(self, bars, sources=None, *, rv=None, meta: MetaTable | None = None) -> dict:
        """Add streams that are NEW to the state, from their WHOLE history: exactly what ``from_store`` computes for
        them (each stream's rows depend on its own bars and on the finer bars of its own instrument only), merged into
        this state.  ``bars``: a ``Store`` or ``{stream id: StreamData-like}`` holding only new streams (a stream the
        state holds is refused: it continues with :meth:`append`); ``sources`` / ``rv``: as ``from_store`` -- the finer
        stores with the WHOLE history of the new streams' instruments (default for ``rv``: ``feature.rv_store`` opened
        as ``from_store`` opens it; ``sources`` is read only with ``feature.ladder``).  The caller gives complete
        histories, as for ``from_store``: the state cannot tell a whole history from a part of one.  ``meta``: replaces
        the metadata table (default: the ``Store``'s own, when ``bars`` is one; it must describe every stream).  The data
        identity is chained (``data_version`` and the source versions of the bound roles).  Returns the rows taken per
        role, as :meth:`append`."""
        items = _stream_items(bars)
        old = [sid for sid, _ in items if sid in self._s]
        if old:
            raise StateError(f"add_streams adds new streams only; the state already holds {old[:5]} (use append)")
        if not items:
            return {"bars": 0, "rv": 0, "ladder": 0}
        if meta is None and isinstance(bars, Store):
            meta = bars.meta
        cfg = self.cfg
        rv_src = rv if rv is not None else (FT.load_rv_store(cfg.rv_store) if cfg.rv_store else None)
        if rv is not None and not cfg.rv_store:
            raise StateError("rv bars were given but feature.rv_store is off")
        if sources and not cfg.ladder:
            raise StateError("sources were given but feature.ladder is off")
        lsrc = FT.source_stores(sources) if (cfg.ladder and sources) else {}
        sub = FeatureState(cfg, meta if meta is not None else self.meta, tail_bars=self.tail_bars)
        sub._rv_sid = dict(self._rv_sid)                # one intraday stream per instrument, across both (checked there)
        taken = sub._ingest(dict(items), rv_src, lsrc, funding_parent=self)
        self._epoch += 1
        if meta is not None:
            self.meta = meta
        for sid, s in sub._s.items():
            self._s[sid] = s
            self._by_inst.setdefault(split_stream_id(sid)[0], []).append(s)
        self._rv_sid.update(sub._rv_sid)
        self._head = max(self._head, sub._head)

        def chain(prev: str, part: str) -> str:
            return hashlib.sha256((str(prev) + "|add|" + part).encode("utf-8")).hexdigest()

        if taken["bars"]:
            self.data_version = chain(self.data_version, sub.data_version)
        if taken["rv"]:
            self.rv_data_version = chain(self.rv_data_version, sub.rv_data_version)
        for f, v in sub.ladder_data_versions.items():
            self.ladder_data_versions[f] = chain(self.ladder_data_versions.get(f, ""), v)
        if sub.funding_data_version:
            self.funding_data_version = sub.funding_data_version
        self.n_appends += 1
        return taken

    def _ingest_blocks(self, store: Store, rv_store, lsrc: Mapping, block_rows: int) -> None:
        """``from_store(block_rows=...)``: stream by stream, block by block (see there)."""
        indices = {f: _ladder.source_index(src, f) for f, src in lsrc.items()}
        for sid in store.streams:                       # every stream exists first: none "appears after the state was built"
            self._new_stream(sid, store.data(sid))
        rv_by_inst: dict = {}
        if rv_store is not None:
            for fsid in rv_store.streams:
                rv_by_inst.setdefault(split_stream_id(fsid)[0], []).append(fsid)
        for sid in store.streams:
            sd = store.data(sid)
            if getattr(sd, "has_revisions", False):
                sd = first_release(sd)       # first-release vintage, as features.prepare
            inst = split_stream_id(sid)[0]
            K = int(sd.n_rows)
            for a in range(0, K, block_rows):
                b = min(K, a + block_rows)
                last = int(sd.available[b - 1])
                rv = {f: _upto(rv_store.data(f), last) for f in rv_by_inst.get(inst, [])} or None
                lad = {}
                for f, src in lsrc.items():
                    fsid = indices[f].get(sd.instrument_id)
                    if fsid is not None:
                        lad[f] = {fsid: _upto(src.data(fsid), last)}
                self._ingest({sid: _rows_slice(sd, a, b)}, rv, lad, digest=False)

    def _stream_from_data(self, sid: str, sd) -> _Stream:
        inst = getattr(sd, "instrument_id", None) or split_stream_id(sid)[0]
        bs = float(getattr(sd, "bar_seconds", None) or split_stream_id(sid)[1])
        return _Stream(sid, inst, bs, self.cfg, self.tail_bars)

    def _register_stream(self, s: _Stream) -> None:
        self._s[s.sid] = s
        self._by_inst.setdefault(split_stream_id(s.sid)[0], []).append(s)

    def _new_stream(self, sid: str, sd) -> _Stream:
        s = self._stream_from_data(sid, sd)
        self._register_stream(s)
        return s

    def _ingest(self, bars, rv, lsrc: Mapping, *, digest: bool = True, funding_parent=None) -> dict:
        cfg = self.cfg
        items = _stream_items(bars)
        new_streams: dict[str, list[_Stream]] = {}
        targets = []
        for sid, sd in items:
            if getattr(sd, "has_revisions", False):
                sd = first_release(sd)       # first-release vintage, as features.prepare
            s = self._s.get(sid)
            if s is None:
                if self._s and (cfg.rv_store or self.ladder_data_versions):
                    # its rows would need the finer bars of its instrument from their first bar on; the state keeps only
                    # what the latest target bars cannot see yet, so that history is gone
                    raise StateError(f"{sid}: a stream that first appears after the state was built cannot be appended "
                                     "while finer sources (L26 / L35) are bound -- append holds only the finer bars the "
                                     "latest target bars cannot see, not the history the new stream's rows need; add it "
                                     "with add_streams(its whole history, sources=..., rv=...) or rebuild with from_store")
                s = self._stream_from_data(sid, sd)
                new_streams.setdefault(split_stream_id(sid)[0], []).append(s)
            rows = _rows_of(sd, s.last_ct)
            _check_order(f"stream {sid}", rows[0], rows[1], s.last_ct, s.last_av)
            if rows[0].size:
                targets.append((s, rows))

        def instrument_streams(inst):
            return (*self._by_inst.get(inst, ()), *new_streams.get(inst, ()))

        dig ={"bars": hashlib.sha256(), "rv": hashlib.sha256(), "ladder": {}}
        taken = {"bars": 0, "rv": 0, "ladder": 0}

        def note(h, sid, ct, av, ohl):
            if digest and ct.shape[0]:
                h.update(sid.encode("utf-8") + b"|")
                for arr in (ct, av, ohl):
                    h.update(np.ascontiguousarray(arr).tobytes() + b"|")

        # Prepare views of every input before changing any state. A late or
        # malformed stream must not leave earlier streams ahead of data_version.
        rv_ids = {}
        rv_updates = []
        for fsid, fsd in _stream_items(rv):
            inst = split_stream_id(fsid)[0]
            known = rv_ids.setdefault(inst, self._rv_sid.get(inst, fsid))
            if known != fsid:
                raise ValueError(f"feature.rv_store: instrument {inst} has several streams ({known}, {fsid}); the intraday "
                                 "store must hold one stream per instrument")
            fb = float(getattr(fsd, "bar_seconds", None) or split_stream_id(fsid)[1])
            before = None
            for s in instrument_streams(inst):
                if not fb < s.bar_seconds:
                    continue
                fine = s.rv if s.rv is not None else _RvFine(fsid, fb)
                before = fine.last_ct if before is None else min(before, fine.last_ct)
                rows = fine._take(fsd, s.n, s.last_ct, s.last_av)
                rv_updates.append((s, fine, rows))
            if digest and before is not None:
                note(dig["rv"], fsid, *_rows_of(fsd, before)[:3])
        ladder_updates = []
        for f, src in sorted(lsrc.items()):
            bound = set()
            has_rows = False
            h = hashlib.sha256()
            for fsid, fsd in _stream_items(src if not isinstance(src, (str, os.PathLike)) else Store.load(src)):
                fb = float(getattr(fsd, "bar_seconds", None) or split_stream_id(fsid)[1])
                if abs(fb - float(f)) > 1e-9:
                    continue                             # ladder.bind_sources: only the stream of exactly this bar size
                inst = getattr(fsd, "instrument_id", None) or split_stream_id(fsid)[0]
                if inst in bound:
                    raise StateError(f"ambiguous ladder streams for {inst}, bar_seconds={f}")
                bound.add(inst)
                before = None
                for s in instrument_streams(split_stream_id(fsid)[0]):
                    if s.instrument_id != inst or not float(f) < s.bar_seconds:
                        continue
                    fs = s.lad.get(float(f))
                    if fs is None:
                        if any(abs(previous - f) <= 2e-9 for previous in s.lad):
                            raise StateError(f"ambiguous ladder role for {inst}, bar_seconds={f}")
                        fs = _LadFine(fsid, fb, len(cfg.ladder_halflife_seconds))
                    elif fs.sid != fsid or fs.bar_seconds != fb:
                        raise StateError(f"changed ladder stream for {inst}, bar_seconds={f}")
                    before = fs.last_ct if before is None else min(before, fs.last_ct)
                    rows = fs._take(fsd, s.n, s.last_ct, s.last_av)
                    has_rows |= bool(rows[0].size)
                    ladder_updates.append((s, float(f), fs, rows))
                if digest and before is not None:
                    note(h, fsid, *_rows_of(fsd, before)[:3])
            if digest and has_rows:
                dig["ladder"][f] = h
        ftab = FT.load_funding_table(cfg.funding_table) if cfg.funding_table else None
        owner = self if funding_parent is None else funding_parent
        if ftab is not None and owner.funding_data_version != str(ftab.version):
            # A revised event can change a retained query even when no new bar is ingested.
            # Check before mutating state, including when extending the stream universe.
            for stream in owner._s.values():
                if not stream.n:
                    continue
                rows = stream.tail.view()
                events = ftab.events.get(split_stream_id(stream.sid)[0])
                old = rows["funding_state"]
                current = (np.zeros_like(old) if events is None
                           else FT.funding_state_series(rows["available"], events))
                if not np.array_equal(current, old):
                    raise StateError("funding history changed for retained bars, rebuild the feature state")

        self._epoch += 1
        for streams in new_streams.values():
            for s in streams:
                self._register_stream(s)
        self._rv_sid.update(rv_ids)
        # A target bar reads the fine bars with available <= its own availability.
        for s, fine, rows in rv_updates:
            s.rv = fine
            taken["rv"] += fine.feed(rows, s.n, s.last_ct)
        for s, f, fine, rows in ladder_updates:
            s.lad[f] = fine
            taken["ladder"] += fine.feed(rows, cfg)
        if ftab is not None:
            self.funding_data_version = str(ftab.version)
        one: dict[float, list] = {}                     # streams with ONE new bar and no bound finer stream, by bar size
        for s, (ct, av, ohl, pres) in targets:
            fev = ftab.events.get(split_stream_id(s.sid)[0]) if ftab is not None else None
            if ct.shape[0] == 1 and s.n > 0 and s.rv is None and not s.lad:
                one.setdefault(s.bar_seconds, []).append((s, ct, av, ohl, pres, fev))
            else:
                s.advance(cfg, ct, av, ohl, pres, fev)
                self._head = max(self._head, s.last_av)
            taken["bars"] += int(ct.shape[0])
            note(dig["bars"], s.sid, ct, av, ohl)
        for grp in one.values():                        # every stream's own recursions, evaluated across the streams
            _advance_one_bar(cfg, [g[0] for g in grp], np.concatenate([g[1] for g in grp]),
                             np.concatenate([g[2] for g in grp]), np.concatenate([g[3] for g in grp]),
                             np.concatenate([g[4] for g in grp]), [g[5] for g in grp])
            self._head = max(self._head, max(int(g[2][0]) for g in grp))
        # ---- data identity: chain the digests of what was added (from_store replaces these with the stores' own)
        def chain(prev: str, h, got: int) -> str:
            return hashlib.sha256((str(prev) + "|" + h.hexdigest()).encode("utf-8")).hexdigest() if got else prev

        if digest:
            self.data_version = chain(self.data_version, dig["bars"], taken["bars"])
            self.rv_data_version = chain(self.rv_data_version, dig["rv"], taken["rv"])
            for f, h in dig["ladder"].items():
                self.ladder_data_versions[f] = chain(self.ladder_data_versions.get(f, ""), h, 1)
        return taken

    # ---------------------------------------------------------------------------------------------- snapshot
    def snapshot(self, asof=None, *, streams: Sequence[str] | None = None, bars: int | None = None,
                 copy: bool = False, slot_state: bool = True) -> Prepared:
        """A ``Prepared`` holding the last rows of the state's streams, every one bit-equal to the row ``prepare`` gives.

        ``asof`` (ISO string or int64 UTC ns; None = the head).  At or after ``head_ns``: the last held rows.  BEFORE the
        head: every stream's held rows with ``available <= asof`` (a prefix of its rows, because availability does not
        decrease within a stream), i.e. exactly the rows ``prepare`` gives on the stores cut at the as-of -- every row is a
        function of its own bar and the earlier ones (and of the finer bars with ``available`` not after its own), so the
        later bars change none of them.  This reaches back as far as the tail does: :meth:`rewind` refuses an as-of at
        which a stream's visible rows are no longer held, and a request of ``bars`` rows is refused when fewer rows are
        held at the as-of while the stream has older bars (:class:`StateError`; build the state with a larger
        ``tail_bars``, from a store cut at the as-of, or use the cold path).  A stream without any bar at the as-of is
        left out (as a stream without rows is absent from a cut store).  ``streams``: only these stream ids (unknown ids
        are left out); ``bars``: only the last ``bars`` rows of each (default: every held row).  The arrays are VIEWS of
        the state's buffers, valid until the next :meth:`append` (``copy=True`` detaches them).  Row ``i`` of a stream is
        its bar ``n_bars(sid, asof) - rows + i``; consumers that index bars from the stream's start must use
        :meth:`n_bars`.  The L29 horizon factor of the last bar comes from :meth:`slot_log_g` (the tail may not hold every
        slot's latest bar); ``slot_state=False`` leaves the L29 columns out of the snapshot (``Prepared.slot_season``
        False), for a consumer that takes the factor from :meth:`slot_log_g` anyway (``api.predict``: the sampler then
        builds no slot index).  ``data_version`` is the state's own (the identity of what it has seen, also for an
        earlier as-of)."""
        vis = self.rewind(asof)
        cfg = self.cfg
        want = self.streams if streams is None else [s for s in dict.fromkeys(streams) if s in self._s]
        out = {}
        for sid in want:
            s = self._s[sid]
            if vis is None:
                v = s.tail.view(bars)
            else:
                end = vis[sid]
                if end == 0:
                    continue                             # no bar of the stream was available at the as-of
                if bars is not None and end < int(bars) and int(s.n) > int(s.tail.len):
                    raise StateError(f"snapshot asof {_asof_ns(asof)}: stream {sid} holds {end} rows at the as-of but "
                                     f"{int(bars)} are asked and older bars are no longer held (tail_bars="
                                     f"{self.tail_bars}); build the state with a larger tail_bars, from a store cut at "
                                     "the as-of, or use the cold path")
                v = s.tail.view(bars, end=end)
            if copy:
                v = {k: a.copy() for k, a in v.items()}
            out[sid] = PreparedStream(
                sid=sid, bar_seconds=s.bar_seconds, close_time=v["close_time"], available=v["available"], logc=v["logc"],
                vol=v["vol"], X=v["X"], obs=v["obs"], ohlc_present=v["ohlc_present"], scale_state=v["scale_state"],
                vol_fallback=v["vol_fallback"], vol_ref=v.get("vol_ref"), har_state=v.get("har_state"),
                rv_state=v.get("rv_state"), slot_state=v.get("slot_state") if slot_state else None,
                funding_state=v.get("funding_state"), ladder_state=v.get("ladder_state"),
                rough_state=v.get("rough_state"), close_position=v.get("close_position"))
        slots = bool(cfg.slot_season) and bool(slot_state)
        extra = ({"slot_layout": _layout(cfg) if slots else "auto"}
                 if "slot_layout" in Prepared.__dataclass_fields__ else {})
        prep = Prepared(out, self.data_version, self.feature_hash, self.meta, seasonality=bool(cfg.seasonality),
                        calendar_har=bool(cfg.calendar_har), rv_state=bool(cfg.rv_store),
                        rv_data_version=self.rv_data_version, slot_season=slots,
                        funding_state=bool(cfg.funding_table), funding_data_version=self.funding_data_version,
                        ladder=bool(cfg.ladder),
                        ladder_halflife_seconds=tuple(cfg.ladder_halflife_seconds) if cfg.ladder else (),
                        ladder_data_versions={f: v for f, v in sorted(self.ladder_data_versions.items())},
                        rough_vol_features=bool(cfg.rough_vol_features), **extra)
        prep._cache[SNAPSHOT_KEY] = True                 # sampler._Flat: the inference-only row-wise prefix sums
        return prep

    def _levels_at(self, s: _Stream, end: int, lay: str) -> np.ndarray:
        """The slot levels of a stream at its held row ``end - 1``: the current levels with every slot that received a
        contribution in the later held rows set back to the level stored with its FIRST such contribution (``slot_prev``:
        the value itself, so the rewind is exact)."""
        lv = s.slot_lvl
        L = int(s.tail.len)
        if end >= L:
            return lv
        if int(s.n) - L + end < int(s.slot_hist_from):
            raise StateError(f"stream {s.sid}: this state was saved without the slot history (L29) of these rows; the "
                             "slot levels cannot be rewound to the as-of (rebuild the state with from_store)")
        e = s.tail.a["slot_state"][end:L, 0]
        later = np.flatnonzero(np.isfinite(e))          # the later bars that contributed to their slot
        if later.size == 0:
            return lv
        slot = FT.slot_of(s.tail.a["close_time"][end:L][later], s.bar_seconds, lay)
        u, first = np.unique(slot, return_index=True)   # the earliest contribution of each slot after the as-of
        lv = lv.copy()
        lv[u] = s.tail.a["slot_prev"][end:L][later[first]]
        return lv

    def slot_log_g(self, sids: Sequence[str], d, h, asof=None) -> np.ndarray:
        """L29 ``log G [B, Q]`` (float32) on the same nominal UTC grid as the sampler's ``tgt_slot_g``.

        At ``asof`` the grid starts at each stream's last visible close and the slot levels rewind to that bar.
        With ``asof=None`` both use the head. An inactive layout or an unobserved target bar gives 0.
        """
        d = np.asarray(d, dtype=np.int64).reshape(-1)
        h = np.asarray(h, dtype=np.int64).reshape(-1)
        out = np.zeros((len(sids), d.shape[0]), dtype=np.float32)
        if not self.cfg.slot_season:
            return out
        vis = self.rewind(asof)
        lay = _layout(self.cfg)
        groups: dict[float, list] = {}                  # streams of one bar size share the slot layout: one call each
        for i, sid in enumerate(sids):
            s = self._s[sid]
            end = int(s.tail.len) if vis is None else vis[sid]
            if end and FT.slot_layout(s.bar_seconds, lay) is not None and bool(s.tail.a["obs"][end - 1]):
                groups.setdefault(s.bar_seconds, []).append((i, s, end))
        for bs, members in groups.items():
            rows = np.array([i for i, _, _ in members], dtype=np.int64)
            close = np.array([s.tail.a["close_time"][e - 1] for _, s, e in members], dtype=np.int64)
            state = np.stack([s.tail.a["slot_state"][e - 1] for _, s, e in members])                # (e_k, m2_k) per stream
            levels = np.stack([self._levels_at(s, e, lay) for _, s, e in members])                  # [G, slots]
            # "stream" g of this call = the last bar of stream g: row g of ``state`` / ``close``, levels of row g
            out[rows] = FT.slot_season_log_g(state, close, bs, np.arange(rows.size, dtype=np.int64), d, h, base=0,
                                             lookup=_LevelLookup(levels), layout=lay).astype(np.float32)
        return out

    # ---------------------------------------------------------------------------------------------- persistence
    def save(self, path, *, overwrite: bool = False) -> Path:
        """Write the state to ``path`` (npz of numeric arrays and one JSON header; no pickle), atomically.  An existing
        file is refused unless ``overwrite`` (a serving process that re-saves its own state file passes it)."""
        p = Path(path)
        if p.exists() and not overwrite:
            raise FileExistsError(f"{p} exists (pass overwrite=True to replace a state file)")
        arrays: dict = {}
        streams = []

        def put(prefix: str, obj) -> dict:
            for name in obj.ARRAYS:
                arrays[f"{prefix}.{name}"] = np.asarray(getattr(obj, name))
            return {name: (bool(getattr(obj, name)) if isinstance(getattr(obj, name), (bool, np.bool_)) else
                           repr(float(getattr(obj, name))) if isinstance(getattr(obj, name), float) else
                           int(getattr(obj, name))) for name in obj.SCALARS}

        for i, sid in enumerate(self.streams):
            s = self._s[sid]
            ent = {"sid": sid, "instrument_id": s.instrument_id, "bar_seconds": s.bar_seconds, "scalars": put(f"s{i}", s),
                   "tail_len": int(s.tail.len), "rv": None, "ladder": []}
            if self.cfg.rough_vol_features:
                arrays[f"s{i}.rough_z"] = np.asarray(s.rough_z)
                ent["scalars"]["rough_last_lv"] = repr(float(s.rough_last_lv))
            for k, a in s.tail.view().items():
                arrays[f"s{i}.tail.{k}"] = a
            if s.rv is not None:
                ent["rv"] = {"sid": s.rv.sid, "bar_seconds": s.rv.bar_seconds, "tag": str(s.rv.tag()),
                             "scalars": put(f"s{i}.rv", s.rv)}
            for j, f in enumerate(sorted(s.lad)):
                fs = s.lad[f]
                ent["ladder"].append({"f": f, "sid": fs.sid, "bar_seconds": fs.bar_seconds,
                                      "tag": str(fs.tag()), "scalars": put(f"s{i}.lad{j}", fs)})
            streams.append(ent)
        header = {"format": STATE_FORMAT, "feature": self.cfg.to_dict(), "tail_bars": self.tail_bars,
                  "data_version": self.data_version, "rv_data_version": self.rv_data_version,
                  "funding_data_version": self.funding_data_version,
                  "ladder_data_versions": {repr(float(f)): v for f, v in sorted(self.ladder_data_versions.items())},
                  "n_appends": self.n_appends, "rv_sid": dict(sorted(self._rv_sid.items())),
                  "meta": {"records": self.meta.to_records(), "vocab": self.meta.vocab}, "streams": streams}
        # one npz member per array NAME, not per stream: the arrays of all streams concatenated (raveled) with the owning
        # stream index and the shape of each piece (a file of 5 000 streams holds ~100 members instead of ~150 000)
        groups: dict[str, list] = {}
        for key, arr in arrays.items():
            owner, _, name = key.partition(".")
            groups.setdefault(name, []).append((int(owner[1:]), np.asarray(arr)))
        packed = {}
        for name, items in groups.items():
            packed[name] = np.concatenate([a.ravel() for _, a in items])
            packed[name + "#owner"] = np.array([o for o, _ in items], dtype=np.int64)
            packed[name + "#shape"] = np.array([a.shape for _, a in items], dtype=np.int64).reshape(len(items), -1)
        packed["__header__"] = np.frombuffer(json.dumps(header, sort_keys=True).encode("utf-8"), dtype=np.uint8)
        p.parent.mkdir(parents=True, exist_ok=True)
        from .artifact import _publish_new_file
        fd, name = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")
        tmp = Path(name)
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez(fh, **packed)
                fh.flush()
                os.fsync(fh.fileno())
            if overwrite:
                os.replace(tmp, p)
            else:
                _publish_new_file(tmp, p)
        finally:
            tmp.unlink(missing_ok=True)
        return p

    @classmethod
    def load(cls, path) -> "FeatureState":
        """The state written by :meth:`save` (``allow_pickle=False``); it continues bit-equal to the one that was saved.
        ``numpy.load`` allocates each member by the shape its ``.npy`` header declares, so the file is first bounded by
        :func:`rmf.security.check_npz_file` (every member a non-object ``.npy`` whose declared bytes equal its size, the
        total <= ``MAX_STATE_BYTES``); a refusal is a :class:`StateError` raised before any array is read."""
        from . import security as SEC

        try:
            SEC.check_npz_file(Path(path))
        except SEC.UnsafeFile as exc:
            raise StateError(f"unsafe state file: {exc}") from None
        with np.load(Path(path), allow_pickle=False) as z:
            packed = {k: z[k] for k in z.files}
        try:
            header = json.loads(bytes(packed.pop("__header__")).decode("utf-8"))
            if not isinstance(header, dict) or header.get("format") != STATE_FORMAT:
                raise StateError("unsupported state format")
            fcfg = FeatureConfig(**header["feature"])
            tail, entries = header["tail_bars"], header["streams"]
            if type(tail) is not int or tail < 2 or not isinstance(entries, list):
                raise StateError("invalid saved tail or stream list")
            spec = _tail_spec(fcfg)
            per_row = sum(np.dtype(dt).itemsize * math.prod(shape) for dt, shape in spec.values())
            # Bound declared runtime buffers, not just the compressed file's
            # stored arrays: the tail's capacity is twice the requested size.
            if 2 * tail * len(entries) * per_row > SEC.MAX_STATE_BYTES:
                raise StateError("saved tail capacity exceeds state memory limit")
            ids = set()
            for entry in entries:
                sid, m = entry["sid"], entry["tail_len"]
                if (not isinstance(sid, str) or sid in ids or type(m) is not int or not 0 <= m <= 2 * tail):
                    raise StateError("invalid saved stream identity or tail length")
                ids.add(sid)
            data = {}
            names = [k for k in packed if "#" not in k]
            if set(packed) != {v for name in names for v in (name, name+"#owner", name+"#shape")}:
                raise StateError("invalid packed state array names")
            for name in names:
                flat, owners, shapes = packed[name], packed[name + "#owner"], packed[name + "#shape"]
                if (flat.ndim != 1 or owners.ndim != 1 or shapes.ndim != 2
                        or owners.dtype.kind not in "iu" or shapes.dtype.kind not in "iu"
                        or len(owners) != len(shapes) or len(set(owners.tolist())) != len(owners)
                        or (owners < 0).any() or (owners >= len(entries)).any() or (shapes < 0).any()):
                    raise StateError("invalid packed state owner or shape")
                offset = 0
                for owner, shape in zip(owners.tolist(), shapes.tolist()):
                    n = math.prod(shape)  # Python integers: no wraparound.
                    if n > len(flat) - offset:
                        raise StateError("packed state shape exceeds array")
                    data[f"s{owner}.{name}"] = flat[offset:offset+n].reshape(shape)
                    offset += n
                if offset != len(flat):
                    raise StateError("packed state shape does not cover array")
        except StateError:
            raise
        except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
            raise StateError(f"invalid saved feature state: {exc}") from exc
        meta = MetaTable.from_records(header["meta"]["records"], vocab=header["meta"]["vocab"])
        self = cls(fcfg, meta, tail_bars=int(header["tail_bars"]))
        self.data_version = header["data_version"]
        self.rv_data_version = header["rv_data_version"]
        self.funding_data_version = header["funding_data_version"]
        self.ladder_data_versions = {float(f): v for f, v in header["ladder_data_versions"].items()}
        self.n_appends = int(header["n_appends"])
        self._rv_sid = dict(header["rv_sid"])

        # forecast-key arrays (rmf.forecast_key) that a file written before them does not hold: the state still serves
        # every number exactly; its streams carry no key (``stream_identity`` -> None) -- rebuild with from_store for keys
        optional = set(_Stream.DG_ARRAYS) | set(_Fine.DG)

        def get(prefix: str, obj, scalars: Mapping) -> bool:
            whole = True
            for name in obj.ARRAYS:
                key = f"{prefix}.{name}"
                if key not in data and name in optional:
                    whole = False
                    continue
                setattr(obj, name, np.array(data[key], copy=True))
            allowed = set(obj.SCALARS)
            if isinstance(obj, _Stream):
                allowed.add("rough_last_lv")
            if not isinstance(scalars, Mapping) or set(scalars) - allowed:
                raise StateError(f"{prefix}: unknown saved scalar field")
            for name, val in scalars.items():
                original = getattr(obj, name)
                if isinstance(original, (bool, np.bool_)):
                    if type(val) is not bool:
                        raise StateError(f"{prefix}.{name}: expected boolean")
                elif isinstance(original, (int, np.integer)):
                    if type(val) is not int:
                        raise StateError(f"{prefix}.{name}: expected integer")
                elif isinstance(original, (float, np.floating)):
                    if not isinstance(val, (int, float, str)) or isinstance(val, bool):
                        raise StateError(f"{prefix}.{name}: expected real number")
                    try:
                        val = float(val)
                    except (ValueError, OverflowError) as exc:
                        raise StateError(f"{prefix}.{name}: invalid real number") from exc
                setattr(obj, name, val)
            if f"{prefix}.rough_z" in data:
                obj.rough_z = np.array(data[f"{prefix}.rough_z"], copy=True)
            return whole

        for i, ent in enumerate(header["streams"]):
            s = _Stream(ent["sid"], ent["instrument_id"], float(ent["bar_seconds"]), fcfg, self.tail_bars)
            whole = get(f"s{i}", s, ent["scalars"]) and "dig_ok" in ent["scalars"]
            m = int(ent["tail_len"])
            for k in s.tail.a:
                key = f"s{i}.tail.{k}"
                if key not in data and k == "slot_prev":
                    # a file written before the slot history existed: serving at the head is unchanged; the levels
                    # cannot be rewound to rows held before the load (``_levels_at`` refuses that)
                    s.tail.a[k][:m] = np.nan
                    s.slot_hist_from = int(s.n)
                    continue
                if key not in data and k in ("dig", "src_dig"):
                    s.tail.a[k][:m] = 0
                    whole = False
                    continue
                if key not in data:
                    raise StateError(f"{key}: missing saved tail array")
                array = data[key]
                dst = s.tail.a[k][:m]
                if array.shape != dst.shape or array.dtype != dst.dtype:
                    raise StateError(f"{key}: saved tail shape or dtype mismatch")
                dst[...] = array
            if type(s.n) is not int or s.n < m:
                raise StateError(f"s{i}: tail length exceeds available row count")
            s.tail.len = m
            if ent["rv"] is not None:
                s.rv = _RvFine(ent["rv"]["sid"], float(ent["rv"]["bar_seconds"]))
                prefix = f"s{i}.rv"
                scalars = ent["rv"]["scalars"]
                if f"{prefix}.p_r2" not in data and f"{prefix}.p_cs" in data:
                    # Older v1 states kept cumulative values. Recover the
                    # pending increments at their original saved precision.
                    data[f"{prefix}.p_r2"] = np.diff(data[f"{prefix}.p_cs"], prepend=float(scalars["cs_base"]))
                    data[f"{prefix}.p_ok"] = np.diff(data[f"{prefix}.p_cn"], prepend=int(scalars["cn_base"])) > 0
                    scalars = {key: scalars[key] for key in s.rv.SCALARS}
                whole = get(prefix, s.rv, scalars) and whole
                # Historical fine digests cannot be relabelled without the
                # original rows. Preserve predictions but withhold mixed keys.
                whole = whole and ent["rv"].get("tag") == str(s.rv.tag())
            for j, le in enumerate(ent["ladder"]):
                fs = s.lad[float(le["f"])] = _LadFine(le["sid"], float(le["bar_seconds"]), len(fcfg.ladder_halflife_seconds))
                whole = get(f"s{i}.lad{j}", fs, le["scalars"]) and whole
                tag = fs.tag()
                if "tag" in le:
                    whole = whole and le["tag"] == str(tag)
                elif tag >= 1 << 63:  # legacy sub-millisecond tags were rounded
                    whole = False
            if not whole:
                s.dig_ok = False
            self._s[s.sid] = s
            self._by_inst.setdefault(split_stream_id(s.sid)[0], []).append(s)
            if s.n:
                self._head = max(self._head, int(s.last_av))
        return self


def load_store_since(directory, after_available_ns: int) -> Store:
    """The rows of a store directory with ``available > after_available_ns`` (parquet filter: earlier rows are not
    materialised) as a ``Store`` -- the ``bars`` argument of :meth:`FeatureState.append` for a serving process that follows
    a growing store (``after_available_ns`` = the state's ``head_ns``).  Streams without such rows are left out."""
    from .bartable import read_parquet_filtered

    d = Path(directory)
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    mj = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    meta = MetaTable.from_records(mj["records"], vocab=mj["vocab"])
    streams = {}
    for e in man["streams"]:
        t = read_parquet_filtered(d / e["file"], available_op=">", available_ns=int(after_available_ns))
        if t.num_rows == 0:
            continue
        stream = _stream_from_table(t, e["instrument_id"], e["bar_seconds"])
        streams[e["sid"]] = first_release(stream)   # first-release vintage, as features.prepare
    return Store(man["name"] + f"@>{int(after_available_ns)}", meta, streams)


__all__ = ["DEFAULT_TAIL_BARS", "STATE_FORMAT", "FeatureState", "StateError", "load_store_since"]
