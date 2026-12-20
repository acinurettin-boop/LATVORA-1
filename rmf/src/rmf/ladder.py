"""Multi-resolution variance ladder (features side: numpy; causal).

One calendar-time ladder of variance states for a target stream with bar size ``b``.  The streams that can feed it are the
target stream itself and the bound FINER streams of the SAME instrument (``sources``: bar size ``f < b`` -> stream data; may
be empty).  For every rung ``T`` of ``halflife_seconds`` (seconds; default ``LADDER_HALFLIFE_SECONDS``):

    rung_T(k) = clip(log(E_T^f(k) * (b / f) / vol_k^2 ), +-feature.clip_vr )

    f        = the FINEST stream with bar size f <= T that is CURRENT at bar k (the target stream, f = b, is always
               current; a finer source is current under the rule below).  No such stream -> the column is 0 (absent).
               Hence a rung with T < b exists only where a finer source is current.
    v_f      = that stream's per-bar variance, the configured estimator exactly as ``features.prepare_stream`` computes it
               (``bar_variance``): close-to-close r^2, or Yang-Zhang with OHLC (a bar without OHLC falls back to r^2); the
               stream's first bar has none.  A return over a gap of the stream is ONE bar's variance (as in features.py).
    E_T^f(k) = the bias-corrected EWMA of v_f with half-life max(1, T / f) bars OF THAT STREAM (decay 0.5^(1/hl) per bar),
               evaluated AS-OF bar k, floored at vol_floor^2 (as the square of ``_vol_from_bar_var``).
    (b / f)  = conversion to target-bar units;  vol_k = the model's standardiser of the target (floored EWMA volatility).

Own-stream rungs (f = b) are computed by the very expressions of ``features.har_state_series``; therefore without a finer
source and with ``halflife_seconds = 86400 * feature.har_halflife_days`` the rung columns equal L24's ``har_state`` bit for
bit whenever ``b <= min(T)`` (``har_identity_halflife_seconds``; tests on synthetic streams and on a real hourly stream).

As-of rule for a finer stream (the L26 rule).  Store invariants: fine closes strictly increase, availability does not
decrease.  At target bar k (close ``c_k``, availability ``a_k``) the VISIBLE fine bars are those with ``close <= c_k`` AND
``available <= a_k``: a prefix of the fine stream of length ``J(k) = min(#{close <= c_k}, #{available <= a_k})``.  The state
used at k is the EWMA state after fine bar ``J(k) - 1``; no fine bar outside that prefix is read at k.

Late fine bars (precise definition).  Every fine bar j has one HOME target bar ``h(j)`` = the first target bar with
``c_h >= close_j`` (the target bar whose interval it closes in).  It is ADMITTED iff ``available_j <= a_{h(j)}``.  A fine bar
that is not admitted (late: it was not available when its home bar was) has weight 0 in the numerator AND the denominator of
every EWMA, at its home bar (where it is not even visible) and at EVERY later target bar (where it is visible): its per-bar
variance never enters any rung, exactly as L26 drops a late intraday return from the interval it closes in and from the next
one.  The decay still advances one fine bar over it (weight-0 bars are treated like the missing bars of the L26 / volume
EWMAs), and its close remains the previous close of the next fine bar's return / overnight term (as in L26) -- that next
bar is read only where it is itself visible, when the late bar's close is available too.  ``h(j) <= k`` for every visible
bar, so the weights of the prefix depend on target bars ``<= k`` only: the whole construction is a causal prefix recursion
over both streams (bit-equal under truncation of both at a time, and when anything with ``available > a_k`` changes).

Current / presence.  A finer source is CURRENT at k iff the latest contributing fine bar of its visible prefix (admitted,
finite variance) closes in ``(c_k - b, c_k]`` -- the finer state reaches into the target bar's own interval.  Where it is not
current (before the fine data begins, in an outage, when the source is not bound) its state is not used: the rung falls
back to the next coarser current stream (finally the target stream when ``b <= T``; else 0).  So a row without a current
finer source is exactly the row a run without any source produces -- the state a missing optional source gives at
inference.  The last column is the presence flag: 1 iff at least one finer source is current at k and feeds a rung.

Output ``f32[K, R + 1]`` (``R`` rungs in the order of ``halflife_seconds`` + presence); rows where the target bar is not
observed (``obs`` False: warm-up) are 0.

Vendor consistency (design §5 item 8): archives of two resolutions can disagree.  The ladder never mixes prices of two
streams inside one statistic (each rung is one stream's EWMA over the target's standardiser), so a disagreement moves a rung
only through the fine stream's own returns and is bounded by the clip; ``source_disagreement`` flags the affected target
bars (diagnostic, not a model input).

Integration is a thin call: ``ladder_state(LadderTarget(...the locals of prepare_stream...), sources, cfg, halflives)``;
``bind_sources`` matches the streams of a store with source stores by instrument and bar size, ``ladder_requirements`` /
``ladder_hash_material`` give the artifact's ``scope.requires`` entries and what the feature hash must cover (role, bar
size, ``data_version``; never a path).  This module imports ``features`` lazily (``features`` may import it).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

LADDER_HALFLIFE_SECONDS = (900.0, 3600.0, 14400.0, 86400.0, 604800.0, 2592000.0)  # default of feature.ladder_halflife_seconds
LADDER_ROLE = "ladder"  # role of a bound finer source in ``scope.requires`` / ``panels[].sources``
LADDER_PRESENCE_NAME = "ladder_fine_present"
DAY_SECONDS = 86400.0



def _first_release(sd):
    """Revised streams enter at their first-release vintage (store.first_release); others unchanged."""
    if not getattr(sd, "has_revisions", False):
        return sd
    from .store import first_release
    return first_release(sd)

def _ft():
    """``rmf.features`` (lazy: features.py may import this module)."""
    from . import features

    return features


# --------------------------------------------------------------------------- configuration helpers
def ladder_halflives(halflife_seconds=None, cfg=None) -> tuple:
    """Validated rung half-lives (seconds).  ``None`` -> ``cfg.ladder_halflife_seconds`` when the feature config has the key,
    else ``LADDER_HALFLIFE_SECONDS``.  Refused: empty, non-finite, <= 0, duplicates.  The order given is the column order."""
    if halflife_seconds is None:
        halflife_seconds = getattr(cfg, "ladder_halflife_seconds", None) if cfg is not None else None
    if halflife_seconds is None:
        halflife_seconds = LADDER_HALFLIFE_SECONDS
    try:
        hl = tuple(float(x) for x in halflife_seconds)
    except (TypeError, ValueError):
        raise ValueError(f"feature.ladder_halflife_seconds must be a list of numbers, got {halflife_seconds!r}") from None
    if not hl or not all(math.isfinite(x) and x > 0 for x in hl) or len(set(hl)) != len(hl):
        raise ValueError("feature.ladder_halflife_seconds must be a non-empty list of distinct positive numbers, got "
                         f"{halflife_seconds!r}")
    return hl


def ladder_width(halflife_seconds=None) -> int:
    """Number of query-scalar columns of the ladder: ``R + 1`` (rungs + presence flag)."""
    return len(ladder_halflives(halflife_seconds)) + 1


def _rung_name(t: float) -> str:
    return f"ladder_{int(t)}s" if float(t).is_integer() else f"ladder_{t:g}s"


def ladder_column_names(halflife_seconds=None) -> tuple:
    """Column names in output order: ``ladder_<T>s`` per rung, then ``ladder_fine_present``."""
    return tuple(_rung_name(t) for t in ladder_halflives(halflife_seconds)) + (LADDER_PRESENCE_NAME,)


def usable_sources(target_bar_seconds: float, source_bar_seconds: Sequence[float] = (), halflife_seconds=None) -> tuple:
    """Bar sizes (ascending = finest first) of the sources that can feed a rung of a target with bar size ``b``: strictly
    finer (``f < b``) and ``f <= T`` for at least one rung.  Other sources are ignored by ``ladder_state``."""
    b = float(target_bar_seconds)
    hl = ladder_halflives(halflife_seconds)
    fs = sorted({float(f) for f in source_bar_seconds})
    if any(not (math.isfinite(f) and f > 0) for f in fs):
        raise ValueError(f"ladder source bar sizes must be positive numbers, got {list(source_bar_seconds)!r}")
    return tuple(f for f in fs if f < b and any(f <= t for t in hl))


def ladder_schema(target_bar_seconds: float, source_bar_seconds: Sequence[float] = (), halflife_seconds=None) -> list:
    """Feature-schema entries (JSON-able), one per output column, for a target bar size and the bound source bar sizes.

    Rung entry: ``name``, ``kind="rung"``, ``halflife_seconds``, ``streams`` = the candidate streams finest first, each
    ``{"bar_seconds", "role" ("ladder" | "target"), "halflife_bars" = max(1, T / f), "unit_factor" = b / f}``,
    ``exists`` (False = no candidate: the column is always 0), ``needs_source`` (T < b).  Last entry: the presence flag."""
    b = float(target_bar_seconds)
    hl = ladder_halflives(halflife_seconds)
    fine = usable_sources(b, source_bar_seconds, hl)
    out = []
    for t in hl:
        streams = [{"bar_seconds": f, "role": LADDER_ROLE, "halflife_bars": max(1.0, t / f), "unit_factor": b / f}
                   for f in fine if f <= t]
        if b <= t:
            streams.append({"bar_seconds": b, "role": "target", "halflife_bars": max(1.0, t / b), "unit_factor": 1.0})
        out.append({"name": _rung_name(t), "kind": "rung", "halflife_seconds": t, "streams": streams,
                    "exists": bool(streams), "needs_source": bool(t < b)})
    out.append({"name": LADDER_PRESENCE_NAME, "kind": "presence", "sources": list(fine), "exists": bool(fine)})
    return out


def ladder_requirements(target_bar_seconds: float, source_bar_seconds: Sequence[float] = (), halflife_seconds=None,
                        optional: bool = True) -> list:
    """``scope.requires`` entries of an artifact trained with these sources: one ``{"role": "ladder", "bar_seconds": f,
    "optional": True}`` per usable source (finest first).  ``optional``: a missing source at inference gives presence 0."""
    return [{"role": LADDER_ROLE, "bar_seconds": float(f), "optional": bool(optional)}
            for f in usable_sources(target_bar_seconds, source_bar_seconds, halflife_seconds)]


def ladder_hash_material(source_versions: Mapping, halflife_seconds=None) -> dict:
    """What the feature hash must cover when the ladder is on: the half-lives and, per bound source, role, bar size and
    ``data_version`` -- never a path.  ``source_versions``: ``{bar_seconds: Store | data_version string}``."""
    by_f = {float(key): val for key, val in (source_versions or {}).items()}
    src = [{"role": LADDER_ROLE, "bar_seconds": f, "data_version": str(getattr(by_f[f], "data_version", by_f[f]))}
           for f in sorted(by_f)]
    return {"ladder_halflife_seconds": list(ladder_halflives(halflife_seconds)), "ladder_sources": src}


def har_identity_halflife_seconds(cfg) -> tuple:
    """The half-lives (seconds) for which the own-stream ladder IS L24: ``86400 * feature.har_halflife_days``.  With these
    and no finer source, ``ladder_state(...)[:, :3]`` equals ``features.har_state_series`` bit for bit for every bar size
    ``b <= min(T)`` (every intraday and daily stream with the default 1 / 7 / 30 days).  Stated limit: for ``T < b`` L24
    floors the half-life at one bar while the ladder has no such rung without a finer source (column 0)."""
    return tuple(float(d) * DAY_SECONDS for d in cfg.har_halflife_days)


# --------------------------------------------------------------------------- per-stream inputs
def bar_variance(sd, cfg) -> np.ndarray:
    """Per-bar variance ``f64[K]`` of a stream exactly as ``features.prepare_stream`` forms it for ``cfg.vol_estimator``:
    ``r_k^2`` (close-to-close) or the Yang-Zhang combination (``r_k^2`` for a bar without OHLC).  Entry 0 is NaN."""
    FT = _ft()
    K = sd.n_rows if hasattr(sd, "n_rows") else int(np.asarray(sd.close_time).shape[0])
    o, h, l_, c = (sd.ohlcv[:, i] for i in range(4))
    if cfg.vol_estimator == "yang_zhang":
        bar_var, _ = FT.yz_bar_variance(o, h, l_, c, sd.ohlc_present, cfg.k_yz)
        return bar_var
    r = np.full(K, np.nan)
    if K > 1:
        r[1:] = np.diff(np.log(c))
    return r * r


@dataclass(frozen=True)
class LadderTarget:
    """The target stream as ``prepare_stream`` holds it: bar times, its own per-bar variance and its standardiser.

    ``bar_var``: per-bar variance of the configured estimator (entry 0 is ignored; in ``prepare_stream``:
    ``bar_var if bar_var is not None else r * r``).  ``vol``: the floored EWMA volatility BEFORE the warm-up blanking
    (the local ``vol`` of ``prepare_stream``).  ``obs``: bar exists and is past warm-up."""
    bar_seconds: float
    close_time: np.ndarray  # i64[K]
    available: np.ndarray  # i64[K]
    bar_var: np.ndarray  # f64[K]
    vol: np.ndarray  # f64[K]
    obs: np.ndarray  # bool[K]

    @classmethod
    def from_stream(cls, sd, cfg) -> "LadderTarget":
        """Built from a ``StreamData`` with the formulas of ``prepare_stream`` (standalone use and tests)."""
        FT = _ft()
        sd = _first_release(sd)
        bv = bar_variance(sd, cfg)
        vol = FT._vol_from_bar_var(bv, cfg.vol_halflife_bars, cfg.vol_floor)
        obs = (np.arange(bv.shape[0]) - 1) >= cfg.vol_warmup_bars
        return cls(float(sd.bar_seconds), np.asarray(sd.close_time, dtype=np.int64),
                   np.asarray(sd.available, dtype=np.int64), bv, vol, obs)


@dataclass(frozen=True)
class FineAsOf:
    """As-of view of one finer stream from a target stream (see the module text)."""
    x: np.ndarray  # f64[J] per-bar variance where the bar contributes, else 0
    w: np.ndarray  # f64[J] 1 where the fine bar contributes (admitted and finite variance), else 0
    admitted: np.ndarray  # bool[J] available_j <= available of the home target bar
    index: np.ndarray  # i64[K] last visible fine bar J(k) - 1 (-1 = none)
    current: np.ndarray  # bool[K] the latest contributing bar of the visible prefix closes in (close_k - b, close_k]


def fine_asof(target: LadderTarget, sd, cfg) -> FineAsOf:
    """Weights of the fine stream ``sd`` and, per target bar, the fine EWMA state index and whether it is current."""
    sd = _first_release(sd)
    tc = np.asarray(target.close_time, dtype=np.int64)
    ta = np.asarray(target.available, dtype=np.int64)
    ct = np.asarray(sd.close_time, dtype=np.int64)
    av = np.asarray(sd.available, dtype=np.int64)
    K, J = tc.shape[0], ct.shape[0]
    if J == 0 or K == 0:
        z = np.zeros(J)
        return FineAsOf(z, z.copy(), np.zeros(J, dtype=bool), np.full(K, -1, dtype=np.int64), np.zeros(K, dtype=bool))
    v = bar_variance(sd, cfg)
    home = np.searchsorted(tc, ct, side="left")  # first target bar with close >= the fine close
    has_home = home < K
    admitted = np.zeros(J, dtype=bool)
    admitted[has_home] = av[has_home] <= ta[home[has_home]]
    contrib = admitted & np.isfinite(v)
    x = np.where(contrib, v, 0.0)
    w = contrib.astype(np.float64)
    n_vis = np.minimum(np.searchsorted(ct, tc, side="right"), np.searchsorted(av, ta, side="right"))
    index = n_vis.astype(np.int64) - 1
    last_c = np.maximum.accumulate(np.where(contrib, np.arange(J, dtype=np.int64), -1))  # latest contributing bar <= j
    lc = np.where(index >= 0, last_c[np.maximum(index, 0)], -1)
    b_ns = int(round(float(target.bar_seconds) * 1e9))
    current = (lc >= 0) & (ct[np.maximum(lc, 0)] > tc - b_ns)
    return FineAsOf(x, w, admitted, index, current)


# --------------------------------------------------------------------------- the ladder
def _check_sources(target: LadderTarget, sources, hl) -> list:
    """``[(f, stream data)]`` of the usable sources, COARSEST first (finer ones overwrite)."""
    src = {}
    for key, sd in (sources or {}).items():
        f = float(key)
        if sd is None:
            continue
        if abs(float(sd.bar_seconds) - f) > 1e-9:
            raise ValueError(f"ladder source bound as bar_seconds={f} holds a stream with bar_seconds={sd.bar_seconds}")
        src[f] = sd
    use = usable_sources(target.bar_seconds, list(src), hl)
    return [(f, src[f]) for f in reversed(use)]


def ladder_state_detail(target: LadderTarget, sources: Mapping | None, cfg, halflife_seconds=None):
    """``(state f32[K, R + 1], used f32[K, R])``: the ladder (module text) and, per rung, the bar size in seconds of the
    stream it was computed from at bar k (0 = absent / row not observed)."""
    FT = _ft()
    hl = ladder_halflives(halflife_seconds, cfg)
    R = len(hl)
    b = float(target.bar_seconds)
    K = int(np.asarray(target.close_time).shape[0])
    obs = np.asarray(target.obs, dtype=bool)
    out = np.zeros((K, R + 1), dtype=np.float64)
    used = np.zeros((K, R), dtype=np.float32)
    fine = _check_sources(target, sources, hl)
    present = np.zeros(K, dtype=bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        lv = np.log(np.asarray(target.vol, dtype=np.float64))
        for j, t in enumerate(hl):  # own-stream rungs: the expressions of features.har_state_series
            if b <= t:
                vt = FT._vol_from_bar_var(target.bar_var, max(1.0, t / b), cfg.vol_floor)
                out[:, j] = np.clip(2.0 * (np.log(vt) - lv), -cfg.clip_vr, cfg.clip_vr)
                used[:, j] = b
        for f, sd in fine:  # coarsest first: a finer current source overwrites
            st = fine_asof(target, sd, cfg)
            cur = st.current
            if not cur.any():
                continue
            idx = st.index[cur]
            unit = math.log(b / f)
            for j, t in enumerate(hl):
                if f > t:
                    continue
                num, den = FT._ewma_parts(st.x, st.w, max(1.0, t / f))
                e = num[idx] / den[idx]  # den > 0: a current row has a contributing bar in its prefix
                vt = np.maximum(np.sqrt(e), cfg.vol_floor)
                out[cur, j] = np.clip(2.0 * (np.log(vt) - lv[cur]) + unit, -cfg.clip_vr, cfg.clip_vr)
                used[cur, j] = f
            present |= cur
    out[:, R] = present
    out[~obs] = 0.0
    used[~obs] = 0.0
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), used


def ladder_state(target: LadderTarget, sources: Mapping | None, cfg, halflife_seconds=None) -> np.ndarray:
    """The ladder ``f32[K, R + 1]`` of one target stream (definition: module text).

    ``target``: :class:`LadderTarget`.  ``sources``: ``{bar_seconds: stream data}`` of the SAME instrument's finer streams
    (``StreamData``-like: ``bar_seconds, close_time, available, ohlcv, ohlc_present``); ``None`` / empty = none; a source
    that is not finer than the target or finer than no rung is ignored.  ``cfg``: the ``FeatureConfig`` (``vol_estimator``,
    ``k_yz``, ``vol_floor``, ``clip_vr``).  ``halflife_seconds``: the rungs (``None`` -> ``cfg.ladder_halflife_seconds`` if
    the config has it, else ``LADDER_HALFLIFE_SECONDS``).  Columns: ``ladder_column_names``."""
    return ladder_state_detail(target, sources, cfg, halflife_seconds)[0]


# --------------------------------------------------------------------------- store-level helpers
def check_roles(roles):
    """One physical duration must never qualify for two distinct roles."""
    values = sorted(map(float, roles))
    if any(b - a <= 2e-9 for a, b in zip(values, values[1:])):
        raise ValueError("ambiguous ladder bar durations within matching tolerance")


def source_index(store, f):
    """Match by instrument with the same bar tolerance as incremental ingestion."""
    from .ids import split_stream_id
    ids = {}
    for sid in store.streams:
        if abs(float(store.bar_seconds(sid)) - f) <= 1e-9:
            inst = split_stream_id(sid)[0]
            if inst in ids:
                raise ValueError(f"ambiguous ladder streams for {inst}, bar_seconds={f}")
            ids[inst] = sid
    return ids


def bind_sources(store, source_stores: Mapping | None) -> dict:
    """``{stream id of store: {bar_seconds: fine StreamData}}``: for every stream, the stream of the SAME instrument with
    bar size ``f`` in the source store bound as ``f`` (``source_stores = {bar_seconds: Store}``), when it exists and is
    strictly finer.  Streams without a match get an empty mapping.  A fine stream with revisions is refused."""
    out = {}
    check_roles(source_stores or {})
    have = {float(f): source_index(st, float(f)) for f, st in (source_stores or {}).items()}
    for sid in store.streams:
        sd = store.data(sid)
        m = {}
        for f, st in (source_stores or {}).items():
            f = float(f)
            fsid = have[f].get(sd.instrument_id)
            if f < float(sd.bar_seconds) and fsid is not None:
                m[f] = _first_release(st.data(fsid))
        out[sid] = m
    return out


def prepare_ladder(store, source_stores: Mapping | None, cfg, halflife_seconds=None) -> dict:
    """``{stream id: f32[K, R + 1]}`` for every stream of ``store`` (standalone; ``features.prepare`` will call
    ``ladder_state`` per stream with its own locals instead of recomputing the variance series)."""
    bound = bind_sources(store, source_stores)
    return {sid: ladder_state(LadderTarget.from_stream(store.data(sid), cfg), bound[sid], cfg, halflife_seconds)
            for sid in store.streams}


def source_disagreement(target_sd, fine_sd, rel_tol: float = 1e-9) -> np.ndarray:
    """``bool[K]``: target bars whose own prices disagree with the as-of visible fine bars of the same interval (design §5
    item 8; a diagnostic, not a model input).

    At bar k, over the visible fine bars with close in ``(close_k - b, close_k]``: if one closes exactly at ``close_k`` its
    close is compared with the bar's close; if moreover the interval is complete (``b / f`` bars, an integer) and both
    sides have OHLC, the first fine open, the highest high and the lowest low are compared with the bar's open / high /
    low.  Flag = any compared pair differs by more than ``rel_tol`` relatively.  Bars that cannot be compared are False."""
    tc = np.asarray(target_sd.close_time, dtype=np.int64)
    ta = np.asarray(target_sd.available, dtype=np.int64)
    ct = np.asarray(fine_sd.close_time, dtype=np.int64)
    av = np.asarray(fine_sd.available, dtype=np.int64)
    K, J = tc.shape[0], ct.shape[0]
    flag = np.zeros(K, dtype=bool)
    if K == 0 or J == 0:
        return flag
    b, f = float(target_sd.bar_seconds), float(fine_sd.bar_seconds)
    b_ns = int(round(b * 1e9))

    def differs(x, y):
        with np.errstate(invalid="ignore"):
            return np.isfinite(x) & np.isfinite(y) & (np.abs(x - y) > rel_tol * np.maximum(np.abs(x), np.abs(y)))

    hi = np.minimum(np.searchsorted(ct, tc, side="right"), np.searchsorted(av, ta, side="right"))
    lo = np.minimum(np.searchsorted(ct, tc - b_ns, side="right"), hi)
    last = np.maximum(hi - 1, 0)
    closes = (hi > 0) & (ct[last] == tc)
    to, fo = np.asarray(target_sd.ohlcv, dtype=np.float64), np.asarray(fine_sd.ohlcv, dtype=np.float64)
    flag |= closes & differs(fo[last, 3], to[:, 3])
    n = int(round(b / f))
    if n >= 1 and abs(b / f - n) < 1e-9:
        rows = np.flatnonzero(closes & (hi - lo == n) & np.asarray(target_sd.ohlc_present, dtype=bool))
        step = max(1, 4_000_000 // n)  # bounded gather
        for a in range(0, rows.size, step):
            rr = rows[a:a + step]
            g = lo[rr][:, None] + np.arange(n)[None, :]
            ok = np.asarray(fine_sd.ohlc_present, dtype=bool)[g].all(axis=1)
            bad = (differs(fo[g[:, 0], 0], to[rr, 0]) | differs(fo[g, 1].max(axis=1), to[rr, 1])
                   | differs(fo[g, 2].min(axis=1), to[rr, 2]))
            flag[rr] |= ok & bad
    return flag
