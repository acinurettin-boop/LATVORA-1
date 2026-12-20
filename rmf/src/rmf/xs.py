"""Cross-sectional scale statistics of the relational block.  numpy only.

For a batch row ``(target_sid i, k, asof t)`` -- exactly the sampler's sample: ``k`` is the target's last bar with
``available <= t`` -- the PEER SET is

    P(i, t) = { j in the context universe :  j != i,  economic_id(j) != economic_id(i),
                bar_seconds(j) == bar_seconds(i),  g(j, t) == g(i, t) != 0,
                the last visible bar of j (the last bar with available_j <= t) is observed (``obs``),
                t - close_j <= fresh_ns }                                   fresh_ns = int(rel_fresh_bars * bar_ns)

``g(s, t)`` = the market group of a stream at ``t``: 1 + the position of the as-of metadata value of ``group_field``
(default ``calendar_id``; ``MetaTable.as_of(instrument, t)``, two-clock rule) in the VOCABULARY PASSED IN, 0 (UNKNOWN) for
no metadata or a value outside the vocabulary.  The vocabulary is an argument (an artifact's vocabulary at inference, the
store's by default); it is never recomputed here, so codes follow the category VALUES, not their order in a store.

Statistics (``XS_STATS``; every one reads the peer's LAST VISIBLE BAR only -- no sequences, no pair arrays):

    z2   = log(clip(mean_j f0_j ** 2, 1e-2, 1e2 ) )       f0   = X[:, 0]   standardised close-to-close return
    gk   = mean_j f11_j                                     f11  = X[:, 11]  log(Garman-Klass variance / EWMA variance)
    f9   = mean_j f9_j                                      f9   = X[:, 9]   log(var_fast / var_mid)
    har1 = mean_j har_state_j[:, 0]                         the 1-day rung of the calendar HAR state (L24)

Opt-in statistics (``XS_OPTIONAL_STATS``; the four ``XS_STATS`` defaults are unchanged):

    ret               = mean_j f0_j                         signed, standardised peer return (up / down asymmetry)
    downside          = mean_j min(f0_j, 0) ** 2            squared negative peer shock (zero for an up bar)
    breadth           = mean_j sign(f0_j)                   cross-sectional advance/decline breadth, range [-1, 1]
    har_mid           = mean_j har_state_j[:, 1]            second configured calendar-time HAR rung
    har_slow          = mean_j har_state_j[:, 2]            third configured calendar-time HAR rung
    ret_lag1          = mean_j f0_{j, prev}                 previous stored visible observed peer bar return (0 if none)
    lag1_coverage     = mean_j 1[prev visible]              fraction of peers with an immediate prior observed bar
    rotation_in       = mean_j 1[prev <= 0 and now > 0]     fraction of peers rotating from non-positive to positive
    rotation_out      = mean_j 1[prev >= 0 and now < 0]     fraction of peers rotating from non-negative to negative
    ret_accel         = mean_j (f0_j - f0_{j, prev})        peer return acceleration over immediate prior bar (0 if none)
    relative_strength = mean_j f0_j - f0_i                  peer mean return minus target's own causal return
    pv_net            = mean_j pv_j                         bounded signed price/relative-volume pressure proxy
    pv_coverage       = mean_j 1[vol_present_j]             fraction of peers with available volume input (f5 > 0.5)
    pv_relative       = mean_j pv_j - pv_i                  peer pressure proxy minus target's own causal pressure proxy
    pv_in             = mean_j max(pv_j, 0)                 positive side of peer pressure proxy
    pv_out            = mean_j max(-pv_j, 0)                negative side magnitude of peer pressure proxy
    shock_attention   = sum_j w_j f0_j / sum_j w_j          with w_j = exp(tanh(abs(f0_j)))
    lead1* / lead2*   = directed_rel columns                target-specific learned lag edges (applied post-aggregation)

``shock_attention`` retains the signs of unusually large peer moves while limiting the largest weight to ``e`` times
the smallest.  It uses a fixed query over observed standardized returns.

Opt-in statistics read only the last *available* peer bar (and immediate prior stored observed bar for lag/rotation
features), using the same freshness / economic-identity exclusion and as-of grouping.  They extend REL scale/location
learning only (not a guaranteed direction predictor); enable by explicitly adding names to ``net.rel_stats`` and
retraining the REL head.  Old artifacts and the default four-statistic feature matrix remain unchanged.

``xs_n = |P|`` (int32), ``has = xs_n >= rel_min_peers``, ``xs_stat = 0`` (every column) where ``has`` is False.

Sources and what the caller must configure (checked when a table is built / the reference starts; a missing source is a
``ValueError`` naming the key, never a silent zero):

* ``z2``   -- always available;
* ``gk``   -- needs ``feature.extra_scale_features=true`` (feature matrices of width 12);
* ``f9``   -- ``X[:, 9]`` with ``feature.extra_scale_features=true``; otherwise ``PreparedStream.scale_state``, which is the
  same number by construction (``features.prepare_stream``: the same clipped ratio, 0 where not observed);
* ``har1`` -- needs ``feature.calendar_har=true`` AND ``feature.har_halflife_days[0] == 1.0`` (the default).  The half-life
  is not recorded in ``Prepared``; :func:`check_feature_config` verifies it from the feature configuration.

THE MEAN, EXACTLY (the canonical form; both implementations compute these float64 operations in this order).  With the
context universe sorted by stream id (the sampler's context order), ``v_j`` the float64 value of the float32 source of
stream ``j``'s last visible bar (``f0`` squared in float64, which is exact) and ``M(i, t)`` = the universe streams of the
target's bar size whose last visible bar is observed and fresh and whose group equals ``g(i, t) != 0``:

    tot = sequential sum over j in M(i, t), ascending stream id, of v_j                    (starting from +0.0)
    ex  = sequential sum over j in M(i, t) that are NOT peers (same economic id as the target, the target itself, or
          dropped by ``peer_keep``), ascending stream id, of v_j                           (starting from +0.0)
    mean = (tot - ex) / (|M| - |not peers|)

i.e. leave-one-out by subtraction.  ``tot`` depends only on (market, as-of time), which is what makes a table possible.
Against the plain mean over the peers the form differs by float64 rounding only (relative size ~ 1e-15 of the summed
magnitudes), i.e. at most a float32 unit in the last place after the cast.

Two implementations with the SAME float32 bits:

* :func:`xs_reference` -- plain Python loops over the batch rows and the universe (Python floats = IEEE doubles);
* :class:`XsTable` -- per (as-of time, group) aggregates ``tot f64[T, G + 1, S]`` / ``cnt i32[T, G + 1]`` built by one
  vectorised pass per stream in ascending stream id (so every cell is the same sequential sum), a batch being an index
  lookup plus the subtraction of the few non-peer members.  :func:`xs_batch` builds the table on a batch's own as-of times.

Equality is exact, not a tolerance: IEEE addition / subtraction / division are deterministic and both sides perform the
same operations on the same operands in the same order; the last step (division, ``log`` / clip for ``z2``, the gate and
the float32 cast) is one shared function applied to arrays of the same shape.

Asynchronous closes need no special case: the time grid consists of AS-OF times (not of market closes), and every
(time, stream) cell resolves that stream's own last visible bar by a search in its ``available`` column.  A row whose
as-of is not on a table's grid is aggregated on the fly by the same code (``XsTable.n_offgrid`` counts them), with the
same bits.

Invariances: the context list is used as a set (order and duplicates do not matter); streams of another market, another
bar size or with an UNKNOWN group never enter a sum; a bar with ``available > t`` is never read.
"""
from __future__ import annotations

import bisect
import math
from threading import Lock
from typing import Mapping, Sequence

import numpy as np

from .directed_rel import STATS as DIRECTED_STATS, directed_columns
from .features import F, F_ALL, Prepared, PreparedStream
from .ids import CATEGORY_FIELDS, UNKNOWN, split_stream_id

XS_STATS = ("z2", "gk", "f9", "har1")  # shipped defaults: DO NOT change
XS_OPTIONAL_STATS = (
    "ret", "downside", "breadth", "har_mid", "har_slow",
    "ret_lag1", "lag1_coverage", "rotation_in", "rotation_out", "ret_accel",
    "relative_strength",
    "pv_net", "pv_coverage", "pv_relative", "pv_in", "pv_out",
    "shock_attention",
    "lead1", "lead1_strength", "lead1_coverage",
    "lead2", "lead2_strength", "lead2_coverage",
    "lead1_sf", "lead1_sf_strength", "lead1_sf_coverage",      # scale-free ridge variants (opt-in)
    "lead2_sf", "lead2_sf_strength", "lead2_sf_coverage",
)
_ALL_STATS = XS_STATS + XS_OPTIONAL_STATS
_ALL_STATS_SET = frozenset(_ALL_STATS)
_SHOCK_WEIGHT = "_shock_attention_weight"  # last internal column, only when shock_attention is requested

# Peer lag is a previous *stored* observed bar (not a fixed calendar duration). Missing prior bars yield
# ret_lag1=0 and lag1_coverage=0. It does not prove an individually learned lead/lag edge.
Z2_CLIP = (1e-2, 1e2)                     # bounds of the mean squared standardised return inside the log (a definition)
F0_COL, F9_COL, GK_COL = 0, F, F + 2      # X columns: f0 ret, f9 vr_fast_mid, f11 gk_ratio
RELVOL_COL, VOL_OK_COL = 4, 5             # X columns: f4 causal relative volume, f5 volume-present flag
HAR1_COL, HAR_MID_COL, HAR_SLOW_COL = 0, 1, 2  # columns of calendar HAR rungs in ``har_state``
REL_GROUPS = {"calendar": "calendar_id"}  # net.rel_group -> category field; a field name of CATEGORY_FIELDS is accepted too
BAR_TOL = 1e-9                            # two streams have the same bar size when |difference| <= BAR_TOL (as the sampler)
XS_KEYS = ("xs_stat", "xs_n")             # the batch keys

_LAG_STATS = frozenset(("ret_lag1", "lag1_coverage", "rotation_in", "rotation_out", "ret_accel"))
_PV_PROXY_STATS = frozenset(("pv_net", "pv_relative", "pv_in", "pv_out"))
_PV_ALL_STATS = _PV_PROXY_STATS | frozenset(("pv_coverage",))
_F0_STATS = frozenset((
    "z2", "ret", "relative_strength", "downside", "breadth",
    "rotation_in", "rotation_out", "ret_accel",
    "shock_attention", _SHOCK_WEIGHT,
)) | _PV_PROXY_STATS
_HAR_RUNGS = (("har1", HAR1_COL), ("har_mid", HAR_MID_COL), ("har_slow", HAR_SLOW_COL))
_DIRECTED_SET = frozenset(DIRECTED_STATS)

_PRECOMPUTE_MAX_BYTES = 64 * 1024 * 1024  # 64 MB budget for per-bar float64 stream caches
_SIGN_BIT = np.uint64(1 << 63)            # int64 -> order-preserving uint64 bijection mask
_MAX_U64 = (1 << 64) - 1                  # largest possible difference between two int64 timestamps


# --------------------------------------------------------------------------- configuration helpers
def group_field(rel_group: str) -> str:
    """``net.rel_group`` -> the metadata field of the market group (``"calendar"`` -> ``"calendar_id"``)."""
    f = REL_GROUPS.get(rel_group, rel_group)
    if f not in CATEGORY_FIELDS:
        raise ValueError(
            f"rel group must be one of {sorted(REL_GROUPS)} or a category field {CATEGORY_FIELDS}, "
            f"got {rel_group!r}"
        )
    return f


def check_stats(stats: Sequence[str]) -> tuple[str, ...]:
    stats_t = tuple(stats)
    bad = [s for s in stats_t if s not in _ALL_STATS_SET]
    if bad or not stats_t or len(set(stats_t)) != len(stats_t):
        raise ValueError(
            f"xs statistics must be a non-empty list of distinct names from {_ALL_STATS}, "
            f"got {list(stats_t)}"
        )
    return stats_t


def check_feature_config(fcfg, stats: Sequence[str] = XS_STATS) -> None:
    """Refuse a feature configuration that cannot supply ``stats`` (module docstring, "Sources").  ``fcfg`` is a
    ``features.FeatureConfig`` (or anything with its attributes)."""
    stats_t = check_stats(stats)
    if "gk" in stats_t and not getattr(fcfg, "extra_scale_features", False):
        raise ValueError("xs statistic 'gk' needs feature.extra_scale_features=true (f11 = gk_ratio)")
    if any(name in stats_t for name, _ in _HAR_RUNGS):
        if not getattr(fcfg, "calendar_har", False):
            raise ValueError("xs HAR statistics need feature.calendar_har=true (the L24 HAR state)")
        hl = tuple(getattr(fcfg, "har_halflife_days", ()))
        if "har1" in stats_t and (not hl or float(hl[HAR1_COL]) != 1.0):
            raise ValueError(
                "xs statistic 'har1' is the 1-day rung: feature.har_halflife_days[0] must be 1.0, "
                f"got {list(hl)}"
            )
        for name, index in (("har_mid", HAR_MID_COL), ("har_slow", HAR_SLOW_COL)):
            if name in stats_t and len(hl) <= index:
                raise ValueError(
                    f"xs statistic {name!r} needs feature.har_halflife_days with at least "
                    f"{index + 1} configured rungs (got {list(hl)})"
                )


def _check_fresh_bars(rel_fresh_bars: float) -> float:
    if isinstance(rel_fresh_bars, bool) or not isinstance(rel_fresh_bars, (int, float, np.number)):
        raise ValueError(f"rel_fresh_bars must be a positive number, got {rel_fresh_bars!r}")
    val = float(rel_fresh_bars)
    if not (math.isfinite(val) and val > 0.0):
        raise ValueError(f"rel_fresh_bars must be a positive number, got {rel_fresh_bars!r}")
    return val


def fresh_ns(bar_seconds: float, rel_fresh_bars: float) -> int:
    """The freshness bound in nanoseconds: ``int(rel_fresh_bars * bar_ns)`` with ``bar_ns = round(bar_seconds * 1e9)``."""
    rfb = _check_fresh_bars(rel_fresh_bars)
    if isinstance(bar_seconds, bool) or not isinstance(bar_seconds, (int, float, np.number)):
        raise ValueError(f"bar_seconds must be a positive finite number, got {bar_seconds!r}")
    bs = float(bar_seconds)
    if not (math.isfinite(bs) and bs > 0.0):
        raise ValueError(f"bar_seconds must be a positive finite number, got {bar_seconds!r}")
    bar_ns = int(round(bs * 1e9))
    prod = rfb * bar_ns
    if not math.isfinite(prod):
        raise ValueError(f"fresh_ns overflow for bar_seconds={bar_seconds!r}, rel_fresh_bars={rel_fresh_bars!r}")
    return int(prod)


def xs_universe(prepared: Prepared, context_sids: Sequence[str] | None = None) -> list[str]:
    """The context universe as the sorted list of distinct stream ids (``None`` = every prepared stream).  This is the
    column order of ``peer_keep`` and equals the sampler's context order (``sorted(set(panel.context_streams))``)."""
    sids = sorted(prepared.streams) if context_sids is None else sorted(set(context_sids))
    for s in sids:
        if s not in prepared.streams:
            raise ValueError(f"context stream {s!r} is not in the prepared data")
    return sids


def _group_values(prepared: Prepared, field: str, vocab) -> list[str]:
    """The value list of the group field: ``vocab`` = ``None`` (the prepared metadata's own vocabulary), a category
    vocabulary ``{field: [values]}`` (an artifact's) or the value list itself."""
    if field not in CATEGORY_FIELDS:
        raise ValueError(f"group field must be one of {CATEGORY_FIELDS}, got {field!r}")
    if vocab is None:
        values = prepared.meta.vocab[field]
    elif isinstance(vocab, Mapping):
        if field not in vocab:
            raise ValueError(f"the vocabulary has no field {field!r}")
        values = vocab[field]
    else:
        values = vocab
    values = [str(v) for v in values]
    if len(set(values)) != len(values):
        raise ValueError(f"the vocabulary of {field!r} has duplicate values")
    return values


def _check_sources(streams: Sequence[PreparedStream], stats: Sequence[str]) -> None:
    need_gk = "gk" in stats
    need_f9 = "f9" in stats
    need_pv = any(s in _PV_ALL_STATS for s in stats)
    har_reqs = tuple((name, idx) for name, idx in _HAR_RUNGS if name in stats)
    min_pv_width = max(RELVOL_COL, VOL_OK_COL) + 1
    for ps in streams:
        w = int(ps.X.shape[1])
        if w <= F0_COL:
            raise ValueError(f"xs statistics: {ps.sid} has {w} feature columns; expected at least {F0_COL + 1}")
        if need_gk and w < F_ALL:
            raise ValueError(
                f"xs statistic 'gk': {ps.sid} has {w} feature columns; f11 needs "
                "feature.extra_scale_features=true"
            )
        if need_f9 and w < F_ALL and ps.scale_state is None:
            raise ValueError(
                f"xs statistic 'f9': {ps.sid} has neither f9 (feature.extra_scale_features=true) nor a "
                "scale_state"
            )
        if need_pv and w < min_pv_width:
            raise ValueError(
                f"xs price-volume statistics: {ps.sid} has {w} feature columns; "
                f"need at least {min_pv_width} (f{RELVOL_COL}, f{VOL_OK_COL})"
            )
        for name, index in har_reqs:
            if ps.har_state is None or ps.har_state.shape[1] <= index:
                raise ValueError(
                    f"xs statistic {name!r}: {ps.sid} needs feature.calendar_har=true "
                    f"with at least {index + 1} har_state rungs"
                )


def _items_arrays(items: Sequence[tuple]) -> tuple[list[str], np.ndarray, np.ndarray]:
    if len(items) == 0:
        raise ValueError("empty item list")
    tsid: list[str] = []
    ks: list[int] = []
    asofs: list[int] = []
    for it in items:
        s, k, t = it
        tsid.append(s)
        ks.append(k)
        asofs.append(t)
    return tsid, np.asarray(ks, dtype=np.int64), np.asarray(asofs, dtype=np.int64)


def _check_min_peers(rel_min_peers) -> int:
    if isinstance(rel_min_peers, bool):
        raise ValueError(f"rel_min_peers must be an integer >= 1, got {rel_min_peers!r}")
    if isinstance(rel_min_peers, (int, np.integer)):
        val = int(rel_min_peers)
    elif (isinstance(rel_min_peers, (float, np.floating))
          and math.isfinite(rel_min_peers)
          and int(rel_min_peers) == rel_min_peers):
        val = int(rel_min_peers)
    else:
        raise ValueError(f"rel_min_peers must be an integer >= 1, got {rel_min_peers!r}")
    if val < 1:
        raise ValueError(f"rel_min_peers must be an integer >= 1, got {rel_min_peers!r}")
    return val


def _check_peer_keep(peer_keep, shape: tuple[int, int]) -> np.ndarray | None:
    if peer_keep is None:
        return None
    arr = np.asarray(peer_keep, dtype=bool)
    if arr.shape != shape:
        raise ValueError(f"peer_keep must have shape {shape}, got {arr.shape}")
    return arr


def _check_peer_asof(peer_asof, asof: np.ndarray) -> np.ndarray | None:
    if peer_asof is None:
        return None
    arr = np.asarray(peer_asof)
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"peer_asof must be an integer array of timestamps, got dtype {arr.dtype}")
    arr = arr.astype(np.int64, copy=False)
    if arr.shape != asof.shape or (arr > asof).any():
        raise ValueError("peer_asof must give one cutoff at or before each row's asof")
    return arr


def _finalise(num: np.ndarray, n: np.ndarray, stats: Sequence[str], rel_min_peers: int) -> tuple[np.ndarray, np.ndarray]:
    """Finalize peer totals and counts as ``(xs_stat f32[B, S], xs_n i32[B])``.

    When attention is active the last internal column holds its weight sum.
    """
    has = n >= rel_min_peers
    n_stats = len(stats)
    mean = num[:, :n_stats] / np.maximum(n, 1).astype(np.float64)[:, None]
    out = np.zeros((num.shape[0], n_stats), dtype=np.float32)
    for s, name in enumerate(stats):
        col = mean[:, s]
        if name == "z2":
            col = np.log(np.clip(col, Z2_CLIP[0], Z2_CLIP[1]))
        elif name == "shock_attention":
            col = num[:, s] / np.maximum(num[:, -1], 1.0)
        out[:, s] = np.where(has, col, 0.0)
    return out, n.astype(np.int32)


def _aggregate_stats(stats: tuple[str, ...]) -> tuple[str, ...]:
    return stats + (_SHOCK_WEIGHT,) if "shock_attention" in stats else stats


def _shock_weight(returns: np.ndarray | float) -> np.ndarray:
    return np.exp(np.tanh(np.abs(returns)))


def _add_directed(out: np.ndarray, counts: np.ndarray, prepared: Prepared, items: Sequence[tuple],
                  universe: Sequence[str], stats: Sequence[str], min_peers: int,
                  field: str, rel_fresh_bars: float, *, peer_keep=None, peer_asof=None) -> None:
    """Opt-in target-specific learned lag edges; never change shipped XS defaults.

    Existing native REL consumes the resulting float32 xs_stat columns with
    its usual zero-origin, gated location/scale heads. Neither an artifact
    schema change nor a new standalone predictor is required.
    """
    directed_indices = [i for i, name in enumerate(stats) if name in _DIRECTED_SET]
    if not directed_indices:
        return
    cols = directed_columns(
        prepared, items, peer_sids=universe, stats=stats, counts=counts,
        min_peers=min_peers, group_field=field, rel_fresh_bars=rel_fresh_bars,
        peer_keep=peer_keep, peer_asof=peer_asof,
    )
    for j, col_idx in enumerate(directed_indices):
        out[:, col_idx] = cols[:, j]


# --------------------------------------------------------------------------- reference (plain loops)
def _previous_visible(ps: PreparedStream, idx: int) -> bool:
    """Immediate prior peer bar is observed and published no later than the visible current bar."""
    return (
        idx > 0
        and bool(ps.obs[idx - 1])
        and int(ps.available[idx - 1]) <= int(ps.available[idx])
    )


def _pv_proxy(ret, relvol, present) -> np.ndarray:
    """Bounded signed price/relative-volume pressure, not observed transaction imbalance.

    Feature f4 was normalized using a strictly earlier EWMA; f5 is the current
    volume-availability flag. Returns zero if the volume input is unavailable.
    """
    r = np.asarray(ret, dtype=np.float64)
    v = np.asarray(relvol, dtype=np.float64)
    ok = np.asarray(present, dtype=bool)
    return np.where(ok, np.tanh(r) * np.exp(np.clip(v, -1.0, 1.0)), 0.0)


def _bar_values(ps: PreparedStream, idx: int, stats: Sequence[str]) -> list[float]:
    """The statistic sources of ONE bar as Python floats (IEEE doubles)."""
    f0: float | None = None
    pv_val: float | None = None
    vol_ok: bool | None = None
    prev_ok: bool | None = None
    lag_ret: float | None = None
    shock_w: float | None = None

    def get_f0() -> float:
        nonlocal f0
        if f0 is None:
            f0 = float(ps.X[idx, F0_COL])
        return f0

    def get_vol_ok() -> bool:
        nonlocal vol_ok
        if vol_ok is None:
            vol_ok = bool(ps.X[idx, VOL_OK_COL] > 0.5)
        return vol_ok

    def get_pv() -> float:
        nonlocal pv_val
        if pv_val is None:
            pv_val = float(_pv_proxy(get_f0(), ps.X[idx, RELVOL_COL], get_vol_ok()))
        return pv_val

    def get_prev() -> tuple[bool, float]:
        nonlocal prev_ok, lag_ret
        if prev_ok is None:
            prev_ok = _previous_visible(ps, idx)
            lag_ret = float(ps.X[idx - 1, F0_COL]) if prev_ok else 0.0
        return prev_ok, lag_ret  # type: ignore[return-value]

    def get_shock_w() -> float:
        nonlocal shock_w
        if shock_w is None:
            shock_w = float(_shock_weight(get_f0()))
        return shock_w

    out: list[float] = []
    for name in stats:
        if name == "z2":
            x = get_f0()
            out.append(x * x)
        elif name == "gk":
            out.append(float(ps.X[idx, GK_COL]))
        elif name == "f9":
            out.append(float(ps.X[idx, F9_COL]) if ps.X.shape[1] >= F_ALL else float(ps.scale_state[idx]))
        elif name == "har1":
            out.append(float(ps.har_state[idx, HAR1_COL]))
        elif name == "har_mid":
            out.append(float(ps.har_state[idx, HAR_MID_COL]))
        elif name == "har_slow":
            out.append(float(ps.har_state[idx, HAR_SLOW_COL]))
        elif name in ("ret", "relative_strength"):
            out.append(get_f0())
        elif name == "downside":
            down = min(get_f0(), 0.0)
            out.append(down * down)
        elif name == "breadth":
            r = get_f0()
            out.append(float((r > 0.0) - (r < 0.0)))
        elif name in _PV_PROXY_STATS:
            pv = get_pv()
            if name == "pv_in":
                out.append(pv if pv > 0.0 else 0.0)
            elif name == "pv_out":
                neg_pv = -pv
                out.append(neg_pv if neg_pv > 0.0 else 0.0)
            else:
                out.append(pv)
        elif name == "pv_coverage":
            out.append(float(get_vol_ok()))
        elif name == "shock_attention":
            out.append(get_f0() * get_shock_w())
        elif name == _SHOCK_WEIGHT:
            out.append(get_shock_w())
        elif name == "ret_lag1":
            _, old = get_prev()
            out.append(old)
        elif name == "lag1_coverage":
            valid, _ = get_prev()
            out.append(float(valid))
        elif name == "rotation_in":
            valid, old = get_prev()
            out.append(float(valid and old <= 0.0 and get_f0() > 0.0))
        elif name == "rotation_out":
            valid, old = get_prev()
            out.append(float(valid and old >= 0.0 and get_f0() < 0.0))
        elif name == "ret_accel":
            valid, old = get_prev()
            out.append(get_f0() - old if valid else 0.0)
        elif name in _DIRECTED_SET:
            out.append(0.0)  # target-specific directional feature is applied after leave-one-out
        else:
            raise ValueError(f"unknown xs statistic {name!r}")
    return out


def xs_reference(prepared: Prepared, items: Sequence[tuple], *, stats: Sequence[str] = XS_STATS,
                 group_field: str = "calendar_id", vocab=None, context_sids: Sequence[str] | None = None,
                 rel_fresh_bars: float = 1.5, rel_min_peers: int = 10, peer_keep=None,
                 peer_asof=None) -> tuple[np.ndarray, np.ndarray]:
    """Reference implementation: ``(xs_stat f32[B, S], xs_n i32[B])`` for ``items = [(target_sid, k, asof_ns), ...]`` by
    plain loops over the rows and the context universe (module docstring: peer set, statistics, the exact mean).

    ``vocab``: ``None`` | ``{field: [values]}`` | ``[values]`` of ``group_field``.  ``context_sids``: the request's context
    list (``None`` = every prepared stream); used as a set.  ``peer_keep``: optional ``bool[B, len(xs_universe(...))]``
    (training-time peer dropout): a ``False`` entry removes that universe stream from that row's peer set.
    ``peer_asof``: optional earlier cutoff per row (for evaluation placebos); target group and target-relative terms
    stay at the real cutoff."""
    stats_t = check_stats(stats)
    rel_min_peers = _check_min_peers(rel_min_peers)
    _check_fresh_bars(rel_fresh_bars)
    values = _group_values(prepared, group_field, vocab)
    code = {v: i + 1 for i, v in enumerate(values)}
    uni = xs_universe(prepared, context_sids)
    meta = prepared.meta
    tsid, ks, asofs = _items_arrays(items)
    target_ps_set: dict[str, PreparedStream] = {}
    for s in tsid:
        ps = prepared.streams.get(s)
        if ps is None:
            raise ValueError(f"target stream {s!r} is not in the prepared data")
        target_ps_set[s] = ps
    bars = {float(ps.bar_seconds) for ps in target_ps_set.values()}
    lim_by_bar = {b: fresh_ns(b, rel_fresh_bars) for b in bars}
    _check_sources(
        [prepared.streams[s] for s in uni
         if any(abs(prepared.streams[s].bar_seconds - b) <= BAR_TOL for b in bars)],
        stats_t,
    )
    if "pv_relative" in stats_t:
        _check_sources(list(target_ps_set.values()), ("pv_relative",))
    peer_keep_arr = _check_peer_keep(peer_keep, (len(items), len(uni)))
    peer_asof_arr = _check_peer_asof(peer_asof, asofs)

    def grp(inst: str, t: int) -> int:
        m = meta.as_of(inst, t)
        return UNKNOWN if m is None else code.get(getattr(m, group_field), UNKNOWN)

    source_stats = _aggregate_stats(stats_t)
    B, S = len(items), len(source_stats)
    num = np.zeros((B, S), dtype=np.float64)
    n = np.zeros(B, dtype=np.int64)
    for b in range(B):
        sid_i, real_asof = tsid[b], int(asofs[b])
        ps_i = prepared.streams[sid_i]
        if int(ks[b]) != bisect.bisect_right(ps_i.available, real_asof) - 1:
            raise ValueError(f"{sid_i}: k is not the last bar visible at asof (look-ahead or stale index)")
        inst_i = split_stream_id(sid_i)[0]
        econ_i = meta.economic_id(inst_i)
        g_i = grp(inst_i, real_asof)
        if g_i == UNKNOWN:
            continue
        p_asof = real_asof if peer_asof_arr is None else int(peer_asof_arr[b])
        lim = lim_by_bar[float(ps_i.bar_seconds)]
        tot, ex = [0.0] * S, [0.0] * S
        cnt = nex = 0
        for j, sid in enumerate(uni):                                   # ascending stream id: the canonical order
            ps = prepared.streams[sid]
            if abs(ps.bar_seconds - ps_i.bar_seconds) > BAR_TOL:
                continue
            idx = bisect.bisect_right(ps.available, p_asof) - 1         # last bar with available <= p_asof
            if idx < 0 or not bool(ps.obs[idx]):
                continue
            if p_asof - int(ps.close_time[idx]) > lim:
                continue
            inst_j = split_stream_id(sid)[0]
            if grp(inst_j, p_asof) != g_i:
                continue
            v = _bar_values(ps, idx, source_stats)
            not_peer = (
                sid == sid_i
                or meta.economic_id(inst_j) == econ_i
                or (peer_keep_arr is not None and not bool(peer_keep_arr[b, j]))
            )
            cnt += 1
            for s in range(S):
                tot[s] += v[s]
            if not_peer:
                nex += 1
                for s in range(S):
                    ex[s] += v[s]
        for s in range(S):
            num[b, s] = tot[s] - ex[s]
        n[b] = cnt - nex
    out, counts = _finalise(num, n, stats_t, rel_min_peers)
    _relative_to_target(out, counts, prepared, tsid, ks, stats_t, rel_min_peers)
    _add_directed(
        out, counts, prepared, items, uni, stats_t, rel_min_peers,
        group_field, rel_fresh_bars, peer_keep=peer_keep_arr, peer_asof=peer_asof_arr,
    )
    return out, counts


def _relative_to_target(out: np.ndarray, counts: np.ndarray, prepared: Prepared,
                        tsid: Sequence[str], ks: np.ndarray, stats: Sequence[str],
                        min_peers: int) -> np.ndarray:
    """Target-specific relative peer return or price-volume pressure at causal as-of."""
    strength = stats.index("relative_strength") if "relative_strength" in stats else None
    pv = stats.index("pv_relative") if "pv_relative" in stats else None
    if strength is None and pv is None:
        return out
    supported = np.flatnonzero(counts >= min_peers)
    size = supported.shape[0]
    if size == 0:
        return out
    ret = np.zeros(size, dtype=np.float64)
    vol_rel = np.zeros(size, dtype=np.float64) if pv is not None else None
    observed = np.zeros(size, dtype=bool)
    vol_present = np.zeros(size, dtype=bool) if pv is not None else None
    for j, b in enumerate(supported):
        k = int(ks[b])
        ps = prepared.streams[tsid[b]]
        if k >= 0 and bool(ps.obs[k]):
            observed[j] = True
            ret[j] = float(ps.X[k, F0_COL])
            if pv is not None:
                vol_present[j] = bool(ps.X[k, VOL_OK_COL] > 0.5)
                vol_rel[j] = float(ps.X[k, RELVOL_COL])
    if strength is not None:
        live = supported[observed]
        out[supported[~observed], strength] = 0.0
        if live.size:
            out[live, strength] = (out[live, strength].astype(np.float64) - ret[observed]).astype(np.float32)
    if pv is not None:
        live_mask = observed & vol_present
        live = supported[live_mask]
        out[supported[~live_mask], pv] = 0.0
        if live.size:
            own_pv = _pv_proxy(ret[live_mask], vol_rel[live_mask], True)
            out[live, pv] = (out[live, pv].astype(np.float64) - own_pv).astype(np.float32)
    return out


# --------------------------------------------------------------------------- vectorised table
def _values(ps: PreparedStream, idx: np.ndarray, stats: Sequence[str]) -> np.ndarray:
    """The statistic sources of the bars ``idx`` -> ``f64[len(idx), S]`` (the same doubles as :func:`_bar_values`)."""
    n = idx.shape[0]
    out = np.empty((n, len(stats)), dtype=np.float64)
    if n == 0:
        return out

    stat_set = set(stats)
    f0 = ps.X[idx, F0_COL].astype(np.float64) if (stat_set & _F0_STATS) else None
    vol_ok = (ps.X[idx, VOL_OK_COL] > 0.5) if (stat_set & _PV_ALL_STATS) else None
    pressure = _pv_proxy(f0, ps.X[idx, RELVOL_COL], vol_ok) if (stat_set & _PV_PROXY_STATS) else None

    if stat_set & _LAG_STATS:
        prev = np.maximum(idx - 1, 0)
        prev_ok = (idx > 0) & ps.obs[prev] & (ps.available[prev] <= ps.available[idx])
        lag_ret = np.where(prev_ok, ps.X[prev, F0_COL].astype(np.float64), 0.0)
    else:
        prev_ok = lag_ret = None

    shock_weight = _shock_weight(f0) if (_SHOCK_WEIGHT in stat_set or "shock_attention" in stat_set) else None

    for s, name in enumerate(stats):
        if name == "z2":
            out[:, s] = f0 * f0
        elif name == "gk":
            out[:, s] = ps.X[idx, GK_COL]
        elif name == "f9":
            out[:, s] = ps.X[idx, F9_COL] if ps.X.shape[1] >= F_ALL else ps.scale_state[idx]
        elif name == "har1":
            out[:, s] = ps.har_state[idx, HAR1_COL]
        elif name == "har_mid":
            out[:, s] = ps.har_state[idx, HAR_MID_COL]
        elif name == "har_slow":
            out[:, s] = ps.har_state[idx, HAR_SLOW_COL]
        elif name in ("ret", "relative_strength"):
            out[:, s] = f0
        elif name == "downside":
            neg = np.minimum(f0, 0.0)
            out[:, s] = neg * neg
        elif name == "breadth":
            out[:, s] = (f0 > 0.0).astype(np.float64) - (f0 < 0.0).astype(np.float64)
        elif name in _PV_PROXY_STATS:
            if name == "pv_in":
                out[:, s] = np.maximum(pressure, 0.0)
            elif name == "pv_out":
                out[:, s] = np.maximum(-pressure, 0.0)
            else:
                out[:, s] = pressure
        elif name == "pv_coverage":
            out[:, s] = vol_ok.astype(np.float64)
        elif name == "shock_attention":
            out[:, s] = f0 * shock_weight
        elif name == _SHOCK_WEIGHT:
            out[:, s] = shock_weight
        elif name == "ret_lag1":
            out[:, s] = lag_ret
        elif name == "lag1_coverage":
            out[:, s] = prev_ok.astype(np.float64)
        elif name == "rotation_in":
            out[:, s] = (prev_ok & (lag_ret <= 0.0) & (f0 > 0.0)).astype(np.float64)
        elif name == "rotation_out":
            out[:, s] = (prev_ok & (lag_ret >= 0.0) & (f0 < 0.0)).astype(np.float64)
        elif name == "ret_accel":
            out[:, s] = np.where(prev_ok, f0 - lag_ret, 0.0)
        elif name in _DIRECTED_SET:
            out[:, s] = 0.0  # assigned after aggregation, per target+as-of
        else:
            raise ValueError(f"unknown xs statistic {name!r}")
    return out


class XsTable:
    """Per (as-of time, market group) aggregates of the statistic sources for ONE bar size and ONE context universe.

    ``times``: the as-of grid (any integer array; sorted and de-duplicated here; ``None`` = empty, every lookup is then
    aggregated on the fly).  Typical use: the unique as-of times of all anchors of a run, built once (cost: one pass per
    universe stream, ``O(N * T)``; memory ``tot f64[T, G + 1, S]`` + ``cnt i32[T, G + 1]``, ``G`` = vocabulary size).
    The totals have one additional column when ``shock_attention`` is selected.

    ``precompute``: whether to precompute per-bar float64 source arrays for eligible streams.  ``None`` (default) enables
    precomputation automatically when its memory footprint is at most 64 MB; ``False`` disables it (used by one-shot
    :func:`xs_batch` calls); ``True`` forces precomputation unconditionally.

    Attributes: ``sids`` (the sorted universe = the columns of ``peer_keep``), ``eligible bool[N]`` (streams of this bar
    size), ``times i64[T]``, ``tot``, ``cnt``, ``values`` (the group vocabulary; code = 1 + position), ``n_offgrid`` (rows
    looked up so far whose as-of was not on the grid)."""

    def __init__(self, prepared: Prepared, bar_seconds: float, times=None, *, stats: Sequence[str] = XS_STATS,
                 group_field: str = "calendar_id", vocab=None, context_sids: Sequence[str] | None = None,
                 rel_fresh_bars: float = 1.5, precompute: bool | None = None):
        self.stats = check_stats(stats)
        self._aggregate_stats = _aggregate_stats(self.stats)
        self.bar_seconds = float(bar_seconds)
        self.group_field = group_field
        self.values = _group_values(prepared, group_field, vocab)
        self.n_groups = len(self.values) + 1                       # index 0 = UNKNOWN (never accumulated)
        self.fresh_ns = fresh_ns(self.bar_seconds, rel_fresh_bars)
        self.rel_fresh_bars = float(rel_fresh_bars)
        self.sids = xs_universe(prepared, context_sids)
        self._prepared = prepared
        self._ps = [prepared.streams[s] for s in self.sids]
        self.eligible = np.array([abs(p.bar_seconds - self.bar_seconds) <= BAR_TOL for p in self._ps], dtype=bool)
        self._elig = np.flatnonzero(self.eligible)
        _check_sources([self._ps[int(j)] for j in self._elig], self.stats)
        self._inst = [split_stream_id(s)[0] for s in self.sids]
        self._col = CATEGORY_FIELDS.index(group_field)

        # Metadata under the passed vocabulary (cached on prepared; never mutate prepared.meta.vocab in place).
        key = ("xs_meta", group_field, tuple(self.values))
        mv = prepared._cache.get(key)
        if mv is None:
            full = dict(prepared.meta.vocab)
            full[group_field] = list(self.values)
            mv = prepared._cache[key] = prepared.meta.with_vocab(full)
        self._meta = mv

        self._col_tl: dict[str, tuple[np.ndarray, np.ndarray, int, int]] = {}
        self._col_tl_bytes = 0
        self._cache_lock = Lock()
        self._grid_lock = Lock()

        # Precompute per-bar float64 source columns for eligible streams when enabled / within memory budget.
        self._stream_vals: list[np.ndarray | None] = [None] * len(self.sids)
        if precompute is None:
            total_rows = sum(int(self._ps[int(j)].X.shape[0]) for j in self._elig)
            do_precompute = total_rows * len(self._aggregate_stats) * 8 <= _PRECOMPUTE_MAX_BYTES
        else:
            do_precompute = bool(precompute)
        if do_precompute:
            for j in self._elig:
                ji = int(j)
                ps = self._ps[ji]
                n_bars = int(ps.X.shape[0])
                if n_bars > 0:
                    self._stream_vals[ji] = _values(ps, np.arange(n_bars, dtype=np.int64), self._aggregate_stats)
        self._stream_vals_bytes = sum(v.nbytes for v in self._stream_vals if v is not None)

        econ = [prepared.meta.economic_id(i) for i in self._inst]
        self._econ_code: dict = {}
        self._econ = np.array([self._econ_code.setdefault(e, len(self._econ_code)) for e in econ], dtype=np.int64)
        self._econ_to_elig = self._build_econ_to_elig()

        grid_times = (
            np.zeros(0, dtype=np.int64) if times is None
            else np.unique(np.asarray(times, dtype=np.int64).reshape(-1))
        )
        self._grid = (grid_times, *self._aggregate(grid_times))
        self.n_offgrid = 0

    def _build_econ_to_elig(self) -> dict[int, np.ndarray]:
        econ_lists: dict[int, list[int]] = {}
        for j in self._elig:
            ji = int(j)
            econ_lists.setdefault(int(self._econ[ji]), []).append(ji)
        return {ec: np.asarray(js, dtype=np.int64) for ec, js in econ_lists.items()}

    def __getstate__(self) -> dict:
        # Prepared tables remain picklable / copyable without serialising Lock objects.
        return {k: v for k, v in vars(self).items() if k not in ("_grid_lock", "_cache_lock")}

    def __setstate__(self, state: dict) -> None:
        if "_grid" not in state:
            state["_grid"] = (state.pop("times"), state.pop("tot"), state.pop("cnt"))
        self.__dict__.update(state)
        if "_econ_to_elig" not in state:
            self._econ_to_elig = self._build_econ_to_elig()
        self._grid_lock = Lock()
        self._cache_lock = Lock()

    # ---- pieces
    @property
    def times(self) -> np.ndarray:
        return self._grid[0]

    @property
    def tot(self) -> np.ndarray:
        return self._grid[1]

    @property
    def cnt(self) -> np.ndarray:
        return self._grid[2]

    @property
    def nbytes(self) -> int:
        times, tot, cnt = self._grid
        with self._cache_lock:
            tl_bytes = self._col_tl_bytes
        return int(tot.nbytes + cnt.nbytes + times.nbytes + self._stream_vals_bytes + tl_bytes)

    def _codes(self, inst: str, t: np.ndarray) -> np.ndarray:
        """Group code of an instrument at the times ``t`` (as-of metadata, the passed vocabulary) -> ``i64[len(t)]``."""
        n = t.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        tl = self._col_tl.get(inst)
        if tl is None:
            bps, table = self._meta._get_timeline(inst)
            col_tab = np.ascontiguousarray(table[:, self._col], dtype=np.int64)
            if bps.size == 0:
                new_tl = (bps, col_tab, int(col_tab[0]), np.iinfo(np.int64).min)
            else:
                # For any t >= bps[-1], searchsorted(..., side="right") returns len(bps) -> col_tab[-1].
                new_tl = (bps, col_tab, int(col_tab[-1]), int(bps[-1]))
            with self._cache_lock:
                tl = self._col_tl.get(inst)
                if tl is None:
                    self._col_tl[inst] = tl = new_tl
                    self._col_tl_bytes += col_tab.nbytes
        bps, col_tab, steady_code, min_steady = tl
        if int(t.min()) >= min_steady:
            return np.full(n, steady_code, dtype=np.int64)
        return col_tab[np.searchsorted(bps, t, side="right")]

    def _stream_values(self, j: int, idx: np.ndarray) -> np.ndarray:
        pre = self._stream_vals[j]
        if pre is not None:
            return pre[idx]
        return _values(self._ps[j], idx, self._aggregate_stats)

    def _visible(self, j: int, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Universe stream ``j`` at the as-of times ``t``: ``(ok, bar, group)`` -- ``ok`` = its last visible bar is
        observed and fresh and its group is known; ``bar`` = that bar's index (0 where there is none)."""
        ps = self._ps[j]
        n = t.shape[0]
        if n == 0 or ps.available.shape[0] == 0:
            z = np.zeros(n, dtype=np.int64)
            return np.zeros(n, dtype=bool), z, z
        idx = np.searchsorted(ps.available, t, side="right") - 1
        ok = idx >= 0
        if not ok.any():
            z = np.zeros(n, dtype=np.int64)
            return ok, z, z
        ic = np.where(ok, idx, 0)
        ok &= ps.obs[ic]
        if not ok.any():
            return ok, ic, np.zeros(n, dtype=np.int64)
        if self.fresh_ns < _MAX_U64:
            # Map signed int64 to order-preserving uint64 so (t - ct_ic) is exact with zero overflow or underflow.
            ct_ic = ps.close_time[ic]
            ut = t.astype(np.uint64) ^ _SIGN_BIT
            uct = ct_ic.astype(np.uint64) ^ _SIGN_BIT
            ok &= (np.maximum(ut, uct) - uct) <= np.uint64(self.fresh_ns)
            if not ok.any():
                return ok, ic, np.zeros(n, dtype=np.int64)
        g = self._codes(self._inst[j], t)
        ok &= g > UNKNOWN
        return ok, ic, g

    def _aggregate(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(tot f64[T, G + 1, S], cnt i32[T, G + 1])`` at ``times``; every cell is the sequential sum over the eligible
        streams in ascending stream id (one vectorised pass per stream; a stream has one group per time, so the indexed
        in-place addition never meets a repeated cell)."""
        T = times.shape[0]
        tot = np.zeros((T, self.n_groups, len(self._aggregate_stats)), dtype=np.float64)
        cnt = np.zeros((T, self.n_groups), dtype=np.int32)
        if T == 0:
            return tot, cnt
        for j in self._elig:
            ji = int(j)
            ok, ic, g = self._visible(ji, times)
            r = np.flatnonzero(ok)
            if r.size == 0:
                continue
            tot[r, g[r]] += self._stream_values(ji, ic[r])
            cnt[r, g[r]] += 1
        return tot, cnt

    def _targets(self, items: Sequence[tuple]) -> tuple[list[str], np.ndarray, np.ndarray, list[str], list[np.ndarray]]:
        tsid, ks, asof = _items_arrays(items)
        pos: dict[str, int] = {}
        rows_lists: list[list[int]] = []
        for idx, s in enumerate(tsid):
            u = pos.get(s)
            if u is None:
                pos[s] = len(pos)
                rows_lists.append([idx])
            else:
                rows_lists[u].append(idx)
        usid = list(pos)
        rows_by_u = [np.asarray(r, dtype=np.int64) for r in rows_lists]
        need_target_pv = "pv_relative" in self.stats
        min_pv_width = max(RELVOL_COL, VOL_OK_COL) + 1
        for u, sid in enumerate(usid):
            ps = self._prepared.streams.get(sid)
            if ps is None:
                raise ValueError(f"target stream {sid!r} is not in the prepared data")
            if abs(ps.bar_seconds - self.bar_seconds) > BAR_TOL:
                raise ValueError(f"{sid}: bar_seconds {ps.bar_seconds} != the table's bar_seconds {self.bar_seconds}")
            if need_target_pv and int(ps.X.shape[1]) < min_pv_width:
                raise ValueError(
                    f"xs statistic 'pv_relative': target {sid} has {ps.X.shape[1]} feature columns; "
                    f"need at least {min_pv_width}"
                )
            rows = rows_by_u[u]
            if (ks[rows] != np.searchsorted(ps.available, asof[rows], side="right") - 1).any():
                raise ValueError(f"{sid}: k is not the last bar visible at asof (look-ahead or stale index)")
        return tsid, ks, asof, usid, rows_by_u

    def _target_groups(self, usid: Sequence[str], rows_by_u: Sequence[np.ndarray], asof: np.ndarray) -> np.ndarray:
        g = np.zeros(asof.shape[0], dtype=np.int64)
        for u, sid in enumerate(usid):
            rows = rows_by_u[u]
            g[rows] = self._codes(split_stream_id(sid)[0], asof[rows])
        return g

    # ---- public
    def extend(self, times) -> int:
        """Add as-of times to the grid; returns the number of NEW times.  The new cells are aggregated by the same code as
        the constructor's (one sequential sum per cell), the cells already present are untouched, so the table equals
        ``XsTable(..., times=union)`` bit for bit.  Used by ``sampler.build_batch`` (``data.xs_stats``), which grows one
        cached table by the as-of times of every batch it serves."""
        requested = np.unique(np.asarray(times, dtype=np.int64).reshape(-1))
        if requested.size == 0:
            return 0
        with self._grid_lock:
            old_times, old_tot, old_cnt = self._grid
            new = np.setdiff1d(requested, old_times, assume_unique=True)
            if new.size == 0:
                return 0
            tot, cnt = self._aggregate(new)
            n_old, n_new = old_times.shape[0], new.shape[0]
            if n_old == 0:
                self._grid = (new, tot, cnt)
            elif new[0] > old_times[-1]:
                # Monotonic append (common in chronological replay): single concat, no sort needed.
                self._grid = (
                    np.concatenate([old_times, new]),
                    np.concatenate([old_tot, tot]),
                    np.concatenate([old_cnt, cnt]),
                )
            else:
                # Direct disjoint sorted merge without intermediate concatenated copy.
                n_total = n_old + n_new
                out_times = np.empty(n_total, dtype=np.int64)
                out_tot = np.empty((n_total, self.n_groups, len(self._aggregate_stats)), dtype=np.float64)
                out_cnt = np.empty((n_total, self.n_groups), dtype=np.int32)
                old_pos = np.arange(n_old, dtype=np.int64) + np.searchsorted(new, old_times)
                new_pos = np.arange(n_new, dtype=np.int64) + np.searchsorted(old_times, new)
                out_times[old_pos] = old_times
                out_times[new_pos] = new
                out_tot[old_pos] = old_tot
                out_tot[new_pos] = tot
                out_cnt[old_pos] = old_cnt
                out_cnt[new_pos] = cnt
                self._grid = (out_times, out_tot, out_cnt)
        return int(new.size)

    def groups(self, items: Sequence[tuple]) -> np.ndarray:
        """``i64[B]``: the target's market group code at its as-of under the table's vocabulary (0 = UNKNOWN)."""
        _, _, asof, usid, rows_by_u = self._targets(items)
        return self._target_groups(usid, rows_by_u, asof)

    def lookup(self, items: Sequence[tuple], *, rel_min_peers: int = 10, peer_keep=None,
               peer_asof=None, with_groups: bool = False) -> tuple:
        """``(xs_stat f32[B, S], xs_n i32[B])`` (or ``(xs_stat, xs_n, xs_group)`` when ``with_groups=True``) for
        ``items = [(target_sid, k, asof_ns), ...]``; bit-equal to :func:`xs_reference`.  ``peer_keep``: optional
        ``bool[B, len(self.sids)]``.  ``peer_asof``: optional earlier cutoff per row, for an evaluation placebo.
        The target group and any target-relative term stay at the real cutoff."""
        rel_min_peers = _check_min_peers(rel_min_peers)
        tsid, ks, real_asof, usid, rows_by_u = self._targets(items)
        B, S, N = real_asof.shape[0], len(self._aggregate_stats), len(self.sids)
        peer_keep_arr = _check_peer_keep(peer_keep, (B, N))
        peer_asof_arr = _check_peer_asof(peer_asof, real_asof)
        gi = self._target_groups(usid, rows_by_u, real_asof)
        asof = real_asof if peer_asof_arr is None else peer_asof_arr

        # ---- market totals of every row (grid lookup; off-grid rows aggregated by the same code)
        # Capture a single consistent grid generation across indices, totals, and counts.
        times, grid_tot, grid_cnt = self._grid
        T = times.shape[0]
        if T:
            pos = np.searchsorted(times, asof)
            hit = (pos < T) & (times[np.minimum(pos, T - 1)] == asof)
        else:
            pos = np.zeros(B, dtype=np.int64)
            hit = np.zeros(B, dtype=bool)

        if T and hit.all():
            tot = grid_tot[pos, gi]
            cnt = grid_cnt[pos, gi].astype(np.int64)
        else:
            tot = np.zeros((B, S), dtype=np.float64)
            cnt = np.zeros(B, dtype=np.int64)
            if T and hit.any():
                tot[hit] = grid_tot[pos[hit], gi[hit]]
                cnt[hit] = grid_cnt[pos[hit], gi[hit]]
            miss = np.flatnonzero(~hit)
            if miss.size:
                miss_known = miss[gi[miss] != UNKNOWN]
                if miss_known.size:
                    tm, inv = np.unique(asof[miss_known], return_inverse=True)
                    tot_m, cnt_m = self._aggregate(tm)
                    tot[miss_known] = tot_m[inv, gi[miss_known]]
                    cnt[miss_known] = cnt_m[inv, gi[miss_known]]
                with self._cache_lock:
                    self.n_offgrid += int(miss.size)

        # ---- members of the target's market that are not peers: same economic id (target included) or dropped
        ex = np.zeros((B, S), dtype=np.float64)
        nex = np.zeros(B, dtype=np.int64)
        meta = self._prepared.meta

        if peer_keep_arr is None:
            # Sparse O(B) path: no (B, N) boolean allocation; process only matched eligible streams in ascending order.
            stream_rows: dict[int, list[np.ndarray]] = {}
            for u, sid in enumerate(usid):
                ec = self._econ_code.get(meta.economic_id(split_stream_id(sid)[0]), -1)
                eligs = self._econ_to_elig.get(ec)
                if eligs is not None:
                    r_u = rows_by_u[u]
                    for j in eligs:
                        stream_rows.setdefault(int(j), []).append(r_u)
            for j in sorted(stream_rows):                               # ascending stream id: the canonical order
                parts = stream_rows[j]
                rows = parts[0] if len(parts) == 1 else np.concatenate(parts)
                ok, ic, g = self._visible(j, asof[rows])
                ok &= g == gi[rows]
                r = rows[ok]
                if r.size == 0:
                    continue
                ex[r] += self._stream_values(j, ic[ok])
                nex[r] += 1
        else:
            excl = (~peer_keep_arr) & self.eligible[None, :]
            for u, sid in enumerate(usid):
                ec = self._econ_code.get(meta.economic_id(split_stream_id(sid)[0]), -1)
                eligs = self._econ_to_elig.get(ec)
                if eligs is not None:
                    excl[rows_by_u[u][:, None], eligs[None, :]] = True
            for j in np.flatnonzero(excl.any(axis=0)):                  # ascending stream id: the canonical order
                ji = int(j)
                rows = np.flatnonzero(excl[:, ji])
                ok, ic, g = self._visible(ji, asof[rows])
                ok &= g == gi[rows]
                r = rows[ok]
                if r.size == 0:
                    continue
                ex[r] += self._stream_values(ji, ic[ok])
                nex[r] += 1

        out, counts = _finalise(tot - ex, cnt - nex, self.stats, rel_min_peers)
        if "relative_strength" in self.stats or "pv_relative" in self.stats:
            _relative_to_target(out, counts, self._prepared, tsid, ks, self.stats, rel_min_peers)
        _add_directed(
            out, counts, self._prepared, items, self.sids, self.stats,
            rel_min_peers, self.group_field, self.rel_fresh_bars,
            peer_keep=peer_keep_arr, peer_asof=peer_asof_arr,
        )
        return (out, counts, gi) if with_groups else (out, counts)


def xs_batch(prepared: Prepared, items: Sequence[tuple], *, stats: Sequence[str] = XS_STATS,
             group_field: str = "calendar_id", vocab=None, context_sids: Sequence[str] | None = None,
             rel_fresh_bars: float = 1.5, rel_min_peers: int = 10, peer_keep=None,
             peer_asof=None, with_groups: bool = False):
    """Vectorised ``(xs_stat f32[B, S], xs_n i32[B])`` without a prebuilt table: an :class:`XsTable` on the batch's own
    as-of times per target bar size (bit-equal to :func:`xs_reference`; same arguments).  ``with_groups=True`` also
    returns ``xs_group i64[B]`` (the target's group code under ``vocab``; the index of the model's loading)."""
    stats_t = check_stats(stats)
    rel_min_peers = _check_min_peers(rel_min_peers)
    _check_fresh_bars(rel_fresh_bars)
    uni = xs_universe(prepared, context_sids)
    tsid, _, asof = _items_arrays(items)
    for s in tsid:
        if s not in prepared.streams:
            raise ValueError(f"target stream {s!r} is not in the prepared data")
    B = len(tsid)
    peer_keep_arr = _check_peer_keep(peer_keep, (B, len(uni)))
    peer_asof_arr = _check_peer_asof(peer_asof, asof)
    grid_asof = asof if peer_asof_arr is None else peer_asof_arr

    bar = np.array([prepared.streams[s].bar_seconds for s in tsid], dtype=np.float64)
    out = np.zeros((B, len(stats_t)), dtype=np.float32)
    n = np.zeros(B, dtype=np.int32)
    grp = np.zeros(B, dtype=np.int64) if with_groups else None

    for b in np.unique(bar):
        rows = np.flatnonzero(bar == b)
        sub = [items[int(i)] for i in rows]
        tab = XsTable(
            prepared, float(b), grid_asof[rows], stats=stats_t, group_field=group_field, vocab=vocab,
            context_sids=uni, rel_fresh_bars=rel_fresh_bars, precompute=False,
        )
        res = tab.lookup(
            sub, rel_min_peers=rel_min_peers,
            peer_keep=None if peer_keep_arr is None else peer_keep_arr[rows],
            peer_asof=None if peer_asof_arr is None else peer_asof_arr[rows],
            with_groups=with_groups,
        )
        if with_groups:
            out[rows], n[rows], grp[rows] = res
        else:
            out[rows], n[rows] = res
    return (out, n, grp) if with_groups else (out, n)