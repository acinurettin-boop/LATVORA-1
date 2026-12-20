"""Target-centric as-of sampler and batch dictionary.  numpy only (no torch).

A sample is ``(target_sid, k, asof_ns)`` with ``k`` the target's last bar visible at ``asof``.  Context windows are
the last ``Lc`` bars of each context stream that are visible (``available_at <= asof``); because availability is
monotone the visible set is a prefix of each stream, so every window / pair value is a prefix computation.

Batch tensors (exact key set): tgt_x tgt_mask tgt_q tgt_cat ctx_x ctx_mask ctx_valid ctx_q ctx_cat ctx_dt ctx_bar
pair_z pair_obs tgt_pair_z tgt_pair_obs queries y y_valid scale econ_excl n_pooled asof target_sid placebo_asof meta
ctx_scale_state tgt_scale_state.

With ``data.fresh_pairs=true`` three more keys exist: ``fresh_z f32[B,Nc]``, ``fresh_n
f32[B,Nc]``, ``fresh_sq f32[B,Nc]`` = sum / count / sum of squares of the context's standardized returns (feature 0,
observed bars) over its bars with ``bar_close > close of the target's last visible bar`` and ``available <= asof`` -- the
information that arrived AFTER the target's reference price (empty when the as-of is the target's own close and nothing
closed later; non-empty for event-time anchors, see :func:`anchors`).  Under placebo they follow the donor as-of like every
other context tensor.  With the default ``false`` the key set and every value are exactly the earlier contract.

With ``feature.slot_season=true`` one more TARGET key exists: ``tgt_slot_g f32[B,Q]`` =
``log G(k; d_q, h_q)``, the intraday-periodicity factor on a nominal UTC grid starting at the target's last visible close.
Slot levels use the target's state at that bar only (:func:`rmf.features.slot_season_log_g`). Labels count realized
target bars. The factor is zero for an inactive layout or an unobserved target bar. Reduced batches carry this target
key too. Under placebo it stays at the real as-of like every target tensor.

``ctx_scale_state f32[B,Nc]`` / ``tgt_scale_state f32[B]`` (family D): the latest
``clip(log(var_fast / var_mid))`` (5/20 half-lives, ``PreparedStream.scale_state``) of each valid context's last visible bar
(at the donor as-of under placebo) and of the target's last bar; 0 for invalid slots / unobserved bars.  ``tgt_x`` / ``ctx_x``
widths follow the prepared feature matrices (9, or 12 with ``feature.extra_scale_features``).

Reduced batches (``build_batch(..., need=...)``; a performance option, never a different value): a consumer that reads
only some context arrays names them (a subset of ``CTX_NEED_KEYS``) and the others are neither computed nor returned --
the ``[B,Nc,Lc,F]`` gather behind ``ctx_x`` is the dominant cost of a batch.  ``need=None`` (the default) is the full
contract above, unchanged.  With a ``need`` set: every non-context key, ``ctx_valid``, ``econ_excl``, ``n_pooled`` and
``meta`` are always present and every returned array is bit-identical to the same array of the full batch; the random
draws (donors, augmentation) are the same draws, so the generator leaves the call in the same state.  One key exists only
on request: ``ctx_any bool[B,Nc]`` = ``ctx_mask.any(-1)`` exactly (a context that is valid and has at least one observed
bar in its window), for consumers that need that bit without the sequence mask.  Which arrays a network reads is derived
in one place, ``rmf.models.net.batch_need``.

With ``data.xs_stats=true`` two more keys exist: ``xs_stat
f32[B,S]`` = the same-market leave-one-out statistics of the peers' last visible bars and ``xs_n i32[B]`` = the number of
those peers (``rmf.xs``: peer set, statistics, the exact mean; ``xs_stat`` is 0 where ``xs_n < net.rel_min_peers``).  The
context universe is the panel's context streams, the market group vocabulary is the one of the metadata bound to the
prepared data (``evaluate.bind_artifact_vocab`` makes it an artifact's). Placebo batches read peer bars and peer metadata at
the donor as-of, while preserving the target group and target-relative inputs at the real as-of. An augmented batch
drops peers by the same keep mask as its contexts (``peer_keep``; no additional random draw). They are
built for the full batch and for a reduced batch that names them (``XS_KEYS``); one :class:`rmf.xs.XsTable` per
(panel, vocabulary, settings) is cached on the ``Prepared`` and grows by the as-of times of the batches it serves.  With the
default ``false`` the key set, every value and every random draw are exactly the earlier contract.

Context cap (``data.context_max``).  The context arrays are ``[B, Nc, ...]`` with ``Nc`` = the panel's
context universe, so their size grows with the universe (``ctx_x``: ``B * Nc * Lc * F`` floats).  ``data.context_max = M >
0`` bounds them: when the universe is larger than ``M`` every row keeps at most ``M`` contexts in ``M`` SLOTS, and every
``ctx_*`` / ``pair_*`` / ``fresh_*`` array, ``econ_excl`` and ``ctx_any`` are ``[B, M, ...]``.  The subset of a row is a
pure function of (target stream, context as-of): among the contexts that are ELIGIBLE at that as-of (enough observed
bars in their window, not the target itself / its economic id -- exactly the contexts that would be valid without the
cap) the ``M`` smallest under the order

    (calendar differs from the target's,  asset class differs from the target's,  h(target stream id, context stream id),
     context stream id)

i.e. the same market first, then the same asset class, then a fixed 64-bit hash of the two stream ids (:func:`pair_hash`:
sha256 of each id, mixed; an UNKNOWN category matches nothing).  It does not depend on the other rows of the batch, on the
order of any list, on the random generator or on ``need``; slot ``s`` of a row holds its ``s``-th context in that order,
empty slots (fewer than ``M`` eligible contexts) come last and are blank (``ctx_valid`` False, ``econ_excl`` True).  The
values of a slot are bit-identical to the values of that context's column in the uncapped batch.  Augmentation then
draws on the ``[B, M]`` slots; the ``xs_*`` statistics (aggregates over the whole market, no array per context) are not
capped, and a dropped slot drops the same peer there.  Three more keys exist whenever ``data.context_max > 0`` (also when
the universe fits and nothing is cut):

    ctx_truncated  bool[B]      the row had more eligible contexts than slots (the API's CONTEXT_TRUNCATED warning)
    ctx_n_eligible i32[B]       eligible contexts of the row before the cap (== the uncapped batch's n_pooled without
                                augmentation)
    ctx_cols       i32[B, M]    column of each slot's context in the panel's context order (sorted stream ids); -1 = empty

and ``meta`` carries ``context_max`` and ``context_truncated`` (number of truncated rows).  With the default 0 nothing is
selected, no key is added and every value and random draw is exactly the earlier contract.

Conventions fixed here (documented because the model side relies on them):
* context stream order = sorted stream ids (panel list order never matters);
* a context that is invalid (too few observed bars, same economic id as the target, dropped by augmentation)
  is blanked: ``ctx_valid=False`` and every ``ctx_*``/``pair_*`` entry of that slot is zero/False;
* ``queries[b, q] = (d_q, h_q)`` as float32;
* pair values: anchors = the target's last ``Lp`` bar close times; value at anchor ``i`` = sum of the context's
  standardized returns (feature 0, observed bars only) with close in ``(anchor_{i-1}, anchor_i]`` and
  ``available <= asof``; ``pair_obs = 0`` when no such bar (no carry, no nearest/forward matching);
* placebo: context tensors (ctx_*, pair_*, ctx_dt) are built at a donor ``asof' < asof`` (target tensors and labels
  stay at ``asof``), the pair anchors then being the target's last ``Lp`` bars visible at ``asof'``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import zlib
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import ks_2samp

from ._timestamps import elapsed_ns
from .features import (
    F,
    S_FUND,
    S_HAR,
    S_QUERY,
    S_ROUGH,
    S_RV,
    SLOT_KEY,
    Prepared,
    SlotLookup,
    future_slots,
    query_scalars_arrays,
    season_scalars,
    slot_layout,
    slot_query_log_g,
)
from .ids import N_CAT, split_stream_id
from .labels import LabelConfig, _exit_offsets, _index_vector, valid_label_spans
from .xs import XS_KEYS, XS_STATS, XsTable, check_feature_config, check_stats  # noqa: F401  (XS_KEYS re-exported)
from .xs import fresh_ns as xs_fresh_ns
from .xs import group_field as xs_group_field

DAY_NS = 86_400 * 1_000_000_000
HOUR_NS = 3_600 * 1_000_000_000
_F32_ZERO = np.float32(0.0)
_I8_NEG1 = np.int8(-1)

# the evaluation protocol (frozen protocol constants, not experiment settings)
PLACEBO_TOLERANCES = {
    "ks_ret": 0.05,
    "miss_diff": 0.02,
    "weekday_tv": 0.05,
    "hour_tv": 0.05,
    "vr_bucket_tv": 0.05,
    "min_coverage": 0.90,
}
PLACEBO_MATCH_KEYS = ("vol_ratio_bucket", "weekday", "hour_bucket", "ctx_obs_bucket")

ANCHOR_MODES = ("target_close", "event", "event_causal")
HORIZON_SAMPLING = ("loguniform", "grid_mix", "stratified")   # data.horizon_sampling (E2)
FRESH_KEYS = ("fresh_z", "fresh_n", "fresh_sq")      # only with data.fresh_pairs
CAP_KEYS = ("ctx_truncated", "ctx_n_eligible", "ctx_cols")   # only with data.context_max > 0 (module docstring)
CAP_CLASS_COL = 0                                    # tgt_cat / ctx_cat column of the asset class (ids.CATEGORY_FIELDS)
CAP_CALENDAR_COL = 2                                 # ... and of the calendar id = the market

BATCH_KEYS = (
    "tgt_x", "tgt_mask", "tgt_q", "tgt_cat", "ctx_x", "ctx_mask", "ctx_valid", "ctx_q", "ctx_cat", "ctx_dt",
    "ctx_bar", "pair_z", "pair_obs", "tgt_pair_z", "tgt_pair_obs", "queries", "y", "y_valid", "scale",
    "econ_excl", "n_pooled", "asof", "target_sid", "placebo_asof", "meta", "ctx_scale_state", "tgt_scale_state",
)

# Context arrays a caller may name in ``build_batch(need=...)`` (module docstring, "Reduced batches").  ``ctx_valid`` is
# always built (naming it is allowed and changes nothing); ``ctx_any`` exists only on request; the ``fresh_*`` keys are
# built only with ``data.fresh_pairs`` (as in the full batch).
CTX_ANY_KEY = "ctx_any"
CTX_NEED_KEYS = (
    "ctx_x", "ctx_mask", "ctx_valid", "ctx_q", "ctx_cat", "ctx_dt", "ctx_bar", "pair_z", "pair_obs",
    "ctx_scale_state",
) + FRESH_KEYS + (CTX_ANY_KEY,)
_CTX_NEED_SET = frozenset(CTX_NEED_KEYS)
_XS_KEY_SET = frozenset(XS_KEYS)
_BLANK_ZERO_KEYS = ("ctx_x", "ctx_q", "ctx_cat", "ctx_dt", "ctx_bar", "pair_z", "ctx_scale_state") + FRESH_KEYS
_BLANK_FALSE_KEYS = ("ctx_mask", "pair_obs", CTX_ANY_KEY)

# ``xs_stat`` / ``xs_n`` (``rmf.xs.XS_KEYS``; only with data.xs_stats): a caller may name them in ``need`` as well -- a
# reduced batch carries them only when it does (the full batch always does)
XS_DATA_FIELDS = ("xs_stats", "xs_stat_names", "xs_group", "xs_min_peers", "xs_fresh_bars")   # DataConfig fields of the keys
SNAPSHOT_KEY = "state_snapshot"              # Prepared._cache flag set by rmf.state.FeatureState.snapshot (inference only)
XS_TABLE_CACHE_BYTES = 256 * 1024 * 1024    # size up to which the cached xs table keeps growing (a cache bound, never a
                                             # value: rows off the grid are aggregated on the fly with the same bits)
_PREFIX_VECTOR_MAX_ELEMS = 2_000_000        # upper bound (~16 MiB temp) for vectorized uniform-length prefix sums
_PAIR_VECTOR_MIN_CONTEXTS = 64
_CHUNK_BYTES = 8 * 1024 * 1024


def _check_int(value, name: str, *, min_val: int) -> int:
    if isinstance(value, bool) or int(value) != value or int(value) < min_val:
        raise ValueError(f"{name} must be an integer >= {min_val}, got {value!r}")
    return int(value)


def _check_prob(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite float in [0, 1], got {value!r}")
    val = float(value)
    if not (math.isfinite(val) and 0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be a finite float in [0, 1], got {value!r}")
    return val


# --------------------------------------------------------------------------- configs
@dataclass(frozen=True)
class DataConfig:
    lookback: int
    context_lookback: int
    pair_window: int
    min_observed: int
    horizon_min: int
    horizon_max: int
    delays: tuple
    eval_dh: tuple
    horizons_per_step: int
    batch: int
    row_stride: int
    universe_dropout_p: float
    universe_keep_min: float
    context_dropout: float
    placebo_shift_min_bars: int
    placebo_shift_max_bars: int
    placebo_match_keys: tuple
    # ---- LATVORA v2; the defaults reproduce the earlier contract exactly
    fresh_pairs: bool = False
    anchor_mode: str = "target_close"
    event_anchor_max: int = 2
    # ---- L18: how the TRAINING queries of a step are drawn (:func:`sample_queries`); the default is the
    # earlier contract exactly.  Evaluation / selection always use ``eval_dh`` and are not affected.
    horizon_sampling: str = "loguniform"
    # ---- Relational features (L33): the batch keys xs_stat / xs_n.  ``xs_stats`` is
    # ``data.xs_stats``; the four settings are the model's ``net.rel_stats`` / ``rel_group`` / ``rel_min_peers`` /
    # ``rel_fresh_bars`` (:meth:`from_config`), kept here so that an artifact's ``configs["data"]`` rebuilds exactly the batch
    # its network was trained on.  The default (off) is the earlier contract exactly.
    xs_stats: bool = False
    xs_stat_names: tuple = XS_STATS
    xs_group: str = "calendar"
    xs_min_peers: int = 10
    xs_fresh_bars: float = 1.5
    # Opt-in: only price targets may be XS peers; never treat an investor
    # equity/context-only stream as a tradeable return peer.
    xs_target_peers_only: bool = False
    # Fixed training peer universe, serialized with the artifact. This must
    # NOT be derived from an API request's current target subset.
    xs_peer_universe: tuple = ()
    # ---- ``data.context_max`` (0 = no cap, the earlier contract exactly; module docstring "Context cap")
    context_max: int = 0

    def __post_init__(self):
        # Normalize sequence fields to tuples so frozen DataConfig is always hashable (even after JSON round-trips).
        object.__setattr__(self, "delays", tuple(int(x) for x in self.delays))
        object.__setattr__(self, "eval_dh", tuple((int(a), int(b)) for a, b in self.eval_dh))
        object.__setattr__(self, "placebo_match_keys", tuple(self.placebo_match_keys))
        object.__setattr__(self, "xs_stat_names", tuple(self.xs_stat_names))
        object.__setattr__(self, "xs_peer_universe", tuple(self.xs_peer_universe))

        _check_int(self.lookback, "data.lookback", min_val=1)
        _check_int(self.context_lookback, "data.context_lookback", min_val=1)
        _check_int(self.pair_window, "data.pair_window", min_val=1)
        _check_int(self.min_observed, "data.min_observed", min_val=0)
        h_min = _check_int(self.horizon_min, "data.horizon_min", min_val=1)
        h_max = _check_int(self.horizon_max, "data.horizon_max", min_val=1)
        if h_max < h_min:
            raise ValueError(f"data.horizon_max ({h_max}) must be >= data.horizon_min ({h_min})")
        if any(d < 0 for d in self.delays):
            raise ValueError(f"data.delays must be non-negative integers, got {self.delays!r}")
        if any(d < 0 or h < 1 for d, h in self.eval_dh):
            raise ValueError(f"data.eval_dh entries must satisfy d >= 0 and h >= 1, got {self.eval_dh!r}")
        _check_int(self.horizons_per_step, "data.horizons_per_step", min_val=1)
        _check_int(self.batch, "data.batch", min_val=1)
        _check_int(self.row_stride, "data.row_stride", min_val=1)
        _check_prob(self.universe_dropout_p, "data.universe_dropout_p")
        _check_prob(self.universe_keep_min, "data.universe_keep_min")
        _check_prob(self.context_dropout, "data.context_dropout")
        sh_min = _check_int(self.placebo_shift_min_bars, "data.placebo.shift_min_bars", min_val=0)
        sh_max = _check_int(self.placebo_shift_max_bars, "data.placebo.shift_max_bars", min_val=0)
        if sh_max < sh_min:
            raise ValueError(
                f"data.placebo.shift_max_bars ({sh_max}) must be >= shift_min_bars ({sh_min})"
            )
        unknown_mk = sorted(set(self.placebo_match_keys) - set(PLACEBO_MATCH_KEYS))
        if unknown_mk:
            raise ValueError(
                f"data.placebo.match_keys has unknown keys {unknown_mk} (allowed: {PLACEBO_MATCH_KEYS})"
            )

        if not isinstance(self.xs_target_peers_only, bool):
            raise ValueError("data.xs_target_peers_only must be bool")
        if self.xs_target_peers_only:
            if not self.xs_stats:
                raise ValueError("data.xs_target_peers_only=true requires data.xs_stats=true")
            if not self.xs_peer_universe or len(set(self.xs_peer_universe)) != len(self.xs_peer_universe):
                raise ValueError("data.xs_target_peers_only needs a nonempty, unique frozen xs_peer_universe")
        elif self.xs_peer_universe:
            raise ValueError("data.xs_peer_universe is only valid with xs_target_peers_only=true")

        if isinstance(self.context_max, bool) or int(self.context_max) != self.context_max or int(self.context_max) < 0:
            raise ValueError(f"data.context_max must be an integer >= 0 (0 = no cap), got {self.context_max!r}")
        object.__setattr__(self, "context_max", int(self.context_max))

        if self.xs_stats:
            check_stats(self.xs_stat_names)
            xs_group_field(self.xs_group)
            if isinstance(self.xs_min_peers, bool) or int(self.xs_min_peers) != self.xs_min_peers or int(self.xs_min_peers) < 1:
                raise ValueError(f"net.rel_min_peers must be an integer >= 1, got {self.xs_min_peers!r}")
            xs_fresh_ns(1.0, self.xs_fresh_bars)          # refuses a non-positive / non-finite net.rel_fresh_bars
        if self.anchor_mode not in ANCHOR_MODES:
            raise ValueError(f"data.anchor_mode must be one of {ANCHOR_MODES}, got {self.anchor_mode!r}")
        if isinstance(self.event_anchor_max, bool) or int(self.event_anchor_max) != self.event_anchor_max or int(self.event_anchor_max) < 1:
            raise ValueError("data.event_anchor_max must be >= 1")
        if self.horizon_sampling not in HORIZON_SAMPLING:
            raise ValueError(f"data.horizon_sampling must be one of {HORIZON_SAMPLING}, got {self.horizon_sampling!r}")
        if self.horizon_sampling == "grid_mix":
            if not self.eval_dh:
                raise ValueError("data.horizon_sampling='grid_mix' requires nonempty data.eval_dh")
            delays = set(self.delays)
            bad = [(d, h) for d, h in self.eval_dh if d not in delays or not (h_min <= h <= h_max)]
            if bad:
                raise ValueError(
                    f"data.horizon_sampling='grid_mix': data.eval_dh cells {bad} lie outside the training range "
                    "(data.delays x [data.horizon_min, data.horizon_max])"
                )

    @classmethod
    def from_config(cls, cfg: dict) -> "DataConfig":
        d = cfg["data"]
        pl = d["placebo"]
        # Only during training, resolve the frozen peer universe from the
        # explicitly bound target panel. At inference it is read from the
        # artifact's serialized DataConfig, not recomputed from API targets.
        p = (cfg.get("panels") or [{}])[0]
        peers = d.get("xs_peer_universe") or (
            p.get("target_streams", []) if d.get("xs_target_peers_only", False) else []
        )
        return cls(
            lookback=d["lookback"], context_lookback=d["context_lookback"], pair_window=d["pair_window"],
            min_observed=d["min_observed"], horizon_min=d["horizon_min"], horizon_max=d["horizon_max"],
            delays=tuple(d["delays"]), eval_dh=tuple((int(a), int(b)) for a, b in d["eval_dh"]),
            horizons_per_step=d["horizons_per_step"], batch=d["batch"], row_stride=d["row_stride"],
            universe_dropout_p=d["universe_dropout_p"], universe_keep_min=d["universe_keep_min"],
            context_dropout=d["context_dropout"],
            placebo_shift_min_bars=pl["shift_min_bars"], placebo_shift_max_bars=pl["shift_max_bars"],
            placebo_match_keys=tuple(pl["match_keys"]),
            fresh_pairs=bool(d.get("fresh_pairs", False)),
            anchor_mode=str(d.get("anchor_mode", "target_close")),
            event_anchor_max=int(d.get("event_anchor_max", 2)),
            horizon_sampling=str(d.get("horizon_sampling", "loguniform")),
            context_max=d.get("context_max", 0),
            xs_target_peers_only=d.get("xs_target_peers_only", False),
            xs_peer_universe=tuple(peers),
            **cls._xs_fields(cfg),
        )

    @staticmethod
    def _xs_fields(cfg: dict) -> dict:
        """``data.xs_stats`` and the ``net.rel_*`` settings of the statistics (nothing when off).  A feature configuration
        that cannot supply a statistic is refused here (``xs.check_feature_config``), before any batch is built."""
        if not bool(cfg["data"].get("xs_stats", False)):
            return {}
        n = cfg.get("net") or {}
        stats = check_stats(n.get("rel_stats", XS_STATS))
        if "feature" in cfg:
            from .features import FeatureConfig

            check_feature_config(FeatureConfig.from_config(cfg), stats)
        return {
            "xs_stats": True,
            "xs_stat_names": stats,
            "xs_group": str(n.get("rel_group", "calendar")),
            "xs_min_peers": int(n.get("rel_min_peers", 10)),
            "xs_fresh_bars": float(n.get("rel_fresh_bars", 1.5)),
        }

    @property
    def xs_key(self) -> tuple | None:
        """The settings the ``xs_*`` batch keys depend on (``None`` when off); part of batch cache keys."""
        if not self.xs_stats:
            return None
        key = (tuple(self.xs_stat_names), str(self.xs_group), int(self.xs_min_peers), float(self.xs_fresh_bars))
        return key + (("target_peers_only", self.xs_peer_universe),) if self.xs_target_peers_only else key


def data_config_dict(dcfg: "DataConfig") -> dict:
    """``DataConfig`` as stored in an artifact (``configs["data"]``): ``asdict`` without the keys added after the first
    campaign runs while they hold their default (so an unchanged configuration keeps its artifact bytes and model id;
    ``DataConfig(**d)`` restores the default on load)."""
    d = dataclasses.asdict(dcfg)
    if d.get("horizon_sampling") == "loguniform":
        d.pop("horizon_sampling")
    if not d.get("context_max"):             # 0 = no cap -> the key is not written
        d.pop("context_max", None)
    if not d.get("xs_target_peers_only"):
        d.pop("xs_target_peers_only", None)   # preserve existing artifact bytes
        d.pop("xs_peer_universe", None)
    else:
        d["xs_peer_universe"] = list(d["xs_peer_universe"])
    if not d.get("xs_stats"):                # off -> none of the five keys (the earlier bytes and model id)
        for k in XS_DATA_FIELDS:
            d.pop(k, None)
    else:
        d["xs_stat_names"] = list(d["xs_stat_names"])
    return d


@dataclass
class PanelSpec:
    name: str
    target_streams: list
    context_streams: list
    bar_seconds: float
    exclude_same_economic_id: bool = True

    def __post_init__(self):
        bs = float(self.bar_seconds)
        if not (math.isfinite(bs) and bs > 0.0):
            raise ValueError(f"PanelSpec.bar_seconds must be a finite positive number, got {self.bar_seconds!r}")


# --------------------------------------------------------------------------- flat index (cached on Prepared)
def _root(a: np.ndarray) -> np.ndarray:
    while isinstance(a.base, np.ndarray):
        a = a.base
    return a


def adjacent_view(arrs: Sequence[np.ndarray]) -> np.ndarray | None:
    """One view spanning ``arrs`` when they are back-to-back pieces (in this order) of ONE C-contiguous array with
    their dtype and row shape -- the streams of a prepared table (``rmf.bartable``) -- else None.  The view holds exactly
    the values ``numpy.concatenate(arrs)`` would copy."""
    if not arrs:
        return None
    a0 = arrs[0]
    if not isinstance(a0, np.ndarray):
        return None
    root = _root(a0)
    if len(arrs) > 1 and (not isinstance(arrs[1], np.ndarray) or _root(arrs[1]) is not root):
        return None                                  # separate buffers (the usual case): decided without a loop
    if not root.flags.c_contiguous:
        return None
    base_ptr = root.__array_interface__["data"][0]
    first = next((x for x in arrs if isinstance(x, np.ndarray) and x.shape[0] > 0), None)
    if first is None:
        return None                                  # nothing to view (concatenate gives the empty array)
    pos = start = first.__array_interface__["data"][0]
    n = 0
    for x in arrs:
        if not isinstance(x, np.ndarray) or x.dtype != a0.dtype or x.shape[1:] != a0.shape[1:]:
            return None
        if x.shape[0] == 0:                          # an empty piece holds nothing (numpy may not keep its offset)
            continue
        if not x.flags.c_contiguous or _root(x) is not root or x.__array_interface__["data"][0] != pos:
            return None
        pos += x.nbytes
        n += int(x.shape[0])
    if start < base_ptr or pos > base_ptr + root.nbytes:
        return None
    return np.ndarray((n,) + a0.shape[1:], dtype=a0.dtype, buffer=root, offset=start - base_ptr)


def _cat(arrs, dt) -> np.ndarray:
    """``numpy.concatenate(arrs)`` (``dt`` for no array); a view instead of a copy when the arrays are adjacent pieces
    of one array (:func:`adjacent_view`) -- the same values either way."""
    if not arrs:
        return np.zeros(0, dtype=dt)
    v = adjacent_view(arrs)
    return np.concatenate(arrs) if v is None else v


def _cat_state(ps, attr: str, width: int, err_msg: str, *, check_width: bool = True) -> np.ndarray:
    arrs = []
    for p in ps:
        arr = getattr(p, attr)
        if arr is None or (check_width and arr.shape[1] != width):
            raise ValueError(err_msg)
        arrs.append(arr)
    return _cat(arrs, np.float32).reshape(-1, width)


class _Flat:
    """All streams of a Prepared concatenated (sorted by sid) plus per-stream prefix sums."""

    def __init__(self, prepared: Prepared):
        self.sids: list[str] = sorted(prepared.streams)
        self.seasonality = bool(getattr(prepared, "seasonality", False))
        self.calendar_har = bool(getattr(prepared, "calendar_har", False))
        self.sidx = {s: i for i, s in enumerate(self.sids)}
        S = len(self.sids)
        ps = [prepared.streams[s] for s in self.sids]
        lens = np.array([p.close_time.shape[0] for p in ps], dtype=np.int64)
        self.lens = lens
        self.off = np.zeros(S + 1, dtype=np.int64)
        np.cumsum(lens, out=self.off[1:])
        cat = _cat                                # a view of a prepared table's columns (rmf.bartable), else a copy
        self.nf = int(ps[0].X.shape[1]) if ps else F
        self.X = cat([p.X for p in ps], np.float32).reshape(-1, self.nf)
        self.logc = cat([p.logc for p in ps], np.float64)
        self.ss = cat(
            [p.scale_state if p.scale_state is not None else np.zeros(p.close_time.shape[0], np.float32) for p in ps],
            np.float32,
        )

        # Optional per-bar state arrays appended to tgt_q / ctx_q in exact contract order.
        q_states: list[np.ndarray] = []
        self.har = None
        if self.calendar_har:                     # L24: f32[N, S_HAR] calendar-time HAR state of every bar
            w_har = int(getattr(prepared, "har_width", S_HAR))
            self.har = _cat_state(
                ps, "har_state", w_har,
                "feature.calendar_har: a prepared stream has no har_state (prepared without the key?)",
            )
            q_states.append(self.har)
        self.rough_vol_features = bool(getattr(prepared, "rough_vol_features", False))
        self.rough = None
        if self.rough_vol_features:
            w_rough = int(getattr(prepared, "rough_width", S_ROUGH))
            self.rough = _cat_state(
                ps, "rough_state", w_rough,
                "feature.rough_vol_features: a prepared stream has no rough_state",
            )
            q_states.append(self.rough)
        self.rv_state = bool(getattr(prepared, "rv_state", False))
        self.rv = None
        if self.rv_state:                         # L26: f32[N, S_RV] intraday realised-variance state of every bar
            w_rv = int(getattr(prepared, "rv_width", S_RV))
            self.rv = _cat_state(
                ps, "rv_state", w_rv,
                "feature.rv_store: a prepared stream has no rv_state (prepared without the key?)",
            )
            q_states.append(self.rv)
        self.ladder_on = bool(getattr(prepared, "ladder", False))
        self.ladder = None
        if self.ladder_on:                        # L35: f32[N, R + 1] variance ladder (rungs + presence) of every bar
            width = int(prepared.ladder_width)
            self.ladder = _cat_state(
                ps, "ladder_state", width,
                "feature.ladder: a prepared stream has no ladder_state of the prepared width (prepared "
                "without the key?)",
            )
            q_states.append(self.ladder)
        self.funding_state = bool(getattr(prepared, "funding_state", False))
        self.fund = None
        if self.funding_state:                    # L31: f32[N, S_FUND] realised funding-rate state of every bar (LAST)
            self.fund = _cat_state(
                ps, "funding_state", S_FUND,
                "feature.funding_table: a prepared stream has no funding_state (prepared without the key?)",
                check_width=False,
            )
            q_states.append(self.fund)
        self._q_states: tuple[np.ndarray, ...] = tuple(q_states)
        self._q_state_width: int = sum(int(st.shape[1]) for st in q_states)

        self.slot_season = bool(getattr(prepared, "slot_season", False))
        self.slot_state = None
        self.slot_lookup = None
        self.slot_layout = str(getattr(prepared, "slot_layout", "auto"))    # feature.slot_layout the state was built with
        if self.slot_season:                      # L29: per-stream slot state (e_k, m2_k) and its (slot, bar) index
            if any(p.slot_state is None for p in ps):
                raise ValueError("feature.slot_season: a prepared stream has no slot_state (prepared without the key?)")
            self.slot_state = [p.slot_state for p in ps]
            self.slot_lookup = SlotLookup(
                [p.close_time for p in ps], self.slot_state, [p.bar_seconds for p in ps], self.slot_layout
            )

        self.obs = cat([p.obs for p in ps], bool)
        self.close = cat([p.close_time for p in ps], np.int64)
        self.avail = cat([p.available for p in ps], np.int64)
        self.vol = cat([p.vol for p in ps], np.float32)
        self.bar_s = np.array([p.bar_seconds for p in ps], dtype=np.float64)
        self.bar_ns = np.round(self.bar_s * 1e9).astype(np.int64)
        self.close_s = [self.close[self.off[i]: self.off[i + 1]] for i in range(S)]
        self.avail_s = [self.avail[self.off[i]: self.off[i + 1]] for i in range(S)]

        # Store per-stream prefix sums as views into single contiguous buffers:
        # avoids per-stream concatenate copies and makes cn_flat() O(1) with zero extra memory.
        total_prefix = int(self.off[S]) + S
        self._cs_all = np.empty(total_prefix, dtype=np.float64)
        self._cq_all = np.empty(total_prefix, dtype=np.float64)
        self._cn_all = np.empty(total_prefix, dtype=np.int64)
        self._cn_base = self.off[:S] + np.arange(S, dtype=np.int64)
        L = int(lens[0]) if S else 0
        if (
            S
            and L > 0
            and bool((lens == L).all())
            and (bool(prepared._cache.get(SNAPSHOT_KEY)) or S * L <= _PREFIX_VECTOR_MAX_ELEMS)
        ):
            # Uniform-length fast path (including FeatureState snapshots): one row-wise cumsum over [S, L]
            # produces bit-identical results to per-stream 1-D cumsum.
            obs_2d = self.obs.reshape(S, L)
            x0 = self.X[:, 0].astype(np.float64).reshape(S, L) * obs_2d
            cs = self._cs_all.reshape(S, L + 1)
            cq = self._cq_all.reshape(S, L + 1)
            cn = self._cn_all.reshape(S, L + 1)
            cs[:, 0] = 0.0
            cq[:, 0] = 0.0
            cn[:, 0] = 0
            np.cumsum(x0, axis=1, out=cs[:, 1:])
            np.cumsum(x0 * x0, axis=1, out=cq[:, 1:])
            np.cumsum(obs_2d, axis=1, dtype=np.int64, out=cn[:, 1:])
            self.cs_s, self.cq_s, self.cn_s = list(cs), list(cq), list(cn)
        else:
            self.cs_s, self.cq_s, self.cn_s = [], [], []
            for i, p in enumerate(ps):
                b0 = int(self._cn_base[i])
                b1 = b0 + int(lens[i]) + 1
                cs = self._cs_all[b0:b1]
                cq = self._cq_all[b0:b1]
                cn = self._cn_all[b0:b1]
                cs[0] = 0.0
                cq[0] = 0.0
                cn[0] = 0
                if lens[i] > 0:
                    x0 = p.X[:, 0].astype(np.float64) * p.obs
                    np.cumsum(x0, out=cs[1:])
                    np.cumsum(x0 * x0, out=cq[1:])
                    np.cumsum(p.obs, dtype=np.int64, out=cn[1:])
                self.cs_s.append(cs)
                self.cq_s.append(cq)
                self.cn_s.append(cn)

        self.inst = [split_stream_id(s)[0] for s in self.sids]
        econ = [prepared.meta.economic_id(i) for i in self.inst]
        codes = {e: n for n, e in enumerate(sorted(set(econ)))}
        self.econ_code = np.array([codes[e] for e in econ], dtype=np.int64)
        self._vrb: dict[int, np.ndarray] = {}
        self._vrb_s: dict[int, dict[int, np.ndarray]] = {}
        self._sid_hash: np.ndarray | None = None

    def sid_hash(self) -> np.ndarray:
        """``u64[S]``: :func:`stream_hash` of every stream id, in flat order (built on first use: only the context cap
        reads it)."""
        if self._sid_hash is None:
            self._sid_hash = np.array([stream_hash(s) for s in self.sids], dtype=np.uint64)
        return self._sid_hash

    def cn_flat(self) -> tuple[np.ndarray, np.ndarray]:
        """``(cn, base)``: the per-stream observed-bar prefix counts ``cn_s`` concatenated, and the position of each
        stream's first entry (stream ``i`` holds ``len_i + 1`` entries), so ``cn[base[i] + p] == cn_s[i][p]``."""
        return self._cn_all, self._cn_base

    def _compute_vr_stream(self, s: int, window: int) -> np.ndarray:
        a, b = int(self.off[s]), int(self.off[s + 1])
        K = b - a
        if K == 0:
            return np.empty(0, dtype=np.int8)
        ob = self.obs[a:b]
        v = np.where(ob, self.X[a:b, 8], np.nan).astype(np.float32)
        pad = np.concatenate([np.full(window - 1, np.nan, dtype=np.float32), v])
        win = sliding_window_view(pad, window)
        res = np.empty(K, dtype=np.int8)
        step = max(1, min(4096, _CHUNK_BYTES // max(window * 4, 1)))
        for c0 in range(0, K, step):
            c1 = min(c0 + step, K)
            w = win[c0:c1]
            vv = v[c0:c1, None]
            less = (w < vv).sum(1)
            eq = (w == vv).sum(1)
            n = np.isfinite(w).sum(1)
            frac = (less + 0.5 * eq) / np.maximum(n, 1)
            bk = np.minimum((3.0 * frac).astype(np.int64), 2).astype(np.int8)
            res[c0:c1] = np.where(ob[c0:c1], bk, _I8_NEG1)
        return res

    def vr_bucket_stream(self, s: int, window: int) -> np.ndarray:
        """Per-stream causal 3-bucket rank of vol_ratio (feature 8), lazily cached per ``(stream, window)``."""
        full = self._vrb.get(window)
        if full is not None:
            return full[int(self.off[s]): int(self.off[s + 1])]
        cache = self._vrb_s.setdefault(window, {})
        res = cache.get(s)
        if res is None:
            res = cache[s] = self._compute_vr_stream(s, window)
        return res

    def vr_bucket(self, window: int) -> np.ndarray:
        """Causal 3-bucket rank of vol_ratio (feature 8) within the target's own trailing ``window`` observed
        bars (inclusive); -1 where the bar is not observed.  Depends only on bars <= k."""
        out = self._vrb.get(window)
        if out is not None:
            return out
        out = np.full(self.obs.shape[0], -1, dtype=np.int8)
        cache = self._vrb_s.get(window)
        for s in range(len(self.sids)):
            a, b = int(self.off[s]), int(self.off[s + 1])
            if b > a:
                out[a:b] = cache[s] if (cache is not None and s in cache) else self._compute_vr_stream(s, window)
        self._vrb[window] = out
        self._vrb_s.pop(window, None)
        return out


class _PanelCtx:
    def __init__(self, fl: _Flat, ctx_streams: Sequence[str], target_bar_s: float):
        sids = sorted(set(ctx_streams))
        for s in sids:
            if s not in fl.sidx:
                raise ValueError(f"context stream {s!r} is not in the prepared data")
        self.sids = sids
        self.col_of = {s: i for i, s in enumerate(sids)}
        self.n = len(sids)
        self.sidx = np.array([fl.sidx[s] for s in sids], dtype=np.int64)
        # A cutoff-empty peer keeps its column with masked gathers from a safe index.
        self.off = np.where(fl.lens[self.sidx] > 0, fl.off[self.sidx], 0)
        self.bar_s = fl.bar_s[self.sidx] if self.n else np.zeros(0)
        self.inst = [fl.inst[i] for i in self.sidx]
        self.econ_code = fl.econ_code[self.sidx] if self.n else np.zeros(0, dtype=np.int64)
        self.ctx_bar = (np.log(self.bar_s / target_bar_s)).astype(np.float32) if self.n else np.zeros(0, np.float32)
        self._peer_cols_cache: dict[tuple, np.ndarray] = {}


def _get_flat(prepared: Prepared) -> _Flat:
    fl = prepared._cache.get("flat")
    if fl is None:
        fl = prepared._cache["flat"] = _Flat(prepared)
    return fl


def _get_panel_ctx(prepared: Prepared, fl: _Flat, panel: PanelSpec) -> _PanelCtx:
    key = ("panel", tuple(sorted(set(panel.context_streams))), float(panel.bar_seconds))
    pc = prepared._cache.get(key)
    if pc is None:
        pc = prepared._cache[key] = _PanelCtx(fl, panel.context_streams, float(panel.bar_seconds))
    return pc


# --------------------------------------------------------------------------- anchors / queries
def anchors(
    prepared: Prepared,
    panel: PanelSpec,
    start_ns: int,
    end_ns: int,
    *,
    stride: int = 1,
    mode: str = "target_close",
    event_max: int = 2,
    offsets: Mapping[str, int] | None = None,
    visible_only: bool = False,
):
    """(target_sid, k, asof) for every observed target bar with ``start <= available[k] < end``; asof = available[k].

    ``stride`` keeps every ``stride``-th eligible bar of each stream, starting at the stream's ``offsets[sid]`` (default 0
    = the first eligible bar; ``offsets=None`` is exactly the earlier ``[::stride]``).  ``offsets`` is the rotating phase
    of the training anchors (``train.anchor_phase="rotate"``; func:`rotate_offsets`); every
    offset must lie in ``[0, stride)``.

    ``mode="event"`` (``data.anchor_mode``) ADDS event-time anchors: for the same target bars
    ``k``, up to ``event_max`` further as-of times strictly inside ``(available[k], available[k+1])`` (the last bar of a
    stream: ``(available[k], available[k] + bar)``) and ``< end``, taken from the availability times of the panel's OTHER
    context streams -- the moments at which new cross information arrives while the target's last bar is still ``k``.
    The picks are deterministic (evenly spaced over the candidate times, always including the latest one), so training,
    selection and evaluation see the same anchor set.  A panel whose streams publish simultaneously has no such times and
    the result equals ``mode="target_close"`` exactly.

    ``mode="event_causal"`` keeps the first distinct peer publications as they arrive. Later arrivals cannot
    move an earlier decision. A still-open bar ends at the query cutoff. An economically identical context
    cannot trigger a decision by itself if the panel excludes it from the network input.

    Cost of the event times: ONE sorted array of the distinct availability times of all context streams
    (:func:`_event_times`) serves every target; a target that is itself a context is handled by counting, never by
    building its own array -- the times that no OTHER stream has are removed from the ranks by two ``searchsorted`` calls
    on the target's own times.  ``O(total bars * log)`` time and memory for the whole call, instead of one union of all
    other streams per target (``O(N^2 K)``); the list returned is the same list, item by item.

    ``visible_only`` (default False = the list above, unchanged): a bar is eligible only if it is the LAST bar visible
    at its own availability, i.e. no later bar of the stream became available at the same instant.  Several bars that
    are published together (a backfill after an outage, a feed that releases late bars in one batch) share one
    ``available``; at that as-of only the last of them is the stream's bar ``k``, and :func:`build_batch` refuses an
    anchor ``(k, available[k])`` whose ``k`` is not (``k is not the last bar visible at asof``).  With
    ``visible_only=True`` such bars are not anchors (the eligibility is decided before the stride; on a stream without
    such ties the list is the same list)."""
    sids, sidx, ks, asof = anchor_columns(
        prepared, panel, start_ns, end_ns, stride=stride, mode=mode,
        event_max=event_max, offsets=offsets, visible_only=visible_only,
    )
    names = [sids[i] for i in sidx.tolist()]
    return list(zip(names, ks.tolist(), asof.tolist()))


def anchor_columns(
    prepared: Prepared,
    panel: PanelSpec,
    start_ns: int,
    end_ns: int,
    *,
    stride: int = 1,
    mode: str = "target_close",
    event_max: int = 2,
    offsets: Mapping[str, int] | None = None,
    visible_only: bool = False,
) -> tuple[list, np.ndarray, np.ndarray, np.ndarray]:
    """:func:`anchors` as columns ``(sids, sidx i32[N], k i64[N], asof i64[N])`` -- ``sids`` the sorted target stream
    ids, anchor ``j`` = ``(sids[sidx[j]], k[j], asof[j])`` -- the same anchors in the same order, with no Python object
    per anchor (24 bytes each instead of ~140 for a tuple): what a trainer that holds 10^7 - 10^8 anchors keeps."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if mode not in ANCHOR_MODES:
        raise ValueError(f"anchor mode must be one of {ANCHOR_MODES}, got {mode!r}")
    if event_max < 1:
        raise ValueError("event_max must be >= 1")
    if offsets is not None and any(not (0 <= int(o) < stride) for o in offsets.values()):
        raise ValueError(f"anchor offsets must lie in [0, stride={stride})")
    start_i, end_i = int(start_ns), int(end_ns)
    p_s, p_k, p_a = [], [], []                   # per piece: the stream index, bars and as-of times, in list order
    ctx_set = set(panel.context_streams)
    masked_groups: dict = {}
    removed: dict = {}
    if mode == "event_causal" and panel.exclude_same_economic_id:
        for ctx in sorted(ctx_set.intersection(prepared.streams)):
            key = prepared.meta.economic_id(split_stream_id(ctx)[0])
            masked_groups.setdefault(key, []).append(ctx)
    ev = None                                # (times, n_streams) of the context universe, built on first use
    t_sids = sorted(set(panel.target_streams))
    for j, sid in enumerate(t_sids):
        if sid not in prepared.streams:
            raise ValueError(f"target stream {sid!r} is not in the prepared data")
        ps = prepared.streams[sid]
        if abs(ps.bar_seconds - panel.bar_seconds) > 1e-9:
            raise ValueError(f"{sid}: bar_seconds {ps.bar_seconds} != panel bar_seconds {panel.bar_seconds}")
        off = 0 if offsets is None else int(offsets.get(sid, 0))
        elig = ps.obs & (ps.available >= start_i) & (ps.available < end_i)
        if visible_only or mode == "event_causal":
            elig = elig & last_visible_mask(ps.available)
        sel = np.flatnonzero(elig)[off::stride]
        if sel.size == 0:
            continue
        a_sel = ps.available[sel]
        p_s.append(np.full(sel.shape[0], j, dtype=np.int32))
        p_k.append(sel.astype(np.int64))
        p_a.append(np.asarray(a_sel, dtype=np.int64))
        if mode != "target_close":
            if ev is None:
                ev = _event_times_window(prepared, panel, start_i, end_i)
            times, n_src = ev
            # the candidate times of this target = the availability times of the OTHER context streams = ``times`` without
            # the times that only the target itself has (``own``; empty when the target is not a context stream)
            own = np.zeros(0, dtype=np.int64)
            if masked_groups and times.size:
                key = prepared.meta.economic_id(split_stream_id(sid)[0])
                if key in masked_groups:
                    if key not in removed:
                        u, counts = _stream_event_times(prepared, masked_groups[key], start_i, end_i)
                        removed[key] = u[n_src[np.searchsorted(times, u)] == counts]
                    own = removed[key]
            elif sid in ctx_set and times.size:
                av = ps.available
                i0 = int(np.searchsorted(av, start_i, side="right"))
                i1 = int(np.searchsorted(av, end_i, side="left"))
                if i1 > i0:
                    u = _unique_sorted_i64(av[i0:i1])
                    own = u[n_src[np.searchsorted(times, u)] == 1]
            if times.size == own.size:       # no other context stream
                continue
            bar_ns = int(round(float(ps.bar_seconds) * 1e9))
            K = ps.available.shape[0]
            nxt = ps.available[np.minimum(sel + 1, K - 1)]
            if sel[-1] == K - 1:
                nxt[-1] = end_i if mode == "event_causal" else min(int(a_sel[-1]) + bar_ns, end_i)
            hi_t = np.minimum(nxt, end_i)
            # ranks among the candidate times: (count in ``times``) - (count among the removed ``own`` times)
            lo = np.searchsorted(times, a_sel, side="right") - np.searchsorted(own, a_sel, side="right")
            hi = np.searchsorted(times, hi_t, side="left") - np.searchsorted(own, hi_t, side="left")
            cnt = hi - lo
            has = cnt > 0
            if not has.any():
                continue
            kk, a, c = sel[has], lo[has], cnt[has]
            m = np.minimum(int(event_max), c)
            i = np.arange(1, int(m.max()) + 1, dtype=np.int64)[None, :]
            picks = (
                a[:, None] + i - 1
                if mode == "event_causal"
                else a[:, None] + (i * c[:, None]) // m[:, None] - 1
            )
            use = i <= m[:, None]
            use[:, 1:] &= picks[:, 1:] != picks[:, :-1]                                  # distinct picks of a bar, ascending
            r = picks[use]                                                               # bar by bar (row-major order)
            if own.size:                     # rank among the candidates -> index into ``times``: skip the removed times
                gone = np.searchsorted(times, own)                                       # their (ascending) positions
                r = r + np.searchsorted(gone - np.arange(gone.size, dtype=np.int64), r, side="right")
            ek = np.repeat(kk, use.sum(1))
            p_s.append(np.full(ek.shape[0], j, dtype=np.int32))
            p_k.append(ek.astype(np.int64))
            p_a.append(np.asarray(times[r], dtype=np.int64))
    if not p_s:
        return t_sids, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if len(p_s) == 1:
        s, k, a = p_s[0], p_k[0], p_a[0]
        if a.size <= 1 or bool((a[1:] >= a[:-1]).all()):
            return t_sids, s, k, a
    else:
        s, k, a = np.concatenate(p_s), np.concatenate(p_k), np.concatenate(p_a)
    # ``np.lexsort`` is guaranteed stable in NumPy: ties preserve original piece order without allocating an index key.
    order = np.lexsort((s, a))
    return t_sids, s[order], k[order], a[order]


def last_visible_mask(available: np.ndarray) -> np.ndarray:
    """``bool[K]``: bar ``k`` is the last bar visible at ``available[k]`` (no later bar shares its availability; the last
    bar always is).  :func:`anchors` with ``visible_only`` keeps only such bars."""
    av = np.asarray(available)
    out = np.ones(av.shape[0], dtype=bool)
    if av.shape[0] > 1:
        out[:-1] = av[1:] > av[:-1]
    return out


def _unique_sorted_i64(a: np.ndarray) -> np.ndarray:
    """Distinct ascending int64 values in O(n) when ``a`` is already non-decreasing (fallback ``np.unique`` otherwise)."""
    a = np.asarray(a, dtype=np.int64)
    if a.size <= 1:
        return a.copy()
    if (a[1:] < a[:-1]).any():
        return np.unique(a)
    m = np.empty(a.size, dtype=bool)
    m[0] = True
    m[1:] = a[1:] != a[:-1]
    return a[m]


def _event_times(prepared: Prepared, panel: PanelSpec) -> tuple[np.ndarray, np.ndarray]:
    """``(times i64[T], n_streams i64[T])``: the distinct availability times of the panel's context streams that are in the
    prepared data (ascending), and the number of those streams that have a bar available at each time.  One array for the
    whole panel: ``O(total context bars)`` memory."""
    parts = [
        _unique_sorted_i64(prepared.streams[c].available)
        for c in sorted(set(panel.context_streams))
        if c in prepared.streams
    ]
    if not parts:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if len(parts) == 1:
        return parts[0], np.ones(parts[0].shape[0], dtype=np.int64)
    return np.unique(np.concatenate(parts), return_counts=True)


def _event_times_window(prepared: Prepared, panel: PanelSpec, start_ns: int, end_ns: int) -> tuple[np.ndarray, np.ndarray]:
    """Distinct availability times and stream counts strictly inside ``(start_ns, end_ns)`` (exact slice for ``anchor_columns``)."""
    if end_ns <= start_ns:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    ctx_sids = tuple(c for c in sorted(set(panel.context_streams)) if c in prepared.streams)
    return _stream_event_times(prepared, ctx_sids, start_ns, end_ns)


def _stream_event_times(prepared: Prepared, ctx_sids, start_ns: int, end_ns: int) -> tuple[np.ndarray, np.ndarray]:
    """Count each contributing stream once per publication instant."""
    parts = []
    for c in ctx_sids:
        av = prepared.streams[c].available
        i0 = int(np.searchsorted(av, start_ns, side="right"))
        i1 = int(np.searchsorted(av, end_ns, side="left"))
        if i1 > i0:
            parts.append(_unique_sorted_i64(av[i0:i1]))
    if not parts:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if len(parts) == 1:
        return parts[0], np.ones(parts[0].shape[0], dtype=np.int64)
    return np.unique(np.concatenate(parts), return_counts=True)


def anchors_for(
    prepared: Prepared,
    panel: PanelSpec,
    start_ns: int,
    end_ns: int,
    cfg: "DataConfig",
    *,
    stride: int | None = None,
    offsets: Mapping[str, int] | None = None,
    visible_only: bool = False,
):
    """:func:`anchors` with the anchor policy of ``cfg`` (``data.anchor_mode`` / ``data.event_anchor_max``)."""
    return anchors(
        prepared, panel, start_ns, end_ns, stride=int(cfg.row_stride if stride is None else stride),
        mode=cfg.anchor_mode, event_max=int(cfg.event_anchor_max), offsets=offsets, visible_only=visible_only,
    )


def rotate_sync_offsets(stream_ids: Sequence[str], epoch: int, stride: int) -> dict[str, int]:
    """Synchronized training phases: same eligible-bar offset for each market stream.

    Unlike ``rotate_offsets`` (which intentionally staggers assets with CRC32),
    this preserves same-time rank training pairs when the source histories are
    aligned.  Every epoch visits a distinct past bar phase, with no added future
    information.  It is opt-in; existing checkpoints never use it implicitly.
    """
    s = int(stride)
    if s < 1:
        raise ValueError("stride must be >= 1")
    phase = int(epoch) % s
    return {str(sid): phase for sid in sorted(set(stream_ids))}


def rotate_offsets(stream_ids: Sequence[str], epoch: int, stride: int) -> dict[str, int]:
    """Per-stream stride offsets of epoch ``epoch`` under ``train.anchor_phase="rotate"``:
    ``(epoch + crc32(stream_id)) % stride``.  A pure function of its arguments (resume reproduces it); over ``stride``
    consecutive epochs every stream takes every offset once, so every eligible bar is a training anchor exactly once.  The
    crc32 term spreads the streams over different phases, so the anchors of one epoch do not all sit on the same dates."""
    s = int(stride)
    if s < 1:
        raise ValueError("stride must be >= 1")
    return {sid: (int(epoch) + zlib.crc32(str(sid).encode("utf-8"))) % s for sid in sorted(set(stream_ids))}


def dedupe_bar_anchors(items: Sequence[tuple]) -> list[tuple]:
    """One anchor per ``(target_sid, k)`` (``train.dedupe_bars``): the one with the earliest
    as-of -- the close anchor ``asof = available[k]`` when it is in the list (every event anchor of bar ``k`` lies strictly
    after it), else the earliest event anchor.  The order of the kept items is their order in ``items``."""
    first: dict[tuple, tuple[int, int]] = {}
    for i, (sid, k, asof) in enumerate(items):
        key = (sid, int(k))
        asof_i = int(asof)
        prev = first.get(key)
        if prev is None or asof_i < prev[1]:
            first[key] = (i, asof_i)
    return [items[i] for i in sorted(pos for pos, _ in first.values())]


def eval_queries(cfg: DataConfig) -> tuple[np.ndarray, np.ndarray]:
    d = np.array([a for a, _ in cfg.eval_dh], dtype=np.int64)
    h = np.array([b for _, b in cfg.eval_dh], dtype=np.int64)
    return d, h


def sample_queries(cfg: DataConfig, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The ``(d, h)`` queries of one training step: ``len(delays) * horizons_per_step`` of them, as ``(d i64[Q], h i64[Q])``.

    ``data.horizon_sampling="loguniform"`` (default, the earlier contract; the generator is consumed exactly as before): per
    delay, ``horizons_per_step`` log-uniform integer horizons in ``[horizon_min, horizon_max]``.

    ``"grid_mix"``: of the ``n = horizons_per_step`` slots of every delay, ``ceil(n / 2)`` are
    given to the run's evaluation grid and the remaining ``floor(n / 2)`` are drawn as above.  The grid slots (all delays
    together: ``G = len(delays) * ceil(n / 2)``) are filled with cells ``(d, h)`` of ``data.eval_dh`` -- delay and horizon
    taken together -- uniformly and without replacement within the step: every distinct cell ``G // C`` times plus
    ``G % C`` further distinct cells chosen at random (so with ``G >= C`` every evaluation cell is trained in every step, and
    each cell has the same expected count).  Output order: the log-uniform slots (delay by delay, as before), then the
    grid slots.  Every query lies in ``delays x [horizon_min, horizon_max]`` (``DataConfig`` refuses ``grid_mix`` when an
    evaluation cell does not).  As before, two slots of a step may hold the same ``(d, h)``.

    ``"stratified"`` (not measured): the same log-uniform law with lower within-step variance.
    The log range ``[log horizon_min, log(horizon_max + 1))`` is cut into ``n`` strata of equal width; per delay, slot
    ``j`` draws ``u`` uniformly in stratum ``(j + rho) mod n`` (``rho`` = the step's rotation, drawn once per step and
    shared by the delays), then ``h = clip(floor(exp(u)))`` as above.  Pooled over the slots of a step, ``u`` is exactly
    uniform on the whole range, so every slot's marginal law over steps, and the expected count of every ``(d, h)``, are
    the ``"loguniform"`` ones; each step holds one horizon of every stratum per delay (long horizons are trained in every
    step).  The rotation only moves which slot holds which stratum.  The generator draws ``1 + len(delays) * n``
    numbers per step (``"loguniform"``: ``len(delays) * n``), so the stream after the step is not the loguniform one."""
    if not cfg.delays:
        raise ValueError("data.delays must be non-empty for sample_queries")
    n_free = int(cfg.horizons_per_step)
    n_grid = 0
    if cfg.horizon_sampling == "grid_mix":
        n_grid = (n_free + 1) // 2
        n_free -= n_grid
    ds, hs = [], []
    lo, hi = np.log(cfg.horizon_min), np.log(cfg.horizon_max + 1)
    if cfg.horizon_sampling == "stratified":
        rot = int(rng.integers(n_free))
        strata = (np.arange(n_free, dtype=np.int64) + rot) % n_free
        width = (hi - lo) / n_free
        for dly in cfg.delays:
            u = lo + (strata + rng.uniform(0.0, 1.0, size=n_free)) * width
            ds.append(np.full(n_free, dly, dtype=np.int64))
            hs.append(np.clip(np.floor(np.exp(u)).astype(np.int64), cfg.horizon_min, cfg.horizon_max))
        return np.concatenate(ds), np.concatenate(hs)
    for dly in cfg.delays:
        u = rng.uniform(lo, hi, size=n_free)
        hh = np.clip(np.floor(np.exp(u)).astype(np.int64), cfg.horizon_min, cfg.horizon_max)
        ds.append(np.full(n_free, dly, dtype=np.int64))
        hs.append(hh)
    if n_grid:
        cells = np.array(list(dict.fromkeys((int(a), int(b)) for a, b in cfg.eval_dh)), dtype=np.int64)
        reps, rem = divmod(n_grid * len(cfg.delays), cells.shape[0])
        idx = np.tile(np.arange(cells.shape[0], dtype=np.int64), reps)
        if rem:
            idx = np.concatenate([idx, rng.permutation(cells.shape[0])[:rem]])
        ds.append(cells[idx, 0])
        hs.append(cells[idx, 1])
    return np.concatenate(ds), np.concatenate(hs)


# --------------------------------------------------------------------------- core blocks
def _n_vis(fl: _Flat, pc: _PanelCtx, asof_c: np.ndarray) -> np.ndarray:
    out = np.empty((asof_c.shape[0], pc.n), dtype=np.int64)
    for j in range(pc.n):
        out[:, j] = np.searchsorted(fl.avail_s[pc.sidx[j]], asof_c, side="right")
    return out


def _dedup_timestamps(asof_c: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Return ``(unique_asof, inverse_idx)`` when repeated timestamps make deduplication worthwhile."""
    B = asof_c.shape[0]
    if B >= 16 and width >= 32:
        ua, ia = np.unique(asof_c, return_inverse=True)
        if ua.size * 2 <= B:
            return ua, ia
    return None, None


def _n_vis_dedup(fl: _Flat, pc: _PanelCtx, asof_c: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Compute visible bar counts, reusing unique timestamps when ``asof_c`` has duplicates."""
    ua, ia = _dedup_timestamps(asof_c, pc.n)
    if ua is not None:
        n_vis_u = _n_vis(fl, pc, ua)
        return n_vis_u[ia], ua, ia, n_vis_u
    return _n_vis(fl, pc, asof_c), None, None, None


def _obs_count(fl: _Flat, pc: _PanelCtx, n_vis: np.ndarray, Lc: int) -> np.ndarray:
    """Observed bars among the last ``Lc`` visible bars of every context, ``[B,Nc]`` int64, from the prefix counts: the
    same integers as the sum of the gathered observation window (``obs[max(n_vis - Lc, 0): n_vis]``), without the gather."""
    if pc.n == 0:
        return np.zeros(n_vis.shape, dtype=np.int64)
    cn, base = fl.cn_flat()
    b = base[pc.sidx][None, :]
    return cn[b + n_vis] - cn[b + np.maximum(n_vis - Lc, 0)]


def _valid_frac_bucket(fl: _Flat, pc: _PanelCtx, cfg: DataConfig, asof_c: np.ndarray, excl: np.ndarray) -> np.ndarray:
    """Bucket (0..2) of the fraction of eligible context streams that are valid at ``asof_c``."""
    Lc = cfg.context_lookback
    nv, _, ia, nv_u = _n_vis_dedup(fl, pc, asof_c)
    cnt = _obs_count(fl, pc, nv_u, Lc)[ia] if nv_u is not None else _obs_count(fl, pc, nv, Lc)
    valid = (cnt >= cfg.min_observed) & ~excl
    elig = (~excl).sum(1)
    frac = valid.sum(1) / np.maximum(elig, 1)
    return np.minimum((3.0 * frac).astype(np.int64), 2)


def _assemble_q_2d(fl: _Flat, q0: np.ndarray, asof: np.ndarray, gk: np.ndarray) -> np.ndarray:
    """Assemble ``tgt_q`` in a single allocation, preserving exact column order and dtype."""
    extra = (4 if fl.seasonality else 0) + fl._q_state_width
    if extra == 0:
        return q0
    w0 = q0.shape[1]
    out = np.empty((q0.shape[0], w0 + extra), dtype=q0.dtype)
    out[:, :w0] = q0
    col = w0
    if fl.seasonality:
        out[:, col:col + 4] = season_scalars(asof)
        col += 4
    for st in fl._q_states:
        w = st.shape[1]
        out[:, col:col + w] = st[gk]
        col += w
    return out


def _assemble_q_3d(
    fl: _Flat,
    q0: np.ndarray,
    asof: np.ndarray,
    gl: np.ndarray,
    obs_gl: np.ndarray | None,
) -> np.ndarray:
    """Assemble ``ctx_q`` in a single allocation, masking optional per-bar states on unobserved bars."""
    extra = (4 if fl.seasonality else 0) + fl._q_state_width
    if extra == 0:
        return q0
    B, Nc, w0 = q0.shape
    out = np.empty((B, Nc, w0 + extra), dtype=q0.dtype)
    out[:, :, :w0] = q0
    col = w0
    if fl.seasonality:
        out[:, :, col:col + 4] = season_scalars(asof)[:, None, :]
        col += 4
    if fl._q_states:
        state_col0 = col
        for st in fl._q_states:
            w = st.shape[1]
            out[:, :, col:col + w] = st[gl]
            col += w
        if obs_gl is not None:
            out[~obs_gl, state_col0:] = _F32_ZERO
    return out


class _CtxSelection:
    """The capped context set of a batch (``data.context_max``; module docstring "Context cap"): per row the columns of
    its ``M`` slots and what :func:`_ctx_block` needs of them.

    ``cols i64[B, M]`` (column in the panel's context order; 0 where the slot is empty), ``has bool[B, M]`` (the slot holds
    a context), ``n_vis`` / ``cnt i64[B, M]`` (visible bars of the slot's stream at the context as-of; observed bars among
    its last ``Lc`` visible ones), ``excl bool[B, M]`` (the batch's ``econ_excl``: True on empty slots), ``n_cand i64[B]``
    (eligible contexts of the row before the cap)."""

    def __init__(self, cols, has, n_vis, cnt, n_cand):
        self.cols, self.has, self.n_vis, self.cnt, self.n_cand = cols, has, n_vis, cnt, n_cand
        self.excl = ~has
        self.m = int(cols.shape[1])
        self._groups = None

    def groups(self) -> list:
        """``[(column, rows i64[n], slots i64[n]), ...]``: for every context column that fills at least one slot, the
        (row, slot) pairs it fills -- the per-stream work lists of the pair / category gathers."""
        if self._groups is None:
            pos = np.flatnonzero(self.has.ravel())
            if pos.size == 0:
                self._groups = []
            else:
                col = self.cols.ravel()[pos]
                o = np.argsort(col, kind="stable")
                pos, col = pos[o], col[o]
                cuts = np.concatenate([[0], np.flatnonzero(np.diff(col)) + 1, [pos.size]]).tolist()
                self._groups = [
                    (int(col[a]), pos[a:b] // self.m, pos[a:b] % self.m)
                    for a, b in zip(cuts[:-1], cuts[1:])
                    if b > a
                ]
        return self._groups


def stream_hash(sid: str) -> int:
    """The first 8 bytes (little endian) of ``sha256(stream id)`` as an unsigned 64-bit integer: a fixed, process- and
    platform-independent number per stream."""
    return int.from_bytes(hashlib.sha256(str(sid).encode("utf-8")).digest()[:8], "little")


def pair_hash(h_target: np.ndarray, h_context: np.ndarray) -> np.ndarray:
    """``u64`` hash of (target, context) pairs from their :func:`stream_hash` values (broadcast): the splitmix64 finaliser
    of ``h_target * 0x9E3779B97F4A7C15 + h_context`` (arithmetic modulo 2**64).  Not symmetric in its arguments, so the
    order of the contexts differs from target to target."""
    with np.errstate(over="ignore"):
        x = np.asarray(h_target, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.asarray(h_context, dtype=np.uint64)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def context_rank_keys(
    fl: _Flat,
    pc: _PanelCtx,
    meta,
    tsi: np.ndarray,
    tgt_cat: np.ndarray,
    asof_c: np.ndarray,
) -> np.ndarray:
    """``u64[B, Nc]`` sort keys of the context cap (smaller = kept first; module docstring "Context cap"): bits 63-62 = 2 *
    (calendar differs) + (asset class differs), bit 61 = 0, then the leading bits of :func:`pair_hash`, the low
    ``ceil(log2(Nc))`` bits = the context's column (sorted stream id), so the keys of a row are distinct and every one is
    smaller than ``2**64 - 1``.  The category codes are the as-of codes at the context as-of ``asof_c`` (code 0 = UNKNOWN
    matches nothing); the target's are ``tgt_cat``."""
    B, Nc = tsi.shape[0], pc.n
    if B == 0 or Nc == 0:
        return np.empty((B, Nc), dtype=np.uint64)
    t_cal = tgt_cat[:, CAP_CALENDAR_COL]
    t_cls = tgt_cat[:, CAP_CLASS_COL]
    t_cal_pos = t_cal > 0
    t_cls_pos = t_cls > 0
    tier = np.empty((B, Nc), dtype=np.uint64)
    ua, ia = _dedup_timestamps(asof_c, Nc)
    t_lookup = ua if ua is not None else asof_c
    # Chunk instruments to keep temporary [T, chunk, N_CAT] code buffers bounded (~8 MiB) while cutting Python call overhead.
    chunk = max(1, min(256, _CHUNK_BYTES // max(t_lookup.shape[0] * N_CAT * 8, 1)))
    for j0 in range(0, Nc, chunk):
        j1 = min(j0 + chunk, Nc)
        codes = meta.category_codes_grid(pc.inst[j0:j1], t_lookup)
        if ia is not None:
            c_cal = codes[ia, :, CAP_CALENDAR_COL]
            c_cls = codes[ia, :, CAP_CLASS_COL]
        else:
            c_cal = codes[:, :, CAP_CALENDAR_COL]
            c_cls = codes[:, :, CAP_CLASS_COL]
        other_cal = ~((c_cal == t_cal[:, None]) & t_cal_pos[:, None])
        other_cls = ~((c_cls == t_cls[:, None]) & t_cls_pos[:, None])
        tier[:, j0:j1] = (other_cal.astype(np.uint64) << np.uint64(1)) | other_cls.astype(np.uint64)
    sh = fl.sid_hash()
    nb = np.uint64(max(1, int(Nc - 1).bit_length()))
    mix = (pair_hash(sh[tsi][:, None], sh[pc.sidx][None, :]) >> np.uint64(3)) >> nb << nb
    return (tier << np.uint64(62)) | mix | np.arange(Nc, dtype=np.uint64)[None, :]


def _select_contexts(fl: _Flat, pc: _PanelCtx, meta, tsi, tgt_cat, asof_c, excl, cfg: DataConfig) -> _CtxSelection:
    """The ``M = data.context_max`` slots of every row (module docstring "Context cap").  ``excl bool[B, Nc]`` is the
    static exclusion of the full universe; eligibility is the validity rule of :func:`_ctx_block` (prefix counts)."""
    B, M = tsi.shape[0], int(cfg.context_max)
    if B == 0:
        return _CtxSelection(
            np.empty((0, M), dtype=np.int64),
            np.empty((0, M), dtype=bool),
            np.empty((0, M), dtype=np.int64),
            np.empty((0, M), dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )
    n_vis, _, ia, n_vis_u = _n_vis_dedup(fl, pc, asof_c)
    cnt = _obs_count(fl, pc, n_vis_u, cfg.context_lookback)[ia] if n_vis_u is not None else _obs_count(fl, pc, n_vis, cfg.context_lookback)
    cand = (cnt >= cfg.min_observed) & ~excl
    key = context_rank_keys(fl, pc, meta, tsi, tgt_cat, asof_c)
    key[~cand] = np.iinfo(np.uint64).max     # after every candidate (bit 61 of a candidate's key is 0)
    part = np.argpartition(key, M - 1, axis=1)[:, :M]                    # the M smallest keys of each row, unordered
    order = np.argsort(np.take_along_axis(key, part, axis=1), axis=1, kind="stable")
    cols = np.take_along_axis(part, order, axis=1)
    has = np.take_along_axis(cand, cols, axis=1)
    cols = np.where(has, cols, 0)
    return _CtxSelection(
        cols, has, np.take_along_axis(n_vis, cols, axis=1), np.take_along_axis(cnt, cols, axis=1), cand.sum(1),
    )


def _dense_pair_prefixes(
    fl: _Flat,
    pc: _PanelCtx,
    a_time: np.ndarray,
    n_vis: np.ndarray,
    valid: np.ndarray,
    good_anchor: np.ndarray,
    pair_z: np.ndarray | None,
    pair_obs: np.ndarray | None,
    fresh_z: np.ndarray | None,
    fresh_n: np.ndarray | None,
    fresh_sq: np.ndarray | None,
    want_fresh: bool,
) -> None:
    """Gather the same per-stream prefixes, then difference them in bounded blocks.

    Search each stream's own close times and clip to its as-of visibility before
    gathering. Prefix values and subtraction order are unchanged. The two large
    temporary arrays use at most 8 MiB per block (or one column if larger).
    """
    cols = np.flatnonzero(valid.any(axis=0))
    if cols.size == 0:
        return
    need_z = pair_z is not None or fresh_z is not None
    need_sq = fresh_sq is not None
    batch, width = a_time.shape
    # Targets with identical time grids, publication cutoffs and anchor
    # masks also have identical prefix differences. Self-exclusions vary
    # by target, so gather their union then restore each target's mask.
    if (batch >= 16 and cols.size >= 64 and width >= 65
            and n_vis.size <= 131072 and a_time.size <= 32768):
        keys = np.ascontiguousarray(np.column_stack((a_time, n_vis, good_anchor)), dtype=np.int64)
        _, ix, groups = np.unique(keys.view(f"V{keys.strides[0]}").ravel(),
                                  return_index=True, return_inverse=True)
        outputs = (pair_z, pair_obs, fresh_z, fresh_n, fresh_sq)
        row_bytes = sum(v[0].nbytes for v in outputs if v is not None)
        if len(ix) * 2 <= batch and len(ix) * row_bytes <= _CHUNK_BYTES:
            union = np.zeros((len(ix), valid.shape[1]), dtype=bool)
            np.logical_or.at(union, groups, valid)
            reduced = [None if v is None else np.zeros((len(ix), *v.shape[1:]), dtype=v.dtype)
                       for v in outputs]
            # The selected keys are unique, so this cannot recurse twice.
            _dense_pair_prefixes(fl, pc, a_time[ix], n_vis[ix], union, good_anchor[ix],
                                 *reduced, want_fresh)
            for out, block in zip(outputs, reduced):
                if out is not None:
                    np.take(block, groups, axis=0, out=out, mode="clip")
                    out[~valid] = 0
            return
    # A same-close cohort repeats most (often all) of its target grid.
    # Only share the search. The visibility cutoff is still row- and
    # peer-specific, including delayed publications and placebo horizons.
    inverse = None
    if batch >= 8 and width >= 16 and cols.size >= 32 and a_time.nbytes <= _CHUNK_BYTES // 8:
        ticks, indices = np.unique(a_time, return_inverse=True)
        if 2 * ticks.size <= a_time.size:
            inverse = indices.reshape(a_time.shape)
    chunk = max(1, min(32, _CHUNK_BYTES // max(batch * width * 16, 1)))
    for start in range(0, cols.size, chunk):
        jj = cols[start:start + chunk]
        count = jj.size
        z = np.empty((batch, count, width), dtype=np.float64) if need_z else None
        n = np.empty((batch, count, width), dtype=np.int64)
        tail_z = np.empty((batch, count), dtype=np.float64) if fresh_z is not None else None
        tail_n = np.empty((batch, count), dtype=np.int64) if want_fresh else None
        tail_sq = np.empty((batch, count), dtype=np.float64) if need_sq else None
        for col, j in enumerate(jj):
            s = pc.sidx[j]
            p = (np.searchsorted(fl.close_s[s], a_time, side="right") if inverse is None else
                 np.searchsorted(fl.close_s[s], ticks, side="right")[inverse])
            nv = n_vis[:, j]
            np.minimum(p, nv[:, None], out=p)
            cn = fl.cn_s[s]
            n[:, col, :] = cn[p]
            if need_z:
                cs = fl.cs_s[s]
                z[:, col, :] = cs[p]
                if tail_z is not None:
                    tail_z[:, col] = cs[nv]
            if tail_n is not None:
                tail_n[:, col] = cn[nv]
            if tail_sq is not None:
                cq = fl.cq_s[s]
                tail_sq[:, col] = cq[nv] - cq[p[:, -1]]
        po = (n[:, :, 1:] - n[:, :, :-1] > 0) & good_anchor[:, None, :] & valid[:, jj, None]
        if pair_z is not None:
            pair_z[:, jj, :] = np.where(po, z[:, :, 1:] - z[:, :, :-1], 0.0)
        if pair_obs is not None:
            pair_obs[:, jj, :] = po
        if want_fresh:
            fn = tail_n - n[:, :, -1]
            fo = (fn > 0) & valid[:, jj]
            if fresh_z is not None:
                fresh_z[:, jj] = np.where(fo, tail_z - z[:, :, -1], 0.0)
            if fresh_n is not None:
                fresh_n[:, jj] = np.where(fo, fn, 0)
            if fresh_sq is not None:
                fresh_sq[:, jj] = np.where(fo, tail_sq, 0.0)


def _ctx_block(
    fl: _Flat,
    pc: _PanelCtx,
    meta,
    tsi: np.ndarray,
    asof_c: np.ndarray,
    ak: np.ndarray,
    excl: np.ndarray,
    cfg: DataConfig,
    target_bar_s: float,
    need=None,
    sel: _CtxSelection | None = None,
) -> dict:
    """Context + pair tensors for items whose context as-of is ``asof_c`` and whose pair anchors are the target's
    last Lp bars ending at bar index ``ak`` (the target stream's bar visible at ``asof_c``).

    ``need=None``: every context key (the full contract).  ``need`` = a set of ``CTX_NEED_KEYS``: only those keys plus
    ``ctx_valid`` are computed and returned; each is bit-identical to the full block's array (the validity comes from
    the prefix counts when no sequence array is asked for).

    ``sel=None``: one column per context stream of the panel (``Nc = pc.n``).  ``sel`` = a :class:`_CtxSelection`
    (``data.context_max``): the block is built on its ``[B, M]`` slots instead -- the same expressions on the gathered
    columns, so slot ``s`` of row ``b`` holds exactly the values of column ``sel.cols[b, s]`` of the full block; ``excl``
    is then not read (``sel.excl`` is the exclusion of the slots)."""
    B, Nc = tsi.shape[0], pc.n
    Lc, Lp = cfg.context_lookback, cfg.pair_window
    full = need is None

    def want(*keys: str) -> bool:
        return full or any(k in need for k in keys)

    ua = inv_asof = n_vis_u = None
    if sel is None:
        # Batches are shuffled for training. Reuse context already visible
        # at a timestamp even when the targets are not adjacent.
        n_vis, ua, inv_asof, n_vis_u = _n_vis_dedup(fl, pc, asof_c)
        off2, bar2, cbar2 = pc.off[None, :], pc.bar_s[None, :], pc.ctx_bar[None, :]     # [1, Nc]: one stream per column
    else:
        Nc, n_vis, excl = sel.m, sel.n_vis, sel.excl
        off2, bar2, cbar2 = pc.off[sel.cols], pc.bar_s[sel.cols], pc.ctx_bar[sel.cols]  # [B, M]: one stream per slot

    seq = want("ctx_x", "ctx_mask")          # the [B,Nc,Lc] window gather is needed only for the sequence arrays
    cnt_u = None
    if seq:
        ar = np.arange(Lc, dtype=np.int64)
        if sel is None and n_vis_u is not None:
            rel_u = n_vis_u[:, :, None] - Lc + ar
            inr_u = rel_u >= 0
            gi_u = off2[:, :, None] + np.where(inr_u, rel_u, 0)
            obsw_u = fl.obs[gi_u] & inr_u
            cnt_u = obsw_u.sum(-1)
            cnt = cnt_u[inv_asof]
        else:
            rel = n_vis[:, :, None] - Lc + ar
            inr = rel >= 0
            gi = off2[:, :, None] + np.where(inr, rel, 0)
            obsw = fl.obs[gi] & inr
            cnt = obsw.sum(-1)
    else:
        if sel is None and n_vis_u is not None:
            cnt_u = _obs_count(fl, pc, n_vis_u, Lc)
            cnt = cnt_u[inv_asof]
        else:
            cnt = _obs_count(fl, pc, n_vis, Lc) if sel is None else sel.cnt

    valid = (cnt >= cfg.min_observed) & ~excl
    out: dict = {"ctx_valid": valid}

    if seq:
        if sel is None and n_vis_u is not None:
            if want("ctx_x"):
                x_u = fl.X[gi_u]
                x_u *= obsw_u[..., None]
                x = x_u[inv_asof]  # advanced indexing already owns the gathered array
                x[~valid] = _F32_ZERO
                out["ctx_x"] = x
            if want("ctx_mask"):
                out["ctx_mask"] = obsw_u[inv_asof] & valid[:, :, None]
        else:
            maskw = obsw & valid[:, :, None]
            if want("ctx_x"):
                x = fl.X[gi]
                x *= maskw[..., None]
                out["ctx_x"] = x
            if want("ctx_mask"):
                out["ctx_mask"] = maskw
    if not full and CTX_ANY_KEY in need:     # == ctx_mask.any(-1): valid and at least one observed bar in the window
        out[CTX_ANY_KEY] = valid & (cnt > 0)

    want_q, want_ss, want_dt = want("ctx_q"), want("ctx_scale_state"), want("ctx_dt")
    if want_q or want_ss or want_dt:
        dedup_gl = sel is None and n_vis_u is not None
        gl_work = off2 + np.maximum((n_vis_u if dedup_gl else n_vis) - 1, 0)
        close_gl = fl.close[gl_work] if (want_q or want_dt) else None
        obs_gl = fl.obs[gl_work] if (want_ss or (want_q and fl._q_states)) else None
        if want_q:
            asof_work = ua if dedup_gl else asof_c
            q0 = query_scalars_arrays(close_gl, fl.avail[gl_work], fl.vol[gl_work], bar2, asof_work[:, None])
            q0[..., S_QUERY - 1] = (cnt_u if dedup_gl else cnt) / Lc
            q = _assemble_q_3d(fl, q0, asof_work, gl_work, obs_gl)
            if dedup_gl:
                q = q[inv_asof]
            q[~valid] = _F32_ZERO
            out["ctx_q"] = q
        if want_ss:
            ss = np.where(obs_gl, fl.ss[gl_work], _F32_ZERO)
            if dedup_gl:
                ss = ss[inv_asof]
                ss[~valid] = _F32_ZERO
            else:
                ss = np.where(valid, ss, _F32_ZERO)
            out["ctx_scale_state"] = ss
        if want_dt:
            asof_work = ua if dedup_gl else asof_c
            age = elapsed_ns(asof_work[:, None], close_gl)
            dt = np.log1p(age * 1e-9 / target_bar_s).astype(np.float32)
            if dedup_gl:
                dt = dt[inv_asof]
                dt[~valid] = _F32_ZERO
            else:
                dt = np.where(valid, dt, _F32_ZERO)
            out["ctx_dt"] = dt

    if want("ctx_bar"):
        out["ctx_bar"] = np.where(valid, cbar2, _F32_ZERO)
    if want("ctx_cat"):
        if B == 0 or Nc == 0:
            out["ctx_cat"] = np.zeros((B, Nc, N_CAT), dtype=np.int64)
        elif sel is None:
            if ua is not None:
                cat = meta.category_codes_grid(pc.inst, ua)[inv_asof]
                cat[~valid] = 0
                out["ctx_cat"] = cat
            else:
                cat = meta.category_codes_grid(pc.inst, asof_c)
                out["ctx_cat"] = np.where(valid[:, :, None], cat, 0)
        else:                                # the as-of codes of the streams that fill a slot, row by row
            cat = np.zeros((B, Nc, N_CAT), dtype=np.int64)
            for j, rb, rs in sel.groups():
                cat[rb, rs] = meta.category_codes_grid([pc.inst[j]], asof_c[rb])[:, 0, :]
            out["ctx_cat"] = np.where(valid[:, :, None], cat, 0)

    want_pz, want_po = want("pair_z"), want("pair_obs")
    want_pair = want_pz or want_po
    want_fz = cfg.fresh_pairs and want("fresh_z")
    want_fn = cfg.fresh_pairs and want("fresh_n")
    want_fsq = cfg.fresh_pairs and want("fresh_sq")
    want_fresh = want_fz or want_fn or want_fsq
    if not (want_pair or want_fresh):
        return out

    tb = fl.off[tsi]
    fresh_z = np.zeros((B, Nc), dtype=np.float32) if want_fz else None
    fresh_n = np.zeros((B, Nc), dtype=np.float32) if want_fn else None
    fresh_sq = np.zeros((B, Nc), dtype=np.float32) if want_fsq else None

    if not want_pair:
        # Fast path for reduced batches that need fresh_* without pair_z / pair_obs:
        # only search the target's last visible close time (1 timestamp per row instead of Lp + 1).
        if B and Nc:
            ak_ok = ak >= 0
            last_time = np.where(ak_ok, fl.close[tb + np.where(ak_ok, ak, 0)], np.iinfo(np.int64).min)
            if sel is not None:
                for j, rb, rs in sel.groups():
                    s = pc.sidx[j]
                    nv = n_vis[rb, rs]
                    p_last = np.minimum(np.searchsorted(fl.close_s[s], last_time[rb], side="right"), nv)
                    cn = fl.cn_s[s]
                    fn = cn[nv] - cn[p_last]
                    fo = fn > 0
                    if want_fz:
                        cs = fl.cs_s[s]
                        fresh_z[rb, rs] = np.where(fo, cs[nv] - cs[p_last], 0.0)
                    if want_fsq:
                        cq = fl.cq_s[s]
                        fresh_sq[rb, rs] = np.where(fo, cq[nv] - cq[p_last], 0.0)
                    if want_fn:
                        fresh_n[rb, rs] = np.where(fo, fn, 0)
            else:
                for j in np.flatnonzero(valid.any(axis=0)):
                    vj = valid[:, j]
                    s = pc.sidx[j]
                    nv = n_vis[:, j]
                    p_last = np.minimum(np.searchsorted(fl.close_s[s], last_time, side="right"), nv)
                    cn = fl.cn_s[s]
                    fn = cn[nv] - cn[p_last]
                    fo = (fn > 0) & vj
                    if want_fz:
                        cs = fl.cs_s[s]
                        fresh_z[:, j] = np.where(fo, cs[nv] - cs[p_last], 0.0)
                    if want_fsq:
                        cq = fl.cq_s[s]
                        fresh_sq[:, j] = np.where(fo, cq[nv] - cq[p_last], 0.0)
                    if want_fn:
                        fresh_n[:, j] = np.where(fo, fn, 0)
        for key, arr in zip(FRESH_KEYS, (fresh_z, fresh_n, fresh_sq)):
            if arr is not None:
                out[key] = arr
        return out

    # ---- pair series on the anchor grid
    a_idx = ak[:, None] - Lp + np.arange(Lp + 1, dtype=np.int64)[None, :]
    a_ok = a_idx >= 0
    a_time = np.where(a_ok, fl.close[tb[:, None] + np.where(a_ok, a_idx, 0)], np.iinfo(np.int64).min)
    good_anchor = a_idx[:, 1:] >= 1  # anchor bar exists and so does the previous anchor
    pair_z = np.zeros((B, Nc, Lp), dtype=np.float32) if want_pz else None
    pair_obs = np.zeros((B, Nc, Lp), dtype=bool) if want_po else None

    if B and Nc:
        if sel is not None:
            for j, rb, rs in sel.groups():
                # capped block: the same per-stream expressions as the loop below, on the (row, slot) pairs
                # the stream fills (every filled slot is valid)
                s = pc.sidx[j]
                p = np.searchsorted(fl.close_s[s], a_time[rb], side="right")
                nv = n_vis[rb, rs]
                np.minimum(p, nv[:, None], out=p)
                cn = fl.cn_s[s]
                po = (cn[p[:, 1:]] - cn[p[:, :-1]] > 0) & good_anchor[rb]
                if want_pz or want_fz:
                    cs = fl.cs_s[s]
                if want_pz:
                    pair_z[rb, rs, :] = np.where(po, cs[p[:, 1:]] - cs[p[:, :-1]], 0.0)
                if want_po:
                    pair_obs[rb, rs, :] = po
                if want_fresh:
                    p_last = p[:, -1]
                    fn = cn[nv] - cn[p_last]
                    fo = fn > 0
                    if want_fz:
                        fresh_z[rb, rs] = np.where(fo, cs[nv] - cs[p_last], 0.0)
                    if want_fsq:
                        cq = fl.cq_s[s]
                        fresh_sq[rb, rs] = np.where(fo, cq[nv] - cq[p_last], 0.0)
                    if want_fn:
                        fresh_n[rb, rs] = np.where(fo, fn, 0)
        elif Nc >= _PAIR_VECTOR_MIN_CONTEXTS:
            _dense_pair_prefixes(
                fl, pc, a_time, n_vis, valid, good_anchor, pair_z, pair_obs,
                fresh_z, fresh_n, fresh_sq, want_fresh,
            )
        else:
            for j in np.flatnonzero(valid.any(axis=0)):
                vj = valid[:, j]
                s = pc.sidx[j]
                p = np.searchsorted(fl.close_s[s], a_time, side="right")
                nv = n_vis[:, j]
                np.minimum(p, nv[:, None], out=p)
                cn = fl.cn_s[s]
                po = (cn[p[:, 1:]] - cn[p[:, :-1]] > 0) & good_anchor & vj[:, None]
                if want_pz or want_fz:
                    cs = fl.cs_s[s]
                if want_pz:
                    pair_z[:, j, :] = np.where(po, cs[p[:, 1:]] - cs[p[:, :-1]], 0.0)
                if want_po:
                    pair_obs[:, j, :] = po
                if want_fresh:
                    # bars of context j that closed after the target's last visible bar and are visible at the
                    # context as-of: prefix positions (p_last, n_vis]; p_last is already clipped to n_vis
                    p_last = p[:, -1]
                    fn = cn[nv] - cn[p_last]
                    fo = (fn > 0) & vj
                    if want_fz:
                        fresh_z[:, j] = np.where(fo, cs[nv] - cs[p_last], 0.0)
                    if want_fsq:
                        cq = fl.cq_s[s]
                        fresh_sq[:, j] = np.where(fo, cq[nv] - cq[p_last], 0.0)
                    if want_fn:
                        fresh_n[:, j] = np.where(fo, fn, 0)

    if pair_z is not None:
        out["pair_z"] = pair_z
    if pair_obs is not None:
        out["pair_obs"] = pair_obs
    for key, arr in zip(FRESH_KEYS, (fresh_z, fresh_n, fresh_sq)):
        if arr is not None:
            out[key] = arr
    return out


def _choose_donors(fl: _Flat, pc: _PanelCtx, tsi, ks, asof, excl, cfg: DataConfig, bar_ns: int, split_start_ns: int, rng, target_bar_s):
    """Vectorised donor search.  Enumerates every admissible shift (equivalent to unlimited random draws) and picks
    one uniformly among those matching the configured keys.  Returns (has_donor[B], donor_asof[B], donor_k[B], vr_real[B], vr_don[B])."""
    if cfg.placebo_shift_min_bars < 1:
        raise ValueError(f"data.placebo.shift_min_bars must be >= 1 for placebo sampling, got {cfg.placebo_shift_min_bars!r}")
    B = tsi.shape[0]
    keys = set(cfg.placebo_match_keys)
    Lc = cfg.context_lookback
    shifts = np.arange(cfg.placebo_shift_min_bars, cfg.placebo_shift_max_bars + 1, dtype=np.int64)
    nC = shifts.size
    earliest = split_start_ns + Lc * bar_ns
    # Check how many bars can be subtracted before doing the subtraction.
    # A wrapped donor can otherwise be later than the decision it replaces.
    cutoff = min(earliest, np.iinfo(np.int64).max)
    available_bars = elapsed_ns(asof, cutoff) // np.uint64(bar_ns)
    shifts_u = shifts.astype(np.uint64)
    ok = (earliest == cutoff) & (asof[:, None] >= cutoff) & (shifts_u[None, :] <= available_bars[:, None])
    distance = np.where(ok, shifts_u[None, :], np.uint64(0)) * np.uint64(bar_ns)
    asof_c = (asof[:, None].view(np.uint64) - distance).view(np.int64)

    kd = np.full((B, nC), -1, dtype=np.int64)
    vr_real = np.empty(B, dtype=np.int8)
    vr_don = np.full((B, nC), -1, dtype=np.int8)
    for s in np.unique(tsi):
        rows = np.flatnonzero(tsi == s)
        k_s = np.searchsorted(fl.avail_s[s], asof_c[rows], side="right") - 1
        kd[rows] = k_s
        vrb_s = fl.vr_bucket_stream(int(s), cfg.pair_window)
        vr_real[rows] = vrb_s[ks[rows]]
        vr_don[rows] = np.where(k_s >= 0, vrb_s[np.maximum(k_s, 0)], _I8_NEG1)
    ok &= vr_don >= 0  # the target must be an observable decision point at the donor time
    if "vol_ratio_bucket" in keys:
        ok &= vr_don == vr_real[:, None]
    if "weekday" in keys:
        ok &= ((asof_c // DAY_NS) + 3) % 7 == (((asof // DAY_NS) + 3) % 7)[:, None]
    if "hour_bucket" in keys:
        ok &= (asof_c // HOUR_NS) % 24 == ((asof // HOUR_NS) % 24)[:, None]

    score = np.where(ok, rng.random((B, nC)), -1.0)
    best = score.argmax(1)
    has = ok.any(1)
    if "ctx_obs_bucket" in keys and has.any():
        idx0 = np.flatnonzero(has)
        real_b = np.empty(B, dtype=np.int64)
        real_b[idx0] = _valid_frac_bucket(fl, pc, cfg, asof[idx0], excl[idx0])
        active = has.copy()
        while active.any():
            idx = np.flatnonzero(active)
            cand = asof_c[idx, best[idx]]
            got = _valid_frac_bucket(fl, pc, cfg, cand, excl[idx])
            good = got == real_b[idx]
            active[idx[good]] = False
            bad = idx[~good]
            if bad.size:
                ok[bad, best[bad]] = False
                score[bad, best[bad]] = -1.0
                best[bad] = score[bad].argmax(1)
                has[bad] = ok[bad].any(1)
                active[bad] = has[bad]
    rows = np.arange(B)
    return has, asof_c[rows, best], kd[rows, best], vr_real, vr_don[rows, best]


def _augment_keep(valid: np.ndarray, cfg: DataConfig, rng: np.random.Generator) -> np.ndarray:
    """The keep mask ``bool[B,Nc]`` of the training augmentation: universe sub-sampling then independent context dropout
    (the draws, their order and the mask are exactly the ones :func:`_augment` always used).  It is defined for EVERY
    context slot, valid or not, which is what the relational block's peer dropout reads (``peer_keep``)."""
    B, Nc = valid.shape
    apply_u = rng.random(B) < cfg.universe_dropout_p
    keep_rate = rng.uniform(cfg.universe_keep_min, 1.0, size=B)
    keep = rng.random((B, Nc)) < keep_rate[:, None]
    keep |= ~apply_u[:, None]
    need = apply_u & valid.any(1) & ~(valid & keep).any(1)  # never drop the whole universe by sub-sampling
    for b in np.flatnonzero(need):
        keep[b, rng.choice(np.flatnonzero(valid[b]))] = True
    keep &= ~(rng.random((B, Nc)) < cfg.context_dropout)
    return keep


def _augment(valid: np.ndarray, cfg: DataConfig, rng: np.random.Generator) -> np.ndarray:
    """Return a (subset) validity matrix: universe sub-sampling then independent context dropout."""
    return valid & _augment_keep(valid, cfg, rng)


def _xs_table(prepared: Prepared, pc: _PanelCtx, panel: PanelSpec, cfg: DataConfig) -> XsTable:
    """The cached :class:`rmf.xs.XsTable` of a panel under the vocabulary currently bound to ``prepared`` (key: universe,
    bar size, statistics, group field, freshness bound and the vocabulary VALUES -- the cache dictionary is shared by the
    vocabulary-rebound copies of a ``Prepared``, ``evaluate.bind_artifact_vocab``)."""
    field = xs_group_field(cfg.xs_group)
    values = tuple(prepared.meta.vocab[field])
    # A trained REL artifact owns its peer universe: the inference API may
    # request only one target or an unrelated context subset. Neither is
    # permitted to silently redefine the learned peer statistics.
    peer_sids = tuple(sorted(cfg.xs_peer_universe)) if cfg.xs_target_peers_only else tuple(pc.sids)
    missing = set(peer_sids) - set(prepared.streams)
    if missing:
        raise ValueError(f"REL frozen peer universe is missing from the store: {sorted(missing)}")
    key = (
        "xs_table", peer_sids, float(panel.bar_seconds), tuple(cfg.xs_stat_names), field,
        float(cfg.xs_fresh_bars), values,
    )
    tab = prepared._cache.get(key)
    if tab is None:
        tab = prepared._cache[key] = XsTable(
            prepared, float(panel.bar_seconds), None, stats=cfg.xs_stat_names,
            group_field=field, vocab=list(values), context_sids=peer_sids,
            rel_fresh_bars=cfg.xs_fresh_bars,
        )
    return tab


def _xs_block(
    prepared: Prepared,
    pc: _PanelCtx,
    panel: PanelSpec,
    cfg: DataConfig,
    tsid,
    ks,
    asof,
    peer_keep,
    *,
    peer_asof=None,
) -> tuple:
    """``(xs_stat f32[B,S], xs_n i32[B])`` at the batch or placebo peer cutoffs."""
    if len(tsid) == 0:
        return np.zeros((0, len(cfg.xs_stat_names)), dtype=np.float32), np.zeros(0, dtype=np.int32)
    tab = _xs_table(prepared, pc, panel, cfg)
    if tab.nbytes < XS_TABLE_CACHE_BYTES:    # later batches at the same as-of times are index lookups; beyond the cache
        tab.extend(asof if peer_asof is None else peer_asof)
    items = [(s, int(k), int(t)) for s, k, t in zip(tsid, ks, asof)]
    if peer_keep is not None and cfg.xs_target_peers_only:
        # Augmentation is sampled over the full context universe. Retain
        # exactly its random mask for the selected tradable-peer columns;
        # do not draw new randomness or shift the future-availability cutoff.
        tab_key = tuple(tab.sids)
        cols = pc._peer_cols_cache.get(tab_key)
        if cols is None:
            missing_context = set(tab_key) - set(pc.col_of)
            if missing_context:
                raise ValueError(f"REL augmentation requires all frozen peers in context_streams: {sorted(missing_context)}")
            cols = pc._peer_cols_cache[tab_key] = np.array([pc.col_of[s] for s in tab_key], dtype=np.int64)
        peer_keep = peer_keep[:, cols]
    return tab.lookup(items, rel_min_peers=int(cfg.xs_min_peers), peer_keep=peer_keep, peer_asof=peer_asof)


def xs_rows(
    prepared: Prepared,
    panel: PanelSpec,
    cfg: DataConfig,
    items: Sequence[tuple],
    *,
    chunk: int = 32768,
    peer_asof: np.ndarray | None = None,
) -> tuple:
    """``(xs_stat f32[N,S], xs_n i32[N], group i64[N])`` of ``items = [(target_sid, k, asof_ns), ...]``: the batch keys
    exactly as :func:`build_batch` builds them without augmentation (the same cached table, hence the same bits), plus
    the target's market group code under the vocabulary bound to ``prepared`` (0 = UNKNOWN; the index of the model's
    loading, equal to the group column of ``tgt_cat``).  For callers that need the statistics of many rows without the
    batches (``rmf.relational``); rows are processed ``chunk`` at a time. Optional ``peer_asof`` shifts only peer data."""
    if not cfg.xs_stats:
        raise ValueError("xs_rows needs data.xs_stats=true")
    step = _check_int(chunk, "chunk", min_val=1)
    fl = _get_flat(prepared)
    pc = _get_panel_ctx(prepared, fl, panel)
    n, s = len(items), len(cfg.xs_stat_names)
    if peer_asof is not None:
        peer_asof = np.asarray(peer_asof, dtype=np.int64)
        if peer_asof.shape != (n,):
            raise ValueError("peer_asof must give one cutoff per item")
    stat = np.zeros((n, s), dtype=np.float32)
    cnt = np.zeros(n, dtype=np.int32)
    grp = np.zeros(n, dtype=np.int64)
    if n == 0:
        return stat, cnt, grp
    tab = _xs_table(prepared, pc, panel, cfg)
    min_peers = int(cfg.xs_min_peers)
    for a in range(0, n, step):
        sub = [(str(x[0]), int(x[1]), int(x[2])) for x in items[a:a + step]]
        b = a + len(sub)
        cutoffs = None if peer_asof is None else peer_asof[a:b]
        if tab.nbytes < XS_TABLE_CACHE_BYTES:
            tab.extend([x[2] for x in sub] if cutoffs is None else cutoffs)
        stat[a:b], cnt[a:b] = tab.lookup(sub, rel_min_peers=min_peers, peer_keep=None, peer_asof=cutoffs)
        grp[a:b] = tab.groups(sub)
    return stat, cnt, grp


def _blank_slots(blk: dict, mask: np.ndarray) -> None:
    """Zero/False every context entry where ``mask`` is True (in place)."""
    for key in _BLANK_ZERO_KEYS:
        if key in blk:
            blk[key][mask] = 0
    for key in _BLANK_FALSE_KEYS:
        if key in blk:
            blk[key][mask] = False


def _blank(blk: dict, valid: np.ndarray) -> None:
    """Zero every slot of contexts that are not valid (in place).  A reduced block (``need``) holds a subset of the keys."""
    blk["ctx_valid"] = valid
    inv = ~valid
    if inv.any():
        _blank_slots(blk, inv)


# --------------------------------------------------------------------------- build_batch


def build_batch(
    prepared: Prepared,
    items: Sequence[tuple],
    panel: PanelSpec,
    d,
    h,
    cfg: DataConfig,
    *,
    exit_before_ns: int | None,
    rng: np.random.Generator | None = None,
    augment: bool = False,
    placebo: bool = False,
    xs_peer_dropout: float = 0.0,
    _legacy_slot_dropout: bool = False,
    with_labels: bool = True,
    label_cfg: LabelConfig | None = None,
    split_start_ns: int | None = None,
    audit: bool = False,
    need: Iterable[str] | None = None,
    path_labels: bool = False,
    external=None,
) -> dict:
    """Assemble the numpy batch dictionary for ``items = [(target_sid, k, asof_ns), ...]``.

    ``path_labels`` (train.w_mae): adds the "mae" label key. ``external`` (an ``external_signals.ExternalFeed``,
    net.external_families): adds the point-in-time "ext" key. Both are explicit arguments, never module state.

    Extra keyword arguments beyond the contract: ``label_cfg`` (required when ``with_labels``), ``split_start_ns``
    (required for ``placebo``), ``audit`` (placebo only: also record the real-time context statistics used by
    :func:`placebo_audit`), ``need`` (``None`` = the full batch; else an iterable of ``CTX_NEED_KEYS``: only those context
    arrays are built, everything returned is bit-identical to the full batch and the generator is consumed identically --
    module docstring, "Reduced batches".  ``placebo_audit`` reads ``ctx_x`` / ``ctx_mask``: audited batches need them)."""
    if need is not None:
        need = frozenset(need)
        want_xs = bool(need & _XS_KEY_SET)
        if want_xs and not cfg.xs_stats:
            raise ValueError(
                f"need names {sorted(need & _XS_KEY_SET)} but data.xs_stats is false (the relational block's "
                "batch keys are built only with data.xs_stats=true)"
            )
        need = need - _XS_KEY_SET           # not context arrays of the block below: built after it
        unknown = sorted(need - _CTX_NEED_SET)
        if unknown:
            raise ValueError(f"need: unknown context keys {unknown} (allowed: {CTX_NEED_KEYS + XS_KEYS})")
    else:
        want_xs = bool(cfg.xs_stats)

    d = _index_vector(d, "delay", allow_scalar=True)
    h = _index_vector(h, "horizon", allow_scalar=True)
    if d.shape != h.shape or d.size == 0:
        raise ValueError("d and h must be equal-length non-empty arrays")
    if (d < 0).any() or (h < 1).any():
        raise ValueError("need d >= 0 and h >= 1")
    if with_labels and label_cfg is None:
        raise ValueError("label_cfg is required when with_labels=True")
    if (augment or placebo) and rng is None:
        raise ValueError("rng is required for augment / placebo")
    if not 0.0 <= float(xs_peer_dropout) < 1.0:
        raise ValueError(f"xs_peer_dropout must lie in [0, 1), got {xs_peer_dropout!r}")
    if xs_peer_dropout > 0.0 and not augment and rng is None:
        raise ValueError("rng is required for xs_peer_dropout")
    if placebo and split_start_ns is None:
        raise ValueError("split_start_ns is required for placebo")
    if len(items) == 0:
        raise ValueError("empty item list")

    fl = _get_flat(prepared)
    pc = _get_panel_ctx(prepared, fl, panel)
    target_bar_s = float(panel.bar_seconds)
    bar_ns = int(round(target_bar_s * 1e9))
    B0 = len(items)
    Q = d.shape[0]
    Lt, Lp = cfg.lookback, cfg.pair_window

    tsid: list[str] = []
    ks_raw = []
    asof_raw = []
    for it in items:
        if len(it) != 3:
            raise ValueError(f"each item must be a 3-tuple (target_sid, k, asof_ns), got length {len(it)}")
        s_i, k_i, a_i = it
        if not isinstance(s_i, str) or not s_i:
            raise ValueError("target stream IDs must be nonempty strings")
        tsid.append(s_i)
        ks_raw.append(k_i)
        asof_raw.append(a_i)
    ks = _index_vector(ks_raw, "anchor bar index")
    asof = _index_vector(asof_raw, "anchor asof")
    try:
        tsi = np.array([fl.sidx[s] for s in tsid], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"target stream {exc.args[0]!r} is not in the prepared data") from None
    if panel.target_streams:
        bad = sorted(set(tsid) - set(panel.target_streams))
        if bad:
            raise ValueError(f"targets not in panel.target_streams: {bad}")
    t_bar_s = fl.bar_s[tsi]
    if (np.abs(t_bar_s - target_bar_s) > 1e-9).any():
        raise ValueError("target stream bar_seconds differs from panel.bar_seconds")

    # the target bar must be the last bar visible at asof (no look-ahead, no stale index)
    len_s = fl.lens[tsi]
    inb = (ks >= 0) & (ks < len_s)
    if not inb.all():
        bad_s = int(tsi[np.flatnonzero(~inb)[0]])
        raise ValueError(f"{fl.sids[bad_s]}: k is not the last bar visible at asof (out of bounds)")
    base = fl.off[tsi]
    gk = base + ks
    last_in_stream = ks == len_s - 1
    nxt_c = np.where(last_in_stream, gk, gk + 1)
    ok_k = (fl.avail[gk] <= asof) & (last_in_stream | (fl.avail[nxt_c] > asof))
    if not ok_k.all():
        bad_s = int(tsi[np.flatnonzero(~ok_k)[0]])
        raise ValueError(
            f"{fl.sids[bad_s]}: k is not the last bar visible at asof (look-ahead or stale index)"
        )

    # ---- econ exclusion (static per target/context pair)
    same_sid = pc.sidx[None, :] == tsi[:, None]
    if panel.exclude_same_economic_id:
        excl_all = (fl.econ_code[tsi][:, None] == pc.econ_code[None, :]) | same_sid
    else:
        excl_all = same_sid

    # ---- placebo donors (drop items without a donor)
    donor_asof = np.full(B0, -1, dtype=np.int64)
    donor_k = ks
    audit_extra = {}
    n_no_donor = 0
    dropped: list[int] = []
    if placebo:
        has, d_asof, d_k, vr_real, vr_don = _choose_donors(
            fl, pc, tsi, ks, asof, excl_all, cfg, bar_ns, int(split_start_ns), rng, target_bar_s
        )
        n_no_donor = int((~has).sum())
        dropped = np.flatnonzero(~has).tolist()
        donor_asof = np.where(has, d_asof, -1)
        donor_k = np.where(has, d_k, ks)
        audit_extra = {"vr_real": vr_real[has], "vr_donor": vr_don[has]}
        if n_no_donor:
            sel = np.flatnonzero(has)
            tsid = [tsid[i] for i in sel]
            ks, asof, tsi, excl = ks[sel], asof[sel], tsi[sel], excl_all[sel]
            base, gk, len_s, t_bar_s = base[sel], gk[sel], len_s[sel], t_bar_s[sel]
            donor_asof, donor_k = donor_asof[sel], donor_k[sel]
            B = sel.size
        else:
            excl = excl_all
            B = B0
    else:
        excl = excl_all
        B = B0

    # ---- target block
    rel = ks[:, None] - (Lt - 1) + np.arange(Lt, dtype=np.int64)[None, :]
    inr = rel >= 0
    gi = base[:, None] + np.where(inr, rel, 0)
    tgt_mask = fl.obs[gi] & inr
    tgt_x = fl.X[gi]
    tgt_x *= tgt_mask[..., None]
    tgt_q0 = query_scalars_arrays(fl.close[gk], fl.avail[gk], fl.vol[gk], t_bar_s, asof)
    tgt_q0[:, S_QUERY - 1] = tgt_mask.sum(1) / Lt
    tgt_q = _assemble_q_2d(fl, tgt_q0, asof, gk)
    tgt_obs_k = fl.obs[gk]
    tgt_q[~tgt_obs_k] = _F32_ZERO
    tgt_scale_state = np.where(tgt_obs_k, fl.ss[gk], _F32_ZERO)
    tgt_cat = np.zeros((B, N_CAT), dtype=np.int64)
    tsi_groups: tuple = ()
    if B:
        # one as-of lookup per distinct target stream, on ITS rows: the codes of the earlier
        # ``[B, U, N_CAT]`` grid of every (row, target instrument) pair, without that array -- it grew with the square of
        # the number of targets (176 MB at 2 000 targets)
        o = np.argsort(tsi, kind="stable")
        tsi_groups = tuple(np.split(o, np.flatnonzero(np.diff(tsi[o])) + 1))
        for rows in tsi_groups:
            tgt_cat[rows] = prepared.meta.category_codes_grid([fl.inst[tsi[rows[0]]]], asof[rows])[:, 0, :]

    # target pair series (always at the real asof)
    tk = ks[:, None] - Lp + 1 + np.arange(Lp, dtype=np.int64)[None, :]
    tgi = base[:, None] + np.where(tk >= 0, tk, 0)
    tgt_pair_obs = (tk >= 1) & fl.obs[tgi]
    tgt_pair_z = np.where(tgt_pair_obs, fl.X[tgi, 0], _F32_ZERO)

    # ---- context block (real asof, or donor asof under placebo)
    # The selection above removed every row without a donor. UTC ns can be signed.
    asof_c = donor_asof if placebo else asof
    ak = donor_k if placebo else ks
    # data.context_max: with a universe larger than the cap, every row keeps its M best-ranked eligible
    # contexts (module docstring "Context cap"); None = no cap, or a universe that fits (the block below is the earlier one)
    cap = int(getattr(cfg, "context_max", 0))
    csel = None
    if 0 < cap < pc.n:
        csel = _select_contexts(fl, pc, prepared.meta, tsi, tgt_cat, asof_c, excl, cfg)
    blk = _ctx_block(fl, pc, prepared.meta, tsi, asof_c, ak, excl, cfg, target_bar_s, need, csel)
    n_eligible = None
    if cap > 0:                              # eligible contexts of each row, before augmentation
        n_eligible = blk["ctx_valid"].sum(1) if csel is None else csel.n_cand
    audit_info = None
    if placebo and audit:
        rsel = None if csel is None else _select_contexts(fl, pc, prepared.meta, tsi, tgt_cat, asof, excl, cfg)
        real = _ctx_block(
            fl, pc, prepared.meta, tsi, asof, ks, excl, cfg, target_bar_s,
            frozenset(("ctx_x", "ctx_mask")), rsel,
        )
        elig = (~excl).sum() if rsel is None else (~rsel.excl).sum()
        audit_info = {
            "real_ret": real["ctx_x"][..., 0][real["ctx_mask"]].astype(np.float32),
            "real_mask_sum": int(real["ctx_mask"].sum()),
            "real_cells": int(elig * cfg.context_lookback),
            "vr_real": audit_extra["vr_real"],
            "vr_donor": audit_extra["vr_donor"],
        }

    # Blank every invalid slot here, not only the slots augmentation drops: _ctx_block's ``x *= mask`` leaves -0.0 in
    # invalid contexts, and the batch must stay bit-identical to the earlier code (+0.0 there).
    valid = blk["ctx_valid"]
    aug_keep = None
    if augment:
        aug_keep = _augment_keep(valid, cfg, rng)        # the one keep mask of the batch (contexts and xs peers)
        valid = valid & aug_keep
    _blank(blk, valid)

    xs_stat = xs_n = None
    if want_xs:
        # Independent XS dropout covers all summary columns, even when the
        # sequence encoder only sees a capped subset. Joint augmentation
        # deliberately shares the context slots' mask.
        peer_keep = aug_keep
        if aug_keep is None and xs_peer_dropout > 0.0:
            if _legacy_slot_dropout and csel is not None:
                aug_keep = rng.random(valid.shape) >= float(xs_peer_dropout)
            else:
                peer_keep = rng.random((B, pc.n)) >= float(xs_peer_dropout)
        if csel is not None and aug_keep is not None:    # slots -> columns: a dropped slot drops that peer, no other
            peer_keep = np.ones((B, pc.n), dtype=bool)
            rb, rs = np.nonzero(csel.has)
            peer_keep[rb, csel.cols[rb, rs]] = aug_keep[rb, rs]
        xs_stat, xs_n = _xs_block(
            prepared, pc, panel, cfg, tsid, ks, asof, peer_keep,
            peer_asof=asof_c if placebo else None,
        )

    # ---- queries / labels / scale
    queries = np.empty((B, Q, 2), dtype=np.float32)
    queries[:, :, 0] = d[None, :]
    queries[:, :, 1] = h[None, :]
    y = np.zeros((B, Q), dtype=np.float32)
    y_valid = np.zeros((B, Q), dtype=bool)
    if with_labels and B:
        dh, exists = _exit_offsets(ks, d, h, len_s)
        g_k0 = np.where(exists, gk[:, None], 0)
        g_ke = g_k0 + np.where(exists, dh[None, :], 0)
        g_kn = g_k0 + np.where(exists, d[None, :], 0)
        y_raw = fl.logc[g_ke] - fl.logc[g_kn]
        y_valid = exists & valid_label_spans(
            fl.close[g_ke], fl.close[g_k0], dh[None, :], label_cfg, t_bar_s[:, None]
        )
        if exit_before_ns is not None:
            y_valid &= fl.avail[g_ke] < exit_before_ns
        y_valid &= tgt_obs_k[:, None]
        y = np.where(y_valid, y_raw, 0.0).astype(np.float32)
        if path_labels:                  # train.w_mae: intra-horizon close-path drawdown min_s log C_s - log C_entry <= 0
            # A long, unavailable query must not size a [B,Q,max_h] temporary.
            # Keep short paths vectorised and stream very long ones from the valid range only.
            path_mae = np.zeros_like(y)
            for col in np.flatnonzero(y_valid.any(0)):
                rows = np.flatnonzero(y_valid[:, col])
                starts = g_kn[rows, col]
                span = int(h[col])
                if span * len(rows) <= 262144:
                    minima = fl.logc[starts[:, None] + np.arange(span + 1)].min(axis=1)
                else:
                    minima = np.array([fl.logc[k:k + span + 1].min() for k in starts])
                path_mae[rows, col] = minima - fl.logc[starts]
    vol_k = fl.vol[gk]
    scale = np.nan_to_num(vol_k[:, None] * np.sqrt(h.astype(np.float64))[None, :], nan=0.0).astype(np.float32)
    scale[~tgt_obs_k] = _F32_ZERO
    tgt_slot_g = None
    if fl.slot_season:                       # L29: nominal UTC slots, using only the target's slot levels at bar k
        tgt_slot_g = np.zeros((B, Q), dtype=np.float32)
        if B and slot_layout(target_bar_s, fl.slot_layout) is not None:
            sl = future_slots(fl.close[gk], d, h, target_bar_s, fl.slot_layout, step_ns=fl.bar_ns[tsi])
            lvl = fl.slot_lookup.level(sl, gk[:, None], base[:, None])
            m2 = np.empty(B, dtype=np.float64)
            for rows in tsi_groups:
                s = int(tsi[rows[0]])
                m2[rows] = fl.slot_state[s][ks[rows], 1]
            tgt_slot_g = slot_query_log_g(lvl, m2, d, h).astype(np.float32)
            tgt_slot_g[~tgt_obs_k] = _F32_ZERO

    meta = {
        "selection_method": "full",
        "placebo": bool(placebo),
        "augment": bool(augment),
        "n_items_requested": B0,
        "n_items": int(B),
        "placebo_no_donor": n_no_donor,
        "placebo_dropped": dropped,
    }
    if audit_info is not None:
        meta["audit"] = audit_info
    if csel is not None:
        excl = csel.excl                     # the batch's econ_excl is per slot, like every context array
    out = {
        "tgt_x": tgt_x, "tgt_mask": tgt_mask, "tgt_q": tgt_q, "tgt_cat": tgt_cat,
        "ctx_x": blk.get("ctx_x"), "ctx_mask": blk.get("ctx_mask"), "ctx_valid": valid,
        "ctx_q": blk.get("ctx_q"), "ctx_cat": blk.get("ctx_cat"), "ctx_dt": blk.get("ctx_dt"), "ctx_bar": blk.get("ctx_bar"),
        "pair_z": blk.get("pair_z"), "pair_obs": blk.get("pair_obs"),
        "tgt_pair_z": tgt_pair_z, "tgt_pair_obs": tgt_pair_obs,
        "queries": queries, "y": y, "y_valid": y_valid, "scale": scale, "econ_excl": excl,
        "n_pooled": valid.sum(1).astype(np.int32),
        "asof": asof, "target_sid": tsid, "placebo_asof": donor_asof,
        "meta": meta, "ctx_scale_state": blk.get("ctx_scale_state"), "tgt_scale_state": tgt_scale_state,
    }
    if cfg.fresh_pairs:
        for key in FRESH_KEYS:
            out[key] = blk.get(key)
    if tgt_slot_g is not None:
        out[SLOT_KEY] = tgt_slot_g
    if B and getattr(prepared.streams[tsid[0]], "close_position", None) is not None:
        # ks points to the exact visible target bar used for tgt_x, including at live cutoffs.
        out["close_position"] = np.fromiter(
            (prepared.streams[s].close_position[k] for s, k in zip(tsid, ks)), dtype=np.float64, count=B)
    if path_labels and with_labels and B:
        out["mae"] = path_mae
    if external is not None:
        out["ext"] = external.features(tsid, asof)
    if xs_stat is not None:
        out[XS_KEYS[0]], out[XS_KEYS[1]] = xs_stat, xs_n
    if cap > 0:                              # the cap's bookkeeping keys (CAP_KEYS): whenever the key is set
        truncated = n_eligible > cap
        cols = (
            np.broadcast_to(np.arange(pc.n, dtype=np.int32), (B, pc.n)).copy()
            if csel is None
            else np.where(csel.has, csel.cols, -1).astype(np.int32)
        )
        out["ctx_truncated"], out["ctx_n_eligible"], out["ctx_cols"] = truncated, n_eligible.astype(np.int32), cols
        meta["context_max"], meta["context_truncated"] = cap, int(truncated.sum())
    if need is not None:                     # reduced batch: the context arrays that were not asked for do not exist
        out = {k: v for k, v in out.items() if v is not None}
        if CTX_ANY_KEY in blk:
            out[CTX_ANY_KEY] = blk[CTX_ANY_KEY]
    return out


# --------------------------------------------------------------------------- placebo audit
def _tv(a: np.ndarray, b: np.ndarray, n_bins: int) -> float:
    if a.size == 0 or b.size == 0:
        return float("nan")
    pa = np.bincount(a, minlength=n_bins) / a.size
    pb = np.bincount(b, minlength=n_bins) / b.size
    return float(0.5 * np.abs(pa - pb).sum())


def _thin(a: np.ndarray, limit: int = 400_000) -> np.ndarray:
    step = max(1, int(np.ceil(a.size / limit)))
    return a[::step]


def placebo_audit(batches: Sequence[dict], tolerances: Mapping[str, float] | None = None) -> dict:
    """the evaluation protocol validity metrics for placebo batches built with ``placebo=True, audit=True``.

    Compares the donor (placebo) context against the real-time context of the same items:
    KS of the standardized-return marginal, missingness-rate difference, weekday / hour-of-day total variation
    between ``asof`` and ``placebo_asof``, vol_ratio-bucket total variation, and donor coverage."""
    tol = dict(PLACEBO_TOLERANCES)
    if tolerances is not None:
        tol.update(tolerances)
    real_ret, don_ret = [], []
    real_ms = real_cells = don_ms = don_cells = 0
    asof_all, pasof_all, vr_r, vr_d = [], [], [], []
    n_items = n_no_donor = 0
    for b in batches:
        meta = b["meta"]
        if not meta.get("placebo") or "audit" not in meta:
            raise ValueError("placebo_audit needs batches built with placebo=True and audit=True")
        a = meta["audit"]
        n_items += int(meta["n_items"])
        n_no_donor += int(meta["placebo_no_donor"])
        if meta["n_items"] == 0:
            continue
        if "ctx_x" not in b or "ctx_mask" not in b:
            raise ValueError("placebo_audit needs batches containing 'ctx_x' and 'ctx_mask'")
        real_ret.append(a["real_ret"])
        don_ret.append(b["ctx_x"][..., 0][b["ctx_mask"]].astype(np.float32))
        real_ms += a["real_mask_sum"]
        real_cells += a["real_cells"]
        don_ms += int(b["ctx_mask"].sum())
        don_cells += int((~b["econ_excl"]).sum() * b["ctx_mask"].shape[-1])
        asof_all.append(b["asof"])
        pasof_all.append(b["placebo_asof"])
        vr_r.append(a["vr_real"])
        vr_d.append(a["vr_donor"])
    total = n_items + n_no_donor
    out = {
        "n_items": n_items, "n_no_donor": n_no_donor,
        "coverage": (n_items / total) if total else float("nan"),
    }
    if not asof_all:
        out.update(
            ks_ret=float("nan"), miss_real=float("nan"), miss_donor=float("nan"), miss_diff=float("nan"),
            weekday_tv=float("nan"), hour_tv=float("nan"), vr_bucket_tv=float("nan"),
        )
        out["checks"] = {k: False for k in PLACEBO_TOLERANCES}
        out["valid"] = False
        out["tolerances"] = tol
        return out
    rr, dr = _thin(np.concatenate(real_ret)), _thin(np.concatenate(don_ret))
    out["ks_ret"] = float(ks_2samp(rr, dr).statistic) if rr.size and dr.size else float("nan")
    out["miss_real"] = 1.0 - real_ms / max(real_cells, 1)
    out["miss_donor"] = 1.0 - don_ms / max(don_cells, 1)
    out["miss_diff"] = abs(out["miss_real"] - out["miss_donor"])
    asof_a, pasof_a = np.concatenate(asof_all), np.concatenate(pasof_all)
    out["weekday_tv"] = _tv(((asof_a // DAY_NS) + 3) % 7, ((pasof_a // DAY_NS) + 3) % 7, 7)
    out["hour_tv"] = _tv((asof_a // HOUR_NS) % 24, (pasof_a // HOUR_NS) % 24, 24)
    out["vr_bucket_tv"] = _tv(np.concatenate(vr_r).astype(np.int64), np.concatenate(vr_d).astype(np.int64), 3)
    checks = {
        "ks_ret": out["ks_ret"] <= tol["ks_ret"],
        "miss_diff": out["miss_diff"] <= tol["miss_diff"],
        "weekday_tv": out["weekday_tv"] <= tol["weekday_tv"],
        "hour_tv": out["hour_tv"] <= tol["hour_tv"],
        "vr_bucket_tv": out["vr_bucket_tv"] <= tol["vr_bucket_tv"],
        "min_coverage": out["coverage"] >= tol["min_coverage"],
    }
    out["checks"] = {k: bool(v) for k, v in checks.items()}
    out["valid"] = bool(all(checks.values()))
    out["tolerances"] = tol
    return out
