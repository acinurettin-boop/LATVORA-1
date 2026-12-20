"""Causal per-stream features.

Everything here is a causal recursion over a stream's own bars: the value at bar ``k`` only depends on bars
``0..k``.  Because availability is monotone (store prefix property) any as-of view is a prefix of the stream, so
computing the recursion once over all bars gives exactly what the as-of view would give (tests: bit-equal when
bars after ``t`` are perturbed or removed).

    r_k   = log(C_k / C_{k-1})
    var_k = bias-corrected EWMA(r^2, halflife)          vol_k = max(sqrt(var_k), floor)
    prev_k = vol_{k-1}; the bar is an input/target only if (k - 1) >= vol_warmup_bars   (warm-up rule)
    f0 ret      clip(r_k / prev_k)
    f1 range    clip(log(H/L) / prev_k)
    f2 body     clip(log(C/O) / prev_k)
    f3 gap      clip(log(O_k / C_{k-1}) / prev_k)
    f4 relvol   clip(log(V_k / EWMA_{<k}(V>0)))
    f5 vol_present, f6 ohlc_present
    f7 gap_obs  log1p((event_k - event_{k-1}) / bar_seconds - 1)
    f8 vol_ratio clip(log(vol_fast_{k-1} / vol_slow_{k-1}))

Volatility estimator (``feature.vol_estimator``).  ``"close"`` (default, the contract above): the per-bar variance
is ``r_k^2``.  ``"yang_zhang"`` (family D): the per-bar variance is the Yang-Zhang combination
of the OHLC components ``o = log(O_k / C_{k-1})``, ``c = log(C_k / O_k)``, ``u = log(H_k / O_k)``, ``d = log(L_k / O_k)``,
Rogers-Satchell ``rs = u (u - c) + d (d - c)``:

    bar_var_k = o^2 + k_yz * c^2 + (1 - k_yz) * rs

and a bar without OHLC falls back to ``r_k^2`` for that bar (``PreparedStream.vol_fallback``).  The variance is the same
bias-corrected EWMA over the same bars with the same half-life and warm-up; ``vol_k`` (z-standardisation, ``scale``,
f0-f3 denominators, f8) is its square root, floored.  Everything stays a causal recursion over bars <= k.

Extra scale features (``feature.extra_scale_features=true``; F = 12, appended after f8, bar k's own EWMA state):
    f9  vr_fast_mid  clip(log(var_fast_k / var_mid_k))     half-lives (vol_fast, vol_halflife)      = 5 / 20
    f10 vr_mid_slow  clip(log(var_mid_k / var_slow_k))     half-lives (vol_halflife, vol_slow)      = 20 / 60
    f11 gk_ratio     clip(log(gk_k / var_mid_k))           Garman-Klass per-bar variance over the EWMA variance; 0 if no OHLC
(variances = vol^2 of the chosen estimator; clip = ``feature.clip_vr``).  ``PreparedStream.scale_state`` always holds
f9 (the latest 5/20 log-variance ratio) for the sampler's ``ctx_scale_state`` / ``tgt_scale_state``.

Calendar-time HAR scale state (``feature.calendar_har=true``).  The half-lives above are
counted in BARS, so an intraday model (15 m: 20 bars = 5 hours) has no daily / weekly / monthly volatility memory.  With
the key on, every stream also carries ``har_state f32[K, 3]``:

    har_j(k) = clip(log(var_Tj(k) / vol_k^2), +-clip_vr),   var_Tj = the same bias-corrected EWMA of the same per-bar
               variance (close or Yang-Zhang) with half-life  max(1, T_j * 86400 / bar_seconds)  bars

``T = feature.har_halflife_days`` (default 1, 7, 30 days: the day / week / month components of the HAR-RV model, in
calendar time so that every resolution gets the same memory in seconds).  It is a causal recursion over bars <= k like
everything else, 0 where the bar is not observed, and it enters the model as three extra QUERY scalars of the target and of
each context (appended after the seasonality scalars; ``n_q`` += 3), so the per-bar feature matrices, the encoder and the
scale branch's ratio inputs do not change; the scale MLP reads ``tgt_q``.  For a calendar with closed sessions the bar count
of a day is smaller than 86400 / bar_seconds, so the memory is longer in trading time (stated limit, not a defect).

Rough log-volatility state (``feature.rough_vol_features=true``).  Every stream carries ``rough_state f32[K, 5]``:
four bias-corrected EWMAs of per-bar log-volatility ``0.5 * log(max(v_k, vol_floor^2))`` at geometric half-lives
``ROUGH_HALFLIVES = (1.5, 6, 24, 96)`` bars expressed as ``clip(2 * (E_hl[log sigma_bar] - log vol_k), +-clip_vr)``, plus
volatility-of-volatility ``clip(log(max(EWMA_20(|Delta log sigma_bar|), 1e-4) / 0.5), +-clip_vr)``.  Causal over bars <= k,
missing/non-finite per-bar variances excluded from the EWMA weights, 0 where not observed; enters ``q`` after HAR and
before RV (``n_q`` += 5).

List lengths.  The NUMBER of memory scales is configuration, not a constant: with the element on,
``feature.har_halflife_days`` and ``feature.rv_halflife_bars`` (L26, below) may hold any number >= 1 of distinct positive
half-lives; the state has one column per entry (L26: plus the presence column) and ``n_q`` follows -- "three" / ``S_HAR``
and "four" / ``S_RV`` in this text are the widths of the default lists.  A repeated half-life is refused (it would be a
duplicate column).  Two DIFFERENT calendar half-lives can still resolve to the same number of bars for long bars (the
floor ``max(1, T * 86400 / bar_seconds)``: 1 and 7 days are both one bar of a weekly stream); the columns are then equal,
the values are what they always were, and ``prepare`` warns once per bar size (:func:`har_duplicate_rungs`).  With the
element off the list is not read; a list of another length than the default is then refused (it would size columns that do
not exist), as it always was.

Intraday realised-variance state (``feature.rv_store`` = path of an intraday store).  A daily
model only sees daily bars; with the key set, ``prepare`` also opens that store and every stream whose instrument has a
stream there (finer bar size) carries ``rv_state f32[K, 4]``:

    RV_k  = sum r_j^2 over the intraday bars j with close in (close_{k-1}, close_k] AND available_j <= available_k
            (r_j = intraday close-to-close log return; a return whose previous intraday bar is missing is skipped)
    c_k   = n_j * intraday_bar_seconds / (close_k - close_{k-1});   RV_k missing if c_k < 0.5, else RV_k / c_k
    rv_i(k) = clip(log(EWMA_hl_i(RV)_k / vol_k^2), +-clip_vr)  for hl_i in ``feature.rv_halflife_bars`` (bars of the stream,
            bias-corrected, missing RV bars excluded like the volume EWMA);   column 4 = RV present at bar k (0/1)

Causal (bars <= k of both stores), 0 where the bar is not observed or no RV exists yet; unmatched streams get zeros.  It
enters the model like L24: four extra QUERY scalars of the target and every context (after L24's / rough), ``n_q`` += 4.  The
intraday store's ``data_version`` enters ``Prepared.feature_hash`` (:func:`prepared_feature_hash`).

Multi-resolution variance ladder (``feature.ladder=true``; the definition
is the module text of ``rmf/ladder.py``).  Every stream carries ``ladder_state f32[K, R + 1]``: one rung per half-life ``T`` of
``feature.ladder_halflife_seconds`` (seconds; any number R >= 1 of them) = ``clip(log(E_T^f(k) * (b / f) / vol_k^2))`` from the
finest stream ``f <= T`` of the SAME instrument that is current at bar k (the stream itself, or a bound finer source), and a
presence flag (1 iff a finer source feeds a rung at k).  The finer stores are bound by ROLE, not through the feature config:
``prepare(store, cfg, sources={bar_seconds: Store})`` (a run: ``panels[].sources``; inference: ``api.predict(sources=...)``).
Without a source every stream gets its own-stream rungs (``T >= bar_seconds``; the columns of shorter rungs are 0) and
presence 0 -- with ``T = 86400 * feature.har_halflife_days`` exactly L24's ``har_state``.  It enters the model like L24 / L26:
``R + 1`` extra QUERY scalars of the target and every context, after L26's and BEFORE L31's (so the funding columns stay
last), ``n_q`` += R + 1.  ``Prepared.feature_hash`` then also covers, per bound source, role, bar size and ``data_version``
(never a path).

Realised funding-rate state (``feature.funding_table`` = path of the funding event table, ``data/funding/funding.parquet``;
the evaluation protocol A13).  The table holds the REALISED funding events of the USD-M perpetual of a
spot instrument (key ``instrument_id`` = the spot instrument id, e.g. ``CRYPTO:BTC:USDT``; ``available_at = funding_time +
60 s``); a stream whose instrument (``split_stream_id``) is in the table carries ``funding_state f32[K, 4]``.  Per event
``e`` (time ``t_e`` = ``funding_time``, interval ``I_e`` hours, rate ``r_e``):

    x_e   = clip(r_e * 8 / I_e * 1e4, +-FUNDING_CLIP_BPS)        8-hour-equivalent rate in bps
    E_T,e = sum_{i<=e} 0.5^((t_e - t_i) / T) x_i / sum_{i<=e} 0.5^((t_e - t_i) / T)   (event-weighted, calendar half-life T)

and at bar k (as-of = ``available_k``), with ``j`` = the latest event with ``available_at_j <= available_k``:

    col 0 = x_j,  col 1 = E_{3 d, j},  col 2 = E_{30 d, j},  col 3 = 1 if available_k - t_j <= 3 * I_j hours else 0

(the ratio of an event-weighted EWMA does not change between events, so cols 0-2 are the state at the latest known event;
no value is ever formed from an event after the as-of).  Before the first known event and for an unmatched stream the row
is 0 (presence 0).  The predicted (indicative) rate is not in the table and never used.  It enters the model like L26: four
extra QUERY scalars of the target and every context, appended LAST (after L24 / L26), ``n_q`` += 4; ``net.loc_funding``
reads the target's four.  The table's content hash (sha256 of the file) enters ``Prepared.feature_hash``.  Seal: the
features are read through the bars' ``available`` only, so a store cut at its seal reads no event at/after it.

Intraday volatility periodicity (``feature.slot_season=true``; Andersen-Bollerslev).  Every
bar has a calendar SLOT given by its close time (UTC): hour of week (168 slots, Monday 00 = 0) for bars with
3600 <= bar_seconds < 86400, time of day (``ceil(86400 / bar_seconds)`` slots, e.g. 96 for 15 m) for shorter bars; daily or
longer bars have no slot (the element is inactive: factor 1).  That rule is ``feature.slot_layout="auto"`` (the default);
the key lets any bar size choose its slots (:func:`slot_layout`): ``"hour_of_week"`` (168 slots for
every bar size -- a weekday effect for sub-hour bars, the day of the week for daily bars), ``"time_of_day"`` (``max(1,
ceil(86400 / bar_seconds))`` slots for every bar size, e.g. 6 for 4-hour bars) or ``"none"`` (no slot: factor 1).  Every
stream carries ``slot_state f64[K, 2]``:

    e_k   = m_{slot(k)}(k) = bias-corrected EWMA of |f0| over the contributing bars of slot(k) up to and including k
            (half-life ``feature.slot_halflife_days`` in the slot's own occurrences: days for time-of-day slots, days / 7 for
            hour-of-week slots, floor 1; under an explicit layout the same calendar time in the slot's contributing bars,
            :func:`slot_halflife_occurrences`); a bar contributes iff it is observed (past warm-up) and its previous bar closed
            exactly one bar earlier (a gap return spans several slots); NaN where bar k does not contribute
    m2_k  = mean over the slots that have a value at k of m_s(k)^2 (NaN while no slot has one)

``m_s(k)`` = ``e`` at the latest contributing bar ``<= k`` of slot ``s``.  The seasonal factor of slot ``s`` at bar ``k`` is
``g_s(k) = m_s(k) / sqrt(m2_k)`` (1 for a slot without a value): normalised so that the seasonal VARIANCE factors average to
exactly 1 over the slots (the model's ``vol_k`` is an EWMA of the squared returns of every slot).  The sampler turns it into
the horizon factor of a query, :func:`slot_season_log_g`.  Causal: both columns are prefix recursions (bars <= k).
The horizon factor samples a nominal UTC grid. On a sessioned market the grid can land during a closure, where a slot
without a historical level contributes one. Labels use the target's realized bar counter and a separate elapsed-span guard.

With ``yang_zhang`` the selection / evaluation metric must still be the evaluation protocol sCRPS = CRPS / (vol_k sqrt(h)) with the
scorer's close-to-close EWMA: ``PreparedStream.vol_ref`` carries that standardiser (None for the close estimator, where
``vol`` already is it); the trainer's selection pass uses it, the model itself standardises by ``vol``.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from . import ladder as _ladder
from ._timestamps import elapsed_ns
from .ids import MetaTable, split_stream_id
from .store import Store, first_release

FEATURE_NAMES = ("ret", "range", "body", "gap", "relvol", "vol_present", "ohlc_present", "gap_obs", "vol_ratio")
F = len(FEATURE_NAMES)  # the base contract: 9 columns
EXTRA_FEATURE_NAMES = ("vr_fast_mid", "vr_mid_slow", "gk_ratio")  # f9..f11, only with feature.extra_scale_features
F_EXTRA = len(EXTRA_FEATURE_NAMES)
F_ALL = F + F_EXTRA  # 12
FEATURE_NAMES_ALL = FEATURE_NAMES + EXTRA_FEATURE_NAMES
VOL_ESTIMATORS = ("close", "yang_zhang")
S_QUERY = 5  # age, avail_lag, log(bar_s)/16, log annualised vol, window observed fraction
S_HAR = 3  # feature.calendar_har (L24): log variance ratios of the day / week / month calendar-time EWMAs to vol_k^2
S_ROUGH = 5  # feature.rough_vol_features: 4 Markovian log-vol scales (hl=1.5,6,24,96) + VoV (EWMA |Delta log sigma|)
ROUGH_HALFLIVES = (1.5, 6.0, 24.0, 96.0)
ROUGH_VOL_FLOORS = ("absolute", "relative")   # feature.rough_vol_floor
ROUGH_REL_FLOOR = 0.1                          # "relative": a bar's sigma is at least 0.1 x the causal vol_k
ROUGH_CLOSE_CENTER = 1.2703628454614782        # -2 E[log|u|], u ~ N(0,1): centres the close-return columns at 0


def rough_floor2(cfg, vol):
    """Per-bar variance floor of the rough state: ``vol_floor^2`` ("absolute", the earlier rule; a flat close then
    sits at log(1e-6) and saturates the columns), or also ``(0.1 * vol_k)^2`` ("relative"; ``vol_k`` is causal)."""
    v_floor2 = float(cfg.vol_floor) ** 2
    if getattr(cfg, "rough_vol_floor", "absolute") != "relative":
        return v_floor2
    with np.errstate(invalid="ignore", over="ignore"):
        return np.fmax(v_floor2, (ROUGH_REL_FLOOR * np.asarray(vol, dtype=np.float64)) ** 2)


def rough_center(cfg) -> float:
    """Offset added to the four level columns: with the relative floor and squared close returns, the Jensen bias
    ``2 E[log|u|] = -1.27`` is removed so a constant-volatility series sits at 0 instead of -1.27."""
    if getattr(cfg, "rough_vol_floor", "absolute") == "relative" and getattr(cfg, "vol_estimator", "close") == "close":
        return ROUGH_CLOSE_CENTER
    return 0.0
ROUGH_VOV_HALFLIFE = 20.0
ROUGH_NAMES = ("rfsv_1p5", "rfsv_6", "rfsv_24", "rfsv_96", "rfsv_vov")
S_RV = 4  # feature.rv_store (L26): log ratios of three EWMAs of intraday realised variance to vol_k^2 + RV presence
# (S_HAR / S_RV are the widths of the DEFAULT lists; the width of a run is len(feature.har_halflife_days) /
#  len(feature.rv_halflife_bars) + 1 -- FeatureConfig.har_width / rv_width, Prepared.har_width / rv_width)
HAR_NAMES_DEFAULT = ("har_day", "har_week", "har_month")  # column names of a 3-rung HAR state (artifact feature schema)
SLOT_LAYOUTS = ("auto", "hour_of_week", "time_of_day", "none")  # feature.slot_layout (L29)
RV_MIN_COVERAGE = 0.5  # L26 definition: RV_k is missing when fewer than half of the interval's intraday returns exist
S_FUND = 4  # feature.funding_table (L31): latest 8h-equivalent rate, its 3 d / 30 d event EWMAs (bps) + presence; LAST in q
FUNDING_CLIP_BPS = 100.0  # L31 definition: bound of the 8h-equivalent rate in bps (pre-2025 table: 0.06 % of events beyond)
FUNDING_HALFLIFE_DAYS = (3.0, 30.0)  # L31 definition: calendar half-lives of the event-weighted EWMAs (columns 1, 2)
FUNDING_PRESENCE_INTERVALS = 3.0  # L31 definition: presence = latest event at most 3 of its own intervals old at the as-of
FUNDING_COLUMNS = ("instrument_id", "funding_time", "available_at", "funding_interval_hours", "funding_rate")
S_SEASON = 4  # feature.seasonality: sin/cos of the UTC hour of day and of the weekday of asof

_CACHE_LOCK = threading.Lock()


def _check_pos_finite(name: str, val) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"feature.{name} must be a positive finite number, got {val!r}")
    f = float(val)
    if not (f > 0.0 and math.isfinite(f)):
        raise ValueError(f"feature.{name} must be a positive finite number, got {val!r}")
    return f


def _as_utc_ns(col) -> np.ndarray:
    """Convert int64 ns or pandas/numpy datetime64 (any unit, naive or tz-aware) to int64 UTC nanoseconds."""
    dt = getattr(col, "dtype", None)
    if dt is not None and str(dt).startswith("datetime64"):
        if getattr(dt, "tz", None) is not None:
            col = (col.dt.tz_convert("UTC").dt.tz_localize(None)
                   if hasattr(col, "dt") else col.tz_convert("UTC").tz_localize(None))
        arr = col.astype("datetime64[ns]").to_numpy() if hasattr(col, "to_numpy") else np.asarray(col, dtype="datetime64[ns]")
        return np.asarray(arr, dtype="datetime64[ns]").view(np.int64)
    arr = np.asarray(col)
    if np.issubdtype(arr.dtype, np.datetime64):
        return arr.astype("datetime64[ns]").view(np.int64)
    return np.asarray(arr, dtype=np.int64)


def source_checkout_root(module_file: str | os.PathLike | None = None) -> Path | None:
    """The repository root (``the repository root``) when this module is imported from a source checkout -- i.e.
    ``<root>/rmf/src/rmf/<this file>`` with ``<root>/rmf/pyproject.toml`` next to it -- else None (an installed package:
    ``parents[3]`` of ``site-packages/rmf/features.py`` is the virtual environment's directory, never a data root)."""
    here = Path(module_file if module_file is not None else __file__).resolve()
    if len(here.parents) < 4:
        return None
    root = here.parents[3]
    if (root / "rmf" / "src" / "rmf" / here.name).resolve() == here and (root / "rmf" / "pyproject.toml").is_file():
        return root
    return None


# Base of RELATIVE data paths in feature keys (feature.rv_store, feature.funding_table, a source store's path):
# a source checkout keeps the repository root (the research configs hold repository-relative paths and keep working
# unchanged); an installed package has no repository, and a relative path resolves against the caller's current
# working directory -- the same rule as ``panels[].path``.  Read at call time (tests set it).
REPO_ROOT = source_checkout_root()  # the repository root in a checkout; None when installed


def data_root() -> Path:
    """The base of a relative data path: :data:`REPO_ROOT` in a source checkout, else the current working directory."""
    return REPO_ROOT if REPO_ROOT is not None else Path.cwd()


def _base_text() -> str:
    return "the repository root" if REPO_ROOT is not None else "the working directory (installed package)"


DAY_NS = 86_400 * 1_000_000_000
HOUR_NS = 3_600 * 1_000_000_000
WEEK_HOURS = 168  # L29: hour-of-week slots of bars with 3600 <= bar_seconds < 86400
SLOT_WEEK_SHIFT_HOURS = 72  # 1970-01-01 was a Thursday: + 3 days puts Monday 00:00 UTC at slot 0 (as season_scalars)
SLOT_KEY = "tgt_slot_g"  # L29 batch key f32[B, Q] = log G (only with feature.slot_season)
YEAR_SECONDS = 365.25 * 86400.0  # definition of the annualisation factor (not an experiment setting)
FEATURE_CODE_VERSION = "features-v1"
FEATURE_CODE_VERSION_SCALE = "features-v2"  # hash tag of configs that use yang_zhang and/or the extra scale features
GK_COEF = 2.0 * np.log(2.0) - 1.0  # Garman-Klass: 0.5 log(H/L)^2 - (2 ln 2 - 1) log(C/O)^2 (a definition)


@dataclass(frozen=True)
class FeatureConfig:
    vol_halflife_bars: float
    vol_fast_halflife: float
    vol_slow_halflife: float
    vol_warmup_bars: int
    vol_floor: float
    volume_halflife_bars: float
    clip_ret: float
    clip_range: float
    clip_body: float
    clip_gap: float
    clip_vol: float
    clip_vr: float
    # ---- family D; the defaults reproduce the base contract exactly
    vol_estimator: str = "close"
    k_yz: float = 0.34
    extra_scale_features: bool = False
    # ---- L1 (query scalars only; the per-bar feature matrices do not change)
    seasonality: bool = False
    # ---- L24 calendar-time HAR scale state (query scalars; the per-bar feature matrices do not change)
    calendar_har: bool = False
    har_halflife_days: tuple = (1.0, 7.0, 30.0)
    # ---- L26 intraday realised-variance state (query scalars; "" = off)
    rv_store: str = ""
    rv_halflife_bars: tuple = (1.0, 5.0, 22.0)
    # ---- L29 intraday volatility periodicity (a [B, Q] horizon factor of the scale branch; the matrices do not change)
    slot_season: bool = False
    slot_halflife_days: float = 28.0
    slot_layout: str = "auto"  # which calendar slots a bar size uses (SLOT_LAYOUTS; "auto" = the rule by bar size)
    # ---- L31 realised funding-rate state (query scalars; "" = off)
    funding_table: str = ""
    # ---- L35 multi-resolution variance ladder (query scalars: R rungs + presence; the finer stores are bound by role)
    ladder: bool = False
    ladder_halflife_seconds: tuple = _ladder.LADDER_HALFLIFE_SECONDS
    # ---- causal 4-factor Markovian rough log-volatility + VoV query scalars (default off, hash-neutral)
    rough_vol_features: bool = False
    # flat-close floor of the rough state (ROUGH_VOL_FLOORS; "absolute" = the earlier rule, hash-neutral)
    rough_vol_floor: str = "absolute"
    # Auxiliary sign readout only. Never append a column to the neural input.
    close_position: bool = False

    def __post_init__(self):
        # Validate base numeric fields without rewriting their int/float representation (preserves legacy hash neutrality)
        for fname in (
            "vol_halflife_bars", "vol_fast_halflife", "vol_slow_halflife",
            "vol_floor", "volume_halflife_bars",
            "clip_ret", "clip_range", "clip_body", "clip_gap", "clip_vol", "clip_vr",
        ):
            _check_pos_finite(fname, getattr(self, fname))
        if isinstance(self.vol_warmup_bars, (bool, np.bool_)) or not isinstance(self.vol_warmup_bars, (int, np.integer)):
            raise ValueError(f"feature.vol_warmup_bars must be an integer >= 1, got {self.vol_warmup_bars!r}")
        if int(self.vol_warmup_bars) < 1:
            raise ValueError(f"feature.vol_warmup_bars must be >= 1 (vol[0] is NaN), got {self.vol_warmup_bars!r}")
        object.__setattr__(self, "vol_warmup_bars", int(self.vol_warmup_bars))

        for bname in ("extra_scale_features", "seasonality", "calendar_har", "slot_season", "ladder", "rough_vol_features", "close_position"):
            val = getattr(self, bname)
            if not isinstance(val, (bool, np.bool_)):
                raise ValueError(f"feature.{bname} must be a bool, got {val!r}")
            object.__setattr__(self, bname, bool(val))

        # any number >= 1 of distinct positive half-lives (seconds); the order given is the column order
        object.__setattr__(self, "ladder_halflife_seconds", _ladder.ladder_halflives(self.ladder_halflife_seconds))
        if not isinstance(self.funding_table, str):
            raise ValueError(f"feature.funding_table must be a string (\"\" = off), got {self.funding_table!r}")
        object.__setattr__(self, "slot_halflife_days", _check_pos_finite("slot_halflife_days", self.slot_halflife_days))
        if self.slot_layout not in SLOT_LAYOUTS:
            raise ValueError(f"feature.slot_layout must be one of {SLOT_LAYOUTS}, got {self.slot_layout!r}")
        if not isinstance(self.rv_store, str):
            raise ValueError(f"feature.rv_store must be a string (\"\" = off), got {self.rv_store!r}")

        # the memory-scale lists: any number >= 1 of distinct positive half-lives while the element is on (one column per
        # entry); with the element off the list is unused and only the default length is accepted (the earlier contract)
        for name, on, n_default, unit, switch in (
                ("har_halflife_days", bool(self.calendar_har), S_HAR, "days", "feature.calendar_har=true"),
                ("rv_halflife_bars", bool(self.rv_store), S_RV - 1, "bars", "feature.rv_store")):
            raw = getattr(self, name)
            try:
                if any(isinstance(x, (bool, np.bool_)) for x in raw):
                    raise TypeError
                vals = tuple(float(x) for x in raw)
            except (TypeError, ValueError):
                raise ValueError(f"feature.{name} must be a list of positive numbers, got {raw!r}") from None
            object.__setattr__(self, name, vals)
            if len(vals) < 1 or not all(x > 0 and math.isfinite(x) for x in vals):
                raise ValueError(f"feature.{name} must be at least one positive number ({unit}), got {vals!r}")
            if len(set(vals)) != len(vals):
                dup = sorted({x for x in vals if vals.count(x) > 1})
                raise ValueError(f"feature.{name} holds the half-life(s) {dup} more than once: every entry is one column "
                                 f"of the state, a repeated rung would be a duplicate column (got {vals!r})")
            if not on and len(vals) != n_default:
                raise ValueError(f"feature.{name} must be {n_default} positive numbers while the element is off (the list "
                                 f"is not read then); a list of another length needs {switch}, got {vals!r}")
        if self.vol_estimator not in VOL_ESTIMATORS:
            raise ValueError(f"feature.vol_estimator must be one of {VOL_ESTIMATORS}, got {self.vol_estimator!r}")
        if isinstance(self.k_yz, (bool, np.bool_)) or not (math.isfinite(float(self.k_yz)) and 0.0 <= float(self.k_yz) <= 1.0):
            raise ValueError(f"feature.k_yz must lie in [0, 1], got {self.k_yz!r}")

    @classmethod
    def from_config(cls, cfg: dict) -> "FeatureConfig":
        f = cfg["feature"]
        # absent from configurations written before L24 / L26 / L29 / L31 / L35 -> the default
        optional = {"calendar_har", "har_halflife_days", "rv_store", "rv_halflife_bars", "slot_season", "slot_halflife_days",
                    "slot_layout", "funding_table", "ladder", "ladder_halflife_seconds", "rough_vol_features",
                    "rough_vol_floor", "close_position"}
        fields = {k: f[k] for k in cls.__dataclass_fields__ if k in f or k not in optional}
        train = cfg.get("train", {})
        if train.get("ternary_direction") in ("close_position", "price_regime") and train.get("rel_stage") == "joint":
            fields["close_position"] = True
        return cls(**fields)

    def _drop_neutral(self, d: dict) -> dict:
        """Remove the L24 / L26 / L29 / L31 / L35 keys at their default (``off``) state; lists for the tuples otherwise."""
        if not self.close_position:
            d.pop("close_position")
        if not self.rough_vol_features:
            d.pop("rough_vol_features")
        if not self.rough_vol_features or self.rough_vol_floor == "absolute":
            d.pop("rough_vol_floor")
        if not self.funding_table:
            d.pop("funding_table")
        if not self.ladder:
            d.pop("ladder")
            d.pop("ladder_halflife_seconds")
        else:
            d["ladder_halflife_seconds"] = list(d["ladder_halflife_seconds"])
        if not self.slot_season:
            d.pop("slot_season")
            d.pop("slot_halflife_days")
        if not self.slot_season or self.slot_layout == "auto":
            d.pop("slot_layout")  # neutral at "auto" (the rule every earlier configuration had) and unused when off
        if not self.calendar_har:
            d.pop("calendar_har")
            d.pop("har_halflife_days")
        else:
            d["har_halflife_days"] = list(d["har_halflife_days"])
        if not self.rv_store:
            d.pop("rv_store")
            d.pop("rv_halflife_bars")
        else:
            d["rv_halflife_bars"] = list(d["rv_halflife_bars"])
        return d

    def to_dict(self) -> dict:
        """The serialised form (artifact ``configs["feature"]``): ``asdict`` without the L24 / L26 / L29 keys at their default, so
        the artifacts and model ids of configurations without the elements do not change."""
        return self._drop_neutral(asdict(self))

    @property
    def n_features(self) -> int:
        """Width of ``PreparedStream.X``: 9 (base contract) or 12 with ``extra_scale_features``."""
        return F_ALL if self.extra_scale_features else F

    @property
    def feature_names(self) -> tuple:
        return FEATURE_NAMES_ALL if self.extra_scale_features else FEATURE_NAMES

    @property
    def ladder_width(self) -> int:
        """Query-scalar columns of the ladder (L35): ``R + 1`` (rungs + presence flag) when on, else 0."""
        return len(self.ladder_halflife_seconds) + 1 if self.ladder else 0

    @property
    def har_width(self) -> int:
        """Query-scalar columns of the calendar HAR state (L24): one per entry of ``har_halflife_days`` when on, else 0."""
        return len(self.har_halflife_days) if self.calendar_har else 0

    @property
    def rv_width(self) -> int:
        """Query-scalar columns of the intraday RV state (L26): one per entry of ``rv_halflife_bars`` plus the presence
        column when on, else 0."""
        return len(self.rv_halflife_bars) + 1 if self.rv_store else 0

    @property
    def rough_width(self) -> int:
        """Query-scalar columns of the causal rough log-volatility + VoV state (5 when on, else 0)."""
        return S_ROUGH if self.rough_vol_features else 0

    @property
    def n_q(self) -> int:
        """Width of the query scalars: 5, + 4 with ``seasonality``, + ``len(har_halflife_days)`` (3) with ``calendar_har``,
        + 5 with ``rough_vol_features``, + ``len(rv_halflife_bars) + 1`` (4) with ``rv_store``, + R + 1 with ``ladder``,
        + 4 with ``funding_table`` (last)."""
        return (S_QUERY + (S_SEASON if self.seasonality else 0) + self.har_width + self.rough_width
                + self.rv_width + self.ladder_width + (S_FUND if self.funding_table else 0))

    def hash(self) -> str:
        """Hash of the feature CONFIG.  With ``rv_store`` / ``funding_table`` / ``ladder`` set the data the features depend on
        also includes the intraday store / the funding table / the bound finer sources: :func:`prepared_feature_hash`
        (= ``Prepared.feature_hash``) adds the store's ``data_version`` / the table's content hash / per source role, bar
        size and ``data_version`` (the source PATH is not part of the feature config and of no hash)."""
        d = asdict(self)
        if not self.seasonality:
            d.pop("seasonality")  # neutral at the default: earlier configurations keep their hash
        # neutral at the default (L24 / L26 / L29 / L35): the half-lives are unused then
        d = self._drop_neutral(d)
        if self.vol_estimator == "close" and not self.extra_scale_features:
            # legacy-neutral: a configuration that cannot differ from the base contract hashes exactly as before
            for k in ("vol_estimator", "k_yz", "extra_scale_features"):
                d.pop(k)
            code = FEATURE_CODE_VERSION
        else:
            if self.vol_estimator == "close":
                d.pop("k_yz")  # unused by the close estimator
            code = FEATURE_CODE_VERSION_SCALE
        blob = json.dumps({"cfg": d, "names": self.feature_names, "code": code}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()


@dataclass
class PreparedStream:
    sid: str
    bar_seconds: float
    close_time: np.ndarray  # i64[K]
    available: np.ndarray  # i64[K]
    logc: np.ndarray  # f64[K]
    vol: np.ndarray  # f32[K]   vol_k (NaN before warm-up)
    X: np.ndarray  # f32[K,F] (0 where not observable)
    obs: np.ndarray  # bool[K]  bar exists and is past warm-up
    ohlc_present: np.ndarray  # bool[K]
    scale_state: np.ndarray | None = None  # f32[K] latest clip(log(var_fast / var_mid)) (f9); 0 where not observed
    vol_fallback: np.ndarray | None = None  # bool[K] yang_zhang bar without OHLC -> close-to-close for that bar
    vol_ref: np.ndarray | None = None  # f32[K] the volatility standardiser (close-to-close EWMA); None = same as ``vol``
    har_state: np.ndarray | None = None  # f32[K, len(har_halflife_days)] (3) L24; 0 where not observed; None when off
    rv_state: np.ndarray | None = None  # f32[K, len(rv_halflife_bars) + 1] (4) L26; 0 where not observed / unmatched; None off
    slot_state: np.ndarray | None = None  # f64[K, 2] feature.slot_season (L29): (e_k, m2_k), NaN = none; None when off
    funding_state: np.ndarray | None = None  # f32[K, 4] feature.funding_table (L31); 0 before / unmatched; None when off
    ladder_state: np.ndarray | None = None  # f32[K, R + 1] feature.ladder (L35): rungs + presence; None when off
    rough_state: np.ndarray | None = None  # f32[K, 5] feature.rough_vol_features: 4 Markovian log-vol scales + VoV; None off
    close_position: np.ndarray | None = None


@dataclass
class Prepared:
    streams: dict[str, PreparedStream]
    data_version: str
    feature_hash: str
    meta: MetaTable
    _cache: dict = field(default_factory=dict, repr=False, compare=False)
    seasonality: bool = False  # feature.seasonality: the sampler appends ``season_scalars(asof)`` to tgt_q / ctx_q
    calendar_har: bool = False  # feature.calendar_har (L24): the sampler appends ``har_state`` of the last bar after them
    rv_state: bool = False  # feature.rv_store (L26): the sampler appends ``rv_state`` of the last bar after L24's
    rv_data_version: str = ""  # data_version of the intraday store (L26; "" when off); part of ``feature_hash``
    slot_season: bool = False  # feature.slot_season (L29): the sampler builds ``tgt_slot_g`` from ``slot_state``
    funding_state: bool = False  # feature.funding_table (L31): the sampler appends ``funding_state`` LAST (after L26's)
    funding_data_version: str = ""  # content hash of the funding table (L31; "" when off); part of ``feature_hash``
    ladder: bool = False  # feature.ladder (L35): the sampler appends ``ladder_state`` after L26's, before L31's
    ladder_halflife_seconds: tuple = ()  # the rungs (seconds) of ``ladder_state`` in column order (() when off)
    # {bar_seconds: data_version} of the finer sources bound by role "ladder" ({} = none); part of ``feature_hash``
    ladder_data_versions: dict = field(default_factory=dict)
    # feature.slot_layout (L29): the layout ``slot_state`` was built with; the sampler reads the label bars' slots with it
    # (code that builds a ``Prepared`` from another one must carry it; the default is the rule by bar size)
    slot_layout: str = "auto"
    rough_vol_features: bool = False  # feature.rough_vol_features: sampler appends ``rough_state`` after HAR, before RV

    @property
    def ladder_width(self) -> int:
        """Query-scalar columns of the ladder: ``R + 1`` when on, else 0."""
        return len(self.ladder_halflife_seconds) + 1 if self.ladder else 0

    def _state_width(self, name: str, default: int) -> int:
        """Columns of a per-stream state matrix (all streams share them); ``default`` when there is no stream."""
        for ps in self.streams.values():
            st = getattr(ps, name)
            if st is not None:
                return int(st.shape[1])
        return default

    @property
    def har_width(self) -> int:
        """Query-scalar columns of the calendar HAR state (L24): the width of ``har_state`` when on (3 for the default
        list), else 0.  Read from the data, so every copy of the prepared streams has it."""
        return self._state_width("har_state", S_HAR) if self.calendar_har else 0

    @property
    def rv_width(self) -> int:
        """Query-scalar columns of the intraday RV state (L26): the width of ``rv_state`` when on (4 for the default
        list), else 0."""
        return self._state_width("rv_state", S_RV) if self.rv_state else 0

    @property
    def rough_width(self) -> int:
        return self._state_width("rough_state", S_ROUGH) if self.rough_vol_features else 0

    @property
    def n_q(self) -> int:
        return (S_QUERY + (S_SEASON if self.seasonality else 0) + self.har_width + self.rough_width
                + self.rv_width + self.ladder_width + (S_FUND if self.funding_state else 0))

    @property
    def n_features(self) -> int:
        """Width of the feature matrices (all streams share it); F when there are no streams."""
        for ps in self.streams.values():
            return int(ps.X.shape[1])
        return F


# --------------------------------------------------------------------------- numerics
def _ewma_parts(x: np.ndarray, w: np.ndarray, halflife: float) -> tuple[np.ndarray, np.ndarray]:
    """Causal numerator/denominator of a bias-corrected EWMA with per-bar decay 0.5**(1/halflife)."""
    decay = 0.5 ** (1.0 / halflife)
    a = np.array([1.0, -decay])
    b = np.array([1.0])
    return lfilter(b, a, x * w), lfilter(b, a, w)


def _volume_ewma(num, den, observed, previous=np.nan, *, parallel=False):
    """Mean of positive volumes. In an empty interval both sums decay equally.

    Hold the ratio before either accumulator goes subnormal. The accumulators
    themselves still decay, so the next observation receives the correct weight.
    In parallel mode each row is the next bar of a different stream.
    """
    mean = np.full(den.shape, np.nan)
    if not parallel and not np.any(den) and not np.isfinite(previous):
        return mean
    np.divide(num, den, out=mean, where=den > 0.)
    limit = np.finfo(np.float64).tiny
    unstable = ~observed & ((num < limit) | (den < limit))
    if unstable.any():
        if parallel:
            return np.where(unstable, previous, mean)
        # Only a run's last well-conditioned mean matters. Do not allocate
        # an integer index array over the whole history for leading missing data.
        if not np.isfinite(previous):
            unstable[:np.argmax(den > 0.)] = False
        if unstable.any():
            last = np.maximum.accumulate(np.where(unstable, -1, np.arange(len(mean))))
            i = last[unstable]
            mean[unstable] = np.where(i < 0, previous, mean[i])
    return mean


def _vol_from_bar_var(bar_var: np.ndarray, halflife: float, floor: float) -> np.ndarray:
    """vol_k = max(sqrt(EWMA_{<=k}(bar_var)), floor); NaN at k = 0 (no return yet).  ``bar_var[0]`` is ignored."""
    K = bar_var.shape[0]
    w = np.ones(K)
    w[0] = 0.0
    v = np.zeros(K)
    v[1:] = bar_var[1:]
    num, den = _ewma_parts(v, w, halflife)
    var = np.full(K, np.nan)
    ok = den > 0
    var[ok] = num[ok] / den[ok]
    return np.maximum(np.sqrt(var), floor)  # NaN stays NaN (np.maximum propagates NaN)


def _vol_series(r: np.ndarray, halflife: float, floor: float) -> np.ndarray:
    """Close-to-close: vol_k = max(sqrt(EWMA_{<=k}(r^2)), floor); NaN at k = 0 (no return yet)."""
    r2 = np.zeros(r.shape[0])
    r2[1:] = r[1:] * r[1:]
    return _vol_from_bar_var(r2, halflife, floor)


def _log_price_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Use the usual ratio when it is representable at full precision."""
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        ratio = numerator / denominator
        result = np.log(ratio)
        suspect = (ratio < np.finfo(np.float64).tiny) | np.isposinf(ratio)
        if suspect.any():
            repair = (suspect & np.isfinite(numerator) & np.isfinite(denominator)
                      & (numerator > 0.) & (denominator > 0.))
            result[repair] = np.log(numerator[repair]) - np.log(denominator[repair])
    return result


def yz_bar_variance(
    o, h, l_, c, present: np.ndarray, k_yz: float, *,
    r: np.ndarray | None = None,
    ov: np.ndarray | None = None,
    cc: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-bar Yang-Zhang variance ``o^2 + k c^2 + (1-k) rs`` and the fallback flag.

    Bars without OHLC (``present`` False) use the close-to-close ``r_k^2`` instead and are flagged; bar 0 has no previous
    close, so its entry is NaN (excluded from every EWMA).  All inputs are positive prices ``f64[K]``."""
    K = c.shape[0]
    bar_var = np.full(K, np.nan)
    fallback = np.zeros(K, dtype=bool)
    if K <= 1:
        return bar_var, fallback
    with np.errstate(invalid="ignore", divide="ignore"):
        r1 = np.diff(np.log(c)) if r is None else r[1:]
        ov1 = _log_price_ratio(o[1:], c[:-1]) if ov is None else ov
        cc1 = _log_price_ratio(c[1:], o[1:]) if cc is None else cc[1:]
        u = _log_price_ratio(h[1:], o[1:])
        dn = _log_price_ratio(l_[1:], o[1:])
        rs = np.maximum(u * (u - cc1) + dn * (dn - cc1), 0.0)  # >= 0 for valid OHLC (clamps rounding only)
        yz = ov1 * ov1 + k_yz * cc1 * cc1 + (1.0 - k_yz) * rs
    pr = present[1:]
    bar_var[1:] = np.where(pr, yz, r1 * r1)
    fallback[1:] = ~pr
    return bar_var, fallback


def gk_bar_variance(
    o, h, l_, c, present: np.ndarray, *,
    hl: np.ndarray | None = None,
    cc: np.ndarray | None = None,
) -> np.ndarray:
    """Garman-Klass per-bar variance ``0.5 log(H/L)^2 - (2 ln2 - 1) log(C/O)^2`` (0 where OHLC is absent)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        hl_log = _log_price_ratio(h, l_) if hl is None else hl
        cc_log = _log_price_ratio(c, o) if cc is None else cc
        gk = 0.5 * hl_log * hl_log - GK_COEF * cc_log * cc_log
    return np.where(present, np.maximum(gk, 0.0), 0.0)


def _shift1(a: np.ndarray, fill=np.nan) -> np.ndarray:
    out = np.full(a.shape, fill, dtype=a.dtype)
    out[1:] = a[:-1]
    return out


def close_position(high, low, close, present):
    """Position of the close in its own range. Missing or zero ranges have no sign."""
    h, l, c = (np.asarray(v, dtype=np.float64) for v in (high, low, close))
    valid = np.asarray(present, bool) & (h > l) & (h >= c) & (c >= l)
    valid &= np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
    out = np.zeros_like(c)
    out[valid] = ((c[valid] - l[valid]) - (h[valid] - c[valid])) / (h[valid] - l[valid])
    return np.clip(out, -1., 1.)


def prepare_stream(sid: str, sd, cfg: FeatureConfig, rv_sd=None, fund_ev=None, ladder_sources=None) -> PreparedStream:
    """``rv_sd``: the matched intraday stream of the L26 RV store (``None`` = no match; only read with ``cfg.rv_store``).
    ``fund_ev``: the instrument's :class:`FundingEvents` of the L31 table (``None`` = unmatched; only read with
    ``cfg.funding_table``).  ``ladder_sources``: ``{bar_seconds: stream data}`` of the SAME instrument's finer streams bound
    by role "ladder" (``None`` / empty = none: own-stream rungs, presence 0; only read with ``cfg.ladder``)."""
    K = sd.n_rows
    if not K:
        # A declared peer can be entirely beyond the cut. Use the same
        # column contract as an empty state tail, without a synthetic bar.
        from .state import _tail_spec
        columns = {name: np.empty((0, *shape), dtype=dtype)
                   for name, (dtype, shape) in _tail_spec(cfg).items()
                   if name in PreparedStream.__dataclass_fields__}
        return PreparedStream(sid=sid, bar_seconds=float(sd.bar_seconds), **columns)
    o, h, l_, c, v = (sd.ohlcv[:, i] for i in range(5))
    logc = np.log(c)
    r = np.full(K, np.nan)
    if K > 1:
        r[1:] = np.diff(logc)

    hl_log = _log_price_ratio(h, l_)
    co_log = _log_price_ratio(c, o)
    oc_gap = _log_price_ratio(o[1:], c[:-1]) if K > 1 else np.empty(0, dtype=np.float64)

    present = sd.ohlc_present
    fallback = np.zeros(K, dtype=bool)
    vol_ref = None
    bar_var = None
    if cfg.vol_estimator == "yang_zhang":
        vol_ref = _vol_series(r, cfg.vol_halflife_bars, cfg.vol_floor)
        bar_var, fallback = yz_bar_variance(o, h, l_, c, present, cfg.k_yz, r=r, ov=oc_gap, cc=co_log)
        vol = _vol_from_bar_var(bar_var, cfg.vol_halflife_bars, cfg.vol_floor)
        vol_fast = _vol_from_bar_var(bar_var, cfg.vol_fast_halflife, cfg.vol_floor)
        vol_slow = _vol_from_bar_var(bar_var, cfg.vol_slow_halflife, cfg.vol_floor)
    else:
        vol = _vol_series(r, cfg.vol_halflife_bars, cfg.vol_floor)
        vol_fast = _vol_series(r, cfg.vol_fast_halflife, cfg.vol_floor)
        vol_slow = _vol_series(r, cfg.vol_slow_halflife, cfg.vol_floor)
    kk = np.arange(K)
    obs = (kk - 1) >= cfg.vol_warmup_bars
    prev = _shift1(vol)

    X = np.zeros((K, cfg.n_features), dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        ret = r / prev
        rng_ = np.where(present, hl_log, 0.0) / prev
        body = np.where(present, co_log, 0.0) / prev
        gap = np.zeros(K)
        if K > 1:
            gap[1:] = np.where(present[1:], oc_gap, 0.0)
        gap = gap / prev
        vr = np.log(_shift1(vol_fast) / _shift1(vol_slow))

        # volume: EWMA over bars with V > 0, strictly before k
        m = np.isfinite(v) & (v > 0)
        vnum, vden = _ewma_parts(np.where(m, v, 0.0), m.astype(np.float64), cfg.volume_halflife_bars)
        ew = _volume_ewma(vnum, vden, m)
        ew_before = _shift1(ew)
        vol_present = m & np.isfinite(ew_before)
        relvol = np.where(vol_present, np.log(np.where(m, v, 1.0) / ew_before), 0.0)

        dt = np.zeros(K)
        if K > 1:
            dt[1:] = elapsed_ns(sd.close_time[1:], sd.close_time[:-1]) * 1e-9 / sd.bar_seconds
        gap_obs = np.log1p(dt - 1.0)

        # scale state: latest log-variance ratios of bar k's own EWMA state (inclusive of bar k; causal: bars <= k)
        lv_fast, lv_mid = np.log(vol_fast), np.log(vol)
        vr_fast_mid = 2.0 * (lv_fast - lv_mid)
        if cfg.extra_scale_features:
            lv_slow = np.log(vol_slow)
            vr_mid_slow = 2.0 * (lv_mid - lv_slow)
            gk_var = gk_bar_variance(o, h, l_, c, present, hl=hl_log, cc=co_log)
            gk_ratio = np.where(present, np.log(np.maximum(gk_var, cfg.vol_floor ** 2) / vol ** 2), 0.0)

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
        X[:, F] = np.clip(vr_fast_mid, -cfg.clip_vr, cfg.clip_vr)
        X[:, F + 1] = np.clip(vr_mid_slow, -cfg.clip_vr, cfg.clip_vr)
        X[:, F + 2] = np.clip(gk_ratio, -cfg.clip_vr, cfg.clip_vr)
    scale_state = np.clip(vr_fast_mid, -cfg.clip_vr, cfg.clip_vr)
    scale_state = np.where(obs, scale_state, 0.0)
    scale_state = np.nan_to_num(scale_state, nan=0.0, posinf=0.0, neginf=0.0)
    X[~obs] = 0.0
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)  # only defensive; obs rows are finite by construction
    har_state = har_state_series(r, bar_var, vol, float(sd.bar_seconds), obs, cfg) if cfg.calendar_har else None
    rough_state = rough_vol_state_series(r, bar_var, vol, obs, cfg) if cfg.rough_vol_features else None
    rv_state = None
    if cfg.rv_store:
        if rv_sd is None:
            rv_state = np.zeros((K, cfg.rv_width), dtype=np.float32)
        else:
            rv, _ = realised_variance(sd.close_time, sd.available, rv_sd)
            rv_state = rv_state_series(rv, vol, obs, cfg)
    funding_state = None
    if cfg.funding_table:
        funding_state = (np.zeros((K, S_FUND), dtype=np.float32) if fund_ev is None
                         else funding_state_series(sd.available, fund_ev))
    ladder_state = None
    if cfg.ladder:      # L35: the target's own per-bar variance and standardiser (before the warm-up blanking), as L24
        ladder_state = _ladder.ladder_state(
            _ladder.LadderTarget(float(sd.bar_seconds), sd.close_time, sd.available,
                                 bar_var if bar_var is not None else r * r, vol, obs),
            ladder_sources, cfg, cfg.ladder_halflife_seconds)
    # L29: |f0| exactly as stored (float32 ``X``), so the state is a function of the published feature column
    slot_state = (slot_state_series(X[:, 0].astype(np.float32).astype(np.float64), obs, sd.close_time,
                                    float(sd.bar_seconds), cfg.slot_halflife_days, cfg.slot_layout)
                  if cfg.slot_season else None)

    vol_out = vol.copy()
    vol_out[kk < cfg.vol_warmup_bars] = np.nan
    if vol_ref is not None:
        vol_ref = vol_ref.copy()
        vol_ref[kk < cfg.vol_warmup_bars] = np.nan
        vol_ref = vol_ref.astype(np.float32)
    return PreparedStream(
        sid=sid,
        bar_seconds=float(sd.bar_seconds),
        close_time=sd.close_time,
        available=sd.available,
        logc=logc,
        vol=vol_out.astype(np.float32),
        X=X.astype(np.float32),
        obs=obs,
        ohlc_present=present.copy(),
        scale_state=scale_state.astype(np.float32),
        vol_fallback=fallback,
        vol_ref=vol_ref,
        har_state=har_state,
        rv_state=rv_state,
        slot_state=slot_state,
        funding_state=funding_state,
        ladder_state=ladder_state,
        rough_state=rough_state,
        close_position=close_position(h, l_, c, present) if cfg.close_position else None,
    )


def rough_vol_state_series(r: np.ndarray, bar_var: np.ndarray | None, vol: np.ndarray, obs: np.ndarray,
                           cfg: FeatureConfig) -> np.ndarray:
    """Causal 4-factor Markovian rough log-volatility + VoV state ``f32[K, 5]`` (bars <= k only).

    Columns 0..3: bias-corrected EWMA of per-bar log-volatility ``0.5 * log(max(v_k, floor^2))`` at geometric half-lives
    ``(1.5, 6, 24, 96)`` bars, expressed as ``clip(2 * (E_hl[log sigma_bar] - log vol_k), +-clip_vr)``.
    Column 4: volatility-of-volatility ``clip(log(max(EWMA_20(|Delta log sigma_bar|), 1e-4) / 0.5), +-clip_vr)``.
    Non-finite per-bar variances receive weight 0; zero where ``obs`` is False; finite by construction."""
    K = r.shape[0]
    out = np.zeros((K, S_ROUGH), dtype=np.float64)
    if K <= 1:
        return out.astype(np.float32)
    v_raw = (r * r) if bar_var is None else bar_var
    valid = np.zeros(K, dtype=bool)
    valid[1:] = np.isfinite(v_raw[1:])
    w = valid.astype(np.float64)
    floor2 = rough_floor2(cfg, vol)
    center = rough_center(cfg)
    lv_bar = np.zeros(K, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        lv_bar[valid] = 0.5 * np.log(np.maximum(v_raw[valid], floor2 if np.ndim(floor2) == 0 else floor2[valid]))
        lv = np.log(vol)
        for j, hl in enumerate(ROUGH_HALFLIVES):
            num, den = _ewma_parts(lv_bar, w, float(hl))
            ok = den > 0
            e = np.full(K, np.nan)
            e[ok] = num[ok] / den[ok]
            out[:, j] = np.clip(2.0 * (e - lv) + center, -cfg.clip_vr, cfg.clip_vr)
        if K > 2:
            pair_ok = valid[2:] & valid[1:-1]
            dlv = np.zeros(K, dtype=np.float64)
            dlv[2:] = np.where(pair_ok, np.abs(lv_bar[2:] - lv_bar[1:-1]), 0.0)
            wd = np.zeros(K, dtype=np.float64)
            wd[2:] = pair_ok.astype(np.float64)
            vnum, vden = _ewma_parts(dlv, wd, ROUGH_VOV_HALFLIFE)
            okv = vden > 0
            ve = np.full(K, np.nan)
            ve[okv] = vnum[okv] / vden[okv]
            out[:, 4] = np.clip(np.log(np.maximum(ve, 1e-4) / 0.5), -cfg.clip_vr, cfg.clip_vr)
    out[~obs] = 0.0
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def har_state_series(r: np.ndarray, bar_var: np.ndarray | None, vol: np.ndarray, bar_seconds: float, obs: np.ndarray,
                     cfg: FeatureConfig) -> np.ndarray:
    """L24 ``f32[K, len(T)]``: ``clip(log(var_T / vol^2))`` for the calendar half-lives ``T = cfg.har_halflife_days``
    (any number >= 1 of them; three by default).

    ``bar_var`` is the per-bar variance of the chosen estimator (``None`` = close-to-close ``r^2``); ``vol`` the floored
    EWMA volatility of that estimator (the model's standardiser, before the warm-up blanking).  Causal (bars <= k); 0 where
    ``obs`` is False."""
    out = np.zeros((r.shape[0], len(cfg.har_halflife_days)), dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        lv = np.log(vol)
        for j, days in enumerate(cfg.har_halflife_days):
            hl = max(1.0, float(days) * 86400.0 / float(bar_seconds))
            vt = _vol_series(r, hl, cfg.vol_floor) if bar_var is None else _vol_from_bar_var(bar_var, hl, cfg.vol_floor)
            out[:, j] = np.clip(2.0 * (np.log(vt) - lv), -cfg.clip_vr, cfg.clip_vr)
    out[~obs] = 0.0
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def har_rung_bars(bar_seconds: float, halflife_days) -> tuple:
    """The half-lives of the L24 rungs in BARS of a stream: ``max(1, T * 86400 / bar_seconds)`` per calendar half-life ``T``
    (the expression of :func:`har_state_series`)."""
    return tuple(max(1.0, float(d) * 86400.0 / float(bar_seconds)) for d in halflife_days)


def har_duplicate_rungs(bar_seconds: float, halflife_days) -> list:
    """Groups of calendar half-lives (days) that resolve to the SAME half-life in bars of a stream of ``bar_seconds`` --
    their ``har_state`` columns are equal.  ``[]`` when every rung is distinct (always, for bars of at most the shortest
    half-life).  Example: ``har_duplicate_rungs(604800, (1, 7, 30)) == [(1.0, 7.0)]`` (weekly bars)."""
    by_bars: dict = {}
    for d, b in zip(halflife_days, har_rung_bars(bar_seconds, halflife_days)):
        by_bars.setdefault(b, []).append(float(d))
    return [tuple(v) for v in by_bars.values() if len(v) > 1]


def har_query_names(width: int) -> tuple:
    """Column names of a HAR state of ``width`` columns in the artifact feature schema: the earlier ``har_day`` /
    ``har_week`` / ``har_month`` for three rungs, ``har_1 .. har_<width>`` (list order) otherwise."""
    return HAR_NAMES_DEFAULT if int(width) == len(HAR_NAMES_DEFAULT) else tuple(f"har_{i + 1}" for i in range(int(width)))


def rv_query_names(width: int) -> tuple:
    """Column names of an RV state of ``width`` columns: ``rv_1 .. rv_<width - 1>`` (list order) and ``rv_present``."""
    w = int(width)
    if w <= 0:
        return ()
    return tuple(f"rv_{i + 1}" for i in range(w - 1)) + ("rv_present",)


def _rv_returns_squared(close_time: np.ndarray, price: np.ndarray, bar_ns: float):
    """Squared adjacent returns and their observation mask for a finer stream."""
    with np.errstate(invalid="ignore", divide="ignore"):
        lc = np.log(np.asarray(price, dtype=np.float64))
        r = np.zeros(lc.size)
        r[1:] = lc[1:] - lc[:-1]
    ok = np.zeros(lc.size, dtype=bool)
    ok[1:] = (elapsed_ns(close_time[1:], close_time[:-1]) <= 1.5 * bar_ns) & np.isfinite(r[1:])
    return np.where(ok, r * r, 0.0), ok


def _rv_intervals(ct, av, r2, ok, start, end, available, bar_ns):
    """Sum the visible returns and compute coverage of disjoint target intervals."""
    lo = np.searchsorted(ct, start, side="right")
    hi = np.minimum(np.searchsorted(ct, end, side="right"), np.searchsorted(av, available, side="right"))
    hi = np.maximum(hi, lo)
    counts = np.concatenate([[0], np.cumsum(ok, dtype=np.int64)])
    n = (counts[hi] - counts[lo]).astype(np.float64)
    span = elapsed_ns(end, start).astype(np.float64)
    coverage = np.zeros(span.shape)
    np.divide(n * bar_ns, span, out=coverage, where=span > 0)
    rv = np.full(span.shape, np.nan)
    good = coverage >= RV_MIN_COVERAGE
    if good.any():
        # Interleave the interval ends to skip gaps and late bars. The
        # sentinel allows the last interval to end after the last fine bar.
        bounds = np.column_stack((lo[good], hi[good])).ravel()
        sums = np.add.reduceat(np.append(r2, 0.0), bounds)[::2]
        rv[good] = sums / coverage[good]
    return rv, coverage


def realised_variance(close_k: np.ndarray, avail_k: np.ndarray, isd) -> tuple[np.ndarray, np.ndarray]:
    """L26 ``(RV f64[K] (NaN = missing), coverage f64[K])`` of the bars ``(close_k, avail_k)`` from the intraday stream ``isd``.

    ``RV_k = sum r_j^2`` over the intraday bars ``j`` with ``close_{k-1} < close_j <= close_k`` and ``available_j <=
    avail_k`` (as-of rule); ``r_j = log(C_j / C_{j-1})`` (the interval's first bar uses the previous intraday close; a return
    whose previous bar is missing -- close gap > 1.5 intraday bars -- or not finite is skipped).  ``c_k = n_j *
    intraday_bar_seconds / (close_k - close_{k-1})``; ``RV_k`` is missing when ``c_k < 0.5`` (and at k = 0), else
    ``RV_k / c_k``. Each interval is reduced independently using only bars with ``available <= avail_k``."""
    close_k = np.asarray(close_k, dtype=np.int64)
    avail_k = np.asarray(avail_k, dtype=np.int64)
    K = close_k.shape[0]
    rv = np.full(K, np.nan)
    cov = np.zeros(K)
    ct = np.asarray(isd.close_time, dtype=np.int64)
    av = np.asarray(isd.available, dtype=np.int64)
    J = ct.shape[0]
    if K < 2 or J < 2:
        return rv, cov
    bar_ns = float(isd.bar_seconds) * 1e9
    r2, ok = _rv_returns_squared(ct, isd.ohlcv[:, 3], bar_ns)
    rv[1:], cov[1:] = _rv_intervals(ct, av, r2, ok, close_k[:-1], close_k[1:], avail_k[1:], bar_ns)
    return rv, cov


def rv_state_series(rv: np.ndarray, vol: np.ndarray, obs: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """L26 ``f32[K, len(hl) + 1]``: ``clip(log(EWMA_hl(RV) / vol^2))`` for ``hl`` in ``cfg.rv_halflife_bars`` (any number
    >= 1 of them; three by default) and, in the LAST column, the RV presence.

    The EWMA is the bias-corrected recursion over the bars where ``rv`` is present (missing bars have weight 0; decay per
    bar of the stream), inclusive of bar k; floored at ``vol_floor^2`` before the log.  ``vol`` is the model's own floored
    standardiser (before the warm-up blanking).  Rows are 0 where ``obs`` is False or no RV exists up to k."""
    K = rv.shape[0]
    n_rv = len(cfg.rv_halflife_bars)
    out = np.zeros((K, n_rv + 1), dtype=np.float64)
    present = np.isfinite(rv)
    x = np.where(present, rv, 0.0)
    w = present.astype(np.float64)
    seen = np.zeros(K, dtype=bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        lv2 = 2.0 * np.log(vol)
        for j, hl in enumerate(cfg.rv_halflife_bars):
            num, den = _ewma_parts(x, w, float(hl))
            ok = den > 0
            seen |= ok
            e = np.full(K, np.nan)
            e[ok] = num[ok] / den[ok]
            out[:, j] = np.clip(np.log(np.maximum(e, cfg.vol_floor ** 2)) - lv2, -cfg.clip_vr, cfg.clip_vr)
    out[:, n_rv] = present
    out[~(obs & seen)] = 0.0
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


@dataclass(frozen=True)
class FundingEvents:
    """L31: the realised funding events of ONE instrument in time order (``available`` non-decreasing) and their per-event
    state ``state f64[E, 3]`` = (x_e, E_3d,e, E_30d,e) (module docstring)."""
    time: np.ndarray  # i64[E] funding_time (ns)
    available: np.ndarray  # i64[E] available_at (ns) = funding_time + 60 s in the accepted table
    interval_hours: np.ndarray  # f64[E]
    state: np.ndarray  # f64[E, 3]


def funding_event_states(time_ns: np.ndarray, rate: np.ndarray, interval_hours: np.ndarray) -> np.ndarray:
    """L31 ``f64[E, 3]``: the clipped 8h-equivalent rate in bps and its event-weighted EWMAs with the calendar half-lives
    ``FUNDING_HALFLIFE_DAYS`` (``E_e = num_e / den_e``; ``num_e = a_e num_{e-1} + x_e``, ``den_e = a_e den_{e-1} + 1``,
    ``a_e = 0.5 ** ((t_e - t_{e-1}) / T)``): causal over the events (event e depends on events <= e only)."""
    t = np.asarray(time_ns, dtype=np.int64)
    E = t.shape[0]
    out = np.zeros((E, 3), dtype=np.float64)
    if E == 0:
        return out
    x = np.clip(np.asarray(rate, dtype=np.float64) * 8.0 / np.asarray(interval_hours, dtype=np.float64) * 1e4,
                -FUNDING_CLIP_BPS, FUNDING_CLIP_BPS)
    out[:, 0] = x
    dt_days = np.zeros(E)
    dt_days[1:] = elapsed_ns(t[1:], t[:-1]).astype(np.float64) / DAY_NS
    x_list = x.tolist()
    for c, hl in enumerate(FUNDING_HALFLIFE_DAYS, start=1):
        a_list = (0.5 ** (dt_days / float(hl))).tolist()
        num = 0.0
        den = 0.0
        col = [0.0] * E
        for e, (ae, xe) in enumerate(zip(a_list, x_list)):
            num = ae * num + xe
            den = ae * den + 1.0
            col[e] = num / den
        out[:, c] = col
    return out


def funding_state_series(avail_k: np.ndarray, ev: FundingEvents) -> np.ndarray:
    """L31 ``f32[K, 4]`` at the bars with availability ``avail_k`` (the as-of of bar k): the state of the latest event with
    ``available <= avail_k`` and the presence flag ``avail_k - t_j <= FUNDING_PRESENCE_INTERVALS * I_j`` hours; rows before
    the first known event are 0.  Bar k reads events with ``available <= avail_k`` only (causal, as-of)."""
    avail_k = np.asarray(avail_k, dtype=np.int64)
    K = avail_k.shape[0]
    out = np.zeros((K, S_FUND), dtype=np.float64)
    if K == 0 or ev.time.shape[0] == 0:
        return out.astype(np.float32)
    j = np.searchsorted(ev.available, avail_k, side="right") - 1
    has = j >= 0
    jj = j[has]
    out[has, :3] = ev.state[jj]
    age_ns = elapsed_ns(avail_k[has], ev.time[jj]).astype(np.float64)
    out[has, 3] = (age_ns <= FUNDING_PRESENCE_INTERVALS * ev.interval_hours[jj] * 3.6e12).astype(np.float64)
    # the evaluation protocol A13 "no forward fill", strict reading (implementer decision): a stale latest event (presence 0,
    # e.g. a delisted perpetual) contributes nothing -- every column is 0, not only the flag
    out[out[:, 3] == 0.0, :3] = 0.0
    return out.astype(np.float32)


def slot_layout(bar_seconds: float, layout: str = "auto") -> tuple[str, int] | None:
    """L29 slot layout ``(name, number of slots)`` of a bar size under ``feature.slot_layout`` (``None`` = inactive).

    ``"auto"`` (default, the rule by bar size): ``("hour_of_week", 168)`` for 3600 <= bar_seconds < 86400, ``("time_of_day",
    ceil(86400 / bar_seconds))`` for shorter bars, ``None`` for daily or longer bars.  ``"hour_of_week"``: 168 slots for
    EVERY bar size (sub-hour bars share the slot of their hour; a daily bar lands on one slot per weekday).
    ``"time_of_day"``: ``max(1, ceil(86400 / bar_seconds))`` slots for every bar size (a bar of a day or longer has the one
    slot 0, i.e. factor 1).  ``"none"``: inactive for every bar size."""
    if layout not in SLOT_LAYOUTS:
        raise ValueError(f"feature.slot_layout must be one of {SLOT_LAYOUTS}, got {layout!r}")
    bs = float(bar_seconds)
    if layout == "none":
        return None
    if layout == "hour_of_week":
        return "hour_of_week", WEEK_HOURS
    if layout == "auto":
        if bs >= 86400.0:
            return None
        if bs >= 3600.0:
            return "hour_of_week", WEEK_HOURS
    bar_ns = int(round(bs * 1e9))
    return "time_of_day", max(1, int(-(-DAY_NS // bar_ns)))


def slot_of(t_ns, bar_seconds: float, layout: str = "auto") -> np.ndarray:
    """L29 slot (int64) of the close times ``t_ns`` (UTC ns) for streams of ``bar_seconds`` under ``layout``
    (:func:`slot_layout`); -1 when inactive (``"auto"``: daily+)."""
    t = np.asarray(t_ns, dtype=np.int64)
    lay = slot_layout(bar_seconds, layout)
    if lay is None:
        return np.full(t.shape, -1, dtype=np.int64)
    if lay[0] == "hour_of_week":
        return (t // HOUR_NS + SLOT_WEEK_SHIFT_HOURS) % WEEK_HOURS
    return (t % DAY_NS) // int(round(float(bar_seconds) * 1e9))


def future_slots(close_ns, d, h, bar_seconds: float, layout: str = "auto", *, step_ns=None) -> np.ndarray:
    """Nominal future slots in the calendar cycle, without constructing future timestamps."""
    d = np.asarray(d, dtype=np.int64)
    h = np.asarray(h, dtype=np.int64)
    limit = np.iinfo(np.int64).max
    if (d < 0).any() or (h < 1).any() or (d > limit - h).any():
        raise ValueError("invalid delay or horizon for seasonal slots")
    lay = slot_layout(bar_seconds, layout)
    if lay is None:
        raise ValueError(f"slot layout is inactive for bar_seconds={bar_seconds!r}, layout={layout!r}")
    close_arr = np.asarray(close_ns, dtype=np.int64)
    if d.size == 0:
        return np.empty(close_arr.shape + (0,), dtype=np.int64)
    width = int((d + h).max())
    period = WEEK_HOURS * HOUR_NS if lay[0] == "hour_of_week" else DAY_NS
    if step_ns is None:
        step_ns = int(round(float(bar_seconds) * 1e9))
    step = np.asarray(step_ns % period, dtype=np.int64)
    largest_step = int(step.max())
    if step.ndim and (step == largest_step).all():
        step = np.int64(largest_step)
    if largest_step <= limit // width:
        offset = (step[..., None] * np.arange(1, width + 1, dtype=np.int64)) % period
    else:
        # Long windows can overflow even if the start has been reduced.
        unique, inverse = np.unique(step, return_inverse=True)
        offset = np.stack([np.fromiter((i * int(s) % period for i in range(1, width + 1)),
                                       dtype=np.int64, count=width) for s in unique])
        offset = offset[inverse.reshape(step.shape)]
    phase = close_arr % period
    return slot_of(phase[..., None] + offset, bar_seconds, layout)


def slot_halflife_occurrences(bar_seconds: float, days: float, layout: str = "auto") -> float:
    """Half-life of the per-slot EWMA in the slot's own occurrences (its contributing bars), floored at 1; ``nan`` when
    the layout is inactive.  ``days`` of calendar time are ``days`` occurrences of a time-of-day slot (one a day) and
    ``days / 7`` of an hour-of-week slot -- the two cases of ``"auto"``.  Under an explicit layout a slot can hold several
    bars per occurrence or less than one per day, and the same calendar time is kept: hour of week with sub-hour bars
    ``days / 7 * (3600 / bar_seconds)``; time of day with bars longer than a day ``days * 86400 / bar_seconds``."""
    lay = slot_layout(bar_seconds, layout)
    if lay is None:
        return float("nan")
    bs = float(bar_seconds)
    if lay[0] == "hour_of_week":             # one occurrence a week; 3600 / bar_seconds bars in it for sub-hour bars
        return max(1.0, float(days) / 7.0 if bs >= 3600.0 else float(days) / 7.0 * (3600.0 / bs))
    return max(1.0, float(days) if bs <= 86400.0 else float(days) * 86400.0 / bs)     # one occurrence a day


def slot_contributes(obs: np.ndarray, close_time: np.ndarray, bar_seconds: float) -> np.ndarray:
    """L29: bar k enters its slot's level iff it is observed and its previous bar closed exactly one bar earlier
    (within half a bar): a return over a gap spans several slots."""
    K = obs.shape[0]
    out = np.zeros(K, dtype=bool)
    if K > 1:
        t = np.asarray(close_time, dtype=np.int64)
        dt = elapsed_ns(t[1:], t[:-1]).astype(np.float64)
        out[1:] = (t[1:] > t[:-1]) & obs[1:] & (
            np.abs(dt - float(bar_seconds) * 1e9) <= 0.5 * float(bar_seconds) * 1e9)
    return out


def _slot_levels(a_sorted: np.ndarray, starts: np.ndarray, hl: float) -> np.ndarray:
    """Bias-corrected EWMA level of every contributing bar, for bars ordered by (slot, time): ``a_sorted f64[n]`` = ``|f0|``
    in that order, ``starts i64[G]`` = the first position of each slot's run.  Per slot it is ``_ewma_parts`` with unit
    weights, i.e. the recursions ``num_i = x_i + decay * num_{i-1}``, ``den_i = 1 + decay * den_{i-1}`` and ``num / den``.

    Two evaluation orders of the SAME recursions (the results are bit-identical; tests compare them):
    - few slots with long runs (hourly bars: 168 slots): one ``lfilter`` per slot, as always;
    - many slots with short runs (1-second bars: 86 400 slots, one bar a day each): one vector step per occurrence index
      -- every slot advances together -- instead of one Python iteration per slot (one day of 1-second bars: 0.95 s ->
      0.004 s, measured).
    """
    n = a_sorted.shape[0]
    ends = np.concatenate([starts[1:], [n]])
    lens = ends - starts
    out = np.empty(n)
    if starts.shape[0] <= int(lens.max()):
        for s, t in zip(starts.tolist(), ends.tolist()):
            num, den = _ewma_parts(a_sorted[s:t], np.ones(t - s), hl)
            out[s:t] = num / den
        return out
    decay = 0.5 ** (1.0 / hl)
    rank = np.arange(n, dtype=np.int64) - np.repeat(starts, lens)      # occurrence index of the bar within its slot
    by_rank = np.argsort(rank, kind="stable")                           # positions grouped by occurrence index
    cuts = np.searchsorted(rank[by_rank], np.arange(1, int(lens.max()) + 1))
    num = a_sorted * 1.0 + 0.0                                           # occurrence 0: lfilter's first output, 0 + x * 1
    den = np.ones(n)
    for r in range(1, cuts.shape[0]):
        pos = by_rank[cuts[r - 1]:cuts[r]]                               # the bars with occurrence index r
        num[pos] = decay * num[pos - 1] + a_sorted[pos]
        den[pos] = decay * den[pos - 1] + 1.0
    np.divide(num, den, out=out)
    return out


def slot_square_sum(levels: np.ndarray) -> np.ndarray:
    """Positive pairwise reduction in slot-index order, missing levels = 0.

    The same binary tree is used by slot_square_series.  Unlike a running
    sum of signed differences, a vanished shock cannot leave cancellation
    residue that swamps the remaining quiet slots.
    """
    v = np.where(np.isnan(levels), 0., levels).astype(np.float64, copy=False)
    v = v * v
    if v.shape[-1] == 0:
        return np.zeros(v.shape[:-1], dtype=np.float64)
    while v.shape[-1] > 1:
        n = v.shape[-1]
        pairs = v[..., :n - n % 2:2] + v[..., 1:n - n % 2:2]
        v = np.concatenate((pairs, v[..., -1:]), axis=-1) if n % 2 else pairs
    return v[..., 0]


def slot_square_series(slot, levels, contrib, n_slots: int, initial=None) -> np.ndarray:
    """Causal positive sum of the current squared level of every slot.

    Each leaf is a piecewise-constant series of one slot's level squared.
    Merge event streams bottom-up in a fixed binary tree on slot indices;
    at every parent event read the last child event at or before that time.
    This is O(N log S) vectorized merging, not an N-by-S dense matrix.
    Initial levels continue the very same tree for streaming blocks.
    No future observation participates in any sum.
    """
    slot = np.asarray(slot, dtype=np.int64)
    levels = np.asarray(levels, dtype=np.float64)
    contrib = np.asarray(contrib, dtype=bool)
    n = len(slot)
    empty_i = np.empty(0, dtype=np.int64)
    empty_f = np.empty(0, dtype=np.float64)
    zero = (0., empty_i, empty_f)
    initial = np.zeros(n_slots, dtype=np.float64) if initial is None else np.asarray(initial, dtype=np.float64)
    initial2 = np.where(np.isnan(initial), 0., initial) ** 2
    if initial2.shape != (n_slots,):
        raise ValueError("initial slot level shape")
    if n_slots >= 4096:
        return _slot_square_series_vector(slot, levels, contrib, initial2)
    nodes = {int(i): (float(initial2[i]), empty_i, empty_f) for i in np.flatnonzero(initial2 != 0.)}
    idx = np.flatnonzero(contrib)
    if idx.size:
        order = idx[np.argsort(slot[idx], kind="stable")]
        starts = np.r_[0, np.flatnonzero(np.diff(slot[order])) + 1]
        ends = np.r_[starts[1:], order.size]
        for a, b in zip(starts, ends):
            positions = order[a:b]
            key = int(slot[positions[0]])
            nodes[key] = (float(initial2[key]), positions, levels[positions] ** 2)
    width = n_slots
    while width > 1 and nodes:
        parents = {}
        for key in sorted({key // 2 for key in nodes}):
            left = nodes.get(2 * key, zero)
            right = nodes.get(2 * key + 1, zero)
            lv, lt, lx = left
            rv, rt, rx = right
            if not len(lt):
                events, values = rt, lv + rx
            elif not len(rt):
                events, values = lt, lx + rv
            else:
                events = np.sort(np.concatenate((lt, rt)))
                values = (np.r_[lv, lx][np.searchsorted(lt, events, side="right")] +
                          np.r_[rv, rx][np.searchsorted(rt, events, side="right")])
            parents[key] = (lv + rv, events, values)
        nodes = parents
        width = (width + 1) // 2
    base, t, values = nodes.get(0, zero)
    return np.repeat(np.r_[base, values], np.diff(np.r_[0, t, n]))


def _slot_square_series_vector(slot, levels, contrib, initial2):
    """Vectorized merge of the same positive binary tree's event streams.

    At each level each event sees the latest sibling event in its own
    parent, or the sibling's initial value. There is no subtraction,
    future access or change to the order of any floating-point addition.
    The work and storage per level are proportional to observed events
    and nodes, not the Cartesian product of bars and slots.
    """
    times = np.flatnonzero(contrib)
    keys = slot[times].copy()
    vals = levels[times] ** 2
    base = initial2.copy()
    m = len(times)
    positions = np.arange(m, dtype=np.int64)
    while len(base) > 1:
        if len(base) % 2:
            base = np.r_[base, 0.]
        parent = keys // 2
        order = np.lexsort((times, parent))
        times, keys, vals = times[order], keys[order], vals[order]
        parent = parent[order]
        pair = parent * 2
        left = (keys % 2) == 0
        if m:
            def current(side, initial):
                prev = np.maximum.accumulate(np.where(side, positions, -1))
                ix = np.maximum(prev, 0)
                same = (prev >= 0) & (parent[ix] == parent)
                return np.where(same, vals[ix], initial)
            lv = current(left, base[pair])
            rv = current(~left, base[pair + 1])
            vals = lv + rv
        keys = parent
        base = base[::2] + base[1::2]
    return np.repeat(np.r_[base[0], vals], np.diff(np.r_[0, times, len(slot)]))


def slot_query_log_g(levels, m2, d, h) -> np.ndarray:
    """L29 query factor: positive per-delay prefix sums, never subtract sums.

    A tiny but positive delayed slot can be smaller than the preceding
    prefix's ULP. Subtracting prefixes then produces a spurious exact zero.
    Build a positive prefix starting at each requested delay instead.
    """
    levels = np.asarray(levels, dtype=np.float64)
    one = levels.ndim == 1
    levels = np.atleast_2d(levels)
    m2 = np.asarray(m2, dtype=np.float64).reshape(-1, 1)
    d, h = np.asarray(d, dtype=np.int64), np.asarray(h, dtype=np.int64)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore", under="ignore"):
        square = levels * levels
        g2 = square / m2
        # Recover a representable ratio when a positive level's square
        # underflows (or overflows) before division.
        repair = (np.isfinite(levels) & (levels > 0.) & np.isfinite(m2) & (m2 > 0.) &
                  ((square < np.finfo(float).tiny) | ~np.isfinite(square)))
        if repair.any():
            alt = (levels / np.sqrt(m2)) ** 2
            g2 = np.where(repair, alt, g2)
    g2 = np.where(np.isfinite(g2), g2, 1.0)
    result = np.empty((levels.shape[0], len(d)), dtype=np.float64)
    for delay in np.unique(d):
        ix = np.flatnonzero(d == delay)
        widths = h[ix]
        prefix = np.cumsum(g2[:, delay:delay + int(widths.max())], axis=1)
        result[:, ix] = prefix[:, widths - 1] / widths[None, :]
    ans = .5 * np.log(np.maximum(result, 1e-300))
    return ans[0] if one else ans


def slot_state_series(f0: np.ndarray, obs: np.ndarray, close_time: np.ndarray, bar_seconds: float,
                      halflife_days: float, layout: str = "auto") -> np.ndarray:
    """L29 ``f64[K, 2]`` = ``(e_k, m2_k)`` (module docstring): ``e_k`` = bias-corrected EWMA of ``|f0|`` over the
    contributing bars of slot(k), inclusive of k (NaN where k does not contribute); ``m2_k`` = mean over the slots with a
    value at k of their latest level squared (NaN while none).  All NaN for an inactive layout (``layout`` =
    ``feature.slot_layout``; ``"auto"``: daily+ bars)."""
    K = f0.shape[0]
    out = np.full((K, 2), np.nan, dtype=np.float64)
    lay = slot_layout(bar_seconds, layout)
    if lay is None or K == 0:
        return out
    slot = slot_of(close_time, bar_seconds, layout)
    contrib = slot_contributes(obs, close_time, bar_seconds)
    hl = slot_halflife_occurrences(bar_seconds, halflife_days, layout)
    a = np.abs(np.asarray(f0, dtype=np.float64))
    idx = np.flatnonzero(contrib)
    if idx.size == 0:
        return out
    order = idx[np.argsort(slot[idx], kind="stable")]          # grouped by slot, in time order within a slot
    s_sorted = slot[order]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(s_sorted)) + 1]).astype(np.int64)
    v = _slot_levels(a[order], starts, hl)
    e = np.full(K, np.nan)
    first = np.zeros(K)
    e[order] = v
    first[order[starts]] = 1.0
    s2 = slot_square_series(slot, e, contrib, int(lay[1]))
    n = np.cumsum(first)
    out[:, 0] = e
    ok = n > 0
    out[ok, 1] = np.maximum(s2[ok], 0.0) / n[ok]
    return out


def slot_season_log_g(slot_state: np.ndarray, close_time: np.ndarray, bar_seconds: float, ks: np.ndarray,
                      d: np.ndarray, h: np.ndarray, *, base: int = 0, lookup=None, layout: str = "auto") -> np.ndarray:
    """L29 ``log G [B, Q]`` (float64) for target bars ``ks`` of ONE stream and queries ``(d, h)``:

        G(k; d, h) = sqrt(mean_{i = d+1 .. d+h} g_{slot(close_k + i bar)}(k)^2 ),   g_s(k) = m_s(k) / sqrt(m2_k)

    Only the state at bar ``k`` is read (``m_s(k)`` = ``e`` at the latest contributing bar <= k of slot ``s``; a slot without
    a value has g = 1). The slots follow the nominal UTC grid starting from the last visible close. Labels count
    realized target bars, subject to their elapsed-span guard. Returns 0 for an inactive layout.  ``lookup`` (the sampler's
    flat index) maps ``(slot, flat bar index)`` to that level. A per-stream index is built when the caller omits it.
    ``layout`` = the ``feature.slot_layout`` the state was built with (``Prepared.slot_layout``)."""
    ks = np.asarray(ks, dtype=np.int64)
    d = np.asarray(d, dtype=np.int64)
    h = np.asarray(h, dtype=np.int64)
    out = np.zeros((ks.shape[0], d.shape[0]), dtype=np.float64)
    if slot_layout(bar_seconds, layout) is None or ks.size == 0 or d.size == 0:
        return out
    if lookup is None:
        lookup = SlotLookup([np.asarray(close_time)], [slot_state], [float(bar_seconds)], layout)
    sl = future_slots(np.asarray(close_time, dtype=np.int64)[ks], d, h, bar_seconds, layout)
    lvl = lookup.level(sl, (base + ks)[:, None], base)                                  # [B, W], NaN = no value
    m2 = slot_state[ks, 1]
    return slot_query_log_g(lvl, m2, d, h)


def slot_season_log_g_at_bar(slot_state: np.ndarray | None, close_time: np.ndarray, bar_seconds: float, k: int,
                             d: np.ndarray, h: np.ndarray, *, layout: str = "auto") -> np.ndarray:
    """Single-bar L29 ``log G [Q]`` (float64) at bar ``k`` (``0 <= k < len(close_time)``), bit-identical to
    ``slot_season_log_g(slot_state[:k+1], close_time[:k+1], bar_seconds, [k], d, h, layout=layout)[0]`` while scanning
    backward only far enough to resolve every queried slot."""
    d = np.asarray(d, dtype=np.int64)
    h = np.asarray(h, dtype=np.int64)
    out = np.zeros(d.shape[0], dtype=np.float64)
    lay = slot_layout(bar_seconds, layout)
    if slot_state is None or lay is None or d.size == 0 or k < 0:
        return out
    n_slots = int(lay[1])
    sl = future_slots(close_time[k], d, h, bar_seconds, layout)
    need_mask = np.zeros(n_slots, dtype=bool)
    need_mask[sl] = True
    rem = int(need_mask.sum())
    lvl_by_slot = np.full(n_slots, np.nan, dtype=np.float64)
    hi = int(k) + 1
    step = max(2 * n_slots, 512)
    while hi > 0 and rem > 0:
        lo = max(0, hi - step)
        st_col = slot_state[lo:hi, 0]
        j_rel = np.flatnonzero(np.isfinite(st_col))
        if j_rel.size:
            s_chunk = slot_of(close_time[lo + j_rel], bar_seconds, layout)
            u_slots, rev_first = np.unique(s_chunk[::-1], return_index=True)
            last_idx = (j_rel.size - 1) - rev_first
            take = need_mask[u_slots]
            if take.any():
                u_take = u_slots[take]
                lvl_by_slot[u_take] = st_col[j_rel[last_idx[take]]]
                need_mask[u_take] = False
                rem -= int(take.sum())
        hi = lo
        step *= 2
    lvl = lvl_by_slot[sl]
    m2 = float(slot_state[k, 1])
    return slot_query_log_g(lvl, m2, d, h)


class SlotLookup:
    """``(slot, flat bar index) -> m_slot(k)`` over streams concatenated in a flat index (stream ``i`` occupies the flat
    positions ``off[i] .. off[i+1]-1``): one sorted key array ``slot * N + j`` over the contributing bars (finite ``e``)."""

    def __init__(self, close_times, slot_states, bar_seconds, layout: str = "auto"):
        lens = np.array([c.shape[0] for c in close_times], dtype=np.int64)
        self.off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        self.N = int(self.off[-1]) + 1
        entries = []
        total_m = 0
        max_n_slots = 0
        for i, (ct, st, bs) in enumerate(zip(close_times, slot_states, bar_seconds)):
            if st is None:
                continue
            lay = slot_layout(bs, layout)
            if lay is None:
                continue
            j = np.flatnonzero(np.isfinite(st[:, 0]))
            if j.size == 0:
                continue
            entries.append((int(self.off[i]), ct, st, float(bs), j))
            total_m += int(j.size)
            if lay[1] > max_n_slots:
                max_n_slots = int(lay[1])
        if total_m == 0:
            self.keys = np.zeros(0, dtype=np.int64)
            self.vals = np.zeros(0, dtype=np.float64)
            return
        slot_dtype = np.int32 if max_n_slots < (1 << 30) else np.int64
        slots = np.empty(total_m, dtype=slot_dtype)
        flat_j = np.empty(total_m, dtype=np.int64)
        v = np.empty(total_m, dtype=np.float64)
        pos = 0
        for base_i, ct, st, bs, j in entries:
            m = int(j.size)
            slots[pos:pos + m] = slot_of(np.asarray(ct)[j], bs, layout)
            flat_j[pos:pos + m] = base_i + j
            v[pos:pos + m] = st[j, 0]
            pos += m
        # ``base_i + j`` is strictly increasing with position, so a stable sort on ``slots`` produces the exact same
        # permutation ``o`` as sorting ``slot * N + flat_j`` while exploiting narrow-integer radix sort.
        o = np.argsort(slots, kind="stable")
        self.keys = slots[o].astype(np.int64) * self.N + flat_j[o]
        self.vals = v[o]

    def level(self, slot: np.ndarray, gk: np.ndarray, base) -> np.ndarray:
        """``m_slot(k)`` for flat bar indices ``gk`` (broadcast with ``slot``) of streams starting at flat ``base``
        (broadcastable); NaN when the slot has no contributing bar in ``[base, gk]``."""
        q = slot * self.N + gk
        p = np.searchsorted(self.keys, q, side="right") - 1
        pc = np.maximum(p, 0)
        if self.keys.size == 0:
            return np.full(np.broadcast(slot, gk).shape, np.nan)
        kk = self.keys[pc]
        ok = (p >= 0) & (kk // self.N == slot) & (kk % self.N >= base)
        return np.where(ok, self.vals[pc], np.nan)


_RV_STORES: dict = {}  # resolved path -> (manifest stamp, Store); stores are immutable (save refuses to overwrite)


def resolve_rv_store(path: str | os.PathLike) -> Path:
    """The L26 intraday store directory: ``path`` itself when absolute, else relative to :func:`data_root` (the
    repository root in a source checkout, the working directory in an installed package)."""
    p = Path(path)
    if not p.is_absolute():
        p = data_root() / p
    if not (p / "manifest.json").is_file():
        raise FileNotFoundError(f"feature.rv_store={str(path)!r}: no store at {p} (missing manifest.json; a relative "
                                f"path is resolved against {_base_text()}); build the "
                                "intraday store first or set feature.rv_store=\"\" (off)")
    return p


def _rv_archive(path: str | os.PathLike) -> Store:
    """Cache the unmodified L26 archive once per manifest."""
    p = resolve_rv_store(path).resolve()
    st = (p / "manifest.json").stat()
    stamp = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
    key = str(p)
    with _CACHE_LOCK:
        hit = _RV_STORES.get(key)
        if hit is not None and hit[0] == stamp:
            return hit[1]
    store = Store.load(p)
    with _CACHE_LOCK:
        _RV_STORES.clear()
        _RV_STORES[key] = (stamp, store)
    return store


def _rv_visible(archive: Store, end_ns: int | None) -> Store:
    store = archive if end_ns is None else archive._raw_prefix(end_ns)
    # A revised intraday stream enters at its first-release vintage (store.first_release): no later correction leaks.
    return store.first_release()


def load_rv_store(path: str | os.PathLike, *, end_ns: int | None = None) -> Store:
    """Check only vintages visible before the exclusive request cutoff."""
    return _rv_visible(_rv_archive(path), end_ns)


def rv_matches(store: Store, rv_store: Store) -> dict[str, str]:
    """``{stream id of store: matched intraday stream id}``: same instrument (``split_stream_id``) and a strictly smaller
    bar size.  Several intraday streams of one instrument are ambiguous and refused."""
    by_inst: dict[str, str] = {}
    for isid in rv_store.streams:
        inst = split_stream_id(isid)[0]
        if inst in by_inst:
            raise ValueError(f"feature.rv_store: instrument {inst} has several streams ({by_inst[inst]}, {isid}); "
                             "the intraday store must hold one stream per instrument")
        by_inst[inst] = isid
    out = {}
    for sid in store.streams:
        isid = by_inst.get(split_stream_id(sid)[0])
        if isid is not None and rv_store.data(isid).bar_seconds < store.data(sid).bar_seconds:
            out[sid] = isid
    return out


@dataclass(frozen=True)
class FundingTable:
    """L31: the loaded funding event table: ``version`` = sha256 of the file's bytes, ``events`` per instrument id."""
    path: str
    version: str
    events: dict


_FUNDING_TABLES: dict = {}  # resolved path -> (file stamp, FundingTable)


def resolve_funding_table(path: str | os.PathLike) -> Path:
    """The L31 funding table file: ``path`` itself when absolute, else relative to :func:`data_root`."""
    p = Path(path)
    if not p.is_absolute():
        p = data_root() / p
    if not p.is_file():
        raise FileNotFoundError(f"feature.funding_table={str(path)!r}: no table at {p} (a relative path is resolved "
                                f"against {_base_text()}); build the funding table first or "
                                "set feature.funding_table=\"\" (off)")
    return p


def funding_table_from_frame(df, path: str = "", version: str = "") -> FundingTable:
    """Validate a funding frame (columns ``FUNDING_COLUMNS``; ``revision_id`` 0 when present) and build the per-instrument
    event states.  Refused: missing columns, a non-finite rate, an interval <= 0, ``available_at <= funding_time``, a
    non-increasing ``funding_time`` or a decreasing ``available_at`` within an instrument. A revised event (``revision_id`` >
    0) enters at its first-release vintage."""
    miss = [c for c in FUNDING_COLUMNS if c not in df.columns]
    if miss:
        raise ValueError(f"feature.funding_table: columns {miss} missing (need {list(FUNDING_COLUMNS)})")
    if "revision_id" in df.columns and (np.asarray(df["revision_id"]) != 0).any():
        # Revised events enter at their first-release vintage (the store rule): per (instrument, funding_time) the row
        # published first (lowest available_at, then revision_id); a later correction never reaches an earlier as-of.
        rid = np.asarray(df["revision_id"], dtype=np.int64)
        key_i = np.asarray(df["instrument_id"]).astype(str)
        key_t = _as_utc_ns(df["funding_time"])
        av0 = _as_utc_ns(df["available_at"])
        o = np.lexsort((rid, av0, key_t, key_i))
        new = np.r_[True, (key_i[o][1:] != key_i[o][:-1]) | (key_t[o][1:] != key_t[o][:-1])] if o.size else o
        df = df.iloc[np.sort(o[new])]
    inst = np.asarray(df["instrument_id"]).astype(str)
    t = _as_utc_ns(df["funding_time"])
    av = _as_utc_ns(df["available_at"])
    ih = np.asarray(df["funding_interval_hours"], dtype=np.float64)
    r = np.asarray(df["funding_rate"], dtype=np.float64)
    i64_min = np.iinfo(np.int64).min
    if ((t == i64_min).any() or (av == i64_min).any() or not np.isfinite(r).all()
            or not (np.isfinite(ih) & (ih > 0)).all() or not (av > t).all()):
        raise ValueError("feature.funding_table: missing time, non-finite rate or interval,"
                         " interval <= 0 or available_at <= funding_time")
    order = np.lexsort((t, inst))
    inst, t, av, ih, r = inst[order], t[order], av[order], ih[order], r[order]
    events = {}
    cuts = np.flatnonzero(inst[1:] != inst[:-1]) + 1
    for grp in np.split(np.arange(inst.shape[0]), cuts):
        if grp.size == 0:
            continue
        name = str(inst[grp[0]])
        tg, ag = t[grp], av[grp]
        if (tg[1:] <= tg[:-1]).any() or (ag[1:] < ag[:-1]).any():
            raise ValueError(f"feature.funding_table: {name}: funding_time must increase and available_at must not "
                             "decrease")
        events[name] = FundingEvents(time=tg, available=ag, interval_hours=ih[grp],
                                     state=funding_event_states(tg, r[grp], ih[grp]))
    return FundingTable(path=str(path), version=str(version), events=events)


def load_funding_table(path: str | os.PathLike) -> FundingTable:
    """Load (once per process and file stamp) the L31 funding table; ``version`` = sha256 of the file's bytes."""
    import pandas as pd

    p = resolve_funding_table(path).resolve()
    st = p.stat()
    stamp = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
    key = str(p)
    with _CACHE_LOCK:
        hit = _FUNDING_TABLES.get(key)
        if hit is not None and hit[0] == stamp:
            return hit[1]
    raw = p.read_bytes()
    version = hashlib.sha256(raw).hexdigest()
    tab = funding_table_from_frame(pd.read_parquet(io.BytesIO(raw)), path=key, version=version)
    with _CACHE_LOCK:
        _FUNDING_TABLES.clear()
        _FUNDING_TABLES[key] = (stamp, tab)
    return tab


def funding_matches(store: Store, table: FundingTable) -> dict[str, str]:
    """``{stream id: instrument id}`` of the streams whose instrument (``split_stream_id``) has events in the table."""
    out = {}
    for sid in store.streams:
        inst = split_stream_id(sid)[0]
        if inst in table.events:
            out[sid] = inst
    return out


def prepared_feature_hash(cfg: FeatureConfig, rv_data_version: str = "", funding_data_version: str = "",
                          ladder_data_versions=None) -> str:
    """``Prepared.feature_hash``: ``cfg.hash()``; with ``rv_store`` set it also covers the intraday store's
    ``data_version``, with ``funding_table`` set the table's content hash, with ``ladder`` set the half-lives and, per bound
    source (``ladder_data_versions = {bar_seconds: data_version}``; ``None`` / empty = none), role, bar size and
    ``data_version`` -- never a path (the features depend on that data).  With the three keys off it is ``cfg.hash()``; with
    ``funding_table`` and ``ladder`` off it is exactly the earlier (L26) value."""
    h = cfg.hash()
    if not cfg.rv_store and not cfg.funding_table and not cfg.ladder:
        return h
    d = {"feature": h}
    if cfg.rv_store:
        d["rv_data_version"] = str(rv_data_version)
    if cfg.funding_table:
        d["funding_data_version"] = str(funding_data_version)
    if cfg.ladder:
        d.update(_ladder.ladder_hash_material(ladder_data_versions or {}, cfg.ladder_halflife_seconds))
    blob = json.dumps(d, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def resolve_source_store(path: str | os.PathLike) -> Path:
    """A bound source store directory (``panels[].sources[].path``): ``path`` itself when it holds a store (absolute, or
    relative to the working directory like ``panels[].path``), else relative to the repository root (source checkout
    only; an installed package has none); refused if neither."""
    p = Path(path)
    if (p / "manifest.json").is_file():
        return p
    q = data_root() / p
    if not p.is_absolute() and (q / "manifest.json").is_file():
        return q
    raise FileNotFoundError(f"source store {str(path)!r}: no store at {p}"
                            f"{'' if p.is_absolute() else f' or {q}'} (missing manifest.json)")


def source_stores(sources, load=None, *, end_ns=None) -> dict:
    """Data binding by role -> ``{bar_seconds (float): Store}``.

    ``sources``: ``None`` / empty, a mapping ``{bar_seconds: Store | store directory}`` (``api.predict``), or the run-level
    list ``panels[].sources = [{"bar_seconds": f, "path": dir}]``.  A directory is opened with ``load(resolved path)``
    (default ``Store.load``; the callers pass their own cut loader, so nothing after their bound is materialised).  Refused:
    two sources of one bar size, a bar size <= 0, a store that holds streams but none of the bar size it is bound as."""
    if not sources:
        return {}
    pairs = (list(sources.items()) if hasattr(sources, "items")
             else [(e["bar_seconds"], e["path"]) for e in sources])
    out: dict = {}
    for key, val in pairs:
        f = float(key)
        if not (math.isfinite(f) and f > 0):
            raise ValueError(f"source bar_seconds must be a positive number, got {key!r}")
        if f in out:
            raise ValueError(f"two sources are bound as bar_seconds={f:g}")
        if val is None:
            continue
        if isinstance(val, Store):
            st = val if end_ns is None else val._raw_prefix(end_ns)
        else:
            st = (load or Store.load)(resolve_source_store(val))
        if st.streams and not _ladder.source_index(st, f):
            bars = {float(st.data(sid).bar_seconds) for sid in st.streams}
            raise ValueError(f"the source bound as bar_seconds={f:g} holds no stream of that bar size (it holds "
                             f"{sorted(bars)})")
        out[f] = st
    _ladder.check_roles(out)
    return out


def prepare(store: Store, cfg: FeatureConfig, sources=None, *, _rv_end_ns=None, _rv_source=None) -> Prepared:
    """Per-stream causal recursion over all bars of the store (+ the L26 intraday store when ``cfg.rv_store`` is set, + the
    L31 funding table when ``cfg.funding_table`` is set, + the finer stores bound by role when ``cfg.ladder`` is set).

    ``sources`` (L35): ``{bar_seconds: Store}`` (or anything :func:`source_stores` accepts) = the
    finer stores of the same instruments, bound by role "ladder".  Read only with ``cfg.ladder``; ``None`` / empty = no
    source (every stream gets its own-stream rungs and presence 0); a stream without a match in a source likewise."""
    # Keep the historical archive version for the training/checkpoint contract.
    # Serving binds a single immutable source view to both features and the key.
    rv_archive = (_rv_source if _rv_source is not None else _rv_archive(cfg.rv_store)) if cfg.rv_store else None
    rv_store = _rv_visible(rv_archive, _rv_end_ns) if rv_archive is not None else None
    match = rv_matches(store, rv_store) if rv_store is not None else {}
    ftab = load_funding_table(cfg.funding_table) if cfg.funding_table else None
    fmatch = funding_matches(store, ftab) if ftab is not None else {}
    lsrc = source_stores(sources) if cfg.ladder else {}
    lbound = _ladder.bind_sources(store, lsrc) if cfg.ladder else {}
    sdata = {sid: store.data(sid) for sid in store.streams}
    streams: dict[str, PreparedStream] = {}
    if cfg.calendar_har:      # two calendar rungs that are the same number of bars are equal columns: say so, once per bar size
        for bs in sorted({float(sd.bar_seconds) for sd in sdata.values()}):
            dup = har_duplicate_rungs(bs, cfg.har_halflife_days)
            if dup:
                warnings.warn(f"feature.har_halflife_days: for bar_seconds={bs:g} the rungs {dup} (days) resolve to the "
                              "same half-life in bars (floor: one bar), so their har_state columns are equal; list "
                              "half-lives of at least one bar for this bar size", UserWarning, stacklevel=2)
    tasks = []
    total_rows = 0
    for sid, sd in sdata.items():
        sd = first_release(sd)               # revised bars: first-release vintage (causal at every as-of)
        rv_sd = rv_store.data(match[sid]) if sid in match else None
        fev = ftab.events[fmatch[sid]] if sid in fmatch else None
        tasks.append((sid, sd, rv_sd, fev, lbound.get(sid)))
        total_rows += int(sd.n_rows)
    if len(tasks) >= 2 and total_rows >= 32_768:
        n_workers = min(len(tasks), os.cpu_count() or 1, 8)
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(prepare_stream, sid, sd, cfg, rv_sd, fev, lsrc_s)
                    for sid, sd, rv_sd, fev, lsrc_s in tasks]
            for (sid, *_), fut in zip(tasks, futs):
                streams[sid] = fut.result()
    else:
        for sid, sd, rv_sd, fev, lsrc_s in tasks:
            streams[sid] = prepare_stream(sid, sd, cfg, rv_sd, fev, lsrc_s)
    rv_version = rv_archive.data_version if rv_archive is not None else ""
    f_version = ftab.version if ftab is not None else ""
    l_versions = {f: str(st.data_version) for f, st in sorted(lsrc.items())}
    return Prepared(streams, store.data_version, prepared_feature_hash(cfg, rv_version, f_version, l_versions), store.meta,
                    seasonality=bool(cfg.seasonality), calendar_har=bool(cfg.calendar_har),
                    rv_state=bool(cfg.rv_store), rv_data_version=rv_version, slot_season=bool(cfg.slot_season),
                    funding_state=bool(cfg.funding_table), funding_data_version=f_version,
                    ladder=bool(cfg.ladder), ladder_halflife_seconds=tuple(cfg.ladder_halflife_seconds) if cfg.ladder else (),
                    ladder_data_versions=l_versions, slot_layout=str(cfg.slot_layout) if cfg.slot_season else "auto",
                    rough_vol_features=bool(cfg.rough_vol_features))


# --------------------------------------------------------------------------- query scalars
def query_scalars_arrays(
    close_k: np.ndarray, avail_k: np.ndarray, vol_k: np.ndarray, bar_seconds, asof_ns: np.ndarray
) -> np.ndarray:
    """Vectorised query scalars for visible bars (the sampler masks unavailable context rows)."""
    close_k = np.asarray(close_k, dtype=np.int64)
    avail_k = np.asarray(avail_k, dtype=np.int64)
    vol_arr = np.asarray(vol_k, dtype=np.float64)
    asof_ns = np.asarray(asof_ns, dtype=np.int64)
    bs = np.asarray(bar_seconds, dtype=np.float64)
    shape = np.broadcast_shapes(close_k.shape, avail_k.shape, vol_arr.shape, bs.shape, asof_ns.shape)
    out = np.zeros(shape + (S_QUERY,), dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[..., 0] = np.log1p(elapsed_ns(asof_ns, close_k) * 1e-9 / bs)
        out[..., 1] = elapsed_ns(avail_k, close_k) * 1e-9 / bs
        out[..., 2] = np.log(bs) / 16.0
        out[..., 3] = np.log(vol_arr * np.sqrt(YEAR_SECONDS / bs))
    return out


def season_scalars(asof_ns) -> np.ndarray:
    """``feature.seasonality`` (L1): f32[..., 4] = sin/cos(2 pi hour_UTC / 24), sin/cos(2 pi weekday / 7) of ``asof``.

    A pure function of the as-of time (known at decision time: no leakage).  ``hour_UTC`` is fractional; ``weekday`` is the
    UTC day of week (Monday = 0).  The venue's own session pattern is learnable from these together with the
    ``calendar_id`` category; session phase / state need a calendar table and are not part of this implementation."""
    t = np.asarray(asof_ns, dtype=np.int64)
    hour = (t % DAY_NS).astype(np.float64) / 3.6e12
    wd = (((t // DAY_NS) + 3) % 7).astype(np.float64)
    a, b = 2.0 * np.pi * hour / 24.0, 2.0 * np.pi * wd / 7.0
    return np.stack([np.sin(a), np.cos(a), np.sin(b), np.cos(b)], axis=-1).astype(np.float32)


def query_scalars(ps: PreparedStream, k: int, asof_ns: int) -> np.ndarray:
    """age, avail_lag, log(bar_s)/16, log(annualised vol_k), observed-fraction placeholder (0)."""
    if k < 0 or k >= ps.close_time.shape[0]:
        raise IndexError(f"bar index {k} out of range for {ps.sid}")
    if asof_ns < ps.available[k]:
        raise ValueError(f"{ps.sid}: bar {k} is not available at asof (look-ahead)")
    return query_scalars_arrays(ps.close_time[k], ps.available[k], ps.vol[k], ps.bar_seconds, asof_ns)
