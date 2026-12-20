"""LATVORA-1 release profiles (```` sections 12-15).

A *profile* is the versioned key set of one member (one bar size) of one release variant:

* ``SELF`` -- the measured recommended setting of that resolution class: pooled head with the
  state-dependent shape (L19 + L32), structured location, unit shape, zero drift (L15 / L16 / L21), the explicit
  term-structure skip over the last bar and the query scalars (L17 / L28), Yang-Zhang volatility with the extra scale
  features, the calendar-time HAR state (L24), all-bar training (L14 / L23); intraday members add the hour / weekday and
  slot seasonality (L1 / L29); the hourly member may bind the finer-resolution realised variance (L26 by path, or its
  role-bound equivalent L35).
* ``REL``  -- SELF plus the relational capability (L33): the same-market cross-sectional statistics, a zero-initialised
  per-market loading fitted on the FROZEN SELF tensors (``rmf.relational.train_relational``) and admitted per market only
  if it passes the forward gate inside the training data.  A measured relational GAIN is NOT shown (the documentation): the profile ships the capability, not a claim.  REL is trained in two steps (SELF base, then stage C).

Functions (the contract other modules code against)::

    release_profile(variant, bar_seconds, *, external=False, sources=None, binding=None) -> {dotted key: value}
    profile_config(variant, bar_seconds, *, panels, split, device="cpu", seed=11, external=False, extra=None) -> config
    hpo_space(variant, bar_seconds) -> search space + the non-searchable keys with reasons
    inert_keys(variant, bar_seconds) -> schema-required keys no release code path reads
    describe(variant, bar_seconds)  -> which elements (L-numbers) are on and why (evidence references)
    profile_document(variant, bar_seconds) / write_profile_files(directory) -> the versioned JSON files of configs/models/
    size_plan(variant, bar_seconds, size, ...) -> the plan of a sized profile (rmf.sizing)

Sizes (``rmf.sizing``).  Every function above takes
``size=`` / ``rel_size=`` / ``policy=`` / ``dims=``:

* ``size`` -- ``None`` / ``"core"`` (default): the measured small core, exactly the
  profile of before (the same keys, config hash and versioned files).  Opt-in: a width of the scale MLP (``"w1024"`` =
  1024 neurons) or a target parameter count of the shared core (an integer or text: ``"1m"``, ``"2.5m"``,
  ``"10m"``, ``"750k"`` -- no list of sizes, no upper bound).  The size is resolved to EXPLICIT ``net.*`` keys by the
  planner, so a config, its hash and an artifact depend on the keys, never on the size text;
* ``policy`` -- how a size is spent: ``None`` / ``"width"`` (the width of the scale MLP), ``"balanced"`` (a scale encoder
  over the target's window; the MLP keeps the core's size) or a mapping of overrides (``rmf.sizing.POLICIES``);
* ``rel_size`` (REL) -- the relational hidden term (L36), its own dial, off by default: ``None`` / ``"none"``,
  ``"default"`` (the policy's modest block), a width (``"w64"``) or a parameter count.  ``size`` sizes the shared core, so
  REL = SELF + the relational keys at every size, and a SELF artifact of a size is the base of the REL model of that size;
* ``dims`` -- data-derived dimensions the plan cannot know without the data (``{"n_groups": markets + 1}``); the widths of
  the feature matrix and of the query scalars follow from the profile's own feature keys and the binding.

A sized profile carries the regularisation keys of its policy (``rmf.sizing.regularisation_keys``; the MLP's dropout,
structured weight decay, a shorter patience, ...) and is labelled ``measured: false``: no gain from size is measured.  The
one real-data measurement of a sized setting (the run: hourly pilot, fold H1, three seeds, 2x1024
scale MLP WITHOUT the profile's regularisation keys) found 2x1024 minus the 2x32 core = +0.00008 +- 0.00023 (not
resolved) and memorisation after the first or second epoch -- which is why the default stays the core.

Rules
-----
* Any bar size > 0 gives a valid profile: the key set follows the bar-size CLASS --
  ``intraday`` (< 1 day) or ``daily`` (one day or longer) -- and the grid keys (evaluation cells, trained horizon range,
  label slack, anchor strides) follow generic rules in calendar time.  The rules reproduce the three measured members
  (900 s, 3600 s, 86400 s) exactly; every other bar size is an extrapolation and is labelled ``measured: false``.
* The profile never holds a path, a stream list, a split or a device: those are the data binding (``profile_config``).
* Capacity is a dial, not a cap: the profile is the small measured core; ``hpo_space`` holds the capacity dimensions
  (``net.scale_hidden`` / ``scale_layers`` / ``mixture_k`` / ``net.scale_encoder*``) and no parameter ceiling exists
 .
* ``external=True`` (an integrating application; never this repository's research scripts) adds exactly
  ``protocol.seal_policy="external"``, ``artifact.schema="v2"``, ``forecast.scope_mode="range"``.

Differences from the measured runs -- three (stated in ``describe()["differences_from_measured_runs"]``, tested in
``tests/test_profiles.py``): the profile sets ``calibration.method="none"`` (the documentation: no multiplier helped out
of sample; the measured runs were trained with the then-default ``sigma_scale`` and their headline numbers are the RAW
mixture), ``train.selection_stride=1`` (dense selection; the measured runs selected their epoch on the
thinned ``data.row_stride`` anchors) and ``net.loc_own=true`` (L25, the measured runs had no
location path; the shift is zero-initialised, so the network starts at the measured model, and its coefficients are
trained).  Dense selection changes WHICH rows pick the epoch -- every observed target bar of the selection slice as a
close anchor, no event anchors -- not the rule (lowest the evaluation balanced sCRPS, strict improvement, same
patience, raw vs EMA weights compared on the same slice); the selected epoch may therefore differ from the measured
runs'.  With the three keys set back the profile config has the measured config's hash.

Only the standard library, ``rmf.config`` and ``rmf.features.source_checkout_root`` are imported here (numpy / scipy through
``rmf.features``; no torch).  ``MODELS_DIR`` is the repository's ``configs/models/`` in a source checkout and ``None`` in an
installed package.
"""
from __future__ import annotations

import copy
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from . import sizing as Z
from .config import (ConfigError, HASH_NEUTRAL_DEFAULTS, SCHEMA, SCHEMA_VERSION, apply_flat, load_config, load_defaults,
                     resolve_data_file, validate_config)
from .features import source_checkout_root
from .hpo_keys import NON_SEARCHABLE, SIMPLICITY_ORDER

PROFILE_SCHEMA = "latvora1-profile/v1"
HPO_SPACE_SCHEMA = "latvora1-hpo-space/v1"
RELEASE = "LATVORA-1"
VARIANTS = ("SELF", "REL")
DAY = 86400.0
CLASS_INTRADAY, CLASS_DAILY = "intraday", "daily"
RELEASE_BARS = (60.0, 900.0, 3600.0, 14400.0, 86400.0)   # versioned JSON profiles under configs/models/
MEASURED_BARS = (900.0, 3600.0, 86400.0)               # the members with measured evidence
BINDINGS = ("rv_store", "ladder")                      # how a finer store of the same instruments is bound
EXTERNAL_KEYS = {"protocol.seal_policy": "external", "artifact.schema": "v2", "forecast.scope_mode": "range"}
OBJECTIVE_DENSE = "sel_dense_forward"                  # rmf.hpo objective of the release search
# the repository root only in a source checkout; an installed package has none (no path outside the package is guessed)
_ROOT = source_checkout_root(__file__)
MODELS_DIR = None if _ROOT is None else _ROOT / "configs" / "models"

# the evaluation weight tables that carry a panel of this repository (file name -> version); any other panel is scored
# with equal weights over its d = 1 evaluation cells (built in memory by rmf.latvora)
WEIGHT_TABLES = (("protocol_weights.json", "protocol_weights_v1"), ("protocol_weights_m15.json", "protocol_weights_m15_v1"))
DEFAULT_WEIGHTS_VERSION = WEIGHT_TABLES[0][1]
# ---- sizes (module docstring; rmf.sizing).  The release default is the measured core: sizing is opt-in.
CORE = Z.CORE
DEFAULT_SIZE = CORE
SIZED_MEASUREMENT = ("no measured evidence of a gain from size.  The one real-data measurement of a sized setting (the "
                     "run: hourly pilot, fold H1, three seeds, 2x1024 scale MLP without the sized "
                     "profile's regularisation keys): 2x1024 minus the 2x32 core = +0.00008 +- 0.00023 (not resolved); "
                     "best epoch 1 / 2 / 1, after which the selection score worsens while the training loss keeps falling "
                     "(memorisation).  The release default is therefore the core")


class ProfileError(ValueError):
    """A profile request that cannot be served (unknown variant, a bar size that is not a positive finite number, a
    source that is not finer than the member, an unknown binding)."""


# ---------------------------------------------------------------------------------------------------------------------
# arguments
# ---------------------------------------------------------------------------------------------------------------------
def _variant(variant: str) -> str:
    v = str(variant).strip().upper()
    for prefix in ("LATVORA-1-", "LATVORA1-", "LATVORA1_", "LATROVA-1-"):
        if v.startswith(prefix):
            v = v[len(prefix):]
    if v not in VARIANTS:
        raise ProfileError(f"variant must be one of {VARIANTS}, got {variant!r}")
    return v


def _bar(bar_seconds) -> float:
    try:
        b = float(bar_seconds)
    except (TypeError, ValueError):
        raise ProfileError(f"bar_seconds must be a number > 0, got {bar_seconds!r}") from None
    if isinstance(bar_seconds, bool) or not (math.isfinite(b) and b > 0):
        raise ProfileError(f"bar_seconds must be a finite number > 0, got {bar_seconds!r}")
    return b


def bar_class(bar_seconds) -> str:
    """``"intraday"`` (< one day) or ``"daily"`` (one day or longer)."""
    return CLASS_INTRADAY if _bar(bar_seconds) < DAY else CLASS_DAILY


def bar_tag(bar_seconds) -> str:
    """The bar size as it appears in a file name: ``"3600"``, ``"86400"``, ``"0.5"`` (``%g`` of the seconds)."""
    return f"{_bar(bar_seconds):.12g}"


def _size(size) -> object:
    """A size argument in its normal form (``rmf.sizing.parse_size``); ``None`` / ``"default"`` = :data:`DEFAULT_SIZE`."""
    if size is None or (isinstance(size, str) and size.strip().lower() == "default"):
        return DEFAULT_SIZE
    try:
        return Z.parse_size(size)
    except Z.SizingError as exc:
        raise ProfileError(str(exc)) from None


def _no_rel_size(rel_size) -> bool:
    return rel_size is None or (isinstance(rel_size, str) and rel_size.strip().lower() == Z.NONE) or (
        isinstance(rel_size, (int, float)) and not isinstance(rel_size, bool) and rel_size == 0)


def is_core(size=None, rel_size=None) -> bool:
    """True iff the arguments name the unsized profile: ``size`` core (the default) and no relational hidden term."""
    return _size(size) == CORE and _no_rel_size(rel_size)


def size_suffix(size=None, rel_size=None, policy=None) -> str:
    """The suffix a sized profile's name carries: ``""`` for the core; else ``_<size tag>`` (``_core`` when only the
    relational hidden term is sized), ``_balanced`` under that policy, ``_rel<tag>`` with a relational hidden term."""
    if is_core(size, rel_size):
        return ""
    try:
        out = "_" + Z.size_tag(_size(size))
        if _size(size) != CORE and Z.policy_name(policy) != Z.DEFAULT_POLICY:
            out += "_" + Z.policy_name(policy)
        if not _no_rel_size(rel_size):
            out += "_rel" + (Z.REL_DEFAULT if isinstance(rel_size, str) and rel_size.strip().lower() == Z.REL_DEFAULT
                             else Z.size_tag(rel_size))
    except Z.SizingError as exc:
        raise ProfileError(str(exc)) from None
    return out


def profile_name(variant: str, bar_seconds, size=None, rel_size=None, policy=None) -> str:
    return f"latvora1_{_variant(variant).lower()}_{bar_tag(bar_seconds)}{size_suffix(size, rel_size, policy)}"


def _sources(sources, bar: float) -> dict[float, str]:
    """``{bar_seconds: store directory}`` of the finer stores, ascending; every source must be finer than the member."""
    if not sources:
        return {}
    if not isinstance(sources, Mapping):
        raise ProfileError("sources must be a mapping {bar_seconds: store directory}")
    out: dict[float, str] = {}
    for k, v in sources.items():
        f = _bar(k)
        if f >= bar:
            raise ProfileError(f"source bar_seconds={f:g} is not finer than the member's bar_seconds={bar:g}")
        if not isinstance(v, str) or not v:
            raise ProfileError(f"source {f:g}: the store directory must be a non-empty string")
        if f in out:
            raise ProfileError(f"source bar_seconds={f:g} is given twice")
        out[f] = v
    return dict(sorted(out.items()))


def _binding(binding, external: bool) -> str:
    b = ("ladder" if external else "rv_store") if binding is None else str(binding)
    if b not in BINDINGS:
        raise ProfileError(f"binding must be one of {BINDINGS}, got {binding!r}")
    return b


# ---------------------------------------------------------------------------------------------------------------------
# the grid rules (calendar time -> bars); exact at the measured members
# ---------------------------------------------------------------------------------------------------------------------
_INTRADAY_TARGETS = (3600.0, 14400.0, 86400.0, 604800.0, 2592000.0)     # 1 h, 4 h, 24 h (primary), then 1 week, 30 days
_DAILY_TARGETS = (1.0, 5.0, 21.0, 63.0, 252.0)                          # trading days: 1 day, 1 week, 1 month, ...
_MEASURED_HORIZON_MAX = {3600.0: 48}        # the hourly panel preset trains horizons to 48 bars (grid.py PILOTS)
SLACK_BARS = {CLASS_INTRADAY: 6.0, CLASS_DAILY: 5.0}                    # label.span_slack_seconds in bars (grid.py PILOTS)
ANCHOR_SPAN_SECONDS = 144000.0              # data.row_stride of the intraday presets = 40 hours (40 at 1 h, 160 at 15 m)
TRAIN_SPAN_SECONDS = 7200.0                 # train.row_stride below one hour = one anchor per 2 hours (8 at 15 m)
PLACEBO_SPAN_SECONDS = 8 * 604800.0         # data.placebo.shift_max_bars of the intraday presets = 8 weeks


def _trading_days(bar: float) -> float:
    """Trading days one bar spans: calendar days below a week, 5 per week from a week on (a weekly bar = 5)."""
    return bar / DAY if bar < 7 * DAY else bar / (7 * DAY) * 5.0


def eval_horizons(bar_seconds) -> list[int]:
    """The three primary horizons (bars).  Intraday: 1 h, 4 h, 24 h in bars (at least one bar each; when two coincide
    the next calendar targets -- one week, 30 days -- fill in).  Daily or longer: 1, 5, 21 trading days in bars (then 63,
    252).  Measured members: 900 s -> 4, 16, 96; 3600 s -> 1, 4, 24; 86400 s -> 1, 5, 21."""
    b = _bar(bar_seconds)
    if b < DAY:
        cands = [max(1, int(round(t / b))) for t in _INTRADAY_TARGETS]
    else:
        td = _trading_days(b)
        cands = [max(1, int(round(n / td))) for n in _DAILY_TARGETS]
    out: list[int] = []
    for h in cands:
        if h not in out:
            out.append(h)
        if len(out) == 3:
            break
    k = out[-1]
    while len(out) < 3:                      # bars of a month or longer: keep three distinct horizons
        k += 1
        out.append(k)
    return sorted(out)


def grid_keys(bar_seconds) -> dict:
    """The keys that depend on the bar size itself (evaluation cells, trained horizon range, label slack, strides)."""
    b = _bar(bar_seconds)
    cls = bar_class(b)
    hs = eval_horizons(b)
    out: dict[str, Any] = {
        "data.eval_dh": [[1, h] for h in hs] + [[0, h] for h in hs],
        "data.horizon_min": 1,
        "data.horizon_max": int(_MEASURED_HORIZON_MAX.get(b, hs[-1])),
        "data.delays": [0, 1],
        "label.span_slack_seconds": SLACK_BARS[cls] * b,
    }
    if cls == CLASS_INTRADAY:
        out["data.row_stride"] = max(1, int(round(ANCHOR_SPAN_SECONDS / b)))
        out["train.row_stride"] = 1 if b >= 3600.0 else max(1, int(round(TRAIN_SPAN_SECONDS / b)))
        out["data.placebo.shift_max_bars"] = max(400, int(round(PLACEBO_SPAN_SECONDS / b)))
    else:
        out["data.row_stride"] = 10
        out["train.row_stride"] = 1
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the key sets
# ---------------------------------------------------------------------------------------------------------------------
# structural core + measured optimisation setting, common to every member of both variants (R0)
_COMMON: dict[str, Any] = {
    "net.family": "D", "net.mode": "self",
    "net.head_shape": "pooled", "net.shape_state": True,                       # L19, L32
    "net.loc_mode": "structured", "net.head_scale": "unit", "net.drift_mode": "zero",   # L15, L16, L21
    "net.scale_skip": "termstruct_q", "net.scale_mlp": True, "net.query_basis": "fourier",   # L17 / L28 (+ the small MLP)
    # L25 (a SIGNED expected return is a requirement): the own-return location shift.  It is
    # zero-initialised, so the network starts at the measured zero-location model; no gain is shown (LOC_OWN_EVIDENCE)
    "net.loc_own": True,
    "net.mixture_k": 4, "net.scale_hidden": 32, "net.scale_layers": 2,
    "feature.vol_estimator": "yang_zhang", "feature.extra_scale_features": True,   # grid.py FAMILY_OVERRIDES["D"]
    "feature.calendar_har": True,                                               # L24
    "train.dedupe_bars": True, "train.anchor_phase": "fixed",                   # L23
    "data.batch": 512, "train.ema_decay": 0.999, "train.max_epochs": 8, "train.patience": 5,
    "train.w_nll": 1.0, "train.w_crps": 1.0, "train.weight_decay": 0.01, "train.warmup_steps": 100, "train.grad_clip": 1.0,
    "calibration.method": "none",                                               # the documentation
    "train.selection_stride": 1, "train.selection_max_rows": 0, "train.selection_weights": "best_of",
}
# elements that are OFF in the release (code stays).  Every value is the schema default, written out so the
# profile states the decision instead of inheriting it.
_OFF: dict[str, Any] = {
    "net.rel": "none", "net.context_pool": "state", "data.xs_stats": False,      # REL switches these on
    "net.scale_encoder": "none", "net.scale_encoder_width": 32, "net.scale_encoder_depth": 1,   # L34: the capacity dial
    "net.cross_channel": False, "net.context_fusion": True, "data.fresh_pairs": False,   # L11 / L13
    "net.scale_har_skip": False, "net.scale_pool_stats": ["mean"],              # L2 / L3b
    "net.loc_signals": "none", "net.loc_funding": False, "feature.funding_table": "",   # L22 / L31
    "net.head_symmetric": False, "net.scale_class": False,                      # L27 / L30
    "data.horizon_sampling": "loguniform",                                      # grid_mix: no effect
    "train.gate_l1": 0.0, "train.loc_l2": 0.0,
    "train.param_groups": "single", "train.anchor_l2": 0.0, "train.stage_a_epochs": 0, "train.stage_a_lr": 0.0,   # N3: a hypothesis
    "feature.ladder": False, "feature.rv_store": "",                            # bound by ``sources`` only
}
# budget keys the measured runs carried (grid.py BUDGET_OVERRIDES + the measured command lines).  No
# release code path reads them (``inert_keys``); they are pinned so the merged config equals the measured one key by key.
_BUDGET: dict[str, Any] = {
    "data.lookback": 64, "data.context_lookback": 64, "data.pair_window": 128,
    "net.d_model": 64, "net.r_latent": 16, "net.k_attend": 32, "net.dropout": 0.3,
}
_INTRADAY: dict[str, Any] = {
    "train.lr": 0.003,                                                          # the documentation
    "feature.seasonality": True, "feature.slot_season": True, "feature.slot_halflife_days": 28.0,   # L1, L29
    "data.anchor_mode": "target_close",
}
_DAILY: dict[str, Any] = {
    "train.lr": 0.0003,                                                         # the measured daily runs
    "feature.seasonality": False, "feature.slot_season": False,
    "data.anchor_mode": "event", "data.event_anchor_max": 1,                    # L12 (training anchors; the measured runs)
    "net.context_dropout": 0.3,                                                 # carried by the measured daily command lines
}
# REL = SELF + these (rmf.relational: nothing else may differ from the SELF base)
_REL: dict[str, Any] = {
    "net.mode": "relational", "net.rel": "xs", "data.xs_stats": True, "net.context_pool": "none",
    "net.rel_stats": ["z2", "gk", "f9", "har1"], "net.rel_group": "calendar", "net.rel_min_peers": 10,
    "net.rel_fresh_bars": 1.5,
    "train.rel_stage": "frozen_base", "train.rel_l2": 0.001, "train.rel_min_group_rows": 20000,
    "train.rel_forward_gate": True, "train.rel_gate_blocks": 3, "train.rel_gate_se_mult": 1.0,
    "train.rel_gate_block_days": 21,
}
REL_KEYS = tuple(sorted(_REL))
# the keys of the relational hidden term (L36): opt-in (``rel_size``), so the measured REL profile does not
# state them (they sit at their off defaults); a REL profile with the term sets them, and they are relational keys
REL_BLOCK_KEYS = ("net.rel_bound", "net.rel_dropout", "net.rel_hidden", "net.rel_layers",
                  "train.rel_hidden_l2")
REL_EXPERIMENT_KEYS = ("net.rel_loc", "net.rel_loc_bound", "net.rel_loc_own", "net.rel_norm_readout",
                       "net.rel_hidden_loc", "net.rel_unknown_fallback", "net.xs_linear_norm",
                       "net.rel_structured_mask", "net.cross_loc_mass_floor", "net.cross_loc_bound",
                       "net.loc_signals_bound", "train.cross_loc_lr_mult",
                       "train.joint_rel_l2", "train.rel_fit_horizon", "train.rel_fit_direction_lbfgs",
                       "train.rel_gate_direction",
                       "train.rel_selection_guard", "train.rel_gate_placebo_days", "train.rel_gate_schedule",
                       "train.rel_gate_holdout", "train.rel_min_group_days")
FULL_HYBRID_PRESET = "full-hybrid"
MULTISCALE_PRESET = "full-hybrid-multiscale"
FLSDA_PRESET = "full-hybrid-flsda"
FLSDA_V2_PRESET = "full-hybrid-flsda-v2"
HYBRID_PRESETS = (FULL_HYBRID_PRESET, "dir_boost", MULTISCALE_PRESET, FLSDA_PRESET, FLSDA_V2_PRESET)
# FLSDA (opt-in research preset; the full-hybrid defaults are NOT changed): the full-hybrid preset
# plus the faithful location / scale split, the direction core with gain-8 skew and an even-regime FiLM, direction
# losses on detached scales, asymmetric PCGrad, day-cluster weighting and the Pareto-guarded checkpoint, scoped by bar.
_FLSDA_DIR_W = {60.0: (.04, .03, .02), 300.0: (.04, .03, .02), 900.0: (.05, .04, .03), 3600.0: (.05, .04, .03),
                14400.0: (.06, .05, .04), 86400.0: (.06, .05, .04)}


# FLSDA decision layer: DecisionCalibration.fit(..., expected_methods=FLSDA_EXPECTED_METHODS) -- the through-origin
# slope (no calibration-period drift carried forward).  Decision calibration is fit by the caller, not the trainer, so
# this is a documented argument, not a training key (no config-hash effect).
FLSDA_EXPECTED_METHODS = ("linear_zero",)


_FLSDA_OPT_IN_ONLY = frozenset({"net.dir_core_skew_gain", "net.dir_core_film", "train.dir_pcgrad",
                                "train.day_cluster_weight", "train.selection_pareto_tol"})


DAILY_SELF_E1 = {
    "train.faithful_loc_scale_split": True, "train.brier_detach_scale": True, "train.rank_detach_scale": True,
    "train.split_grad_clip": True, "train.nll_beta": 0.5, "train.ema_dir_mode": "raw_loc",
    "net.dir_core": "dual_stream", "net.dir_core_loc_bound": 0.35, "net.dir_isolated_shift": 0.0,
    "net.dir_impulse": 0.0, "net.dir_impulse_shape": "last", "net.dir_impulse_eval_only": False,
    "train.w_bce_dir": 0.06, "train.w_rnad_dir": 0.05, "train.dir_stage_epochs": 2, "train.dir_stage_on_stop": True,
    "train.dir_stage_lr_policy": "proportional", "train.loc_readout": "ridge", "net.dir_core_h_shrink": True}

DAILY_REL_PRUNED = ("train.plateau_restart_best", "train.plateau_lr_patience", "train.plateau_lr_factor",
                    "train.loc_readout", "net.dir_core_skew")


def _flsda_v2_overrides(v: str, b: float) -> dict:
    """FLSDA-v2 report (opt-in research preset): daily only (intraday has no trainable direction stage and
    no measured arm; the full-hybrid preset is returned unchanged there). REL = M2 (ATJA + leptokurtic ladder + shape
    LR 1.4); SELF = the report's 1d SELF row on the FLSDA E1 SELF (ATJA 1.5 + Post-TSGA + lepto + shape LR 1.3 + SHASH-MC)."""
    if b < DAY:
        return {}
    if v == "REL":
        return {"train.dir_core_cool_epochs": 2.0, "train.dir_core_ema_decay": 0.9, "train.dir_core_ema_lock": True,
                "net.gmm_init": "lepto_ladder", "train.shape_lr_mult": 1.4}
    out = {k: x for k, x in _flsda_overrides(v, b).items()}
    out.update({"train.dir_core_cool_epochs": 1.5, "train.dir_core_ema_decay": 0.92, "train.dir_core_ema_lock": True,
                "train.dir_core_tsga": "post_eb", "train.dir_core_wd": 0.5, "train.dir_core_tsga_tau": 1.15,
                "net.gmm_init": "lepto_ladder", "train.shape_lr_mult": 1.3,
                "net.dir_core_skew": True, "net.dir_core_skew_mode": "shash_mc"})
    return out


def _flsda_overrides(v: str, b: float) -> dict:
    wb, wr, wl = _FLSDA_DIR_W.get(b, _FLSDA_DIR_W[86400.0] if b >= 86400.0 else _FLSDA_DIR_W[3600.0])
    out = {"train.faithful_loc_scale_split": True, "train.brier_detach_scale": True, "train.rank_detach_scale": True,
           "train.split_grad_clip": True, "train.nll_beta": 0.5, "train.ema_dir_mode": "raw_loc",
           "net.dir_core": "dual_stream", "net.dir_core_skew": True, "net.dir_core_skew_gain": 8.0,
           "net.dir_core_film": True, "net.dir_core_loc_bound": 0.35,
           "net.dir_isolated_shift": 0.0,        # the skewed core replaces the daily-SELF isolated shift (exclusive)
           "net.dir_impulse": 0.0, "net.dir_impulse_shape": "last", "net.dir_impulse_eval_only": False,
           "train.w_bce_dir": wb, "train.w_rnad_dir": wr, "train.dir_pcgrad": True, "train.day_cluster_weight": True,
           "train.selection_pareto_tol": 0.0005,
           "train.dir_stage_epochs": 1 if b <= 300.0 else 2,
           "train.dir_stage_on_stop": True,
           "train.dir_stage_lr_policy": "proportional",
           "train.loc_readout": "off" if b <= 300.0 else "ridge"}
    if v == "REL":
        out.update({"train.w_lambdarank_ic": wl, "train.lambdarank_beta_neutral": True})
    if b >= 86400.0:                                  # resolution-scoped: m2 helped daily, hurt hourly AUC
        out.update({"net.spectral_regime_feats": True, "net.scale_nrm_agg": True})
        # R10 h21 fix (Fhs): the core location shift x h^-1/2.  Two windows x 3 seeds vs E1: NLL -.0025 /
        # -.0056, sCRPS ~0 / -.0020, Brier -.00005 / -.0011, h21 NLL -.011 / -.006 (window-2 h21 regression halved);
        # slipped: AUC -.008 / -.006, 0.5-threshold strict-down recall -.07 / -.008 (AP_down kept)
        out["net.dir_core_h_shrink"] = True
    return out
PRESETS = ("core", "v2", *HYBRID_PRESETS)
_V2_BASE: dict[str, Any] = {
    "net.d_model": 32,
    "net.dropout": 0.4,
    "net.context_dropout": 0.4,
    "net.scale_encoder": "summary",
    "net.scale_encoder_width": 32,
    "net.scale_encoder_depth": 2,
    "net.scale_encoder_dropout": 0.4,
    "net.scale_encoder_drop_path": 0.25,
    "net.scale_encoder_shape": True,
    "net.scale_encoder_bound": 0.5,
    "net.scale_encoder_shape_bound": 1.0,
    "net.scale_encoder_loc": True,
    "net.scale_encoder_loc_bound": 0.01,
    "net.scale_encoder_dir_feats": True,
    "net.head_symmetric": False,
    "data.horizon_sampling": "grid_mix",
    "train.param_groups": "structured",
    "train.decay_loc": True,
    "train.loss_scale": "reference",
    "train.w_crps": 1.5,
    "train.w_nll": 0.5,
    "train.w_brier": 0.05,
    "train.w_rank": 0.02,
    "train.loc_mean_l2": 10.0,
    "train.loc_lr_mult": 0.12,
    "train.weight_decay": 0.02,
    "train.ema_decay": 0.998,
    "train.max_epochs": 12,
    "train.patience": 6,
}
_V2_REL: dict[str, Any] = {
    "net.rel_stats": ["z2", "gk", "f9", "har1", "ret", "breadth", "relative_strength", "pv_relative"],
    "net.rel_loc": True,
    "net.rel_loc_bound": 0.15,
    "net.rel_loc_own": False,
    "train.rel_l2": 0.35,
    "train.rel_gate_schedule": "coverage",
    "train.rel_selection_guard": "no_worse",
    "train.rel_gate_direction": "no_worse",
}
_FULL_HYBRID: dict[str, Any] = {
    "artifact.schema": "v2",
    "net.head_shape": "hybrid",
    "budget.compact_hybrid_context": True,
    "net.encoder": "tcn",
    "net.scale_encoder": "transformer",
    "net.scale_encoder_heads": 4,
    "net.head_symmetric": True,
    "net.context_fusion": True,
    "net.context_pool": "state",
    "net.scale_class": True,
    "net.scale_har_skip": True,
    "net.scale_pool_stats": ["mean", "median", "p90", "max"],
    "data.batch": 16,
    "data.anchor_mode": "event",
    "data.event_anchor_max": 1,
    "calibration.method": "conformal_quantile",
    "calibration.fit_rows": "dense",
    "calibration.weights_version": "equal_eval_dh",
    "train.ema_decay": 0.985,
    "train.lr": 0.00015,
    "train.selection_max_rows": 768,
    # 1.35.0: the cap grows with the square root of the selection slice (768 of 50k anchors -> 6.2k): a fixed cap
    # left the checkpoint choice to a few thousand correlated rows on large panels.
    "train.selection_rows_scale": "sqrt",
    "train.patience": 3,
    # Explicit upper bound protects Full Hybrid from callers which set
    # patience equal to their epoch budget. 0 opts out of the bound.
    "train.validation_stall_limit": 3,
    # Do not modify/mask observations to augment this training dataset.
    "train.context_augmentation": False,
    "train.nll_soft_cap": 40.0,
    "train.nll_tail_tau": 5.0,
}
_FULL_HYBRID_REL: dict[str, Any] = {
    "net.cross_channel": True,
    "net.loc_signals": "relative_v2",
    "net.rel_hidden": 256,
    "data.fresh_pairs": True,
    "train.rel_stage": "joint",
    "train.dedupe_bars": False,
    "train.rel_forward_gate": False,
    "train.rel_gate_schedule": "equal",
    "train.rel_gate_direction": "off",
    "train.rel_selection_guard": "off",
}
# Full Hybrid defaults from the 1m development campaign (5 periods, 3 seeds).
# All OHLC features and hybrid components remain active. The campaign compares
# standardizers and regularization; it does not establish an unbiased volatility
# estimator or independent production gains. Scope:
_FULL_HYBRID_1M: dict[str, Any] = {
    "feature.vol_estimator": "close",
    "feature.rough_vol_features": True,
    # A flat 1m close (r = 0) no longer drops the rough state to log(1e-6): floor at 0.1 x vol_k, Jensen-centred
    # (NOT measured).
    "feature.rough_vol_floor": "relative",
    "net.mixture_k": 8,
    "train.lr": 0.0003,
    "train.warmup_steps": 25,
}
_FULL_HYBRID_1M_REL: dict[str, Any] = {
    "net.rel_norm_readout": True,
    "net.rel_dropout": 0.4,
    "train.joint_rel_l2": 0.20,
    "net.cross_loc_bound": 0.03,
    "net.cross_loc_mass_floor": True,
    # package A (NOT measured at 1m): cross.loc at the location LR, and the 1-stall LR backoff of 5m+
    "train.cross_loc_lr_mult": True,
    "train.plateau_lr_patience": 1,
    "train.plateau_lr_factor": 0.25,
}
# Matched 3-seed pre-seal forward ablations on 15m/1h/1d: 1/sqrt(W) XsTerm
# readout scaling, trunk dropout, joint REL ridge, 1-stall cosine LR backoff,
# and scoped conformal selection were tested on 15m/1h/1d. Daily uses
# the legacy conformal candidate because long-horizon asymmetric probit
# transferred poorly across volatility regimes in a matched three-seed replay.
_FULL_HYBRID_COARSE_REL: dict[str, Any] = {
    "net.rel_norm_readout": True,
    "net.rel_dropout": 0.4,
    "train.joint_rel_l2": 0.20,
    "train.plateau_lr_patience": 1,
    "train.plateau_lr_factor": 0.25,
    "calibration.conformal_shape": "auto",
}
_FULL_HYBRID_HORIZONS = {
    60: (1, 5, 15, 60),
    300: (1, 3, 12, 72),
    900: (1, 4, 24, 96),
    3600: (1, 6, 24),
    14400: (1, 3, 6),
    86400: (1, 5, 21),
}


# diagnostic reports 1/2, phase 1 (adopted as defaults WITHOUT new forward evidence; the
# measurements they rest on are cited in the reports and the development log). The trained (0, 1) cell enters checkpoint selection;
# anchors with < 90 observed bars of history (unsettled HAR / EWMA state) are not trained on; 1h / 4h / 1d rotate a
# stride-6 anchor phase so overlapping labels (22 bars at 1d) stop repeating one fixed pool every epoch. The reports'
# 4h / 1d REL move to the Stage-C frozen base is NOT a profile switch: the full-hybrid REL network (cross-channel,
# rel_hidden, no xs location) is refused by the xs gate checks and by the Full Hybrid HPO; Stage C is the core REL
# path (rmf.latvora.train_relational / hpo_rel.run_rel_study).
REPORT_V2_STRIDE = 6
REPORT_V2_COLD_START = 90


def _report_v2_overrides(v: str, b: float) -> dict[str, Any]:
    out: dict[str, Any] = {"calibration.weights_version": "equal_eval_dh_d0h1"}
    if b >= 3600.0:
        # An epoch now reads 1 / 6 of the anchors: early stopping waits one full phase cycle (6 epochs) so no phase is
        # skipped before a stop, and the budget is 24 rotated epochs = 4 full-data passes (the measured best epochs
        # were 4-7 full passes).
        out.update({"train.cold_start_bars": REPORT_V2_COLD_START, "train.row_stride": REPORT_V2_STRIDE,
                    "train.anchor_phase": "rotate_sync", "train.patience": REPORT_V2_STRIDE,
                    "train.validation_stall_limit": REPORT_V2_STRIDE, "train.max_epochs": 4 * REPORT_V2_STRIDE})
    return out


def preset_overrides(preset: str | None, variant: str, bar_seconds: float) -> dict[str, Any]:
    """Named configuration overrides. Training entry points choose the default preset."""
    if preset is None:
        return {}
    p = str(preset).strip().lower()
    if p not in PRESETS:
        raise ProfileError(f"preset must be one of {PRESETS}, got {preset!r}")
    if p == "core":
        return {}
    if p == FLSDA_V2_PRESET:
        out = preset_overrides(FULL_HYBRID_PRESET, variant, bar_seconds)
        out.pop("calibration.pit_center_limit", None)  # preserve the research arm
        if _bar(bar_seconds) == DAY:
            out.pop("net.long_scale_recovery", None)
            out.pop("net.dir_impulse", None)
            out.pop("net.dir_impulse_eval_only", None)
        out.update(_flsda_v2_overrides(_variant(variant), _bar(bar_seconds)))
        return out
    if p == FLSDA_PRESET:
        out = preset_overrides(FULL_HYBRID_PRESET, variant, bar_seconds)
        out.pop("calibration.pit_center_limit", None)  # preserve the research arm
        out.pop("net.long_scale_recovery", None)
        out.pop("net.dir_window_reversal", None)
        out.update(_flsda_overrides(_variant(variant), _bar(bar_seconds)))
        return out
    v, b = _variant(variant), _bar(bar_seconds)
    out = dict(_V2_BASE)
    if b >= DAY:
        out.update({
            "train.lr": 0.00015,
            "train.weight_decay": 0.02,
            "train.ema_decay": 0.985,
            "net.scale_encoder_dropout": 0.4,
            "net.scale_encoder_drop_path": 0.25,
        })
    else:
        out["train.lr"] = 0.001
    if v == "REL":
        out.update(_V2_REL)
        if b >= DAY:
            out["train.rel_min_group_rows"] = 10000
        elif b <= 300.0:
            out["train.rel_gate_block_days"] = 7
    if p in HYBRID_PRESETS:
        out.update(_FULL_HYBRID)
        if b <= 60.0:
            out.update(_FULL_HYBRID_1M)
        # 1.23.0 made net.regime_head + net.sqf_knots=9 + train.w_sqf=0.5 the daily default on a 3-epoch test while
        # w_sqf sent no gradient (no-grad quantiles); 1.24.0 returns them to opt-in until full-budget forward evidence
        # exists.
        out["calibration.fit_stride"] = max(1, round(7200 / b))
        out["train.selection_stride"] = max(1, round(14400 / b)) if b < DAY else 2
        if b in _FULL_HYBRID_HORIZONS:
            hs = _FULL_HYBRID_HORIZONS[b]
            out.update({"data.eval_dh": [[d, h] for d in (1, 0) for h in hs], "data.horizon_max": hs[-1]})
        if b in (900.0, 3600.0) or (p == FULL_HYBRID_PRESET and b in (60.0, 300.0)):
            # Sparse same-time cohorts can leave an entire shuffled epoch without a rank pair.
            out["train.rank_batch_repair"] = True
        if p == FULL_HYBRID_PRESET:
            # Fit one independent three-way direction head for the next close at every bar size.
            # Short bars without a dedicated grid may otherwise start at a one-hour horizon.
            out["train.ternary_direction"] = "immediate"
            out["train.dic_sign"] = True  # independent next-close expert, purged training-only gate
            if b < DAY:
                # Carry the next-close sign to the longer same-start closes with no fitted slope,
                # P(up_h) = sigmoid(base_h + logit q1 / sqrt(h)): 25 of 52 intraday cell-folds beat the training
                # climatology (Brier 95% CI above zero), one below (1m h=60, -0.00011), 4h (0,3) +0.00036
                # [+0.00018, +0.00054] 2024H1 and -0.00009 n.s. 2024H2; daily off.
                out["train.ternary_horizons"] = True
            if b not in _FULL_HYBRID_HORIZONS:
                cells = grid_keys(b)["data.eval_dh"]
                if [0, 1] not in cells:
                    out["data.eval_dh"] = [*cells, [0, 1]]
            # New Full Hybrid fits. Keep old resolved configurations and other presets on their own clocks.
            # For slow-learning windows callers can still set train.lr_schedule=cosine.
            out["train.lr_schedule"] = "exposure_cosine"
            out["train.exposure_warmup_guard"] = True
            # On REL the long-history lag model already captures most of this signal.
            if v == "SELF" and b == 3600.0:
                out["net.dir_window_reversal"] = .025
            # New fits only. Matched forward windows in
            if b == 900.0 or (b == 3600.0 and v == "SELF") or (b == 60.0 and v == "REL"):
                out["net.gmm_init"] = "lepto_ladder"
            if b == 60.0 and v == "REL":
                out.update({"net.dir_core": "dual_stream", "net.dir_temporal_tcd": True})
            # Only the validated variant at each resolution. See
            if b == 60.0 and v == "SELF":
                out.update({"net.dir_impulse": .055, "net.dir_impulse_shape": "body",
                            "net.dir_impulse_eval_only": True})
            if b in (300.0, DAY) and v == "SELF":
                out["calibration.issued_flat_pit"] = True
            if b == 300.0 and v == "SELF":
                out["calibration.flat_immediate_only"] = True
            if b == 900.0 or (b == 300.0 and v == "REL"):
                out["calibration.direction_confidence"] = True
            if b == 900.0 and v == "SELF":
                # Matched forward runs with dense calibration,
                out["net.crash_tail"] = True
            if b == 900.0 and v == "REL":
                out["calibration.peer_reversal"] = True
            if b == 300.0 and v == "REL":
                # Immediate one-bar only. See
                out["calibration.recent_interval"] = True
            if v == "SELF" and b == 60.0:
                # The 1m REL zero-atom calibration on 1m SELF (calibration only; the network is bit-identical).
                # 30-day pre-seal round, forward 2024-09-10..10-10, seeds 11/23/47: NLL -0.042 [-0.049, -0.037],
                # up-Brier -0.0023 [-0.0026, -0.0019] in every seed, sCRPS +0.0002 n.s., coverage unchanged
                #.
                out.update({"calibration.issued_flat_pit": True, "calibration.flat_delayed": True,
                            "calibration.conformal_guard_raw": True})
            if v == "SELF" and b in (300.0, 900.0):
                # The REL raw guard on 5m / 15m SELF: the conformal map raised forward sCRPS over the raw law by
                # +0.0003..+0.0008 (4 of 6 seed-bars significant); with the guard sCRPS -0.0001..-0.0005 (2 of 6
                # significant, none worse), NLL equal or lower, network bit-identical.
                out["calibration.conformal_guard_raw"] = True
            if (v == "REL" and b in (60.0, 300.0, 900.0)) or (v == "SELF" and b == 60.0):
                out["calibration.flat_local"] = True
            if v == "REL" and b in (60.0, 300.0):
                # For d=1, h=1 anchor the new density to the old sign probability.
                out["calibration.flat_delayed"] = True
            if v == "SELF" and b in (60.0, 300.0, 900.0, 3600.0):
                # Sign-fitted lag prior on the immediate next bar (models/dir_extras.LagPrior), added outside training
                # only.  Paired 3-seed forward, two pre-seal folds per resolution, no significant regression in any
                # pooled score; (d=0, h=1) AUC 1m +0.002 / +0.042, 5m +0.041 / +0.105, 15m +0.011 / +0.002 (sCRPS
                # -0.0020 / -0.0017), 1h +0.014 / +0.018.  Kept off at 4h: (d=0, h=1) AUC +0.02 but 2024H2 sCRPS
                # +0.0028 [+0.0000, +0.0056].  Applied inside training it moved shared gradients (1h / 15m pooled
                # within-horizon AUC -0.003 / -0.004).
                out.update({"net.dir_lag_prior": True, "net.dir_lag_prior_scope": "immediate",
                            "net.dir_lag_prior_eval_only": True})
            if v == "REL" and b == 3600.0:
                # all-horizon sign prior fitted on every causal bar before train_end, outside training.
                # Two pre-seal hourly windows x 11/23/47: pooled AUC +0.014 / +0.047, h6 / h24 AUC +0.019..+0.064 in
                # both; pooled sCRPS / NLL inside CI.  Slipped: window-1 h1 sCRPS +0.0026, (d=0, h=1) AUC -0.009.
                out.update({"net.dir_lag_prior": True, "net.dir_lag_prior_history": "all",
                            "net.dir_lag_prior_eval_only": True})
        if p == FULL_HYBRID_PRESET and b == 3600.0:
            # The immediate reversal prior must not move shared training gradients.
            # Three-seed cross-venue replay:
            out.update({"net.dir_impulse": 0.035, "net.dir_impulse_eval_only": True})
        if v == "SELF" and b == 3600.0:
            # The REL seasonal read-out start c(h) = 0.854 - 0.754 / sqrt(h), tested on 1h SELF (H1-A, seeds 11/23/47):
            # pooled sCRPS -0.00081 [-0.00133, -0.00030], NLL -0.0045 [-0.0070, -0.0020], every seed, window and
            # horizon. Other SELF bar sizes are not tested.
            out.update({"net.slot_season_init": 0.854, "net.slot_season_init_short": -0.754})
        if v in ("SELF", "REL") and b == DAY:
            # State-conditioned left-tail component (models/tailguard.CrashTail, gate gain 8). Daily SELF, 12 epochs,
            # seeds 11/12/13, F1 (train 2011-18, eval 2020-21) and 2018 (train 2011-16, eval 2018), row-pooled 21-day
            # block bootstrap: both windows sCRPS -0.00024 [-0.00047, -0.00001], NLL -0.022 [-0.054, -0.0015], Brier
            # -0.00004 (ns); 2018 NLL -0.0058 [-0.0098, -0.0026] (every seed); F1 NLL -0.038 (Feb-Mar 2020).
            # Seed 13 2018 Brier +0.00016 is the one slipped area.
            # REL daily (with net.tailguard), 3 epochs, same seeds / windows: both windows sCRPS -0.00013
            # [-0.00027, -0.00002], NLL -0.0052 [-0.0117, -0.0009] (each seed significant), Brier -0.00007 (ns)
            #.
            out["net.crash_tail"] = True
        if v == "SELF" and b == DAY:
            # Overlapping labels of a short span repeat one market path: equal row weights let h = 5..21 learn that
            # path's width and drift, and the selection score climbs from epoch 1 (UI short tests: h = 5 width 2.1x
            # the realized one on unseen 2024 data). Rows take min(span / h, 32) non-overlapping windows, i.e. 1/h
            # under 32 issue days and the plain mean above 32 * 21 bars (bit for bit). Crypto 36 coins, 32-day spans
            # (LUNA, FTX, 2024-06, 2024-08), seeds 11/23/47, forward windows: sCRPS -0.0046 [-0.0076, -0.0015],
            # NLL -0.078 [-0.125, -0.043], Brier +0.0011 [-0.00001, +0.0022]; one-year span neutral
            #.
            out["train.horizon_support_cap"] = 32.0
            # Spectral regime statistics + learned realised measure (models/dir_extras.py), daily SELF only: paired
            # 6-seed forward on two pre-seal folds (2020-21 and 2024), sCRPS -0.00072 [-0.00108, -0.00036] and
            # -0.00024 [-0.00040, -0.00009], Brier -0.00023 / -0.00009 (both intervals below 0), AUC +0.004 / +0.004;
            # hourly the same block regressed (sCRPS +0.00046, AUC -0.012): intraday stays off
            #.
            out.update({"net.spectral_regime_feats": True, "net.scale_nrm_agg": True, "train.w_nrm_kl": 0.01})
            # Return-unit drift + learned volatility drag in z (models/dir_extras.ReturnDrift; Christoffersen-Diebold
            # sign predictability from volatility), daily SELF only: paired 3-seed forward vs this preset, 2024 fold
            # sCRPS -0.00059 [-0.00097, -0.00020], NLL -0.0012, Brier -0.00037, AUC +0.009 [+0.001, +0.016];
            # 2020-21 fold NLL -0.0011 [-0.0017, -0.0006], the rest neutral; hourly neutral (AUC -0.002, n.s.): off
            # intraday.
            out["net.return_drift_term"] = True
        if p == FULL_HYBRID_PRESET and v == "SELF" and b in (60., 300.):
            # Separate immediate sign and tie probabilities,
            out["train.ternary_direction"] = "self_gap" if b == 60. else "self_lags"
        if v == "REL":
            out.update(_FULL_HYBRID_REL)
            if p == FULL_HYBRID_PRESET and b == 60.:
                # Retain the specialized joint REL head,
                out["train.ternary_direction"] = "price_regime"
            if b >= 900.0:
                out.update(_FULL_HYBRID_COARSE_REL)
            if b == 300.0:
                # package A (NOT measured at 5m): the 256-unit REL hidden layer trained without readout norm,
                # dropout, joint ridge or LR backoff. 5m takes the 1m / 15m+ values; the conformal shape stays default.
                out.update({k: val for k, val in _FULL_HYBRID_COARSE_REL.items() if k != "calibration.conformal_shape"})
            if b < 14400.0:
                # package A (NOT measured intraday): the overfit shield measured on 1d and 4h REL --
                # slower scale readout, tighter hybrid shape, bounded cross-channel location at the location LR,
                # best-state restart, forward spread selection over a wider window -- and the safer calibration
                # (CRPS fit, raw guard, support shrink; flat-close PIT where repeated closes are common).
                out.update({"train.scale_readout_lr_mult": 0.25, "net.hybrid_shape_bound": 0.25,
                            "net.cross_loc_bound": 0.05, "net.cross_loc_mass_floor": True,
                            "train.cross_loc_lr_mult": True, "train.plateau_restart_best": True,
                            "train.selection_spread": "forward",
                            "train.selection_max_rows": 4096 if b <= 900.0 else 2048,
                            "train.selection_rows_scale": "sqrt",
                            "calibration.fit_loss": "crps", "calibration.conformal_guard_raw": True,
                            "calibration.support_shrink": 8.0})
                if b <= 900.0:
                    out["calibration.issued_flat_pit"] = True
            if b == 3600.0:
                # Selection probes every 10 % of an epoch (best.pt may be a mid-epoch state). On the UI's 1h REL short
                # test (6 training days, 394 coins) the selection score rose steadily from 10 % of the first epoch; the
                # epoch-2 jump came ~70 % from the scale branch and ~25 % from the shape head (layer transplant).
                # Probe picked on the first half of the selection window, scored on the second half, seeds 11/23/47:
                # sCRPS -0.0061 / -0.0053 / -0.0061, NLL lower (h1 NLL +0.01 slipped), the training path unchanged
                #.
                out["train.eval_every_fraction"] = 0.1
            if b >= DAY:
                out["calibration.conformal_shape"] = "ecdf"
            if b == DAY:
                # Separate four-bar Transformer and three TCN/scale-MLP blocks, validated for daily REL.
                out.update({"net.scale_patch_size": 4, "net.layers": 3, "net.scale_layers": 3})
                # Simultaneous targets share a return date. Scale the learning rate by distinct training dates.
                out["train.repeated_time_lr"] = True
                # Mix four chronological training strata in each full batch. Only daily REL is validated.
                out["train.temporal_batches"] = True
                # Tiny new records still save best.pt without extending a stalled run indefinitely.
                out["train.validation_min_delta"] = 1e-5
                # Blend the long-horizon scale with the integrated, mean-reverting HAR variance.
                out["net.variance_persistence"] = True
                out["train.plateau_restart_best"] = True
                # Fitted multipliers shrink toward 1 by the independent label blocks they rest on (B / (B + 8)).
                # Two unused BIST/crypto daily splits, seeds 11/23/47, four forward windows: sCRPS -0.0055
                # [-0.0079, -0.0031], NLL -0.0213 [-0.0324, -0.0101], Brier equal, network tensors unchanged
                #.
                out["calibration.support_shrink"] = 8.0
                if p == FULL_HYBRID_PRESET:
                    # Overlapping 21-bar returns repeat the same market path across assets.
                    # Shrink the PIT map by independent time support and re-check it before use.
                    out["calibration.pit_support_horizons"] = [21]
                # Keep the fitted scale's uncertainty when the 21-bar PIT map lacks calibration rows.
                out["calibration.sparse_interval_horizons"] = [21]
                out["train.rank_batch_repair"] = True
                # Fixed variance-preserving two-scale tail (models/tailguard.py) trained in. Four unused daily splits
                # (BIST 2016-17, US 2020, US 2022-23, crypto 2020), seeds 11/23/47: NLL lower in every split and seed
                # (pooled about -0.09; COVID window -0.24), sCRPS -0.0007, Brier and coverage unchanged
                #.
                out["net.tailguard"] = True
                # The scale encoder's scale readout (scale_w / scale_rough_w) trains at 0.25 x LR: it carries the
                # late-epoch spread drift. CRYPTO/BIST/US unused daily splits,
                # seeds 11/23/47, six forward windows: NLL -0.0035 [-0.0065, -0.0008], sCRPS -0.0003, Brier and coverage
                # no worse.
                out["train.scale_readout_lr_mult"] = 0.25
                # Bounded cross-channel location (|loc| <= 0.05 with a mass floor) learning at the location LR instead
                # of 8x it. Same splits: sCRPS -0.00056 [-0.0010, -0.0002], NLL -0.0020 [-0.0041, -0.0002], Brier
                # -0.0002 [-0.0004, -0.00003], no window worse.
                out.update({"net.cross_loc_bound": 0.05, "net.cross_loc_mass_floor": True, "train.cross_loc_lr_mult": True})
                # Each validation block may refit spread only from outcomes available before that block.
                out["train.selection_spread"] = "forward"
                # Avoid charging the full one-bar tie rate again when the fitted
                # PIT map has already moved the probability of a nonpositive return.
                out["calibration.issued_flat_pit"] = True
                if p == FULL_HYBRID_PRESET:
                    out["calibration.flat_residual"] = True
                # The state-dependent hybrid shape residual is tanh-bounded at 0.25 instead of 1.0. Late epochs used the
                # wider bound to memorise the training period's extreme days (US-S2 shape kurtosis 7.9 -> 27). CRYPTO/BIST/
                # US daily splits, seeds 11/23/47: US NLL -0.0019 [-0.0036, -0.0003], forward kurtosis 7.7 -> 6.3 (US),
                # crypto row sd 4.3 -> 1.7 with later selected epochs; pooled sCRPS +0.0001, NLL -0.0006, not significant
                #.
                out["net.hybrid_shape_bound"] = 0.25
                # The patch scale encoder's readout also feeds f_sigma: slow it with the scale encoder's
                # (NOT measured).
                out["train.scale_readout_scope"] = "all"
            if b == 14400.0:
                # 4h REL carries the daily overfit controls (bounded cross-channel location at the location LR, slower
                # scale readout, tighter hybrid shape, best-state restart, forward spread selection, rank repair,
                # calibration support shrink and raw guard), a larger batch with a weaker mean penalty and longer EMA,
                # a wider selection window, and xs peer dropout without context augmentation. H4-A, seeds 11/23/47,
                # short budget: direction IC +0.037 [+0.016, +0.056] (F1), +0.031 [-0.004, +0.067] (F2); sCRPS, NLL and
                # Brier not significantly different.
                out.update({"net.cross_loc_bound": 0.05, "net.cross_loc_mass_floor": True, "train.cross_loc_lr_mult": True,
                            "train.scale_readout_lr_mult": 0.25, "net.hybrid_shape_bound": 0.25,
                            "train.plateau_restart_best": True, "data.batch": 64, "train.loc_mean_l2": 2.0,
                            "train.ema_decay": 0.995, "train.selection_max_rows": 2048,
                            "train.selection_rows_scale": "sqrt",
                            "train.selection_spread": "forward", "train.rank_batch_repair": True,
                            "calibration.support_shrink": 8.0, "calibration.conformal_guard_raw": True,
                            "train.xs_peer_dropout": 0.4})
                # The patch scale encoder's readout also feeds f_sigma: slow it with the scale encoder's, as daily REL
                # does (4h set the 0.25 LR without the scope; NOT measured at 4h).
                out["train.scale_readout_scope"] = "all"
                # Second 4h package (measured with the first, same report): signed/unsigned peer statistics split between the
                # location and scale readouts as in Stage C, decayed encoder readouts, horizon-contrasted hybrid shape,
                # the daily clock-aware batching (simultaneous 4h closes share a return time), CRPS-fitted calibration
                # with location shrink.
                out.update({"net.rel_structured_mask": True, "train.decay_encoder_readout": True,
                            "net.shape_horizon_mode": "contrast", "train.repeated_time_lr": True,
                            "train.temporal_batches": True, "calibration.fit_loss": "crps",
                            "calibration.loc_shrink": True})
                # With the structured mask, ret and breadth are in neither the scale nor the location set and were
                # zeroed after being computed; the leverage statistic downside (unsigned, scale) replaces them
                # (NOT measured).
                out["net.rel_stats"] = ["z2", "gk", "f9", "har1", "downside", "relative_strength", "pv_relative"]
            if b in (60.0, 300.0, 900.0, 3600.0, 14400.0):
                # Tailguard trained in at 15m and 1h: crypto splits 2022-23 (1h, 15m) and 2024 (1h), seeds 11/23/47,
                # sCRPS and NLL lower in every split and seed (1h -0.0006/-0.0031 and -0.0002/-0.0045; 15m
                # -0.0005/-0.0064), Brier and coverage unchanged; 4h (same calendars) pooled sCRPS -0.00065, NLL -0.0096,
                # every seed. 5m (pre-seal store from m1; 2024 and
                # 2024-25 crypto splits): pooled sCRPS -0.0020, NLL -0.044, every split and seed, Brier and long-horizon
                # coverage no worse.
                out["net.tailguard"] = True
                # The L29 seasonal read-out starts at c(h) = 0.854 - 0.754 / sqrt(h) (0.10 / 0.55 / 0.70 at h1 / h6 / h24)
                # instead of 0: from zero it stayed near 0.04 of the seasonal sd factor, and the weekend intervals were too
                # wide. The profile was chosen on the H1-B period. H1-A short test, seeds 11/23/47: pooled sCRPS -0.00084
                # [-0.00136, -0.00033], NLL -0.0046 [-0.0072, -0.0019], every seed, window and horizon, Brier unchanged.
                # The same profile at 15m (M15-A, not tuned there): sCRPS -0.00028 [-0.00039, -0.00016], NLL -0.0017
                # [-0.0024, -0.0009], every seed and window. 5m (M5-C, 2024-11..2025-05, untuned): sCRPS -0.00075
                # [-0.00091, -0.00059], NLL -0.0038 [-0.0047, -0.0029], every seed, window and horizon
                # 4h (H4-A, untuned): sCRPS -0.00066 [-0.00117, -0.00011], NLL -0.0035 [-0.0062, -0.0006], every seed,
                # window and horizon
                #.
                # 1m joins it (NOT measured at 1m).
                out.update({"net.slot_season_init": 0.854, "net.slot_season_init_short": -0.754})
            if b <= 60.0:
                out.update(_FULL_HYBRID_1M_REL)
            if b == 60.0:
                # Current matched three-seed minute replay: NLL -1.57%,
                # CRPS -0.036%; small Brier/AUC regressions. Earlier stress
                # replay also reduced unmodified NLL substantially.
                # Preserve explicit False and the prior profile in HPO.
                out["net.tailguard"] = True
        if p == "dir_boost" or (v == "SELF" and b == DAY):
            out.update({"net.dir_core": "dual_stream", "net.dir_temporal_tcd": True,
                        "net.dir_core_srs": True, "net.dir_core_experts": 3, "net.dir_horizon_band": True})
            if p == "dir_boost":
                out.update({"net.dir_core_skew": True, "train.faithful_loc_scale_split": True,
                            "train.split_grad_clip": True, "train.brier_detach_scale": True,
                            "train.ema_dir_mode": "fast_loc", "train.loc_lr_mult": 2.0,
                            "train.w_brier": 0.2, "train.w_cosdir": 0.2, "train.cosdir_mode": "both",
                            "train.selection_brier_weight": 0.15})
            else:
                # Sparse daily subsets can otherwise finish an entire epoch without a rank pair.
                out.update({"net.dir_isolated_shift": 0.08, "net.dir_core_init": "tiny_lin",
                            "train.rank_batch_repair": True})
        if p == MULTISCALE_PRESET:
            out.update({
                "net.dir_core": "dual_stream", "net.dir_temporal_tcd": True, "net.dir_core_srs": True,
                "net.dir_core_experts": 3, "net.dir_horizon_band": True,
                "net.dir_window_scale": min(2., (DAY / b) ** 0.125),
                "train.faithful_loc_scale_split": True, "train.split_grad_clip": True,
                "train.dir_loss_strict_detach": True, "train.brier_detach_scale": True, "train.ema_dir_mode": "fast_loc",
                "train.w_brier": 0.10, "train.w_cosdir": 0.10, "train.cosdir_mode": "both",
                "feature.rough_vol_features": True, "feature.rough_vol_floor": "relative",
                "net.scale_encoder_rough_vol": True, "net.scale_encoder_alibi": True,
                "train.w_termstruct": 0.02, "calibration.group_by": "calendar_regime",
                "train.scale_branch_lr_mult": 0.25, "train.warmup_steps": 0, "train.warmup_epoch_fraction": 0.5,
                "train.lr_schedule": "wsd", "train.wsd_stable_frac": 0.3,
                "train.eval_every_fraction": 0.1 if b == 3600 else 0.2,
                "train.rank_batch_repair": True,
            })
            if b in (900, 3600, 14400):
                out["net.scale_patch_size"] = 4
            if b in (3600, 14400, DAY):
                out["net.variance_persistence"] = True
                if b != DAY:                         # 86400 is the default: a daily config keeps its earlier form
                    out["net.persistence_bar_seconds"] = b
            if v == "REL":
                out.update({"net.dir_core_xs": "market_gated", "net.rel_bound": 0.75,
                            "net.rel_norm_readout": True, "net.rel_dropout": 0.4, "train.joint_rel_l2": 0.20})
        if p == FULL_HYBRID_PRESET:
            out.update(_report_v2_overrides(v, b))
            if v == "REL" and b == DAY:          # R9-06: evidence is 1d only; > 1d bars keep the earlier profile
                # FLSDA E1 adopted for daily REL:
                # two pre-seal windows x 3 seeds, Brier -0.0008 / -0.00055 and AUC +0.02 / +0.04 in both, sCRPS -0.0049 / 0;
                # slipped: NLL +0.004 in window 2 and the 0.5-threshold downside recall (follow-up).  The FiLM / gain-8
                # skew / PCGrad / day-cluster / Pareto parts added nothing and stay in the opt-in FLSDA preset.
                out.update({k: x for k, x in _flsda_overrides(v, b).items() if k not in _FLSDA_OPT_IN_ONLY})
                # pruning round: reset to the schema default, each
                # group alone, two pre-seal windows x 3 seeds against the full default.  Forward scores IDENTICAL (diff
                # exactly 0): the plateau trio (plateau patience = stop patience, no restart ever fires), the location
                # readout ridge. The next-close head now supplies DIC. The odd skew tilt: |diff| <= 1e-4
                # (its zero-init head stays ~0).  Live and kept: the direction losses, the scale-encoder location.
                for k in DAILY_REL_PRUNED:
                    out.pop(k, None)
            if b == DAY:
                # 1.40.0 used the warp only during fitting. New fits project it inside
                # Net so training, validation and prediction see the same GMM.
                # See  for matched short runs.
                if v == "SELF":
                    out.update(DAILY_SELF_E1)
                    # Bound the PIT-induced shift at the base median, keeping tail knots.
                    out["calibration.pit_center_limit"] = .04
                out.update({"net.dir_core_skew": True, "net.dir_core_skew_mode": "shash_mc"})
                out.update({"net.dir_impulse": .025, "net.dir_impulse_eval_only": True})
                if v == "SELF":
                    out["net.long_scale_recovery"] = True
            if b >= 3600.0 and int(out.get("train.plateau_lr_patience", 0) or 0) > 0:
                # a plateau LR cut compares whole phase cycles too: one rotated epoch reads 1 / 6 of the anchors
                out["train.plateau_lr_patience"] = max(int(out["train.plateau_lr_patience"]), REPORT_V2_STRIDE)
        return copy.deepcopy(out)
    return out
LOC_OWN_EVIDENCE = ("signed return requirement: with a zero location the mean log return is exactly 0 "
                    "and the expected return can never be negative.  The shift is zero-initialised (the network starts at the "
                    "measured zero-location model) and bounded by net.mu_bound.  Measured on daily only: "
                    "F1 -0.00017 +- 0.00059, D2018 +0.00068 +- 0.00074, both unresolved; intraday not measured.  The element "
                    "is on because signed output is required, not because a gain was shown")
REL_STATEMENT = ("relational capability; a market's loading is admitted only if it passes the forward gate on the training "
                 "data; measured relational gain NOT shown")


def rv_source(sources: Mapping, bar_seconds) -> float | None:
    """The source ``feature.rv_store`` binds: the coarsest one that is finer than the member (3600 s with a 900 s source:
    the measured pair); ``None`` without a source."""
    src = _sources(sources, _bar(bar_seconds))
    return max(src) if src else None


def _sections(profile: Mapping) -> tuple[dict, dict]:
    """``(net, feature)`` sections of the config a profile produces: the defaults with the profile's keys applied."""
    d = load_defaults()
    net, feat = dict(d["net"]), dict(d["feature"])
    for k, v in profile.items():
        sec, key = k.split(".", 1)
        if sec == "net":
            net[key] = v
        elif sec == "feature":
            feat[key] = v
    return net, feat


def size_plan(variant: str, bar_seconds: float, size=None, *, external: bool = False, sources: dict | None = None,
              binding: str | None = None, rel_size=None, policy=None, dims: Mapping | None = None) -> dict | None:
    """The plan of a sized profile (``rmf.sizing.plan`` on this member's unsized profile and binding): explicit ``net.*``
    keys with the closed-form counts at the plan's dimensions, plus ``train_keys`` (the regularisation that travels with
    the size) and ``member_lr``.  ``None`` for the unsized profile (:func:`is_core`).  With ``size="core"`` and a
    ``rel_size`` (REL) only the relational hidden term is planned.  The counts of a built network are reported from the
    network (``Net.param_report``), never from here."""
    v, b = _variant(variant), _bar(bar_seconds)
    s = _size(size)
    if is_core(s, rel_size):
        return None
    core = release_profile(v, b, external=external, sources=sources, binding=binding)
    net, feat = _sections(core)
    try:
        d = Z.make_dims(feat, **dict(dims or {}))
        if s == CORE:                                        # the measured core plus the relational hidden term alone
            if v != "REL":
                raise Z.SizingError("rel_size belongs to variant REL")
            pol = Z.policy_values(policy)
            rp = Z.plan_rel(rel_size, net, d, pol)
            keys = {} if rp is None else {f"net.{k}": val for k, val in sorted(rp["keys"].items())}
            parts = Z.net_parts({**net, **{k[4:]: val for k, val in keys.items()}}, d)
            c_self = Z.net_count({**net, "rel": "none"}, d)
            plan = {"variant": v, "size": CORE, "allocation": pol["allocation"], "target": None, "base_params": c_self,
                    "deviation": None, "within_tolerance": None, "rel_params": 0 if rp is None else int(rp["count"]),
                    "loading_params": int(parts.get("xs.B", 0)), "achieved": int(sum(parts.values())), "keys": keys,
                    "core_params": c_self, "min_target": c_self, "parts": parts, "blocks": Z.blocks_of(parts), "dims": d,
                    "policy": pol, "lookback": int(core["data.lookback"])}
            plan["train_keys"] = {}
        else:
            plan = Z.plan(v, s, net=net, dims=d, policy=policy, rel_size=rel_size, lookback=int(core["data.lookback"]))
            plan["train_keys"] = Z.regularisation_keys(policy, lr=float(core["train.lr"]), keys=plan["keys"])
        plan["train_keys"].update(Z.rel_train_keys(policy, keys=plan["keys"]))     # the hidden term's own ridge (stage C)
    except Z.SizingError as exc:
        raise ProfileError(f"{profile_name(v, b)}: {exc}") from None
    plan["member_lr"] = float(core["train.lr"])
    return plan


def release_profile(variant: str, bar_seconds: float, *, external: bool = False, sources: dict | None = None,
                    binding: str | None = None, size=None, rel_size=None, policy=None,
                    dims: Mapping | None = None) -> dict:
    """Dotted-key overrides (JSON-able) of the LATVORA-1 release profile for one member (one bar size).

    ``size`` / ``rel_size`` / ``policy`` / ``dims`` (module docstring, "Sizes"): at their defaults -- the measured core --
    the result is the profile of before, key for key.  A sized profile is that profile with the plan's ``net.*`` keys
    (:func:`size_plan`), the regularisation keys of its policy and, when its planned count exceeds the schema default of
    ``hpo.constraints.max_params``, that key at 0 (no limit), so that no search objective refuses the profile's own model.

    ``sources`` = ``{bar_seconds: store directory}`` of finer stores of the same instruments (optional).  They are bound
    by ``binding``: ``"rv_store"`` (L26; ``feature.rv_store`` = the path of the coarsest finer source -- the measured
    hourly setting with a 15-minute store) or ``"ladder"`` (L35; ``feature.ladder=true``, the stores go into
    ``panels[].sources`` by role: ``profile_config``).  Default: ``"ladder"`` with ``external=True``, else ``"rv_store"``.
    Without ``sources`` neither is set.  ``external=True`` adds exactly :data:`EXTERNAL_KEYS`."""
    v, b = _variant(variant), _bar(bar_seconds)
    out = {**_OFF, **_BUDGET, **_COMMON, **(_INTRADAY if b < DAY else _DAILY), **grid_keys(b)}
    if v == "REL":
        out.update(_REL)
    src = _sources(sources, b)
    if src:
        if _binding(binding, external) == "ladder":
            out["feature.ladder"] = True
        else:
            out["feature.rv_store"] = src[max(src)]
    elif binding is not None:
        _binding(binding, external)
    if external:
        out.update(EXTERNAL_KEYS)
    if not is_core(size, rel_size):                           # opt-in: the plan's explicit keys (never the size text)
        plan = size_plan(v, b, size, external=external, sources=sources, binding=binding, rel_size=rel_size,
                         policy=policy, dims=dims)
        out.update(plan["keys"])
        out.update(plan["train_keys"])
        if plan["achieved"] > int(load_defaults()["hpo"]["constraints"]["max_params"]):
            out["hpo.constraints.max_params"] = 0             # no limit: the default would refuse this profile's own model
    unknown = sorted(k for k in out if k not in SCHEMA)
    if unknown:                                               # a profile key the schema does not know is a bug here
        raise ProfileError(f"profile keys unknown to the config schema: {unknown}")
    return json.loads(json.dumps(dict(sorted(out.items())), allow_nan=False))


# ---------------------------------------------------------------------------------------------------------------------
# data binding -> a full config
# ---------------------------------------------------------------------------------------------------------------------
def weights_version_for(panel_name: str) -> str:
    """``calibration.weights_version`` of a panel: the version of the repository table that carries a cell with weight > 0
    for it (``P-GLOBAL`` / ``P-C1h`` -> ``protocol_weights_v1``, ``P-C15m`` -> ``protocol_weights_m15_v1``), else the
    default version (``rmf.latvora`` then scores with equal weights over the d = 1 evaluation cells, built in memory)."""
    for fname, version in WEIGHT_TABLES:
        path = resolve_data_file(fname, () if _ROOT is None else (_ROOT / "configs" / fname,))
        if panel_name in _weight_table_panels(str(path)):
            return version
    return DEFAULT_WEIGHTS_VERSION


@lru_cache(maxsize=8)
def _weight_table_panels(path: str) -> frozenset:
    """The panels with a cell of weight > 0 in one weight table (read once per process; unreadable -> none)."""
    try:
        eff = json.loads(Path(path).read_text(encoding="utf-8")).get("effective_weights") or {}
    except (OSError, ValueError):
        return frozenset()
    return frozenset(str(k).split("|")[0] for k, w in eff.items() if float(w) > 0)


def _extra(extra) -> dict:
    if not extra:
        return {}
    if not isinstance(extra, Mapping):
        raise ProfileError("extra must be a mapping {dotted config key: value}")
    for k in extra:
        if k not in SCHEMA or k in ("panels", "split"):
            raise ProfileError(f"extra: {k!r} is not a dotted config key (panels / split are arguments)")
    return dict(extra)


def _panel_sources(raw, bar: float) -> dict[float, str]:
    """The ``sources`` of a panel entry as ``{bar_seconds: path}``, checked (number, non-empty path, no repeat)."""
    if not raw:
        return {}
    if not isinstance(raw, (list, tuple)):
        raise ProfileError("panels[0].sources must be a list of {bar_seconds, path}")
    seen: dict[float, str] = {}
    for i, e in enumerate(raw):
        if not isinstance(e, Mapping) or "bar_seconds" not in e or "path" not in e:
            raise ProfileError(f"panels[0].sources[{i}] must hold bar_seconds and path")
        f = _bar(e["bar_seconds"])
        if f in seen:
            raise ProfileError(f"panels[0].sources: bar_seconds={f:g} is given twice")
        if not isinstance(e["path"], str) or not e["path"]:
            raise ProfileError(f"panels[0].sources[{i}].path must be a non-empty string")
        seen[f] = e["path"]
    return _sources(seen, bar)


def profile_config(variant, bar_seconds, *, panels, split, device="cpu", seed=11, external=False, extra=None,
                   size=None, rel_size=None, policy=None, dims=None, binding: str | None = None) -> dict:
    """A full validated config (``load_config``, command ``train``) for that member.  ``size`` / ``rel_size`` /
    ``policy`` / ``dims``: :func:`release_profile` (default: the measured core).

    ``panels``: the config's panel list (example: ``[{"name", "path", "bar_seconds", ...}]``;
    one panel whose ``bar_seconds`` is the member's).  A panel entry with ``sources`` binds them (``release_profile``:
    role-bound ladder with ``external=True``, else ``feature.rv_store`` and the entry's ``sources`` are dropped, because
    without the ladder nothing would read them).  ``split``: the four (six) split keys.  ``extra``: dotted-key overrides
    applied last (they win over the profile; e.g. the evaluation grid of an integrating application, or
    ``feature.rv_store`` / ``feature.ladder`` to choose the binding by hand). ``binding`` (``rv_store`` | ``ladder``)
    chooses it explicitly; without it, ``extra`` that selects one binding switches the profile's own off, so the two
    are never active together."""
    v, b = _variant(variant), _bar(bar_seconds)
    if not isinstance(panels, (list, tuple)) or len(panels) != 1 or not isinstance(panels[0], Mapping):
        raise ProfileError("panels must be a list holding exactly one panel entry (one member = one panel)")
    entry = copy.deepcopy(dict(panels[0]))
    if "bar_seconds" not in entry or _bar(entry["bar_seconds"]) != b:
        raise ProfileError(f"the panel's bar_seconds ({entry.get('bar_seconds')!r}) is not the member's ({b:g})")
    ex = _extra(extra)
    src = _panel_sources(entry.get("sources"), b)
    if binding is None and src:
        if ex.get("feature.ladder") is True:
            binding = "ladder"
        elif ex.get("feature.rv_store"):
            binding = "rv_store"
    prof = release_profile(v, b, external=external, sources=src or None, binding=binding, size=size, rel_size=rel_size,
                           policy=policy, dims=dims)
    # checkpoint policy: explicit extra > the profile's own versioned policy > the panel's table (V4 P0.1)
    sets = {**prof, "calibration.weights_version": prof.get("calibration.weights_version")
            or weights_version_for(str(entry.get("name"))), "train.seed": int(seed), **ex}
    if sets.get("net.variance_persistence") and b != DAY:
        sets.setdefault("net.persistence_bar_seconds", b)
    if src and not sets.get("feature.ladder"):
        entry.pop("sources")
    exp = {"schema_version": SCHEMA_VERSION, "panels": [entry], "split": dict(split), "device": {"name": str(device)}}
    try:                                     # the profile keys are set directly: no JSON string round trip
        return load_config(apply_flat(exp, sets), command="train")
    except ConfigError as exc:
        raise ProfileError(f"{profile_name(v, b, size, rel_size, policy)}: {exc}") from exc


_MISSING = object()


def self_base_config(config: Mapping) -> dict:
    """Derive the frozen parent with relational settings reset and shared settings preserved."""
    cfg = copy.deepcopy(dict(config))
    self_values = {**_OFF, **_COMMON}
    defaults = load_defaults()
    structural = ("net.cross_channel", "net.loc_signals", "data.fresh_pairs",
                  "data.xs_target_peers_only", "data.xs_peer_universe")
    for k in REL_KEYS + REL_BLOCK_KEYS + REL_EXPERIMENT_KEYS + structural:
        sec, key = k.split(".")
        section_defaults = defaults.get(sec, {})
        if k not in self_values and key not in section_defaults:
            if k not in HASH_NEUTRAL_DEFAULTS:
                raise ConfigError(f"no SELF default for relational key {k}")
            # Opt-in REL keys without a legacy default entry are absent from the SELF profile.
            cfg.get(sec, {}).pop(key, None)
            continue
        value = self_values[k] if k in self_values else section_defaults[key]
        cfg.setdefault(sec, {})[key] = copy.deepcopy(value)
    if cfg["net"].get("head_shape") == "hybrid" and config["net"].get("mode") == "relational":
        bar = cfg["panels"][0]["bar_seconds"]
        rel = preset_overrides(FULL_HYBRID_PRESET, "REL", bar)
        own = preset_overrides(FULL_HYBRID_PRESET, "SELF", bar)
        # every key the two full-hybrid profiles set differently (a hand list missed the later REL-only settings and
        # left the 4h REL parent invalid: train.xs_peer_dropout without data.xs_stats); a value the caller changed
        # away from the REL profile is kept
        done = set(REL_KEYS + REL_BLOCK_KEYS + REL_EXPERIMENT_KEYS + structural)
        shared = sorted(k for k in set(rel) | set(own) if k not in done and rel.get(k, _MISSING) != own.get(k, _MISSING))
        # a REL config with a direction core keeps it in the parent (the daily REL profile now carries the
        # FLSDA E1 core, so "differs from the REL profile" no longer identifies an explicit direction profile)
        frozen = config["train"].get("rel_stage", "frozen_base") == "frozen_base"
        preserve_direction = config["net"].get("dir_core", "none") != "none"
        for k in shared:
            # rel_net_config copies only REL_NET_KEYS onto the parent's network.
            # Importing any other standalone SELF settings breaks the artifact
            # check or changes the law used to fit loadings.
            if frozen and k.startswith("net."):
                continue
            # Explicit direction profiles travel together.
            if preserve_direction and k.startswith(("net.dir_core", "net.dir_temporal",
                                                    "net.dir_horizon", "net.dir_isolated", "net.dir_impulse")):
                continue
            sec, key = k.split(".")
            section = cfg.setdefault(sec, {})
            fallback = self_values[k] if k in self_values else defaults[sec].get(key, HASH_NEUTRAL_DEFAULTS.get(k))
            if section.get(key, fallback) == rel.get(k, fallback):
                target = own.get(k, fallback)
                if key in defaults[sec] or k in own or k in self_values:
                    section[key] = copy.deepcopy(target)
                else:
                    section.pop(key, None)
    return load_config(cfg, command="train")


# ---------------------------------------------------------------------------------------------------------------------
# inert keys, description
# ---------------------------------------------------------------------------------------------------------------------
_INERT: dict[str, str] = {
    "net.d_model": "width of the window encoder / fusion (not built)",
    "net.layers": "depth of the window encoder (not built)",
    "net.heads": "attention heads of the fusion block (not built)",
    "net.tcn_kernel": "TCN window encoder (not built)",
    "net.tcn_dilations": "TCN window encoder (not built); live only with net.scale_encoder='tcn' (the capacity dial)",
    "net.patch_len": "patch window encoder (not built)",
    "net.r_latent": "latent set of family C (not built)",
    "net.r_target_latents": "latent set of family C (not built)",
    "net.k_attend": "context attention budget (no fusion block)",
    "net.summary_scales": "context summary of families B / C (not built)",
    "net.lead_lags": "pair features of family B (not built)",
    "net.pair_shrinkage": "pair features of family B (not built)",
    "net.a_lags": "reference family A",
    "net.a_top_pairs": "reference family A",
    "net.dropout": "dropout of the window encoder / fusion / conditional head (none of them is built)",
    "net.gate_bias_init": "context gate of the fusion block (not built)",
    "net.cross_dim": "cross channel (off)",
    "data.context_lookback": "context windows (the network's batch need holds no context window)",
}
_NEARLY_INERT = {"data.lookback": "the target window is not encoded; it only sizes the observed-fraction scalar of the "
                                  "query (and the window of a net.scale_encoder, when one is switched on)",
                 "net.encoder": "no window encoder is built, but the value is checked: it must stay 'tcn' (the only "
                                "implemented one)"}


def inert_keys(variant, bar_seconds, size=None, rel_size=None, policy=None, dims=None) -> list[str]:
    """Schema-required keys no release code path reads: changing one changes neither the network's tensors
    nor its batch need (tested).  They are still part of the config hash, so the profile pins them. A sized profile
    whose capacity dial selects the TCN scale encoder reads ``net.tcn_dilations``: it is then not inert."""
    v, b = _variant(variant), _bar(bar_seconds)
    keys = set(_INERT)
    if not is_core(size, rel_size):
        if release_profile(v, b, size=size, rel_size=rel_size, policy=policy, dims=dims).get("net.scale_encoder") == "tcn":
            keys.discard("net.tcn_dilations")
    return sorted(keys)


def _evidence(b: float) -> dict:
    cls = bar_class(b)
    if b == 3600.0:
        return {"measured": True, "member": "1 h",
                "runs": ["runs/full/h1_shprv", "runs/full/h2_shprv"],
                "reference": "With the 15-minute realised variance bound: model - linear HAR reference "
                             "H1 -0.00176 +- 0.00036, H2 -0.00172 +- 0.00035"}
    if b == 900.0:
        return {"measured": True, "member": "15 m",
                "runs": ["runs/full/m15_shp", "runs/full/m15h2_shp"],
                "reference": "model - linear HAR reference H1 -0.00160 +- 0.00055, H2 -0.00161 +- 0.00024"}
    if b == DAY:
        return {"measured": True, "member": "1 d",
                "runs": ["runs/full/pf1_uself", "runs/full/wf1_uself"],
                "reference": "Wide universe, SELF - linear HAR reference: F1 -0.00400 +- 0.00120 resolved; "
                             "D2018 +0.00078 +- 0.00074 and F3 +0.00031 +- 0.00160 not resolved (1 of 3 periods)"}
    return {"measured": False, "member": f"{b:g} s",
            "runs": [],
            "reference": f"no measurement at this bar size: the {cls} class rule is applied (measured at "
                         f"{'900 s and 3600 s' if cls == CLASS_INTRADAY else '86400 s'}); validate before use"}


def _describe_sized(out: dict, v: str, b: float, size, rel_size, policy, dims) -> dict:
    """The description of a sized profile: the core's description with the name, the evidence (``measured: false`` and
    the one measurement of a sized setting), the capacity elements as the plan sets them and the ``size`` entry (the
    plan: policy, keys, closed-form counts at the plan's dimensions, the regularisation keys)."""
    plan = size_plan(v, b, size, rel_size=rel_size, policy=policy, dims=dims)
    keys = plan["keys"]
    out = copy.deepcopy(out)
    out["name"] = profile_name(v, b, size, rel_size, policy)
    out["evidence"] = {"measured": False, "member": out["evidence"]["member"], "runs": [], "reference": SIZED_MEASUREMENT,
                       "core_evidence": out["evidence"]}
    enc = keys.get("net.scale_encoder", "none")
    out["elements"] = [e for e in out["elements"] if e["id"] != "L34"] + [
        {"id": "L34", "key": "net.scale_encoder=" + str(enc) + "".join(
            f" {k[len('net.scale_encoder_'):]}={keys[k]}" for k in sorted(keys) if k.startswith("net.scale_encoder_")),
         "on": enc != "none",
         "why": "the scale encoder sized by the plan (policy 'balanced'); not measured on real data"
                if enc != "none" else "off under the width policy (the capacity is the scale MLP's width)"},
        {"id": "L37", "key": f"net.scale_hidden={keys.get('net.scale_hidden', 32)} net.scale_dropout="
                             f"{keys.get('net.scale_dropout', 0.0)}", "on": "net.scale_hidden" in keys,
         "why": "the width of the scale MLP set by the plan, with dropout of its hidden activations; " + SIZED_MEASUREMENT},
        {"id": "L36", "key": f"net.rel_hidden={keys.get('net.rel_hidden', 0)} net.rel_layers="
                             f"{keys.get('net.rel_layers', 1)}", "on": int(keys.get("net.rel_hidden", 0)) > 0,
         "why": "the relational term WITH a hidden dimension next to the linear loading (opt-in: rel_size); fitted in the "
                "relational stage with the loading, admitted per market by the same forward gate; not measured"},
    ]
    info = Z.describe_policy(policy)
    out["size"] = {
        "size": Z.size_tag(_size(size)), "policy": info["allocation"], "good_for": info["good_for"], "measured": False,
        "target_params": plan["target"],
        "planned": {k: plan[k] for k in ("achieved", "base_params", "rel_params", "loading_params", "core_params",
                                         "deviation", "within_tolerance", "blocks", "parts", "dims")},
        "keys": dict(keys), "train_keys": dict(plan["train_keys"]),
        "policy_entries": [{k: e[k] for k in ("name", "value", "measured", "why")} for e in info["entries"]],
        "note": "planned counts are closed forms at the plan's dimensions (the vocabulary sizes are nominal unless dims "
                "is given); the counts of a built network are reported from the network (training.json: params; inspect)",
    }
    out["differences_from_measured_runs"] = list(out["differences_from_measured_runs"]) + [
        "sized profile: " + ", ".join(f"{k}={val}" for k, val in sorted({**keys, **plan["train_keys"]}.items()))
        + " (none of these was part of a measured release run)"]
    if v == "REL":
        out["relational"] = {**out["relational"], "keys": {**out["relational"]["keys"],
                                                           **{k: val for k, val in {**keys, **plan["train_keys"]}.items()
                                                              if k in REL_BLOCK_KEYS}}}
    return out


def describe(variant, bar_seconds, size=None, rel_size=None, policy=None, dims=None) -> dict:
    """Human-readable: which elements are on and why (measured evidence
    references: ```` sections).  JSON-able.  ``size`` / ``rel_size`` / ``policy`` / ``dims``
    (module docstring): the default is the measured core, described exactly as before; a sized profile adds the ``size``
    entry and is labelled ``measured: false``."""
    v, b = _variant(variant), _bar(bar_seconds)
    cls = bar_class(b)
    intraday = cls == CLASS_INTRADAY
    elements = [
        {"id": "L19", "key": "net.head_shape=pooled", "on": True, "why": "state-free pooled shape; memorisation stopped"},
        {"id": "L32", "key": "net.shape_state=true", "on": True, "why": "state-dependent pooled shape; resolved at 15 m in two periods, with RV at 1 h"},
        {"id": "L15", "key": "net.loc_mode=structured", "on": True, "why": "structured location"},
        {"id": "L16", "key": "net.head_scale=unit", "on": True, "why": "unit-variance shape"},
        {"id": "L21", "key": "net.drift_mode=zero", "on": True, "why": "no hidden constant directional bet"},
        {"id": "L17/L28", "key": "net.scale_skip=termstruct_q", "on": True, "why": "explicit linear skip over the last bar and the query scalars; part of every measured headline run"},
        {"id": "L24", "key": "feature.calendar_har=true", "on": True, "why": "calendar-time HAR scale state"},
        {"id": "L14/L23", "key": f"train.row_stride={grid_keys(b)['train.row_stride']} train.dedupe_bars=true", "on": True,
         "why": "all-bar training: the largest measured gain"},
        {"id": "L5", "key": "train.ema_decay=0.999", "on": True, "why": "weight averaging (the measured runs)"},
        {"id": "L1", "key": "feature.seasonality", "on": intraday, "why": "hour / weekday seasonality, intraday only"},
        {"id": "L29", "key": "feature.slot_season", "on": intraday, "why": "slot seasonality of the scale branch, intraday only"},
        {"id": "L12", "key": "data.anchor_mode=event", "on": not intraday, "why": "event-time training anchors of the measured daily runs (multi-market closes)"},
        {"id": "L26", "key": "feature.rv_store", "on": "with sources (binding rv_store)",
         "why": "finer-resolution realised variance; resolved for 1 h ← 15 m in two periods; no effect for 15 m ← 1 m"},
        {"id": "L35", "key": "feature.ladder", "on": "with sources (binding ladder; default with external=True)",
         "why": "role-bound variance ladder: equivalent to L26, not superior"},
        {"id": "N4", "key": "train.selection_stride=1", "on": True,
         "why": "dense selection: every observed target bar of the selection slice picks the epoch; NOT part of the measured runs"},
        {"id": "CAL", "key": "calibration.method=none", "on": True,
         "why": "no multiplier helped out of sample; the measured headline numbers are the raw mixture"},
        {"id": "L25", "key": "net.loc_own=true", "on": True, "why": LOC_OWN_EVIDENCE},
        {"id": "L33", "key": "net.rel=xs (+ forward gate)", "on": v == "REL", "why": REL_STATEMENT},
        {"id": "L34", "key": "net.scale_encoder", "on": False, "why": "the capacity dial: off in the profile, searchable in hpo_space"},
    ]
    off = ["L2", "L3b", "L11", "L13", "L22", "L27", "L30", "L31", "grid_mix", "staged fit / anchoring (N3)"]
    out = {
        "release": RELEASE, "name": profile_name(v, b), "variant": v, "bar_seconds": b, "bar_class": cls,
        "evidence": _evidence(b), "elements": elements, "off": off,
        "grid": grid_keys(b),
        "grid_rule": "evaluation cells d ∈ {1, 0} × the three primary horizons (" + ("1 h, 4 h, 24 h" if intraday else
                     "1, 5, 21 trading days") + " in bars); slack " + f"{SLACK_BARS[cls]:g} bars",
        "differences_from_measured_runs": [
            "calibration.method=none (the runs: sigma_scale, then the default; headline numbers are the raw mixture)",
            "train.selection_stride=1 (the runs: the thinned data.row_stride anchors); the rule that picks the epoch is "
            "unchanged, the rows it reads are every observed target bar of the selection slice (close anchors only)",
            "net.loc_own=true (the runs had no location path: a zero mean log return); the shift is zero-initialised, so "
            "the profile's network starts at the measured model, and its coefficients are trained",
        ],
        "training": ("two steps: SELF base (rmf.trainer), then the relational stage on its frozen tensors "
                     "(rmf.relational.train_relational)" if v == "REL" else "one step (rmf.trainer)"),
        "limits": "none enforced: capacity, bar size, universe size and the horizon range are configuration",
    }
    if v == "REL":
        out["relational"] = {"statement": REL_STATEMENT, "keys": {k: _REL[k] for k in REL_KEYS},
                             "verdict": "REL − SELF not resolved; K3 FAILED"}
    if not is_core(size, rel_size):
        out = _describe_sized(out, v, b, size, rel_size, policy, dims)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# HPO search space
# ---------------------------------------------------------------------------------------------------------------------
# every choices list starts with the profile's value; rmf.hpo's one-standard-error rule orders the candidates by
# hpo_keys.SIMPLICITY_ORDER (parameter count, number of keys changed from the profile, then the position in these lists)
ENCODER_KINDS = ["none", "summary", "tcn", "gru", "transformer"]
ENCODER_WIDTHS = [32, 16, 64, 128, 256, 512]            # multiples of 4 (the transformer's heads); the default first
ENCODER_DEPTHS = [1, 2, 4, 8]
SCALE_HIDDEN_CHOICES = [32, 16, 64, 128, 256, 512, 1024, 2048]      # the width dial; larger values are valid and addable
# further dimensions of a SIZED profile's search (searched only when the profile itself states the key): choices, the
# neutral value and the encoder kinds for which the key acts
_SIZE_DIMS: dict[str, dict] = {
    "net.scale_dropout": {"choices": [0.0, 0.1, 0.2, 0.3, 0.5]},
    "net.scale_encoder_heads": {"choices": [4, 2, 8, 16], "neutral": 4, "kinds": ["transformer"]},
    "net.scale_encoder_ff_mult": {"choices": [2, 4, 3], "neutral": 2, "kinds": ["transformer"]},
    "net.scale_encoder_ff_dim": {"choices": [0], "neutral": 0, "kinds": ["transformer"]},
    "net.scale_encoder_latents": {"choices": [8, 16, 32], "neutral": 8, "kinds": ["transformer"]},
    "net.scale_encoder_dropout": {"choices": [0.0, 0.1, 0.2], "neutral": 0.0, "kinds": ["summary", "tcn", "gru", "transformer"]},
    "net.scale_encoder_drop_path": {"choices": [0.0, 0.1, 0.2], "neutral": 0.0,
                                    "kinds": ["summary", "tcn", "gru", "transformer"]},
    "net.scale_encoder_shape": {"choices": [False, True], "neutral": False, "kinds": ["summary", "tcn", "gru", "transformer"]},
}
REL_HIDDEN_CHOICES, REL_LAYER_CHOICES = [0, 32, 64, 128, 256], [1, 2, 3]
# the stage-C grid of a REL search (rmf.hpo_rel): the values tried for a stage-C range key, after the profile's own value
# (documented decades inside the range; none is a measured optimum)
STAGE_C_DECADES = {"train.rel_l2": [1e-4, 1e-3, 1e-2, 1e-1], "train.rel_hidden_l2": [1e-3, 1e-2, 1e-1, 1.0, 10.0]}
# what a search of the variant outputs (hpo_space()["procedure"]["output_kind"]; rmf.hpo / rmf.hpo_rel record the same)
HPO_OUTPUT_SELF = "self_hyperparameters"
HPO_OUTPUT_REL = "self_hyperparameters_plus_stage_c"
HPO_PROCEDURE = {
    "SELF": {"runner": "rmf.hpo.run_study, then rmf.hpo.rerank_clean", "output_kind": HPO_OUTPUT_SELF,
             "trains": "rmf.trainer.train once per (fold, seed) cell of a trial; the clean re-rank re-trains the finalists "
                       "with new seeds"},
    "REL": {"runner": "rmf.hpo_rel.run_rel_study (scripts/hpo.py --profile REL)", "output_kind": HPO_OUTPUT_REL,
            "self_base": "rmf.profiles.self_base_config of the REL config (the release SELF base: every relational key "
                         "at the SELF value)",
            "trains": "1. the SELF search and clean re-rank on the SELF base (rmf.trainer.train; the space below); "
                      "2. stage C (rmf.relational.train_relational: frozen SELF tensors, the profile's support rule and "
                      "forward gate) on the frozen clean SELF finalist for every stage-C grid point",
            "selects": "the SELF hyper-parameters by the SELF objective (one-standard-error rule, clean re-rank); the "
                       "stage-C grid point by stage C's own evaluation (REL - SELF on the dense rows after the training "
                       "span), never by the SELF selection score",
            "not": "no trial's score includes stage C (no per-trial full-REL objective is offered); rmf.hpo.run_study "
                   "refuses a frozen-base REL config (the trainer would refuse train.dedupe_bars, and without it would "
                   "train the REL network jointly instead of running stage C)"},
}


def _first(value, choices: list) -> list:
    """``choices`` with ``value`` first (the profile's value leads every list: the one-standard-error rule's base)."""
    return [value] + [c for c in choices if c != value]


def hpo_space(variant: str, bar_seconds: float, size=None, rel_size=None, policy=None, dims=None) -> dict:
    """Search space of the release search for one member: ``space`` in the ``hpo.space`` format (canonical
    config keys), ``inactive`` (a key that has no effect under a condition is set to its neutral value, so two trials
    that are the same model have the same config), the non-searchable keys with their reasons, the capacity dial and the
    simplicity order of the one-standard-error rule.  No parameter ceiling (``constraints.max_params`` is ``None``).

    ``size`` / ``rel_size`` / ``policy`` / ``dims`` (module docstring): the space of a sized profile starts every list
    with THAT profile's value and searches the further size keys the profile states (the MLP's dropout; the encoder's
    heads / FFN / latents / dropout / stochastic depth / shape output).  The size itself is searched through explicit
    keys (``net.scale_hidden``; the encoder's width / depth): a size text is never a config key."""
    v, b = _variant(variant), _bar(bar_seconds)
    intraday = b < DAY
    prof = release_profile(v, b, size=size, rel_size=rel_size, policy=policy, dims=dims)
    kind = prof["net.scale_encoder"]
    heads = int(prof.get("net.scale_encoder_heads", 4)) if kind == "transformer" else 4
    widths = _first(prof["net.scale_encoder_width"], [w for w in ENCODER_WIDTHS if w % heads == 0])
    space: dict[str, dict] = {
        "train.lr": {"type": "float", "low": min(1e-3 if intraday else 1e-4, prof["train.lr"]),
                     "high": max(1e-2, prof["train.lr"]), "log": True},
        "train.weight_decay": {"type": "float", "low": min(1e-4, prof["train.weight_decay"]) if prof["train.weight_decay"] > 0
                               else 1e-4, "high": max(1e-1, prof["train.weight_decay"]), "log": True},
        "train.ema_decay": {"choices": [0.999, 0.99]},
        "train.stage_a_epochs": {"choices": _first(prof["train.stage_a_epochs"], [0, 1, 2, 3])},
        "train.anchor_l2": {"choices": _first(prof["train.anchor_l2"], [0.0, 1e-4, 1e-3, 1e-2, 1e-1])},
        "train.max_epochs": {"choices": [8, 4, 12]},
        "data.batch": {"choices": [512, 256, 1024]},
        "net.shape_state": {"choices": [True, False]},
        "net.mixture_k": {"choices": [4, 3, 6, 8]},
        # ---- the capacity dial (the documentation: a dimension; not a cap) ----
        "net.scale_hidden": {"choices": _first(prof["net.scale_hidden"], SCALE_HIDDEN_CHOICES)},
        "net.scale_layers": {"choices": _first(prof["net.scale_layers"], [2, 1, 3])},
        "net.scale_encoder": {"choices": _first(kind, ENCODER_KINDS)},
        "net.scale_encoder_width": {"choices": widths},
        "net.scale_encoder_depth": {"choices": _first(prof["net.scale_encoder_depth"], ENCODER_DEPTHS)},
    }
    if intraday:
        space["feature.slot_halflife_days"] = {"choices": [28.0, 14.0, 56.0]}
    inactive = [
        {"key": "train.anchor_l2", "when": {"train.stage_a_epochs": [0]}, "value": 0.0,
         "why": "the anchor is the stage-A solution; without stage A there is nothing to anchor to"},
        {"key": "net.scale_encoder_width", "when": {"net.scale_encoder": ["none"]}, "value": 32, "why": "no encoder is built"},
        {"key": "net.scale_encoder_depth", "when": {"net.scale_encoder": ["none"]}, "value": 1, "why": "no encoder is built"},
    ]
    size_keys = []
    for key, dim in _SIZE_DIMS.items():                   # the further size keys this (sized) profile states
        if key not in prof:
            continue
        choices = _first(prof[key], dim["choices"])
        if key == "net.scale_encoder_heads":              # every listed head count divides the profile's width
            choices = [h for h in choices if int(prof["net.scale_encoder_width"]) % int(h) == 0]
        space[key] = {"choices": choices}
        size_keys.append(key)
        if "kinds" in dim:
            off = [k for k in ENCODER_KINDS if k not in dim["kinds"]]
            inactive.append({"key": key, "when": {"net.scale_encoder": off}, "value": dim["neutral"],
                             "why": "the key acts only for net.scale_encoder in " + ", ".join(dim["kinds"])})
    if "net.scale_encoder_drop_path" in space:
        inactive.append({"key": "net.scale_encoder_drop_path",
                         "when": {"net.scale_encoder": ["summary", "gru"], "net.scale_encoder_depth": [1]}, "value": 0.0,
                         "why": "a one-layer summary / gru encoder has no residual branch to drop"})
    if "net.scale_encoder_ff_dim" in space:
        inactive.append({"key": "net.scale_encoder_ff_dim",
                         "when": {"net.scale_encoder_width": [w for w in widths if w != prof["net.scale_encoder_width"]]},
                         "value": 0, "why": "the explicit FFN size is the trim of the profile's width; another width uses "
                                            "ff_mult * width"})
    out = {
        "schema": HPO_SPACE_SCHEMA, "release": RELEASE, "name": profile_name(v, b, size, rel_size, policy), "variant": v,
        "bar_seconds": b,
        "objective": OBJECTIVE_DENSE,
        "space": dict(sorted(space.items())),
        "inactive": inactive,
        "base": {k: prof[k] for k in sorted(space)},                       # the profile's value of every searched key
        "non_searchable": dict(NON_SEARCHABLE),
        "constraints": {"max_params": None},
        "capacity": {
            "keys": ["net.scale_hidden", "net.scale_layers", "net.mixture_k", "net.scale_encoder",
                     "net.scale_encoder_width", "net.scale_encoder_depth"] + size_keys,
            "statement": "capacity is a searchable dimension without a ceiling: the encoder choices reach well beyond 1e6 "
                         "parameters (e.g. tcn width 256 depth 1 ≈ 1.2e6, transformer width 512 depth 8 ≈ 2.5e7); wider "
                         "values are valid config values and can be added to the lists",
            "warning": "a 3.8k-parameter TCN memorised a fixed 2 048-row set in 150 steps: capacity is "
                       "admitted by the dense forward objective, not assumed to help",
        },
        "simplicity_order": list(SIMPLICITY_ORDER),
        "budget": "≤ 30 trials: the model has few sensitive knobs",
        "not_in_schema": {"net.scale_mlp_inputs": "named by the design; the key does not exist in the config schema"},
        "procedure": copy.deepcopy(HPO_PROCEDURE[v]),
        "unmeasured_options": unmeasured_options(prof),
    }
    if v == "REL":
        out["stage_c"] = {
            "statement": "the trainer search runs on the SELF base (profiles.self_base_config; the REL tensors are the "
                         "SELF tensors, frozen); the stage-C keys are read by rmf.relational.train_relational only (a "
                         "deterministic full-batch fit with the profile's support rule and forward gate), which "
                         "rmf.hpo_rel.run_rel_study runs on the frozen clean SELF finalist for every point of `grid` (the "
                         "product of the lists; default: train.rel_l2 alone) and chooses the point with the lowest "
                         "stage-C REL - SELF difference (ties: the earlier point; the profile's values come first)",
            "space": {"train.rel_l2": {"type": "float", "low": 1e-4, "high": 1e-1, "log": True}},
        }
        if "net.rel_hidden" in prof:                      # the relational hidden term (L36), when asked for
            out["stage_c"]["space"].update({
                "net.rel_hidden": {"choices": _first(prof["net.rel_hidden"], REL_HIDDEN_CHOICES)},
                "net.rel_layers": {"choices": _first(prof["net.rel_layers"], REL_LAYER_CHOICES)},
                "train.rel_hidden_l2": {"type": "float", "low": 1e-3, "high": 1e1, "log": True}})
        out["stage_c"]["grid"] = {k: stage_c_values(k, prof.get(k), spec)
                                  for k, spec in sorted(out["stage_c"]["space"].items())}
    return out


def full_hybrid_hpo_space(variant: str, bar_seconds: float, *, external: bool = False,
                          config: Mapping | None = None, preset: str = FULL_HYBRID_PRESET) -> dict:
    """Fresh Full Hybrid search around the actual preset. Historical core search is :func:`hpo_space`."""
    v, b = _variant(variant), _bar(bar_seconds)
    profile = {**release_profile(v, b, external=external), **preset_overrides(preset, v, b)}
    defaults = load_defaults()

    def value(key):
        section, name = key.split(".", 1)
        if config is not None:
            sec_map = config.get(section)
            if isinstance(sec_map, Mapping) and name in sec_map:
                return sec_map[name]
        return profile[key] if key in profile else defaults[section][name]

    fixed = {
        "net.family": "D", "net.mode": "relational" if v == "REL" else "self",
        "net.encoder": "tcn", "net.head_shape": "hybrid", "net.head_symmetric": True,
        "net.shape_state": True, "net.loc_mode": "structured", "net.head_scale": "unit", "net.loc_own": True,
        "net.context_fusion": True,
        "net.context_pool": "state", "net.scale_encoder": "transformer", "net.scale_encoder_shape": True,
        "net.scale_encoder_loc": True, "net.scale_encoder_dir_feats": True, "net.scale_class": True,
        "net.scale_har_skip": True, "net.scale_mlp": True, "net.scale_skip": "termstruct_q",
        "net.scale_pool_stats": ["mean", "median", "p90", "max"], "feature.calendar_har": True,
        "artifact.schema": "v2", "calibration.method": "conformal_quantile",
    }
    if external:
        fixed.update(EXTERNAL_KEYS)
    if v == "REL":
        fixed.update({"net.rel": "xs", "net.cross_channel": True, "net.loc_signals": "relative_v2",
                      "net.rel_loc": True, "data.xs_stats": True, "data.fresh_pairs": True,
                      "train.rel_stage": "joint", "train.dedupe_bars": False, "train.rel_forward_gate": False,
                      "train.rel_selection_guard": "off", "train.rel_gate_direction": "off"})
    for key, expected in fixed.items():
        if value(key) != expected:
            raise ProfileError(f"Full Hybrid HPO requires {key}={expected!r}; use an explicit research configuration "
                               "to study another architecture")
    if v == "REL" and value("net.rel_hidden") < 256:
        raise ProfileError("Full Hybrid HPO requires net.rel_hidden >= 256")
    if not 0.0 < value("train.ema_decay") < 1.0:
        raise ProfileError("Full Hybrid HPO requires an active EMA")

    heads = value("net.scale_encoder_heads")
    choices = {"train.ema_decay": [0.985, 0.99, 0.998, 0.999], "train.max_epochs": [12, 8, 16],
               "data.batch": [16, 8, 32, 64], "net.mixture_k": [4, 6, 8],
               "net.scale_encoder_width": [w for w in ENCODER_WIDTHS if w % heads == 0],
               "net.scale_encoder_depth": ENCODER_DEPTHS}
    if v == "REL":
        choices["net.rel_hidden"] = [256, 512, 1024]
        if b in _FULL_HYBRID_HORIZONS:          # every resolution whose REL preset trains Tailguard in
            choices["net.tailguard"] = [True, False]
        if b == DAY:
            choices["train.scale_readout_lr_mult"] = [0.25, 1.0]
            # Keep both balanced (.05/.12) and higher (.25/.5) proper-score /
            # location-LR candidates available to HPO studies.
            choices["train.w_brier"] = [.05, .25, .1, .5]
            # Separate small three-seed NLL gains with slight secondary
            # regressions: expose for HPO, not as simultaneous defaults.
            choices["train.w_nll"] = [.5, 1.0]
            choices["net.dropout"] = [.4, .2]
            choices["train.loc_lr_mult"] = [.12, .5]
            choices["train.w_rank"] = [.02, .2]
    space = {key: {"choices": _first(value(key), vals)} for key, vals in choices.items()}
    for key, low, high in (("train.lr", 1e-4, 1e-2), ("train.weight_decay", 1e-4, 1e-1)):
        start = value(key)
        space[key] = ({"type": "float", "low": min(start, low), "high": max(start, high), "log": True}
                      if start > 0 else {"choices": _first(start, [low, high])})
    space = dict(sorted(space.items()))
    capacity = [k for k in space if k.startswith("net.")]
    non_searchable = {**NON_SEARCHABLE, **{k: "fixed by the Full Hybrid HPO profile" for k in fixed},
                      "calibration.": "the conformal calibration contract is fixed; the dense objective scores the raw mixture",
                      "net.scale_encoder_heads": "fixed so every searched Transformer width is divisible by its head count"}
    return {
        "schema": HPO_SPACE_SCHEMA, "release": RELEASE, "name": profile_name(v, b) + "_full_hybrid",
        "preset": preset, "variant": v, "bar_seconds": b, "measured": False,
        "objective": OBJECTIVE_DENSE, "space": space, "base": {k: value(k) for k in space}, "inactive": [],
        "non_searchable": non_searchable, "simplicity_order": list(SIMPLICITY_ORDER),
        "constraints": {"max_params": None}, "fixed_architecture": fixed,
        "selection": {"stride": 1, "max_rows": value("train.selection_max_rows"),
                      "statement": "eligible close anchors at stride one, deterministically capped when configured"},
        "capacity": {"keys": capacity, "statement": "positive capacity dimensions within the Full Hybrid architecture"},
        "procedure": {"runner": "rmf.hpo.run_study, then optional rmf.hpo.rerank_clean",
                      "output_kind": HPO_OUTPUT_SELF if v == "SELF" else "joint_trainer_hyperparameters",
                      "trains": "one Full Hybrid network per fold and seed; REL trains jointly" if v == "REL"
                      else "one Full Hybrid SELF network per fold and seed"},
        "unmeasured_options": {"label": "no additional Full Hybrid HPO options are declared", "space": {},
                               "base": {}, "fixed": {}, "measured": False},
    }


def check_full_hybrid_hpo_space(config: Mapping, declared: Mapping, space: Mapping) -> None:
    """Custom bounds may tune the supported dimensions without disabling the named architecture."""
    if not isinstance(space, Mapping) or not space:
        raise ProfileError("Full Hybrid HPO needs a nonempty search space")
    try:                                     # the schema rules of hpo.space: typed, finite, low < high, log only above 0
        validate_config(apply_flat(load_defaults(), {"hpo.space": dict(space)}))
    except ConfigError as exc:
        raise ProfileError(f"invalid Full Hybrid HPO space: {exc}") from exc
    for key, spec in space.items():
        if key not in declared["space"]:
            raise ProfileError(f"Full Hybrid HPO may not search {key!r}")
        if not isinstance(spec, Mapping):
            raise ProfileError(f"Full Hybrid HPO needs a specification for {key!r}")
        if "choices" in spec:
            vals = spec["choices"]
            if not isinstance(vals, list) or not vals:
                raise ProfileError(f"Full Hybrid HPO needs nonempty choices for {key!r}")
        else:
            if key in ("net.mixture_k", "net.scale_encoder_width") or not {"low", "high"} <= spec.keys():
                raise ProfileError(f"Full Hybrid HPO needs explicit valid choices for {key!r}")
            if key in ("data.batch", "train.max_epochs", "net.scale_encoder_depth", "net.rel_hidden") and spec.get("type") != "int":
                raise ProfileError(f"Full Hybrid HPO needs an integer range for {key!r}")
            vals = [spec["low"], spec["high"]]
        if key == "train.ema_decay" and any(type(v) not in (float, int) or not 0.0 < v < 1.0 for v in vals):  # noqa: E721
            raise ProfileError("Full Hybrid HPO keeps EMA active")
        if key == "net.rel_hidden" and any(type(v) is not int or v < 256 for v in vals):
            raise ProfileError("Full Hybrid HPO keeps at least 256 REL hidden features")
        for v in vals:
            try:
                load_config(apply_flat(config, {key: v}))
            except ConfigError as exc:
                raise ProfileError(f"invalid Full Hybrid HPO value {key}={v!r}: {exc}") from exc


# training options that exist in the code, are off by default and hash-neutral at their defaults, and have NO measurement:
# published next to the search space, never inside it (adding a key to `space` would change what a default study samples)
_UNMEASURED: tuple = (
    ("train.loss_scale", ["model", "reference"],
     "the scale the training loss standardises the outcome by: the model's own (default) or the reference scale, the "
     "ratio bounded by train.loss_ref_ratio_max (fixed below); changes the training objective, not the scored metric"),
    ("train.w_brier", [0.0, 0.05, 0.2],
     "weight of a proper Brier term on the up-probability of the mixture in the training loss (0 = off); a training "
     "objective, not the scored metric"),
    ("data.horizon_sampling", ["loguniform", "stratified"],
     "how the training queries draw horizons (stratified: per horizon stratum); the selection and the scored grid are "
     "unchanged"),
    ("train.horizon_loss_power", [0.0, 0.5, 1.0],
     "power of the horizon weight in the training loss (0 = every horizon equal); a training objective"),
    ("train.w_twcrps", [0.0, 0.05, 0.2],
     "weight of the two-tail threshold-weighted CRPS (dist.gmm_twcrps) in the training loss; a training objective"),
    ("net.loc_own_obs", [False, True],
     "per-window observability term of the L25 own-return location shift (needs net.loc_own=true, the profile's value); "
     "zero-initialised"),
)
UNMEASURED_FIXED = {"train.loss_ref_ratio_max": 4.0}


def unmeasured_options(prof: Mapping) -> dict:
    """The "unmeasured options" group of :func:`hpo_space`: keys a caller MAY add to ``space`` (each list starts with the
    profile's value, i.e. the default), the key fixed with them, and why none is in ``space``: no gain of any of them is
    measured, and adding a key to ``space`` changes what a default study samples (its first trial and its result)."""
    d = load_defaults()

    def base(key):
        sec, name = key.split(".", 1)
        return prof.get(key, d[sec][name])

    return {
        "label": "UNMEASURED OPTIONS: off by default, hash-neutral at their defaults, no measured gain; not part of "
                 "`space` (opt in: scripts/hpo.py --unmeasured-options, or merge `space` below into hpo.space)",
        "space": {k: {"choices": _first(base(k), list(c))} for k, c, _ in _UNMEASURED},
        "fixed": dict(UNMEASURED_FIXED),
        "reasons": {k: why for k, _, why in _UNMEASURED},
        "base": {k: base(k) for k, _, _ in _UNMEASURED},
        "measured": False,
    }


def stage_c_values(key: str, value, spec: Mapping | None = None) -> list:
    """The values a REL search tries for one stage-C key: a choices list as it is (the profile's value first); a range:
    ``value`` (the profile's) first, then the documented decades of :data:`STAGE_C_DECADES` inside the range."""
    if spec is not None and "choices" in spec:
        return list(spec["choices"])
    decades = STAGE_C_DECADES.get(key)
    if decades is None:
        raise ProfileError(f"{key} is not a stage-C key with a grid ({sorted(STAGE_C_DECADES)} or a choices list)")
    lo = spec["low"] if spec is not None else min(decades)
    hi = spec["high"] if spec is not None else max(decades)
    inside = [d for d in decades if lo <= d <= hi]
    return inside if value is None else _first(value, [d for d in inside if not math.isclose(d, value, rel_tol=1e-12)])


# ---------------------------------------------------------------------------------------------------------------------
# the fine-tune search space (continuing a trained base: rmf.adapt.fine_tune case (a) / rmf.update.incremental_update)
# ---------------------------------------------------------------------------------------------------------------------
FINE_TUNE_SPACE_SCHEMA = "latvora1-fine-tune-space/v1"
# searchable when continuing from a base: (dotted key, external parameter name, type, low, high, log, reason).  The bounds are
# documented choices that bracket the release values; none is a measured optimum.  The default of every key is the value
# the continuation would use without a search (the base's own value for train.*, the schema default for update.*).
_FINE_TUNE_SEARCH: tuple = (
    ("update.lr", "update_lr", "float", 1e-5, 1e-2, True,
     "step size of the continued training (it replaces train.lr in a continuation); the range brackets both release "
     "learning rates (3e-3 intraday, 3e-4 daily) by more than an order of magnitude"),
    ("update.epochs", "update_epochs", "int", 1, 20, False,
     "epochs of the continued training; epoch 0 is the base and an epoch replaces it only through the update gate"),
    ("train.patience", "train_patience", "int", 1, 10, False, "early stopping of the continued training"),
    ("update.anchor_l2", "update_anchor_l2", "float", 0.0, 1.0, False,
     "pull of the explicit blocks towards the base's weights (anchor_l2 * ||theta - theta_base||^2); 0 = off"),
    ("update.replay_fraction", "update_replay_fraction", "float", 0.0, 1.0, False,
     "share of replayed old rows next to the new ones (route new_data only; same_spans trains on the base's spans)"),
    ("train.weight_decay", "train_weight_decay", "float", 0.0, 0.1, False, "decoupled weight decay of the optimiser"),
    ("train.ema_decay", "train_ema_decay", "float", 0.0, 0.9999, False,
     "decay of the weight average compared with the raw weights at selection (0 = no average)"),
    ("train.warmup_steps", "train_warmup_steps", "int", 0, 1000, False, "learning-rate warm-up of the continued training"),
    ("train.grad_clip", "train_grad_clip", "float", 0.1, 10.0, False, "gradient-norm clip"),
    ("update.trainable", "update_trainable", "choice", ("all", "core"), None, False,
     "trainable set: every tensor, or the explicit blocks only (the base's shape / scale blocks then stay the base's)"),
)
# accepted as overrides of a continuation but NOT searched (key -> reason)
FINE_TUNE_FIXED: dict[str, str] = {
    "update.gate": "the acceptance test of a child against its base: tuning it on the same data would select the threshold "
                   "that admits a child",
    "update.gate_se_mult": "part of the acceptance test (update.gate='se')",
    "update.forget_tol_se": "part of the acceptance test (the old-block regression tolerance)",
    "update.gate_block_days": "part of the acceptance test (the time blocks of its standard error)",
    "update.validation_fraction": "changes which rows select and gate the child (the scored rows)",
    "update.forget_max": "part of the acceptance test (the largest admitted old-block regression)",
    "update.gate_min_blocks": "part of the acceptance test (the fewest blocks its standard error rests on)",
    "update.accept_fraction": "part of the acceptance test (the share of blocks that must not regress)",
    "train.deterministic": "a reproducibility switch, not a hyper-parameter",
    "train.ckpt_every_steps": "checkpoint cadence, not a hyper-parameter",
}
# REL: the relational stage of the child is re-fitted on the child's own split; these keys of it are accepted
FINE_TUNE_FIXED_REL: dict[str, str] = {k: "relational stage (stage C) of the child; a deterministic full-batch fit"
                                       for k in ("train.rel_l2", "train.rel_min_group_rows", "train.rel_forward_gate",
                                                 "train.rel_gate_blocks", "train.rel_gate_se_mult",
                                                 "train.rel_gate_block_days", "train.rel_hidden_l2",
                                                 "train.rel_min_group_days", "train.rel_gate_holdout",
                                                 "train.rel_gate_placebo_days", "train.rel_gate_schedule",
                                                 "train.rel_gate_direction", "train.rel_selection_guard",
                                                 "train.rel_fit_horizon")}
# fixed by the base (never an override of a continuation), with the reason
FINE_TUNE_FIXED_BY_BASE: dict[str, str] = {
    "net.": "the network is the base's (its tensors are continued; growing it is not offered through the adapter)",
    "feature.": "the features are the base's (the network was fitted on them)",
    "label.": "the label definition is the base's (the scored quantity)",
    "data.": "the window / query contract and the trained (d, h) range are the base's",
    "calibration.": "the release is uncalibrated; output recalibration is a separate operation (quantile offsets)",
    "train.lr": "replaced by update.lr in a continuation (passing it would be silently overwritten)",
    "train.max_epochs": "replaced by update.epochs in a continuation (passing it would be silently overwritten)",
    "train.anchor_l2": "replaced by update.anchor_l2 in a continuation",
    "train.stage_a_epochs": "a staged fit is a training from scratch",
    "train.stage_a_lr": "a staged fit is a training from scratch",
    "train.seed": "the seed is a request argument (it reserves 'seed' for an external search)",
    "update.grow": "changes the network: train FROM_SCRATCH (or rmf.latvora.update with the key)",
    "update.grow_trainable": "belongs to update.grow",
    "update.extend_range": "changes the trained (d, h) range: train FROM_SCRATCH",
    "update.min_history_bars": "a data-selection rule of the update, fixed by the release",
}


def fine_tune_alias(name: str) -> str | None:
    """The dotted key of an external fine-tune parameter name (``update_lr`` -> ``update.lr``), ``None`` if it is none."""
    for key, alias, *_ in _FINE_TUNE_SEARCH:
        if name == alias:
            return key
    return None


def fine_tune_keys(variant: str) -> dict[str, str]:
    """Every override a continuation of ``variant`` accepts: ``{dotted key: "search" | "fixed"}``."""
    v = _variant(variant)
    out = {k: "search" for k, *_ in _FINE_TUNE_SEARCH}
    out.update({k: "fixed" for k in FINE_TUNE_FIXED})
    if v == "REL":
        out.update({k: "fixed" for k in FINE_TUNE_FIXED_REL})
    return out


def fine_tune_refusal(key: str, variant: str) -> str | None:
    """Why ``key`` is not an override of a continuation of ``variant`` (``None``: it is accepted)."""
    if key in fine_tune_keys(variant):
        return None
    if key in FINE_TUNE_FIXED_REL:
        return "a relational stage key: the base is SELF"
    for bad, why in FINE_TUNE_FIXED_BY_BASE.items():
        if key == bad or (bad.endswith(".") and key.startswith(bad)):
            return f"fixed by the base: {why}"
    return "not part of the published fine-tune space (rmf.profiles.fine_tune_space)"


def fine_tune_space(variant: str, bar_seconds: float, size=None, rel_size=None, policy=None, dims=None) -> dict:
    """The published FINE-TUNE search space of one member (what may be searched when continuing from a base).

    ``space``: the ``hpo.space`` format (dotted keys; ``float`` ranges, ``int`` ranges as ``{"type": "int"}``, choices);
    ``base``: the value a continuation uses without a search; ``reasons``; ``fixed``: accepted overrides that are not
    searched; ``fixed_by_base``: what the base fixes (refused as overrides); ``v2_declaration``: the same space in the
    worker-declaration format an external fine-tune search reads (
    ``{"name", "type": integer|number|categorical, "minimum", "maximum", "default", "log"}``; external parameter names have no
    dots, so each name is the key with ``_`` -- the continuation path takes either form).  ``size`` / ... : the profile
    the base was trained with (its train.* values are the defaults)."""
    v, b = _variant(variant), _bar(bar_seconds)
    prof = release_profile(v, b, size=size, rel_size=rel_size, policy=policy, dims=dims)
    d = load_defaults()

    def base_value(key: str):
        sec, name = key.split(".", 1)
        return copy.deepcopy(prof.get(key, d[sec][name]))

    space, base, reasons, decl = {}, {}, {}, []
    for key, alias, kind, lo, hi, log, why in _FINE_TUNE_SEARCH:
        dv = base_value(key)
        if kind == "choice":
            space[key] = {"choices": _first(dv, list(lo))}
            decl.append({"name": alias, "key": key, "type": "categorical", "choices": _first(dv, list(lo)), "default": dv})
        else:
            # the base is the value a continuation uses unsearched: widen the bounds to it, never move it
            if log and dv <= 0:
                raise ProfileError(f"fine-tune space: {key}={dv!r} cannot sit in a log range")
            lo, hi = min(lo, dv), max(hi, dv)
            space[key] = {"type": kind, "low": lo, "high": hi, **({"log": True} if log else {})}
            entry = {"name": alias, "key": key, "type": "integer" if kind == "int" else "number",
                     "minimum": int(lo) if kind == "int" else float(lo), "maximum": int(hi) if kind == "int" else float(hi),
                     "default": int(dv) if kind == "int" else float(dv)}
            if log:
                entry["log"] = True
            decl.append(entry)
        base[key], reasons[key] = dv, why
    fixed = dict(FINE_TUNE_FIXED)
    if v == "REL":
        fixed.update(FINE_TUNE_FIXED_REL)
    return {
        "schema": FINE_TUNE_SPACE_SCHEMA, "release": RELEASE, "name": profile_name(v, b, size, rel_size, policy),
        "variant": v, "bar_seconds": b, "fit_modes": ["CONTINUE", "FINE_TUNE"],
        "space": dict(sorted(space.items())), "base": dict(sorted(base.items())), "reasons": reasons,
        "fixed": fixed, "fixed_by_base": dict(FINE_TUNE_FIXED_BY_BASE),
        "v2_declaration": decl, "v2_method": "LATVORA_CONTINUE",
        "aliases": {alias: key for key, alias, *_ in _FINE_TUNE_SEARCH},
        "objective": "the continuation's own selection score on its validation rows; the update gate then decides "
                     "whether a child exists (rmf.update.gate)",
        "statement": "bounds are documented choices that bracket the release values; no fine-tune search was run and no "
                     "optimum is measured",
    }


# ---------------------------------------------------------------------------------------------------------------------
# versioned JSON files
# ---------------------------------------------------------------------------------------------------------------------
def profile_document(variant, bar_seconds, size=None, rel_size=None, policy=None, dims=None) -> dict:
    """The versioned JSON document of one profile (``configs/models/latvora1_<variant>_<bar>.json``): the overrides
    without any data binding, the three external keys, the binding templates of a finer store, the grid rule, the inert
    keys and the description.  The default (the measured core) is the document of before, byte for byte; a sized
    profile's document (``latvora1_<variant>_<bar>_<size>.json``) carries its ``size`` entry (``describe``)."""
    v, b = _variant(variant), _bar(bar_seconds)
    finer = 900.0 if b == 3600.0 else None
    sized = dict(size=size, rel_size=rel_size, policy=policy, dims=dims)
    doc = {
        "schema": PROFILE_SCHEMA, "release": RELEASE, "name": profile_name(v, b, size, rel_size, policy), "variant": v,
        "bar_seconds": b,
        "bar_class": bar_class(b),
        "overrides": release_profile(v, b, **sized),
        "external_overrides": dict(EXTERNAL_KEYS),
        "data_binding": {
            "not_in_the_profile": ["panels", "split", "device.name", "train.seed", "calibration.weights_version"],
            "finer_store": {
                "measured_source_bar_seconds": finer,
                "rv_store": {"feature.rv_store": "<store directory of the finer bars>"},
                "ladder": {"feature.ladder": True, "panels[0].sources": [{"bar_seconds": "<finer bar_seconds>", "path": "<store directory>"}]},
                "default": {"external=false": "rv_store", "external=true": "ladder"},
            },
        },
        "inert_keys": inert_keys(v, b),
        "nearly_inert": dict(_NEARLY_INERT),
        "describe": describe(v, b, **sized),
    }
    if not is_core(size, rel_size):
        doc["size"] = doc["describe"]["size"]
    return json.loads(json.dumps(doc))


def profile_file_name(variant, bar_seconds, size=None, rel_size=None, policy=None) -> str:
    return profile_name(variant, bar_seconds, size, rel_size, policy) + ".json"


def profile_text(variant, bar_seconds, size=None, rel_size=None, policy=None, dims=None) -> str:
    """The exact file content (UTF-8, LF, sorted keys, one trailing newline)."""
    return json.dumps(profile_document(variant, bar_seconds, size, rel_size, policy, dims), indent=1, sort_keys=True,
                      ensure_ascii=False) + "\n"


def write_profile_files(directory=None, bars=RELEASE_BARS, sizes=(CORE,), policy=None) -> list[str]:
    """Write (or rewrite) the profile files of every variant x ``bars`` x ``sizes`` into ``directory`` (default: the
    repository's ``configs/models/``); returns the paths.  The files are generated: ``tests/test_profiles.py`` checks
    file == function. ``sizes`` defaults to the core alone. A sized profile's file is written on request
    (``sizes=("w1024", "10m")``, ``policy=...``). An installed
    package has no repository: ``directory`` is then required (nothing is written into site-packages or beside it)."""
    d = _profile_dir(directory)
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for v in VARIANTS:
        for b in bars:
            for s in sizes:
                p = d / profile_file_name(v, b, s, None, policy)
                with open(p, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(profile_text(v, b, s, None, policy))
                out.append(str(p))
    return out


def _profile_dir(directory) -> Path:
    if directory is not None:
        return Path(directory)
    if MODELS_DIR is None:
        raise ProfileError("no repository checkout (an installed package): pass directory= for the profile files")
    return MODELS_DIR


def load_profile_file(variant, bar_seconds, directory=None, size=None, rel_size=None, policy=None) -> dict:
    """A versioned profile file (``directory``: default the repository's ``configs/models/``; required when installed)."""
    d = _profile_dir(directory)
    return json.loads((d / profile_file_name(variant, bar_seconds, size, rel_size, policy)).read_text(encoding="utf-8"))
