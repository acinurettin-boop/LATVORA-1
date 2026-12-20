"""Minimal configuration loader.

defaults.json  +  experiment JSON  +  ``--set a.b=v`` overrides  ->  one merged dict.
Unknown keys, missing required keys (per command), wrong types and out-of-range values are errors.
The config hash covers the merged dict (so overrides are part of it).

Only numpy-free standard library code lives here; no torch import.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import threading
from dataclasses import KW_ONLY, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

SCHEMA_VERSION = "rmf-config/v1"

# --------------------------------------------------------------------------- data files (F4)
# ``defaults.json`` and the evaluation weight tables exist twice: in the source tree (``rmf/configs/``,
# ``the repository rootconfigs/``; the files people edit) and as package data (``rmf/_data/``; what an installed wheel carries).
# A source checkout resolves to the source-tree file exactly as before; an installed copy, where those paths do not
# exist, resolves to the package data.  ``tests/test_packaging.py`` keeps the two copies byte-identical.
PACKAGE_DATA_DIR = "_data"
DEFAULTS_FILE = "defaults.json"
SOURCE_DEFAULTS_PATH = Path(__file__).resolve().parents[2] / "configs" / DEFAULTS_FILE


def package_data_path(name: str) -> Path:
    """Path of a data file shipped inside the package (``rmf/_data/<name>``), through ``importlib.resources``."""
    from importlib import resources

    return Path(str(resources.files(__package__ or "rmf").joinpath(PACKAGE_DATA_DIR, name)))


def resolve_data_file(name: str, source_candidates: Iterable[Path] = ()) -> Path:
    """The first existing source-tree candidate, else the package-data copy, else (nothing exists) the first candidate, so
    the error of the caller names the path people expect."""
    cands = [Path(c) for c in source_candidates]
    for c in cands:
        if c.exists():
            return c
    pkg = package_data_path(name)
    if pkg.exists() or not cands:
        return pkg
    return cands[0]


def _source_checkout_root() -> Path | None:
    """The rule of ``features.source_checkout_root`` for this module (config.py is imported by features, so it cannot
    import it): the repository root when this file is ``<root>/rmf/src/rmf/config.py`` with ``<root>/rmf/pyproject.toml``,
    else None (an installed package -- ``parents[2]`` of ``site-packages/rmf/config.py`` is no source tree)."""
    here = Path(__file__).resolve()
    if len(here.parents) < 4:
        return None
    root = here.parents[3]
    if (root / "rmf" / "src" / "rmf" / here.name).resolve() == here and (root / "rmf" / "pyproject.toml").is_file():
        return root
    return None


# the source-tree defaults are a candidate only in a source checkout; an installed package reads its _data copy even if
# some ``configs/defaults.json`` happens to lie at SOURCE_DEFAULTS_PATH (that name keeps the path it always had)
SOURCE_CHECKOUT_ROOT = _source_checkout_root()
DEFAULTS_PATH = resolve_data_file(DEFAULTS_FILE, (SOURCE_DEFAULTS_PATH,) if SOURCE_CHECKOUT_ROOT is not None else ())

PLACEBO_MATCH_KEYS = ("weekday", "hour_bucket", "ctx_obs_bucket", "vol_ratio_bucket")
CALIBRATION_METHODS = ("none", "sigma_scale", "conformal_quantile", "stack_loglinear")

# Canonical reference grid of termstruct-ortho-v1, also used by the model's QR transformation.
TERMSTRUCT_ORTHO_REF_DELAYS = (0.0, 1.0)
TERMSTRUCT_ORTHO_REF_HORIZONS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 16.0, 21.0, 24.0, 32.0,
                                48.0, 60.0, 72.0, 96.0)
TERMSTRUCT_ORTHO_MAX_HALFLIVES = len(TERMSTRUCT_ORTHO_REF_DELAYS) * len(TERMSTRUCT_ORTHO_REF_HORIZONS) - 2
SPLIT_KEYS = (
    "train_start", "train_end", "validation_start", "validation_end", "test_start", "test_end",
)
# net.loc_signals="relative": the pair series must hold the 1 / 5 / 21 bar windows of
# rmf.models.loc_signals.REL_WINDOWS (no torch import here; the equality is asserted in tests/test_loc_signals.py)
LOC_SIGNALS_MIN_PAIR_WINDOW = 21
# net.rel_stats: the statistic names of rmf.xs.XS_STATS (no numpy import here; the equality is
# asserted in tests/test_rel_wiring.py)
REL_STATS = ("z2", "gk", "f9", "har1")  # stable shipped default, equal to rmf.xs.XS_STATS
REL_STATS_OPTIONAL = ("ret", "downside", "breadth", "har_mid", "har_slow", "ret_lag1", "lag1_coverage", "rotation_in", "rotation_out", "ret_accel", "relative_strength", "pv_net", "pv_coverage", "pv_relative", "pv_in", "pv_out", "shock_attention", "lead1", "lead1_strength", "lead1_coverage", "lead2", "lead2_strength", "lead2_coverage", "lead1_sf", "lead1_sf_strength", "lead1_sf_coverage", "lead2_sf", "lead2_sf_strength", "lead2_sf_coverage")
# (sampler / basis layer); no torch / numpy import here, the equalities are asserted in
# tests/test_basis_keys.py and tests/test_limits_sampler.py
SCALE_ENCODER_KERNEL = 3                     # DEFAULT of net.scale_encoder_kernel (models.scale_encoder.ScaleEncoder default)
# network sizing (keys / L36): the scale encoder's remaining constants as
# keys.  The kinds whose stochastic depth has no residual branch at depth 1 (models.scale_encoder.ScaleEncoder._n_residual;
# no torch import here, the equality is asserted in tests/test_size_keys.py)
SCALE_ENCODER_DEPTH1_NO_RESIDUAL = ("summary", "gru")
SCALE_LIST_DEFAULT_LENGTH = 3                # length of the default feature.har_halflife_days / feature.rv_halflife_bars
SLOT_LAYOUTS = ("auto", "hour_of_week", "time_of_day", "none")       # features.SLOT_LAYOUTS
# budget.* keys that NO code reads.  They are names of a planned budget design (attention bucketing,
# visit caps, VRAM planning) that was never implemented; they stay declared, validated and present in defaults.json so
# that every configuration written with them remains valid, and they are part of the config hash as before.  They bound
# nothing: the size of the context arrays is bounded by ``data.context_max``, the encoder batch by
# ``budget.encode_chunk`` (trainer.build_net); ``budget.target_chunk`` IS read as well since the inference engine
# (``api.predict``: targets per model batch, ``api.default_target_chunk``) and is therefore not listed below.  It was the name
# reserved for chunking the targets of one inference call.
# Read by rmf.models.retrieval (k_full, C_visit, bucket_cap, cross_bucket_share) and rmf.budget (max_vram_bytes,
# capacity_grid) since 1.36.0.
BUDGET_KEYS_UNUSED: tuple[str, ...] = ()
# Every schema key that no package code reads, kept ONLY because it is part of config_hash / model_id and of every saved
# config.json (deleting one moves every identity and makes old configs fail validation): the unused budget keys, the
# bar-validation keys (bars.validate_bars takes its tolerance / cutoff as arguments, the callers pass constants) and the
# never-wired execution-label keys.  rmf.config_audit reports them as "reserved", not "dead".
# bars.ohlc_tol / bars.build_cutoff (bars.validate_bars_from_config) and label.execution_* (labels.ExecutionConfig)
# are read since 1.36.0.
RESERVED_UNREAD_KEYS = BUDGET_KEYS_UNUSED


class ConfigError(ValueError):
    """Raised for any schema violation (unknown/missing key, type, range)."""


# --------------------------------------------------------------------------- schema
@dataclass(frozen=True, slots=True)
class S:
    """Immutable key specification: ``kind`` plus keyword-only constraints."""

    kind: str
    _: KW_ONLY
    lo: Any = None
    hi: Any = None
    lo_open: bool = False
    hi_open: bool = False
    enum: Any = None
    nonempty: bool = False
    subset: Any = None
    length: int | None = None


MAX_LORA_RANK = 64


def _f(**kw):
    return S("float", **kw)


def _i(**kw):
    return S("int", **kw)


SCHEMA: dict[str, S] = {
    "schema_version": S("str", enum=[SCHEMA_VERSION]),
    "bars.ohlc_tol": _f(lo=0.0),
    "bars.allow_close_only": S("bool"),
    "bars.build_cutoff": S("iso"),
    "data.lookback": _i(lo=8),
    "data.context_lookback": _i(lo=8),
    "data.pair_window": _i(lo=1),
    "data.min_observed": _i(lo=1),
    "data.horizon_min": _i(lo=1),
    "data.horizon_max": _i(lo=1),
    "data.delays": S("list_int", lo=0, nonempty=True),
    "data.eval_dh": S("list_dh", nonempty=True),
    "data.horizons_per_step": _i(lo=1),
    "data.batch": _i(lo=1),
    "data.row_stride": _i(lo=1),
    "data.universe_dropout_p": _f(lo=0.0, hi=1.0, hi_open=True),
    "data.universe_keep_min": _f(lo=0.0, hi=1.0, lo_open=True),
    "data.context_dropout": _f(lo=0.0, hi=1.0, hi_open=True),
    "data.max_age_bars": _f(lo=0.0, lo_open=True),
    "data.max_store_age_bars": _f(lo=0.0, lo_open=True),
    "data.placebo.shift_min_bars": _i(lo=1),
    "data.placebo.shift_max_bars": _i(lo=1),
    "data.placebo.match_keys": S("list_str", subset=PLACEBO_MATCH_KEYS),
    "data.fresh_pairs": S("bool"),
    "data.anchor_mode": S("str", enum=["target_close", "event", "event_causal"]),
    "data.event_anchor_max": _i(lo=1),
    "data.horizon_sampling": S("str", enum=["loguniform", "grid_mix", "stratified"]),
    "data.xs_stats": S("bool"),
    "data.xs_target_peers_only": S("bool"),
    "data.xs_peer_universe": S("list_str"),
    "data.context_max": _i(lo=0),            # 0 = no cap; > 0 = at most that many context slots per row
    # streamed data path (trainer.prepare_options): how the data are read, never what they are --
    # left out of the config hash at every value (HASH_EXCLUDED_PATHS), not DataConfig fields (never in an artifact)
    "data.prepare_mode": S("str", enum=["memory", "streaming"]),
    "data.prepare_block_rows": _i(lo=0),     # 0 = every stream prepared at once; > 0 = in blocks of that many bars
    "feature.vol_halflife_bars": _f(lo=0.0, lo_open=True),
    "feature.vol_fast_halflife": _f(lo=0.0, lo_open=True),
    "feature.vol_slow_halflife": _f(lo=0.0, lo_open=True),
    "feature.vol_warmup_bars": _i(lo=1),
    "feature.vol_floor": _f(lo=0.0, lo_open=True),
    "feature.volume_halflife_bars": _f(lo=0.0, lo_open=True),
    "feature.clip_ret": _f(lo=0.0, lo_open=True),
    "feature.clip_range": _f(lo=0.0, lo_open=True),
    "feature.clip_body": _f(lo=0.0, lo_open=True),
    "feature.clip_gap": _f(lo=0.0, lo_open=True),
    "feature.clip_vol": _f(lo=0.0, lo_open=True),
    "feature.clip_vr": _f(lo=0.0, lo_open=True),
    "feature.vol_estimator": S("str", enum=["close", "yang_zhang"]),
    "feature.k_yz": _f(lo=0.0, hi=1.0),
    "feature.extra_scale_features": S("bool"),
    "feature.seasonality": S("bool"),
    "feature.calendar_har": S("bool"),
    "feature.har_halflife_days": S("list_float", lo=0.0, lo_open=True, nonempty=True),   # any length >= 1
    "feature.rv_store": S("str"),
    "feature.rv_halflife_bars": S("list_float", lo=0.0, lo_open=True, nonempty=True),    # any length >= 1
    "feature.slot_season": S("bool"),
    "feature.slot_halflife_days": _f(lo=0.0, lo_open=True),
    "feature.slot_layout": S("str", enum=list(SLOT_LAYOUTS)),            # "auto" = the rule by bar size
    "feature.funding_table": S("str"),
    "feature.ladder": S("bool"),
    "feature.ladder_halflife_seconds": S("list_float", lo=0.0, lo_open=True, nonempty=True),
    "feature.rough_vol_features": S("bool"),
    "feature.rough_vol_floor": S("str", enum=["absolute", "relative"]),
    "label.max_span_factor": _f(lo=0.0, lo_open=True),
    "label.span_slack_seconds": _f(lo=0.0),
    "label.horizon_clock": S("str", enum=["target_bars"]),
    "label.execution_latency_seconds": _f(lo=0.0),
    "label.execution_price": S("str", enum=["open", "close"]),
    "net.family": S("str", enum=["A", "B", "C", "D"]),
    "net.encoder": S("str", enum=["tcn", "patch"]),
    "net.d_model": _i(lo=1),
    "net.layers": _i(lo=1),
    "net.heads": _i(lo=1),
    "net.tcn_kernel": _i(lo=1),
    "net.tcn_dilations": S("list_int", lo=1, nonempty=True),
    "net.patch_len": _i(lo=1),
    "net.r_latent": _i(lo=1),
    "net.r_target_latents": _i(lo=1),
    "net.k_attend": _i(lo=1),
    "net.summary_scales": S("list_int", lo=1, nonempty=True),
    "net.lead_lags": S("list_int", lo=1, nonempty=True),
    "net.pair_shrinkage": _f(lo=0.0),
    "net.a_lags": _i(lo=1),
    "net.a_top_pairs": _i(lo=1),
    "net.mixture_k": _i(lo=1),
    "net.mu_bound": _f(lo=0.0, lo_open=True),
    "net.sigma_floor": _f(lo=0.0, lo_open=True),
    "net.dropout": _f(lo=0.0, hi=1.0, hi_open=True),
    "net.gate_bias_init": _f(),
    "net.sigma_term_clip": _f(lo=0.0, lo_open=True),
    "net.mode": S("str", enum=["relational", "pooled", "self", "placebo"]),
    "net.scale_hidden": _i(lo=1),
    "net.scale_layers": _i(lo=1),
    # network sizing (L37): dropout of the scale MLP's hidden activations (training only) and
    # the widths at which its hidden units are evaluated block-wise (a model widened by update.grow; [] = one product)
    "net.scale_dropout": _f(lo=0.0, hi=1.0, hi_open=True),
    "net.scale_hidden_splits": S("list_int", lo=1),
    "net.scale_har_skip": S("bool"),
    "net.scale_pool_stats": S("list_str", subset=["mean", "median", "p90", "max"], nonempty=True),
    "net.context_dropout": _f(lo=0.0, hi=1.0, hi_open=True),
    "net.slot_season_init": _f(lo=0.0, hi=2.0),  # L29: start of the seasonal read-out's constant member
    "net.slot_season_init_short": _f(lo=-2.0, hi=2.0),  # L29: start of its h**-0.5 member
    "net.pair_min_obs": _i(lo=2),
    "net.cross_channel": S("bool"),
    "net.cross_dim": _i(lo=1),
    "net.context_fusion": S("bool"),
    "net.loc_mode": S("str", enum=["free", "structured"]),
    "net.head_scale": S("str", enum=["free", "unit"]),
    "net.scale_skip": S("str", enum=["none", "termstruct", "termstruct_q"]),
    "net.query_basis": S("str", enum=["fourier", "termstruct", "termstruct_ortho"]),
    "net.head_shape": S("str", enum=["conditional", "pooled", "hybrid"]),
    "net.shape_horizon_mode": S("str", enum=["off", "contrast"]),
    "net.hybrid_shape_bound": _f(lo=0.0),
    "net.hybrid_loc": S("bool"),
    "net.hybrid_loc_bound": _f(lo=0.0),
    "net.cross_loc_mass_floor": S("bool"),
    "net.cross_agg_mode": S("str", enum=["", "legacy", "mass_floor", "r2_weighted"]),
    "net.cross_loc_bound": _f(lo=0.0),
    "net.gmm_init": S("str", enum=["equal", "geom_ladder", "lepto_ladder"]),
    "net.path_signature_scale": S("bool"),
    "net.persistence_bar_seconds": _f(lo=0.0, lo_open=True),
    "net.dir_window_scale": _f(lo=0.0, lo_open=True),
    "net.variance_persistence": S("bool"),
    "net.long_scale_recovery": S("bool"),
    "net.dir_window_reversal": _f(lo=0.0, hi=0.1),
    "net.tailguard": S("bool"),  # experimental fixed two-scale density; off by default
    "net.tailguard_mode": S("str", enum=["", "fixed", "learned_t", "learned_skew_t"]),
    "net.tail_regimes": _i(lo=0, hi=8),
    "net.tail_query_gate": S("bool"),
    "net.regime_head": S("bool"),
    "net.regime_experts": _i(lo=1, hi=8),
    "net.regime_vector_version": _i(lo=1, hi=2),
    "net.regime_loc_bound": _f(lo=0.0, lo_open=True),
    "net.conditional_skew": S("bool"),
    "net.crash_tail": S("bool"),
    "net.crash_tail_cond_loc": S("bool"),
    "net.crash_drawdown_origin": S("bool"),
    "net.crash_tail_gate_gain": _f(lo=0.0, lo_open=True),
    "net.crash_tail_market": S("bool"),
    "net.rel_hidden_loc": S("bool"),               # xs.loc_R: the REL block's hidden state in the signed location
    "net.rel_unknown_fallback": S("str", enum=["zero", "pooled_prior"]),            # REL: peer stress (downside / z2 / gk) opens the crash gate
    "net.crash_tail_spec": S("list_float"),        # [] = V1; [8, 0.2, 0.0005, 2, 48] = V2 (calm start mass)
    "net.cohort_fusion": S("bool"),
    "net.sqf_knots": _i(lo=0, hi=64),
    "net.external_families": S("list_str", subset=["perp", "book", "onchain"]),
    "train.external_dir": S("str"),
    "net.scale_mlp": S("bool"),
    "net.drift_mode": S("str", enum=["free", "zero"]),
    "net.loc_signals": S("str", enum=["none", "relative", "relative_v2", "relative_v3_beta"]),
    "net.loc_signals_bound": _f(lo=0.0),
    "net.loc_own": S("bool"),
    "net.loc_own_bound": _f(lo=0.0),
    "net.loc_own_obs": S("bool"),          # per-window observability term of L25 (needs loc_own)
    "net.loc_funding": S("bool"),
    "net.head_symmetric": S("bool"),
    "net.scale_class": S("bool"),
    "net.shape_state": S("bool"),
    # Relational block: default off
    "net.rel": S("str", enum=["none", "xs"]),
    "net.rel_stats": S("list_str", subset=REL_STATS + REL_STATS_OPTIONAL, nonempty=True),
    "net.rel_group": S("str", enum=["calendar"]),
    "net.rel_min_peers": _i(lo=1),
    "net.rel_fresh_bars": _f(lo=0.0, lo_open=True),
    "net.context_pool": S("str", enum=["state", "none"]),
    # scale encoder: default off
    "net.scale_encoder": S("str", enum=["none", "summary", "tcn", "gru", "transformer", "moderntcn"]),
    "net.scale_encoder_har_init": S("bool"),
    "net.path_signature_kind": S("str", enum=["", "logsig", "logsig_lyndon"]),
    "net.scale_encoder_width": _i(lo=2),
    "net.scale_encoder_depth": _i(lo=1),
    "net.scale_patch_size": _i(lo=0),
    "net.scale_encoder_bound": _f(lo=0.0),
    "net.scale_encoder_shape": S("bool"),
    "net.scale_encoder_dropout": _f(lo=0.0, hi=1.0, hi_open=True),
    # network sizing (L34): every remaining constant of the scale encoder as a key whose
    # default is the earlier constant, plus the FFN size as an explicit dimension (0 = ff_mult * width)
    "net.scale_encoder_heads": _i(lo=1),
    "net.scale_encoder_ff_mult": _i(lo=1),
    "net.scale_encoder_ff_dim": _i(lo=0),
    "net.scale_encoder_latents": _i(lo=1),
    "net.scale_encoder_kernel": _i(lo=2),
    "net.scale_encoder_drop_path": _f(lo=0.0, hi=1.0, hi_open=True),
    "net.scale_encoder_pool_scales": S("list_int", lo=1, nonempty=True),
    "net.scale_encoder_shape_bound": _f(lo=0.0),
    "net.scale_encoder_loc": S("bool"),
    "net.scale_encoder_loc_bound": _f(lo=0.0),
    "net.scale_encoder_dir_feats": S("bool"),
    "net.scale_encoder_alibi": S("bool"),
    "net.scale_encoder_rough_vol": S("bool"),
    "net.scale_encoder_norm_readout": S("bool"),
    "net.hybrid_norm_readout": S("bool"),
    "net.xs_linear_norm": S("bool"),
    # network sizing (L36): the relational block with a hidden dimension; default off
    "net.rel_hidden": _i(lo=0),
    "net.rel_layers": _i(lo=1),
    "net.rel_bound": _f(lo=0.0),
    "net.rel_dropout": _f(lo=0.0, hi=1.0, hi_open=True),
    "net.rel_norm_readout": S("bool"),
    "net.rel_structured_mask": S("bool"),
    "net.rel_loc": S("bool"),
    "net.rel_loc_bound": _f(lo=0.0),
    "net.rel_loc_own": S("bool"),
    "net.rel_loc_shared_bound": S("bool"),
    # the horizon basis and the category embedding width as keys (defaults = the earlier constants)
    "net.termstruct_halflives": S("list_float", lo=0.0, lo_open=True, nonempty=True),
    "net.query_fourier": _i(lo=1),
    "net.cat_dim": _i(lo=1),
    "train.seed": _i(),
    "train.max_epochs": _i(lo=1),
    "train.patience": _i(lo=1),
    "train.validation_stall_limit": _i(lo=0),
    "train.validation_min_delta": _f(lo=0.0),
    "train.plateau_lr_patience": _i(lo=0),
    "train.plateau_restart_best": S("bool"),
    "train.plateau_lr_factor": _f(lo=0.0, hi=1.0, lo_open=True, hi_open=True),
    "train.context_augmentation": S("bool"),
    "train.lr": _f(lo=0.0, lo_open=True),
    "train.weight_decay": _f(lo=0.0),
    "train.warmup_steps": _i(lo=0),
    "train.grad_clip": _f(lo=0.0, lo_open=True),
    "train.loss_diagnostics": S("bool"),  # opt-in weighted loss decomposition and extrema
    "train.loss_horizon_diagnostics": S("bool"),  # optional per-(delay,horizon) data loss
    "train.w_nll": _f(lo=0.0),
    "train.w_crps": _f(lo=0.0),
    "train.deterministic": S("bool"),
    "train.fusion_output_init": S("str", enum=["zero", "native_uniform"]),
    "train.ema_decay": _f(lo=0.0, hi=1.0, hi_open=True),
    "train.gate_l1": _f(lo=0.0),
    "train.row_stride": _i(lo=0),
    "train.loc_l2": _f(lo=0.0),
    "train.loc_mean_l2": _f(lo=0.0),
    "train.loc_mean_unbiased": S("bool"),
    "train.ema_half_life_epochs": _f(lo=0.0, hi=10.0),
    # Training options: default = the earlier trainer exactly
    "train.selection_stride": _i(lo=0),
    "train.selection_max_rows": _i(lo=0),
    "train.anchor_max_rows": _i(lo=0),
    "train.anchor_cap_mode": S("str", enum=["hash", "day_balanced", "epoch_disjoint"]),
    "train.selection_weights": S("str", enum=["best_of", "ema"]),
    "train.selection_rows_scale": S("str", enum=["fixed", "sqrt"]),
    "train.cold_start_bars": _i(lo=0),             # train anchors need this many earlier bars of their stream   # grow selection_max_rows with the slice
    "train.selection_spread": S("str", enum=["raw", "cv", "forward"]),
    "train.ckpt_every_steps": _i(lo=0),
    "train.param_groups": S("str", enum=["single", "structured"]),
    "train.anchor_l2": _f(lo=0.0),
    "train.stage_a_epochs": _i(lo=0),
    "train.stage_a_lr": _f(lo=0.0),
    "train.dedupe_bars": S("bool"),
    "train.anchor_phase": S("str", enum=["fixed", "rotate", "rotate_sync"]),
    # Stage C (rmf/relational.py): read by train_relational only
    "train.rel_stage": S("str", enum=["frozen_base", "joint"]),
    "train.rel_l2": _f(lo=0.0),
    "train.joint_rel_l2": _f(lo=0.0),
    "train.rel_fit_horizon": _i(lo=0),  # opt-in: train only d=1, h=H on Stage C
    "train.rel_min_group_rows": _i(lo=1),
    # network sizing (L36): the ridge of the hidden term's read-out in stage C; 0 = train.rel_l2
    "train.rel_hidden_l2": _f(lo=0.0),
    # REL v2 (see the documentation): per-market forward-validated admission of the stage-C loadings; default off
    "train.rel_forward_gate": S("bool"),
    "train.rel_gate_blocks": _i(lo=2),
    "train.rel_gate_se_mult": _f(lo=0.0),
    "train.rel_gate_block_days": _i(lo=1),
    "train.rel_gate_schedule": S("str", enum=["equal", "coverage"]),
    "train.rel_gate_direction": S("str", enum=["off", "no_worse", "improve"]),
    "train.rel_selection_guard": S("str", enum=["off", "no_worse", "improve"]),
    # (rmf.relational): admission on an untouched training tail; support by independent days
    "train.rel_gate_holdout": _f(lo=0.0, hi=1.0, hi_open=True),
    "train.rel_gate_placebo_days": _i(lo=0, hi=((1 << 63) - 1) // (86_400 * 10**9)),
    "train.rel_min_group_days": _i(lo=0),
    # rmf.loss_options: scale space of the loss, its ratio clamp, Brier term on p_up
    "train.loss_scale": S("str", enum=["model", "reference"]),
    "train.loss_ref_ratio_max": _f(lo=1.0),
    "train.w_brier": _f(lo=0.0),
    "train.w_twcrps": _f(lo=0.0),
    "train.twcrps_side": S("str", enum=["both", "lower", "upper"]),
    "train.twcrps_tail_q": _f(lo=0.001, hi=0.25),
    "train.w_fz0": _f(lo=0.0),
    "train.fz0_alpha": _f(lo=0.005, hi=0.25),
    "train.w_ic": _f(lo=0.0),
    "train.w_termstruct": _f(lo=0.0),
    "train.ic_cross_section": S("bool"),
    "train.w_listnet": _f(lo=0.0),
    "train.w_cost_brier": _f(lo=0.0),
    "train.cost_bps": _f(lo=0.0),
    "train.sam_rho": _f(lo=0.0, hi=1.0),
    "train.amp": S("str", enum=["", "bf16"]),
    "train.grad_checkpoint": S("bool"),
    "train.lora_rank": _i(lo=0, hi=MAX_LORA_RANK),
    "train.optimizer": S("str", enum=["adamw", "muon_hybrid"]),
    "train.muon_momentum": _f(lo=0.0, hi=0.999),
    "train.muon_ns_steps": S("int", lo=1, hi=10),
    "train.muon_min_dim": S("int", lo=1, hi=4096),
    "train.w_cosdir": _f(lo=0.0),
    "train.w_gmadl": _f(lo=0.0),
    "train.gmadl_a": _f(lo=0.0, lo_open=True),
    "train.muon_variant": S("str", enum=["muon", "normuon"]),
    "train.w_grpo_dir": _f(lo=0.0),
    "train.eval_every_fraction": _f(lo=0.0, hi=1.0, lo_open=True),
    "train.lr_schedule": S("str", enum=["cosine", "wsd", "exposure_cosine"]),
    "train.wsd_stable_frac": _f(lo=0.0, hi=1.0),
    "train.loss_shock_huber_z": _f(lo=0.0),
    "train.scale_branch_lr_mult": _f(lo=0.0, hi=1.0, lo_open=True),
    "train.grpo_beta": _f(lo=0.0, lo_open=True),
    "train.grpo_margin": _f(lo=0.0),
    "train.w_regime_balance": _f(lo=0.0),
    "train.gmadl_b": _f(lo=0.0, hi=4.0),
    "train.dir_uncertainty_weighting": S("bool"),
    "train.peft_mode": S("str", enum=["lora", "dora"]),
    "train.ewc_lambda": _f(lo=0.0),
    "train.ewc_batches": _i(lo=1, hi=1000),
    "train.w_sqf": _f(lo=0.0),
    "train.w_mae": _f(lo=0.0),
    "train.accum_steps": _i(lo=1, hi=64),
    "train.selection_forward_blocks": _i(lo=0, hi=12),
    "train.nll_soft_cap": _f(lo=0.0),
    "train.nll_tail_tau": _f(lo=0.0, lo_open=True),
    "train.w_rank": _f(lo=0.0),  # optional same-asof same-calendar pairwise rank objective
    "train.rank_batch_repair": S("bool"),
    "train.temporal_batches": S("bool"),
    "train.repeated_time_lr": S("bool"),
    "train.horizon_loss_power": _f(lo=0.0, hi=2.0),  # optional normalized short-horizon focus
    "train.horizon_support_cap": _f(lo=0.0),  # 0 = off; else independent label windows per horizon, capped
    "train.loc_lr_mult": _f(lo=0.0),  # optional learning rate multiplier for location parameters
    "train.decay_loc": S("bool"),  # location decay policy for optimizer groups (default True)
    "train.decay_encoder_readout": S("bool"),
    "train.nll_detach_scale": S("bool"),
    "train.null_direction_flip": S("bool"),  # research null: training labels get a deterministic random sign
    "train.cross_loc_lr_mult": S("bool"),
    "train.xs_peer_dropout": _f(lo=0.0, hi=0.95),
    "train.cohort_lr_ref": _f(lo=0.0),
    "train.warmup_epoch_fraction": _f(lo=0.0, hi=5.0),
    "train.warmup_max_fraction": _f(lo=0.0, hi=1.0, hi_open=True),
    "train.exposure_warmup_guard": S("bool"),
    "train.sparse_day_backoff": S("bool"),
    "train.scale_readout_lr_mult": _f(lo=0.0, lo_open=True),
    "train.scale_readout_scope": S("str", enum=["scale_encoder", "all"]),
    "train.loc_readout": S("str", enum=["off", "ridge", "recursive"]),
    "train.ternary_direction": S("str", enum=["off", "immediate", "grid", "close_position", "price_regime", "self_lags", "self_gap"]),
    "train.ternary_horizons": S("bool"),
    "train.dic_sign": S("bool"),
    "train.ternary_horizon_fit": S("str", enum=["transport", "slope"]),   # fitted (0, h) slope on the transport          # transport the immediate sign head to the longer (0, h) closes
    "train.loc_readout_include_own": S("bool"),   # relational: refit the own path jointly with the relative path
    "train.loc_readout_bounded": S("bool"),       # admit bounded (loc_bound > 0) paths, linearised at the trained weights
    "train.brier_detach_scale": S("bool"),        # train.w_brier moves component locations / weights, not sigmas
    "train.dir_loss_strict_detach": S("bool"),    # w_ic / w_listnet in z units, w_grpo_dir with detached sigmas
    "train.cosdir_eps": _f(lo=0.0),               # w_cosdir denominator floor per cohort row (z^2 units)
    "train.gmadl_demean": S("bool"),              # w_gmadl on cohort-demeaned mean and outcome
    "train.nll_beta": _f(lo=0.0, hi=1.0),         # beta-NLL weight sg(var^beta) of the NLL term
    "train.selection_brier_weight": _f(lo=0.0),   # epoch selection: sCRPS + w * Brier(p_up) per (d, h)
    "train.rank_detach_scale": S("bool"),         # w_rank pairs scored with detached effective scales
    # direction core / constraint relaxations / direction training (all opt-in, hash-neutral)
    "net.dir_core": S("str", enum=["none", "dual_stream"]),
    "net.dir_core_hidden": _i(lo=2, hi=256),
    "net.dir_core_loc_bound": _f(lo=0.0),
    "train.cosdir_mode": S("str", enum=["cross_section", "horizon", "both"]),
    "train.dir_uw_joint": S("bool"),
    "train.rnad_temp": _f(lo=0.0, lo_open=True),
    "net.dir_isolated_shift": _f(lo=0.0),
    "net.dir_impulse": _f(lo=0.0, hi=0.1),
    "net.dir_impulse_eval_only": S("bool"),
    "net.dir_impulse_shape": S("str", enum=["last", "body"]),
    "net.dir_core_init": S("str", enum=["zero", "tiny_lin"]),
    "net.dir_core_info_feats": S("bool"),
    "net.dir_core_regime_feats": S("bool"),
    "net.dir_core_xs_spectral_gate": S("bool"),
    "net.dir_core_xs_spectral_window": _i(lo=10),
    "net.dir_core_skew": S("bool"),
    "net.shash_projected": S("bool"),
    "net.dir_core_skew_mode": S("str", enum=["logit", "shash_mc"]),
    "net.dir_core_shash_bound": _f(lo=0.0, lo_open=True, hi=2.0),
    "net.dir_core_xs": S("str", enum=["none", "market_gated"]),
    "net.dir_core_experts": _i(lo=1, hi=8),
    "net.dir_core_srs": S("bool"),
    "net.dir_core_skew_gain": _f(lo=0.0, hi=64.0),   # FLSDA: step multiplier of the zero-init skew score
    "net.dir_core_h_shrink": S("bool"),              # direction-core location shift x h^-1/2
    "net.dir_core_skew_horizon": S("bool"),          # zero-init per-horizon scale of the direction-core skew
    "net.dir_core_film": S("bool"),                  # FLSDA: zero-init even-regime scale modulation of the core state
    "train.dir_pcgrad": S("bool"),                   # FLSDA: asymmetric PCGrad (direction projected off the prob grad)
    "train.selection_pareto_tol": _f(lo=0.0),        # FLSDA: Pareto-guarded checkpoint (sCRPS within tol, min Brier)
    "train.day_cluster_weight": S("bool"),           # FLSDA: direction losses weigh 1/sqrt(rows of the day cluster)
    "net.session_gap_decomp": S("bool"),
    "net.long_dir_state": S("bool"),
    "net.physical_time_basis": S("bool"),
    "net.spectral_regime_feats": S("bool"),
    "net.dir_core_vsn": S("bool"),
    "net.dir_core_seq": S("str", enum=["none", "gru", "slstm"]),
    "net.dir_xs_stats": S("bool"),
    "net.dir_xs_registers": _i(lo=0, hi=8),
    "net.dir_xs_active_session": S("bool"),
    "net.scale_nrm_agg": S("bool"),
    "net.return_drift_term": S("bool"),
    "net.dir_lag_prior": S("bool"),
    "net.dir_xs_reversal": S("bool"),
    "net.dir_lag_prior_scope": S("str", enum=["all", "immediate"]),
    "net.dir_lag_prior_history": S("str", enum=["train", "all"]),
    "net.dir_lag_prior_eval_only": S("bool"),
    "net.regime_loc_split": S("bool"),
    "net.dir_temporal_tcd": S("bool"),
    "net.dir_odd_equivariant": S("bool"),
    "net.dir_horizon_band": S("bool"),
    "net.scale_encoder_loc_scale": _f(lo=0.0),
    "net.scale_encoder_loc_gate": S("str", enum=["mult", "residual"]),
    "net.sqf_detach_base": S("bool"),
    "net.hybrid_head_mlp": S("bool"),
    "net.regime_directional_mix": _f(lo=0.0, hi=1.0),
    "train.faithful_loc_scale_split": S("bool"),
    "train.split_grad_clip": S("bool"),
    "train.w_lambdarank_ic": _f(lo=0.0),
    "train.lambdarank_temperature": _f(lo=0.0, lo_open=True),
    "train.lambdarank_beta_neutral": S("bool"),
    "train.w_bce_dir": _f(lo=0.0),
    "train.w_rnad_dir": _f(lo=0.0),
    "train.rnad_noise_z": _f(lo=0.0, lo_open=True),
    "train.null_label_shuffle": S("str", enum=["off", "within_day"]),
    "train.rank_require_cohorts": S("bool"),
    "train.dir_stage_epochs": _i(lo=0),
    "train.ema_dir_mode": S("str", enum=["shared", "raw_loc", "fast_loc"]),
    "train.dir_stage_lr": _f(lo=0.0),
    # R10-P0-02: "proportional" keeps every optimizer group's joint peak ratio in the direction stage (stage peak =
    # joint peak x (dir_stage_lr / lr, or 0.25)); "uniform" = the earlier one-rate-for-all-groups rule
    "train.dir_stage_lr_policy": S("str", enum=["uniform", "proportional"]),
    # R10-P1-04: rows of a FIXED, day-balanced train-anchor probe scored each epoch (eval mode, eval seed, no RNG
    # drift) for raw and EMA weights: a constant objective curve next to the drifting online train loss; 0 = off
    "train.fixed_probe_rows": _i(lo=0),
    # R10-P0-01: an early stop of the joint stage starts the direction stage (train.dir_stage_epochs) instead of ending
    # the run; False = the earlier rule (the stage only runs in the planned last epochs, often never)
    "train.dir_stage_on_stop": S("bool"),
    "train.shape_core_detach": S("bool"),
    "train.dir_core_deferred": S("bool"),
    "train.plateau_restart_warmup_steps": _i(lo=0),
    "train.stream_select": S("bool"),
    "train.stream_select_tol": _f(lo=0.0),
    # FLSDA-v2 research keys (opt-in; hash-neutral)
    "train.dir_core_cool_epochs": _f(lo=0.0),
    "train.dir_core_ema_decay": _f(lo=0.0, hi=1.0, hi_open=True),
    "train.dir_core_ema_lock": S("bool"),
    "train.dir_core_wd": _f(lo=0.0),
    "train.dir_core_tsga": S("str", enum=["off", "post_eb"]),
    "train.dir_core_tsga_alpha": _f(lo=0.0, hi=1.0, lo_open=True),
    "train.dir_core_tsga_tau": _f(lo=0.0),
    "train.dir_core_tsga_warmup": _i(lo=0),
    "train.shape_lr_mult": _f(lo=0.0, lo_open=True),
    "train.ema_loc_decay": _f(lo=0.0, hi=1.0, lo_open=True, hi_open=True),
    "train.w_branch_cons": _f(lo=0.0),
    "train.w_factor_cl": _f(lo=0.0),
    "train.w_nrm_kl": _f(lo=0.0),
    "train.w_diff_sharpe": _f(lo=0.0),
    "train.w_rev_stability": _f(lo=0.0),
    "train.activity_sample_power": _f(lo=0.0, hi=2.0),
    "train.factor_cl_shift": _i(lo=1, hi=63),
    "train.factor_cl_temperature": _f(lo=0.0, lo_open=True),
    "train.selection_direction_metrics": S("bool"),
    "train.loc_readout_accept_metric": S("str", enum=["scrps", "composite"]),
    "train.rel_fit_direction_lbfgs": S("bool"),
    "calibration.method": S("str", enum=CALIBRATION_METHODS),
    "calibration.bounds": S("list_float", length=2),
    "calibration.weights_version": S("str"),
    "calibration.candidates": S("list_str", subset=CALIBRATION_METHODS),
    "calibration.conformal_base": S("str", enum=["raw", "sigma_scale"]),
    "calibration.conformal_shape": S("str", enum=["ecdf", "smooth_probit", "auto"]),
    "calibration.conformal_guard_raw": S("bool"),
    "calibration.pit_center_limit": _f(lo=0.0, hi=1.0),
    "calibration.preserve_zero_prob": S("bool"),
    "calibration.forward_gate_brier": S("bool"),
    "calibration.forward_gate_brier_tol": _f(lo=0.0),
    "calibration.online_method": S("str", enum=["none", "agaci", "conformal_pid", "multiqt", "multiqt_phase", "acmcp",
                                                "central_pit_autocorr_v1", "central_pit_autocorr_aw_v1"]),
    "calibration.conformal_knots": _i(lo=3),
    "calibration.conformal_blocks": _i(lo=2),
    "calibration.conformal_fit_fraction": _f(lo=0.0, hi=1.0, lo_open=True, hi_open=True),
    "calibration.conformal_prior_count": _f(lo=0.0, lo_open=True),
    "calibration.conformal_min_rows": _i(lo=1),
    "calibration.coverage_levels": S("list_float", lo=0.0, hi=1.0, lo_open=True, hi_open=True, nonempty=True),
    "calibration.integration_points": _i(lo=16),
    "calibration.integration_sigmas": _f(lo=0.0, lo_open=True),
    # stack_loglinear (calibration.py module docstring): default not used
    "calibration.stack_window_days": _f(lo=0.0, lo_open=True),
    "calibration.stack_min_rows": _i(lo=1),
    "calibration.stack_mult_bounds": S("list_float", length=2),
    "calibration.stack_check_blocks": _i(lo=2),
    # sigma_scale fit options
    "calibration.fit_rows": S("str", enum=["anchors", "dense"]),
    "calibration.fit_stride": _i(lo=1),
    "calibration.fit_loss": S("str", enum=["nll", "crps"]),
    "calibration.forward_gate": S("bool"),
    "calibration.loc_shrink": S("bool"),
    "calibration.support_shrink": _f(lo=0.0),
    "calibration.sparse_interval_horizons": S("list_int", lo=1),
    "calibration.pit_support_horizons": S("list_int", lo=1),
    "calibration.issued_flat_pit": S("bool"),
    "calibration.flat_immediate_only": S("bool"),
    "calibration.flat_local": S("bool"),
    "calibration.flat_residual": S("bool"),
    "calibration.flat_delayed": S("bool"),
    "calibration.direction_confidence": S("bool"),
    "calibration.peer_reversal": S("bool"),
    "calibration.recent_interval": S("bool"),
    "calibration.group_by": S("str", enum=["none", "calendar", "regime", "calendar_regime"]),
    "update.lr": _f(lo=0.0, lo_open=True),
    "update.epochs": _i(lo=1),
    "update.replay_fraction": _f(lo=0.0, hi=1.0),
    "update.validation_fraction": _f(lo=0.0, hi=1.0, lo_open=True, hi_open=True),
    "update.min_history_bars": _i(lo=1),
    # Update options: default = the earlier update exactly
    "update.gate": S("str", enum=["strict", "se", "se_bound"]),
    "update.gate_se_mult": _f(lo=0.0),
    "update.forget_tol_se": _f(lo=0.0),
    "update.gate_block_days": _i(lo=0),
    "update.trainable": S("str", enum=["all", "core"]),
    "update.anchor_l2": _f(lo=0.0),
    # Model growth: default = the earlier update exactly
    "update.grow": S("bool"),
    "update.grow_trainable": S("str", enum=["all", "new"]),
    "update.extend_range": S("bool"),
    # (rmf.update): one-sided forgetting bound, its minimum of time blocks, acceptance block
    "update.forget_max": _f(lo=0.0),
    "update.gate_min_blocks": _i(lo=2),
    "update.accept_fraction": _f(lo=0.0, hi=1.0, hi_open=True),
    "update.ewc_lambda": _f(lo=0.0),
    "update.lora_rank": _i(lo=0, hi=MAX_LORA_RANK),
    "update.peft_mode": S("str", enum=["lora", "dora"]),
    "update.readout": S("str", enum=["inherit", "ridge", "recursive"]),
    "hpo.n_trials": _i(lo=1),
    "hpo.sampler": S("str"),
    "hpo.pruner": S("str"),
    "hpo.workers": _i(lo=1),
    "hpo.storage": S("str", enum=["sqlite", "journal"]),
    "hpo.safety_factor": _f(lo=1.0),
    "hpo.max_resource_retries": _i(lo=0),           # OOM ladder rungs per cell (hpo.OOM_LADDER_STEPS at most)
    "hpo.space": S("hpo_space"),
    "hpo.objective_weights": S("str"),
    "hpo.constraints.max_coverage_err": _f(lo=0.0),
    "hpo.constraints.max_params": _i(lo=0),   # 0 = no parameter limit (the default stays 5 000 000)
    "hpo.constraints.max_vram_bytes": _i(lo=1),
    # The reserved, unused budget keys are listed in ``BUDGET_KEYS_UNUSED``.
    "budget.k_full": _i(lo=1),
    "budget.C_visit": _i(lo=1),
    "budget.bucket_cap": _i(lo=1),
    "budget.cross_bucket_share": _f(lo=0.0, hi=1.0),
    "budget.target_chunk": _i(lo=1),
    "budget.encode_chunk": _i(lo=1),
    "budget.compact_hybrid_context": S("bool"),
    "budget.max_vram_bytes": _i(lo=1),
    "budget.capacity_grid.N": S("list_int", lo=1, nonempty=True),
    "budget.capacity_grid.L": S("list_int", lo=1, nonempty=True),
    "device.name": S("str", enum=["cpu", "cuda", "directml"]),
    "device.force_exit_on_hang": S("bool"),
    # Contract defaults: default = the earlier contract
    "protocol.seal_policy": S("str", enum=["research", "external"]),
    # the seal dates as keys (rmf.policy.SealPolicy.from_config); defaults = the research dates
    "protocol.seal_daily": S("iso"),
    "protocol.seal_intraday": S("iso"),
    "artifact.schema": S("str", enum=["v1", "v2"]),
    "forecast.scope_mode": S("str", enum=["grid", "range"]),
    "panels": S("panels", nonempty=True),
    "split": S("split"),
}

# keys without a default: required only for the commands that use them
COMMAND_REQUIRED: dict[str, tuple[str, ...]] = {
    "import-bars": ("bars.build_cutoff",),
    "build-store": (),
    "train": ("device.name", "label.span_slack_seconds", "panels", "split"),
    "resume": ("device.name",),
    "predict": ("device.name",),
    "evaluate": ("device.name", "label.span_slack_seconds", "panels", "split"),
    "update": ("device.name", "label.span_slack_seconds", "panels", "split"),
    "adapt": ("device.name", "label.span_slack_seconds", "panels", "split"),
    "hpo": ("device.name", "label.span_slack_seconds", "panels", "split", "hpo.space"),
    "register": (),
    "promote": (),
    "ledger-issue": (),
    "ledger-settle": (),
    "ledger-metrics": (),
    "capacity": ("device.name",),
    "inspect": (),
}

_NODE_PREFIXES: set[str] = set()
for _k in SCHEMA:
    _parts = _k.split(".")
    for _n in range(1, len(_parts)):
        _NODE_PREFIXES.add(".".join(_parts[:_n]))


# --------------------------------------------------------------------------- time helper
_ISO_Z_RE = re.compile(r"[Zz]$")
_ISO_WALL_NS_RE = re.compile(r"[.,]([0-9]{7,})(?=[+-])")
_ISO_OFFSET_NS_RE = re.compile(r"([+-])[0-9:]+[.,]([0-9]+)$")


def iso_to_ns(text: str) -> int:
    """tz-aware ISO-8601 string -> int64 UTC nanoseconds (naive strings are rejected)."""
    if not isinstance(text, str):
        raise ConfigError(f"ISO timestamp must be a string, got {type(text).__name__}")
    normalized = _ISO_Z_RE.sub("+00:00", text.strip())          # a trailing UTC designator, either case
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ConfigError(f"bad ISO-8601 timestamp {text!r}: {exc}") from exc
    if dt.tzinfo is None:
        raise ConfigError(f"timestamp must be tz-aware: {text!r}")
    delta = dt - datetime(1970, 1, 1, tzinfo=timezone.utc)
    ns = (delta.days * 86400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1000
    # Python datetime retains six decimal places. Recover the remainder of the
    # wall-clock fraction (before the offset) and of a fractional-second offset.
    wall = _ISO_WALL_NS_RE.search(normalized)
    offset = _ISO_OFFSET_NS_RE.search(normalized)
    if wall:
        ns += int(wall[1][6:9].ljust(3, "0"))
    if offset:
        digits = offset[2]
        # datetime also drops fractions on offsets whose hour/minute/second are all zero.
        retained = 6 if dt.utcoffset() else 0
        remainder = digits[:9].ljust(9, "0")[retained:]
        ns += int(remainder) * (-1 if offset[1] == "+" else 1)
    if not -(1 << 63) < ns < (1 << 63):
        raise ConfigError(f"timestamp is outside the int64 nanosecond range: {text!r}")
    return ns


# --------------------------------------------------------------------------- validators
def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_range(path, v, s: S):
    if s.lo is not None and (v <= s.lo if s.lo_open else v < s.lo):
        raise ConfigError(f"{path}={v!r}: must be {'>' if s.lo_open else '>='} {s.lo}")
    if s.hi is not None and (v >= s.hi if s.hi_open else v > s.hi):
        raise ConfigError(f"{path}={v!r}: must be {'<' if s.hi_open else '<='} {s.hi}")


def _as_int(path, v):
    if isinstance(v, bool):
        raise ConfigError(f"{path}: expected int, got bool")
    if isinstance(v, int):
        return v
    if isinstance(v, float) and math.isfinite(v) and float(v).is_integer():
        return int(v)
    raise ConfigError(f"{path}: expected int, got {v!r}")


def _as_float(path, v):
    if not _is_num(v) or not math.isfinite(v):
        raise ConfigError(f"{path}: expected finite number, got {v!r}")
    return float(v)


def _validate_value(path: str, v: Any, s: S) -> Any:
    k = s.kind
    if k == "int":
        out = _as_int(path, v)
        _check_range(path, out, s)
        return out
    if k == "float":
        out = _as_float(path, v)
        _check_range(path, out, s)
        return out
    if k == "bool":
        if not isinstance(v, bool):
            raise ConfigError(f"{path}: expected bool, got {v!r}")
        return v
    if k == "str":
        if not isinstance(v, str):
            raise ConfigError(f"{path}: expected str, got {v!r}")
        if s.enum is not None and v not in s.enum:
            raise ConfigError(f"{path}={v!r}: must be one of {list(s.enum)}")
        return v
    if k == "iso":
        iso_to_ns(v)
        return v
    if k in ("list_int", "list_float", "list_str"):
        if not isinstance(v, (list, tuple)):
            raise ConfigError(f"{path}: expected list, got {v!r}")
        if s.nonempty and len(v) == 0:
            raise ConfigError(f"{path}: must not be empty")
        if s.length is not None and len(v) != s.length:
            raise ConfigError(f"{path}: expected length {s.length}, got {len(v)}")
        out = []
        for i, x in enumerate(v):
            if k == "list_int":
                y = _as_int(f"{path}[{i}]", x)
                _check_range(f"{path}[{i}]", y, s)
            elif k == "list_float":
                y = _as_float(f"{path}[{i}]", x)
                _check_range(f"{path}[{i}]", y, s)
            else:
                if not isinstance(x, str):
                    raise ConfigError(f"{path}[{i}]: expected str, got {x!r}")
                if s.subset is not None and x not in s.subset:
                    raise ConfigError(f"{path}[{i}]={x!r}: must be one of {list(s.subset)}")
                y = x
            out.append(y)
        return out
    if k == "list_dh":
        if not isinstance(v, (list, tuple)) or (s.nonempty and len(v) == 0):
            raise ConfigError(f"{path}: expected non-empty list of [d, h]")
        out = []
        for i, pair in enumerate(v):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ConfigError(f"{path}[{i}]: expected [d, h], got {pair!r}")
            d = _as_int(f"{path}[{i}][0]", pair[0])
            h = _as_int(f"{path}[{i}][1]", pair[1])
            if d < 0 or h < 1:
                raise ConfigError(f"{path}[{i}]: need d >= 0 and h >= 1, got {pair!r}")
            out.append([d, h])
        return out
    if k == "hpo_space":
        if not isinstance(v, dict):
            raise ConfigError(f"{path}: expected dict")
        for key, spec in v.items():
            if key not in SCHEMA or SCHEMA[key].kind in ("hpo_space", "panels", "split"):
                raise ConfigError(f"{path}.{key}: not a canonical searchable config path")
            if not isinstance(spec, dict):
                raise ConfigError(f"{path}.{key}: expected dict")
            target = SCHEMA[key]
            if "choices" in spec:
                if set(spec) != {"choices"} or not isinstance(spec["choices"], list) or not spec["choices"]:
                    raise ConfigError(f"{path}.{key}: choices spec must be {{choices: [..]}}")
                for i, choice in enumerate(spec["choices"]):         # every choice must be a valid value of the key
                    _validate_value(f"{path}.{key}.choices[{i}]", choice, target)
            else:
                if not {"type", "low", "high"} <= set(spec) or not set(spec) <= {"type", "low", "high", "log"}:
                    raise ConfigError(f"{path}.{key}: need {{type, low, high[, log]}} or {{choices}}")
                if spec["type"] not in ("int", "float"):
                    raise ConfigError(f"{path}.{key}.type must be int|float")
                low = _validate_value(f"{path}.{key}.low", spec["low"], target)     # finite, typed, in the key's range
                high = _validate_value(f"{path}.{key}.high", spec["high"], target)
                if not low < high:
                    raise ConfigError(f"{path}.{key}: need low < high")
                if "log" in spec and not isinstance(spec["log"], bool):
                    raise ConfigError(f"{path}.{key}.log must be bool")
                # type/kind agreement and log > 0 are refused by the HPO runners with their own messages
        return v
    if k == "panels":
        if not isinstance(v, list) or (s.nonempty and not v):
            raise ConfigError(f"{path}: expected non-empty list")
        allowed = {"name", "path", "bar_seconds", "target_streams", "context_streams", "exclude_streams", "sources"}
        names = set()
        for i, p in enumerate(v):
            if not isinstance(p, dict):
                raise ConfigError(f"{path}[{i}]: expected dict")
            extra = set(p) - allowed
            if extra:
                raise ConfigError(f"{path}[{i}]: unknown keys {sorted(extra)}")
            for req in ("name", "path", "bar_seconds"):
                if req not in p:
                    raise ConfigError(f"{path}[{i}]: missing {req}")
            if not isinstance(p["name"], str) or not p["name"] or not isinstance(p["path"], str) or not p["path"]:
                raise ConfigError(f"{path}[{i}]: name/path must be non-empty str")
            if p["name"] in names:
                raise ConfigError(f"{path}[{i}]: duplicate panel name {p['name']!r}")
            names.add(p["name"])
            if not _is_num(p["bar_seconds"]) or not math.isfinite(p["bar_seconds"]) or p["bar_seconds"] <= 0:
                raise ConfigError(f"{path}[{i}].bar_seconds must be finite and > 0")
            for lk in ("target_streams", "context_streams"):
                if p.get(lk) is not None and not (isinstance(p[lk], list) and all(isinstance(x, str) for x in p[lk])):
                    raise ConfigError(f"{path}[{i}].{lk} must be null or list[str]")
            if "exclude_streams" in p and not (
                isinstance(p["exclude_streams"], list) and all(isinstance(x, str) for x in p["exclude_streams"])
            ):
                raise ConfigError(f"{path}[{i}].exclude_streams must be list[str]")
            if "sources" in p:      # data bound by role (the ladder's finer stores of the same instruments)
                src = p["sources"]
                if not isinstance(src, list) or not all(
                        isinstance(e, dict) and set(e) == {"bar_seconds", "path"} and _is_num(e["bar_seconds"])
                        and math.isfinite(e["bar_seconds"]) and e["bar_seconds"] > 0 and isinstance(e["path"], str)
                        and e["path"] for e in src):
                    raise ConfigError(f"{path}[{i}].sources must be a list of {{\"bar_seconds\": > 0, \"path\": str}}")
                if len({float(e["bar_seconds"]) for e in src}) != len(src):
                    raise ConfigError(f"{path}[{i}].sources: one source per bar_seconds")
        return v
    if k == "split":
        if not isinstance(v, dict):
            raise ConfigError(f"{path}: expected dict")
        extra = set(v) - set(SPLIT_KEYS)
        if extra:
            raise ConfigError(f"{path}: unknown keys {sorted(extra)}")
        for req in SPLIT_KEYS[:4]:
            if req not in v:
                raise ConfigError(f"{path}: missing {req}")
        ns = {}
        for key in SPLIT_KEYS:
            val = v.get(key)
            if val is None:
                if key in SPLIT_KEYS[:4]:
                    raise ConfigError(f"{path}.{key}: must not be null")
                continue
            ns[key] = iso_to_ns(val)
        if not (ns["train_start"] < ns["train_end"] <= ns["validation_start"] < ns["validation_end"]):
            raise ConfigError(f"{path}: need train_start < train_end <= validation_start < validation_end")
        ts, te = ns.get("test_start"), ns.get("test_end")
        if (ts is None) != (te is None):
            raise ConfigError(f"{path}: test_start/test_end must both be set or both null")
        if ts is not None and not (ns["validation_end"] <= ts < te):
            raise ConfigError(f"{path}: need validation_end <= test_start < test_end")
        return v
    raise AssertionError(f"unknown kind {k}")  # pragma: no cover


# --------------------------------------------------------------------------- merge / walk
def _flatten(d: Mapping, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dict to dotted paths; schema leaves (even if dict-valued) are not descended."""
    if not isinstance(d, Mapping):
        raise ConfigError(f"{prefix.rstrip('.') or 'config'}: expected an object, got {type(d).__name__}")
    out: dict[str, Any] = {}
    for key, val in d.items():
        path = f"{prefix}{key}"
        if path in SCHEMA:
            out[path] = val
        elif path in _NODE_PREFIXES:
            if not isinstance(val, Mapping):
                raise ConfigError(f"{path}: expected an object")
            out.update(_flatten(val, path + "."))
        else:
            raise ConfigError(f"unknown config key {path!r}")
    return out


def _set_path(d: dict, path: str, value: Any) -> None:
    parts = path.split(".")
    cur = d
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def _get_path(d: dict, path: str, default=None):
    cur = d
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def get(cfg: dict, path: str) -> Any:
    """Return cfg value at dotted ``path``; KeyError when absent."""
    sentinel = object()
    val = _get_path(cfg, path, sentinel)
    if val is sentinel:
        raise KeyError(path)
    return val


def merge(base: dict, override: dict) -> dict:
    """Recursive merge: dicts merge unless the key is a schema leaf (then override replaces)."""
    out = copy.deepcopy(base)
    flat = _flatten(override)
    for path, val in flat.items():
        _set_path(out, path, copy.deepcopy(val))
    return out


_FROZEN_REL_FIT_KEYS = (
    "rel_l2", "rel_hidden_l2",                     # Stage C loading and hidden readout ridge
    "rel_min_group_rows", "rel_min_group_days",    # Stage C market support
    "rel_fit_horizon", "rel_fit_direction_lbfgs",  # Stage C query mask and direction objective
    "rel_gate_blocks", "rel_gate_se_mult", "rel_gate_block_days",
    "rel_gate_schedule", "rel_gate_placebo_days",   # Stage C forward gate settings
    "rel_gate_direction", "rel_selection_guard",   # Stage C direction gate and selection guard
)


def is_joint_xs_rel(config: Mapping) -> bool:
    """Does this configuration select joint family-D XS training?"""
    net, train = config.get("net", {}), config.get("train", {})
    return (isinstance(net, Mapping) and isinstance(train, Mapping)
            and train.get("rel_stage") == "joint" and net.get("family") == "D"
            and net.get("rel") == "xs" and net.get("mode") != "self")


def joint_rel_config_diagnostics(config: Mapping | None) -> dict:
    """Report saved Stage C fit values which a joint XS REL optimizer does not use."""
    if not isinstance(config, Mapping) or not is_joint_xs_rel(config):
        return {}
    train = config["train"]
    inactive = {f"train.{key}": train[key] for key in _FROZEN_REL_FIT_KEYS if key in train}
    return {"inactive_train_options": inactive} if inactive else {}


def parse_override(text: str) -> tuple[str, Any]:
    """``a.b=value`` (value parsed as JSON, falling back to a plain string)."""
    if "=" not in text:
        raise ConfigError(f"override must look like a.b=value, got {text!r}")
    path, raw = text.split("=", 1)
    path = path.strip()
    if path not in SCHEMA:
        raise ConfigError(f"unknown override key {path!r}")
    raw = raw.strip()
    try:
        val = json.loads(raw, parse_constant=_refuse_json_constant)
    except ValueError:                       # JSONDecodeError, or NaN / Infinity
        val = raw
    return path, val


def _refuse_json_constant(name: str):
    raise ValueError(f"non-finite JSON constant {name}")


def apply_flat(cfg: Mapping, items: Mapping[str, Any]) -> dict:
    """Set dotted schema keys on a copy of ``cfg`` directly (no JSON string round trip)."""
    out = copy.deepcopy(dict(cfg))
    for path, val in items.items():
        if path not in SCHEMA:
            raise ConfigError(f"unknown config key {path!r}")
        _set_path(out, path, copy.deepcopy(val))
    return out


def apply_overrides(cfg: dict, overrides: Iterable[str] | None) -> dict:
    out = copy.deepcopy(cfg)
    for text in overrides or ():
        path, val = parse_override(text)
        _set_path(out, path, val)
    return out


_DEFAULTS_SNAPSHOT: dict[str, dict] = {}
_DEFAULTS_LOCK = threading.RLock()


def load_defaults(path: str | Path | None = None, *, reload: bool = False) -> dict:
    """The defaults file as a fresh dict.  Each file is read ONCE per process (first call, keyed by its resolved path)
    and later calls return a copy of that snapshot: ``SCHEMA`` is fixed at import, so a file edited while a long run is
    going (e.g. a new key added by another change) must not reach the configs of that run's later cells.
    ``reload=True`` re-reads the file and replaces the snapshot (tests / deliberate refresh)."""
    p = Path(path) if path is not None else DEFAULTS_PATH
    key = str(p.resolve())
    with _DEFAULTS_LOCK:                     # one read per file, also with concurrent first callers
        if reload or key not in _DEFAULTS_SNAPSHOT:
            with open(p, "r", encoding="utf-8") as fh:
                _DEFAULTS_SNAPSHOT[key] = json.load(fh)
        return copy.deepcopy(_DEFAULTS_SNAPSHOT[key])


def validate_config(cfg: dict, *, command: str | None = None) -> dict:
    """Validate and normalise (integral floats -> int for int keys). Returns a new dict."""
    if command is not None and command not in COMMAND_REQUIRED:
        raise ConfigError(f"unknown command {command!r}")
    flat = _flatten(cfg)
    out: dict = {}
    for path, val in flat.items():
        _set_path(out, path, copy.deepcopy(_validate_value(path, val, SCHEMA[path])))
    if "schema_version" not in flat:
        raise ConfigError("schema_version is required")
    if command is not None:
        missing = [k for k in COMMAND_REQUIRED[command] if k not in flat]
        if missing:
            raise ConfigError(f"command {command!r}: missing required keys {missing}")
    _cross_checks(out, flat)
    return out


def _cross_checks(cfg: dict, flat: dict) -> None:
    def has(*paths):
        return all(p in flat for p in paths)

    g = lambda p: _get_path(cfg, p)  # noqa: E731
    if has("net.external_families") and len(set(g("net.external_families"))) != len(g("net.external_families")):
        raise ConfigError("net.external_families must contain distinct families")
    if has("net.crash_tail_cond_loc", "net.crash_tail") and g("net.crash_tail_cond_loc") and not g("net.crash_tail"):
        raise ConfigError("net.crash_tail_cond_loc requires net.crash_tail")
    # the two window rules of the STATE encoder (pair window >= lookback here, receptive field >= lookback
    # below) bind a network that builds that encoder.  A pooled-head network (net.head_shape="pooled", L19)
    # builds none, so neither applies to it; a conditional-head network -- and a config without the key -- is checked
    # exactly as before.
    no_state_encoder = has("net.head_shape") and g("net.head_shape") == "pooled"
    if not no_state_encoder and has("data.pair_window", "data.lookback") and g("data.pair_window") < g("data.lookback"):
        raise ConfigError("data.pair_window must be >= data.lookback")
    if has("data.horizon_min", "data.horizon_max") and g("data.horizon_min") > g("data.horizon_max"):
        raise ConfigError("data.horizon_min must be <= data.horizon_max")
    if has("train.horizon_support_cap", "train.horizon_loss_power") and g("train.horizon_support_cap") > 0.0 and (
            g("train.horizon_support_cap") < 1.0 or g("train.horizon_loss_power") > 0.0):
        raise ConfigError("train.horizon_support_cap must be 0 (off) or >= 1, and excludes train.horizon_loss_power")
    if has("data.placebo.shift_min_bars", "data.placebo.shift_max_bars") and (
        g("data.placebo.shift_min_bars") > g("data.placebo.shift_max_bars")
    ):
        raise ConfigError("data.placebo.shift_min_bars must be <= shift_max_bars")
    if has("net.d_model", "net.heads") and g("net.d_model") % g("net.heads") != 0:
        raise ConfigError("net.d_model must be divisible by net.heads")
    if flat.get("net.scale_patch_size"):
        size = g("net.scale_patch_size")
        required = {"net.family": "D", "net.head_shape": "hybrid", "net.scale_encoder": "transformer"}
        if (size < 2 or any(has(k) and g(k) != v for k, v in required.items()) or
                has("data.lookback") and size > g("data.lookback")):
            raise ConfigError("net.scale_patch_size needs 2..lookback and a family-D hybrid transformer")
    if flat.get("net.dir_window_reversal") and (has("net.loc_own") and not g("net.loc_own") or
                                                has("net.head_scale") and g("net.head_scale") != "unit"):
        # a partial config is checked only on the keys it carries (as every rule here); NetConfig checks the merged one
        raise ConfigError("net.dir_window_reversal needs net.loc_own=true and a unit-scale head")
    if flat.get("net.long_scale_recovery") and (
            has("net.family") and g("net.family") != "D" or
            has("net.head_shape") and g("net.head_shape") != "hybrid" or
            has("feature.extra_scale_features") and not g("feature.extra_scale_features")):
        raise ConfigError("net.long_scale_recovery needs a family-D hybrid head and extra scale features")
    if flat.get("net.variance_persistence") and (
            has("net.family") and g("net.family") != "D" or
            has("net.head_shape") and g("net.head_shape") != "hybrid" or
            has("feature.extra_scale_features") and not g("feature.extra_scale_features")):
        raise ConfigError("net.variance_persistence needs a family-D hybrid head and extra scale features")
    if flat.get("net.path_signature_scale"):
        if (has("net.family") and g("net.family") != "D" or
                has("net.head_shape") and g("net.head_shape") != "hybrid" or
                has("data.lookback") and g("data.lookback") < 60):
            raise ConfigError("net.path_signature_scale needs a family-D hybrid head and at least 60 target bars")
    if has("net.tailguard") and g("net.tailguard"):
        # an asymmetric head (net.head_symmetric=false) is allowed with the tail guard
        required = {"net.family": "D", "net.head_shape": "hybrid", "net.head_scale": "unit",
                    "net.loc_mode": "structured"}
        if any(has(k) and g(k) != v for k, v in required.items()):
            raise ConfigError("net.tailguard=true requires a structured unit-scale family-D hybrid head")
    if (has("train.loss_horizon_diagnostics") and g("train.loss_horizon_diagnostics") and
            not (has("train.loss_diagnostics") and g("train.loss_diagnostics"))):
        raise ConfigError("train.loss_horizon_diagnostics requires train.loss_diagnostics=true")
    if has("train.w_nll", "train.w_crps") and g("train.w_nll") + g("train.w_crps") <= 0:
        raise ConfigError("train.w_nll + train.w_crps must be > 0")
    if (flat.get("calibration.issued_flat_pit") and flat.get("calibration.flat_residual")
            and (flat.get("calibration.method") == "conformal_quantile"
                 or "conformal_quantile" in flat.get("calibration.candidates", ()))
            and any(flat.get("calibration." + k) for k in ("flat_local", "flat_delayed", "preserve_zero_prob"))):
        raise ConfigError("calibration.flat_residual is incompatible with flat_local, flat_delayed or preserve_zero_prob")
    if (flat.get("calibration.pit_support_horizons") and has("calibration.support_shrink")
            and g("calibration.support_shrink") <= 0):
        raise ConfigError("calibration.pit_support_horizons requires positive calibration.support_shrink")
    for weight, limit in (("train.w_cost_brier", 5000), ("train.w_grpo_dir", 10000)):
        if flat.get(weight, 0.) > 0. and flat.get("train.cost_bps", 0.) >= limit:
            raise ConfigError(f"train.cost_bps must be < {limit} with {weight} > 0")
    if has("calibration.bounds"):
        lo, hi = g("calibration.bounds")
        if not (0 < lo < hi):
            raise ConfigError("calibration.bounds must satisfy 0 < lo < hi")
    if has("calibration.stack_mult_bounds"):
        lo, hi = g("calibration.stack_mult_bounds")
        if not (0 < lo <= 1.0 <= hi):
            raise ConfigError("calibration.stack_mult_bounds must satisfy 0 < lo <= 1 <= hi")
    if has("calibration.conformal_blocks", "calibration.conformal_fit_fraction"):
        nb = g("calibration.conformal_blocks")
        if not (1 <= round(g("calibration.conformal_fit_fraction") * nb) <= nb - 1):
            raise ConfigError("calibration.conformal_fit_fraction * conformal_blocks must round to between 1 and blocks-1 "
                              "(both a fit part and a check part are required)")
    if not no_state_encoder and has("net.encoder") and g("net.encoder") == "patch":
        # PatchEncoder reads the whole window through its learned position table.
        patch_len = g("net.patch_len") if has("net.patch_len") else 8
        windows = ["data.lookback"]
        if (has("net.mode") and g("net.mode") != "self"
                and (not has("net.context_fusion") or g("net.context_fusion") or g("net.mode") == "pooled")):
            windows.append("data.context_lookback")
        for key in windows:
            if has(key) and g(key) > 512 * patch_len:
                raise ConfigError(f"{key} exceeds 512 patches at net.patch_len={patch_len}")
    elif not no_state_encoder and has("net.tcn_kernel", "net.tcn_dilations", "data.lookback"):
        layers = g("net.layers") if has("net.layers") else 2
        rf = 1 + layers * (g("net.tcn_kernel") - 1) * sum(g("net.tcn_dilations"))
        if rf < g("data.lookback"):
            raise ConfigError(f"TCN receptive field {rf} < data.lookback {g('data.lookback')}")
    # ... and the window rule of the SCALE encoder (L34) binds the network that builds one: its "tcn" kind reads
    # the last ``1 + depth * (kernel - 1) * sum(dilations)`` bars (the other kinds read the whole window).  It is what
    # ``Net`` refuses at construction, stated here before any data is read.
    if has("net.scale_encoder", "net.scale_encoder_depth", "net.tcn_dilations", "data.lookback") and (
            g("net.scale_encoder") in ("tcn", "moderntcn")):
        kernel = g("net.scale_encoder_kernel") if has("net.scale_encoder_kernel") else SCALE_ENCODER_KERNEL
        rf = 1 + g("net.scale_encoder_depth") * (kernel - 1) * sum(g("net.tcn_dilations"))
        if rf < g("data.lookback"):
            raise ConfigError(f"scale encoder (tcn) receptive field {rf} < data.lookback {g('data.lookback')} (raise "
                              "net.scale_encoder_depth, lengthen net.tcn_dilations or use another net.scale_encoder)")
    if has("net.scale_pool_stats") and "mean" not in g("net.scale_pool_stats"):
        raise ConfigError("net.scale_pool_stats must contain 'mean' (the base m_sigma column)")
    if has("net.cross_channel", "net.family") and g("net.cross_channel") and g("net.family") not in ("B", "D"):
        raise ConfigError("net.cross_channel needs net.family in {B, D}")
    if has("net.context_fusion", "net.cross_channel") and not g("net.context_fusion") and not g("net.cross_channel"):
        raise ConfigError("net.context_fusion=false needs net.cross_channel=true")
    if has("net.head_scale", "net.loc_mode") and g("net.head_scale") == "unit" and g("net.loc_mode") != "structured":
        raise ConfigError("net.head_scale=unit needs net.loc_mode=structured")
    if has("net.loc_mode", "train.loc_l2") and g("net.loc_mode") == "structured" and g("train.loc_l2") > 0:
        raise ConfigError("train.loc_l2 > 0 is refused with net.loc_mode=structured: the mixture mean is then only the "
                          "drift (and the cross shift), which the penalty would shrink")
    if has("net.scale_skip", "net.family") and g("net.scale_skip") != "none" and g("net.family") != "D":
        raise ConfigError("net.scale_skip=termstruct needs net.family=D (it is a path of the scale branch)")
    if has("feature.slot_season", "net.family") and g("feature.slot_season") and g("net.family") != "D":
        raise ConfigError("feature.slot_season=true needs net.family=D (L29: the factor is a term of the scale "
                          "branch; another family would drop it silently)")
    # the pooled head is the structured, unit-variance head without its state input
    pooled = has("net.head_shape") and g("net.head_shape") == "pooled"
    pooled_shape = has("net.head_shape") and g("net.head_shape") in ("pooled", "hybrid")
    if pooled_shape and has("net.family") and g("net.family") != "D":
        raise ConfigError("net.head_shape=pooled or hybrid needs net.family=D")
    if pooled_shape and has("net.loc_mode", "net.head_scale") and (
        g("net.loc_mode") != "structured" or g("net.head_scale") != "unit"
    ):
        raise ConfigError("net.head_shape=pooled or hybrid needs net.loc_mode=structured and net.head_scale=unit")
    if pooled and has("train.gate_l1") and g("train.gate_l1") > 0:
        raise ConfigError("train.gate_l1 > 0 is refused with net.head_shape=pooled: the network has no fusion block, so "
                          "there is no context gate to penalise")
    # without the scale MLP its optional inputs would be dropped silently -- refused instead
    no_mlp = has("net.scale_mlp") and not g("net.scale_mlp")
    if no_mlp and has("net.scale_skip") and g("net.scale_skip") == "none":
        raise ConfigError("net.scale_mlp=false needs net.scale_skip=termstruct (the explicit skip is then the whole scale path)")
    if no_mlp and has("net.cross_channel") and g("net.cross_channel"):
        raise ConfigError("net.scale_mlp=false is refused with net.cross_channel=true: the channel's shock summaries are "
                          "inputs of the scale MLP and would be dropped silently")
    if no_mlp and has("net.scale_pool_stats") and list(g("net.scale_pool_stats")) != ["mean"]:
        raise ConfigError("net.scale_mlp=false is refused with net.scale_pool_stats other than ['mean']: the pool "
                          "statistics are inputs of the scale MLP and would be dropped silently")
    if no_mlp and has("net.scale_hidden", "net.scale_layers") and (
        g("net.scale_hidden") != HASH_NEUTRAL_DEFAULTS["net.scale_hidden"]
        or g("net.scale_layers") != HASH_NEUTRAL_DEFAULTS["net.scale_layers"]
    ):
        raise ConfigError("net.scale_mlp=false is refused with non-default net.scale_hidden / net.scale_layers (they size "
                          "an MLP that does not exist)")
    # L37: the two keys of the scale MLP added with the network sizing
    if no_mlp and ((has("net.scale_dropout") and g("net.scale_dropout") > 0)
                   or (has("net.scale_hidden_splits") and len(g("net.scale_hidden_splits")) > 0)):
        raise ConfigError("net.scale_mlp=false is refused with net.scale_dropout > 0 / net.scale_hidden_splits (they "
                          "belong to an MLP that does not exist)")
    if has("net.scale_hidden_splits", "net.scale_hidden"):
        sp = list(g("net.scale_hidden_splits"))
        if sp != sorted(set(sp)) or (sp and sp[-1] >= g("net.scale_hidden")):
            raise ConfigError(f"net.scale_hidden_splits must be strictly increasing widths below net.scale_hidden "
                              f"({g('net.scale_hidden')}), got {sp}")
    # both act on the structured location
    if has("net.drift_mode", "net.loc_mode") and g("net.drift_mode") == "zero" and g("net.loc_mode") != "structured":
        raise ConfigError("net.drift_mode=zero needs net.loc_mode=structured (the free head has no drift term to remove)")
    rel_signals = has("net.loc_signals") and g("net.loc_signals") in ("relative", "relative_v2", "relative_v3_beta")
    if rel_signals and has("net.loc_mode") and g("net.loc_mode") != "structured":
        raise ConfigError("net.loc_signals=relative needs net.loc_mode=structured (the signals are an explicit term of the "
                          "structured location)")
    if rel_signals and has("data.pair_window") and g("data.pair_window") < LOC_SIGNALS_MIN_PAIR_WINDOW:
        raise ConfigError(f"net.loc_signals=relative needs data.pair_window >= {LOC_SIGNALS_MIN_PAIR_WINDOW} (the 1 / 5 / 21 "
                          "bar return windows are read from the pair series; the 63-bar window is active from 63)")
    if has("net.shape_state", "net.head_shape") and g("net.shape_state") and not pooled_shape:
        raise ConfigError("net.shape_state=true needs net.head_shape=pooled or hybrid (L32)")
    if flat.get("net.shape_horizon_mode") == "contrast" and (
            (has("net.head_shape") and g("net.head_shape") != "hybrid")
            or (has("net.head_symmetric") and not g("net.head_symmetric"))):
        raise ConfigError("net.shape_horizon_mode=contrast needs a symmetric hybrid head")
    if float(flat.get("net.hybrid_shape_bound", 0.0)) > 0.0 and has("net.head_shape") and g("net.head_shape") != "hybrid":
        raise ConfigError("net.hybrid_shape_bound > 0 needs net.head_shape=hybrid")
    if flat.get("net.dir_impulse") and not (flat.get("net.loc_own") and flat.get("net.head_scale") == "unit"):
        raise ConfigError("net.dir_impulse needs net.loc_own=true and a unit-scale head")
    if float(flat.get("net.loc_own_bound", 0.0)) > 0.0 and not flat.get("net.loc_own"):
        raise ConfigError("net.loc_own_bound > 0 needs net.loc_own=true")
    if float(flat.get("net.loc_signals_bound", 0.0)) > 0.0 and flat.get("net.loc_signals", "none") == "none":
        raise ConfigError("net.loc_signals_bound > 0 needs net.loc_signals != 'none'")
    if flat.get("net.hybrid_loc") and has("net.head_shape") and g("net.head_shape") != "hybrid":
        raise ConfigError("net.hybrid_loc=true needs net.head_shape=hybrid")
    if float(flat.get("net.hybrid_loc_bound", 0.0)) > 0.0 and not flat.get("net.hybrid_loc"):
        raise ConfigError("net.hybrid_loc_bound > 0 needs net.hybrid_loc=true")
    if flat.get("net.cross_loc_mass_floor") and (
            not flat.get("net.cross_channel")
            or (has("net.head_shape") and g("net.head_shape") != "hybrid")
            or (has("net.mode") and g("net.mode") not in ("relational", "placebo"))):
        raise ConfigError("net.cross_loc_mass_floor=true needs net.cross_channel=true, net.head_shape='hybrid' "
                          "and net.mode='relational' or 'placebo'")
    if float(flat.get("net.cross_loc_bound", 0.0)) > 0.0 and not flat.get("net.cross_channel"):
        raise ConfigError("net.cross_loc_bound > 0 needs net.cross_channel=true")
    if has("net.scale_class", "net.family") and g("net.scale_class") and g("net.family") != "D":
        raise ConfigError("net.scale_class=true needs net.family=D (it is a term of the scale branch)")
    if has("net.head_symmetric") and g("net.head_symmetric") and (
            (has("net.loc_mode") and g("net.loc_mode") != "structured") or (has("net.mixture_k") and g("net.mixture_k") % 2)):
        raise ConfigError("net.head_symmetric=true needs net.loc_mode=structured and an even net.mixture_k")
    if has("net.loc_own", "net.loc_mode") and g("net.loc_own") and g("net.loc_mode") != "structured":
        raise ConfigError("net.loc_own=true needs net.loc_mode=structured (the signal is an explicit term of the structured "
                          "location)")
    if has("net.loc_own", "data.pair_window") and g("net.loc_own") and g("data.pair_window") < LOC_SIGNALS_MIN_PAIR_WINDOW:
        raise ConfigError(f"net.loc_own=true needs data.pair_window >= {LOC_SIGNALS_MIN_PAIR_WINDOW} (the own return windows "
                          "are read from the target's pair series)")
    if has("net.loc_own_obs", "net.loc_own") and g("net.loc_own_obs") and not g("net.loc_own"):
        raise ConfigError("net.loc_own_obs=true needs net.loc_own=true (it is a term of the L25 own-return shift)")
    # the funding shift reads the funding columns of the target's query scalars
    if has("net.loc_funding", "net.loc_mode") and g("net.loc_funding") and g("net.loc_mode") != "structured":
        raise ConfigError("net.loc_funding=true needs net.loc_mode=structured (the signal is an explicit term of the "
                          "structured location)")
    if has("net.loc_funding", "feature.funding_table") and g("net.loc_funding") and not g("feature.funding_table"):
        raise ConfigError("net.loc_funding=true needs feature.funding_table (the funding columns of the query scalars)")
    # the memory-scale lists hold any number >= 1 of distinct half-lives while their element is on (one
    # column per entry); with the element off the list is not read and only the default length is accepted, as before
    for path, on, switch in (
            ("feature.har_halflife_days", has("feature.calendar_har") and bool(g("feature.calendar_har")),
             "feature.calendar_har=true"),
            ("feature.rv_halflife_bars", has("feature.rv_store") and bool(g("feature.rv_store")), "feature.rv_store")):
        if not has(path):
            continue
        vals = g(path)
        if len(set(vals)) != len(vals):
            raise ConfigError(f"{path} must hold distinct half-lives: every entry is one column of the state, a repeated "
                              f"rung would be a duplicate column (got {vals})")
        if not on and len(vals) != SCALE_LIST_DEFAULT_LENGTH:
            raise ConfigError(f"{path}: expected length {SCALE_LIST_DEFAULT_LENGTH}, got {len(vals)} (a list of another "
                              f"length needs {switch}: with the element off the list is not read)")
    # every half-life of the term-structure basis is one member (column) of every explicit term
    if has("net.termstruct_halflives") and (
            len(set(g("net.termstruct_halflives"))) != len(g("net.termstruct_halflives"))):
        raise ConfigError("net.termstruct_halflives must hold distinct half-lives (a repeated member is a duplicate column)")
    if (flat.get("net.query_basis") == "termstruct_ortho"
            and len(flat.get("net.termstruct_halflives", ())) > TERMSTRUCT_ORTHO_MAX_HALFLIVES):
        raise ConfigError(f"net.query_basis=termstruct_ortho supports at most {TERMSTRUCT_ORTHO_MAX_HALFLIVES} "
                          "net.termstruct_halflives on its reference grid")
    # every rung of the ladder is one query-scalar column (the order given is the column order)
    if has("feature.ladder_halflife_seconds") and (
            len(set(g("feature.ladder_halflife_seconds"))) != len(g("feature.ladder_halflife_seconds"))):
        raise ConfigError("feature.ladder_halflife_seconds must hold distinct half-lives")
    # (L22 is a context path of the relational / placebo modes, so there the pooled head may run without the scale MLP)
    rel_path = rel_signals and has("net.mode") and g("net.mode") in ("relational", "placebo")
    # Relational features (L33): the relational term is a context path of every mode but 'self'
    rel_xs = has("net.rel") and g("net.rel") == "xs"
    rel_path = rel_path or (rel_xs and has("net.mode") and g("net.mode") != "self")
    if rel_xs and has("net.family") and g("net.family") != "D":
        raise ConfigError("net.rel=xs needs net.family=D (the relational term is a term of the scale branch)")
    if has("data.xs_target_peers_only") and g("data.xs_target_peers_only") and not (
        has("data.xs_stats") and g("data.xs_stats")
    ):
        raise ConfigError("data.xs_target_peers_only=true requires data.xs_stats=true")
    if rel_xs and not (has("data.xs_stats") and g("data.xs_stats")):
        raise ConfigError("net.rel=xs needs data.xs_stats=true (the batch keys xs_stat / xs_n)")
    if has("net.rel_stats") and len(set(g("net.rel_stats"))) != len(g("net.rel_stats")):
        raise ConfigError("net.rel_stats must hold distinct statistic names")
    if has("net.rel_stats") and (rel_xs or (has("data.xs_stats") and g("data.xs_stats"))):
        stats = g("net.rel_stats")           # the sources of rmf.xs (xs.check_feature_config): refused, never a silent zero
        if "gk" in stats and has("feature.extra_scale_features") and not g("feature.extra_scale_features"):
            raise ConfigError("net.rel_stats: 'gk' needs feature.extra_scale_features=true (f11 = gk_ratio)")
        if "har1" in stats and has("feature.calendar_har") and not g("feature.calendar_har"):
            raise ConfigError("net.rel_stats: 'har1' needs feature.calendar_har=true (the L24 HAR state)")
        for name, idx in (("har_mid", 1), ("har_slow", 2)):
            if name in stats and has("feature.calendar_har") and not g("feature.calendar_har"):
                raise ConfigError(f"net.rel_stats: {name!r} needs feature.calendar_har=true")
            if name in stats and has("feature.har_halflife_days") and len(g("feature.har_halflife_days")) <= idx:
                raise ConfigError(f"net.rel_stats: {name!r} requires at least {idx + 1} HAR rungs")
        if "har1" in stats and has("feature.har_halflife_days") and float(g("feature.har_halflife_days")[0]) != 1.0:
            raise ConfigError("net.rel_stats: 'har1' is the 1-day rung: feature.har_halflife_days[0] must be 1.0")
    # scale encoder (L34): a term of the scale branch; the shape output is a term of the
    # pooled head
    enc = has("net.scale_encoder") and g("net.scale_encoder") != "none"
    if enc and has("net.family") and g("net.family") != "D":
        raise ConfigError("net.scale_encoder needs net.family=D (its term is a term of the scale branch)")
    if flat.get("calibration.fit_stride", 1) != 1 and flat.get("calibration.fit_rows") != "dense":
        raise ConfigError("calibration.fit_stride > 1 requires calibration.fit_rows=dense")
    if has("net.scale_encoder_shape") and g("net.scale_encoder_shape"):
        if not enc:
            raise ConfigError("net.scale_encoder_shape=true needs a net.scale_encoder other than 'none'")
    if has("net.scale_encoder_loc") and g("net.scale_encoder_loc") and not enc:
        raise ConfigError("net.scale_encoder_loc=true needs a net.scale_encoder other than 'none'")
    if has("net.scale_encoder_dir_feats") and g("net.scale_encoder_dir_feats") and not enc:
        raise ConfigError("net.scale_encoder_dir_feats=true needs a net.scale_encoder other than 'none'")
    if flat.get("net.scale_encoder_alibi") and (not enc or g("net.scale_encoder") != "transformer"):
        raise ConfigError("net.scale_encoder_alibi=true needs net.scale_encoder='transformer'")
    if flat.get("net.scale_encoder_rough_vol") and not enc:
        raise ConfigError("net.scale_encoder_rough_vol=true needs a net.scale_encoder other than 'none'")
    if float(flat.get("train.nll_soft_cap", 0.0)) > 0.0 and float(flat.get("train.nll_tail_tau", 2.0)) <= 0.5:
        raise ConfigError("train.nll_tail_tau must be > 0.5 when train.nll_soft_cap > 0: "
                          "the extreme-residual log-scale derivative 1 - 2*tau must be negative")
    if float(flat.get("train.joint_rel_l2", 0.0)) > 0.0 and not is_joint_xs_rel(cfg):
        raise ConfigError("train.joint_rel_l2 > 0 needs a joint XS REL configuration (train.rel_stage='joint', net.rel='xs')")
    # network sizing (L34 keys): what the built encoder would refuse is refused here, before any data is
    # read.  A key of a kind that is not selected is not read (it is inactive, like width / depth with "none")
    if enc and g("net.scale_encoder") == "transformer" and has("net.scale_encoder_width", "net.scale_encoder_heads") and (
            g("net.scale_encoder_width") % g("net.scale_encoder_heads") != 0):
        raise ConfigError(f"net.scale_encoder=transformer needs net.scale_encoder_width ({g('net.scale_encoder_width')}) "
                          f"divisible by net.scale_encoder_heads ({g('net.scale_encoder_heads')})")
    if enc and has("net.scale_encoder_drop_path", "net.scale_encoder_depth") and g("net.scale_encoder_drop_path") > 0 and (
            g("net.scale_encoder") in SCALE_ENCODER_DEPTH1_NO_RESIDUAL and g("net.scale_encoder_depth") == 1):
        raise ConfigError(f"net.scale_encoder_drop_path > 0 is refused for net.scale_encoder={g('net.scale_encoder')!r} "
                          "with net.scale_encoder_depth=1: there is no residual branch to drop")
    if has("net.scale_encoder_pool_scales") and (
            len(set(g("net.scale_encoder_pool_scales"))) != len(g("net.scale_encoder_pool_scales"))):
        raise ConfigError("net.scale_encoder_pool_scales must hold distinct window lengths")
    # L36: the relational block with a hidden dimension is a second term of the relational block (L33)
    if has("train.rel_fit_horizon") and g("train.rel_fit_horizon") > 0:
        if not rel_xs or not (has("train.rel_forward_gate") and g("train.rel_forward_gate")):
            raise ConfigError("train.rel_fit_horizon needs REL xs and a forward gate")
        if not (has("train.rel_selection_guard") and g("train.rel_selection_guard") != "off"):
            raise ConfigError("train.rel_fit_horizon needs a non-off selection guard")
    if has("train.rel_gate_schedule") and g("train.rel_gate_schedule") == "coverage":
        if not (rel_xs and flat.get("train.rel_stage") == "frozen_base"
                and flat.get("train.rel_forward_gate") and flat.get("train.rel_gate_holdout", 0) == 0):
            raise ConfigError("train.rel_gate_schedule=coverage requires a frozen-base REL forward gate without holdout")
        if flat.get("train.rel_gate_blocks", 3) < 3:
            raise ConfigError("train.rel_gate_schedule=coverage requires rel_gate_blocks>=3")
        if flat.get("train.rel_selection_guard", "off") == "off":
            raise ConfigError("train.rel_gate_schedule=coverage requires rel_selection_guard=no_worse or improve")
    if has("train.rel_gate_direction") and g("train.rel_gate_direction") != "off":
        if not (rel_xs and has("net.rel_loc") and g("net.rel_loc")):
            raise ConfigError("train.rel_gate_direction requires net.rel=xs and net.rel_loc=true")
        if not (has("train.rel_forward_gate") and g("train.rel_forward_gate")):
            raise ConfigError("train.rel_gate_direction needs train.rel_forward_gate=true")
    if has("train.rel_selection_guard") and g("train.rel_selection_guard") != "off":
        if not (rel_xs and has("train.rel_forward_gate") and g("train.rel_forward_gate")):
            raise ConfigError("train.rel_selection_guard needs net.rel=xs and train.rel_forward_gate=true")
    if flat.get("train.rel_gate_placebo_days", 0) > 0 and not (
            rel_xs and flat.get("train.rel_stage") == "frozen_base"
            and flat.get("train.rel_forward_gate") and flat.get("train.rel_gate_holdout", 0) > 0):
        raise ConfigError("train.rel_gate_placebo_days needs a frozen-base REL holdout gate")
    if has("net.rel_loc_shared_bound") and g("net.rel_loc_shared_bound") and not (has("net.rel_loc") and g("net.rel_loc")):
        raise ConfigError("net.rel_loc_shared_bound=true needs net.rel_loc=true")
    if has("train.xs_peer_dropout") and float(g("train.xs_peer_dropout")) > 0.0 and not (has("data.xs_stats") and g("data.xs_stats")):
        raise ConfigError("train.xs_peer_dropout > 0 needs data.xs_stats=true (the relational block's peer summaries)")
    if has("net.rel_loc_own") and g("net.rel_loc_own") and not (has("net.rel_loc") and g("net.rel_loc")):
        raise ConfigError("net.rel_loc_own=true requires net.rel_loc=true")
    if has("net.rel_loc") and g("net.rel_loc") and not rel_xs:
        raise ConfigError("net.rel_loc=true requires net.rel=xs and data.xs_stats=true")
    if has("net.rel_loc") and g("net.rel_loc") and has("net.loc_mode") and g("net.loc_mode") != "structured":
        raise ConfigError("net.rel_loc=true requires net.loc_mode=structured")
    if has("net.rel_hidden") and g("net.rel_hidden") > 0 and not rel_xs:
        raise ConfigError("net.rel_hidden > 0 needs net.rel=xs (the block is a term of the relational block, next to the "
                          "linear loading)")
    if no_mlp and pooled and has("net.mode") and g("net.mode") != "self" and not rel_path:
        raise ConfigError("net.head_shape=pooled with net.scale_mlp=false has no context path (the head reads the query "
                          "only, the scale path the target's last bar only): net.mode must be 'self'")
    # Joint XS REL with Stage C gate options is refused by the trainer for NEW fits only (TrainingError naming every
    # option); legacy joint checkpoints and the versioned core profiles carry them, so the schema admits them.
    if has("feature.vol_fast_halflife", "feature.vol_slow_halflife") and (
            g("feature.vol_fast_halflife") >= g("feature.vol_slow_halflife")):
        raise ConfigError("feature.vol_fast_halflife must be < feature.vol_slow_halflife")
    for uniq_path in ("data.delays", "net.scale_pool_stats", "calibration.coverage_levels",
                      "calibration.pit_support_horizons"):
        if has(uniq_path) and len(set(g(uniq_path))) != len(g(uniq_path)):
            raise ConfigError(f"{uniq_path} must hold distinct entries")
    if has("data.horizon_sampling", "data.eval_dh", "data.delays", "data.horizon_min", "data.horizon_max") and (
        g("data.horizon_sampling") == "grid_mix"
    ):
        bad = [c for c in g("data.eval_dh") if c[0] not in g("data.delays")
               or not (g("data.horizon_min") <= c[1] <= g("data.horizon_max"))]
        if bad:
            raise ConfigError(f"data.horizon_sampling=grid_mix: data.eval_dh cells {bad} lie outside the training range "
                              "(data.delays x [data.horizon_min, data.horizon_max])")
    # a rotating phase needs a stride to rotate (the training stride: train.row_stride when
    # set, else data.row_stride)
    if has("train.anchor_phase", "train.row_stride", "data.row_stride") and g("train.anchor_phase") in ("rotate", "rotate_sync") and (
        (g("train.row_stride") or g("data.row_stride")) == 1
    ):
        raise ConfigError("train.anchor_phase=rotate/rotate_sync needs a training stride > 1 (train.row_stride, or data.row_stride when "
                          "train.row_stride is 0): with stride 1 every bar is already an anchor in every epoch")
    if flat.get("train.anchor_cap_mode", "hash") != "hash" and flat.get("train.anchor_max_rows", 0) <= 0:
        raise ConfigError("train.anchor_cap_mode requires positive train.anchor_max_rows")
    if flat.get("train.anchor_max_rows", 0) > 0:
        phase = flat.get("train.anchor_phase", "fixed")
        if phase == "rotate":
            raise ConfigError("train.anchor_max_rows requires fixed or rotate_sync anchor phase")
        if phase == "rotate_sync" and flat.get("train.anchor_cap_mode", "hash") != "hash":
            raise ConfigError("capped rotate_sync requires the default train.anchor_cap_mode")
        if flat.get("net.family") == "A" or (flat.get("net.rel") == "xs" and
                flat.get("train.rel_stage") == "frozen_base"):
            raise ConfigError("train.anchor_max_rows applies to native neural training, not reference A or frozen REL")
    # Range: the trained range is a field of the v2 artifact header
    if has("forecast.scope_mode") and g("forecast.scope_mode") == "range" and (
            not has("artifact.schema") or g("artifact.schema") != "v2"):
        raise ConfigError("forecast.scope_mode=range needs artifact.schema=v2 (scope.dh_range is a field of the v2 artifact)")
    if has("hpo.storage", "hpo.workers") and g("hpo.storage") == "sqlite" and g("hpo.workers") != 1:
        raise ConfigError("hpo.storage='sqlite' requires hpo.workers=1")
    if has("train.w_sqf", "net.sqf_knots") and g("train.w_sqf") > 0.0 and g("net.sqf_knots") == 0:
        raise ConfigError("train.w_sqf > 0 needs net.sqf_knots >= 3 (there is no spline layer to score)")
    if has("train.w_rank", "train.rank_batch_repair", "train.temporal_batches") and g("train.w_rank") > 0.0 and not (
            g("train.rank_batch_repair") or g("train.temporal_batches")) and not (
            has("train.anchor_phase") and g("train.anchor_phase") == "rotate_sync"):
        # rotate_sync anchors every target on one shared phase, so same-as-of cohorts reach the batches (the 4h
        # report-v2 default scores ~1300 rank pairs an epoch); the warning was a false alarm there.
        import warnings
        warnings.warn("train.w_rank > 0 without train.rank_batch_repair or train.temporal_batches: shuffled batches "
                      "rarely hold two rows of one (as-of, calendar) cohort, the rank loss is mostly 0", stacklevel=2)
    if has("net.sqf_knots") and g("net.sqf_knots") in (1, 2):
        raise ConfigError("net.sqf_knots must be 0 (off) or >= 3 (the spline needs interior knots)")
    if has("data.eval_dh", "data.horizon_max"):
        pass  # eval grid may exceed the training horizon range only deliberately; not an error


# Keys added after the first campaign runs (family D).  At their default value they are left
# out of the hash, so a configuration that cannot differ from the earlier contract keeps its earlier hash (checkpoints
# of finished/in-flight runs stay resumable and their ids stable); any non-default value enters the hash.
HASH_NEUTRAL_DEFAULTS: dict[str, Any] = {
    "hpo.max_resource_retries": 4,
    # read by the trainer, absent from defaults.json: neutral so a defaults file that gains it moves no hash
    "budget.compact_hybrid_context": False,
    "feature.vol_estimator": "close",
    "feature.k_yz": 0.34,
    "feature.extra_scale_features": False,
    "net.sigma_term_clip": 1.0,
    # keys: same rule, the defaults are the pilot contract
    "feature.seasonality": False,
    "data.fresh_pairs": False,
    "data.anchor_mode": "target_close",
    "data.event_anchor_max": 2,
    "net.scale_hidden": 32,
    "net.scale_layers": 2,
    "net.scale_har_skip": False,
    "net.scale_pool_stats": ["mean"],
    "net.context_dropout": 0.0,
    "net.slot_season_init": 0.0,
    "net.slot_season_init_short": 0.0,
    "net.pair_min_obs": 20,
    "net.cross_channel": False,
    "net.cross_dim": 32,
    "net.context_fusion": True,
    "net.loc_mode": "free",
    "net.head_scale": "free",
    # Same rule
    "net.scale_skip": "none",
    "net.query_basis": "fourier",
    # Same rule
    "net.head_shape": "conditional",
    "net.scale_mlp": True,
    # Same rule
    "net.drift_mode": "free",
    "net.loc_signals": "none",
    "data.horizon_sampling": "loguniform",
    "data.xs_target_peers_only": False,
    "data.xs_peer_universe": [],
    "train.ema_decay": 0.0,
    "train.gate_l1": 0.0,
    "train.row_stride": 0,
    "train.loc_l2": 0.0,
    # Same rule (training-anchor de-duplication and rotating stride phase)
    "train.dedupe_bars": False,
    "train.anchor_phase": "fixed",
    # Training options: same rule (dense selection, step checkpoints, parameter groups,
    # anchoring, staged fit; update gate / trainable set / parent anchor)
    "train.selection_stride": 0,
    "train.selection_max_rows": 0,
    "train.anchor_max_rows": 0,
    "train.anchor_cap_mode": "hash",
    "train.selection_weights": "best_of",
    "train.ckpt_every_steps": 0,
    "train.param_groups": "single",
    "train.anchor_l2": 0.0,
    "train.stage_a_epochs": 0,
    "train.stage_a_lr": 0.0,
    "train.fusion_output_init": "zero",
    "update.gate": "strict",
    "update.gate_se_mult": 2.0,
    "update.forget_tol_se": 2.0,
    "update.gate_block_days": 0,
    "update.trainable": "all",
    "update.anchor_l2": 0.0,
    # Model growth: same rule (growth of a trained model, wider trained range)
    "update.grow": False,
    "update.grow_trainable": "all",
    "update.extend_range": False,
    # Same rule (calendar-time HAR scale state; own-return location shift)
    "feature.calendar_har": False,
    "feature.har_halflife_days": [1.0, 7.0, 30.0],
    "net.loc_own": False,
    "net.head_symmetric": False,
    "net.scale_class": False,
    "net.shape_state": False,
    "net.shape_horizon_mode": "off",
    "net.hybrid_loc": False,
    # Same rule (intraday realised-variance state of a daily model)
    "feature.rv_store": "",
    "feature.rv_halflife_bars": [1.0, 5.0, 22.0],
    # Same rule (intraday volatility periodicity factor of the scale branch)
    "feature.slot_season": False,
    "feature.slot_halflife_days": 28.0,
    # Same rule (realised funding-rate state; funding shift)
    "feature.funding_table": "",
    "net.loc_funding": False,
    # Variance ladder: same rule (multi-resolution variance ladder)
    "feature.ladder": False,
    "feature.ladder_halflife_seconds": [900.0, 3600.0, 14400.0, 86400.0, 604800.0, 2592000.0],
    "feature.rough_vol_features": False,
    "feature.rough_vol_floor": "absolute",
    "calibration.candidates": [],
    "calibration.conformal_base": "sigma_scale",
    "calibration.conformal_knots": 41,
    "calibration.conformal_blocks": 10,
    "calibration.conformal_fit_fraction": 0.8,
    "calibration.conformal_prior_count": 50.0,
    "calibration.conformal_min_rows": 200,
    "calibration.coverage_levels": [0.5, 0.8, 0.95],
    "calibration.integration_points": 1024,
    "calibration.integration_sigmas": 8.0,
    # stack_loglinear keys: same rule
    "calibration.stack_window_days": 365.0,
    "calibration.stack_min_rows": 200,
    "calibration.stack_mult_bounds": [0.25, 4.0],
    "calibration.stack_check_blocks": 3,
    # sigma_scale fit options: same rule
    "calibration.fit_rows": "anchors",
    "calibration.fit_stride": 1,
    "calibration.fit_loss": "nll",
    "calibration.forward_gate": False,
    "calibration.group_by": "none",
    # Contract defaults: same rule (seal policy, artifact schema, range scope)
    "protocol.seal_policy": "research",
    "protocol.seal_daily": "2025-01-01T00:00:00+00:00",      # (policy.RESEARCH_SEAL_DAILY_ISO)
    "protocol.seal_intraday": "2025-07-01T00:00:00+00:00",   # (policy.RESEARCH_SEAL_INTRADAY_ISO)
    "artifact.schema": "v1",
    "forecast.scope_mode": "grid",
    # Relational block and stage C: same rule
    "data.xs_stats": False,
    "net.rel": "none",
    "net.rel_stats": ["z2", "gk", "f9", "har1"],
    "net.rel_group": "calendar",
    "net.rel_min_peers": 10,
    "net.rel_fresh_bars": 1.5,
    "net.context_pool": "state",
    "train.rel_stage": "frozen_base",
    "train.rel_l2": 0.001,
    "train.rel_fit_horizon": 0,
    "train.rel_min_group_rows": 20000,
    # REL v2 forward-validated admission gate (see the documentation): same rule
    "train.rel_forward_gate": False,
    "train.rel_gate_blocks": 3,
    "train.rel_gate_se_mult": 1.0,
    "train.rel_gate_block_days": 21,
    "train.rel_gate_schedule": "equal",
    "train.rel_gate_direction": "off",
    "train.rel_selection_guard": "off",
    # options (rmf.relational, rmf.update): same rule
    "train.rel_gate_holdout": 0.0,
    "train.rel_gate_placebo_days": 0,
    "train.rel_min_group_days": 0,
    "update.forget_max": 0.0,
    "update.gate_min_blocks": 2,
    "update.accept_fraction": 0.0,
    "update.ewc_lambda": 0.0,
    "update.lora_rank": 0,
    "update.peft_mode": "lora",
    "update.readout": "inherit",
    # scale encoder: same rule
    "net.scale_encoder": "none",
    "net.scale_encoder_width": 32,
    "net.scale_encoder_depth": 1,
    "net.scale_patch_size": 0,
    "net.scale_encoder_bound": 0.5,
    "net.scale_encoder_shape": False,
    "net.scale_encoder_dropout": 0.0,
    # network sizing (L34 keys, L36): same rule (the encoder's constants as keys, the FFN
    # size as an explicit dimension, the relational block with a hidden dimension)
    "net.scale_encoder_heads": 4,
    "net.scale_encoder_ff_mult": 2,
    "net.scale_encoder_ff_dim": 0,
    "net.scale_encoder_latents": 8,
    "net.scale_encoder_kernel": 3,
    "net.scale_encoder_drop_path": 0.0,
    "net.scale_encoder_pool_scales": [1, 4, 16, 64, 256],
    "net.scale_encoder_shape_bound": 1.0,
    "net.scale_encoder_loc": False,
    "net.scale_encoder_loc_bound": 0.4,
    "net.scale_encoder_dir_feats": False,
    "train.loc_mean_l2": 0.0,
    "train.loc_mean_unbiased": False,
    "train.ema_half_life_epochs": 0.0,
    "net.rel_hidden": 0,
    "net.rel_layers": 1,
    "net.rel_bound": 0.5,
    "net.rel_dropout": 0.0,
    "net.rel_norm_readout": False,
    "net.rel_structured_mask": False,
    "net.rel_loc": False,
    "net.rel_loc_bound": 0.5,
    "net.rel_loc_own": False,
    "net.rel_loc_shared_bound": False,
    "net.scale_dropout": 0.0,
    "net.scale_hidden_splits": [],
    "train.rel_hidden_l2": 0.0,
    # sampler / basis layer (context cap, slot layout, horizon basis, category width): same rule
    "data.context_max": 0,
    # streamed data path: listed with their defaults like every later key; config_hash drops them at EVERY
    # value besides (HASH_EXCLUDED_PATHS)
    "data.prepare_mode": "memory",
    "data.prepare_block_rows": 0,
    "feature.slot_layout": "auto",
    "net.termstruct_halflives": [2.0, 8.0, 32.0],
    "net.query_fourier": 4,
    "net.cat_dim": 8,
    # Options (rmf.loss_options, models/loc_signals.py): same rule
    # (data.horizon_sampling="stratified", E2, is a new value of a key listed above)
    "train.loss_scale": "model",
    "train.loss_ref_ratio_max": 4.0,
    "train.w_brier": 0.0,
    "train.w_twcrps": 0.0,
    "train.twcrps_side": "both",
    "train.twcrps_tail_q": 0.05,
    "train.w_fz0": 0.0,
    "train.fz0_alpha": 0.05,
    "train.w_ic": 0.0,
    "train.w_termstruct": 0.0,
    "train.ic_cross_section": False,
    "train.w_listnet": 0.0,
    "train.w_cost_brier": 0.0,
    "train.cost_bps": 10.0,
    "train.sam_rho": 0.0,
    "train.amp": "",
    "train.grad_checkpoint": False,
    "train.lora_rank": 0,
    "train.optimizer": "adamw",
    "train.muon_momentum": 0.95,
    "train.muon_ns_steps": 5,
    "train.muon_min_dim": 16,
    "train.w_cosdir": 0.0,
    "train.w_gmadl": 0.0,
    "train.gmadl_a": 5.0,
    "train.gmadl_b": 1.0,
    "train.dir_uncertainty_weighting": False,
    "train.peft_mode": "lora",
    "train.muon_variant": "muon",
    "train.w_grpo_dir": 0.0,
    "train.grpo_beta": 2.0,
    "train.grpo_margin": 0.15,
    "train.w_regime_balance": 0.0,
    "train.eval_every_fraction": 1.0,
    "train.lr_schedule": "cosine",
    "train.wsd_stable_frac": 0.3,
    "train.loss_shock_huber_z": 0.0,
    "train.scale_branch_lr_mult": 1.0,
    "train.ewc_lambda": 0.0,
    "train.ewc_batches": 8,
    "train.w_sqf": 0.0,
    "train.w_mae": 0.0,
    "train.accum_steps": 1,
    "train.selection_forward_blocks": 0,
    "train.nll_soft_cap": 0.0,
    "train.nll_tail_tau": 2.0,
    "train.w_rank": 0.0,
    "train.rank_batch_repair": False,
    "train.temporal_batches": False,
    "train.repeated_time_lr": False,
    "train.horizon_loss_power": 0.0,
    "train.horizon_support_cap": 0.0,
    "train.loc_lr_mult": 1.0,
    "train.decay_loc": True,
    "net.loc_own_obs": False,
    "net.loc_own_bound": 0.0,
    "net.loc_signals_bound": 0.0,
    "net.hybrid_shape_bound": 0.0,
    "net.hybrid_loc_bound": 0.0,
    "net.cross_loc_mass_floor": False,
    "net.cross_agg_mode": "",
    "net.cross_loc_bound": 0.0,
    "net.gmm_init": "equal",
    "net.path_signature_scale": False,
    "net.persistence_bar_seconds": 86400.,
    "net.dir_window_scale": 1.,
    "net.variance_persistence": False,
    "net.long_scale_recovery": False,
    "net.dir_window_reversal": 0.0,
    "net.tailguard": False,
    "net.tailguard_mode": "",
    "net.scale_encoder_har_init": False,
    "net.path_signature_kind": "",
    "net.tail_regimes": 0,
    "net.tail_query_gate": True,
    "net.regime_head": False,
    "net.regime_experts": 3,
    "net.regime_vector_version": 1,
    "net.regime_loc_bound": 0.1,
    "net.conditional_skew": False,
    "net.crash_tail": False,
    "net.crash_tail_cond_loc": False,
    "net.crash_drawdown_origin": True,
    "net.crash_tail_gate_gain": 8.0,
    "net.cohort_fusion": False,
    "net.sqf_knots": 0,
    "net.external_families": [],
    "train.external_dir": "",
    "train.loss_diagnostics": False,
    "train.loss_horizon_diagnostics": False,
    "train.validation_stall_limit": 0,
    "train.validation_min_delta": 0.0,
    "train.plateau_lr_patience": 0,
    "train.plateau_restart_best": False,
    "train.plateau_lr_factor": 0.5,
    "train.context_augmentation": True,
    "net.scale_encoder_alibi": False,
    "net.scale_encoder_rough_vol": False,
    "net.scale_encoder_norm_readout": False,
    "net.hybrid_norm_readout": False,
    "net.xs_linear_norm": False,
    "train.decay_encoder_readout": False,
    "train.nll_detach_scale": False,
    "train.null_direction_flip": False,
    "train.cross_loc_lr_mult": False,
    "train.xs_peer_dropout": 0.0,
    "train.cohort_lr_ref": 0.0,
    "train.warmup_epoch_fraction": 0.0,
    "train.warmup_max_fraction": 0.0,
    "train.exposure_warmup_guard": False,
    "train.sparse_day_backoff": False,
    "train.scale_readout_lr_mult": 1.0,
    "train.scale_readout_scope": "scale_encoder",
    "train.loc_readout": "off",
    "train.ternary_direction": "off",
    "train.cold_start_bars": 0,
    "net.crash_tail_spec": [],
    "net.crash_tail_market": False,
    "net.rel_hidden_loc": False,
    "net.rel_unknown_fallback": "zero",
    "train.selection_rows_scale": "fixed",
    "train.ternary_horizons": False,
    "train.dic_sign": False,
    "train.ternary_horizon_fit": "transport",
    "train.loc_readout_include_own": False,
    "train.loc_readout_bounded": False,
    "train.brier_detach_scale": False,
    "train.dir_loss_strict_detach": False,
    "train.cosdir_eps": 1e-2,
    "train.gmadl_demean": False,
    "train.nll_beta": 0.0,
    "train.selection_brier_weight": 0.0,
    "train.rank_detach_scale": False,
    "net.dir_core": "none",
    "net.dir_core_hidden": 16,
    "net.dir_core_loc_bound": 0.3,
    "train.cosdir_mode": "cross_section",
    "train.dir_uw_joint": False,
    "train.rnad_temp": 0.05,
    "net.dir_isolated_shift": 0.0,
    "net.dir_impulse": 0.0,
    "net.dir_impulse_eval_only": False,
    "net.dir_impulse_shape": "last",
    "net.dir_core_init": "zero",
    "net.dir_core_info_feats": False,
    "net.dir_core_regime_feats": False,
    "net.dir_core_xs_spectral_gate": False,
    "net.dir_core_xs_spectral_window": 30,
    "net.dir_core_skew": False,
    "net.shash_projected": True,
    "net.dir_core_skew_mode": "logit",
    "net.dir_core_shash_bound": 0.25,
    "net.dir_core_xs": "none",
    "net.dir_core_experts": 1,
    "net.dir_core_srs": False,
    "net.dir_core_skew_gain": 1.0,
    "net.dir_core_film": False,
    "net.dir_core_skew_horizon": False,
    "net.dir_core_h_shrink": False,
    "train.dir_pcgrad": False,
    "train.selection_pareto_tol": 0.0,
    "train.day_cluster_weight": False,
    "net.session_gap_decomp": False,
    "net.long_dir_state": False,
    "net.physical_time_basis": False,
    "net.spectral_regime_feats": False,
    "net.dir_core_vsn": False,
    "net.dir_core_seq": "none",
    "net.dir_xs_stats": False,
    "net.dir_xs_registers": 0,
    "net.dir_xs_active_session": False,
    "net.scale_nrm_agg": False,
    "net.return_drift_term": False,
    "net.dir_lag_prior": False,
    "net.dir_xs_reversal": False,
    "net.dir_lag_prior_scope": "all",
    "net.dir_lag_prior_history": "train",
    "net.dir_lag_prior_eval_only": False,
    "net.regime_loc_split": False,
    "net.dir_temporal_tcd": False,
    "net.dir_odd_equivariant": False,
    "net.dir_horizon_band": False,
    "net.scale_encoder_loc_scale": 0.25,
    "net.scale_encoder_loc_gate": "mult",
    "net.sqf_detach_base": True,
    "net.hybrid_head_mlp": False,
    "net.regime_directional_mix": 0.0,
    "train.faithful_loc_scale_split": False,
    "train.split_grad_clip": False,
    "train.w_lambdarank_ic": 0.0,
    "train.lambdarank_temperature": 1.0,
    "train.lambdarank_beta_neutral": False,
    "train.w_bce_dir": 0.0,
    "train.w_rnad_dir": 0.0,
    "train.rnad_noise_z": 0.25,
    "train.null_label_shuffle": "off",
    "train.rank_require_cohorts": False,
    "train.dir_stage_epochs": 0,
    "train.ema_dir_mode": "shared",
    "train.dir_stage_lr": 0.0,
    "train.dir_stage_lr_policy": "uniform",
    "train.fixed_probe_rows": 0,
    "train.dir_stage_on_stop": False,
    "train.shape_core_detach": False,
    "train.dir_core_deferred": False,
    "train.plateau_restart_warmup_steps": 0,
    "train.stream_select": False,
    "train.stream_select_tol": 2e-4,
    "train.dir_core_cool_epochs": 0.0,
    "train.dir_core_ema_decay": 0.0,
    "train.dir_core_ema_lock": False,
    "train.dir_core_wd": 0.0,
    "train.dir_core_tsga": "off",
    "train.dir_core_tsga_alpha": 0.12,
    "train.dir_core_tsga_tau": 1.0,
    "train.dir_core_tsga_warmup": 5,
    "train.shape_lr_mult": 1.0,
    "train.ema_loc_decay": 0.9,
    "train.w_branch_cons": 0.0,
    "train.w_factor_cl": 0.0,
    "train.w_nrm_kl": 0.0,
    "train.w_diff_sharpe": 0.0,
    "train.w_rev_stability": 0.0,
    "train.activity_sample_power": 0.0,
    "train.factor_cl_shift": 5,
    "train.factor_cl_temperature": 0.2,
    "train.selection_direction_metrics": False,
    "train.loc_readout_accept_metric": 'scrps',
    "train.rel_fit_direction_lbfgs": False,
    "train.joint_rel_l2": 0.0,
    "calibration.conformal_shape": "ecdf",
    "calibration.conformal_guard_raw": False,
    "calibration.pit_center_limit": 0.0,
    "calibration.preserve_zero_prob": False,
    "calibration.forward_gate_brier": False,
    "calibration.forward_gate_brier_tol": 0.0,
    "calibration.online_method": "none",
    "calibration.loc_shrink": False,
    "calibration.support_shrink": 0.0,
    "calibration.sparse_interval_horizons": [],
    "calibration.pit_support_horizons": [],
    "calibration.issued_flat_pit": False,
    "calibration.flat_immediate_only": False,
    "calibration.flat_local": False,
    "calibration.flat_residual": False,
    "calibration.flat_delayed": False,
    "calibration.direction_confidence": False,
    "calibration.peer_reversal": False,
    "calibration.recent_interval": False,
    "train.selection_spread": "raw",
}

# Top-level sections that did not exist in older configurations: every key of them is hash-neutral at its default, so a
# section left empty by the neutral rule is removed as well (a config holding the explicit defaults hashes exactly like a
# config without the keys, i.e. like every config written before they existed).  Older sections are never pruned.
HASH_NEUTRAL_SECTIONS: tuple[str, ...] = ("protocol", "artifact", "forecast")


def _del_path(d: dict, path: str) -> None:
    parts = path.split(".")
    cur = d
    for p in parts[:-1]:
        cur = cur.get(p) if isinstance(cur, dict) else None
        if cur is None:
            return
    if isinstance(cur, dict):
        cur.pop(parts[-1], None)


# Keys left out of the hash at EVERY value: run settings that change how a result is computed, provably never the result
# (the streamed data path gives the memory path's data bit for bit: trainer.prepare_options, tests/test_controls_streaming.py).
HASH_EXCLUDED_PATHS: tuple[str, ...] = ("data.prepare_mode", "data.prepare_block_rows")


def _equals_neutral(val: Any, default: Any) -> bool:
    """Type-safe neutral test: ``0`` is not ``False`` and ``1`` is not ``True`` (``==`` alone says they are). Numbers
    still compare by value (a normalised ``2.0`` equals ``2``), so every validated config hashes as before. Equal
    instants spelled differently (``Z`` / ``+00:00``) are NOT merged: that would move existing hashes."""
    if isinstance(val, bool) != isinstance(default, bool):
        return False
    return val == default


def config_hash(cfg: dict) -> str:
    """sha256 of the canonical JSON of the merged config (overrides included; neutral new keys excluded; the
    :data:`HASH_EXCLUDED_PATHS` excluded whatever their value)."""
    sentinel = object()
    c = copy.deepcopy(cfg)
    for path in HASH_EXCLUDED_PATHS:
        _del_path(c, path)
    for path, default in HASH_NEUTRAL_DEFAULTS.items():
        # Missing versions on active gates mean legacy semantics. Only
        # inactive gates can ignore the new defaults in checkpoint IDs.
        if ((path == "net.shash_projected" and cfg.get("net", {}).get("dir_core_skew_mode") == "shash_mc")
                or (path == "net.crash_drawdown_origin" and cfg.get("net", {}).get("crash_tail"))
                or (path == "net.tail_query_gate" and cfg.get("net", {}).get("tail_regimes"))):
            default = False
        val = _get_path(c, path, sentinel)
        if val is not sentinel and _equals_neutral(val, default):
            _del_path(c, path)
    for sec in HASH_NEUTRAL_SECTIONS:
        if isinstance(c.get(sec), dict) and not c[sec]:
            del c[sec]
    blob = json.dumps(c, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_config(
    experiment: str | Path | dict | None = None,
    *,
    overrides: Iterable[str] | None = None,
    defaults_path: str | Path | None = None,
    command: str | None = None,
) -> dict:
    """defaults + experiment (path or dict) + overrides -> validated config dict."""
    cfg = load_defaults(defaults_path)
    if experiment is not None:
        if isinstance(experiment, dict):
            exp = experiment
        else:
            with open(experiment, "r", encoding="utf-8") as fh:
                exp = json.load(fh)
        from . import config_v3
        if isinstance(exp, dict) and exp.get("schema") == config_v3.SCHEMA:
            exp = config_v3.to_v1(exp)        # a v3 document reads as its v1 config (same keys: the same config hash)
        cfg = merge(cfg, exp)
    cfg = apply_overrides(cfg, overrides)
    return validate_config(cfg, command=command)
