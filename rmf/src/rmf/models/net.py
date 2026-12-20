"""``Net``: families B, C and D with modes relational / pooled / self / placebo (24).

``Net(cfg)(batch_torch) -> {"logits", "mu", "sigma": [B,Q,K], "scale_mult": [B,Q], "diag": {...}}`` (z-space Gaussian
mixture, first argument of ``rmf.dist`` = logits).  All modes and families B/C share one weight schema; the parameter
count is identical across modes, and family C differs from B by the ``ctx_attn`` block only.

Modes
-----
relational / placebo : the full model.  ("placebo" runs the same computation; the data layer supplies placebo batches.)
pooled               : no attention; the context enters only through the masked mean ``m`` (c = c' = 0); the cross
                       channel (L11) is off as well (its outputs are 0), while the scale pool statistics stay.
self                 : every context input is replaced by target-derived quantities: S_c = {s_t}, context tokens =
                       the target's own tokens, pair features 0 (obs False), ctx_cat = tgt_cat, retrieval off,
                       n_pooled = 0.  ``ctx_*``, ``pair_*``, ``econ_excl`` are never read (output is bit-identical
                       under any change to them).

``batch_need(cfg, mode)`` names the context arrays ``forward`` reads in a mode (none in ``self``; no context sequence in
cross-only), so callers can request a reduced batch (``build_batch(need=...)``) with bit-identical outputs.

(every element off by default): ``net.cross_channel`` adds ``CrossChannel`` (models/cross_channel.py:
a residual on the fused state, a location skip into the head and shock summaries into the scale branch),
``net.context_dropout`` one training-time context mask shared by every path, ``net.scale_*`` the scale-branch options.
``net.scale_skip="termstruct"`` (L17) adds the scale branch's explicit horizon-aware skip on the target's last bar (target
only, so active and identical in every mode); ``net.query_basis="termstruct"`` (L18) replaces the Fourier query features of
the head, the scale branch and the cross channel's location skip by ``fourier.termstruct_basis``.
``net.head_shape="pooled"`` (L19; needs family D, ``loc_mode="structured"``, ``head_scale="unit"``): the head is
``Linear(query basis) -> (logits, m_raw, s_raw)`` followed by the unchanged structured / unit-variance steps, so the mixture
shape depends on the query only.  Nothing else consumes the encoder / fusion state, so such a network has NO encoder, NO
fusion block and no state residual of the cross channel (``Net.encoder`` / ``Net.fusion`` are ``None``); what remains is the
scale branch, the cross channel's location skip and shock summaries, and the head (``Net._forward_pooled_head``).
``net.scale_mlp=false`` (L20; needs ``scale_skip="termstruct"``): the scale branch has no MLP, ``f_sigma`` is the L17 skip.
``net.drift_mode="zero"`` (L21; needs ``loc_mode="structured"``): the head has no ``drift`` parameter, the unconditional
location term is exactly 0 and the mixture mean is the bounded sum of the explicit signed shifts alone (0 without any).
``net.loc_signals="relative"`` (L22; needs ``loc_mode="structured"``): ``LocSignals`` (models/loc_signals.py) adds the
shift ``sum_w beta_w(d, h) * rel_w`` on the target's recent return relative to its asset-class peers -- in the relational
and placebo modes only (``self`` / ``pooled``: never called, no context array read); zero-initialised.
``net.loc_own`` (L25) and ``net.loc_funding`` (L31; the target's funding-state columns, the last four of ``tgt_q``) add
zero-initialised target-only shifts in every mode.

LATVORA-1 (both off by default, both terms of the family-D scale
branch added to ``f_sigma`` BEFORE its clamp, both zero-initialised without a draw from the global random stream, so a
network with them starts bit-equal to the network without them and every other block keeps its initial values):
``net.rel="xs"`` (L33): ``Net.xs = XsTerm`` (models/xs.py), built LAST: ``f_sigma += has * sum_s xs_stat_s * (B[g, s] .
psi(d, h))`` with ``g = tgt_cat[:, calendar]`` and ``has = xs_n >= net.rel_min_peers`` from the batch keys ``xs_stat`` /
``xs_n`` (``data.xs_stats=true``; ``rmf.xs``).  It runs in every mode but ``self`` (which reads no context); a row without
the term (``has`` False or UNKNOWN market) is not added to at all (``scale_branch.add_external_terms``), so its outputs are
bit-equal to those of the same network without the block.  ``net.context_pool="none"``: the scale MLP's context inputs
(``m_sigma``, ``diff``, the L3b statistics) are exactly 0 as in ``self``; a pooled-head network whose only context path is
the relational term then reads NO context array (``batch_need`` = the xs keys), its ``n_pooled`` is ``xs_n`` and its
``selection_method`` is ``"xs_market"`` -- with the tensors of a ``self`` network it IS that network plus the term.
``net.scale_encoder`` (L34): ``Net.scale_encoder = ScaleEncoder`` (models/scale_encoder.py; a causal sequence encoder over
the TARGET's own window, any mode), built before ``xs`` from its own generator seeded with the run seed
(``torch.initial_seed()`` unless ``Net(seed=...)``): its bounded term enters ``f_sigma``; with ``net.scale_encoder_shape``
its second output is added to the pooled head's shape pre-activations next to L32.  A TCN encoder must cover the window
(``ScaleEncoder.covers``).  :func:`load_parent_tensors` loads a parent model without these blocks into a network with them.
Every size of the encoder is a key (``net.scale_encoder_width / depth / heads / ff_mult / ff_dim / latents / kernel /
pool_scales``, with ``net.scale_encoder_dropout / drop_path / bound / shape_bound`` as its regularisation); the defaults
are the earlier constants.
``net.rel_hidden > 0`` (L36; needs ``net.rel="xs"``): the relational block gains a term WITH a hidden dimension next to the
linear loading (``models/xs.py``): a trunk over ``[xs_stat, log1p(xs_n), the target's own state]`` with a zero-initialised
read-out per market, bounded (``net.rel_bound``), under the guarantees of the loading (no term on a row without peers or of
an UNKNOWN market; a market with zero loading and read-out is the SELF network).  The target's own state is
:func:`xs_own_state` (the features of its last visible bar and its query scalars): the batch need does not change.
:meth:`Net.param_report`: the real parameter counts of the built network (total, trainable, frozen, per block and part).

Family D = B (encoder, latent set, gate: the same code) + ``ScaleBranch`` (models/scale_branch.py).
``forward`` always returns ``scale_mult [B,Q]``: 1 for B and C, ``exp(clip(f_sigma, +-net.sigma_term_clip))`` for D.  The
trainer / evaluate never touch ``batch["scale"]`` directly: ``effective_scale(batch, out) = scale * scale_mult`` is the single
place where the z-space standardiser of the output mixture is defined (z = y / effective_scale).

Head (section 10): [h, phi(log h_q), phi(log(1+d_q)), q_t] -> MLP -> (logits_K, mu_K, raw_sigma_K); the log bar
size enters through ``q_t`` (section 6 scalar ``log(bar_seconds)/16``).  mu = mu_bound*tanh, sigma = floor+softplus.
Initialisation: last head layer zero, bias such that mu_k are evenly spaced in [-0.5, 0.5], equal weights and a common
sigma = sqrt(1 - mean(mu^2)) (K = 1 -> N(0,1)).  With ``net.query_basis="termstruct"`` the two phi blocks are replaced by
``termstruct_basis(d_q, h_q)``; the initialisation is the same (it does not depend on the query columns).
"""
from __future__ import annotations

from contextlib import contextmanager
import dataclasses
from dataclasses import dataclass
from functools import partial
import math
from types import MappingProxyType
from typing import Any, Callable, ClassVar, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..features import F as F_BASE
from ..features import F_ALL, F_EXTRA, SLOT_KEY
from ..ids import CATEGORY_FIELDS
from ..xs import XS_KEYS, XS_STATS, check_stats
from ..xs import group_field as xs_group_field
from .context_attention import ContextAttention, n_pair_features, pair_features
from .cross_channel import N_SCALE_FEATS, CrossChannel
from .encoder_tcn import TCNEncoder, receptive_field
from .fourier import (  # noqa: F401  (re-exported)
    HEAD_FOURIER,
    QUERY_BASES,
    QUERY_FEATURE_DIM,
    TERMSTRUCT_HALFLIVES,
    _FOURIER_W,
    basis_settings,
    basis_version as _basis_version,
    check_fourier,
    check_halflives,
    fourier,
    query_basis,
    query_basis_dim,
    query_features,
    termstruct_basis,
    termstruct_ortho_matrix,
)
from .latent_set import LatentSetFusion
from .loc_signals import (
    LOC_SIGNALS,
    LOC_SIGNALS_NEED,
    FundingSignals,
    HybridLocation,
    LocSignals,
    OwnSignals,
)
from .path_signatures import signature_scale_term
from .persistent_scale import persistent_scale
from .scale_branch import (
    POOL_STATS,
    SCALE_HIDDEN,
    SCALE_LAYERS,
    SCALE_SKIPS,
    SKIP_TRANSFORMS,
    ScaleBranch,
    last_bar_features,
)
from .scale_encoder import POOL_SCALES, SCALE_ENCODERS, ScaleEncoder, return_patches
from .xs import TARGET_REL_LOC_STATS, UNSIGNED_REL_STATS, BoundedBranchTerms, XsTerm


# =============================================================================
# Constants & Mode / Option Enumerations
# =============================================================================

MODES = ("relational", "pooled", "self", "placebo")
FAMILIES = ("A", "B", "C", "D")
ENCODERS = ("tcn", "patch")
LOC_MODES = ("free", "structured")
HEAD_SCALES = ("free", "unit")
POOLED_HEAD_SHAPES = ("pooled", "hybrid")
HEAD_SHAPES = ("conditional", *POOLED_HEAD_SHAPES)
DRIFT_MODES = ("free", "zero")
RELS = ("none", "xs")                         # net.rel (L33)
CONTEXT_POOLS = ("state", "none")             # net.context_pool
GMM_INITS = ("equal", "geom_ladder", "lepto_ladder")
SHAPE_HORIZON_MODES = ("off", "contrast")
RELATIVE_LOC_SIGNAL_KINDS = ("relative", "relative_v2", "relative_v3_beta")

N_CAT = 5                                     # number of categorical fields in the batch dict (section 3)
XS_NEED = frozenset(XS_KEYS)                  # batch keys of the relational term (built with data.xs_stats=true)
SCALE_ENCODER_HEADS = 4                       # DEFAULT of net.scale_encoder_heads (ScaleEncoder's default)
# optional blocks a parent model may lack (each starts at an output of exactly 0 / leaves the mixture unchanged)
NEW_BLOCK_PREFIXES = ("scale_encoder.", "patch_scale_encoder.", "xs.", "regime_mod.", "cohort_mod.", "ext_mod.",
                      "sqf_mod.", "skew_mod.", "crash_mod.", "dir_core.", "head.shape_mlp_")
N_XS_OWN_EXTRA = len(SKIP_TRANSFORMS)         # L36: own-state columns beside last bar features and query scalars

# ---- which context arrays of the batch dictionary ``Net.forward`` reads (the ONE place where this is derived) --------
# ``REDUCED_BATCH = False`` makes every caller build and ship the full batch again (a diagnostic / test switch: the
# outputs are bit-identical either way, only the work differs).
REDUCED_BATCH = True
SELF_NEED = frozenset()                       # 'self': no ctx_* / pair_* / fresh_* array is read
# cross-only (L13, context_fusion=false): validity mask and what ``cross_channel.cross_tokens`` reads; no context
# sequence is encoded and the scale pool sees the target alone, so ctx_x / ctx_mask / ctx_q / ctx_cat / ctx_scale_state
# are never read.  ``ctx_any`` (= ctx_mask.any(-1)) stands in for the one bit of ``ctx_mask`` that the branch uses.
CROSS_ONLY_NEED = frozenset({
    "ctx_valid", "ctx_any", "ctx_dt", "ctx_bar", "pair_z", "pair_obs", "fresh_z", "fresh_n", "fresh_sq",
})
# pooled head (L19, ``head_shape="pooled"``): no encoder exists, so no context SEQUENCE is read in any mode.
POOLED_HEAD_NEED = frozenset({"ctx_valid", "ctx_any"})
_SEQUENCE_CTX_KEYS = ("ctx_x", "ctx_mask", "ctx_q", "ctx_cat")

_SEED_MODULUS = 1 << 63
CRASH_MARKET_STATS = ("downside", "z2", "gk")   # net.crash_tail_market: peer stress columns of xs_stat

# Fields introduced in LATVORA v2+ omitted from ``NetConfig.to_dict()`` when at their default values
# (preserves headers / model IDs of default pilot configurations without duplicating default values).
_V2_FIELD_NAMES: frozenset[str] = frozenset({
    "scale_hidden", "scale_layers", "scale_har_skip", "scale_pool_stats", "context_dropout", "pair_min_obs",
    "cross_channel", "cross_loc_mass_floor", "cross_loc_bound", "cross_dim", "context_fusion", "loc_mode",
    "head_scale", "scale_skip", "query_basis", "head_shape", "scale_mlp", "drift_mode", "loc_signals",
    "loc_signals_bound", "loc_own", "loc_own_bound", "loc_own_obs", "head_symmetric", "scale_class",
    "shape_state", "shape_horizon_mode", "hybrid_shape_bound", "hybrid_loc", "hybrid_loc_bound", "gmm_init",
    "tailguard", "tailguard_mode", "tail_regimes", "tail_query_gate", "regime_head", "regime_experts", "cohort_fusion", "sqf_knots",
    "regime_vector_version", "regime_loc_bound", "conditional_skew", "crash_tail", "crash_tail_cond_loc", "crash_tail_spec", "crash_tail_gate_gain", "crash_drawdown_origin", "crash_tail_market", "rel_hidden_loc", "rel_unknown_fallback",
    "long_scale_recovery", "dir_window_reversal", "dir_isolated_shift", "dir_impulse", "dir_impulse_eval_only", "dir_impulse_shape",
    "dir_core_init", "dir_core_info_feats", "external_families", "dir_core", "dir_core_hidden", "dir_core_loc_bound", "dir_core_skew", "dir_core_xs",
    "dir_temporal_tcd", "dir_odd_equivariant", "dir_horizon_band", "scale_encoder_loc_scale", "scale_encoder_loc_gate",
    "sqf_detach_base", "hybrid_head_mlp", "regime_directional_mix", "dir_core_experts", "dir_core_srs", "dir_core_skew_gain", "dir_core_film", "dir_core_skew_horizon", "dir_core_h_shrink", "dir_core_regime_feats", "dir_core_xs_spectral_gate", "dir_core_xs_spectral_window", "dir_core_skew_mode", "dir_core_shash_bound", "shash_projected", "regime_loc_split",
    "persistence_bar_seconds", "dir_window_scale", "path_signature_scale", "path_signature_kind", "variance_persistence", "slot_season", "slot_season_init",
    "slot_season_init_short", "loc_funding", "rel", "rel_stats", "rel_group", "rel_min_peers", "rel_fresh_bars",
    "context_pool", "scale_encoder", "scale_encoder_width", "scale_encoder_depth", "scale_patch_size",
    "scale_encoder_bound", "scale_encoder_shape", "scale_encoder_dropout", "termstruct_halflives",
    "query_fourier", "scale_encoder_heads", "scale_encoder_ff_mult", "scale_encoder_ff_dim",
    "scale_encoder_latents", "scale_encoder_kernel", "scale_encoder_drop_path", "scale_encoder_pool_scales",
    "scale_encoder_shape_bound", "scale_encoder_loc", "scale_encoder_loc_bound", "scale_encoder_dir_feats",
    "scale_encoder_alibi", "scale_encoder_har_init", "scale_encoder_rough_vol", "scale_encoder_norm_readout", "hybrid_norm_readout",
    "xs_linear_norm", "rel_hidden", "rel_layers", "rel_bound", "rel_dropout", "rel_norm_readout",
    "rel_structured_mask", "rel_loc", "rel_loc_bound", "rel_loc_own", "rel_loc_shared_bound", "scale_dropout", "scale_hidden_splits",
    "cross_agg_mode", "session_gap_decomp", "long_dir_state", "physical_time_basis", "spectral_regime_feats",
    "dir_core_vsn", "dir_core_seq", "dir_xs_stats", "dir_xs_registers", "dir_xs_active_session", "scale_nrm_agg",
    "return_drift_term", "dir_lag_prior", "dir_lag_prior_scope", "dir_lag_prior_history", "dir_lag_prior_eval_only", "dir_xs_reversal",
})


# =============================================================================
# Pure Numeric / Validation Helpers
# =============================================================================

def _is_real_number(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float, np.integer, np.floating))


def _is_int_ge(v: Any, lo: int) -> bool:
    return _is_real_number(v) and math.isfinite(float(v)) and int(v) == v and int(v) >= lo


def _is_finite_ge(v: Any, lo: float) -> bool:
    return _is_real_number(v) and math.isfinite(float(v)) and float(v) >= lo


def _is_prob_open_upper(v: Any) -> bool:
    return _is_real_number(v) and math.isfinite(float(v)) and 0.0 <= float(v) < 1.0


def _bounded_tanh(x: torch.Tensor, bound: float) -> torch.Tensor:
    return bound * torch.tanh(x / bound) if bound > 0.0 else torch.tanh(x)


def _resolve_private_seed(seed: int | None) -> int:
    return int(torch.initial_seed() if seed is None else seed) % _SEED_MODULUS


def xs_own_state(tgt_x: torch.Tensor, tgt_mask: torch.Tensor, tgt_q: torch.Tensor) -> torch.Tensor:
    """Section 24 L36: the target's OWN state ``[B, F + 2 + n_q]`` read by the relational block with a hidden
    dimension -- the features of the target's last visible bar with ``|f0|`` and ``max(-f0, 0)``
    (:func:`last_bar_features` without its intercept column, as the trunk has a bias) and the target's query
    scalars.  Target keys only, present in every batch."""
    return torch.cat([last_bar_features(tgt_x, tgt_mask)[:, 1:], tgt_q.to(tgt_x.dtype)], dim=-1)


# =============================================================================
# Configuration
# =============================================================================

@dataclass(frozen=True)
class NetConfig:
    """``net.*`` configuration plus data-derived ``cat_vocab_sizes``."""

    # ---- Core architecture (pilot family) ------------------------------------------------------------------------
    family: str = "B"
    encoder: str = "tcn"
    d_model: int = 64
    layers: int = 2
    heads: int = 4
    tcn_kernel: int = 3
    tcn_dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    patch_len: int = 8
    r_latent: int = 16
    r_target_latents: int = 2
    k_attend: int = 32
    summary_scales: tuple[int, ...] = (1, 4, 16)
    lead_lags: tuple[int, ...] = (1, 2, 3)
    pair_shrinkage: float = 10.0
    a_lags: int = 5
    a_top_pairs: int = 10
    mixture_k: int = 4
    mu_bound: float = 3.0
    sigma_floor: float = 0.05
    dropout: float = 0.1
    gate_bias_init: float = -1.0
    sigma_term_clip: float = 1.0          # family D: |log scale_mult| <= sigma_term_clip
    mode: str = "relational"
    cat_vocab_sizes: tuple[int, ...] = ()
    cat_dim: int = 8
    n_features: int = 9
    n_q: int = 5

    # ---- (omitted from to_dict() at these defaults) --------------------------
    scale_hidden: int = SCALE_HIDDEN
    scale_layers: int = SCALE_LAYERS
    scale_har_skip: bool = False          # L2
    scale_pool_stats: tuple[str, ...] = ("mean",)  # L3b
    context_dropout: float = 0.0          # L4 (training only, one mask for every context path)
    pair_min_obs: int = 20                # L7/L11: correlations with fewer joint observations are masked
    cross_channel: bool = False           # L11
    cross_dim: int = 32
    context_fusion: bool = True           # L13: False = the context reaches the model ONLY through the cross channel
    loc_mode: str = "free"                # L15: "structured" = zero-mean shape + drift * sqrt(h) (+ loc_shift)
    head_scale: str = "free"              # L16: "unit" = head mixture has unit variance (shape only; needs L15)
    scale_skip: str = "none"              # L17: "termstruct" = horizon-aware log-linear skip on target last bar (D)
    query_basis: str = "fourier"          # L18: "termstruct" = smooth (d, h) basis instead of Fourier query features
    head_shape: str = "conditional"       # L19: "pooled" = mixture shape is a function of query only (no encoder)
    scale_mlp: bool = True                # L20: False = the scale path is the explicit L17 skip alone (no MLP)
    drift_mode: str = "free"              # L21: "zero" = no drift parameter, unconditional location is exactly 0
    loc_signals: str = "none"             # L22: "relative" = signed location shift on within-class relative returns
    loc_signals_bound: float = 0.0        # optional tanh bound on LocSignals output (0 = unbounded)
    loc_own: bool = False                 # L25: signed location shift on target's own standardised returns (any mode)
    loc_own_bound: float = 0.0            # optional tanh bound on OwnSignals output (0 = unbounded)
    loc_own_obs: bool = False             # G13: + zero-initialised term on L25 windows' missing-data indicators
    shape_state: bool = False             # L32: pooled shape += zero-initialised linear map of target query scalars
    scale_class: bool = False             # L30: per-asset-class horizon-smooth log-scale offset in scale branch (D)
    head_symmetric: bool = False          # L27: mirror-symmetric shape (components K/2.. mirror 0..K/2-1)
    slot_season: bool = False             # L29 (feature.slot_season): f_sigma += (w . psi(d,h)) * tgt_slot_g (D)
    slot_season_init: float = 0.0         # L29: start of slot_w's constant member (1 = seasonal sd factor in full)
    slot_season_init_short: float = 0.0   # L29: start of slot_w's h**-0.5 member (short-horizon profile)
    loc_funding: bool = False             # L31: signed location shift on target's funding state (last 4 of tgt_q)

    # ---- L33 / L36: relational cross-sectional term --------------------------------------------------------------
    rel: str = "none"                     # L33: "xs" = per-market relational term of the scale branch (models/xs.py)
    rel_stats: tuple[str, ...] = XS_STATS # L33: the statistics of xs_stat, in column order
    rel_group: str = "calendar"           # L33: the market group = a category field (calendar_id)
    rel_min_peers: int = 10               # L33: has = xs_n >= rel_min_peers
    rel_fresh_bars: float = 1.5           # L33: freshness bound of a peer's last bar (read by sampler, not here)
    context_pool: str = "state"           # "none" = scale MLP's context inputs (m_sigma, diff, L3b) are exactly 0

    # ---- L34: causal sequence scale encoder ----------------------------------------------------------------------
    scale_encoder: str = "none"           # L34: kind of scale encoder (models/scale_encoder.py); "none" = not built
    scale_encoder_width: int = 32
    scale_encoder_depth: int = 1
    scale_patch_size: int = 0             # independent transformer over groups of observed target bars
    scale_encoder_bound: float = 0.5      # bound of its f_sigma term (tanh); 0 = unbounded
    scale_encoder_shape: bool = False     # second output -> pooled head's shape pre-activations (next to L32)
    scale_encoder_dropout: float = 0.0

    # ---- Horizon basis configuration (models/fourier.py) ----------------------------------------
    termstruct_halflives: tuple[float, ...] = TERMSTRUCT_HALFLIVES
    query_fourier: int = HEAD_FOURIER

    # ---- Network dimensions (L34 keys / L36 / L37) -------------------------------------------------
    scale_encoder_heads: int = SCALE_ENCODER_HEADS
    scale_encoder_ff_mult: int = 2
    scale_encoder_ff_dim: int = 0
    scale_encoder_latents: int = 8
    scale_encoder_kernel: int = 3
    scale_encoder_drop_path: float = 0.0
    scale_encoder_pool_scales: tuple[int, ...] = POOL_SCALES
    scale_encoder_shape_bound: float = 1.0
    scale_encoder_loc: bool = False
    scale_encoder_loc_bound: float = 0.4
    scale_encoder_dir_feats: bool = False
    rel_hidden: int = 0
    rel_layers: int = 1
    rel_bound: float = 0.5
    rel_dropout: float = 0.0
    rel_norm_readout: bool = False
    rel_structured_mask: bool = False
    rel_loc: bool = False
    rel_loc_bound: float = 0.5
    rel_loc_own: bool = False
    # True: the REL location joins loc_shift and the head's common mu_bound * tanh(.) bound (else added after it)
    rel_loc_shared_bound: bool = False
    scale_dropout: float = 0.0
    scale_hidden_splits: tuple[int, ...] = ()

    # ---- Hybrid / research extensions ----------------------------------------------------------------------------
    shape_horizon_mode: str = "off"
    hybrid_shape_bound: float = 0.0
    hybrid_loc: bool = False
    hybrid_loc_bound: float = 0.0
    cross_loc_mass_floor: bool = False
    # cross-channel location aggregate: "" = by cross_loc_mass_floor (legacy / mass_floor), or "r2_weighted"
    cross_agg_mode: str = ""
    cross_loc_bound: float = 0.0
    scale_encoder_alibi: bool = False
    scale_encoder_har_init: bool = False
    scale_encoder_rough_vol: bool = False
    scale_encoder_norm_readout: bool = False
    hybrid_norm_readout: bool = False
    xs_linear_norm: bool = False
    gmm_init: str = "equal"
    path_signature_scale: bool = False
    path_signature_kind: str = ""
    persistence_bar_seconds: float = 86400.
    dir_window_scale: float = 1.
    variance_persistence: bool = False
    long_scale_recovery: bool = False
    dir_window_reversal: float = 0.0
    tailguard: bool = False
    tailguard_mode: str = ""
    tail_regimes: int = 0
    tail_query_gate: bool = False
    regime_head: bool = False          # rmf.models.regime_head: causal regime vector -> FiLM -> regime experts
    regime_experts: int = 3
    regime_vector_version: int = 1     # 2: causal last-OBSERVED-bar windows, unbiased bipower, signed components
    regime_loc_bound: float = 0.1      # RegimeHead location bound (0.35 lets crisis regimes reach p_up < 0.5)
    conditional_skew: bool = False     # state-conditioned mean/variance-preserving half-scaling skew (tailguard)
    crash_tail: bool = False           # state-conditioned extra left-tail component (tailguard.CrashTail)
    crash_tail_cond_loc: bool = False   # condition the crash component depth and spread on issued state
    crash_drawdown_origin: bool = False  # absent in legacy artifacts, whose gate omitted the window origin
    crash_tail_gate_gain: float = 8.0  # CrashTail gate state-weight gain (the measured setting)
    cohort_fusion: bool = False        # same-as-of cohort inducing-point fusion feeding the regime head
    sqf_knots: int = 0                 # > 0: coherent spline quantile layer (GPD tails) on top of the mixture
    external_families: tuple[str, ...] = ()   # rmf.external_signals families read from the batch key "ext"
    # direction core (models/dir_core.py; opt-in, hash-neutral defaults)
    dir_core: str = "none"             # "dual_stream": separate direction stream -> zero-init location (+ skew) shift
    dir_core_hidden: int = 16
    dir_core_loc_bound: float = 0.30   # tanh bound of the direction-core location shift (0 = unbounded)
    dir_impulse: float = 0.0  # one-step reversal prior in units of the predictive scale
    dir_isolated_shift: float = 0.0  # cap on a separately trained translation of the final unit-variance law
    dir_core_init: str = "zero"
    dir_core_info_feats: bool = False
    dir_core_skew: bool = False        # + zero-init conditional component-logit asymmetry
    dir_core_xs: str = "none"          # "market_gated": cross-sectional part (relational / placebo modes)
    dir_temporal_tcd: bool = False     # trend / fluctuation / shock branches (else one branch)
    dir_odd_equivariant: bool = False  # exact sign anti-symmetry g(x) - g(-x)
    dir_horizon_band: bool = False     # two score heads blended by a smooth log-horizon band
    scale_encoder_loc_scale: float = 0.25   # multiplier of the encoder state in the encoder location input
    scale_encoder_loc_gate: str = "mult"    # "residual": state * (0.25 + 0.75 dir_act) instead of state * dir_act
    sqf_detach_base: bool = True       # False: train.w_sqf also trains the mixture (implicit quantile gradient)
    hybrid_head_mlp: bool = False      # pooled / hybrid shape += zero-init MLP of (query basis, target query scalars)
    regime_directional_mix: float = 0.0     # RegimeHead: blend of a dedicated tanh * softplus direction readout
    dir_core_experts: int = 1          # > 1: regime-gated mixture of RankGLU direction experts (RADH)
    dir_core_srs: bool = False         # CausalSRS selective patch features in the trend branch
    dir_core_skew_gain: float = 1.0    # FLSDA: gamma = 0.5 tanh(gain * score); 1 = the former skew exactly
    dir_core_h_shrink: bool = False      # scale the direction-core location shift by h^-1/2
    dir_core_regime_feats: bool = False  # even local autocorrelation (10 / 30 bars) + trend consistency inputs
    dir_core_xs_spectral_gate: bool = False  # REL: zero-init stock / factor dial from the peer absorption ratio + rank
    dir_core_xs_spectral_window: int = 30    # bars of the peer return matrix the dial reads
    dir_core_skew_mode: str = "logit"        # "shash_mc": the skew score drives a median-centred sinh-arcsinh warp
    shash_projected: bool = True   # new networks project before scoring and export
    dir_core_shash_bound: float = 0.25       # |gamma| bound of the SHASH-MC warp
    dir_core_skew_horizon: bool = False  # R10/A9: zero-init per-query (horizon) scale of the skew tilt
    dir_core_film: bool = False        # FLSDA: h <- (1 + g(even regime inputs)) * h, zero init (odd symmetry kept)
    regime_loc_split: bool = False     # RegimeHead: separate location experts (own LR group) from the scale experts
    # multi-resolution extensions (models/dir_extras.py; all off, zero output at start)
    session_gap_decomp: bool = False   # dir core: gap / continuous return split + session-break even context
    long_dir_state: bool = False       # dir core: odd EWMA t-levels at 16 / 64 / 256 / 1024 bars
    physical_time_basis: bool = False  # dir core: query basis + band gate also read log(h * bar_seconds / day)
    spectral_regime_feats: bool = False  # even spectral statistics -> dir core regime inputs and the family-D scale term
    dir_core_vsn: bool = False         # odd-equivariant variable selection (even-conditioned gates of odd inputs)
    dir_core_seq: str = "none"         # "gru" / "slstm": odd recurrent memory block of the last 64 returns
    dir_xs_stats: bool = False         # cross-section: relative returns, signed ranks, beta residual, dispersion
    dir_xs_registers: int = 0          # cross-section: attention sinks with value 0
    dir_xs_active_session: bool = False  # cross-section: a peer must be observed on the target's last aligned bar
    scale_nrm_agg: bool = False        # family-D scale term from a learned mean-1 weighted realised measure
    dir_xs_reversal: bool = False      # REL: coef(d, h) . [own f0, xs ret], ridge-fitted on all training bars
    dir_lag_prior_scope: str = "all"   # "immediate": only the (d = 0, h = 1) coefficients are kept after the fit
    dir_lag_prior_history: str = "train"  # "all": fit the closed-form priors on every causal bar before train_end
    dir_lag_prior_eval_only: bool = False  # add the fitted lag term only outside training (no shared-gradient shift)
    dir_lag_prior: bool = False        # z location coef(d, h) . lag features, ridge-fitted on all training bars
    return_drift_term: bool = False    # z location (a ref h - b eff^2) / eff: return-unit drift + Ito drag (dir_extras)
    dir_impulse_eval_only: bool = False  # isolate the prior from all training gradients
    dir_impulse_shape: str = "last"
    crash_tail_spec: tuple[float, ...] = ()  # artifact metadata, absent on legacy models
    crash_tail_market: bool = False          # REL: peer stress statistics (downside / z2 / gk) feed the crash gate
    rel_hidden_loc: bool = False             # REL block's hidden state also reads the signed location (xs.loc_R)
    rel_unknown_fallback: str = "zero"       # "pooled_prior": UNKNOWN markets read the known markets' mean coefficients

    # Populated immediately after class definition from the dataclass field defaults (single source of truth).
    _V2_DEFAULTS: ClassVar[Mapping[str, Any]]

    def __post_init__(self) -> None:
        # Version flags only belong in artifacts containing their gate.
        if self.dir_core_skew_mode != "shash_mc":
            object.__setattr__(self, "shash_projected", False)
        if not self.tail_regimes:
            object.__setattr__(self, "tail_query_gate", False)
        if not self.crash_tail:
            object.__setattr__(self, "crash_drawdown_origin", False)
        # Canonical form of the half-life list (floats; e.g. [2, 8, 32] equals the default): equal settings
        # serialise equally.  Invalid / non-numeric entries (including booleans) are left intact for ``validate``.
        if isinstance(self.termstruct_halflives, (str, bytes)):
            return
        try:
            items = list(self.termstruct_halflives)
        except TypeError:
            return
        if any(isinstance(x, bool) for x in items):
            return
        try:
            hl = tuple(float(x) for x in items)
        except (TypeError, ValueError):
            return
        object.__setattr__(self, "termstruct_halflives", hl)

    @property
    def basis(self) -> tuple[tuple[float, ...], int]:
        """``(termstruct_halflives, query_fourier)`` as consumed by the ``fourier`` helpers."""
        return basis_settings(self)

    @property
    def basis_version(self) -> str:
        """``basis_version`` of an artifact of this network (``fourier.basis_version``)."""
        return _basis_version(self.query_basis, *self.basis)

    @property
    def n_cross_scale(self) -> int:
        """Columns the cross channel feeds into the scale branch (0 when the channel is off)."""
        return N_SCALE_FEATS if self.cross_channel else 0

    # -- (de)serialisation -----------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        v2_defaults = self._V2_DEFAULTS
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if f.name in v2_defaults and v == v2_defaults[f.name]:
                continue
            out[f.name] = list(v) if isinstance(v, tuple) else v
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "NetConfig":
        if not isinstance(d, Mapping):
            raise TypeError(f"NetConfig.from_dict expects a Mapping, got {type(d).__name__}")
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown net config keys: {sorted(unknown)}")
        kw = {k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in d.items()}
        # An absent version in serialized 1.40.0 weights means unwarped serving.
        kw.setdefault("shash_projected", False)
        cfg = cls(**kw)
        cfg.validate()
        return cfg

    def replace(self, **kw: Any) -> "NetConfig":
        return dataclasses.replace(self, **kw)

    def receptive_field(self) -> int:
        return receptive_field(self.tcn_kernel, self.tcn_dilations, self.layers)

    # -- validation ------------------------------------------------------------------------------------------------
    def validate(self) -> "NetConfig":
        def need(cond: bool, msg: str) -> None:
            if not cond:
                raise ValueError(f"NetConfig: {msg}")

        self._validate_core(need)
        self._validate_scale_and_cross(need)
        self._validate_head_and_location(need)
        self._validate_relational(need)
        self._validate_scale_encoder(need)
        self._validate_cross_constraints(need)
        # Last, as before the split into sections: a feature-specific refusal (e.g. hybrid_loc with an infinite
        # mu_bound, or a flag on a default NetConfig without data-derived vocabularies) names that feature.
        need(_is_real_number(self.mu_bound) and math.isfinite(float(self.mu_bound)) and float(self.mu_bound) > 0.5,
             "mu_bound must be finite and > 0.5 (initial component means span [-0.5, 0.5])")
        need(len(self.cat_vocab_sizes) == N_CAT and all(_is_int_ge(v, 1) for v in self.cat_vocab_sizes),
             f"cat_vocab_sizes needs {N_CAT} positive entries (index 0 = UNKNOWN)")
        return self

    def _validate_core(self, need: Callable[[bool, str], None]) -> None:
        need(self.family in FAMILIES, f"family must be one of {FAMILIES}")
        need(self.encoder in ENCODERS, f"encoder must be one of {ENCODERS}")
        need(self.mode in MODES, f"mode must be one of {MODES}")
        need(_is_int_ge(self.d_model, 1) and _is_int_ge(self.heads, 1) and int(self.d_model) % int(self.heads) == 0,
             "d_model % heads == 0")
        need(_is_int_ge(self.layers, 1), "layers >= 1")
        need(_is_int_ge(self.tcn_kernel, 2), "tcn_kernel >= 2")
        need(len(self.tcn_dilations) >= 1 and all(_is_int_ge(x, 1) for x in self.tcn_dilations),
             "tcn_dilations positive ints")
        need(_is_int_ge(self.patch_len, 1), "patch_len >= 1")
        need(_is_int_ge(self.r_latent, 1) and _is_int_ge(self.k_attend, 1) and _is_int_ge(self.r_target_latents, 1),
             "r_latent/k_attend >= 1")
        need(len(self.summary_scales) >= 1 and all(_is_int_ge(x, 1) for x in self.summary_scales),
             "summary_scales positive ints")
        need(len(self.lead_lags) >= 1 and all(_is_int_ge(x, 1) for x in self.lead_lags),
             "lead_lags positive ints")
        need(_is_finite_ge(self.pair_shrinkage, 0.0), "pair_shrinkage must be finite and >= 0")
        need(_is_int_ge(self.a_lags, 1) and _is_int_ge(self.a_top_pairs, 1), "a_lags/a_top_pairs >= 1")
        need(_is_int_ge(self.mixture_k, 1), "mixture_k >= 1")
        need(_is_real_number(self.sigma_floor) and math.isfinite(float(self.sigma_floor))
             and 0.0 < float(self.sigma_floor) < 0.8, "0 < sigma_floor < 0.8")
        need(_is_prob_open_upper(self.dropout), "dropout in [0, 1)")
        need(_is_int_ge(self.cat_dim, 1) and _is_int_ge(self.n_features, 1) and _is_int_ge(self.n_q, 1),
             "cat_dim/n_features/n_q >= 1")
        need(_is_real_number(self.sigma_term_clip) and math.isfinite(float(self.sigma_term_clip))
             and float(self.sigma_term_clip) > 0.0, "sigma_term_clip must be finite and > 0")
        need(_is_real_number(self.gate_bias_init) and math.isfinite(float(self.gate_bias_init)),
             "gate_bias_init must be finite")
        need(self.family != "D" or self.n_features in (F_BASE, F_ALL),
             f"family D needs n_features in {(F_BASE, F_ALL)} (base features, or with the extra scale features)")

    def _validate_scale_and_cross(self, need: Callable[[bool, str], None]) -> None:
        need(_is_int_ge(self.scale_hidden, 1) and _is_int_ge(self.scale_layers, 1),
             "scale_hidden/scale_layers >= 1")
        need(len(self.scale_pool_stats) >= 1
             and all(x in POOL_STATS for x in self.scale_pool_stats)
             and len(set(self.scale_pool_stats)) == len(self.scale_pool_stats)
             and "mean" in self.scale_pool_stats,
             f"scale_pool_stats must be distinct entries of {POOL_STATS} including 'mean'")
        need(_is_prob_open_upper(self.context_dropout), "context_dropout in [0, 1)")
        need(_is_int_ge(self.pair_min_obs, 2), "pair_min_obs >= 2")
        need(_is_int_ge(self.cross_dim, 1), "cross_dim >= 1")
        need(not self.cross_channel or self.family in ("B", "D"), "cross_channel needs family B or D")
        need(isinstance(self.cross_loc_mass_floor, bool), "cross_loc_mass_floor must be a bool")
        need(self.cross_agg_mode in ("", "legacy", "mass_floor", "r2_weighted"),
             "cross_agg_mode must be one of '', legacy, mass_floor, r2_weighted")
        need(self.cross_agg_mode in ("", "legacy") or (self.cross_channel and self.head_shape == "hybrid"
                                                       and self.mode in ("relational", "placebo")),
             "cross_agg_mode mass_floor / r2_weighted needs cross_channel=true and a hybrid head in relational or placebo mode")
        need(not self.cross_loc_mass_floor
             or (self.cross_channel and self.head_shape == "hybrid" and self.mode in ("relational", "placebo")),
             "cross_loc_mass_floor=true needs cross_channel=true and a hybrid head in relational or placebo mode")
        need(_is_finite_ge(self.cross_loc_bound, 0.0), "cross_loc_bound must be finite and >= 0 (0 = unbounded)")
        need(float(self.cross_loc_bound) == 0.0 or self.cross_channel,
             "cross_loc_bound > 0 needs cross_channel=true")
        need(self.context_fusion or self.cross_channel,
             "context_fusion=false needs cross_channel=true (else no context path)")
        need(self.scale_skip in SCALE_SKIPS, f"scale_skip must be one of {SCALE_SKIPS}")
        need(self.scale_skip == "none" or self.family == "D",
             "scale_skip=termstruct needs family D (the scale branch)")

        # L20: without the MLP nothing reads the MLP-only inputs; refuse silently dropped settings
        need(isinstance(self.scale_mlp, bool), "scale_mlp must be a bool")
        need(self.scale_mlp or self.scale_skip != "none",
             "scale_mlp=false needs scale_skip=termstruct (the explicit skip is then the whole scale path)")
        need(self.scale_mlp or not self.cross_channel,
             "scale_mlp=false is refused with cross_channel=true: the channel's shock summaries are inputs of the "
             "scale MLP and would be dropped silently")
        need(self.scale_mlp or tuple(self.scale_pool_stats) == ("mean",),
             "scale_mlp=false is refused with scale_pool_stats other than ['mean']: the pool statistics are inputs "
             "of the scale MLP and would be dropped silently")
        need(self.scale_mlp or (self.scale_hidden == SCALE_HIDDEN and self.scale_layers == SCALE_LAYERS),
             "scale_mlp=false is refused with non-default scale_hidden / scale_layers (they size an MLP that does "
             "not exist)")

        # L37: dropout of the scale MLP and its block-wise evaluation (a model widened by update.grow)
        need(_is_prob_open_upper(self.scale_dropout), "scale_dropout in [0, 1)")
        try:
            sp = tuple(self.scale_hidden_splits)
            sp_ok = (all(_is_int_ge(x, 1) for x in sp)
                     and list(sp) == sorted(set(sp))
                     and (not sp or int(sp[-1]) < int(self.scale_hidden)))
        except (TypeError, ValueError):
            sp_ok = False
        need(sp_ok, "scale_hidden_splits must be strictly increasing widths >= 1 below scale_hidden")
        need(self.scale_mlp or (float(self.scale_dropout) == 0.0 and not tuple(self.scale_hidden_splits)),
             "scale_mlp=false is refused with scale_dropout > 0 / scale_hidden_splits (they belong to an MLP that "
             "does not exist)")

        need(not self.scale_class or self.family == "D",
             "scale_class=true needs family D (a term of the scale branch)")
        need(isinstance(self.slot_season, bool), "slot_season must be a bool")
        need(_is_real_number(self.slot_season_init) and math.isfinite(float(self.slot_season_init))
             and 0.0 <= float(self.slot_season_init) <= 2.0, "slot_season_init must lie in [0, 2]")
        need(_is_real_number(self.slot_season_init_short) and math.isfinite(float(self.slot_season_init_short))
             and -2.0 <= float(self.slot_season_init_short) <= 2.0, "slot_season_init_short must lie in [-2, 2]")
        need(not self.slot_season or self.family == "D",
             "slot_season=true (feature.slot_season, L29) needs family D: the factor is a term of the "
             "scale branch")
        need(isinstance(self.path_signature_scale, bool), "path_signature_scale must be a bool")
        need(self.path_signature_kind in ("", "logsig", "logsig_lyndon") and (self.path_signature_kind == "" or self.path_signature_scale),
             "path_signature_kind must be '', 'logsig' or 'logsig_lyndon' and needs path_signature_scale")
        for name in ("persistence_bar_seconds", "dir_window_scale"):
            value = getattr(self, name)
            need(math.isfinite(value) and value > 0, f"{name} must be finite and positive")
        need(_is_finite_ge(self.dir_window_reversal, 0.) and self.dir_window_reversal <= .1,
             "dir_window_reversal must be in [0, 0.1]")
        need(not self.dir_window_reversal or (self.loc_own and self.head_scale == "unit"),
             "dir_window_reversal requires loc_own and a unit-scale head")
        need(isinstance(self.variance_persistence, bool), "variance_persistence must be a bool")
        need(not self.variance_persistence
             or (self.family == "D" and self.head_shape == "hybrid" and self.n_features >= F_ALL),
             "variance_persistence needs the hybrid HAR inputs")
        need(not self.path_signature_scale or (self.family == "D" and self.head_shape == "hybrid"),
             "path_signature_scale needs a family-D hybrid head")

    def _validate_head_and_location(self, need: Callable[[bool, str], None]) -> None:
        # dual flags: a setting that only acts under another flag is refused instead of silently ignored
        need(self.tailguard or self.tailguard_mode in ("", "fixed"), "tailguard_mode needs tailguard=True")
        need(self.tailguard or int(self.tail_regimes) == 0, "tail_regimes > 0 needs tailguard=True")
        need(self.path_signature_scale or self.path_signature_kind == "",
             "path_signature_kind needs path_signature_scale=True")
        need(self.regime_head or int(self.regime_experts) == 3, "regime_experts needs regime_head=True")
        need(int(self.regime_vector_version) in (1, 2), "regime_vector_version must be 1 or 2")
        need(_is_real_number(self.regime_loc_bound) and 0.0 < float(self.regime_loc_bound) <= float(self.mu_bound),
             "regime_loc_bound must be in (0, mu_bound]")
        need(not self.cross_loc_mass_floor or self.cross_agg_mode != "legacy",
             "cross_loc_mass_floor contradicts cross_agg_mode='legacy'")
        need(self.loc_mode in LOC_MODES, f"loc_mode must be one of {LOC_MODES}")
        need(self.head_scale in HEAD_SCALES, f"head_scale must be one of {HEAD_SCALES}")
        need(self.head_scale == "free" or self.loc_mode == "structured",
             "head_scale=unit needs loc_mode=structured")
        need(self.query_basis in QUERY_BASES, f"query_basis must be one of {QUERY_BASES}")
        if self.query_basis == "termstruct_ortho":
            termstruct_ortho_matrix(self.termstruct_halflives)
        try:
            check_halflives(self.termstruct_halflives)
            check_fourier(self.query_fourier)
        except ValueError as exc:
            raise ValueError(f"NetConfig: {exc}") from None

        # L19: the pooled / hybrid head is the structured, unit-variance head without its direct state input
        need(self.head_shape in HEAD_SHAPES, f"head_shape must be one of {HEAD_SHAPES}")
        need(self.head_shape not in POOLED_HEAD_SHAPES
             or (self.family == "D" and self.loc_mode == "structured" and self.head_scale == "unit"),
             "head_shape=pooled or hybrid needs family D, loc_mode=structured and head_scale=unit (the pooled head "
             "is the shape-only head; every state-conditional effect goes through the scale path)")

        # L21 / L22 / L25 / L31: explicit structured location signals
        need(self.drift_mode in DRIFT_MODES, f"drift_mode must be one of {DRIFT_MODES}")
        need(self.drift_mode == "free" or self.loc_mode == "structured",
             "drift_mode=zero needs loc_mode=structured (the free head has no drift term to remove)")
        need(self.loc_signals in LOC_SIGNALS, f"loc_signals must be one of {LOC_SIGNALS}")
        need(self.loc_signals == "none" or self.loc_mode == "structured",
             "loc_signals=relative needs loc_mode=structured (the signals are an explicit term of the structured "
             "location)")
        need(_is_finite_ge(self.loc_signals_bound, 0.0),
             "loc_signals_bound must be finite and >= 0 (0 = unbounded)")
        need(float(self.loc_signals_bound) == 0.0 or self.loc_signals != "none",
             "loc_signals_bound > 0 needs loc_signals != 'none'")

        need(self.shape_horizon_mode in SHAPE_HORIZON_MODES, "shape_horizon_mode must be off or contrast")
        need(self.shape_horizon_mode == "off" or (self.head_shape == "hybrid" and self.head_symmetric),
             "shape_horizon_mode=contrast needs a symmetric hybrid head")
        need(_is_finite_ge(self.hybrid_shape_bound, 0.0),
             "hybrid_shape_bound must be finite and >= 0 (0 = 1.0)")
        need(float(self.hybrid_shape_bound) == 0.0 or self.head_shape == "hybrid",
             "hybrid_shape_bound > 0 needs head_shape=hybrid")
        need(isinstance(self.hybrid_loc, bool), "hybrid_loc must be a bool")
        need(not self.hybrid_loc or (self.head_shape == "hybrid" and math.isfinite(float(self.mu_bound))),
             "hybrid_loc=true needs head_shape=hybrid and a finite mu_bound")
        need(isinstance(self.long_scale_recovery, bool), "long_scale_recovery must be a bool")
        need(not self.long_scale_recovery
             or (self.family == "D" and self.head_shape == "hybrid" and self.n_features >= F_ALL),
             "long_scale_recovery needs the hybrid HAR inputs")
        need(_is_finite_ge(self.hybrid_loc_bound, 0.0),
             "hybrid_loc_bound must be finite and >= 0 (0 = mu_bound)")
        need(float(self.hybrid_loc_bound) == 0.0 or self.hybrid_loc,
             "hybrid_loc_bound > 0 needs hybrid_loc=true")
        need(self.gmm_init in GMM_INITS, "gmm_init must be 'equal', 'geom_ladder' or 'lepto_ladder'")
        need(isinstance(self.tailguard, bool), "tailguard must be a bool")
        # an asymmetric head (head_symmetric=false) is allowed; the learned tail then moves all K logits
        need(not self.tailguard or (self.family == "D" and self.head_shape == "hybrid"
                                    and self.head_scale == "unit" and self.loc_mode == "structured"),
             "tailguard requires a structured unit-scale family-D hybrid head")
        need(self.tailguard_mode in ("", "fixed", "learned_t", "learned_skew_t"),
             "tailguard_mode must be '', fixed, learned_t or learned_skew_t")
        need(self.tailguard_mode in ("", "fixed") or self.tailguard, "tailguard_mode learned_t needs tailguard=true")
        need(self.tailguard_mode != "learned_skew_t" or self.mixture_k % 2 == 0,
             "learned_skew_t needs even mixture_k for the two mirrored halves")
        need(isinstance(self.tail_regimes, int) and (self.tail_regimes == 0 or 2 <= self.tail_regimes <= 8),
             "tail_regimes must be 0 or 2..8")
        need(self.tail_regimes == 0 or self.tailguard_mode.startswith("learned"),
             "tail_regimes needs tailguard_mode=learned_t or learned_skew_t")
        need(not self.shape_state or self.head_shape in POOLED_HEAD_SHAPES,
             "shape_state=true needs head_shape=pooled or hybrid (L32)")
        need(not self.head_symmetric or (self.loc_mode == "structured" and self.mixture_k % 2 == 0),
             "head_symmetric=true needs loc_mode=structured and an even mixture_k (components come in mirrored pairs)")
        need(not self.loc_own or self.loc_mode == "structured",
             "loc_own=true needs loc_mode=structured (the signal is an explicit term of the structured location)")
        need(_is_finite_ge(self.loc_own_bound, 0.0), "loc_own_bound must be finite and >= 0 (0 = unbounded)")
        need(float(self.loc_own_bound) == 0.0 or self.loc_own, "loc_own_bound > 0 needs loc_own=true")
        need(isinstance(self.loc_own_obs, bool), "loc_own_obs must be a bool")
        need(not self.loc_own_obs or self.loc_own, "loc_own_obs=true needs loc_own=true (a term of the L25 shift)")
        need(self.dir_core in ("none", "dual_stream"), "dir_core must be 'none' or 'dual_stream'")
        need(self.dir_core == "none" or self.loc_mode == "structured", "dir_core needs loc_mode=structured")
        need(self.dir_core_xs in ("none", "market_gated"), "dir_core_xs must be 'none' or 'market_gated'")
        need(isinstance(self.dir_core_hidden, int) and 2 <= self.dir_core_hidden <= 256,
             "dir_core_hidden must be an int in [2, 256]")
        need(_is_finite_ge(self.dir_core_loc_bound, 0.0), "dir_core_loc_bound must be finite and >= 0")
        need(self.dir_impulse_shape in ("last", "body"), "unknown dir_impulse_shape")
        need(isinstance(self.dir_impulse_eval_only, bool), "dir_impulse_eval_only must be boolean")
        need(_is_finite_ge(self.dir_impulse, 0.0) and self.dir_impulse <= .1,
             "dir_impulse must be in [0, 0.1]")
        need(not self.dir_impulse or (self.loc_own and self.head_scale == "unit"),
             "dir_impulse requires loc_own and a unit-scale head")
        need(_is_finite_ge(self.dir_isolated_shift, 0.0), "dir_isolated_shift must be finite and nonnegative")
        need(not self.dir_isolated_shift or
             (self.dir_core == "dual_stream" and not self.dir_core_skew and self.head_scale == "unit"),
             "dir_isolated_shift requires a location-only dual_stream core and a unit-scale head")
        need(self.dir_core_init in ("zero", "tiny_lin"), "dir_core_init must be zero or tiny_lin")
        for _f in ("dir_core_info_feats", "dir_core_skew", "dir_temporal_tcd", "dir_odd_equivariant", "dir_horizon_band", "sqf_detach_base",
                   "hybrid_head_mlp", "dir_core_srs", "regime_loc_split", "dir_core_film", "dir_core_skew_horizon", "dir_core_h_shrink", "dir_core_regime_feats", "dir_core_xs_spectral_gate"):
            need(isinstance(getattr(self, _f), bool), f"{_f} must be a bool")
        need(type(self.shash_projected) is bool, "shash_projected must be boolean")
        need(self.dir_core_skew_mode in ("logit", "shash_mc"), "dir_core_skew_mode must be logit or shash_mc")
        need(self.dir_core_skew_mode == "logit" or self.dir_core_skew,
             "dir_core_skew_mode='shash_mc' needs dir_core_skew=true")
        need(_is_finite_ge(self.dir_core_shash_bound, 0.0) and 0.0 < self.dir_core_shash_bound <= 2.0,
             "dir_core_shash_bound must be in (0, 2]")
        need(not self.dir_core_xs_spectral_gate or self.dir_core_xs == "market_gated",
             "dir_core_xs_spectral_gate needs dir_core_xs='market_gated'")
        need(isinstance(self.dir_core_xs_spectral_window, int) and self.dir_core_xs_spectral_window >= 10,
             "dir_core_xs_spectral_window must be an int >= 10")
        need(_is_finite_ge(self.dir_core_skew_gain, 0.0) and self.dir_core_skew_gain <= 64.0,
             "dir_core_skew_gain must be in [0, 64]")
        need(self.dir_core != "none" or not (self.dir_core_film or self.dir_core_skew_gain != 1.0),
             "dir_core_film / dir_core_skew_gain need dir_core='dual_stream'")
        need(self.dir_core_skew_gain == 1.0 or self.dir_core_skew, "dir_core_skew_gain needs dir_core_skew")
        need(not self.dir_core_skew_horizon or self.dir_core_skew, "dir_core_skew_horizon needs dir_core_skew")
        need(not self.dir_core_h_shrink or self.dir_core == "dual_stream", "dir_core_h_shrink needs dir_core='dual_stream'")
        need(not self.dir_core_regime_feats or self.dir_core == "dual_stream",
             "dir_core_regime_feats needs dir_core='dual_stream'")
        need(self.dir_core != "none" or not (self.dir_core_skew or self.dir_core_xs != "none" or self.dir_temporal_tcd
                                             or self.dir_odd_equivariant or self.dir_horizon_band or self.dir_core_srs
                                             or self.dir_core_info_feats or self.dir_core_init != "zero"),
             "dir_core_* / dir_temporal_tcd / dir_odd_equivariant / dir_horizon_band need dir_core='dual_stream'")
        for _f in ("session_gap_decomp", "long_dir_state", "physical_time_basis", "spectral_regime_feats", "dir_core_vsn",
                   "dir_xs_stats", "dir_xs_active_session", "scale_nrm_agg", "return_drift_term", "dir_lag_prior", "dir_lag_prior_eval_only", "dir_xs_reversal"):
            need(isinstance(getattr(self, _f), bool), f"{_f} must be a bool")
        need(self.dir_core_seq in ("none", "gru", "slstm"), "dir_core_seq must be none, gru or slstm")
        need(isinstance(self.dir_xs_registers, int) and not isinstance(self.dir_xs_registers, bool)
             and 0 <= self.dir_xs_registers <= 8, "dir_xs_registers must be an int in [0, 8]")
        need(self.dir_core == "dual_stream" or not (self.session_gap_decomp or self.long_dir_state or self.physical_time_basis
                                                    or self.dir_core_vsn or self.dir_core_seq != "none"),
             "session_gap_decomp / long_dir_state / physical_time_basis / dir_core_vsn / dir_core_seq need dir_core='dual_stream'")
        need(self.dir_core_xs == "market_gated" or not (self.dir_xs_stats or self.dir_xs_registers or self.dir_xs_active_session),
             "dir_xs_stats / dir_xs_registers / dir_xs_active_session need dir_core_xs='market_gated'")
        need(not self.scale_nrm_agg or self.family == "D", "scale_nrm_agg needs the family-D scale branch")
        need(self.dir_lag_prior_scope in ("all", "immediate"), "dir_lag_prior_scope must be 'all' or 'immediate'")
        need(self.dir_lag_prior_history in ("train", "all"), "dir_lag_prior_history must be 'train' or 'all'")
        need(not self.dir_xs_reversal or (self.rel == "xs" and "ret" in tuple(self.rel_stats)),
             "dir_xs_reversal needs net.rel='xs' with 'ret' in net.rel_stats")
        need(not self.spectral_regime_feats or self.family == "D" or self.dir_core == "dual_stream",
             "spectral_regime_feats needs the family-D scale branch or dir_core='dual_stream'")
        need(_is_finite_ge(self.scale_encoder_loc_scale, 0.0), "scale_encoder_loc_scale must be finite and >= 0")
        need(_is_real_number(self.regime_directional_mix) and 0.0 <= float(self.regime_directional_mix) <= 1.0,
             "regime_directional_mix must be in [0, 1]")
        need(float(self.regime_directional_mix) == 0.0 or self.regime_head, "regime_directional_mix needs regime_head")
        need(not self.regime_loc_split or self.regime_head, "regime_loc_split needs regime_head")
        need(isinstance(self.crash_tail, bool), "crash_tail must be a bool")
        need(not self.crash_tail_market or (self.crash_tail and self.mode in ("relational", "placebo") and self.rel == "xs"
                                            and any(s in tuple(self.rel_stats) for s in CRASH_MARKET_STATS)),
             "crash_tail_market needs crash_tail, a relational xs network and one of %s in rel_stats" % (CRASH_MARKET_STATS,))
        need(isinstance(self.crash_tail_cond_loc, bool) and (not self.crash_tail_cond_loc or self.crash_tail),
             "crash_tail_cond_loc requires crash_tail")
        need(not self.crash_tail or (int(self.sqf_knots) == 0 and self.head_scale == "unit"),
             "crash_tail needs head_scale=unit and sqf_knots=0")
        need(_is_finite_ge(self.crash_tail_gate_gain, 0.) and self.crash_tail_gate_gain > 0.,
             "crash_tail_gate_gain must be finite and > 0")
        if self.crash_tail_spec != ():
            from .tailguard import CRASH_SPECS
            need(self.crash_tail and tuple(self.crash_tail_spec) in CRASH_SPECS,
                 "unknown or inapplicable crash_tail_spec")
        need(isinstance(self.dir_core_experts, int) and 1 <= self.dir_core_experts <= 8,
             "dir_core_experts must be an int in [1, 8]")
        need(self.scale_encoder_loc_gate in ("mult", "residual"), "scale_encoder_loc_gate must be 'mult' or 'residual'")
        need(not self.hybrid_head_mlp or self.head_shape in POOLED_HEAD_SHAPES,
             "hybrid_head_mlp needs head_shape=pooled or hybrid")
        need(isinstance(self.loc_funding, bool), "loc_funding must be a bool")
        need(not self.loc_funding or self.loc_mode == "structured",
             "loc_funding=true needs loc_mode=structured (the signal is an explicit term of the structured location)")
        need(isinstance(self.hybrid_norm_readout, bool), "hybrid_norm_readout must be a bool")

    def _validate_relational(self, need: Callable[[bool, str], None]) -> None:
        # ---- L33: relational cross-sectional term ----------------------------------------------------------------
        need(self.rel in RELS, f"rel must be one of {RELS}")
        need(self.context_pool in CONTEXT_POOLS, f"context_pool must be one of {CONTEXT_POOLS}")
        need(self.rel == "none" or self.family == "D",
             "rel=xs needs family D (the relational term is a term of the scale branch)")
        try:
            check_stats(self.rel_stats)
            xs_group_field(self.rel_group)
        except ValueError as exc:
            raise ValueError(f"NetConfig: {exc}") from None
        need(isinstance(self.rel_norm_readout, bool), "rel_norm_readout must be a bool")
        need(isinstance(self.rel_structured_mask, bool), "rel_structured_mask must be a bool")
        need(isinstance(self.xs_linear_norm, bool), "xs_linear_norm must be a bool")
        need(_is_int_ge(self.rel_min_peers, 1), "rel_min_peers must be an integer >= 1")
        need(_is_real_number(self.rel_fresh_bars) and math.isfinite(float(self.rel_fresh_bars))
             and float(self.rel_fresh_bars) > 0.0, "rel_fresh_bars > 0")

        # ---- L36: hidden-dimension relational block & peer-conditioned location ----------------------------------
        need(isinstance(self.rel_loc, bool), "rel_loc must be a bool")
        need(isinstance(self.rel_loc_own, bool), "rel_loc_own must be a bool")
        need(not self.rel_loc_own or self.rel_loc, "rel_loc_own=true requires rel_loc=true")
        need(isinstance(self.rel_loc_shared_bound, bool), "rel_loc_shared_bound must be a bool")
        need(not self.rel_loc_shared_bound or self.rel_loc, "rel_loc_shared_bound=true requires rel_loc=true")
        need(_is_finite_ge(self.rel_loc_bound, 0.0), "rel_loc_bound must be finite and >= 0 (0 = unbounded)")
        need(not self.rel_loc or self.rel == "xs", "rel_loc=true requires rel=xs")
        need(not self.rel_loc or self.loc_mode == "structured", "rel_loc=true requires loc_mode=structured")
        need(_is_int_ge(self.rel_hidden, 0), "rel_hidden must be an integer >= 0 (0 = no block)")
        need(isinstance(self.rel_hidden_loc, bool), "rel_hidden_loc must be a bool")
        need(not self.rel_hidden_loc or (self.rel == "xs" and self.rel_loc and int(self.rel_hidden) > 0),
             "rel_hidden_loc=true requires rel=xs, rel_loc=true and rel_hidden > 0")
        need(self.rel_unknown_fallback in ("zero", "pooled_prior"), "rel_unknown_fallback must be 'zero' or 'pooled_prior'")
        need(self.rel_unknown_fallback == "zero" or self.rel == "xs", "rel_unknown_fallback='pooled_prior' requires rel=xs")
        need(_is_int_ge(self.rel_layers, 1), "rel_layers must be an integer >= 1")
        need(_is_finite_ge(self.rel_bound, 0.0), "rel_bound >= 0 (0 = unbounded)")
        need(_is_prob_open_upper(self.rel_dropout), "rel_dropout in [0, 1)")
        need(int(self.rel_hidden) == 0 or self.rel == "xs",
             "rel_hidden > 0 needs rel=xs (the block is a term of the relational block, next to the linear loading)")

    def _validate_scale_encoder(self, need: Callable[[bool, str], None]) -> None:
        need(self.scale_encoder in SCALE_ENCODERS, f"scale_encoder must be one of {SCALE_ENCODERS}")
        need(type(self.scale_patch_size) is int and (self.scale_patch_size == 0 or self.scale_patch_size >= 2),
             "scale_patch_size must be zero or an integer >= 2")
        need(not self.scale_patch_size
             or (self.family == "D" and self.head_shape == "hybrid" and self.scale_encoder == "transformer"),
             "return patches need a family-D hybrid head and a transformer")
        need(self.scale_encoder == "none" or self.family == "D",
             "scale_encoder needs family D (its term is a term of the scale branch)")
        need(_is_int_ge(self.scale_encoder_width, 2) and _is_int_ge(self.scale_encoder_depth, 1),
             "scale_encoder_width >= 2 and scale_encoder_depth >= 1")
        for name, lo in (("scale_encoder_heads", 1), ("scale_encoder_ff_mult", 1), ("scale_encoder_ff_dim", 0),
                         ("scale_encoder_latents", 1), ("scale_encoder_kernel", 2)):
            need(_is_int_ge(getattr(self, name), lo), f"{name} must be an integer >= {lo}")
        need(self.scale_encoder != "transformer"
             or int(self.scale_encoder_width) % int(self.scale_encoder_heads) == 0,
             f"scale_encoder=transformer needs scale_encoder_width % {int(self.scale_encoder_heads)} == 0 "
             "(scale_encoder_heads)")
        need(_is_prob_open_upper(self.scale_encoder_drop_path), "scale_encoder_drop_path in [0, 1)")
        need(float(self.scale_encoder_drop_path) == 0.0
             or self.scale_encoder == "none"
             or ScaleEncoder._n_residual(self.scale_encoder, int(self.scale_encoder_depth)) >= 1,
             f"scale_encoder_drop_path > 0 is refused for scale_encoder={self.scale_encoder!r} with "
             f"scale_encoder_depth={self.scale_encoder_depth}: there is no residual branch to drop")
        try:
            ps = tuple(self.scale_encoder_pool_scales)
            ps_ok = len(ps) >= 1 and all(_is_int_ge(x, 1) for x in ps) and len(set(ps)) == len(ps)
        except (TypeError, ValueError):
            ps_ok = False
        need(ps_ok, "scale_encoder_pool_scales must be a non-empty list of distinct integers >= 1")
        need(_is_finite_ge(self.scale_encoder_shape_bound, 0.0), "scale_encoder_shape_bound >= 0 (0 = unbounded)")
        need(_is_finite_ge(self.scale_encoder_bound, 0.0), "scale_encoder_bound >= 0 (0 = unbounded)")
        need(_is_prob_open_upper(self.scale_encoder_dropout), "scale_encoder_dropout in [0, 1)")
        need(isinstance(self.scale_encoder_shape, bool), "scale_encoder_shape must be a bool")
        # the conditional head also takes the encoder's additive shape term
        need(not self.scale_encoder_shape or self.scale_encoder != "none",
             "scale_encoder_shape=true needs a scale_encoder")
        need(isinstance(self.scale_encoder_loc, bool), "scale_encoder_loc must be a bool")
        need(isinstance(self.scale_encoder_dir_feats, bool), "scale_encoder_dir_feats must be a bool")
        need(_is_finite_ge(self.scale_encoder_loc_bound, 0.0), "scale_encoder_loc_bound >= 0 (0 = unbounded)")
        need(not self.scale_encoder_loc or self.scale_encoder != "none",
             "scale_encoder_loc=true needs a scale_encoder")
        need(not self.scale_encoder_dir_feats or self.scale_encoder != "none",
             "scale_encoder_dir_feats=true needs a scale_encoder")
        need(isinstance(self.scale_encoder_alibi, bool), "scale_encoder_alibi must be a bool")
        need(not self.scale_encoder_alibi or self.scale_encoder == "transformer",
             "scale_encoder_alibi=true needs scale_encoder='transformer'")
        need(not self.scale_encoder_har_init or self.scale_encoder in ("tcn", "moderntcn"),
             "scale_encoder_har_init=true needs scale_encoder='tcn' or 'moderntcn'")
        need(isinstance(self.scale_encoder_rough_vol, bool), "scale_encoder_rough_vol must be a bool")
        need(not self.scale_encoder_rough_vol or self.scale_encoder != "none",
             "scale_encoder_rough_vol=true needs a scale_encoder")
        need(isinstance(self.scale_encoder_norm_readout, bool), "scale_encoder_norm_readout must be a bool")

    def _validate_cross_constraints(self, need: Callable[[bool, str], None]) -> None:
        # L22 is a context path in relational / placebo modes; L33 is a context path in every mode except 'self'.
        need(self.scale_mlp
             or self.head_shape != "pooled"
             or self.mode == "self"
             or self.rel == "xs"
             or (self.loc_signals != "none" and self.mode in ("relational", "placebo")),
             "head_shape=pooled with scale_mlp=false has no context path (the head reads the query only, the scale "
             "path the target's last bar only): mode must be 'self'")


# Missing serialized fields preserve old behavior. SHASH projection is new-fit only.
NetConfig._V2_DEFAULTS = MappingProxyType({
    f.name: (False if f.name == "shash_projected" else f.default)
    for f in dataclasses.fields(NetConfig) if f.name in _V2_FIELD_NAMES
})


# =============================================================================
# Parameter, Initialisation & Batch-Requirement Utilities
# =============================================================================

def count_params(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def init_mu(k: int) -> list[float]:
    return [0.0] if k == 1 else [-0.5 + i / (k - 1) for i in range(k)]


LEPTO_CORE = (0.80, 0.02, 0.80)            # (total weight, |mu|, sd) of the core half before unit normalisation
LEPTO_TAIL = (0.20, 0.08, 1.55)            # the tail half


def init_lepto_ladder(k: int, mu0: torch.Tensor, sigma_floor: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``net.gmm_init="lepto_ladder"``: (weights, means, widths) ``[k]`` float64 of a unit-variance, zero-mean core / tail
    start.  The ``k // 2`` components with the smallest ``|mu0|`` form the core, the rest the tail; signs follow ``mu0``
    (so a mirrored head keeps its pairs).  Raw kurtosis 4.52 for k = 4."""
    if k < 2 or k % 2:
        raise ValueError("lepto_ladder needs an even mixture_k >= 2")
    order = torch.argsort(mu0.abs(), stable=True)
    core = torch.zeros(k, dtype=torch.bool)
    core[order[: k // 2]] = True
    hk = k // 2
    pick = lambda i: torch.tensor([LEPTO_CORE[i] if c else LEPTO_TAIL[i] for c in core.tolist()],  # noqa: E731
                                  dtype=torch.float64)
    w = pick(0) / hk
    sgn = torch.tensor([-1.0 if float(x) < 0 else 1.0 for x in mu0], dtype=torch.float64)
    mu, sd = sgn * pick(1), pick(2)
    mu = mu - (w * mu).sum()
    v = float((w * (sd ** 2 + mu ** 2)).sum())
    mu, sd = mu / math.sqrt(v), sd / math.sqrt(v)
    if float(sd.min()) <= sigma_floor:
        raise ValueError("lepto_ladder needs sigma_floor below the core width")
    return w, mu, sd


def init_geom_sigma(k: int, mu0: torch.Tensor, sigma_floor: float, *, symmetric: bool = False) -> torch.Tensor:
    """Geometric core-to-tail initial component widths ``[k]`` in float64 with exact unit mixture variance."""
    target_variance = 1.0 - float(mu0.square().mean())
    common_width = math.sqrt(max(0.0, target_variance))
    if not 0.0 <= sigma_floor < common_width:
        raise ValueError("geom_ladder needs sigma_floor below the common width for unit mixture variance")
    if k <= 1:
        return torch.tensor([common_width], dtype=torch.float64)
    if symmetric and k % 2 == 0:
        hk = k // 2
        r_half = (torch.tensor([1.0], dtype=torch.float64) if hk == 1
                  else torch.exp(torch.linspace(math.log(0.55), math.log(1.35), hk, dtype=torch.float64)))
        r = torch.cat([r_half, r_half], dim=0)
    else:
        r = torch.exp(torch.linspace(math.log(0.55), math.log(1.35), k, dtype=torch.float64))
    variances = r.square()
    variances *= target_variance / float(variances.mean())
    lower_width = sigma_floor + min(1e-3, (common_width - sigma_floor) / 2.0)
    lower_variance = lower_width ** 2
    minimum = float(variances.min())
    if minimum < lower_variance:
        # Contract variance differences about the mean to respect the floor without changing total variance.
        contraction = (target_variance - lower_variance) / (target_variance - minimum)
        variances = lower_variance + contraction * (variances - minimum)
    return torch.sqrt(variances)


def _inv_softplus(y: float) -> float:
    """Numerically stable inverse of ``softplus(x) = log(1 + exp(x))`` for ``y > 0``."""
    if not math.isfinite(y) or y <= 0.0:
        raise ValueError(f"_inv_softplus requires a finite positive input, got {y!r}")
    if y > 20.0:
        return y + math.log(-math.expm1(-y))
    return math.log(math.expm1(y))


def batch_need(
    cfg: NetConfig,
    mode: str | None = None,
    *,
    placebo: bool = False,
    semantic: bool = False,
) -> frozenset[str] | None:
    need = _batch_need(cfg, mode, placebo=placebo, semantic=semantic)
    # CohortFusion consumes the core's existing validity mask. Do not
    # introduce a peer path (or key dependency) on a no-context release.
    if need is not None and "ctx_valid" in need and getattr(cfg, "cohort_fusion", False):
        need = frozenset(need) | {"ctx_x", "ctx_mask"}
    if (need is not None and getattr(cfg, "dir_core", "none") != "none" and getattr(cfg, "dir_core_xs", "none") != "none"
            and (cfg.mode if mode is None else mode) == "relational"):
        need = frozenset(need) | LOC_SIGNALS_NEED | POOLED_HEAD_NEED   # peers' pair series + validity bits
    return need


def _batch_need(
    cfg: NetConfig,
    mode: str | None = None,
    *,
    placebo: bool = False,
    semantic: bool = False,
) -> frozenset[str] | None:
    """The context keys of the batch dictionary that ``Net(cfg).forward`` reads in ``mode`` (default ``cfg.mode``),
    as the ``need`` argument of ``rmf.sampler.build_batch``; ``None`` = the full batch.

    self -> no context array; cross-only (``context_fusion=false``, relational) -> the pair / fresh statistics,
    ``ctx_dt``, ``ctx_bar`` and the validity bits, no context sequence; a pooled-head network (``head_shape="pooled"``)
    in the relational / pooled modes -> the validity bits, ``ctx_scale_state`` if the scale MLP exists and, in the
    relational mode with the cross channel, the cross-only set -- never a context sequence; every other mode ->
    everything.  ``loc_signals="relative"`` (L22) adds ``pair_z`` / ``pair_obs`` / ``ctx_cat`` to the two
    reduced sets of the relational mode (nothing in ``self`` / ``pooled``, where the element is not run).
    ``net.rel="xs"`` (L33) adds ``xs_stat`` / ``xs_n`` (``XS_NEED``) to every set except ``self``'s; with
    ``net.context_pool="none"`` a pooled-head network without the cross channel or relative signals reads no context
    array, so its set is the xs keys alone (empty without the relational term).  Placebo (the mode, or
    ``placebo=True``) always gets the full batch: the placebo audit reads the context sequences.  The hybrid head adds
    the context sequences for latent fusion where it reads peers, alongside the pooled head's existing context inputs.
    The arrays left out are neither built nor moved to the device; every output of the network is bit-identical to the
    one computed from the full batch (tests: ``test_batch_need.py``, ``test_pooled.py``, ``test_loc_signals.py``)."""
    # Forecast identity depends on consumed inputs, even when a diagnostic forces allocation of the full batch.
    # Ordinary batching honors the ``REDUCED_BATCH`` switch.
    mode = cfg.mode if mode is None else mode
    if (not REDUCED_BATCH and not semantic) or placebo or mode == "placebo":
        return None
    if mode == "self":
        return SELF_NEED
    xs = XS_NEED if cfg.rel == "xs" else frozenset()
    rel_signals = cfg.loc_signals in RELATIVE_LOC_SIGNAL_KINDS and mode == "relational"
    if mode == "relational" and not cfg.context_fusion and cfg.cross_channel:
        return (CROSS_ONLY_NEED | LOC_SIGNALS_NEED if rel_signals else CROSS_ONLY_NEED) | xs
    if cfg.head_shape in POOLED_HEAD_SHAPES:
        cross = cfg.cross_channel and mode == "relational"
        sequence = cfg.head_shape == "hybrid" and (cfg.context_fusion or mode == "pooled")
        if cfg.context_pool == "none" and not cross and not rel_signals and not sequence:
            return xs  # nothing pools the context: no validity bit is read either
        need = set(POOLED_HEAD_NEED)
        if sequence:
            need.update(_SEQUENCE_CTX_KEYS)
        if cfg.scale_mlp and cfg.context_pool == "state":
            need.add("ctx_scale_state")
        if cross:
            need |= CROSS_ONLY_NEED
        if rel_signals:
            need |= LOC_SIGNALS_NEED
        return frozenset(need) | xs
    return None


def load_parent_tensors(
    net: nn.Module,
    tensors: Mapping[str, Any],
    new_prefixes: Sequence[str] = NEW_BLOCK_PREFIXES,
) -> list[str]:
    """Load a PARENT model's tensors (name -> numpy array or torch tensor, e.g. ``Artifact.tensors``) into a network
    that has the parent's blocks plus new zero-output blocks (the scale encoder L34, the relational term L33).

    Every parent tensor must exist in ``net`` with the same shape and dtype and is copied; every tensor of ``net`` that
    the parent lacks must belong to a new block (a name starting with one of ``new_prefixes``) and keeps its initial
    value -- those blocks start at an output of exactly 0, so the network starts at the parent's function.  Anything
    else raises ``ValueError``.  Returns the sorted names of the tensors the parent did not have."""
    prefixes = tuple(new_prefixes)
    own = net.state_dict()
    extra = sorted(set(tensors) - set(own))
    new = sorted(set(own) - set(tensors))
    bad = [k for k in new if not k.startswith(prefixes)]
    if extra or bad:
        raise ValueError(
            f"parent tensors do not match the network (unexpected {extra[:5]}, missing {bad[:5]}; "
            f"only the blocks {prefixes} may be new)"
        )
    sd: dict[str, torch.Tensor] = {}
    for k, v in own.items():
        if k not in tensors:
            sd[k] = v
            continue
        raw = tensors[k]
        if torch.is_tensor(raw):
            if tuple(raw.shape) != tuple(v.shape) or raw.dtype != v.dtype:
                raise ValueError(
                    f"parent tensor {k!r}: {tuple(raw.shape)}/{raw.dtype} != the network's {tuple(v.shape)}/{v.dtype}"
                )
            sd[k] = raw.detach().to(device=v.device, copy=True)
        else:
            t = torch.from_numpy(np.array(raw, copy=True))
            if tuple(t.shape) != tuple(v.shape) or t.dtype != v.dtype:
                raise ValueError(
                    f"parent tensor {k!r}: {tuple(t.shape)}/{t.dtype} != the network's {tuple(v.shape)}/{v.dtype}"
                )
            sd[k] = t.to(device=v.device)
    net.load_state_dict(sd, strict=True)
    return new


# =============================================================================
# Mixture Head
# =============================================================================

class Head(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.legacy_float32 = False
        d, k = cfg.d_model, cfg.mixture_k
        self.k = k
        self.mu_bound = float(cfg.mu_bound)
        self.sigma_floor = float(cfg.sigma_floor)
        self.loc_mode = cfg.loc_mode
        self.head_scale = cfg.head_scale
        self.drift_mode = cfg.drift_mode
        self.symmetric = bool(cfg.head_symmetric)                              # L27
        if self.loc_mode == "structured" and self.drift_mode == "free":
            # L15: the ONLY free location parameter -- mean of z per sqrt(bar); 0 at start.
            # L21 (``drift_mode="zero"``): parameter does not exist; location is explicit shifts alone.
            self.drift = nn.Parameter(torch.zeros(1))
        self.query_basis = cfg.query_basis                                     # L18
        self.basis = basis_settings(cfg)                                       # (half-lives, Fourier frequencies)
        self.head_shape = cfg.head_shape
        basis_dim = query_basis_dim(self.query_basis, *self.basis)
        if self.head_shape in POOLED_HEAD_SHAPES:
            # L19: (logits, m_raw, s_raw) = Linear(query basis) -- no state, no q_t; one mixture shape per (d, h)
            self.shape_lin = nn.Linear(basis_dim, 3 * k)
            last = self.shape_lin
        else:
            self.fc1 = nn.Linear(d + basis_dim + cfg.n_q, d)
            self.fc2 = nn.Linear(d, 3 * k)
            last = self.fc2
        # L32 ``net.shape_state``: zero-initialised linear map of target query scalars added to pooled shape
        # pre-activations (no random draw: every other block keeps its initial values).
        self.shape_state_w: nn.Parameter | None = None
        self.shape_state_b: nn.Parameter | None = None
        if getattr(cfg, "shape_state", False):
            self.shape_state_w = nn.Parameter(torch.zeros(int(cfg.n_q), 3 * k))
            self.shape_state_b = nn.Parameter(torch.zeros(3 * k))
        self.shape_mlp_w1 = self.shape_mlp_b1 = self.shape_mlp_w2 = None
        if getattr(cfg, "hybrid_head_mlp", False):
            # private generator; zero output layer: the head's function and the global random stream are unchanged
            gen = torch.Generator().manual_seed(0x5A9E31)
            n_in, hid = basis_dim + int(cfg.n_q), 32
            self.shape_mlp_w1 = nn.Parameter(torch.randn(hid, n_in, generator=gen) * math.sqrt(2.0 / n_in))
            self.shape_mlp_b1 = nn.Parameter(torch.zeros(hid))
            self.shape_mlp_w2 = nn.Parameter(torch.zeros(3 * k, hid))

        self._init_output_layer(last, gmm_init=getattr(cfg, "gmm_init", "equal"))

    def _init_output_layer(self, last: nn.Linear, *, gmm_init: str) -> None:
        k = self.k
        mu0 = torch.tensor(init_mu(k), dtype=torch.float64)
        sigma0 = float(torch.sqrt(1.0 - (mu0 ** 2).mean()))
        with torch.no_grad():
            last.weight.zero_()
            bias = torch.zeros(3 * k, dtype=last.bias.dtype)
            bias[k:2 * k] = torch.atanh(mu0 / self.mu_bound).to(bias.dtype)
            if gmm_init == "lepto_ladder" and k >= 2:
                # (FLSDA-v2 report section 6.3): a leptokurtic unit-variance start -- the half of the
                # components nearest the centre (by |init_mu|) is a narrow core (weight 0.8, sd 0.80, |mu| 0.02), the
                # outer half a wide tail (weight 0.2, sd 1.55, |mu| 0.08), normalised to variance 1: raw kurtosis 4.52
                # where the equal start has 2.97 (the daily h21 law is ~4.5; it takes ~3 epochs to get there)
                lw, lmu, lsd = init_lepto_ladder(k, mu0, self.sigma_floor)
                bias[:k] = torch.log(lw).to(bias.dtype)
                bias[k:2 * k] = torch.atanh(lmu / self.mu_bound).to(bias.dtype)
                bias[2 * k:] = torch.tensor([_inv_softplus(float(x) - self.sigma_floor) for x in lsd], dtype=bias.dtype)
            elif gmm_init == "geom_ladder" and k >= 2:
                sig_vec = init_geom_sigma(k, mu0, self.sigma_floor, symmetric=self.symmetric)
                bias[2 * k:] = torch.tensor(
                    [_inv_softplus(float(s) - self.sigma_floor) for s in sig_vec],
                    dtype=bias.dtype,
                )
            else:
                bias[2 * k:] = _inv_softplus(sigma0 - self.sigma_floor)
            last.bias.copy_(bias)

    def extra_repr(self) -> str:
        return (
            f"k={self.k}, shape={self.head_shape!r}, loc={self.loc_mode!r}, "
            f"scale={self.head_scale!r}, drift={self.drift_mode!r}, "
            f"symmetric={self.symmetric}, basis={self.query_basis!r}"
        )

    def _component_sum(self, x: torch.Tensor) -> torch.Tensor:
        if self.legacy_float32 and x.device.type != "cpu":
            from ._legacy_query import component_sum
            return component_sum(x)
        return x.sum(dim=-1, keepdim=True)

    def query_columns(self, queries: torch.Tensor) -> torch.Tensor:
        if self.legacy_float32:
            from ._legacy_query import fourier_columns
            return fourier_columns(queries, self.basis[1])
        return query_basis(queries, self.query_basis, *self.basis)

    def forward(
        self,
        h: torch.Tensor | None,
        queries: torch.Tensor,
        q_t: torch.Tensor | None,
        loc_shift: torch.Tensor | None = None,
        shape_add: torch.Tensor | None = None,
        *,
        q_psi: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``loc_shift [B,Q]`` (explicit signed shifts: cross channel L11, relative location signals L22, etc.):
        added to the pre-activation of every component mean (free mode) or to the structured mixture location.
        ``head_shape="pooled"`` (L19): ``h`` and ``q_t`` are not read (pass ``None`` unless ``shape_state`` is on).
        ``shape_add [B, 3K]`` or ``[B, Q, 3K]`` (pooled or hybrid head): scale encoder and hybrid shape residuals,
        added to the shape pre-activations after L32."""
        qb = self.query_columns(queries) if q_psi is None else q_psi
        if self.head_shape in POOLED_HEAD_SHAPES:
            if self.legacy_float32:
                from ._legacy_query import ordered_linear
                o = ordered_linear(qb, self.shape_lin.weight.T, self.shape_lin.bias)
            else:
                o = self.shape_lin(qb)
            if self.shape_state_w is not None:          # L32: state-dependent shape (target query scalars only)
                if q_t is None:
                    raise ValueError("net.shape_state: the pooled head needs the target query scalars")
                state = q_t.to(o.dtype)
                adjustment = (
                    ordered_linear(state, self.shape_state_w, self.shape_state_b)
                    if self.legacy_float32
                    else state @ self.shape_state_w + self.shape_state_b
                )
                o = o + adjustment.unsqueeze(1)
            if self.shape_mlp_w1 is not None:            # net.hybrid_head_mlp: query-and-state conditional residual
                if q_t is None:
                    raise ValueError("net.hybrid_head_mlp: the pooled head needs the target query scalars")
                qs = q_t.to(o.dtype).unsqueeze(1).expand(-1, o.shape[1], -1)
                hid = F.gelu(torch.cat([qb.to(o.dtype), qs], -1) @ self.shape_mlp_w1.t() + self.shape_mlp_b1)
                o = o + hid @ self.shape_mlp_w2.t()
            if shape_add is not None:
                if shape_add.ndim not in (2, 3):
                    raise ValueError(f"shape_add must have rank 2 or 3, got {shape_add.ndim}")
                shape_add = shape_add.to(o.dtype)
                o = o + (shape_add.unsqueeze(1) if shape_add.ndim == 2 else shape_add)
        else:
            if h is None or q_t is None:
                raise ValueError("conditional head requires both state tensor h and target query scalars q_t")
            b, nq, _ = queries.shape
            feat = torch.cat([
                h.unsqueeze(1).expand(b, nq, h.shape[-1]),
                qb,
                q_t.unsqueeze(1).expand(b, nq, q_t.shape[-1]),
            ], dim=-1)
            o = self.fc2(F.silu(self.fc1(feat)))
            if shape_add is not None:                   # encoder shape term on the conditional head
                shape_add = shape_add.to(o.dtype)
                o = o + (shape_add.unsqueeze(1) if shape_add.ndim == 2 else shape_add)

        logits, m_raw, s_raw = o.split(self.k, dim=-1)
        if self.symmetric:
            # L27: components K/2..K-1 mirror 0..K/2-1 (same weight, negated mean, same width) so P(z > 0) = 1/2
            # without a location shift; the second half of the raw outputs is unused.
            hk = self.k // 2
            logits = torch.cat([logits[..., :hk], logits[..., :hk]], dim=-1)
            m_raw = torch.cat([m_raw[..., :hk], -m_raw[..., :hk]], dim=-1)
            s_raw = torch.cat([s_raw[..., :hk], s_raw[..., :hk]], dim=-1)

        if self.loc_mode == "structured":
            # L15: component means encode SHAPE only (weighted mean removed); mixture mean is drift * sqrt(h) + shifts.
            if self.legacy_float32:
                from ._legacy_query import bounded_location, softplus
                mu = self.mu_bound * bounded_location(m_raw)
            else:
                mu = self.mu_bound * torch.tanh(m_raw)
            if self.legacy_float32 and logits.device.type != "cpu":
                from ._legacy_query import mixture_weights
                w = mixture_weights(logits)
            else:
                w = torch.softmax(logits, dim=-1)
            mu = mu - self._component_sum(w * mu)
            if self.legacy_float32:
                sigma = self.sigma_floor + softplus(s_raw)
            else:
                sigma = self.sigma_floor + F.softplus(s_raw)
            if self.head_scale == "unit":
                # L16: rescale mixture to exact unit variance about its mean so all state-conditional scale moves
                # through the low-capacity scale path.  Re-apply floor after the first two rescalings, then finalise.
                for _ in range(2):
                    s = torch.sqrt(self._component_sum(w * (sigma ** 2 + mu ** 2)).clamp_min(1e-12))
                    mu, sigma = mu / s, (sigma / s).clamp_min(self.sigma_floor)
                s = torch.sqrt(self._component_sum(w * (sigma ** 2 + mu ** 2)).clamp_min(1e-12))
                mu, sigma = mu / s, sigma / s
            if self.drift_mode == "zero":
                if loc_shift is None:
                    return logits, mu, sigma
                loc = loc_shift
            else:
                loc = self.drift * torch.sqrt(queries[..., 1].to(mu.dtype).clamp_min(1e-3))
                if loc_shift is not None:
                    loc = loc + loc_shift
            loc = self.mu_bound * torch.tanh(loc / self.mu_bound)
            return logits, mu + loc.unsqueeze(-1), sigma

        if loc_shift is not None:
            m_raw = m_raw + loc_shift.unsqueeze(-1)
        return logits, self.mu_bound * torch.tanh(m_raw), self.sigma_floor + F.softplus(s_raw)


# =============================================================================
# Main Network
# =============================================================================

def _window_reversal(x, mask):
    """Bounded counter-move from two complete, past-only return windows."""
    if x.shape[1] < 21:
        return x.new_zeros(x.shape[0])
    valid = mask[:, -21:].bool() & torch.isfinite(x[:, -21:, 0])
    z = torch.where(valid, x[:, -21:, 0], 0.).clamp(-3., 3.)
    evidence = .5 * (z[:, -5:].sum(-1) / math.sqrt(5.) + z.sum(-1) / math.sqrt(21.))
    return torch.where(valid.all(-1), evidence.tanh(), 0.)


def _long_scale_adjustment(ratio, observed, horizon):
    """Log scale allowance for a rebound from low current variance.

    ratio = log(var_mid / var_slow). At full weight move halfway
    toward the slower volatility in log space, with a bounded adjustment.
    """
    valid = observed.bool() & torch.isfinite(ratio)
    gap = torch.where(valid, -ratio, 0.).clamp(0., 1.)
    fraction = ((horizon - 5.) / 16.).clamp(0., 1.)
    return .25 * gap.unsqueeze(-1) * fraction


def _bounded_translation(delta, mean, bound):
    # An earlier independent REL term can already put the base outside
    # the shared bound. Permit only inward moves there, never force a
    # nonzero change from a zero-initialised or smaller auxiliary term.
    lower = (-bound - mean.detach()).clamp_max(0.)
    upper = (bound - mean.detach()).clamp_min(0.)
    if delta.device.type == "privateuseone":
        # Tensor clamp falls back to the host. Strict comparisons retain
        # clamp's unit derivative at the bounds, including a zero shift.
        return torch.where(delta < lower, lower, torch.where(delta > upper, upper, delta)).unsqueeze(-1)
    return delta.clamp(min=lower, max=upper).unsqueeze(-1)


class Net(nn.Module):
    def __init__(
        self,
        cfg: NetConfig,
        lookback: int | None = None,
        encode_chunk: int = 4096,
        seed: int | None = None,
        *,
        compact_hybrid_context: bool = False,
        reuse_cpu_eval_peers: bool = False,
        reuse_rocm_eval_peers: bool = False,
        retain_fusion_output_draw: bool = False,
    ):
        """``seed``: seed of the scale encoder's private generator (L34; ``None`` = ``torch.initial_seed()``, i.e. the
        run seed set with ``torch.manual_seed``).  ``compact_hybrid_context`` skips masked peer sequences during
        training; it changes the size of TCN dropout draws, so resumed runs must keep the same setting."""
        super().__init__()
        cfg.validate()
        if cfg.family not in ("B", "C", "D"):
            raise ValueError("Net implements families B, C and D; family A is rmf.models.reference_a")
        if cfg.encoder not in ENCODERS:
            raise ValueError(f"net.encoder must be one of {ENCODERS}")
        if cfg.path_signature_scale and lookback is not None and lookback < 60:
            raise ValueError("path_signature_scale requires at least 60 target bars")

        self.cfg = cfg
        self.mode = cfg.mode
        self.encode_chunk = int(encode_chunk)
        self.compact_hybrid_context = compact_hybrid_context
        # Opt-in execution policies only; never part of the model's weights or configuration.
        self._research_deduplicate_eval_peers = reuse_cpu_eval_peers
        self._reuse_rocm_eval_peers = reuse_rocm_eval_peers

        # ---- Build blocks in exact RNG-preserving canonical order ------------------------------------------------
        self.encoder: TCNEncoder | None = None
        self.fusion: LatentSetFusion | None = None
        if cfg.head_shape == "conditional":
            self._build_state_encoder(lookback)

        self.ctx_attn = ContextAttention(cfg) if cfg.family == "C" else None
        self.head = Head(cfg)
        self.learned_tail = None
        if cfg.tailguard and cfg.tailguard_mode.startswith("learned"):
            from .tailguard import LearnedTail
            self.learned_tail = LearnedTail(cfg.mixture_k, regimes=cfg.tail_regimes, query_gate=cfg.tail_query_gate,
                                            skew=cfg.tailguard_mode == "learned_skew_t",
                                            symmetric=bool(cfg.head_symmetric))
        self.scale_branch = ScaleBranch(cfg) if cfg.family == "D" else None
        self.cross = CrossChannel(cfg) if cfg.cross_channel else None
        self.regime_mod = self.cohort_mod = None
        # opt-in heads: private streams derived from the run seed (seeds 11 / 23 / 47 start differently), the global
        # RNG is not consumed
        head_seed = _resolve_private_seed(seed)
        if cfg.regime_head or cfg.cohort_fusion:
            from .regime_head import CohortFusion, RegimeHead
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(head_seed ^ 0x5E6100)
                self.regime_mod = RegimeHead(cfg.mixture_k, n_experts=max(1, int(cfg.regime_experts)),
                                             loc_bound=float(cfg.regime_loc_bound), seed=head_seed ^ 0x5E6101,
                                             vector_version=int(cfg.regime_vector_version),
                                             directional_mix=float(cfg.regime_directional_mix),
                                             loc_split=bool(cfg.regime_loc_split))
                self.cohort_mod = CohortFusion() if cfg.cohort_fusion else None
        self.ext_mod = None
        if cfg.external_families:
            from ..external_signals import n_columns
            from .regime_head import ExternalBranch
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(head_seed ^ 0xE47100)
                self.ext_mod = ExternalBranch(n_columns(cfg.external_families))
        self.sqf_mod = None
        self.skew_mod = None
        if cfg.conditional_skew:
            from .regime_head import N_REGIME
            from .tailguard import ConditionalSkew
            self.skew_mod = ConditionalSkew(N_REGIME)
        self.crash_mod = None
        if cfg.crash_tail:                    # forked RNG (all weights are then set): the global stream is unchanged
            from .tailguard import CRASH_V1, CrashTail
            with torch.random.fork_rng(devices=[]):
                self.crash_cols = [i for i, s in enumerate(cfg.rel_stats) if s in CRASH_MARKET_STATS] if (
                    cfg.crash_tail_market) else []
                self.crash_mod = CrashTail(w_gain=float(cfg.crash_tail_gate_gain),
                                           conditional=cfg.crash_tail_cond_loc, spec=cfg.crash_tail_spec or CRASH_V1,
                                           market_in=len(self.crash_cols))
        if cfg.sqf_knots > 0:
            from .regime_head import SplineQuantileLayer
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(head_seed ^ 0x5F0100)
                self.sqf_mod = SplineQuantileLayer(int(cfg.sqf_knots), detach_base=bool(cfg.sqf_detach_base))
        self.scale_extras = None
        if cfg.family == "D" and (cfg.scale_nrm_agg or cfg.spectral_regime_feats):
            from .dir_extras import ScaleExtras             # zero-init: no draw, scale term 0 at start
            self.scale_extras = ScaleExtras(cfg.scale_nrm_agg, cfg.spectral_regime_feats)
        self.ret_drift = None
        if cfg.return_drift_term:                # no random draw: a = b = 0 (zero output), ref fixed by the first batch
            from .dir_extras import ReturnDrift
            self.ret_drift = ReturnDrift()
        self.lag_prior = None
        if cfg.dir_lag_prior:                    # no random draw: zero coefficients until the trainer fits them
            from .dir_extras import LagPrior
            self.lag_prior = LagPrior()
        self.xs_reversal = None
        if cfg.dir_xs_reversal:                  # no random draw: zero coefficients until the trainer fits them
            from .dir_extras import XsReversal
            self.xs_reversal = XsReversal(list(cfg.rel_stats).index("ret"))
        self.dir_core = None
        if cfg.dir_core != "none":            # private generator, zero-init readouts: output and global stream unchanged
            from .dir_core import DirectionCore
            self.dir_core = DirectionCore(cfg, cfg.mode)

        # L22 / L25 / L31: zero-initialised without drawing from the global random stream
        self.loc_signals = LocSignals(cfg) if cfg.loc_signals in RELATIVE_LOC_SIGNAL_KINDS else None
        self.loc_own = OwnSignals(cfg) if cfg.loc_own else None
        self.loc_funding = FundingSignals(cfg) if cfg.loc_funding else None
        self.n_pair = n_pair_features(cfg.lead_lags)

        # L34: private RNG stream; zero-initialised output projections preserve parent function
        self.scale_encoder: ScaleEncoder | None = None
        self.patch_scale_encoder: ScaleEncoder | None = None
        if cfg.scale_encoder != "none":
            self._build_scale_encoders(cfg, lookback, seed)

        # L33 / L36: built LAST; linear loading is zero-initialised without RNG, hidden trunk uses private RNG
        self.xs: XsTerm | None = None
        self.xs_col = CATEGORY_FIELDS.index(xs_group_field(cfg.rel_group))
        if cfg.rel == "xs":
            self._build_xs(cfg, seed)

        # Hybrid sequence residual: forked RNG preserves pooled model's parameter draws and caller's RNG sequence
        self.hybrid_shape: nn.Linear | None = None
        if cfg.head_shape == "hybrid":
            with torch.random.fork_rng(devices=[]):
                self._build_state_encoder(lookback, retain_output_draw=retain_fusion_output_draw)
                self.hybrid_shape = nn.Linear(cfg.d_model, 3 * cfg.mixture_k, bias=False)
                nn.init.zeros_(self.hybrid_shape.weight)
        self.hybrid_loc = HybridLocation(cfg) if cfg.hybrid_loc else None

    # -- builders --------------------------------------------------------------------------------------------------
    def _build_state_encoder(self, lookback: int | None, *, retain_output_draw: bool = False) -> None:
        if self.cfg.encoder == "patch":
            from .encoder_patch import PatchEncoder
            self.encoder = PatchEncoder(self.cfg)
        else:
            self.encoder = (TCNEncoder(self.cfg) if lookback is None else
                            TCNEncoder(self.cfg, min_receptive_field=lookback))
        if lookback is not None and self.encoder.rf < lookback:
            raise ValueError(f"TCN receptive field {self.encoder.rf} < lookback {lookback}")
        self.fusion = LatentSetFusion(self.cfg, retain_output_draw=retain_output_draw)

    def _build_scale_encoders(self, cfg: NetConfig, lookback: int | None, seed: int | None) -> None:
        enc_seed = _resolve_private_seed(seed)
        self.scale_encoder = ScaleEncoder(
            cfg.n_features,
            cfg.n_q,
            kind=cfg.scale_encoder,
            width=int(cfg.scale_encoder_width),
            depth=int(cfg.scale_encoder_depth),
            dilations=tuple(int(x) for x in cfg.tcn_dilations),
            out_bound=float(cfg.scale_encoder_bound) if float(cfg.scale_encoder_bound) > 0 else math.inf,
            dropout=float(cfg.scale_encoder_dropout),
            shape_dim=3 * int(cfg.mixture_k) if cfg.scale_encoder_shape else 0,
            seed=enc_seed,
            halflives=cfg.termstruct_halflives,
            kernel=int(cfg.scale_encoder_kernel),
            heads=int(cfg.scale_encoder_heads),
            ff_mult=int(cfg.scale_encoder_ff_mult),
            ff_dim=int(cfg.scale_encoder_ff_dim) or None,
            latents=int(cfg.scale_encoder_latents),
            pool_scales=tuple(int(x) for x in cfg.scale_encoder_pool_scales),
            drop_path=float(cfg.scale_encoder_drop_path),
            shape_bound=(float(cfg.scale_encoder_shape_bound)
                         if float(cfg.scale_encoder_shape_bound) > 0 else math.inf),
            loc=bool(cfg.scale_encoder_loc),
            loc_bound=float(cfg.scale_encoder_loc_bound) if float(cfg.scale_encoder_loc_bound) > 0 else math.inf,
            dir_feats=bool(cfg.scale_encoder_dir_feats),
            alibi=bool(cfg.scale_encoder_alibi),
            rough_vol=bool(cfg.scale_encoder_rough_vol),
            norm_readout=bool(cfg.scale_encoder_norm_readout),
            legacy_cpu=(cfg.head_shape != "hybrid"),
        )
        if float(cfg.scale_encoder_loc_scale) != 0.25 or cfg.scale_encoder_loc_gate != "mult":
            self.scale_encoder.loc_z_scale = float(cfg.scale_encoder_loc_scale)
            self.scale_encoder.loc_gate = str(cfg.scale_encoder_loc_gate)
        if cfg.scale_encoder_har_init:
            self.scale_encoder.har_init_()
        if cfg.scale_patch_size:
            if lookback is not None and cfg.scale_patch_size > lookback:
                raise ValueError("scale_patch_size exceeds the target lookback")
            self.patch_scale_encoder = ScaleEncoder(
                4,
                kind="transformer",
                width=cfg.scale_encoder_width,
                depth=1,
                heads=cfg.scale_encoder_heads,
                ff_mult=cfg.scale_encoder_ff_mult,
                ff_dim=cfg.scale_encoder_ff_dim or None,
                latents=cfg.scale_encoder_latents,
                augment=False,
                dropout=cfg.scale_encoder_dropout,
                out_bound=self.scale_encoder.out_bound,
                halflives=cfg.termstruct_halflives,
                seed=(enc_seed + 1) % _SEED_MODULUS,
                legacy_cpu=False,
            )
        if lookback is not None and not self.scale_encoder.covers(lookback):
            raise ValueError(
                f"scale encoder receptive field {self.scale_encoder.receptive_field} < lookback {lookback} "
                "(raise net.scale_encoder_depth or use another net.scale_encoder)"
            )

    def _build_xs(self, cfg: NetConfig, seed: int | None) -> None:
        scale_stat_mask = loc_stat_mask = None
        if cfg.rel_structured_mask and any(s in TARGET_REL_LOC_STATS for s in cfg.rel_stats):
            scale_stat_mask = [1.0 if s in UNSIGNED_REL_STATS else 0.0 for s in cfg.rel_stats]
            loc_stat_mask = [1.0 if s in TARGET_REL_LOC_STATS else 0.0 for s in cfg.rel_stats]
        self.xs = XsTerm(
            int(cfg.cat_vocab_sizes[self.xs_col]),
            len(cfg.rel_stats),
            halflives=cfg.termstruct_halflives,
            hidden=int(cfg.rel_hidden),
            layers=int(cfg.rel_layers),
            bound=float(cfg.rel_bound) if float(cfg.rel_bound) > 0 else math.inf,
            dropout=float(cfg.rel_dropout),
            n_own=int(cfg.n_features) + N_XS_OWN_EXTRA + int(cfg.n_q),
            seed=_resolve_private_seed(seed),
            loc=bool(cfg.rel_loc),
            loc_bound=float(cfg.rel_loc_bound),
            loc_own=bool(cfg.rel_loc_own),
            norm_readout=bool(cfg.rel_norm_readout),
            linear_norm=bool(cfg.xs_linear_norm),
            scale_stat_mask=scale_stat_mask,
            loc_stat_mask=loc_stat_mask,
            hidden_loc=bool(cfg.rel_hidden_loc),
            unknown_fallback=str(cfg.rel_unknown_fallback),
        )

    # -- public inspection / mode helpers --------------------------------------------------------------------------
    def extra_repr(self) -> str:
        return (
            f"family={self.cfg.family!r}, mode={self.mode!r}, head_shape={self.cfg.head_shape!r}, "
            f"d_model={self.cfg.d_model}, mixture_k={self.cfg.mixture_k}"
        )

    def set_mode(self, mode: str) -> "Net":
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        return self

    @contextmanager
    def mode_context(self, mode: str) -> Iterator["Net"]:
        """Temporarily switch ``self.mode`` and restore the previous mode on exit (even on exception)."""
        prev = self.mode
        self.set_mode(mode)
        try:
            yield self
        finally:
            self.mode = prev

    def n_params(self) -> int:
        return count_params(self)

    def batch_need(self, *, placebo: bool = False) -> frozenset[str] | None:
        """:func:`batch_need` for this network in its CURRENT mode (``set_mode`` is honoured)."""
        return batch_need(self.cfg, self.mode, placebo=placebo)

    def block_param_counts(self) -> dict[str, int]:
        return {name: count_params(m) for name, m in self.named_children() if m is not None}

    def param_report(self) -> dict[str, Any]:
        """The REAL parameter counts of this built network (``rmf.sizing.count_report`` of its own tensors): ``total``,
        ``trainable`` / ``frozen`` (the current ``requires_grad`` flags), ``blocks`` (per top-level block), ``parts``
        (per block part), ``never_read`` (UNKNOWN rows of code-indexed relational tensors) and, with the relational
        block, ``stages`` (what trains in the base stage, the relational stage and a joint training)."""
        from ..sizing import count_report

        named = list(self.named_parameters())
        return count_report(
            {n: tuple(p.shape) for n, p in named},
            trainable={n: bool(p.requires_grad) for n, p in named},
        )

    # -- shared forward helpers ------------------------------------------------------------------------------------
    def _resolve_query_bases(self, queries: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        q_psi = self.head.query_columns(queries)
        sb = self.scale_branch
        need_ts = (
            self.scale_encoder is not None
            or self._xs_live()
            or (sb is not None and (bool(sb.skip_names) or sb.slot_w is not None or sb.class_w is not None))
        )
        if not need_ts:
            return q_psi, None
        ts_psi = (
            q_psi if self.cfg.query_basis == "termstruct"
            else termstruct_basis(queries, self.cfg.termstruct_halflives)
        )
        return q_psi, ts_psi

    def _context_valid_mask(self, batch: Mapping[str, torch.Tensor], device: torch.device) -> torch.Tensor:
        """Compute the single shared per-(sample, context) validity mask, including training-time context dropout."""
        ctx_any = batch["ctx_mask"].any(dim=-1) if "ctx_mask" in batch else batch["ctx_any"]
        valid = batch["ctx_valid"] & ~batch["econ_excl"] & ctx_any
        if self.training and self.cfg.context_dropout > 0.0:
            # L4: ONE mask shared by attention, means, scale pool, pair/cross features and n_pooled.
            valid = valid & (torch.rand(valid.shape, device=device) >= self.cfg.context_dropout)
        return valid

    def _zero_scale_context(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        include_cross: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        sb = self.scale_branch
        sc_m = torch.zeros(batch_size, dtype=dtype, device=device)
        sc_diff = torch.zeros(batch_size, dtype=dtype, device=device)
        n_extra = len(sb.extra_stats) + (sb.n_cross if include_cross else 0)
        sc_extra = torch.zeros(batch_size, n_extra, dtype=dtype, device=device) if n_extra else None
        return sc_m, sc_diff, sc_extra

    def _resolve_last_and_own(
        self,
        batch: Mapping[str, torch.Tensor],
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        need_own = self._xs_live() and (self.xs.trunk is not None or self.xs.loc_C is not None)
        need_last = (self.scale_branch is not None and bool(self.scale_branch.skip_names)) or need_own
        if not need_last:
            return None, None
        last_base = last_bar_features(batch["tgt_x"], batch["tgt_mask"])
        own_state = (
            torch.cat([last_base[:, 1:], batch["tgt_q"].to(last_base.dtype)], dim=-1)
            if need_own else None
        )
        return last_base, own_state

    @staticmethod
    def _require_xs_batch(batch: Mapping[str, torch.Tensor], msg: str) -> None:
        if XS_KEYS[0] not in batch or XS_KEYS[1] not in batch:
            raise ValueError(msg)

    def _loc_rel(
        self,
        batch: Mapping[str, torch.Tensor],
        valid: torch.Tensor,
        diag: dict[str, Any],
        *,
        q_psi: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Section 24 L22: relative-signal location shift ``[B,Q]`` under the forward pass's single context mask,
        or ``None`` when off or in ``self`` / ``pooled`` modes.  Adds ``diag["loc_rel_peers"]``."""
        if self.loc_signals is None or self.mode not in ("relational", "placebo"):
            return None
        loc_rel, d = self.loc_signals(batch, valid, q_psi=q_psi)
        diag.update(d)
        return loc_rel

    def _direction_impulse(self, batch: Mapping[str, torch.Tensor], own: torch.Tensor) -> torch.Tensor:
        """Bounded causal reversal signal. Missing observations never become synthetic price moves."""
        z, obs = batch["tgt_pair_z"], batch["tgt_pair_obs"]
        if self.cfg.dir_impulse_shape == "last":
            return torch.where(obs[:, -1], z[:, -1], 0.).to(own).tanh()
        x = batch["tgt_x"][:, -1]
        valid = obs[:, -1] & batch["tgt_mask"][:, -1] & (x[:, 6] > 0) & (x[:, 1] > 0)
        body = (x[:, 2] / (x[:, 1].clamp_min(0.) + .1)).clamp(-1., 1.).to(own)
        return torch.where(valid, body, 0.)

    def _shift(
        self,
        cross_loc: torch.Tensor | None,
        loc_rel: torch.Tensor | None,
        batch: Mapping[str, torch.Tensor] | None = None,
        *,
        q_psi: torch.Tensor | None = None,
        sink: dict | None = None,
    ) -> torch.Tensor | None:
        """Explicit location shift handed to the head: sum of active shifts (``None`` = none).  With
        ``net.loc_own`` (L25) and ``net.loc_funding`` (L31), target-only shifts are added in every mode."""
        if sink is not None:
            sink.update(cross_loc=cross_loc, loc_rel=loc_rel)
        parts = [x for x in (cross_loc, loc_rel) if x is not None]
        if self.loc_own is not None and batch is not None:
            own = self.loc_own(batch, q_psi=q_psi)
            if self.cfg.dir_impulse and (not self.training or not self.cfg.dir_impulse_eval_only):
                # Only the next bar can inherit a temporary closing-price dislocation.
                # In readout-only mode calibration sees the shift but shared training gradients do not.
                signal = self._direction_impulse(batch, own)
                q = batch["queries"]
                immediate = (q[..., 0] == 0) & (q[..., 1] == 1)
                own = own - self.cfg.dir_impulse * signal[:, None] * immediate.to(own.dtype)  # DirectML: float*bool -> bool
            if self.cfg.dir_window_reversal and not self.training:
                signal = _window_reversal(batch["tgt_x"], batch["tgt_mask"]).to(own)
                own = own - self.cfg.dir_window_reversal * signal[:, None] * (batch["queries"][..., 1] == 24).to(own.dtype)
            parts.append(own)
            if sink is not None:
                sink["loc_own"] = own
        if self.loc_funding is not None and batch is not None:
            parts.append(self.loc_funding(batch, q_psi=q_psi))
            if sink is not None:
                sink["loc_funding"] = parts[-1]
        if not parts:
            return None
        out = parts[0]
        for x in parts[1:]:
            out = out + x
        return out

    def _xs_live(self) -> bool:
        """Whether the relational term (L33) runs: block exists and mode reads context (every mode but ``self``)."""
        return self.xs is not None and self.mode != "self"

    def _xs_inputs(
        self,
        batch: Mapping[str, torch.Tensor],
        branch_terms: BoundedBranchTerms | None = None,
        *,
        ts_psi: torch.Tensor | None = None,
        own_state: torch.Tensor | None = None,
        _check_group: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Section 24 L33: ``(xs_term [B,Q], xs_on [B], xs_n [B])`` or three ``None`` when the term does not run.
        ``xs_on = has & (group != 0)`` marks the rows the term is added on (``scale_branch.add_external_terms``)."""
        if not self._xs_live():
            return None, None, None
        self._require_xs_batch(
            batch,
            "net.rel='xs': the batch has no xs_stat / xs_n (build it with data.xs_stats=true)",
        )
        xs_n = batch[XS_KEYS[1]]
        group = batch["tgt_cat"][:, self.xs_col]
        has = xs_n >= int(self.cfg.rel_min_peers)
        if self.xs.trunk is None:
            term = self.xs(batch["queries"], batch[XS_KEYS[0]], group, has, psi=ts_psi,
                           branch_terms=branch_terms, _check_group=_check_group)
        else:  # L36: + peer count and target's own state (target keys only)
            own = own_state if own_state is not None else xs_own_state(batch["tgt_x"], batch["tgt_mask"], batch["tgt_q"])
            term = self.xs(
                batch["queries"], batch[XS_KEYS[0]], group, has,
                psi=ts_psi, xs_n=xs_n, own=own, branch_terms=branch_terms, _check_group=_check_group,
            )
        return term, has & (group != 0), xs_n

    def _rel_location(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        ts_psi: torch.Tensor | None = None,
        own_state: torch.Tensor | None = None,
        _check_group: bool = True,
    ) -> torch.Tensor | None:
        """Causal peer-conditioned signed location, independent of the existing scale-only REL term."""
        if not self._xs_live() or self.xs.loc_B is None:
            return None
        self._require_xs_batch(batch, "net.rel_loc=true requires xs_stat and xs_n")
        group = batch["tgt_cat"][:, self.xs_col]
        has = batch[XS_KEYS[1]] >= int(self.cfg.rel_min_peers)
        own_ret: torch.Tensor | None = None
        if self.xs.loc_C is not None:
            own_ret = (
                own_state[:, 0] if own_state is not None
                else xs_own_state(batch["tgt_x"], batch["tgt_mask"], batch["tgt_q"])[:, 0]
            )
        extra = {}
        if self.xs.loc_R is not None:
            extra = {"xs_n": batch[XS_KEYS[1]],
                     "own": own_state if own_state is not None
                     else xs_own_state(batch["tgt_x"], batch["tgt_mask"], batch["tgt_q"])}
        return self.xs.location(
            batch["queries"], batch[XS_KEYS[0]], group, has,
            psi=ts_psi, own_ret=own_ret, _check_group=_check_group, **extra,
        )

    def _share_rel_location(self, loc_shift, rel_location):
        """``(loc_shift, rel_location)``: with ``rel_loc_shared_bound`` the REL location joins the other signed shifts
        inside the head's common ``mu_bound * tanh`` bound and nothing is added after the head."""
        if rel_location is None or not self.cfg.rel_loc_shared_bound:
            return loc_shift, rel_location
        return (rel_location if loc_shift is None else loc_shift + rel_location), None

    def _encoder_all(
        self,
        batch: Mapping[str, torch.Tensor],
        branch_terms: BoundedBranchTerms | None = None,
        *,
        ts_psi: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """``(scale term [B,Q], shape term [B,3K] | None, loc term [B,Q] | None)`` in one pass."""
        if self.scale_encoder is None:
            return None, None, None
        terms = self.scale_encoder.forward_all_batch(batch, psi=ts_psi)
        if self.patch_scale_encoder is not None:
            size = self.cfg.scale_patch_size
            tokens, valid = return_patches(batch["tgt_x"], batch["tgt_mask"], size)
            queries = batch["queries"]
            coarse, _ = self.patch_scale_encoder(tokens, valid, queries, psi=ts_psi)
            horizon = queries[..., 1].to(coarse.dtype).clamp_min(1)
            weight = (1.0 - (size + 1) / horizon).clamp_min(0)
            terms = (terms[0] + weight * coarse, terms[1], terms[2])
        if branch_terms is not None and (sink := getattr(branch_terms, "contributions", None)) is not None:
            sink.update(scale_enc=terms[0], loc_enc=terms[2])
        if branch_terms is not None and terms[2] is not None and math.isfinite(self.scale_encoder.loc_bound):
            branch_terms["loc_enc"] = (terms[2].detach(), None, self.scale_encoder.loc_bound)
        return terms

    # -- forward ---------------------------------------------------------------------------------------------------
    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        branch_terms: BoundedBranchTerms | None = None,
        _check_xs_group: bool = True,
        _untranslated: bool = False,
    ) -> dict[str, Any]:
        # Keep the single dropout/exclusion mask local to this call, including during checkpoint recomputation.
        out, ctx_valid = self._forward_core(batch, branch_terms=branch_terms, _check_xs_group=_check_xs_group)
        sink = getattr(branch_terms, "contributions", None) if branch_terms is not None else None
        shifted = False
        ext_live = None
        if self.ext_mod is not None and batch.get("ext") is not None:
            # Preserve the zero-init law and its gradients. The projection
            # decides whether the observed row needs unit normalization.
            out["mu"], out["sigma"], ext_live = self.ext_mod(
                batch["ext"], out["mu"], out["sigma"], return_live=True)
        direction_score = None
        if self.dir_core is not None:                 # net.dir_core: separate direction stream (models/dir_core.py)
            use_peers = self.mode in ("relational", "placebo")
            # A pooled head without scale context may leave direction as
            # the only peer consumer. It must still apply context dropout.
            dir_valid = ctx_valid
            if use_peers and self.dir_core.xs is not None and dir_valid is None:
                dir_valid = self._context_valid_mask(batch, out["mu"].device)
            d_mu, d_lg = self.dir_core(batch, dir_valid, out["logits"], out["mu"], out["sigma"],
                                       use_peers=use_peers)
            if self.training and self.dir_core.keep_raw:
                # Keep both original graph edges (including under autocast).
                out["_dir_raw"] = (d_mu,) if d_lg is None else (d_mu, d_lg)
            if self.dir_core.shash and d_lg is not None:
                out["shash_gamma"], d_lg = d_lg, None
            if self.cfg.dir_isolated_shift:
                # Sign-logit units for the auxiliary classifier. The much smaller
                # final shift is measured in units of the finished mixture scale.
                if not _untranslated:  # revision teacher and student compare the same base law
                    direction_score = 8.0 * d_mu.to(out["mu"].dtype)
            else:
                delta = d_mu.to(out["mu"].dtype)
                if self.cfg.dir_core_h_shrink:
                    # net.dir_core_h_shrink: the shift is scaled by h^-1/2 (overlapping h-bar labels carry ~1/h of the
                    # independent support of 1-bar labels: the long-horizon shift is the least supported)
                    delta = delta * batch["queries"][..., 1].to(delta.dtype).clamp_min(1.0).rsqrt()
                if self.cfg.head_scale == "unit":
                    # Bound the translation BEFORE addition. Adding a large common
                    # offset first can round away the separations of the components.
                    mean = (out["logits"].softmax(-1) * out["mu"]).sum(-1)
                    if "_hybrid_offset" in out:
                        mean = mean + out["_hybrid_offset"].squeeze(-1)
                    if batch.get("_cache_unit_factor", False):
                        out["_early_mean"], out["_early_dir"] = mean, delta
                    shift = _bounded_translation(delta, mean, self.cfg.mu_bound)
                else:
                    shift = delta.unsqueeze(-1)
                out["mu"] = out["mu"] + shift
                if self.training and self.dir_core.record_shift:
                    # train.shape_core_detach: the core's translation (no gradient), read by the loss only
                    out["_dir_shift"] = shift.squeeze(-1).detach()
                if sink is not None:
                    sink["dir_core_loc"] = shift.squeeze(-1)
                out.setdefault("diag", {})["dir_core_loc_abs_mean"] = shift.detach().abs().mean()
            if d_lg is not None:
                out["logits"] = out["logits"] + d_lg.to(out["logits"].dtype)
                shifted = True
        if self.regime_mod is None and self.sqf_mod is None and self.skew_mod is None and self.crash_mod is None:
            if shifted or ext_live is not None:
                out = self._renormalise_unit(out, keep_factor=batch.get("_cache_unit_factor", False),
                                             rows=None if shifted else ext_live)
            self._project_shash(out, batch)
            return self._finish(out, batch, direction_score, sink)
        # opt-in heads (rmf.models.regime_head): applied to the final mixture of either head path
        from .regime_head import regime_vector
        rvv = int(self.cfg.regime_vector_version)
        r = regime_vector(batch["tgt_x"][..., 0], batch["tgt_mask"], version=rvv).to(out["mu"].dtype)
        diag = out.setdefault("diag", {})
        if self.regime_mod is not None:
            extra = None
            if (self.cohort_mod is not None and self.mode != "self" and ctx_valid is not None
                    and batch.get("ctx_x") is not None and batch["ctx_x"].shape[1] > 0):
                # the peers every other context path reads: ctx_valid & ~econ_excl & observed (+ context dropout)
                cm = batch["ctx_mask"] & ctx_valid.unsqueeze(-1)
                cx = torch.where(cm.unsqueeze(-1), batch["ctx_x"], torch.zeros_like(batch["ctx_x"]))
                b_, n_, t_ = cm.shape
                rc = regime_vector(cx[..., 0].reshape(b_ * n_, t_), cm.reshape(b_ * n_, t_), version=rvv).to(r.dtype)
                h_ctx = self.regime_mod.embed(rc).reshape(b_, n_, -1)
                extra = self.cohort_mod(self.regime_mod.embed(r), h_ctx, cm.any(-1))
            if sink is not None:
                before_mu, before_sigma = out["mu"], out["sigma"]
            out["mu"], out["sigma"], rpi = self.regime_mod(r, out["mu"], out["sigma"], extra)
            if sink is not None:
                weights = out["logits"].softmax(-1)
                live = weights > 0
                dm = torch.where(live, out["mu"] - before_mu, 0.)
                ds = torch.where(live, out["sigma"].log() - before_sigma.log(), 0.)
                sink.update(regime_loc=(weights * dm).sum(-1), regime_scale=(weights * ds).sum(-1))
            diag["regime_head_pi_mean"] = rpi.detach().mean(0)
            out["regime_pi"] = rpi                    # train.w_regime_balance (load-balancing auxiliary loss)
            shifted = True
        if self.skew_mod is not None:                 # net.conditional_skew: mean / variance preserving
            from .tailguard import apply_conditional_skew
            gam = self.skew_mod(r, batch["queries"][..., 1], batch["queries"][..., 0])
            out["mu"], out["sigma"] = apply_conditional_skew(out["logits"], out["mu"], out["sigma"], gam)
            diag["conditional_skew_gamma_mean"] = gam.detach().mean()
            shifted = True
        if self.crash_mod is not None:                # net.crash_tail: state-conditioned left-tail component
            version = self.crash_mod.regime_version
            r2 = r if rvv == version else regime_vector(batch["tgt_x"][..., 0], batch["tgt_mask"], version=version).to(r.dtype)
            dd = self.crash_mod.drawdown(batch["tgt_x"][..., 0], batch["tgt_mask"], n=self.crash_mod.drawdown_bars,
                                         include_origin=self.cfg.crash_drawdown_origin)
            xs = batch.get("xs_stat") if self.crash_mod.market_weight is not None else None
            market = None if xs is None else xs[..., self.crash_cols].reshape(xs.shape[0], -1)
            out["logits"], out["mu"], out["sigma"], cpi = self.crash_mod(out["logits"], out["mu"], out["sigma"], r2, dd,
                                                                         batch["queries"], market)
            diag["crash_tail_pi_mean"] = cpi.detach().mean()
            shifted = True
        if shifted or ext_live is not None:
            out = self._renormalise_unit(out, keep_factor=batch.get("_cache_unit_factor", False),
                                         rows=None if shifted else ext_live)
        self._project_shash(out, batch)
        if "_hybrid_offset" in out:
            out["mu"] = out["mu"] + out.pop("_hybrid_offset")
        if self.sqf_mod is not None:
            out["sqf_q"], out["sqf_xi"] = self.sqf_mod(r, out["logits"], out["mu"], out["sigma"])
            out["sqf_tau"] = self.sqf_mod.tau
        return self._finish(out, batch, direction_score, sink)

    def _project_shash(self, out, batch):
        if not self.cfg.shash_projected or "shash_gamma" not in out:
            return
        from ..shash import project_mixture, _exact_at_zero
        gamma = out["shash_gamma"]
        mu, sigma, mult = out["mu"], out["sigma"], out["scale_mult"]
        out["mu"], out["sigma"] = project_mixture(out["logits"], mu, sigma, gamma)
        if self.cfg.head_scale == "unit":
            keep = batch.get("_cache_unit_factor", False)
            prev = out.get("_unit_factor")
            offset = out.get("_hybrid_offset")
            self._renormalise_unit(out, keep_factor=keep)
            if offset is not None:
                out["_hybrid_offset"] = _exact_at_zero(gamma.unsqueeze(-1), offset, out["_hybrid_offset"])
            if keep and prev is not None:
                out["_unit_factor"] = prev * out["_unit_factor"]
            out["mu"] = _exact_at_zero(gamma.unsqueeze(-1), mu, out["mu"])
            out["sigma"] = _exact_at_zero(gamma.unsqueeze(-1), sigma, out["sigma"])
            out["scale_mult"] = _exact_at_zero(gamma, mult, out["scale_mult"])

    def _finish(self, out, batch, direction_score, sink=None):
        """The return-unit drift / fitted lag terms (part of the base law), then the isolated direction translation."""
        xs_rev = (self.xs_reversal is not None and self.mode in ("relational", "placebo")
                  and batch.get("xs_stat") is not None)
        lag = self.lag_prior is not None and (not self.training or not self.cfg.dir_lag_prior_eval_only)
        keep = batch.get("_cache_unit_factor", False)
        if keep and (self.ret_drift is not None or lag or direction_score is not None):
            # Frozen REL must apply its candidate before these bounded translations.
            out["_before_finish"] = out["mu"]
            if direction_score is not None:
                out["_requested_direction"] = self.cfg.dir_isolated_shift * direction_score.tanh()
        if self.ret_drift is not None or lag or xs_rev:
            delta = 0.0
            if self.ret_drift is not None:
                delta = self.ret_drift(batch["scale"].to(out["mu"].dtype), out["scale_mult"], batch["queries"][..., 1])
            if lag:
                lag_delta = self.lag_prior(batch["tgt_x"], batch["tgt_mask"], batch["queries"]).to(out["mu"].dtype)
                if keep:
                    out["_requested_lag"] = lag_delta
                delta = delta + lag_delta
            if xs_rev:
                delta = delta + self.xs_reversal(batch["tgt_x"], batch["tgt_mask"], batch["xs_stat"],
                                                 batch["queries"], xs_n=batch["xs_n"],
                                                 min_peers=self.cfg.rel_min_peers).to(out["mu"].dtype)
            mean = (out["logits"].softmax(-1) * out["mu"]).sum(-1)
            bound = self.cfg.mu_bound
            delta = _bounded_translation(delta, mean, bound)
            out["mu"] = out["mu"] + delta
            if "sqf_q" in out:
                out["sqf_q"] = out["sqf_q"] + delta
            out.setdefault("diag", {})["ret_drift_abs_mean"] = delta.detach().abs().mean()
        if direction_score is not None:
            out = self._translate_direction(out, direction_score, sink)
        if self.cfg.long_scale_recovery and not self.training and not batch.get("_fit_location", False):
            # Apply only after ReturnDrift and any other location readout.
            # Rescaling the entire law leaves standardized sign probabilities unchanged.
            extra = _long_scale_adjustment(batch["tgt_x"][:, -1, F_BASE + 1], batch["tgt_mask"][:, -1],
                                           batch["queries"][..., 1])
            mult = out["scale_mult"]
            factor = extra.to(mult).exp()
            out["scale_mult"] = (mult * factor).clamp_max(math.exp(self.cfg.sigma_term_clip))
            if batch.get("_cache_unit_factor", False):
                out["_scale_reserve"] = factor
        return out

    def _translate_direction(self, out, score, sink=None):
        """Translate the finished distribution without changing any mixture weight, width or centred moment."""
        base = out["mu"]
        mean = (out["logits"].softmax(-1) * base).sum(-1)
        delta = self.cfg.dir_isolated_shift * score.tanh()
        bound = self.cfg.mu_bound
        delta = _bounded_translation(delta, mean, bound)
        out["mu"] = base + delta
        if sink is not None:
            sink["dir_core_loc"] = delta.squeeze(-1)
        out.setdefault("diag", {})["dir_core_loc_abs_mean"] = delta.detach().abs().mean()
        if "sqf_q" in out:
            if self.training:
                out["dir_base_q"] = out["sqf_q"]
            out["sqf_q"] = out["sqf_q"] + delta
        if self.training:
            out["dir_base_mu"] = base
            out["dir_score"] = score
        return out

    def _renormalise_unit(self, out: dict, *, keep_factor=False, rows=None) -> dict:
        """head_scale="unit" (Var(z) = 1): after the opt-in shifts, rescale the mixture back to unit variance about
        its mean and move the factor into ``scale_mult`` -- with the head's own bounds: the centred shape gets the
        head's two floor-protected rescalings (sigma >= sigma_floor), the mean is clamped to [-mu_bound, mu_bound]
        (|E[z]| <= mu_bound; the identity inside, so zero-output opt-in blocks leave the parent's mixture unchanged --
        1.25.x / 1.26.0 applied a second ``mu_bound * tanh(m / mu_bound)`` that moved it) and ``scale_mult`` stays
        inside exp(+-sigma_term_clip) when the network has a scale branch."""
        if self.cfg.head_scale != "unit":
            return out
        floor = float(self.head.sigma_floor)
        w = torch.softmax(out["logits"], -1)
        from .tailguard import _active_parameters
        mu, sg = _active_parameters(out["logits"], out["mu"], out["sigma"])
        m = (w * mu).sum(-1, keepdim=True)
        mu_c = mu - m
        total = torch.ones_like(m)
        for _ in range(2):
            s = torch.sqrt((w * (sg * sg + mu_c * mu_c)).sum(-1, keepdim=True).clamp_min(1e-12))
            mu_c, sg, total = mu_c / s, (sg / s).clamp_min(floor), total * s
        s = torch.sqrt((w * (sg * sg + mu_c * mu_c)).sum(-1, keepdim=True).clamp_min(1e-12))
        mu_c, sg, total = mu_c / s, (sg / s).clamp_min(floor), total * s
        b = float(self.cfg.mu_bound)
        base_mean = (m / total).clamp(-b, b)
        mu_out = mu_c + base_mean
        if "_hybrid_offset" in out:
            # Transfer the offset into the new units with the same mean bound.
            # No subtraction of two shifted float32 component means enters sg.
            m = m + out["_hybrid_offset"]
            out["_hybrid_offset"] = (m / total).clamp(-b, b) - base_mean
        if rows is not None:
            # With no external observation, preserve the same law as an absent branch.
            # Reapplying the floor after tail expansion can otherwise move these rows.
            live = rows.unsqueeze(-1)  # [batch, query, 1]
            mu_out = torch.where(live, mu_out, out["mu"])
            sg = torch.where(live, sg, out["sigma"])
            total = torch.where(live, total, 1.)
        out["mu"], out["sigma"] = mu_out, sg
        if "_dir_shift" in out:          # train.shape_core_detach: the translation in the renormalised units
            ts = total.squeeze(-1).detach()
            out["_dir_shift"] = out["_dir_shift"] / (ts if rows is None else torch.where(live.squeeze(-1), ts, 1.))
        if keep_factor:
            out["_unit_factor"] = total.squeeze(-1)
            # A common location shift precedes this clamp and variance transfer.
            raw_mean = m / total
            out["_unit_mean"] = raw_mean.squeeze(-1)
            out["_unit_live"] = (torch.ones_like(raw_mean, dtype=torch.bool) if rows is None else live).squeeze(-1)
        mult = out["scale_mult"] * total.squeeze(-1).to(out["scale_mult"].dtype)
        if self.scale_branch is not None:
            c = float(self.cfg.sigma_term_clip)
            mult = mult.clamp(math.exp(-c), math.exp(c))
        out["scale_mult"] = mult if rows is None else torch.where(live.squeeze(-1), mult, out["scale_mult"])
        return out

    def _forward_core(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        branch_terms: BoundedBranchTerms | None = None,
        _check_xs_group: bool = True,
    ) -> tuple[dict[str, Any], torch.Tensor | None]:
        if self.cfg.head_shape in POOLED_HEAD_SHAPES:
            out, peers = self._forward_pooled_head(batch, branch_terms=branch_terms, _check_xs_group=_check_xs_group)
            if self.cfg.tailguard:
                # Fixed research law. Native config persists the choice, so fit, reload, calibration,
                # EMA evaluation and serving all use the same 2K density, with K learned components.
                if self.learned_tail is not None:
                    out["logits"], out["mu"], out["sigma"], nu, pi = self.learned_tail(
                        out["logits"], out["mu"], out["sigma"], batch["queries"][..., 1])
                    out["diag"]["tail_nu_mean"] = nu.detach().mean()
                    if pi is not None:
                        out["diag"]["regime_pi_mean"] = pi.detach().mean(0)
                else:
                    from .tailguard import expand_mixture
                    out["logits"], out["mu"], out["sigma"] = expand_mixture(out["logits"], out["mu"], out["sigma"])
            return out, peers

        cfg, mode = self.cfg, self.mode
        is_c = self.ctx_attn is not None
        scales = cfg.summary_scales if is_c else None
        tgt_x, tgt_mask, tgt_q, tgt_cat = batch["tgt_x"], batch["tgt_mask"], batch["tgt_q"], batch["tgt_cat"]
        queries = batch["queries"]
        q_psi, ts_psi = self._resolve_query_bases(queries)
        b = tgt_x.shape[0]
        enc = self.encoder.encode(tgt_x, tgt_mask, tgt_q, tgt_cat, scales=scales, chunk=self.encode_chunk)
        s_t, tok_t = enc if is_c else (enc, None)
        dev, dt = s_t.device, s_t.dtype

        c_extra = None
        idx = valid_sel = None
        sc_m = sc_diff = sc_extra = None
        cross_delta = cross_loc = None
        loc_rel = None
        cross_diag: dict[str, Any] = {}

        if mode == "self":
            peers = None
            S_c = s_t.unsqueeze(1)
            valid = torch.ones(b, 1, dtype=torch.bool, device=dev)
            n_feat = torch.zeros(b, dtype=dt, device=dev)
            n_pooled = torch.zeros(b, dtype=torch.int32, device=dev)
            if is_c:
                e = torch.zeros(b, 1, self.n_pair, dtype=dt, device=dev)
                c_extra, _, _ = self.ctx_attn(s_t, tok_t.unsqueeze(1), e, valid)
            n_att = torch.zeros(b, dtype=torch.int32, device=dev)
            method = "self"
            if self.scale_branch is not None:
                sc_m, sc_diff, sc_extra = self._zero_scale_context(b, dt, dev, include_cross=True)
        elif not cfg.context_fusion and mode != "pooled":
            # L13 "cross-only": fusion and scale pool see target alone; context enters through cross channel only.
            peers = valid = self._context_valid_mask(batch, dev)
            n_pooled = valid.sum(1).to(torch.int32)
            n_att = torch.zeros(b, dtype=torch.int32, device=dev)
            method = "cross_only"
            cross_delta, cross_loc, cross_scale, cross_diag = self.cross(s_t, batch, valid, tgt_q, q_psi=q_psi)
            loc_rel = self._loc_rel(batch, valid, cross_diag, q_psi=q_psi)
            if self.scale_branch is not None:
                sc_m, sc_diff, extra_zeros = self._zero_scale_context(b, dt, dev, include_cross=False)
                sc_extra = cross_scale if extra_zeros is None else torch.cat([extra_zeros, cross_scale], dim=-1)
            S_c = s_t.unsqueeze(1)
            valid = torch.ones(b, 1, dtype=torch.bool, device=dev)
            n_feat = torch.zeros(b, dtype=dt, device=dev)
        else:
            ctx_x, ctx_mask, ctx_q, ctx_cat = batch["ctx_x"], batch["ctx_mask"], batch["ctx_q"], batch["ctx_cat"]
            nc, lc = ctx_x.shape[1], ctx_x.shape[2]
            d = cfg.d_model
            peers = valid = self._context_valid_mask(batch, dev)
            if nc == 0:
                S_c = s_t.new_zeros((b, 0, d))
                tok_c = s_t.new_zeros((0, len(cfg.summary_scales), d)) if is_c else None
            else:
                m_eff = ctx_mask & valid.unsqueeze(-1)
                x_eff = torch.where(m_eff.unsqueeze(-1), ctx_x, torch.zeros_like(ctx_x))
                q_eff = torch.where(valid.unsqueeze(-1), ctx_q, torch.zeros_like(ctx_q))
                cat_eff = torch.where(valid.unsqueeze(-1), ctx_cat, torch.zeros_like(ctx_cat))
                enc_c = self.encoder.encode(
                    x_eff.reshape(b * nc, lc, cfg.n_features),
                    m_eff.reshape(b * nc, lc),
                    q_eff.reshape(b * nc, cfg.n_q),
                    cat_eff.reshape(b * nc, N_CAT),
                    scales=scales,
                    chunk=self.encode_chunk,
                )
                s_c, tok_c = enc_c if is_c else (enc_c, None)
                S_c = s_c.reshape(b, nc, d)
            n_pooled = valid.sum(1).to(torch.int32)
            n_feat = None
            n_att = torch.zeros(b, dtype=torch.int32, device=dev)
            method = "pool_all"
            if self.scale_branch is not None:
                if cfg.context_pool == "none":
                    sc_m, sc_diff, sc_extra = self._zero_scale_context(b, dt, dev, include_cross=False)
                else:
                    sc_m, sc_diff = ScaleBranch.context_terms(batch["ctx_scale_state"], valid, batch["tgt_scale_state"])
                    sc_extra = self.scale_branch.pool_stats(batch["ctx_scale_state"], valid)
            if self.cross is not None:
                if mode == "pooled":  # 'pooled' = masked means only: cross channel is off
                    cross_scale = torch.zeros(b, cfg.n_cross_scale, dtype=dt, device=dev)
                else:
                    cross_delta, cross_loc, cross_scale, cross_diag = self.cross(s_t, batch, valid, tgt_q, q_psi=q_psi)
                if self.scale_branch is not None:
                    sc_extra = cross_scale if sc_extra is None else torch.cat([sc_extra, cross_scale], dim=-1)
            loc_rel = self._loc_rel(batch, valid, cross_diag, q_psi=q_psi)
            if is_c and mode != "pooled":
                tok = tok_c.reshape(b, nc, len(cfg.summary_scales), d)
                tok = torch.where(valid[:, :, None, None], tok, torch.zeros_like(tok))
                e = pair_features(
                    batch["pair_z"], batch["pair_obs"], batch["tgt_pair_z"], batch["tgt_pair_obs"],
                    batch["ctx_dt"], batch["ctx_bar"], cfg.lead_lags, cfg.pair_shrinkage,
                )
                e = torch.where(valid.unsqueeze(-1), e, torch.zeros_like(e))
                c_extra, idx, valid_sel = self.ctx_attn(s_t, tok, e, valid)
                n_att = valid_sel.sum(1).to(torch.int32)
                method = "full_scan"
            if mode == "pooled":
                method = "pooled_mean"

        if mode == "pooled":
            h, g, _ = self._fuse_pooled(s_t, S_c, valid, tgt_q, n_feat)
        else:
            h, g, _ = self.fusion(s_t, S_c, valid, tgt_q, n_feat=n_feat, c_extra=c_extra)
        if cross_delta is not None:
            h = h + cross_delta

        last_base, own_state = self._resolve_last_and_own(batch)
        enc_term, enc_shape, enc_loc = self._encoder_all(batch, branch_terms, ts_psi=ts_psi)
        sink = getattr(branch_terms, "contributions", None) if branch_terms is not None else None
        loc_shift = self._shift(cross_loc, loc_rel, batch, q_psi=q_psi, sink=sink)
        if enc_loc is not None:
            loc_shift = enc_loc if loc_shift is None else (loc_shift + enc_loc)

        rel_location = self._rel_location(batch, ts_psi=ts_psi, own_state=own_state, _check_group=_check_xs_group)
        if sink is not None:
            sink["xs_loc"] = rel_location
        loc_shift, rel_location = self._share_rel_location(loc_shift, rel_location)
        logits, mu, sigma = self.head(h, queries, tgt_q, loc_shift, shape_add=enc_shape, q_psi=q_psi)
        if rel_location is not None:
            mu = mu + rel_location.unsqueeze(-1)

        diag: dict[str, Any] = {
            "n_params": self.n_params(),
            "n_pooled": n_pooled,
            "n_attended": n_att,
            "selection_method": method,
            "gate_mean": g.detach().mean(),
            "gate": g,
        }
        diag.update(cross_diag)
        if idx is not None:
            diag["selected_idx"] = idx
            diag["selected_valid"] = valid_sel
        scale_mult = self._scale_mult(
            batch, logits, sc_m, sc_diff, sc_extra, diag, enc_term,
            branch_terms=branch_terms, q_psi=q_psi, ts_psi=ts_psi,
            last_base=last_base, own_state=own_state, _check_xs_group=_check_xs_group,
        )
        return {"logits": logits, "mu": mu, "sigma": sigma, "scale_mult": scale_mult, "diag": diag}, peers

    def _scale_mult(
        self,
        batch: Mapping[str, torch.Tensor],
        logits: torch.Tensor,
        sc_m: torch.Tensor | None,
        sc_diff: torch.Tensor | None,
        sc_extra: torch.Tensor | None,
        diag: dict[str, Any],
        enc_term: torch.Tensor | None = None,
        *,
        branch_terms: BoundedBranchTerms | None = None,
        q_psi: torch.Tensor | None = None,
        ts_psi: torch.Tensor | None = None,
        last_base: torch.Tensor | None = None,
        own_state: torch.Tensor | None = None,
        _check_xs_group: bool = True,
    ) -> torch.Tensor:
        """``scale_mult [B,Q]``: 1 for B / C, the family-D scale branch otherwise (adds ``diag["scale_f_mean"]``).
        ``enc_term`` (L34) and the relational term (L33; adds ``diag["xs_n"]``) both enter ``f_sigma`` before clamp."""
        tgt_x, tgt_mask = batch["tgt_x"], batch["tgt_mask"]
        sb = self.scale_branch
        if sb is None:
            return torch.ones(tgt_x.shape[0], batch["queries"].shape[1], dtype=logits.dtype, device=logits.device)
        if sb.n_ratio == F_EXTRA:
            raw_ratios = tgt_x[:, -1, F_BASE:F_BASE + F_EXTRA]
            ratios = torch.where(tgt_mask[:, -1].bool().unsqueeze(-1), raw_ratios, torch.zeros_like(raw_ratios))
        else:
            ratios = batch["tgt_scale_state"].unsqueeze(-1)
        # L17: explicit skip reads the target's last visible bar only (identical in every mode)
        last_x = (last_base if last_base is not None else last_bar_features(tgt_x, tgt_mask)) if sb.skip_names else None
        if last_x is not None and sb.skip_q:  # L28: + target query scalars
            last_x = torch.cat([last_x, batch["tgt_q"].to(last_x.dtype)], dim=-1)
        slot_g = batch[SLOT_KEY] if sb.slot_w is not None else None        # L29: target-only, every mode
        cls = batch["tgt_cat"][:, 0] if sb.class_w is not None else None   # L30: target-only, every mode
        xs_term, xs_on, xs_n = self._xs_inputs(
            batch, branch_terms, ts_psi=ts_psi, own_state=own_state, _check_group=_check_xs_group,
        )
        if xs_n is not None:
            diag["xs_n"] = xs_n
        if sb.path_signature_weight is not None:
            signature = signature_scale_term(
                tgt_x[..., 0], tgt_mask, batch["queries"][..., 1], sb.path_signature_weight,
            )
            enc_term = signature if enc_term is None else enc_term + signature
        if self.scale_extras is not None:                 # net.scale_nrm_agg / net.spectral_regime_feats
            extra_t = self.scale_extras(tgt_x, tgt_mask, batch["queries"][..., 1])
            enc_term = extra_t if enc_term is None else enc_term + extra_t.to(enc_term.dtype)
        f_sigma, scale_mult = sb(
            batch["queries"], ratios, batch["tgt_q"], sc_m, sc_diff, sc_extra, last_x,
            slot_g=slot_g, cls=cls, enc_term=enc_term, xs_term=xs_term, xs_on=xs_on,
            q_psi=q_psi, ts_psi=ts_psi,
        )
        if self.cfg.variance_persistence:
            f_sigma, scale_mult = persistent_scale(
                f_sigma, ratios[:, 1], tgt_mask[:, -1], batch["queries"], sb.clip, self.cfg.persistence_bar_seconds,
            )
            if batch.get("_cache_unit_factor", False):
                from .persistent_scale import persistence_fraction
                diag["_persistent_f"] = f_sigma
                diag["_loading_gain"] = 1. - persistence_fraction(batch["queries"][..., 1].float(), tgt_mask[:, -1])
        diag["scale_f_mean"] = f_sigma.detach().mean()
        return scale_mult

    def _hybrid_shape_term(
        self,
        batch: Mapping[str, torch.Tensor],
        valid: torch.Tensor | None,
        *,
        q_psi: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Bounded shape and optional location terms from the same causal fused state."""
        tgt_x, tgt_mask, tgt_q, tgt_cat = batch["tgt_x"], batch["tgt_mask"], batch["tgt_q"], batch["tgt_cat"]
        b = tgt_x.shape[0]
        d = self.cfg.d_model
        empty_context = valid is None or valid.shape[1] == 0

        if empty_context:
            target = self.encoder.encode(tgt_x, tgt_mask, tgt_q, tgt_cat, chunk=self.encode_chunk)
            context = target.unsqueeze(1)
            valid = torch.zeros((b, 1), dtype=torch.bool, device=target.device)
        elif self.training and self.compact_hybrid_context:
            ctx_x = batch["ctx_x"]
            n, length, width = ctx_x.shape[1:]
            # Apply the shared context mask before the expensive TCN, then scatter back into peer slots for fusion.
            indices = valid.reshape(-1).nonzero(as_tuple=True)[0]
            if indices.numel() == 0:
                target = self.encoder.encode(tgt_x, tgt_mask, tgt_q, tgt_cat, chunk=self.encode_chunk)
                context = target.new_zeros((b, n, d))
            else:
                cx_sel = ctx_x.reshape(b * n, length, width).index_select(0, indices)
                cm_sel = batch["ctx_mask"].reshape(b * n, length).index_select(0, indices)
                cq_sel = batch["ctx_q"].reshape(b * n, self.cfg.n_q).index_select(0, indices)
                cc_sel = batch["ctx_cat"].reshape(b * n, N_CAT).index_select(0, indices)
                if tgt_x.device.type == "cuda" and length == tgt_x.shape[1]:
                    encoded = self.encoder.encode(
                        torch.cat([tgt_x, cx_sel], dim=0),
                        torch.cat([tgt_mask, cm_sel], dim=0),
                        torch.cat([tgt_q, cq_sel], dim=0),
                        torch.cat([tgt_cat, cc_sel], dim=0),
                        chunk=self.encode_chunk,
                    )
                    target, ctx_enc = encoded[:b], encoded[b:]
                else:
                    target = self.encoder.encode(tgt_x, tgt_mask, tgt_q, tgt_cat, chunk=self.encode_chunk)
                    ctx_enc = self.encoder.encode(cx_sel, cm_sel, cq_sel, cc_sel, chunk=self.encode_chunk)
                context = target.new_zeros((b * n, d)).index_put(
                    (indices,), ctx_enc.to(target.dtype),
                ).reshape(b, n, d)
        else:
            ctx_x = batch["ctx_x"]
            n, length, width = ctx_x.shape[1:]
            mask = batch["ctx_mask"] & valid.unsqueeze(-1)
            ctx_q, ctx_cat = batch["ctx_q"], batch["ctx_cat"]
            q = torch.where(valid.unsqueeze(-1), ctx_q, torch.zeros_like(ctx_q))
            cat = torch.where(valid.unsqueeze(-1), ctx_cat, torch.zeros_like(ctx_cat))
            if tgt_x.device.type == "cuda" and length == tgt_x.shape[1]:
                encode = self.encoder.encode
                if self._reuse_rocm_eval_peers and not self.training and not torch.is_grad_enabled():
                    from ._eval_peer_tcn_rocm import encode_eval_peers
                    encode = partial(encode_eval_peers, self.encoder, model_training=self.training)
                encoded = encode(
                    torch.cat([tgt_x, ctx_x.reshape(b * n, length, width)], dim=0),
                    torch.cat([tgt_mask, mask.reshape(b * n, length)], dim=0),
                    torch.cat([tgt_q, q.reshape(b * n, self.cfg.n_q)], dim=0),
                    torch.cat([tgt_cat, cat.reshape(b * n, N_CAT)], dim=0),
                    chunk=self.encode_chunk,
                )
                target = encoded[:b]
                context = encoded[b:].reshape(b, n, d)
            else:
                target = self.encoder.encode(tgt_x, tgt_mask, tgt_q, tgt_cat, chunk=self.encode_chunk)
                peer_inputs = (
                    ctx_x.reshape(b * n, length, width),
                    mask.reshape(b * n, length),
                    q.reshape(b * n, self.cfg.n_q),
                    cat.reshape(b * n, N_CAT),
                )
                if (self._research_deduplicate_eval_peers
                        and ctx_x.device.type == "cpu"
                        and ctx_x.dtype == torch.float32
                        and not self.training
                        and not torch.is_grad_enabled()):
                    from ._eval_peer_tcn_research import encode_eval_peers
                    encoded = encode_eval_peers(
                        self.encoder, *peer_inputs, chunk=self.encode_chunk, model_training=self.training,
                    )
                else:
                    encoded = self.encoder.encode(*peer_inputs, chunk=self.encode_chunk)
                context = encoded.reshape(b, n, d)

        if self.mode == "pooled":
            fused, gate, _ = self._fuse_pooled(target, context, valid, tgt_q, None)
        elif (self.mode == "self"
                and empty_context
                and target.device.type == "cpu"
                and not self.training
                and not self.fusion.training
                and not torch.is_grad_enabled()):
            # Do not skip attention in training: its dropout advances RNG even for an empty set.
            fused, gate, _ = self.fusion(target, context, valid, tgt_q, empty_inference=True)
        else:
            fused, gate, _ = self.fusion(target, context, valid, tgt_q)

        location = None if self.hybrid_loc is None else self.hybrid_loc(fused, batch["queries"], q_psi=q_psi)
        raw = self.hybrid_shape(fused)
        if self.cfg.hybrid_norm_readout:
            raw = raw * (self.cfg.d_model ** -0.5)
        sh_bound = float(self.cfg.hybrid_shape_bound)
        if self.cfg.shape_horizon_mode == "off":
            return _bounded_tanh(raw, sh_bound), gate, location

        # The mirrored head reads only the first half of each logit, mean and width block.
        k = self.cfg.mixture_k
        live, contrast = raw.reshape(b, 3, k).split(k // 2, dim=-1)
        h = batch["queries"][..., 1].to(raw.dtype).clamp_min(1.0)  # native target bars, h >= 1
        tau = (2.0 / torch.sqrt(h) - 1.0)[..., None, None]
        pre = live[:, None] + tau * contrast[:, None]
        mixed = _bounded_tanh(pre, sh_bound)
        return torch.cat((mixed, torch.zeros_like(mixed)), dim=-1).flatten(2), gate, location

    def _forward_pooled_head(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        branch_terms: BoundedBranchTerms | None = None,
        _check_xs_group: bool = True,
    ) -> tuple[dict[str, Any], torch.Tensor | None]:
        """Compute pooled GMM parameters and the scale and location paths under one shared context mask.

        The hybrid head adds the encoded sequence residual using the same mask.  The pooled head reads only context
        statistics and validity; its reduced batch uses ``ctx_any`` in place of ``ctx_mask.any(-1)``.
        """
        cfg, mode, sb = self.cfg, self.mode, self.scale_branch
        queries, tgt_q = batch["queries"], batch["tgt_q"]
        b, dev, dt = queries.shape[0], queries.device, queries.dtype
        q_psi, ts_psi = self._resolve_query_bases(queries)
        pool = sb.has_mlp  # the MLP is the only reader of m_sigma / diff / L3b / L11 shock summaries

        sc_m = sc_diff = sc_extra = None
        cross_loc = loc_rel = None
        cross_diag: dict[str, Any] = {}
        sequence_valid = None
        n_att = torch.zeros(b, dtype=torch.int32, device=dev)

        # net.context_pool="none" (L33): when neither sequence fusion, cross channel nor relative signals
        # run either, no context array is read at all; context enters solely through the relational term.
        sequence_context = self.hybrid_shape is not None and (cfg.context_fusion or mode == "pooled")
        no_ctx = (
            mode != "self"
            and not sequence_context
            and cfg.context_pool == "none"
            and not (self.cross is not None and mode != "pooled")
            and not (self.loc_signals is not None and mode in ("relational", "placebo"))
        )

        peers = None
        if mode == "self" or no_ctx:
            n_pooled = torch.zeros(b, dtype=torch.int32, device=dev)
            method = "self" if mode == "self" else "none"
            if no_ctx and self._xs_live():
                if XS_KEYS[1] not in batch:
                    raise ValueError(
                        "net.rel='xs': the batch has no xs_stat / xs_n (build it with data.xs_stats=true)"
                    )
                n_pooled = batch[XS_KEYS[1]].to(torch.int32)
                method = "xs_market"
            if pool:
                sc_m, sc_diff, sc_extra = self._zero_scale_context(b, dt, dev, include_cross=True)
        else:
            peers = valid = self._context_valid_mask(batch, dev)
            n_pooled = valid.sum(1).to(torch.int32)
            if sequence_context:
                sequence_valid = valid
            cross_only = not cfg.context_fusion and mode != "pooled"  # L13: scale pool sees target alone
            method = "cross_only" if cross_only else ("pooled_mean" if mode == "pooled" else "pool_all")
            cross_scale = None
            if self.cross is not None:
                if mode == "pooled":  # 'pooled' = masked means only: cross channel is off
                    cross_scale = torch.zeros(b, cfg.n_cross_scale, dtype=dt, device=dev)
                else:
                    _, cross_loc, cross_scale, cross_diag = self.cross(None, batch, valid, tgt_q, q_psi=q_psi)
            loc_rel = self._loc_rel(batch, valid, cross_diag, q_psi=q_psi)
            if pool:
                if cross_only or cfg.context_pool == "none":
                    sc_m, sc_diff, sc_extra = self._zero_scale_context(b, dt, dev, include_cross=False)
                else:
                    sc_m, sc_diff = ScaleBranch.context_terms(batch["ctx_scale_state"], valid, batch["tgt_scale_state"])
                    sc_extra = sb.pool_stats(batch["ctx_scale_state"], valid)
                if cross_scale is not None:
                    sc_extra = cross_scale if sc_extra is None else torch.cat([sc_extra, cross_scale], dim=-1)

        last_base, own_state = self._resolve_last_and_own(batch)
        enc_term, enc_shape, enc_loc = self._encoder_all(batch, branch_terms, ts_psi=ts_psi)
        sink = getattr(branch_terms, "contributions", None) if branch_terms is not None else None
        loc_shift = self._shift(cross_loc, loc_rel, batch, q_psi=q_psi, sink=sink)
        if enc_loc is not None:
            loc_shift = enc_loc if loc_shift is None else (loc_shift + enc_loc)

        gate = None
        translation = None
        if self.hybrid_shape is not None:
            shape_term, gate, hybrid_loc = self._hybrid_shape_term(batch, sequence_valid, q_psi=q_psi)
            if enc_shape is not None and shape_term.ndim == 3:
                enc_shape = enc_shape.unsqueeze(1)
            enc_shape = shape_term if enc_shape is None else enc_shape + shape_term
            if hybrid_loc is not None:
                if sink is not None:
                    sink["hybrid_loc"] = hybrid_loc
                # CrashTail adds its component relative to the mixture mean. A common
                # translation must not change the variance (or the scale gradient).
                # Carry just the bounded location difference through the equivariant
                # path, leaving the zero-readout baseline exactly as it was.
                if (self.crash_mod is not None and cfg.head_scale == "unit" and cfg.drift_mode == "zero"
                        and self.regime_mod is None and self.ext_mod is None and not cfg.tailguard):
                    translation = hybrid_loc
                else:
                    loc_shift = hybrid_loc if loc_shift is None else loc_shift + hybrid_loc

        rel_location = self._rel_location(batch, ts_psi=ts_psi, own_state=own_state, _check_group=_check_xs_group)
        if sink is not None:
            sink["xs_loc"] = rel_location
        loc_shift, rel_location = self._share_rel_location(loc_shift, rel_location)
        logits, mu, sigma = self.head(
            None,
            queries,
            tgt_q if (self.head.shape_state_w is not None or self.head.shape_mlp_w1 is not None) else None,
            loc_shift,
            shape_add=enc_shape,
            q_psi=q_psi,
        )
        if rel_location is not None:
            mu = mu + rel_location.unsqueeze(-1)

        diag: dict[str, Any] = {
            "n_params": self.n_params(),
            "n_pooled": n_pooled,
            "n_attended": n_att,
            "selection_method": method,
        }
        if gate is not None:
            diag["gate"] = gate
            diag["gate_mean"] = gate.detach().mean()
        diag.update(cross_diag)

        scale_mult = self._scale_mult(
            batch, logits, sc_m, sc_diff, sc_extra, diag, enc_term,
            branch_terms=branch_terms, q_psi=q_psi, ts_psi=ts_psi,
            last_base=last_base, own_state=own_state, _check_xs_group=_check_xs_group,
        )
        out = {"logits": logits, "mu": mu, "sigma": sigma, "scale_mult": scale_mult, "diag": diag}
        if translation is not None:
            bound = self.head.mu_bound
            if loc_shift is None:
                offset = bound * torch.tanh(translation / bound)
            else:
                offset = (bound * torch.tanh((loc_shift + translation) / bound)
                          - bound * torch.tanh(loc_shift / bound))
            out["_hybrid_offset"] = offset.unsqueeze(-1)
        return out, peers

    def _fuse_pooled(
        self,
        s_t: torch.Tensor,
        S_c: torch.Tensor,
        valid: torch.Tensor,
        q_t: torch.Tensor,
        n_feat: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """'pooled' mode: same weights, attention bypassed (c = 0), only masked mean m reaches the gate/MLP."""
        fu = self.fusion
        vf = valid.to(S_c.dtype)
        n_valid = vf.sum(1)
        S_z = torch.where(valid.unsqueeze(-1), S_c, torch.zeros_like(S_c))
        m = S_z.sum(1) / n_valid.clamp_min(1.0).unsqueeze(-1)
        c = torch.zeros_like(m)
        n_in = n_valid if n_feat is None else n_feat
        g = torch.sigmoid(fu.gate(torch.cat([s_t, c, m, q_t], dim=-1)))
        upd = fu.mlp2(fu.drop(F.silu(fu.mlp1(torch.cat([s_t, c, m, torch.log1p(n_in).unsqueeze(-1)], dim=-1)))))
        return s_t + g * upd, g, n_valid


# =============================================================================
# Output Standardisation
# =============================================================================

def effective_scale(batch: Mapping[str, Any], out: Mapping[str, Any]) -> torch.Tensor | np.ndarray:
    """``batch["scale"] * out["scale_mult"]``: the standardiser of the output mixture (z = y / effective_scale).

    Torch inputs return a torch tensor in the batch dtype (B, C: multiplication by exactly 1, so bit-identical to
    ``scale``); numpy ``scale`` returns a float64 numpy array (``scale_mult`` may then be a tensor or an array).
    The single place where the family-D scale branch enters log-return space."""
    sc, mult = batch["scale"], out["scale_mult"]
    if torch.is_tensor(sc):
        return sc * mult.to(sc.dtype)
    m = mult.detach().cpu().double().numpy() if torch.is_tensor(mult) else np.asarray(mult, dtype=np.float64)
    return np.asarray(sc, dtype=np.float64) * m
