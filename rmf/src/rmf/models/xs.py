"""The relational term of the scale branch.

    f_sigma[b, q] += has[b] * sum_s xs_stat[b, s] * (B[g_b, s, :] . psi(d_q, h_q) )

``xs_stat [B, S]`` = the same-market leave-one-out statistics of the peers' last visible bars (``rmf.xs``; 0 where the row
has fewer than ``net.rel_min_peers`` peers), ``g_b`` = the target's market group code (the calendar code in the artifact's
vocabulary, 0 = UNKNOWN), ``has[b] = xs_n[b] >= net.rel_min_peers``, ``psi`` = the five-member term-structure basis
(``fourier.termstruct_basis``, "termstruct-v1").  ``B [n_groups, S, M]`` -- one loading per market, smooth in ``(d, h)`` --
is the only parameter and is zero-initialised (no random draw), so a network with the term starts exactly at the network
without it.

Guarantees (tests: ``rmf/tests/test_xs_term.py``):

* a row with ``has = False`` or ``g = 0`` (UNKNOWN) contributes exactly 0, whatever ``xs_stat`` and ``B`` hold (including
  non-finite entries on inactive rows or row 0);
* row 0 of ``B`` never receives a gradient (it is masked out with ``torch.where`` against a constant 0);
* a group that is not trainable (:meth:`XsTerm.set_trainable_groups`, the support rule of ``train.rel_min_group_rows``)
  is FROZEN: its loading still contributes (so a parent's loading survives an update) but receives a gradient of exactly
  0 from the output and from :meth:`XsTerm.l2_penalty`; starting from the zero initialisation it therefore stays exactly
  0 under any optimiser whose update is zero for a zero gradient.  Decoupled weight decay (AdamW ``weight_decay > 0``)
  also leaves a zero loading at zero, but would shrink a frozen NON-zero loading: give the term's parameter group
  ``weight_decay=0`` and use :meth:`XsTerm.l2_penalty` (``train.rel_l2``) for the shrinkage towards zero;
* the trainable mask is not part of the state dict (a non-persistent buffer): the artifact gains the one tensor ``B``.
  A freshly built network marks every known market trainable; what a trained REL artifact admits is its acceptance
  policy (``rmf.rel_acceptance``, carried in the artifact's meta), which every warm start of the trainer applies through
  :meth:`XsTerm.set_trainable_groups` plus a restore of the pinned rows after each optimiser step (see also
  :meth:`XsTerm.pinned_state` and :meth:`XsTerm.restore_pinned`).

Adding an exact ``+0.0`` leaves every finite ``f_sigma`` unchanged; the only bit that can differ from the network without
the term is the sign of an ``f_sigma`` that is exactly ``-0.0`` (it becomes ``+0.0``), which ``exp`` maps to the same 1.

The block with a hidden dimension (``hidden > 0``; ``net.rel_hidden``; default off)
---------------------------------------------------------------------------------------------------------------
The loading ``B`` is linear in the market statistics and has no width: its size is ``n_groups * S * M`` whatever the
model's capacity is, and it cannot represent that the effect of the market state depends on the target's own state.  With
``hidden = W > 0`` a second term is added at the same place, under the same guarantees:

    x[b]        = [xs_stat[b] (S),  log1p(xs_n[b]) (1),  own[b] (n_own) ]            0 in every column where not ``on``
    u[b]        = LayerNorm(trunk(x[b]) )                                            trunk: SiLU(Linear(n_in -> W)), then
                                                                                      ``layers - 1`` pre-norm residual layers
    raw[b, q]   = sum_w sum_m u[b, w] * R[g_b, w, m] * psi_m(d_q, h_q)                (einsum "bw,bwm,bqm->bq")
    f_sigma[b, q] += on[b] * (linear term + bound * tanh(raw / bound) )              ``bound = inf``: + raw

``own`` = the target's own state, handed in by the caller (``Net``: the features of the target's last visible bar and its
query scalars -- what the explicit skip reads); no context array is read, so the batch need of a relational network is
the same with and without the block.  ``R [n_groups, W, M]`` -- one read-out per market, the analogue of ``B`` -- is
zero-initialised, its row 0 (UNKNOWN) is never read and a frozen group is detached exactly as for ``B``; the trunk is
shared by the markets and drawn from a generator private to the module (``seed``; the global random stream is restored),
so every other block of a network starts at the same values with or without the block.  With ``R = 0`` the second term
is exactly ``+-0.0``: the network is the network without the block (the same statement as for a zero ``B`` above).
:meth:`XsTerm.l2_penalty` covers ``B`` and ``R`` (and ``loc_B`` / ``loc_C`` when enabled; the trunk's output is
layer-normalised, so the read-out cannot be shrunk by scaling the trunk up).  The artifact gains ``xs.R`` and
``xs.trunk.*``; ``hidden = 0`` is the module of before, tensor for tensor and bit for bit.  Parameter count without
building: :meth:`XsTerm.param_count`.
"""
from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .fourier import (  # noqa: F401
    TERMSTRUCT_DIM,
    TERMSTRUCT_HALFLIVES,
    check_halflives,
    termstruct_basis,
    termstruct_dim,
)

__all__ = [
    "TERMSTRUCT_DIM",
    "TERMSTRUCT_HALFLIVES",
    "check_halflives",
    "termstruct_basis",
    "termstruct_dim",
    "XS_BASES",
    "UNKNOWN_GROUP",
    "UNSIGNED_REL_STATS",
    "TARGET_REL_LOC_STATS",
    "BoundedBranchTerms",
    "N_COUNT_INPUTS",
    "SEED_TAG",
    "group_row_counts",
    "group_day_counts",
    "trainable_groups",
    "bounded",
    "RelTrunk",
    "XsTerm",
]

XS_BASES: tuple[str, ...] = ("termstruct",)
UNKNOWN_GROUP: int = 0
UNSIGNED_REL_STATS: frozenset[str] = frozenset({
    "z2", "gk", "f9", "har1", "har_mid", "har_slow", "downside",
    "pv_coverage", "lag1_coverage", "rotation_in", "rotation_out",
    "pv_in", "pv_out", "lead1_coverage", "lead2_coverage",
    "lead1_strength", "lead2_strength",
    "lead1_sf_coverage", "lead2_sf_coverage", "lead1_sf_strength", "lead2_sf_strength",
})
TARGET_REL_LOC_STATS: frozenset[str] = frozenset({"relative_strength", "pv_relative"})
# Values, active anchor mask (None uses target history), and finite configured bound.
BoundedBranchTerms = dict[str, tuple[torch.Tensor, torch.Tensor | None, float]]
N_COUNT_INPUTS: int = 1                  # the block reads the peer count as one column, log1p(xs_n)
SEED_TAG: int = 0x52454C42               # "RELB": the block's generator seed = seed ^ SEED_TAG (never the encoder's stream)
_DAY_NS_DEFAULT: int = 86_400 * 1_000_000_000


def _check_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    """Validate that ``value`` is a non-boolean integer satisfying an optional lower bound."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got bool {value!r}")
    try:
        iv = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if iv != value:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    return iv


def _check_float(value: Any, name: str) -> float:
    """Validate that ``value`` is a non-boolean numeric value convertible to float."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, got bool {value!r}")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc


def _as_int64_1d(values: Any, name: str) -> torch.Tensor:
    """Convert an integer array/tensor/sequence to a 1-D ``int64`` tensor without silently truncating floats."""
    if isinstance(values, torch.Tensor):
        if values.is_floating_point() or values.dtype == torch.bool:
            raise ValueError(f"{name} must contain integer values, got dtype {values.dtype}")
        return values.long().reshape(-1)
    t = torch.as_tensor(values)
    if t.numel() == 0:
        return torch.empty(0, dtype=torch.int64, device=t.device)
    if t.is_floating_point() or t.dtype == torch.bool:
        raise ValueError(f"{name} must contain integer values, got dtype {t.dtype}")
    return t.long().reshape(-1)


def group_row_counts(group: Any, has: Any, n_groups: int) -> torch.Tensor:
    """``i64[n_groups]``: rows with ``has`` per group code (``group [B]`` integer codes, ``has [B]`` bool).  Add the
    results of the training batches to obtain the support of each market."""
    n_g = _check_int(n_groups, "n_groups", min_value=1)
    g = _as_int64_1d(group, "group")
    h = torch.as_tensor(has, device=g.device).bool().reshape(-1)
    if g.shape != h.shape:
        raise ValueError(f"group and has must have the same length, got {g.shape[0]} and {h.shape[0]}")
    if g.numel() and (int(g.min()) < 0 or int(g.max()) >= n_g):
        raise ValueError(f"group codes must lie in [0, {n_g})")
    return torch.bincount(g[h], minlength=n_g)


def group_day_counts(
    group: Any,
    has: Any,
    asof_ns: Any,
    n_groups: int,
    day_ns: int = _DAY_NS_DEFAULT,
) -> torch.Tensor:
    """``i64[n_groups]``: the number of DISTINCT UTC days (of the as-of) among the rows with ``has`` per group code -- the
    independent-days support of ``train.rel_min_group_days`` (200 stocks on one day are one market regime, not
    200).  ``asof_ns [B]`` int64 UTC ns."""
    n_g = _check_int(n_groups, "n_groups", min_value=1)
    d_ns = _check_int(day_ns, "day_ns", min_value=1)
    g = _as_int64_1d(group, "group")
    h = torch.as_tensor(has, device=g.device).bool().reshape(-1)
    t = _as_int64_1d(asof_ns, "asof_ns").to(device=g.device)
    if g.shape != h.shape or g.shape != t.shape:
        raise ValueError(
            f"group, has and asof must have the same length, got {g.shape[0]}, {h.shape[0]} and {t.shape[0]}"
        )
    if g.numel() and (int(g.min()) < 0 or int(g.max()) >= n_g):
        raise ValueError(f"group codes must lie in [0, {n_g})")
    out = torch.zeros(n_g, dtype=torch.int64, device=g.device)
    if bool(h.any()):
        days = torch.div(t[h], d_ns, rounding_mode="floor")
        pairs = torch.unique(torch.stack([g[h], days], dim=1), dim=0)
        out += torch.bincount(pairs[:, 0], minlength=n_g)
    return out


def trainable_groups(
    row_counts: Any,
    min_rows: int,
    day_counts: Any = None,
    min_days: int = 0,
) -> torch.Tensor:
    """The support rule: ``bool[n_groups]`` = ``row_counts >= min_rows`` (``train.rel_min_group_rows``) and, with
    ``min_days > 0`` (``train.rel_min_group_days``), ``day_counts >= min_days`` (:func:`group_day_counts`); never group 0."""
    m_rows = _check_int(min_rows, "min_rows", min_value=0)
    m_days = _check_int(min_days, "min_days", min_value=0)
    rc = torch.as_tensor(row_counts).reshape(-1)
    if rc.numel() < 1:
        raise ValueError("row_counts must have at least 1 entry (index 0 = UNKNOWN)")
    out = (rc >= m_rows).clone()
    if m_days > 0:
        if day_counts is None:
            raise ValueError("the day rule (min_days > 0) needs the day counts")
        dc = torch.as_tensor(day_counts, device=out.device).reshape(-1)
        if dc.shape != out.shape:
            raise ValueError(f"day_counts length {dc.shape[0]} != row_counts length {out.shape[0]}")
        out &= dc >= m_days
    out[UNKNOWN_GROUP] = False
    return out


def bounded(raw: torch.Tensor, bound: float) -> torch.Tensor:
    """``bound * tanh(raw / bound)`` (|.| < bound, slope 1 at 0, exactly 0 at 0); ``bound = inf``: ``raw`` itself."""
    b = _check_float(bound, "bound")
    if not (b > 0.0):
        raise ValueError(f"bound must be > 0 (inf = unbounded), got {bound!r}")
    return raw if math.isinf(b) else b * torch.tanh(raw / b)


_NATIVE_LINEAR_FORWARD = nn.Linear.forward
_NATIVE_LINEAR = F.linear
_NATIVE_LAYER_NORM_FORWARD = nn.LayerNorm.forward
_NATIVE_LAYER_NORM = F.layer_norm
_NATIVE_SILU = F.silu


def _is_directml_empty_2d_f32(x: torch.Tensor) -> bool:
    """True when ``x`` is an empty 2-D float32 strided tensor on an active DirectML backend outside autocast."""
    if not (
        type(x) is torch.Tensor
        and x.device.type == "privateuseone"
        and x.ndim == 2
        and x.shape[0] == 0
        and x.shape[1] > 0
        and x.dtype == torch.float32
        and x.layout == torch.strided
    ):
        return False
    package = sys.modules.get("torch_directml")
    backend = getattr(package, "PrivateUse1Module", None)
    return (
        backend is not None
        and getattr(torch, "privateuseone", None) is backend
        and not torch.is_autocast_enabled("privateuseone")
    )


class _RelLinear(nn.Linear):
    """The XS trunk's Linear with an empty-batch DirectML operator path."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if torch.jit.is_scripting():
            return F.linear(input, self.weight, self.bias)
        if (
            type(self) is _RelLinear
            and _is_directml_empty_2d_f32(input)
            and 0 < self.in_features == input.shape[1]
            and self.out_features > 0
            and nn.Linear.__dict__.get("forward") is _NATIVE_LINEAR_FORWARD
            and F.linear is _NATIVE_LINEAR
        ):
            weight, bias = self.weight, self.bias
            if (
                type(weight) is nn.Parameter
                and type(bias) is nn.Parameter
                and weight.shape == (self.out_features, self.in_features)
                and bias.shape == (self.out_features,)
                and weight.device == bias.device == input.device
                and weight.dtype == bias.dtype == input.dtype
                and weight.layout == bias.layout == torch.strided
            ):
                # Keep the matrix dimensions positive. The zero extent is the batch axis of bmm.
                right = weight.t().unsqueeze(0).expand(input.shape[0], -1, -1)
                return torch.bmm(input.unsqueeze(1), right).squeeze(1) + bias
        return super().forward(input)


class _RelLayerNorm(nn.LayerNorm):
    """The XS trunk's LayerNorm with a first-order DirectML empty-row path.

    The empty path assumes stable operands. Higher derivatives, saved-tensor hooks and version
    checks follow the multiplication and addition graph on this path.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if torch.jit.is_scripting():
            return F.layer_norm(input, self.normalized_shape, self.weight, self.bias, self.eps)
        if (
            type(self) is _RelLayerNorm
            and _is_directml_empty_2d_f32(input)
            and self.normalized_shape == (input.shape[1],)
            and self.elementwise_affine
            and type(self.eps) is float
            and self.eps > 0
            and math.isfinite(self.eps)
            and nn.LayerNorm.__dict__.get("forward") is _NATIVE_LAYER_NORM_FORWARD
            and F.layer_norm is _NATIVE_LAYER_NORM
        ):
            weight, bias = self.weight, self.bias
            if (
                type(weight) is nn.Parameter
                and type(bias) is nn.Parameter
                and weight.shape == bias.shape == self.normalized_shape
                and weight.device == bias.device == input.device
                and weight.dtype == bias.dtype == input.dtype
                and weight.layout == bias.layout == torch.strided
            ):
                # With no rows, the affine expression gives the same empty output and first derivatives.
                return input * weight + bias
        return super().forward(input)


def _rel_silu(x: torch.Tensor) -> torch.Tensor:
    """Return the input for empty DirectML rows, where SiLU's first-order tangent is empty.

    This path assumes a stable input. Its aliasing, version checks, saved-tensor hooks and higher
    derivatives follow identity.
    """
    if torch.jit.is_scripting():
        return F.silu(x)
    if _is_directml_empty_2d_f32(x) and F.silu is _NATIVE_SILU:
        return x
    return F.silu(x)


class RelTrunk(nn.Module):
    """The shared trunk of the block (module docstring): ``x [B, n_in] -> u [B, width]`` (layer-normalised)."""

    def __init__(self, n_in: int, width: int, layers: int, dropout: float):
        super().__init__()
        n_in_i = _check_int(n_in, "RelTrunk: n_in", min_value=1)
        width_i = _check_int(width, "RelTrunk: width", min_value=1)
        layers_i = _check_int(layers, "RelTrunk: layers", min_value=1)
        drop_f = _check_float(dropout, "RelTrunk: dropout")
        if not (0.0 <= drop_f < 1.0):
            raise ValueError(f"RelTrunk: dropout must lie in [0, 1), got {dropout!r}")
        self.first = _RelLinear(n_in_i, width_i)
        self.norms = nn.ModuleList([_RelLayerNorm(width_i) for _ in range(layers_i - 1)])
        self.layers = nn.ModuleList([_RelLinear(width_i, width_i) for _ in range(layers_i - 1)])
        self.out_norm = _RelLayerNorm(width_i)
        self.drop = nn.Dropout(drop_f)

    def extra_repr(self) -> str:
        return (
            f"n_in={self.first.in_features}, width={self.first.out_features}, "
            f"layers={len(self.layers) + 1}, dropout={self.drop.p}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = _rel_silu(self.first(x))
        for norm, lin in zip(self.norms, self.layers):
            h = h + self.drop(_rel_silu(lin(norm(h))))
        return self.drop(self.out_norm(h))


class XsTerm(nn.Module):
    def __init__(
        self,
        n_groups: int,
        n_stats: int,
        basis: str = "termstruct",
        halflives: Sequence[float] = TERMSTRUCT_HALFLIVES,
        *,
        hidden: int = 0,
        layers: int = 1,
        bound: float = math.inf,
        dropout: float = 0.0,
        n_own: int = 0,
        seed: int = 0,
        loc: bool = False,
        loc_bound: float = 0.5,
        loc_own: bool = False,
        norm_readout: bool = False,
        linear_norm: bool = False,
        scale_stat_mask: Any = None,
        loc_stat_mask: Any = None,
        hidden_loc: bool = False,
        unknown_fallback: str = "zero",
    ):
        """``n_groups`` = size of the group vocabulary INCLUDING index 0 (UNKNOWN) -- ``cat_vocab_sizes[2]`` for the
        calendar; ``n_stats`` = ``len(net.rel_stats)``; ``halflives`` = ``net.termstruct_halflives`` (the default is the
        pilot basis, ``M = 5``): it sizes ``B [n_groups, S, M]``.

        ``hidden`` (``net.rel_hidden``; 0 = no block, the module of before): width of the block with a hidden dimension
        (module docstring); ``layers`` (``net.rel_layers``) >= 1, ``bound`` (``net.rel_bound``; ``inf`` = unbounded) > 0,
        ``dropout`` (``net.rel_dropout``; training only), ``n_own`` = columns of the target's own state the caller hands
        to :meth:`forward`, ``seed`` = seed of the trunk's private generator.  ``layers``, ``n_own`` and ``seed`` are read
        only with ``hidden > 0``; ``bound`` and ``dropout`` are read when ``hidden > 0`` or ``linear_norm=True``."""
        super().__init__()
        if basis not in XS_BASES:
            raise ValueError(f"xs basis must be one of {XS_BASES}, got {basis!r}")
        self.n_groups = _check_int(n_groups, "XsTerm: n_groups", min_value=1)
        self.n_stats = _check_int(n_stats, "XsTerm: n_stats", min_value=1)
        self.basis = basis
        self.halflives = check_halflives(halflives)
        self._basis_dim = termstruct_dim(self.halflives)

        self.B = nn.Parameter(torch.zeros(self.n_groups, self.n_stats, self._basis_dim))

        if not isinstance(loc, bool):
            raise ValueError(f"XsTerm: loc must be a bool, got {loc!r}")
        loc_b = _check_float(loc_bound, "XsTerm: loc_bound")
        if not math.isfinite(loc_b) or loc_b < 0.0:
            raise ValueError(f"XsTerm: loc_bound must be finite and >= 0 (0 = unbounded), got {loc_bound!r}")
        self.loc_bound = loc_b if loc_b > 0.0 else math.inf
        # Additional trainable parameters are absent unless relational signed location is explicitly enabled.
        self.loc_B = nn.Parameter(torch.zeros_like(self.B)) if loc else None
        if not isinstance(loc_own, bool) or (loc_own and not loc):
            raise ValueError("XsTerm: loc_own needs loc=True and a boolean flag")
        # Target-specific peer/own-return interaction, not a fixed instrument id embedding.
        self.loc_C = nn.Parameter(torch.zeros_like(self.B)) if loc_own else None

        mask = torch.ones(self.n_groups, dtype=torch.bool)
        mask[UNKNOWN_GROUP] = False
        self.register_buffer("_trainable", mask, persistent=False)
        live_mask = torch.ones(self.n_groups, 1, 1)
        live_mask[UNKNOWN_GROUP] = 0.0
        self.register_buffer("_live_mask", live_mask, persistent=False)

        for attr, mask_in in (("_scale_stat_mask", scale_stat_mask), ("_loc_stat_mask", loc_stat_mask)):
            if mask_in is None:
                self.register_buffer(attr, None, persistent=False)
            else:
                sm = torch.as_tensor(mask_in, dtype=torch.float32)
                if sm.numel() != self.n_stats:
                    raise ValueError(f"XsTerm: {attr} length {sm.numel()} != n_stats {self.n_stats}")
                sm = sm.reshape(1, self.n_stats, 1)
                if not bool(torch.isfinite(sm).all()):
                    raise ValueError(f"XsTerm: {attr} must contain only finite values")
                self.register_buffer(attr, sm, persistent=False)

        # ---- the block with a hidden dimension (L36); ``hidden = 0``: nothing below exists
        self.hidden = _check_int(hidden, "XsTerm: hidden", min_value=0)
        if not isinstance(norm_readout, bool):
            raise ValueError(f"XsTerm: norm_readout must be a bool, got {norm_readout!r}")
        if not isinstance(linear_norm, bool):
            raise ValueError(f"XsTerm: linear_norm must be a bool, got {linear_norm!r}")
        self.norm_readout = norm_readout
        self._readout_scale = (1.0 / math.sqrt(self.hidden)) if (self.norm_readout and self.hidden > 0) else 1.0
        self.linear_norm = linear_norm
        self._linear_scale = (1.0 / math.sqrt(self.n_stats)) if self.linear_norm else 1.0

        self.layers, self.bound, self.n_own = 0, math.inf, 0
        self._linear_dropout = 0.0
        if self.linear_norm or self.hidden > 0:
            bound_f = _check_float(bound, "XsTerm: bound")
            if not (bound_f > 0.0):
                raise ValueError(f"XsTerm: bound must be > 0 (inf = unbounded), got {bound!r}")
            drop_f = _check_float(dropout, "XsTerm: dropout")
            if not (0.0 <= drop_f < 1.0):
                raise ValueError(f"XsTerm: dropout must lie in [0, 1), got {dropout!r}")
            self.bound = bound_f
            if self.linear_norm:
                self._linear_dropout = drop_f

        self.trunk: RelTrunk | None = None
        self.R: nn.Parameter | None = None
        if self.hidden > 0:
            self.layers = _check_int(layers, "XsTerm: layers", min_value=1)
            self.n_own = _check_int(n_own, "XsTerm: n_own", min_value=0)
            seed_i = _check_int(seed, "XsTerm: seed")
            # Only the device that constructs the linear layers can draw.
            # A CPU load must never rewind an unrelated accelerator stream.
            devices = [self.B.device] if self.B.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                self.trunk = RelTrunk(self.n_in, self.hidden, self.layers, float(dropout))
                self.R = nn.Parameter(torch.zeros(self.n_groups, self.hidden, self._basis_dim))
                self._init_trunk(seed_i)
        # net.rel_hidden_loc (opt-in): the block's hidden state also reads the signed location (market shock x target
        # state). Zero start and no random draw: the initial network is the one without it.
        if hidden_loc and not (self.hidden > 0 and loc):
            raise ValueError("XsTerm: hidden_loc needs the block (hidden > 0) and the location head (loc=True)")
        self.loc_R: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.n_groups, self.hidden, self._basis_dim)) if hidden_loc else None)
        # net.rel_unknown_fallback="pooled_prior" (opt-in): an UNKNOWN market (group 0) with enough peers reads the
        # equal-weight mean of the known markets' coefficients instead of exactly zero (zero-shot new-market prior).
        if unknown_fallback not in ("zero", "pooled_prior"):
            raise ValueError(f"XsTerm: unknown_fallback must be 'zero' or 'pooled_prior', got {unknown_fallback!r}")
        self.unknown_fallback = unknown_fallback

    # ---- properties & representation
    @property
    def basis_dim(self) -> int:
        """Dimension ``M`` of the term-structure basis ``psi``."""
        return self._basis_dim

    @property
    def n_in(self) -> int:
        """Columns of the trunk's input: the statistics, the peer count and the target's own state."""
        return self.n_stats + N_COUNT_INPUTS + self.n_own

    def extra_repr(self) -> str:
        parts = [
            f"n_groups={self.n_groups}",
            f"n_stats={self.n_stats}",
            f"basis={self.basis!r}",
            f"basis_dim={self._basis_dim}",
            f"trainable={int(self._trainable.sum().item())}/{self.n_groups - 1}",
        ]
        if self.hidden > 0:
            parts.append(f"hidden={self.hidden}")
            parts.append(f"layers={self.layers}")
            parts.append(f"n_own={self.n_own}")
            if self.norm_readout:
                parts.append("norm_readout=True")
        if self.linear_norm:
            parts.append("linear_norm=True")
        if math.isfinite(self.bound):
            parts.append(f"bound={self.bound}")
        if self.loc_B is not None:
            parts.append(f"loc=True(bound={self.loc_bound}, own={self.loc_C is not None})")
        return ", ".join(parts)

    # ---- the block: initialisation & parameter count
    def _init_trunk(self, seed: int) -> None:
        """Weights ``U(+-1 / sqrt(fan_in))`` from a private generator, biases 0, LayerNorm (1, 0); ``R`` stays 0."""
        assert self.trunk is not None
        g = torch.Generator(device="cpu")
        g.manual_seed((int(seed) ^ SEED_TAG) % (2 ** 63))
        with torch.no_grad():
            for m in self.trunk.modules():                                # registration order: deterministic
                if isinstance(m, nn.LayerNorm):
                    if m.weight is not None:
                        m.weight.fill_(1.0)
                    if m.bias is not None:
                        m.bias.zero_()
                elif isinstance(m, nn.Linear):
                    b = 1.0 / math.sqrt(m.in_features)
                    vals = torch.empty(m.weight.shape, dtype=torch.float32, device="cpu").uniform_(-b, b, generator=g)
                    m.weight.copy_(vals.to(device=m.weight.device, dtype=m.weight.dtype))
                    if m.bias is not None:
                        m.bias.zero_()

    @staticmethod
    def param_count(
        n_groups: int,
        n_stats: int,
        *,
        hidden: int = 0,
        layers: int = 1,
        n_own: int = 0,
        halflives: Sequence[float] = TERMSTRUCT_HALFLIVES,
        loc: bool = False,
        loc_own: bool = False,
        hidden_loc: bool = False,
        **_ignored: Any,
    ) -> int:
        """Number of parameters of ``XsTerm(...)`` without building it (``G`` = n_groups, ``S`` = n_stats, ``M`` = ``2 +
        len(halflives)``, ``W`` = hidden, ``L`` = layers, ``n_in = S + 1 + n_own``):

        * the loading: ``G S M`` (multiplied by ``1 + loc + loc_own``);
        * the block (``W > 0``): trunk ``(n_in + 1) W + (L - 1) (W^2 + 3 W) + 2 W`` + read-out ``G W M``.

        The arguments that hold no parameter (bound, dropout, seed, ...) are accepted and ignored."""
        g = _check_int(n_groups, "XsTerm.param_count: n_groups", min_value=1)
        s = _check_int(n_stats, "XsTerm.param_count: n_stats", min_value=1)
        w = _check_int(hidden, "XsTerm.param_count: hidden", min_value=0)
        if not isinstance(loc, bool):
            raise ValueError(f"XsTerm.param_count: loc must be a bool, got {loc!r}")
        if not isinstance(loc_own, bool) or (loc_own and not loc):
            raise ValueError("XsTerm.param_count: loc_own needs loc=True and a boolean flag")
        m_ts = termstruct_dim(check_halflives(halflives))
        n = g * s * m_ts * (1 + int(loc) + int(loc_own))
        if w > 0:
            n_l = _check_int(layers, "XsTerm.param_count: layers", min_value=1)
            n_own_i = _check_int(n_own, "XsTerm.param_count: n_own", min_value=0)
            n_in = s + N_COUNT_INPUTS + n_own_i
            n += (n_in + 1) * w + (n_l - 1) * (w * w + 3 * w) + 2 * w + g * w * m_ts * (1 + int(bool(hidden_loc)))
        return int(n)

    def zero_init_params(self) -> list[nn.Parameter]:
        """The zero-initialised group-indexed tensors (``B``, and ``R`` / ``loc_B`` / ``loc_C`` when enabled):
        the term is exactly 0 while they are 0."""
        params: list[nn.Parameter] = [self.B]
        if self.R is not None:
            params.append(self.R)
        if self.loc_B is not None:
            params.append(self.loc_B)
        if self.loc_C is not None:
            params.append(self.loc_C)
        if getattr(self, "loc_R", None) is not None:
            params.append(self.loc_R)
        return params

    # ---- support rule & warm-start pinning
    @property
    def trainable_groups(self) -> torch.Tensor:
        """``bool[n_groups]``: the groups whose loading receives gradient (default: every group but 0)."""
        return self._trainable.clone()

    def set_trainable_groups(self, mask: Any) -> None:
        """Freeze every group whose entry of ``mask bool[n_groups]`` is False (see :func:`trainable_groups`); group 0 is
        never trainable."""
        m = torch.as_tensor(mask).bool().reshape(-1)
        if m.shape[0] != self.n_groups:
            raise ValueError(f"the mask needs {self.n_groups} entries, got {m.shape[0]}")
        m = m.clone().to(self._trainable.device)
        m[UNKNOWN_GROUP] = False
        self._trainable.copy_(m)

    def pinned_state(self) -> dict[str, torch.Tensor]:
        """Snapshot every group-indexed parameter (``B``, ``R``, ``loc_B``, ``loc_C``) for  post-step restore."""
        snap: dict[str, torch.Tensor] = {"B": self.B.detach().clone()}
        if self.R is not None:
            snap["R"] = self.R.detach().clone()
        if self.loc_B is not None:
            snap["loc_B"] = self.loc_B.detach().clone()
        if self.loc_C is not None:
            snap["loc_C"] = self.loc_C.detach().clone()
        if getattr(self, "loc_R", None) is not None:
            snap["loc_R"] = self.loc_R.detach().clone()
        return snap

    @torch.no_grad()
    def restore_pinned(self, snapshot: dict[str, torch.Tensor]) -> None:
        """Restore every non-trainable row (including group 0) of the group-indexed parameters from ``snapshot``."""
        for name in ("B", "R", "loc_B", "loc_C", "loc_R"):
            p: nn.Parameter | None = getattr(self, name, None)
            if p is None or name not in snapshot:
                continue
            saved = snapshot[name]
            if saved.shape != p.shape:
                raise ValueError(f"XsTerm.restore_pinned: {name} shape {tuple(saved.shape)} != {tuple(p.shape)}")
            t = self._trainable.to(device=p.device).view(-1, 1, 1)
            p.copy_(torch.where(t, p, saved.to(device=p.device, dtype=p.dtype)))

    @staticmethod
    def _apply_stat_mask(tensor: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Multiply ``tensor`` by ``mask`` while guaranteeing exact 0 where ``mask == 0`` (even for non-finite inputs)."""
        if mask is None:
            return tensor
        m = mask.to(dtype=tensor.dtype, device=tensor.device)
        return torch.where(m != 0, tensor * m, torch.zeros((), dtype=tensor.dtype, device=tensor.device))

    @staticmethod
    def _zero_masked_stats(xs: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Zero out columns of ``xs [B, S]`` whose stat mask entry is 0, preventing ``NaN * 0`` in contractions."""
        if mask is None:
            return xs
        active = mask.reshape(1, -1).to(device=xs.device).ne(0)
        return torch.where(active, xs, torch.zeros((), dtype=xs.dtype, device=xs.device))

    def _live(self, p: torch.Tensor) -> torch.Tensor:
        """A code-indexed tensor as the forward pass reads it: row 0 exactly 0, frozen rows detached."""
        t = self._trainable.to(device=p.device).view(-1, 1, 1)
        known = self._live_mask.to(device=p.device).ne(0)
        active = torch.where(t, p, p.detach())
        return torch.where(known, active, torch.zeros((), dtype=p.dtype, device=p.device))

    def _prior(self, table: torch.Tensor) -> torch.Tensor:
        """With ``unknown_fallback="pooled_prior"``: row 0 (UNKNOWN) := mean of the known rows (gradients flow to them)."""
        if self.unknown_fallback != "pooled_prior":
            return table
        known = self._live_mask.to(device=table.device).reshape(-1).ne(0)
        known = known & (torch.arange(known.numel(), device=table.device) > 0)
        if not bool(known.any()):
            return table
        w = known.to(table.dtype).view(-1, *([1] * (table.dim() - 1)))
        prior = (table * w).sum(0, keepdim=True) / w.sum()
        return torch.cat([prior, table[1:]], 0)

    def loadings(self) -> torch.Tensor:
        """``B`` as the forward pass reads it: row 0 exactly 0, frozen rows detached (value kept, no gradient)."""
        return self._apply_stat_mask(self._live(self.B), self._scale_stat_mask)

    def location_loadings(self) -> torch.Tensor:
        """The signed-location coefficients, governed by the SAME acceptance mask as scale."""
        if self.loc_B is None:
            raise ValueError("XsTerm: location is disabled (loc=False)")
        return self._apply_stat_mask(self._live(self.loc_B), self._loc_stat_mask)

    def location_own_loadings(self) -> torch.Tensor:
        """The peer/own-return interaction coefficients (``loc_C``), governed by the SAME acceptance mask as scale."""
        if self.loc_C is None:
            raise ValueError("XsTerm: loc_own is disabled (loc_own=False)")
        return self._apply_stat_mask(self._live(self.loc_C), self._loc_stat_mask)

    def readouts(self) -> torch.Tensor:
        """``R`` as the forward pass reads it (the block's per-market read-out; as :meth:`loadings`)."""
        if self.R is None:
            raise ValueError("XsTerm: no block with a hidden dimension (hidden = 0)")
        return self._live(self.R)

    def l2_penalty(self) -> torch.Tensor:
        """Sum of the squared loadings of the trainable groups (ridge shrinkage towards ZERO; the caller multiplies by
        ``train.rel_l2``).  Frozen groups and group 0 are not penalised (no gradient, and non-finite entries in frozen
        rows cannot poison the sum).  With the block: plus the squared read-outs ``R`` (and location heads) of the
        trainable groups."""
        t_bool = self._trainable.view(-1, 1, 1)
        pen: torch.Tensor | None = None
        for p in self.zero_init_params():
            zero = torch.zeros((), dtype=p.dtype, device=p.device)
            active = torch.where(t_bool.to(device=p.device), p, zero)
            term = active.square().sum()
            pen = term if pen is None else pen + term.to(device=pen.device, dtype=pen.dtype)
        assert pen is not None
        return pen

    # ---- shared input validation & preparation
    def _prepare_inputs(
        self,
        queries: torch.Tensor,
        xs_stat: torch.Tensor,
        group: torch.Tensor,
        has: torch.Tensor,
        psi: torch.Tensor | None,
        *,
        _check_group: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Validate batch shapes/codes and return ``(group_i64, psi, on_mask, masked_xs)``."""
        if xs_stat.dim() != 2 or xs_stat.shape[1] != self.n_stats:
            raise ValueError(f"xs_stat must be [B, {self.n_stats}], got {tuple(xs_stat.shape)}")
        batch_size = xs_stat.shape[0]
        group_l = group.long()
        if group_l.shape != (batch_size,):
            raise ValueError(f"group must be [{batch_size}], got {tuple(group_l.shape)}")
        has_b = has.bool()
        if has_b.shape != (batch_size,):
            raise ValueError(f"has must be [{batch_size}], got {tuple(has_b.shape)}")
        if _check_group and group_l.numel() and bool(((group_l < 0) | (group_l >= self.n_groups)).any()):
            raise ValueError(f"group codes must lie in [0, {self.n_groups})")
        if psi is None:
            psi = termstruct_basis(queries, self.halflives)
        if psi.dim() != 3 or psi.shape[0] != batch_size or psi.shape[2] != self._basis_dim:
            raise ValueError(
                f"psi must be [{batch_size}, Q, {self._basis_dim}], got {tuple(psi.shape)}"
            )
        on = has_b.to(device=psi.device)
        if self.unknown_fallback != "pooled_prior":
            on = on & (group_l.to(device=psi.device) != UNKNOWN_GROUP)
        zero = torch.zeros((), dtype=psi.dtype, device=psi.device)
        xs = torch.where(on.unsqueeze(-1), xs_stat.to(device=psi.device, dtype=psi.dtype), zero)
        return group_l.to(device=psi.device), psi, on, xs

    # ---- location head
    def location(
        self,
        queries: torch.Tensor,
        xs_stat: torch.Tensor,
        group: torch.Tensor,
        has: torch.Tensor,
        psi: torch.Tensor | None = None,
        own_ret: torch.Tensor | None = None,
        *,
        xs_n: torch.Tensor | None = None,
        own: torch.Tensor | None = None,
        _check_group: bool = True,
    ) -> torch.Tensor:
        """Optional bounded signed ``[B, Q]`` location residual in standardized mixture units.
        ``loc_R`` (``hidden_loc``) adds the block's hidden state read-out and needs ``xs_n`` / ``own`` as :meth:`forward`.

        Every component mean receives the same correction; the mixture shape and variance stay unchanged.
        The UNKNOWN / insufficient-peer rows are exactly zero and have no trainable gradient.
        """
        if self.loc_B is None:
            raise ValueError("XsTerm: location is disabled (loc=False)")
        group, psi, on, xs = self._prepare_inputs(queries, xs_stat, group, has, psi, _check_group=_check_group)
        xs_loc = self._zero_masked_stats(xs, self._loc_stat_mask)
        coef = torch.einsum("bs,bsm->bm", xs_loc, self._prior(self.location_loadings())[group].to(psi.dtype))
        if self.loc_C is not None:
            if own_ret is None or tuple(own_ret.shape) != (xs_stat.shape[0],):
                raise ValueError(f"XsTerm: loc_own requires own_ret [{xs_stat.shape[0]}]")
            # tanh clips a possibly large standardized target return; mask before tanh so inactive NaNs cannot poison grad.
            zero = torch.zeros((), dtype=psi.dtype, device=psi.device)
            own_clean = torch.where(on, own_ret.to(device=psi.device, dtype=psi.dtype), zero)
            # Keep the full target state for the optional hidden readout below.
            own_signal = torch.where(on, torch.tanh(own_clean), zero)
            cx = xs_loc * own_signal.unsqueeze(-1)
            loc_c = self._prior(self.location_own_loadings())[group].to(psi.dtype)
            coef = coef + torch.einsum("bs,bsm->bm", cx, loc_c)
        if self.loc_R is not None:
            if xs_n is None or own is None:
                raise ValueError("XsTerm: hidden_loc needs xs_n and the target's own state")
            trunk_dtype = self.trunk.first.weight.dtype
            u = self.trunk(self.block_inputs(xs, on, xs_n, own).to(device=self.loc_R.device, dtype=trunk_dtype))
            loc_r = self._prior(self._live(self.loc_R))[group].to(device=psi.device, dtype=psi.dtype)
            coef = coef + self._readout_scale * torch.einsum("bw,bwm->bm", u.to(device=psi.device, dtype=psi.dtype), loc_r)
        raw = torch.einsum("bqm,bm->bq", psi, coef)
        val = bounded(raw, self.loc_bound)
        return torch.where(on.unsqueeze(-1), val, torch.zeros_like(val))

    # ---- forward
    def block_inputs(self, xs: torch.Tensor, on: torch.Tensor, xs_n: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
        """The trunk's input ``[B, n_in]``: ``[xs, log1p(xs_n), own]`` with every column 0 where ``on`` is False (``xs`` is
        the statistics already zeroed there). An active scale mask also applies to the trunk's statistics."""
        batch_size = xs.shape[0]
        if xs_n.shape != (batch_size,):
            raise ValueError(f"XsTerm: xs_n must be [{batch_size}], got {tuple(xs_n.shape)}")
        if own.dim() != 2 or own.shape != (batch_size, self.n_own):
            raise ValueError(f"XsTerm: own must be [{batch_size}, {self.n_own}], got {tuple(own.shape)}")
        zero = torch.zeros((), dtype=xs.dtype, device=xs.device)
        on_dev = on.to(device=xs.device)
        xs_n_clean = torch.where(on_dev, xs_n.to(device=xs.device, dtype=xs.dtype), zero)
        cnt = torch.where(on_dev, torch.log1p(xs_n_clean.clamp_min(0.0)), zero).unsqueeze(-1)
        scale_xs = (
            xs
            if self._scale_stat_mask is None
            else self._apply_stat_mask(xs, self._scale_stat_mask.reshape(1, -1))
        )
        own_clean = torch.where(on_dev.unsqueeze(-1), own.to(device=xs.device, dtype=xs.dtype), zero)
        return torch.cat([scale_xs, cnt, own_clean], dim=-1)

    def forward(
        self,
        queries: torch.Tensor,
        xs_stat: torch.Tensor,
        group: torch.Tensor,
        has: torch.Tensor,
        psi: torch.Tensor | None = None,
        *,
        xs_n: torch.Tensor | None = None,
        own: torch.Tensor | None = None,
        branch_terms: BoundedBranchTerms | None = None,
        _check_group: bool = True,
    ) -> torch.Tensor:
        """``queries [B,Q,2]``, ``xs_stat [B,S]``, ``group [B]`` integer codes, ``has [B]`` bool -> ``[B,Q]``.
        ``psi [B,Q,M]``: the term-structure basis of ``queries`` when the caller already has it.
        ``xs_n [B]`` (the peer counts) and ``own [B, n_own]`` (the target's own state): required with the block
        (``hidden > 0``), not read without it. The optional ``branch_terms`` sink exposes the bounded hidden
        term (zeroed on inactive rows) and its support for selection diagnostics."""
        group, psi, on, xs = self._prepare_inputs(queries, xs_stat, group, has, psi, _check_group=_check_group)
        xs_scale = self._zero_masked_stats(xs, self._scale_stat_mask)
        xs_lin = F.dropout(xs_scale, self._linear_dropout, self.training) if self._linear_dropout > 0.0 else xs_scale
        coef = torch.einsum("bs,bsm->bm", xs_lin, self._prior(self.loadings())[group].to(psi.dtype))      # [B, M]
        if self._linear_scale != 1.0:
            coef = coef * self._linear_scale
        raw_lin = torch.einsum("bqm,bm->bq", psi, coef)
        term = bounded(raw_lin, self.bound) if self.linear_norm else raw_lin
        sink = getattr(branch_terms, "contributions", None) if branch_terms is not None else None
        if sink is not None:
            sink["xs_B"] = torch.where(on.unsqueeze(-1), term, torch.zeros_like(term))
        if self.trunk is not None:                                       # L36: the block with a hidden dimension
            assert self.R is not None
            if xs_n is None or own is None:
                raise ValueError("XsTerm: the block (hidden > 0) needs xs_n and the target's own state")
            trunk_dtype = self.trunk.first.weight.dtype
            trunk_in = self.block_inputs(xs, on, xs_n, own).to(device=self.R.device, dtype=trunk_dtype)
            u = self.trunk(trunk_in).to(device=psi.device, dtype=psi.dtype)                   # [B, W]
            coef_h = torch.einsum("bw,bwm->bm", u, self._prior(self.readouts())[group].to(device=psi.device, dtype=psi.dtype))
            if self._readout_scale != 1.0:
                coef_h = coef_h * self._readout_scale
            hidden = bounded(torch.einsum("bqm,bm->bq", psi, coef_h), self.bound)
            hidden = torch.where(on.unsqueeze(-1), hidden, torch.zeros_like(hidden))
            if sink is not None:
                sink["xs_R"] = hidden
            if branch_terms is not None and math.isfinite(self.bound):
                branch_terms["xs_R"] = (hidden.detach(), on, self.bound)
            term = term + hidden
        return torch.where(on.unsqueeze(-1), term, torch.zeros_like(term))
