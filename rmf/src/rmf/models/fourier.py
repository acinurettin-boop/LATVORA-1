"""Query features: functions of a query ``(d, h)`` (delay and horizon in target bars), shared by the output head
, the family-D scale branch and the cross channel's location skip.

Three bases (``net.query_basis``):

``"fourier"`` (default, the pilot contract): Fourier features of ``log h`` and ``log(1 + d)``, ``net.query_fourier``
frequencies per scalar (default ``HEAD_FOURIER`` = 4; the pilot value).  With frequencies up to 4 pi
the 18 default columns can fit every horizon of a run separately (the horizons are not tied).

``"termstruct"``: :func:`termstruct_basis`, ``2 + len(net.termstruct_halflives)`` smooth functions of ``(d, h)`` with values
in ``(0, 1]`` that tie the horizons together (default half-lives ``TERMSTRUCT_HALFLIVES`` = 2, 8, 32 bars: 5 members).  The
same function is the horizon profile of every explicit term of the model (``net.scale_skip``, L17; L28-L30, L33,
L34).

``"termstruct_ortho"``: QR transformation of the term-structure query columns on the versioned reference grid.
The explicit scale, HAR, and relational horizon profiles continue to use the original term-structure columns.

The basis is configuration : ``net.termstruct_halflives`` (any number >= 1 of
distinct positive half-lives, in target bars) and ``net.query_fourier`` (an integer >= 1).  With the three default
half-lives every decaying member is ``~ 1 / h`` beyond a few hundred bars, so a model trained on long horizons
(``data.horizon_max`` in the thousands) gets horizon-specific terms only from longer half-lives.  Every function below
takes the two settings as arguments whose defaults are the pilot constants: called without them it computes exactly what
it always did.  :func:`basis_version` names the basis of an artifact: the earlier ``"fourier-v1"`` / ``"termstruct-v1"`` at
the defaults, with a suffix that states the setting otherwise.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch

from ..config import TERMSTRUCT_ORTHO_MAX_HALFLIVES
from ..config import TERMSTRUCT_ORTHO_REF_DELAYS as _ORTHO_REF_DELAYS
from ..config import TERMSTRUCT_ORTHO_REF_HORIZONS as _ORTHO_REF_HORIZONS

HEAD_FOURIER = 4             # default of net.query_fourier: Fourier frequencies per scalar (the pilot value)
_FOURIER_W = tuple(math.pi * 2.0 ** (i - 1) for i in range(HEAD_FOURIER))
FOURIER_DIM = 1 + 2 * HEAD_FOURIER
QUERY_FEATURE_DIM = 2 * FOURIER_DIM          # phi(log h) and phi(log(1 + d)) at the default

# ---- term-structure basis: the DEFAULT of net.termstruct_halflives (basis version "termstruct-v1") -------------------------
TERMSTRUCT_HALFLIVES = (2.0, 8.0, 32.0)      # half-lives, in target bars, of the decaying members
TERMSTRUCT_NAMES = ("one",) + tuple(f"decay_avg_hl{int(b)}" for b in TERMSTRUCT_HALFLIVES) + ("inv_sqrt_h",)
TERMSTRUCT_DIM = len(TERMSTRUCT_NAMES)       # M = 5 at the default
QUERY_BASES = ("fourier", "termstruct", "termstruct_ortho")
BASIS_VERSIONS = {"fourier": "fourier-v1", "termstruct": "termstruct-v1", "termstruct_ortho": "termstruct-ortho-v1"}     # the basis versions at the defaults
# The transformation is computed in float64 and applied in the model dtype. Limit amplification of
# float32 rounding in the raw columns to roughly 1e-3 on the reference grid.
_ORTHO_MAX_CONDITION = 1e4
_ORTHO_CACHE: dict[tuple[float, ...], torch.Tensor] = {}
_ORTHO_DEV_CACHE: dict[tuple[tuple[float, ...], torch.device, torch.dtype], torch.Tensor] = {}
_FOURIER_W_CACHE: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


# ---- the two settings ------------------------------------------------------------------------------------------------------
def check_halflives(values: Sequence) -> tuple:
    """``net.termstruct_halflives`` as a tuple of floats: any number >= 1 of distinct, finite, positive half-lives (target
    bars); the order given is the column order of the decaying members.  ``ValueError`` otherwise."""
    try:
        out = tuple(float(x) for x in values)
    except TypeError:
        raise ValueError(f"termstruct_halflives must be a list of positive numbers, got {values!r}") from None
    if len(out) < 1 or not all(math.isfinite(x) and x > 0.0 for x in out):
        raise ValueError(f"termstruct_halflives must hold at least one finite positive half-life (bars), got {values!r}")
    if len(set(out)) != len(out):
        raise ValueError(f"termstruct_halflives must hold distinct half-lives (a repeated member is a duplicate column), "
                         f"got {values!r}")
    return out


def check_fourier(n) -> int:
    """``net.query_fourier`` as an int >= 1 (``ValueError`` otherwise)."""
    if isinstance(n, bool) or not isinstance(n, (int, float)) or not 1 <= n <= 121 or int(n) != n:
        raise ValueError(f"query_fourier must be an integer >= 1 and <= 121, got {n!r}")
    # log of any finite positive float32 query is below 104.
    # pi * 2**119 * 104 is representable in float32.
    return int(n)


def fourier_weights(n_fourier: int = HEAD_FOURIER) -> tuple:
    """The ``n_fourier`` angular frequencies ``pi * 2 ** (i - 1)``, ``i = 0 .. n_fourier - 1`` (``_FOURIER_W`` at 4)."""
    return tuple(math.pi * 2.0 ** (i - 1) for i in range(int(n_fourier)))


def termstruct_names(halflives: Sequence = TERMSTRUCT_HALFLIVES) -> tuple:
    """Member names of :func:`termstruct_basis` in column order (``TERMSTRUCT_NAMES`` at the default)."""
    return ("one",) + tuple(f"decay_avg_hl{float(b):g}" for b in halflives) + ("inv_sqrt_h",)


def termstruct_dim(halflives: Sequence = TERMSTRUCT_HALFLIVES) -> int:
    """Columns ``M`` of :func:`termstruct_basis`: the constant, one decaying member per half-life, ``h ** -0.5``."""
    return len(halflives) + 2


# ---- the bases -------------------------------------------------------------------------------------------------------------
def fourier(u: torch.Tensor, n_fourier: int = HEAD_FOURIER) -> torch.Tensor:
    """[...,] -> [..., 1 + 2*n_fourier]: (u, sin(w_i u), cos(w_i u))."""
    nf = check_fourier(n_fourier)
    if u.dtype in (torch.float16, torch.bfloat16) and nf > 8:
        return fourier(u.float(), nf).to(u.dtype)
    key = (nf, u.device, u.dtype)
    w = _FOURIER_W_CACHE.get(key)
    if w is None:
        with torch.inference_mode(False), torch.no_grad():
            w = torch.tensor(_FOURIER_W if nf == HEAD_FOURIER else fourier_weights(nf),
                             dtype=u.dtype, device=u.device)
        if len(_FOURIER_W_CACHE) < 64:
            _FOURIER_W_CACHE[key] = w
    a = u.unsqueeze(-1) * w
    return torch.cat([u.unsqueeze(-1), torch.sin(a), torch.cos(a)], dim=-1)


def query_features(queries: torch.Tensor, n_fourier: int = HEAD_FOURIER) -> torch.Tensor:
    """``queries [B,Q,2] = (d, h)`` -> ``[B,Q,2 * (1 + 2*n_fourier)]`` = ``[phi(log h), phi(log(1+d))]``.  The first column
    of each block is the scalar itself (``log h <= 13.9`` for ``h <= 1e6``); every other column lies in ``[-1, 1]``."""
    d_q, h_q = queries[..., 0], queries[..., 1]
    return torch.cat([fourier(torch.log(h_q.clamp_min(1e-3)), n_fourier),
                      fourier(torch.log1p(d_q.clamp_min(0.0)), n_fourier)], dim=-1)


def termstruct_basis(queries: torch.Tensor, halflives: Sequence = TERMSTRUCT_HALFLIVES) -> torch.Tensor:
    """``queries [..., 2] = (d, h)`` in target bars -> ``[..., 2 + len(halflives)]``: the smooth term-structure basis.

    Members (:func:`termstruct_names`), every one in ``(0, 1]`` and equal to 1 at ``(d, h) = (0, 1)``:

    * ``one``: the constant 1 (an effect that does not depend on the query);
    * ``decay_avg_hl{b}`` for the half-lives ``b`` in ``halflives`` (``net.termstruct_halflives``; default
      ``TERMSTRUCT_HALFLIVES``), with ``rho_b = 2 ** (-1 / b)``:

          g_b(d, h) = rho_b ** d * (1 - rho_b ** h) / (h * (1 - rho_b))

      = the average over the ``h`` bars of the label (bars ``k+d+1 .. k+d+h``; the label is ``logc[k+d+h] - logc[k+d]``) of
      a deviation that is 1 at bar ``k+1`` and decays with half-life ``b`` bars.  Strictly decreasing in ``d`` and in
      ``h``; ``-> rho_b ** d`` as ``h -> 0`` and ``~ 1 / h`` for ``h >> b`` -- a member distinguishes horizons only up to a
      few of its half-lives, which is why the list is a key: a model trained on horizons of thousands of bars lists
      half-lives of that order;
    * ``inv_sqrt_h``: ``h ** -0.5``, the only non-constant member that does not depend on the delay -- the footprint of a
      one-bar effect in the ``sqrt(h)``-standardised space of the model.  Without it every horizon profile of the basis
      shrinks with the delay (all ``g_b`` carry ``rho_b ** d``), which smooth delay-independent profiles (``log h``,
      ``h ** +-0.1``, ``1 / h``) do not: on the pilot grid ``d in {0, 1}``, ``h = 1..21`` their least-squares residual falls
      from 25-50 % to at most 8 % of their variation with this member (measured).

    ``h`` is clamped at ``1e-3`` and ``d`` at 0 (as in :func:`query_features`); non-integer values are allowed (the
    functions are smooth).  Computed with ``expm1`` so that long half-lives lose no precision in float32; the values stay
    in ``[0, 1]`` for every half-life and every ``h`` (measured up to ``h = 1e6``, half-lives up to ``1e6`` bars)."""
    d_q = queries[..., 0].clamp_min(0.0)
    h_q = queries[..., 1].clamp_min(1e-3)
    cols = [torch.ones_like(h_q)]
    limits = torch.finfo(h_q.dtype)
    for b in halflives:
        c = math.log(2.0) / b                              # rho_b = exp(-c)
        if limits.tiny <= c <= limits.max:
            cols.append(torch.exp(-c * d_q) * torch.expm1(-c * h_q) / (h_q * math.expm1(-c)))
            continue
        # Evaluate rare half-lives outside the model dtype without rounding
        # the rate to zero or multiplying infinite rate by delay zero.
        device = "cpu" if h_q.device.type == "privateuseone" else h_q.device
        d = d_q.to(device=device, dtype=torch.float64)
        h = h_q.to(device=device, dtype=torch.float64)
        if math.isinf(c):
            # GPUs may flush a subnormal scalar divisor or use an infinite
            # reciprocal. Both scaled factors are normal even for min float64.
            rate = -math.log(2.) / math.ldexp(b, 512)
            decay = torch.exp((d * rate) * 2.**512)
            x = (h * rate) * 2.**512
        else:
            decay = torch.exp(-c * d)
            x = -c * h
        if c < limits.tiny:
            # (1-exp(-c))/c rounds to one for these rates in the output dtype.
            small = x.abs() < 1e-8
            safe = torch.where(small, -1., x)
            average = torch.where(small, 1. + .5 * x, torch.expm1(safe) / safe)
        else:
            average = -torch.expm1(x) / h
        cols.append((decay * average).to(h_q))
    cols.append(torch.rsqrt(h_q))
    return torch.stack(cols, dim=-1)


def termstruct_ortho_matrix(halflives: Sequence = TERMSTRUCT_HALFLIVES) -> torch.Tensor:
    """Upper-triangular QR transformation ``T [M, M]`` in float64 that orthonormalises ``termstruct_basis`` on the
    canonical multi-resolution reference grid while keeping column 0 equal to the exact constant ``1.0``."""
    hl = check_halflives(halflives)
    if len(hl) > TERMSTRUCT_ORTHO_MAX_HALFLIVES:
        raise ValueError(f"termstruct_ortho supports at most {TERMSTRUCT_ORTHO_MAX_HALFLIVES} "
                         "termstruct_halflives on its reference grid")
    mat = _ORTHO_CACHE.get(hl)
    if mat is None:
        # A decay rate above float32 range fails on delay zero even if the float64 columns have full rank.
        minimum_half_life = math.log(2.0) / torch.finfo(torch.float32).max
        if min(hl) < minimum_half_life:
            raise ValueError("termstruct_ortho requires termstruct_halflives representable in the float32 basis")
        # These are fixed basis coefficients, computed independently of the requested model device.
        with torch.inference_mode(False), torch.no_grad():
            grid = torch.tensor([[d, h] for d in _ORTHO_REF_DELAYS for h in _ORTHO_REF_HORIZONS],
                                dtype=torch.float64, device="cpu")
            a = termstruct_basis(grid, hl) / math.sqrt(float(grid.shape[0]))
            if not torch.isfinite(termstruct_basis(grid.float(), hl)).all() or not torch.isfinite(a).all():
                raise ValueError("termstruct_ortho produces non-finite columns for these termstruct_halflives")
            _, r = torch.linalg.qr(a, mode="reduced")
            singular = torch.linalg.svdvals(r)
            if singular[-1] <= singular[0] / _ORTHO_MAX_CONDITION:
                raise ValueError("termstruct_ortho is ill-conditioned for these termstruct_halflives "
                                 f"on its reference grid (condition number must be below {_ORTHO_MAX_CONDITION:g})")
            signs = torch.where(torch.diag(r) >= 0.0, 1.0, -1.0)
            mat = torch.linalg.inv(signs.unsqueeze(1) * r)
        _ORTHO_CACHE[hl] = mat
    return mat


def termstruct_ortho_basis(queries: torch.Tensor, halflives: Sequence = TERMSTRUCT_HALFLIVES) -> torch.Tensor:
    r"""QR-orthonormalised smooth term-structure basis ``[..., 2 + len(halflives)]`` ($\kappa \approx 1$, col 0 = 1)."""
    hl = check_halflives(halflives)
    raw = termstruct_basis(queries, hl)
    key = (hl, raw.device, raw.dtype)
    t_dev = _ORTHO_DEV_CACHE.get(key)
    if t_dev is None:
        transform = termstruct_ortho_matrix(hl)
        with torch.inference_mode(False), torch.no_grad():
            t_dev = transform.to(device=raw.device, dtype=raw.dtype)
        if len(_ORTHO_DEV_CACHE) < 64:
            _ORTHO_DEV_CACHE[key] = t_dev
    return raw @ t_dev


def query_basis_dim(basis: str, halflives: Sequence = TERMSTRUCT_HALFLIVES, n_fourier: int = HEAD_FOURIER) -> int:
    """Number of query-feature columns of ``net.query_basis`` under the basis settings."""
    if basis not in QUERY_BASES:
        raise ValueError(f"query basis must be one of {QUERY_BASES}, got {basis!r}")
    return 2 * (1 + 2 * int(n_fourier)) if basis == "fourier" else termstruct_dim(halflives)


def query_basis(queries: torch.Tensor, basis: str, halflives: Sequence = TERMSTRUCT_HALFLIVES,
                n_fourier: int = HEAD_FOURIER) -> torch.Tensor:
    """``queries [B,Q,2]`` -> ``[B,Q,query_basis_dim(basis, ...)]``: :func:`query_features` (``"fourier"``),
    :func:`termstruct_basis` (``"termstruct"``) or :func:`termstruct_ortho_basis` (``"termstruct_ortho"``)."""
    if basis == "fourier":
        return query_features(queries, n_fourier)
    if basis == "termstruct":
        return termstruct_basis(queries, halflives)
    if basis == "termstruct_ortho":
        return termstruct_ortho_basis(queries, halflives)
    raise ValueError(f"query basis must be one of {QUERY_BASES}, got {basis!r}")


def basis_settings(cfg) -> tuple:
    """``(halflives, n_fourier)`` of a network configuration (``NetConfig`` or anything with the two attributes; an object
    without them -- a configuration written before the keys existed -- has the defaults)."""
    return (tuple(float(x) for x in getattr(cfg, "termstruct_halflives", TERMSTRUCT_HALFLIVES)),
            int(getattr(cfg, "query_fourier", HEAD_FOURIER)))


def basis_version(basis: str, halflives: Sequence = TERMSTRUCT_HALFLIVES, n_fourier: int = HEAD_FOURIER) -> str:
    """The ``basis_version`` of an artifact (schema v2 header), derived from the configured basis.

    At the defaults it is the earlier string exactly (``"fourier-v1"`` / ``"termstruct-v1"``), so existing artifacts are
    unchanged.  A non-default setting is appended in clear text, in a fixed order: ``+f<n>`` for ``net.query_fourier``
    (stated with the Fourier query basis, whose columns it sizes; nothing else reads it) and ``+hl<b1>-<b2>-...`` for
    ``net.termstruct_halflives`` (stated with either query basis: the explicit terms of the model -- L17 / L28-L30 / L33 /
    L34 -- use the term-structure profile whatever the query basis is).  Two artifacts with equal versions therefore
    have the same horizon functions in every block."""
    if basis not in QUERY_BASES:
        raise ValueError(f"query basis must be one of {QUERY_BASES}, got {basis!r}")
    hl = check_halflives(halflives)
    n = check_fourier(n_fourier)
    out = BASIS_VERSIONS[basis]
    if basis == "fourier" and n != HEAD_FOURIER:
        out += f"+f{n}"
    if hl != TERMSTRUCT_HALFLIVES:
        out += "+hl" + "-".join(f"{b:g}" for b in hl)
    return out
