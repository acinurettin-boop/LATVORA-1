"""Direction Intelligence Core (DIC, Stage-D2): an opt-in direction learner beside the frozen Full Hybrid.

Nothing here is on a default path; the parent network, its calibration, artifacts and model ids are untouched.

* :class:`SignMagnitudeLaw` (spec section 3, candidate B, law ``sign_magnitude_v1``): the frozen continuous parent
  density ``f0`` is split into magnitude ``h(m) = f0(m) + f0(-m)`` and sign kernel ``k0(m) = f0(m) / h(m)``; the DIC
  moves only the kernel, ``logit k = logit k0 + delta(m)``, and an exact-zero atom ``p0`` is added.  With ``delta = 0``
  and ``p0 = 0`` the law is the parent exactly (log density bit-for-bit, CDF to grid accuracy).  With ``p0`` fixed the
  whole |R| law (hence E[R^2]) is unchanged; E[R], central variance, equal-tail intervals, NLL and CRPS may change.
* :func:`move_sign_nll` / :func:`kernel_sign_nll`: candidate A (p0 / q heads) and candidate B training losses.
* :class:`DICNet`: small odd + shrunk-asymmetric residual network, zero-initialised (exact parent at start), its own
  parameters and optimizer (:func:`fit_dic`); the parent is never in the graph.
* :class:`FixedShareDelayedMixer` (section 4): fixed-share proper-loss expert weights updated only when tickets mature,
  same-timestamp batches normalised, idempotent ledger, versioned state hash.
* :func:`direction_metrics` / :func:`paired_block_diff` (section 7): move-conditional Brier / log loss / AUC
  (pooled and per-group macro) / balanced accuracy / recalls / precision / MCC / spread / slope and the CORP
  (isotonic) MCB-DSC-UNC decomposition; p0 and three-class scores separately.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

LAW_VERSION = "sign_magnitude_v1"
MIXER_VERSION = "fixed_share_delayed_v1"
_EPS = 1e-12


def _tup(x):
    """JSON round trip of ledger keys: lists back to (hashable) tuples."""
    return tuple(_tup(v) for v in x) if isinstance(x, list) else x


def _rows(x, n, name):
    a = np.broadcast_to(np.asarray(x, dtype=np.float64), (n,)).copy()
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


def _hash_uniform(ids, n, seed=0):
    """Reproducible U(0, 1) per forecast id (blake2b of "id|seed"): independent of row order and of the other rows."""
    if ids is None:
        ids = np.arange(n)                                        # research fallback: row index (order dependent)
    ids = list(ids)
    if len(ids) != n or len(set(map(str, ids))) != n:
        raise ValueError("ids must give one distinct id per row")
    return np.array([int.from_bytes(hashlib.blake2b(f"{i}|{seed}".encode(), digest_size=8).digest(), "big") / 2.0 ** 64
                     for i in ids])


def _crps_limits(cdf, cdf_left, xs, y):
    """int (F(x) - 1[y <= x])^2 dx by trapezoids on sorted knots ``xs`` [N, J] carrying left and right limits (atoms
    and the indicator jump at y are zero-width steps)."""
    n = xs.shape[0]
    F = np.column_stack([cdf(xs[:, j]) for j in range(xs.shape[1])])
    Fl = np.column_stack([cdf_left(xs[:, j]) for j in range(xs.shape[1])])
    X = np.repeat(xs, 2, axis=1)
    FF = np.stack([Fl, F], 2).reshape(n, -1)
    st = np.stack([(xs > y[:, None]), (xs >= y[:, None])], 2).reshape(n, -1).astype(np.float64)
    u, v = (FF - st)[:, :-1], (FF - st)[:, 1:]
    # R8-B06: F is linear and the indicator constant inside a segment, so int (F - I)^2 = L (u^2 + uv + v^2) / 3 exactly
    # (the trapezoid L (u^2 + v^2) / 2 overstates it by L (u - v)^2 / 6)
    return np.sum((u * u + u * v + v * v) / 3.0 * np.diff(X, axis=1), 1)


class UnresolvedMoment(ValueError):
    """A moment this law cannot certify (no analytic form and no bounded quadrature error)."""


# ----------------------------------------------------------------------------------------------------------- the law
class SignMagnitudeLaw:
    """RESEARCH ONLY (R6-09): the CDF is the integrated grid (piecewise linear between knots) while ``logpdf`` is the
    continuous kernel, so inside the grid they agree only to grid resolution; ``FoldedSignTransport`` is the preferred
    law.  Identity rows (delta = 0, p0 = 0, no basis) dispatch to the parent row by row (batch invariant).

    ``pool``: frozen continuous parent with row-wise ``logpdf(y)``, ``cdf(x)`` and ``quantiles_rows(levels)``
    (``PITPool`` / ``CalibratedMixture``).  ``delta``: [N] sign-logit shift; ``basis_coef``: optional [N, 3] bounded
    magnitude terms (small / middle / large move RBFs in log(m / s), s = the row's median |R|); ``p0``: [N] atom."""

    law_version = LAW_VERSION
    research_only = True

    def __init__(self, pool, delta=0.0, p0=0.0, basis_coef=None, *, n_grid: int = 801, tail: float = 1e-7):
        self.pool, self.n = pool, int(pool.n)
        self.delta = _rows(delta, self.n, "delta")
        self.p0 = _rows(p0, self.n, "p0")
        if np.any((self.p0 < 0) | (self.p0 >= 1)):
            raise ValueError("p0 must lie in [0, 1)")
        self.coef = None if basis_coef is None else np.asarray(basis_coef, dtype=np.float64).reshape(self.n, 3)
        if self.coef is not None and not np.isfinite(self.coef).all():
            raise ValueError("basis_coef must be finite")
        lv = np.column_stack([np.full(self.n, tail), np.full(self.n, .25), np.full(self.n, .75), np.full(self.n, 1 - tail)])
        qs = np.asarray(pool.quantiles_rows(lv), dtype=np.float64)
        self._mhi = np.maximum(np.abs(qs[:, 0]), np.abs(qs[:, 3]))
        self._s = np.maximum((qs[:, 2] - qs[:, 1]) / 1.349 * .6745, 1e-9)       # ~ median |R| of a normal
        if int(n_grid) < 3 or not (0 < tail < .5):
            raise ValueError("n_grid must be >= 3 and tail in (0, 0.5)")
        self.n_grid = int(n_grid)
        # delta = 0, p0 = 0, no basis: the parent itself (exact dispatch, not a grid approximation)
        self._ident = (self.delta == 0) & (self.p0 == 0) & (
            np.ones(self.n, bool) if self.coef is None else np.all(self.coef == 0, axis=1))
        self.is_parent = bool(self._ident.all())
        self._grid = self._build(self._mhi)

    # -- kernel pieces
    def _dlt(self, m):
        d = self.delta[:, None] if m.ndim == 2 else self.delta
        if self.coef is None:
            return np.broadcast_to(d, m.shape).astype(np.float64)
        s = self._s[:, None] if m.ndim == 2 else self._s
        lt = np.log(np.maximum(m, 1e-300) / s)
        c = self.coef
        phi = [np.exp(-(lt - mu) ** 2) for mu in (np.log(.5), np.log(1.5), np.log(3.))]
        if m.ndim == 2:
            return d + sum(c[:, j:j + 1] * phi[j] for j in range(3))
        return d + sum(c[:, j] * phi[j] for j in range(3))

    def _lf(self, y):
        return np.asarray(self.pool.logpdf(y), dtype=np.float64)

    def _build(self, mhi):
        u = np.linspace(0., 1., self.n_grid)
        m = mhi[:, None] * u[None, :] ** 2
        lp = np.column_stack([self._lf(m[:, j]) for j in range(self.n_grid)])
        ln = np.column_stack([self._lf(-m[:, j]) for j in range(self.n_grid)])
        lh = np.logaddexp(lp, ln)
        logit = lp - ln + self._dlt(m)
        h = np.exp(lh)
        k = 1.0 / (1.0 + np.exp(-np.clip(logit, -700, 700)))
        cum = lambda f: np.concatenate([np.zeros((self.n, 1)), np.cumsum(.5 * (f[:, 1:] + f[:, :-1]) * np.diff(m, axis=1), 1)], 1)
        H = cum(h)
        Z = np.maximum(H[:, -1:], _EPS)                                           # moves-conditional normalisation
        U, D = cum(h * k) / Z, cum(h * (1 - k)) / Z
        return {"m": m, "lh": lh - np.log(Z), "logZ": np.log(Z[:, 0]), "logit": logit, "U": U, "D": D}

    # -- probabilities
    @property
    def q(self):
        g = self._grid["U"][:, -1] / np.maximum(self._grid["U"][:, -1] + self._grid["D"][:, -1], _EPS)
        if self._ident.any():                       # R8-B04: identity rows are the parent exactly, not the grid
            g = np.where(self._ident, np.asarray(self.pool.prob_above(np.zeros(self.n)), dtype=np.float64), g)
        return g

    @property
    def p_up(self):
        return (1 - self.p0) * self.q

    @property
    def p_down(self):
        return (1 - self.p0) * (1 - self.q)

    def probabilities(self) -> dict:
        return {"p_up": self.p_up, "p_zero": self.p0, "p_strict_down": self.p_down, "q_move_up": self.q,
                "law_version": LAW_VERSION}

    def _interp(self, key, m):
        """Row-wise linear interpolation on the known grid m = mhi * u^2 (vectorised; flat beyond the grid end)."""
        g = self._grid
        mhi = g["m"][:, -1]
        pos = np.sqrt(np.clip(m / np.maximum(mhi, 1e-300), 0., 1.)) * (self.n_grid - 1)
        i0 = np.minimum(np.floor(pos).astype(np.int64), self.n_grid - 2)
        r = np.arange(self.n)
        x0, x1 = g["m"][r, i0], g["m"][r, i0 + 1]
        t = np.clip((np.minimum(m, mhi) - x0) / np.maximum(x1 - x0, 1e-300), 0., 1.)
        return g[key][r, i0] + t * (g[key][r, i0 + 1] - g[key][r, i0])

    def _cdf_grid(self, y):
        """Right-continuous CDF.  Outside the parent identity this is the grid-bounded law on [-mhi, mhi] (mhi = the
        parent's ``tail`` quantile span): F = 0 / 1 beyond it, and ``logpdf`` is -inf there (one law everywhere)."""
        y = _rows(y, self.n, "y")
        if self.is_parent:
            return np.asarray(self.pool.cdf(y), dtype=np.float64)
        a = np.abs(y)
        U, D = self._interp("U", a), self._interp("D", a)
        Dt, Ut = self._grid["D"][:, -1], self._grid["U"][:, -1]
        tot = np.maximum(Dt + Ut, _EPS)
        Dt, U, D = Dt / tot, U / tot, D / tot
        neg = (1 - self.p0) * (Dt - D)
        pos = (1 - self.p0) * Dt + self.p0 + (1 - self.p0) * U
        return np.clip(np.where(y < 0, neg, pos), 0., 1.)

    def cdf_left(self, y):
        """F(y-): the atom's mass is excluded at y = 0 (exact, no tiny-offset approximation)."""
        y = _rows(y, self.n, "y")
        return self.cdf(y) - np.where(y == 0, self.p0, 0.)

    def _logpdf_grid(self, y):
        """Mixed-measure log score: log p0 at the atom, log density elsewhere (exact, no grid)."""
        y = _rows(y, self.n, "y")
        if self.is_parent:
            return np.asarray(self.pool.logpdf(y), dtype=np.float64)
        a = np.abs(y)
        lp, ln = self._lf(a), self._lf(-a)
        lh = np.logaddexp(lp, ln)
        logit = lp - ln + self._dlt(a)
        lk = -np.logaddexp(0., -logit)
        l1k = -np.logaddexp(0., logit)
        # same normalisation as the CDF grid (logZ), and no density beyond the grid's support
        cont = np.log1p(-self.p0) + lh - self._grid["logZ"] + np.where(y > 0, lk, l1k)
        cont = np.where(a > self._grid["m"][:, -1], -np.inf, cont)
        with np.errstate(divide="ignore"):
            atom = np.log(self.p0)
        return np.where(y == 0, atom, cont)

    def nll(self, y):
        return -self.logpdf(y)

    def _quantile_grid(self, p):
        p = _rows(p, self.n, "p")
        if np.any((p < 0) | (p > 1)):
            raise ValueError("quantile levels must lie in [0, 1]")
        if self.is_parent:
            return np.asarray(self.pool.quantiles_rows(np.clip(p, 1e-15, 1 - 1e-15)[:, None]), dtype=np.float64)[:, 0]
        g = self._grid
        out = np.empty(self.n)
        for i in range(self.n):
            tot = max(g["U"][i, -1] + g["D"][i, -1], _EPS)
            Dt = g["D"][i, -1] / tot
            lo = (1 - self.p0[i]) * Dt
            hi = lo + self.p0[i]
            if p[i] < lo:                       # negative side: F(-m) = (1-p0)(Dt - D(m)) decreasing in m
                F = (1 - self.p0[i]) * (Dt - g["D"][i] / tot)
                out[i] = -np.interp(p[i], F[::-1], g["m"][i][::-1])
            elif p[i] <= hi:                    # atom plateau (generalised inverse)
                out[i] = 0.0
            else:
                F = hi + (1 - self.p0[i]) * g["U"][i] / tot
                out[i] = np.interp(p[i], F, g["m"][i])
        return out

    def pit(self, y, ids=None, seed: int = 0, rng=None):
        """Randomised PIT F(y-) + V (F(y) - F(y-)).  V: a stable hash of (forecast id, seed) - order and subset free -
        or, for research only, ``rng`` draws.  Off the atom F(y-) = F(y) and V has no effect."""
        y = _rows(y, self.n, "y")
        F, Fl = self.cdf(y), self.cdf_left(y)
        v = rng.random(self.n) if rng is not None else _hash_uniform(ids, self.n, seed)
        return Fl + v * (F - Fl)

    def _crps_grid(self, y):
        """CRPS of the ONE fixed law (the grid is never rebuilt from the outcome): grid knots, 0 and y, each with its
        left / right limits; beyond the support F is 0 / 1, so a far outcome adds its exact linear part."""
        y = _rows(y, self.n, "y")
        if self.is_parent:
            return np.asarray(self.pool.crps(y), dtype=np.float64)
        m = self._grid["m"]
        xs = np.sort(np.concatenate([-m[:, ::-1], m, y[:, None]], 1), axis=1)
        return _crps_limits(self.cdf, self.cdf_left, xs, y)

    def _rowwise(self, grid_fn, parent_fn, x, name):
        x = _rows(x, self.n, name)
        out = grid_fn(x)
        if self._ident.any() and not self.is_parent:          # a residual-free row is the parent, whatever the batch
            out = np.where(self._ident, np.asarray(parent_fn(x), dtype=np.float64), out)
        return out

    def cdf(self, y):
        return self._rowwise(self._cdf_grid, self.pool.cdf, y, "y")

    def logpdf(self, y):
        return self._rowwise(self._logpdf_grid, self.pool.logpdf, y, "y")

    def quantile(self, p):
        p = _rows(p, self.n, "p")
        if np.any((p < 0) | (p > 1)):
            raise ValueError("quantile levels must lie in [0, 1]")
        return self._rowwise(self._quantile_grid, lambda u: np.asarray(
            self.pool.quantiles_rows(np.clip(u, 1e-15, 1 - 1e-15)[:, None]))[:, 0], p, "p")

    def crps(self, y):
        return self._rowwise(self._crps_grid, self.pool.crps, y, "y")

    def _moment(self, fn):
        g = self._grid
        tot = np.maximum(g["U"][:, -1] + g["D"][:, -1], _EPS)
        h = np.exp(g["lh"])
        k = 1 / (1 + np.exp(-np.clip(g["logit"], -700, 700)))
        f = fn(g["m"], h, k)
        return np.sum(.5 * (f[:, 1:] + f[:, :-1]) * np.diff(g["m"], axis=1), 1) / tot

    def mean(self):
        """Grid mean of the truncated law; identity rows (the parent) have no certified grid error: UNRESOLVED (R7-07)."""
        out = None if self.is_parent else (1 - self.p0) * self._moment(lambda m, h, k: m * h * (2 * k - 1))
        if self._ident.any():
            mem = getattr(self.pool, "members", None)
            if not mem or len(mem) != 1 or not hasattr(mem[0], "loc") or getattr(mem[0], "recal_g", None) is not None:
                raise UnresolvedMoment("SignMagnitudeLaw.mean on parent-identity rows of a calibrated pool is UNRESOLVED")
            exact = (np.asarray(mem[0].weights) * np.asarray(mem[0].loc)).sum(1)       # raw GMM: exact parent mean
            out = exact if out is None else np.where(self._ident, exact, out)
        return out

    def mean_exp(self):
        """E[exp(R)] has no certified error bound on the truncated grid (R6-09): refused."""
        raise UnresolvedMoment("SignMagnitudeLaw.mean_exp is UNRESOLVED (grid truncation); use FoldedSignTransport")

    def sample(self, rng, size: int):
        return np.column_stack([self.quantile(rng.random(self.n)) for _ in range(int(size))])


# --------------------------------------------------------------------------------------------------------- losses
def _sign_mask(moved, up, *logits):
    """Validate before bool conversion or indexing. Integer masks otherwise gather rows 0 and 1."""
    import torch
    if any(x.shape != moved.shape for x in (up, *logits)):
        raise ValueError("direction labels and logits must have the same shape")
    for x in (moved, up):
        if x.dtype != torch.bool and not bool(((x == 0) | (x == 1)).all()):
            raise ValueError("direction labels must be boolean or 0 / 1")
    mv = moved.bool()
    if bool((up.bool() & ~mv).any()):
        raise ValueError("up=True on a row that did not move (inconsistent labels)")
    return mv


def move_sign_nll(p0_logit, q_logit, moved, up):
    """Candidate A three-class NLL = BCE(move) + 1[move] BCE(sign), mean over rows.  Returns (loss, n_move); with no
    moved row the sign term is absent (no support), never a NaN."""
    import torch
    import torch.nn.functional as F
    mv = _sign_mask(moved, up, p0_logit, q_logit)
    if p0_logit.numel() == 0:
        return p0_logit.sum() + q_logit.sum(), 0
    if not bool(torch.isfinite(p0_logit).all()) or not bool(torch.isfinite(q_logit[mv]).all()):
        raise ValueError("move / sign logits must be finite on the rows they score")
    l_move = F.binary_cross_entropy_with_logits(-p0_logit, mv.to(p0_logit.dtype), reduction="sum")
    l_sign = (F.binary_cross_entropy_with_logits(q_logit[mv], up[mv].to(q_logit.dtype), reduction="sum")
              if bool(mv.any()) else q_logit[mv].sum())          # R8-B03: empty subset sum = 0, never NaN * 0
    return (l_move + l_sign) / p0_logit.numel(), int(mv.sum().item())


def kernel_sign_nll(k0_logit_at_m, delta, up, moved):
    """Candidate B direction term of the mixed NLL: -log k(M) / -log(1 - k(M)) on moved rows, logit k = logit k0(M) +
    delta; the magnitude part is frozen.  Mean over moved rows; (0, 0) without support."""
    import torch
    import torch.nn.functional as F
    mv = _sign_mask(moved, up, k0_logit_at_m, delta)
    n = int(mv.sum().item())
    if n == 0:
        return delta[mv].sum(), 0
    logits = k0_logit_at_m[mv] + delta[mv]
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("sign logits must be finite on moved rows")
    return F.binary_cross_entropy_with_logits(logits, up[mv].to(delta.dtype)), n


# --------------------------------------------------------------------------------------------------------- network
def _torch():
    import torch
    return torch


class DICNet:  # constructed lazily so the module imports without torch
    def __new__(cls, n_odd: int, n_even: int, n_cells: int = 1, hidden: int = 64, rank: int = 4, asym: bool = True,
                seed: int = 11, sign_bias: bool = True):
        torch = _torch()
        nn = torch.nn

        class _Net(nn.Module):
            """delta_sign = odd(x) * (1 + adapter[cell]) + bias[cell] + asym(x); delta_p0 = even(x) + bias0[cell].
            odd(x) = g(x_odd, x_even) - g(-x_odd, x_even) is odd in the signed inputs; asym is a small linear map
            (shrunk by ``asym_penalty``).  Output layers are zero: the network starts at the parent exactly.
            ``sign_bias=False``: no constant in delta_sign (no cell bias, no asym intercept) - a drift-free residual."""

            def __init__(self):
                super().__init__()
                gen = torch.Generator().manual_seed(seed)
                self.n_odd, self.n_even = n_odd, n_even
                d = n_odd + n_even
                self.g1 = nn.Linear(d, hidden)
                self.g2 = nn.Linear(hidden, hidden)
                self.out = nn.Linear(hidden, 2)
                with torch.no_grad():
                    for lin in (self.g1, self.g2):
                        lin.weight.copy_(torch.randn(lin.weight.shape, generator=gen) / np.sqrt(lin.in_features))
                        lin.bias.zero_()
                    self.out.weight.zero_(); self.out.bias.zero_()
                # a small random, b zero: the adapter starts at 1 and still receives gradients (both zero would not)
                self.cell_a = nn.Parameter(torch.randn(n_cells, rank, generator=gen) * .1)
                self.cell_b = nn.Parameter(torch.zeros(rank))
                self.cell_bias = nn.Parameter(torch.zeros(n_cells, 2))
                self.sign_bias = bool(sign_bias)
                self.asym = nn.Linear(d, 1, bias=self.sign_bias) if asym else None
                if self.asym is not None:
                    with torch.no_grad():
                        self.asym.weight.zero_()
                        if self.asym.bias is not None:
                            self.asym.bias.zero_()

            def _g(self, xo, xe):
                return self.out(torch.tanh(self.g2(torch.tanh(self.g1(torch.cat([xo, xe], -1))))))

            def forward(self, xo, xe, cell):
                gp, gn = self._g(xo, xe), self._g(-xo, xe)
                odd = gp[..., 0] - gn[..., 0]
                even = .5 * (gp[..., 1] + gn[..., 1])
                ad = 1.0 + self.cell_a[cell] @ self.cell_b
                ds = odd * ad + (self.cell_bias[cell, 0] if self.sign_bias else 0.0)
                if self.asym is not None:
                    ds = ds + self.asym(torch.cat([xo, xe], -1))[..., 0]
                return ds, even + self.cell_bias[cell, 1]

            def asym_penalty(self):
                return self.out.weight.new_zeros(()) if self.asym is None else (self.asym.weight ** 2).sum()

        return _Net()


def fit_dic(net, train: dict, select: dict, *, mode: str = "kernel", epochs: int = 50, lr: float = 3e-3,
            batch: int = 1024, asym_l2: float = 1e-2, weight_decay: float = 1e-4, patience: int = 5, seed: int = 11):
    """Train only ``net`` (own Adam) on frozen-parent arrays.  Dicts of tensors: ``xo`` [N, Fo], ``xe`` [N, Fe],
    ``cell`` [N] long, ``base_q`` [N] (mode "head": logit of the parent move-up probability; mode "kernel": logit k0 at
    the realised magnitude), ``base_p0`` [N] (logit of the parent / causal p0), ``moved`` [N], ``up`` [N].
    Early stop on the selection loss, best state restored.  Returns the per-epoch history."""
    torch = _torch()
    if int(epochs) < 0 or int(batch) < 1 or not (lr > 0) or int(patience) < 1:
        raise ValueError("epochs >= 0, batch >= 1, lr > 0, patience >= 1 required")
    if mode not in ("kernel", "head", "sign"):
        raise ValueError("mode must be 'kernel', 'head' or 'sign'")
    def frozen_data(data):
        keys = ("xo", "xe", "cell", "base_q", "moved", "up") + (("base_p0",) if mode == "head" else ())
        d = {k: data[k].detach() for k in keys}
        cell = d["cell"]
        if cell.ndim != 1 or cell.dtype not in (torch.int32, torch.int64) or bool(
                ((cell < 0) | (cell >= net.cell_bias.shape[0])).any()):
            raise ValueError("cell must be a vector of valid direction cell indices")
        for k, width in (("xo", net.n_odd), ("xe", net.n_even)):
            if d[k].shape != (cell.numel(), width) or not bool(torch.isfinite(d[k]).all()):
                raise ValueError(f"{k} must be a finite feature matrix aligned with cell")
        mv = _sign_mask(d["moved"], d["up"], cell, d["base_q"])
        if not bool(torch.isfinite(d["base_q"][mv]).all()):
            raise ValueError("base_q must be finite on moved rows")
        if mode == "head" and (d["base_p0"].shape != cell.shape or not bool(torch.isfinite(d["base_p0"]).all())):
            raise ValueError("base_p0 must be finite and aligned with cell")
        d["moved"], d["up"] = mv, d["up"].bool()
        return d

    train, select = frozen_data(train), frozen_data(select)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)

    def loss_on(d, idx=None):
        s = (lambda t: t) if idx is None else (lambda t: t[idx])
        ds, dp = net(s(d["xo"]), s(d["xe"]), s(d["cell"]))
        if mode == "head":
            return move_sign_nll(s(d["base_p0"]) + dp, s(d["base_q"]) + ds, s(d["moved"]), s(d["up"]))
        # Sign and kernel use different frozen base logits but the same conditional BCE.
        return kernel_sign_nll(s(d["base_q"]), ds, s(d["up"]), s(d["moved"]))

    net.eval()
    with torch.no_grad():                                # the untrained (zero-residual) net is the no-op candidate
        best = float(loss_on(select)[0])
    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    bad, hist, best_ep = 0, [{"epoch": 0, "selection": best}], 0
    if not np.isfinite(best):
        best = np.inf
    n = train["xo"].shape[0]
    for ep in range(int(epochs)):
        net.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            l, k = loss_on(train, idx)
            if k == 0 and mode != "head":   # head: the movement term is defined on flat rows too
                continue
            l = l + asym_l2 * net.asym_penalty()
            opt.zero_grad(); l.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            sl, _ = loss_on(select)
        sl = float(sl)
        hist.append({"epoch": ep + 1, "selection": sl})
        if np.isfinite(sl) and sl < best - 1e-7:
            best, bad, best_ep = sl, 0, ep + 1
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    for h in hist:                                    # the epoch whose state was actually restored
        h["selected"] = h["epoch"] == best_ep
    return hist


# --------------------------------------------------------------------------------------------------- online mixer
class FixedShareDelayedMixer:
    """Fixed-share expert mixture of move-up probabilities with delayed feedback (Herbster & Warmuth; Joulani et al.).

    ``issue`` stores an immutable ticket: the experts' q, the weight vector and the published mixture at issue time; a
    retry returns the stored mixture (a past forecast never changes).  ``mature`` is two-phase: the whole call is
    normalised and validated (duplicates with identical content collapse, any conflict refuses the call) before any
    state changes, then per group and per maturity time ``w' ∝ w exp(-eta * mean_t loss_e)`` (log loss on moved rows,
    one timestamp counted once) and ``w = (1 - rho) w' + rho pi``.  A group's maturity time is final once applied: a
    later call at the same or an earlier time is refused (the caller must deliver one timestamp in one call), and a
    ticket issued before an applied maturity of its group is refused (it would see later feedback)."""

    version = MIXER_VERSION

    def __init__(self, n_experts: int, eta: float = 1.0, rho: float = .01, prior=None, clip: float = 1e-6):
        if (isinstance(n_experts, bool) or int(n_experts) != n_experts or n_experts < 1 or not np.isfinite(eta)
                or not (eta > 0) or not (0 <= rho <= 1) or not (0 < clip < .5)):
            raise ValueError("invalid mixer hyper-parameters")
        self.E, self.eta, self.rho, self.clip = int(n_experts), float(eta), float(rho), float(clip)
        # For tiny clips, 1 - clip can round to 1. A down move would
        # then evaluate log1p(-1) for an expert that forecast certainty.
        self._upper = min(1. - self.clip, np.nextafter(1., 0.))
        pi = np.full(self.E, 1.0 / self.E) if prior is None else np.asarray(prior, dtype=np.float64)
        if pi.shape != (self.E,) or not np.isfinite(pi).all() or np.any(pi < 0) or not np.isclose(pi.sum(), 1.0):
            raise ValueError("prior must be a probability vector over the experts")
        self.pi = pi / pi.sum()
        self.w: dict = {}
        self.tickets: dict = {}
        self.settled: dict = {}
        self.last_t: dict = {}

    def weights(self, group):
        return self.w.get(group, self.pi).copy()

    @staticmethod
    def _time(x, name):
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
            raise ValueError(f"{name} must be an integer timestamp (ns), not {type(x).__name__}")
        return int(x)

    @staticmethod
    def _flag(x, name):
        if isinstance(x, (bool, np.bool_)) or (isinstance(x, (int, np.integer)) and x in (0, 1)):
            return bool(x)
        raise ValueError(f"{name} must be a boolean (or 0 / 1)")

    def issue(self, ticket, group, q_experts, issued_at) -> float:
        t = self._time(issued_at, "issued_at")
        q = np.asarray(q_experts, dtype=np.float64)
        if q.shape != (self.E,) or not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
            raise ValueError("q_experts must be probabilities in [0, 1], one per expert")
        q = np.clip(q, self.clip, self._upper)
        if ticket in self.tickets:
            g0, q0, t0, _, pub = self.tickets[ticket]
            if (g0, q0, t0) != (group, tuple(q.tolist()), t):
                raise ValueError(f"ticket {ticket!r} already issued with different content")
            return pub                                     # retry: the forecast published at issue time
        if t < self.last_t.get(group, -np.inf):
            raise ValueError("issue time precedes an applied maturity of this group (it would see later feedback)")
        w = self.weights(group)
        pub = float(w @ q)
        self.tickets[ticket] = (group, tuple(q.tolist()), t, tuple(w.tolist()), pub)
        return pub

    def mature(self, rows, now) -> int:
        """``rows``: iterable of (ticket, moved, up, available_at).  Returns the number of new settlements."""
        now = self._time(now, "now")
        seen: dict = {}
        for ticket, moved, up, avail in rows:                # phase 1: normalise + validate, no state change
            if ticket not in self.tickets:
                raise ValueError(f"unknown ticket {ticket!r}")
            out = (self._flag(moved, "moved"), self._flag(up, "up"))
            avail = self._time(avail, "available_at")
            issued = self.tickets[ticket][2]
            if not issued < avail <= now:
                raise ValueError("outcomes must be available after issue and not after now")
            rec = (out, avail)
            if ticket in seen and seen[ticket] != rec:
                raise ValueError(f"ticket {ticket!r} has conflicting outcomes in one call")
            if ticket in self.settled and self.settled[ticket] != rec:
                raise ValueError(f"ticket {ticket!r} conflicts with its settled outcome")
            seen[ticket] = rec
        batch: dict = {}
        for ticket, (out, avail) in seen.items():
            if ticket in self.settled:
                continue                                    # identical re-delivery: no-op
            group, q = self.tickets[ticket][0], self.tickets[ticket][1]
            batch.setdefault((group, avail), []).append((ticket, q, out))
        for (group, avail) in batch:
            if avail <= self.last_t.get(group, -np.inf):
                raise ValueError("this group's maturity time is already final (deliver one timestamp in one call)")
        n_new = 0                                            # phase 2: apply in time order
        for (group, avail) in sorted(batch, key=lambda k: k[1]):
            items = batch[(group, avail)]
            losses = [-(np.log(q) if up else np.log1p(-np.asarray(q))) for _, q, (moved, up) in items if moved]
            if losses:
                ell = np.mean(np.asarray(losses, dtype=np.float64), axis=0)
                lw = np.log(np.maximum(self.weights(group), 1e-300)) - self.eta * (ell - ell.min())
                w = np.exp(lw - lw.max()); w = w / w.sum()
                self.w[group] = (1 - self.rho) * w + self.rho * self.pi
            self.last_t[group] = avail
            for ticket, _, out in items:
                self.settled[ticket] = (out, avail)
                n_new += 1
        return n_new

    def state_dict(self) -> dict:
        body = {"version": self.version, "E": self.E, "eta": self.eta, "rho": self.rho, "clip": self.clip,
                "pi": self.pi.tolist(), "w": {json.dumps(k): v.tolist() for k, v in self.w.items()},
                "tickets": {json.dumps(k): [v[0], list(v[1]), v[2], list(v[3]), v[4]] for k, v in self.tickets.items()},
                "settled": {json.dumps(k): [list(v[0]), v[1]] for k, v in self.settled.items()},
                "last_t": {json.dumps(k): v for k, v in self.last_t.items()}}
        body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        return body

    @classmethod
    def from_state(cls, st: dict) -> "FixedShareDelayedMixer":
        """Integrity (hash) AND semantics: weight vectors on the simplex, tickets / settlements consistent."""
        st = dict(st)
        sha = st.pop("sha256", None)
        if st.get("version") != MIXER_VERSION or sha != hashlib.sha256(json.dumps(st, sort_keys=True).encode()).hexdigest():
            raise ValueError("mixer state: unknown version or hash mismatch")
        m = cls(st["E"], st["eta"], st["rho"], st["pi"], st["clip"])
        m.w = {_tup(json.loads(k)): np.asarray(v, dtype=np.float64) for k, v in st["w"].items()}
        m.tickets = {_tup(json.loads(k)): (_tup(v[0]), tuple(v[1]), m._time(v[2], "issued_at"), tuple(v[3]), float(v[4]))
                     for k, v in st["tickets"].items()}
        m.settled = {_tup(json.loads(k)): ((m._flag(v[0][0], "moved"), m._flag(v[0][1], "up")),
                                          m._time(v[1], "available_at")) for k, v in st["settled"].items()}
        m.last_t = {_tup(json.loads(k)): m._time(v, "last_t") for k, v in st["last_t"].items()}
        for w in list(m.w.values()) + [np.asarray(t[3]) for t in m.tickets.values()]:
            if w.shape != (m.E,) or np.any(w < 0) or not np.isclose(w.sum(), 1.0, rtol=0., atol=1e-12):
                raise ValueError("mixer state: a weight vector is not on the simplex")
        # Reconstruct the complete watermark in one pass. Missing groups would
        # otherwise allow new past tickets to use weights learned in the future.
        latest, learned = {}, set()
        for k, ((moved, _), avail) in m.settled.items():
            if k not in m.tickets or not m.tickets[k][2] < avail:
                raise ValueError("mixer state: settlement without a matching earlier ticket")
            group = m.tickets[k][0]
            latest[group] = max(latest.get(group, avail), avail)
            if moved:
                learned.add(group)
        if latest != m.last_t or learned != m.w.keys():
            raise ValueError("mixer state: maturity watermarks or learned groups disagree with settlements")
        for _, q, _, w, pub in m.tickets.values():
            q = np.asarray(q, dtype=np.float64)
            if (q.shape != (m.E,) or not np.isfinite(q).all() or np.any((q < m.clip) | (q > m._upper))
                    or not np.isclose(pub, float(np.dot(w, q)), atol=1e-12, rtol=0.)):
                raise ValueError("mixer state: a ticket's published value does not match its weights and experts")
        return m


# -------------------------------------------------------------------------------------------------------- metrics
def _auc(p, y):
    from scipy.stats import rankdata
    pos, n = y.sum(), y.size
    if pos == 0 or pos == n:
        return None
    r = rankdata(p)
    return float((r[y].sum() - pos * (pos + 1) / 2) / (pos * (n - pos)))


def direction_metrics(q, up, moved=None, *, p0=None, clim=None, groups=None) -> dict:
    """Move-conditional direction scores of ``q`` = P(up | move).  ``clim``: climatology probability (scalar or per
    row; default the in-sample move-up rate, a diagnostic only).  ``p0``: zero-atom probabilities (p0 Brier and the
    three-class Brier are reported separately).  Every row is scored; no abstention."""
    q = np.asarray(q, dtype=np.float64)
    up_a = np.asarray(up)
    if q.ndim != 1 or up_a.shape != q.shape or not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
        raise ValueError("q must be a 1-D vector of probabilities aligned with up")
    if up_a.dtype != bool and not np.isin(up_a, (0, 1)).all():
        raise ValueError("up must be boolean (or 0 / 1)")
    up = up_a.astype(bool)
    moved = np.ones(q.size, bool) if moved is None else np.asarray(moved)
    if moved.shape != q.shape or (moved.dtype != bool and not np.isin(moved, (0, 1)).all()):
        raise ValueError("moved must be boolean (or 0 / 1) and aligned with q")
    moved = moved.astype(bool)
    out = {"n": int(q.size), "n_move": int(moved.sum()), "clim_source": "given" if clim is not None else
           "in_sample_diagnostic"}
    if p0 is not None:
        p0 = np.broadcast_to(np.asarray(p0, dtype=np.float64), q.shape)
        if not np.isfinite(p0).all() or np.any((p0 < 0) | (p0 > 1)):
            raise ValueError("p0 must be probabilities")
        if q.size:
            out["p0_brier"] = float(np.mean((p0 - ~moved) ** 2))
            pu, pd = (1 - p0) * q, (1 - p0) * (1 - q)
            yu, yd = moved & up, moved & ~up
            out["brier3"] = float(np.mean((pu - yu) ** 2 + (pd - yd) ** 2 + (p0 - ~moved) ** 2))
            out["up_brier_unconditional"] = float(np.mean((pu - yu) ** 2))
        else:
            out.update(p0_brier=None, brier3=None, up_brier_unconditional=None)
    if clim is not None:
        clim = np.broadcast_to(np.asarray(clim, dtype=np.float64), q.shape)
        if not np.isfinite(clim).all() or np.any((clim < 0) | (clim > 1)):
            raise ValueError("clim must contain probabilities")
    if not moved.any():
        out["support"] = "NO_SUPPORT"
        return out
    # Only logarithms need protection. Clipping before ranking creates false ties.
    qm, ym = q[moved], up[moved]
    c = ym.mean() if clim is None else clim[moved]
    bc = np.mean((c - ym) ** 2)

    def log_loss(p):
        return -np.mean(np.where(ym, np.log(np.maximum(p, _EPS)), np.log1p(-np.minimum(p, 1 - _EPS))))

    ll, llc = log_loss(qm), log_loss(c)
    pred = qm > .5
    tp, tn = np.sum(pred & ym), np.sum(~pred & ~ym)
    fp, fn = np.sum(pred & ~ym), np.sum(~pred & ym)
    both = bool(ym.any() and (~ym).any())                         # a one-class slice: class metrics UNRESOLVED
    rec_u = tp / (tp + fn) if tp + fn else None
    rec_d = tn / (tn + fp) if tn + fp else None
    den = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))      # floats: no int64 overflow
    from .isotonic import corp_brier
    corp = corp_brier(qm, ym)
    bs = corp["score"]
    bounded = np.clip(qm, _EPS, 1 - _EPS)
    lq = np.log(bounded / (1 - bounded))
    slope = None
    # A separating threshold has no finite logistic calibration slope.
    if both and lq[ym].min() < lq[~ym].max() and lq[~ym].min() < lq[ym].max():
        b = np.zeros(2); X = np.column_stack([np.ones_like(lq), lq])
        for _ in range(25):
            pr = 1 / (1 + np.exp(-np.clip(X @ b, -700, 700))); g = X.T @ (ym - pr)
            Hm = (X * (pr * (1 - pr))[:, None]).T @ X + 1e-9 * np.eye(2)
            b = b + np.linalg.solve(Hm, g)
        slope = float(b[1]) if np.isfinite(b).all() and abs(b[1]) < 1e3 else None   # separation -> None
    down_ap = None
    if both:                                                       # PR-AUC of the downside alarm (score 1 - q)
        # tie-aware AP of the downside alarm (score 1 - q): one threshold per distinct score
        u_, inv_ = np.unique(qm, return_inverse=True)  # ascending q preserves even sub-epsilon differences
        pos_ = np.bincount(inv_, (~ym).astype(float), minlength=u_.size); cnt_ = np.bincount(inv_, minlength=u_.size)
        tp_, k_ = np.cumsum(pos_), np.cumsum(cnt_)
        down_ap = float(np.sum((tp_ / k_) * pos_) / pos_.sum())
    out.update({"brier": float(bs), "brier_clim": float(bc), "brier_skill": float(1 - bs / bc) if bc > 0 else None,
                "logloss": float(ll), "logloss_clim": float(llc), "auc": _auc(qm, ym),
                "balanced_accuracy": float(.5 * (rec_u + rec_d)) if both else None,
                "recall_up": None if rec_u is None else float(rec_u), "recall_down": None if rec_d is None else float(rec_d),
                "precision_up": float(tp / (tp + fp)) if tp + fp else None,
                "precision_down": float(tn / (tn + fn)) if tn + fn else None, "average_precision_down": down_ap,
                "mcc": (float((float(tp) * tn - float(fp) * fn) / den) if den > 0 else None) if both else None,
                "spread": float(qm.std()), "slope": slope,
                "corp": {k: corp[k] for k in ("mcb", "dsc", "unc")}})
    if groups is not None:
        g = np.asarray(groups)[moved]
        aucs = [a for a in (_auc(qm[g == k], ym[g == k]) for k in np.unique(g)) if a is not None]
        out["auc_macro"] = float(np.mean(aucs)) if aucs else None
    return out


def paired_block_diff(score_a, score_b, blocks, *, n_boot: int = 2000, seed: int = 0, min_blocks: int = 20,
                      keys=None, block_len: int = 1, keys_b=None) -> dict:
    """Paired block bootstrap of mean(score_a - score_b); ``blocks`` = ordered physical-time block id per row (all
    assets and seeds of one block together).  ``keys`` (R8-B07): per-row event keys that must be unique (a pairing,
    not a length match).  ``block_len`` > 1: circular moving blocks of that many consecutive time blocks (cover the
    label span, e.g. h for overlapping h-bar labels); support counts EFFECTIVE blocks = time blocks / block_len."""
    a, b, bl = np.asarray(score_a, dtype=np.float64), np.asarray(score_b, dtype=np.float64), np.asarray(blocks)
    if a.ndim != 1 or a.shape != b.shape or bl.shape != a.shape:
        raise ValueError("paired scores and blocks must be 1-D and the same length (no broadcasting)")
    for value in (n_boot, block_len, min_blocks):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError("n_boot, block_len and min_blocks must be positive integers")
    n_boot, block_len = int(n_boot), int(block_len)
    if bl.dtype.kind in "fcMm" and not np.isfinite(bl).all():
        raise ValueError("block ids cannot be missing")

    def event_index(values):
        # Preserve the types in composite keys such as (asset, asof_ns).
        k = np.asarray(values, dtype=object)
        if k.ndim not in (1, 2) or len(k) != len(a) or (k.ndim == 2 and not k.shape[1]):
            raise ValueError("one event key per score is required")
        rows = k[:, None] if k.ndim == 1 else k
        index = {}
        for i, row in enumerate(rows):
            if any(x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)) for x in row):
                raise ValueError("paired event keys cannot be missing")
            key = tuple(row)
            if key in index:
                raise ValueError("paired event keys must be unique and one per row")
            index[key] = i
        return index

    if keys is not None:
        ia = event_index(keys)
        if keys_b is not None:
            ib = event_index(keys_b)
            if ia.keys() != ib.keys():
                raise ValueError("score_a and score_b do not hold the same unique event keys")
            b = b[[ib[key] for key in ia]]
    elif keys_b is not None:
        raise ValueError("keys_b needs keys (the event keys of score_a)")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("paired scores must be finite")
    d = a - b
    u, inv = np.unique(bl, return_inverse=True)
    if u.size < 2:
        return {"mean": float(d.mean()) if d.size else None, "lo": None, "hi": None,
                "blocks": int(u.size), "effective_blocks": int(u.size // block_len),
                "block_len": block_len, "support": "NO_SUPPORT"}
    s, c = np.bincount(inv, d), np.bincount(inv)
    rng = np.random.default_rng(seed)
    if block_len > 1 and np.issubdtype(u.dtype, np.integer):
        # Preserve calendar gaps up to the maximum reach of a moving block.
        offsets = np.cumsum([0] + [min(int(y) - int(x), block_len + 1) for x, y in zip(u, u[1:])])
        s_f, c_f = np.zeros(offsets[-1] + 1), np.zeros(offsets[-1] + 1)
        s_f[offsets], c_f[offsets] = s, c
        s, c = s_f, c_f
    # Bound working memory independently of the number of bootstrap draws.
    # The draw order and reduction order within each replicate stay unchanged.
    width = min(block_len, s.size)
    nb = (s.size + width - 1) // width
    chunk = max(1, (1 << 20) // (nb * width))
    bs = np.empty(n_boot)
    for start in range(0, n_boot, chunk):
        count = min(chunk, n_boot - start)
        idx = rng.integers(0, s.size, (count, nb))
        if width > 1:
            idx = ((idx[:, :, None] + np.arange(width)) % s.size).reshape(count, -1)[:, :s.size]
        cs = c[idx].sum(1)
        bs[start:start + count] = s[idx].sum(1) / np.where(cs > 0, cs, np.nan)
    bs = bs[np.isfinite(bs)]
    eff = u.size // block_len
    if not bs.size:
        return {"mean": float(d.mean()), "lo": None, "hi": None, "blocks": int(u.size),
                "effective_blocks": int(eff), "block_len": block_len, "support": "NO_SUPPORT"}
    return {"mean": float(d.mean()), "lo": float(np.quantile(bs, .025)), "hi": float(np.quantile(bs, .975)),
            "blocks": int(u.size), "effective_blocks": int(eff), "block_len": block_len,
            "support": "OK" if eff >= min_blocks else "UNRESOLVED"}


# ------------------------------------------------------------------------------------------- folded sign transport
FOLDED_LAW_VERSION = "folded_sign_transport_v1"


class FoldedSignTransport:
    """DIC-R3 law adapter (``folded_sign_transport_v1``): moves sign mass inside magnitude bands of the frozen
    continuous parent ``G`` so that ``g~(m) + g~(-m) = g(m) + g(-m)`` at EVERY magnitude (the moving |R| law is the
    parent's), with band up-shares ``q_k`` and an exact-zero atom ``p0``.

    ``q``: [N] (one band) or [N, K] target up-share per band; ``edges``: K+1 band edges on [0, inf) in the parent's
    units (default one band ``[0, inf)``), or ``"folded_quantile"`` with ``levels`` (parent folded-CDF quantiles at
    issue time, never the realised label).  Per band ``A = G(b) - G(a)`` (via survival), ``B = G(-a) - G(-b)``,
    ``Delta = W q - A``; ``c+ = max(Delta, 0) / B`` of the negative mass flips up, ``c- = max(-Delta, 0) / A`` flips
    down.  ``q = A / W`` everywhere gives ``c+ = c- = 0`` (the parent law).  An impossible transfer (mass asked from an
    empty side) is refused.  With ``p0`` fixed, P(|R| <= m) and all |R| moments are the parent's; E[R], Var(R),
    equal-tail intervals, VaR / ES, CRPS and NLL may change.  The parent must be continuous (no atom)."""

    law_version = FOLDED_LAW_VERSION

    def __init__(self, pool, q, p0=0.0, edges=None, *, levels=(0., .5, .9, 1.), tail: float = 1e-9):
        self.pool, self.n = pool, int(pool.n)
        n_band = (len(levels) - 1 if isinstance(edges, str) else (1 if edges is None else len(edges) - 1))
        if not (0 < tail < .5):
            raise ValueError("tail must lie in (0, 0.5)")
        parent = q is None                                   # q=None: the parent's own band shares (identity law)
        if not parent and np.asarray(q).dtype == bool:
            raise ValueError("q must be probabilities, not booleans")
        q = np.full((self.n, n_band), .5) if parent else np.asarray(q, dtype=np.float64)
        if q.ndim > 2 or q.size == 0:
            raise ValueError("q must be [N] or [N, K]")
        q = q.reshape(self.n, -1) if q.ndim <= 1 else q
        if q.shape[0] != self.n or not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
            raise ValueError("q must be finite shares in [0, 1], one row per forecast")
        self.K = q.shape[1]
        self.p0 = _rows(p0, self.n, "p0")
        if np.any((self.p0 < 0) | (self.p0 >= 1)):
            raise ValueError("p0 must lie in [0, 1)")
        if isinstance(edges, str):
            lv = np.asarray(levels, dtype=np.float64)
            if edges != "folded_quantile" or lv.size != self.K + 1 or lv[0] != 0 or lv[-1] != 1 \
                    or not np.isfinite(lv).all() or np.any(np.diff(lv) <= 0):
                raise ValueError("edges='folded_quantile' needs K + 1 increasing levels from 0 to 1")
            self.levels = tuple(float(v) for v in lv)
            self.edges = np.column_stack([self._folded_quantile(lv) for lv in levels])
        else:
            self.levels = None
            e = np.array([0., np.inf]) if edges is None else np.asarray(edges, dtype=np.float64)
            if e.ndim != 1 or e.size != self.K + 1 or e[0] != 0 or e[-1] != np.inf or np.isnan(e).any() \
                    or not np.isfinite(e[:-1]).all() or np.any(np.diff(e) <= 0):
                raise ValueError("edges must be increasing, start at 0, end at inf and give one band per q column")
            self.edges = np.broadcast_to(e, (self.n, self.K + 1)).copy()
        a, b = self.edges[:, :-1], self.edges[:, 1:]
        self.A = self._S(a) - self._S(b)                     # positive band mass
        self.B = self._G(-a) - self._G(-b)                   # negative band mass
        self.W = self.A + self.B
        if parent:
            q = np.divide(self.A, self.W, out=np.full_like(self.A, .5), where=self.W > 0)
        dlt = self.W * q - self.A
        with np.errstate(divide="ignore", invalid="ignore"):
            cp = np.where(dlt > 0, dlt / self.B, 0.0)
            cm = np.where(dlt < 0, -dlt / self.A, 0.0)
        bad = ((dlt > 0) & ~(self.B > 0)) | ((dlt < 0) & ~(self.A > 0)) | (cp > 1 + 1e-12) | (cm > 1 + 1e-12)
        if np.any(bad & (self.W > 0)):
            raise ValueError("q asks for sign mass a band does not hold (impossible transfer)")
        self.cp, self.cm = np.clip(np.where(self.W > 0, cp, 0.), 0, 1), np.clip(np.where(self.W > 0, cm, 0.), 0, 1)
        self.q_band = np.where(self.W > 0, q, np.divide(self.A, self.W, out=np.full_like(q, .5), where=self.W > 0))
        self.q = np.clip((self.W * self.q_band).sum(1) / np.maximum(self.W.sum(1), _EPS), 0., 1.)
        lv = np.column_stack([np.full(self.n, tail), np.full(self.n, 1 - tail)])
        self._bounds = np.asarray(pool.quantiles_rows(lv), dtype=np.float64)

    # -- parent primitives (row-wise, x [N] or [N, K])
    def _G(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            return self._eval(self.pool.cdf, x, 0., 1.)
        return np.column_stack([self._G(x[:, j]) for j in range(x.shape[1])])

    def _eval(self, fn, x, at_neg_inf, at_pos_inf):
        """Parent call on finite points only (rows keep their own parameters; infinities use the exact limits)."""
        out = np.where(np.isneginf(x), at_neg_inf, at_pos_inf).astype(np.float64)
        fin = np.isfinite(x)
        if fin.all():
            return np.asarray(fn(x), dtype=np.float64)
        if fin.any():
            out[fin] = np.asarray(fn(np.where(fin, x, 0.)), dtype=np.float64)[fin]
        return out

    def _S(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            return self._eval(self.pool.prob_above, x, 1., 0.)
        return np.column_stack([self._S(x[:, j]) for j in range(x.shape[1])])

    def _folded_quantile(self, level):
        if level <= 0:
            return np.zeros(self.n)
        if level >= 1:
            return np.full(self.n, np.inf)
        lo, hi = np.zeros(self.n), np.ones(self.n)
        for _ in range(200):                                        # R8-B05: bounded bracketing
            short = self._G(hi) - self._G(-hi) < level
            if not short.any():
                break
            hi = np.where(short, hi * 2, hi)
        else:
            raise UnresolvedMoment("folded quantile bracket did not close (UNRESOLVED)")
        for _ in range(80):
            mid = .5 * (lo + hi)
            ok = self._G(mid) - self._G(-mid) >= level
            lo, hi = np.where(ok, lo, mid), np.where(ok, mid, hi)
        return hi

    # -- probabilities
    @property
    def p_up(self):
        return (1 - self.p0) * self.q

    @property
    def p_down(self):
        return (1 - self.p0) * (1 - self.q)

    def probabilities(self) -> dict:
        return {"p_up": self.p_up, "p_zero": self.p0, "p_strict_down": self.p_down, "q_move_up": self.q,
                "q_band": self.q_band, "law_version": FOLDED_LAW_VERSION}

    def _UD_tail(self, m):
        """Moving positive / negative mass with magnitude > m, summed directly from the band remainders (R8-B05: no
        p_down - D cancellation, so far tails keep their relative accuracy)."""
        m = np.asarray(m, dtype=np.float64)[:, None]
        a, b = self.edges[:, :-1], self.edges[:, 1:]
        bb = np.clip(m, a, b)
        At = self._S(bb) - self._S(b)
        Bt = self._G(-bb) - self._G(-b)
        return ((1 - self.cm) * At + self.cp * Bt).sum(1), ((1 - self.cp) * Bt + self.cm * At).sum(1)

    def cdf(self, y):
        y = _rows(y, self.n, "y")
        Ut, Dt = self._UD_tail(np.abs(y))
        return np.clip(np.where(y < 0, (1 - self.p0) * Dt, 1.0 - (1 - self.p0) * Ut), 0., 1.)

    def sf(self, y):
        """P(R > y), the upper tail summed directly (stable for large y)."""
        y = _rows(y, self.n, "y")
        Ut, Dt = self._UD_tail(np.abs(y))
        return np.clip(np.where(y < 0, 1.0 - (1 - self.p0) * Dt, (1 - self.p0) * Ut), 0., 1.)

    def cdf_left(self, y):
        y = _rows(y, self.n, "y")
        return self.cdf(y) - np.where(y == 0, self.p0, 0.)

    def _band(self, m):
        k = (m[:, None] >= self.edges[:, 1:]).sum(1)
        return np.minimum(k, self.K - 1)

    def logpdf(self, y):
        """log density off the atom (mixed-measure log score: log p0 at y = 0)."""
        y = _rows(y, self.n, "y")
        m = np.abs(y)
        k, r = self._band(m), np.arange(self.n)
        cp, cm = self.cp[r, k], self.cm[r, k]
        lp, ln = np.asarray(self.pool.logpdf(m), float), np.asarray(self.pool.logpdf(-m), float)
        with np.errstate(divide="ignore"):
            up = np.logaddexp(np.log1p(-cm) + lp, np.log(cp) + ln)
            dn = np.logaddexp(np.log1p(-cp) + ln, np.log(cm) + lp)
            atom = np.log(self.p0)
        return np.where(y == 0, atom, np.log1p(-self.p0) + np.where(y > 0, up, dn))

    def nll(self, y):
        return -self.logpdf(y)

    def quantile(self, u):
        """Generalised inverse inf{r : F(r) >= u} by bracketing + bisection (atom plateau -> 0)."""
        u = _rows(u, self.n, "u")
        if np.any((u <= 0) | (u >= 1)):
            raise ValueError("quantile levels must lie in (0, 1)")
        lo, hi = -np.maximum(np.abs(self._bounds[:, 0]), 1e-9), np.maximum(np.abs(self._bounds[:, 1]), 1e-9)
        for _ in range(60):
            need_lo, need_hi = self.cdf(lo) >= u, self.cdf(hi) < u
            if not (need_lo.any() or need_hi.any()):
                break
            lo, hi = np.where(need_lo, lo * 2, lo), np.where(need_hi, hi * 2, hi)
        if np.any(self.cdf(lo) >= u) or np.any(self.cdf(hi) < u):
            raise RuntimeError("quantile bracket failed (level beyond the representable tail)")
        for _ in range(64):
            mid = .5 * (lo + hi)
            ok = self.cdf(mid) >= u
            lo, hi = np.where(ok, lo, mid), np.where(ok, mid, hi)
        pm = self.p_down
        plateau = (self.p0 > 0) & (u > pm) & (u <= pm + self.p0)
        return np.where(plateau, 0.0, hi)

    def pit(self, y, ids=None, seed: int = 0):
        """Randomised PIT F(y-) + V (F(y) - F(y-)); V from a stable hash of (forecast id, seed), row-order free."""
        y = _rows(y, self.n, "y")
        F, Fl = self.cdf(y), self.cdf_left(y)
        return Fl + _hash_uniform(ids, self.n, seed) * (F - Fl)

    def _mgrid(self, n_grid, extra=None):
        mhi = np.maximum(np.abs(self._bounds).max(1), 1e-9)
        if extra is not None:
            mhi = np.maximum(mhi, np.abs(extra) * 1.001 + 1e-12)
        u = np.linspace(0., 1., n_grid)
        knots = np.where(np.isfinite(self.edges), self.edges, 0.)
        m = np.concatenate([mhi[:, None] * u[None, :] ** 2, knots], 1)
        return np.sort(m, axis=1)

    def _raw_gmm(self):
        """(w, mu, sigma) when the parent is an uncalibrated Gaussian mixture (closed-form band moments), else None."""
        mem = getattr(self.pool, "members", None)
        if not mem or len(mem) != 1 or not hasattr(mem[0], "loc") or getattr(mem[0], "recal_g", None) is not None:
            return None
        c = mem[0]
        return np.asarray(c.weights, float), np.asarray(c.loc, float), np.asarray(c.scale, float)

    def _log_J(self, t, a, b):
        """log int_a^b exp(t r) g(r) dr per row for a raw GMM (truncated-normal exponential moment, log domain)."""
        from scipy.special import log_ndtr, logsumexp
        w, mu, sg = self._raw_gmm()
        a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[:, None]
        sh = mu + t * sg ** 2
        za, zb = (a - sh) / sg, (b - sh) / sg
        # log(Phi(zb) - Phi(za)) stably: use the upper tail when both are on the right
        up = za > 0
        lo_, hi_ = np.where(up, -zb, za), np.where(up, -za, zb)
        lhi, llo = log_ndtr(hi_), log_ndtr(lo_)
        with np.errstate(divide="ignore", invalid="ignore"):
            ld = lhi + np.log1p(-np.exp(np.minimum(llo - lhi, 0.)))
        ld = np.where(hi_ > lo_, ld, -np.inf)
        with np.errstate(divide="ignore"):
            terms = np.log(np.maximum(w, 0.)) + t * mu + .5 * t * t * sg ** 2 + ld
        return logsumexp(terms, axis=1)

    def log_mean_exp(self, t: float = 1.0):
        """log E[exp(t R)] exactly for a raw-GMM parent: per band the kept / reflected parts of
        I(t, a, b) = sum_j w_j exp(t mu_j + t^2 s_j^2 / 2) [Phi((b - mu_j - t s_j^2) / s_j) - Phi((a - mu_j - t s_j^2) / s_j)]
        (reflected mass uses t -> -t on the mirrored interval).  Other parents: :class:`UnresolvedMoment`."""
        from scipy.special import logsumexp
        if self._raw_gmm() is None:
            raise UnresolvedMoment("exponential moments need a raw Gaussian-mixture parent (calibrated pool: UNRESOLVED)")
        with np.errstate(divide="ignore"):
            parts = [np.log(self.p0)]                                     # the atom: exp(t * 0) = 1
            for k in range(self.K):
                a, b = self.edges[:, k], self.edges[:, k + 1]
                l1p = np.log1p(-self.p0)
                parts += [l1p + np.log(1 - self.cm[:, k]) + self._log_J(t, a, b),        # kept positive
                          l1p + np.log(self.cp[:, k]) + self._log_J(-t, -b, -a),       # negative mass moved up
                          l1p + np.log(1 - self.cp[:, k]) + self._log_J(t, -b, -a),    # kept negative
                          l1p + np.log(self.cm[:, k]) + self._log_J(-t, a, b)]         # positive mass moved down
        return logsumexp(np.column_stack(parts), axis=1)

    def mean_exp(self, t: float = 1.0):
        lm = self.log_mean_exp(t)
        if np.any(lm > 709.):
            raise OverflowError("E[exp(tR)] overflows float64; use log_mean_exp")
        return np.exp(lm)

    def _M1(self, a, b):
        """int_a^b r g(r) dr per row for a raw GMM."""
        from scipy.stats import norm
        w, mu, sg = self._raw_gmm()
        a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[:, None]
        za, zb = (a - mu) / sg, (b - mu) / sg
        mass = np.where(za > 0, norm.sf(za) - norm.sf(zb), norm.cdf(zb) - norm.cdf(za))
        return (w * (mu * mass + sg * (norm.pdf(za) - norm.pdf(zb)))).sum(1)

    def expect(self, fn, n_grid: int = 1601):
        """E[fn(R)] by quadrature on [-mhi, mhi] (the parent's ``tail`` span); band edges carry both one-sided limits.
        Truncation error up to fn's mass beyond the tails: use the closed forms (mean / mean_abs / log_mean_exp)
        where they exist."""
        m = self._mgrid(n_grid)
        r = np.arange(self.n)
        # left / right limits at band edges: an edge point is evaluated with the band on each side
        fin = np.where(np.isfinite(self.edges[:, 1:-1]), self.edges[:, 1:-1], np.nan)
        cols, side = [m], [np.zeros_like(m, dtype=bool)]
        if fin.size:
            cols.append(np.nan_to_num(fin, nan=0.)); side.append(np.ones_like(fin, dtype=bool))
        M, S = np.concatenate(cols, 1), np.concatenate(side, 1)
        o = np.lexsort((~S, M), axis=-1)                               # by m; a left limit before its right limit
        M, S = np.take_along_axis(M, o, 1), np.take_along_axis(S, o, 1)
        vals = []
        for j in range(M.shape[1]):
            mj = M[:, j]
            k = self._band(mj)
            k = np.where(S[:, j], np.maximum(k - 1, 0), k)              # the duplicated edge = left limit
            cp, cm = self.cp[r, k], self.cm[r, k]
            gp, gn = np.exp(np.asarray(self.pool.logpdf(mj))), np.exp(np.asarray(self.pool.logpdf(-mj)))
            vals.append(((1 - cm) * gp + cp * gn) * fn(mj) + ((1 - cp) * gn + cm * gp) * fn(-mj))
        v = np.column_stack(vals)
        return self.p0 * fn(np.zeros(self.n)) + (1 - self.p0) * np.sum(.5 * (v[:, 1:] + v[:, :-1]) * np.diff(M, axis=1), 1)

    def mean(self):
        if self._raw_gmm() is None:
            return self.expect(lambda x: x)
        out = np.zeros(self.n)
        for k in range(self.K):
            a, b = self.edges[:, k], self.edges[:, k + 1]
            P, N = self._M1(a, b), self._M1(-b, -a)                     # N <= 0
            out += (1 - self.cm[:, k]) * P - self.cp[:, k] * N + (1 - self.cp[:, k]) * N - self.cm[:, k] * P
        return (1 - self.p0) * out

    def mean_abs(self):
        if self._raw_gmm() is None:
            return self.expect(np.abs)
        out = np.zeros(self.n)
        for k in range(self.K):
            a, b = self.edges[:, k], self.edges[:, k + 1]
            out += self._M1(a, b) - self._M1(-b, -a)                    # the folded law: transfers cancel exactly
        return (1 - self.p0) * out

    def crps(self, y, n_grid: int = 1601):
        """int (F(x) - 1[y <= x])^2 dx on a grid split at 0, the band edges and y (atom = zero-width jump)."""
        y = _rows(y, self.n, "y")
        m = self._mgrid(n_grid, extra=y)
        xs = np.concatenate([-m[:, ::-1], m, y[:, None]], 1)
        xs = np.sort(xs, axis=1)
        F = np.column_stack([self.cdf(xs[:, j]) for j in range(xs.shape[1])])
        Fl = np.column_stack([self.cdf_left(xs[:, j]) for j in range(xs.shape[1])])
        # each grid point carries its left and right limits: [x-, x+]
        X = np.repeat(xs, 2, axis=1)
        FF = np.stack([Fl, F], 2).reshape(self.n, -1)
        st = np.stack([(xs > y[:, None]), (xs >= y[:, None])], 2).reshape(self.n, -1).astype(np.float64)
        e = (FF - st) ** 2
        return np.sum(.5 * (e[:, 1:] + e[:, :-1]) * np.diff(X, axis=1), 1)

    def sample(self, rng, size: int):
        return np.column_stack([self.quantile(rng.random(self.n)) for _ in range(int(size))])


def dic_law(pool, mode: str = "off", **kw):
    """Serving switch: ``off`` returns the parent object itself (exact legacy path, nothing computed); ``law`` builds
    the versioned :class:`FoldedSignTransport`.  ``shadow`` never changes the published law."""
    if mode in ("off", "shadow"):
        return pool
    if mode == "law":
        return FoldedSignTransport(pool, **kw)
    raise ValueError("dic mode must be off | shadow | law")


# ------------------------------------------------------------------------------------------------ config / provenance
DIC_MODES, DIC_ENCODERS, DIC_ONLINE = ("off", "shadow", "law"), ("linear", "tcd_mlp", "causal_gru"), ("off", "fixed_share")


def dic_config(raw: dict | None = None) -> dict:
    """Validated, versioned DIC settings (its own namespace: the parent config and its hash are untouched).  Unknown
    keys, wrong types (a bool is not an int here) or values are refused (fail-closed); ``mode=off`` is the default."""
    base = {"mode": "off", "version": "dic_r3", "parent_frozen": True, "encoder": "tcd_mlp", "hidden": 32, "factors": 4,
            "bands": 1, "law": FOLDED_LAW_VERSION, "rel_peer_residual": False, "online": "off", "reliability": False}
    raw = dict(raw or {})
    bad = set(raw) - set(base)
    if bad:
        raise ValueError(f"unknown dic keys: {sorted(bad)}")
    cfg = {**base, **raw}
    is_int = lambda v: isinstance(v, int) and not isinstance(v, bool)          # noqa: E731
    if cfg["mode"] not in DIC_MODES or cfg["encoder"] not in DIC_ENCODERS or cfg["online"] not in DIC_ONLINE:
        raise ValueError("dic mode / encoder / online value not supported")
    if cfg["version"] != "dic_r3" or cfg["law"] != FOLDED_LAW_VERSION or cfg["parent_frozen"] is not True:
        raise ValueError("dic version must be dic_r3, the law folded_sign_transport_v1 and the parent frozen")
    if not (is_int(cfg["bands"]) and 1 <= cfg["bands"] <= 8):
        raise ValueError("dic bands must be an integer in [1, 8]")
    if not (is_int(cfg["hidden"]) and 0 < cfg["hidden"] <= 256 and is_int(cfg["factors"]) and 0 < cfg["factors"] <= 64):
        raise ValueError("dic hidden / factors must be small positive integers")
    if not (isinstance(cfg["rel_peer_residual"], bool) and isinstance(cfg["reliability"], bool)):
        raise ValueError("dic rel_peer_residual / reliability must be booleans")
    return cfg


def _canon(x):
    """Exact, canonical float serialisation (hex): distinct laws never share an id through rounding."""
    a = np.asarray(x, dtype=np.float64).ravel()
    return ["inf" if np.isposinf(v) else float(v).hex() for v in a]


def dic_law_id(parent_forecast_id: str, cfg: dict, q, p0, edges=None, state_id: str | None = None,
               levels=None) -> str:
    """Distinct identity of a published DIC law (never the parent's forecast id): the parent id, the validated
    config, the exact effective q / p0, the canonical edges (or the folded-quantile levels) and the online state."""
    if isinstance(edges, str):
        if edges != "folded_quantile" or levels is None:
            raise ValueError("edges='folded_quantile' needs its levels in the id")
        e = {"kind": "folded_quantile", "levels": _canon(levels)}
    else:
        e = None if edges is None else {"kind": "fixed", "edges": _canon(edges)}
    body = {"parent": str(parent_forecast_id), "cfg": dic_config(cfg), "q": _canon(q), "p0": _canon(p0),
            "state": state_id, "edges": e, "law": FOLDED_LAW_VERSION}
    return "dic-" + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:32]


def centred_direction_call(p, ref_p, groups=None, ref_groups=None) -> np.ndarray:
    """Drift-neutral direction call: ``-1`` (DOWN) where ``p`` = P(up) lies below the median of the model's
    own P(up) over a causal reference window (``ref_p``, e.g. the calibration window that precedes the forecast), ``+1``
    above, ``0`` on the median.  ``groups`` / ``ref_groups`` (e.g. the horizon) give one median per group.

    Why: the daily probabilities sit within ~.01 of .5 (P(up) sd .001-.007), so a fixed .5 threshold reads the level of
    the unconditional drift, not the conditional signal: a +.002 level move flips most calls and the .5 DOWN recall of a
    no-skill parent can exceed that of a skilful child.  Against its own recent median a call ranks the row in the
    model's typical range, so recall and precision follow discrimination.  The reference must end before ``p``'s rows."""
    p = np.asarray(p, dtype=np.float64)
    ref_p = np.asarray(ref_p, dtype=np.float64)
    if (p.ndim != 1 or ref_p.ndim != 1 or not np.all((0 <= p) & (p <= 1))
            or not np.all((0 <= ref_p) & (ref_p <= 1))):
        raise ValueError("p and ref_p must be finite 1-D probability vectors")
    g = np.zeros(p.size, np.int64) if groups is None else np.asarray(groups)
    rg = np.zeros(ref_p.size, np.int64) if ref_groups is None else np.asarray(ref_groups)
    if g.shape != p.shape or rg.shape != ref_p.shape:
        raise ValueError("groups must align with p and ref_groups with ref_p")
    tau = np.full(p.size, np.nan)
    for v in np.unique(g):
        m = rg == v
        if not m.any():
            raise ValueError(f"group {v!r} has no reference rows")
        tau[g == v] = np.median(ref_p[m])
    return np.where(p < tau, -1, np.where(p > tau, 1, 0)).astype(np.int8)
