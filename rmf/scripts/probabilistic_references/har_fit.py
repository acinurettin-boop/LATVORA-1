"""The original daily and dense diagnostic zero-mean HAR fitting kernels."""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.optimize import brentq


REF_K = 3                               # components of the const_shape mixture
REF_SPREAD = 0.7                        # const_shape start: log sigmas = log s_gauss0 + (-0.7, 0, 0.7)
LBFGS = dict(lr=1.0, max_iter=500, line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-13)

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_GAUSS0_FOC = 0.5 / math.sqrt(math.pi)          # mean phi(z / s) at the CRPS-optimal s of N(0, s^2)


def crps0_t(w: torch.Tensor, sig: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """CRPS of the zero-mean mixture sum_k w_k N(0, sig_k^2) (``w``, ``sig`` [K], constant) at ``z`` [N] (torch, float64):
    sum_k w_k A(z, sig_k) - 1/2 sum_jk w_j w_k A(0, sqrt(sig_j^2 + sig_k^2)),  A(m, s) = E|N(m, s^2)|  (= ``dist.gmm_crps``
    with zero means)."""
    zz = z.unsqueeze(-1)
    a = zz * torch.erf(zz / (sig * math.sqrt(2.0))) + 2.0 * sig * _INV_SQRT_2PI * torch.exp(-0.5 * (zz / sig) ** 2)
    s2 = torch.sqrt(sig.unsqueeze(-1) ** 2 + sig.unsqueeze(-2) ** 2)
    return (w * a).sum(-1) - 0.5 * ((w.unsqueeze(-1) * w.unsqueeze(-2)) * 2.0 * s2 * _INV_SQRT_2PI).sum()


def fit_gauss0(z: np.ndarray) -> float:
    """sigma of N(0, sigma^2) minimising the mean CRPS of ``z``.  CRPS(N(0, s^2), z) = s g(z/s) with
    g(u) = u (2 Phi(u) - 1) + 2 phi(u) - 1/sqrt(pi); d/ds = 2 phi(z/s) - 1/sqrt(pi), increasing in s: the unique minimum is
    the root of mean phi(z/s) = 1 / (2 sqrt(pi))."""
    z = np.asarray(z, dtype=np.float64)
    az = np.abs(z)
    if z.size == 0 or not az.max() > 0:
        return float("nan")

    def foc(ls):
        return float(np.exp(-0.5 * (z / math.exp(ls)) ** 2).mean()) * _INV_SQRT_2PI - _GAUSS0_FOC

    lo, hi = math.log(az.max()) - 30.0, math.log(az.max()) + 5.0
    if foc(lo) >= 0:                       # more than ~71 % of the rows exactly 0: no interior minimum
        return float("nan")
    return math.exp(brentq(foc, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=500))


def _record_stop(opt, loss, params, diagnostics):
    gradients = torch.autograd.grad(loss, params)
    grad_inf = max(float(g.detach().abs().max()) for g in gradients)
    options = opt.param_groups[0]
    state = opt.state[params[0]]
    exhausted = state["n_iter"] >= options["max_iter"] or state["func_evals"] >= options["max_eval"]
    diagnostics.update(iterations=state["n_iter"], function_evaluations=state["func_evals"],
                       iteration_budget=options["max_iter"], function_budget=options["max_eval"],
                       final_gradient_inf=grad_inf, gradient_tolerance=options["tolerance_grad"],
                       gradient_tolerance_met=grad_inf <= options["tolerance_grad"],
                       budget_reached=exhausted)


def fit_const_shape(z: np.ndarray, sigma0: float, k: int = REF_K, *, diagnostics=None) -> dict:
    """Constant zero-mean ``k``-component mixture minimising the mean CRPS of ``z`` (L-BFGS, float64); returns ``weights``,
    ``sigmas`` (ascending sigma) and the training CRPS ``train_crps``."""
    zt = torch.as_tensor(np.asarray(z, dtype=np.float64))
    lg = torch.zeros(k, dtype=torch.float64, requires_grad=True)
    ls = (math.log(sigma0) + torch.linspace(-REF_SPREAD, REF_SPREAD, k, dtype=torch.float64)).requires_grad_(True)
    opt = torch.optim.LBFGS([lg, ls], **LBFGS)

    def closure():
        opt.zero_grad()
        loss = crps0_t(torch.softmax(lg, 0), torch.exp(ls), zt).mean()
        loss.backward()
        return loss

    opt.step(closure)
    if diagnostics is not None:
        _record_stop(opt, crps0_t(torch.softmax(lg, 0), torch.exp(ls), zt).mean(),
                     (lg, ls), diagnostics)
    with torch.no_grad():
        w, s = torch.softmax(lg, 0).numpy(), torch.exp(ls).numpy()
        order = np.argsort(s, kind="stable")
        w, s = w[order], s[order]
        loss = float(crps0_t(torch.as_tensor(w), torch.as_tensor(s), zt).mean())
    return {"weights": w, "sigmas": s, "train_crps": loss}


def fit_linear_scale(x: np.ndarray, z: np.ndarray, w: np.ndarray, sig: np.ndarray, *, diagnostics=None) -> dict:
    """``log s_i = a + x_i . b`` with the predictive mixture ``s_i`` times the fixed zero-mean shape (``w``, ``sig``), minimising
    the mean CRPS of ``z`` (CRPS(s F, z) = s CRPS(F, z / s)); L-BFGS from ``a = b = 0`` (= the shape itself)."""
    xt = torch.as_tensor(np.asarray(x, dtype=np.float64))
    zt = torch.as_tensor(np.asarray(z, dtype=np.float64))
    wt, st = torch.as_tensor(np.asarray(w, dtype=np.float64)), torch.as_tensor(np.asarray(sig, dtype=np.float64))
    a = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(xt.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], **LBFGS)

    def loss_of(a_, b_):
        s = torch.exp(a_ + xt @ b_)
        return (s * crps0_t(wt, st, zt / s)).mean()

    def closure():
        opt.zero_grad()
        loss = loss_of(a, b)
        loss.backward()
        return loss

    with torch.no_grad():
        start = float(loss_of(a, b))
    opt.step(closure)
    if diagnostics is not None:
        _record_stop(opt, loss_of(a, b), (a, b), diagnostics)
    with torch.no_grad():
        loss = float(loss_of(a, b))
    return {"intercept": float(a.detach()[0]), "coef": b.detach().numpy().copy(), "train_crps": loss, "start_crps": start}
