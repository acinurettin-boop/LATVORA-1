"""Tail and path risk: SHASH law, joint (VaR, ES) scoring, mixture VaR/ES, barrier touch and drawdown.

Opt-in research module; the training path uses ``gmm_var_es`` / ``fz0_loss`` only under ``train.w_fz0 > 0``.

- SHASH (Jones & Pewsey 2009): Y = mu + sigma * sinh((asinh(Z) + eps) / delta), Z ~ N(0, 1); eps sets skew, delta in
  [0.4, 1.5] the tail weight, both with smooth bounded gradients (no nu -> 2 singularity of a learned Student-t).
- FZ0 (Fissler & Ziegel 2016; Patton, Ziegel & Chen 2019): the jointly strictly consistent score of (VaR_a, ES_a)
  for the lower tail, e <= v < 0.
- ``gmm_var_es``: VaR by bisection of the mixture CDF with an implicit-function gradient (v = v0 - (F(v0) - a) / f(v0))
  and ES in closed form, E[Y | Y <= v] = sum_k w_k (mu_k Phi(a_k) - sigma_k phi(a_k)) / a.
- ``gmm_touch_prob``: P(min_{s<=h} X_s <= -b) of a Brownian path whose terminal law is the mixture (reflection
  principle per component, drift mu_k); ``mae_mfe`` the realised intra-horizon labels from OHLC bars.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .dist import mixture_weights

_SQ2 = math.sqrt(2.0)


def _phi(x):
    return torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _Phi(x):
    return 0.5 * torch.erfc(-x / _SQ2)


# ---------------------------------------------------------------------------------------------------------- SHASH
def shash_cdf(y, mu, sigma, eps, delta):
    return _Phi(torch.sinh(delta * torch.asinh((y - mu) / sigma) - eps))


def shash_quantile(tau, mu, sigma, eps, delta):
    z = math.sqrt(2.0) * torch.erfinv(2.0 * tau - 1.0)
    return mu + sigma * torch.sinh((torch.asinh(z) + eps) / delta)


def shash_crps(y, mu, sigma, eps, delta, n: int = 128):
    """Quantile form CRPS = 2 int_0^1 (1{y < Q(t)} - t)(Q(t) - y) dt on a midpoint grid of ``n`` levels."""
    t = (torch.arange(n, dtype=mu.dtype, device=mu.device) + 0.5) / n
    q = shash_quantile(t, mu.unsqueeze(-1), sigma.unsqueeze(-1), eps.unsqueeze(-1), delta.unsqueeze(-1))
    yy = y.unsqueeze(-1)
    return 2.0 * (((yy < q).to(q.dtype) - t) * (q - yy)).mean(-1)


# ------------------------------------------------------------------------------------------- mixture VaR / ES / FZ0
def _active_gmm(logits, mu, sigma):
    """Remove structural zeros before any divisions or support reductions."""
    if logits.ndim == 0 or logits.shape[-1] == 0:
        raise ValueError("each mixture needs at least one active component")
    active = logits != -torch.inf
    if bool(active.all()):
        return active, mixture_weights(logits), mu, sigma
    if not bool(active.any(-1).all()):
        raise ValueError("each mixture needs at least one active component")
    return active, mixture_weights(logits), torch.where(active, mu, 0.), torch.where(active, sigma, 1.)


def _bounds(active, mu, sigma, radius=12.):
    if mu.device.type == "privateuseone":
        return (-(-mu + radius * sigma).masked_fill(~active, -torch.inf).amax(-1),
                (mu + radius * sigma).masked_fill(~active, -torch.inf).amax(-1))
    return ((mu - radius * sigma).masked_fill(~active, torch.inf).amin(-1),
            (mu + radius * sigma).masked_fill(~active, -torch.inf).amax(-1))


def gmm_cdf_pdf(logits, mu, sigma, v):
    _, w, mu, sigma = _active_gmm(logits, mu, sigma)
    return _cdf_pdf(w, mu, sigma, v)


def _cdf_pdf(w, mu, sigma, v):
    a = (v.unsqueeze(-1) - mu) / sigma
    return (w * _Phi(a)).sum(-1), (w * _phi(a) / sigma).sum(-1)


def gmm_var_es(logits, mu, sigma, alpha: float = 0.05, iters: int = 60):
    """Lower-tail (VaR_a, ES_a) of the mixture, differentiable in the mixture parameters."""
    from .models.regime_head import gmm_quantiles
    # Share the implicit quantile derivative, including analytic split medians.
    v = gmm_quantiles(logits, mu, sigma, mu.new_tensor([alpha]), iters=iters).squeeze(-1)
    _, w, mu, sigma = _active_gmm(logits, mu, sigma)
    a = (v.unsqueeze(-1) - mu) / sigma
    # Translation-equivariant form. At the quantile the derivative of
    # v + E[min(Y-v, 0)] / alpha with respect to v vanishes.
    es = v + (w * ((mu - v.unsqueeze(-1)) * _Phi(a) - sigma * _phi(a))).sum(-1) / alpha
    return v, torch.minimum(es, v)


def fz0_loss(v, e, y, alpha: float = 0.05):
    """FZ0 score of (VaR, ES) at y; e is mapped smoothly below 0 (the score's domain) so its gradient never dies."""
    e = -torch.nn.functional.softplus(-e) - 1e-4
    v = torch.maximum(torch.minimum(v, torch.zeros_like(v) - 1e-6), e)
    hit = (y <= v).to(v.dtype)
    return -hit * (v - y) / (alpha * e) + v / e + torch.log(-e) - 1.0


def gmm_fz0(logits, mu, sigma, y, alpha: float = 0.05, two_tailed: bool = True, mult=None):
    """FZ0 of the mixture of z = y / s. ``mult`` (the model's scale_mult, or scale_mult * reference ratio): adds the
    Jacobian log(mult) per tail, so the score is the one of y / base and cannot be lowered by inflating mult alone."""
    v, e = gmm_var_es(logits, mu, sigma, alpha)
    out = fz0_loss(v, e, y, alpha)
    if two_tailed:                                           # the upper tail is the lower tail of -Y
        v2, e2 = gmm_var_es(logits, -mu, sigma, alpha)
        out = out + fz0_loss(v2, e2, -y, alpha)
    if mult is not None:
        out = out + (2.0 if two_tailed else 1.0) * torch.log(mult)
    return out


# ------------------------------------------------------------------------------------------------- path risk
def gmm_touch_prob(w, mu, sigma, b):
    """P(the running minimum over the horizon reaches -b), b > 0, numpy arrays [..., K] and b [...]: per component a
    Brownian motion with terminal N(mu_k, sigma_k^2): P = Phi((-b - mu)/s) + exp(-2 b mu / s^2) Phi((-b + mu)/s)."""
    from scipy.special import erfcx, ndtr
    w, mu, sigma = (np.asarray(x, dtype=np.float64) for x in (w, mu, sigma))
    mu, sigma = np.where(w != 0., mu, 0.), np.where(w != 0., sigma, 1.)
    b = np.asarray(b, dtype=np.float64)[..., None]
    # For mu <= b cancel the large exponential analytically against the
    # Gaussian tail. At mu=-b the reflection term remains of order sigma/b.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        z, gap = (b + mu) / sigma, (b - mu) / sigma
        reflected = .5 * np.exp(-.5 * z**2) * erfcx(np.maximum(gap, 0.) / math.sqrt(2.))
        direct = np.exp(-2. * (b / sigma) * np.maximum(mu / sigma, 0.)) * ndtr(-gap)
        p = np.where(b <= 0, 1., ndtr(-z) + np.where(gap >= 0., reflected, direct))
    return np.clip((w * np.clip(p, 0.0, 1.0)).sum(-1) / w.sum(-1), 0.0, 1.0)


def expected_drawdown(w, mu, sigma, n: int = 256):
    """Integral of the Brownian touch probability per component, with a=mu/sigma.

    The two terms integrate to sigma*phi(a)-mu*Phi(-a) and
    sigma*erf(a/sqrt(2))/(2a). The latter tends to sigma*phi(0).
    The legacy grid size n is retained for callers.
    """
    from scipy.special import erf, ndtr
    w, mu, s = (np.asarray(x, dtype=np.float64) for x in (w, mu, sigma))
    mu, s = np.where(w != 0., mu, 0.), np.where(w != 0., s, 1.)
    with np.errstate(over="ignore", under="ignore"):
        a = mu / s
        phi0 = 1. / math.sqrt(2. * math.pi)
        extra = np.divide(.5 * erf(a / math.sqrt(2.)), a, out=np.full_like(a, phi0), where=np.abs(a) > 1e-8)
        per = s * (phi0 * np.exp(-.5 * a**2) + extra) - mu * ndtr(-a)
    return (w * per).sum(-1) / w.sum(-1)


def mae_mfe(close, high, low, h: int):
    """Realised maximum adverse / favourable excursion (log) over the next ``h`` bars from each bar's close."""
    c, hi, lo = (np.log(np.asarray(x, dtype=np.float64)) for x in (close, high, low))
    n = len(c)
    mae, mfe = np.full(n, np.nan), np.full(n, np.nan)
    for t in range(n - h):
        mae[t] = min(0.0, lo[t + 1:t + 1 + h].min() - c[t])
        mfe[t] = max(0.0, hi[t + 1:t + 1 + h].max() - c[t])
    return mae, mfe

