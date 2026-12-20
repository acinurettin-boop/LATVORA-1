"""Gaussian-mixture output distribution.

Two twins with identical semantics:

* torch functions, named ``gmm_*``       -- used in training and in the network head.
* numpy float64 functions, ``gmm_*_np``  -- used by evaluation / API / ledger (single source of numbers).

Conventions
-----------
* A mixture is the triple ``(logits, loc, scale)`` with trailing axis K.  ``logits`` are *unnormalised*
  log-weights (weights = softmax(logits)).  All other leading axes broadcast: ``loc``/``scale`` have shape
  ``[..., K]`` and the evaluation point ``y`` has shape ``[...]``.
* "z-space" functions (``logpdf, cdf, nll, crps, mean, var, quantile``) work in whatever space the triple
  lives in.  ``to_log_return`` maps a z-space triple to log-return space (loc = mu*scale, s = sigma*cal*scale);
  the arithmetic-return helpers (``gmm_arith_mean``, ``gmm_arith_var``, ``gmm_prob_above`` with a log
  threshold) are meant to be called on the log-return triple.
* CRPS is the closed form of Grimit et al. (2006):
      CRPS(F, y) = sum_i w_i A(y - mu_i, s_i) - 0.5 * sum_ij w_i w_j A(mu_i - mu_j, sqrt(s_i^2 + s_j^2))
      A(m, s)    = E|N(m, s^2)| = m*erf(m / (s*sqrt2)) + 2 s phi(m / s)
  (the product m*(2*Phi(m/s) - 1) is evaluated as m*erf(m/(s*sqrt2)), which is stable for any |m|/s).
* Float32-stable for |z| <= 30 and sigma in [0.05, 50] (checked in tests/test_dist.py).

Weights convention: the first positional argument is always ``logits``.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Sequence

import numpy as np
from scipy import special as _sp

# Only archived forecasts enter the producer's numerical context. Concurrent
# native forecasts and every training/evaluation call keep NumPy/SciPy dispatch.
_return_math = ContextVar("rmf_return_math", default=SimpleNamespace(
    exp=np.exp, expm1=np.expm1, logsumexp=_sp.logsumexp))


@contextmanager
def _payload_math(archived):
    if not archived:
        yield
        return
    from .models import _legacy_query
    token = _return_math.set(_legacy_query)
    try:
        yield
    finally:
        _return_math.reset(token)


try:  # numpy twins must stay importable without torch
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

# torch.compiler.is_compiling is absent before PyTorch 2.3.
_is_compiling = (getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)
                 if torch is not None else (lambda: False))

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
# 2/sqrt(2 pi) as the exact double of _INV_SQRT_2PI: s * _TWO_INV_SQRT_2PI equals the former
# (2 * s) * _INV_SQRT_2PI bit for bit, but cannot overflow at s > max / 2.
_TWO_INV_SQRT_2PI = 2.0 * _INV_SQRT_2PI
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_FLOAT64_TINY = np.finfo(np.float64).tiny
_FLOAT64_MAX = np.finfo(np.float64).max
_LOG_FLOAT64_TINY = math.log(_FLOAT64_TINY)
QUANTILE_ITERS = 100          # arithmetic bisection before float-rank refinement
QUANTILE_BRACKET_SIGMAS = 40.0  # bracket half-width in component sigmas
QUANTILE_LOG_TAIL = 1e-300     # compare before CDF projection reaches subnormal spacing
QUANTILE_UPPER_TAIL = 1. - 8. * np.finfo(np.float64).eps


# ----------------------------------------------------------------------------------------------------------------------
# torch twin
# ----------------------------------------------------------------------------------------------------------------------
def _A(m, s):
    """E|N(m, s^2)| (torch)."""
    # For a standardized residual beyond the representable Gaussian tail,
    # erf is exactly +/-1 and phi rounds to zero. Avoid forming the squared
    # residual in autograd there: zero times an overflowing derivative is NaN.
    # The value and derivatives of this branch are the floating-point limits
    # of E|N(m,s^2)|; this does not cap the observation or its loss.
    limit = 40.0 if m.dtype == torch.float64 or s.dtype == torch.float64 else 16.0
    far = (s > 0.) & (m.abs() > s * limit)
    sm = torch.where(far, torch.zeros_like(m), m)
    ss = torch.where(far, torch.ones_like(s), s)
    # A is homogeneous of degree one. Change units locally for subnormal
    # widths so the backward pass never needs an overflowing reciprocal.
    # The near branch has |sm| <= limit * ss, so lifting both is safe.
    tiny = torch.finfo(ss.dtype).tiny
    lift = torch.where(ss < tiny, math.sqrt(1. / tiny), ss.new_ones(()))
    sm, ss = sm * lift, ss * lift
    near = sm * torch.erf(sm / (ss * _SQRT2)) + ss * _TWO_INV_SQRT_2PI * torch.exp(-0.5 * (sm / ss) ** 2)
    return torch.where(far, m.abs(), near / lift)


def _mantissa_bits(dtype):
    """Stored mantissa bits: 52 (float64), 23 (float32), 7 (bfloat16), 10 (float16)."""
    return {torch.float64: 52, torch.float32: 23, torch.bfloat16: 7, torch.float16: 10}.get(dtype, 23)


def _logpdf_lift_exponent(dtype):
    """Power of two for subnormal widths in gmm_logpdf: 2**128 (float64), 2**48 (float32, bfloat16), 2**12 (float16);
    each is finite in its dtype and keeps lifted squares inside the range."""
    return 128 if dtype == torch.float64 else 12 if dtype == torch.float16 else 48


def _simplex_gradient(values, *, log=False):
    """Use the complementary mass for the derivative of a near-unit weight.

    Softmax backward subtracts almost equal numbers at the dominant atom.
    Once its probability rounds to one it can lose the entire gradient.
    Use p_max = 1 - sum(other probabilities) only for that derivative.
    The native forward values, including structural zeros, are unchanged.
    """
    if not torch.is_grad_enabled() or not values.requires_grad or values.shape[-1] < 2:
        return values
    threshold = 1. - math.sqrt(torch.finfo(values.dtype).eps)
    dominant = values > (math.log(threshold) if log else threshold)
    weights = values.exp() if log else values
    rest = torch.where(dominant, 0., weights).sum(-1, keepdim=True)
    if log:
        # On ordinary rows rest may equal 1. Never evaluate log1p(-1).
        rest = torch.where(dominant, rest, 0.)
        proxy = torch.log1p(-rest)
    else:
        proxy = -rest
    return torch.where(dominant, values.detach() + (proxy - proxy.detach()), values)


def mixture_weights(logits):
    """Normalized mixture weights shared by the training objectives."""
    return _simplex_gradient(torch.softmax(logits, dim=-1))


def mixture_log_weights(logits):
    """Log-domain counterpart of mixture_weights for likelihood losses."""
    return _simplex_gradient(torch.log_softmax(logits, dim=-1), log=True)


def gmm_logpdf(logits, mu, sigma, y, *, _lw=None):
    """log p(y).  logits/mu/sigma [..., K], y [...] -> [...]."""
    weight_dtype = logits.dtype if _lw is None else _lw.dtype
    low = (torch.float16, torch.bfloat16)
    if mu.dtype in low or sigma.dtype in low or y.dtype in low or weight_dtype in low:
        # The posterior r can round to zero before r*z/sigma or
        # r*(z*z-1)/sigma is formed. Accumulate before differentiating,
        # then return the dtype of the original reduction (including AMP).
        dtypes = (weight_dtype, mu.dtype, sigma.dtype, y.dtype)
        output = torch.promote_types(torch.promote_types(weight_dtype, mu.dtype),
                                     torch.promote_types(sigma.dtype, y.dtype))
        if logits.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            output = torch.promote_types(output, torch.float32)
        # BF16 has FP32's exponent range. FP32 can still underflow on a
        # BF16 posterior with a representable location or scale gradient.
        work = torch.float64 if torch.bfloat16 in dtypes or output == torch.float64 else torch.float32
        log_weights = None if _lw is None else _lw.to(work)
        return gmm_logpdf(logits.to(work), mu.to(work), sigma.to(work), y.to(work), _lw=log_weights).to(output)
    point = y.unsqueeze(-1)
    lw = mixture_log_weights(logits) if _lw is None else _lw
    # Choose a fixed reference component before adding log-weights.
    with torch.no_grad():
        delta = point - mu
        z = delta / sigma
        # For a finite Gaussian log density, |z| is below sqrt(2*max).
        # With all widths below sqrt(max)/4, neither the difference nor
        # its centered numerator can overflow. Avoid extra CPU kernels
        # there; on accelerators the repair stays entirely on device.
        coord_dtype = torch.promote_types(point.dtype, mu.dtype)
        tiny = torch.finfo(sigma.dtype).tiny
        wide = (sigma.device.type != "cpu" or _is_compiling() or torch.jit.is_tracing()
                or torch._C._are_functorch_transforms_active()
                or point.dtype != mu.dtype or mu.dtype != sigma.dtype
                or bool(((sigma > math.sqrt(torch.finfo(coord_dtype).max) / 4.) | (sigma < tiny)).any()))
        if wide:
            # An overflowing difference between finite operands has opposite
            # signs; dividing first on just that branch cannot cancel.
            z = torch.where(torch.isinf(delta), point.to(z.dtype) / sigma - mu.to(z.dtype) / sigma, z)
        log_sigma = torch.log(sigma)
        comp = -0.5 * z * z - log_sigma - _LOG_SQRT_2PI
        active = comp.masked_fill(lw == -torch.inf, -torch.inf)
        peak, component = active.max(dim=-1, keepdim=True)
        # DirectML 0.2.5 silently selects column zero for gather(-1, ...).
        # Use the absolute axis so the selected parameters belong to the peak.
        axis = active.ndim - 1
        mu0 = mu.expand_as(active).gather(axis, component)
        sigma0 = sigma.expand_as(active).gather(axis, component)
        z0 = z.expand_as(active).gather(axis, component)
        log_sigma0 = log_sigma.expand_as(active).gather(axis, component)
        finite_peak = torch.isfinite(peak)
        peak = peak.masked_fill(~finite_peak, 0.0)
        z0 = z0.masked_fill(~finite_peak, 0.0)
        # A row without a finite reference density is answered by the reduction
        # of its active terms below; give it benign anchors so no NaN of a
        # structural zero reaches the value or the gradient.
        mu0 = mu0.masked_fill(~finite_peak, 0.0)
        sigma0 = sigma0.masked_fill(~finite_peak, 1.0)
        log_sigma0 = log_sigma0.masked_fill(~finite_peak, 0.0)
        # With a finite reference density, a structural zero or a component
        # whose negative quadratic is outside the working dtype contributes
        # zero at that precision. Do not differentiate through its overflow.
        overflow = (comp == -torch.inf) & torch.isfinite(sigma) & (sigma > 0.) & torch.isfinite(mu) & torch.isfinite(point)
        absent = (lw == -torch.inf) | overflow | ~finite_peak
        # Subtracting two finite component centers, or multiplying their
        # width difference by z0, can overflow even when both log densities
        # are finite. Anchor only those components at their own residual.
        # Their relative value is comp - peak and their score derivative
        # still flows through the normalized shift below.
        # When a much narrower component lies near y, subtracting
        # reference-sized terms can lose its entire finite residual.
        # Use its own z and comp - peak before cancellation occurs.
        # A ratio above 16 can cost at least four mantissa bits. For
        # very distant nearly equal tails retain the centred square
        # difference unless the ratio alone destroys half the precision.
        narrow = sigma < sigma0 * (1. / 16.)
        # A large ratio alone cannot create a subnormal width. Reuse
        # the original guard to skip the extra CPU score graph there.
        may_have_subnormal = wide
        wide = wide or bool(narrow.any())
        if wide:
            offset = (mu0 - mu) + z0 * (sigma0 - sigma)
            # A subnormal width is also anchored at its own residual (its score uses lifted units below).
            subnormal = (sigma > 0.) & (sigma < tiny)
            narrow = narrow & ((z0.abs() < 64.) | (sigma < sigma0 * math.sqrt(torch.finfo(coord_dtype).eps)))
            local = (~torch.isfinite(offset) | subnormal | narrow) & torch.isfinite(comp) & ~absent
            base_difference = torch.where(local, comp - peak, 0.)
            mu0 = torch.where(local, mu, mu0)
            sigma0 = torch.where(local, sigma, sigma0)
            z0 = torch.where(local, z, z0)
            log_sigma0 = torch.where(local, log_sigma, log_sigma0)
    # Substitute benign parameters before the differentiable division, not
    # after it: masking a NaN gradient downstream does not undo 0 * inf.
    safe_mu = torch.where(absent, mu0, mu)
    safe_sigma = torch.where(absent, sigma0, sigma)
    # Subtract standardized residuals algebraically, before rounding their
    # squares. The zero-valued point shift retains d/dy with the anchor fixed.
    if wide:
        # Exact power-of-two units for subnormal widths: +z0^2/sigma and -1/sigma
        # would otherwise overflow separately in the backward pass (inf - inf).
        # For every normal width lift == 1 and each operation below is exact.
        # A Python scalar in torch.where becomes a default-dtype (float32) tensor, where 2**128 overflows;
        # pass a tensor of the working dtype with an exponent that dtype can hold.
        scale_up = safe_sigma.new_tensor(math.ldexp(1.0, _logpdf_lift_exponent(safe_sigma.dtype)))
        lift = torch.where(safe_sigma < tiny, scale_up, safe_sigma.new_tensor(1.))
        lifted_sigma = safe_sigma * lift
        shift = ((point - point.detach()) * lift + (mu0 - safe_mu) * lift
                 + z0 * (sigma0 * lift - lifted_sigma)) / lifted_sigma
        log_safe_sigma = torch.log(lifted_sigma) - torch.log(lift)
    else:
        shift = ((point - point.detach()) + (mu0 - safe_mu) + z0 * (sigma0 - safe_sigma)) / safe_sigma
        log_safe_sigma = torch.log(safe_sigma)
    relative = -(z0 + 0.5 * shift) * shift + (log_sigma0 - log_safe_sigma)
    if wide:
        relative = relative + base_difference
    relative = torch.where(absent, -torch.inf, relative)
    terms = torch.where(finite_peak, relative + lw, 0.0)
    # No finite reference: the maximum active term (-inf, or NaN for an invalid one), as the NumPy twin.
    normalizer = torch.logsumexp(terms, dim=-1)
    value = torch.where(finite_peak.squeeze(-1), normalizer + peak.squeeze(-1), active.amax(dim=-1))
    if may_have_subnormal and torch.is_grad_enabled() and (mu.requires_grad or sigma.requires_grad or y.requires_grad):
        # A rounded-zero responsibility can still have a representable
        # first derivative r*z/sigma. Only replace a contribution lost
        # entirely by logsumexp backward, never an ordinary component.
        with torch.no_grad():
            log_r = terms - normalizer.unsqueeze(-1)
            lost = subnormal & ~absent & (log_r.exp() == 0.) & torch.isfinite(z)
            ratio = torch.where(lost, (log_r - log_sigma).exp(), 0.)
            dz = torch.where(lost, z, 0.)
            dm, ds = ratio * dz, ratio * (dz.square() - 1.)
        value = value + _local_differential(safe_mu, dm) + _local_differential(safe_sigma, ds)
        if y.requires_grad:
            value = value - _local_differential(point, dm)
    return value


def _local_differential(x, derivative):
    """A zero-value first differential for a derivative lost to underflow."""
    clean = torch.where(derivative != 0., x, 0.)
    return ((clean - clean.detach()) * derivative).sum(-1)


def gmm_nll(logits, mu, sigma, y, *, _lw=None):
    return -gmm_logpdf(logits, mu, sigma, y, _lw=_lw)


def _tail_difference_torch(point, mu, sigma, active):
    """Scale an overflowing finite difference before subtraction, if necessary."""
    a = torch.where(active, point, torch.zeros_like(point))
    b = torch.where(active, mu, torch.zeros_like(mu))
    sigma = torch.where(active, sigma, torch.ones_like(sigma))
    diff = a - b
    dtype = torch.promote_types(diff.dtype, sigma.dtype)
    # Halving both operands and width preserves the standardized residual.
    # When the width is tiny the overflowing difference is instead a fully
    # saturated tail; halving a subnormal width could destroy it.
    wide = torch.isinf(diff) & torch.isfinite(a) & torch.isfinite(b) & (sigma > torch.finfo(dtype).tiny)
    return torch.where(wide, .5 * a - .5 * b, diff), torch.where(wide, .5 * sigma, sigma)


if torch is not None:
    class _ExceptionalTailErfc(torch.autograd.Function):
        """Exact Gaussian tail and log-domain first derivatives on exceptional rows."""

        @staticmethod
        def forward(ctx, delta, sigma):
            ctx.save_for_backward(delta, sigma)
            info = torch.finfo(sigma.dtype)
            wide = sigma > info.max / _SQRT2
            num = torch.where(wide, delta / _SQRT2, delta)
            den = torch.where(wide, sigma, sigma * _SQRT2)
            # sigma * sqrt(2) rounds a subnormal width to its few bits; (delta / sigma) / sqrt(2) does not.
            sub = sigma < info.tiny
            return torch.erfc(torch.where(sub, (delta / sigma) / _SQRT2, num / den))

        @staticmethod
        def backward(ctx, grad):
            delta, sigma = ctx.saved_tensors
            # For a very small width, phi(z) can round to zero even though
            # phi(z)/sigma and its upstream-weighted derivative are representable.
            work = torch.float64 if delta.device.type in ("cpu", "cuda") else delta.dtype
            d, s, g = delta.to(work), sigma.to(work), grad.to(work)
            z = d / s
            # An infinite standardized residual of finite inputs has an
            # exponentially vanishing derivative, not 0*inf.
            finite = torch.isfinite(z)
            zz = torch.where(finite, z, torch.zeros_like(z))
            log_g = torch.log(torch.where(g != 0., g.abs(), torch.ones_like(g)))
            log_mag = (math.log(2.0) - _LOG_SQRT_2PI + log_g - torch.log(s)
                       - 0.5 * zz.square())
            gd = -g.sign() * torch.exp(log_mag)
            log_z = torch.log(torch.where(zz != 0., zz.abs(), torch.ones_like(zz)))
            gs = g.sign() * zz.sign() * torch.exp(log_mag + log_z)
            gd = torch.where(finite & (g != 0.), gd, torch.zeros_like(gd))
            gs = torch.where(finite & (g != 0.) & (zz != 0.), gs, torch.zeros_like(gs))
            return gd.to(delta.dtype), gs.to(sigma.dtype)


def _tail_erfc_torch(delta, sigma, active, *, rare=None):
    """erfc(delta/(sqrt(2)*sigma)), with overflow-safe exceptional derivatives."""
    delta = torch.where(active, delta, torch.zeros_like(delta))
    sigma = torch.where(active, sigma, torch.ones_like(sigma))
    dtype = torch.promote_types(delta.dtype, sigma.dtype)
    info = torch.finfo(dtype)
    limit = 40.0 if dtype == torch.float64 else (8.0 if dtype == torch.float16 else 16.0)
    exceptional = ((sigma > 0.) & torch.isfinite(sigma) &
                   ((sigma < math.sqrt(info.tiny)) | (sigma > info.max / _SQRT2) |
                    (delta.abs() > sigma * limit)))
    if rare is not None:
        # Even when both w and phi(z) are normal, multiplying them
        # before division by sigma can underflow in erfc backward.
        bound = math.sqrt(-math.log(info.tiny)) - .5
        exceptional = exceptional | rare | (delta.abs() > sigma * bound)
    dm = torch.where(exceptional, torch.zeros_like(delta), delta)
    sg = torch.where(exceptional, torch.ones_like(sigma), sigma)
    ordinary = torch.erfc(dm / (sg * _SQRT2))
    # The normal path is the original PyTorch expression. Only the exceptional
    # rows use analytic log-domain derivatives; no observation or score is capped.
    ex_d, ex_s = torch.broadcast_tensors(torch.where(exceptional, delta, torch.zeros_like(delta)).to(dtype),
                                         torch.where(exceptional, sigma, torch.ones_like(sigma)).to(dtype))
    exact = _ExceptionalTailErfc.apply(ex_d, ex_s)
    return torch.where(exceptional, exact, ordinary)

def _at_most_one(p):
    """min(p, 1) in value. A saturated sum can round above one; the gradient is left unchanged
    so a confidently wrong forecast keeps its score gradient."""
    return p - (p - 1.).clamp(min=0.).detach()


def _weighted_tail(logits, delta, sigma, weights):
    """Sum w*Phi(-delta/sigma), preserving derivatives for vanishing masses."""
    active = logits != -torch.inf
    # Halve erfc first: for a saturated component multiplying w by .5
    # first can erase the smallest representable positive probability.
    track = torch.is_grad_enabled() and (delta.requires_grad or sigma.requires_grad)
    tiny = torch.finfo(weights.dtype).tiny
    rare = (weights < math.sqrt(tiny)) if track else None
    tail = .5 * _tail_erfc_torch(delta, sigma, active, rare=rare)
    if not track:
        return _at_most_one((weights * tail).sum(-1))
    # For subnormal weights even the incoming .5*w may lose most of
    # its precision. Replace only the location/width differential, once.
    lost = (weights < tiny) & torch.isfinite(logits) & (sigma > 0.)
    if (logits.device.type == "cpu" and not _is_compiling() and not torch.jit.is_tracing()
            and not torch._C._are_functorch_transforms_active() and not bool(lost.any())):
        return _at_most_one((weights * tail).sum(-1))
    result = _at_most_one((weights * torch.where(lost, tail.detach(), tail)).sum(-1))
    with torch.no_grad():
        work = torch.promote_types(logits.dtype, torch.promote_types(delta.dtype, sigma.dtype))
        if work in (torch.float16, torch.bfloat16):
            work = torch.float32
        width = torch.where(lost, sigma, 1.).to(work)
        z = torch.where(lost, delta, 0.).to(work) / width
        lost = lost & torch.isfinite(z)
        z = torch.where(lost, z, 0.)
        log_density = logits.to(work).log_softmax(-1) - width.log() - _LOG_SQRT_2PI - .5 * z.square()
        density = torch.where(lost, log_density.exp(), 0.)
    correction = (_local_differential(sigma, density * z) - _local_differential(delta, density))
    return result + correction.to(result.dtype)


def gmm_cdf(logits, mu, sigma, y):
    """P(Y <= y)."""
    active = logits != -torch.inf
    delta, sg = _tail_difference_torch(y.unsqueeze(-1), mu, sigma, active)
    w = mixture_weights(logits)
    return _weighted_tail(logits, -delta, sg, w)


def gmm_prob_above(logits, mu, sigma, x, *, _w=None):
    """P(Y > x) (survival function, tail-accurate)."""
    active = logits != -torch.inf
    delta, sg = _tail_difference_torch(x.unsqueeze(-1), mu, sigma, active)
    w = mixture_weights(logits) if _w is None else _w
    return _weighted_tail(logits, delta, sg, w)


def _lifted_hypot(left, right):
    """hypot(left, right) and left / hypot, computed in lifted units when both widths are subnormal."""
    tiny = torch.finfo(left.dtype).tiny
    # nmant + 2 bits lift the smallest subnormal into the normal range of every floating dtype.
    scale = math.ldexp(1.0, _mantissa_bits(left.dtype) + 2)
    # Both operands are powers of two, exactly representable even if
    # the default dtype differs. Avoid two device copies per CRPS.
    lift = torch.where((left < tiny) & (right < tiny), left.new_full((), scale), left.new_ones(()))
    lifted_left = left * lift
    if left.device.type == "privateuseone":
        # DirectML lacks hypot. Widths are positive. Scale before squaring
        # and keep the common factor constant in the derivative.
        other = right * lift
        unit = torch.maximum(lifted_left, other).detach()
        norm = unit * torch.sqrt((lifted_left / unit).square() + (other / unit).square())
    else:
        norm = torch.hypot(lifted_left, right * lift)
    return norm / lift, lifted_left / norm


def _crps_observation_term(logits, mu, sigma, y, *, _w=None):
    """E|X-y| for the exact mixture law, shared with the frozen REL fit."""
    w = mixture_weights(logits) if _w is None else _w
    active = logits != -torch.inf
    mu = torch.where(active, mu, torch.zeros_like(mu))
    sigma = torch.where(active, sigma, torch.ones_like(sigma))
    residual = torch.where(active, y.unsqueeze(-1) - mu, torch.zeros_like(mu))
    return (w * _A(residual, sigma)).sum(-1)


def _crps_pair_term(logits, mu, sigma, *, _w=None):
    """Half E|X-X'|, including the same structural-zero semantics."""
    w = mixture_weights(logits) if _w is None else _w
    active = logits != -torch.inf
    mu = torch.where(active, mu, torch.zeros_like(mu))
    sigma = torch.where(active, sigma, torch.ones_like(sigma))
    dm = mu.unsqueeze(-1) - mu.unsqueeze(-2)
    pair = active.unsqueeze(-1) & active.unsqueeze(-2)
    dm = torch.where(pair, dm, torch.zeros_like(dm))
    left = torch.where(pair, sigma.unsqueeze(-1), torch.ones_like(dm))
    right = torch.where(pair, sigma.unsqueeze(-2), torch.ones_like(dm))
    s2, _ = _lifted_hypot(left, right)
    ww = w.unsqueeze(-1) * w.unsqueeze(-2)
    return 0.5 * (ww * _A(dm, s2)).sum((-1, -2))


def _crps_wide(active, mu, sigma, y):
    # Use displacement instead of absolute location so a narrow mixture
    # at a large common offset needs no rescaling.
    limit = min(torch.finfo(mu.dtype).max, torch.finfo(sigma.dtype).max,
                torch.finfo(torch.promote_types(mu.dtype, y.dtype)).max) / 8.
    gap = (y.unsqueeze(-1) - mu).abs()
    return (active & ((gap > limit) | (sigma > limit))).any(-1, keepdim=True)


def _crps_units(wide, mu, sigma):
    if mu.device.type == "cuda":
        # Scalar operands avoid copying two freshly created scalar tensors to the GPU.
        # Both values are exact in every supported floating-point dtype.
        unit = torch.where(wide, 1. / 16., 1.).to(dtype=mu.dtype)
    else:
        unit = torch.where(wide, mu.new_tensor(1. / 16.), mu.new_tensor(1.))
    width = sigma * unit
    vanished = wide & (sigma > 0.) & (width == 0.)
    return unit, torch.where(vanished, torch.finfo(sigma.dtype).tiny, width), vanished


def _crps_kernel(left, right, two, r_i, r_j, width):
    # One half of A_i + A_j - A_ij. In the saturated linear tails even
    # max(A_i,A_j) - A_ij may round away a small signed displacement.
    # There |r_big| - |r_big - r_small| = sign(r_big) * r_small.
    hi = torch.maximum(left, right)
    limit = width * 40.
    tail = (hi > limit) & (two > limit)
    diff = torch.where(left >= right, r_i.sign() * r_j, r_j.sign() * r_i)
    return .5 * (torch.minimum(left, right) + torch.where(tail, diff, hi - two))


def _crps_condition(obs, score):
    tol = 1.e-6 if score.dtype == torch.float64 else 1.e-3
    return (obs > 0.) & (score <= tol * obs)


def _crps_reference_score(logits, mu, sigma, y, w):
    obs = _crps_observation_term(logits, mu, sigma, y, _w=w)
    score = obs - _crps_pair_term(logits, mu, sigma, _w=w)
    repair = _crps_condition(obs.detach(), score.detach())
    if logits.device.type == "cpu" and not bool(repair.any()):
        return score
    # Differentiate each pair before reducing. Otherwise the small
    # diagonal gradients can disappear between two large reductions.
    active = logits != -torch.inf
    x = torch.where(active, mu, 0.)
    s = torch.where(active, sigma, 1.)
    left, right = torch.broadcast_tensors(x.unsqueeze(-1), x.unsqueeze(-2))
    a, b = torch.broadcast_tensors(s.unsqueeze(-1), s.unsqueeze(-2))
    width, _ = _lifted_hypot(a, b)
    target = y[..., None, None]
    ai = _A(torch.where(active.unsqueeze(-1), target - left, 0.), a)
    aj = _A(torch.where(active.unsqueeze(-2), target - right, 0.), b)
    pair = _A(left - right, width)
    kernel = _crps_kernel(ai, aj, pair, target - left, target - right, width)
    stable = ((w.unsqueeze(-1) * kernel) * w.unsqueeze(-2)).sum((-1, -2))
    return torch.where(repair, stable, score)


def _crps_autograd(logits, mu, sigma, y, w):
    wide = _crps_wide(logits != -torch.inf, mu, sigma, y)
    if logits.device.type == "cpu" and not bool(wide.any()):
        # Preserve the original graph, including its accumulation order.
        # Accelerators keep this decision on-device to avoid a host sync.
        return _crps_reference_score(logits, mu, sigma, y, w)
    unit, scaled_sigma, _ = _crps_units(wide, mu, sigma)
    scaled_mu = mu * unit
    score = _crps_reference_score(logits, scaled_mu, scaled_sigma, y * unit.squeeze(-1), w)
    return score / unit.squeeze(-1)


if torch is not None:
    def _absolute_moment_partials(delta, width):
        # The chart bounds delta and width, but delta/width may be infinite.
        # Here erf/exp saturate correctly without differentiating through
        # that quotient. The two partials are evaluated directly.
        d_delta = torch.erf(delta / (width * _SQRT2))
        phi = torch.exp(-0.5 * (delta / width) ** 2)
        value = delta * d_delta + width * _TWO_INV_SQRT_2PI * phi
        return value, d_delta, (2. * _INV_SQRT_2PI) * phi


    class _CudaCRPS(torch.autograd.Function):
        """First derivatives of the two Gaussian absolute moments.

        For A(m,s)=E|N(m,s²)|, A_m=erf(m/(s sqrt(2))) and A_s=2 phi(m/s).
        Antisymmetry of the pair displacement and symmetry of the pair
        width cancel the 1/2 when differentiating the double sum.
        """

        @staticmethod
        def forward(ctx, logits, mu, sigma, y, w):
            active = logits != -torch.inf
            unit, widths, vanished = _crps_units(_crps_wide(active, mu, sigma, y), mu, sigma)
            loc = torch.where(active, mu * unit, 0.)
            widths = torch.where(active, widths, 1.)
            residual = torch.where(active, y.unsqueeze(-1) * unit - loc, 0.)
            # Inactive components are already benign and have zero mass.
            # Their widths and locations need no second pair-wise mask.
            distance = loc.unsqueeze(-1) - loc.unsqueeze(-2)
            norm, left_ratio = _lifted_hypot(widths.unsqueeze(-1), widths.unsqueeze(-2))
            # Evaluate the observations and the pairs in one kernel sequence.
            # The last column holds the observation against each component.
            val, dd, ds = _absolute_moment_partials(torch.cat((distance, residual.unsqueeze(-1)), -1),
                                                    torch.cat((norm, widths.unsqueeze(-1)), -1))
            two, one = val[..., :-1], val[..., -1]
            d_pair, d_obs = dd[..., :-1], dd[..., -1]
            s_pair, s_obs = ds[..., :-1], ds[..., -1]
            ww = w.unsqueeze(-1) * w.unsqueeze(-2)
            obs = (w * one).sum(-1)
            score = obs - 0.5 * (ww * two).sum((-1, -2))
            repair = _crps_condition(obs, score)
            kernel = _crps_kernel(one.unsqueeze(-1), one.unsqueeze(-2), two,
                                  residual.unsqueeze(-1), residual.unsqueeze(-2), norm)
            stable = ((w.unsqueeze(-1) * kernel) * w.unsqueeze(-2)).sum((-1, -2))
            ctx.save_for_backward(logits, mu, sigma, y, w, unit, active, vanished,
                                  one, d_obs, s_obs, two, d_pair, s_pair, left_ratio, repair, kernel)
            return torch.where(repair, stable, score) / unit.squeeze(-1)

        @staticmethod
        def backward(ctx, grad):
            (logits, mu, sigma, y, w, unit, active, vanished,
             one, d_obs, s_obs, two, d_pair, s_pair, left_ratio, repair, kernel) = ctx.saved_tensors
            if torch.is_grad_enabled():
                # Higher-order callers retain the differentiable reference.
                # Separate views compute partials even if inputs share a graph.
                values = tuple(t.view_as(t) for t in (mu, sigma, y, w))
                needed = ctx.needs_input_grad[1:]
                requested = [v for v, use in zip(values, needed, strict=True) if use]
                if not requested:
                    return None, None, None, None, None
                grads = iter(torch.autograd.grad(_crps_autograd(logits, *values), requested,
                                                 grad_outputs=grad, create_graph=True, allow_unused=True))
                return (None, *(next(grads) if use else None for use in needed))
            # Coordinate units cancel for location, width and observation.
            gw = w * grad.unsqueeze(-1)
            v = w.unsqueeze(-2)
            use = repair.unsqueeze(-1)
            dm = -gw * torch.where(use, (v * (d_obs.unsqueeze(-1) + d_pair)).sum(-1),
                                   d_obs + (v * d_pair).sum(-1))
            ds = gw * torch.where(use, (v * (s_obs.unsqueeze(-1) - s_pair * left_ratio)).sum(-1),
                                  s_obs - (v * s_pair * left_ratio).sum(-1))
            dy = (gw * d_obs).sum(-1) if ctx.needs_input_grad[3] else None
            # K has the same gradient on the weight simplex. Its weight
            # derivative differs only by a common softmax-null offset.
            dw = torch.where(use, 2. * (v * kernel).sum(-1), one - (v * two).sum(-1))
            dw = (dw * grad.unsqueeze(-1)) / unit
            return None, torch.where(active, dm, 0.), torch.where(active & ~vanished, ds, 0.), dy, dw


def gmm_crps(logits, mu, sigma, y, *, _w=None):
    """Closed-form CRPS (Grimit 2006).  [..., K], y [...] -> [...]."""
    dtypes = (logits.dtype if _w is None else _w.dtype, mu.dtype, sigma.dtype, y.dtype)
    if any(dtype in (torch.float16, torch.bfloat16) for dtype in dtypes):
        output = torch.promote_types(torch.promote_types(dtypes[0], dtypes[1]),
                                     torch.promote_types(dtypes[2], dtypes[3]))
        if logits.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            output = torch.promote_types(output, torch.float32)
        work = torch.float64 if output == torch.float64 or (
            torch.bfloat16 in dtypes and logits.device.type in ("cpu", "cuda")) else torch.float32
        weights = None if _w is None else _w.to(work)
        return gmm_crps(logits.to(work), mu.to(work), sigma.to(work), y.to(work), _w=weights).to(output)
    w = mixture_weights(logits) if _w is None else _w
    # Ordinary accelerator training needs neither broadcast reductions nor
    # dtype promotions. Unusual layouts retain the general reference path.
    if (logits.device.type == "cuda" and torch.is_grad_enabled()
            and logits.dtype in (torch.float32, torch.float64)
            and logits.shape == mu.shape == sigma.shape == w.shape and y.shape == logits.shape[:-1]
            and all(x.device == logits.device and x.dtype == logits.dtype and x.layout == torch.strided
                    for x in (mu, sigma, y, w))
            and not torch._C._are_functorch_transforms_active()
            and torch.autograd.forward_ad._current_level < 0):
        return _CudaCRPS.apply(logits, mu, sigma, y, w)
    return _crps_autograd(logits, mu, sigma, y, w)


def gmm_brier_up(logits, mu, sigma, y, *, _w=None):
    """Brier score of the up event: ``(P(Y > 0) - 1[y > 0])^2`` with ``P(Y > 0)`` = :func:`gmm_prob_above` at 0 (the
    forecast's ``p_up``; the ledger's outcome ``y > 0``).  A proper score of the binary event, differentiable in the
    mixture, invariant to a positive rescaling of the space (the sign of ``z = y / scale`` is the sign of ``y``)."""
    # The error magnitude is the probability of the opposite outcome. Use
    # that tail directly, including when the correct outcome rounds to one.
    margin = torch.where(y.unsqueeze(-1) > 0, mu, -mu)
    w = mixture_weights(logits) if _w is None else _w
    error = _weighted_tail(logits, margin, sigma, w)
    return error.square()


def gmm_mean(logits, mu, sigma):
    active = logits != -torch.inf
    mu = torch.where(active, mu, torch.zeros_like(mu))
    w = mixture_weights(logits)
    terms = w * mu
    # A probability may underflow even though multiplying it by the
    # corresponding location would produce a representable contribution.
    rescue = active & (w < torch.finfo(w.dtype).tiny) & (mu != 0.) & torch.isfinite(mu)
    log_w = torch.where(rescue, torch.log_softmax(logits, dim=-1), torch.zeros_like(terms))
    magnitude = torch.where(rescue, mu.abs(), torch.ones_like(mu))
    recovered = mu.sign() * torch.exp(log_w + torch.log(magnitude))
    return torch.where(rescue, recovered, terms).sum(-1)


def _moment_inputs(logits, loc, scale):
    """Use a wide working dtype for moments on CPU/CUDA; preserve result dtype."""
    dtype = torch.promote_types(torch.promote_types(logits.dtype, loc.dtype), scale.dtype)
    work = torch.float64 if logits.device.type in ("cpu", "cuda") else dtype
    logits, loc, scale = torch.broadcast_tensors(logits.to(work), loc.to(work), scale.to(work))
    lw = mixture_log_weights(logits)
    # A structural zero has no conditional moments or gradients.
    active = lw != -torch.inf
    return (lw, torch.where(active, loc, torch.zeros_like(loc)),
            torch.where(active, scale, torch.ones_like(scale)), dtype)


def _positive_pair_log_variance(lw, within, log_distance, gap):
    """log of the positive within/between decomposition, avoiding log(0) gradients."""
    pair_lw = lw.unsqueeze(-1) + lw.unsqueeze(-2) - math.log(2.0)
    # log_distance is evaluated at a benign gap where two means coincide.
    between = (pair_lw + 2.0 * log_distance).masked_fill(gap == 0., -torch.inf)
    terms = torch.cat((lw + within, between.flatten(-2)), dim=-1)
    return torch.exp(torch.logsumexp(terms, dim=-1))


def gmm_var(logits, mu, sigma):
    # Var = E[Var(X|K)] + 1/2 sum_ij w_i*w_j*(mu_i-mu_j)^2.
    # Unlike E[X^2]-E[X]^2, this retains narrow variances at large offsets.
    lw, m, s, dtype = _moment_inputs(logits, mu, sigma)
    left, right = m.unsqueeze(-1), m.unsqueeze(-2)
    difference = left - right
    # Opposite extreme finite locations can overflow on subtraction even
    # when their (rare-weighted) variance is representable.
    wide = torch.isinf(difference) & torch.isfinite(left) & torch.isfinite(right)
    gap = torch.where(wide, 0.5 * left - 0.5 * right, difference).abs()
    log_gap = torch.log(torch.where(gap > 0., gap, torch.ones_like(gap))) + wide.to(gap.dtype) * math.log(2.)
    return _positive_pair_log_variance(lw, 2.0 * torch.log(s), log_gap, gap).to(dtype)


def _expm1_minus_x(a):
    """e^a - 1 - a without linear cancellation near zero."""
    tiny = a.abs() <= 1e-3
    poly = 0.5 * a.square() * (1.0 + (a / 3.0) * (1.0 + (a / 4.0) * (1.0 + (a / 5.0) * (1.0 + a / 6.0))))
    return torch.where(tiny, poly, torch.expm1(a) - a)


def gmm_arith_mean(logits, loc, s):
    """E[exp(r)-1], retaining the small Jensen term near zero return."""
    lw, m, s, dtype = _moment_inputs(logits, loc, s)
    active = lw != -torch.inf
    s2 = torch.where(active, s.square(), torch.zeros_like(s))
    a = torch.where(active, m + 0.5 * s2, torch.zeros_like(m))
    log_mean = torch.logsumexp(lw + a, dim=-1)
    w = torch.exp(lw)
    small = (a.abs() <= 0.5).all(-1) & ~((w < torch.finfo(w.dtype).tiny) & active).any(-1)
    # Decompose expm1(a) = m + 0.5*s^2 + (expm1(a) - a) so neither logsumexp's
    # normalization constant nor mirrored component locations cancel the Jensen term.
    safe_a = torch.where(small.unsqueeze(-1) & active, a, torch.zeros_like(a))
    local = (w * m).sum(-1) + 0.5 * (w * s2).sum(-1) + (w * _expm1_minus_x(safe_a)).sum(-1)
    thresh = 1e-2 if log_mean.dtype == torch.float32 else 1e-4
    near_zero = log_mean.abs() <= max(thresh, 32.0 * torch.finfo(log_mean.dtype).eps)
    rescue = small & near_zero
    result = torch.where(rescue, local, torch.expm1(log_mean))
    rare = ((w < torch.finfo(w.dtype).tiny) & active).any(-1)
    if not bool((rare & near_zero).any()):
        return result.to(dtype)
    # Never evaluate the rescue formula on unrelated, potentially overflowing rows.
    mask = rare & near_zero
    output = result.clone()
    output[mask] = _rare_arith_mean_torch(lw[mask], w[mask], m[mask], s2[mask], a[mask], active[mask], result[mask])
    return output.to(dtype)


def _rare_arith_mean_torch(lw, w, m, s2, a, active, log_gross_result):
    """Torch twin of _rare_arith_mean_np: sum rare-weight payoffs in scaled units before rounding."""
    tiny = torch.finfo(w.dtype).tiny
    unit = math.ldexp(1.0, 512 if w.dtype == torch.float64 else 64)
    zero = torch.zeros_like(a)
    normal = active & (w >= tiny)
    small = normal & (a.abs() <= 0.5) & (m.abs() <= 1.0)
    a0 = torch.where(small, a, zero)
    local = torch.where(small, w * unit, zero)
    jensen = ((local * torch.where(small, m, zero)).sum(-1) + 0.5 * (local * torch.where(small, s2, zero)).sum(-1)
              + (local * _expm1_minus_x(a0)).sum(-1))
    ordinary = (w * torch.expm1(torch.where(normal & ~small, a, zero))).sum(-1) * unit
    t = torch.where(active & ~normal, a, zero)
    safe_lw = torch.where(active & ~normal, lw, zero)
    near = t.abs() < .5
    log_payoff = (safe_lw + t.clamp(min=0.)) + torch.log(-torch.expm1(-torch.where(near, 1., t.abs())))
    high = log_payoff >= math.log(tiny)
    magnitude = torch.where(high, torch.exp(torch.where(high, log_payoff, zero)) * unit,
                            torch.exp(torch.where(high, zero, log_payoff) + math.log(unit)))
    # At exactly zero the value vanishes, but the payoff derivative is still the rare mass.
    local_payoff = torch.exp(safe_lw + math.log(unit)) * torch.expm1(torch.where(near, t, zero))
    tail = torch.where(near, local_payoff, t.sign() * magnitude).sum(-1)
    base = jensen + ordinary
    total = base + tail
    size = torch.maximum(base.abs(), tail.abs())
    cancels = (size >= tiny * unit) & (total.abs() <= 0.5 * size)
    return torch.where(cancels | ~torch.isfinite(total), log_gross_result, total / unit)


def gmm_arith_var(logits, loc, s):
    """Var[exp(r)-1], using positive lognormal within/between moments."""
    lw, m, s, dtype = _moment_inputs(logits, loc, s)
    s2 = s.square()
    # log Var(exp X_i) = 2*(mu_i+s_i^2) + log(1-exp(-s_i^2)).
    # Recover a subnormal squared width from the original positive width.
    tiny = s2 < torch.finfo(s2.dtype).tiny
    safe_s2 = torch.where(tiny, torch.ones_like(s2), s2)
    frac = torch.where(tiny, 2.0 * torch.log(s), torch.log(-torch.expm1(-safe_s2)))
    within = 2.0 * (m + s2) + frac
    # An infinite squared width already makes the within term infinite; inf - inf would be NaN here.
    s2_fin = torch.where(torch.isfinite(s2), s2, torch.zeros_like(s2))
    lm = m + 0.5 * s2_fin
    # Form differences before adding common offsets: close conditional means
    # must not disappear merely because their absolute log-means are large.
    gap = ((m.unsqueeze(-1) - m.unsqueeze(-2)) +
           0.5 * (s2_fin.unsqueeze(-1) - s2_fin.unsqueeze(-2))).abs()
    safe_gap = torch.where(gap > 0., gap, torch.ones_like(gap))
    log_distance = torch.maximum(lm.unsqueeze(-1), lm.unsqueeze(-2)) + torch.log(-torch.expm1(-safe_gap))
    return _positive_pair_log_variance(lw, within, log_distance, gap).to(dtype)


def _finish_quantile_bracket(lo, hi, below):
    """Finish unresolved float64 brackets by bisecting representable values."""
    xp = np if isinstance(lo, np.ndarray) else torch

    # Flip the low bits of negative encodings. Signed integer order then
    # matches float order; applying the same transform recovers the floats.
    def ordered(bits):
        return bits ^ ((bits >> 63) & 0x7fff_ffff_ffff_ffff)

    left, right = ordered(lo.view(xp.int64)), ordered(hi.view(xp.int64))
    for _ in range(64):
        # Overflow-free floor average of two signed int64 ranks.
        middle = (left & right) + ((left ^ right) >> 1)
        active = (left < middle) & (middle < right)
        if not bool(active.any()):
            break
        move_right = below(ordered(middle).view(xp.float64))
        left = xp.where(active & move_right, middle, left)
        right = xp.where(active & ~move_right, middle, right)
    return ordered(left).view(xp.float64), ordered(right).view(xp.float64)


def _balanced_normal_center(left, right, left_width, right_width, xp):
    """Solve (x-left)/left_width = (right-x)/right_width without overflowing products."""
    def ldexp(x, e):
        if xp is np:
            return np.ldexp(x, e)
        # torch.ldexp forms 2**e at float32 range even for float64 x; use exact float64 powers of two in three steps.
        e = torch.as_tensor(e, device=x.device).clamp(-2200, 2200)
        e1 = torch.div(e, 3, rounding_mode="trunc")
        rest = e - e1
        e2 = torch.div(rest, 2, rounding_mode="trunc")
        return x * torch.exp2(e1.to(x.dtype)) * torch.exp2(e2.to(x.dtype)) * torch.exp2((rest - e2).to(x.dtype))

    # Split each product into its rounded mantissa and error. Near cancellation
    # (opposite locations) the latter may supply the entire median.
    def product(a, b):
        ma, ea = xp.frexp(a)
        mb, eb = xp.frexp(b)
        c = 134217729. * ma
        ah = c - (c-ma)
        c = 134217729. * mb
        bh = c - (c-mb)
        al, bl = ma-ah, mb-bh
        v = ma*mb
        error = ((ah*bh-v) + ah*bl + al*bh) + al*bl
        return v, error, ea+eb

    a, da, ea = product(left, right_width)
    b, db, eb = product(right, left_width)
    exponent = xp.where(a == 0., eb, xp.where(b == 0., ea, xp.maximum(ea, eb)))
    # A zero product has no exponent; align it without scaling zero by infinity.
    sa = xp.where(a == 0., 0, ea-exponent)
    sb = xp.where(b == 0., 0, eb-exponent)
    numerator = (ldexp(a, sa) + ldexp(b, sb)) + (ldexp(da, sa) + ldexp(db, sb))
    ml, el = xp.frexp(left_width)
    mr, er = xp.frexp(right_width)
    common = xp.maximum(el, er)
    denominator = ldexp(ml, el-common) + ldexp(mr, er-common)
    power = exponent-common
    # Splitting keeps each NumPy step inside the exponent range (unchanged rounding).
    half = power//2
    value = ldexp(ldexp(numerator/denominator, half), power-half)
    return xp.minimum(right, xp.maximum(left, value))


def _analytic_normal_median(mass, mu, sigma, active, *, raw_weights=False):
    """Exact-center cases. NaN means the general mixture inversion is required."""
    xp = torch if torch.is_tensor(mu) else np
    broadcast = torch.broadcast_tensors if xp is torch else np.broadcast_arrays
    mass, mu, sigma, active = broadcast(mass, mu, sigma, active)
    valid = (active & xp.isfinite(mass) & xp.isfinite(mu) & xp.isfinite(sigma) & (sigma > 0.)).sum(-1)
    usable = (valid > 0) & (valid == active.sum(-1))
    left = xp.amin(xp.where(active, mu, float("inf")), -1)
    right = xp.amax(xp.where(active, mu, -float("inf")), -1)
    result = xp.where(usable & (left == right), left, float("nan"))
    if mu.shape[-1] < 2:
        return result
    pair = (usable & (valid == 2) & (left != right)
            & (xp.amin(xp.where(active, mass, float("inf")), -1)
               == xp.amax(xp.where(active, mass, -float("inf")), -1)))
    if bool(pair.any()):
        wl = xp.amax(xp.where(active & (mu == left[..., None]), sigma, 0.), -1)
        wr = xp.amax(xp.where(active & (mu == right[..., None]), sigma, 0.), -1)
        result[pair] = _balanced_normal_center(left[pair], right[pair], wl[pair], wr[pair], xp)
    # A rounded CDF can equal .5 throughout the gap between two narrow lobes.
    # Match reflected atoms, including multiplicities, without an O(K^2) comparison.
    multi = usable & (valid > 2) & (left != right)
    if mu.shape[-1] > 2 and bool(multi.any()):
        m, s, w, live = (v[multi] for v in (mu, sigma, mass, active))
        if xp is np:
            def ordered(sign):
                return np.lexsort((s, w, np.where(live, sign*m, np.inf)), axis=-1)
            take = lambda a, i: np.take_along_axis(a, i, axis=-1)
        else:
            def ordered(sign):
                j = torch.argsort(s, dim=-1, stable=True)
                j = j.gather(-1, torch.argsort(w.gather(-1, j), dim=-1, stable=True))
                key = torch.where(live, sign*m, torch.inf).gather(-1, j)
                return j.gather(-1, torch.argsort(key, dim=-1, stable=True))
            take = lambda a, i: a.gather(-1, i)
        i, j = ordered(1), ordered(-1)
        keep = take(live, i)
        match = (take(s, i) == take(s, j)) & (take(w, i) == take(w, j))
        # FastTwoSum distinguishes exact reflections from a pair whose *rounded*
        # midpoint happens to agree. Fall back to general inversion on overflow.
        a, b = (xp.where(keep, take(m, k), 0.) for k in (i, j))
        swap = xp.abs(a) < xp.abs(b)
        x, y = xp.where(swap, b, a), xp.where(swap, a, b)
        with np.errstate(over="ignore", invalid="ignore"):
            total = x + y
            error = y - (total - x)
        paired = (match | ~keep).all(-1) & xp.isfinite(total).all(-1)
        reflected = (total == total[..., :1]) & (error == error[..., :1])
        mirror = paired & (reflected | ~keep).all(-1)
        center = xp.where(mirror, total[..., 0] * .5, float("nan"))
        # A translated or pooled pair of lobes need not be exactly mirrored.
        # Only invoke log-tail inversion for a wide gap and provably equal
        # half-masses. Compare multisets, never two rounded sums close to 0.5.
        n = valid[multi]
        col = (torch.arange(m.shape[-1], device=m.device) if xp is torch else np.arange(m.shape[-1]))
        half = col < (n // 2)[:, None]
        with np.errstate(over="ignore", invalid="ignore"):
            low_edge = xp.amax(xp.where(half, a + 4 * take(s, i), -float("inf")), -1)
            high_edge = xp.amin(xp.where(half, b - 4 * take(s, j), float("inf")), -1)
            split = ~mirror & (n % 2 == 0) & (high_edge > low_edge)
        if bool(split.any()):
            def masses(index):
                v = xp.where(half[candidates], take(w, index)[candidates], -float("inf"))
                return xp.sort(v, -1) if xp is np else torch.sort(v, -1).values
            candidates = split
            split = xp.zeros_like(candidates)
            split[candidates] = (masses(i) == masses(j)).all(-1)
        if bool(split.any()):
            def tail_args(index):
                use = half[split]
                loc, sd, weight = (take(v, index)[split] for v in (m, s, w))
                if raw_weights:
                    weight = xp.log(xp.where(use, weight, 1.))
                weight = xp.where(use, weight, -float("inf"))
                weight = weight - xp.amax(weight, -1)[..., None]
                return xp.where(use, loc, 0.), xp.where(use, sd, 1.), weight
            low, sl, wl = tail_args(i)
            high, sh, wh = tail_args(j)
            logcdf = torch.special.log_ndtr if xp is torch else _sp.log_ndtr
            lse = torch.logsumexp if xp is torch else _sp.logsumexp
            lo, hi = a[split, 0], b[split, 0]
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                for _ in range(58):
                    mid = lo * .5 + hi * .5
                    lt = lse(wh + logcdf((mid[:, None] - high) / sh), -1)
                    rt = lse(wl + logcdf((low - mid[:, None]) / sl), -1)
                    lo, hi = xp.where(lt <= rt, mid, lo), xp.where(lt >= rt, mid, hi)
            center[split] = lo * .5 + hi * .5
        result[multi] = center
    return result


def gmm_quantile(logits, mu, sigma, p):
    """Quantiles by bracketed bisection in float64 (no gradient).

    ``p``: scalar or 1-D sequence of probabilities in (0, 1).  Output ``[..., P]`` (``[...]`` for scalar ``p``)
    in the input dtype.  For an increasing ``p`` the output is non-decreasing (shared bracket, deterministic).
    """
    dtype = mu.dtype
    with torch.no_grad():
        scalar = not isinstance(p, (list, tuple, np.ndarray)) and (not torch.is_tensor(p) or p.ndim == 0)
        pt = torch.as_tensor(p, dtype=torch.float64, device=mu.device).reshape(-1)
        if not bool(((pt > 0) & (pt < 1)).all()):
            raise ValueError("quantile levels must lie strictly inside (0, 1)")
        lg, m, s = logits.double(), mu.double(), sigma.double()
        w = torch.softmax(lg, dim=-1)
        present = lg != -torch.inf
        m = torch.where(present, m, 0.)
        s = torch.where(present, s, 1.)
        if pt.numel() and bool((pt == .5).all()):
            center = _analytic_normal_median(lg, m, s, present)
            if bool(torch.isfinite(center).all()):
                center = center.to(dtype)
                return center if scalar else center.unsqueeze(-1).expand(*center.shape, pt.numel()).clone()
        wide = bool(((m.abs() > _FLOAT64_MAX / 128.) | (s > _FLOAT64_MAX / 128.)).any())
        subnormal = bool((present & (s < _FLOAT64_TINY)).any())
        radius = QUANTILE_BRACKET_SIGMAS * s
        lower, upper = m - radius, m + radius
        if wide:
            # Compute a bound in smaller coordinates before clipping it to
            # the representable interval. The radius may overflow by itself.
            unit = 64.
            m0, r0 = m / unit, s * (QUANTILE_BRACKET_SIGMAS / unit)
            lim = _FLOAT64_MAX / unit
            lower = torch.where(torch.isinf(lower), (m0 - r0).clamp(-lim, lim) * unit, lower)
            upper = torch.where(torch.isinf(upper), (m0 + r0).clamp(-lim, lim) * unit, upper)
        lo = torch.where(present, lower, torch.inf).amin(-1, keepdim=True)
        hi = torch.where(present, upper, -torch.inf).amax(-1, keepdim=True)
        lo = lo.expand(*lo.shape[:-1], pt.numel()).clone()
        hi = hi.expand(*hi.shape[:-1], pt.numel()).clone()
        mk, sk, wk = m.unsqueeze(-2), s.unsqueeze(-2), w.unsqueeze(-2)          # [..., 1, K]
        use_log = pt < QUANTILE_LOG_TAIL
        use_survival = pt >= QUANTILE_UPPER_TAIL
        has_tiny, has_upper = torch.stack((use_log.any(), use_survival.any())).tolist()
        target = torch.where(use_log, torch.log(pt), pt) if has_tiny else pt
        if has_upper:
            target = torch.where(use_survival, pt - 1., target)
        log_weights = torch.log_softmax(lg, dim=-1).unsqueeze(-2) if has_tiny else None

        def cdf(x):
            if wide or subnormal or has_tiny or has_upper:
                active = present.unsqueeze(-2)
                delta, width = _tail_difference_torch(x.unsqueeze(-1), mk, sk, active)
                value = (wk * 0.5 * _tail_erfc_torch(-delta, width, active)).sum(-1)
                if has_tiny:
                    log_cdf = torch.logsumexp(log_weights + torch.special.log_ndtr(delta / width), dim=-1)
                    value = torch.where(use_log, log_cdf, value)
                if has_upper:
                    sf = (wk * 0.5 * _tail_erfc_torch(delta, width, active)).sum(-1)
                    value = torch.where(use_survival, -sf, value)
                return value
            return (wk * 0.5 * torch.erfc(-(x.unsqueeze(-1) - mk) / (sk * _SQRT2))).sum(-1)

        if wide:
            left_out = (lo == -_FLOAT64_MAX) & (cdf(lo) > target)
            right_out = (hi == _FLOAT64_MAX) & (cdf(hi) < target)
        for _ in range(QUANTILE_ITERS):
            mid = 0.5 * lo + 0.5 * hi if wide else 0.5 * (lo + hi)
            below = cdf(mid) < target
            lo = torch.where(below, mid, lo)
            hi = torch.where(below, hi, mid)
        lo, hi = _finish_quantile_bracket(lo, hi, lambda x: cdf(x) < target)
        q = 0.5 * lo + 0.5 * hi if wide else 0.5 * (lo + hi)
        if wide:
            q = torch.where(left_out, -torch.inf, torch.where(right_out, torch.inf, q))
        if bool((pt == .5).any()):
            median = _analytic_normal_median(lg, m, s, present).unsqueeze(-1)
            q = torch.where((pt == .5) & torch.isfinite(median), median, q)
        q = q.to(dtype)
    return q[..., 0] if scalar else q


def to_log_return(mu, sigma, scale, cal=1.0):
    """z-space -> log-return space: loc = mu*scale, s = sigma*cal*scale.  scale [...] (and cal) broadcast over K."""
    scale_t = scale if torch.is_tensor(scale) else torch.as_tensor(scale, dtype=mu.dtype, device=mu.device)
    cal_t = cal if torch.is_tensor(cal) else torch.as_tensor(cal, dtype=mu.dtype, device=mu.device)
    sc = scale_t.unsqueeze(-1)
    return mu * sc, sigma * cal_t.unsqueeze(-1) * sc if cal_t.ndim > 0 else sigma * cal_t * sc


def union(mixtures: Sequence[tuple], weights: Sequence[float] | None = None):
    """Mixture of mixtures (e.g. seed ensemble): concatenates components, weights = member weight * component weight.

    ``mixtures``: list of ``(logits, mu, sigma)`` with identical leading shape.  Returns a triple with
    K = sum of the K_i (logits are normalised log-weights, so softmax recovers the exact weights).
    Explicit member weights must be positive, finite and match the member count.
    """
    m = len(mixtures)
    if m == 0:
        raise ValueError("union of an empty list")
    if weights is None:
        member_lw = [math.log(1.0 / m)] * m
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (m,) or not np.isfinite(w).all() or (w <= 0.).any():
            raise ValueError("union weights must be positive, finite and match the member count")
        with np.errstate(over="ignore", under="ignore"):
            total = w.sum()
            scaled = w / w.max() if not np.isfinite(total) else w
            normalized = scaled / scaled.sum() if not np.isfinite(total) else w / total
        # Preserve ordinary weights exactly; log space also handles overflowing
        # totals and positive member weights whose normalized probability underflows.
        member_lw = ([math.log(wi) for wi in normalized] if (normalized > 0.).all()
                     else _np_log_softmax(np.log(w)))
    if torch is not None and torch.is_tensor(mixtures[0][0]):
        lg = [torch.log_softmax(l, dim=-1) + lw for (l, _, _), lw in zip(mixtures, member_lw)]
        return (torch.cat(lg, -1), torch.cat([x[1] for x in mixtures], -1), torch.cat([x[2] for x in mixtures], -1))
    lg = [_np_log_softmax(np.asarray(l, np.float64)) + lw for (l, _, _), lw in zip(mixtures, member_lw)]
    return (np.concatenate(lg, -1), np.concatenate([np.asarray(x[1], np.float64) for x in mixtures], -1),
            np.concatenate([np.asarray(x[2], np.float64) for x in mixtures], -1))


# ----------------------------------------------------------------------------------------------------------------------
# numpy float64 twin
# ----------------------------------------------------------------------------------------------------------------------
def _f64(*arrs):
    return tuple(np.asarray(a, dtype=np.float64) for a in arrs)


def _np_log_softmax(l):
    lw = l - _sp.logsumexp(l, axis=-1, keepdims=True)
    # Preserve existing calibrated numerics when the probability mass is already
    # normalized to float64 precision. At large common offsets, the subtraction
    # above can round log(K) away; recompute only those rows in shifted coordinates.
    mass = np.exp(lw).sum(axis=-1, keepdims=True)
    repair = np.abs(mass - 1.) > 8. * np.finfo(np.float64).eps
    if repair.any():
        lw = np.where(repair, _sp.log_softmax(l, axis=-1), lw)
    return lw


def _np_softmax(l):
    return _return_math.get().exp(_np_log_softmax(l))


def _np_log_weights(weights):
    """Keep exact zero weights as structural -inf; do not floor positive weights."""
    p = np.asarray(weights, dtype=np.float64)
    if p.ndim < 1 or p.shape[-1] == 0 or not np.isfinite(p).all() or (p < 0.).any() or not (p > 0.).any(axis=-1).all():
        raise ValueError("mixture weights must be finite, non-negative and have positive mass in every row")
    out = np.full_like(p, -np.inf)
    np.log(p, out=out, where=p > 0.)
    return out


def _component_support_bounds_np(loc, scale, sigmas, present):
    """Numerical brackets from structurally present components along the last axis."""
    loc, scale = np.where(present, loc, 0.), np.where(present, scale, 0.)
    with np.errstate(over="ignore", invalid="ignore"):
        span = sigmas * scale
        low, high = loc - span, loc + span
        bad_lo, bad_hi = np.isinf(low), np.isinf(high)
        if (bad_lo | bad_hi).any():
            unit = 64.
            x, r = loc / unit, scale * (sigmas / unit)
            limit = _FLOAT64_MAX / unit
            low = np.where(bad_lo, np.clip(x - r, -limit, limit) * unit, low)
            high = np.where(bad_hi, np.clip(x + r, -limit, limit) * unit, high)
    return (np.where(present, low, np.inf).min(axis=-1),
            np.where(present, high, -np.inf).max(axis=-1))


def _wide_quantile_geometry_np(loc, scale):
    """Whether the ordinary CDF and midpoint arithmetic need wider bounds."""
    limit = _FLOAT64_MAX / 128.
    return bool((np.abs(loc) > limit).any() or (scale > limit).any())


def _A_np(m, s):
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        # A subnormal or near-max width loses bits in s * sqrt(2); divide in two steps there only.
        extreme = (s < _FLOAT64_TINY) | (s > _FLOAT64_MAX / _SQRT2)
        arg = np.where(extreme, (m / s) / _SQRT2, m / (s * _SQRT2)) if np.any(extreme) else m / (s * _SQRT2)
        return m * _sp.erf(arg) + s * _TWO_INV_SQRT_2PI * np.exp(-0.5 * (m / s) ** 2)


def _gmm_logpdf_from_deltas_np(lw, active, delta, sg, masked_sigma):
    """Reduce component log densities, with an optional rescaled difference and divisor."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        z = delta / sg
        comp = -0.5 * z * z - np.log(masked_sigma) - _LOG_SQRT_2PI
    comp = np.where(active, comp, -np.inf)
    peak = np.max(np.where(lw == -np.inf, -np.inf, comp), axis=-1, keepdims=True)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    return _sp.logsumexp((comp - peak) + lw, axis=-1) + peak.squeeze(-1)


def gmm_logpdf_np(logits, mu, sigma, y):
    logits, mu, sigma, y = _f64(logits, mu, sigma, y)
    active = logits != -np.inf
    delta, sg = _tail_difference_np(y[..., None], mu, sigma, active)
    return _gmm_logpdf_from_deltas_np(_np_log_softmax(logits), active, delta, sg, np.where(active, sigma, 1.))


def gmm_nll_np(logits, mu, sigma, y):
    return -gmm_logpdf_np(logits, mu, sigma, y)


def _tail_difference_np(point, mu, sigma, active):
    # Match the Torch twin and keep the ordinary finite arithmetic unchanged.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        a, b = np.where(active, point, 0.), np.where(active, mu, 0.)
        sigma = np.where(active, sigma, 1.)
        diff = a - b
        wide = np.isinf(diff) & np.isfinite(a) & np.isfinite(b) & (sigma > _FLOAT64_TINY)
        if wide.any():
            diff = np.where(wide, .5*a - .5*b, diff)
            sigma = np.where(wide, .5*sigma, sigma)
    return diff, sigma


def _tail_erfc_np(delta, sigma, active):
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        delta = np.where(active, delta, 0.)
        sigma = np.where(active, sigma, 1.)
        wide = sigma > np.finfo(float).max / _SQRT2
        numerator = np.where(wide, delta / _SQRT2, delta)
        denominator = np.where(wide, sigma, sigma * _SQRT2)
        arg = numerator / denominator
        sub = sigma < _FLOAT64_TINY
        if sub.any():
            arg = np.where(sub, (delta / sigma) / _SQRT2, arg)
        return _sp.erfc(arg)


def _gmm_probability_np(logits, mu, sigma, x, *, survival, project):
    logits, mu, sigma, x = _f64(logits, mu, sigma, x)
    active = logits != -np.inf
    delta, sg = _tail_difference_np(x[..., None], mu, sigma, active)
    with np.errstate(under="ignore"):
        probability = (_np_softmax(logits) * 0.5 * _tail_erfc_np(delta if survival else -delta, sg, active)).sum(-1)
        if project and (rare := probability < QUANTILE_LOG_TAIL).any():
            # Project after the weighted log sum so erfc underflow or an early
            # half-weight rounding cannot erase a representable probability.
            lw, m, s, _ = np.broadcast_arrays(logits, mu, sigma, x[..., None])
            points = np.broadcast_to(x, probability.shape)[rare]
            sign = -1. if survival else 1.
            probability = np.array(probability, copy=True)
            log_mass = _gmm_logcdf_np(_np_log_softmax(lw[rare]), sign * m[rare], s[rare], sign * points)
            probability[rare] = np.exp(log_mass)
    # The weighted sum can round just above one when every component saturates.
    return np.minimum(probability, 1.)


def gmm_cdf_np(logits, mu, sigma, y):
    return _gmm_probability_np(logits, mu, sigma, y, survival=False, project=True)


def _gmm_logcdf_np(log_weights, mu, sigma, y):
    delta, width = _tail_difference_np(y[..., None], mu, sigma, log_weights != -np.inf)
    with np.errstate(over="ignore", under="ignore"):
        return _sp.logsumexp(log_weights + _sp.log_ndtr(delta / width), axis=-1)


def _gmm_weighted_cdf_np(probabilities, z):
    return (probabilities * 0.5 * _sp.erfc(-z)).sum(-1)


def gmm_prob_above_np(logits, mu, sigma, x):
    return _gmm_probability_np(logits, mu, sigma, x, survival=True, project=True)


def _crps_pair_scale_np(sigma, other=None):
    """Within/cross-mixture pair widths; preserve ordinary bits and repair extreme norms."""
    with np.errstate(over="ignore", under="ignore"):
        squared = sigma ** 2
        other_squared = squared if other is None else other ** 2
        pair_squared = squared[..., :, None] + other_squared[..., None, :]
    pair = np.sqrt(pair_squared)
    tiny = squared < _FLOAT64_TINY
    other_tiny = tiny if other is None else other_squared < _FLOAT64_TINY
    extreme = (tiny | (squared >= np.finfo(np.float64).max / 2.)).any()
    if other is not None:
        extreme |= (other_tiny | (other_squared >= np.finfo(np.float64).max / 2.)).any()
    if extreme:
        other_sigma = sigma if other is None else other
        valid = np.isfinite(sigma) & (sigma > 0.)
        other_valid = valid if other is None else np.isfinite(other_sigma) & (other_sigma > 0.)
        repair = valid[..., :, None] & other_valid[..., None, :]
        repair &= tiny[..., :, None] | other_tiny[..., None, :] | ~np.isfinite(pair_squared)
        np.hypot(sigma[..., :, None], other_sigma[..., None, :], out=pair, where=repair)
    return pair


def _gmm_crps_np_unscaled(w, active, mu, sigma, y, *, allow_zero_width=False):
    def absolute(m, s):
        if not allow_zero_width:
            return _A_np(m, s)
        # A subnormal width can round to zero after rescaling. Its
        # limiting absolute moment is the absolute displacement.
        return np.where(s == 0., np.abs(m), _A_np(m, np.where(s == 0., 1., s)))

    if active.all():  # keep the normal fast path and its original reductions
        one = absolute(y[..., None] - mu, sigma)
        dm = mu[..., :, None] - mu[..., None, :]
        s2 = _crps_pair_scale_np(sigma)
    else:
        mu = np.where(active, mu, 0.)
        sigma = np.where(active, sigma, 1.)
        residual = np.where(active, y[..., None] - mu, 0.)
        one = absolute(residual, sigma)
        pair = active[..., :, None] & active[..., None, :]
        dm = np.where(pair, mu[..., :, None] - mu[..., None, :], 0.)
        s2 = np.where(pair, _crps_pair_scale_np(sigma), 1.)
    ww = w[..., :, None] * w[..., None, :]
    two = absolute(dm, s2)
    term1 = (w * one).sum(-1)
    score = term1 - 0.5 * (ww * two).sum((-1, -2))
    # With a very distant or diffuse, very low mass component the
    # observation and pair expectations can cancel to the last bit.
    repair = (term1 > 0.) & (score <= 1.e-6 * term1) & np.isfinite(score)
    if not repair.any():
        return score
    shape = score.shape + (np.broadcast_shapes(w.shape, one.shape)[-1],)
    a = np.broadcast_to(one, shape)[repair]
    b = np.broadcast_to(two, shape + (shape[-1],))[repair]
    mass = np.broadcast_to(w, shape)[repair]
    lo = np.minimum(a[..., :, None], a[..., None, :])
    hi = np.maximum(a[..., :, None], a[..., None, :])
    width = np.broadcast_to(s2, shape + (shape[-1],))[repair]
    res = np.broadcast_to(y[..., None] - mu, shape)[repair]
    ri, rj = res[..., :, None], res[..., None, :]
    diff = np.where(a[..., :, None] >= a[..., None, :], np.sign(ri) * rj, np.sign(rj) * ri)
    kernel = .5 * (lo + np.where((hi > 40.*width) & (b > 40.*width), diff, hi - b))
    out = np.array(score, copy=True)
    out[repair] = ((mass[..., :, None] * kernel) * mass[..., None, :]).sum((-1, -2))
    return out[()] if out.ndim == 0 else out


def gmm_crps_np(logits, mu, sigma, y):
    logits, mu, sigma, y = _f64(logits, mu, sigma, y)
    w = _np_softmax(logits)
    active = logits != -np.inf
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        score = _gmm_crps_np_unscaled(w, active, mu, sigma, y)
        overflow = ~np.isfinite(score)
        if not overflow.any():
            return score
        # CRPS is positively homogeneous. Work in smaller coordinates
        # on finite input rows where a displacement or width overflowed.
        rows = np.broadcast_arrays(w, active, mu, sigma, y[..., None])
        y = rows[-1][..., 0]
        finite = (~rows[1] | (np.isfinite(rows[2]) & np.isfinite(rows[3]) & (rows[3] > 0.))).all(-1)
        repair = overflow & finite & np.isfinite(y)
        if not repair.any():
            return score
        mass, present, loc, width = (value[repair] for value in rows[:4])
        unit = 16.
        fixed = _gmm_crps_np_unscaled(mass, present, loc / unit, width / unit, y[repair] / unit,
                                     allow_zero_width=True)
        output = np.array(score, copy=True)
        output[repair] = fixed * unit
        return output[()] if output.ndim == 0 else output


def gmm_brier_up_np(logits, mu, sigma, y):
    """numpy twin of :func:`gmm_brier_up`."""
    logits, mu, sigma, y = _f64(logits, mu, sigma, y)
    margin = np.where(y[..., None] > 0, mu, -mu)
    error = (_np_softmax(logits) * 0.5 * _tail_erfc_np(margin, sigma, logits != -np.inf)).sum(-1)
    return np.minimum(error, 1.) ** 2


def _mean_from_log_weights_np(lw, mu, *, keepdims=False):
    lw, mu = np.broadcast_arrays(lw, mu)
    active = lw != -np.inf
    mu = np.where(active, mu, 0.)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        w = np.exp(lw)
        terms = w * mu
        rescue = active & (w < _FLOAT64_TINY) & (mu != 0.) & np.isfinite(mu)
        if rescue.any():
            terms[rescue] = np.sign(mu[rescue]) * np.exp(lw[rescue] + np.log(np.abs(mu[rescue])))
        return terms.sum(-1, keepdims=keepdims)


def gmm_mean_np(logits, mu, sigma):
    logits, mu = _f64(logits, mu)
    return _mean_from_log_weights_np(_np_log_softmax(logits), mu)


def gmm_var_np(logits, mu, sigma):
    logits, mu, sigma = _f64(logits, mu, sigma)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        w = _np_softmax(logits)
        m = (w * mu).sum(-1)
        mean2 = m ** 2
        second = (w * (sigma ** 2 + mu ** 2)).sum(-1)
        variance = second - mean2
    # Subnormal raw terms can round independently before being summed.
    safe = np.isfinite(variance) & (variance >= _FLOAT64_TINY)
    # E[X^2] - E[X]^2 keeps about log10(second / variance) fewer digits; below 1e-3 use the centered form.
    safe &= variance > 1e-3 * np.maximum(second, mean2)
    # A positive weight can round before multiplication by a large moment.
    safe &= ~((w < _FLOAT64_TINY) & np.isfinite(logits)).any(axis=-1)
    if safe.all():
        return variance
    bad = ~safe
    arrays = np.broadcast_arrays(_np_log_softmax(logits), mu, sigma)
    variance = np.array(variance, copy=True)
    with np.errstate(over="ignore", under="ignore"):
        variance[bad] = np.exp(_centered_log_variance(*(a[bad] for a in arrays)))
    return variance[()] if variance.ndim == 0 else variance


def _centered_log_variance(lw, mu, sigma):
    origin = np.take_along_axis(mu, np.argmax(lw, axis=-1, keepdims=True), axis=-1)
    active = np.isfinite(lw)
    mu = np.where(active, mu, origin)
    sigma = np.where(active, sigma, 1.)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        offsets = mu - origin
        wide = np.any(~np.isfinite(offsets), axis=-1, keepdims=True)
        factor = np.where(wide, .5, 1.)
        offsets = np.where(wide, .5 * mu - .5 * origin, offsets)
        # Combine the weight and offset before exponentiating so a tiny weight
        # can retain its effect at a remote but finite component location.
        weighted = np.sign(offsets) * np.exp(lw + np.log(np.abs(offsets)))
        center = weighted.sum(axis=-1, keepdims=True)
        distance = offsets - center
        enlarged = ~np.isfinite(distance)
        distance = np.where(enlarged, .5 * offsets - .5 * center, distance)
        log_distance = np.log(np.abs(distance)) - np.log(factor) + enlarged * np.log(2.)
        components = lw + np.logaddexp(2. * np.log(sigma), 2. * log_distance)
        return _sp.logsumexp(components, axis=-1)


def _expm1_minus_x_np(a):
    tiny = np.abs(a) <= 1e-3
    poly = 0.5 * a * a * (1.0 + (a / 3.0) * (1.0 + (a / 4.0) * (1.0 + (a / 5.0) * (1.0 + a / 6.0))))
    return np.where(tiny, poly, _return_math.get().expm1(a) - a)


def _rare_arith_mean_np(lw, w, m, s2, a, log_gross_result):
    """Sum the selected payoffs before rounding any subnormal contribution."""
    fn = _return_math.get()
    normal = w >= _FLOAT64_TINY
    small = normal & (np.abs(a) <= 0.5) & (np.abs(m) <= 1.)
    a0 = np.where(small, a, 0.)
    unit = math.ldexp(1., 512)
    local = np.where(small, w * unit, 0.)
    with np.errstate(under="ignore", divide="ignore", over="ignore", invalid="ignore"):
        jensen = ((local * np.where(small, m, 0.)).sum(-1)
                  + 0.5 * (local * np.where(small, s2, 0.)).sum(-1)
                  + (local * _expm1_minus_x_np(a0)).sum(-1))
        # The gross mean is near one, so a normal weight bounds the unweighted payoff.
        ordinary = (w * fn.expm1(np.where(normal & ~small, a, 0.))).sum(-1) * unit
        t = np.where((lw != -np.inf) & ~normal, a, 0.)
        # log|expm1(t)| = max(t, 0) + log(1-exp(-|t|)).
        log_payoff = (lw + np.maximum(t, 0.)) + np.log(-fn.expm1(-np.abs(t)))
        # Scale normal payoffs exactly after exp. Shift the exponent only
        # where exp would round each individual payoff in the subnormal range.
        magnitude = np.where(log_payoff >= _LOG_FLOAT64_TINY, fn.exp(log_payoff) * unit,
                             fn.exp(log_payoff + math.log(unit)))
        tail = (np.sign(t) * magnitude).sum(-1)
        base = jensen + ordinary
        total = base + tail
        size = np.maximum(np.abs(base), np.abs(tail))
        # Opposing normal-range payoffs can lose a residual their gross
        # moments still resolve. Keep the log-gross result for twofold
        # cancellation or worse. Subnormal payoffs still need the common scale.
        cancels = (size >= _FLOAT64_TINY * unit) & (np.abs(total) <= 0.5 * size)
        return np.where(cancels | ~np.isfinite(total), log_gross_result, total / unit)


def gmm_arith_mean_np(logits, loc, s):
    logits, loc, s = _f64(logits, loc, s)
    functions = _return_math.get()
    lw = _np_log_softmax(logits)
    active = lw != -np.inf
    m = np.where(active, loc, 0.)
    s2 = np.where(active, s ** 2, 0.)
    a = m + 0.5 * s2
    # Preserve the existing operation order on ordinary rows.
    lm = functions.logsumexp(np.where(active, lw + loc + 0.5 * s ** 2, -np.inf), axis=-1)
    result = functions.expm1(lm)
    w = functions.exp(lw)
    rare = ((w < _FLOAT64_TINY) & active).any(axis=-1)
    small = (np.abs(a) <= 0.5).all(axis=-1) & ~rare
    near_zero = np.abs(lm) <= 1e-4
    rescue = small & near_zero
    if np.any(rescue):
        safe_a = np.where(small[..., None] & active, a, 0.)
        local = (w * m).sum(axis=-1) + 0.5 * (w * s2).sum(axis=-1) + (w * _expm1_minus_x_np(safe_a)).sum(axis=-1)
        result = np.where(rescue, local, result)
    rows = rare & near_zero
    # The archived payload's numeric dispatch is an exact replay contract.
    if functions.exp is np.exp and rows.any():
        result = np.array(result, copy=True)
        result[rows] = _rare_arith_mean_np(*(x[rows] for x in np.broadcast_arrays(lw, w, m, s2, a)),
                                          log_gross_result=result[rows])
    return result[()] if np.ndim(result) == 0 else result


def gmm_arith_var_np(logits, loc, s):
    logits, loc, s = _f64(logits, loc, s)
    functions = _return_math.get()
    lw = _np_log_softmax(logits)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        squared_scale = s ** 2
        l1 = functions.logsumexp(lw + loc + 0.5 * squared_scale, axis=-1)
        l2 = functions.logsumexp(lw + 2.0 * loc + 2.0 * squared_scale, axis=-1)
        delta = l2 - 2.0 * l1
        variance = functions.exp(2.0 * l1) * functions.expm1(delta)
    # Project the full positive decomposition before rounding a subnormal result.
    safe = np.isfinite(variance) & (variance >= _FLOAT64_TINY)
    # delta = l2 - 2 l1 carries an absolute error of a few eps * max(1, |l2|). The 1e-7 screen bounds its
    # relative error near 1e-8 while ordinary return widths (delta ~ s^2) keep the fast path. The archived
    # payload replay keeps its former screen.
    cancel_tol = 1e-7 if functions.exp is np.exp else 64 * np.finfo(float).eps
    safe &= delta > cancel_tol * np.maximum(1., np.abs(l2))
    # A rare component's contribution can cancel in the raw-moment difference.
    safe &= ~((lw < _LOG_FLOAT64_TINY) & np.isfinite(lw)).any(axis=-1)
    # A tiny component width can affect a normal arithmetic variance after scaling.
    safe &= ~((squared_scale < _FLOAT64_TINY) & np.isfinite(lw)).any(axis=-1)
    if safe.all():
        return variance
    bad = ~safe
    arrays = np.broadcast_arrays(lw, loc, s)
    variance = np.array(variance, copy=True)
    with np.errstate(over="ignore", under="ignore"):
        variance[bad] = np.exp(_arith_log_variance(*(a[bad] for a in arrays)))
    return variance[()] if variance.ndim == 0 else variance


def _arith_log_variance(lw, loc, s):
    """Positive within/between decomposition before projecting variance."""
    present = np.isfinite(lw)
    loc = np.where(present, loc, 0.)
    s = np.where(present, s, 1.)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        s2_raw = s * s
        # An infinite squared width gives an infinite variance; keep inf - inf out of the mean chart.
        infinite = (present & np.isinf(s2_raw)).any(axis=-1)
        s2 = np.where(np.isfinite(s2_raw), s2_raw, 0.)
        pivot = np.argmax(lw, axis=-1, keepdims=True)
        base = np.take_along_axis(loc, pivot, axis=-1)
        base_s2 = np.take_along_axis(s2, pivot, axis=-1)
        # Work in a local log-mean chart. Exact equality of component means
        # then produces zero between variance even if logsumexp rounds.
        delta = np.where(present, (loc - base) + .5 * (s2 - base_s2), 0.)
        local = np.max(np.abs(delta), axis=-1, keepdims=True) <= .5
        bump = (np.exp(lw) * np.expm1(np.where(local, delta, 0.))).sum(axis=-1, keepdims=True)
        relative_mean = np.log1p(bump)
        # For distant components, adding the pivot back to an offset can
        # erase the absolute location. Compute the absolute chart directly.
        component_mean = loc + .5 * s2
        mixture_mean = _sp.logsumexp(lw + component_mean, axis=-1, keepdims=True)
        gap = np.where(local, np.abs(delta - relative_mean), np.abs(component_mean - mixture_mean))
        larger_mean = np.where(
            local,
            (base + .5 * base_s2) + np.maximum(delta, relative_mean),
            np.maximum(component_mean, mixture_mean),
        )
        # log Var(exp X_i) = 2 μ_i + 2 σ_i² + log(1 - exp(-σ_i²)).
        # Recover the logarithm from the width before squaring loses subnormal precision.
        fraction = np.where(s2 < _FLOAT64_TINY, 2. * np.log(s), np.log(-np.expm1(-s2)))
        within = 2. * (loc + s2) + fraction
        between = 2. * (larger_mean + np.log(-np.expm1(-gap)))
        result = _sp.logsumexp(lw + np.logaddexp(within, between), axis=-1)
        return np.where(infinite, np.inf, result) if infinite.any() else result


def _gmm_arith_log_var_np(logits, loc, s):
    """Log variance of simple return without requiring a representable variance."""
    logits, loc, s = _f64(logits, loc, s)
    return _arith_log_variance(*np.broadcast_arrays(_np_log_softmax(logits), loc, s))


def gmm_quantile_np(logits, mu, sigma, p):
    logits, mu, sigma = _f64(logits, mu, sigma)
    scalar = np.ndim(p) == 0
    pa = np.asarray(p, dtype=np.float64).reshape(-1)
    if not ((pa > 0) & (pa < 1)).all():
        raise ValueError("quantile levels must lie strictly inside (0, 1)")
    q = _gmm_quantile_levels_np(logits, mu, sigma, pa)
    return q[..., 0] if scalar else q


def _gmm_quantile_levels_np(logits, mu, sigma, p):
    w = _np_softmax(logits)
    active = logits != -np.inf
    mu, sigma = np.where(active, mu, 0.), np.where(active, sigma, 1.)
    if np.size(p) and (p == .5).all():
        center = _analytic_normal_median(logits, mu, sigma, active)[..., None]
        if np.isfinite(center).all():
            return np.broadcast_to(center, np.broadcast_shapes(center.shape, np.shape(p))).copy()
    low, high = _component_support_bounds_np(mu, sigma, QUANTILE_BRACKET_SIGMAS, active)
    lo, hi, p = np.broadcast_arrays(low[..., None], high[..., None], p)
    mk, sk, wk = mu[..., None, :], sigma[..., None, :], w[..., None, :]
    wide = _wide_quantile_geometry_np(mu, sigma)
    subnormal = bool((active & (sigma < _FLOAT64_TINY)).any())
    use_log = p < QUANTILE_LOG_TAIL
    use_survival = p >= QUANTILE_UPPER_TAIL
    has_upper = use_survival.any()
    log_weights = _np_log_softmax(logits)[..., None, :] if use_log.any() else None
    target = np.where(use_log, np.log(p), p) if log_weights is not None else p
    if has_upper:
        target = np.where(use_survival, p - 1., target)

    def cdf(x):
        if wide or subnormal:
            mask = active[..., None, :]
            delta, width = _tail_difference_np(x[..., None], mk, sk, mask)
            value = (wk * 0.5 * _tail_erfc_np(-delta, width, mask)).sum(-1)
        else:
            value = (wk * 0.5 * _sp.erfc(-(x[..., None] - mk) / (sk * _SQRT2))).sum(-1)
        if log_weights is not None:
            value = np.where(use_log, _gmm_logcdf_np(log_weights, mk, sk, x), value)
        if has_upper:
            delta, width = _tail_difference_np(x[..., None], mk, sk, active[..., None, :])
            sf = (wk * 0.5 * _tail_erfc_np(delta, width, active[..., None, :])).sum(-1)
            value = np.where(use_survival, -sf, value)
        return value

    if wide:
        left_out = (lo == -_FLOAT64_MAX) & (cdf(lo) > target)
        right_out = (hi == _FLOAT64_MAX) & (cdf(hi) < target)
    for _ in range(QUANTILE_ITERS):
        mid = 0.5 * lo + 0.5 * hi if wide else 0.5 * (lo + hi)
        below = cdf(mid) < target
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    lo, hi = _finish_quantile_bracket(lo, hi, lambda x: cdf(x) < target)
    if wide:
        q = np.where(left_out, -np.inf, np.where(right_out, np.inf, 0.5 * lo + 0.5 * hi))
    else:
        q = 0.5 * (lo + hi)
    if (p == .5).any():
        median = _analytic_normal_median(logits, mu, sigma, active)[..., None]
        q = np.where((p == .5) & np.isfinite(median), median, q)
    return q


def to_log_return_np(mu, sigma, scale, cal=1.0):
    mu, sigma, scale, cal = _f64(mu, sigma, scale, cal)
    sc = scale[..., None]
    cal = cal[..., None] if cal.ndim > 0 else cal
    return mu * sc, sigma * cal * sc


def gmm_sample_np(rng: np.random.Generator, logits, mu, sigma, n: int):
    """Draw ``n`` samples per leading index: output ``[..., n]`` (Monte-Carlo cross-checks, API sanity)."""
    logits, mu, sigma = np.broadcast_arrays(*_f64(logits, mu, sigma))
    lead = mu.shape[:-1]
    cw = np.cumsum(_np_softmax(logits), axis=-1)
    # Correct rounding at the endpoint, including trailing zero-mass
    # components. At a boundary the interval on its right owns the draw.
    cw /= cw[..., -1:]
    u = rng.random(lead + (n,))
    idx = (u[..., None] >= cw[..., None, :]).sum(-1)
    loc = np.take_along_axis(mu, idx, axis=-1)
    sd = np.take_along_axis(sigma, idx, axis=-1)
    return loc + sd * rng.standard_normal(lead + (n,))


__all__ = [n for n in dir() if n.startswith("gmm_") or n in ("to_log_return", "to_log_return_np", "union")]


def gmm_twcrps(logits, mu, sigma, y, *, tail_q: float = 0.05, n: int = 24, bound: float = 12.0,
               side: str = "both"):
    """Two-tail threshold-weighted CRPS (Gneiting & Ranjan 2011), w(t) = 1{t <= -r} + 1{t >= r}, r = Phi^-1(1 - tail_q).

    ``side`` selects one of the two terms or their sum. The lower tail reflects BOTH the centres and the label.
    Upper tail = int_r^inf (F - 1{y <= t})^2 dt = int_r^{max(r,y)} F^2 dt + int_{max(r,y)}^inf (1 - F)^2 dt (the lower
    tail is the upper tail of -Y). Split at the outcome and at each component's centre and shoulders. A single
    global quadrature can miss the whole transition of a narrow component and reverse its scale gradient.
    Use ``n`` Gauss-Legendre nodes per piece. Threshold in the coordinate of ``y`` (the trainer
    passes y / base with the mixture mu * mult, sigma * mult, so r does not move with the predicted scale)."""
    from statistics import NormalDist
    if side not in ("both", "lower", "upper"):
        raise ValueError("twcrps side must be both, lower or upper")
    r = -NormalDist().inv_cdf(tail_q)
    xg, wg = np.polynomial.legendre.leggauss(n)
    xg = torch.as_tensor((xg + 1.0) / 2.0, dtype=mu.dtype, device=mu.device)
    wg = torch.as_tensor(wg / 2.0, dtype=mu.dtype, device=mu.device)
    def upper(m, yy):
        a = yy.clamp_min(r).unsqueeze(-1)
        # The integration domain is fixed with respect to the predicted parameters. Internal quadrature
        # breakpoints carry no derivative. The outcome boundary still carries its full derivative.
        with torch.no_grad():
            center = torch.where(logits == -torch.inf, r, m)
            span = torch.where(logits == -torch.inf, 0., bound * sigma)
            cuts = torch.cat((center - span, center, center + span), -1).clamp_min(r)
        grid = torch.cat((torch.full_like(a, r), a, cuts), -1).sort(-1).values
        left = grid[..., :-1]
        width = grid[..., 1:] - left
        tt = left.unsqueeze(-1) + width.unsqueeze(-1) * xg
        # Evaluate the upper survival directly by symmetry instead of subtracting a near-one CDF.
        sign = torch.where(left >= a, -torch.ones_like(left), torch.ones_like(left)).unsqueeze(-1)
        p = gmm_cdf(logits[..., None, None, :], (sign * m.unsqueeze(-2)).unsqueeze(-2),
                    sigma[..., None, None, :], sign * tt)
        return ((p.square() * wg).sum(-1) * width).sum(-1)

    if side == "lower":
        return upper(-mu, -y)
    if side == "upper":
        return upper(mu, y)
    return upper(mu, y) + upper(-mu, -y)


# --- Student-t mixtures (closed density; numerical CRPS) ---------------------------------------------------------------
def _tmm_inputs(logits, mu, sigma, nu):
    # Remove structural zeros before division, lgamma or grid construction.
    active = logits != -torch.inf
    return torch.where(active, mu, 0.), torch.where(active, sigma, 1.), torch.where(active, nu, 1.)


def _student_log_norm(nu):
    # Direct lgamma subtraction loses the normalizing constant and
    # its derivative as the Student law approaches a Gaussian. Expand
    # log Gamma((nu+1)/2) - log Gamma(nu/2) after cancelling log(nu).
    large = nu >= 64.
    small = torch.where(large, 1., nu)
    direct = torch.lgamma(.5 * (small + 1.)) - torch.lgamma(.5 * small) - .5 * torch.log(small * math.pi)
    r = torch.where(large, nu, 1.).reciprocal()
    u = r.square()
    series = -_LOG_SQRT_2PI + r * (-.25 + u * (1./24 + u * (-1./20 + u * (17./112))))
    return torch.where(large, series, direct)


def tmm_logpdf(logits, mu, sigma, nu, y):
    """Log density of a Student mixture with per-component degrees of freedom."""
    mu, sigma, nu = _tmm_inputs(logits, mu, sigma, nu)
    z = (y.unsqueeze(-1) - mu) / sigma
    lp = _student_log_norm(nu) - sigma.log() - .5 * (nu + 1.) * torch.log1p(z.square() / nu)
    return torch.logsumexp(mixture_log_weights(logits) + lp, -1)


def tmm_nll(logits, mu, sigma, nu, y):
    return -tmm_logpdf(logits, mu, sigma, nu, y)


def _student_cdf(z, nu, norm, nodes):
    # Integrate the smaller tail with t = cot(theta). Choose the lower
    # branch at zero to retain the derivative of the CDF at the centre.
    x, w = nodes
    upper = z > 0.
    angle = torch.atan2(torch.ones_like(z), torch.where(upper, z, -z))
    theta = angle.unsqueeze(-1) * (.5 * (x + 1.))
    df = nu.unsqueeze(-1)
    logf = norm.unsqueeze(-1) - .5 * (df + 1.) * torch.log1p(theta.tan().reciprocal().square() / df)
    tail = (.5 * angle) * ((logf - 2. * theta.sin().log()).exp() * w).sum(-1)
    return torch.where(upper, 1. - tail, tail).clamp(0., 1.)


def tmm_cdf(logits, mu, sigma, nu, y):
    """Student mixture CDF, using angular Gauss-Legendre integration."""
    mu, sigma, nu = _tmm_inputs(logits, mu, sigma, nu)
    z = (y.unsqueeze(-1) - mu) / sigma
    comp = _student_cdf(z, nu, _student_log_norm(nu), _gl_nodes(64, z.dtype, z.device))
    return (mixture_weights(logits) * comp).sum(-1)


def _gl_nodes(n, dtype, device):
    x, w = np.polynomial.legendre.leggauss(n)
    return torch.tensor(x, dtype=dtype, device=device), torch.tensor(w, dtype=dtype, device=device)


def tmm_crps(logits, mu, sigma, nu, y, *, n: int = 256, bound: float = 30.0):
    """Integrate both tails, splitting at the outcome and each component's shoulders.

    Grid locations are quadrature aids, independent of differentiation.
    The moving outcome boundary contributes F(y)^2 - (1-F(y))^2.
    """
    if n < 2 or not math.isfinite(bound) or bound <= 0.:
        raise ValueError("tmm_crps requires n >= 2 and a finite positive bound")
    mu, sigma, nu = _tmm_inputs(logits, mu, sigma, nu)
    logits, mu, sigma, nu, yy = torch.broadcast_tensors(logits, mu, sigma, nu, y.unsqueeze(-1))
    w = mixture_weights(logits)
    norm = _student_log_norm(nu)
    nodes = _gl_nodes(64, mu.dtype, mu.device)
    with torch.no_grad():
        # Anchor inactive cuts at the outcome so they make zero-width pieces.
        offsets = mu.new_tensor([-bound, -1., 0., 1., bound])
        cuts = mu.unsqueeze(-1) + sigma.unsqueeze(-1) * offsets
        cuts = torch.where((logits != -torch.inf).unsqueeze(-1), cuts, yy.unsqueeze(-1))
        grid = torch.cat((cuts.flatten(-2), yy[..., :1]), -1).sort(-1).values
        x, weight = _gl_nodes(max(12, (n + 7) // 8), mu.dtype, mu.device)
        x, weight = .5 * (x + 1.), .5 * weight
        left = grid[..., :-1, None]
        width = grid[..., 1:, None] - left
        # Map the two outer half-lines onto (0,1).
        radius = (w * sigma).sum(-1, keepdim=True) * bound
        stretch = radius * x / (1. - x)
        jac = radius * weight / (1. - x).square()
        points = torch.cat((grid[..., :1] - stretch, (left + width*x).flatten(-2),
                            grid[..., -1:] + stretch), -1)
        factors = torch.cat((jac, (width*weight).flatten(-2), jac), -1)
    score = 0.
    for t, factor in zip(points.split(64, -1), factors.split(64, -1)):
        z = (t.unsqueeze(-1) - mu.unsqueeze(-2)) / sigma.unsqueeze(-2)
        z = torch.where((t < yy[..., :1]).unsqueeze(-1), z, -z)
        p = _student_cdf(z, nu.unsqueeze(-2), norm.unsqueeze(-2), nodes)
        score = score + (factor * (p * w.unsqueeze(-2)).sum(-1).square()).sum(-1)
    if y.requires_grad and torch.is_grad_enabled():
        with torch.no_grad():
            slope = 2. * (w * _student_cdf((yy - mu) / sigma, nu, norm, nodes)).sum(-1) - 1.
        score = score + (y - y.detach()) * slope
    return score
