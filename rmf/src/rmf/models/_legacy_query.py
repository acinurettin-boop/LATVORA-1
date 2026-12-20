"""Read-side binary32 arithmetic for the original adapter's pooled Fourier head.

The sine polynomial and quadrant reduction follow SLEEF's AVX2 u35 kernels
(Boost Software License 1.0, see integration/SLEEF.md). This was the float32
vector math used by the original CPU build. The released model rounded the
phase multiplication before taking its sine or cosine.
"""
import math
from decimal import Decimal, localcontext

import numpy as np
import torch

from .fourier import fourier_weights


def _wave(phase, cosine):
    # Preserve the float32 quadrant choice. Subtract split pi terms with
    # one rounding per multiply-add, independently of the host BLAS.
    quadrant = torch.round(phase * (1.0 / math.pi) - (0.5 if cosine else 0.0))
    if cosine:
        quadrant = 2 * quadrant + 1
    multiples = quadrant * (0.5 if cosine else 1.0)
    reduced = phase
    for part in (3.1414794921875, 0.0001131594181060791, 1.984187258941006e-9):
        reduced = (reduced.double() - multiples.double() * part).float()
    negative = (quadrant.long() & 2) == 0 if cosine else (quadrant.long() & 1) != 0
    reduced = torch.where(negative, -reduced, reduced)
    # Above the short reduction range the producer used four split pi terms.
    large = phase.abs() >= 125
    if large.any():
        medium = phase[large]
        for part in (3.140625, .0009670257568359375, 6.277114152908325e-7, 1.215420125655342e-10):
            medium = (medium.double() - multiples[large].double() * part).float()
        reduced[large] = torch.where(negative[large], -medium, medium)
        huge = phase.abs() >= 39000
        if huge.any():
            angle = phase[huge].double()
            value = torch.cos(angle) if cosine else torch.sin(angle)
            reduced[huge] = torch.asin(value).float()
    square = reduced.square()
    poly = torch.full_like(reduced, 2.6083159809786594e-6)
    for coefficient in (-0.00019810690719168633, 0.00833307858556509, -0.16666659712791443):
        # Binary64 has room for the full product of two binary32 operands.
        poly = (poly.double() * square.double() + coefficient).float()
    return reduced + square * (poly * reduced)


def fourier_columns(queries, n):
    weights = queries.new_tensor(fourier_weights(n), dtype=torch.float32)
    delay, horizon = queries.float().unbind(-1)
    cols = []
    for scalar in (horizon.clamp_min(.001).double().log().float(), delay.clamp_min(0).double().log1p().float()):
        scalar = scalar.unsqueeze(-1)
        phase = scalar * weights
        cols.extend((scalar, _wave(phase, False), _wave(phase, True)))
    return torch.cat(cols, dim=-1)


def ordered_linear(inputs, weights, bias):
    """Multiply in feature order, rounding each product and sum; add the bias last."""
    out = inputs[..., :1] * weights[0]
    for i in range(1, inputs.shape[-1]):
        out = out + inputs[..., i:i + 1] * weights[i]
    return out + bias


def component_sum(x):
    """Sum the small archived GMM component axis in producer order."""
    result = x[..., :1]
    for i in range(1, x.shape[-1]):
        result = result + x[..., i:i + 1]
    return result


def mixture_weights(logits):
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    terms = shifted.double().exp().float()
    return terms * component_sum(terms).reciprocal()


def softplus(x):
    """The original CPU softplus used binary32 exp followed by compensated log1p."""
    large = x > 20.
    exp_x = torch.exp(torch.where(large, 0., x).double()).float()
    total = 1. + exp_x
    correction = ((total - 1.) - exp_x) / total
    return torch.where(large, x, total.double().log().float() - correction)


def bounded_location(x):
    """Original u10 tanh, using the reduced exponential with its float32 coefficients."""
    absolute = x.abs().double().clamp_max(9.)
    power = (absolute / math.log(2.)).round()
    z = absolute - power * math.log(2.)
    poly = torch.full_like(x, .0001980960224)
    for coefficient in (.001394256484, .008333456703, .04166637361):
        poly = (poly.double() * z.float().double() + float(np.float32(coefficient))).float()
    exp_reduced = 1. + z + z.square() * (.5 + z * (float(np.float32(.16666665941423424)) + z * poly.double()))
    exp_x = torch.ldexp(exp_reduced, power.int())
    inv = exp_x.reciprocal()
    magnitude = ((exp_x - inv) / (exp_x + inv)).float()
    # At tiny arguments the original two-float calculation retains the linear term.
    magnitude = torch.where(absolute < 1e-7, absolute.float(), magnitude)
    return torch.copysign(torch.where(absolute > 8.664339742, 1., magnitude), x)


def expm1(values):
    """Original producer's binary64 return conversion on (-log(2), log(1.5))."""
    x = np.asarray(values, dtype=np.float64)
    ordinary = (x > -math.log(2.)) & (x < math.log(1.5)) & (np.abs(x) >= np.finfo(float).tiny)
    result = np.empty_like(x)
    z = x[ordinary]
    numerator = np.polyval((2.59766943573417e-6, .00011305370687423614, .0010906679297077834,
                            .027845649093295143, .03926190614812718, .9238986935301859), z)
    denominator = np.polyval((-1.757061517257875e-5, .0006049978699162782, -.009560331104590007,
                              .08520625381341307, -.4226874406169659, .9238986935301859), z)
    result[ordinary] = (numerator / denominator) * z
    tiny = np.abs(x) < np.finfo(float).tiny
    result[tiny] = x[tiny]
    other = ~(ordinary | tiny)
    result[other] = exp(x[other]) - 1.
    return result[()] if result.ndim == 0 else result

def _exp_table():
    # Split 2**(j/64) into a 25-bit head and its high-precision remainder.
    with localcontext() as ctx:
        ctx.prec = 80
        exact = [Decimal(2) ** (Decimal(j) / 64) for j in range(64)]
        full = np.asarray([float(x) for x in exact])
        head = (full.view(np.uint64) & np.uint64(0xfffffffff0000000)).view(np.float64)
        tail = np.asarray([float(x - Decimal(float(h))) for x, h in zip(exact, head)])
    return full, head, tail


_POW2, _POW2_HEAD, _POW2_TAIL = _exp_table()


def exp(values):
    """Base-two reduction in 64 subdivisions and sixth-order expansion on the remainder."""
    x = np.asarray(values, dtype=np.float64)
    ordinary = np.isfinite(x) & (np.abs(x) < 700.)
    safe = np.where(ordinary, x, 0.)
    k = np.trunc(safe * (64. / math.log(2.))).astype(np.int64)
    remainder = ((safe + k * float.fromhex('-0x1.62e42fefa0000p-7'))
                 + k * float.fromhex('-0x1.cf79abc9e3b39p-46'))
    polynomial = np.polyval((1/720, 1/120, 1/24, 1/6, 1/2), remainder)
    delta = remainder + remainder * remainder * polynomial
    j = k % 64
    result = np.ldexp((delta * _POW2[j] + _POW2_TAIL[j]) + _POW2_HEAD[j], k // 64)
    if not ordinary.all():
        result = np.where(ordinary, result, np.exp(x))
    return result


def logsumexp(values, axis):
    """Separate maximal terms before summing the original binary64 exponentials."""
    peak = np.max(values, axis=axis, keepdims=True)
    finite_peak = np.where(np.isfinite(peak), peak, 0.)
    maxima = values == peak
    count = maxima.sum(axis=axis, keepdims=True)
    mass = exp(np.where(maxima, -np.inf, values - finite_peak)).sum(axis=axis, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.log1p(mass / count) + np.log(count) + peak
    return result.squeeze(axis=axis)
