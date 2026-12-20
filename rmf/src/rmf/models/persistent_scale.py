"""Integrated mean-reverting conditional variance for a delayed multi-bar return."""
import math
import torch


def _logaddexp(a, b):
    if a.device.type == "privateuseone":
        # One log weight can be -inf. DirectML has no native logaddexp.
        return torch.maximum(a, b) + torch.log1p(torch.exp(-(a - b).abs()))
    return torch.logaddexp(a, b)


def persistence_fraction(h, observed):
    """Share the horizon-dependent blend with frozen loading replay."""
    return .65 * (1. - 5. / h.clamp_min(1.)).clamp_min(0.) * observed.to(h.dtype).unsqueeze(-1)


def persistent_scale(log_scale, mid_over_slow, observed, queries, clip, bar_seconds=86400.0, halflife_days=10.0):
    # Average the AR(1) variance forecast over d+1 through d+h.
    if not all(math.isfinite(v) and v > 0 for v in (bar_seconds, halflife_days)):
        raise ValueError("bar_seconds and halflife_days must be finite and positive")
    # Keep low-precision input/output storage, but compute the small difference
    # between long-lived variances in at least FP32.
    dtype = torch.promote_types(log_scale.dtype, queries.dtype)
    work = torch.float64 if dtype == torch.float64 else torch.float32
    decay = math.log(2.) / max(2., halflife_days * 86400. / bar_seconds)
    if decay < 1e-8:
        work = torch.float64
    h = queries[..., 1].to(work).clamp_min(1.)
    d = queries[..., 0].to(work)
    if decay < 1e-8:
        # Use dimensionless products even if the per-bar decay itself underflows.
        log_rate = min(math.log(math.log(2.) / 2.),
                       math.log(math.log(2.) / 86400.) + math.log(bar_seconds) - math.log(halflife_days))
        rate = math.exp(log_rate)
        span = (h.log() + log_rate).exp()
        first = ((d + 1.).log() + log_rate).exp()
        phi = torch.where(span > 0, -torch.expm1(-span) / torch.where(span > 0, span, 1.), 1.)
        phi0 = -math.expm1(-rate) / rate if rate else 1.
        log_persistence = (-first + phi.log() - math.log(phi0)).clamp_max(0.)
        # E[1-exp(-j*r)] = r * E[j] to relative error below 1e-8 here.
        small = first + span < 1e-8
        log_mean_j = _logaddexp(d.log(), ((h + 1.) / 2.).log())
        log_complement = torch.where(small, log_rate + log_mean_j, (-torch.expm1(log_persistence)).log())
        complement = log_complement.exp()
        log_persistence = torch.where(small, torch.log1p(-complement), log_persistence)
    else:
        log_first = -(d + 1.) * decay
        horizon_loss = -torch.expm1(-h * decay)
        denominator = h * (-math.expm1(-decay))
        persistence = (torch.exp(log_first) * horizon_loss / denominator).clamp(max=1.)
        complement = 1. - persistence
        log_persistence = log_first + horizon_loss.log() - denominator.log()
        log_complement = torch.log1p(-persistence)
    ratio = torch.where(observed.bool(), mid_over_slow, 0.).to(work).unsqueeze(-1)
    # Keep the cancellation-resistant small-ratio expression throughout the default feature range.
    # At extreme ratios it can round log1p's argument to -1 or overflow expm1.
    near = ratio.abs() <= -.5 * math.log(torch.finfo(ratio.dtype).eps)
    local = torch.log1p(complement * torch.expm1(-torch.where(near, ratio, 0.)))
    wide = _logaddexp(log_persistence, log_complement - ratio)
    prior = .5 * torch.where(near, local, wide)
    fraction = persistence_fraction(h, observed)
    start = log_scale.to(work)
    blended = (start + fraction * (prior - start) if start.device.type == "privateuseone"
               else torch.lerp(start, prior, fraction)).to(log_scale.dtype)
    return blended, blended.clamp(-clip, clip).exp()
