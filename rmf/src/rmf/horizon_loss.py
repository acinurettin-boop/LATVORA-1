"""Optional query-horizon weighting for the neural distributional loss.

Power = 0 follows precisely the original mean (released model identity).
A positive power weights a query with horizon h by h ** (-power), normalized
within the *valid* queries of the batch. This changes the training objective
only; release inference, evaluation and their horizon weights stay unchanged.

``support=(span_bars, cap)`` (train.horizon_support_cap): overlapping labels of a short training span repeat one
market path. A query of horizon h counts min(span_bars / h, cap) non-overlapping label windows; the weights are
normalized within the valid queries like the power weights. With every horizon at the cap the caller passes
``support=None`` and the original mean is kept exactly.
"""
from __future__ import annotations

import math
import torch


def support_weights(h: torch.Tensor, support: tuple[float, float]) -> torch.Tensor:
    """Non-overlapping label windows of horizon ``h`` in a training span: ``min(span / h, cap)``. A span of at most
    ``cap`` bars gives the 1/h weights of overlapping labels; a span of at least ``cap * h_max`` bars the plain mean."""
    span, cap = (float(v) for v in support)
    if not (math.isfinite(span) and span >= 1.0 and math.isfinite(cap) and cap >= 1.0):
        raise ValueError("horizon support needs a finite span >= 1 bar and a finite cap >= 1")
    return (span / h).clamp(max=cap)


def horizon_loss_mean(per: torch.Tensor, valid: torch.Tensor,
                      queries: torch.Tensor, power: float = 0.0,
                      support: tuple[float, float] | None = None) -> torch.Tensor:
    if per.ndim != 2 or valid.shape != per.shape:
        raise ValueError("per and valid must be [batch, queries]")
    if not math.isfinite(float(power)) or not 0.0 <= float(power) <= 2.0:
        raise ValueError("horizon weight power must be in [0, 2] and finite")
    # A multiplication by zero does not suppress a non-finite invalid loss.
    # Accumulate low-precision losses/weights in float32, as in autocast
    # reductions. The cast keeps the gradient on the original tensor.
    if per.dtype in (torch.float16, torch.bfloat16):
        per = per.float()
    masked = torch.where(valid, per, per.new_zeros(()))
    if float(power) == 0.0 and support is None:
        return masked.sum() / valid.sum().clamp_min(1)
    if queries.shape != (*per.shape, 2):
        raise ValueError("queries must be [batch, queries, (delay, horizon)]")
    h = queries[..., 1].to(per.dtype)
    if not (torch.isfinite(h) & (h > 0)).all():
        raise ValueError("query horizons must be finite and strictly positive")
    if support is not None:
        # span / h_max >= 1 / h_max: no underflow, the plain normalization holds.
        if float(power) != 0.0:
            raise ValueError("horizon support weights and a horizon loss power are exclusive")
        weights = support_weights(torch.where(valid, h, 1.), support) * valid
        total = weights.sum()
        return (masked * weights).sum() / torch.where(total > 0, total, 1.)
    weights = torch.where(valid, h, 1.).pow(-float(power)) * valid
    total = weights.sum()
    if torch.isfinite(total) & (total >= torch.finfo(per.dtype).tiny):
        return (masked * weights).sum() / total
    # A common factor cancels even when every absolute inverse power underflows.
    if h.numel() == 0:
        return masked.sum()
    shortest = torch.where(valid, h, torch.inf).amin()
    shortest = torch.where(valid.any(), shortest, 1.)
    weights = (shortest / torch.where(valid, h, shortest)).pow(float(power)) * valid
    return (masked * weights).sum() / weights.sum().clamp_min(1.)


def horizon_direction_cosine(mean, target, queries, valid):
    """Compare cumulative-return increments within a row and delay, starting at return zero.

    Sort valid horizons first within each delay. A single measured horizon has no curve.
    The zero-forecast denominator floor is relative to the observed curve's norm.
    """
    delay, horizon = queries.unbind(-1)
    sentinel = float("inf") if horizon.is_floating_point() else torch.iinfo(horizon.dtype).max
    order = horizon.masked_fill(~valid, sentinel).argsort(stable=True)
    order = order.gather(1, delay.gather(1, order).argsort(stable=True))
    delay, horizon, valid, mean, target = [v.gather(1, order) for v in (delay, horizon, valid, mean, target)]
    start = torch.ones_like(valid)
    start[:, 1:] = delay[:, 1:] != delay[:, :-1]
    group = start.long().cumsum(1) - 1
    previous = torch.cat((torch.zeros_like(horizon[:, :1]), horizon[:, :-1]), 1)
    use = valid & (start | (horizon > previous))

    index = torch.arange(horizon.size(1), device=horizon.device).expand_as(group)
    last_used = torch.where(use, index, 0).cummax(1).values
    prior = torch.cat((last_used[:, :1], last_used[:, :-1]), 1)

    def increments(values):
        prev = values.gather(1, prior)
        return torch.where(use, values - torch.where(start, 0., prev), 0.)

    def group_sum(values):
        return torch.zeros_like(values).scatter_add(1, group, values)

    dm, dy = increments(mean), increments(target)
    yy = group_sum(dy.square())
    active = (group_sum(use.long()) >= 2) & (yy > 0)
    # Form the squared floor before sqrt so the derivative at a zero mean stays finite.
    mm = group_sum(dm.square()).clamp_min(1e-8 * yy).clamp_min(torch.finfo(dm.dtype).tiny)
    denom = mm.sqrt() * yy.clamp_min(torch.finfo(dy.dtype).tiny).sqrt()
    cosine = group_sum(dm * dy) / denom
    return torch.where(active, 1 - cosine, 0.).sum() / active.sum().clamp_min(1), active.any()
