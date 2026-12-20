"""Stable L2 gradient clipping without hiding nonfinite gradients.

Ordinary steps use the exact public Torch norm and clipping functions.
The exceptional path is entered only if that norm overflows.  It computes
the true finite norm in a scaled float64 chart and clips there, so a finite
but very large derivative is not erased by a prematurely infinite norm.
"""
from __future__ import annotations

import math
import torch


class TrainingGradientError(FloatingPointError):
    code = "LATVORA_TRAINING_GRADIENT_NONFINITE"


class TrainingLossError(FloatingPointError):
    code = "LATVORA_TRAINING_LOSS_NONFINITE"


class TrainingPredictionError(FloatingPointError):
    code = "LATVORA_TRAINING_PREDICTION_INVALID"


class TrainingScaleError(ValueError):
    code = "LATVORA_TRAINING_SCALE_INVALID"


@torch.no_grad()
def clip_grad_norm_stable_(parameters, max_norm: float, *, foreach=None,
                           loss=None, effective_scale=None, prediction_valid=None) -> torch.Tensor:
    params = [parameters] if torch.is_tensor(parameters) else list(parameters)
    grads = [p.grad for p in params if p.grad is not None]
    norm = torch.nn.utils.get_total_norm(grads, norm_type=2.0, foreach=foreach)
    ok = torch.isfinite(norm)
    if loss is not None:
        ok = ok & torch.isfinite(loss)
    if effective_scale is not None:
        ok = ok & torch.isfinite(effective_scale).all()
    if prediction_valid is not None:
        ok = ok & prediction_valid
    # One combined validity check, just as in the CUDA trainer before this
    # fix. In particular, inspect the norm BEFORE mutating gradients.
    if bool(ok):
        torch.nn.utils.clip_grads_with_norm_(params, max_norm, norm, foreach=foreach)
        return norm

    if prediction_valid is not None and not bool(prediction_valid):
        raise TrainingPredictionError("invalid prediction or scale on a mature label")
    if effective_scale is not None and not bool(torch.isfinite(effective_scale).all()):
        raise TrainingScaleError("effective scales must be finite")
    if loss is not None and not bool(torch.isfinite(loss)):
        raise TrainingLossError("non-finite loss")

    # Genuine NaN/Inf gradients must still abort; never silently repair them.
    work = [g.detach().to(device=g.device if g.device.type in ("cpu","cuda") else "cpu",
                          dtype=torch.float64) for g in grads]
    maxima = [float(g.abs().amax().item()) for g in work if g.numel()]
    if any(not math.isfinite(x) for x in maxima):
        raise TrainingGradientError("non-finite gradient")
    peak = max(maxima, default=0.)
    if peak <= 0.:
        raise TrainingGradientError("non-finite gradient norm")
    unit = [g / peak for g in work]
    relative_norm = math.sqrt(math.fsum(float(g.square().sum().item()) for g in unit))
    true_norm = peak * relative_norm
    # Even when the diagnostic norm is outside float64, the clipped vector
    # can be finite. Clip in this scaled chart without ever forming its
    # vanishing original-coordinate coefficient.
    factor = float(max_norm) / (relative_norm + 1e-6 / peak)
    if factor < peak:
        for original, normalized in zip(grads, unit):
            original.copy_(normalized * factor)
    return torch.tensor(true_norm, dtype=torch.float64, device=norm.device if norm.device.type in ("cpu","cuda") else "cpu")
