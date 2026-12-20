"""Dense AdamW for DirectML, using its supported tensor operations."""
from __future__ import annotations

import math

import torch


class DirectMLAdamW(torch.optim.AdamW):
    """RMF's non-capturable AdamW update with compatible moment and step state.

    Both PyTorch AdamW kernels use scalar lerp on the first moment, which
    DirectML evaluates on the CPU. Multiplication and addition run on-device.
    """

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if any(group.get(key, False) for key in ("capturable", "differentiable", "fused", "amsgrad", "maximize")):
                raise ValueError("RMF DirectML AdamW supports the standard dense update only")
            lr, decay, eps = group["lr"], group["weight_decay"], group["eps"]
            beta1, beta2 = group["betas"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("AdamW does not support sparse gradients")
                state = self.state[param]
                if not state:
                    state["step"] = torch.zeros((), dtype=torch.float32, device="cpu")
                    state["exp_avg"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                state["step"].add_(1)
                step = state["step"].item()
                first, second = state["exp_avg"], state["exp_avg_sq"]
                param.mul_(1 - lr * decay)
                first.mul_(beta1).add_(grad, alpha=1 - beta1)
                second.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                denom = second.sqrt().div_(math.sqrt(1 - beta2 ** step)).add_(eps)
                param.addcdiv_(first, denom, value=-lr / (1 - beta1 ** step))
        return loss
