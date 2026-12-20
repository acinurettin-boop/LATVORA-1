"""Validation-aware learning-rate controller layered on the existing cosine schedule."""
from __future__ import annotations

import math
import torch


def effective_patience(config):
    """An explicit stall limit caps (but never extends) the caller's patience."""
    patience = int(config["patience"])
    limit = int(config.get("validation_stall_limit", 0))
    return min(patience, limit) if limit > 0 else patience


class ValidationCosineLR(torch.optim.lr_scheduler.LambdaLR):
    """Preserve step-based warmup/cosine; reduce its amplitude on validation stalls.

    All mutable state lives in the scheduler state_dict, including the number
    of consecutive unsuccessful validation epochs. The multiplicative change
    never advances the optimizer-step clock. Every parameter group's relative
    LR (including the location group) stays unchanged.
    """
    def __init__(self, optimizer, lr_lambda, *, patience, factor):
        if int(patience) < 1 or not math.isfinite(factor) or not 0. < factor < 1.:
            raise ValueError("plateau scheduler requires patience >=1 and 0 < factor < 1")
        self.plateau_patience = int(patience)
        self.plateau_factor = float(factor)
        self.plateau_multiplier = 1.0
        self.plateau_bad = 0
        self.plateau_reductions = 0
        super().__init__(optimizer, lr_lambda)

    def get_lr(self):
        return [lr * self.plateau_multiplier for lr in super().get_lr()]

    def observe(self, improved):
        self.plateau_bad = 0 if improved else self.plateau_bad + 1
        if self.plateau_bad < self.plateau_patience:
            return False
        self.plateau_bad = 0
        self.plateau_multiplier *= self.plateau_factor
        self.plateau_reductions += 1
        # No scheduler.step(): preserve the exact saved optimizer-step index.
        with torch.no_grad():
            for group in self.optimizer.param_groups:
                group["lr"] *= self.plateau_factor
        self._last_lr = [group["lr"] for group in self.optimizer.param_groups]
        return True
