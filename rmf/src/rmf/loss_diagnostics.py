"""Opt-in detached telemetry for the trainer's exact weighted batch objective.

Sums are weighted by valid-label count just like train_loss. A checkpoint stores
the partial sums and extrema, so a resumed epoch does not lose earlier batches.
No labels, sample identifiers, model parameters or RNG are modified.
"""
from __future__ import annotations
import math
import torch

NAMES = ("weighted_nll", "weighted_crps", "weighted_brier", "weighted_rank", "regularization", "total")
MAXIMA = ("max_batch_loss", "max_abs_standardized_target", "max_valid_nll")


class LossDiagnostics:
    def __init__(self, device, state=None):
        self.device = device
        self.sums = torch.zeros(len(NAMES), device=device, dtype=torch.float64)
        self.maxima = torch.full((len(MAXIMA),), -float("inf"), device=device, dtype=torch.float64)
        self.untempered = None
        if state is not None:
            sums, maxima = state["sums"], state["maxima"]
            if len(sums) != len(NAMES) or len(maxima) != len(MAXIMA):
                raise ValueError("invalid loss diagnostics checkpoint shape")
            self.sums.copy_(torch.tensor(sums, device=device, dtype=torch.float64))
            self.maxima.copy_(torch.tensor([float("-inf") if v is None else v for v in maxima],
                                           device=device, dtype=torch.float64))
            if "untempered" in state:
                raw = state["untempered"]
                if len(raw) != 5:
                    raise ValueError("invalid untempered NLL diagnostics checkpoint shape")
                self.untempered = torch.tensor([float("-inf") if v is None else v for v in raw],
                                               device=device, dtype=torch.float64)

    @torch.no_grad()
    def observe(self, terms, loss, nv, valid, z, nll):
        # Use the same nv for the telemetry and the original train_loss accumulator.
        self.sums.add_(torch.stack(tuple(x.detach().double() for x in terms) + (loss.detach().double(),))
                       * nv.detach().double())
        neginf = z.new_full((), -float("inf"))
        max_z = torch.where(valid, z.detach().abs(), neginf).amax()
        max_nll = neginf if nll is None else torch.where(valid, nll.detach(), neginf).amax()
        max_loss = torch.where(nv > 0, loss.detach(), neginf)
        self.maxima.copy_(torch.maximum(self.maxima, torch.stack((max_loss, max_z, max_nll)).double()))

    @torch.no_grad()
    def observe_untempered(self, nll, valid, weighted_nll, tempered):
        """Retain the actual density score alongside the robust training surrogate."""
        if self.untempered is None:
            self.untempered = torch.zeros(5, device=self.device, dtype=torch.float64)
            self.untempered[1] = -float("inf")
        count = valid.sum().double()
        total = torch.where(valid, nll.detach(), 0.).sum(dtype=torch.float64)
        maximum = torch.where(valid, nll.detach(), -float("inf")).amax().double()
        values = torch.stack((total, maximum, count, (tempered & valid).sum().double(),
                              weighted_nll.detach().double() * count))
        self.untempered[0].add_(values[0])
        self.untempered[1].copy_(torch.maximum(self.untempered[1], values[1]))
        self.untempered[2:].add_(values[2:])

    def snapshot(self):
        return {"sums": self.sums.detach().cpu().tolist(),
                "maxima": [v if math.isfinite(v) else None for v in self.maxima.detach().cpu().tolist()],
                **({"untempered": [v if math.isfinite(v) else None for v in self.untempered.detach().cpu().tolist()]}
                   if self.untempered is not None else {})}

    def report(self, n_rows):
        state = self.snapshot()
        result = {"valid_labels": int(n_rows),
                **{k: (v / n_rows if n_rows else None) for k, v in zip(NAMES, state["sums"])},
                **dict(zip(MAXIMA, state["maxima"]))}
        if "untempered" in state:
            total, maximum, count, tempered, weighted = state["untempered"]
            result["untempered"] = {"valid_labels": int(count), "coverage_fraction": count / n_rows if n_rows else 0.,
                "mean_nll": total / count if count else None, "weighted_nll": weighted / count if count else None,
                "max_valid_nll": maximum,
                "tempered_valid_labels": int(tempered)}
        return result
