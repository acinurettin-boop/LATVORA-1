"""Contract for the scored neural loss domain.

A mature observation is not optional merely because the network emits an
invalid scale. Only unlabeled cells may be excluded. Substitute benign
operands before nonlinear probability calculations for excluded cells.
"""
from __future__ import annotations

from typing import Mapping, NamedTuple
import torch


class LossInputs(NamedTuple):
    valid: torch.Tensor
    y: torch.Tensor
    effective: torch.Tensor
    z: torch.Tensor
    mult: torch.Tensor
    logits: torch.Tensor
    mu: torch.Tensor
    sigma: torch.Tensor
    domain_ok: torch.Tensor


def mixture_domain(logits, mu, sigma):
    """A positive-mass Gaussian component must have a finite center and width."""
    active = logits != -torch.inf
    finite_logit = torch.isfinite(logits)
    return ((finite_logit | ~active).all(-1) & finite_logit.any(-1) &
            ((~active) | (torch.isfinite(mu) & torch.isfinite(sigma) & (sigma > 0.))).all(-1))


def loss_inputs(batch: Mapping, out: Mapping) -> LossInputs:
    observed = batch["y_valid"].bool()
    y, base = batch["y"], batch["scale"]
    mult, logits, mu, sigma = (out[k] for k in ("scale_mult", "logits", "mu", "sigma"))
    with torch.no_grad():
        active = logits != -torch.inf
        mixture_ok = mixture_domain(logits, mu, sigma)
        raw_eff = base * mult.to(base.dtype)
        domain = (torch.isfinite(y) & torch.isfinite(base) & (base > 0.) &
                  torch.isfinite(mult) & (mult > 0.) &
                  torch.isfinite(raw_eff) & (raw_eff > 0.) & mixture_ok)
        # Standardization can overflow in the working dtype even when both
        # operands are finite. It is a numerical failure, never a missing label.
        test_z = y / torch.where(domain, raw_eff, torch.ones_like(raw_eff))
        domain &= torch.isfinite(test_z)
        valid = observed & domain
        ok = (~observed | domain).all()
    safe_y = torch.where(valid, y, torch.zeros_like(y))
    safe_base = torch.where(valid, base, torch.ones_like(base))
    safe_mult = torch.where(valid, mult, torch.ones_like(mult))
    effective = safe_base * safe_mult.to(safe_base.dtype)
    live = valid.unsqueeze(-1)
    safe_logits = torch.where(live, logits, torch.zeros_like(logits))
    safe_mu = torch.where(live & active, mu, torch.zeros_like(mu))
    safe_sigma = torch.where(live & active, sigma, torch.ones_like(sigma))
    return LossInputs(valid, safe_y, effective, safe_y/effective, safe_mult,
                      safe_logits, safe_mu, safe_sigma, ok)
