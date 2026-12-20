"""Research-only small, directed graph adapter to a native 4-component Gaussian mixture.

Signed, timestamped transfers train an additive relation pathway; nothing is
altered in the shipped Net, trained SELF weights or RMF artifact format.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from .. import dist as D


class SignedFlowGMM(nn.Module):
    """SELF price model plus a bounded directed-peer and investor residual.

    Input: own [B,N,4], graph [B,N,N] paid cash source->destination / 100000,
    investor [B,N,3] (signed investor inflow, holding fraction, equity change).
    The residual is zero at initialization, preserving the SELF prediction.
    This is a separate research model: outputs are NOT rmf.model.rmf artifacts.
    """

    def __init__(self, n_own: int = 4, n_investor: int = 3, hidden: int = 16,
                 mixture_k: int = 4, loc_bound: float = 0.35,
                 logscale_bound: float = 0.20):
        super().__init__()
        if min(n_own, n_investor, hidden, mixture_k) <= 0:
            raise ValueError("Network dimensions and mixture count must be positive")
        if not (math.isfinite(loc_bound) and loc_bound > 0 and
                math.isfinite(logscale_bound) and logscale_bound > 0):
            raise ValueError("Residual bounds must be finite and positive")
        self.n_own, self.n_investor = int(n_own), int(n_investor)
        self.hidden, self.k = int(hidden), int(mixture_k)
        self.loc_bound, self.logscale_bound = float(loc_bound), float(logscale_bound)
        self.own_enc = nn.Sequential(nn.Linear(n_own, hidden), nn.SiLU())
        self.self_head = nn.Linear(hidden, 3 * mixture_k)
        self.rel_enc = nn.Sequential(
            nn.Linear(3 * hidden + n_investor + 2, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 2),
        )
        # Same initial distribution regardless of target or relationship inputs.
        with torch.no_grad():
            self.self_head.weight.zero_()
            self.self_head.bias.zero_()
            self.self_head.bias[2 * mixture_k:] = math.log(math.expm1(0.95))
            self.rel_enc[-1].weight.zero_()
            self.rel_enc[-1].bias.zero_()

    def freeze_self(self) -> None:
        """Stage two fits ONLY the relation residual, never overwrites SELF."""
        for p in self.own_enc.parameters():
            p.requires_grad_(False)
        for p in self.self_head.parameters():
            p.requires_grad_(False)
        for p in self.rel_enc.parameters():
            p.requires_grad_(True)

    def forward(self, own: torch.Tensor, graph: torch.Tensor, investor: torch.Tensor,
                *, relational: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if own.ndim != 3 or own.shape[-1] != self.n_own:
            raise ValueError("own must be [batch, assets, n_own]")
        b, n, _ = own.shape
        if graph.shape != (b, n, n) or investor.shape != (b, n, self.n_investor):
            raise ValueError("graph/investor must match batch and asset dimensions")
        # Reject negative edge weights rather than allow a wrong transfer direction.
        if bool((graph < 0).any()):
            raise ValueError("Directed cash transfer magnitudes must be >= 0")
        state = self.own_enc(own)
        base = self.self_head(state).reshape(b, n, 3, self.k)
        logits = base[:, :, 0]
        mu = 3.0 * torch.tanh(base[:, :, 1])
        sigma = 0.05 + F.softplus(base[:, :, 2])
        if not relational:
            return logits, mu, sigma

        # Each target i sees cash paid into i by source j and cash paid out
        # by i to destination j. No target's own embedding is counted twice.
        edges = graph.clone()
        eye = torch.eye(n, device=edges.device, dtype=torch.bool).unsqueeze(0)
        edges = edges.masked_fill(eye, 0.0)
        incoming = edges.transpose(1, 2)
        in_mass = incoming.sum(dim=-1)
        out_mass = edges.sum(dim=-1)
        peer_in = torch.bmm(incoming, state) / in_mass.clamp_min(1e-8).unsqueeze(-1)
        peer_out = torch.bmm(edges, state) / out_mass.clamp_min(1e-8).unsqueeze(-1)
        # A no-edge row gets exactly zero peer contribution, not a spurious
        # embedding mean. Investor is context-only and never predicted as a node.
        strength = in_mass + out_mass + investor[..., 0].abs() + investor[..., 1].abs()
        gate = strength / (strength + 0.01)
        message = torch.cat((
            state, peer_in, peer_out, investor,
            torch.log1p(in_mass).unsqueeze(-1),
            torch.log1p(out_mass).unsqueeze(-1),
        ), dim=-1)
        correction = self.rel_enc(message)
        delta_mu = self.loc_bound * torch.tanh(correction[..., 0]) * gate
        delta_sigma = self.logscale_bound * torch.tanh(correction[..., 1]) * gate
        return logits, mu + delta_mu.unsqueeze(-1), sigma * torch.exp(delta_sigma.unsqueeze(-1))


def proper_losses(model: SignedFlowGMM, own: torch.Tensor, graph: torch.Tensor,
                  investor: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
                  *, relational: bool, w_brier: float = 0.2) -> dict:
    """Masked proper scores on previously matured, standardized next-day labels."""
    logits, mu, sigma = model(own, graph, investor, relational=relational)
    score_crps = D.gmm_crps(logits, mu, sigma, y)
    score_brier = D.gmm_brier_up(logits, mu, sigma, y)
    nll = D.gmm_nll(logits, mu, sigma, y)
    finite = mask.bool() & torch.isfinite(y)
    if not bool(finite.any()):
        raise ValueError("No mature targets in masked fold")
    def mean(x):
        return x[finite].mean()
    return {"objective": mean(nll + score_crps + w_brier * score_brier),
            "scrps": mean(score_crps), "brier": mean(score_brier),
            "nll": mean(nll),
            "prob_up": D.gmm_prob_above(logits, mu, sigma, torch.zeros_like(y)),
            "mean_z": D.gmm_mean(logits, mu, sigma)}
