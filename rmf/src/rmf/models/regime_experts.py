"""Tiny gated residual expert candidate for observable peer-return and volume states.

Inspired by Temporal Fusion Transformer gating and DeepSeekMoE shared/routed
experts, but NOT a transformer or DeepSeek implementation. Only six lagged/as-of
numeric features are used. Zero residual initialization makes the original
linear own-feature path exactly the initial model. No historical ID embedding.

Research-only until prospective LATVORA distributional CRPS admission; this
module is not silently injected into any released SELF/REL model.
"""
from __future__ import annotations

import math
import torch
from torch import nn


class RegimeExperts(nn.Module):
    """Shared own-only linear base with optional bounded MLP/soft-routed peers.

    The zero-initialised last readout ensures the peer contribution starts at 0,
    whereas the base may learn freely. Routing keys are based only on the
    target's observed state; soft experts are dense, not DeepSeek's sparse top-k.
    """

    def __init__(self, input_dim: int = 6, width: int = 8, experts: int = 2,
                 mode: str = "experts", residual_bound: float = 0.35, seed: int = 41):
        super().__init__()
        if input_dim < 3 or not (1 <= width <= 64) or not (1 <= experts <= 4):
            raise ValueError("input_dim >=3, 1 <= width <= 64 and 1 <= experts <= 4 required")
        if mode not in {"own", "mlp", "experts"}:
            raise ValueError("mode must be own, mlp or experts")
        if not math.isfinite(residual_bound) or residual_bound <= 0:
            raise ValueError("residual_bound must be finite and positive")
        self.input_dim, self.mode, self.residual_bound = input_dim, mode, float(residual_bound)
        device = torch.empty(0).device
        # Construction also draws random weights before our explicit initialization.
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            self.shared = nn.Linear(2, 1)
            self.expert_layers = nn.ModuleList()
            self.router = None
            if mode != "own":
                n = 1 if mode == "mlp" else experts
                self.expert_layers = nn.ModuleList([
                    nn.Sequential(nn.Linear(input_dim, width), nn.SiLU(), nn.Linear(width, 1))
                    for _ in range(n)
                ])
                if mode == "experts":
                    self.router = nn.Linear(2, n)
            generator = torch.Generator(device=device).manual_seed(int(seed))
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight, generator=generator)
                    nn.init.zeros_(module.bias)
            for expert in self.expert_layers:
                nn.init.zeros_(expert[-1].weight)
                nn.init.zeros_(expert[-1].bias)
            if self.router is not None:
                nn.init.zeros_(self.router.weight)
                nn.init.zeros_(self.router.bias)

    def forward(self, x: torch.Tensor, *, peer_valid: torch.Tensor | None = None,
                with_gate: bool = False):
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"expected [N,{self.input_dim}]")
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite feature values are not allowed")
        own = x[:, :2]
        y = self.shared(own).squeeze(-1)
        if not self.expert_layers:
            return (y, None) if with_gate else y
        preds = torch.cat([expert(x) for expert in self.expert_layers], dim=-1)
        weights = (torch.softmax(self.router(own), dim=-1) if self.router is not None
                   else torch.ones_like(preds))
        raw = torch.sum(preds * weights, dim=-1)
        resid = self.residual_bound * torch.tanh(raw / self.residual_bound)
        if peer_valid is not None:
            if peer_valid.dtype != torch.bool or tuple(peer_valid.shape) != (x.shape[0],):
                raise ValueError("peer_valid must be boolean [N]")
            # No peer context implies precisely the shared own-only path; the
            # routed residual and its gradients vanish for these rows.
            resid = torch.where(peer_valid.to(x.device), resid, torch.zeros_like(resid))
        result = y + resid
        return (result, weights) if with_gate else result

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
