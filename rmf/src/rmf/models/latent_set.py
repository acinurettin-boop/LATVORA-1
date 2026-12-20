"""Family B: latent-set pooling over the *whole* valid context.

    Z' = MHA(Z <- S_c)                      learned latents Z [r, d] read the context states
    c  = MHA(s_t <- Z')                     the target state reads the latents
    m  = masked_mean(S_c)
    g  = sigmoid(W [s_t, c, m, q_t] + b)    b = net.gate_bias_init
    h  = s_t + g * MLP([s_t, c, m, log1p(n)])   (last MLP layer zero-initialised)

Zero valid context => c = m = 0 exactly (no NaN in forward or backward). Invalid keys are removed
by masking *and* by explicit zeroing of their states so garbage/NaN in invalid slots can never leak.
Order over the context axis does not matter (softmax / masked mean only). ``MaskedMHA`` is shared
with family C.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

import torch
from torch import nn

if TYPE_CHECKING:  # pragma: no cover
    from .net import NetConfig

# Kept for backward compatibility if external modules (e.g. family C) import it.
NEG_INF = -1e30


def masked_softmax(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Normalize over valid finite-score keys only, returning exact zeros on empty rows.

    - Upcasts softmax to float32 for fp16/bf16 stability.
    - Uses a 0-D scalar zero to avoid allocating full-sized temporary zero tensors.
    - Safely handles rows where all valid keys carry ``-inf`` from an additive ``attn_bias``
      while still allowing genuine ``NaN`` bugs on valid positions to surface.
    """
    return _masked_probabilities(scores, valid)[0]


def _masked_probabilities(scores: torch.Tensor, valid: torch.Tensor):
    """Return probabilities and per-head support before dropout."""
    valid_b = valid.bool()
    zero = scores.new_zeros(())
    masked = scores.masked_fill(~valid_b, -torch.inf)
    # masked_fill already excluded invalid keys. Equality handles additive
    # -inf as well, keeps valid NaNs visible and stays on-device on DirectML.
    eff_valid = masked != -torch.inf
    has_any = eff_valid.any(dim=-1, keepdim=True)
    safe = torch.where(has_any, masked, zero)
    dtype = torch.float32 if scores.dtype in (torch.float16, torch.bfloat16) else scores.dtype
    probs = torch.softmax(safe, dim=-1, dtype=dtype).to(scores.dtype)
    return torch.where(eff_valid, probs, zero), has_any


class MaskedMHA(nn.Module):
    """Multi-head attention from plain ops (Linear, einsum, softmax) with key validity and optional additive bias.

    ``forward(xq [B,Tq,d], xkv [B,Tk,d], key_valid [B,Tk] bool, attn_bias [B,H,Tq,Tk] | None) -> [B,Tq,d]``.
    Rows without any valid key return exactly 0 (also after the output projection).
    """

    def __init__(self, d: int, heads: int, dropout: float = 0.0):
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"d_model ({d}) must be divisible by heads ({heads})")
        self.d, self.h, self.dh = d, heads, d // heads
        self.wq = nn.Linear(d, d)
        self.wk = nn.Linear(d, d)
        self.wv = nn.Linear(d, d)
        self.wo = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, xq: torch.Tensor, xkv: torch.Tensor, key_valid: torch.Tensor,
                attn_bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``xq`` may have batch 1 (shared queries, e.g. learned latents); it is expanded to the batch of ``xkv``.
        ``xkv`` is always re-masked: exact, and the operation order the trained artifacts were made with."""
        b, tk, _ = xkv.shape
        tq = xq.shape[1]
        if xq.shape[0] == 1 and b != 1:
            xq = xq.expand(b, -1, -1)
        elif xq.shape[0] != b:
            raise ValueError(f"xq batch size ({xq.shape[0]}) must match xkv ({b}) or be 1")
        if tk == 0 or tq == 0:
            return xq.new_zeros(b, tq, self.d)
        key_valid = key_valid.bool()
        any_key = key_valid.any(dim=1)[:, None, None]
        # Mask before the linear projections, not only the attention scores:
        # zero attention times NaN value otherwise contaminates the reduction
        # and NaN inputs can contaminate parameter gradients.
        xq = torch.where(any_key, xq, torch.zeros_like(xq))
        xkv = torch.where(key_valid.unsqueeze(-1), xkv, torch.zeros_like(xkv))
        q = self.wq(xq).view(b, tq, self.h, self.dh)
        k = self.wk(xkv).view(b, tk, self.h, self.dh)
        v = self.wv(xkv).view(b, tk, self.h, self.dh)
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(self.dh)
        if attn_bias is not None:
            scores = scores + attn_bias
        kv = key_valid[:, None, None, :]
        attn, live = _masked_probabilities(scores, kv)
        if attn_bias is not None:
            # A query can lose every key in every head through additive -inf.
            any_key = live.any(dim=1)
        # An fp32 bias can promote half-precision scores. Contract in the value dtype.
        attn = self.drop(attn).to(v.dtype)
        out = torch.einsum("bhqk,bkhd->bqhd", attn, v).reshape(b, tq, self.d)
        out = self.wo(out)
        return torch.where(any_key, out, torch.zeros_like(out))


class LatentSetFusion(nn.Module):
    def no_decay_params(self) -> list:
        """train.param_groups="structured": the learned latent queries Z (an embedding, not a weight) are not decayed towards 0."""
        return [self.Z]

    def __init__(self, cfg: "NetConfig", *, retain_output_draw: bool = False):
        super().__init__()
        d, r = cfg.d_model, cfg.r_latent
        self.d = d
        self.Z = nn.Parameter(torch.randn(r, d) * d ** -0.5)
        self.pool = MaskedMHA(d, cfg.heads, cfg.dropout)       # Z <- S_c
        self.read = MaskedMHA(d, cfg.heads, cfg.dropout)       # s_t <- Z'
        self.gate = nn.Linear(3 * d + cfg.n_q, d)
        nn.init.constant_(self.gate.bias, float(cfg.gate_bias_init))
        self.mlp1 = nn.Linear(3 * d + 1, 2 * d)
        self.mlp2 = nn.Linear(2 * d, d)
        self._zero_init_output_layer = not retain_output_draw
        if self._zero_init_output_layer:
            nn.init.zeros_(self.mlp2.weight)
        nn.init.zeros_(self.mlp2.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def zero_init_layers(self):
        """Layers with both weight and bias set to zero at construction."""
        return [self.mlp2] if self._zero_init_output_layer else []

    def pooled_terms(self, s_t, S_c, valid):
        """Returns (c [B,d], m [B,d], n_valid [B] float).  Zero valid context => c = m = 0."""
        b = s_t.shape[0]
        vf = valid.to(S_c.dtype)
        n_valid = vf.sum(1)
        S_c = torch.where(valid.unsqueeze(-1), S_c, torch.zeros_like(S_c))   # garbage in invalid slots never leaks
        Zb = self.Z.unsqueeze(0).expand(b, -1, -1)
        Zp = self.pool(Zb, S_c, valid)                                        # [B, r, d]
        ones = torch.ones(b, Zp.shape[1], dtype=torch.bool, device=Zp.device)
        c = self.read(s_t.unsqueeze(1), Zp, ones).squeeze(1)
        c = c * (n_valid > 0).to(c.dtype).unsqueeze(-1)
        m = (S_c * vf.unsqueeze(-1)).sum(1) / n_valid.clamp_min(1.0).unsqueeze(-1)
        return c, m, n_valid

    def forward(self, s_t, S_c, valid, q_t, n_feat=None, c_extra=None, *, empty_inference=False):
        """s_t [B,d]; S_c [B,Nc,d]; valid [B,Nc] bool; q_t [B,S]; n_feat [B] float (defaults to the valid count);
        c_extra [B,d] (family C's c', added to c before the gate). Returns (h [B,d], gate [B,d], n_valid [B]).
        The caller may set empty_inference after establishing an empty context. Only CPU evaluation with autograd
        disabled uses that guarantee to skip attention."""
        if (empty_inference and s_t.device.type == "cpu" and not self.training and not torch.is_grad_enabled()
                and not self.pool.drop.training and not self.read.drop.training):
            c = m = torch.zeros_like(s_t)
            n_valid = s_t.new_zeros(s_t.shape[0])
        else:
            c, m, n_valid = self.pooled_terms(s_t, S_c, valid)
        if c_extra is not None:
            c = c + c_extra
        n_in = n_valid if n_feat is None else n_feat
        g = torch.sigmoid(self.gate(torch.cat([s_t, c, m, q_t], dim=-1)))
        upd = self.mlp2(self.drop(torch.nn.functional.silu(self.mlp1(torch.cat([s_t, c, m, torch.log1p(n_in).unsqueeze(-1)], dim=-1)))))
        return s_t + g * upd, g, n_valid
