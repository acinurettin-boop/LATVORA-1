"""Family C: target-conditioned attention over selected context summary tokens.

Per context j (pair arrays are on the *target-bar anchor grid*, oldest -> newest, see sampler section 8):

    e_tj = [rho0, rho_lead_l (l in lead_lags), rho_lag1, overlap, ctx_dt, ctx_bar]          P = len(lead_lags) + 5
    rho0       = corr(z_j[i],     z_t[i])      over anchors observed in both
    rho_lead_l = corr(z_j[i - l], z_t[i])      (context leads the target by l target bars)
    rho_lag1   = corr(z_j[i],     z_t[i - 1])  (context lags the target by one bar)
    every correlation is shrunk by n / (n + pair_shrinkage), n = number of jointly observed anchors of that lag
    overlap    = (# anchors observed in both at lag 0) / Lp

Selection (full scan, N <= budget.k_full in the pilot): the ``k_attend`` valid contexts with the largest
``|rho0| + max_l |rho_lead_l|`` (stable sort, ties by position).  Tokens: context j contributes
``len(summary_scales)`` summary tokens (mean of the encoder sequence output over the last n valid positions).
c' = MHA(s_t <- tokens) with per-head logit bias MLP(e_tj); c' is added to B's c before the gate.
Zero valid context => c' = 0.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch
from torch import nn

from .latent_set import MaskedMHA

if TYPE_CHECKING:  # pragma: no cover
    from .net import NetConfig

CORR_EPS = 1e-8


def n_pair_features(lead_lags: Sequence[int]) -> int:
    return len(tuple(lead_lags)) + 5


def pair_feature_names(lead_lags: Sequence[int]) -> list[str]:
    return ["rho0"] + [f"rho_lead{int(l)}" for l in lead_lags] + ["rho_lag1", "overlap", "ctx_dt", "ctx_bar"]


def _shrunk_corr(a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, shrinkage: float,
                 *, min_obs: int = 0) -> torch.Tensor:
    """Pearson correlation on jointly observed pairs, shrunk by n/(n+shrinkage)."""
    dtype = a.dtype
    if dtype == torch.float16:
        # The variance product can overflow even for clipped returns. The
        # denominator floor also underflows in half precision.
        a, b, w = a.float(), b.float(), w.float()
    n = w.sum(-1)
    ma = (a * w).sum(-1, keepdim=True) / n.clamp_min(1.0).unsqueeze(-1)
    mb = (b * w).sum(-1, keepdim=True) / n.clamp_min(1.0).unsqueeze(-1)
    da, db = (a - ma) * w, (b - mb) * w
    cov = (da * db).sum(-1)
    den = torch.sqrt((da * da).sum(-1) * (db * db).sum(-1)).clamp_min(CORR_EPS)
    rho = (cov / den).clamp(-1.0, 1.0)
    rho = rho * n / (n + float(shrinkage)).clamp_min(1e-12)
    if min_obs:
        rho = torch.where(n >= min_obs, rho, torch.zeros_like(rho))
    return rho.to(dtype)


@torch.no_grad()
def pair_features(pair_z, pair_obs, tgt_pair_z, tgt_pair_obs, ctx_dt, ctx_bar,
                  lead_lags: Sequence[int], pair_shrinkage: float) -> torch.Tensor:
    """Pure function.  pair_z/pair_obs [B,Nc,Lp]; tgt_pair_z/tgt_pair_obs [B,Lp]; ctx_dt/ctx_bar [B,Nc] -> [B,Nc,P].

    Unobserved entries (obs False) may hold anything (including NaN); they never enter any statistic.
    """
    b, nc, lp = pair_z.shape
    lags = [int(l) for l in lead_lags]
    if any(l < 1 or l >= lp for l in lags):
        raise ValueError(f"lead_lags {lags} must satisfy 1 <= l < Lp={lp}")
    zero = torch.zeros((), dtype=pair_z.dtype, device=pair_z.device)
    zj = torch.where(pair_obs, pair_z, zero)
    zt = torch.where(tgt_pair_obs, tgt_pair_z, zero).unsqueeze(1)             # [B,1,Lp]
    oj = pair_obs.to(zj.dtype)
    ot = tgt_pair_obs.to(zj.dtype).unsqueeze(1)
    feats = []
    w0 = oj * ot
    feats.append(_shrunk_corr(zj, zt.expand_as(zj), w0, pair_shrinkage))
    for l in lags:                                                              # context leads by l
        feats.append(_shrunk_corr(zj[..., :lp - l], zt[..., l:].expand(b, nc, lp - l),
                                  oj[..., :lp - l] * ot[..., l:], pair_shrinkage))
    feats.append(_shrunk_corr(zj[..., 1:], zt[..., :lp - 1].expand(b, nc, lp - 1),
                              oj[..., 1:] * ot[..., :lp - 1], pair_shrinkage))  # context lags by one
    feats.append(w0.sum(-1) / float(lp))
    feats.append(ctx_dt.to(zj.dtype))
    feats.append(ctx_bar.to(zj.dtype))
    return torch.stack(feats, dim=-1)


def selection_score(e: torch.Tensor, n_lead: int) -> torch.Tensor:
    """|rho0| + max_l |rho_lead_l|  from the feature tensor ``e [B,Nc,P]`` -> [B,Nc]."""
    return e[..., 0].abs() + e[..., 1:1 + n_lead].abs().amax(dim=-1)


class ContextAttention(nn.Module):
    def __init__(self, cfg: "NetConfig"):
        super().__init__()
        d, h = cfg.d_model, cfg.heads
        self.k_attend = int(cfg.k_attend)
        self.n_lead = len(cfg.lead_lags)
        self.n_pair = n_pair_features(cfg.lead_lags)
        self.n_scales = len(cfg.summary_scales)
        self.heads = h
        self.tok_norm = nn.LayerNorm(d)
        self.scale_emb = nn.Parameter(torch.randn(self.n_scales, d) * 0.02)
        self.pair_mlp = nn.Sequential(nn.Linear(self.n_pair, max(8, d // 2)), nn.SiLU(), nn.Linear(max(8, d // 2), h))
        self.mha = MaskedMHA(d, h, cfg.dropout)

    def select(self, e: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Indices [B, k] of the attended contexts (k = min(k_attend, Nc)); full scan, deterministic."""
        b, nc = valid.shape
        k = min(self.k_attend, nc)
        if nc <= k:
            return torch.arange(nc, device=valid.device).unsqueeze(0).expand(b, nc)
        score = selection_score(e, self.n_lead)
        score = score.masked_fill(~valid, -torch.inf)
        return torch.sort(score, dim=1, descending=True, stable=True).indices[:, :k]

    def forward(self, s_t, tokens, e, valid):
        """s_t [B,d]; tokens [B,Nc,Ss,d]; e [B,Nc,P]; valid [B,Nc] bool.

        Returns (c' [B,d], idx [B,k], valid_sel [B,k]).  Mask invalid tokens/features before differentiable projections.
        """
        b, nc, ss, d = tokens.shape
        if nc == 0:
            empty_i = torch.zeros(b, 0, dtype=torch.long, device=s_t.device)
            return s_t.new_zeros(b, d), empty_i, torch.zeros(b, 0, dtype=torch.bool, device=s_t.device)
        idx = self.select(e, valid)
        k = idx.shape[1]
        tok = torch.gather(tokens, 1, idx[:, :, None, None].expand(b, k, ss, d))
        e_s = torch.gather(e, 1, idx[:, :, None].expand(b, k, e.shape[-1]))
        v_s = torch.gather(valid, 1, idx)
        e_s = torch.where(v_s.unsqueeze(-1), e_s, torch.zeros_like(e_s))
        # Masking only the attention weights leaves 0 * NaN in LayerNorm backward.
        tok = torch.where(v_s[..., None, None], tok, 0.)
        tok = self.tok_norm(tok) + self.scale_emb
        kv = tok.reshape(b, k * ss, d)
        bias = self.pair_mlp(e_s)                                                   # [B,k,H]
        bias = bias.unsqueeze(2).expand(b, k, ss, self.heads).reshape(b, k * ss, self.heads)
        bias = bias.permute(0, 2, 1).unsqueeze(2)                                   # [B,H,1,k*Ss]
        key_valid = v_s.unsqueeze(-1).expand(b, k, ss).reshape(b, k * ss)
        out = self.mha(s_t.unsqueeze(1), kv, key_valid, bias).squeeze(1)
        return out, idx, v_s
