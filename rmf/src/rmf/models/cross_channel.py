"""LATVORA cross channel (L11; subsumes the L7 lead-lag summary).

The latent-set fusion (family B/D body) lets the target read *pooled encoder states* of the context.  That path has no
explicit notion of "which context bar is aligned with which target bar", so two kinds of cross information are hard for it
to isolate from noise:

* lead-lag on the anchor grid: ``z_j[i - l]`` predicts ``z_t[i]``;
* FRESH information: context bars that closed after the target's last visible bar (``fresh_*`` batch keys, sampler
  section 8) -- they overlap the target's *next*, not yet published bar.

This module turns the pair arrays into a permutation-invariant, inventory-size-free summary.  Per valid context ``j``:

    rho0_j              corr(z_j[i], z_t[i])            (shrunk by n/(n+net.pair_shrinkage); 0 if n < net.pair_min_obs)
    rho_l,j             corr(z_j[i - l], z_t[i])        l in net.lead_lags (context leads by l target bars), same rule
    zc_j,m              the context's value at anchor Lp - m, m = 1..max(lead_lags) (0 if unobserved)
    fz_j                fresh_z / sqrt(max(fresh_n, 1)), clamped;  has_j = fresh_n > 0;  fr_j = sqrt(fresh_sq / max(fresh_n, 1))

Outputs:
* ``delta_h [B,d]``: residual on the fused state (last layer zero-initialised -> exact 0 at init);
* ``loc_shift [B,Q]``: bilinear location skip ``sum_s a_s(query, q_t) * signal_s`` (zero-initialised -> exact 0 at init);
* ``scale_feats [B, N_SCALE_FEATS]``: raw shock summaries fed to the family-D scale branch (exact 0 when no valid context;
  zero-init neutrality relies on the downstream scale branch projection).

``net.head_shape="pooled"`` (L19): ``delta_h`` has no consumer, so the learned DeepSets branch is not built and
``forward`` returns ``None`` for ``delta_h``.

Nothing here depends on N, on the order of the contexts or on instrument identity.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:  # pragma: no cover
    from .net import NetConfig

from .context_attention import _shrunk_corr
from .fourier import basis_settings, query_basis, query_basis_dim
from .latent_set import masked_softmax

DEN_EPS = 1e-6
FRESH_CLAMP = 10.0           # same bound as feature.clip_ret (a definition of the token range, not an experiment setting)
N_SCALE_FEATS = 4            # |fz| mean, fresh rms mean, |zc_1| mean, fraction of contexts with fresh bars
N_SHOCK = 6                  # the four above + mean rho0 + mean |rho0|

AggMode = Literal["legacy", "mass_floor", "r2_weighted"]


def _validate_lead_lags(lead_lags: Sequence[int], lp: int | None = None) -> tuple[int, ...]:
    lags = tuple(int(l) for l in lead_lags)
    if not lags:
        raise ValueError("lead_lags must be non-empty")
    if len(set(lags)) != len(lags):
        raise ValueError(f"lead_lags must not contain duplicates: {lags}")
    if any(l < 1 for l in lags):
        raise ValueError(f"lead_lags {lags} must satisfy l >= 1")
    if lp is not None and any(l >= lp for l in lags):
        raise ValueError(f"lead_lags {lags} must satisfy 1 <= l < Lp={lp}")
    return lags


def lead_pairs(lead_lags: Sequence[int]) -> list[tuple[int, int]]:
    """(l, m) pairs with 1 <= m <= l: lead ``l`` applied to the context value ``m`` anchors back."""
    lags = _validate_lead_lags(lead_lags)
    return [(l, m) for l in lags for m in range(1, l + 1)]


def n_token_features(lead_lags: Sequence[int]) -> int:
    lags = _validate_lead_lags(lead_lags)
    n_l = len(lags)
    m_max = max(lags)
    #       rho0 + rho_l + zc_m + fz, has, fr, |fz| + rho0*fz + rho_l*fz + rho_l*zc_m + overlap, ctx_dt, ctx_bar, log1p(n)
    return 1 + n_l + m_max + 4 + 1 + n_l + len(lead_pairs(lags)) + 4


def n_summary_features(lead_lags: Sequence[int]) -> int:
    lags = _validate_lead_lags(lead_lags)
    return 1 + len(lags) + len(lead_pairs(lags)) + N_SHOCK


def _corr(a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, shrinkage: float, min_obs: int) -> torch.Tensor:
    """Pearson correlation over the last axis restricted to w in {0,1}, shrunk by n/(n+shrinkage); 0 if n < min_obs."""
    return _shrunk_corr(a, b, w, shrinkage, min_obs=max(int(min_obs), 2))


def _ratio(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    return torch.where(den > DEN_EPS, num / den.clamp_min(DEN_EPS), torch.zeros_like(num))


def cross_tokens(
    batch: Mapping[str, torch.Tensor],
    valid: torch.Tensor,
    lead_lags: Sequence[int],
    shrinkage: float,
    min_obs: int,
    *,
    tokens: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Pure function of the batch: ``(tokens [B,Nc,T], summary [B,S])``; invalid contexts contribute nothing."""
    tok, summary, _ = _cross_tokens(batch, valid, lead_lags, shrinkage, min_obs, tokens=tokens)
    return tok, summary


@torch.no_grad()
def _cross_tokens(
    batch: Mapping[str, torch.Tensor],
    valid: torch.Tensor,
    lead_lags: Sequence[int],
    shrinkage: float,
    min_obs: int,
    *,
    tokens: bool,
    loc_mass_floor: bool = False,
    agg_mode: AggMode | None = None,
    mass_tau: float = 0.1,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    pair_z, pair_obs = batch["pair_z"], batch["pair_obs"]
    b, nc, lp = pair_z.shape
    lags = _validate_lead_lags(lead_lags, lp=lp)

    # Always compute statistics in float32 to prevent FP16/BF16 cancellation and DEN_EPS overflow.
    # Statistics in the input precision (float64 stays float64); half precision is upcast to float32.
    stat_dtype = pair_z.dtype if pair_z.dtype in (torch.float32, torch.float64) else torch.float32
    device = pair_z.device
    zero = torch.zeros((), dtype=stat_dtype, device=device)

    valid_bool = valid.to(torch.bool)
    vf = valid_bool.to(stat_dtype)
    obs = pair_obs.to(torch.bool) & valid_bool.unsqueeze(-1)
    zj = torch.where(obs, pair_z.to(stat_dtype), zero)
    oj = obs.to(stat_dtype)

    tgt_obs = batch["tgt_pair_obs"].to(torch.bool)
    zt = torch.where(tgt_obs, batch["tgt_pair_z"].to(stat_dtype), zero).unsqueeze(1)
    ot = tgt_obs.to(stat_dtype).unsqueeze(1)

    w0 = oj * ot
    rho0 = _corr(zj, zt.expand_as(zj), w0, shrinkage, min_obs)
    rho_l = [
        _corr(zj[..., : lp - l], zt[..., l:].expand(b, nc, lp - l), oj[..., : lp - l] * ot[..., l:], shrinkage, min_obs)
        for l in lags
    ]
    m_max = max(lags)
    zc = [zj[..., lp - m] for m in range(1, m_max + 1)]
    oc = [oj[..., lp - m] for m in range(1, m_max + 1)]

    if "fresh_n" in batch:
        fn = torch.where(valid_bool, batch["fresh_n"].to(stat_dtype), zero).clamp_min(0.0)
        has_fresh = valid_bool & (fn > 0.0)
        has = has_fresh.to(stat_dtype)
        den_n = fn.clamp_min(1.0)
        fz = (torch.where(has_fresh, batch["fresh_z"].to(stat_dtype), zero) / torch.sqrt(den_n)).clamp(
            -FRESH_CLAMP, FRESH_CLAMP
        )
        fr = torch.sqrt(
            (torch.where(has_fresh, batch["fresh_sq"].to(stat_dtype), zero) / den_n).clamp_min(0.0)
        ).clamp(max=FRESH_CLAMP)
    else:
        fn = torch.zeros(b, nc, dtype=stat_dtype, device=device)
        has = torch.zeros(b, nc, dtype=stat_dtype, device=device)
        fz = torch.zeros(b, nc, dtype=stat_dtype, device=device)
        fr = torch.zeros(b, nc, dtype=stat_dtype, device=device)

    # Pre-index (lag_idx, m_idx) once instead of repeated lags.index(l).
    pair_indices = [(idx, m - 1) for idx, l in enumerate(lags) for m in range(1, l + 1)]

    if tokens:
        prods = [rho_l[li] * zc[mi] for li, mi in pair_indices]
        cols = (
            [rho0]
            + rho_l
            + zc
            + [fz, has, fr, fz.abs(), rho0 * fz]
            + [r * fz for r in rho_l]
            + prods
            + [
                w0.sum(-1) / float(lp),
                batch["ctx_dt"].to(stat_dtype),
                batch["ctx_bar"].to(stat_dtype),
                torch.log1p(fn),
            ]
        )
        tok = torch.stack(cols, dim=-1)
        tok = torch.where(valid_bool.unsqueeze(-1), tok, torch.zeros_like(tok))
    else:
        tok = None

    n_valid = vf.sum(1)
    n_has = has.sum(1)
    r_list = [rho0, *rho_l] + [rho_l[li] for li, _ in pair_indices]
    z_list = [fz] * (1 + len(lags)) + [zc[mi] for _, mi in pair_indices]
    m_list = [has] * (1 + len(lags)) + [oc[mi] for _, mi in pair_indices]

    r_all = torch.stack(r_list, dim=-1)
    z_all = torch.stack(z_list, dim=-1)
    m_all = torch.stack(m_list, dim=-1)

    num_all = (r_all * z_all).sum(1)
    mass_all = (r_all.abs() * m_all).sum(1)
    lead_summ = _ratio(num_all, mass_all)

    mode: AggMode = agg_mode if agg_mode is not None else ("mass_floor" if loc_mass_floor else "legacy")
    if mode == "legacy":
        loc = None
    elif mode == "mass_floor":
        # Preserve legacy tokens/summaries; retain sub-unit correlation magnitude in the signed location signal.
        loc = num_all / mass_all.clamp_min(1.0)
    elif mode == "r2_weighted":
        # Precision-like weighting: w_j = rho_j^2, prediction = rho_j * z_j -> sum(rho^3 * z) / (sum(rho^2 * m) + tau).
        r2 = r_all * r_all
        loc = (r2 * r_all * z_all).sum(1) / ((r2 * m_all).sum(1) + max(float(mass_tau), DEN_EPS))
    else:
        raise ValueError(f"Unknown agg_mode: {mode!r}")

    shock_num = torch.stack(
        [fz.abs().sum(1), fr.sum(1), zc[0].abs().sum(1), n_has, (rho0 * vf).sum(1), (rho0.abs() * vf).sum(1)],
        dim=-1,
    )
    shock_den = torch.stack([n_has, n_has, oc[0].sum(1), n_valid, n_valid, n_valid], dim=-1)
    shock_summ = _ratio(shock_num, shock_den)
    return tok, torch.cat([lead_summ, shock_summ], dim=-1), loc


class CrossChannel(nn.Module):
    def __init__(self, cfg: "NetConfig"):
        super().__init__()
        d, dx = int(cfg.d_model), int(cfg.cross_dim)
        self.lead_lags = _validate_lead_lags(cfg.lead_lags)
        self.shrinkage = float(cfg.pair_shrinkage)
        self.min_obs = int(cfg.pair_min_obs)

        self.loc_mass_floor = bool(getattr(cfg, "cross_loc_mass_floor", False))
        self.agg_mode: AggMode = (getattr(cfg, "cross_agg_mode", "")
                                  or ("mass_floor" if self.loc_mass_floor else "legacy"))
        if self.agg_mode not in ("legacy", "mass_floor", "r2_weighted"):
            raise ValueError(f"Invalid cross_agg_mode: {self.agg_mode!r}")
        self.mass_tau = float(getattr(cfg, "cross_mass_tau", 0.1))

        self.loc_bound = float(getattr(cfg, "cross_loc_bound", 0.0))
        if self.loc_bound < 0.0:
            raise ValueError(f"cross_loc_bound must be >= 0, got {self.loc_bound}")

        self.n_tok = n_token_features(self.lead_lags)
        self.n_sum = n_summary_features(self.lead_lags)
        self.dx = dx

        # Optional architectural upgrades (all False/1 by default for 100% checkpoint compatibility).
        self.token_norm = bool(getattr(cfg, "cross_token_norm", False))
        self.separate_key = bool(getattr(cfg, "cross_separate_key", False))
        self.n_heads = int(getattr(cfg, "cross_n_heads", 1))
        if self.n_heads < 1 or dx % self.n_heads != 0:
            raise ValueError(f"cross_n_heads={self.n_heads} must be >= 1 and divide cross_dim={dx}")
        self.head_dim = dx // self.n_heads

        # L19: with the pooled head nothing reads the fused state, so DeepSets is not built.
        self.state_residual = cfg.head_shape == "conditional"
        if self.state_residual:
            if self.token_norm:
                self.tok_norm = nn.LayerNorm(self.n_tok)
                self.q_norm = nn.LayerNorm(d)
            self.phi1 = nn.Linear(self.n_tok, dx)
            self.phi2 = nn.Linear(dx, dx)
            self.query = nn.Linear(d, dx)
            if self.separate_key:
                self.key = nn.Linear(dx, dx)
                self.k_norm = nn.LayerNorm(self.head_dim)
                self.qh_norm = nn.LayerNorm(self.head_dim)
            self.out1 = nn.Linear(d + 2 * dx + self.n_sum + cfg.n_q, d)
            self.out2 = nn.Linear(d, d)
            nn.init.zeros_(self.out2.weight)
            nn.init.zeros_(self.out2.bias)
            self.drop = nn.Dropout(cfg.dropout)

        self.n_lead = 1 + len(self.lead_lags) + len(lead_pairs(self.lead_lags))
        self.query_basis = cfg.query_basis                 # L18: query columns of the location skip
        self.basis = basis_settings(cfg)                   # net.termstruct_halflives / net.query_fourier
        self.qb_dim = query_basis_dim(self.query_basis, *self.basis)
        self.n_q = int(cfg.n_q)
        self.loc = nn.Linear(self.qb_dim + self.n_q, self.n_lead)
        nn.init.zeros_(self.loc.weight)
        nn.init.zeros_(self.loc.bias)

    def zero_init_layers(self):
        return [self.out2, self.loc] if self.state_residual else [self.loc]

    def forward(
        self,
        s_t: torch.Tensor | None,
        batch: Mapping[str, torch.Tensor],
        valid: torch.Tensor,
        q_t: torch.Tensor,
        *,
        q_psi: torch.Tensor | None = None,
    ):
        """s_t [B,d]; valid [B,Nc] bool; q_t [B,S].

        Returns ``(delta_h [B,d] | None, loc_shift [B,Q], scale_feats [B,N_SCALE_FEATS], diag)``.
        """
        tokens, summ, signed_lead = _cross_tokens(
            batch,
            valid,
            self.lead_lags,
            self.shrinkage,
            self.min_obs,
            tokens=self.state_residual,
            loc_mass_floor=self.loc_mass_floor,
            agg_mode=self.agg_mode,
            mass_tau=self.mass_tau,
        )
        ref = s_t if self.state_residual else q_t
        if ref is None:
            raise ValueError("s_t must be provided when head_shape == 'conditional'")

        summ = summ.to(ref.dtype)
        b = summ.shape[0]
        valid_bool = valid.to(torch.bool)
        vf = valid_bool.to(ref.dtype)
        n_valid = vf.sum(1)
        any_valid = (n_valid > 0).to(ref.dtype).unsqueeze(-1)

        if not self.state_residual:
            delta = None
        else:
            tokens = tokens.to(s_t.dtype)
            nc = tokens.shape[1]
            if nc == 0:
                mean = att = s_t.new_zeros(b, self.dx)
            else:
                tok_in = self.tok_norm(tokens) if self.token_norm else tokens
                e = self.phi2(F.silu(self.phi1(tok_in))) * vf.unsqueeze(-1)  # [B, Nc, dx]
                mean = e.sum(1) / n_valid.clamp_min(1.0).unsqueeze(-1)

                q_in = self.q_norm(s_t) if self.token_norm else s_t
                q_vec = self.query(q_in)                                      # [B, dx]
                k_vec = self.key(e) if self.separate_key else e               # [B, Nc, dx]

                if self.n_heads == 1 and not self.separate_key:
                    scores = torch.einsum("bd,bnd->bn", q_vec, k_vec) / math.sqrt(self.dx)
                    w = masked_softmax(scores, valid_bool)
                    att = torch.einsum("bn,bnd->bd", w, e)
                else:
                    h, hd = self.n_heads, self.head_dim
                    qh = q_vec.view(b, h, hd)
                    kh = k_vec.view(b, nc, h, hd)
                    vh = e.view(b, nc, h, hd)
                    if self.separate_key:
                        qh = self.qh_norm(qh)
                        kh = self.k_norm(kh)
                    scores = torch.einsum("bhd,bnhd->bhn", qh, kh) / math.sqrt(hd)
                    # Flatten heads into batch dim so masked_softmax stays 2D-compatible.
                    w = masked_softmax(
                        scores.reshape(b * h, nc),
                        valid_bool.unsqueeze(1).expand(b, h, nc).reshape(b * h, nc),
                    ).view(b, h, nc)
                    att = torch.einsum("bhn,bnhd->bhd", w, vh).reshape(b, self.dx)

            z = torch.cat([s_t, mean, att, summ, q_t.to(s_t.dtype)], dim=-1)
            delta = self.out2(self.drop(F.silu(self.out1(z)))) * any_valid

        n_lead = self.n_lead
        qb = query_basis(batch["queries"], self.query_basis, *self.basis) if q_psi is None else q_psi
        loc_features = summ[:, :n_lead] if signed_lead is None else signed_lead.to(ref.dtype)
        # Materialise the [B, Q, D_qb + n_q] features: this reduction order is the trained one (bit-identity goldens).
        nq = qb.shape[1]
        qf = torch.cat([qb, q_t.unsqueeze(1).expand(b, nq, q_t.shape[-1])], dim=-1)
        loc_shift = (self.loc(qf) * loc_features.unsqueeze(1)).sum(-1)                         # summ == 0 without context
        if self.loc_bound > 0.0:
            loc_shift = self.loc_bound * torch.tanh(loc_shift / self.loc_bound)

        scale_feats = summ[:, n_lead : n_lead + N_SCALE_FEATS] * any_valid
        diag = {
            "cross_fresh_signal": summ[:, 0].detach(),
            "cross_frac_fresh": summ[:, n_lead + 3].detach(),
            "cross_mean_abs_rho0": summ[:, n_lead + 5].detach(),
            "cross_loc_shift_abs": loc_shift.detach().abs().mean(-1),
        }
        return delta, loc_shift, scale_feats, diag