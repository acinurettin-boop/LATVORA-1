"""Optional, causal-cohort cross-sectional directional ranking loss.

An auxiliary training objective, NOT a replacement for a proper distribution score
and NOT a strategy/PnL claim. Only compare distinct instruments sharing the
*same* as-of timestamp, *same* market calendar and *same* (d, h) query.
Training labels have already been maturity-purged by build_batch. Future
market-wide realised returns are never used as inference features.

The ranking is of predicted REAL log returns (mixture mean * effective scale),
not the expected percentage simple return, whose Jensen term can rank volatility.
No changes to inference, distributional probabilities or released defaults.
"""
from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
import torch
import torch.nn.functional as F

from .gradient_clip import TrainingScaleError


def preserve_rank_pair(permutation, asof, calendar, economic, mature, batch_size, *, partial_pair_usable=None):
    """Repair an epoch-wide zero-pair shuffle with at most one deterministic swap.

    A shuffled epoch with a possible pair already in a batch is returned
    unchanged. The optional callback checks overlapping label support for
    partially mature rows. Older checkpoints retain the calendar-only check.
    """
    if batch_size < 2:
        return permutation
    within = {}
    cohorts = {}
    possible = None
    for position, row in enumerate(permutation):
        if calendar[row] <= 0:
            continue
        cohort = (int(asof[row]), int(calendar[row]))
        asset = economic[row]
        slot = (position // batch_size, cohort)
        if partial_pair_usable is None:
            first = within.setdefault(slot, asset)
            if first != asset:
                return permutation
        else:
            peers = within.setdefault(slot, [])
            for peer in peers:
                if economic[peer] != asset and ((mature[peer] and mature[row]) or partial_pair_usable(peer, row)):
                    return permutation
            peers.append(row)
        if mature[row] and possible is None:
            first_asset, first_pos = cohorts.setdefault(cohort, (asset, position))
            if first_asset != asset:
                possible = first_pos, position
    if possible is None:
        return permutation
    left, right = possible
    peer_slot = left + 1 if left % batch_size < batch_size - 1 else left - 1
    result = permutation.copy()
    result[peer_slot], result[right] = result[right], result[peer_slot]
    return result


def _cohort_pair_indices(a_np: np.ndarray, g_np: np.ndarray,
                         target_sids: Sequence[str],
                         economic_ids: Sequence[str] | None) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted upper-triangle cohort pair indices (ii, jj) with identical (asof, calendar>0) and distinct assets."""
    pos = np.flatnonzero(g_np > 0)
    if pos.size < 2:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    order = pos[np.lexsort((pos, a_np[pos], g_np[pos]))]
    ga, aa = g_np[order], a_np[order]
    splits = np.flatnonzero((ga[1:] != ga[:-1]) | (aa[1:] != aa[:-1])) + 1
    starts = np.concatenate((np.array([0], dtype=np.int64), splits))
    ends = np.concatenate((splits, np.array([order.size], dtype=np.int64)))
    multi = np.flatnonzero((ends - starts) >= 2)
    if multi.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    sid_map: dict[str, int] = {}
    sid_codes = [sid_map.setdefault(s, len(sid_map)) for s in target_sids]
    if economic_ids is None:
        econ_codes = sid_codes
    else:
        econ_map: dict[str, int] = {}
        econ_codes = [econ_map.setdefault(e, len(econ_map)) for e in economic_ids]
    sid_arr = np.asarray(sid_codes, dtype=np.int64)
    econ_arr = np.asarray(econ_codes, dtype=np.int64)
    ii_parts: list[np.ndarray] = []
    jj_parts: list[np.ndarray] = []
    small_i: list[int] = []
    small_j: list[int] = []
    for k in multi:
        s_idx, e_idx = int(starts[k]), int(ends[k])
        grp = order[s_idx:e_idx]
        if e_idx - s_idx == 2:
            i0, j0 = int(grp[0]), int(grp[1])
            if sid_codes[i0] != sid_codes[j0] and econ_codes[i0] != econ_codes[j0]:
                small_i.append(i0)
                small_j.append(j0)
        else:
            iu, ju = np.triu_indices(e_idx - s_idx, k=1)
            ig, jg = grp[iu], grp[ju]
            keep = sid_arr[ig] != sid_arr[jg]
            if economic_ids is not None:
                keep &= (econ_arr[ig] != econ_arr[jg])
            if keep.any():
                ii_parts.append(ig[keep])
                jj_parts.append(jg[keep])
    if small_i:
        ii_parts.append(np.asarray(small_i, dtype=np.int64))
        jj_parts.append(np.asarray(small_j, dtype=np.int64))
    if not ii_parts:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    if len(ii_parts) == 1:
        return ii_parts[0], jj_parts[0]
    return np.concatenate(ii_parts), np.concatenate(jj_parts)


def _rank_coordinates(si, sj):
    peak = torch.maximum(si, sj).detach()
    u, v = si / peak, sj / peak
    norm = torch.sqrt(u.square() + v.square())
    return u / norm, v / norm, peak, norm


class _WideRankProjection(torch.autograd.Function):
    """Project onto the normalized scale vector, differentiating through its tangent."""

    generate_vmap_rule = True

    @staticmethod
    def forward(mi, mj, si, sj):
        x, y, _, _ = _rank_coordinates(si, sj)
        return mi * x - mj * y

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def jvp(ctx, dmi, dmj, dsi, dsj):
        mi, mj, si, sj = ctx.saved_tensors
        x, y, peak, norm = _rank_coordinates(si, sj)
        tangent = (0.5 * mi) * y + (0.5 * mj) * x
        turn = ((dsi / peak) * y - (dsj / peak) * x) / norm
        return (dmi * x - dmj * y) + 2. * (tangent * turn)

    @staticmethod
    def backward(ctx, grad):
        mi, mj, si, sj = ctx.saved_tensors
        x, y, peak, norm = _rank_coordinates(si, sj)
        # The gradient in scale is orthogonal to (si,sj). Halving before
        # addition avoids overflow, even when the unscaled tangent is huge.
        tangent = (0.5 * mi) * y + (0.5 * mj) * x
        dsi = 2. * ((tangent * (y / norm) * grad) / peak)
        dsj = -2. * ((tangent * (x / norm) * grad) / peak)
        return grad * x, -grad * y, dsi, dsj


def cohort_rank_loss(logits: torch.Tensor, mu: torch.Tensor,
                     effective_scale: torch.Tensor, labels: torch.Tensor,
                     valid: torch.Tensor, asof, calendar_codes,
                     target_sids: Sequence[str], *, economic_ids: Sequence[str] | None = None,
                     temperature: float = 1.0, return_tensor_count: bool = False,
                     _check_finite: bool = True, _probs: torch.Tensor | None = None):
    """Return differentiable pairwise logistic rank loss and number of scored pairs.

    The B,Q,K mixture and B,Q effective scale are the *same* outputs used by
    the probabilistic trainer. A pair (i,j) enters the loss for query q only if:
    same target-market calendar and exact as-of, distinct economic assets,
    both label/scale-valid and observed future returns are not tied.
    The normaliser is the quadrature sum of point-in-time effective scales.
    A cohort with no pairs contributes exactly zero loss and no new gradient.
    """
    if not math.isfinite(float(temperature)) or temperature <= 0:
        raise ValueError("temperature must be finite and > 0")
    if logits.ndim != 3 or mu.shape != logits.shape or effective_scale.shape != logits.shape[:2]:
        raise ValueError("expected logits/mu [B,Q,K] and effective_scale [B,Q]")
    b, q, _ = logits.shape
    if labels.shape != (b, q) or valid.shape != (b, q):
        raise ValueError("labels/valid must be [B,Q]")
    a_np = asof.detach().cpu().numpy() if torch.is_tensor(asof) else np.asarray(asof)
    g_np = calendar_codes.detach().cpu().numpy() if torch.is_tensor(calendar_codes) else np.asarray(calendar_codes)
    if a_np.shape != (b,) or g_np.shape != (b,) or len(target_sids) != b:
        raise ValueError("asof, calendar and target_sids must each have B rows")
    if economic_ids is not None and len(economic_ids) != b:
        raise ValueError("economic_ids must have B rows")
    if _check_finite and not bool(torch.isfinite(effective_scale).all()):
        raise TrainingScaleError("effective scales must be finite")
    # A normal-sized market across multiple horizons can exceed the largest
    # FP16 integer before averaging. Tiny but valid scales can also square to
    # zero in FP16. Evaluate the loss in at least FP32, retaining native
    # gradients to each input and the original precision of higher dtypes.
    low = (torch.float16, torch.bfloat16)
    if logits.dtype in low or mu.dtype in low or effective_scale.dtype in low:
        logits, mu, effective_scale = (t.float() if t.dtype in low else t
                                       for t in (logits, mu, effective_scale))
    # The SID list comes from the data layer, not a user-supplied model feature.
    ii_np, jj_np = _cohort_pair_indices(a_np, g_np, target_sids, economic_ids)
    if ii_np.size == 0:
        zero_cnt = torch.zeros((), dtype=torch.int64, device=logits.device) if return_tensor_count else 0
        # An empty reduction is connected to autograd even if unused logits
        # contain structural -inf weights.
        zero = logits[..., :0].sum() + mu[..., :0].sum() + effective_scale[..., :0].sum()
        return zero, zero_cnt
    pair_idx = torch.as_tensor(np.stack((ii_np, jj_np), axis=0), dtype=torch.long, device=logits.device)
    ii_t, jj_t = pair_idx[0], pair_idx[1]
    # A constant model output cannot gain from comparing different volatility alone:
    # we rank the signed mean log return, never E[exp(r)-1].
    cell_valid = valid & (effective_scale > 0) & torch.isfinite(labels)
    # Mask before differentiating through softmax and products. A cached
    # softmax of an invalid row can have NaN derivatives even with zero
    # upstream gradient; calculate this objective's own sanitized weights.
    safe_logits = torch.where(cell_valid.unsqueeze(-1), logits, torch.zeros_like(logits))
    probs = torch.softmax(safe_logits, dim=-1)
    safe_mu = torch.where(cell_valid.unsqueeze(-1) & (logits != -torch.inf), mu, torch.zeros_like(mu))
    mean = (probs * safe_mu).sum(-1)
    s_i, s_j = effective_scale[ii_t], effective_scale[jj_t]
    mi, mj = mean[ii_t], mean[jj_t]
    yi, yj = labels[ii_t], labels[jj_t]
    # Compare labels directly rather than subtracting potentially enormous
    # finite opposite-signed outcomes. Never introduce pairs for tied labels.
    usable = cell_valid[ii_t] & cell_valid[jj_t] & (yi != yj)
    usable_sum = usable.sum()
    zero = logits[..., :0].sum() + mu[..., :0].sum() + effective_scale[..., :0].sum()
    if not return_tensor_count:
        n = int(usable_sum.item())
        if n == 0:
            return zero, 0
    with torch.no_grad():
        nsq = s_i.square() + s_j.square()
        dhat = mi * s_i - mj * s_j
        large = usable & (~torch.isfinite(nsq) | ~torch.isfinite(dhat))
    ordinary = usable & ~large
    # Preserve ordinary arithmetic, including the original denominator floor,
    # but never put a masked overflow into the differentiable graph.
    ai = torch.where(ordinary, s_i, torch.ones_like(s_i))
    aj = torch.where(ordinary, s_j, torch.ones_like(s_j))
    ami = torch.where(ordinary, mi, torch.zeros_like(mi))
    amj = torch.where(ordinary, mj, torch.zeros_like(mj))
    norm_sq = ai.square() + aj.square()
    positive_norm = norm_sq > 0
    denom = torch.sqrt(torch.where(positive_norm, norm_sq, torch.ones_like(norm_sq))).clamp_min(1e-8)
    denom = torch.where(positive_norm, denom, denom.new_full((), 1e-8))
    normal_score = (ami * ai - amj * aj) / denom
    # Use a common positive scale chart when a finite pair's quadrature norm
    # or predicted difference overflows. The chart is a change of units,
    # not a cap on scales or the ranking loss. Detach the chart scale: the
    # ratio is invariant to that scale and its derivatives cancel exactly.
    bi = torch.where(large, s_i, torch.ones_like(s_i))
    bj = torch.where(large, s_j, torch.ones_like(s_j))
    bmi = torch.where(large, mi, torch.zeros_like(mi))
    bmj = torch.where(large, mj, torch.zeros_like(mj))
    scaled_score = _WideRankProjection.apply(bmi, bmj, bi, bj)
    score = torch.where(large, scaled_score, normal_score)
    signed = torch.where(usable, torch.where(yi > yj, 1., -1.), 0.).to(score.dtype)
    per = F.softplus(-signed * (score / float(temperature)))
    masked_sum = torch.where(usable, per, per.new_zeros(())).sum()
    if return_tensor_count:
        loss = torch.where(usable_sum > 0, masked_sum / usable_sum.clamp_min(1).to(per.dtype), zero)
        return loss, usable_sum
    return masked_sum / n, n


def grpo_simpo_direction_loss(score, y, gid, valid, cost: float, *, beta: float = 2.0, margin: float = 0.15,
                              min_group: int = 3, max_adv: float = 4.0, return_active: bool = False):
    """Cost-aware cross-sectional preference loss (``train.w_grpo_dir``), invariant to a common shift of ``y``.

    Within each cohort ``gid`` (as-of, calendar, query) with at least ``min_group`` valid rows: the group-normalised
    advantage A_i = (y_i - mean_G y) / sqrt(var_G y + (c / 2)^2); every ordered pair with y_i - y_j > c (the dead zone
    drops pairs whose difference a trade could not earn) has weight W_ij = clip(|A_i - A_j|, 0, max_adv) and loss
    softplus(-beta (s_i - s_j) + margin). Returns sum W softplus / (sum W + 1e-8) (0 without a qualifying pair).
    ``score`` [B, Q] is the model's net log-odds log P(up) - log P(down); y, gid, valid [B, Q]. ``return_active``:
    also return a 0-d bool tensor, True when at least one pair qualified (no host sync)."""
    keep = valid.reshape(-1) & (gid.reshape(-1) >= 0)
    s, yy, g = score.reshape(-1)[keep], y.reshape(-1)[keep].detach(), gid.reshape(-1)[keep]
    if s.dtype in (torch.float16, torch.bfloat16):
        s = s.float()
    if yy.dtype in (torch.float16, torch.bfloat16):
        yy = yy.float()
    if s.numel() < 2:
        z0 = score.reshape(-1)[:0].sum()
        return (z0, torch.zeros((), dtype=torch.bool, device=score.device)) if return_active else z0
    ng = int(g.max().item()) + 1
    one = torch.ones_like(yy)
    n = torch.zeros(ng, dtype=yy.dtype, device=yy.device).index_add(0, g, one)
    mean = torch.zeros(ng, dtype=yy.dtype, device=yy.device).index_add(0, g, yy) / n.clamp_min(1.0)
    var = torch.zeros(ng, dtype=yy.dtype, device=yy.device).index_add(0, g, (yy - mean[g]) ** 2) / n.clamp_min(1.0)
    variance = var[g] + (0.5 * float(cost)) ** 2
    # A zero-cost flat cohort contributes no qualifying pair. Keep its
    # advantage finite before computing cross-cohort differences.
    adv = (yy - mean[g]) / torch.sqrt(torch.where(variance > 0., variance, 1.))
    same = (g[:, None] == g[None, :]) & (n[g] >= min_group)[:, None]
    w = same & ((yy[:, None] - yy[None, :]) > float(cost))
    wt = torch.where(w, (adv[:, None] - adv[None, :]).abs().clamp(0.0, max_adv), 0.)
    lo = torch.nn.functional.softplus(-beta * (s[:, None] - s[None, :]) + margin)
    out = (wt * lo).sum() / (wt.sum() + 1e-8)
    return (out, wt.sum() > 0) if return_active else out


BETA_PRIOR_BARS = 20.0


def beta_neutral_target(target: torch.Tensor, valid: torch.Tensor, gid: torch.Tensor, hist: torch.Tensor,
                        hist_obs: torch.Tensor, *, prior_bars: float = BETA_PRIOR_BARS, history_member=None) -> torch.Tensor:
    """Beta-neutral ranking target (train.lambdarank_beta_neutral): ``y_i - beta_i * mean_c(y)`` for each valid cell of
    cohort ``c = gid`` [B, Q].  ``beta_i`` regresses row i's past bars ``hist`` [B, L] (observed where ``hist_obs``) on
    the cohort's mean past bars over the bars both observe; it is shrunk towards 1 with ``n / (n + prior_bars)``.  Only
    history before the as-of enters, so the target stays causal; with every beta = 1 the ranks equal those of y.
    Invalid cells keep ``target``.  No gradient."""
    if not math.isfinite(prior_bars) or prior_bars < 0:
        raise ValueError("prior_bars must be finite and nonnegative")
    y = target.detach()
    b, q = y.shape
    rows = torch.arange(b, device=y.device).unsqueeze(-1).expand(b, q).reshape(-1)
    # Negative group IDs exclude duplicate listings. Fit beta on as-of membership,
    # irrespective of which forward labels will subsequently be available.
    g = gid.reshape(-1)
    keep = g >= 0
    out = y.reshape(-1).clone()
    if int(keep.sum()) < 2:
        return out.view(b, q)
    k_idx = keep.nonzero(as_tuple=True)[0]
    gk, rk = g[k_idx], rows[k_idx]
    same = (gk[:, None] == gk[None, :]).to(y.dtype)                          # [K, K]
    hist = torch.as_tensor(hist, device=y.device)
    hist_obs = torch.as_tensor(hist_obs, device=y.device)
    h = hist[rk].detach().to(y.dtype)
    observed = hist_obs[rk].bool() & torch.isfinite(h)
    h = torch.where(observed, h, 0.)
    o = observed.to(y.dtype)
    market = same if history_member is None else same * history_member[rk].to(y.dtype)[None, :]
    cnt = market @ o                                                           # [K, L] cohort members observing each bar
    mbar = (market @ (h * o)) / cnt.clamp_min(1.0)                             # cohort mean past bar
    w = o * (cnt > 1.0).to(y.dtype)
    n = w.sum(-1)
    hm = (h * w).sum(-1) / n.clamp_min(1.0)
    mm = (mbar * w).sum(-1) / n.clamp_min(1.0)
    cov = ((h - hm[:, None]) * (mbar - mm[:, None]) * w).sum(-1)
    var = ((mbar - mm[:, None]) ** 2 * w).sum(-1)
    beta_hat = torch.where(var > 1e-12, cov / var.clamp_min(1e-12), torch.ones_like(var))
    # With no joint history the estimate is the unit beta prior, even if its weight is zero.
    lam = n / (n + float(prior_bars)).clamp_min(1.)
    beta = lam * beta_hat + (1.0 - lam)
    yk = out[k_idx]
    matured = valid.reshape(-1)[k_idx]
    ybar = (same @ torch.where(matured, yk, 0.)) / (same @ matured.to(y.dtype)).clamp_min(1.)
    out[k_idx] = torch.where(matured, yk - beta * ybar, yk)
    return out.view(b, q)


def cohort_lambdarank_ic_loss(score: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, gid: torch.Tensor,
                              *, temperature: float = 1.0, min_cohort: int = 4) -> tuple[torch.Tensor, int]:
    """LambdaRankIC-style pairwise loss (train.w_lambdarank_ic; Lin, Su & Yang 2026): within each cohort ``gid``
    [B, Q] (as-of, calendar, query) of at least ``min_cohort`` valid rows, every ordered pair (i, j) with
    target_i > target_j adds ``w_ij * softplus(-(s_i - s_j) / T)`` with the Spearman swap weight
    ``w_ij = 12 |r_i - r_j| |t_i - t_j| / (n (n^2 - 1))`` (r = current score ranks, t = target ranks, both within the
    cohort, no gradient).  Ranks are invariant to a cohort-common shift of the target, so the loss is market-mean
    neutral; scores are taken as given (pass the z-unit mean for a scale-free ranking).  Returns ``(loss, n_pairs)``;
    0 (with a graph) when no cohort qualifies."""
    s, t = score.reshape(-1), target.reshape(-1)
    # n * (n**2 - 1) already exceeds fp16 range at 41 members.
    if s.dtype in (torch.float16, torch.bfloat16):
        s = s.float()
    if t.dtype in (torch.float16, torch.bfloat16):
        t = t.float()
    g = torch.where(valid.reshape(-1), gid.reshape(-1), torch.full_like(gid.reshape(-1), -1))
    keep = g >= 0
    if int(keep.sum()) < min_cohort:
        return s[:0].sum(), 0
    s, t, g = s[keep], t[keep].detach(), g[keep]
    same = g[:, None] == g[None, :]
    n = same.sum(1).to(s.dtype)                                          # cohort size of each row
    ok = n >= float(min_cohort)
    same = same & ok[:, None] & ok[None, :]
    sd = s.detach()

    def ranks(x):
        less = ((x[None, :] < x[:, None]) & same).sum(1).to(x.dtype)
        tie = ((x[None, :] == x[:, None]) & same).sum(1).to(x.dtype) - 1.0
        return less + 0.5 * tie

    rs, rt = ranks(sd), ranks(t)
    pair = same & (t[:, None] > t[None, :])
    if not bool(pair.any()):
        return s[:0].sum(), 0
    nn_ = n[:, None].clamp_min(2)  # singleton rows have no pairs, but still enter the dense weight matrix
    w = 12.0 * (rs[:, None] - rs[None, :]).abs().clamp_min(1.0) * (rt[:, None] - rt[None, :]).abs() / (
        nn_ * (nn_ * nn_ - 1.0))
    w = w * pair.to(s.dtype)
    lo = F.softplus(-(s[:, None] - s[None, :]) / float(temperature))
    return (w * lo).sum() / w.sum().clamp_min(1e-12), int(pair.sum())
