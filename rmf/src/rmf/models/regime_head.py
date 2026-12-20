"""Regime-conditioned head modulation and cohort (cross-sectional) fusion for the pooled head (opt-in NetConfig
``regime_head`` / ``cohort_fusion``; zero-initialised: switching them on leaves the mixture unchanged at step 0).

Causal regime vector r [B, 6] from the target's own input window only (return channel ``tgt_x[..., 0]`` with its
mask, nothing after the as-of): log vol term slope (sd of the last ``fast`` vs ``slow`` bars), jump share
(RV - BV) / RV (Barndorff-Nielsen & Shephard), trend strength |mean| / sd, log sd level, and the window mean / sd
that an instance normalisation would remove (re-injected as context, not discarded).

``RegimeHead``: FiLM on a small regime embedding (gamma(r) * h + beta(r)) -> soft regime experts (calm / transition
/ crisis gate) -> bounded per-component log-sigma and location shifts:
    sigma_k <- sigma_k * exp(b * tanh(ds_k)),   mu_k <- mu_k + b_mu * tanh(dm_k).
``CohortFusion``: rows of the batch with the same as-of form a cross-section; each cohort runs the inducing-point set
block (``adapt_layers.InducingSetFusion``, O(N M)) over the rows' regime embeddings, then a zero-init readout adds
the same bounded shifts. Rows without an ``asof`` key fall back to their own (singleton) cohort.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ._device_math import finite_values

from ..adapt_layers import FiLM, InducingSetFusion, RegimeExperts

N_REGIME = 6


def regime_vector(x0: torch.Tensor, mask: torch.Tensor, fast: int = 6, slow: int = 48, *,
                  version: int = 1) -> torch.Tensor:
    """``version=1``: the stored-artifact vector (calendar-slot windows). ``version=2`` (``net.regime_vector_version``):
    windows of the last ``fast`` / ``slow`` OBSERVED bars, demeaned RV / bipower with the unbiased n / n_pair factor,
    signed components: [log(sd_f / sd_s), jump share, mean_f / sd_s, mean_s / sd_s, (RV- - RV+) / RV,
    tanh(x_last / sd_f)]."""
    # FP16 loses both variance epsilons. Accumulate in float32 and keep
    # the reciprocal SD representable when gradients return to a flat input.
    dtype = x0.dtype
    eps = 1e-12
    if dtype == torch.float16:
        eps = torch.finfo(dtype).tiny ** 2
        x0 = x0.float()
    if int(version) == 2:
        return _regime_vector_v2(x0, mask, fast, slow, eps=eps).to(dtype)
    m = mask.to(x0.dtype)
    x = finite_values(x0) * m

    def tail_sd(n):
        xs, ms = x[:, -n:], m[:, -n:]
        cnt = ms.sum(1).clamp_min(1.0)
        mean = xs.sum(1) / cnt
        return torch.sqrt(((xs - mean[:, None]) ** 2 * ms).sum(1) / cnt + eps), mean

    sd_f, _ = tail_sd(fast)
    sd_s, mean_s = tail_sd(slow)
    ms_ = m[:, -slow:]
    rv = (x[:, -slow:] ** 2).sum(1)
    a = x[:, -slow:].abs()
    pair = ms_[:, 1:] * ms_[:, :-1]                    # only consecutive OBSERVED bars form a bipower pair
    n_obs, n_pair = ms_.sum(1), pair.sum(1)
    bv = (torch.pi / 2) * (a[:, 1:] * a[:, :-1] * pair).sum(1) * (n_obs - 1).clamp_min(1.0) / n_pair.clamp_min(1.0)
    jump = torch.where(n_pair > 0, ((rv - bv) / rv.clamp_min(eps)).clamp(0.0, 1.0), torch.zeros_like(rv))
    r = torch.stack([torch.log(sd_f / sd_s), jump, mean_s.abs() / sd_s, torch.log(sd_s), mean_s, sd_s], -1)
    return finite_values(r).clamp(-20.0, 20.0).to(dtype)


def _regime_vector_v2(x0, mask, fast, slow, *, eps=1e-12):
    m = mask.to(x0.dtype)
    x = finite_values(x0) * m
    back = torch.flip(torch.cumsum(torch.flip(m, [1]), 1), [1])         # observed bars at or after each slot

    def win(n):
        w = m * (back <= n).to(m.dtype)                                      # the last n observed bars
        cnt = w.sum(1)
        mean = (x * w).sum(1) / cnt.clamp_min(1.0)
        e = (x - mean[:, None]) * w
        sd = torch.sqrt((e * e).sum(1) / cnt.clamp_min(1.0) + eps)
        return w, cnt, mean, e, sd

    _, cf, mean_f, _, sd_f = win(fast)
    ws, cs, mean_s, e, sd_s = win(slow)
    ok_s, ok_f = cs >= 2, cf >= 2
    rv = (e * e).sum(1)
    pair = ws[:, 1:] * ws[:, :-1]
    n_pair = pair.sum(1)
    bv = (torch.pi / 2) * cs / n_pair.clamp_min(1.0) * (e[:, 1:].abs() * e[:, :-1].abs() * pair).sum(1)
    jump = torch.where(ok_s & (n_pair > 0), ((rv - bv) / (rv + 1e-8)).clamp(0.0, 1.0), torch.zeros_like(rv))
    rv_dn, rv_up = (e.clamp(max=0.0) ** 2).sum(1), (e.clamp(min=0.0) ** 2).sum(1)
    semi = torch.where(ok_s, (rv_dn - rv_up) / (rv + 1e-8), torch.zeros_like(rv))
    last = (x * m * (back == 1).to(m.dtype)).sum(1)                          # the last observed bar
    z = torch.zeros_like(rv)
    r = torch.stack([torch.where(ok_s & ok_f, torch.log(sd_f / sd_s), z),
                     jump,
                     torch.where(ok_s & ok_f, mean_f / sd_s, z),
                     torch.where(ok_s, mean_s / sd_s, z),
                     semi,
                     torch.where(ok_f, torch.tanh(last / sd_f), z)], -1)
    return finite_values(r).clamp(-20.0, 20.0)


class RegimeHead(nn.Module):
    def __init__(self, k: int, width: int = 16, n_experts: int = 3, bound: float = 0.5, loc_bound: float = 0.1,
                 seed: int = 20261205, *, vector_version: int = 1, directional_mix: float = 0.0,
                 loc_split: bool = False):
        super().__init__()
        # net.regime_directional_mix (RADIAN-style): a dedicated direction readout s_dir = tanh(s) * softplus(a)
        # of the regime embedding blended into the location: (1 - mix) dm + mix s_dir; s starts at 0 (zero weight / bias)
        self.dir_mix = float(directional_mix)
        g = torch.Generator().manual_seed(int(seed))       # private stream (Net passes one derived from the run seed)
        self.inp = nn.Linear(N_REGIME, width)
        with torch.no_grad():
            self.inp.weight.copy_(torch.randn(width, N_REGIME, generator=g) / N_REGIME ** 0.5)
            self.inp.bias.zero_()
        self.norm = nn.LayerNorm(N_REGIME)
        self.film = FiLM(N_REGIME, width)
        self.gate = nn.Linear(width, n_experts)
        # random gate, zero experts: the output is still exactly 0 at step 0, but the rows' gate probabilities differ,
        # so the experts receive different gradients and the gate learns from step 2 (a zero gate AND zero experts
        # give grad_gate = 0 and identical expert gradients forever -- one collapsed linear layer)
        with torch.no_grad():
            self.gate.weight.copy_(torch.randn(n_experts, width, generator=g) / width ** 0.5)
        nn.init.zeros_(self.gate.bias)
        self.experts = RegimeExperts(width, 2 * k, n_experts)
        for e in self.experts.experts:
            nn.init.zeros_(e.weight)
            nn.init.zeros_(e.bias)
        self.k, self.bound, self.loc_bound = k, float(bound), float(loc_bound)
        self.vector_version = int(vector_version)
        if self.dir_mix > 0.0:
            self.dir_lin = nn.Linear(width, 2)
            nn.init.zeros_(self.dir_lin.weight)
            nn.init.zeros_(self.dir_lin.bias)
        # net.regime_loc_split: the location shift comes from its own zero-initialised experts, which the
        # trainer puts in the location learning-rate group; the shared experts keep their shape (and RNG use) and
        # supply only the scale half. The new experts are drawn in a forked RNG, so every other weight is unchanged.
        self.loc_split = bool(loc_split)
        if self.loc_split:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(int(seed) ^ 0x10C5)
                self.loc_experts = RegimeExperts(width, k, n_experts)
            for e in self.loc_experts.experts:
                nn.init.zeros_(e.weight)
                nn.init.zeros_(e.bias)

    def embed(self, r):
        rn = self.norm(r)
        return self.film(torch.tanh(self.inp(rn)), rn)

    def forward(self, r, mu, sigma, extra=None):
        h = self.embed(r)
        if extra is not None:
            h = h + extra
        pi = torch.softmax(self.gate(h), -1)
        d = self.experts(h, pi)                                          # [B, 2K]
        ds, dm = d[..., : self.k], d[..., self.k:]
        if self.loc_split:
            dm = self.loc_experts(h, pi)
        if self.dir_mix > 0.0:
            sa = self.dir_lin(h)
            s_dir = torch.tanh(sa[..., :1]) * F.softplus(sa[..., 1:])                 # [B, 1], 0 at start
            dm = (1.0 - self.dir_mix) * dm + self.dir_mix * s_dir
        if sigma.shape[-1] != self.k:            # expanded (tailguard) mixture: one common shift per row
            ds, dm = ds.mean(-1, keepdim=True), dm.mean(-1, keepdim=True)
        while ds.dim() < sigma.dim():
            ds, dm = ds.unsqueeze(-2), dm.unsqueeze(-2)
        return mu + self.loc_bound * torch.tanh(dm), sigma * torch.exp(self.bound * torch.tanh(ds)), pi


class CohortFusion(nn.Module):
    """Per-row cross-section from the row's OWN peer context (``ctx_x`` [B, N, T, C] / ``ctx_mask`` [B, N, T]): the
    target's regime embedding and each present peer's (same causal ``regime_vector``) form a set that runs the
    inducing-point block; the target slot's change is the output. Independent of which other targets share the
    minibatch (``api.predict`` targets / ``target_chunk``)."""

    def __init__(self, width: int = 16, n_inducing: int = 8):
        super().__init__()
        self.isf = InducingSetFusion(width, n_inducing, heads=2)

    def forward(self, h_tgt, h_ctx=None, ctx_present=None):
        if h_ctx is None or h_ctx.shape[1] == 0:
            return torch.zeros_like(h_tgt)
        x = torch.cat([h_tgt.unsqueeze(1), h_ctx], 1)                        # [B, 1 + N, d]
        mask = torch.cat([torch.ones_like(ctx_present[:, :1]), ctx_present], 1).bool()
        out = self.isf(x, mask)[:, 0] - h_tgt
        has = ctx_present.bool().any(1, keepdim=True)                         # no valid peer: no cross-section
        return torch.where(has, out, torch.zeros_like(out))


def _directml_center(logits, m, s, active):
    """Resolve exact and flat median cases without double sort or boolean indexing.

    The small mixture head permits counting equal logits directly. When the
    two sides have identical mass multisets, solve by matching log tails
    rather than subtracting a CDF rounded to one half.
    """
    left = -torch.where(active, -m, -torch.inf).amax(-1, keepdim=True)
    right = torch.where(active, m, -torch.inf).amax(-1, keepdim=True)
    centre = torch.where(left == right, left, torch.nan)
    # Find a split with equal counts on either side of a gap in component locations.
    n = active.float().sum(-1, keepdim=True)
    below = ((m.unsqueeze(-2) <= m.unsqueeze(-1)) & active.unsqueeze(-2)).float().sum(-1)
    lower = active & (2 * below <= n)
    upper = active & ~lower
    equal = logits.unsqueeze(-2) == logits.unsqueeze(-1)
    balance = (equal.float() * (lower.float() - upper.float()).unsqueeze(-2)).sum(-1)
    split = (balance == 0.).all(-1, keepdim=True) & (left != right)
    if not bool(split.any()):
        return centre
    a = torch.where(lower, m, -torch.inf).amax(-1, keepdim=True)
    b = -torch.where(upper, -m, -torch.inf).amax(-1, keepdim=True)
    if m.shape[-1] == 2:
        sa = torch.where(lower, s, 0.).sum(-1, keepdim=True)
        sb = torch.where(upper, s, 0.).sum(-1, keepdim=True)
        return torch.where(split, (a * sb + b * sa) / (sa + sb), centre)
    # At both edges the difference of the tails must bracket zero.
    def difference(x):
        z = torch.where(lower, m - x, x - m) / s
        t = (-z).clamp_min(8.)
        u = t.reciprocal().square()
        log_tail = -.5 * t.square() - t.log() - .5 * math.log(2 * math.pi) + torch.log1p(
            u * (-1 + u * (3 + u * (-15 + 105 * u))))
        p = logits + torch.where(z < -8., log_tail, (.5 * torch.erfc(-z / math.sqrt(2))).log())
        peak = p.amax(-1, keepdim=True)
        return ((p - peak).exp() * (upper.float() - lower.float())).sum(-1, keepdim=True)
    split = split & (difference(a) <= 0) & (difference(b) >= 0)
    for _ in range(32):
        x = .5 * a + .5 * b
        diff = difference(x)
        a, b = torch.where(diff <= 0, x, a), torch.where(diff >= 0, x, b)
    return torch.where(split, .5 * a + .5 * b, centre)


def gmm_quantiles(logits, mu, sigma, tau, iters: int = 48):
    """Mixture quantiles at levels tau [L]: [..., K] -> [..., L]. Bisection (no graph) finds q0; one implicit-function
    step q = q0 - (F(q0) - tau) / f(q0) (f detached) carries dq/dtheta = -dF/dtheta / f to the mixture parameters."""
    from ..dist import mixture_weights
    from ..tailrisk import _active_gmm, _cdf_pdf
    active, w, mu, sigma = _active_gmm(logits, mu, sigma)
    # Read all branch flags together to avoid repeated accelerator syncs.
    median, lower_tail, upper_tail = torch.stack(
        ((tau == .5).any(), (tau < .001).any(), (tau > .999).any())).tolist()
    q0 = _bisect(active, w, mu, sigma, tau, iters, tail=lower_tail or upper_tail)
    exact = None
    if median:
        from ..dist import _analytic_normal_median
        with torch.no_grad():
            if logits.device.type == "privateuseone":
                center = _directml_center(logits, mu, sigma, active)
            else:
                center = _analytic_normal_median(logits.double(), mu.double(), sigma.double(), active).unsqueeze(-1)
            exact = (tau == .5) & torch.isfinite(center)
            q0 = torch.where(exact, center.to(q0), q0)
    # Keep the per-quantile softmax backward before summing over levels.
    shape = (*q0.shape, logits.shape[-1])
    lg, m, s = (t.unsqueeze(-2).expand(shape) for t in (logits, mu, sigma))
    F, f = _cdf_pdf(mixture_weights(lg), m, s, q0)
    level = tau.to(F.dtype)
    residual = F - level
    if upper_tail:
        survival, _ = _cdf_pdf(mixture_weights(lg), -m, s, -q0)
        residual = torch.where(level > .999, (1. - level) - survival, residual)
    # An absolute density floor changes location/scale derivatives when
    # the return unit changes. Keep the cap only for a flat median gap.
    denom = f.detach().clamp_min(torch.finfo(f.dtype).tiny)
    if exact is not None:
        residual = torch.where(exact, F - F.detach(), residual)
        # Between well-separated modes f(q) underflows. The implicit location and width
        # gradients are density responsibilities and z times those responsibilities.
        # Compute the ratios in log space, retaining the bounded logit gradient.
        low = exact & (f.detach() < 1e-6)
        if torch.is_grad_enabled() and bool(low.any()):
            # DirectML does not implement ragged indexing or FP64 kernels.
            dense = logits.device.type == "privateuseone"
            idx = ... if dense else low
            dtype = torch.float32 if dense else torch.float64
            ml, sl, ll, ql = m[idx], s[idx], lg[idx], q0[idx]
            with torch.no_grad():
                z = (ql.to(dtype).unsqueeze(-1) - ml.to(dtype)) / sl.to(dtype)
                log_d = ll.to(dtype) - sl.to(dtype).log() - .5*z.square()
                rho = finite_values(log_d.softmax(-1))
                dz = torch.where(rho > 0., z*rho, 0.)
            at_center = _cdf_pdf(mixture_weights(ll), ml.detach(), sl.detach(), ql)[0]
            dm = ml - ml.detach()
            ds = sl - sl.detach()
            shift = (rho.to(dm)*dm + dz.to(ds)*ds).sum(-1)
            result = q0 - residual / denom
            corrected = ql + shift - (at_center - at_center.detach()) / denom[idx].clamp_min(1e-6)
            if dense:
                return torch.where(low, corrected, result)
            result[low] = corrected
            return result
    return q0 - residual / denom


def _bisect(active, w, mu, sigma, tau, iters, *, tail):
    from ..tailrisk import _bounds, _Phi
    with torch.no_grad():
        w = w.unsqueeze(-2)
        m, s = mu.unsqueeze(-2), sigma.unsqueeze(-2)
        t = tau.to(mu.dtype)
        # ndtr loses the lower tail to cancellation in float32.
        upper = t > .999
        lo, hi = _bounds(active, mu, sigma, radius=40. if tail else 12.)
        lo = lo.unsqueeze(-1).expand(*lo.shape, len(t))
        hi = hi.unsqueeze(-1).expand(*hi.shape, len(t))
        for _ in range(iters):
            mid = 0.5 * lo + 0.5 * hi
            z = (mid.unsqueeze(-1) - m) / s
            if tail:
                prob = (w * _Phi(torch.where(upper.unsqueeze(-1), -z, z))).sum(-1)
                below = torch.where(upper, prob > 1. - t, prob < t)
            else:
                below = (w * torch.special.ndtr(z)).sum(-1) < t
            lo = torch.where(below, mid, lo)
            hi = torch.where(below, hi, mid)
        return 0.5 * lo + 0.5 * hi


class SplineQuantileLayer(nn.Module):
    """Coherent spline quantile layer on top of the mixture (opt-in ``net.sqf_knots`` = L): body knots at
    tau = linspace(0.02, 0.98, L) start at the mixture's own quantiles (detached) and are reshaped by bounded,
    zero-initialised, regime-conditioned increments (monotone by construction); GPD tails (xi in [0, 0.35]) beyond.
    Trained by ``train.w_sqf`` with the exact O(L) body CRPS + tail quadrature (``fast_crps.sqf_gpd_crps``)."""

    def __init__(self, n_knots: int = 17, detach_base: bool = True):
        super().__init__()
        # detach_base=False (net.sqf_detach_base=false): the base quantiles keep the implicit-function
        # gradient of gmm_quantiles, so train.w_sqf also trains the mixture (logits, mu, sigma)
        self.detach_base = bool(detach_base)
        tau = torch.linspace(0.02, 0.98, n_knots, dtype=torch.float32)
        # A one-ulp error here can put the median in a different mixture mode.
        if n_knots % 2:
            tau[n_knots // 2] = .5
        self.register_buffer("tau", tau, persistent=False)
        self.lin = nn.Linear(N_REGIME, n_knots + 2)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.norm = nn.LayerNorm(N_REGIME)

    def forward(self, r, logits, mu, sigma):
        # detached (as documented): the layer reshapes the mixture's quantiles, its CRPS does not train the mixture
        base = gmm_quantiles(logits, mu, sigma, self.tau)                   # [B, Q, L]
        if self.detach_base:
            base = base.detach()
        raw = self.lin(self.norm(r))                                          # [B, L+2]
        while raw.dim() < base.dim():
            raw = raw.unsqueeze(-2)
        L = base.shape[-1]
        inc = torch.diff(base, dim=-1).clamp_min(1e-6) * torch.exp(0.5 * torch.tanh(raw[..., 1:L]))
        q0 = base[..., :1] + 0.25 * (base[..., -1:] - base[..., :1]) * torch.tanh(raw[..., :1]) / 4
        q = torch.cat([q0, q0 + torch.cumsum(inc, -1)], -1)
        xi = 0.35 * torch.sigmoid(raw[..., L:L + 2] - 2.0)
        return q, xi


class ExternalBranch(nn.Module):
    """Zero-initialised external-signal branch (net.external_families): [B, 3C] (value, mask, log staleness) ->
    bounded per-row location / log-scale shifts; a missing ``ext`` batch key or mask 0 gives exactly no change."""

    def __init__(self, n_in: int, width: int = 16, bound: float = 0.3, loc_bound: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(n_in, width)
        self.out = nn.Linear(width, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.bound, self.loc_bound = float(bound), float(loc_bound)

    def forward(self, ext, mu, sigma, *, return_live=False):
        values, mask, age = ext.to(mu.dtype).chunk(3, dim=-1)
        live = mask > 0
        clean = torch.cat([torch.where(live, v, 0.) for v in (values, mask, age)], dim=-1)
        v = torch.asinh(finite_values(clean))
        d = self.out(torch.tanh(self.inp(v)))
        has = live.any(-1, keepdim=True).to(mu.dtype)
        d = d * has                                              # no observed channel -> exactly no shift
        ds, dm = d[..., :1], d[..., 1:]
        while ds.dim() < sigma.dim():
            ds, dm = ds.unsqueeze(-2), dm.unsqueeze(-2)
        offset = self.loc_bound * torch.tanh(dm)
        log_scale = self.bound * torch.tanh(ds)
        result = mu + offset, sigma * torch.exp(log_scale)
        if not return_live:
            return result
        # Only a missing observation or a structurally zero readout bypasses
        # normalization. A trained projection can cancel exactly in float32
        # but not float64. A trial REL loading can also swallow a small offset.
        from ..adapt_layers import projected_weight
        # LoRA/DoRA can be live even on a row with zero hidden activation.
        # Use the same weight that will be exported by the adapter merge.
        with torch.no_grad():
            weight = self.out.weight
            if self.out._forward_hooks:
                if weight.device.type in ("cpu", "cuda"):
                    # The export matmul uses the parameter precision, even during AMP.
                    with torch.autocast(weight.device.type, enabled=False):
                        weight = projected_weight(self.out)
                else:
                    weight = projected_weight(self.out)
            enabled = (weight != 0).any() | (self.out.bias != 0).any()
        # Only a non-adapter hook can supply an extra output. A cancelled
        # LoRA projection may still show roundoff in the two separate matmuls.
        if any(not getattr(hook, "_lora", False) for hook in self.out._forward_hooks.values()):
            enabled = enabled | (d != 0).any(-1)
        active = live.any(-1) & enabled
        while active.dim() < mu.dim() - 1:
            active = active.unsqueeze(-1)
        return (*result, active.expand(mu.shape[:-1]))
