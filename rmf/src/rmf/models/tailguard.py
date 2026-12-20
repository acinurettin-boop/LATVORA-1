"""Fixed two-scale distribution, selectable by profile or explicit replay.

If X has a finite second moment, law Y = A X with independent positive random
A in {0.95, 2.0} and E[A**2]=1 preserves E[Y**2] and P(Y>0).
It does NOT generally preserve E[Y] or Var(Y) when E[X] != 0.
Every learned parameter, scale_mult, gradient path and original GMM component
is retained. The effective component count is 2K, no learned parameters added.
"""
from __future__ import annotations
import math
import torch

from ._device_math import finite_values, log_sigmoid

CENTRAL_SCALE = 0.95
TAIL_SCALE = 2.0
TAIL_WEIGHT = (1.0 - CENTRAL_SCALE**2) / (TAIL_SCALE**2 - CENTRAL_SCALE**2)


def _active_parameters(logits, mu, sigma):
    """Remove padding before products, squares and logarithms, including in backward."""
    active = logits != -torch.inf
    return torch.where(active, mu, 0.), torch.where(active, sigma, 1.)


def expand_mixture(logits: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor):
    # Remove the arbitrary common offset before adding the two log masses.
    # A large finite offset can otherwise round both constants away and change
    # TAIL_WEIGHT to 1/2, although the original distribution is unchanged.
    logits = torch.log_softmax(logits, dim=-1)
    return (torch.cat((logits + math.log1p(-TAIL_WEIGHT), logits + math.log(TAIL_WEIGHT)), dim=-1),
            torch.cat((CENTRAL_SCALE * mu, TAIL_SCALE * mu), dim=-1),
            torch.cat((CENTRAL_SCALE * sigma, TAIL_SCALE * sigma), dim=-1))

def expand_mixture_np(logits, mu, sigma):
    """Opt-in frozen forecast transform in one common return coordinate.

    This is the exact native Tailguard law, not a fitted calibration. Apply
    once to a raw Gaussian mixture, never to an already expanded artifact
    or a PIT-recalibrated law. Caller retains the original forecast vintage.
    """
    import numpy as np
    from ..adaptive_pool import _law
    from .. import dist as D
    l, m, s = _law(logits, mu, sigma)
    l = D._np_log_softmax(l)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return _law(
            np.concatenate((l + math.log1p(-TAIL_WEIGHT), l + math.log(TAIL_WEIGHT)), axis=1),
            np.concatenate((CENTRAL_SCALE*m, TAIL_SCALE*m), axis=1),
            np.concatenate((CENTRAL_SCALE*s, TAIL_SCALE*s), axis=1))


# --- learned Student-t tail (opt-in: net.tailguard_mode="learned_t") ------------------------------------------------
# A Student-t with nu degrees of freedom is a Gaussian scale mixture with precision tau ~ Gamma(nu/2, rate nu/2).
# The fixed {0.95, 2.0} pair above is replaced by a QUAD-node Gauss-Laguerre rule over that precision law with a
# learned, horizon-conditioned nu = df_floor + softplus(raw). The rule is self-normalised (a proper mixture for every
# nu) and rescaled to E[A**2] = 1, so the variance contract of the fixed Tailguard is kept. raw starts at nu0 = 30
# (near-Gaussian). Optional stick-breaking regime gate (net.tail_regimes = R >= 2; DeRegiME-style): pi_r(x) from R-1
# sigmoid breaks over the head's own summary; zero-initialised residuals move the component logits and nu per regime.
import numpy as np
from torch import nn
import torch.nn.functional as F

QUAD = 6
_X, _W = np.polynomial.laguerre.laggauss(QUAD)


class LearnedTail(nn.Module):
    def __init__(self, k: int, *, df_floor: float = 2.1, nu0: float = 30.0, regimes: int = 0, skew: bool = False,
                 symmetric: bool = True, query_gate: bool = False):
        super().__init__()
        if k % 2 and (skew or (regimes >= 2 and symmetric)):
            raise ValueError("mirrored tail components need even mixture_k")
        self.query_gate = query_gate
        # symmetric=False (asymmetric head): the regime logit residual covers all K components (no tiling)
        self.symmetric = bool(symmetric)
        # skew (tailguard_mode="learned_skew_t"): two-piece scaling of the mirrored halves, up-half * exp(g),
        # down-half * exp(-g), g = tanh(raw) * 0.5 learned per log-horizon (zero start = symmetric). It releases the
        # P(z > 0) = 1/2 contract of the symmetric head on purpose (negative skew of returns).
        self.skew = bool(skew)
        if self.skew:
            self.raw_g = nn.Parameter(torch.zeros(()))
            self.g_h = nn.Parameter(torch.zeros(()))
        self.df_floor = float(df_floor)
        self.raw_nu = nn.Parameter(torch.tensor(math.log(math.expm1(nu0 - df_floor))))
        self.nu_h = nn.Parameter(torch.zeros(()))           # slope on log horizon: nu(d, h)
        self.register_buffer("log_x", torch.tensor(np.log(_X), dtype=torch.float32), persistent=False)
        self.register_buffer("log_w", torch.tensor(np.log(_W), dtype=torch.float32), persistent=False)
        self.regimes = int(regimes)
        if self.regimes >= 2:
            self.gate = nn.Linear(2 * k, self.regimes - 1)
            nn.init.zeros_(self.gate.weight)
            # equal prior mass: break r keeps 1/(R-r) of the remaining stick
            with torch.no_grad():
                self.gate.bias.copy_(torch.tensor([-math.log(self.regimes - r - 1) for r in range(self.regimes - 1)]))
            # half width, tiled: the head is mirror-symmetric (component j+K/2 mirrors j), so P(z > 0) = 1/2 is kept
            self.reg_logit = nn.Parameter(torch.zeros(self.regimes, k // 2 if self.symmetric else k))
            self.reg_nu = nn.Parameter(torch.zeros(self.regimes))
            # Small centred offsets leave the uniform mixture unchanged but
            # let the gate learn even with two equally weighted experts.
            self.reg_scale = nn.Parameter(torch.linspace(-.01, .01, self.regimes) if query_gate
                                          else torch.zeros(self.regimes))

    def regime_probs(self, logits: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        # An absent node must not inject -inf into the (initially zero) linear gate.
        active = logits != -torch.inf
        lw = torch.where(active, torch.log_softmax(logits, -1), 0.)
        safe = torch.where(active, sigma, 1.)
        x = torch.cat((lw.mean(1), torch.log(safe.clamp_min(1e-12)).mean(1)), -1)
        v = torch.sigmoid(self.gate(x))                                            # [B, R-1]
        rest = torch.cumprod(torch.cat((torch.ones_like(v[:, :1]), 1.0 - v), -1), -1)  # [B, R]
        return rest * torch.cat((v, torch.ones_like(v[:, :1])), -1)

    def forward(self, logits, mu, sigma, horizon):
        mu, sigma = _active_parameters(logits, mu, sigma)
        raw = self.raw_nu + self.nu_h * torch.log(horizon.to(logits.dtype).clamp_min(1.0))   # [B, Q]
        pi = None
        if self.regimes >= 2:
            if self.query_gate:
                b, q, k = logits.shape
                probs = self.regime_probs(logits.reshape(-1, 1, k), sigma.reshape(-1, 1, k))
                probs = probs.reshape(b, q, self.regimes)
                pi = probs.mean(1)  # diagnostics only, never used for a prediction
            else:
                pi = self.regime_probs(logits, sigma)
                probs = pi.unsqueeze(1)
            rl = probs @ self.reg_logit.to(logits.dtype)
            logits = logits + (torch.cat((rl, rl), -1) if self.symmetric else rl)
            raw = raw + (probs @ self.reg_nu.to(logits.dtype))
            rs = torch.exp(probs @ self.reg_scale.to(logits.dtype)).unsqueeze(-1)
            mu, sigma = mu * rs, sigma * rs
        if self.skew:
            lh = torch.log(horizon.to(logits.dtype).clamp_min(1.0))
            g = (0.5 * torch.tanh(self.raw_g + self.g_h * lh)).unsqueeze(-1)            # [B, Q, 1]
            half = logits.shape[-1] // 2
            f = torch.cat((torch.exp(g).expand(*g.shape[:-1], half), torch.exp(-g).expand(*g.shape[:-1], half)), -1)
            mu, sigma = mu * f, sigma * f
        nu = (self.df_floor + F.softplus(raw)).clamp(max=1e3)
        a = (0.5 * nu).unsqueeze(-1)                                                   # [B, Q, 1]
        lx, lw = self.log_x.to(logits.dtype), self.log_w.to(logits.dtype)
        lp = torch.log_softmax(lw + (a - 1.0) * lx, -1)                                 # node masses  [B, Q, QUAD]
        log_s = 0.5 * (torch.log(0.5 * nu).unsqueeze(-1) - lx)                          # s = tau**-1/2, tau = 2x/nu
        log_s = log_s - 0.5 * torch.logsumexp(lp + 2.0 * log_s, -1, keepdim=True)       # E[A**2] = 1
        s = torch.exp(log_s)
        logits = torch.log_softmax(logits, -1)
        k, b, q = logits.shape[-1], logits.shape[0], logits.shape[1]
        out_l = (logits.unsqueeze(-2) + lp.unsqueeze(-1)).reshape(b, q, QUAD * k)
        # the scale mixture widens the shape about the mixture MEAN (E[s] < 1 would otherwise shrink the location)
        m_bar = (torch.exp(logits) * mu).sum(-1, keepdim=True)                         # [B, Q, 1]
        out_m = (m_bar.unsqueeze(-2) + (mu - m_bar).unsqueeze(-2) * s.unsqueeze(-1)).reshape(b, q, QUAD * k)
        out_s = (sigma.unsqueeze(-2) * s.unsqueeze(-1)).reshape(b, q, QUAD * k)
        return out_l, out_m, out_s, nu, pi


def apply_conditional_skew(logits: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor, gamma: torch.Tensor):
    """Mean- and variance-preserving half-scaling skew of a mixture (``net.conditional_skew``): about the mixture mean
    m, components right of m are scaled by exp(+gamma) and left of it by exp(-gamma) (location and scale), then the
    result is re-centred on m and rescaled to the original variance. K is unchanged (no 6K node expansion), the
    closed-form NLL / CRPS / p_up stay exact. gamma [B, Q] < 0 fattens the left (crash) tail, > 0 the right.
    At gamma = 0 the mixture is returned unchanged up to float rounding of the re-centring."""
    mu, sigma = _active_parameters(logits, mu, sigma)
    w = torch.softmax(logits, -1)
    m = (w * mu).sum(-1, keepdim=True)
    c = mu - m
    # smooth half-sign tanh(c / (0.25 sigma)): differentiable at c = 0 and continuous when a component crosses the mean
    # (sign(c) dropped to 0 there and jumped between -1 and +1)
    s = torch.exp(gamma.unsqueeze(-1) * torch.tanh(c / (0.25 * sigma + 1e-6)))
    mt, st = c * s, sigma * s
    mh = mt - (w * mt).sum(-1, keepdim=True)
    v0 = (w * (sigma * sigma + c * c)).sum(-1, keepdim=True)
    v1 = (w * (st * st + mh * mh)).sum(-1, keepdim=True)
    r = torch.sqrt(v0 / v1.clamp_min(1e-30))
    return m + mh * r, st * r


class ConditionalSkew(nn.Module):
    """gamma(r, h) = bound * tanh(gain (w . [r, log h] + b)), zero-initialised: gamma = 0 at step 0. ``gain`` is the
    effective learning-rate multiplier of this small zero-start readout under Adam (whose step is ~lr per parameter
    whatever the gradient size): at gain 1 gamma moves ~0.35 lr per step and stays near 0 for a few hundred steps."""

    GAIN = 8.0

    def __init__(self, n_in: int, bound: float = 0.35):
        super().__init__()
        self.lin = nn.Linear(n_in + 1, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.delay_w = nn.Parameter(torch.zeros(1))      # 1.26.0: log1p(delay) term (zero-init; absent in 1.25.x)
        self.bound = float(bound)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        state_dict.setdefault(prefix + "delay_w", torch.zeros(1))     # a 1.25.x skew has no delay term
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, r: torch.Tensor, horizon: torch.Tensor, delay: torch.Tensor | None = None) -> torch.Tensor:
        lh = torch.log(horizon.to(r.dtype).clamp_min(1.0)).unsqueeze(-1)          # [B, Q, 1]
        x = torch.cat([r.unsqueeze(1).expand(-1, lh.shape[1], -1), lh], -1)
        a = self.lin(x).squeeze(-1)
        if delay is not None:
            a = a + self.delay_w.to(a.dtype) * torch.log1p(delay.to(a.dtype).clamp_min(0.0))
        return self.bound * torch.tanh(self.GAIN * a)



class _GateWeight(nn.Linear):
    """The crash gate applies its bias at a different gain, outside this projection."""
    separate_bias = True

    def forward(self, x):
        return F.linear(x, self.weight)


# Frozen artifact interpretation. A missing spec is always V1, even if a later
# training recipe changes its defaults. The state projection gain is a separate
# per-model field (net.crash_tail_gate_gain).
# (readout gain, maximum mass, initial mass, regime version, drawdown bars)
CRASH_V1 = (8.0, 0.2, 0.002, 2, 48)
# Opt-in (net.crash_tail_spec): a 0.05 % calm-period start mass, so calm rows pay less NLL for the crash component
# until the state gate learns to open it (NOT measured as a default).
CRASH_V2 = (8.0, 0.2, 0.0005, 2, 48)
CRASH_SPECS = (CRASH_V1, CRASH_V2)


class CrashTail(nn.Module):
    """State-conditioned lower-tail (crash) component (``net.crash_tail``).

    Diagnosis: the issued laws' realised lower-tail frequency follows the market regime (bear years 1.4-2.6x the
    nominal rate at 1-10 %, bull years 0.45-0.65x), the extreme events cluster in a few market days, and no static or
    outcome-fed recalibration fixes it. The component adds ONE extra Gaussian to the
    final mixture, left of the mixture mean, whose mass depends on the causal state at issue time:

        pi(x) = PI_MAX * sigmoid(W_GAIN w . f + GAIN b),   f = [regime_vector v2 (6), 48-bar drawdown / sqrt(48), log h, log1p d]
        location m_bar - delta(h),  delta = softplus(a_d + s_d log h);  scale sigma_c(h) = exp(a_s + s_s log h)

    w, s_d, s_s start at 0 and b at logit(PI0 / PI_MAX), so the start is the parent mixture plus a 0.2 % left
    component. The caller re-normalises the result to unit variance (head_scale="unit"), so the scale contract and
    ``scale_mult`` semantics are kept; P(z > 0) is released on purpose (left tail only)."""

    GAIN, PI_MAX, PI0 = CRASH_V1[:3]
    N_IN = 9
    W_GAIN = 8.0   # default step multiplier of the gate's state weights (net.crash_tail_gate_gain; stored in the artifact
                   # config: changing it changes what a trained gate means, so it is never a code constant only)

    def __init__(self, w_gain: float | None = None, *, conditional: bool = False, spec=CRASH_V1, market_in: int = 0):
        super().__init__()
        spec = tuple(spec)
        known = next((s for s in CRASH_SPECS if s == spec), None)
        if known is None:
            raise ValueError("unknown crash_tail_spec")
        # Numeric JSON readers may decode the two integer fields as floats.
        self.GAIN, self.PI_MAX, self.PI0, self.regime_version, self.drawdown_bars = known
        self.w_gain = float(self.W_GAIN if w_gain is None else w_gain)
        self.lin = _GateWeight(self.N_IN, 1)
        # Two bounded state offsets with no new random draw. Horizon effects remain separate.
        self.state_weight = nn.Parameter(torch.zeros(2, self.N_IN - 2)) if conditional else None
        # net.crash_tail_market (REL, opt-in): market-wide stress from the peer statistics (xs_stat columns) opens the
        # gate for every asset at once; zero start, so the initial law is the parameter-free one.
        self.market_weight = nn.Parameter(torch.zeros(int(market_in))) if market_in else None
        nn.init.zeros_(self.lin.weight)
        with torch.no_grad():
            self.lin.bias.fill_(math.log(self.PI0 / (self.PI_MAX - self.PI0)) / self.GAIN)
        self.a_d = nn.Parameter(torch.tensor(math.log(math.expm1(2.0)) / self.GAIN))   # delta = 2 at the start
        self.s_d = nn.Parameter(torch.zeros(()))
        self.a_s = nn.Parameter(torch.tensor(math.log(1.5) / self.GAIN))               # sigma_c = 1.5 at the start
        self.s_s = nn.Parameter(torch.zeros(()))

    @staticmethod
    def drawdown(x0: torch.Tensor, mask: torch.Tensor, n: int = 48, *, include_origin=True) -> torch.Tensor:
        """Last-bar drawdown of the cumulated observed standardised returns over the last ``n`` bars, / sqrt(n)."""
        m = mask[:, -n:].to(x0.dtype)
        c = torch.cumsum(finite_values(x0[:, -n:]) * m, 1)
        # The level immediately before the first observed return is a
        # possible high-water mark too (in particular for an opening drop).
        peak = c.amax(1)
        if include_origin:
            peak = peak.clamp_min(0.)
        return ((c[:, -1] - peak) / math.sqrt(n)).clamp(-10.0, 0.0)

    def features(self, r2: torch.Tensor, dd: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        q = queries.shape[1]
        lh = torch.log(queries[..., 1].to(r2.dtype).clamp_min(1.0)).unsqueeze(-1)
        ld = torch.log1p(queries[..., 0].to(r2.dtype).clamp_min(0.0)).unsqueeze(-1)
        st = torch.cat([r2, dd.unsqueeze(-1)], -1).unsqueeze(1).expand(-1, q, -1)
        return torch.cat([st, lh, ld], -1)                                    # [B, Q, 9]

    def forward(self, logits, mu, sigma, r2, dd, queries, market=None):
        mu, sigma = _active_parameters(logits, mu, sigma)
        f = self.features(r2.to(mu.dtype), dd.to(mu.dtype), queries)
        logit = self.w_gain * self.lin(f) + self.GAIN * self.lin.bias
        if self.market_weight is not None and market is not None:
            stress = torch.tanh(finite_values(market.to(mu.dtype))) @ self.market_weight
            logit = logit + self.w_gain * stress[:, None, None]
        pi = self.PI_MAX * torch.sigmoid(logit).squeeze(-1)                    # [B, Q]
        lh = f[..., 7]
        lw = torch.log_softmax(logits, -1)
        m_bar = (torch.exp(lw) * mu).sum(-1)
        depth = self.GAIN * (self.a_d + self.s_d * lh)
        spread = self.GAIN * (self.a_s + self.s_s * lh)
        if self.state_weight is not None:
            # At most one unit of softplus input and a factor of two on tail scale.
            offsets = F.linear(torch.tanh(f[..., :-2]), self.state_weight)
            depth = depth + torch.tanh(self.GAIN * offsets[..., 0])
            spread = spread + math.log(2.) * torch.tanh(self.GAIN * offsets[..., 1])
        delta = F.softplus(depth)
        sc = torch.exp(spread)
        # Preserve the usual arithmetic, but keep log probabilities differentiable
        # even when the sigmoid rounds to zero. Both branches must be safe in backward.
        tiny = torch.finfo(pi.dtype).tiny
        log_pi = torch.where(pi >= tiny, pi.clamp_min(tiny).log(),
                             math.log(self.PI_MAX) + log_sigmoid(logit.squeeze(-1)))
        out_l = torch.cat([lw + torch.log1p(-pi).unsqueeze(-1), log_pi.unsqueeze(-1)], -1)
        out_m = torch.cat([mu, (m_bar - delta).unsqueeze(-1)], -1)
        out_s = torch.cat([sigma, sc.unsqueeze(-1)], -1)
        return out_l, out_m, out_s, pi
