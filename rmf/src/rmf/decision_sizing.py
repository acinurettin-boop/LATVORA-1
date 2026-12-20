"""Decision sizing (decision_sizing.py) on top of the cost-aware surface (decision.py): Venn-Abers lower-bound gate, risk-adjusted
fractional Kelly, epistemic veto and the cost-amortising horizon choice. Pure functions, opt-in.

- ``venn_abers_gate``: trade only if the LOWER Venn-Abers probability p0 of the cost event exceeds ``p_min`` and the
  interval width p1 - p0 is at most ``max_width`` (a wide interval = the model does not know: abstain).
- ``kelly_fraction``: two-sided and SIGNED: long f = kappa (E[r] - c) / (Var(r) + gamma ES_lo^2) when E[r] - c > 0,
  short f = -kappa (-E[r] - c) / (Var(r) + gamma ES_hi^2) when -E[r] - c > 0, else 0; |f| <= f_max.
- ``size``: the gate of the chosen side (long: Venn-Abers of r > c; short: of r < -c -- ``p0_short`` / ``p1_short``;
  without them the complement bounds (1 - p1, 1 - p0) only at cost 0, where {r < -c} is the complement of {r > c} for
  a continuous r; at cost > 0 the complement would add the dead zone P(|r| <= c) to the short side, so the short gate
  stays closed), the signed Kelly fraction and an epistemic veto (epistemic share of total variance above
  ``max_epistemic_share`` -> 0); ``var`` is the ALEATORIC variance, the epistemic one is added once here.
- ``best_horizon``: the horizon with the largest net Sharpe max((E[r] - c), (-E[r] - c)) / sd over both sides.
"""
from __future__ import annotations

import numpy as np


def venn_abers_gate(p0, p1, *, p_min: float = 0.5, max_width: float = 0.2):
    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    if not np.all((0. <= p0) & (p0 <= p1) & (p1 <= 1.)):
        raise ValueError("Venn-Abers bounds require 0 <= p0 <= p1 <= 1")
    return (p0 > p_min) & ((p1 - p0) <= max_width)


def kelly_fraction(mean, var, cost, es=0.0, *, es_hi=None, kappa: float = 0.25, gamma: float = 1.0,
                   f_max: float = 1.0):
    mean, var, es = (np.asarray(x, dtype=np.float64) for x in (mean, var, es))
    es_hi = es if es_hi is None else np.asarray(es_hi, dtype=np.float64)
    c = np.asarray(cost, dtype=np.float64)
    e_long, e_short = mean - c, -mean - c
    f_long = np.clip(kappa * e_long / np.maximum(var + gamma * es * es, 1e-18), 0.0, f_max)
    f_short = np.clip(kappa * e_short / np.maximum(var + gamma * es_hi * es_hi, 1e-18), 0.0, f_max)
    return np.where(e_long > 0, f_long, np.where(e_short > 0, -f_short, 0.0))


def size(mean, var, cost, p0, p1, *, es=0.0, es_hi=None, p0_short=None, p1_short=None, epistemic_var=0.0,
         p_min: float = 0.5, max_width: float = 0.2, max_epistemic_share: float = 0.5, kappa: float = 0.25,
         gamma: float = 1.0, f_max: float = 1.0) -> dict:
    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    c = np.asarray(cost, dtype=np.float64)
    if (p0_short is None) != (p1_short is None):
        raise ValueError("p0_short and p1_short are given together")
    if p0_short is None:
        # the complement of {r > c} is {r < -c} only at c = 0; at c > 0 the short gate stays closed (p = 0)
        p0s = np.where(c > 0, 0.0, 1.0 - p1)
        p1s = np.where(c > 0, 0.0, 1.0 - p0)
    else:
        p0s, p1s = np.asarray(p0_short, dtype=np.float64), np.asarray(p1_short, dtype=np.float64)
    ep = np.asarray(epistemic_var, dtype=np.float64)
    share = ep / np.maximum(np.asarray(var, dtype=np.float64) + ep, 1e-18)
    veto = share > max_epistemic_share
    f = kelly_fraction(mean, np.asarray(var) + ep, cost, es, es_hi=es_hi, kappa=kappa, gamma=gamma, f_max=f_max)
    gate = np.where(f >= 0, venn_abers_gate(p0, p1, p_min=p_min, max_width=max_width),
                    venn_abers_gate(p0s, p1s, p_min=p_min, max_width=max_width))
    f = np.where(gate & ~veto, f, 0.0)
    return {"fraction": f, "side": np.where(f > 0, "long", np.where(f < 0, "short", "none")), "gate": gate,
            "epistemic_veto": veto, "epistemic_share": share,
            "action": np.where(f != 0, "TRADE", np.where(veto, "ABSTAIN", "HOLD"))}


def best_horizon(horizons, mean, sd, cost, *, return_side: bool = False):
    """mean / sd [..., H] per horizon; returns (index, net Sharpe) of the best horizon over BOTH sides (-1 when none
    is positive); ``return_side``: also the side (+1 long, -1 short, 0 none)."""
    mean, sd = np.asarray(mean, dtype=np.float64), np.asarray(sd, dtype=np.float64)
    c = np.asarray(cost, dtype=np.float64)
    sl = (mean - c) / np.maximum(sd, 1e-18)
    ss = (-mean - c) / np.maximum(sd, 1e-18)
    sh = np.maximum(sl, ss)
    idx = np.argmax(sh, -1)
    best = np.take_along_axis(sh, idx[..., None], -1)[..., 0]
    out_idx = np.where(best > 0, idx, -1)
    if not return_side:
        return out_idx, best
    long_ = np.take_along_axis(sl, idx[..., None], -1)[..., 0] >= np.take_along_axis(ss, idx[..., None], -1)[..., 0]
    return out_idx, best, np.where(best > 0, np.where(long_, 1, -1), 0)


def trade_cost(*, spread: float = 0.0, fee: float = 0.0, slippage: float = 0.0, funding_8h: float = 0.0,
               hold_hours: float = 0.0, round_trip: bool = True) -> float:
    """Return-unit cost c of one trade: half spread + taker fee + slippage per side (x2 round trip) plus the funding
    accrued pro rata over the holding time (8h funding rate * hold_hours / 8, sign-agnostic)."""
    side = 0.5 * spread + fee + slippage
    return (2.0 if round_trip else 1.0) * side + abs(funding_8h) * hold_hours / 8.0
