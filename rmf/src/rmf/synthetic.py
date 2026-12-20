"""Synthetic bar panels with known ground truth (lead-lag / null / regime).

Stream 0 is the *leader*; streams 1.. are *followers*.  All streams share the time grid
``close_t = t0 + (t+1) * bar_seconds`` (bar ``t`` closes at index ``t``), have GARCH(1,1)-like volatility,
proper OHLC around the close, positive volume and ``available_at = bar_close``.

``leadlag``: follower innovations  z_f[t] = strength * z_leader[t - lag_bars] + sqrt(1 - strength^2) * e_f[t].
             With labels at delay ``d`` and horizon ``h = 1`` the label at anchor ``k`` depends on the leader's
             innovation at ``k + d + 1 - lag_bars``: it is predictable from leader bars <= k iff lag_bars >= d + 1.
``null``:    independent streams (same marginals, no cross links).
``regime``:  the lead-lag link is only active while a persistent Markov regime is "on"; the "on" regime also has
             higher volatility.  ``truth["regime"]`` holds the per-grid-bar regime.

Missing bars (``missing_fraction``) are removed from the table (market closed: no carry, no fill) but the
latent grid index of every stream is unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ids import stream_id

T0_NS = 1_420_070_400 * 1_000_000_000  # 2015-01-01T00:00:00Z


def make_synthetic_bars(
    kind: str,
    n_streams: int,
    n_bars: int,
    bar_seconds: float,
    seed: int,
    lag_bars: int = 2,
    strength: float = 0.6,
    missing_fraction: float = 0.0,
    *,
    prefix: str = "SYN",
    t0_ns: int = T0_NS,
) -> tuple[pd.DataFrame, dict]:
    if kind not in ("leadlag", "null", "regime"):
        raise ValueError(f"unknown synthetic kind {kind!r}")
    if n_streams < 1 or n_bars < 4 or lag_bars < 0:
        raise ValueError("need n_streams >= 1, n_bars >= 4, lag_bars >= 0")
    if not (0.0 <= strength < 1.0):
        raise ValueError("strength must be in [0, 1)")
    if not (0.0 <= missing_fraction < 1.0):
        raise ValueError("missing_fraction must be in [0, 1)")
    rng = np.random.default_rng(seed)
    S, T = n_streams, n_bars
    bar_ns = int(round(bar_seconds * 1e9))

    # ---- regime (only used for kind == "regime")
    regime = None
    if kind == "regime":
        regime = np.zeros(T, dtype=bool)
        state = bool(rng.random() < 0.5)
        switch = rng.random(T) < (1.0 / 200.0)
        for t in range(T):
            if switch[t]:
                state = not state
            regime[t] = state

    # ---- innovations with the lead-lag link
    e = rng.standard_normal((S, T))
    z = e.copy()
    if kind in ("leadlag", "regime") and S > 1 and strength > 0.0:
        link = np.full(T, strength) if regime is None else np.where(regime, strength, 0.0)
        lead = e[0]
        for f in range(1, S):
            lagged = np.zeros(T)
            lagged[lag_bars:] = lead[: T - lag_bars]
            # strength of the link at the time of the *follower* bar
            z[f] = link * lagged + np.sqrt(1.0 - link**2) * e[f]

    # ---- GARCH(1,1)-like volatility (unit-variance normalised), vectorised across streams
    alpha, beta = 0.08, 0.90
    sigma_u = 0.01 * np.sqrt(bar_seconds / 86400.0) * (1.0 + 0.25 * rng.random(S))
    mult = np.ones(T) if regime is None else np.where(regime, 1.8, 1.0)
    hvar = np.ones(S)
    sig = np.empty((S, T))
    for t in range(T):
        sig[:, t] = sigma_u * mult[t] * np.sqrt(hvar)
        hvar = (1.0 - alpha - beta) + (alpha * z[:, t] ** 2 + beta) * hvar
    r = sig * z
    logp = np.log(100.0 * (1.0 + np.arange(S)))[:, None] + np.cumsum(r, axis=1)
    close = np.exp(logp)
    prev_close = np.concatenate([(100.0 * (1.0 + np.arange(S)))[:, None], close[:, :-1]], axis=1)

    # ---- OHLC around the close, volume
    open_ = prev_close * np.exp(0.1 * sig * rng.standard_normal((S, T)))
    hi = np.maximum(open_, close) * np.exp(np.abs(rng.standard_normal((S, T))) * 0.3 * sig)
    lo = np.minimum(open_, close) * np.exp(-np.abs(rng.standard_normal((S, T))) * 0.3 * sig)
    volume = 1.0e6 * np.exp(0.3 * rng.standard_normal((S, T)) + 0.5 * np.abs(z))

    close_t = t0_ns + (np.arange(T, dtype=np.int64) + 1) * bar_ns
    frames = []
    ids = [f"{prefix}{i:02d}" for i in range(S)]
    for i in range(S):
        keep = np.ones(T, dtype=bool)
        if missing_fraction > 0.0:
            keep = rng.random(T) >= missing_fraction
            keep[0] = True
        n = int(keep.sum())
        frames.append(
            pd.DataFrame(
                {
                    "instrument_id": np.full(n, ids[i], dtype=object),
                    "bar_seconds": np.full(n, float(bar_seconds)),
                    "bar_open": close_t[keep] - bar_ns,
                    "bar_close": close_t[keep],
                    "available_at": close_t[keep].copy(),
                    "received_at": close_t[keep].copy(),
                    "revision_id": np.zeros(n, dtype=np.int32),
                    "open": open_[i, keep],
                    "high": hi[i, keep],
                    "low": lo[i, keep],
                    "close": close[i, keep],
                    "volume": volume[i, keep],
                }
            )
        )
    bars = pd.concat(frames, ignore_index=True)

    records = [
        {
            "instrument_id": ids[i],
            "economic_id": ids[i],
            "asset_class": "equity" if i % 2 == 0 else "crypto",
            "quote_currency": "USD",
            "venue": "SYN",
            "calendar_id": "24x7",
            "volume_kind": "base",
            "price_adjustment": "none",
            "roll_policy": None,
            "effective_from_ns": int(t0_ns),
            "effective_to_ns": None,
            "available_at_ns": int(t0_ns),
            "revision_id": 0,
        }
        for i in range(S)
    ]
    sids = [stream_id(i, bar_seconds) for i in ids]
    truth = {
        "kind": kind,
        "lag_bars": int(lag_bars),
        "strength": float(strength) if kind != "null" else 0.0,
        "leader": sids[0],
        "followers": sids[1:],
        "sids": sids,
        "bar_seconds": float(bar_seconds),
        "n_bars": int(T),
        "t0_ns": int(t0_ns),
        "regime": regime,
        "seed": int(seed),
        "missing_fraction": float(missing_fraction),
    }
    instruments = {"instruments": records, "truth": truth}
    bars.attrs["truth"] = truth
    return bars, instruments


# =====================================================================================================================
# Asynchronous common-factor market with a known conditional distribution
# =====================================================================================================================
def make_async_bars(
    n_streams: int,
    n_bars: int,
    bar_seconds: float,
    seed: int,
    *,
    beta: tuple[float, float] = (0.5, 0.8),
    factor_vol: bool = False,
    link: bool = True,
    prefix: str = "ASY",
    t0_ns: int = T0_NS,
) -> tuple[pd.DataFrame, dict]:
    """Two venues with different closing times sharing one continuously arriving common factor.

    Time runs in HALF bars ``m = 0, 1, ...``; the factor increment of half ``m`` is ``f_m ~ N(0, v_m / 2)``.
    Venue A (even streams) bar ``t`` covers halves ``(2t, 2t+1)`` and closes at ``t0 + (t+1) * bar``; venue B (odd streams)
    bar ``t`` covers halves ``(2t+1, 2t+2)`` and closes half a bar later.  Stream ``i``:

        r_i,t = sigma_i * (beta_i * (f_a + f_{a+1}) + sqrt(1 - beta_i^2) * e_i,t ),      e ~ N(0, 1)

    Consequences (the reason this panel exists):
    * at an as-of equal to a stream's OWN close nothing overlaps its next bar: no cross predictability of the mean;
    * at an event-time as-of (the other venue closed after the target's last bar) the other venue's fresh bar shares one
      half with the target's NEXT bar: the label ``(d=0, h)`` is predictable from fresh context returns, ``d >= 1`` is not;
    * ``factor_vol=True``: ``log v_m`` is a persistent AR(1) (common volatility regime), so the cross-section of absolute
      returns carries scale information beyond the target's own history (no closed-form oracle in that variant).

    ``link=False`` gives the matched null panel (same marginals, ``beta = 0``).  With ``factor_vol=False`` the panel is
    jointly Gaussian with constant volatility and :func:`async_oracle` gives the exact conditional law of every label.
    """
    if n_streams < 2 or n_bars < 8:
        raise ValueError("need n_streams >= 2 and n_bars >= 8")
    rng = np.random.default_rng(seed)
    S, T = n_streams, n_bars
    bar_ns = int(round(bar_seconds * 1e9))
    half_ns = bar_ns // 2
    M = 2 * T + 2
    if factor_vol:
        lv = np.zeros(M)
        phi, eta = 0.985, 0.18
        x = 0.0
        shocks = rng.standard_normal(M)
        for m in range(M):
            x = phi * x + eta * shocks[m]
            lv[m] = x
        v = np.exp(lv - lv.var() / 2.0)
        v = v / v.mean()
    else:
        v = np.ones(M)
    f = rng.standard_normal(M) * np.sqrt(v / 2.0)
    group = np.arange(S) % 2                                       # 0 = venue A, 1 = venue B
    b = rng.uniform(beta[0], beta[1], size=S) if link else np.zeros(S)
    sigma = 0.01 * np.sqrt(bar_seconds / 86400.0) * (1.0 + 0.25 * rng.random(S))
    e = rng.standard_normal((S, T))
    t_idx = np.arange(T)
    z = np.empty((S, T))
    for i in range(S):
        a = 2 * t_idx + group[i]
        z[i] = b[i] * (f[a] + f[a + 1]) + np.sqrt(1.0 - b[i] ** 2) * e[i]
    r = sigma[:, None] * z
    p0 = 100.0 * (1.0 + np.arange(S))
    close = np.exp(np.log(p0)[:, None] + np.cumsum(r, axis=1))
    prev_close = np.concatenate([p0[:, None], close[:, :-1]], axis=1)
    sig = np.broadcast_to(sigma[:, None], (S, T))
    open_ = prev_close * np.exp(0.1 * sig * rng.standard_normal((S, T)))
    hi = np.maximum(open_, close) * np.exp(np.abs(rng.standard_normal((S, T))) * 0.3 * sig)
    lo = np.minimum(open_, close) * np.exp(-np.abs(rng.standard_normal((S, T))) * 0.3 * sig)
    volume = 1.0e6 * np.exp(0.3 * rng.standard_normal((S, T)) + 0.5 * np.abs(z))

    ids = [f"{prefix}{i:02d}" for i in range(S)]
    frames = []
    for i in range(S):
        ct = t0_ns + (t_idx.astype(np.int64) + 1) * bar_ns + int(group[i]) * half_ns
        frames.append(pd.DataFrame({
            "instrument_id": np.full(T, ids[i], dtype=object), "bar_seconds": np.full(T, float(bar_seconds)),
            "bar_open": ct - bar_ns, "bar_close": ct, "available_at": ct.copy(), "received_at": ct.copy(),
            "revision_id": np.zeros(T, dtype=np.int32), "open": open_[i], "high": hi[i], "low": lo[i],
            "close": close[i], "volume": volume[i]}))
    bars = pd.concat(frames, ignore_index=True)
    records = [{"instrument_id": ids[i], "economic_id": ids[i], "asset_class": "equity" if group[i] == 0 else "crypto",
                "quote_currency": "USD", "venue": "SYN-A" if group[i] == 0 else "SYN-B", "calendar_id": "24x7",
                "volume_kind": "base", "price_adjustment": "none", "roll_policy": None,
                "effective_from_ns": int(t0_ns), "effective_to_ns": None, "available_at_ns": int(t0_ns), "revision_id": 0}
               for i in range(S)]
    sids = [stream_id(i, bar_seconds) for i in ids]
    truth = {"kind": "async", "sids": sids, "group": group.tolist(), "beta": b.tolist(), "sigma": sigma.tolist(),
             "bar_seconds": float(bar_seconds), "n_bars": int(T), "t0_ns": int(t0_ns), "seed": int(seed),
             "factor_vol": bool(factor_vol), "link": bool(link), "z": z, "half_ns": int(half_ns)}
    bars.attrs["truth"] = truth
    return bars, {"instruments": records, "truth": truth}


def async_oracle(truth: dict, target: int, k: int, asof_ns: int, d: int, h: int, *, window: int = 12,
                 contexts: list[int] | None = None) -> tuple[float, float]:
    """Exact conditional law of the label of :func:`make_async_bars` (``factor_vol=False``) given every bar visible at ``asof``.

    Returns ``(mean, std)`` of ``y = log C[k+d+h] - log C[k+d]`` of stream index ``target`` (its bar index ``k`` = last bar
    visible at ``asof``), conditional on the standardized returns of the last ``window`` visible bars of the target and of
    ``contexts`` (default: every other stream).  Linear-Gaussian algebra on the half-bar factor increments; the truncation
    error decays geometrically with ``window``.  ``contexts=[]`` gives the self-only oracle."""
    if truth.get("factor_vol"):
        raise ValueError("async_oracle needs the constant-volatility panel (factor_vol=False)")
    group, beta, sigma, z = truth["group"], truth["beta"], truth["sigma"], truth["z"]
    bar_ns, half_ns, t0 = int(round(truth["bar_seconds"] * 1e9)), int(truth["half_ns"]), int(truth["t0_ns"])
    S, T = z.shape
    ctx = [j for j in range(S) if j != target] if contexts is None else [int(j) for j in contexts]

    def n_visible(j: int) -> int:                         # bars of stream j with close <= asof
        return int(min(max((asof_ns - t0 - group[j] * half_ns) // bar_ns, 0), T))

    if n_visible(target) - 1 != k:
        raise ValueError("k is not the target's last bar visible at asof")
    obs = []                                              # (stream, bar)
    for j in [target] + ctx:
        nv = n_visible(j)
        obs.extend((j, s) for s in range(max(nv - window, 0), nv))
    lab = list(range(k + d + 1, k + d + h + 1))           # label bars of the target
    if lab[-1] >= T:
        raise ValueError("label beyond the panel")
    halves = sorted({2 * s + group[j] + u for j, s in obs for u in (0, 1)} | {2 * s + group[target] + u for s in lab for u in (0, 1)})
    hi = {m: n for n, m in enumerate(halves)}
    A = np.zeros((len(obs), len(halves)))
    for n, (j, s) in enumerate(obs):
        A[n, hi[2 * s + group[j]]] = A[n, hi[2 * s + group[j] + 1]] = beta[j]
    c = np.zeros(len(halves))
    for s in lab:
        c[hi[2 * s + group[target]]] += beta[target]
        c[hi[2 * s + group[target] + 1]] += beta[target]
    idio = np.array([1.0 - beta[j] ** 2 for j, _ in obs])
    Sxx = 0.5 * A @ A.T + np.diag(idio)
    Szx = 0.5 * A @ c
    w = np.linalg.solve(Sxx, Szx)
    x = np.array([z[j, s] for j, s in obs])
    var_y = 0.5 * float(c @ c) + len(lab) * (1.0 - beta[target] ** 2)
    cond_var = max(var_y - float(Szx @ w), 1e-12)
    return float(sigma[target] * (w @ x)), float(sigma[target] * np.sqrt(cond_var))


# =====================================================================================================================
# a random model batch (tests/test_size_*.py, scripts/bench_size.py)
# =====================================================================================================================
def random_batch(ncfg, n_rows: int, window: int, n_queries: int = 3, *, seed: int = 0, device=None,
                 pair_window: int = 64) -> dict:
    """A random TORCH batch for a pooled-head network of ``ncfg`` (``models.net.NetConfig``): the target keys every such
    network reads (``tgt_x [B,L,F]``, ``tgt_mask``, ``tgt_q``, ``tgt_cat``, ``queries [B,Q,2]``, ``tgt_scale_state``,
    ``scale``, the target's pair series ``tgt_pair_z`` / ``tgt_pair_obs [B, pair_window]`` of the own-return location
    shift L25), labels (``y``, ``y_valid``), ``tgt_slot_g`` when ``ncfg.slot_season`` and ``xs_stat`` / ``xs_n`` when
    ``ncfg.rel == "xs"`` (about a quarter of the rows below ``ncfg.rel_min_peers``, with ``xs_stat = 0`` there as the
    sampler writes it).  No context array: this is the batch need of the release networks.

    The labels have a learnable structure: ``y = scale * exp(g) * (eps + m)`` with ``g`` a function of the last bar, of
    the window's history and -- on rows with peers -- of a market statistic times the target's own state, and a signed
    mean ``m`` that follows the target's last standardised return, so a few optimiser steps lower the loss of any network
    that reads these inputs.  A pure function of its arguments (its own generator)."""
    import torch

    g = torch.Generator().manual_seed(int(seed))
    b, length, q = int(n_rows), int(window), int(n_queries)
    f, nq = int(ncfg.n_features), int(ncfg.n_q)
    x = torch.randn(b, length, f, generator=g).clamp_(-4.0, 4.0)
    mask = torch.rand(b, length, generator=g) > 0.1
    mask[:, -1] = True                                           # the last bar is observed (the anchor bar)
    tgt_q = 0.5 * torch.randn(b, nq, generator=g)
    cat = torch.stack([torch.randint(0, int(v), (b,), generator=g) for v in ncfg.cat_vocab_sizes], dim=1)
    d = torch.randint(0, 2, (b, q), generator=g).float()
    h = torch.randint(1, 25, (b, q), generator=g).float()
    queries = torch.stack([d, h], dim=-1)
    scale = 0.01 * torch.sqrt(h)
    signal = 0.3 * torch.tanh(x[:, -1, 0]) + 0.2 * torch.where(mask, x[..., 0].abs(), torch.zeros(())).mean(dim=1) - 0.15
    out = {"tgt_x": x, "tgt_mask": mask, "tgt_q": tgt_q, "tgt_cat": cat, "queries": queries,
           "tgt_scale_state": 0.3 * torch.randn(b, generator=g), "scale": scale}
    if getattr(ncfg, "slot_season", False):
        out["tgt_slot_g"] = 0.1 * torch.randn(b, q, generator=g)
    if getattr(ncfg, "rel", "none") == "xs":
        xs_n = torch.randint(0, 4 * int(ncfg.rel_min_peers), (b,), generator=g).to(torch.int32)
        has = xs_n >= int(ncfg.rel_min_peers)
        xs = 0.5 * torch.randn(b, len(ncfg.rel_stats), generator=g)
        out["xs_stat"] = torch.where(has.unsqueeze(-1), xs, torch.zeros(()))
        out["xs_n"] = xs_n
        col = 2                                                  # ids.CATEGORY_FIELDS: calendar_id
        on = has & (cat[:, col] != 0)
        signal = signal + torch.where(on, 0.4 * xs[:, 0] * torch.tanh(tgt_q[:, 0]) + 0.2 * xs[:, 0], torch.zeros(()))
    pair_obs = torch.rand(b, int(pair_window), generator=g) > 0.05
    pair_z = torch.where(pair_obs, torch.randn(b, int(pair_window), generator=g), torch.zeros(()))
    out["tgt_pair_z"], out["tgt_pair_obs"] = pair_z, pair_obs
    mean = 0.25 * pair_z[:, -1].clamp(-3.0, 3.0)                 # a signed location: momentum on the last return
    out["y"] = scale * torch.exp(signal).unsqueeze(-1) * (torch.randn(b, q, generator=g) + mean.unsqueeze(-1))
    out["y_valid"] = torch.rand(b, q, generator=g) > 0.05
    if device is not None:
        out = {k: v.to(device) for k, v in out.items()}
    return out


def batch_loss(net, batch, w_nll: float = 1.0, w_crps: float = 1.0):
    """The trainer's per-batch loss of ``net`` on a torch batch (``trainer._run_epochs``: the mixture is a density of
    ``z = y / (scale * scale_mult)``; NLL gains the Jacobian ``log scale_mult`` and CRPS the factor ``scale_mult``; the
    mean over the valid cells) -> ``(loss, out)``.  For tests and benchmarks; the trainer keeps its own expression."""
    import torch

    from . import dist as D
    from .horizon_loss import horizon_loss_mean
    from .models.net import effective_scale

    out = net(batch)
    eff = effective_scale(batch, out)
    valid = batch["y_valid"] & (eff > 0)
    z = torch.where(valid, batch["y"] / torch.where(eff > 0, eff, torch.ones_like(eff)), torch.zeros_like(batch["y"]))
    mult = out["scale_mult"]
    per = w_nll * (D.gmm_nll(out["logits"], out["mu"], out["sigma"], z) + torch.log(mult)) \
        + w_crps * D.gmm_crps(out["logits"], out["mu"], out["sigma"], z) * mult
    return horizon_loss_mean(per, valid, batch["queries"]), out
