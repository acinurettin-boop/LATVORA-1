"""Per-forecast explanations of a LATVORA network (opt-in; never on the serving hot path unless asked).

- ``branch_attribution``: the network is additive in its log-scale and location terms; with ``branch_terms`` the
  forward pass records pre-clamp terms at the stage where they enter. Regime shifts are mixture-weighted.
  These local terms use log-scale or location units and do not sum through later nonlinearities.
- ``input_x_gradient``: d(output)/d(input) * input for a batch tensor (one backward pass; ``key`` = "tgt_x" by default)
  summed over time -> per-feature attribution of the mixture mean or of the log mixture sd.
- ``leave_one_peer_out``: counterfactual change of the mixture mean / sd when one peer's context window is masked
  (``ctx_mask`` rows of the batch); the top peers by |delta mean|.
"""
from __future__ import annotations

from typing import Callable, Mapping

import torch

from .termstruct_consistency import mixture_moments


def _moments(out):
    m, v = mixture_moments(out["logits"], out["mu"], out["sigma"])
    mult = out.get("scale_mult")
    if mult is not None and torch.is_tensor(mult) and mult.shape == m.shape:
        m, v = m * mult, v * mult * mult
    return m, 0.5 * torch.log(v.clamp_min(1e-24))


class _ExplanationTerms(dict):
    """Keep unbounded contributions out of the trainer's bounded (tensor, mask, bound) contract."""

    def __init__(self):
        super().__init__()
        self.contributions = {}


def branch_attribution(net, batch: Mapping) -> dict:
    terms = _ExplanationTerms()
    with torch.no_grad():
        net(batch, branch_terms=terms)
    out = {}
    for name, val in {**terms.contributions, **terms}.items():
        t = val[0] if isinstance(val, tuple) else val
        if torch.is_tensor(t):
            out[name] = t.detach().float().cpu()
    order = sorted(out, key=lambda k: -float(out[k].abs().mean()))
    return {k: out[k] for k in order}


def input_x_gradient(net, batch: Mapping, key: str = "tgt_x", target: str = "mean") -> torch.Tensor:
    b = dict(batch)
    x = b[key].detach().clone().requires_grad_(True)
    b[key] = x
    m, ls = _moments(net(b))
    g = torch.autograd.grad((m if target == "mean" else ls).sum(), x)[0]    # no .grad left on the network
    return (g * x).detach().sum(1)                                          # [B, F]


PEER_MASK_KEYS = ("ctx_valid", "ctx_mask", "ctx_any", "pair_obs")   # every per-peer validity array a batch may carry


def leave_one_peer_out(net, batch: Mapping, peers: list[int], mask_key: str | None = None,
                       forward: Callable | None = None, top: int = 5) -> list[dict]:
    """Drop one peer at a time: every per-peer mask the batch has (``ctx_valid`` is the one the network's context paths
    read; ``ctx_mask`` / ``ctx_any`` / ``pair_obs`` with it), or ``mask_key`` alone when given."""
    fwd = forward or (lambda b: net(b))
    keys = (mask_key,) if mask_key is not None else tuple(k for k in PEER_MASK_KEYS if k in batch)
    if not keys or any(k not in batch for k in keys):
        raise KeyError(f"leave_one_peer_out: the batch has none of the peer masks {keys or PEER_MASK_KEYS}")
    with torch.no_grad():
        m0, s0 = _moments(fwd(batch))
        rows = []
        for p in peers:
            b = dict(batch)
            for k in keys:
                mk = b[k].clone()
                mk[:, p] = False
                b[k] = mk
            m1, s1 = _moments(fwd(b))
            rows.append({"peer": p, "d_mean": float((m0 - m1).mean()), "d_log_sd": float((s0 - s1).mean())})
    return sorted(rows, key=lambda r: -abs(r["d_mean"]))[:top]
