"""Candidate reduction of the context branch C (budget.k_full / C_visit / bucket_cap /
cross_bucket_share). Array-level and deterministic: the attention modules call it with the latent assignments and pair
statistics they already hold.

``n_ctx <= k_full``: every context is a candidate (the full scan, returned as ``arange``; bit-identical to no retrieval).
Otherwise:
  (i)  each context sits in the bucket of its argmax latent; a bucket keeps at most ``bucket_cap`` entries, overflow
       resolved by a deterministic reservoir (the ``bucket_cap`` smallest ``selection_hash`` values);
  (ii) the visit list takes the buckets of the target's ``r_target`` strongest latents and its category buckets, then
       ``cross_bucket_share`` of the budget from the other buckets (again by smallest hash);
  (iii) at most ``C_visit`` contexts are visited; the pair score ``|rho0| + max_l |rho_lead_l|`` is computed only for
       them and the ``k`` best are returned, ties broken by ``selection_hash``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_MIX = np.uint64(0x9E3779B97F4A7C15)


def selection_hash(ids, salt: int = 0) -> np.ndarray:
    """Deterministic 64-bit mix of integer context ids (splitmix64), independent of order and seed."""
    z = np.asarray(ids, dtype=np.uint64) + np.uint64(salt & 0xFFFFFFFFFFFFFFFF) * _MIX
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@dataclass(frozen=True)
class RetrievalBudget:
    k_full: int
    C_visit: int
    bucket_cap: int
    cross_bucket_share: float

    def __post_init__(self):
        if min(self.k_full, self.C_visit, self.bucket_cap) < 1 or not 0.0 <= self.cross_bucket_share <= 1.0:
            raise ValueError("k_full, C_visit, bucket_cap >= 1 and cross_bucket_share in [0, 1] required")

    @classmethod
    def from_config(cls, cfg: dict) -> "RetrievalBudget":
        b = cfg["budget"]
        return cls(int(b["k_full"]), int(b["C_visit"]), int(b["bucket_cap"]), float(b["cross_bucket_share"]))


def bucket_lists(ctx_latent_weights, ids, bucket_cap: int) -> dict[int, np.ndarray]:
    """Bucket -> context positions (argmax latent), each capped at ``bucket_cap`` by the smallest selection hash."""
    w = np.asarray(ctx_latent_weights, dtype=np.float64)
    arg = w.argmax(1)
    h = selection_hash(ids)
    out = {}
    for b in np.unique(arg):
        pos = np.flatnonzero(arg == b)
        if pos.size > bucket_cap:
            pos = np.sort(pos[np.argsort(h[pos], kind="stable")[:bucket_cap]])
        out[int(b)] = pos
    return out


def visit_set(target_latent_weights, ctx_latent_weights, ids, budget: RetrievalBudget, *, r_target: int = 1,
              ctx_category=None, target_category=None) -> tuple[np.ndarray, dict]:
    """Positions of the contexts to visit (sorted) and a report (``full_scan``, ``visited``, ``truncated``)."""
    w = np.asarray(ctx_latent_weights, dtype=np.float64)
    n = w.shape[0]
    if n <= budget.k_full:
        return np.arange(n), {"full_scan": True, "visited": n, "truncated": 0}
    ids = np.asarray(ids)
    h = selection_hash(ids)
    buckets = bucket_lists(w, ids, budget.bucket_cap)
    tw = np.asarray(target_latent_weights, dtype=np.float64)
    own = [int(b) for b in np.argsort(-tw, kind="stable")[:max(1, int(r_target))]]
    picked = [buckets.get(b, np.zeros(0, dtype=np.int64)) for b in own]
    if ctx_category is not None and target_category is not None:
        picked.append(np.flatnonzero(np.asarray(ctx_category) == target_category))
    first = np.unique(np.concatenate(picked)) if picked else np.zeros(0, dtype=np.int64)
    first = first[np.argsort(h[first], kind="stable")]
    n_cross = int(round(budget.cross_bucket_share * budget.C_visit))
    first = first[:budget.C_visit - n_cross]
    capped = np.concatenate([p for b, p in buckets.items() if b not in own] or [np.zeros(0, dtype=np.int64)])
    others = np.setdiff1d(capped, first)
    others = others[np.argsort(h[others], kind="stable")][:budget.C_visit - first.size]
    visit = np.sort(np.concatenate((first, others)).astype(np.int64))
    return visit, {"full_scan": False, "visited": int(visit.size), "truncated": int(n - visit.size)}


def select_contexts(rho0, rho_lead, visit, ids, k: int) -> np.ndarray:
    """The ``k`` best visited contexts by ``|rho0| + max_l |rho_lead_l|`` (statistics of the visited rows only, aligned
    with ``visit``), ties by selection hash; positions sorted."""
    visit = np.asarray(visit, dtype=np.int64)
    s = np.abs(np.asarray(rho0, dtype=np.float64))
    lead = np.asarray(rho_lead, dtype=np.float64)
    if lead.size:
        s = s + np.abs(lead.reshape(len(visit), -1)).max(1)
    h = selection_hash(np.asarray(ids)[visit])
    order = np.lexsort((h, -s))[:int(k)]
    return np.sort(visit[order])
