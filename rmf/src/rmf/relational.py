"""Stage C: the relational head on a frozen SELF base.

    train_relational(self_artifact_path, config, out_dir, *, device, store=None, ...) -> report

``self_artifact_path``: a trained SELF artifact (``net.mode="self"``, a pooled-head family-D network; schema v1 or v2).
``config``: that run's merged config plus the relational keys --

    net.mode=relational  net.rel=xs  net.context_pool=none  data.xs_stats=true
    net.rel_stats / net.rel_group / net.rel_min_peers / net.rel_fresh_bars      (the statistics; ``rmf.xs``)
    train.rel_stage=frozen_base  train.rel_l2  train.rel_min_group_rows         (this fit)

and nothing else different (the feature, label, data, split and every other net key must be the artifact's: refused
otherwise, as is a relational network whose batch need is not exactly the xs keys -- any other context path would break
the degradation guarantee).

What is done
------------
1. The store is loaded and prepared exactly as the trainer does (cut and physically truncated at ``validation_end``, the
   seal guard of ``protocol.seal_policy``); a schema-v2 parent binds its own category vocabulary, so the market group
   codes are the ones its tensors were trained with.
2. The REL network = the parent's tensors, loaded unchanged (``models.net.load_parent_tensors``), plus ``xs.B`` (zero).
3. DENSE training rows: every observed target bar with ``train_start <= available < train_end`` as a close anchor
   (stride 1, no event anchors -- the rows of ``calibration.fit_rows="dense"`` / ``dense_diagnostic`` on the training span),
   queries = the evaluation grid ``data.eval_dh``, labels purged at ``train_end``.  Their ``xs_stat`` / ``xs_n`` / market
   group come from the sampler's own table (``sampler.xs_rows``: the bits ``build_batch`` gives), without peer dropout.
4. Support rule: per market group the rows with ``has`` (``xs_n >= net.rel_min_peers``, known market) and at least one
   valid label in the fitted query set are counted (``models.xs.group_row_counts``). A group needs at least
   ``train.rel_min_group_rows`` of them (``trainable_groups``). Every other loading stays exactly 0.
5. The base is frozen, so the parent's mixture shape ``(logits, mu, sigma)``, its pre-clamp ``f_sigma`` and the label-free
   pair term of the closed-form CRPS are computed ONCE per (row, query) (one forward pass of the SELF network, cached).
   The fit is over ``B`` alone:

       f = f_base + sum_s xs_s * (B[g, s, :] . psi(d, h)),   mult = exp(clip(f, +-net.sigma_term_clip)),
       z = y / (scale * mult),
       loss = mean over the valid (row, query) of  w_nll * (NLL(z) + log mult) + w_crps * CRPS(z) * mult
              + train.rel_l2 * sum B^2

   -- the trainer's proper score in the volatility standardisation (``trainer.train``: NLL plus the Jacobian
   ``log scale_mult``, CRPS times ``scale_mult``; ``train.w_nll`` / ``train.w_crps`` of the config), with ridge shrinkage
   towards ZERO.  Optimiser: full-batch L-BFGS (strong Wolfe) in float64 from ``B = 0``, the loss and its gradient
   accumulated over fixed row chunks in a fixed order: no random draw anywhere, so two runs give the same loadings, the
   same artifact tensors and the same model id.
6. Artifact ``model.rmf`` = the parent's tensors (byte-equal) + ``xs.B`` (float32), ``parent_model_id`` = the SELF model
   id, ``update_kind = "relational_head"``, the parent's schema (v2: ``variant = "REL"``, ``base_model_id`` = the SELF id),
   the parent's calibration record UNCHANGED (so a forecast without the relational term is the parent's forecast, bit for
   bit, calibration included).  Nothing is ever overwritten.
7. Dense SELECTION slice (every observed target bar of ``[validation_start, validation_end)``, labels purged at
   ``validation_end``): the REL artifact's network and the SELF parent are scored on the same rows through the ordinary
   batch path (sCRPS; the evaluation weights of the panel); the report holds both scores and the paired difference
   REL - SELF with its day-clustered standard error (and with 21-day blocks), in total and per market group.

Exact degradation: for ``context=[]``, fewer than ``net.rel_min_peers`` same-market peers, an UNKNOWN market or a market
whose loading is zero the REL network's outputs are bit-equal to the SELF parent's (``models/net.py``,
``scale_branch.add_external_terms``).

``train.rel_stage="joint"`` is not this function: it is the ordinary ``trainer.train`` with ``net.rel="xs"`` and
``data.xs_stats=true`` (every tensor trained, no degradation guarantee; ``train.rel_l2`` / ``train.rel_min_group_rows`` are
read by this stage only).

Files written to ``out_dir`` (new or empty): ``config.json``, ``model.rmf``, ``training.json`` (this report) and
``best.pt`` (the REL tensors in the trainer's checkpoint layout, so ``scripts/dense_diagnostic.py`` scores the run).

Forward-validated admission gate (REL v2; ```` section 14.3; default off)
--------------------------------------------------------------------------------------------------
``train.rel_forward_gate=true`` (with ``train.rel_gate_blocks`` = 3, ``train.rel_gate_se_mult`` = 1.0,
``train.rel_gate_block_days`` = 21): a market's loading is fitted in the final fit only if it helped FORWARD inside the
training span (:func:`forward_gate`).

* Blocks: ``calibration.forward_block_edges`` of ``[train_start, train_end)`` -- ``rel_gate_blocks`` blocks of equal
  calendar length (``rolling_origin_k3`` construction of ``calibration.forward_gate``); a
  dense training row belongs to the block of its as-of.
* Fold ``j = 1 .. blocks - 1``: the loadings are fitted on the rows with ``asof < edge_j`` whose label's exit bar is
  available before ``edge_j`` (the rows are rebuilt with the label purge at ``edge_j``, exactly as the final fit purges
  at ``train_end``), with the same support rule (``train.rel_min_group_rows`` counted on THESE rows; an unsupported market
  keeps a zero loading in the fold), the same L-BFGS and the same ``train.rel_l2``; the float32 loadings are then scored
  on every dense training row of block ``j + 1`` (labels purged at ``train_end``) against the SELF parent through the
  ordinary batch path -- sCRPS, the evaluation weights of the panel, i.e. step 7's metric.
* Per market: the held-out rows of all folds are pooled and the paired difference REL - SELF with its clustered standard
  error (``rel_gate_block_days``-day blocks; :func:`paired`) is computed over them.  Rows of a fold in which the market's
  loading was not fitted (support rule) are part of the pool with their exact difference 0 -- what the procedure would
  have issued forward.  The market is ADMITTED iff it was fitted in at least one fold and
  ``diff < -rel_gate_se_mult * SE`` (a missing SE never admits).
* Final fit: all training rows of step 5, the same objective (the mean over the rows of every SUPPORTED market, the
  same ``rel_l2``); only the loadings of the supported AND admitted markets are fitted, every other loading is frozen
  at exactly 0 (its rows stay in the mean as a constant), so an admitted market's objective is the ungated one.
* Nothing at/after ``train_end`` enters the gate: selection rows are read by step 7 only.  No random draw.
* Report: ``training.json -> relational.gate`` (edges, per fold: fit rows / loss / trained markets / loadings, per market:
  fold-wise held-out diff / SE / rows, pooled diff / SE / t, admitted); ``relational.groups[m]`` gains ``supported`` /
  ``admitted`` and ``trained`` means "fitted in the final fit".  With the gate off nothing changes: the same tensors, the
  same model id, the same report keys.

Honest admission and the acceptance policy
--------------------------------------------------------------------
* ``train.rel_gate_holdout = f > 0`` (needs the gate; default 0 = off): the rolling folds above share ONE SELF parent
  trained on the whole span and selected on the selection slice.  With the holdout the SELF parent must have been
  trained and selected before ``H`` (:func:`holdout_self_config`), the loadings are fitted once on the rows before
  ``H`` and admitted on the tail ``[H, train_end)`` only (:func:`holdout_gate`, :data:`HOLDOUT_RULE`); the stored
  loadings are the scored ones.
* ``train.rel_gate_placebo_days > 0`` adds a second holdout condition. On the same coverage-matched rows, the fitted
  REL must beat both SELF and its own predictions with the peer cutoff shifted back by that many calendar days.
  The target inputs, group, labels and coefficients are held fixed.
* ``train.rel_min_group_days`` (default 0 = off): the support rule also needs that many distinct days per market.
* Every REL artifact carries its per-market decision with the evidence in ``meta["rel_acceptance"]``
  (``rmf.rel_acceptance``): every later warm start keeps the rows of a market that is not admitted at their stored values.

The block with a hidden dimension (``net.rel_hidden > 0``; default off)
---------------------------------------------------------------------------------------------------
With ``net.rel_hidden = W > 0`` the REL network carries, next to ``xs.B``, the hidden term of ``models/xs.py``: a trunk
shared by the markets (``xs.trunk.*``) over ``[xs_stat, log1p(xs_n), the target's own state]`` and a zero-initialised
read-out per market (``xs.R [n_groups, W, M]``).  Stage C fits it with the SAME procedure, on the same rows, with a larger
parameter vector:

    f = f_base + sum_s xs_s * (B[g, s, :] . psi) + bound * tanh((u(x) . R[g, :, :]) . psi / bound ),   u = trunk(x)

* the base is frozen, so the target's own state is cached once per row with the base's outputs (``base_cache(...,
  with_own=True)``); the trunk's input is built by the module's own function (``XsTerm.block_inputs``);
* one full-batch L-BFGS (float64, the same settings) over ``B`` and ``R`` of the fitted markets and the trunk, started
  from ``B = 0``, ``R = 0`` and the trunk's seeded initial values (``Net(seed=train.seed)``: the trunk is drawn from a
  generator private to the block), with the ridge ``train.rel_l2 * sum B^2 + l2_R * sum R^2`` (``l2_R`` =
  ``train.rel_hidden_l2``, or ``train.rel_l2`` when that key is 0); the trunk runs without dropout (a deterministic
  full-batch fit) -- no random draw, so two runs give the same tensors and the same model id.  The fit runs to
  convergence without a validation stop: on a small panel a weak ridge lets the hidden term fit the training rows (seen
  on the planted synthetic panel), which is what ``train.rel_hidden_l2`` and the forward gate are for;
* the support rule and the forward gate act on a market's loading AND read-out together: a market that is not supported
  or not admitted keeps both at exactly 0, so its REL forecast is the SELF parent's; every fold of the gate and the final
  fit start from the same initial trunk;
* the stored tensors are float32 (``loss_after`` is the loss at the stored values); the artifact gains ``xs.R`` and
  ``xs.trunk.*`` next to ``xs.B``; with no fitted market the trunk keeps its initial values and both ``B`` and ``R`` are 0.

Scoring an existing REL run on another window (no refit)
--------------------------------------------------------
:func:`score_window` / ``python rmf/scripts/train_relational.py score --rel-run <dir> --self-run <dir> --start <ISO>
--end <ISO> [--block-days 21]``: the REL artifact and its SELF parent on the dense rows of ``[start, end)`` (labels
purged at ``end``; the store cut at ``end``, nothing at/after it is read), paired REL - SELF in total and per market with
day and ``--block-days`` clusters.  A window that reaches beyond the research seal of the panel's bar size (daily:
2025-01-01) is refused.
"""
from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from scipy.special import ndtr as _normal_cdf

from . import __version__
from . import controls as CTL
from .training_runtime import preserve_torch_runtime
from . import dist as D
from . import trainer as T
from .artifact import KIND_NET, load_artifact, save_artifact, schema_key_of, v2_fields_of
from .calibration import EqualAllWeights, forward_block_edges
from .config import config_hash, iso_to_ns
from .device import device_report, resolve_device
from .evaluate import Member, bind_artifact_vocab
from .features import FeatureConfig, Prepared, prepare, prepared_feature_hash
from .ids import CATEGORY_FIELDS
from .labels import LabelConfig
from .loss_options import loss_options, reference_ratio, robust_nll_options, temper_nll_z
from .models.fourier import termstruct_basis
from .models.net import XS_NEED, Net, NetConfig, batch_need, effective_scale, load_parent_tensors, xs_own_state
from .models.xs import UNKNOWN_GROUP, bounded, group_day_counts, group_row_counts, trainable_groups
from . import rel_acceptance as RA
from .policy import RESEARCH as RESEARCH_POLICY, SealPolicy, SealViolation, research_seal_ns
from .sizing import count_report
from .sampler import DataConfig, XS_DATA_FIELDS, anchors, anchors_for, build_batch, data_config_dict, eval_queries, xs_rows
from .store import Store
from .xs import group_field as xs_group_field

UPDATE_KIND = "relational_head"
VARIANT_REL = "REL"
STAGE_FROZEN = "frozen_base"
DAY_NS = 86_400 * 1_000_000_000
BLOCK_DAYS = 21                         # the second clustering of the paired difference (21-day blocks)
FIT_CHUNK = 32768                       # rows per chunk of the full-batch loss / gradient (a memory setting, not a value)
PASS_BATCH = 2048                       # anchors per forward pass of the cache / scoring passes
LBFGS = dict(lr=1.0, max_iter=500, max_eval=650, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-9,
             tolerance_change=1e-12)
# the net keys a REL config may (and must be allowed to) differ in from its SELF parent
REL_NET_KEYS = ("mode", "rel", "rel_stats", "rel_group", "rel_min_peers", "rel_fresh_bars", "context_pool",
                "rel_hidden", "rel_layers", "rel_bound", "rel_dropout", "rel_norm_readout", "rel_structured_mask",
                "rel_loc", "rel_loc_bound", "rel_loc_own", "rel_hidden_loc", "rel_unknown_fallback")
SPLIT_KEYS = ("train_start", "train_end", "validation_start", "validation_end")


class RelationalError(RuntimeError):
    """The request cannot be served as asked (wrong parent, inconsistent config, no rows); nothing was written."""


# ================================================================================================= statistics
# The day-clustered standard error of scripts/dense_diagnostic.py (``cluster_ids`` / ``cells_score_se``), copied because
# that script hides the GPU at import time and is not a library module; ``tests/test_relational_training.py`` asserts
# the two implementations agree.
def cluster_ids(asof_ns, block_days: int = 1) -> np.ndarray:
    """UTC calendar day of the as-of (``block_days`` > 1: blocks of that many consecutive days)."""
    return (np.asarray(asof_ns, dtype=np.int64) // DAY_NS) // int(block_days)


def _cluster_sums(psi: np.ndarray, cl: np.ndarray) -> np.ndarray:
    _, inv = np.unique(cl, return_inverse=True)
    return np.bincount(inv, weights=psi)


def _check_strict_grid(weights, cells, valid):
    """Do not renormalize a strict panel score over only the matured horizons."""
    if isinstance(weights, EqualAllWeights):
        missing = [cell for cell, present in zip(cells, valid.any(axis=0)) if not present]
        if missing:
            raise RelationalError(f"{weights.version}: no valid selection rows for {missing}")


def cells_score_se(L: np.ndarray, V: np.ndarray, w: np.ndarray, cl: np.ndarray) -> dict:
    """Weighted mean of cell means and its cluster-robust SE: ``L [N,Q]`` per-row values, ``V [N,Q]`` validity, ``w [Q]``
    non-negative cell weights (renormalised over the weighted cells with a valid row), ``cl [N]`` cluster ids.
    ``score = sum_c w_c mean_c``; row influence ``psi_i = sum_c w_c 1[i valid in c] (x_ic - mean_c) / N_c``;
    ``SE^2 = G/(G-1) sum_g (sum_{i in g} psi_i)^2`` (NaN with fewer than two clusters)."""
    L = np.asarray(L, dtype=np.float64)
    V = np.asarray(V, dtype=bool)
    w = np.asarray(w, dtype=np.float64)
    n = V.sum(0)
    mean = np.array([L[V[:, q], q].mean() if n[q] else np.nan for q in range(L.shape[1])])
    use = (w > 0) & (n > 0)
    out = {"score": float("nan"), "se": float("nan"), "clusters": 0, "rows": 0, "cell_mean": mean, "cell_n": n}
    if not use.any():
        return out
    wn = np.where(use, w, 0.0) / w[use].sum()
    psi = np.zeros(L.shape[0])
    for q in np.flatnonzero(use):
        psi += wn[q] * np.where(V[:, q], L[:, q] - mean[q], 0.0) / n[q]
    rows = V[:, use].any(1)
    s = _cluster_sums(psi[rows], np.asarray(cl)[rows])
    g = int(s.size)
    out.update(score=float((wn[use] * mean[use]).sum()), clusters=g, rows=int(rows.sum()),
               se=math.sqrt(g / (g - 1.0) * float((s ** 2).sum())) if g >= 2 else float("nan"))
    return out


def _num(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def paired(L_a: np.ndarray, L_b: np.ndarray, V: np.ndarray, w: np.ndarray, asof: np.ndarray, block_days: int = 1) -> dict:
    """Paired difference A - B of two per-row loss arrays on the rows valid in ``V`` with its clustered SE."""
    s = cells_score_se(np.where(V, L_a - L_b, 0.0), V, w, cluster_ids(asof, block_days))
    t = s["score"] / s["se"] if math.isfinite(s["se"]) and s["se"] > 0 else None
    return {"diff": _num(s["score"]), "se": _num(s["se"]), "t": _num(t), "rows": int(s["rows"]),
            "clusters": int(s["clusters"]), "block_days": int(block_days)}


# ================================================================================================= causal XS negative control
def lagged_xs_control(items: Sequence[tuple], xs_stat: np.ndarray, xs_n: np.ndarray, groups: np.ndarray,
                      min_shift_ns: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A strictly prior **same-target, same-market** peer-statistic placebo (never a refit).

    For each anchor (target_sid, k, asof), take the latest *earlier recorded anchor of the SAME target
    and market* at least min_shift_ns before asof. This holds the target's economic-ID exclusion
    and the market-category binding fixed, rather than borrowing another target's peer set.
    All source feature values were as-of at that older anchor and hence are causal.
    Output rows without such an anchor have zero count and no effect. Missing prior coverage is
    explicitly reported; the matched-mask is used for fair comparison.
    The old value is correlated with market regimes, so this is a **lag stress control**,
    NOT a randomly shuffled/permuted context, and is not a full negative causal proof.
    """
    if isinstance(min_shift_ns, bool) or int(min_shift_ns) < 1:
        raise RelationalError("lagged_xs_control: min_shift_ns must be a positive integer")
    n = len(items)
    x = np.asarray(xs_stat, dtype=np.float32)
    counts = np.asarray(xs_n, dtype=np.int32)
    codes = np.asarray(groups, dtype=np.int64)
    if x.ndim != 2 or x.shape[0] != n or counts.shape != (n,) or codes.shape != (n,):
        raise RelationalError("lagged_xs_control: row shape mismatch")
    out = np.zeros_like(x)
    out_n = np.zeros_like(counts)
    matched = np.zeros(n, dtype=bool)
    pools: dict[tuple[str, int], list[int]] = {}
    for i, (sid, _k, asof) in enumerate(items):
        if int(codes[i]) != UNKNOWN_GROUP:
            pools.setdefault((str(sid), int(codes[i])), []).append(i)
    for indices in pools.values():
        order = sorted(indices, key=lambda i: (int(items[i][2]), i))
        time_axis = np.asarray([int(items[i][2]) for i in order], dtype=np.int64)
        for i in order:
            # Python ints for the subtraction: avoid overflow in an int64 timestamp.
            end = int(items[i][2]) - int(min_shift_ns)
            j = int(np.searchsorted(time_axis, end, side="right")) - 1
            if j >= 0 and int(counts[order[j]]) > 0:
                out[i] = x[order[j]]
                out_n[i] = counts[order[j]]
                matched[i] = True
    return out, out_n, matched


# ================================================================================================= passes over rows
def _stage_feed(parent, prep, end):
    """A fresh, point-in-time feed for the frozen parent's law at this cutoff."""
    from .external_signals import feed_from_config
    feed = feed_from_config(parent, split_end_ns=int(end))
    if feed is not None:
        if not feed.root.is_dir():
            raise RelationalError("frozen parent train.external_dir is unavailable")
        feed.bind_universe(s for s, ps in prep.streams.items()
                           if len(ps.available) and int(ps.available[0]) < end)
    return feed


@torch.no_grad()
def base_cache(net: Net, prep: Prepared, panel, items: Sequence[tuple], dcfg: DataConfig, lcfg: LabelConfig,
               purge_ns: int, dev, batch_size: int = PASS_BATCH, with_own: bool = False,
               ref_max: float | None = None, with_pair: bool = True, *, external=None) -> dict:
    """One forward pass of the (frozen) base network over ``items`` with the evaluation queries: float32 CPU tensors
    ``logits / mu / sigma [N,Q,K]``, the PRE-CLAMP ``f [N,Q]`` of the scale branch, ``scale / y [N,Q]``, ``valid [N,Q]``
    (label valid and scale > 0) and ``group [N]`` (the market group column of ``tgt_cat``), plus ``asof i64[N]`` and
    ``pair f64[N,Q]`` = the half pair term of the mixture's closed-form CRPS (:func:`crps_pair`), which does not depend on
    the label and hence not on the loadings.  ``with_own`` (the hidden term, L36): also ``own f32[N, F+2+n_q]``
    = the target's own state of every row (``models.net.xs_own_state`` on the batch the network read).  ``ref_max``
    (``train.loss_scale="reference"``; ``rmf.loss_options``): also ``ref f64[N,Q]`` = the clamped point-in-time ratio
    ``b_model / b_ref`` of every (row, query), which :func:`data_loss` then applies.
    ``with_pair=False`` skips the expensive CRPS pair calculation entirely for NLL-only Stage C; the
    default remains True to preserve the existing cache contract and full-loss model behaviour."""
    net.eval()
    need = net.batch_need()
    d_q, h_q = eval_queries(dcfg)
    grabbed: list = []
    handle = net.scale_branch.register_forward_hook(lambda _m, _i, out: grabbed.append(out[0].detach()))
    cols: dict = {k: [] for k in ("logits", "mu", "sigma", "f", "scale", "y", "valid", "group")}
    if with_pair:
        cols["pair"] = []
    if with_own:
        cols["own"] = []
    if ref_max is not None:
        cols["ref"] = []
    asof = []
    try:
        for a in range(0, len(items), batch_size):
            CTL.poll("relational_cache")     # rmf.controls: a cooperative cancel between two batches (no-op without)
            b = build_batch(prep, items[a:a + batch_size], panel, d_q, h_q, dcfg, exit_before_ns=int(purge_ns),
                            augment=False, placebo=False, with_labels=True, label_cfg=lcfg, need=need, external=external)
            tb = T.batch_to_torch(b, dev)
            grabbed.clear()
            tb["_cache_unit_factor"] = True
            out = net(tb)
            # Row-aligned columns survive subsetting by group and device staging.
            count = len(out["mu"])
            for key in ("_before_finish", "_requested_direction", "_requested_lag", "_early_mean",
                        "_early_dir", "_unit_mean", "_unit_live"):
                if key in out:
                    cols.setdefault(key, []).append(out[key].cpu())
            if "_unit_factor" in out:
                cols.setdefault("unit_factor", []).append(out["_unit_factor"].float().cpu())
            if any(k in out for k in ("_before_finish", "_unit_factor", "_early_dir")):
                cols.setdefault("mu_bound", []).append(torch.full((count, 1), net.cfg.mu_bound, dtype=torch.float64))
            if "_before_finish" in out and net.ret_drift is not None:
                d = net.ret_drift
                params = torch.stack((d.ref, d.a, d.b)).cpu()
                cols.setdefault("drift", []).append(params.expand(count, -1))
                cols.setdefault("drift_h", []).append(tb["queries"][..., 1].cpu())
            if len(grabbed) != 1:
                raise RelationalError("the base network's scale branch did not run exactly once per forward pass")
            cols["logits"].append(out["logits"].float().cpu())
            cols["mu"].append(out["mu"].float().cpu())
            cols["sigma"].append(out["sigma"].float().cpu())
            # The hook sees the raw branch. For a persistent head the
            # deployed pre-clamp law is affine in each trial loading.
            diag = out.get("diag", {})
            cols["f"].append(diag.get("_persistent_f", grabbed[0]).float().cpu())
            if "_loading_gain" in diag:
                cols.setdefault("loading_gain", []).append(diag["_loading_gain"].float().cpu())
            if "_scale_reserve" in out:
                cols.setdefault("scale_reserve", []).append(out["_scale_reserve"].float().cpu())
            if with_pair:
                cols["pair"].append(crps_pair(cols["logits"][-1], cols["mu"][-1], cols["sigma"][-1]))
            cols["scale"].append(tb["scale"].float().cpu())
            cols["y"].append(tb["y"].float().cpu())
            cols["valid"].append((tb["y_valid"] & (tb["scale"] > 0)).cpu())
            cols["group"].append(tb["tgt_cat"][:, net.xs_col].long().cpu())
            if with_own:
                cols["own"].append(xs_own_state(tb["tgt_x"], tb["tgt_mask"], tb["tgt_q"]).float().cpu())
            if ref_max is not None:
                cols["ref"].append(torch.from_numpy(reference_ratio(prep, b, h_q, ref_max)))
            asof.append(np.asarray(b["asof"], dtype=np.int64))
    finally:
        handle.remove()
    res = {k: torch.cat(v) for k, v in cols.items()}
    res["asof"] = np.concatenate(asof)
    return res


def crps_pair(logits: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """``0.5 * sum_ij w_i w_j A(mu_i - mu_j, sqrt(s_i^2 + s_j^2))`` in float64: the second term of ``dist.gmm_crps`` (the same
    operations on the same doubles), so that ``CRPS(z) = sum_i w_i A(z - mu_i, s_i) - crps_pair`` equals ``gmm_crps`` while
    the fit evaluates only the first, label-dependent term."""
    return D._crps_pair_term(logits.double(), mu.double(), sigma.double())


@torch.no_grad()
def score_rows(nets: Mapping[str, Net], prep: Prepared, panel, items: Sequence[tuple], dcfg: DataConfig, lcfg: LabelConfig,
               purge_ns: int, dev, batch_size: int = PASS_BATCH,
               xs_override: tuple[np.ndarray, np.ndarray] | None = None, *, external=None) -> dict:
    """sCRPS of several networks on the SAME rows through the ordinary batch path (one batch, built with the union of
    the networks' needs, feeds every network).  The mixtures are rescaled to the volatility standardisation and
    scored exactly as ``trainer.selection_pass`` / ``dense_diagnostic.model_rows`` do.  Returns ``L {name: f64[N,Q]}``,
    ``D {name: f64[N,Q]}`` (Brier scores for the SAME mixture's P(log return > 0), not a separately fitted classifier),
    ``V bool[N,Q]``, ``asof i64[N]``, ``group i64[N]`` (asset-class independent market code: ``tgt_cat`` group column of
    the first network) and ``xs_n i32[N]`` (zeros when the batch has none)."""
    if xs_override is not None:
        px, pn = (np.asarray(a) for a in xs_override)
        if px.ndim != 2 or px.shape[0] != len(items) or pn.shape != (len(items),):
            raise RelationalError("score_rows xs_override: row shape mismatch")
        if not np.isfinite(px).all() or not (pn >= 0).all():
            raise RelationalError("score_rows xs_override: peer stats must be finite and counts nonnegative")
    need: frozenset | None = frozenset()
    for net in nets.values():
        net.eval()
        n = net.batch_need()
        need = None if (n is None or need is None) else need | n
    cols_ = {int(n.xs_col) for n in nets.values()}
    if len(cols_) != 1:
        raise RelationalError(f"score_rows: all networks must group peers by the same category column, got {sorted(cols_)}")
    col = next(iter(nets.values())).xs_col
    d_q, h_q = eval_queries(dcfg)
    need_build = need
    if xs_override is None and len(items) > batch_size and dcfg.xs_stats and (
        need is None or ("xs_stat" in need and "xs_n" in need)
    ) and any(str(s).startswith("lead") for s in dcfg.xs_stat_names):
        px, pn, _ = xs_rows(prep, panel, dcfg, items)
        xs_override = (px, pn)
    if xs_override is not None:
        if not dcfg.xs_stats or len(dcfg.xs_stat_names) != px.shape[1] or (
            need is not None and ("xs_stat" not in need or "xs_n" not in need)
        ):
            raise RelationalError("score_rows xs_override: the batch lacks matching relational statistics")
        if need is not None:
            need_build = frozenset(k for k in need if k not in ("xs_stat", "xs_n"))
    L: dict = {k: [] for k in nets}
    DIRECTION: dict = {k: [] for k in nets}
    V, asof, group, xs_n = [], [], [], []
    use_dev_score = getattr(dev, "type", "cpu") == "cuda"
    for a in range(0, len(items), batch_size):
        CTL.poll("relational_selection")
        b = build_batch(prep, items[a:a + batch_size], panel, d_q, h_q, dcfg, exit_before_ns=int(purge_ns), augment=False,
                        placebo=False, with_labels=True, label_cfg=lcfg, need=need_build, external=external)
        if xs_override is not None:
            b["xs_stat"] = np.asarray(px[a:a + batch_size], dtype=np.float32)
            b["xs_n"] = np.asarray(pn[a:a + batch_size], dtype=np.int32)
        tb = T.batch_to_torch(b, dev)
        y = b["y"].astype(np.float64)
        scm = b["scale"].astype(np.float64)
        sc = T.protocol_scale(prep, b, h_q, scm)
        ok = (sc > 0) & (scm > 0)
        valid = b["y_valid"] & ok
        z = np.where(valid, y / np.where(sc > 0, sc, 1.0), 0.0)
        if use_dev_score:
            z_t = torch.from_numpy(np.ascontiguousarray(z)).to(device=dev, dtype=torch.float64)
            sc_t = torch.from_numpy(np.ascontiguousarray(np.where(ok, sc, 1.0))).to(device=dev, dtype=torch.float64)
            ok_t = torch.from_numpy(np.ascontiguousarray(ok)).to(device=dev)
        for name, net in nets.items():
            out = net(tb)
            if use_dev_score:
                lg_t = out["logits"].detach().double()
                mu_t = out["mu"].detach().double()
                sg_t = out["sigma"].detach().double()
                eff_t = tb["scale"].double() * out["scale_mult"].detach().double()
                ratio_t = torch.where(ok_t, eff_t / sc_t, torch.ones_like(sc_t))
                crps_t = D.gmm_crps(lg_t, mu_t * ratio_t.unsqueeze(-1), sg_t * ratio_t.unsqueeze(-1), z_t)
                L[name].append(crps_t.cpu().numpy())
                DIRECTION[name].append(D.gmm_brier_up(lg_t, mu_t, sg_t, z_t).cpu().numpy())
            else:
                w = torch.softmax(out["logits"].detach().double(), dim=-1).cpu().numpy()
                mu, sg = out["mu"].detach().double().cpu().numpy(), out["sigma"].detach().double().cpu().numpy()
                eff = effective_scale({"scale": scm}, out)
                ratio = np.where(ok, eff / np.where(ok, sc, 1.0), 1.0)
                L[name].append(D.gmm_crps_np(D._np_log_weights(w), mu * ratio[..., None], sg * ratio[..., None], z))
                # A positive common scale cancels at threshold zero, but a
                # scale-dependent drift has already changed mu in the network.
                wrong_side = np.where(y > 0., -1., 1.)
                p_wrong = np.sum(w * _normal_cdf(wrong_side[..., None] * mu / sg), axis=-1)
                DIRECTION[name].append(p_wrong ** 2)
        V.append(valid)
        asof.append(np.asarray(b["asof"], dtype=np.int64))
        group.append(np.asarray(b["tgt_cat"][:, col], dtype=np.int64))
        xs_n.append(np.asarray(b["xs_n"], dtype=np.int32) if "xs_n" in b else np.zeros(len(b["asof"]), dtype=np.int32))
    return {"L": {k: np.concatenate(v) for k, v in L.items()},
            "D": {k: np.concatenate(v) for k, v in DIRECTION.items()},
            "V": np.concatenate(V), "asof": np.concatenate(asof),
            "group": np.concatenate(group), "xs_n": np.concatenate(xs_n)}


# ================================================================================================= the fit
class RelBlock:
    """The hidden term of the relational block inside stage C (module docstring; L36): a float64 copy of the
    REL network's trunk on the fit device, its initial values (every fit starts from them), the term's bound, and -- set
    by the caller per row set -- the trunk's inputs ``x f32[N, n_in]``.  After a fit ``result`` holds the stored (float32)
    read-out ``R [n_groups, W, M]`` and trunk tensors."""

    def __init__(self, xs_module, dev):
        self.xs = xs_module
        self.dev = dev
        self.width = int(xs_module.hidden)
        self.bound = float(xs_module.bound)
        self.readout_scale = xs_module._readout_scale
        self.shape = tuple(int(v) for v in xs_module.R.shape)
        self.trunk = copy.deepcopy(xs_module.trunk).double().to(dev).eval()        # no dropout: a deterministic full-batch fit
        for p in self.trunk.parameters():
            p.requires_grad_(True)
        self.init = {k: v.detach().clone() for k, v in self.trunk.state_dict().items()}
        self.x: torch.Tensor | None = None
        self.l2: float | None = None             # the read-out's ridge (train.rel_hidden_l2); None = the loading's
        self.readouts = ("R", "loc_R") if getattr(xs_module, "loc_R", None) is not None else ("R",)
        self.result = self.empty_result()

    def empty_result(self) -> dict:
        return {"trunk": self.stored_trunk(), **{k: torch.zeros(self.shape, dtype=torch.float32) for k in self.readouts}}

    def reset(self) -> None:
        self.trunk.load_state_dict(self.init)

    def inputs(self, xs_stat, xs_n, own: torch.Tensor) -> torch.Tensor:
        """``x f32[N, n_in]`` of rows that all have the term: the module's own ``block_inputs`` (the bits of the forward)."""
        xs = torch.as_tensor(np.asarray(xs_stat), dtype=torch.float32)
        on = torch.ones(xs.shape[0], dtype=torch.bool)
        return self.xs.block_inputs(xs, on, torch.as_tensor(np.asarray(xs_n)), own.float()).float()

    def stored_trunk(self) -> dict:
        """The trunk's tensors as an artifact stores them (float32, CPU)."""
        return {k: v.detach().float().cpu() for k, v in self.trunk.state_dict().items()}

    def write(self, net_rel) -> None:
        """Copy the last fit's read-out and trunk into the REL network."""
        with torch.no_grad():
            for key in self.readouts:
                getattr(net_rel.xs, key).copy_(self.result[key])
            net_rel.xs.trunk.load_state_dict({k: v.to(net_rel.xs.R.device) for k, v in self.result["trunk"].items()})


def _fit_mask(cache: Mapping, mask) -> torch.Tensor | None:
    """Optional fitted queries; do not change the release loss when mask is absent."""
    if mask is None:
        return None
    m = torch.as_tensor(mask, dtype=torch.bool, device="cpu")
    if m.ndim != 1 or m.shape[0] != cache["valid"].shape[1] or not bool(m.any()):
        raise RelationalError("REL fit_query_mask must select >=1 configured evaluation query")
    return m


def _fit_rows(cache: Mapping, mask) -> torch.Tensor:
    """Only a label in the optimized query set can establish market support."""
    selected = _fit_mask(cache, mask)
    valid = cache["valid"]
    if selected is not None:
        valid = valid[:, selected.to(valid.device)]
    return valid.any(dim=1)


from .models.xs import TARGET_REL_LOC_STATS, UNSIGNED_REL_STATS


def cohort_residual_target(cache: Mapping, valid: torch.Tensor) -> torch.Tensor:
    """``train.rel_fit_direction_lbfgs``: per (row, query) the realised z = y / scale of the frozen base minus its mean
    over the valid rows of the same (as-of, market group) cohort, divided by the pooled sd of those residuals; 0 for
    cohorts of fewer than 3 valid rows.  Fixed (it does not depend on the loadings), so the cohort-coupled rank target
    becomes a per-row linear term and the full-batch chunked L-BFGS objective stays a plain sum."""
    y = cache["y"].double()
    sc = cache["scale"].double()
    v = valid.to(y.device)
    z = torch.where(v & (sc > 0), y / torch.where(sc > 0, sc, torch.ones_like(sc)), torch.zeros_like(y))
    asof = torch.as_tensor(cache["asof"]).to(torch.int64).cpu().numpy()
    grp = torch.as_tensor(cache["group"]).to(torch.int64).cpu().numpy()
    key = np.unique(np.stack([asof, grp], 1), axis=0, return_inverse=True)[1].reshape(-1)
    kt = torch.as_tensor(key, dtype=torch.int64, device=y.device)
    n_k = int(key.max()) + 1 if key.size else 0
    out = torch.zeros_like(z)
    count = z.new_zeros(())
    for q in range(z.shape[1]):
        vq = v[:, q].double()
        cnt = torch.zeros(n_k, dtype=torch.float64, device=y.device).index_add_(0, kt, vq)
        sm = torch.zeros(n_k, dtype=torch.float64, device=y.device).index_add_(0, kt, z[:, q] * vq)
        mean = sm / cnt.clamp_min(1.0)
        ok = (cnt[kt] >= 3) & v[:, q]
        out[:, q] = torch.where(ok, z[:, q] - mean[kt], torch.zeros_like(z[:, q]))
        # Zero is a valid residual (including ties at the cohort mean).
        count += ok.sum()
    sd = torch.sqrt((out * out).sum() / count.clamp_min(1)).clamp_min(1e-12)
    return (out / sd).float()


def fit_loadings(cache: Mapping, xs_stat: torch.Tensor, gidx: torch.Tensor, psi: torch.Tensor, *, n_fit_groups: int,
                 clip: float, w_nll: float, w_crps: float, l2: float, dev, chunk: int = FIT_CHUNK,
                 lbfgs: Mapping | None = None, block: dict | None = None, ref_max: float | None = None,
                 location: dict | None = None, w_brier: float = 0.0,
                 fit_query_mask: torch.Tensor | None = None,
                 nll_soft_cap: float = 0.0, nll_tail_tau: float = 2.0,
                 scale_stat_mask: torch.Tensor | None = None,
                 frozen_mask: torch.Tensor | None = None,
                 _before_by_group: np.ndarray | None = None) -> tuple:
    """Full-batch L-BFGS over the loadings of the trainable groups (module docstring, step 5).

    ``cache``: :func:`base_cache` restricted to the fit rows; ``xs_stat f32[N,S]``; ``gidx i64[N]`` = position of the
    row's group among the trainable groups; ``psi [Q,M]`` = the term-structure basis of the evaluation queries.
    Returns ``(P f64[n_fit_groups, S, M] on the CPU, info)`` with ``info = {loss_before, loss_after, n_rows, n_valid,
    iterations, evaluations}`` (the data loss without the ridge term; ``loss_after`` at the returned loadings).

    ``block`` (the hidden term, L36; ``None`` = the fit of the loadings alone, exactly as before): ``{"trunk":
    float64 module, "x": f32[N, n_in], "bound": float, "width": W, "live": bool[N] | None}``; the read-out ``R
    f64[n_fit_groups, W, M]`` (from 0) and the trunk are fitted with ``P`` by the same L-BFGS, the ridge covers ``R``, and
    ``block["R"]`` holds the fitted read-out (detached, CPU) on return."""
    n, s_dim, m_dim = int(xs_stat.shape[0]), int(xs_stat.shape[1]), int(psi.shape[1])
    fit_mask = _fit_mask(cache, fit_query_mask)
    v_dev = cache["valid"].device
    fit_mask_v = None if fit_mask is None else (fit_mask if fit_mask.device == v_dev else fit_mask.to(v_dev))
    valid_fit = cache["valid"] if fit_mask_v is None else (cache["valid"] & fit_mask_v.unsqueeze(0))
    n_valid = int(valid_fit.sum())
    P = torch.zeros(n_fit_groups, s_dim, m_dim, dtype=torch.float64, device=dev, requires_grad=True)
    info = {"n_rows": int(valid_fit.any(dim=1).sum()), "n_valid": n_valid, "iterations": 0, "evaluations": 0}
    if block is not None:
        readouts = block.get("readouts", ("R",))
        if "loc_R" in readouts and location is None:
            raise RelationalError("hidden location requires the REL location term")
        for key in readouts:
            block[key] = torch.zeros(n_fit_groups, int(block["width"]), m_dim, dtype=torch.float64, device=dev,
                                     requires_grad=True)
    xs_g_mean = None
    scale_mask = (None if scale_stat_mask is None else
                  scale_stat_mask.to(device=dev, dtype=torch.float64).reshape(1, s_dim, 1))
    loc_mask = None
    scale_l2 = float(l2)
    scale_mean_l2 = 0.0
    loc_feat_mean_l2 = 0.0
    if location is not None:
        location["P"] = torch.zeros(n_fit_groups, s_dim, m_dim, dtype=torch.float64, device=dev, requires_grad=True)
        if location.get("scale_mask") is not None:
            location_scale_mask = torch.as_tensor(location["scale_mask"], dtype=torch.float64,
                                                  device=dev).view(1, s_dim, 1)
            scale_mask = location_scale_mask if scale_mask is None else scale_mask * location_scale_mask
        if location.get("loc_mask") is not None:
            loc_mask = torch.as_tensor(location["loc_mask"], dtype=torch.float64, device=dev).view(1, s_dim, 1)
        scale_l2 = float(location.get("scale_l2", l2))
        scale_mean_l2 = float(location.get("scale_mean_l2", 0.0))
        loc_feat_mean_l2 = float(location.get("loc_feat_mean_l2", 0.0))
        if n > 0 and n_fit_groups > 0:
            xs_g_mean = torch.zeros(n_fit_groups, s_dim, dtype=torch.float64, device=dev)
            row_live = valid_fit.any(dim=1).to(dev)
            if frozen_mask is not None:
                row_live = row_live & ~frozen_mask.to(dev).bool()
            xs_d = torch.where(row_live.unsqueeze(-1), xs_stat.to(dev, dtype=torch.float64), 0.0)
            g_d = gidx.to(dev)
            for g_i in range(n_fit_groups):
                m_g = (g_d == g_i) & row_live
                if bool(m_g.any()):
                    xs_g_mean[g_i] = xs_d[m_g].mean(dim=0)
        if float(location.get("ic_weight", 0.0)) > 0.0 and n > 0:
            # Rejected markets stay in the base loss, but must not change
            # the residual scale (and hence the IC gradient) of admitted ones.
            live = valid_fit if frozen_mask is None else valid_fit & ~frozen_mask.to(valid_fit.device)[:, None]
            location["ytil"] = cohort_residual_target(cache, live)
        if location.get("conditional", False):
            if "own" not in location or tuple(location["own"].shape) != (n,):
                raise RelationalError("conditional REL location requires the target's own return for every fit row")
            location["Q"] = torch.zeros(n_fit_groups, s_dim, m_dim, dtype=torch.float64, device=dev,
                                        requires_grad=True)
    if n == 0 or n_valid == 0 or n_fit_groups == 0:
        info.update(loss_before=None, loss_after=None)
        if block is not None:
            for key in readouts:
                block[key] = block[key].detach().cpu()
        if location is not None:
            location.pop("ytil", None)
            location["P"] = location["P"].detach().cpu()
            if "Q" in location:
                location["Q"] = location["Q"].detach().cpu()
        return P.detach().cpu(), info
    kw = dict(clip=clip, w_nll=w_nll, w_crps=w_crps, dev=dev, chunk=chunk, block=block, ref_max=ref_max)
    if fit_mask is not None:
        kw["fit_query_mask"] = fit_mask
    if location is not None:
        kw["location"] = location
    if w_brier > 0.0:
        kw["w_brier"] = float(w_brier)
    if nll_soft_cap > 0.0:
        kw["nll_soft_cap"] = float(nll_soft_cap)
        kw["nll_tail_tau"] = float(nll_tail_tau)
    # Keep the row-wise contraction, including for a single fitted group.
    # GEMM changes floating-point reductions and L-BFGS trajectories: algebraic
    # equivalence does not preserve saved loadings, admission reports or model IDs.
    # Pre-stage fit tensors on GPU dev once so repeated L-BFGS closure evals avoid H2D copies and syncs.
    staged_cache = cache
    staged_xs = xs_stat
    staged_gidx = gidx
    staged_psi = psi.to(dev).double()
    staged_mask = None if fit_mask is None else fit_mask.to(dev)
    approx_bytes = sum(
        int(v.numel()) * (8 if v.dtype != torch.bool else 1)
        for v in (*cache.values(), xs_stat)
        if torch.is_tensor(v)
    )
    if getattr(dev, "type", "cpu") != "cpu" and approx_bytes <= 512 * 1024 * 1024:
        sc = {}
        for k, v in cache.items():
            if not torch.is_tensor(v):
                continue
            if k in ("logits", "mu", "sigma", "f", "scale", "y", "pair", "ref", "loading_gain", "scale_reserve"):
                sc[k] = v.to(dev, dtype=torch.float64)
            elif k == "valid":
                sc[k] = v.to(dev)
            else:
                sc[k] = v
        staged_cache = sc
        staged_xs = xs_stat.to(dev, dtype=torch.float64)
        staged_gidx = gidx.to(dev)
        if block is not None and torch.is_tensor(block.get("x")):
            block["x"] = block["x"].to(dev, dtype=torch.float64)
        if block is not None and torch.is_tensor(block.get("live")):
            block["live"] = block["live"].to(dev)
        if location is not None and "own" in location and torch.is_tensor(location["own"]):
            location["own"] = location["own"].to(dev, dtype=torch.float64)
    kw_fast = {**kw, "_psi64": staged_psi, "_mask_dev": staged_mask}
    info["loss_before"] = data_loss(staged_cache, staged_xs, staged_gidx, staged_psi, P.detach(),
                                    _by_group=_before_by_group, **kw_fast)
    params = [P] if block is None else [P, *(block[k] for k in readouts), *block["trunk"].parameters()]
    if location is not None:
        params.append(location["P"])
        if "Q" in location:
            params.append(location["Q"])
    from .training_runtime import fit_optimizer
    opt = fit_optimizer(torch.optim.LBFGS)(params, **dict(LBFGS if lbfgs is None else lbfgs))
    evals = [0]

    def closure():
        CTL.poll("relational_fit")           # every L-BFGS evaluation (rmf.controls; no-op without)
        opt.zero_grad()
        val = data_loss(staged_cache, staged_xs, staged_gidx, staged_psi, P, backward=True, **kw_fast)
        reg = scale_l2 * P.square().sum()
        if xs_g_mean is not None and scale_mean_l2 > 0.0:
            s_drift = torch.einsum("gs,gsm->gm", xs_g_mean, P)
            s_feat = xs_g_mean.unsqueeze(-1) * P
            reg = reg + 0.5 * scale_mean_l2 * (s_drift.square().sum() + s_feat.square().sum())
        if block is not None:                    # the ridge covers the read-out of the hidden term as well
            for key in readouts:
                reg = reg + float(block.get("l2", l2)) * block[key].square().sum()
        if location is not None:
            loc_l2 = float(location.get("l2", l2))
            reg = reg + loc_l2 * location["P"].square().sum()
            if xs_g_mean is not None:
                mean_drift = torch.einsum("gs,gsm->gm", xs_g_mean, location["P"])
                reg = reg + max(0.5, 10.0 * loc_l2) * mean_drift.square().sum()
                if loc_feat_mean_l2 > 0.0:
                    l_feat = xs_g_mean.unsqueeze(-1) * location["P"]
                    reg = reg + 0.5 * loc_feat_mean_l2 * l_feat.square().sum()
            if "Q" in location:
                reg = reg + loc_l2 * location["Q"].square().sum()
        reg.backward()
        if scale_mask is not None and P.grad is not None:
            P.grad.mul_(scale_mask)
        if loc_mask is not None and location is not None and location["P"].grad is not None:
            location["P"].grad.mul_(loc_mask)
            if "Q" in location and location["Q"].grad is not None:
                location["Q"].grad.mul_(loc_mask)
        evals[0] += 1
        return torch.tensor(val, dtype=torch.float64, device=dev) + reg.detach()

    opt.step(closure)
    if scale_mask is not None:
        with torch.no_grad():
            P.mul_(scale_mask)
    if loc_mask is not None and location is not None:
        with torch.no_grad():
            location["P"].mul_(loc_mask)
            if "Q" in location:
                location["Q"].mul_(loc_mask)
    info["iterations"] = int(next(iter(opt.state.values())).get("n_iter", 0)) if opt.state else 0
    info["evaluations"] = int(evals[0])
    out = P.detach().cpu()
    if not bool(torch.isfinite(out).all()):
        raise FloatingPointError("non-finite relational loadings")
    if location is not None:
        location.pop("ytil", None)          # bound to this fit's rows: never reused on another cache
        location["P"] = location["P"].detach().cpu()
        if not bool(torch.isfinite(location["P"]).all()):
            raise FloatingPointError("non-finite relational location coefficients")
        if "Q" in location:
            location["Q"] = location["Q"].detach().cpu()
            if not bool(torch.isfinite(location["Q"]).all()):
                raise FloatingPointError("non-finite target-conditioned relational location coefficients")
    if block is not None:
        for key in readouts:
            block[key] = block[key].detach().cpu()
        if not (all(bool(torch.isfinite(block[k]).all()) for k in readouts)
                and all(bool(torch.isfinite(p).all()) for p in block["trunk"].parameters())):
            raise FloatingPointError("non-finite relational hidden term")
    info["loss_after"] = data_loss(staged_cache, staged_xs, staged_gidx, staged_psi, out, **kw_fast)
    return out, info


def loss_ref_max(tcfg: Mapping) -> float | None:
    """The clamp bound of ``train.loss_scale="reference"`` (``rmf.loss_options``), ``None`` under the default ``"model"``.
    ``train.w_brier`` is optional. Signed location coefficients and return-unit drift
    can both change direction probabilities during the frozen fit."""
    try:
        return loss_options(tcfg)["ref_max"]
    except ValueError as exc:
        raise RelationalError(str(exc)) from None


def _replay_location(cache, sl, lg, mu, valid, scale, mult, shift):
    """Replay only common translations. They preserve the cached CRPS pair term.

    Frozen fitting uses the derivative of the actual scalar objective for L-BFGS,
    including the scale-dependent drift. Joint training keeps its stop-gradient.
    """
    def take(key):
        x = cache[key][sl].to(mu)
        return torch.where(valid, x, 0.)

    bound = cache["mu_bound"][sl].to(mu)
    def limited(delta, mean):
        return delta.clamp(min=(-bound - mean).clamp_max(0.), max=(bound - mean).clamp_min(0.))

    if "_before_finish" in cache:
        before = cache["_before_finish"][sl].to(mu)
        mu = torch.where(valid.unsqueeze(-1), before, 0.)
    if shift is not None:
        if "_early_dir" in cache:
            mean, delta = take("_early_mean"), take("_early_dir")
            shift = shift + (limited(delta, mean + shift) - limited(delta, mean))
        if "unit_factor" in cache:
            factor = torch.where(valid, cache["unit_factor"][sl].to(mu), 1.)
            m = take("_unit_mean")
            change = (m + shift / factor).clamp(-bound, bound) - m.clamp(-bound, bound)
            shift = torch.where(cache["_unit_live"][sl].to(mu.device), change, shift)
        mu = mu + shift.unsqueeze(-1)
    if "_before_finish" not in cache:
        return mu
    weights = lg.softmax(-1)
    if "drift" in cache or "_requested_lag" in cache:
        delta = torch.zeros_like(mult)
        if "drift" in cache:
            from .models.dir_extras import ReturnDrift
            ref, a, b = cache["drift"][sl].to(mu).split(1, dim=-1)
            h = take("drift_h").clamp_min(1.)
            delta = ReturnDrift.project(scale * mult, h, valid, ref, a, b)
        if "_requested_lag" in cache:
            delta = delta + take("_requested_lag")
        mu = mu + limited(delta, (weights * mu).sum(-1)).unsqueeze(-1)
    if "_requested_direction" in cache:
        mu = mu + limited(take("_requested_direction"), (weights * mu).sum(-1)).unsqueeze(-1)
    return mu


def data_loss(cache: Mapping, xs_stat: torch.Tensor, gidx: torch.Tensor, psi: torch.Tensor, P: torch.Tensor, *,
              clip: float, w_nll: float, w_crps: float, dev, chunk: int = FIT_CHUNK, backward: bool = False,
              block: dict | None = None, ref_max: float | None = None, location: dict | None = None,
              w_brier: float = 0.0, fit_query_mask: torch.Tensor | None = None,
              single_group_fast: bool = False, _psi64: torch.Tensor | None = None,
              _mask_dev: torch.Tensor | None = None, _by_group: np.ndarray | None = None,
              nll_soft_cap: float = 0.0, nll_tail_tau: float = 2.0) -> float | None:
    """The data term of the stage-C loss at the loadings ``P [n_fit_groups, S, M]`` (module docstring, step 5): the sum
    over fixed row chunks, in a fixed order, of the chunk's share of the mean over the valid (row, query).  With
    ``backward`` the gradient accumulates in ``P.grad``.  ``None`` without a valid row.  ``block`` (L36;
    :func:`fit_loadings`): the hidden term ``bound * tanh((trunk(x) . R[g]) . psi / bound)`` is added to the linear term
    (exactly 0 on the rows whose ``live`` entry is False); with ``backward`` its gradients accumulate in ``R`` and in the
    trunk's parameters.  ``ref_max`` (``train.loss_scale="reference"``; ``rmf.loss_options``): the loss in the selection's
    standardisation with the cache's ``ref`` column ``r`` (:func:`base_cache`): ``NLL + log mult + log r``,
    ``CRPS * mult * r``; ``r`` does not depend on the loadings."""
    mask = _fit_mask(cache, fit_query_mask)
    n = int(xs_stat.shape[0])
    mask_dev = _mask_dev if _mask_dev is not None else (None if mask is None else mask.to(dev))
    v_dev = cache["valid"].device
    mask_valid = None if mask is None else (mask if mask.device == v_dev else mask.to(v_dev))
    n_valid = int((cache["valid"] if mask_valid is None else cache["valid"] & mask_valid.unsqueeze(0)).sum())
    if n == 0 or n_valid == 0:
        return None
    if ref_max is not None and "ref" not in cache:
        raise RelationalError("train.loss_scale='reference' needs the ratio column of base_cache(..., ref_max=...)")
    psi64 = _psi64 if _psi64 is not None else psi.to(dev).double()
    p = P if backward else P.detach().to(dev, dtype=torch.float64)
    r_loc = r_cond = None
    if location is not None:
        r_loc = location["P"] if backward else location["P"].detach().to(dev, dtype=torch.float64)
        if "Q" in location:
            if "own" not in location or tuple(location["own"].shape) != (n,):
                raise RelationalError("conditional REL location needs own [N] for data_loss")
            r_cond = location["Q"] if backward else location["Q"].detach().to(dev, dtype=torch.float64)
    r_hid = r_hid_loc = None
    if block is not None:
        r_hid = block["R"] if backward else block["R"].detach().to(dev, dtype=torch.float64)
        if "loc_R" in block:
            r_hid_loc = block["loc_R"] if backward else block["loc_R"].detach().to(dev, dtype=torch.float64)
    on_cuda = getattr(dev, "type", "cpu") == "cuda"
    total = 0.0
    total_t = torch.zeros((), dtype=torch.float64, device=dev) if on_cuda else None
    with torch.set_grad_enabled(backward):
        for a in range(0, n, chunk):
            sl = slice(a, a + chunk)
            lg = cache["logits"][sl] if (cache["logits"].device == dev and cache["logits"].dtype == torch.float64) else cache["logits"][sl].to(dev, dtype=torch.float64)
            mu = cache["mu"][sl] if (cache["mu"].device == dev and cache["mu"].dtype == torch.float64) else cache["mu"][sl].to(dev, dtype=torch.float64)
            sg = cache["sigma"][sl] if (cache["sigma"].device == dev and cache["sigma"].dtype == torch.float64) else cache["sigma"][sl].to(dev, dtype=torch.float64)
            f0 = cache["f"][sl] if (cache["f"].device == dev and cache["f"].dtype == torch.float64) else cache["f"][sl].to(dev, dtype=torch.float64)
            sc = cache["scale"][sl] if (cache["scale"].device == dev and cache["scale"].dtype == torch.float64) else cache["scale"][sl].to(dev, dtype=torch.float64)
            y = cache["y"][sl] if (cache["y"].device == dev and cache["y"].dtype == torch.float64) else cache["y"][sl].to(dev, dtype=torch.float64)
            v = cache["valid"][sl] if cache["valid"].device == dev else cache["valid"][sl].to(dev)
            if mask_dev is not None:
                v = v & mask_dev.unsqueeze(0)
            # Omitted labels/queries have no objective or gradient. Mask
            # their cached operands BEFORE evaluating the density and scale.
            # A final product with v cannot remove NaN or its derivative.
            row_live = v.any(dim=1)
            lg = torch.where(v.unsqueeze(-1), lg, torch.zeros_like(lg))
            mu = torch.where(v.unsqueeze(-1), mu, torch.zeros_like(mu))
            sg = torch.where(v.unsqueeze(-1), sg, torch.ones_like(sg))
            f0 = torch.where(v, f0, torch.zeros_like(f0))
            sc = torch.where(v, sc, torch.ones_like(sc))
            y = torch.where(v, y, torch.zeros_like(y))
            xs_c = xs_stat[sl] if (xs_stat.device == dev and xs_stat.dtype == torch.float64) else xs_stat[sl].to(dev, dtype=torch.float64)
            xs_c = torch.where(row_live.unsqueeze(-1), xs_c, torch.zeros_like(xs_c))
            gidx_c = gidx[sl] if gidx.device == dev else gidx[sl].to(dev)
            if single_group_fast:
                term = (xs_c @ p[0]) @ psi64.T
            else:
                term = torch.einsum("ns,nsm->nm", xs_c, p[gidx_c]) @ psi64.T
            if block is not None:
                bx_c = block["x"][sl] if (block["x"].device == dev and block["x"].dtype == torch.float64) else block["x"][sl].to(dev, dtype=torch.float64)
                bx_c = torch.where(row_live.unsqueeze(-1), bx_c, torch.zeros_like(bx_c))
                u = block["trunk"](bx_c)
                coef_h = (u @ r_hid[0] if single_group_fast else
                          torch.einsum("nw,nwm->nm", u, r_hid[gidx_c]))
                readout_scale = block.get("readout_scale", 1.0)
                if readout_scale != 1.0:
                    coef_h = coef_h * readout_scale
                hid_proj = coef_h @ psi64.T
                hid = bounded(hid_proj, float(block["bound"]))
                if block.get("live") is not None:
                    bl_c = block["live"][sl] if block["live"].device == dev else block["live"][sl].to(dev)
                    hid = torch.where(bl_c.unsqueeze(-1), hid, torch.zeros_like(hid))
                term = term + hid
            if "loading_gain" in cache:
                term = term * torch.where(v, cache["loading_gain"][sl].to(term), 0.)
            mult = torch.exp(torch.clamp(f0 + torch.where(v, term, torch.zeros_like(term)), -clip, clip))
            if "unit_factor" in cache:
                # Match the post-shift variance transfer and second clamp in Net.
                factor = cache["unit_factor"][sl].to(dev, dtype=torch.float64)
                mult = (mult * torch.where(v, factor, 1.)).clamp(math.exp(-clip), math.exp(clip))
            if location is not None:
                if single_group_fast:
                    raw_loc = (xs_c @ r_loc[0]) @ psi64.T
                else:
                    raw_loc = torch.einsum("ns,nsm->nm", xs_c, r_loc[gidx_c]) @ psi64.T
                if r_cond is not None:
                    own_raw = location["own"][sl] if (location["own"].device == dev and location["own"].dtype == torch.float64) else location["own"][sl].to(dev, dtype=torch.float64)
                    own = torch.tanh(torch.where(row_live, own_raw, torch.zeros_like(own_raw)))
                    cx = xs_c * own.unsqueeze(-1)
                    raw_loc = raw_loc + ((cx @ r_cond[0]) @ psi64.T if single_group_fast else
                        (torch.einsum("ns,nsm->nm", cx, r_cond[gidx_c]) @ psi64.T))
                if r_hid_loc is not None:
                    # Same trunk, separate signed readout. Bound the sum once, as in XsTerm.location.
                    coeff = (u @ r_hid_loc[0] if single_group_fast else
                             torch.einsum("nw,nwm->nm", u, r_hid_loc[gidx_c]))
                    if block.get("live") is not None:
                        coeff = torch.where(bl_c.unsqueeze(-1), coeff, torch.zeros_like(coeff))
                    raw_loc = raw_loc + (readout_scale * coeff) @ psi64.T
                # Common translation preserves the GMM pair term cache: mu_i - mu_j is unchanged.
                raw_loc = torch.where(v, raw_loc, torch.zeros_like(raw_loc))
                loc_shift = bounded(raw_loc, float(location["bound"]))
            if "mu_bound" in cache:
                mu = _replay_location(cache, sl, lg, mu, v, sc, mult, loc_shift if location is not None else None)
            elif location is not None:
                mu = mu + loc_shift.unsqueeze(-1)
            if "scale_reserve" in cache:
                factor = cache["scale_reserve"][sl].to(mult)
                mult = (mult * torch.where(v, factor, 1.)).clamp_max(math.exp(clip))
            eff = sc * mult
            z = torch.where(v, y / torch.where(eff > 0, eff, torch.ones_like(eff)), torch.zeros_like(y))
            crps = None
            if w_crps:
                # dist.gmm_crps with its label-free pair term taken from the cache (crps_pair).
                pair_c = cache["pair"][sl] if cache["pair"].device == dev else cache["pair"][sl].to(dev)
                pair_c = torch.where(v, pair_c, torch.zeros_like(pair_c))
                crps = D._crps_observation_term(lg, mu, sg, z) - pair_c
            rr = None
            if ref_max is not None:
                rr = cache["ref"][sl] if (cache["ref"].device == dev and cache["ref"].dtype == torch.float64) else cache["ref"][sl].to(dev, dtype=torch.float64)
                rr = torch.where(v, rr, torch.ones_like(rr))
            per = 0.0
            if w_nll:
                nll_z = D.gmm_nll(lg, mu, sg, z)
                if nll_soft_cap > 0.0:
                    nll_z = temper_nll_z(nll_z, nll_soft_cap, nll_tail_tau)
                nll = nll_z + torch.log(mult)
                per = w_nll * (nll if rr is None else nll + torch.log(rr))
            if crps is not None:
                scaled = w_crps * crps * mult
                per = per + (scaled if rr is None else scaled * rr)
            if w_brier > 0.0:
                per = per + float(w_brier) * D.gmm_brier_up(lg, mu, sg, y)
            if location is not None and location.get("ytil") is not None:
                # train.rel_fit_direction_lbfgs: - ic_weight * shift * (cohort-residual z): the linear (covariance) form
                # of the within-cohort rank IC of the location shift; the ridge on P and the tanh bound keep it finite
                yt = location["ytil"][sl].to(dev, dtype=torch.float64)
                per = per - float(location["ic_weight"]) * loc_shift * torch.where(v, yt, 0.)
            losses = torch.where(v, per, torch.zeros_like(per))
            part = losses.sum() / n_valid
            if _by_group is not None:
                # Only before/after fitting, never during a closure. Keep the
                # original market codes (frozen rows share a dummy loading).
                codes = cache["group"][sl].cpu().numpy()
                _by_group += np.bincount(codes, weights=losses.detach().sum(1).cpu().numpy(),
                                         minlength=len(_by_group)) / n_valid
            if backward:
                part.backward()
            if total_t is not None:
                total_t = total_t + part.detach()
            else:
                total += float(part.detach())
    return float(total_t) if total_t is not None else total


NO_FIT = {"n_rows": 0, "n_valid": 0, "iterations": 0, "evaluations": 0, "loss_before": None, "loss_after": None}


def fit_stage(cache: Mapping | None, xs_live: torch.Tensor | None, n_groups: int, row_groups: Sequence[int],
              fit_groups: Sequence[int], psi: torch.Tensor, shape: tuple, *, l2: float, lbfgs: Mapping | None,
              kw: Mapping, block: RelBlock | None = None, location: dict | None = None) -> tuple:
    """One stage-C fit (module docstring, step 5): ``(B f32[shape] with zeros outside fit_groups, fit record)``.

    ``cache`` / ``xs_live``: :func:`base_cache` and the statistics of the same rows.  ``row_groups``: the market groups
    whose rows form the loss (the support rule); ``fit_groups`` (a subset of them): the groups whose loading is fitted.
    The rows of a group of ``row_groups`` that is not fitted stay in the mean with their loading frozen at exactly 0
    (their statistics are zeroed: a constant of the objective, a gradient of exactly 0), so the objective of the fitted
    groups does not depend on which other supported groups are frozen.  ``fit_groups == row_groups`` is the fit as it
    always was.  ``kw``: ``clip, w_nll, w_crps, dev, chunk`` of :func:`data_loss`.

    ``block`` (:class:`RelBlock`; L36): the hidden term is fitted with the loadings -- its ``x`` holds the
    trunk's inputs of the rows of ``cache``; the fit starts from the trunk's initial values; a frozen row's hidden term
    is exactly 0 like its loading.  ``block.result`` then holds the stored read-out (zeros outside ``fit_groups``) and
    trunk; without a fitted group the read-out is 0 and the trunk keeps its initial values."""
    B = torch.zeros(tuple(int(x) for x in shape), dtype=torch.float32)
    fit = dict(NO_FIT)
    if block is not None:
        block.reset()
        block.result = block.empty_result()
    if location is not None:
        location["result"] = torch.zeros(location["shape"], dtype=torch.float32)
        if location.get("conditional", False):
            location["result_c"] = torch.zeros(location["shape"], dtype=torch.float32)
    if fit_groups:
        if not set(int(g) for g in fit_groups) <= set(int(g) for g in row_groups):
            raise RelationalError("internal: a fitted group is not among the groups of the loss rows")
        in_rows = torch.zeros(n_groups, dtype=torch.bool)
        in_rows[torch.tensor(list(row_groups))] = True
        pos = torch.full((n_groups,), -1, dtype=torch.int64)
        pos[torch.tensor(list(fit_groups))] = torch.arange(len(fit_groups))
        rows = torch.nonzero(in_rows[cache["group"]] & cache["valid"].any(dim=1)).flatten()
        sub = {k: v[rows] for k, v in cache.items() if torch.is_tensor(v)}
        xs_fit = xs_live[rows]
        gidx = pos[sub["group"]]
        frozen = gidx < 0
        blk = None
        if block is not None:
            blk = {"trunk": block.trunk, "x": block.x[rows], "bound": block.bound, "width": block.width,
                   "readout_scale": block.readout_scale, "readouts": block.readouts,
                   "live": ~frozen if bool(frozen.any()) else None, "l2": float(l2) if block.l2 is None else block.l2}
        if bool(frozen.any()):                               # supported, not fitted: in the mean, loading exactly 0
            xs_fit = torch.where(frozen.unsqueeze(-1), torch.zeros((), dtype=xs_fit.dtype), xs_fit)
            gidx = gidx.clamp(min=0)
        loc = None if location is None else {
            k: location[k] for k in ("bound", "l2", "loc_mask", "scale_mask", "scale_l2", "scale_mean_l2", "loc_feat_mean_l2")
            if k in location
        }
        if loc is not None:
            loc["bound"] = float(loc["bound"])
            loc["l2"] = float(loc.get("l2", l2))
            if float(location.get("ic_weight", 0.)) > 0.:
                # base_cache stores timestamps as a NumPy vector. The tensor
                # subset above would drop them, breaking cohort alignment.
                if "asof" not in cache:
                    raise RelationalError("REL direction fitting requires as-of timestamps")
                sub["asof"] = torch.as_tensor(cache["asof"], dtype=torch.int64)[rows]
                loc["ic_weight"] = float(location["ic_weight"])
        if loc is not None and location.get("conditional", False):
            if "own" not in sub:
                raise RelationalError("conditional REL location needs the cached own state")
            loc["conditional"] = True
            loc["own"] = sub["own"][:, 0]
        loc_kw = {} if loc is None else {"location": loc}
        kw = dict(kw)
        # Project the linear fit onto the exact same columns that XsTerm reads.
        scale_stat_mask = kw.pop("scale_stat_mask", None)
        frozen_rows = frozen if bool(frozen.any()) else None
        if len(fit_groups) > 1:
            before = np.zeros(n_groups)
            loc_kw["_before_by_group"] = before
        if blk is None:
            P, fit = fit_loadings(sub, xs_fit, gidx, psi, n_fit_groups=len(fit_groups), l2=l2, lbfgs=lbfgs,
                                  scale_stat_mask=scale_stat_mask, frozen_mask=frozen_rows, **loc_kw, **kw)
        else:
            P, fit = fit_loadings(sub, xs_fit, gidx, psi, n_fit_groups=len(fit_groups), l2=l2, lbfgs=lbfgs, block=blk,
                                  scale_stat_mask=scale_stat_mask, frozen_mask=frozen_rows, **loc_kw, **kw)
        B[torch.tensor(list(fit_groups))] = P.float()
        if loc is not None:
            location["result"][torch.tensor(list(fit_groups))] = loc["P"].float()
            saved_loc = {"P": location["result"][torch.tensor(list(fit_groups))].double(), "bound": loc["bound"]}
            if "Q" in loc:
                location["result_c"][torch.tensor(list(fit_groups))] = loc["Q"].float()
                saved_loc["Q"] = location["result_c"][torch.tensor(list(fit_groups))].double()
                saved_loc["own"] = loc["own"]
            loc_kw = {"location": saved_loc}
        loc_kw.pop("_before_by_group", None)
        if len(fit_groups) > 1:
            after = np.zeros(n_groups)
            loc_kw["_by_group"] = after
        # the reported "after" loss is the loss AT THE STORED float32 loadings
        if blk is None:
            fit["loss_after"] = data_loss(sub, xs_fit, gidx, psi, B[torch.tensor(list(fit_groups))].double(),
                                          **loc_kw, **kw)
        else:                                                # ... and at the stored float32 read-out and trunk
            ids = torch.tensor(list(fit_groups))
            for key in block.readouts:
                block.result[key][ids] = blk[key].float()
                blk[key] = block.result[key][ids].double()
            block.result["trunk"] = block.stored_trunk()
            block.trunk.load_state_dict({k: v.double() for k, v in block.result["trunk"].items()})
            fit["loss_after"] = data_loss(sub, xs_fit, gidx, psi, B[torch.tensor(list(fit_groups))].double(), block=blk,
                                          **loc_kw, **kw)
        if len(fit_groups) > 1:
            fit["_group_gain"] = {int(g): float(before[g] - after[g]) for g in fit_groups}
    return B, fit


def _retain_fit_loss(fit, retained):
    """Rejected loadings are exactly zero. Restore their shares of the base loss."""
    if not retained:
        fit["loss_after"] = fit["loss_before"]
    elif "_group_gain" in fit and len(retained) < len(fit["_group_gain"]):
        fit["loss_after"] = fit["loss_before"] - math.fsum(fit["_group_gain"][int(g)] for g in retained)


# ================================================================================================= forward gate
GATE_RULE = ("blocks = equal calendar blocks of [train_start, train_end) (calibration.forward_block_edges); fold j: "
             "loadings fitted on the dense training rows with asof < edge_j, labels purged at edge_j (same support rule, "
             "L-BFGS and rel_l2), scored on the dense training rows of block j+1 (labels purged at train_end) against the "
             "SELF parent (sCRPS, primary weights); per market the held-out rows of all folds are pooled (a fold without a "
             "fitted loading contributes its exact zeros); admitted iff fitted in >= 1 fold and pooled diff < -se_mult * SE "
             "(SE clustered in block_days-day blocks)")


DIRECTION_MODES = ("off", "no_worse", "improve")


def direction_accepts(stats: Mapping | None, *, mode: str, se_mult: float) -> bool:
    """An OPTIONAL extra Stage-C gate, not a production proof or a two-sided noninferiority test.

    no_worse: observed paired up-event Brier REL-SELF <= 0, with no confidence claim.
    improve: a negative paired Brier difference that clears the SAME block-SE threshold as sCRPS.
    No usable scores never result in admission. Only already matured, correctly purged labels are scored.
    """
    if mode not in DIRECTION_MODES:
        raise RelationalError(f"unknown directional gate {mode!r}; allowed {DIRECTION_MODES}")
    if mode == "off":
        return True
    if not stats or stats.get("diff") is None or not math.isfinite(float(stats["diff"])):
        return False
    if mode == "no_worse":
        return float(stats["diff"]) <= 0.0
    return (stats.get("se") is not None and math.isfinite(float(stats["se"]))
            and float(stats["se"]) >= 0.0 and float(stats["diff"]) < -float(se_mult) * float(stats["se"]))


def gate_options(tcfg: Mapping) -> dict:
    """``train.rel_forward_gate`` and its three settings (a config written before the keys reads as the gate off)."""
    o = {"on": bool(tcfg.get("rel_forward_gate", False)), "blocks": int(tcfg.get("rel_gate_blocks", 3)),
         "se_mult": float(tcfg.get("rel_gate_se_mult", 1.0)), "block_days": int(tcfg.get("rel_gate_block_days", BLOCK_DAYS))}
    schedule = str(tcfg.get("rel_gate_schedule", "equal"))
    if schedule not in ("equal", "coverage"):
        raise RelationalError("train.rel_gate_schedule must be equal or coverage")
    if schedule == "coverage":
        if not o["on"] or holdout_fraction(tcfg) > 0 or o["blocks"] < 3:
            raise RelationalError("coverage gate needs forward_gate, >=3 blocks and no separate holdout")
        if str(tcfg.get("rel_selection_guard", "off")) == "off":
            raise RelationalError("coverage gate needs an independent selection guard")
        o["schedule"] = "coverage"
    direction = str(tcfg.get("rel_gate_direction", "off"))
    if direction not in DIRECTION_MODES:
        raise RelationalError(f"train.rel_gate_direction must be one of {DIRECTION_MODES}")
    if direction != "off":
        if not o["on"]:
            raise RelationalError("train.rel_gate_direction requires train.rel_forward_gate=true")
        o["direction"] = direction
    placebo_days = int(tcfg.get("rel_gate_placebo_days", 0))
    if placebo_days:
        if not o["on"] or holdout_fraction(tcfg) == 0.0:
            raise RelationalError("train.rel_gate_placebo_days needs a frozen-base REL holdout gate")
        o["placebo_days"] = placebo_days
    if o["blocks"] < 2 or o["block_days"] < 1 or not (o["se_mult"] >= 0.0 and math.isfinite(o["se_mult"])):
        raise RelationalError(f"train.rel_gate_blocks >= 2, train.rel_gate_block_days >= 1 and a finite "
                              f"train.rel_gate_se_mult >= 0 are needed, got {o}")
    return o


def forward_gate(net_self: Net, net_rel: Net, prep: Prepared, panel, train_items: Sequence[tuple], xs_stat: np.ndarray,
                 has: np.ndarray, grp: np.ndarray, dcfg: DataConfig, lcfg: LabelConfig, *, train_span: tuple, blocks: int,
                 se_mult: float, block_days: int, min_rows: int, names: Mapping, stats: Sequence[str], wq: np.ndarray,
                 psi: torch.Tensor, l2: float, lbfgs: Mapping | None, kw: Mapping, dev,
                 batch_size: int = PASS_BATCH, block: RelBlock | None = None, xs_n: np.ndarray | None = None,
                 min_days: int = 0, location: dict | None = None, direction_mode: str = "off",
                 schedule: str = "equal", parent_config=None) -> tuple:
    """The per-market forward-validated admission of the loadings (module docstring): ``(admitted bool[n_groups], report)``.

    ``train_items`` / ``xs_stat`` / ``has`` / ``grp``: the dense TRAINING rows of ``train_relational`` (anchors, their
    statistics, the row has the term, its market code); nothing else is read, and no label at/after ``train_span[1]``.
    ``net_rel``'s loadings are overwritten by every fold and left at the last fold's (the caller sets the final ones).
    ``block`` / ``xs_n`` (L36): the hidden term is fitted and scored with the loadings in every fold (each fold
    from the trunk's initial values); a market's loading and read-out are admitted or rejected together.  ``min_days``
    (``train.rel_min_group_days``; 0 = off): the support rule of every fold also needs that many distinct days."""
    t_start = time.time()
    n_groups = int(net_rel.xs.n_groups)
    shape = tuple(net_rel.xs.B.shape)
    train_end = int(train_span[1])
    asof = np.array([int(i[2]) for i in train_items], dtype=np.int64)
    schedule_meta = None
    if schedule == "coverage":
        from .rel_gate_schedule import ScheduleError, coverage_forward_edges

        try:
            edges, schedule_meta = coverage_forward_edges(
                (int(train_span[0]), train_end), asof=asof, eligible=has, group=grp,
                blocks=int(blocks), block_days=int(block_days), min_rows=int(min_rows), min_days=int(min_days))
        except ScheduleError as exc:
            raise RelationalError(f"coverage-aware REL forward gate: {exc}") from exc
    elif schedule == "equal":
        edges = forward_block_edges((int(train_span[0]), train_end), int(blocks))
    else:
        raise RelationalError("unknown forward gate schedule")
    fitted = np.zeros((int(blocks) - 1, n_groups), dtype=bool)
    counted = np.zeros((int(blocks) - 1, n_groups), dtype=np.int64)
    norms = np.zeros((int(blocks) - 1, n_groups))
    folds, held = [], []
    for j in range(1, int(blocks)):
        CTL.emit("relational_gate", step=j, steps_per_epoch=int(blocks) - 1)
        CTL.poll("relational_gate")
        end, nxt = int(edges[j]), int(edges[j + 1])
        fit_idx = np.flatnonzero(has & (asof < end))
        sc_idx = np.flatnonzero((asof >= end) & (asof < nxt))
        cache, counts = None, torch.zeros(n_groups, dtype=torch.int64)
        days = torch.zeros(n_groups, dtype=torch.int64)
        if fit_idx.size:
            cache = base_cache(net_self, prep, panel, [train_items[i] for i in fit_idx], dcfg, lcfg, end, dev, batch_size,
                               with_own=(block is not None or (location is not None and location.get("conditional", False))),
                               external=_stage_feed(parent_config, prep, end),
                               ref_max=kw.get("ref_max"), with_pair=bool(kw.get("w_crps", 1.0)))
            if not np.array_equal(cache["group"].numpy(), grp[fit_idx]):
                raise RelationalError("the market group of tgt_cat and of the xs table differ (vocabulary binding)")
            ok = _fit_rows(cache, kw.get("fit_query_mask"))
            counts = group_row_counts(cache["group"], ok, n_groups)
            if int(min_days) > 0:
                days = group_day_counts(cache["group"], ok, cache["asof"], n_groups)
            if block is not None:
                block.x = block.inputs(xs_stat[fit_idx], xs_n[fit_idx], cache["own"])
        groups = [int(g) for g in torch.nonzero(trainable_groups(counts, int(min_rows), days, int(min_days))).flatten()]
        if block is None:
            B, fit = fit_stage(cache, None if cache is None else torch.from_numpy(xs_stat[fit_idx]), n_groups, groups,
                               groups, psi, shape, l2=l2, lbfgs=lbfgs, kw=kw, location=location)
        else:
            B, fit = fit_stage(cache, None if cache is None else torch.from_numpy(xs_stat[fit_idx]), n_groups, groups,
                               groups, psi, shape, l2=l2, lbfgs=lbfgs, kw=kw, block=block, location=location)
        del cache
        fitted[j - 1, groups] = True
        counted[j - 1] = counts.numpy()
        norms[j - 1] = torch.sqrt((B.double() ** 2).sum(dim=(1, 2))).numpy()
        with torch.no_grad():
            net_rel.xs.B.copy_(B.to(dev))
            if location is not None:
                net_rel.xs.loc_B.copy_(location["result"].to(dev))
                if location.get("conditional", False):
                    net_rel.xs.loc_C.copy_(location["result_c"].to(dev))
        if block is not None:
            block.write(net_rel)
        sc = None
        if sc_idx.size:
            sc_override = (xs_stat[sc_idx], xs_n[sc_idx]) if (xs_n is not None and dcfg.xs_stats) else None
            sc = score_rows({"self": net_self, "rel": net_rel}, prep, panel, [train_items[i] for i in sc_idx], dcfg, lcfg,
                            train_end, dev, batch_size, xs_override=sc_override,
                            external=_stage_feed(parent_config, prep, nxt))
            if int(sc["asof"].min()) < end or int(sc["asof"].max()) >= nxt:
                raise RelationalError("internal: a held-out row outside its block")
        held.append(sc)
        folds.append({"fold": j, "fit_end": end, "score_start": end, "score_end": nxt, "fit_anchors": int(fit_idx.size),
                      "fit_rows": int(fit["n_rows"]), "fit_valid_cells": int(fit["n_valid"]),
                      "loss_before": fit["loss_before"], "loss_after": fit["loss_after"],
                      "lbfgs_iterations": int(fit["iterations"]), "lbfgs_evaluations": int(fit["evaluations"]),
                      "trained_groups": [names[g] for g in groups], "score_anchors": int(sc_idx.size),
                      "loadings": {names[g]: {s: [float(x) for x in B[g, k]] for k, s in enumerate(stats)}
                                   for g in groups}})
    admitted = np.zeros(n_groups, dtype=bool)
    markets = {}
    for g in range(1, n_groups):
        per_fold = []
        for j, h in enumerate(held):
            rec = {"fold": j + 1, "fitted": bool(fitted[j, g]), "fit_rows_counted": int(counted[j, g]),
                   "loading_norm": float(norms[j, g]), "anchors": 0, "diff": None, "se": None, "t": None, "rows": 0,
                   "clusters": 0}
            if h is not None:
                m = h["group"] == g
                p = paired(h["L"]["rel"], h["L"]["self"], h["V"] & m[:, None], wq, h["asof"], block_days)
                rec.update(anchors=int(m.sum()), diff=p["diff"], se=p["se"], t=p["t"], rows=p["rows"], clusters=p["clusters"])
            if direction_mode != "off" and h is not None:
                rec["direction_brier"] = paired(h["D"]["rel"], h["D"]["self"],
                                                 h["V"] & (h["group"] == g)[:, None], wq, h["asof"], block_days)
            per_fold.append(rec)
        # A fold with no fitted loading is a baseline-only control, not an
        # observed REL improvement. Coverage mode excludes those zero-effect
        # folds from the paired admission estimator, without ever selecting
        # folds by their forecast scores (the fit decision used earlier data).
        scored = [h for j, h in enumerate(held) if h is not None and
                  (schedule == "equal" or fitted[j, g])]
        pooled = {"diff": None, "se": None, "t": None, "rows": 0, "clusters": 0, "block_days": int(block_days)}
        if scored:
            m = np.concatenate([h["group"] == g for h in scored])
            pooled = paired(np.concatenate([h["L"]["rel"] for h in scored]), np.concatenate([h["L"]["self"] for h in scored]),
                            np.concatenate([h["V"] for h in scored]) & m[:, None], wq,
                            np.concatenate([h["asof"] for h in scored]), block_days)
        direction = None
        if direction_mode != "off" and scored:
            m = np.concatenate([h["group"] == g for h in scored])
            direction = paired(np.concatenate([h["D"]["rel"] for h in scored]),
                               np.concatenate([h["D"]["self"] for h in scored]),
                               np.concatenate([h["V"] for h in scored]) & m[:, None], wq,
                               np.concatenate([h["asof"] for h in scored]), block_days)
        checked = bool(fitted[:, g].any())
        score_ok = (checked and pooled["diff"] is not None and pooled["se"] is not None
                    and (schedule != "coverage" or pooled["clusters"] >= 3)
                    and pooled["diff"] < -float(se_mult) * pooled["se"])
        direction_ok = direction_accepts(direction, mode=direction_mode, se_mult=se_mult)
        ok = score_ok and direction_ok
        admitted[g] = ok
        market = {"code": g, "folds": per_fold, "pooled": pooled, "fitted_folds": int(fitted[:, g].sum()),
                  "admitted": bool(ok), "decision": "admitted" if ok else ("rejected" if checked else "no_check")}
        if direction_mode != "off":
            market.update(direction_brier=direction, direction_accepted=bool(direction_ok),
                          score_accepted=bool(score_ok))
        markets[names[g]] = market
    report = {"blocks": int(blocks), "se_mult": float(se_mult), "block_days": int(block_days),
              "span": [int(train_span[0]), train_end], "edges": [int(e) for e in edges], "rule": GATE_RULE + (
                  " with optional Brier direction check" if direction_mode != "off" else ""),
              "folds": folds, "markets": markets, "admitted": [names[g] for g in range(1, n_groups) if admitted[g]],
              "seconds": time.time() - t_start}
    if direction_mode != "off":
        report["direction_mode"] = direction_mode
    if schedule == "coverage":
        report["schedule"] = schedule_meta
        report["rule"] = ("coverage: schedule fold boundaries from peer-availability timestamps only; "
                          "refit on each strictly prior prefix with label purging; score forward and "
                          "pool only folds with fitted loadings; admit only with >=3 time clusters "
                          "and paired sCRPS / directional gates; preserve a separate selection guard")
    return admitted, report


# ================================================================================================= holdout admission
# (train.rel_gate_holdout, default 0 = off): the rolling forward gate above re-fits the loadings on
# past prefixes, but every fold uses ONE SELF parent trained on the whole training span and selected on the selection
# slice, so the gate's held-out blocks had already shaped the SELF weights.  The holdout variant keeps an untouched
# chronological tail of the training span away from the SELF parent and admits on it.
HOLDOUT_RULE = ("train.rel_gate_holdout = f > 0: H = train_end - f * (train_end - train_start), floored to a whole "
                "microsecond; SELF training and checkpoint selection must both finish before the tail [H, train_end); "
                "the loadings are fitted ONCE on the dense rows with asof < H, labels purged at H (the support rule counted "
                "on these rows), and scored on every dense row of the tail (labels purged at train_end) against the SELF "
                "parent (sCRPS, primary weights); per market admitted iff fitted and diff < -se_mult * SE (block_days-day "
                "clusters; a missing SE never admits); the stored loadings are that fit's, every market that is not "
                "admitted set to exactly 0 -- the admitted loadings are exactly the ones scored on the tail (no refit)")


def holdout_fraction(tcfg: Mapping) -> float:
    """``train.rel_gate_holdout`` (0 = off; a config written before the key reads as off).  It replaces the rolling folds
    of the forward gate, so it needs ``train.rel_forward_gate=true``."""
    f = float(tcfg.get("rel_gate_holdout", 0.0))
    if not (0.0 <= f < 1.0 and math.isfinite(f)):
        raise RelationalError(f"train.rel_gate_holdout must lie in [0, 1), got {f}")
    if f > 0.0 and not bool(tcfg.get("rel_forward_gate", False)):
        raise RelationalError("train.rel_gate_holdout > 0 is the holdout form of the forward gate: it needs "
                              "train.rel_forward_gate=true (its se_mult and block_days apply)")
    return f


def holdout_start_ns(train_start_ns: int, train_end_ns: int, fraction: float) -> int:
    """``H``: the start of the held-out tail (exact integer arithmetic, floored to a whole microsecond)."""
    span = int(train_end_ns) - int(train_start_ns)
    h = int(train_end_ns) - int(Fraction(str(float(fraction))) * span)
    h -= h % 1000
    if not int(train_start_ns) < h < int(train_end_ns):
        raise RelationalError(f"train.rel_gate_holdout={fraction}: the training span is too short to hold a tail out")
    return h


def _ns_iso(ns: int) -> str:
    s, frac = divmod(int(ns), 1_000_000_000)
    base = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(s))
    text = f"{base}.{frac // 1000:06d}+00:00" if frac else f"{base}+00:00"
    if iso_to_ns(text) != int(ns):
        raise RelationalError(f"time {ns} ns is not representable as ISO-8601")
    return text


def _lagged_peer_rows(prep, panel, dcfg, items, days: int) -> tuple:
    """Recompute earlier peers for each real target row, retaining its market and own-relative state."""
    lag = int(days) * DAY_NS
    floor = int(np.iinfo(np.int64).min)
    cutoffs = np.fromiter((max(floor, int(it[2]) - lag) for it in items), dtype=np.int64, count=len(items))
    x, n, _ = xs_rows(prep, panel, dcfg, items, peer_asof=cutoffs)
    return x, n


def _matched_peer_losses(live, placebo, min_peers: int) -> np.ndarray:
    if not (np.array_equal(live["asof"], placebo["asof"]) and np.array_equal(live["V"], placebo["V"])
            and np.array_equal(live["group"], placebo["group"])):
        raise RelationalError("lagged peer control changed target rows, groups or label availability")
    coverage = (live["xs_n"] >= min_peers) & (placebo["xs_n"] >= min_peers)
    return live["V"] & coverage[:, None]


def holdout_self_config(cfg_self: Mapping, cfg_rel: Mapping) -> dict:
    """Reserve an inner SELF selection slice ending at the start of the REL admission tail."""
    f = holdout_fraction(cfg_rel.get("train") or {})
    if f == 0.0:
        return cfg_self
    sp = cfg_rel["split"]
    start, end = (iso_to_ns(sp[k]) for k in ("train_start", "train_end"))
    h = holdout_start_ns(start, end, f)
    selection_length = iso_to_ns(sp["validation_end"]) - iso_to_ns(sp["validation_start"])
    # Keep the original ratio of fit time to selection time within the shorter prefix.
    inner_start = h - (h - start) * selection_length // (end - start + selection_length)
    inner_start -= inner_start % 1000
    if not start < inner_start < h:
        raise RelationalError("train.rel_gate_holdout: the prefix is too short for SELF training and selection")
    out = copy.deepcopy(dict(cfg_self))
    out["split"].update(train_end=_ns_iso(inner_start), validation_start=_ns_iso(inner_start), validation_end=_ns_iso(h))
    return out


def holdout_gate(net_self: Net, net_rel: Net, prep: Prepared, panel, train_items: Sequence[tuple], xs_stat: np.ndarray,
                 has: np.ndarray, grp: np.ndarray, dcfg: DataConfig, lcfg: LabelConfig, *, train_span: tuple,
                 holdout_ns: int, se_mult: float, block_days: int, min_rows: int, min_days: int, names: Mapping,
                 stats: Sequence[str], wq: np.ndarray, psi: torch.Tensor, l2: float, lbfgs: Mapping | None, kw: Mapping,
                 dev, batch_size: int = PASS_BATCH, block: RelBlock | None = None, xs_n: np.ndarray | None = None,
                 location: dict | None = None, direction_mode: str = "off", placebo_days: int = 0,
                 parent_config=None) -> dict:
    """The holdout admission (:data:`HOLDOUT_RULE`).  Returns ``{"admitted", "supported" bool[n_groups], "counts",
    "days" i64[n_groups], "B" f32 (zero outside the admitted markets), "fit" (the fit record), "report"}``; with the hidden
    term ``block.result`` holds the read-out (zero outside the admitted markets) and the fitted trunk."""
    t_start = time.time()
    n_groups = int(net_rel.xs.n_groups)
    shape = tuple(net_rel.xs.B.shape)
    t0, t1, h = int(train_span[0]), int(train_span[1]), int(holdout_ns)
    asof = np.array([int(i[2]) for i in train_items], dtype=np.int64)
    fit_idx = np.flatnonzero(has & (asof < h))
    sc_idx = np.flatnonzero((asof >= h) & (asof < t1))
    counts = torch.zeros(n_groups, dtype=torch.int64)
    days = torch.zeros(n_groups, dtype=torch.int64)
    cache = None
    CTL.emit("relational_gate", step=1, steps_per_epoch=1)
    if fit_idx.size:
        cache = base_cache(net_self, prep, panel, [train_items[i] for i in fit_idx], dcfg, lcfg, h, dev, batch_size,
                           with_own=(block is not None or (location is not None and location.get("conditional", False))),
                           external=_stage_feed(parent_config, prep, h),
                           ref_max=kw.get("ref_max"), with_pair=bool(kw.get("w_crps", 1.0)))
        if not np.array_equal(cache["group"].numpy(), grp[fit_idx]):
            raise RelationalError("the market group of tgt_cat and of the xs table differ (vocabulary binding)")
        ok = _fit_rows(cache, kw.get("fit_query_mask"))
        counts = group_row_counts(cache["group"], ok, n_groups)
        days = group_day_counts(cache["group"], ok, cache["asof"], n_groups)
        if block is not None:
            block.x = block.inputs(xs_stat[fit_idx], xs_n[fit_idx], cache["own"])
    supported = trainable_groups(counts, int(min_rows), days, int(min_days))
    groups = [int(g) for g in torch.nonzero(supported).flatten()]
    xs_fit = None if cache is None else torch.from_numpy(xs_stat[fit_idx])
    if block is None:
        B, fit = fit_stage(cache, xs_fit, n_groups, groups, groups, psi, shape, l2=l2, lbfgs=lbfgs, kw=kw,
                           location=location)
    else:
        B, fit = fit_stage(cache, xs_fit, n_groups, groups, groups, psi, shape, l2=l2, lbfgs=lbfgs, kw=kw, block=block,
                           location=location)
    del cache
    with torch.no_grad():
        net_rel.xs.B.copy_(B.to(dev))
        if location is not None:
            net_rel.xs.loc_B.copy_(location["result"].to(dev))
            if location.get("conditional", False):
                net_rel.xs.loc_C.copy_(location["result_c"].to(dev))
    if block is not None:
        block.write(net_rel)
    sc, placebo, matched = None, None, None
    if sc_idx.size:
        CTL.poll("relational_gate")
        score_items = [train_items[i] for i in sc_idx]
        sc_override = (xs_stat[sc_idx], xs_n[sc_idx]) if (xs_n is not None and dcfg.xs_stats) else None
        feed = _stage_feed(parent_config, prep, t1)
        sc = score_rows({"self": net_self, "rel": net_rel}, prep, panel, score_items, dcfg, lcfg, t1, dev, batch_size,
                        xs_override=sc_override, external=feed)
        if int(sc["asof"].min()) < h or int(sc["asof"].max()) >= t1:
            raise RelationalError("internal: a held-out row outside the holdout tail")
        if placebo_days:
            lagged = _lagged_peer_rows(prep, panel, dcfg, score_items, placebo_days)
            placebo = score_rows({"lag": net_rel}, prep, panel, score_items, dcfg, lcfg, t1, dev, batch_size,
                                 xs_override=lagged, external=feed)
            matched = _matched_peer_losses(sc, placebo, int(dcfg.xs_min_peers))
    admitted = np.zeros(n_groups, dtype=bool)
    markets = {}
    for g in range(1, n_groups):
        empty = {"diff": None, "se": None, "t": None, "rows": 0, "clusters": 0, "block_days": int(block_days)}
        p, p_matched, p_lag = empty, empty, empty
        n_anchor = 0
        direction = None
        if sc is not None:
            m = sc["group"] == g
            n_anchor = int(m.sum())
            valid = sc["V"] & m[:, None]
            p = paired(sc["L"]["rel"], sc["L"]["self"], valid, wq, sc["asof"], block_days)
            if placebo is not None:
                matched_valid = matched & m[:, None]
                p_matched = paired(sc["L"]["rel"], sc["L"]["self"], matched_valid, wq, sc["asof"], block_days)
                p_lag = paired(sc["L"]["rel"], placebo["L"]["lag"], matched_valid, wq, sc["asof"], block_days)
            if direction_mode != "off":
                direction = paired(sc["D"]["rel"], sc["D"]["self"], valid, wq, sc["asof"], block_days)
        fitted = bool(supported[g])
        score_ok = (fitted and p["diff"] is not None and p["se"] is not None
                    and p["diff"] < -float(se_mult) * p["se"])
        direction_ok = direction_accepts(direction, mode=direction_mode, se_mult=se_mult)
        placebo_ok = not placebo_days or all(
            pair["diff"] is not None and pair["se"] is not None and pair["diff"] < -float(se_mult) * pair["se"]
            for pair in (p_matched, p_lag)
        )
        ok = score_ok and direction_ok and placebo_ok
        admitted[g] = ok
        market = {"code": g, "fitted": fitted, "fit_rows_counted": int(counts[g]),
                  "fit_days_counted": int(days[g]), "score_anchors": n_anchor, "pooled": p,
                  "loading_norm": float(torch.sqrt((B[g].double() ** 2).sum())), "admitted": bool(ok),
                  "supported": fitted,
                  "decision": "admitted" if ok else ("rejected" if fitted else "no_check")}
        if direction_mode != "off":
            market.update(direction_brier=direction, direction_accepted=bool(direction_ok),
                          score_accepted=bool(score_ok))
        if placebo_days:
            market.update(matched_live_minus_self=p_matched, live_minus_lag=p_lag,
                          placebo_accepted=bool(placebo_ok), score_accepted=bool(score_ok))
        markets[names[g]] = market
    keep = torch.from_numpy(admitted)
    B_fit = B
    B = torch.where(keep.view(-1, 1, 1), B, torch.zeros((), dtype=B.dtype))
    if block is not None:                    # the read-out of a market that is not admitted: exactly 0 as well
        for key in block.readouts:
            block.result[key] = torch.where(keep.view(-1, 1, 1), block.result[key], 0.)
    if location is not None:
        location["result"] = torch.where(keep.view(-1, 1, 1), location["result"],
                                         torch.zeros((), dtype=location["result"].dtype))
        if location.get("conditional", False):
            location["result_c"] = torch.where(keep.view(-1, 1, 1), location["result_c"],
                                               torch.zeros((), dtype=location["result_c"].dtype))
    report = {"mode": "holdout", "holdout_start": h,
              "span": [t0, t1], "se_mult": float(se_mult), "block_days": int(block_days),
              "rule": HOLDOUT_RULE + (" with optional Brier direction check" if direction_mode != "off" else ""),
              "fit": {"rows": [t0, h], "label_purge": h, "anchors": int(fit_idx.size),
                      "max_asof": int(asof[fit_idx].max()) if fit_idx.size else None, "fit_rows": int(fit["n_rows"]),
                      "fit_valid_cells": int(fit["n_valid"]), "loss_before": fit["loss_before"],
                      "loss_after": fit["loss_after"], "lbfgs_iterations": int(fit["iterations"]),
                      "lbfgs_evaluations": int(fit["evaluations"]), "trained_groups": [names[g] for g in groups],
                      "loadings": {names[g]: {s: [float(x) for x in B_fit[g, k]] for k, s in enumerate(stats)}
                                   for g in groups}},
              "score": {"rows": [h, t1], "label_purge": t1, "anchors": int(sc_idx.size),
                        "min_asof": int(asof[sc_idx].min()) if sc_idx.size else None},
              "markets": markets, "admitted": [names[g] for g in range(1, n_groups) if admitted[g]],
              "seconds": time.time() - t_start}
    if direction_mode != "off":
        report["direction_mode"] = direction_mode
    if placebo_days:
        report["placebo_days"] = placebo_days
        report["rule"] += "; also require live-SELF and live-lag to pass on the same coverage-matched rows"
    # The gate report keeps the candidate score. The training record describes
    # the actual loadings stored after holdout rejection.
    _retain_fit_loss(fit, np.flatnonzero(admitted).tolist())
    return {"admitted": admitted, "supported": supported, "counts": counts, "days": days, "B": B, "fit": fit,
            "report": report}


# ================================================================================================= train_relational
def _check_out_dir(out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty (runs are never overwritten)")
    out.mkdir(parents=True, exist_ok=True)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=_json_default)


def rel_net_config(art, cfg: Mapping) -> NetConfig:
    """The REL network's config: the parent's (its tensor layout: vocabulary sizes, feature / query widths, every block)
    with the relational keys of ``cfg["net"]`` (:data:`REL_NET_KEYS`)."""
    d = dict(art.configs["net"])
    for k in REL_NET_KEYS:
        if k in cfg["net"]:
            d[k] = cfg["net"][k]
    return NetConfig.from_dict(d)


def _check_request(art, cfg: Mapping, ncfg: NetConfig) -> None:
    def need(cond: bool, msg: str):
        if not cond:
            raise RelationalError(msg)
    need(art.kind == KIND_NET, "the parent is not a neural artifact")
    pnet = art.configs["net"]
    need(pnet.get("mode") == "self" and pnet.get("rel", "none") == "none",
         f"the parent must be a SELF artifact (net.mode='self', no relational term); it is mode {pnet.get('mode')!r}, "
         f"rel {pnet.get('rel', 'none')!r}")
    stage = str(cfg["train"].get("rel_stage", STAGE_FROZEN))
    need(not cfg["train"].get("null_direction_flip") and cfg["train"].get("null_label_shuffle", "off") == "off",
         "direction null controls require joint training, not a frozen SELF parent")
    if cfg["train"].get("ternary_direction", "off") != "off":
        need(cfg["train"]["ternary_direction"] not in ("self_lags", "self_gap"), "compact direction requires SELF")
        parent = art.configs.get("train", {})
        need(not parent.get("null_direction_flip") and parent.get("null_label_shuffle", "off") == "off",
             "ternary direction cannot use a direction-null parent")
    need(stage == STAGE_FROZEN, f"train.rel_stage={stage!r}: train_relational is the frozen-base stage; 'joint' is the "
                                "ordinary trainer.train with net.rel='xs' and data.xs_stats=true")
    need(cfg["net"].get("rel") == "xs" and bool(cfg["data"].get("xs_stats")),
         "the config needs net.rel='xs' and data.xs_stats=true")
    need(cfg["net"].get("mode") == "relational", "the config needs net.mode='relational' (the REL variant)")
    bn = batch_need(ncfg)
    need(bn is not None and frozenset(bn) == XS_NEED,
         "frozen-base relational training needs a network whose ONLY context path is the relational term (batch need = "
         f"the xs keys): a pooled-head network with net.context_pool='none', no cross channel and no relative location "
         f"signals; this configuration reads {'the full batch' if bn is None else sorted(bn)}")
    hold = holdout_fraction(cfg["train"])
    if hold > 0.0:
        split = cfg["split"]
        start = iso_to_ns(split["train_start"])
        h = holdout_start_ns(start, iso_to_ns(split["train_end"]), hold)
        ps = art.configs["split"]
        p0, p1, p2, p3 = (iso_to_ns(ps[k]) for k in SPLIT_KEYS)
        sel = art.scope.get("selection_span") or art.scope.get("validation_span")
        trained = art.scope.get("train_span")
        need(p0 == start and p0 < p1 <= p2 < p3 <= h
             and trained is not None and int(trained[0]) <= p0 and int(trained[1]) == p1
             and list(sel or ()) == [p2, p3]
             and art.scope.get("available_from") is not None and int(art.scope["available_from"]) < h,
             "train.rel_gate_holdout: SELF training, checkpoint selection and input data must end before admission; "
             "use rmf.relational.holdout_self_config to build the SELF split")
    else:
        for k in SPLIT_KEYS:
            need(iso_to_ns(cfg["split"][k]) == iso_to_ns(art.configs["split"][k]),
                 f"split.{k} differs from the parent's ({cfg['split'][k]!r} != {art.configs['split'][k]!r})")
    need(_canon(FeatureConfig.from_config(cfg).to_dict()) == _canon(art.configs["feature"]),
         "the feature configuration differs from the parent's")
    need(_canon(asdict(LabelConfig.from_config(cfg))) == _canon(art.configs["label"]),
         "the label configuration differs from the parent's")
    # The opt-in target-only peer universe is a REL batch option, not a change
    # to the frozen SELF parent data/labels or its model tensors.
    data = {k: v for k, v in data_config_dict(DataConfig.from_config(cfg)).items()
            if k not in XS_DATA_FIELDS and k not in ("xs_target_peers_only", "xs_peer_universe")}
    need(_canon(data) == _canon(art.configs["data"]), "the data configuration differs from the parent's (beyond the xs keys)")
    need(T.artifact_schema_of(cfg) == schema_key_of(art),
         f"artifact.schema={T.artifact_schema_of(cfg)!r} but the parent is schema {schema_key_of(art)!r}: a REL artifact "
         "keeps its parent's schema (it carries the parent's vocabulary)")


def selection_guard_accept(score: Mapping, direction: Mapping, *, mode: str) -> bool:
    """A model-selection safety filter, not independent generalization evidence."""
    if mode not in ("no_worse", "improve"):
        raise RelationalError(f"unknown selection guard mode {mode!r}")
    if not isinstance(score, Mapping) or not isinstance(direction, Mapping):
        return False
    ds, ss, dd = score.get("diff"), score.get("se"), direction.get("diff")
    if any(v is None or not np.isfinite(float(v)) for v in (ds, ss, dd)):
        return False
    if float(dd) > 0.0 or float(ds) > 0.0:
        return False
    return mode == "no_worse" or (float(ss) > 0 and float(ds) < -float(ss))


def train_relational(self_artifact_path, config: Mapping, out_dir, *, device: str, store: Store | None = None,
                     prepared: Prepared | None = None, weights=None, meta: Mapping | None = None,
                     batch_size: int = PASS_BATCH, fit_chunk: int = FIT_CHUNK, lbfgs: Mapping | None = None,
                     controls: "CTL.TrainControls | None" = None) -> dict:
    """Fit the relational head on a frozen SELF artifact and write the REL artifact (module docstring).  Returns the
    report (also written to ``out_dir/training.json``).

    ``store`` / ``prepared``: the data instead of the panel's path (as in ``trainer.train``; ``prepared`` must hold the
    features of the parent's feature configuration).  ``weights``: the evaluation protocol table (object, path or the
    default file) used for the selection scores.  ``meta``: bookkeeping (system, fold) copied into the artifact's meta.

    ``controls`` (``rmf.controls``): progress events and a cooperative cancel (polled in every batch of the base cache and
    of the scoring passes, every L-BFGS evaluation and every fold of the forward gate).  The stage keeps no checkpoint --
    it is a deterministic function of the SELF artifact and the data -- so a stopped stage leaves ``out_dir`` empty
    (``TrainingStopped.resumable = False``) and the same call again gives the uninterrupted result."""
    out = Path(out_dir)
    with preserve_torch_runtime(), CTL.session(controls):
        try:
            return _train_relational(self_artifact_path, config, out, device=device, store=store, prepared=prepared,
                                     weights=weights, meta=meta, batch_size=batch_size, fit_chunk=fit_chunk, lbfgs=lbfgs)
        except CTL.TrainingStopped as exc:
            exc.out_dir, exc.checkpoint, exc.resumable = str(out), None, False
            if out.is_dir():                 # nothing of the stage is written before its last step; no tmp is left
                for p in out.glob("*.tmp"):
                    p.unlink(missing_ok=True)
            raise


def _train_relational(self_artifact_path, config: Mapping, out: Path, *, device: str, store, prepared, weights, meta,
                      batch_size: int, fit_chunk: int, lbfgs) -> dict:
    t_start = time.time()
    _check_out_dir(out)
    cfg = json.loads(json.dumps(config))                     # private copy
    from .config import SCHEMA_VERSION, validate_config
    validate_config({"schema_version": SCHEMA_VERSION, "split": cfg["split"]})
    chash = config_hash(cfg)
    meta = dict(meta or {})
    if cfg.get("device", {}).get("name") not in (None, device):
        raise RelationalError(f"device argument {device!r} != config device.name {cfg['device']['name']!r}")
    dev = resolve_device(device)
    if len(cfg["panels"]) != 1:
        raise RelationalError("exactly one panel per run is supported")
    pe = cfg["panels"][0]
    tcfg, split = cfg["train"], cfg["split"]
    if float(tcfg.get("w_rank", 0.0)) > 0.0:
        raise RelationalError("train.w_rank is a neural SELF/joint-training auxiliary objective; "
                              "frozen-base REL Stage C has no paired instrument rank fit")
    if float(tcfg.get("horizon_loss_power", 0.0)) > 0.0 or float(tcfg.get("horizon_support_cap", 0.0)) > 0.0:
        raise RelationalError("train.horizon_loss_power / train.horizon_support_cap are neural training objectives; "
                              "frozen REL Stage C fits each query with its own acceptance gate")
    art = load_artifact(self_artifact_path)
    T.pin_parent_semantics(cfg["net"], art.configs["net"])
    ncfg = rel_net_config(art, cfg)
    _check_request(art, cfg, ncfg)
    seal_policy = SealPolicy.from_config(cfg)
    train_start, train_end = (iso_to_ns(split[k]) for k in ("train_start", "train_end"))
    sel_start, sel_end = (iso_to_ns(split[k]) for k in ("validation_start", "validation_end"))
    if tcfg.get("deterministic") and dev.type == "cpu":
        torch.set_num_threads(1)

    # ---- data (physically truncated at validation_end; the trainer's loaders and seal guard) ----------------------------
    t0 = time.time()
    fcfg = FeatureConfig.from_config(cfg)
    popt = T.prepare_options(cfg)
    CTL.poll("prepare")
    if prepared is None and store is None and popt["mode"] == "streaming":
        # data.prepare_mode="streaming": the store read one stream at a time (the trainer's streamed path; the rows are
        # held in memory -- the dense caches below hold every training row anyway); bit-equal to the memory path
        prepared_full = T._prepare_streamed(pe, fcfg, sel_end, seal_policy, popt, None)
    elif prepared is None:
        # the seal dates of the run's policy (protocol.seal_daily / seal_intraday), as in trainer.prepare_run
        st = store if store is not None else T.load_store_cut(pe["path"], sel_end, allow_sealed=not seal_policy.enforced,
                                                              seal_policy=seal_policy)
        # L35: the finer stores bound by role (panels[].sources), cut and seal-checked like the panel's own store
        prepared_full = prepare(T._training_store(st, sel_end), fcfg, _rv_end_ns=sel_end,
                                sources=T.panel_sources(pe, fcfg, sel_end, allow_sealed=not seal_policy.enforced,
                                                        seal_policy=seal_policy))
        del st
    else:
        prepared_full = prepared
    if prepared_full.feature_hash != prepared_feature_hash(fcfg, getattr(prepared_full, "rv_data_version", ""),
                                                           getattr(prepared_full, "funding_data_version", ""),
                                                           getattr(prepared_full, "ladder_data_versions", None)):
        raise RelationalError("prepared data was built with a different feature config than the config's")
    data_version = prepared_full.data_version
    prep = T.truncate_prepared(prepared_full, sel_end)
    del prepared_full
    if T.max_available(prep) >= sel_end:
        raise RelationalError("truncation failed: data at/after validation_end is loaded")
    prep = bind_artifact_vocab(prep, [Member(art, KIND_NET)])            # v2: the parent's vocabulary; v1: the store's
    dcfg = DataConfig.from_config(cfg)
    lcfg = LabelConfig.from_config(cfg)
    panel = T.panel_from_config(pe, prep)
    sealed_used = T.check_seal(prep, panel, sel_end, seal_policy)
    wts = T.load_weights(weights, cfg["calibration"]["weights_version"])
    if isinstance(wts, EqualAllWeights):
        wts.bind(panel.name, dcfg.eval_dh)
    ncfg_cfg = T.net_config_from(cfg["net"], prep.meta, n_features=prep.n_features, n_q=prep.n_q,
                                 slot_season=prep.slot_season, funding_state=prep.funding_state)
    if ncfg_cfg.to_dict() != ncfg.to_dict():
        a, b = ncfg_cfg.to_dict(), ncfg.to_dict()
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        raise RelationalError(f"the config's network differs from the parent's in {diff} (only {REL_NET_KEYS} may differ; "
                              "cat_vocab_sizes: the store's category lists changed since a schema-v1 parent was trained)")
    d_q, h_q = eval_queries(dcfg)
    cells = [(int(d), int(h)) for d, h in zip(d_q, h_q)]
    wq = np.array([wts.weight(panel.name, d, h) for d, h in cells])
    if not (wq > 0).any():
        raise RelationalError(f"the protocol weights carry no cell with weight > 0 for panel {panel.name!r} on {cells}")
    # dense rows: every observed target bar that is the last bar visible at its own availability (bars published at the
    # same instant are no anchor -- build_batch refuses them; on data without such ties the lists are the earlier ones)
    train_items = anchors(prep, panel, train_start, train_end, stride=1, mode="target_close", visible_only=True)
    sel_items = anchors(prep, panel, sel_start, sel_end, stride=1, mode="target_close", visible_only=True)
    if not train_items or not sel_items:
        raise RelationalError(f"empty dense row set (train={len(train_items)}, selection={len(sel_items)})")
    if max(i[2] for i in train_items) >= train_end or max(i[2] for i in sel_items) >= sel_end:
        raise RelationalError("dense anchor at/after its span end")
    t_data = time.time() - t0

    # ---- networks: the parent, and the parent's tensors + xs.B ---------------------------------------------------------
    lookback = int(dcfg.lookback)
    net_self = Net(NetConfig.from_dict(art.configs["net"]), lookback=lookback)
    net_self.load_state_dict(art.state_dict())
    net_self.to(dev).eval()
    # ``seed``: the trunk of the hidden term (L36) is drawn from a private generator seeded with the config's
    # train.seed, so the stage does not depend on the process's random state; without the hidden term nothing is drawn
    net_rel = Net(ncfg, lookback=lookback, seed=int(tcfg["seed"]))
    new = load_parent_tensors(net_rel, art.tensors)
    rel_tensors = sorted(k for k in net_rel.state_dict() if k.startswith("xs."))
    if new != rel_tensors or "xs.B" not in new:
        raise RelationalError(f"the REL network must add exactly the tensor 'xs.B' to the parent's, it adds {new}"
                              if rel_tensors == ["xs.B"] else
                              f"the REL network must add exactly the relational block {rel_tensors} to the parent's, it "
                              f"adds {new}")
    net_rel.to(dev).eval()
    for p in net_rel.parameters():
        p.requires_grad_(False)
    block = RelBlock(net_rel.xs, dev) if net_rel.xs.trunk is not None else None
    location = ({"shape": tuple(net_rel.xs.loc_B.shape), "bound": net_rel.xs.loc_bound,
                 "conditional": net_rel.xs.loc_C is not None}
                if net_rel.xs.loc_B is not None else None)
    if bool(tcfg.get("rel_fit_direction_lbfgs", False)):
        # Stage C fits the REL location loadings with sign Brier + the within-cohort residual-IC term + the ridge
        if location is None:
            raise RelationalError("train.rel_fit_direction_lbfgs needs the REL location term (net.rel_loc=true)")
        location["ic_weight"] = 1.0
    if block is not None and float(tcfg.get("rel_hidden_l2", 0.0)) > 0.0:
        block.l2 = float(tcfg["rel_hidden_l2"])              # the read-out's own ridge (0 = train.rel_l2)
    col = net_rel.xs_col
    field = CATEGORY_FIELDS[col]
    if field != xs_group_field(dcfg.xs_group):
        raise RelationalError("net.rel_group of the network and of the data config differ")
    values = list(prep.meta.vocab[field])
    n_groups = int(net_rel.xs.n_groups)
    names = {UNKNOWN_GROUP: "UNKNOWN", **{i + 1: v for i, v in enumerate(values)}}
    if len(values) + 1 != n_groups:
        raise RelationalError(f"{field}: the vocabulary bound to the data has {len(values)} values, the network "
                              f"{n_groups - 1}")

    # ---- dense training rows: statistics, support rule ------------------------------------------------------------------
    t0 = time.time()
    xs_stat, xs_n, grp = xs_rows(prep, panel, dcfg, train_items)
    has = (xs_n >= int(ncfg.rel_min_peers)) & (grp != UNKNOWN_GROUP)
    live = np.flatnonzero(has)
    rows_has = np.bincount(grp[has], minlength=n_groups)
    t_xs = time.time() - t0
    t0 = time.time()
    cache = None
    counts = torch.zeros(n_groups, dtype=torch.int64)
    days = torch.zeros(n_groups, dtype=torch.int64)              # distinct days per market (rel_min_group_days)
    min_days = int(tcfg.get("rel_min_group_days", 0))
    hold = holdout_fraction(tcfg)                                # 0 = the rolling gate / no gate (as before)
    own_live = None
    has_target_rel = location is not None and any(s in TARGET_REL_LOC_STATS for s in ncfg.rel_stats)
    fit_query_mask = None
    fit_h = int(tcfg.get("rel_fit_horizon", 0))
    if fit_h > 0:
        chosen = [int(d) == 1 and int(h) == fit_h for d, h in cells]
        if not any(chosen):
            raise RelationalError(f"train.rel_fit_horizon={fit_h} requires d=1,h={fit_h} in data.eval_dh")
        fit_query_mask = torch.tensor(chosen, dtype=torch.bool)
    elif has_target_rel and bool((wq > 0).any()) and not bool((wq > 0).all()):
        fit_query_mask = torch.tensor(wq > 0, dtype=torch.bool)
    # The cache must follow the effective objective, including the mandatory
    # CRPS term for signed target-relative fits.
    w_nll, w_crps = float(tcfg["w_nll"]), float(tcfg["w_crps"])
    if has_target_rel:
        w_nll = 0.0
        w_crps = max(w_crps, 1.0)
    ref_max = loss_ref_max(tcfg)             # G3 train.loss_scale (None = the release loss)
    try:
        rnll = robust_nll_options(tcfg)
    except ValueError as exc:
        raise RelationalError(str(exc)) from None
    if has_target_rel and ref_max is None:
        ref_max = float(tcfg.get("loss_ref_ratio_max", 4.0))
    CTL.emit("relational_cache", out_dir=str(out), steps_per_epoch=int(live.size))
    if live.size and hold == 0.0:            # (holdout: the fit rows are the prefix before the tail, holdout_gate)
        cache = base_cache(net_self, prep, panel, [train_items[i] for i in live], dcfg, lcfg, train_end, dev, batch_size,
                           with_own=(block is not None or (location is not None and location.get("conditional", False))),
                           ref_max=ref_max, with_pair=bool(w_crps), external=_stage_feed(art.configs, prep, train_end))
        if not np.array_equal(cache["group"].numpy(), grp[live]):
            raise RelationalError("the market group of tgt_cat and of the xs table differ (vocabulary binding)")
        ok = _fit_rows(cache, fit_query_mask)
        counts = group_row_counts(cache["group"], ok, n_groups)
        if min_days > 0:
            days = group_day_counts(cache["group"], ok, cache["asof"], n_groups)
        if block is not None:
            own_live = cache["own"]
    t_cache = time.time() - t0
    min_rows = int(tcfg.get("rel_min_group_rows", 20000))
    supported = trainable_groups(counts, min_rows, days, min_days)       # the support rule
    row_groups = [int(g) for g in torch.nonzero(supported).flatten()]
    l2 = float(tcfg.get("rel_l2", 0.001))
    if has_target_rel:
        scale_mask = torch.tensor([1.0 if s in UNSIGNED_REL_STATS else 0.0 for s in ncfg.rel_stats], dtype=torch.float64)
        loc_mask = torch.tensor([1.0 if s in TARGET_REL_LOC_STATS else 0.0 for s in ncfg.rel_stats], dtype=torch.float64)
        location.update({
            "l2": l2,
            "scale_mask": scale_mask,
            "loc_mask": loc_mask,
            "scale_l2": max(l2 * 20.0, 10.0),
            "scale_mean_l2": 200.0,
            "loc_feat_mean_l2": 20.0,
        })
    psi = termstruct_basis(torch.tensor(np.stack([d_q, h_q], axis=-1)[None], dtype=torch.float32),
                           ncfg.termstruct_halflives)[0]                 # [Q, M] under net.termstruct_halflives
    kw = dict(clip=float(net_rel.scale_branch.clip), w_nll=w_nll, w_crps=w_crps, dev=dev, chunk=int(fit_chunk))
    if net_rel.xs._scale_stat_mask is not None:
        kw["scale_stat_mask"] = net_rel.xs._scale_stat_mask
    if fit_query_mask is not None:
        kw["fit_query_mask"] = fit_query_mask
    if ref_max is not None:                  # absent at the default: the earlier kw exactly
        kw["ref_max"] = ref_max
    if has_target_rel:
        kw["w_brier"] = max(float(tcfg.get("w_brier", 0.0)), 0.35)
    elif float(tcfg.get("w_brier", 0.0)) > 0.0:
        kw["w_brier"] = float(tcfg["w_brier"])  # optional proper up-event score in Stage C as in SELF training
    if location is not None and float(location.get("ic_weight", 0.0)) > 0.0:
        kw["w_brier"] = max(float(kw.get("w_brier", 0.0)), 0.25)
    if rnll["nll_soft_cap"] > 0.0:
        kw["nll_soft_cap"] = float(rnll["nll_soft_cap"])
        kw["nll_tail_tau"] = float(rnll["nll_tail_tau"])

    # ---- forward-validated admission (train.rel_forward_gate; training rows only) ---------------------------------------
    gopt = gate_options(tcfg)
    gate, trainable, fit_groups, t_gate, held = None, supported, row_groups, 0.0, None
    if gopt["on"] and hold > 0.0:            # admission on the held-out tail (holdout_gate; no refit)
        t0 = time.time()
        held = holdout_gate(net_self, net_rel, prep, panel, train_items, xs_stat, has, grp, dcfg, lcfg,
                            train_span=(train_start, train_end), parent_config=art.configs,
                            holdout_ns=holdout_start_ns(train_start, train_end, hold), se_mult=gopt["se_mult"],
                            block_days=gopt["block_days"], min_rows=min_rows, min_days=min_days, names=names,
                            stats=list(ncfg.rel_stats), wq=wq, psi=psi, l2=l2, lbfgs=lbfgs, kw=kw, dev=dev,
                            batch_size=batch_size, location=location, direction_mode=gopt.get("direction", "off"),
                            placebo_days=gopt.get("placebo_days", 0), xs_n=xs_n,
                            **({} if block is None else {"block": block}))
        gate = dict(held["report"], holdout=hold)
        counts, days, supported = held["counts"], held["days"], held["supported"]
        row_groups = [int(g) for g in torch.nonzero(supported).flatten()]
        trainable = supported & torch.from_numpy(held["admitted"])
        fit_groups = [int(g) for g in torch.nonzero(trainable).flatten()]
        t_gate = time.time() - t0
    elif gopt["on"]:
        t0 = time.time()
        admitted, gate = forward_gate(net_self, net_rel, prep, panel, train_items, xs_stat, has, grp, dcfg, lcfg,
                                      train_span=(train_start, train_end), blocks=gopt["blocks"], se_mult=gopt["se_mult"],
                                      block_days=gopt["block_days"], min_rows=min_rows, names=names,
                                      stats=list(ncfg.rel_stats), wq=wq, psi=psi, l2=l2, lbfgs=lbfgs, kw=kw, dev=dev,
                                      batch_size=batch_size, location=location, direction_mode=gopt.get("direction", "off"),
                                      schedule=gopt.get("schedule", "equal"), xs_n=xs_n, parent_config=art.configs,
                                      **({} if block is None else {"block": block}),
                                      **({} if min_days == 0 else {"min_days": min_days}))
        trainable = supported & torch.from_numpy(admitted)               # fitted in the final fit
        fit_groups = [int(g) for g in torch.nonzero(trainable).flatten()]
        for name, m in gate["markets"].items():
            m["supported"] = bool(supported[m["code"]])
        t_gate = time.time() - t0

    # ---- the fit --------------------------------------------------------------------------------------------------------
    t0 = time.time()
    CTL.emit("relational_fit", out_dir=str(out))
    CTL.poll("relational_fit")               # (and every L-BFGS evaluation of the fit, when a market is fitted)
    if held is not None:                     # the holdout gate's prefix fit IS the final one (block.result too)
        B, fit = held["B"], held["fit"]
    elif block is None:
        B, fit = fit_stage(cache, None if cache is None else torch.from_numpy(xs_stat[live]), n_groups, row_groups,
                           fit_groups, psi, (n_groups, len(ncfg.rel_stats), int(net_rel.xs.B.shape[2])), l2=l2, lbfgs=lbfgs,
                           kw=kw, location=location)
    else:                                                    # L36: the hidden term is fitted with the loadings
        if own_live is not None:
            block.x = block.inputs(xs_stat[live], xs_n[live], own_live)
        B, fit = fit_stage(cache, None if cache is None else torch.from_numpy(xs_stat[live]), n_groups, row_groups,
                           fit_groups, psi, (n_groups, len(ncfg.rel_stats), int(net_rel.xs.B.shape[2])), l2=l2, lbfgs=lbfgs,
                           kw=kw, block=block, location=location)
    del cache
    t_fit = time.time() - t0
    with torch.no_grad():
        net_rel.xs.B.copy_(B.to(dev))
        if location is not None:
            net_rel.xs.loc_B.copy_(location["result"].to(dev))
            if location.get("conditional", False):
                net_rel.xs.loc_C.copy_(location["result_c"].to(dev))
    if block is not None:
        block.write(net_rel)

    # ---- selection slice: REL and the SELF parent on the same dense rows ------------------------------------------------
    t0 = time.time()
    CTL.emit("relational_selection", out_dir=str(out))
    sel_feed = _stage_feed(art.configs, prep, sel_end)
    sel = score_rows({"self": net_self, "rel": net_rel}, prep, panel, sel_items, dcfg, lcfg, sel_end, dev, batch_size,
                     external=sel_feed)
    Ls, Lr, V, asof_sel = sel["L"]["self"], sel["L"]["rel"], sel["V"], sel["asof"]
    _check_strict_grid(wts, cells, V)
    # Second (selection-slice) safeguard. Forward-gate success alone need not
    # generalize: zero each market whose independent-in-time *selection slice*
    # fails paired sCRPS or direction Brier. This is model selection, NOT an
    # untouched test and is opt-in to preserve previous artifact semantics.
    selection_mode = str(tcfg.get("rel_selection_guard", "off"))
    if selection_mode != "off":
        if gate is None:
            raise RelationalError("train.rel_selection_guard requires a forward gate")
        before = [names[g] for g in fit_groups]
        evidence, pruned = {}, []
        for g in list(fit_groups):
            market_rows = sel["group"] == g
            valid_market = V & market_rows[:, None]
            crps = paired(Lr, Ls, valid_market, wq, asof_sel, gopt["block_days"])
            brier = paired(sel["D"]["rel"], sel["D"]["self"], valid_market, wq, asof_sel, gopt["block_days"])
            accepted = selection_guard_accept(crps, brier, mode=selection_mode)
            evidence[names[g]] = {"sCRPS": crps, "direction_Brier": brier, "accepted": bool(accepted)}
            if not accepted:
                pruned.append(g)
        if pruned:
            with torch.no_grad():
                for g in pruned:
                    B[g].zero_()
                    net_rel.xs.B[g].zero_()
                    if location is not None:
                        location["result"][g].zero_()
                        net_rel.xs.loc_B[g].zero_()
                        if location.get("conditional", False):
                            location["result_c"][g].zero_()
                            net_rel.xs.loc_C[g].zero_()
                    if block is not None:
                        for key in block.readouts:
                            block.result[key][g].zero_()
                            getattr(net_rel.xs, key)[g].zero_()
                    trainable[g] = False
            fit_groups = [g for g in fit_groups if g not in pruned]
            # The stored checkpoint and every reported score must be recomputed
            # from the *retained* tensors, never the discarded candidate.
            sel = score_rows({"self": net_self, "rel": net_rel}, prep, panel, sel_items,
                             dcfg, lcfg, sel_end, dev, batch_size, external=sel_feed)
            Ls, Lr, V, asof_sel = sel["L"]["self"], sel["L"]["rel"], sel["V"], sel["asof"]
        gate["selection_guard"] = {
            "mode": selection_mode, "original_admitted": before, "retained": [names[g] for g in fit_groups],
            "pruned": [names[g] for g in pruned], "evidence": evidence,
            "meaning": "selection-period safeguard, not untouched OOS evidence",
            "fit_loss_after_is_candidate": False,
        }
        gate["admitted"] = [names[g] for g in fit_groups]
        for g in pruned:
            m = gate["markets"][names[g]]
            m["forward_decision"] = m.get("decision")
            m["decision"] = "selection_guard_rejected"
            m["admitted"] = False
        if pruned:
            gate["selection_guard"]["candidate_fit_loss_after"] = fit["loss_after"]
            _retain_fit_loss(fit, fit_groups)
    cl = cluster_ids(asof_sel)
    s_self, s_rel = cells_score_se(np.where(V, Ls, 0.0), V, wq, cl), cells_score_se(np.where(V, Lr, 0.0), V, wq, cl)
    has_sel = (sel["xs_n"] >= int(ncfg.rel_min_peers)) & (sel["group"] != UNKNOWN_GROUP)
    by_group = {}
    for g in range(1, n_groups):
        m = sel["group"] == g
        if not m.any():
            continue
        Vg = V & m[:, None]
        by_group[names[g]] = {"anchors": int(m.sum()), "anchors_with_term": int((m & has_sel).sum()),
                              "trained": bool(trainable[g]), "day": paired(Lr, Ls, Vg, wq, asof_sel, 1),
                              "block21": paired(Lr, Ls, Vg, wq, asof_sel, BLOCK_DAYS),
                              "direction_brier": paired(sel["D"]["rel"], sel["D"]["self"], Vg, wq, asof_sel, BLOCK_DAYS)}
    per_cell = {}
    for q, (d, h) in enumerate(cells):
        one = np.zeros(len(cells))
        one[q] = 1.0
        pc_ = paired(Lr, Ls, V, one, asof_sel, 1)
        dc_ = paired(sel["D"]["rel"], sel["D"]["self"], V, one, asof_sel, 1)
        per_cell[f"{d},{h}"] = {"self": _num(s_self["cell_mean"][q]), "rel": _num(s_rel["cell_mean"][q]),
                                "diff": pc_["diff"], "se": pc_["se"], "n": int(V[:, q].sum()),
                                "direction_brier_diff": dc_["diff"], "direction_brier_se": dc_["se"]}
    selection = {
        "rows": "every observed target bar with validation_start <= available < validation_end (close anchors, stride 1), "
                "labels purged at validation_end; sCRPS, PROTOCOL section 8 weights of the panel",
        "anchors": len(sel_items), "anchors_with_term": int(has_sel.sum()),
        "self": {"score": _num(s_self["score"]), "se": _num(s_self["se"])},
        "rel": {"score": _num(s_rel["score"]), "se": _num(s_rel["se"])},
        "rel_minus_self": {"day": paired(Lr, Ls, V, wq, asof_sel, 1), "block21": paired(Lr, Ls, V, wq, asof_sel, BLOCK_DAYS)},
        "direction_brier": {
            "event": "P(log return > 0) from the same Gaussian mixture; smaller Brier is better",
            "self": _num(cells_score_se(np.where(V, sel["D"]["self"], 0.0), V, wq, cl)["score"]),
            "rel": _num(cells_score_se(np.where(V, sel["D"]["rel"], 0.0), V, wq, cl)["score"]),
            "rel_minus_self": {"day": paired(sel["D"]["rel"], sel["D"]["self"], V, wq, asof_sel, 1),
                               "block21": paired(sel["D"]["rel"], sel["D"]["self"], V, wq, asof_sel, BLOCK_DAYS)},
        },
        "by_group": by_group, "per_cell": per_cell,
        "primary_weights": {f"{d},{h}": float(w / wq[wq > 0].sum()) for (d, h), w in zip(cells, wq) if w > 0},
    }
    # the trainer's own selection anchors (data.row_stride, the config's anchor mode): the score a trainer would record
    anchor_items = anchors_for(prep, panel, sel_start, sel_end, dcfg, visible_only=True)
    raw_score = None
    if anchor_items:
        an = score_rows({"rel": net_rel}, prep, panel, anchor_items, dcfg, lcfg, sel_end, dev, batch_size,
                        external=sel_feed)
        raw_score = _num(cells_score_se(np.where(an["V"], an["L"]["rel"], 0.0), an["V"], wq, cluster_ids(an["asof"]))["score"])
    t_sel = time.time() - t0

    # ---- artifact: the parent's tensors (byte-equal) + xs.B --------------------------------------------------------------
    tensors = dict(art.tensors)
    tensors["xs.B"] = B.numpy()
    if location is not None:
        tensors["xs.loc_B"] = location["result"].numpy()
        if location.get("conditional", False):
            tensors["xs.loc_C"] = location["result_c"].numpy()
    if block is not None:                                    # the hidden term's read-out and trunk (float32, as stored)
        for key in block.readouts:
            tensors[f"xs.{key}"] = block.result[key].numpy()
        for k, v in block.result["trunk"].items():
            tensors[f"xs.trunk.{k}"] = v.numpy()
    own = set(net_rel.state_dict())
    if set(tensors) != own:
        raise RelationalError("internal: the REL tensors do not match the REL network")
    configs = copy.deepcopy(art.configs)
    # The parent SELF classifier does not represent the child's requested time/peer scope.
    configs.pop("ternary", None)
    configs.pop("ternary_order", None)
    configs.get("train", {}).pop("ternary_direction", None)
    configs.get("train", {}).pop("ternary_horizons", None)
    configs.get("train", {}).pop("dic_sign", None)
    direction = tcfg.get("ternary_direction", "off")
    if direction in ("close_position", "price_regime"):  # frozen REL retains the parent feature contract
        direction = "immediate"
    if direction != "off":
        from types import SimpleNamespace
        from . import ternary
        end = train_end if held is None else int(gate["holdout_start"])
        seed = int(tcfg["seed"])
        # Frozen REL gates are not trained for this objective. Keep its classifier target-only.
        stage = SimpleNamespace(prep=prep, panel=panel, ncfg=ncfg, dcfg=dcfg, lcfg=lcfg, allow_peers=False,
                                train_start=train_start, train_end=end, seed=seed, eval_seed=seed + 1_000_003,
                                placebo=False, explicit_items=None)
        fitted, ternary_report = ternary.fit(stage, direction, dic_sign=tcfg.get("dic_sign", False),
                                               horizons=bool(tcfg.get("ternary_horizons", False)),
                                               horizon_fit=str(tcfg.get("ternary_horizon_fit", "transport")))
        configs.setdefault("train", {})["ternary_direction"] = direction
        if tcfg.get("dic_sign", False):
            configs["train"]["dic_sign"] = True
        if tcfg.get("ternary_horizons", False):
            configs["train"]["ternary_horizons"] = True
        if fitted is not None:
            configs["ternary"] = fitted
    configs["net"] = ncfg.to_dict()
    configs["data"] = data_config_dict(dcfg)
    configs["panel"] = T.panel_to_dict(panel)
    configs["config_hash"] = chash
    configs["relational"] = {"stage": STAGE_FROZEN, "l2": l2, "min_group_rows": min_rows, "w_nll": w_nll, "w_crps": w_crps,
                             "fit_rows": "dense", "fit_queries": "eval_dh",
                             "base_config_hash": art.configs.get("config_hash")}
    if fit_h > 0:
        configs["relational"]["fit_query"] = [1, fit_h]
    if ref_max is not None:                                  # G3 option; absent at the default: the earlier artifact exactly
        configs["relational"]["loss_scale"] = {"mode": "reference", "ratio_max": float(ref_max)}
    # Record the effective objective after applying the Stage C floors.
    objective = {}
    if fit_query_mask is not None:
        objective["fit_query_subset"] = [list(cell) for cell, used in zip(cells, fit_query_mask.tolist()) if used]
    if kw.get("w_brier", 0.) > 0.:
        objective["w_brier"] = float(kw["w_brier"])
    if location is not None and location.get("ic_weight", 0.) > 0.:
        objective["rel_fit_direction_lbfgs"] = True
        objective["ic_weight"] = float(location["ic_weight"])
    configs["relational"].update(objective)
    if rnll["nll_soft_cap"] > 0.0:
        configs["relational"]["nll_soft_cap"] = float(rnll["nll_soft_cap"])
        configs["relational"]["nll_tail_tau"] = float(rnll["nll_tail_tau"])
    if location is not None:
        configs["relational"]["signed_location"] = {
            "bound": float(ncfg.rel_loc_bound), "l2": float(l2),
            "target_interaction": bool(ncfg.rel_loc_own),
            "fit": "the same Stage-C L-BFGS and prior-only acceptance gate as xs.B"}
    if gate is not None:
        configs["relational"]["forward_gate"] = {"blocks": gopt["blocks"], "se_mult": gopt["se_mult"],
                                                 "block_days": gopt["block_days"], "admitted": list(gate["admitted"])}
        if "schedule" in gopt:
            configs["relational"]["forward_gate"]["schedule"] = gopt["schedule"]
        if "direction" in gopt:
            configs["relational"]["forward_gate"]["direction_mode"] = gopt["direction"]
        if held is not None:                                 #  options; absent at their defaults
            configs["relational"]["forward_gate"].update(mode="holdout", holdout=hold, holdout_start=int(gate["holdout_start"]))
        if "placebo_days" in gopt:
            configs["relational"]["forward_gate"]["placebo_days"] = gopt["placebo_days"]
    if min_days > 0:
        configs["relational"]["min_group_days"] = min_days
    # (rmf.rel_acceptance): the per-market decision with its evidence, carried by every continuation (meta:
    # outside the model id, a deterministic function of what the id covers)
    rel_policy = RA.stage_c_policy(names=names, field=field, trained=[bool(x) for x in trainable],
                                   supported=[bool(x) for x in supported], counts=[int(x) for x in counts],
                                   min_rows=min_rows, day_counts=[int(x) for x in days] if (min_days > 0 or held) else None,
                                   min_days=min_days, gate=gate, base_model_id=art.model_id)
    if block is not None:                                    # absent without the hidden term: the earlier artifact exactly
        configs["relational"]["hidden_term"] = {"hidden": block.width, "layers": int(ncfg.rel_layers),
                                                "bound": float(ncfg.rel_bound), "seed": int(tcfg["seed"]),
                                                "l2": float(l2) if block.l2 is None else float(block.l2),
                                                "fit": "with the loadings (one L-BFGS); ridge on B and R; no dropout"}
        if "loc_R" in block.result:
            configs["relational"]["hidden_term"]["location_readout"] = "xs.loc_R shares the trunk and readout ridge"
    scope = copy.deepcopy(art.scope)
    if held is None:
        scope.update(selection_span=[sel_start, sel_end], validation_span=[sel_start, sel_end])
    else:
        configs["split"] = {**split, "train_end": _ns_iso(int(gate["holdout_start"]))}
        scope.update(train_span=[train_start, int(gate["holdout_start"])],
                     selection_span=[sel_start, sel_end], validation_span=[sel_start, sel_end],
                     available_from=int(T.max_available(prep)))
    scope["available_from"] = max(int(T.max_available(prep)), int(art.scope.get("available_from") or T.max_available(prep)))
    if scope.get("validated"):
        scope["parent_validated"], scope["validated"] = scope["validated"], []
    # the code that fitted this stage (rmf.__version__ and its git identity), the parent's kept as parent_code*; outside
    # the model id like every scope.versions entry
    scope["versions"] = T.child_versions(art.scope.get("versions"))
    scope["data_versions"] = {"train": data_version}
    scope["seen_economic_ids"] = sorted(set(scope.get("seen_economic_ids", []))
                                        | T._fitted_economic_ids(prep, panel, target_only=False))
    scope.update(seal_policy.scope_entries())
    fields = v2_fields_of(art)
    if fields is not None:
        fields = dict(fields, variant=VARIANT_REL, base_model_id=art.model_id)
    if direction != "off":
        # Match chash before pin_parent_semantics adapts the private working copy.
        ternary.set_law_order(config, configs, scope, tensors, art.calibration,
                              {"parent_model_id": art.model_id, "update_kind": UPDATE_KIND}, schema_key_of(art), fields)
    # the last moment a stop is honoured (rmf.controls): the artifact, config, checkpoint and report are written below
    CTL.emit("finalize", out_dir=str(out), selection_score=_num(s_rel["score"]))
    pinned = CTL.created_at()                                # TrainControls.created_at: identical artifact bytes
    model_id = save_artifact(out / "model.rmf", kind=KIND_NET, tensors=tensors, configs=configs, scope=scope,
                             calibration=copy.deepcopy(art.calibration),
                             meta={"system": meta.get("system"), "fold": meta.get("fold"), "seed": art.meta.get("seed"),
                                   "base_model_id": art.model_id, "relational_stage": STAGE_FROZEN,
                                   RA.META_KEY: rel_policy},
                             parent_model_id=art.model_id, update_kind=UPDATE_KIND, schema=schema_key_of(art), v2=fields,
                             **({} if pinned is None else {"created_at": pinned}))
    (out / "config.json").write_text(json.dumps(cfg, indent=1, sort_keys=True), encoding="utf-8")
    # the REL tensors in the trainer's checkpoint layout (read by scripts/dense_diagnostic.py; not resumable)
    ck = {"model": {k: v.detach().cpu() for k, v in net_rel.state_dict().items()},
          "state": {"epoch": 0, "step": 0, "history": "[]", "best": float("nan") if raw_score is None else float(raw_score),
                    "best_epoch": 0, "bad": 0, "finished": True},
          "config_hash": chash, "data_version": data_version, "package_version": __version__,
          "sealed_data_used": bool(sealed_used)}
    tmp = out / "best.pt.tmp"
    torch.save(ck, tmp)
    os.replace(tmp, out / "best.pt")

    norms = torch.sqrt((B.double() ** 2).sum(dim=(1, 2)))
    dev_rep = device_report(dev)
    report = {
        "kind": UPDATE_KIND, "stage": STAGE_FROZEN, "family": cfg["net"]["family"], "mode": ncfg.mode, "panel": panel.name,
        "config": cfg, "config_hash": chash, "data_version": data_version, "model_id": model_id,
        "parent_model_id": art.model_id, "parent_artifact": str(self_artifact_path), "artifact_schema": schema_key_of(art),
        "variant": VARIANT_REL if fields is not None else None,
        "parent_data_version": art.scope.get("data_versions", {}).get("train"),
        "data_version_equals_parent": art.scope.get("data_versions", {}).get("train") == data_version,
        "device_report": dev_rep, "peak_ram_bytes": T.peak_ram_bytes(), "n_params": int(net_rel.n_params()),
        "n_params_added": int(sum(p.numel() for p in net_rel.xs.parameters())),
        # the real counts of the built REL network; "trainable" = what this stage fits (the relational block)
        "params": count_report({k: tuple(v.shape) for k, v in net_rel.named_parameters()},
                               trainable={k: k.startswith("xs.") for k, _ in net_rel.named_parameters()}),
        "relational": {
            "stats": list(ncfg.rel_stats), "group_field": field, "min_peers": int(ncfg.rel_min_peers),
            "fresh_bars": float(ncfg.rel_fresh_bars), "l2": l2, "min_group_rows": min_rows,
            "groups": {names[g]: {"code": g, "train_rows_with_term": int(rows_has[g]),
                                  "train_rows_counted": int(counts[g]), "trained": bool(trainable[g]),
                                  "loading_norm": float(norms[g])} for g in range(1, n_groups)},
            "trained_groups": [names[g] for g in fit_groups],
            "loadings_norm": float(torch.sqrt((B.double() ** 2).sum())),
            "loadings": {names[g]: {s: [float(x) for x in B[g, j]] for j, s in enumerate(ncfg.rel_stats)}
                         for g in fit_groups},
            "train": {**objective, "anchors": len(train_items), "anchors_with_term": int(has.sum()), "fit_rows": int(fit["n_rows"]),
                      "fit_valid_cells": int(fit["n_valid"]), "loss_before": fit["loss_before"],
                      "loss_after": fit["loss_after"], "lbfgs_iterations": int(fit["iterations"]),
                      "lbfgs_evaluations": int(fit["evaluations"]),
                      "loss": "mean over the valid (row, query) of w_nll * (NLL + log scale_mult) + w_crps * CRPS * "
                              "scale_mult (the trainer's score), without the ridge term" +
                              (" + w_brier * sign Brier" if kw.get("w_brier", 0.0) > 0.0 else "") +
                              ("; optimization also uses cohort residual IC, excluded from reported loss"
                               if objective.get("ic_weight") else ""),
                      "queries": [list(c) for c in cells]},
        },
        "selection": {**selection, "raw_score": raw_score},
        "calibration": "the parent's record, unchanged (not refitted)",
        "split": {"train": [train_start, train_end], "selection": [sel_start, sel_end]},
        "weights_version": wts.version, "sealed_data_used": bool(sealed_used), "meta": meta, "seed": art.meta.get("seed"),
        "timings": {"data_s": t_data, "xs_s": t_xs, "base_cache_s": t_cache, "fit_s": t_fit, "selection_s": t_sel,
                    "wall_s": time.time() - t_start},
    }
    if fit_h > 0:
        report["relational"]["train"]["fit_query"] = [1, fit_h]
        if gate is not None:
            gate["fit_query"] = [1, fit_h]
    if location is not None:
        ln = torch.sqrt((location["result"].double() ** 2).sum(dim=(1, 2)))
        report["relational"]["signed_location"] = {
            "bound": float(ncfg.rel_loc_bound), "l2": float(l2),
            "target_interaction": bool(ncfg.rel_loc_own),
            "norm": float(torch.sqrt((location["result"].double() ** 2).sum())),
            "loadings": {names[g]: {stat: [float(v) for v in location["result"][g, j]]
                                     for j, stat in enumerate(ncfg.rel_stats)} for g in fit_groups},
            "meaning": "one standardized signed GMM location correction for every component, not a trading action"}
        for g in range(1, n_groups):
            report["relational"]["groups"][names[g]]["location_norm"] = float(ln[g])
        if location.get("conditional", False):
            cn = torch.sqrt((location["result_c"].double() ** 2).sum(dim=(1, 2)))
            report["relational"]["signed_location"]["conditional_norm"] = float(
                torch.sqrt((location["result_c"].double() ** 2).sum()))
            report["relational"]["signed_location"]["conditional_loadings"] = {
                names[g]: {stat: [float(v) for v in location["result_c"][g, j]]
                           for j, stat in enumerate(ncfg.rel_stats)} for g in fit_groups}
            for g in range(1, n_groups):
                report["relational"]["groups"][names[g]]["conditional_norm"] = float(cn[g])
    if block is not None:
        r_norm = torch.sqrt((block.result["R"].double() ** 2).sum(dim=(1, 2)))
        report["relational"]["hidden_term"] = {
            "hidden": block.width, "layers": int(ncfg.rel_layers), "bound": float(ncfg.rel_bound),
            "inputs": "xs_stat, log1p(xs_n), the target's last-bar features with |f0| and max(-f0, 0), its query scalars",
            "n_inputs": int(net_rel.xs.n_in), "readout_norm": float(torch.sqrt((block.result["R"].double() ** 2).sum())),
            "seed": int(tcfg["seed"])}
        if "loc_R" in block.result:
            report["relational"]["hidden_term"]["location_readout_norm"] = float(block.result["loc_R"].double().norm())
        for g in range(1, n_groups):
            report["relational"]["groups"][names[g]]["readout_norm"] = float(r_norm[g])
    if gate is not None:
        report["relational"]["gate"] = gate
        for name, m in gate["markets"].items():
            report["relational"]["groups"][name].update(supported=m["supported"], admitted=m["admitted"])
        report["timings"]["gate_s"] = t_gate
    if min_days > 0 or held is not None:     # (absent at the defaults: the report of before)
        for g in range(1, n_groups):
            report["relational"]["groups"][names[g]]["train_days_counted"] = int(days[g])
        report["relational"]["min_group_days"] = min_days
    # the acceptance policy the artifact carries (meta); top level, outside the "relational" block of before
    report["rel_acceptance"] = rel_policy
    if direction != "off":
        report["ternary_direction"] = ternary_report
    T._atomic_text(out / "training.json", json.dumps(report, indent=1, sort_keys=True, default=_json_default))
    return report


# ================================================================================================= score_window
def _run_paths(run) -> tuple:
    """``(model.rmf, config.json)`` of a run directory or of a ``model.rmf`` path."""
    src = Path(run)
    return (src / "model.rmf", src / "config.json") if src.is_dir() else (src, src.parent / "config.json")


def _as_ns(t) -> int:
    return iso_to_ns(t) if isinstance(t, str) else int(t)


def score_window(rel_run, self_run, start, end, *, device: str = "cpu", weights=None, block_days: int = BLOCK_DAYS,
                 store: Store | None = None, config: Mapping | None = None, batch_size: int = PASS_BATCH,
                 lag_placebo_days: int | None = None) -> dict:
    """An existing REL artifact and its SELF parent on the dense rows of ``[start, end)``, WITHOUT refitting anything
    (module docstring): every observed target bar with ``start <= available < end`` (close anchors, stride 1), labels
    purged at ``end``, sCRPS with the evaluation weights of the panel -- the rows and the metric of the training
    report's selection block, so the selection window reproduces that block.

    ``rel_run`` / ``self_run``: run directories (``model.rmf``) or ``model.rmf`` paths; the REL artifact's parent must be
    the SELF artifact.  ``start`` / ``end``: tz-aware ISO strings or UTC ns.  ``config``: the REL run's merged config
    (default: ``<rel run>/config.json``); ``store``: the data instead of the panel's path.  The data are cut and
    physically truncated at ``end``: nothing at/after it is read.  A window that reaches beyond the research seal of the
    panel's bar size (daily and longer: 2025-01-01) is refused with ``SealViolation`` before anything is loaded, whatever
    ``protocol.seal_policy`` the config holds (the result is material of the research protocol); the trainer's guards
    (``load_store_cut``, ``check_seal``) apply on top.  Nothing is written."""
    t_start = time.time()
    rel_path, cfg_path = _run_paths(rel_run)
    self_path, _ = _run_paths(self_run)
    start_ns, end_ns, block_days = _as_ns(start), _as_ns(end), int(block_days)
    if not end_ns > start_ns:
        raise RelationalError(f"empty window: start {start!r} >= end {end!r}")
    if block_days < 1:
        raise RelationalError("block_days must be >= 1")
    cfg = json.loads(json.dumps(config)) if config is not None else json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    if len(cfg["panels"]) != 1:
        raise RelationalError("exactly one panel per run is supported")
    pe = cfg["panels"][0]
    seal = research_seal_ns(float(pe["bar_seconds"]))
    if end_ns > seal:
        raise SealViolation(f"the window end {end!r} is beyond the research seal {seal} of bar_seconds={pe['bar_seconds']}: "
                            "sealed data are never scored here")
    art, art_self = load_artifact(rel_path), load_artifact(self_path)
    if art.kind != KIND_NET or art.update_kind != UPDATE_KIND or art.configs["net"].get("rel") != "xs":
        raise RelationalError(f"{rel_path} is not a frozen-base REL artifact (update kind {art.update_kind!r})")
    if art.parent_model_id != art_self.model_id:
        raise RelationalError(f"the REL artifact's parent is {art.parent_model_id}, the SELF artifact is {art_self.model_id}")
    fcfg, dcfg, lcfg = FeatureConfig.from_config(cfg), DataConfig.from_config(cfg), LabelConfig.from_config(cfg)
    if (_canon(fcfg.to_dict()) != _canon(art.configs["feature"]) or _canon(asdict(lcfg)) != _canon(art.configs["label"])
            or _canon(data_config_dict(dcfg)) != _canon(art.configs["data"])):
        raise RelationalError("the config's feature / label / data sections differ from the REL artifact's")
    dev = resolve_device(device)

    st = store if store is not None else T.load_store_cut(pe["path"], end_ns, allow_sealed=False)
    prep = prepare(T._training_store(st, end_ns), fcfg, _rv_end_ns=end_ns,
                   sources=T.panel_sources(pe, fcfg, end_ns, allow_sealed=False))
    del st
    data_version = prep.data_version
    prep = T.truncate_prepared(prep, end_ns)
    if T.max_available(prep) >= end_ns:
        raise RelationalError("truncation failed: data at/after the window end is loaded")
    prep = bind_artifact_vocab(prep, [Member(art, KIND_NET)])
    panel = T.panel_from_config(pe, prep)
    T.check_seal(prep, panel, end_ns, RESEARCH_POLICY)
    wts = T.load_weights(weights, cfg["calibration"]["weights_version"])
    if isinstance(wts, EqualAllWeights):
        wts.bind(panel.name, dcfg.eval_dh)
    d_q, h_q = eval_queries(dcfg)
    cells = [(int(d), int(h)) for d, h in zip(d_q, h_q)]
    wq = np.array([wts.weight(panel.name, d, h) for d, h in cells])
    if not (wq > 0).any():
        raise RelationalError(f"the protocol weights carry no cell with weight > 0 for panel {panel.name!r} on {cells}")
    items = anchors(prep, panel, start_ns, end_ns, stride=1, mode="target_close", visible_only=True)
    if not items:
        raise RelationalError("no dense row in the window")
    if min(i[2] for i in items) < start_ns or max(i[2] for i in items) >= end_ns:
        raise RelationalError("dense anchor outside the window")

    lookback = int(dcfg.lookback)
    net_self = Net(NetConfig.from_dict(art_self.configs["net"]), lookback=lookback)
    net_self.load_state_dict(art_self.state_dict())
    ncfg = NetConfig.from_dict(art.configs["net"])
    net_rel = Net(ncfg, lookback=lookback)
    net_rel.load_state_dict(art.state_dict())
    for k, v in art_self.tensors.items():
        if k not in art.tensors or art.tensors[k].tobytes() != v.tobytes():
            raise RelationalError(f"tensor {k!r} of the REL artifact is not its parent's")
    net_self.to(dev).eval()
    net_rel.to(dev).eval()
    field = CATEGORY_FIELDS[net_rel.xs_col]
    n_groups, min_peers = int(net_rel.xs.n_groups), int(ncfg.rel_min_peers)
    values = list(prep.meta.vocab[field])
    if len(values) + 1 != n_groups:
        raise RelationalError(f"{field}: the vocabulary bound to the data has {len(values)} values, the network {n_groups - 1}")
    norms = torch.sqrt((net_rel.xs.B.detach().double().cpu() ** 2).sum(dim=(1, 2)))

    window_feed = _stage_feed(art_self.configs, prep, end_ns)
    sel = score_rows({"self": net_self, "rel": net_rel}, prep, panel, items, dcfg, lcfg, end_ns, dev, batch_size,
                     external=window_feed)
    Ls, Lr, V, asof = sel["L"]["self"], sel["L"]["rel"], sel["V"], sel["asof"]
    _check_strict_grid(wts, cells, V)
    cl = cluster_ids(asof)
    s_self, s_rel = cells_score_se(np.where(V, Ls, 0.0), V, wq, cl), cells_score_se(np.where(V, Lr, 0.0), V, wq, cl)
    has = (sel["xs_n"] >= min_peers) & (sel["group"] != UNKNOWN_GROUP)
    by_group = {}
    for g in range(1, n_groups):
        m = sel["group"] == g
        if not m.any():
            continue
        Vg = V & m[:, None]
        by_group[values[g - 1]] = {"anchors": int(m.sum()), "anchors_with_term": int((m & has).sum()),
                                   "loading_norm": float(norms[g]), "day": paired(Lr, Ls, Vg, wq, asof, 1),
                                   "block": paired(Lr, Ls, Vg, wq, asof, block_days),
                                   "direction_brier": paired(sel["D"]["rel"], sel["D"]["self"], Vg, wq,
                                                             asof, block_days)}
    # Optional negative control, evaluated only AFTER fitting, on exactly the same rows/labels.
    # A shifted peer snapshot uses earlier as-of values of the same target's own peer universe,
    # avoiding the invalid "borrow another ticker's exclusion set" shortcut.
    lag_report = None
    if lag_placebo_days is not None:
        if isinstance(lag_placebo_days, bool) or int(lag_placebo_days) != lag_placebo_days or int(lag_placebo_days) < 1:
            raise RelationalError("lag_placebo_days must be an integer >= 1")
        live_x, live_n, live_groups = xs_rows(prep, panel, dcfg, items)
        if not np.array_equal(live_n, sel["xs_n"]) or not np.array_equal(live_groups, sel["group"]):
            raise RelationalError("lagged placebo: peer count or market-group mismatch with scorer")
        delayed_x, delayed_n, prior = lagged_xs_control(items, live_x, live_n, live_groups,
                                                       int(lag_placebo_days) * DAY_NS)
        lag = score_rows({"lag": net_rel}, prep, panel, items, dcfg, lcfg, end_ns, dev, batch_size,
                         xs_override=(delayed_x, delayed_n), external=window_feed)
        if not np.array_equal(lag["asof"], asof) or not np.array_equal(lag["V"], V):
            raise RelationalError("lagged placebo: target timing or label mask changed")
        matched = prior & (live_n >= min_peers) & (delayed_n >= min_peers) & (live_groups != UNKNOWN_GROUP)
        vm = V & matched[:, None]
        lag_report = {
            "status": "compared" if bool(vm.any()) else "insufficient_matched_rows",
            "kind": "prior_same_target_peer_state",
            "days_min_shift": int(lag_placebo_days),
            "note": "An earlier target-specific as-of peer snapshot, NOT independently shuffled context, NOT a causal proof",
            "anchors_matched": int(matched.sum()),
            "anchors_total": len(items),
            "matched_valid_cells": int(vm.sum()),
            "live_rel_minus_lag_rel": paired(Lr, lag["L"]["lag"], vm, wq, asof, block_days),
            "live_rel_minus_self": paired(Lr, Ls, vm, wq, asof, block_days),
            "direction_live_rel_minus_lag_rel": paired(sel["D"]["rel"], lag["D"]["lag"],
                                                       vm, wq, asof, block_days),
            "by_group": {values[g - 1]: {
                "anchors_matched": int((matched & (sel["group"] == g)).sum()),
                "sCRPS_live_minus_lag": paired(Lr, lag["L"]["lag"],
                                              vm & (sel["group"] == g)[:, None], wq, asof, block_days)}
                         for g in range(1, n_groups) if np.any(matched & (sel["group"] == g))}
        }
    split = art.configs.get("split", {})
    result = {
        "kind": "relational_score", "rel_artifact": str(rel_path), "self_artifact": str(self_path),
        "rel_model_id": art.model_id, "self_model_id": art_self.model_id, "panel": panel.name,
        "window": [start_ns, end_ns], "store_cut": end_ns, "data_version": data_version, "refit": False,
        "rows": "every observed target bar with start <= available < end (close anchors, stride 1), labels purged at end; "
                "sCRPS, PROTOCOL section 8 weights of the panel",
        "anchors": len(items), "anchors_with_term": int(has.sum()), "block_days": block_days,
        "self": {"score": _num(s_self["score"]), "se": _num(s_self["se"])},
        "rel": {"score": _num(s_rel["score"]), "se": _num(s_rel["se"])},
        "rel_minus_self": {"day": paired(Lr, Ls, V, wq, asof, 1), "block": paired(Lr, Ls, V, wq, asof, block_days)},
        "direction_brier": {
            "event": "P(log return > 0) from the same Gaussian mixture; smaller Brier is better",
            "self": _num(cells_score_se(np.where(V, sel["D"]["self"], 0.0), V, wq, cl)["score"]),
            "rel": _num(cells_score_se(np.where(V, sel["D"]["rel"], 0.0), V, wq, cl)["score"]),
            "rel_minus_self": {"day": paired(sel["D"]["rel"], sel["D"]["self"], V, wq, asof, 1),
                               "block": paired(sel["D"]["rel"], sel["D"]["self"], V, wq, asof, block_days)},
        },
        "by_group": by_group,
        "primary_weights": {f"{d},{h}": float(w / wq[wq > 0].sum()) for (d, h), w in zip(cells, wq) if w > 0},
        "weights_version": wts.version, "artifact_split": split,
        "window_starts_at_or_after_selection_end": (bool(start_ns >= iso_to_ns(split["validation_end"]))
                                                    if "validation_end" in split else None),
        "sealed_data_used": False, "device_report": device_report(dev), "seconds": time.time() - t_start,
    }
    if lag_report is not None:
        result["lag_placebo"] = lag_report
    return result


def score_main(argv: Sequence[str]) -> int:
    """``python rmf/scripts/train_relational.py score --rel-run <dir> --self-run <dir> --start <ISO> --end <ISO>
    [--block-days 21] [--device cpu] [--weights <file>] [--threads N] [--out <new json>]`` (:func:`score_window`): prints
    the result as one JSON line (and writes it to ``--out``, never over an existing file); non-zero on a refusal."""
    import argparse

    ap = argparse.ArgumentParser(prog="python rmf/scripts/train_relational.py score", description=score_window.__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rel-run", required=True, help="a finished REL run directory (model.rmf, config.json) or its model.rmf")
    ap.add_argument("--self-run", required=True, help="the SELF parent's run directory or model.rmf")
    ap.add_argument("--start", required=True, help="window start (tz-aware ISO-8601, inclusive)")
    ap.add_argument("--end", required=True, help="window end (exclusive); the store is cut here")
    ap.add_argument("--block-days", type=int, default=BLOCK_DAYS, help="days per cluster of the block standard error")
    ap.add_argument("--lag-placebo-days", type=int, default=None,
                    help="opt-in negative control: compare REL to its own same-target peer state from >= N days earlier")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "directml"])
    ap.add_argument("--weights", default=None, help="PROTOCOL section 8 weights file (default: configs/protocol_weights.json)")
    ap.add_argument("--batch", type=int, default=PASS_BATCH, help="anchors per forward pass")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = leave as is)")
    ap.add_argument("--out", default=None, help="also write the result to this NEW json file")
    args = ap.parse_args(argv)
    if args.threads > 0:
        torch.set_num_threads(int(args.threads))
    code = 0
    try:
        if args.out is not None and Path(args.out).exists():
            raise FileExistsError(f"{args.out} exists (results are never overwritten)")
        res = score_window(args.rel_run, args.self_run, args.start, args.end, device=args.device, weights=args.weights,
                           block_days=int(args.block_days), batch_size=int(args.batch),
                           lag_placebo_days=args.lag_placebo_days)
        text = json.dumps(res, sort_keys=True, default=_json_default)
        if args.out is not None:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(res, indent=1, sort_keys=True, default=_json_default), encoding="utf-8")
        print(text)
    except BaseException:  # noqa: BLE001 - report, keep a non-zero code, still shut down in order
        import traceback

        traceback.print_exc()
        code = 1
    return T.finish(code)


# ================================================================================================= command line
# what makes a SELF run's config the REL config (applied before the user's --set, which may override the statistics etc.)
REL_OVERRIDES = ("net.mode=relational", "net.rel=xs", "net.context_pool=none", "data.xs_stats=true")


def main(argv: Sequence[str] | None = None) -> int:
    """``python rmf/scripts/train_relational.py --self-run <run dir | model.rmf> [--config <config.json>] --out <new dir>
    --device cpu [--set key=value ...]`` (module docstring).  ``--config`` defaults to the run directory's ``config.json``;
    the relational keys :data:`REL_OVERRIDES` are applied to it, then every ``--set``.

    ``python rmf/scripts/train_relational.py score ...``: :func:`score_main` (an existing REL run on another window)."""
    import argparse
    import sys

    from .config import load_config

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["score"]:
        return score_main(argv[1:])

    ap = argparse.ArgumentParser(prog="python rmf/scripts/train_relational.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-run", required=True, help="a finished SELF run directory (model.rmf, config.json) or a model.rmf")
    ap.add_argument("--config", default=None, help="the SELF run's merged config (default: <run dir>/config.json)")
    ap.add_argument("--out", required=True, help="new output directory (never overwritten)")
    ap.add_argument("--device", required=True, choices=["cpu", "cuda", "directml"])
    ap.add_argument("--set", action="append", default=[], dest="overrides",
                    help="config override key=value, e.g. train.rel_l2=0.001 or net.rel_stats=[\"z2\",\"gk\"]")
    ap.add_argument("--weights", default=None, help="PROTOCOL section 8 weights file (default: configs/protocol_weights.json)")
    ap.add_argument("--tag", action="append", default=[], help="bookkeeping key=value (system, fold, ...)")
    ap.add_argument("--batch", type=int, default=PASS_BATCH, help="anchors per forward pass")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = leave as is)")
    args = ap.parse_args(argv)
    src = Path(args.self_run)
    art_path = src / "model.rmf" if src.is_dir() else src
    cfg_path = Path(args.config) if args.config else (src if src.is_dir() else src.parent) / "config.json"
    cfg = load_config(str(cfg_path), overrides=list(REL_OVERRIDES) + args.overrides + [f"device.name={args.device}"],
                      command="train")
    if args.threads > 0:
        torch.set_num_threads(int(args.threads))
    code = 0
    try:
        rep = train_relational(art_path, cfg, args.out, device=args.device, weights=args.weights,
                               meta=dict(t.split("=", 1) for t in args.tag), batch_size=int(args.batch))
        r, s = rep["relational"], rep["selection"]
        line = {"model_id": rep["model_id"], "parent_model_id": rep["parent_model_id"],
                "artifact": str(Path(args.out) / "model.rmf"), "trained_groups": r["trained_groups"],
                "groups": {k: {"train_rows_counted": v["train_rows_counted"], "trained": v["trained"],
                               "loading_norm": v["loading_norm"]} for k, v in r["groups"].items()},
                "train_loss": [r["train"]["loss_before"], r["train"]["loss_after"]],
                "selection_self": s["self"]["score"], "selection_rel": s["rel"]["score"],
                "rel_minus_self": s["rel_minus_self"], "timings": rep["timings"],
                "peak_ram_bytes": rep["peak_ram_bytes"], "report": str(Path(args.out) / "training.json")}
        if "gate" in r:
            line["gate"] = {"admitted": r["gate"]["admitted"],
                            "markets": {k: {"pooled": v["pooled"], "fitted_folds": v["fitted_folds"],
                                            "decision": v["decision"]} for k, v in r["gate"]["markets"].items()}}
        print(json.dumps(line))
    except BaseException:  # noqa: BLE001 - report, keep a non-zero code, still shut down in order
        import traceback

        traceback.print_exc()
        code = 1
    return T.finish(code, force_exit=bool(cfg.get("device", {}).get("force_exit_on_hang", False)))
