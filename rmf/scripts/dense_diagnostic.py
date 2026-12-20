"""dense_diagnostic.py - dense, day-clustered diagnostic of trained runs on their SELECTION slice (read-only).

    python rmf/scripts/dense_diagnostic.py --runs <run_dir> [<run_dir> ...] [--labels name1 name2 ...]
        [--checkpoint best|last|both] [--pairs a:b ...] [--out <new.json>] [--md <new.md>] [--threads N]

Why: the trainer's selection anchors are thinned per stream (``data.row_stride``) and therefore fall on few days; the
day-clustered standard error of a paired difference on them is larger than the effects that are judged.  This tool scores
EVERY target bar of the selection span as a close anchor and reports every number with a day-clustered standard error.

Data that is read: the run's store -- and, for a run with ``feature.ladder``, the finer stores its config binds by role
(``panels[].sources``) -- physically cut at the run's ``validation_end`` (``trainer.load_store_cut`` +
``truncate_prepared``, exactly as the trainer and ``decompose_location.py``); nothing at or after it, never the fold's
evaluation window, never the sealed period.  CPU only.  Nothing is written except the files named by ``--out`` / ``--md``
(new files only, never overwritten).

All runs of one call must share the store, the panel, the split, the evaluation grid and the label rules (refused
otherwise): they are compared on the SAME rows.  A REL run written by ``rmf/scripts/train_relational.py`` (``net.rel="xs"``:
the relational head on a frozen SELF run) is a run directory too -- it holds ``best.pt`` only, so score it with
``--checkpoint best``; its batches carry the same-market statistics ``xs_stat`` / ``xs_n`` of the panel's context streams.

Definitions (all in the volatility standardisation z = y / (vol_ref * sqrt(h)); lower score = better)
----------------------------------------------------------------------------------------------------------
Dense slice     every observed target bar k with ``validation_start <= available[k] < validation_end``; as-of =
                available[k] (close anchors only, stride 1, no event anchors); labels by ``sampler.build_batch`` with the
                purge ``exit_before = validation_end`` (the label's exit bar is available before the selection end), the
                span rule of ``label.*`` and the trainer's validity rule ``y_valid & vol_ref > 0 & model scale > 0``.
Weights         ``best``: the tensors stored in ``best.pt`` (the trainer stores there the weights it SELECTED: raw or the
                EMA shadow, recorded as ``best_weights`` / ``selection_weights``).  ``last``: ``last.pt`` holds the raw
                weights and the EMA shadow of the last epoch; the trainer's score of that epoch is the better of the two
                (``history[-1].selection_weights``) and that is what is scored (``--last-weights raw|ema`` overrides).
Score           per cell (d, h): mean sCRPS over the valid rows of the cell.  Primary = sum_c w_c * mean_c with the
                weights of ``configs/protocol_weights.json`` for the run's panel, renormalised over the cells present
                (daily panel: the d = 1 cells h in {1, 5, 21}, equal weights) -- ``trainer.balanced_score``.
Clustered SE    cluster g = UTC calendar day of the as-of (``--block-days B``: blocks of B consecutive days).  For a
                mean  m = sum_i x_i / N:      SE^2 = G/(G-1) * sum_g (sum_{i in g} (x_i - m))^2 / N^2.
                For the primary score (a weighted mean of cell means) the row influence is
                psi_i = sum_c w_c * 1[i valid in c] * (x_ic - mean_c) / N_c    and    SE^2 = G/(G-1) * sum_g (sum_{i in g} psi_i)^2
                (G = clusters holding at least one row of a weighted cell).  A paired difference uses x^A - x^B on the rows
                valid in both.  Day clusters absorb the dependence of rows of the same day; the serial dependence of
                overlapping h > 1 labels across days is NOT absorbed (use ``--block-days`` to see the sensitivity).
Decomposition   as-is; zero-mean (every row's mixture mean subtracted from its component means); constants-only: per
                cell the Gaussian N(m_c, s_c^2), m_c / s_c = mean / standard deviation (ddof 0) of z over the TRAINING rows
                = every observed target bar with ``train_start <= available[k] < train_end`` (close anchors, stride 1),
                labels purged at ``train_end``, same validity rule (model-independent; identical for all runs of the
                call); skill = 1 - as-is / constants-only; N(0,1) = the unit Gaussian.
Location        predictive mean = mixture mean in z units.  Pooled rank IC: Spearman over all valid rows of the cell, SE
                by the day-cluster delta method on the standardised ranks u, v (psi_i = u_i v_i - rho (u_i^2 + v_i^2) / 2).
                Within IC: Spearman inside every (asset class, UTC day) group with >= 5 rows, averaged over the groups;
                SE = clustered SE of that mean (clusters = days).  ``--group-by class_calendar``: the groups are
                (asset class, calendar_id, UTC day) instead -- within one market (e.g. BIST and US equities are not pooled);
                the class-day value is then kept as ``within_ic_class_day``; the drift split keeps (class, day) groups; the
                calendar is the target's ``calendar_id`` as of the row (``tgt_cat`` column 2, ``ids.CATEGORY_FIELDS``).
                When the model's OWN conditional location (the mixture
                mean in its z = y / (scale * scale_mult) units) is constant within the cell (structured / pooled heads
                without a cross shift) there is no rank: both ICs are ``null`` (never 0).  The mean in protocol units still
                varies through the scale ratio; its rank IC (the rank of the scale ratio times the sign of the drift, not a
                location signal) is kept in the JSON as ``protocol_mean_pooled_ic`` / ``protocol_mean_within_ic``.
                R2_oos = 1 - sum (z - mean_i)^2 / sum (z - m_c)^2  (m_c = the training mean of the cell).
Probability     Brier score of P(z > 0) against 1[z > 0]; reference = the training share of z > 0 of the cell;
                skill = 1 - Brier / Brier_ref.
Scale           QLIKE = mean(log s2 + z^2 / s2) with s2 = the predicted second moment E[z^2] (variance + mean^2; QLIKE is
                consistent for E[z^2]); reference s2 = s_c^2 + m_c^2; reported as model - reference (negative = better).
                Coverage of the central 50 / 80 / 95 % intervals from the PIT.  ``log(scale_mult)``: mean / sd per cell and
                the share of rows with |log scale_mult| at the clamp ``net.sigma_term_clip`` (read from the network).
Drift split     per cell, rows are split by the sign of the mean realised z of their (asset class, UTC day) group
                (up: > 0, down: <= 0); primary and zero-mean scores of both halves.

``--refs`` (opt-in; without it the output is unchanged): three stronger model-free references, fitted per cell on the SAME
dense training rows as constants-only (``[train_start, train_end)``, labels purged at ``train_end``; never a selection row),
all zero-mean, in z units, scored on the selection rows by the same ``gmm_crps_np`` and the same clustered SE:
  const_gauss0  N(0, s_c^2), s_c minimises the mean training CRPS (closed first-order condition mean phi(z/s) = 1/(2 sqrt(pi)),
                solved by Brent's method in log s).
  const_shape   a constant K = 3 zero-mean Gaussian mixture (weights + sigmas, 5 free numbers) minimising the mean training CRPS
                (L-BFGS, float64; start: the const_gauss0 sigma times exp(-0.7, 0, 0.7), equal weights).
  linear_har    log s_i = a_c + x_i . b_c, the predictive mixture = s_i times the const_shape mixture of the cell (shape held
                fixed); a_c, b_c minimise the mean training CRPS (L-BFGS from a = b = 0, i.e. from const_shape, so the training
                CRPS can only decrease).  Fitted by CRPS, not least squares on log|z|: the judged score is CRPS, and log|z| is
                dominated by rows with z near 0 and its mean depends on the shape.  x_i (as of the row's anchor bar k, causal,
                standardised by the mean / sd over the training anchors; a column that is constant on them is dropped):
                log(vol_k / vol_ref_k) (estimator / the evaluation reference ratio; 0 for the close estimator), har_1d, har_7d,
                har_30d (``feature.calendar_har`` state), f9 vr_fast_mid, f10 vr_mid_slow, f11 gk_ratio, |f0 ret|, f1 range,
                f4 relvol, log vol_k, and for an intraday panel (bar < 1 day) sin/cos of the UTC hour and weekday of the as-of.
                The features come from the run's store cut at ``validation_end`` prepared with the first run's feature
                configuration plus ``extra_scale_features`` and ``calendar_har`` switched on (the run's own preparation when it
                already has them); the labels and rows are the tool's.
  Reported: each reference's primary score, the paired difference as-is - reference (negative = the model is better) and
  skill = 1 - as-is / reference; the per-cell fitted parameters in ``refs``.  The references are also accepted as members of
  ``--pairs`` under their names (e.g. ``seeds=s11+s23+s47:linear_har``).

``--check-trainer`` (verification): additionally scores the TRAINER's own selection anchors (the run's ``data.row_stride``
and anchor mode) and compares with the score recorded by the trainer (``training.json`` ``selection.raw_score`` for
``best``, the last epoch's selection score for ``last``); a difference above 1e-6 is reported and the exit code is 4.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, replace as dc_replace

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # a diagnostic never competes with a training run for the GPU

import numpy as np
import torch
from scipy.stats import rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "rmf", "src"))

_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS not in sys.path:  # direct script mode under Python -I
    sys.path.insert(0, _SCRIPTS)
from probabilistic_references.har_fit import REF_K, crps0_t, fit_const_shape, fit_gauss0, fit_linear_scale

from rmf import dist as D                                                   # noqa: E402
from rmf import trainer as T                                                # noqa: E402
from rmf.calibration import EqualAllWeights, EqualEvalWeights               # noqa: E402
from rmf.config import iso_to_ns                                            # noqa: E402
from rmf.features import FeatureConfig, prepare, season_scalars             # noqa: E402
from rmf.labels import LabelConfig                                          # noqa: E402
from rmf.models.net import Net, effective_scale                             # noqa: E402
from rmf.sampler import DataConfig, anchors, anchors_for, build_batch, eval_queries  # noqa: E402

DAY_NS = 86_400 * 1_000_000_000
IC_MIN_GROUP = 5                        # rows a (class, day) group needs for its within rank IC
CAL_COL = 2                             # column of calendar_id in tgt_cat (ids.CATEGORY_FIELDS)
COVERAGE_LEVELS = (0.50, 0.80, 0.95)
LOC_CONST_TOL = 1e-5                    # the model's own mixture mean varies by less than this (z units) within a cell: constant
RESOLVED_SE = 2.0                       # |diff| below this many SE is printed as "not resolved"
CHECK_TOL = 1e-6                        # --check-trainer: allowed |reproduced - recorded|
SPLIT_KEYS = ("train_start", "train_end", "validation_start", "validation_end")
CHECKPOINT_FILES = {"best": "best.pt", "last": "last.pt"}
SCORES = ("as_is", "zero_mean", "constants", "n01")
REF_NAMES = ("const_gauss0", "const_shape", "linear_har")       # --refs
REF_MIN_ROWS = 50                       # training rows a cell needs for its references (else: no reference in the cell)
REF_FEATURES = ("log_vol_over_vol_ref", "har_1d", "har_7d", "har_30d", "f9_vr_fast_mid", "f10_vr_mid_slow", "f11_gk_ratio",
                "abs_f0_ret", "f1_range", "f4_relvol", "log_vol")
REF_SEASON = ("sin_hour", "cos_hour", "sin_weekday", "cos_weekday")


class Refusal(Exception):
    """The request cannot be served as asked (mixed runs, missing files, unsupported run); nothing was written."""


# ================================================================================================= statistics (numpy)
def cluster_ids(asof_ns, block_days: int = 1) -> np.ndarray:
    """UTC calendar day of the as-of (``block_days`` > 1: blocks of that many consecutive days)."""
    return (np.asarray(asof_ns, dtype=np.int64) // DAY_NS) // int(block_days)


def _cluster_sums(psi: np.ndarray, cl: np.ndarray) -> np.ndarray:
    _, inv = np.unique(cl, return_inverse=True)
    return np.bincount(inv, weights=psi)


def cluster_se_mean(x, cl) -> tuple[float, float, int, int]:
    """``(mean, SE, N, G)`` of the mean of ``x`` with clusters ``cl``:  SE^2 = G/(G-1) * sum_g (sum_{i in g}(x_i - m))^2 / N^2
    (NaN with fewer than two clusters)."""
    x = np.asarray(x, dtype=np.float64)
    n = int(x.size)
    if n == 0:
        return float("nan"), float("nan"), 0, 0
    m = float(x.mean())
    s = _cluster_sums(x - m, np.asarray(cl))
    g = int(s.size)
    se = math.sqrt(g / (g - 1.0) * float((s ** 2).sum())) / n if g >= 2 else float("nan")
    return m, se, n, g


def cells_score_se(L: np.ndarray, V: np.ndarray, w: np.ndarray, cl: np.ndarray) -> dict:
    """Weighted mean of cell means and its cluster-robust SE.

    ``L [N,Q]`` per-row values, ``V [N,Q]`` validity, ``w [Q]`` non-negative cell weights (renormalised over the cells that
    have a weight and at least one valid row), ``cl [N]`` cluster ids.  Returns ``score``, ``se``, ``clusters`` (G),
    ``rows`` (rows valid in at least one weighted cell), ``cell_mean [Q]`` and ``cell_n [Q]`` (every cell, weighted or not)."""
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


def _is_constant(x: np.ndarray, rel: float = 1e-6) -> bool:
    return x.size == 0 or float(np.ptp(x)) <= rel * max(float(np.abs(x).max()), 1e-12)


def spearman(a: np.ndarray, b: np.ndarray):
    """Spearman rank correlation (average ranks for ties); ``None`` when either side is constant."""
    if a.size < 2 or _is_constant(a) or _is_constant(b):
        return None
    ra, rb = rankdata(a), rankdata(b)
    sa, sb = ra.std(), rb.std()
    if sa == 0 or sb == 0:
        return None
    return float(((ra - ra.mean()) * (rb - rb.mean())).mean() / (sa * sb))


def pooled_rank_ic(pred: np.ndarray, z: np.ndarray, cl: np.ndarray) -> dict:
    """Spearman over all rows and its day-cluster SE (delta method on the standardised ranks)."""
    out = {"ic": None, "se": None, "n": int(pred.size)}
    if pred.size < 3 or _is_constant(pred) or _is_constant(z):
        return out
    ra, rb = rankdata(pred), rankdata(z)
    if ra.std() == 0 or rb.std() == 0:
        return out
    u, v = (ra - ra.mean()) / ra.std(), (rb - rb.mean()) / rb.std()
    rho = float((u * v).mean())
    s = _cluster_sums(u * v - 0.5 * rho * (u * u + v * v), cl)
    g = int(s.size)
    out.update(ic=rho, se=(math.sqrt(g / (g - 1.0) * float((s ** 2).sum())) / pred.size) if g >= 2 else None)
    return out


def within_rank_ic(pred: np.ndarray, z: np.ndarray, group: np.ndarray, cl: np.ndarray) -> dict:
    """Mean over the (asset class, day) groups with >= ``IC_MIN_GROUP`` rows of the Spearman inside the group; SE = clustered
    SE of that mean (clusters ``cl`` of the group's day).  Groups without a rank on either side are left out."""
    order = np.argsort(group, kind="stable")
    g_sorted = group[order]
    cuts = np.flatnonzero(np.r_[True, g_sorted[1:] != g_sorted[:-1], True])
    vals, cls = [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < IC_MIN_GROUP:
            continue
        idx = order[a:b]
        r = spearman(pred[idx], z[idx])
        if r is not None:
            vals.append(r)
            cls.append(cl[idx[0]])
    if not vals:
        return {"ic": None, "se": None, "groups": 0}
    m, se, n, _ = cluster_se_mean(np.array(vals), np.array(cls))
    return {"ic": m, "se": None if not math.isfinite(se) else se, "groups": n}


# ================================================================================================= run / data loading
@dataclass
class RunSpec:
    label: str
    path: str
    cfg: dict
    hist: dict | None
    store: str
    dcfg: DataConfig
    lcfg: LabelConfig

    @property
    def split_ns(self) -> tuple:
        return tuple(iso_to_ns(self.cfg["split"][k]) for k in SPLIT_KEYS)


def load_run_spec(path: str, label: str) -> RunSpec:
    run = os.path.abspath(path)
    cpath = os.path.join(run, "config.json")
    if not os.path.isfile(cpath):
        raise Refusal(f"{path}: no config.json (not a training run directory)")
    cfg = json.load(open(cpath, encoding="utf-8"))
    tpath = os.path.join(run, "training.json")
    hist = json.load(open(tpath, encoding="utf-8")) if os.path.isfile(tpath) else None
    if len(cfg.get("panels", [])) != 1:
        raise Refusal(f"{path}: exactly one panel per run is supported")
    if cfg["net"].get("family") == "A":
        raise Refusal(f"{path}: family A (ridge) has no network checkpoint")
    if cfg["net"].get("mode") == "placebo":
        raise Refusal(f"{path}: a placebo-mode run is a control whose rows depend on random donors; it is not supported")
    store = cfg["panels"][0]["path"]
    store = store if os.path.isabs(store) else os.path.join(ROOT, store)
    if not os.path.isdir(store):
        raise Refusal(f"{path}: store directory {store!r} does not exist")
    return RunSpec(label, run, cfg, hist, os.path.normcase(os.path.realpath(store)), DataConfig.from_config(cfg),
                   LabelConfig.from_config(cfg))


def _shared_key(spec: RunSpec) -> dict:
    pe = spec.cfg["panels"][0]
    return {"store": spec.store,
            "panel": {k: pe.get(k) for k in ("name", "bar_seconds", "target_streams", "context_streams", "exclude_streams")},
            "split": {k: spec.cfg["split"][k] for k in SPLIT_KEYS},
            "evaluation grid (data.eval_dh)": [list(c) for c in spec.dcfg.eval_dh],
            "label rules": {k: getattr(spec.lcfg, k) for k in ("max_span_factor", "span_slack_seconds", "horizon_clock")},
            "weights_version": spec.cfg["calibration"]["weights_version"]}


def check_compatible(specs: list) -> None:
    """All runs of a call must share the store, panel, split, evaluation grid and label rules."""
    ref = _shared_key(specs[0])
    for s in specs[1:]:
        cur = _shared_key(s)
        bad = [k for k in ref if json.dumps(ref[k], sort_keys=True) != json.dumps(cur[k], sort_keys=True)]
        if bad:
            detail = "; ".join(f"{k}: {json.dumps(ref[k], sort_keys=True)[:120]} != {json.dumps(cur[k], sort_keys=True)[:120]}"
                               for k in bad if k != "panel") or "panel definition differs"
            raise Refusal(f"runs {specs[0].label!r} and {s.label!r} cannot be compared on the same rows: they differ in "
                          f"{', '.join(bad)} ({detail}).  Give runs of one store / panel / fold split / evaluation grid.")


def dense_anchors(prepared, panel, start_ns: int, end_ns: int) -> list:
    """Every observed target bar with ``start <= available < end`` as a close anchor (stride 1, no event anchors)."""
    return anchors(prepared, panel, int(start_ns), int(end_ns), stride=1, mode="target_close")


class Context:
    """The cut, prepared store of one feature configuration plus everything that is shared by the runs using it."""

    def __init__(self, spec: RunSpec):
        self.tr_s, self.tr_e, self.se_s, self.se_e = spec.split_ns
        t0 = time.time()
        store = T.load_store_cut(spec.store, self.se_e)              # refuses a cut beyond the seal (SealViolation)
        fcfg = FeatureConfig.from_config(spec.cfg)
        # feature.ladder (L35): the finer stores the run bound by role (config panels[].sources), cut at the
        # same bound and seal-checked like the run's own store -- exactly the trainer's preparation
        sources = T.panel_sources(spec.cfg["panels"][0], fcfg, self.se_e)
        self.prep = T.truncate_prepared(prepare(store, fcfg, sources=sources), self.se_e)
        del store, sources
        if T.max_available(self.prep) >= self.se_e:
            raise Refusal("truncation failed: data at/after validation_end is loaded")
        self.panel = T.panel_from_config(spec.cfg["panels"][0], self.prep)
        self.dense = dense_anchors(self.prep, self.panel, self.se_s, self.se_e)
        if not self.dense:
            raise Refusal(f"{spec.label}: no target bar in the selection span")
        if max(i[2] for i in self.dense) >= self.se_e:
            raise Refusal("selection anchor at/after validation_end")
        self.load_s = time.time() - t0
        self.batches: dict = {}
        self.reference: dict = {}
        vocab = self.prep.meta.vocab["asset_class"]
        self.class_names = {0: "UNKNOWN", **{i + 1: v for i, v in enumerate(vocab)}}

    def iter_batches(self, items, dcfg: DataConfig, lcfg: LabelConfig, purge_ns: int, need, batch_size: int, tag: str | None):
        """Batches of ``items`` with labels purged at ``purge_ns`` and their standardiser.  With a ``tag``
        (a name of the item list), reduced batches without a context sequence are kept for the next run of the call (the
        same arrays, built once): they depend only on the data-config fields in the key below."""
        d_q, h_q = eval_queries(dcfg)
        cacheable = tag is not None and need is not None and not ({"ctx_x", "ctx_mask"} & set(need))
        key = (tag, dcfg.lookback, dcfg.context_lookback, dcfg.pair_window, dcfg.min_observed, dcfg.eval_dh, dcfg.fresh_pairs,
               lcfg, int(purge_ns), frozenset(need) if need is not None else None, int(batch_size),
               # a REL run (net.rel="xs"): its batches carry xs_stat / xs_n, which depend on the net.rel_* settings
               dcfg.xs_key if need is not None and {"xs_stat", "xs_n"} & set(need) else None)
        if cacheable and key in self.batches:
            yield from self.batches[key]
            return
        done = []
        for a in range(0, len(items), batch_size):
            b = build_batch(self.prep, items[a:a + batch_size], self.panel, d_q, h_q, dcfg, exit_before_ns=int(purge_ns),
                            augment=False, placebo=False, with_labels=True, label_cfg=lcfg, need=need)
            scm = b["scale"].astype(np.float64)
            sc = T.protocol_scale(self.prep, b, h_q, scm)
            if cacheable:
                done.append((b, sc))
            yield b, sc
        if cacheable:
            self.batches[key] = done


@dataclass
class Rows:
    asof: np.ndarray            # i64[N]
    sid: list                   # [N]
    cls: np.ndarray             # i64[N] asset-class code as of the row (0 = unknown)
    Z: np.ndarray               # f64[N,Q] realised z (0 where invalid)
    V: np.ndarray               # bool[N,Q]
    W: np.ndarray | None = None       # f64[N,Q,K] mixture weights
    M: np.ndarray | None = None       # f64[N,Q,K] component means, protocol z units
    S: np.ndarray | None = None       # f64[N,Q,K] component sigmas, protocol z units
    logmult: np.ndarray | None = None       # f64[N,Q] log(scale_mult)
    mu_model: np.ndarray | None = None      # f64[N,Q] mixture mean in the model's own z units
    cal: np.ndarray | None = None           # i64[N] calendar_id code as of the row (0 = unknown)


def label_rows(ctx: Context, items, dcfg, lcfg, purge_ns: int, batch_size: int, tag: str | None = None) -> Rows:
    """Labels only (no network): realised z and validity of ``items``."""
    asof, sid, cls, Z, V, cal = [], [], [], [], [], []
    for b, sc in ctx.iter_batches(items, dcfg, lcfg, purge_ns, frozenset(), batch_size, tag):
        scm = b["scale"].astype(np.float64)
        ok = (sc > 0) & (scm > 0)
        valid = b["y_valid"] & ok
        Z.append(np.where(valid, b["y"].astype(np.float64) / np.where(sc > 0, sc, 1.0), 0.0))
        V.append(valid)
        asof.append(np.asarray(b["asof"], dtype=np.int64))
        sid.extend(b["target_sid"])
        cls.append(np.asarray(b["tgt_cat"][:, 0], dtype=np.int64))
        cal.append(np.asarray(b["tgt_cat"][:, CAL_COL], dtype=np.int64))
    return Rows(np.concatenate(asof), sid, np.concatenate(cls), np.concatenate(Z), np.concatenate(V),
                cal=np.concatenate(cal))


@torch.no_grad()
def model_rows(net: Net, ctx: Context, items, dcfg, lcfg, purge_ns: int, batch_size: int, tag: str | None = None) -> Rows:
    """Forward passes over ``items``; the mixture is rescaled to the volatility standardisation exactly as in
    ``trainer.selection_pass`` (mu, sigma times ``scale * scale_mult / (vol_ref * sqrt(h))``)."""
    net.eval()
    need = net.batch_need()
    cols: dict = {k: [] for k in ("asof", "cls", "Z", "V", "W", "M", "S", "logmult", "mu_model", "cal")}
    sid: list = []
    dev = torch.device("cpu")
    for b, sc in ctx.iter_batches(items, dcfg, lcfg, purge_ns, need, batch_size, tag):
        out = net(T.batch_to_torch(b, dev))
        w = torch.softmax(out["logits"].detach().double(), dim=-1).numpy()
        mu, sg = out["mu"].detach().double().numpy(), out["sigma"].detach().double().numpy()
        scm = b["scale"].astype(np.float64)
        eff = effective_scale({"scale": scm}, out)                   # the model's own standardiser
        ok = (sc > 0) & (scm > 0)
        ratio = np.where(ok, eff / np.where(ok, sc, 1.0), 1.0)
        valid = b["y_valid"] & ok
        cols["W"].append(w)
        cols["M"].append(mu * ratio[..., None])
        cols["S"].append(sg * ratio[..., None])
        cols["Z"].append(np.where(valid, b["y"].astype(np.float64) / np.where(sc > 0, sc, 1.0), 0.0))
        cols["V"].append(valid)
        cols["logmult"].append(np.log(out["scale_mult"].detach().double().numpy()))
        cols["mu_model"].append((w * mu).sum(-1))
        cols["asof"].append(np.asarray(b["asof"], dtype=np.int64))
        cols["cls"].append(np.asarray(b["tgt_cat"][:, 0], dtype=np.int64))
        cols["cal"].append(np.asarray(b["tgt_cat"][:, CAL_COL], dtype=np.int64))
        sid.extend(b["target_sid"])
    c = {k: np.concatenate(v) for k, v in cols.items()}
    return Rows(c["asof"], sid, c["cls"], c["Z"], c["V"], c["W"], c["M"], c["S"], c["logmult"], c["mu_model"], c["cal"])


def ic_groups(rows: Rows, group_by: str = "class") -> np.ndarray:
    """Group id of every row for the within rank IC: (asset class, UTC day) or, ``class_calendar``, (asset class,
    calendar_id, UTC day)."""
    day = rows.asof // DAY_NS
    nd = int(day.max()) + 1 if day.size else 1
    if group_by == "class":
        return rows.cls * nd + day
    if group_by == "class_calendar":
        if rows.cal is None:
            raise Refusal("class_calendar grouping needs the calendar code of the rows")
        nc = int(rows.cal.max()) + 1 if rows.cal.size else 1
        return (rows.cls * nc + rows.cal) * nd + day
    raise ValueError(group_by)


def fit_reference(ctx: Context, spec: RunSpec, batch_size: int, keep_rows: bool = False) -> dict:
    """Constants-only reference: per cell the mean, standard deviation (ddof 0) and up-share of the protocol-standardised
    label over the dense TRAINING rows (every observed target bar of ``[train_start, train_end)``, close anchors, purge at
    ``train_end``).  ``keep_rows`` (``--refs``): the training anchors and their label rows are kept under ``train_items`` /
    ``train_rows`` for the fitted references (never printed or written)."""
    key = (spec.dcfg.eval_dh, spec.lcfg)
    if key not in ctx.reference or (keep_rows and "train_rows" not in ctx.reference[key]):
        items = dense_anchors(ctx.prep, ctx.panel, ctx.tr_s, ctx.tr_e)
        if not items:
            raise Refusal(f"{spec.label}: no target bar in the training span")
        if max(i[2] for i in items) >= ctx.tr_e:
            raise Refusal("training anchor at/after train_end")
        r = label_rows(ctx, items, spec.dcfg, spec.lcfg, ctx.tr_e, max(batch_size, 4096))       # not cached (large, used once)
        q = r.Z.shape[1]
        n = r.V.sum(0)
        mean = np.array([r.Z[r.V[:, j], j].mean() if n[j] else np.nan for j in range(q)])
        sd = np.array([r.Z[r.V[:, j], j].std() if n[j] else np.nan for j in range(q)])
        up = np.array([(r.Z[r.V[:, j], j] > 0).mean() if n[j] else np.nan for j in range(q)])
        ctx.reference[key] = {"n": n, "mean": mean, "sd": sd, "p_up": up, "anchors": len(items),
                              "days": int(np.unique(r.asof[r.V.any(1)] // DAY_NS).size)}
        if keep_rows:
            ctx.reference[key].update(train_items=items, train_rows=r)
    return ctx.reference[key]


# ================================================================================================= --refs: fitted references
def ref_feature_matrix(prep, items, season: bool) -> np.ndarray:
    """The ``linear_har`` inputs (``REF_FEATURES`` [+ ``REF_SEASON``]) of the anchors ``items`` = (sid, k, asof): values of the
    anchor bar k (causal state of bars <= k) and, with ``season``, of the as-of time; NaN / inf -> 0."""
    n = len(items)
    out = np.zeros((n, len(REF_FEATURES) + (len(REF_SEASON) if season else 0)))
    if n == 0:
        return out
    sids = [it[0] for it in items]
    ks = np.fromiter((it[1] for it in items), dtype=np.int64, count=n)
    uniq, inv = np.unique(np.array(sids, dtype=object), return_inverse=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        for j, sid in enumerate(uniq):
            idx = np.flatnonzero(inv == j)
            ps = prep.streams[sid]
            k = ks[idx]
            v = ps.vol[k].astype(np.float64)
            vr = ps.vol_ref[k].astype(np.float64) if ps.vol_ref is not None else v
            x = ps.X[k].astype(np.float64)
            out[idx, 0] = np.where((v > 0) & (vr > 0), np.log(v / vr), 0.0)
            if ps.har_state is not None:
                out[idx, 1:4] = ps.har_state[k].astype(np.float64)
            if x.shape[1] >= 12:
                out[idx, 4:7] = x[:, 9:12]
            out[idx, 7] = np.abs(x[:, 0])
            out[idx, 8] = x[:, 1]
            out[idx, 9] = x[:, 4]
            out[idx, 10] = np.where(v > 0, np.log(v), 0.0)
    if season:
        out[:, len(REF_FEATURES):] = season_scalars(np.fromiter((it[2] for it in items), dtype=np.int64, count=n))
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def reference_prep(ctx: Context, spec: RunSpec) -> tuple:
    """The prepared store the ``linear_har`` inputs are read from: the run's feature configuration with
    ``extra_scale_features`` and ``calendar_har`` on (``rv_store`` and ``ladder`` off: the reference reads neither, so no
    finer store is opened), cut at ``validation_end`` like the run's own; the run's own preparation when that is already it.
    Returns ``(prepared, feature_config, reused)``."""
    fcfg = FeatureConfig.from_config(spec.cfg)
    rcfg = dc_replace(fcfg, extra_scale_features=True, calendar_har=True, rv_store="", ladder=False)
    if rcfg == fcfg:
        return ctx.prep, rcfg, True
    store = T.load_store_cut(spec.store, ctx.se_e)
    prep = T.truncate_prepared(prepare(store, rcfg), ctx.se_e)
    del store
    if T.max_available(prep) >= ctx.se_e:
        raise Refusal("reference preparation: data at/after validation_end is loaded")
    for sid in ctx.panel.target_streams:
        a, b = ctx.prep.streams.get(sid), prep.streams.get(sid)
        if a is None or b is None or not (np.array_equal(a.available, b.available) and np.array_equal(a.obs, b.obs)):
            raise Refusal(f"reference preparation: stream {sid} has other bars than the run's preparation")
    return prep, rcfg, False


def fit_refs(ctx: Context, spec: RunSpec, ref: dict, cells: list) -> dict:
    """Fit ``const_gauss0``, ``const_shape`` and ``linear_har`` per cell on the training rows kept by ``fit_reference``
    (``keep_rows=True``); nothing of the selection span enters.  Returns the fitted state (``score_refs`` applies it)."""
    items, r = ref["train_items"], ref["train_rows"]
    prep, rcfg, reused = reference_prep(ctx, spec)
    season = all(float(ctx.prep.streams[s].bar_seconds) < 86400.0 for s in ctx.panel.target_streams)
    names = list(REF_FEATURES) + (list(REF_SEASON) if season else [])
    xtr = ref_feature_matrix(prep, items, season)
    mu, sd = xtr.mean(0), xtr.std(0)
    keep = sd > 1e-12 * np.maximum(np.abs(mu), 1.0)
    xs = (xtr[:, keep] - mu[keep]) / sd[keep]
    per_cell = []
    for q in range(len(cells)):
        v = r.V[:, q]
        z = r.Z[v, q]
        ent: dict = {"n_train": int(v.sum())}
        if ent["n_train"] >= REF_MIN_ROWS:
            s0 = fit_gauss0(z)
            if math.isfinite(s0):
                ent["const_gauss0"] = {"sigma": s0, "train_crps": float(
                    crps0_t(torch.ones(1, dtype=torch.float64), torch.tensor([s0], dtype=torch.float64), torch.as_tensor(z)).mean())}
                ent["const_shape"] = fit_const_shape(z, s0)
                cs = ent["const_shape"]
                ent["linear_har"] = fit_linear_scale(xs[v], z, cs["weights"], cs["sigmas"])
        per_cell.append(ent)
    return {"prep": prep, "season": season, "names": names, "keep": keep, "mu": mu, "sd": sd, "per_cell": per_cell,
            "feature_config": {"extra_scale_features": True, "calendar_har": True, "rv_store": "",
                               "har_halflife_days": list(rcfg.har_halflife_days), "vol_estimator": rcfg.vol_estimator},
            "reused_run_preparation": reused, "train_anchors": len(items)}


def score_refs(fit: dict, items, Z: np.ndarray, V: np.ndarray) -> dict:
    """Per-row CRPS ``[N, Q]`` of every reference on the rows ``items`` (labels ``Z``, validity ``V``) and the validity of each
    (``V`` and the cell has the reference)."""
    n, nq = Z.shape
    x = ref_feature_matrix(fit["prep"], items, fit["season"])
    xs = (x[:, fit["keep"]] - fit["mu"][fit["keep"]]) / fit["sd"][fit["keep"]]
    out = {name: {"L": np.full((n, nq), np.nan), "V": np.zeros((n, nq), dtype=bool)} for name in REF_NAMES}
    for q, ent in enumerate(fit["per_cell"]):
        if "const_shape" not in ent:
            continue
        v = V[:, q]
        z = Z[v, q]
        one = np.ones((z.size, 1))
        cs, lh = ent["const_shape"], ent["linear_har"]
        lw = np.log(cs["weights"])[None, :] * np.ones((z.size, 1))
        s_lin = np.exp(lh["intercept"] + xs[v] @ lh["coef"])[:, None]
        losses = {"const_gauss0": D.gmm_crps_np(0 * one, 0 * one, ent["const_gauss0"]["sigma"] * one, z),
                  "const_shape": D.gmm_crps_np(lw, 0 * lw, cs["sigmas"][None, :] * one, z),
                  "linear_har": D.gmm_crps_np(lw, 0 * lw, s_lin * cs["sigmas"][None, :], z)}
        for name in REF_NAMES:
            out[name]["L"][v, q] = losses[name]
            out[name]["V"][:, q] = v
    return out


def refs_summary(fit: dict, cells: list) -> dict:
    """JSON block of the fitted references (definitions, inputs, per-cell parameters)."""
    used = [nm for nm, k in zip(fit["names"], fit["keep"]) if k]
    per = {}
    for (d, h), ent in zip(cells, fit["per_cell"]):
        e: dict = {"n_train": ent["n_train"]}
        if "const_shape" in ent:
            cs, lh = ent["const_shape"], ent["linear_har"]
            e.update(const_gauss0={"sigma": ent["const_gauss0"]["sigma"], "train_crps": ent["const_gauss0"]["train_crps"]},
                     const_shape={"weights": cs["weights"], "sigmas": cs["sigmas"], "train_crps": cs["train_crps"]},
                     linear_har={"intercept": lh["intercept"], "coef_standardised": dict(zip(used, lh["coef"].tolist())),
                                 "train_crps": lh["train_crps"], "train_crps_at_start": lh["start_crps"]})
        per[_cell_key(d, h)] = e
    return {"rows": "the constants-only training rows (train_start <= available < train_end, labels purged at train_end)",
            "fit": {"const_gauss0": "N(0, s^2), s minimises the mean training CRPS (Brent root of mean phi(z/s) = 1/(2 sqrt pi))",
                    "const_shape": f"zero-mean {REF_K}-component Gaussian mixture, weights + sigmas minimise the mean training "
                                   "CRPS (L-BFGS)",
                    "linear_har": "log scale = a + x . b (x standardised on the training anchors), shape = the cell's "
                                  "const_shape mixture (fixed); a, b minimise the mean training CRPS (L-BFGS from a = b = 0)"},
            "features": fit["names"], "features_used": used,
            "features_dropped_constant": [nm for nm, k in zip(fit["names"], fit["keep"]) if not k],
            "standardisation": {"mean": dict(zip(fit["names"], fit["mu"].tolist())), "sd": dict(zip(fit["names"], fit["sd"].tolist()))},
            "season": fit["season"], "feature_preparation": fit["feature_config"],
            "reused_run_preparation": fit["reused_run_preparation"], "train_anchors": fit["train_anchors"], "per_cell": per}


def refs_report(L_model: np.ndarray, V: np.ndarray, refs: dict, wq: np.ndarray, cells: list, cl: np.ndarray) -> dict:
    """Primary score of every reference, the paired difference as-is - reference and skill = 1 - as-is / reference (the as-is
    score on the reference's rows), overall and per cell."""
    out: dict = {"scores": {}, "as_is_minus": {}, "skill_over": {}, "cells": {}}
    for name in REF_NAMES:
        m = V & refs[name]["V"]
        s = cells_score_se(np.where(m, refs[name]["L"], 0.0), m, wq, cl)
        a = cells_score_se(np.where(m, L_model, 0.0), m, wq, cl)
        p = cells_score_se(np.where(m, L_model - np.where(m, refs[name]["L"], 0.0), 0.0), m, wq, cl)
        out["scores"][name] = {"primary": _num(s["score"]), "se": _num(s["se"])}
        out["as_is_minus"][name] = {"diff": _num(p["score"]), "se": _num(p["se"]),
                                    "t": _num(p["score"] / p["se"]) if math.isfinite(p["se"]) and p["se"] > 0 else None}
        out["skill_over"][name] = (_num(1.0 - a["score"] / s["score"]) if math.isfinite(s["score"]) and s["score"] > 0
                                   else None)
        for q, (d, h) in enumerate(cells):
            one_hot = np.zeros(len(cells))
            one_hot[q] = 1.0
            sq = cells_score_se(np.where(m, refs[name]["L"], 0.0), m, one_hot, cl)
            pq = cells_score_se(np.where(m, L_model - np.where(m, refs[name]["L"], 0.0), 0.0), m, one_hot, cl)
            out["cells"].setdefault(_cell_key(d, h), {})[name] = {"score": _num(sq["score"]), "se": _num(sq["se"]),
                                                                  "as_is_minus": _num(pq["score"]),
                                                                  "as_is_minus_se": _num(pq["se"])}
    return out


def load_network(spec: RunSpec, ctx: Context, ck_name: str, last_weights: str = "trainer") -> tuple:
    """Rebuild the run's network and load the weights the trainer would use for ``ck_name``; returns ``(net, info)``."""
    path = os.path.join(spec.path, CHECKPOINT_FILES[ck_name])
    ck = torch.load(path, weights_only=True, map_location="cpu")
    ncfg = T.net_config_from(spec.cfg["net"], ctx.prep.meta, n_features=ctx.prep.n_features, n_q=ctx.prep.n_q,
                             slot_season=bool(getattr(ctx.prep, "slot_season", False)))
    net = Net(ncfg, lookback=spec.dcfg.lookback, encode_chunk=int(spec.cfg.get("budget", {}).get("encode_chunk", 4096)))
    net.load_state_dict(ck["model"])
    st = ck["state"]
    history = json.loads(st["history"]) if isinstance(st["history"], str) else st["history"]
    has_ema = "ema" in ck
    info = {"file": CHECKPOINT_FILES[ck_name], "ema_in_checkpoint": bool(has_ema)}
    if ck_name == "best":
        # best.pt["model"] IS the selected weight set (raw, or the EMA shadow when it scored lower)
        info["weights"] = str(st.get("best_weights", "raw")) if has_ema else "raw"
        info["epoch"] = int(st["best_epoch"])
        info["recorded_selection_score"] = float(st["best"])
        if spec.hist is not None and spec.hist.get("selection", {}).get("raw_score") is not None:
            info["recorded_selection_score"] = float(spec.hist["selection"]["raw_score"])
            if has_ema and spec.hist.get("selection_weights") not in (None, info["weights"]):
                raise Refusal(f"{spec.label}: best.pt says weights {info['weights']!r}, training.json says "
                              f"{spec.hist.get('selection_weights')!r}")
        info["weights_note"] = "best.pt 'model' = the weights the trainer selected at its best epoch"
    else:
        last = history[-1] if history else {}
        trainer_choice = str(last.get("selection_weights", "raw")) if has_ema else "raw"
        choice = trainer_choice if last_weights == "trainer" else last_weights
        if choice == "ema":
            if not has_ema:
                raise Refusal(f"{spec.label}: last.pt has no EMA shadow (train.ema_decay = 0)")
            shadow = ck["ema"]["shadow"]
            with torch.no_grad():
                for k, p in net.named_parameters():
                    p.copy_(shadow[k])
        info["weights"] = choice
        info["trainer_choice"] = trainer_choice
        info["epoch"] = int(last.get("epoch", st.get("epoch", -1)))
        rec = last.get("selection_score")
        if has_ema and choice != trainer_choice:
            rec = last.get("selection_score_raw" if choice == "raw" else "selection_score_ema")
        info["recorded_selection_score"] = None if rec is None else float(rec)
        info["weights_note"] = ("last.pt: raw weights + EMA shadow of the last epoch; scored = "
                                + ("the better of the two by the trainer's own selection score" if last_weights == "trainer"
                                   else f"forced by --last-weights {last_weights}"))
    net.eval()
    info["n_params"] = int(net.n_params())
    info["clip"] = None if net.scale_branch is None else float(net.scale_branch.clip)
    return net, info


# ================================================================================================= analysis
def _num(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _cell_key(d, h) -> str:
    return f"{int(d)},{int(h)}"


def analyse(rows: Rows, ref: dict, wq: np.ndarray, cells: list, cl: np.ndarray, clip, group_by: str = "class",
            online_method: str = "none", *, prepared=None) -> tuple:
    """Every diagnostic of one (run, checkpoint) on its rows; returns ``(report, arrays)`` (``arrays`` = per-row losses for
    the paired block).  ``group_by``: the groups of the within rank IC (``ic_groups``)."""
    W, M, S, Z, V = rows.W, rows.M, rows.S, rows.Z, rows.V
    n_rows, n_q = Z.shape
    lg = np.log(np.maximum(W, 1e-300))
    mean_i = (W * M).sum(-1)
    second = (W * (S ** 2 + M ** 2)).sum(-1)                       # E[z^2] of the predictive mixture
    one = np.ones((n_rows, n_q, 1))
    ref_ok = np.isfinite(ref["mean"]) & np.isfinite(ref["sd"]) & (ref["sd"] > 0)
    r_mean = np.where(ref_ok, ref["mean"], 0.0)
    r_sd = np.where(ref_ok, ref["sd"], 1.0)
    L = {"as_is": D.gmm_crps_np(lg, M, S, Z),
         "zero_mean": D.gmm_crps_np(lg, M - mean_i[..., None], S, Z),
         "constants": np.where(ref_ok[None, :], D.gmm_crps_np(0 * one, r_mean[None, :, None] * one, r_sd[None, :, None] * one, Z),
                               np.nan),
         "n01": D.gmm_crps_np(0 * one, 0 * one, one, Z)}
    V_ref = V & ref_ok[None, :]
    rep: dict = {"scores": {}, "cells": {}}
    stats = {}
    for name in SCORES:
        stats[name] = cells_score_se(L[name], V_ref if name == "constants" else V, wq, cl)
        rep["scores"][name] = {"primary": _num(stats[name]["score"]), "se": _num(stats[name]["se"])}
    rep["clusters"] = int(stats["as_is"]["clusters"])
    rep["primary_rows"] = int(stats["as_is"]["rows"])

    def paired(a: str, b: str, mask=None) -> dict:
        m = V_ref if "constants" in (a, b) else V
        m = m if mask is None else (m & mask)
        s = cells_score_se(np.where(m, L[a] - L[b], 0.0), m, wq, cl)
        return {"diff": _num(s["score"]), "se": _num(s["se"]),
                "t": _num(s["score"] / s["se"]) if s["se"] and math.isfinite(s["se"]) and s["se"] > 0 else None}

    sc_c, sc_a = stats["constants"]["score"], stats["as_is"]["score"]
    rep["skill_over_constants"] = _num(1.0 - sc_a / sc_c) if math.isfinite(sc_c) and sc_c > 0 else None
    rep["paired"] = {"constants_minus_as_is": paired("constants", "as_is"),          # > 0: the model beats the constants
                     "zero_mean_minus_as_is": paired("zero_mean", "as_is"),          # > 0: the location helps
                     "n01_minus_zero_mean": paired("n01", "zero_mean")}              # > 0: scale + shape skill
    # ---- per cell
    p_up = D.gmm_prob_above_np(lg, M, S, np.zeros_like(Z))
    pit = D.gmm_cdf_np(lg, M, S, Z)
    day = rows.asof // DAY_NS
    group = rows.cls * (int(day.max()) + 1) + day                  # (asset class, UTC day)
    ic_group = group if group_by == "class" else ic_groups(rows, group_by)
    up_mask = np.zeros_like(V)
    for q, (d, h) in enumerate(cells):
        v = V[:, q]
        c: dict = {"n": int(v.sum()), "weight": float(wq[q])}
        for name in SCORES:
            one_hot = np.zeros(n_q)
            one_hot[q] = 1.0
            s = cells_score_se(L[name], V_ref if name == "constants" else V, one_hot, cl)
            c[name] = _num(s["score"])
            c[name + "_se"] = _num(s["se"])
        if c["n"] == 0:
            rep["cells"][_cell_key(d, h)] = c
            continue
        z, pm, clq = Z[v, q], mean_i[v, q], cl[v]
        # location
        const = bool(float(np.ptp(rows.mu_model[v, q])) <= LOC_CONST_TOL)
        ic_p, ic_w = pooled_rank_ic(pm, z, clq), within_rank_ic(pm, z, ic_group[v], clq)
        loc = {"pred_mean_avg": float(pm.mean()), "pred_mean_sd": float(pm.std()), "model_space_location_constant": const,
               # a constant conditional location has no rank: null (the rank of the protocol-unit mean is then only the rank
               # of the scale ratio times the sign of the drift; it is kept under its own name)
               "pooled_ic": {"ic": None, "se": None, "n": ic_p["n"]} if const else ic_p,
               "within_ic": {"ic": None, "se": None, "groups": ic_w["groups"]} if const else ic_w,
               "protocol_mean_pooled_ic": ic_p, "protocol_mean_within_ic": ic_w}
        if group_by != "class":                                     # the (class, day) value for comparison
            ic_c = within_rank_ic(pm, z, group[v], clq)
            loc["within_ic_class_day"] = {"ic": None, "se": None, "groups": ic_c["groups"]} if const else ic_c
        den = float(((z - ref["mean"][q]) ** 2).sum()) if ref_ok[q] else float("nan")
        loc["r2_oos"] = _num(1.0 - float(((z - pm) ** 2).sum()) / den) if math.isfinite(den) and den > 0 else None
        c["location"] = loc
        # probability of an up move
        o = (z > 0).astype(np.float64)
        b_model = (p_up[v, q] - o) ** 2
        pr = {"brier": float(b_model.mean()), "p_up_mean": float(p_up[v, q].mean()), "up_share": float(o.mean())}
        # Pesaran-Timmermann directional skill of the forecast sign (p_up > 1/2) against the realised sign
        from rmf.stat_tests import pesaran_timmermann
        ptt = pesaran_timmermann(p_up[v, q] - 0.5, z)
        pr["pesaran_timmermann"] = {k: (_num(val) if isinstance(val, float) else val) for k, val in ptt.items()}
        if ref_ok[q]:
            b_ref = (ref["p_up"][q] - o) ** 2
            dm, dse, _, _ = cluster_se_mean(b_model - b_ref, clq)
            pr.update(brier_ref=float(b_ref.mean()), train_up_share=float(ref["p_up"][q]),
                      skill=_num(1.0 - b_model.mean() / b_ref.mean()) if b_ref.mean() > 0 else None,
                      diff=_num(dm), diff_se=_num(dse))
        c["probability"] = pr
        # scale
        s2 = second[v, q]
        ql = np.log(s2) + z * z / s2
        sc = {"qlike": float(ql.mean()), "pred_sd_mean": float(np.sqrt(np.maximum(s2 - pm * pm, 0.0)).mean()),
              "log_scale_mult_mean": float(rows.logmult[v, q].mean()), "log_scale_mult_sd": float(rows.logmult[v, q].std()),
              "clamp_bound": clip,
              "clamp_share": None if clip is None else float((np.abs(rows.logmult[v, q]) >= clip - 1e-6).mean())}
        if ref_ok[q]:
            s2r = ref["sd"][q] ** 2 + ref["mean"][q] ** 2
            qr = math.log(s2r) + z * z / s2r
            dm, dse, _, _ = cluster_se_mean(ql - qr, clq)
            sc.update(qlike_ref=float(qr.mean()), qlike_diff=_num(dm), qlike_diff_se=_num(dse))
        c["scale"] = sc
        c["coverage"] = {f"{int(round(100 * lv))}": float(((pit[v, q] >= (1 - lv) / 2) & (pit[v, q] <= (1 + lv) / 2)).mean())
                         for lv in COVERAGE_LEVELS}
        if online_method != "none":
            # A calendar estimate can mature a suspended asset early. Use
            # the same observed exit k+d+h as the calibration fit.
            from rmf.calibration import stack_label_available
            from rmf.online_calibration import replay_online_coverage
            if prepared is None:
                raise ValueError("online coverage requires observed exit availability")
            issue = rows.asof[v]
            horizons = np.full(issue.size, h, dtype=np.int64)
            available = stack_label_available(prepared, np.asarray(rows.sid, dtype=object)[v], issue,
                                              np.full(issue.size, d, dtype=np.int64), horizons)
            # MultiQT projects levels jointly, including the hidden 50% level.
            reported = tuple(lv for lv in COVERAGE_LEVELS if lv > 0.5) or (0.8,)
            tracked = COVERAGE_LEVELS if online_method in ("multiqt", "multiqt_phase") else reported
            rep_o = replay_online_coverage(np.clip(pit[v, q], 0.0, 1.0), issue, available, horizons,
                                           d=d, method=online_method, targets=tracked)
            c["coverage_online"] = {f"{int(round(100 * t))}": float(rep_o["coverage_online"][t]) for t in reported}
        # drift split: sign of the (asset class, day) mean realised z of this cell
        _, inv = np.unique(group[v], return_inverse=True)
        gmean = np.bincount(inv, weights=z) / np.bincount(inv)
        up_mask[np.flatnonzero(v), q] = gmean[inv] > 0
        rep["cells"][_cell_key(d, h)] = c
    # ---- drift dependence
    rep["drift_split"] = {}
    for side, m in (("up", V & up_mask), ("down", V & ~up_mask)):
        ent = {"rows_primary": int(m[:, wq > 0].sum()), "rows_per_cell": {_cell_key(d, h): int(m[:, q].sum())
                                                                           for q, (d, h) in enumerate(cells)}}
        for name in SCORES:
            s = cells_score_se(L[name], m & (V_ref if name == "constants" else V), wq, cl)
            ent[name] = _num(s["score"])
            ent[name + "_se"] = _num(s["se"])
        ent["zero_mean_minus_as_is"] = paired("zero_mean", "as_is", m)
        ent["constants_minus_as_is"] = paired("constants", "as_is", m)
        rep["drift_split"][side] = ent
    return rep, {"as_is": L["as_is"], "zero_mean": L["zero_mean"], "V": V, "Z": Z}


def pair_report(name: str, side_a: list, side_b: list, units: dict, wq: np.ndarray, cells: list, cl: np.ndarray) -> dict:
    """Paired difference A - B on the rows valid in every member; a side with several members is the per-row average of
    their losses (seeds share the rows: average first, then cluster by day)."""
    members = side_a + side_b
    V = np.logical_and.reduce([units[u]["V"] for u in members])
    out: dict = {"name": name, "a": [list(u) for u in side_a], "b": [list(u) for u in side_b], "cells": {}}
    for key in ("as_is", "zero_mean"):
        d = np.mean([units[u][key] for u in side_a], axis=0) - np.mean([units[u][key] for u in side_b], axis=0)
        d = np.where(V, d, 0.0)
        s = cells_score_se(d, V, wq, cl)
        t = s["score"] / s["se"] if math.isfinite(s["se"]) and s["se"] > 0 else None
        out[key] = {"diff": _num(s["score"]), "se": _num(s["se"]), "t": _num(t),
                    "resolved": bool(t is not None and abs(t) >= RESOLVED_SE)}
        if key == "as_is":
            out["rows"], out["clusters"] = int(s["rows"]), int(s["clusters"])
        for q, (dd, hh) in enumerate(cells):
            one_hot = np.zeros(len(cells))
            one_hot[q] = 1.0
            sq = cells_score_se(d, V, one_hot, cl)
            out["cells"].setdefault(_cell_key(dd, hh), {})[key] = {"diff": _num(sq["score"]), "se": _num(sq["se"]),
                                                                   "n": int(V[:, q].sum())}
    return out


def parse_pairs(specs: list, labels: list, ckpts: list) -> list:
    """``[name=]a:b`` -> ``[(name, [(label, ckpt) ...], [(label, ckpt) ...])]``.  A side is ``label[@best|@last]`` or several of
    them joined by ``+`` (their per-row losses are averaged).  Members without ``@`` take every requested checkpoint in turn."""
    out = []
    for full in specs:
        title, eq, spec = full.rpartition("=")           # optional short name: "name=a:b"
        title = title if eq else spec
        if spec.count(":") != 1:
            raise Refusal(f"--pairs {spec!r}: expected a:b (labels; give --labels when a run path contains ':')")
        sides = []
        for txt in spec.split(":"):
            side = []
            for tok in txt.split("+"):
                lab, _, ck = tok.partition("@")
                if lab not in labels:
                    raise Refusal(f"--pairs {spec!r}: unknown label {lab!r} (labels: {labels})")
                if ck and ck not in CHECKPOINT_FILES:
                    raise Refusal(f"--pairs {spec!r}: unknown checkpoint {ck!r}")
                if ck and ck not in ckpts:
                    raise Refusal(f"--pairs {spec!r}: checkpoint {ck!r} is not among the requested ones ({ckpts})")
                side.append((lab, ck or None))
            sides.append(side)
        free = any(ck is None for side in sides for _, ck in side)
        for ck in (ckpts if free else [None]):
            a, b = ([(lab, c or ck) for lab, c in side] for side in sides)
            name = title if not free else f"{title} [{ck}]"
            out.append((name, a, b))
    return out


# ================================================================================================= output
def _f(x, nd=5, w=8) -> str:
    return f"{'n/a':>{w}}" if x is None or not math.isfinite(x) else f"{x:>{w}.{nd}f}"


def _pm(x, se, nd=5) -> str:
    return f"{_f(x, nd)} +/- {_f(se, nd).strip()}"


def _signed(x, nd=5) -> str:
    return "n/a" if x is None else f"{x:+.{nd}f}"


def _unit_name(u) -> str:
    return f"{u[0]}@{u[1]}"


def print_run(run: dict, ck: str, r: dict, cells: list) -> None:
    w = r["weights"]
    print(f"\n== {run['label']} [{ck}]  {run['run']}")
    print(f"   weights scored: {w['weights']} ({w['file']}, epoch {w['epoch']}; {w['weights_note']})  "
          f"| params {w['n_params']:,} | {r['wall_s']:.1f} s")
    if "trainer_check" in r:
        t = r["trainer_check"]
        print(f"   trainer check ({t['anchors']} trainer anchors): recorded {_f(t['recorded'], 9, 0)}  reproduced "
              f"{_f(t['reproduced'], 9, 0)}  |diff| {t['abs_diff']:.2e}  -> {'OK' if t['ok'] else 'MISMATCH'}")
    s = r["scores"]
    print(f"   primary (lower = better; day-clustered SE, {r['clusters']} clusters, {r['primary_rows']} rows):")
    for name, title in (("as_is", "as-is"), ("zero_mean", "zero-mean"), ("constants", "constants-only (train)"),
                        ("n01", "N(0,1)")):
        print(f"     {title:<24}{_pm(s[name]['primary'], s[name]['se'])}")
    p = r["paired"]
    sk = r["skill_over_constants"]
    print(f"     skill over constants-only: {'n/a' if sk is None else f'{100 * sk:+.3f} %'}   "
          f"constants - as-is {_signed(p['constants_minus_as_is']['diff'])} +/- {_f(p['constants_minus_as_is']['se']).strip()}"
          f"   zero-mean - as-is {_signed(p['zero_mean_minus_as_is']['diff'])} +/- {_f(p['zero_mean_minus_as_is']['se']).strip()}"
          f"   N(0,1) - zero-mean {_signed(p['n01_minus_zero_mean']['diff'])} +/- {_f(p['n01_minus_zero_mean']['se']).strip()}")
    if "refs" in r:                                                  # --refs only
        rf = r["refs"]
        sk2 = r["skill_over_const_shape"]
        print(f"     skill over const_shape:    {'n/a' if sk2 is None else f'{100 * sk2:+.3f} %'}   (fitted references, "
              "training rows only; as-is - reference: negative = the model is better)")
        for name in REF_NAMES:
            sc, pd, sk = rf["scores"][name], rf["as_is_minus"][name], rf["skill_over"][name]
            print(f"     {name:<24}{_pm(sc['primary'], sc['se'])}   as-is - {name} {_signed(pd['diff'])} +/- "
                  f"{_f(pd['se']).strip()} (t {_f(pd['t'], 2, 0).strip()})   skill {'n/a' if sk is None else f'{100 * sk:+.3f} %'}")
    print("   cell     n   as-is     SE      zero-mean const    N(0,1)  | IC pooled (SE)     IC within (SE)     R2oos    "
          "| Brier   BSS      | QLIKE-ref (SE)     cov50 cov80 cov95 | logmult mean sd    clamp%")
    for d, h in cells:
        c = r["cells"][_cell_key(d, h)]
        if c["n"] == 0:
            print(f"   {d},{h:<3} {0:>6}   (no valid row)")
            continue
        lo, pr, sc, cv = c["location"], c["probability"], c["scale"], c["coverage"]

        def ic(e):
            return f"{_f(e['ic'], 4, 7)} ({_f(e['se'], 4, 0).strip()})"
        clamp = "n/a" if sc["clamp_share"] is None else f"{100 * sc['clamp_share']:.2f}"
        print(f"   {d},{h:<3} {c['n']:>6} {_f(c['as_is'])} {_f(c['as_is_se'], 5, 7)} {_f(c['zero_mean'])} {_f(c['constants'])} "
              f"{_f(c['n01'])} | {ic(lo['pooled_ic']):<18} {ic(lo['within_ic']):<18} {_f(lo['r2_oos'], 5, 8)} "
              f"| {_f(pr['brier'], 5, 7)} {_f(pr.get('skill'), 5, 8)} | {_f(sc.get('qlike_diff'), 5, 8)} "
              f"({_f(sc.get('qlike_diff_se'), 5, 0).strip()}) {_f(cv['50'], 3, 5)} {_f(cv['80'], 3, 5)} {_f(cv['95'], 3, 5)} "
              f"| {_f(sc['log_scale_mult_mean'], 4, 7)} {_f(sc['log_scale_mult_sd'], 4, 6)} {clamp:>6}")
    const = [k for k, c in r["cells"].items() if c["n"] and c["location"]["model_space_location_constant"]]
    if const:
        print(f"   note: the model's own conditional location is constant within cells {', '.join(const)}: IC is undefined (n/a); "
              "the rank IC of the protocol-unit mean (scale ratio only) is in the JSON")
    for side in ("up", "down"):
        e = r["drift_split"][side]
        print(f"   {side + '-days':<10} cell-rows {e['rows_primary']:>6}  as-is {_pm(e['as_is'], e['as_is_se'])}  zero-mean "
              f"{_pm(e['zero_mean'], e['zero_mean_se'])}  constants {_f(e['constants'])}  N(0,1) {_f(e['n01'])}  "
              f"zero-mean - as-is {_signed(e['zero_mean_minus_as_is']['diff'])}")


def print_pairs(pairs: list) -> None:
    if not pairs:
        return
    print("\n== paired differences A - B on the common rows (primary; negative = A better; day-clustered SE)")
    print(f"   {'pair':<58} {'rows':>6} {'as-is diff':>11} {'SE':>8} {'d/SE':>6}   {'zero-mean diff':>14} {'SE':>8} {'d/SE':>6}")
    for p in pairs:
        a, z = p["as_is"], p["zero_mean"]
        warn = "" if a["resolved"] else "   << as-is NOT RESOLVED (|diff| < 2 SE)"
        warn += "" if z["resolved"] else "   << zero-mean not resolved"
        print(f"   {p['name']:<58} {p['rows']:>6} {_signed(a['diff']):>11} {_f(a['se'])} {_f(a['t'], 2, 6)}   "
              f"{_signed(z['diff']):>14} {_f(z['se'])} {_f(z['t'], 2, 6)}{warn}")


def markdown(res: dict) -> str:
    sl, cells = res["slice"], [tuple(c) for c in res["slice"]["eval_dh"]]
    out = ["# Dense selection-slice diagnostic", "",
           f"- store `{sl['store']}`, panel `{sl['panel']}`, selection `{sl['split']['validation_start']}` .. "
           f"`{sl['split']['validation_end']}` (store cut at the selection end; no later data is read)",
           f"- dense rows: {sl['anchors']} close anchors (stride 1), {sl['days']} days, {sl['class_day_clusters']} (class, day) "
           f"clusters; SE clusters = UTC day blocks of {sl['block_days']} day(s)",
           *([f"- within IC groups: (asset class, calendar_id, UTC day) -- {sl['class_calendar_day_clusters']} groups; rows "
              f"{json.dumps(sl['rows_per_class_calendar'])}"] if "ic_group_by" in sl else []),
           f"- primary cells and weights: {json.dumps(sl['primary_weights'])}",
           f"- rows per cell: {json.dumps(sl['rows_per_cell'])}",
           f"- constants-only reference (dense training rows, {res['reference']['anchors']} anchors): "
           + "; ".join(f"{k}: mean {v['mean']:+.4f} sd {v['sd']:.4f} up {v['p_up']:.3f}" for k, v in res["reference"]["per_cell"].items()
                       if v["mean"] is not None), "",
           "## Primary score (lower is better; +/- day-clustered SE)", "",
           "| run | ckpt | weights (epoch) | as-is | zero-mean | constants-only | N(0,1) | skill over constants | "
           "constants - as-is | up-days as-is / zero-mean | down-days as-is / zero-mean |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in res["runs"]:
        for ck, r in run["checkpoints"].items():
            s, p, dr = r["scores"], r["paired"]["constants_minus_as_is"], r["drift_split"]
            sk = r["skill_over_constants"]
            out.append(f"| {run['label']} | {ck} | {r['weights']['weights']} ({r['weights']['epoch']}) | "
                       f"{_pm(s['as_is']['primary'], s['as_is']['se']).strip()} | {_pm(s['zero_mean']['primary'], s['zero_mean']['se']).strip()} | "
                       f"{_f(s['constants']['primary']).strip()} | {_f(s['n01']['primary']).strip()} | "
                       f"{'n/a' if sk is None else f'{100 * sk:+.3f} %'} | {_signed(p['diff'])} +/- {_f(p['se']).strip()} | "
                       f"{_f(dr['up']['as_is']).strip()} / {_f(dr['up']['zero_mean']).strip()} | "
                       f"{_f(dr['down']['as_is']).strip()} / {_f(dr['down']['zero_mean']).strip()} |")
    if "refs" in res:                                                # --refs only
        out += ["", "## Fitted references (`--refs`; training rows only; as-is - reference: negative = the model is better)", "",
                "| run | ckpt | " + " | ".join(f"{n} | as-is - {n} | skill over {n}" for n in REF_NAMES) + " |",
                "|---|---|" + "---|---|---|" * len(REF_NAMES)]
        for run in res["runs"]:
            for ck, r in run["checkpoints"].items():
                rf = r["refs"]
                out.append(f"| {run['label']} | {ck} | " + " | ".join(
                    f"{_pm(rf['scores'][n]['primary'], rf['scores'][n]['se']).strip()} | {_signed(rf['as_is_minus'][n]['diff'])} "
                    f"+/- {_f(rf['as_is_minus'][n]['se']).strip()} | "
                    + ("n/a" if rf["skill_over"][n] is None else f"{100 * rf['skill_over'][n]:+.3f} %") for n in REF_NAMES) + " |")
        out += ["", f"- linear_har inputs: {', '.join(res['refs']['features_used'])}"]
    if res["pairs"]:
        out += ["", "## Paired differences A - B (primary, common rows; negative = A better)", "",
                "| pair | rows | as-is diff | SE | diff/SE | zero-mean diff | SE | diff/SE | note |", "|---|---|---|---|---|---|---|---|---|"]
        for p in res["pairs"]:
            a, z = p["as_is"], p["zero_mean"]
            note = "; ".join(n for n, ok in (("as-is not resolved (< 2 SE)", a["resolved"]), ("zero-mean not resolved", z["resolved"]))
                             if not ok)
            out.append(f"| {p['name']} | {p['rows']} | {_signed(a['diff'])} | {_f(a['se']).strip()} | {_f(a['t'], 2).strip()} | "
                       f"{_signed(z['diff'])} | {_f(z['se']).strip()} | {_f(z['t'], 2).strip()} | {note} |")
    out += ["", "## Per cell", "",
            "| run | ckpt | cell | n | as-is +/- SE | zero-mean | constants | IC pooled (SE) | IC within (SE) | R2_oos | Brier skill | "
            "QLIKE - ref (SE) | cov 50/80/95 | log scale_mult mean (sd) | clamp % |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in res["runs"]:
        for ck, r in run["checkpoints"].items():
            for d, h in cells:
                c = r["cells"][_cell_key(d, h)]
                if not c["n"]:
                    continue
                lo, pr, sc, cv = c["location"], c["probability"], c["scale"], c["coverage"]
                clamp = "n/a" if sc["clamp_share"] is None else f"{100 * sc['clamp_share']:.2f}"
                out.append(
                    f"| {run['label']} | {ck} | {d},{h} | {c['n']} | {_pm(c['as_is'], c['as_is_se']).strip()} | {_f(c['zero_mean']).strip()} | "
                    f"{_f(c['constants']).strip()} | {_f(lo['pooled_ic']['ic'], 4).strip()} ({_f(lo['pooled_ic']['se'], 4).strip()}) | "
                    f"{_f(lo['within_ic']['ic'], 4).strip()} ({_f(lo['within_ic']['se'], 4).strip()}) | {_f(lo['r2_oos']).strip()} | "
                    f"{_f(pr.get('skill')).strip()} | {_f(sc.get('qlike_diff')).strip()} ({_f(sc.get('qlike_diff_se')).strip()}) | "
                    f"{cv['50']:.3f} / {cv['80']:.3f} / {cv['95']:.3f} | {sc['log_scale_mult_mean']:+.4f} ({sc['log_scale_mult_sd']:.4f}) | {clamp} |")
    out += ["", "Definitions: see the docstring of `rmf/scripts/dense_diagnostic.py`.  IC `n/a` = the model's conditional location "
            "is constant within the cell (no rank).", ""]
    return "\n".join(out)


def _rel(path: str) -> str:
    """``path`` relative to the repository when it lies inside it (forward slashes), else unchanged."""
    root, p = os.path.normcase(os.path.realpath(ROOT)), os.path.normcase(os.path.realpath(path))
    if p == root or p.startswith(root + os.sep):
        return os.path.relpath(os.path.realpath(path), os.path.realpath(ROOT)).replace(os.sep, "/")
    return path


def _clean(obj):
    """JSON-ready copy: numpy scalars / arrays to Python, non-finite numbers to ``null`` (strict JSON)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj


def _write_new(path: str, text: str) -> None:
    with open(path, "x", encoding="utf-8", newline="\n") as fh:      # "x": never overwrites
        fh.write(text)


# ================================================================================================= main
def run_tool(args) -> tuple:
    labels = list(args.labels) if args.labels else [_rel(p) for p in args.runs]
    if len(labels) != len(args.runs):
        raise Refusal(f"--labels: {len(labels)} names for {len(args.runs)} runs")
    if len(set(labels)) != len(labels):
        raise Refusal("labels must be distinct (give --labels when a run directory is listed twice)")
    ckpts = ["best", "last"] if args.checkpoint == "both" else [args.checkpoint]
    want_refs = bool(getattr(args, "refs", False))
    if want_refs and set(labels) & set(REF_NAMES):
        raise Refusal(f"--refs: the labels {sorted(set(labels) & set(REF_NAMES))} are reserved for the fitted references")
    specs = [load_run_spec(p, lab) for p, lab in zip(args.runs, labels)]
    check_compatible(specs)
    pair_specs = parse_pairs(args.pairs, labels + (list(REF_NAMES) if want_refs else []), ckpts) if args.pairs else [
        (f"{lab} - {labels[0]} [{ck}]", [(lab, ck)], [(labels[0], ck)]) for ck in ckpts for lab in labels[1:]]
    t_all = time.time()
    group_by = getattr(args, "group_by", "class")
    wts = T.load_weights(args.weights, specs[0].cfg["calibration"]["weights_version"])
    contexts: dict = {}
    units: dict = {}
    res: dict = {"tool": "rmf/scripts/dense_diagnostic.py", "runs": [], "pairs": [], "warnings": []}
    first_ctx = None
    cells = wq = cl = None
    refs = None                                                      # --refs: per-row losses on the selection rows
    check_failed = False
    for spec in specs:
        fkey = json.dumps(spec.cfg["feature"], sort_keys=True)
        if spec.cfg["feature"].get("ladder") and spec.cfg["panels"][0].get("sources"):
            # the ladder columns also depend on the finer stores the run bound (panels[].sources): part of the key
            fkey += json.dumps(spec.cfg["panels"][0]["sources"], sort_keys=True)
        if fkey not in contexts:
            contexts[fkey] = Context(spec)
            print(f"[dense] store cut at {spec.cfg['split']['validation_end']} and prepared in {contexts[fkey].load_s:.1f} s "
                  f"({len(contexts[fkey].dense)} dense selection anchors)", flush=True)
            if group_by != "class":
                print(f"[dense] within IC groups: {group_by} (asset class, calendar_id, UTC day)")
        ctx = contexts[fkey]
        if first_ctx is None:
            first_ctx = ctx
            d_q, h_q = eval_queries(spec.dcfg)
            cells = [(int(d), int(h)) for d, h in zip(d_q, h_q)]
            if isinstance(wts, EqualEvalWeights):
                wts.bind(ctx.panel.name, cells)
            wq = np.array([wts.weight(ctx.panel.name, d, h) for d, h in cells])
            if not (wq > 0).any():
                raise Refusal(f"the protocol weights carry no cell with weight > 0 for panel {ctx.panel.name!r} on the "
                              f"evaluation grid {cells} (use --weights)")
        elif ctx is not first_ctx and ctx.dense != first_ctx.dense:
            raise Refusal(f"{spec.label}: its feature configuration gives a different dense row set than {specs[0].label}")
        if spec.hist is not None and spec.hist.get("data_version") not in (None, ctx.prep.data_version):
            msg = (f"{spec.label}: the store's data_version differs from the one recorded in training.json "
                   "(the store changed since the run was trained)")
            res["warnings"].append(msg)
            print("WARNING: " + msg)
        ref = fit_reference(ctx, spec, args.batch, keep_rows=want_refs and refs is None)
        run_rep ={"label": spec.label, "run": _rel(spec.path), "checkpoints": {},
                   "net": {k: spec.cfg["net"].get(k) for k in ("family", "mode", "head_shape", "loc_mode", "head_scale",
                                                               "scale_skip", "query_basis", "scale_mlp", "cross_channel",
                                                               "sigma_term_clip")},
                   "data": {"row_stride": spec.dcfg.row_stride, "anchor_mode": spec.dcfg.anchor_mode,
                            "horizon_sampling": spec.dcfg.horizon_sampling}, "seed": spec.cfg["train"].get("seed")}
        for ck in ckpts:
            if not os.path.isfile(os.path.join(spec.path, CHECKPOINT_FILES[ck])):
                msg = f"{spec.label}: {CHECKPOINT_FILES[ck]} is missing (skipped)"
                res["warnings"].append(msg)
                print("WARNING: " + msg)
                continue
            t0 = time.time()
            net, info = load_network(spec, ctx, ck, args.last_weights)
            rows = model_rows(net, ctx, ctx.dense, spec.dcfg, spec.lcfg, ctx.se_e, args.batch, "sel")
            if cl is None:
                cl = cluster_ids(rows.asof, args.block_days)
                any_v = rows.V.any(1)
                day = rows.asof // DAY_NS
                res["slice"] = {
                    "store": _rel(spec.store),
                    "panel": ctx.panel.name, "split": {k: spec.cfg["split"][k] for k in SPLIT_KEYS},
                    "eval_dh": [list(c) for c in cells], "anchors": int(rows.asof.size),
                    "rows_with_a_valid_label": int(any_v.sum()), "days": int(np.unique(day[any_v]).size),
                    "class_day_clusters": int(np.unique(np.stack([rows.cls[any_v], day[any_v]], 1), axis=0).shape[0]),
                    "rows_per_class": {ctx.class_names.get(int(c), str(int(c))): int((rows.cls[any_v] == c).sum())
                                       for c in np.unique(rows.cls[any_v])},
                    "days_per_class": {ctx.class_names.get(int(c), str(int(c))): int(np.unique(day[any_v & (rows.cls == c)]).size)
                                       for c in np.unique(rows.cls[any_v])},
                    "rows_per_cell": {_cell_key(d, h): int(rows.V[:, q].sum()) for q, (d, h) in enumerate(cells)},
                    "primary_weights": {_cell_key(d, h): float(w / wq[wq > 0].sum()) for (d, h), w in zip(cells, wq) if w > 0},
                    "weights_version": wts.version, "block_days": int(args.block_days),
                    "se_clusters": int(np.unique(cl[any_v]).size),
                    "max_asof_ns": int(rows.asof.max()), "validation_end_ns": int(ctx.se_e),
                    "data_version": ctx.prep.data_version, "stride": 1, "anchor_mode": "target_close"}
                if group_by != "class":                              # the default output carries no new field
                    cal_names = {0: "UNKNOWN", **{i + 1: v for i, v in enumerate(ctx.prep.meta.vocab["calendar_id"])}}
                    pairs = np.unique(np.stack([rows.cls[any_v], rows.cal[any_v]], 1), axis=0)
                    res["slice"]["ic_group_by"] = group_by
                    res["slice"]["class_calendar_day_clusters"] = int(np.unique(ic_groups(rows, group_by)[any_v]).size)
                    res["slice"]["rows_per_class_calendar"] = {
                        f"{ctx.class_names.get(int(a), str(int(a)))}/{cal_names.get(int(b), str(int(b)))}":
                            int((any_v & (rows.cls == a) & (rows.cal == b)).sum()) for a, b in pairs}
                res["reference"] = {
                    "rows": "every observed target bar with train_start <= available < train_end (close anchors, stride 1), "
                            "labels purged at train_end, validity y_valid & vol_ref > 0 & scale > 0",
                    "fit": "per cell: Gaussian N(mean, sd^2) of z = y / (vol_ref * sqrt(h)); sd with ddof 0; p_up = share of z > 0",
                    "anchors": int(ref["anchors"]), "days": int(ref["days"]),
                    "per_cell": {_cell_key(d, h): {"n": int(ref["n"][q]), "mean": _num(ref["mean"][q]), "sd": _num(ref["sd"][q]),
                                                   "p_up": _num(ref["p_up"][q])} for q, (d, h) in enumerate(cells)}}
                if want_refs:                                        # model-free: fitted once, on the first run's rows
                    t_r = time.time()
                    fit = fit_refs(ctx, spec, ref, cells)
                    refs = score_refs(fit, ctx.dense, rows.Z, rows.V)
                    refs["Z"] = rows.Z
                    res["refs"] = refs_summary(fit, cells)
                    res["refs"]["fit_s"] = time.time() - t_r
                    print(f"[dense] --refs fitted on {fit['train_anchors']} training anchors in {res['refs']['fit_s']:.1f} s "
                          f"(inputs: {', '.join(res['refs']['features_used'])})", flush=True)
                    del fit
                    ref.pop("train_rows", None)
                    ref.pop("train_items", None)
            rep, arrays = analyse(rows, ref, wq, cells, cl, info["clip"], group_by,
                                  online_method=getattr(args, "online_method", "none"), prepared=ctx.prep)
            if isinstance(wts, EqualAllWeights) and not arrays["V"].any(axis=0).all():
                raise Refusal(f"{spec.label}: missing a required evaluation cell for {wts.version}")
            if refs is not None:
                rep["refs"] = refs_report(arrays["as_is"], arrays["V"], refs, wq, cells, cl)
                rep["skill_over_const_shape"] = rep["refs"]["skill_over"]["const_shape"]
            first = next(iter(units.values()), None)
            if first is not None:
                if arrays["Z"].shape != first["Z"].shape:
                    raise Refusal(f"{spec.label}: row set differs from the first run's")
                both = arrays["V"] & first["V"]
                if not np.allclose(arrays["Z"][both], first["Z"][both], rtol=0.0, atol=1e-9):
                    raise Refusal(f"{spec.label}: the protocol-standardised labels differ from the first run's "
                                  "(different volatility reference); the runs are not comparable row by row")
            rep["weights"] = info
            if args.check_trainer:
                items = anchors_for(ctx.prep, ctx.panel, ctx.se_s, ctx.se_e, spec.dcfg)
                tr = model_rows(net, ctx, items, spec.dcfg, spec.lcfg, ctx.se_e, args.batch, "trainer-sel")
                s = cells_score_se(D.gmm_crps_np(np.log(np.maximum(tr.W, 1e-300)), tr.M, tr.S, tr.Z), tr.V, wq, tr.asof // DAY_NS)
                rec = info["recorded_selection_score"]
                diff = abs(s["score"] - rec) if rec is not None else float("nan")
                ok = bool(rec is not None and diff <= CHECK_TOL)
                check_failed |= not ok
                rep["trainer_check"] = {"recorded": rec, "reproduced": float(s["score"]), "abs_diff": float(diff), "ok": ok,
                                        "anchors": len(items), "tolerance": CHECK_TOL,
                                        "per_cell_reproduced": {_cell_key(d, h): _num(s["cell_mean"][q])
                                                                for q, (d, h) in enumerate(cells)}}
            rep["wall_s"] = time.time() - t0
            units[(spec.label, ck)] = arrays
            run_rep["checkpoints"][ck] = rep
            print_run(run_rep, ck, rep, cells)
            sys.stdout.flush()
            del net, rows
        res["runs"].append(run_rep)
    if refs is not None:                                             # the references as members of --pairs
        for name in REF_NAMES:
            for ck in ckpts:
                units[(name, ck)] = {"as_is": np.where(refs[name]["V"], refs[name]["L"], 0.0),
                                     "zero_mean": np.where(refs[name]["V"], refs[name]["L"], 0.0),
                                     "V": refs[name]["V"], "Z": refs["Z"]}
    for name, a, b in pair_specs:
        missing = [u for u in a + b if u not in units]
        if missing:
            msg = f"pair {name}: skipped, no result for {[_unit_name(u) for u in missing]}"
            res["warnings"].append(msg)
            print("WARNING: " + msg)
            continue
        res["pairs"].append(pair_report(name, a, b, units, wq, cells, cl))
    print_pairs(res["pairs"])
    res["timing"] = {"total_s": time.time() - t_all, "store_load_and_prepare_s": sum(c.load_s for c in contexts.values()),
                     "per_run_checkpoint_s": {f"{r['label']}@{ck}": c["wall_s"] for r in res["runs"]
                                              for ck, c in r["checkpoints"].items()}}
    res["args"] = {"checkpoint": args.checkpoint, "last_weights": args.last_weights, "block_days": int(args.block_days),
                   "batch": int(args.batch), "threads": int(args.threads), "check_trainer": bool(args.check_trainer)}
    if group_by != "class":
        res["args"]["group_by"] = group_by
    if want_refs:                                                    # the default output carries no new field
        res["args"]["refs"] = True
    print(f"\n[dense] total {res['timing']['total_s']:.1f} s")
    return res, check_failed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="finished run directories (config.json, training.json, best.pt, last.pt)")
    ap.add_argument("--labels", nargs="+", default=None, help="one short name per run (default: the run path)")
    ap.add_argument("--checkpoint", choices=["best", "last", "both"], default="both")
    ap.add_argument("--pairs", nargs="+", default=None,
                    help="paired differences [name=]a:b (labels; a side may be label@best / label@last and several members "
                         "joined by '+', whose per-row losses are averaged, e.g. the seeds of one variant).  Default: every "
                         "run against the first")
    ap.add_argument("--out", default=None, help="write every number to this NEW json file")
    ap.add_argument("--md", default=None, help="write the main tables to this NEW markdown file")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--online-method", choices=["none", "agaci", "conformal_pid", "multiqt", "multiqt_phase"], default="none",
                    help="add the causal replay coverage of an online interval tracker per cell (coverage_online)")
    ap.add_argument("--batch", type=int, default=1024, help="anchors per forward pass")
    ap.add_argument("--block-days", type=int, default=1, help="SE clusters = blocks of this many UTC days (default 1 = calendar day)")
    ap.add_argument("--last-weights", choices=["trainer", "raw", "ema"], default="trainer",
                    help="which weights of last.pt are scored (default: the ones the trainer's last-epoch score used)")
    ap.add_argument("--weights", default=None, help="protocol weights file (default configs/protocol_weights.json)")
    ap.add_argument("--group-by", choices=["class", "class_calendar"], default="class",
                    help="groups of the within rank IC: (asset class, day) (default, unchanged) or (asset class, calendar_id, "
                         "day) = within one market")
    ap.add_argument("--refs", action="store_true",
                    help="also fit and score the references const_gauss0, const_shape and linear_har on the training rows "
                         "(see the docstring); they may then be named in --pairs")
    ap.add_argument("--check-trainer", action="store_true",
                    help="verification: also score the trainer's own selection anchors and compare with the recorded score")
    args = ap.parse_args(argv)
    for p in (args.out, args.md):
        if p and os.path.exists(p):
            print(f"{p} exists (never overwritten)")
            return 2
    if args.out and args.md and os.path.abspath(args.out) == os.path.abspath(args.md):
        print("--out and --md name the same file")
        return 2
    if args.block_days < 1 or args.batch < 1:
        print("--block-days and --batch must be >= 1")
        return 2
    torch.set_num_threads(int(args.threads))
    try:
        res, check_failed = run_tool(args)
    except (Refusal, T.SealViolation, T.TrainingError) as exc:
        print(f"REFUSED: {exc}")
        return 3
    try:
        if args.out:
            _write_new(args.out, json.dumps(_clean(res), indent=1, sort_keys=True, allow_nan=False) + "\n")
        if args.md:
            _write_new(args.md, markdown(res))
    except FileExistsError as exc:
        print(f"{exc.filename} exists (never overwritten)")
        return 2
    return 4 if check_failed else 0


if __name__ == "__main__":
    sys.exit(main())
