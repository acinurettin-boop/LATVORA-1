"""Feedback step: recalibration of an existing model from the realised outcomes of its own forecasts.

    recalibrate_from_ledger(parent_artifact_path, ledger, out_path, *, asof, ...) -> report (JSON-serialisable dict)

"Learning from mistakes" without touching a weight: the forecast ledger (``rmf.ledger``) holds the
forecasts exactly as they were issued and their verified outcomes.  This module re-fits the ``sigma_scale`` calibration
(section 12: one sigma multiplier per (d, h) knot) of ONE artifact from those matured rows, validates the re-fit forward in
time and, only if it helps, writes a NEW child artifact (section 17: ``parent_model_id``, ``update_kind = "recalibration"``;
tensors byte-identical; the parent file is only read).  Nothing here trains, registers or promotes.

Which rows
----------
``Ledger.settled_rows(asof, evidence=...)`` is the only source, so the ledger's own as-of cut applies: an outcome counts only
if its exit bar was available AND the ledger had recorded it at ``asof``.  Of those rows only the ones issued by THIS model
are used: ``model_id`` equal to the parent's and ``calibration_version`` equal to the version ``rmf.api.predict`` writes for
the parent's calibration (forecasts of an ensemble carry another ``model_id`` and are never used: their mixture is a union of
differently calibrated members and cannot be attributed to one artifact).  Default evidence class: ``live`` (issued live and
recorded by the ledger before the outcome was knowable); ``retrospective`` / ``live_unverified`` rows are used only on
explicit request, one class per call, and the report / artifact say so.  If the parent artifact carries a label config, the
label span rule of section 7 is applied exactly as in training (``Ledger.settled_rows(label_cfg=...)``).
A learning example is one settled ledger row, tied to the information it used by its ``forecast_key`` (``rmf.forecast_key``:
a re-issue of the same forecast is the same row, two forecasts of one id from different information are two rows); the
fit's ``data_version`` hashes the rows' ledger references (the key of a keyed row, the ``forecast_id`` of an unkeyed one --
exactly the earlier value for a ledger without keys).

Composition with the parent's calibration (no double scaling)
--------------------------------------------------------------
``rmf.api.predict`` issues, for a single artifact, the log-return mixture

    loc = mu * eff,     scale = sigma_raw * c_parent(d, h) * eff          (eff = effective scale of the row, weights unchanged)

so the ledger holds scales that ALREADY contain the parent's multiplier.  The re-fit therefore estimates a RATIO on the
issued mixtures, ``r = argmin_r mean NLL(weights, loc, scale * r; y)`` (``calibration.fit_sigma_scale`` itself; ``r = 1`` =
"keep the parent" is always admissible), and the child's knot is the product

    c_child(d, h) = clip(c_parent(d, h) * r ** w,  bounds ),            child scale = sigma_raw * c_child * eff
                                                                                       = issued scale * (c_child / c_parent)

``w`` in [0, 1] is the evidence weight below.  Fitting in log-return space is the fit of section 12: the z-space NLL of a row
differs from its log-return NLL by ``log eff`` only, which does not depend on the multiplier, so both have the same minimiser.
``r`` is searched in ``[lo / c_parent, hi / c_parent]``, hence ``c_child`` always lies inside ``calibration.bounds``
(``[lo, hi]``: the artifact's ``configs["calibration"]["bounds"]``, else the bounds stored with its calibration).

Evidence guards per (d, h) cell  (every threshold is an argument)
-----------------------------------------------------------------
``n`` = usable rows, ``blocks`` = independent time blocks = the largest number of rows whose label windows
``[asof, both settled bar vintages available)`` are pairwise disjoint. This measures overlapping label windows. The ledger's
recording time separately governs when the settled value may enter a fit.

* ``n < min_rows`` or ``blocks < min_blocks``  -> the cell keeps the parent's knot (``kept``);
* ``min_blocks <= blocks < full_blocks``       -> the log-multiplier is shrunk towards the parent: ``w = blocks / full_blocks``
  (``shrunk``);
* ``blocks >= full_blocks``                    -> ``w = 1`` (``updated``).

Forward validation  (``rolling_origin_k``; never the past scored with the future)
---------------------------------------------------------------------------------------------------------
The rows of a cell are cut into ``forward_blocks`` (K) chronological blocks of forecast as-of times
(``calibration.time_blocks``).  Fold j = 1..K-1: the procedure above (fit + guards + shrinkage) runs on the rows of blocks
< j whose settled entry and exit vintages were available and outcome recorded strictly before block j's first as-of, and block j
is scored with the resulting multiplier and with the parent's. The score rows of all
folds are pooled (the same rows for both).  The cell changes only if the pooled forward score improves by more than
``min_gain``: ``metric = "scrps"`` (the evaluation protocol primary metric, CRPS / the ledger's standardiser ``vol_k sqrt(h)``;
rows without a standardiser are not scored) or ``"nll"``; both are always reported.  Only after that decision is the
multiplier re-fitted on all rows of the cell (section 12: the final calibrator is refitted on the whole slice).  A cell
whose forward score does not improve, or that cannot be validated, keeps the parent's knot.

Output
------
No cell changed -> no file is written (a child that behaves exactly like its parent would only split the evidence trail) and
the report's ``decision`` is ``"parent_kept"``.  Otherwise a new artifact at ``out_path`` (an existing path is refused before
anything is computed): the parent's tensors, configs and ``scope.supported``; ``calibration`` = ``{method: "sigma_scale",
knots, bounds, weights_version, fit_span, data_version, selection_rule, feedback{...}}`` (unchanged knots are the parent's
records verbatim); ``scope.validated = []`` and ``scope.parent_validated`` = the parent's validated list (the parent's
evidence is historical, section 13); ``scope.available_from`` = the later of the parent's value and the last ledger
information used (so forecasts for earlier as-of times carry ``RETROSPECTIVE``); a new ``model_id`` and a new calibration
version (both follow from the artifact layer).  The child loads and predicts through the unchanged ``rmf.api.predict``.

Feedback supports ``none`` and ``sigma_scale`` parents (with group_by overrides: each scaled by the cell factor). Serving and the ledger also support PIT-mapped distributions.
This feedback fit leaves PIT maps outside its scope. The parent calibration's alternatives are specific to its multipliers,
and ancestor and sibling forecasts are excluded. Registration and promotion are separate operations. The ledger has no
panel weight field, so the overall forward score is the equal-weight mean over validated cells.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Mapping

import numpy as np

from . import dist as D
from .artifact import file_sha256, load_artifact, save_artifact, schema_key_of, v2_fields_of
from .calibration import (MIN_ROWS_PER_CELL, calibration_version, fit_sigma_scale, mixture_nll, select_calibration,
                          sigma_multiplier, time_blocks)
from .config import iso_to_ns
from .forecast import short_hash
from .labels import LabelConfig
from .ledger import CLASS_LIVE, EVIDENCE_CLASSES, SCORE_CHUNK, Ledger

FEEDBACK_SCHEMA = "rmf-feedback/v1"
UPDATE_KIND = "recalibration"
SUPPORTED_METHODS = ("none", "sigma_scale")
METRICS = ("scrps", "nll")
RECALIBRATED, PARENT_KEPT = "recalibrated", "parent_kept"            # overall decision
UPDATED, SHRUNK, KEPT = "updated", "shrunk", "kept"                  # per-cell decision
NO_CHANGE_TOL = 1e-12                # |log(new / old)| below this is "the same multiplier" (numerical guard only)

# reasons of a kept cell
R_NO_ROWS = "no_rows"
R_FEW_ROWS = "too_few_rows"
R_FEW_BLOCKS = "too_few_blocks"
R_NO_CHANGE = "no_change"
R_FEW_FORWARD_BLOCKS = "too_few_forward_blocks"
R_NO_FORWARD_FIT = "forward_fit_slices_too_small"
R_FEW_SCORED = "too_few_scored_rows"
R_NO_GAIN = "no_forward_gain"
R_MIXED_STANDARDISER_RULES = "mixed_standardiser_rules"
R_NOT_A_KNOT = "not_a_calibration_knot"

DEFAULT_MIN_BLOCKS = 10              # the evaluation protocol: a cell with fewer than 10 effective time blocks is "uncertain"
DEFAULT_FULL_BLOCKS = 30             # full trust from as many independent blocks as section 12 asks ROWS for a fit
DEFAULT_FORWARD_BLOCKS = 3           # rolling_origin_k3


class FeedbackError(ValueError):
    """The request cannot be carried out (unsupported parent calibration, bad argument, as-of after the ledger clock)."""


# --------------------------------------------------------------------------------------------------------------------
def issued_calibration_version(calibration: Mapping) -> str:
    """The ``calibration_version`` that ``rmf.api.predict`` writes into the forecasts of ONE artifact with this calibration
    (the API hashes the list of its members' versions; test: equality with a real prediction)."""
    cal = select_calibration(calibration, calibration["method"])
    return short_hash([calibration_version(cal)], 12)


def independent_blocks(asof, label_available) -> int:
    """Largest number of rows whose windows ``[asof, label_available)`` are pairwise disjoint (earliest-end-first greedy,
    which is optimal for intervals).  Rows of different targets with the same window count once."""
    a = np.asarray(asof, dtype=np.int64)
    e = np.asarray(label_available, dtype=np.int64)
    n, last = 0, None
    for i in np.lexsort((a, e)):
        if last is None or int(a[i]) >= last:
            n += 1
            last = int(e[i])
    return n


def _to_ns(x, what: str) -> int:
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return int(x)
    if isinstance(x, str):
        return iso_to_ns(x)
    raise FeedbackError(f"{what} must be a tz-aware ISO-8601 string or int64 UTC ns, got {type(x).__name__}")


def _bounds_of(art) -> tuple[float, float]:
    b = (art.configs.get("calibration") or {}).get("bounds")
    if b is None:
        b = art.calibration.get("bounds")
    if b is None or len(b) != 2:
        raise FeedbackError("the parent artifact carries no calibration.bounds")
    lo, hi = float(b[0]), float(b[1])
    if not (0.0 < lo <= 1.0 <= hi):
        raise FeedbackError(f"calibration.bounds must bracket 1, got {[lo, hi]}")
    return lo, hi


def _parent_cells(art) -> list[tuple[int, int]]:
    """The (d, h) knots of the parent's calibration (for a calibration without knots: the supported (d, h) of its scope)."""
    knots = art.calibration.get("knots") or []
    cells = [(int(k["d"]), int(k["h"])) for k in knots]
    if not cells:
        cells = [(int(d), int(h)) for e in art.scope.get("supported", []) for d, h in e.get("dh", [])]
    if len(set(cells)) != len(cells):
        raise FeedbackError("the parent calibration has duplicate (d, h) knots")
    if not cells:
        raise FeedbackError("the parent artifact has neither calibration knots nor a supported (d, h) list")
    return sorted(cells)


def _logits(w: np.ndarray) -> np.ndarray:
    out = np.full(w.shape, -np.inf)
    out[w > 0] = np.log(w[w > 0])
    return out


def _row_scores(rows: Mapping, idx: np.ndarray, factor) -> tuple[np.ndarray, np.ndarray]:
    """``(nll, crps)`` per row of the issued mixtures with their scales multiplied by ``factor`` (scalar or one per row);
    log-return space, closed forms of ``rmf.dist`` / ``rmf.calibration``."""
    f = np.broadcast_to(np.asarray(factor, dtype=np.float64), idx.shape)
    nll, crps = np.empty(idx.size), np.empty(idx.size)
    for s in range(0, idx.size, SCORE_CHUNK):
        i = idx[s:s + SCORE_CHUNK]
        w, loc, y = rows["weights"][i], rows["loc"][i], rows["y"][i]
        sc = rows["scale"][i] * f[s:s + SCORE_CHUNK, None]
        nll[s:s + SCORE_CHUNK] = mixture_nll(w, loc, sc, y)
        crps[s:s + SCORE_CHUNK] = D.gmm_crps_np(_logits(w), loc, sc, y)
    return nll, crps


def _label_available_at(rows: Mapping) -> np.ndarray:
    return np.maximum(rows["entry_available"], rows["exit_available"])


def _propose(rows: Mapping, idx: np.ndarray, c_parent: float, lo: float, hi: float, p: Mapping) -> dict:
    """The recalibration procedure on the rows ``idx`` of one cell: guards -> ratio fit on the issued mixtures -> shrinkage
    by the number of independent blocks -> the multiplier inside the bounds.  ``factor`` = new / parent (1 = keep)."""
    n = int(idx.size)
    blocks = independent_blocks(rows["asof"][idx], _label_available_at(rows)[idx]) if n else 0
    out = {"n": n, "blocks": blocks, "ratio": None, "weight": 0.0, "multiplier": float(c_parent), "factor": 1.0,
           "reason": None}
    if n < int(p["min_rows"]):
        out["reason"] = R_NO_ROWS if n == 0 else R_FEW_ROWS
        return out
    if blocks < int(p["min_blocks"]):
        out["reason"] = R_FEW_BLOCKS
        return out
    y = rows["y"][idx]
    knot = fit_sigma_scale(rows["weights"][idx], rows["loc"][idx], rows["scale"][idx], y, np.zeros(n, dtype=np.int64),
                           np.ones(n, dtype=np.int64), [(0, 1)], bounds=(lo / c_parent, hi / c_parent), min_rows=1)["knots"][0]
    ratio = float(knot["scale"])
    weight = min(1.0, blocks / float(p["full_blocks"]))
    new = min(max(c_parent * ratio ** weight, lo), hi)
    out.update(ratio=ratio, weight=float(weight), multiplier=float(new), factor=float(new / c_parent))
    if abs(np.log(new / c_parent)) <= NO_CHANGE_TOL:
        out.update(multiplier=float(c_parent), factor=1.0, reason=R_NO_CHANGE)
    return out


def _mean(x: np.ndarray) -> float | None:
    return float(x.mean()) if x.size else None



def _forward(rows: Mapping, c_parent: float, lo: float, hi: float, p: Mapping) -> dict:
    """Rolling-origin forward validation of the procedure on one cell (see the module docstring)."""
    K = int(p["forward_blocks"])
    asof = rows["asof"]
    label_available = _label_available_at(rows)
    known_at = np.maximum(label_available, rows["recorded_at"])
    n = int(asof.size)
    rules = sorted(set(rows["standardiser_rule"]))
    blk, used = time_blocks(asof, K)
    out = {"rule": f"rolling_origin_k{K}", "metric": p["metric"], "time_blocks": int(used), "folds": [], "n_scored": 0,
           "n_scrps": 0, "nll_before": None, "nll_after": None, "scrps_before": None, "scrps_after": None,
           "before": None, "after": None, "gain": None, "passed": False, "reason": None,
           "standardiser_rules": rules}
    if used < K:
        out["reason"] = R_FEW_FORWARD_BLOCKS
        return out
    factor = np.ones(n)
    scored = np.zeros(n, dtype=bool)
    active = 0
    for j in range(1, K):
        score = blk == j
        start = int(asof[score].min())
        early = blk < j
        fit = early & (known_at < start)                         # stored outcome known strictly before this fold
        fi = np.flatnonzero(fit)
        fit_latest = int(known_at[fi].max()) if fi.size else None
        if fit_latest is not None and fit_latest >= start:
            raise FeedbackError("forward validation: a fit outcome was not known before the score block starts")
        prop = _propose(rows, fi, c_parent, lo, hi, p)
        factor[score] = prop["factor"]
        scored |= score
        active += prop["reason"] in (None, R_NO_CHANGE)             # the fold had enough evidence to fit
        out["folds"].append({
            "fold": j, "n_fit": int(fi.size), "n_purged": int(early.sum() - fi.size), "fit_blocks": prop["blocks"],
            "fit_max_label_available_at": int(label_available[fi].max()) if fi.size else None,
            "fit_max_information_at": fit_latest, "score_min_asof": start,
            "score_max_asof": int(asof[score].max()), "n_score": int(score.sum()), "ratio": prop["ratio"],
            "shrink_weight": prop["weight"], "candidate_multiplier": prop["multiplier"], "abstained": prop["reason"]})
    si = np.flatnonzero(scored)
    nll_b, crps_b = _row_scores(rows, si, 1.0)
    nll_a, crps_a = _row_scores(rows, si, factor[si])
    std = rows["standardiser"][si]
    ok = np.isfinite(std) & (std > 0)
    out.update(n_scored=int(si.size), n_scrps=int(ok.sum()), nll_before=_mean(nll_b), nll_after=_mean(nll_a))
    if len(rules) == 1:
        out.update(scrps_before=_mean(crps_b[ok] / std[ok]), scrps_after=_mean(crps_a[ok] / std[ok]))
    if active == 0:
        out["reason"] = R_NO_FORWARD_FIT
        return out
    n_metric = out["n_scrps"] if p["metric"] == "scrps" else out["n_scored"]
    if n_metric < int(p["min_rows"]):
        out["reason"] = R_FEW_SCORED
        return out
    before, after = out[f"{p['metric']}_before"], out[f"{p['metric']}_after"]
    out.update(before=before, after=after, gain=before - after)
    out["passed"] = bool(before - after > float(p["min_gain"]))
    if not out["passed"]:
        out["reason"] = R_NO_GAIN
    return out


def _cell(rows: Mapping | None, d: int, h: int, c_parent: float, lo: float, hi: float, p: Mapping) -> dict:
    """Decision for one calibration knot from this model's matured rows of the cell (``rows`` None = there are none)."""
    cell = {"d": int(d), "h": int(h), "n": 0, "blocks": 0, "old_multiplier": float(c_parent),
            "new_multiplier": float(c_parent), "decision": KEPT, "reason": R_NO_ROWS, "ratio": None, "shrink_weight": 0.0,
            "forward_before": None, "forward_after": None, "forward": None, "nll_before": None, "nll_after": None,
            "first_asof": None, "last_asof": None, "last_label_available_at": None}
    if rows is None or rows["y"].size == 0:
        return cell
    rules = sorted(set(rows["standardiser_rule"]))
    cell["standardiser_rules"] = rules
    if p["metric"] == "scrps" and len(rules) > 1:
        cell.update(n=int(rows["y"].size), reason=R_MIXED_STANDARDISER_RULES)
        return cell
    allrows = np.arange(rows["y"].size)
    prop = _propose(rows, allrows, c_parent, lo, hi, p)
    cell.update(n=prop["n"], blocks=prop["blocks"], first_asof=int(rows["asof"].min()), last_asof=int(rows["asof"].max()),
                last_label_available_at=int(_label_available_at(rows).max()), ratio=prop["ratio"], shrink_weight=prop["weight"],
                nll_before=_mean(_row_scores(rows, allrows, 1.0)[0]))
    cell["nll_after"] = cell["nll_before"]
    if prop["reason"] in (R_FEW_ROWS, R_FEW_BLOCKS):
        cell["reason"] = prop["reason"]
        return cell
    fwd = _forward(rows, c_parent, lo, hi, p)
    cell.update(forward=fwd, forward_before=fwd["before"], forward_after=fwd["after"])
    if prop["reason"] == R_NO_CHANGE:
        cell["reason"] = R_NO_CHANGE
        return cell
    if not fwd["passed"]:
        cell["reason"] = fwd["reason"]
        return cell
    cell.update(new_multiplier=prop["multiplier"], decision=UPDATED if prop["weight"] >= 1.0 else SHRUNK, reason=None,
                nll_after=_mean(_row_scores(rows, allrows, prop["factor"])[0]))
    return cell


def _mine(feed: Mapping, model_id: str, cal_version: str) -> tuple[dict, dict]:
    """Rows of this model per (d, h) (arrays restricted) and the row counts ``{"model", "other_models", "other_calibration"}``."""
    out, counts = {}, {"model": 0, "other_models": 0, "other_calibration": 0}
    for dh, a in feed.items():
        same_model = a["model_id"] == model_id
        m = same_model & (a["calibration_version"] == cal_version) & np.isfinite(a["y"])
        if "pit_distribution" in a:
            m &= a["n_components"] > 0  # the sigma feedback fit consumes only issued GMM parameters
        counts["model"] += int(m.sum())
        counts["other_models"] += int((~same_model).sum())
        counts["other_calibration"] += int((same_model & ~m).sum())
        if m.any():
            out[dh] = {k: v[m] for k, v in a.items()}
    return out, counts


def _child_knot(cell: Mapping) -> dict:
    return {"d": cell["d"], "h": cell["h"], "scale": cell["new_multiplier"], "n": cell["n"], "nll_before": cell["nll_before"],
            "nll_after": cell["nll_after"], "source": "feedback", "parent_scale": cell["old_multiplier"],
            "ratio": cell["ratio"], "shrink_weight": cell["shrink_weight"], "blocks": cell["blocks"],
            "decision": cell["decision"]}


# --------------------------------------------------------------------------------------------------------------------
def recalibrate_from_ledger(parent_artifact_path: str | os.PathLike, ledger, out_path: str | os.PathLike, *, asof,
                            evidence: str = CLASS_LIVE, metric: str = "scrps", min_rows: int = MIN_ROWS_PER_CELL,
                            min_blocks: int = DEFAULT_MIN_BLOCKS, full_blocks: int = DEFAULT_FULL_BLOCKS,
                            forward_blocks: int = DEFAULT_FORWARD_BLOCKS, min_gain: float = 0.0,
                            apply_span_rule: bool = True) -> dict:
    """Re-fit the sigma multipliers of ``parent_artifact_path`` from its matured ledger rows; see the module docstring.

    ``ledger``: a ``rmf.ledger.Ledger`` or the path of an existing ledger file (opened and closed here; only read).
    ``out_path``: where the child artifact is written IF at least one knot changes; an existing path is refused
    (``FileExistsError``) before anything is computed.  ``asof``: the information cut (tz-aware ISO-8601 string or int64 UTC
    ns; None = the ledger clock now); a cut after the ledger clock is refused, so a result can be reproduced later.

    Thresholds (defaults are documented choices, not measured optima):
    ``evidence``        evidence class of the rows, default ``"live"`` (the only forward evidence).
    ``metric``          forward acceptance score: ``"scrps"`` (default) or ``"nll"``.
    ``min_rows``        fewest rows to fit a cell at all, to fit inside a forward fold, and fewest forward-scored rows
                        (default 30 = ``calibration.MIN_ROWS_PER_CELL``, the floor of the training-time fit).
    ``min_blocks``      fewest independent time blocks to change a cell (default 10: the evaluation protocol calls a cell with
                        fewer effective time blocks uncertain).
    ``full_blocks``     independent time blocks from which a cell is updated in full; below, the log-multiplier is shrunk
                        towards the parent with weight ``blocks / full_blocks`` (default 30).
    ``forward_blocks``  K of the rolling-origin forward validation (default 3; 2 = one fit block, one score block).
    ``min_gain``        the pooled forward score must improve by MORE than this (units of ``metric``; default 0).
    ``apply_span_rule`` apply the label span rule of the parent's label config (default True; ignored if the artifact
                        carries no label config).

    Returns the report: ``decision`` (``"recalibrated"`` | ``"parent_kept"``), ``asof``, ``evidence_class``, ``parent`` /
    ``child`` identities (``child`` None when nothing was written), ``bounds``, ``params``, ``evidence`` (ledger counts per
    class at the cut, this model's rows per class, rows used, fit span), ``cells`` (per knot: ``n``, ``blocks``,
    ``old_multiplier``, ``new_multiplier``, ``ratio``, ``shrink_weight``, ``forward_before`` / ``forward_after`` and the
    full ``forward`` record with its folds, ``decision`` (``updated`` | ``shrunk`` | ``kept``), ``reason``), ``ignored_cells``
    (rows of this model outside the knots), ``forward`` (equal-weight mean over the validated cells) and ``notes``.
    """
    out = Path(out_path)
    if out.exists():
        raise FileExistsError(f"{out} exists (artifacts are never overwritten)")
    if evidence not in EVIDENCE_CLASSES:
        raise FeedbackError(f"evidence must be one of {EVIDENCE_CLASSES}, got {evidence!r}")
    if metric not in METRICS:
        raise FeedbackError(f"metric must be one of {METRICS}, got {metric!r}")
    ints = {"min_rows": min_rows, "min_blocks": min_blocks, "full_blocks": full_blocks, "forward_blocks": forward_blocks}
    for name, v in ints.items():
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < (2 if name == "forward_blocks" else 1):
            raise FeedbackError(f"{name} must be an integer >= {2 if name == 'forward_blocks' else 1}, got {v!r}")
    if full_blocks < min_blocks:
        raise FeedbackError(f"full_blocks ({full_blocks}) must not be smaller than min_blocks ({min_blocks})")
    if not (isinstance(min_gain, (int, float)) and np.isfinite(min_gain) and min_gain >= 0):
        raise FeedbackError(f"min_gain must be a finite number >= 0, got {min_gain!r}")
    params = {"metric": metric, "min_rows": int(min_rows), "min_blocks": int(min_blocks), "full_blocks": int(full_blocks),
              "forward_blocks": int(forward_blocks), "min_gain": float(min_gain), "apply_span_rule": bool(apply_span_rule)}

    parent_path = Path(parent_artifact_path)
    parent_sha = file_sha256(parent_path)
    art = load_artifact(parent_path)                                  # verifies the digest and the model id
    method = art.calibration.get("method", "none")
    if method not in SUPPORTED_METHODS:
        raise FeedbackError(f"parent calibration method {method!r} is not supported (supported: {SUPPORTED_METHODS}); "
                            "feedback only refits the scale of eligible issued Gaussian mixtures")
    lo, hi = _bounds_of(art)
    cells_dh = _parent_cells(art)
    old = {dh: float(sigma_multiplier(art.calibration, *dh)) for dh in cells_dh}
    bad = {dh: c for dh, c in old.items() if not (lo <= c <= hi)}
    if bad:
        raise FeedbackError(f"parent multipliers outside calibration.bounds {[lo, hi]}: {bad}")
    cal_issued = issued_calibration_version(art.calibration)
    lcfg = None
    if apply_span_rule and art.configs.get("label"):
        lab = art.configs["label"]
        lcfg = LabelConfig(max_span_factor=lab["max_span_factor"], span_slack_seconds=lab["span_slack_seconds"],
                           horizon_clock=lab.get("horizon_clock", "target_bars"))

    own = not isinstance(ledger, Ledger)
    led = Ledger(ledger, must_exist=True) if own else ledger
    try:
        now = led.now()
        cut = now if asof is None else _to_ns(asof, "asof")
        if cut > now:
            raise FeedbackError(f"asof {cut} is after the ledger clock {now}: the result could not be reproduced later")
        m, snapshot = led.feedback_snapshot(cut, lcfg)
        by_class, mine = {}, {}
        for c in EVIDENCE_CLASSES:
            rows_c, counts_c = _mine(snapshot[c], art.model_id, cal_issued)
            by_class[c] = counts_c
            if c == evidence:
                mine = rows_c
    finally:
        if own:
            led.close()

    # ---- per knot: guards -> forward validation -> decision ----
    cells = [_cell(mine.get(dh), dh[0], dh[1], old[dh], lo, hi, params) for dh in cells_dh]
    ignored = [{"d": int(d), "h": int(h), "n": int(a["y"].size), "reason": R_NOT_A_KNOT}
               for (d, h), a in sorted(mine.items()) if (d, h) not in old]
    changed = [c for c in cells if c["decision"] != KEPT]
    examined = [mine[dh] for dh in cells_dh if dh in mine]
    n_used = int(sum(a["y"].size for a in examined))
    fit_span = [int(min(a["asof"].min() for a in examined)), int(cut)] if examined else None
    info_end = (max(max(int(_label_available_at(a).max()), int(a["recorded_at"].max())) for a in examined)
                if examined else None)
    validated = [c for c in cells if c["forward"] is not None and c["forward"]["before"] is not None]
    fwd = {"metric": metric, "aggregation": "equal-weight mean over the validated cells (not the PROTOCOL balanced score)",
           "cells_validated": [[c["d"], c["h"]] for c in validated], "before": None, "after_candidate": None,
           "after_decided": None}
    fwd_rules = sorted({rule for c in validated for rule in c["forward"]["standardiser_rules"]})
    if metric == "scrps":
        fwd["standardiser_rules"] = fwd_rules
        if len(fwd_rules) > 1:
            fwd["aggregation"] = "cell-specific scores only: mixed standardiser rules"
    if validated and (metric != "scrps" or len(fwd_rules) == 1):
        fwd["before"] = float(np.mean([c["forward"]["before"] for c in validated]))
        fwd["after_candidate"] = float(np.mean([c["forward"]["after"] for c in validated]))
        fwd["after_decided"] = float(np.mean([c["forward"]["after"] if c["decision"] != KEPT else c["forward"]["before"]
                                              for c in validated]))
    notes = []
    if evidence != CLASS_LIVE:
        notes.append(f"evidence class {evidence!r} is not forward evidence (ledger rule); the result is diagnostic")
    if by_class[evidence]["other_calibration"]:
        notes.append("rows with the parent's model_id but another calibration_version were not used")
    if ignored:
        notes.append("rows of this model outside the calibration knots were not used")

    report = {
        "schema": FEEDBACK_SCHEMA, "kind": UPDATE_KIND, "decision": RECALIBRATED if changed else PARENT_KEPT,
        "asof": int(cut), "evidence_class": evidence, "forward_evidence": evidence == CLASS_LIVE,
        "parent": {"path": str(parent_path), "model_id": art.model_id, "file_sha256": parent_sha,
                   "calibration_method": method, "calibration_version": calibration_version(art.calibration),
                   "issued_calibration_version": cal_issued},
        "child": None, "bounds": [lo, hi], "params": params,
        "evidence": {"cut": int(cut), "ledger_counts": m["counts"], "span_rule": m["span_rule"],
                     "model_rows": {c: by_class[c]["model"] for c in EVIDENCE_CLASSES},
                     "other_model_rows": {c: by_class[c]["other_models"] for c in EVIDENCE_CLASSES},
                     "other_calibration_rows": {c: by_class[c]["other_calibration"] for c in EVIDENCE_CLASSES},
                     "rows_used": n_used, "fit_span": fit_span, "last_information_used": info_end},
        "cells": cells, "ignored_cells": ignored,
        "summary": {"updated": [[c["d"], c["h"]] for c in cells if c["decision"] == UPDATED],
                    "shrunk": [[c["d"], c["h"]] for c in cells if c["decision"] == SHRUNK],
                    "kept": [[c["d"], c["h"]] for c in cells if c["decision"] == KEPT]},
        "forward": fwd, "notes": notes,
    }
    if not changed:
        notes.append("no knot changed: the parent calibration is kept and no artifact was written")
        return report

    # ---- child artifact: parent tensors / configs / supported scope + the new calibration ----
    parent_knots = {(int(k["d"]), int(k["h"])): k for k in (art.calibration.get("knots") or [])}
    knots = []
    for c in cells:
        dh = (c["d"], c["h"])
        if c["decision"] != KEPT:
            knot = _child_knot(c)
            parent_knot = parent_knots.get(dh, {})
            # The ledger's location is already calibrated. Feedback fits only
            # a scale ratio and must keep the location used in that fit.
            if method == "sigma_scale" and "loc_scale" in parent_knot:
                knot["loc_scale"] = parent_knot["loc_scale"]
            knots.append(knot)
        elif method == "sigma_scale" and dh in parent_knots:
            knots.append(copy.deepcopy(parent_knots[dh]))               # the parent's record, verbatim
        else:                                                           # a "none" parent applied no multiplier
            knots.append({"d": c["d"], "h": c["h"], "scale": 1.0, "n": 0, "nll_before": None, "nll_after": None})
    # the learning examples by their ledger reference: the forecast_key of a keyed row (one example per information set,
    # rmf.forecast_key), else the forecast_id (unkeyed rows and every row of a v1 ledger: the earlier identity, unchanged)
    used_ids = sorted(str(x) for a in examined for x in a.get("ref", a["forecast_id"]))
    calibration = {
        "method": "sigma_scale", "knots": knots, "bounds": [lo, hi],
        "weights_version": art.calibration.get("weights_version"), "fit_span": fit_span,
        "data_version": "ledger:" + short_hash({"forecast_ids": used_ids, "cut": int(cut)}, 16),
        "selection_rule": f"rolling_origin_k{int(forward_blocks)}",
        "feedback": {"schema": FEEDBACK_SCHEMA, "parent_model_id": art.model_id,
                     "parent_calibration_version": calibration_version(art.calibration),
                     "parent_method": method, "parent_fit_span": art.calibration.get("fit_span"),
                     "parent_data_version": art.calibration.get("data_version"), "asof": int(cut),
                     "evidence_class": evidence, "rows_used": n_used, "params": params,
                     "model_rows": report["evidence"]["model_rows"],
                     "changed": [[c["d"], c["h"]] for c in changed]},
    }
    if method == "sigma_scale" and art.calibration.get("group_by") not in (None, "none") and art.calibration.get("groups"):
        # Group overrides (group_by): the ledger rows carry each group's issued scale, so the fitted factor new / old of a
        # (d, h) is a correction of every group's multiplier of that cell. Each override's knot is scaled by it (inside
        # calibration.bounds); a group without its own knot follows the pooled one.
        factor = {(c["d"], c["h"]): c["new_multiplier"] / c["old_multiplier"] for c in changed}
        groups = copy.deepcopy(art.calibration["groups"])
        for g in groups.values():
            for k in g.get("knots") or ():
                f = factor.get((int(k["d"]), int(k["h"])))
                if f is not None:
                    k["parent_scale"] = float(k["scale"])
                    k["scale"] = float(min(max(float(k["scale"]) * f, lo), hi))
        calibration["group_by"], calibration["groups"] = art.calibration["group_by"], groups
        calibration["feedback"]["groups_scaled"] = sorted(map(str, groups))
    dropped = sorted(set(art.calibration) - set(calibration))
    if dropped:
        notes.append(f"parent calibration keys not carried into the child: {dropped}")
    scope = copy.deepcopy(art.scope)
    scope["parent_validated"] = copy.deepcopy(art.scope.get("validated") or [])
    scope["validated"] = []
    # the code that wrote the child is the code running now (the parent's stays as parent_code); scope.versions is outside
    # the model id
    from ._version import __version__ as running

    pv = dict(art.scope.get("versions") or {})
    own = {k: v for k, v in pv.items() if k not in ("code_commit", "code_dirty", "code_diff_sha256")}  # the parent's tree
    scope["versions"] = {**own, "code": running, "parent_code": pv.get("code"),
                         "parent_code_commit": pv.get("code_commit"), "calibration": calibration_version(calibration)}
    prev = art.scope.get("available_from")
    scope["available_from"] = int(info_end if prev is None else max(int(prev), info_end))
    meta = {**(art.meta or {}), "feedback": {"asof": int(cut), "evidence_class": evidence, "rows_used": n_used,
                                             "parent_file_sha256": parent_sha, "summary": report["summary"]}}
    child_id = save_artifact(out, kind=art.kind, tensors=art.tensors, configs=art.configs, scope=scope,
                             calibration=calibration, meta=meta, parent_model_id=art.model_id, update_kind=UPDATE_KIND,
                             schema=schema_key_of(art), v2=v2_fields_of(art))      # the child keeps the parent's schema
    if file_sha256(parent_path) != parent_sha:
        raise FeedbackError(f"{parent_path} changed while the child was written; the child at {out} must not be used")
    report["child"] = {"path": str(out), "model_id": child_id, "file_sha256": file_sha256(out),
                       "parent_model_id": art.model_id, "update_kind": UPDATE_KIND,
                       "calibration_version": calibration_version(calibration),
                       "issued_calibration_version": issued_calibration_version(calibration),
                       "available_from": scope["available_from"]}
    return report


__all__ = ["recalibrate_from_ledger", "issued_calibration_version", "independent_blocks", "FeedbackError",
           "FEEDBACK_SCHEMA", "UPDATE_KIND", "RECALIBRATED", "PARENT_KEPT", "UPDATED", "SHRUNK", "KEPT"]


# --- online coverage feedback (opt-in; does not change recalibrate_from_ledger or any artifact) ----------------------
ONLINE_METHODS = ("online_pid", "agaci", "pit_transport", "multiqt")


def online_coverage_feedback(pit, asof, label_available, *, now, method: str = "online_pid",
                             target: float = 0.8, **kw) -> dict:
    """Run an online calibrator (online_calibration.py) over the matured PITs of a ledger cell at the cut ``now``.

    Only rows with ``label_available <= now`` enter, in publication order. Returns the state a serving loop applies to
    the NEXT forecast: ``level`` (central level to request for nominal ``target``) for online_pid / agaci, or the
    transport ``knots`` for pit_transport. Nothing is written; the parent artifact stays the reference."""
    from . import online_calibration as OC
    if method not in ONLINE_METHODS:
        raise FeedbackError(f"online method must be one of {ONLINE_METHODS}, got {method!r}")
    pit, la = np.asarray(pit, dtype=np.float64), np.asarray(label_available)
    if isinstance(now, (bool, np.bool_)):
        raise FeedbackError("now must be a timestamp")
    now = _to_ns(now, "now") if not isinstance(now, (int, np.integer)) else int(now)
    if pit.ndim != 1 or pit.shape != la.shape:
        raise FeedbackError("pit, asof and label_available must be aligned vectors")
    try:
        m = OC._matured(asof, label_available, now)
    except ValueError as exc:
        raise FeedbackError(str(exc)) from exc
    u = pit[m][np.argsort(la[m], kind="stable")]
    if method == "pit_transport":
        tr = OC.OnlinePITTransport(**kw)
        tr.update(u)
        x, y = tr.knots()
        return {"method": method, "n": int(u.size), "knots_u": x.tolist(), "knots_f": y.tolist(),
                "level_for_target": float(tr.quantile_level(0.5 + target / 2) - tr.quantile_level(0.5 - target / 2))}
    if method == "multiqt":
        targets = tuple(sorted({float(target), *kw.pop("targets", (0.5, 0.8, 0.95))}))
        mq = OC.MultiQTCalibrator(targets=targets, **kw)
        mq.update(u)
        return {"method": method, "n": int(u.size), "target": float(target), "level": mq.level(target),
                "levels": dict(zip(targets, mq.levels().tolist()))}
    cal = (OC.ConformalPIDCalibrator if method == "online_pid" else OC.AgACICalibrator)(target=target, **kw)
    cal.update(u)
    return {"method": method, "n": int(u.size), "target": float(target), "level": cal.level()}
