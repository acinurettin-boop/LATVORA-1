"""Prediction API, first implementation: ``predict`` for neural artifacts and seed ensembles.

    predict(artifacts, store, targets, context, *, asof, queries, device, history_bars=None, ...) -> list[Prediction]

One ``Prediction`` per (target, query), in request order.  Every number comes from the single calibrated log-return Gaussian
mixture of the canonical ``Forecast`` (``rmf.forecast``); rows whose status is not ``OK`` carry identity / time / status only.
The mixture is produced by the SAME code path as ``evaluate.write_records`` (``build_batch`` -> ``_member_predict`` ->
``apply_calibration`` -> ``effective_scale`` -> equal-weight member union), so API and evaluation agree by construction
(test: ``test_api::test_predict_equals_evaluate_records``).

Information rule: only bars with ``available_at <= asof`` are ever loaded (a store directory is read through a parquet
filter at ``asof``; an in-memory ``Store`` is prepared and physically truncated).  ``predict`` is the ``live_predict`` mode
of the section 11 authority matrix: it reads the history known at ``asof`` (also beyond a training seal), never an outcome
after ``asof``, and scores nothing.

Status order (section 14): UNKNOWN_TARGET -> UNSUPPORTED_QUERY -> UNSUPPORTED_CLOCK -> UNSUPPORTED_SCOPE -> STALE_DATA ->
TARGET_NOT_CURRENT -> INSUFFICIENT_HISTORY -> NO_CONTEXT_UNSUPPORTED -> OK.

Deviations from the section 14 text, each explicit (to be closed with the remaining S1 work):
* no session-calendar table exists yet, so "the target is current" cannot use ``expected_last_close``.  The freshness limit
  of a stream is ``max_age_bars * bar_seconds`` PLUS the largest gap between consecutive bar closes that the stream itself
  showed in its last ``history_bars`` visible bars beyond one bar (weekends / holidays are learned from the stream's own
  past; a 24x7 stream gets no slack).  Causal and venue-free; such rows carry the ``CALENDAR_UNKNOWN`` warning unless the
  stream never showed a gap.
* the "artifact is promoted" precondition of ``live_predict`` is enforced only on request
  (``predict(registry=..., require_promoted=True)``: ``ARTIFACT_NOT_PROMOTED``); every
  OK row carries ``UNVALIDATED_COMBINATION`` while the artifact's ``scope.validated`` list does not contain the combination
  (it is empty for every artifact trained so far).
* ``forecast_id`` is the pilot formula of ``evaluate.write_records`` (model, target, asof, d, h), unchanged; the identity
  of the information a forecast used is the separate ``Forecast.forecast_key`` ("Forecast key" below).
* family A (ridge reference) artifacts are refused: the API serves the product family only.

History-free artifacts (``scope.history_free = true`` with ``scope.min_history_bars``; written by the trainer for pooled-head
networks, ``net.head_shape="pooled"``, which encode no target window -- ``trainer.pooled_min_history_bars``): any requested
``history_bars >= min_history_bars`` is in scope (below it: ``UNSUPPORTED_SCOPE``, reason ``history_bars``), and the
``INSUFFICIENT_HISTORY`` rule is "fewer than ``min_history_bars`` visible target bars, or bar ``k`` not observable" instead of
the window rule of ``data.min_observed``.  The batch is the trained one whatever ``history_bars`` is, so the numbers equal
those of the trained window; ``history_bars`` still sets the freshness slack window as for every artifact.  A row whose
history (the requested ``history_bars`` or the target's visible bars, whichever is smaller) is shorter than the trained window
carries ``SHORT_HISTORY`` (outside the canonical ``Forecast`` list, like ``CALENDAR_UNKNOWN``).  Every other artifact (an
encoder network, or an artifact written before these fields existed) keeps the rules above exactly.

Schema-v2 artifacts (``artifact.schema="v2"``): the category codes of the batch are produced by
mapping category VALUES through the artifact's own vocabulary (``evaluate.bind_artifact_vocab``; unknown value -> 0), so a
store with other category lists gives an existing target the same codes; the freshness limits are the artifact's
``predict_limits`` (no defaults file is read).  A v1 artifact keeps the store's codes and the defaults file, as before.

Range scope (``forecast.scope_mode``): ``"grid"`` (default, and the only mode of a v1 artifact) serves
exactly the evaluation grid ``scope.supported[].dh``.  ``"range"`` (a v2 artifact trained with the key, or the ``scope_mode``
argument) also serves every integer ``(d, h)`` with ``d`` in the trained delays and ``h_min <= h <= h_max``
(``scope.dh_range``); a cell off the evaluation grid always carries ``UNVALIDATED_COMBINATION``; a cell outside the range is
``UNSUPPORTED_SCOPE`` (reason ``dh``) as before, and ``supported_ref`` then names the range too.  An off-grid cell needs a
calibration defined between its knots (``none`` / ``sigma_scale``: log-linear in ``h``, nearest knot outside); with
``stack_loglinear`` (exact knots only) such a cell stays ``UNSUPPORTED_SCOPE``.

REL artifacts (``net.rel="xs"``; written by ``rmf.relational``): the batch
carries ``xs_stat`` / ``xs_n`` -- the same-market leave-one-out statistics of the request's CONTEXT streams at ``asof``
(``sampler.build_batch`` with the artifact's ``configs["data"]``; the market groups through the artifact's vocabulary for a
v2 artifact) -- and ``n_context_pooled`` is ``xs_n``, the number of valid same-market peers.  With ``context=[]``, fewer
than ``net.rel_min_peers`` peers, an UNKNOWN market or a market whose loading is zero the forecast is bit-equal to the SELF
parent's; the row carries ``NO_CONTEXT`` whenever the relational term is absent for want of peers (``context=[]`` or
``xs_n < net.rel_min_peers``).  ``train_relational`` below is the facade of the stage that writes such an artifact.

Ladder sources (``feature.ladder``): an artifact trained with finer stores
bound by role names them in ``scope.requires`` (``{"role": "ladder", "bar_seconds": f, "optional": true}``).  ``predict(...,
sources={f: Store | store directory})`` binds them for the request: a directory is loaded cut at ``asof`` like the target store;
an in-memory ``Store`` is read through the ladder's as-of rule (bar k reads fine bars with ``available <= available_k`` only).
Only the bar sizes the artifact requires are opened; any other entry of ``sources`` is ignored.  A required source that is not
bound is MISSING: the ladder columns are then the no-source rows (own-stream rungs, presence 0 -- the state every training row
had before the fine data began), the rows stay ``OK`` and carry ``SOURCE_MISSING`` (outside the canonical ``Forecast`` list, like
``CALENDAR_UNKNOWN``).  The feature-hash check covers the feature config and the versions of the sources actually bound.

Scale: the cost of a request is linear in the number of targets.
* The targets that reach the model are served in batches of ``target_chunk`` (argument; None = ``budget.target_chunk`` of
  the defaults file, 256).  Each row depends on its own target and selected context. The default FP32 path can round
  differently across chunk sizes; tests check bit equality across chunks using ``stable_cpu=True``. A request of at
  most ``target_chunk`` targets is served in one batch. Every batch array is bounded by the chunk (the sampler gathers
  the targets' category codes per row; the earlier ``[targets, targets, 5]`` grid is gone on both sides).
* The derived numbers of all OK rows of a batch are computed at once (``numbers_rows``: the closed forms of ``rmf.dist`` on
  ``[rows, K]`` arrays and one vectorised bisection for the three quantiles, ``quantile_rows``).  The scalar per-row
  ``_numbers`` is kept as the reference; both use the same floating-point operations per row and give the same bits (test).
* What does not depend on the target is computed once per query (query checks, scope, validation flag), what does not
  depend on the query once per target (freshness, history, warnings); ``Forecast.validate`` is checked for all rows of a
  batch at once.

Warm state (``state=``; F11; ``rmf.state``): ``predict(members, None, targets, context, asof=...,
state=FeatureState)`` reads the features from the last rows of an incremental ``FeatureState`` instead of a ``prepare`` pass
over the store.  The state is advanced to the as-of or beyond it: an as-of before ``state.head_ns`` is served from the
state's rows available at the as-of (``FeatureState.snapshot`` / ``rewind``: as far back as the tail reaches, else
refused), and the request needs at least the rows it reads (``state_bars_needed``: the artifact's windows and
``history_bars``; else refused). One-bar flat-return calibration additionally needs the last 129 target bars strictly
before ``asof``, or the whole available preceding history when shorter.
Only the streams of the request are touched (the targets; plus the context streams unless the artifact is SELF or the
context is ``[]``).  The rows equal the cold path's bit for bit for every artifact that reads no prefix-sum array -- the
release path (pooled head): identity, statuses, warnings, mixture and numbers (test; ``data_version`` is the state's:
the store's own when the state was built from that store and not appended to, else the chained digest of what it has
seen).  Stream length rules (``min_history_bars``, ``SHORT_HISTORY``) use the state's bar counts, the L29 horizon factor
the state's slot levels (``FeatureState.slot_log_g``), the staleness rule the state's head -- each at the as-of
(``n_bars(sid, asof)``, ``slot_log_g(..., asof=)``, ``head_at(asof)``).  A REL artifact reads its peers' last rows from
the same snapshot (test: ``test_state_serving``, also after appends and save / load).  ``sources`` are part of the
state (bound in ``FeatureState.from_store`` / ``append``); a required ladder source the state does not hold gives
``SOURCE_MISSING`` as on the cold path.

Cold path (data scale).  A history-free artifact (pooled head) reads the last rows of every stream only, so a request
with a ``store`` (and neither ``prepared`` nor ``state``) runs the feature recursions through a ``FeatureState`` that
keeps a tail of the rows the request reads (``FeatureState.from_store`` in blocks of ``COLD_BLOCK_ROWS`` bars; an in-memory
``Store`` is cut at the as-of first, by prefix views): memory O(one block) on top of the store instead of every prepared
row of the store plus the copy of its truncation plus the sampler's flat copy.  The rows are those of the prepare path, every field (``data_version`` = the store's, as there;
tests: ``test_scale_data``); an encoder artifact, and a store with bar revisions, keep the prepare path.  A ``prepared``
argument that holds nothing after the as-of is no longer copied by the truncation (``_prepared_upto``).

Two more warnings.  ``SCALE_CLAMPED`` (outside the canonical ``Forecast`` list, like ``SOURCE_MISSING``):
the scale term ``f_sigma`` of the row sits at ``+-net.sigma_term_clip`` in at least one member (``scale_mult =
exp(clip(f_sigma))``; ``|log scale_mult| >= clip - 1e-6``), i.e. the model wanted a larger correction of the sqrt(h)
scale than its safety rail admits; the row stays ``OK``.  ``CONTEXT_TRUNCATED`` (canonical): the sampler's batch carries
``ctx_truncated`` for the row (``data.context_max`` cut its context universe); without that key in the batch the warning
never appears.

Multi-resolution pool (``predict_pool``): several groups (each a seed ensemble at
its own bar size, with its own store) answer a nominal query in seconds at the same as-of.  The eligible group mixtures are
combined as an equal-weight union (rule ``equal_weight_union_v1``; no fitted weight). Mixed bar sizes carry unverified
event alignment: each member counts its own future bars. Each group
runs the unchanged ``predict`` above (its own scope, as-of, freshness and status rules); ``predict`` itself is not modified.
A group may carry its own horizon routing range (``predict_pool``): outside it the group is not asked (``skip =
"routing"``), which is how ``rmf.bundle.predict_bundle`` serves every member with ONE pool call.  ``predict_pool(...,
state={bar_seconds: FeatureState})`` serves a group from the warm state of its resolution instead of its store (the
group's store is then None), with the rows of the store path (test: ``test_state_serving``).

Forecast key (1.1; ``rmf.forecast_key``, schema ``latvora-forecast-key/v1``).  Every OK row carries
``Forecast.forecast_key`` = the identity of what shaped its distribution: the full member model ids, the label / scope /
feature-config / calibration versions, the context contract and the as-of (once per request); the target stream, its
as-of metadata record and the content digests of its visible bars and of the bound finer bars its last bar can read
(once per target; ``FeatureState.stream_identity`` on the warm and cold paths, :func:`store_identity` on the prepare
path -- the same numbers for the same bars); the realised context (none for SELF / ``context=[]``; the ``rmf.xs`` peer set
and the valid context columns the network reads, including their as-of category codes when used); and the cell
``d, h`` in clear.  NOT in the key: the confidence level and the threshold (views of the same distribution),
``issued_at``, ``history_bars`` /
``limits`` / ``scope_mode`` (they change statuses and warnings, not the mixture).  A ``prepared=`` request and every non-OK
row carry None.  A pooled row with several contributors: ``pool_key`` over the contributing member keys (one contributor:
that member's key); a bundle row: ``pool_key("bundle", bundle_id, ...)``.  Cost: see ``rmf/scripts/bench_infer.py``.
"""
from __future__ import annotations

import copy
import math
import os
import sys
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy import special as _sp

from . import dist as D
from . import forecast_key as FK
from ._timestamps import elapsed_ns
from .artifact import KIND_NET
from .calibration import (CONFORMAL, STACK, CalibratedMixture, apply_calibration, calibration_version, mixture_log_std, select_calibration,
                          stack_feature_matrix)
from .config import ConfigError, iso_to_ns, load_defaults
from .device import resolve_device
from .evaluate import ensemble_provenance
from .evaluate import (EvaluationError, Member, _check_compatible, _ctx_hash, _member_predict, bind_artifact_vocab,
                       ensemble_model_id, ladder_requires, load_member, member_order_key, members_batch_need, missing_ladder_sources)
from .features import (FeatureConfig, Prepared, PreparedStream, load_rv_store, prepare, prepared_feature_hash,
                       slot_season_log_g_at_bar, source_stores)
from .forecast import (CLOCK_TARGET_BARS, POOL_EVENT_ALIGNMENT_UNVERIFIED, STATUS_CODES, STATUS_OK, WEIGHT_SUM_TOL,
                       Forecast, check_mixture, return_start_text, short_hash)
from .forecast_distribution import PITPool, pool_for_forecast
from .ids import InstrumentMeta, split_stream_id, stream_id
from .models.net import effective_scale
from .sampler import SLOT_KEY, DataConfig, PanelSpec, build_batch
from .state import FeatureState, StateError
from .store import Store
from .trainer import (CONTEXT_CONTRACT_PREFIX, SCALE_CLAMP_TOL, batch_to_torch, load_store_cut, protocol_scale,  # noqa: F401
                      scale_saturated, truncate_prepared)                       # (SCALE_CLAMP_TOL is re-exported)

EVENT_TERMINAL = "terminal"
ISSUED_LIVE, ISSUED_RETRO = "live", "retrospective"
CALENDAR_UNKNOWN = "CALENDAR_UNKNOWN"          # section 14 freshness rule without a calendar table (see module docstring)
SHORT_HISTORY = "SHORT_HISTORY"                # history-free artifact served with less history than its trained window
SOURCE_MISSING = "SOURCE_MISSING"              # a ladder source the artifact was trained with is not bound (no-source rows)
SCALE_CLAMPED = "SCALE_CLAMPED"                # the scale term f_sigma of the row sits at +-net.sigma_term_clip
CONTEXT_TRUNCATED = "CONTEXT_TRUNCATED"        # canonical warning: the sampler cut the context universe (data.context_max)
PIT_MAP_IDENTITY = "PIT_MAP_IDENTITY"           # configured Conformal map kept the base CDF for this cell
CONTEXT_TRUNCATED_KEY = "ctx_truncated"        # bool[B] batch key of the sampler, present only with data.context_max > 0
CONTEXT_COLS_KEY = "ctx_cols"                  # i32[B, M] batch key: the context column of each slot (-1 = empty), same case
SCOPE_REASONS = ("bar_seconds", "history_bars", "dh", "context_contract", "clock")
SCOPE_GRID, SCOPE_RANGE = "grid", "range"      # forecast.scope_mode (range scope)
SCOPE_MODES = (SCOPE_GRID, SCOPE_RANGE)
RANGE_CALIBRATIONS = ("none", "sigma_scale")   # calibrations defined for every (d, h) of the range (not only at knots)
COLD_BLOCK_ROWS = 262_144                      # cold path: bars per block of the FeatureState pass (a memory bound only)


def forecast_id(model_id: str, data_version: str, target_stream: str, asof_ns: int, d: int, h: int) -> str:
    """The id ``evaluate.write_records`` gives the same row (``data_version`` is not part of the pilot id), so an API
    forecast and its evaluation record carry one identity.  It does NOT identify the information the forecast used: that
    is ``Forecast.forecast_key`` (``rmf.forecast_key``; module docstring "Forecast key")."""
    return f"{model_id[:12]}:{target_stream}:{int(asof_ns)}:{int(d)}:{int(h)}"


def _fine_index(src: Mapping, rv_store) -> dict:
    """``{instrument prefix: [(tag, bar_seconds, stream id, Store)]}``: the finer streams a target of that instrument can
    read (``feature.rv_store`` and the bound L35 sources; the binding rules of ``rmf.state``)."""
    out: dict = {}
    if rv_store is not None:
        for fsid in rv_store.streams:
            bar = float(rv_store.bar_seconds(fsid))
            out.setdefault(split_stream_id(fsid)[0], []).append((FK.rv_tag(bar), bar, fsid, rv_store, None))
    for f in sorted(src):
        st = src[f]
        for fsid in st.streams:
            if abs(float(st.bar_seconds(fsid)) - float(f)) <= 1e-9:
                out.setdefault(split_stream_id(fsid)[0], []).append((FK.ladder_tag(float(st.bar_seconds(fsid))), float(f),
                                                                     fsid, st, float(f)))
    return out


def store_identity(store: Store, sid: str, asof_ns: int, fine: Mapping) -> tuple:
    """The forecast-key identity ``(m, digest, finer digest)`` of a stream from a ``Store`` (the store path; equal to
    ``FeatureState.stream_identity`` for the same bars -- tests).  ``fine``: :func:`_fine_index` of the finer stores."""
    sd = store.data(sid)
    m, dig, ct_k, av_k = FK.bars_digest(sd, asof_ns)
    src = FK.ZERO.copy()
    if m:
        bar = float(sd.bar_seconds)
        inst = split_stream_id(sid)[0]
        for tag, fb, fsid, fst, lad in fine.get(inst, []):
            fsd = fst.data(fsid)
            if not fb < bar or (lad is not None and fsd.instrument_id != sd.instrument_id):
                continue
            src = FK.hadd(src, FK.fine_digest(fsd, tag, ct_k, av_k))
    return m, dig, src


class ApiError(ValueError):
    """A malformed request (not a per-row status): bad argument types, incompatible artifacts, unknown device."""
    code = "LATVORA_PREDICTION_INVALID"


class ArtifactNotPromoted(ApiError):
    """``predict(require_promoted=True)``: a member is not a current champion of the given registry."""
    code = "ARTIFACT_NOT_PROMOTED"


def _require_promoted(registry, members) -> None:
    from .registry import Registry
    if registry is None:
        raise ApiError("require_promoted=True needs registry= (a Registry or its directory)")
    from .registry import RegistryError
    reg = registry if isinstance(registry, Registry) else Registry(registry)
    bad = []
    for m in members:
        mid = m.art.model_id
        e = reg.entry(mid)
        try:
            # the champion of the entry's OWN (variant, slot), with its file re-hashed (SHA-256: changed on disk = refused)
            cur = None if e is None else reg.current(e["variant"], e["slot"], verify=True)
        except RegistryError as exc:
            bad.append(f"{mid} ({exc})")
            continue
        if cur is None or cur["id"] != mid:
            bad.append(mid)
    if bad:
        raise ArtifactNotPromoted(f"ARTIFACT_NOT_PROMOTED: {bad} are not the current champions of their registry slots")


class _PredictionTimestampError(ApiError, ConfigError):
    """Preserve ConfigError handling for ISO parsing at the prediction boundary."""


@dataclass(frozen=True)
class Query:
    d: int
    h: int
    threshold_bps: float | None = None      # P(exp(r) - 1 > threshold) at the END of the horizon (not a touch event)
    event: str = EVENT_TERMINAL
    confidence: float = 0.8                  # nominal coverage of the central interval
    clock: str = CLOCK_TARGET_BARS


@dataclass
class Prediction:
    forecast: Forecast
    issued_mode: str
    numbers: dict | None = None             # only for status OK
    reason: str | None = None               # UNSUPPORTED_SCOPE: one of SCOPE_REASONS
    supported_ref: list | None = None       # UNSUPPORTED_SCOPE: the artifact's supported entries
    extra_warnings: list = field(default_factory=list)   # codes outside the canonical Forecast list (CALENDAR_UNKNOWN)
    # internal as-of metadata for cross-resolution alignment; a keyword field so dataclasses.replace() keeps it
    _target_meta: InstrumentMeta | None = field(default=None, repr=False, compare=False, kw_only=True)
    _flat_rate: float | None = field(default=None, repr=False, compare=False, kw_only=True)

    _learned_direction: tuple[float, float, float] | None = field(default=None, repr=False, compare=False, kw_only=True)

    @property
    def learned_direction_probabilities(self) -> dict | None:
        """Independent close-sign classifier. Not a decomposition of the continuous forecast CDF."""
        if self._learned_direction is None or self.status != STATUS_OK or self.numbers is None:
            return None
        down, flat, up = self._learned_direction
        return {"p_up": up, "p_flat": flat, "p_strict_down": down}

    @property
    def learned_up_given_move(self) -> float | None:
        """Conditional up probability after pooling the three class masses.

        Exclude ties from both sides. A missing classifier or zero movement
        probability leaves this quantity undefined.
        """
        p = self.learned_direction_probabilities
        if p is None:
            return None
        move = p["p_up"] + p["p_strict_down"]
        return p["p_up"] / move if move > 0. else None

    @property
    def direction_probabilities(self) -> dict | None:
        """Supplementary one-bar sign estimates for a local flat-close PIT model.

        The legacy binary complement p_down includes unchanged closes. Estimate
        ties from the same strictly earlier closes used at issue, without
        changing the continuous law, the forecast ID or its binary contract.
        No estimate on unsupported queries or without valid past returns.
        """
        if self._flat_rate is None or self.numbers is None or self.status != STATUS_OK:
            return None
        nonpositive = self.numbers["p_down"]
        flat = min(self._flat_rate, nonpositive)
        return {"p_up": self.numbers["p_up"], "p_flat": flat, "p_strict_down": nonpositive - flat}

    def hurdle_law(self, p_zero: float | None = None):
        """Opt-in exact-zero hurdle view of this forecast (``core_research.HurdleSignLaw``, law_version
        ``hurdle_sign_v1``): P(Y = 0) = ``p_zero``, the moving mass split by the continuous law's own sign
        probabilities, the magnitudes from its sign-conditional parts. ``p_zero`` must be a causal exact-zero rate of
        the same (target, d, h) outcomes matured before the issue (``core_research.causal_zero_rate``); without it the
        artifact's one-bar tie rate is used for (d, h) = (0, 1), else None. The canonical continuous forecast, its
        numbers and its id are unchanged (evidence: better CRPS / Brier3 / binned NLL / PIT at 1m and 5m,
        6/6 bar-seeds; a candidate, not a default)."""
        if self.status != STATUS_OK or self.numbers is None:
            return None
        if p_zero is None:
            p_zero = self._flat_rate
        if p_zero is None:
            return None
        p0 = float(p_zero)
        if not (math.isfinite(p0) and 0.0 <= p0 < 1.0):
            raise ValueError("p_zero must be a finite rate in [0, 1)")
        from .core_research import HurdleSignLaw
        pool = pool_for_forecast(self.forecast)
        g0 = float(np.clip(pool.cdf(np.zeros(1))[0], 0.0, 1.0))
        return HurdleSignLaw(pool, [1.0 - p0], [1.0 - g0])

    def dic_law(self, q_up, p_zero: float | None = None, edges=None):
        """Opt-in DIC-R3 view (``direction_intelligence.FoldedSignTransport``, law_version
        ``folded_sign_transport_v1``): the continuous forecast's sign mass is moved inside magnitude bands to the
        supplied move-conditional up-share(s) ``q_up`` (one value, or one per band of ``edges``), keeping the moving
        |R| law exactly; ``q_up=None`` gives the parent's own shares.  ``p_zero`` as in ``hurdle_law``: an unknown zero
        rate (none given, none in the artifact) returns None - "unknown" is never read as 0.  The law carries its own
        ``law_id`` (``dic_law_id``); the canonical forecast, its numbers and its id are unchanged."""
        if self.status != STATUS_OK or self.numbers is None:
            return None
        if p_zero is None:
            p_zero = self._flat_rate
        if p_zero is None:
            return None
        from .direction_intelligence import FoldedSignTransport, dic_law_id
        q = None if q_up is None else np.atleast_1d(np.asarray(q_up, dtype=np.float64))[None, :]   # None: parent shares
        law = FoldedSignTransport(pool_for_forecast(self.forecast), q, [float(p_zero)], edges)
        law.law_id = dic_law_id(self.forecast.forecast_id, {"mode": "law", "bands": int(law.K)}, law.q_band, law.p0,
                                edges, levels=law.levels)
        return law

    def hurdle_probabilities(self, p_zero: float | None = None) -> dict | None:
        """(p_up, p_zero, p_strict_down) of ``hurdle_law``; they sum to one."""
        law = self.hurdle_law(p_zero)
        if law is None:
            return None
        down, zero, up = (float(v[0]) for v in law.probabilities())
        return {"p_up": up, "p_zero": zero, "p_strict_down": down, "law_version": "hurdle_sign_v1"}

    @property
    def status(self) -> str:
        return self.forecast.status

    @property
    def warnings(self) -> list:
        return list(self.forecast.warnings) + list(self.extra_warnings)

    def to_dict(self, include_distribution: bool = False, *, include_direction: bool = False,
                include_learned_direction: bool = False) -> dict:
        f = self.forecast
        out = {
            "forecast_id": f.forecast_id, "forecast_key": f.forecast_key, "model_id": f.model_id,
            "data_version": f.data_version,
            "target_stream": f.target_stream, "asof": _iso(f.asof), "issued_at": _iso(f.issued_at),
            "issued_mode": self.issued_mode, "last_target_event_time": _bar_time(f.last_target_event_time, f.status),
            "reference_price": f.reference_price if f.status == STATUS_OK else None,
            "reference_time": _bar_time(f.reference_time, f.status), "currency": f.currency, "return_start": f.return_start,
            "d": f.d, "h": f.h, "horizon_nominal_seconds": f.horizon_nominal_seconds, "clock": f.clock, "status": f.status,
            "n_context_pooled": f.n_context_pooled, "n_context_attended": f.n_context_attended,
            "selection_method": f.selection_method, "selection_hash": f.selection_hash,
            "context_contract": f.context_contract, "warnings": self.warnings,
        }
        if self.reason is not None:
            out["reason"] = self.reason
            out["supported_ref"] = self.supported_ref
        nums = self.numbers if f.status == STATUS_OK else None
        for k in ("expected_return_pct", "expected_return_bps", "median_return_bps", "p_up", "p_down", "p_above_threshold",
                  "threshold_bps", "interval", "return_std_bps"):
            out[k] = None if nums is None else nums.get(k)
        for k in ("serving", "sqf_quantiles"):            # opt-in outputs: kept when present (predict(serving=...), SQF)
            if nums is not None and k in nums:
                out[k] = nums[k]
        if include_learned_direction:
            out["learned_direction_probabilities"] = self.learned_direction_probabilities
        if include_direction:
            out["direction_probabilities"] = self.direction_probabilities
        if include_distribution and f.status == STATUS_OK:
            out["distribution"] = f.distribution_dict()
        return out


# --------------------------------------------------------------------------------------------------------------------
def _iso(ns: int | None) -> str | None:
    if ns is None:
        return None
    s, frac = divmod(int(ns), 1_000_000_000)
    if s < 0:
        base = (datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=s)).strftime("%Y-%m-%dT%H:%M:%S")
    else:
        base = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(s))
    return f"{base}.{frac:09d}+00:00" if frac else f"{base}+00:00"


def _bar_time(ns: int, status: str) -> str | None:
    """An unknown target uses -1 in place of a bar time."""
    return None if status == "UNKNOWN_TARGET" and ns == -1 else _iso(ns)


def _to_ns(x) -> int:
    if isinstance(x, str):
        try:
            return iso_to_ns(x)
        except ConfigError as exc:
            raise _PredictionTimestampError(str(exc)) from exc
    if isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)):
        ns = int(x)
        if -(1 << 63) < ns < (1 << 63) - 1:      # the data cuts use asof + 1, which must stay an int64
            return ns
        raise ApiError("asof / issued_at is outside valid int64 UTC nanoseconds")
    raise ApiError(f"asof / issued_at must be a tz-aware ISO-8601 string or int64 UTC ns, got {type(x).__name__}")


def _as_query(q) -> Query:
    if isinstance(q, Query):
        return q
    if isinstance(q, Mapping):
        unknown = set(q) - set(Query.__dataclass_fields__)
        if unknown:
            raise ApiError(f"unknown query fields {sorted(unknown, key=str)}")
        if "d" not in q or "h" not in q:
            raise ApiError("a query requires d and h")
        return Query(**q)
    raise ApiError("a query is a rmf.api.Query or a mapping with d, h [, threshold_bps, event, confidence, clock]")


def _query_problem(q: Query) -> str | None:
    """None if the query is well formed, else the status code (UNSUPPORTED_QUERY before UNSUPPORTED_CLOCK)."""
    def is_int(v):
        return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
    ok = is_int(q.d) and is_int(q.h) and q.d >= 0 and q.h >= 1 and q.event == EVENT_TERMINAL
    # _is_num: finite int/float (NumPy scalars included), not bool, and no OverflowError for a huge int
    ok = ok and _is_num(q.confidence) and 0.0 < float(q.confidence) < 1.0
    if q.threshold_bps is not None:
        ok = ok and _is_num(q.threshold_bps) and -1e4 < float(q.threshold_bps) <= sys.float_info.max
    if not ok:
        return "UNSUPPORTED_QUERY"
    if q.clock != CLOCK_TARGET_BARS:
        return "UNSUPPORTED_CLOCK"
    return None


def contract_bar_seconds(contract: str) -> set[float]:
    """Bar sizes of a ``ctx-v1:<bar_seconds,...>;pair=...`` context contract."""
    if not contract.startswith(CONTEXT_CONTRACT_PREFIX + ":"):
        raise ApiError(f"unknown context contract {contract!r}")
    body = contract[len(CONTEXT_CONTRACT_PREFIX) + 1:].split(";", 1)[0]
    return {float(x) for x in body.split(",") if x}


def _dcfg_of(art) -> DataConfig:
    d = art.configs["data"]
    return DataConfig(**{**d, "eval_dh": tuple(tuple(x) for x in d["eval_dh"]), "delays": tuple(d["delays"]),
                         "placebo_match_keys": tuple(d["placebo_match_keys"])})


from .calendars import expected_last_close  # noqa: E402  (section 14 session calendars)


def _freshness_slack_ns(meta, sid: str, close_time: np.ndarray, k: int, history_bars: int, bar_ns: int,
                        asof_ns: int) -> tuple[int, bool]:
    """``(slack, calendar_known)``: a known session calendar's ``asof - expected_last_close``, else the stream-gap
    slack of :func:`_gap_slack_ns` (the CALENDAR_UNKNOWN rule)."""
    rec = meta.as_of(split_stream_id(sid)[0] if "@" in sid else sid, asof_ns) if meta is not None else None
    expected = expected_last_close(getattr(rec, "calendar_id", None), bar_ns / 1e9, asof_ns)
    if expected is None:
        return _gap_slack_ns(close_time, k, history_bars, bar_ns), False
    return max(0, int(asof_ns) - int(expected)), True


def _gap_slack_ns(close_time: np.ndarray, k: int, history_bars: int, bar_ns: int) -> int:
    """Largest close-to-close gap beyond one bar in the last ``history_bars`` bars ending at ``k`` (0 for a 24x7 stream)."""
    lo = max(k - int(history_bars), 0)
    if k - lo < 1:
        return 0
    spans = elapsed_ns(close_time[lo + 1:k + 1], close_time[lo:k])
    return max(int(spans.max()) - bar_ns, 0)


def _numbers(lw: np.ndarray, loc: np.ndarray, scl: np.ndarray, q: Query) -> dict:
    """Derived quantities of ONE log-return mixture (1-D arrays of K components); closed forms of ``rmf.dist``."""
    a = (lw[None, :], loc[None, :], scl[None, :])
    er = float(D.gmm_arith_mean_np(*a)[0])
    lo_p, hi_p = (1.0 - float(q.confidence)) / 2.0, 1.0 - (1.0 - float(q.confidence)) / 2.0
    qs = [float(np.asarray(D.gmm_quantile_np(*a, p)).reshape(-1)[0]) for p in (lo_p, 0.5)]
    if hi_p >= _UPPER_TAIL_SWITCH:
        upper = -D.gmm_quantile_np(a[0], -a[1], a[2], lo_p)
    else:
        upper = D.gmm_quantile_np(*a, hi_p)
    qs.append(float(np.asarray(upper).reshape(-1)[0]))
    p_up = float(np.asarray(D.gmm_prob_above_np(*a, np.zeros(1))).reshape(-1)[0])
    p_down = float(D.gmm_cdf_np(*a, np.zeros(1))[0]) if p_up >= _UPPER_TAIL_SWITCH else 1.0 - p_up
    expm1 = D._return_math.get().expm1           # the same function numbers_dicts uses
    out = {"expected_return_pct": 100.0 * er, "expected_return_bps": 1e4 * er, "median_return_bps": 1e4 * float(expm1(qs[1])),
           "p_up": p_up, "p_down": p_down, "p_above_threshold": None, "threshold_bps": q.threshold_bps,
           "interval": {"confidence": float(q.confidence), "lower_bps": 1e4 * float(expm1(qs[0])),
                        "upper_bps": 1e4 * float(expm1(qs[2]))},
           "return_std_bps": float(_plain_std_bps(*a, D.gmm_arith_var_np(*a))[0])}
    if q.threshold_bps is not None:
        x = np.full(1, np.log1p(float(q.threshold_bps) / 1e4))
        out["p_above_threshold"] = float(np.asarray(D.gmm_prob_above_np(*a, x)).reshape(-1)[0])
    return out


def quantile_rows(lw: np.ndarray, mu: np.ndarray, sigma: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Quantiles of N mixtures at per-row levels: ``lw / mu / sigma [N, K]`` (``lw`` = log weights, any normalisation),
    ``p [N, P]`` in (0, 1) -> ``[N, P]``.  The bisection of ``dist.gmm_quantile_np`` with the same bracket and the same
    floating-point operations per (row, level), so a row equals ``gmm_quantile_np`` of that row alone bit for bit.  A
    step that leaves the bracket of a (row, level) unchanged would be repeated exactly by every further step (the step is
    a function of that bracket alone), so that element is finished: the loop goes on with the elements that still move
    and stops when none does. Brackets left open after arithmetic bisection use float-rank refinement.

    The CDF expression ``sum_k (w_k * 0.5) * erfc(-(mid - mu_k) / (sigma_k * sqrt 2))`` is evaluated in place on one
    buffer as ``erfc((mu_k - mid) / (sigma_k * sqrt 2))`` times ``w_k * 0.5``: ``mu - mid`` is exactly ``-(mid - mu)``
    (IEEE subtraction is sign-symmetric; a signed zero changes nothing, ``erfc(-0) = erfc(+0)``) and the product is the
    same product of the same two numbers, so the bits are those of ``gmm_quantile_np`` (test: ``test_api_scale``)."""
    lw, mu, sigma = (np.ascontiguousarray(a, dtype=np.float64) for a in (lw, mu, sigma))
    pa = np.ascontiguousarray(p, dtype=np.float64)
    if (lw.ndim != 2 or mu.shape != lw.shape or sigma.shape != lw.shape or pa.ndim != 2
            or pa.shape[0] != lw.shape[0]):
        raise ValueError("quantile_rows takes matching [N, K] mixtures and [N, P] levels")
    if not ((pa > 0) & (pa < 1)).all():
        raise ValueError("quantile levels must lie strictly inside (0, 1)")
    extreme = ((pa < D.QUANTILE_LOG_TAIL) | (pa >= D.QUANTILE_UPPER_TAIL)).any()
    active = lw != -np.inf
    # A subnormal width loses bits in sigma * sqrt2; the level solver uses the tail-accurate CDF there.
    subnormal = ((sigma > 0.) & (sigma < D._FLOAT64_TINY)).any()
    if extreme or subnormal or not active.all() or D._wide_quantile_geometry_np(mu, sigma):
        return D._gmm_quantile_levels_np(lw, mu, sigma, pa)
    w = D._np_softmax(lw)
    shape = pa.shape
    n_lv = shape[1]
    low, high = D._component_support_bounds_np(mu, sigma, D.QUANTILE_BRACKET_SIGMAS, active)
    lo, hi = np.repeat(low, n_lv), np.repeat(high, n_lv)                             # [N * P]: element (row, level)
    # the loop-invariant factors of the CDF expression (the same values as ``sigma * sqrt2`` / ``w * 0.5`` per row)
    m_ = np.repeat(mu, n_lv, axis=0)
    d_ = np.repeat(sigma * D._SQRT2, n_lv, axis=0)
    w_ = np.repeat(w * 0.5, n_lv, axis=0)
    p_ = pa.reshape(-1)
    act = None                                   # None = every element; else the indices of the elements that still move
    la, ha = lo, hi
    buf = np.empty(m_.shape)
    def below_target(mid):
        b = buf[:mid.shape[0]]
        np.subtract(m_, mid[:, None], out=b)
        np.divide(b, d_, out=b)
        _sp.erfc(b, out=b)
        np.multiply(w_, b, out=b)
        return b.sum(-1) < p_

    for _ in range(D.QUANTILE_ITERS):
        mid = 0.5 * (la + ha)
        below = below_target(mid)
        l2 = np.where(below, mid, la)
        h2 = np.where(below, ha, mid)
        moved = (l2 != la) | (h2 != ha)                                    # elements with a changed bracket (NaN: always)
        la, ha = l2, h2
        n_moved = int(moved.sum())
        if n_moved == 0:
            break
        if 4 * n_moved < 3 * moved.shape[0]:     # a quarter or more finished: write them back, go on with the others
            if act is None:
                lo, hi = la, ha
                act = np.flatnonzero(moved)
            else:
                lo[act], hi[act] = la, ha
                act = act[moved]
            la, ha = la[moved], ha[moved]
            m_, d_, w_, p_ = m_[moved], d_[moved], w_[moved], p_[moved]
    else:
        la, ha = D._finish_quantile_bracket(la, ha, below_target)
    if act is None:
        lo, hi = la, ha
    else:
        lo[act], hi[act] = la, ha
    q = (0.5 * (lo + hi)).reshape(shape)
    median_level = pa == .5
    if median_level.any():
        # Match the scalar path when a rounded CDF plateau hides the exact median.
        center = D._analytic_normal_median(lw, mu, sigma, active)[:, None]
        np.copyto(q, center, where=median_level & np.isfinite(center))
    return q


_UPPER_TAIL_SWITCH = D.QUANTILE_UPPER_TAIL


def _interval_levels(tail):
    """Retain the tail mass when a near-one CDF level loses significant bits."""
    upper = 1. - tail
    use_survival = upper >= _UPPER_TAIL_SWITCH
    return np.column_stack((tail, np.full(len(tail), .5), np.where(use_survival, .5, upper))), use_survival


def numbers_rows(lw: np.ndarray, loc: np.ndarray, scl: np.ndarray, confidence, threshold_bps=None) -> dict:
    """The derived quantities of ``_numbers`` for N mixtures at once: ``lw / loc / scl [N, K]`` (log weights, log-return
    location and scale), ``confidence [N]`` (or a scalar), ``threshold_bps [N]`` (NaN / None = no threshold).  Returns
    ``float64[N]`` arrays ``expected_return, q_lo, q_med, q_hi`` (log-return quantiles), ``p_up, p_above`` (NaN where no
    threshold), ``arith_var``.  Every row is computed with the closed forms / the bisection ``_numbers`` uses for that
    row alone (same operations), so :func:`numbers_row_dict` gives the same numbers as ``_numbers`` (test:
    ``test_api_scale``)."""
    lw, loc, scl = (np.ascontiguousarray(a, dtype=np.float64) for a in (lw, loc, scl))
    n = lw.shape[0]
    conf = np.broadcast_to(np.asarray(confidence, dtype=np.float64), (n,))
    tail = (1.0 - conf) / 2.0
    levels, use_survival = _interval_levels(tail)
    q = quantile_rows(lw, loc, scl, levels) if n else np.zeros((0, 3))
    if use_survival.any():
        i = use_survival
        q[i, 2] = -quantile_rows(lw[i], -loc[i], scl[i], tail[i, None])[:, 0]
    p_up = D.gmm_prob_above_np(lw, loc, scl, np.zeros(n))
    p_down = 1. - p_up
    near_one = p_up >= _UPPER_TAIL_SWITCH
    if near_one.any():
        p_down[near_one] = D.gmm_cdf_np(lw[near_one], loc[near_one], scl[near_one], 0.)
    out = {"expected_return": D.gmm_arith_mean_np(lw, loc, scl), "q_lo": q[:, 0], "q_med": q[:, 1], "q_hi": q[:, 2],
           "p_up": p_up, "p_down": p_down, "arith_var": D.gmm_arith_var_np(lw, loc, scl),
           "p_above": np.full(n, np.nan)}
    if _needs_log_std(out["arith_var"]).any():
        out["return_std_bps"] = _plain_std_bps(lw, loc, scl, out["arith_var"])
    if threshold_bps is not None:
        thr = np.broadcast_to(np.asarray(threshold_bps, dtype=np.float64), (n,))
        m = np.isfinite(thr)
        if m.any():
            out["p_above"][m] = D.gmm_prob_above_np(lw[m], loc[m], scl[m], np.log1p(thr[m] / 1e4))
    return out


def _std_bps_from_log_variance(log_variance):
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return np.exp(.5 * np.asarray(log_variance) + np.log(1e4))


def _needs_log_std(variance):
    """Project the standard deviation before a subnormal variance is rounded."""
    return ~np.isfinite(variance) | (variance < np.finfo(np.float64).tiny)


def _plain_std_bps(lw, loc, scale, variance):
    trouble = _needs_log_std(variance)
    std = 1e4 * np.sqrt(np.maximum(variance, 0.))
    if trouble.any():
        log_variance = D._gmm_arith_log_var_np(lw[trouble], loc[trouble], scale[trouble])
        std[trouble] = _std_bps_from_log_variance(log_variance)
    return std


def _pit_pool_numbers(pool: PITPool, queries: Sequence[Query]) -> list[dict]:
    from ._mapped_moments import UnresolvedMoment
    confidence = np.array([q.confidence for q in queries], dtype=np.float64)
    tail = (1.0 - confidence) / 2.0
    levels, use_survival = _interval_levels(tail)
    q = pool.quantiles_rows(levels)
    if use_survival.any():
        i = use_survival
        q[i, 2] = pool.take(np.flatnonzero(i))._quantiles_rows(tail[i, None], survival=True)[:, 0]
    try:
        mean, log_variance = pool._arithmetic_summary()
    except UnresolvedMoment as exc:
        raise ApiError(f"{exc.reason}: PIT moment request at row {exc.row}") from exc
    std = _std_bps_from_log_variance(log_variance)
    bad = np.flatnonzero(~np.isfinite(std) | (std <= 0.))
    if bad.size:
        raise ApiError(f"ARITHMETIC_STD_BPS_NOT_REPRESENTED: PIT moment request at row {int(bad[0])}")
    bad_mean = np.flatnonzero(np.abs(mean) > np.finfo(float).max / 1e4)
    if bad_mean.size:
        raise ApiError(f"ARITHMETIC_MEAN_BPS_NOT_REPRESENTED: PIT moment request at row {int(bad_mean[0])}")
    thr = np.array([np.nan if q.threshold_bps is None else q.threshold_bps for q in queries], dtype=np.float64)
    p_up = pool.prob_above(np.zeros(pool.n))
    p_down = 1. - p_up
    near_one = np.flatnonzero(p_up >= _UPPER_TAIL_SWITCH)
    if near_one.size:
        p_down[near_one] = pool.take(near_one).cdf(np.zeros(near_one.size))
    p_above = np.full(pool.n, np.nan)
    m = np.flatnonzero(np.isfinite(thr))
    if m.size == pool.n:
        p_above = pool.prob_above(np.log1p(thr / 1e4))
    elif m.size:
        p_above[m] = pool.take(m).prob_above(np.log1p(thr[m] / 1e4))
    return numbers_dicts({"expected_return": mean, "return_std_bps": std, "q_lo": q[:, 0], "q_med": q[:, 1],
                          "q_hi": q[:, 2], "p_up": p_up, "p_down": p_down, "p_above": p_above}, queries)


def numbers_row_dict(rows: Mapping, i: int, q: Query) -> dict:
    """Row ``i`` of :func:`numbers_rows` as the ``Prediction.numbers`` dictionary of query ``q`` (the layout of
    ``_numbers``)."""
    er = float(rows["expected_return"][i])
    p_up = float(rows["p_up"][i])
    p_down = float(rows["p_down"][i]) if "p_down" in rows else 1. - p_up
    std = (float(rows["return_std_bps"][i]) if "return_std_bps" in rows else
           1e4 * float(np.sqrt(max(float(rows["arith_var"][i]), 0.0))))
    expm1 = D._return_math.get().expm1           # the same function numbers_dicts uses
    return {"expected_return_pct": 100.0 * er, "expected_return_bps": 1e4 * er,
            "median_return_bps": 1e4 * float(expm1(rows["q_med"][i])), "p_up": p_up, "p_down": p_down,
            "p_above_threshold": None if q.threshold_bps is None else float(rows["p_above"][i]),
            "threshold_bps": q.threshold_bps,
            "interval": {"confidence": float(q.confidence), "lower_bps": 1e4 * float(expm1(rows["q_lo"][i])),
                         "upper_bps": 1e4 * float(expm1(rows["q_hi"][i]))},
            "return_std_bps": std}


def numbers_dicts(rows: Mapping, queries: Sequence[Query]) -> list[dict]:
    """:func:`numbers_row_dict` for every row at once (``queries[i]`` = the query of row ``i``): the same dictionaries,
    the unit conversions done on the arrays (the same float64 operations element by element)."""
    er = np.asarray(rows["expected_return"], dtype=np.float64)
    p_up = np.asarray(rows["p_up"], dtype=np.float64)
    p_down = np.asarray(rows["p_down"], dtype=np.float64) if "p_down" in rows else 1. - p_up
    std = (np.asarray(rows["return_std_bps"], dtype=np.float64) if "return_std_bps" in rows else
           1e4 * np.sqrt(np.maximum(rows["arith_var"], 0.0)))
    expm1 = D._return_math.get().expm1
    cols = ((100.0 * er).tolist(), (1e4 * er).tolist(), (1e4 * expm1(rows["q_med"])).tolist(), p_up.tolist(),
            p_down.tolist(), np.asarray(rows["p_above"], dtype=np.float64).tolist(),
            (1e4 * expm1(rows["q_lo"])).tolist(), (1e4 * expm1(rows["q_hi"])).tolist(),
            std.tolist())
    out = []
    for q, pct, bps, med, up, down, above, lo, hi, std in zip(queries, *cols):
        out.append({"expected_return_pct": pct, "expected_return_bps": bps, "median_return_bps": med, "p_up": up,
                    "p_down": down, "p_above_threshold": None if q.threshold_bps is None else above,
                    "threshold_bps": q.threshold_bps,
                    "interval": {"confidence": float(q.confidence), "lower_bps": lo, "upper_bps": hi},
                    "return_std_bps": std})
    return out


_TARGET_CHUNK: list = []


def default_target_chunk() -> int:
    """``budget.target_chunk`` of the defaults file (256): the number of targets of one model batch in ``predict``."""
    if not _TARGET_CHUNK:
        _TARGET_CHUNK.append(int(load_defaults()["budget"]["target_chunk"]))
    return _TARGET_CHUNK[0]


def state_bars_needed(dcfg: DataConfig, hist: int, scope_hist: int, min_hist: int | None) -> int:
    """Rows of each stream that ``predict`` reads through a ``FeatureState`` snapshot: the target / context windows, the
    pair anchors, the freshness-slack window and the history rules (one spare row)."""
    return int(max(int(dcfg.lookback), int(dcfg.context_lookback), int(dcfg.pair_window) + 1, int(hist) + 1,
                   int(scope_hist) + 1, int(min_hist or 0))) + 1


def _peer_time_bounds(streams, targets, pair_window, directed, meta):
    """Earliest relevant target time, excluding each peer's own economic identity."""
    closes, publications = {}, {}
    target_bar = None
    def economic(sid):
        return meta.economic_id(split_stream_id(sid)[0])
    for sid in set(targets):
        ps = streams.get(sid)
        if ps is None or not len(ps.available):
            continue
        key = economic(sid)
        if pair_window is not None:
            stamp = int(ps.close_time[max(0, len(ps.close_time) - 1 - pair_window)])
            closes[key] = min(stamp, closes.get(key, stamp))
        if directed:
            from .directed_rel import N_HISTORY
            target_bar = float(ps.bar_seconds)
            stamp = int(ps.available[max(0, len(ps.available) - N_HISTORY - 2)])
            publications[key] = min(stamp, publications.get(key, stamp))
    # Only the two earliest distinct identities can determine the cutoff.
    first = [sorted(group.items(), key=lambda pair: pair[1])[:2] for group in (closes, publications)]
    def bounds(peer):
        excluded = economic(peer)
        close, published = (next((t for key, t in rows if key != excluded), None) for rows in first)
        if target_bar is not None and abs(float(streams[peer].bar_seconds) - target_bar) > 1e-9:
            published = None  # directed peers must be on the target grid
        return close, published
    return bounds


def _peer_rows(ps, bounds):
    # Include one preceding bar to prove the gap is real when the stream is truncated.
    need = 0
    for column, lower in zip((ps.close_time, ps.available), bounds):
        if lower is not None:
            pos = int(np.searchsorted(column, lower, side="right"))
            need = max(need, len(column) - pos + 1)
    return need


def _context_truncated(batch: Mapping, n_rows: int) -> np.ndarray:
    """``bool[B]``: the sampler's context-truncation flag of each batch row (``data.context_max``: the row had more
    eligible contexts than slots); all False when the batch carries no such key (no cap configured, or a sampler
    without the cap)."""
    if CONTEXT_TRUNCATED_KEY in batch and batch[CONTEXT_TRUNCATED_KEY] is not None:
        v = np.asarray(batch[CONTEXT_TRUNCATED_KEY]).astype(bool)
        return np.broadcast_to(v, (n_rows,)) if v.ndim == 0 else v.reshape(-1)[:n_rows]
    return np.zeros(n_rows, dtype=bool)


def _scale_clamped(mem: Member, mult: np.ndarray) -> np.ndarray:
    """``bool[B, Q]``: the member's scale term sits at ``+-net.sigma_term_clip`` (``trainer.scale_saturated``; a member
    without the family-D scale branch has ``scale_mult == 1`` and no clamp)."""
    sat = scale_saturated(mem.net, {"scale_mult": mult}) if mem.net is not None else None
    return np.zeros(mult.shape, dtype=bool) if sat is None else sat


def _prepared_upto(prepared: Prepared, asof_ns: int) -> Prepared:
    """``trainer.truncate_prepared(prepared, asof + 1)`` -- the prepared data physically cut after the as-of -- without
    the copy when nothing lies after the as-of (a store loaded cut at the as-of; the truncation would copy the same rows
    into a second full set of arrays)."""
    if all(p.available.shape[0] == 0 or int(p.available[-1]) <= int(asof_ns) for p in prepared.streams.values()):
        return prepared
    return truncate_prepared(prepared, asof_ns + 1)


def _prepared_tail_upto(prepared: Prepared, asof_ns: int, targets: Sequence[str], dcfg: DataConfig,
                        hist: int, scope_hist: int, min_hist: int | None, members: Sequence[Member], *,
                        calibration_bars: int = 0) -> tuple[Prepared, dict | None]:
    """Physical truncation at ``asof_ns + 1`` copying only the bounded causal tail needed by ``predict`` when
    ``DIRECTED_STATS`` does not require full-stream history.  When ``prepared.slot_season`` is true, the sliced tail
    omits ``slot_state`` (avoiding full-store ``SlotLookup`` sorting) and ``predict`` injects exact target ``SLOT_KEY``
    values from ``prepared`` (matching ``FeatureState.snapshot(..., slot_state=False)`` + ``state.slot_log_g``)."""
    from .xs import DIRECTED_STATS

    has_directed = any(
        s in DIRECTED_STATS
        for m in members
        if m.net is not None
        for s in getattr(m.net.cfg, "rel_stats", ())
    )
    need_b = max(state_bars_needed(dcfg, hist, scope_hist, min_hist) + 8, calibration_bars)
    all_le = all(p.available.shape[0] == 0 or int(p.available[-1]) <= int(asof_ns) for p in prepared.streams.values())
    if has_directed:
        return (prepared if all_le else truncate_prepared(prepared, asof_ns + 1)), None
    p_cache = getattr(prepared, "_cache", None)
    # Caches other than this function's own tail are built on the full arrays: keep using those arrays.
    has_other_cache = isinstance(p_cache, dict) and any(k != "_tail_upto" for k in p_cache)
    max_len = max((int(p.available.shape[0]) for p in prepared.streams.values()), default=0)
    if all_le and (max_len <= 4 * need_b or has_other_cache or (bool(p_cache) and not isinstance(p_cache, dict))):
        return prepared, None
    asof_i = int(asof_ns)                          # available <= asof: searchsorted side="right" (no asof + 1)
    min_ref_ns = None
    for sid in targets:
        ps_t = prepared.streams.get(sid)
        if ps_t is None or ps_t.available.shape[0] == 0:
            continue
        nt = ps_t.available.shape[0] if all_le else int(np.searchsorted(ps_t.available, asof_i, side="right"))
        if nt > 0:
            ct0 = int(ps_t.close_time[max(0, nt - need_b)])
            min_ref_ns = ct0 if min_ref_ns is None else min(min_ref_ns, ct0)
    if min_ref_ns is not None:
        min_ref_ns -= 7 * 86_400_000_000_000
    tail_key = ("_tail_upto", asof_i, min_ref_ns, int(need_b))
    cached_tail = p_cache.get("_tail_upto") if isinstance(p_cache, dict) else None
    if cached_tail is not None and cached_tail[0] == tail_key:
        return cached_tail[1]
    streams = {}
    orig_counts: dict[str, int] = {}
    for sid, ps in prepared.streams.items():
        n = ps.available.shape[0] if all_le else int(np.searchsorted(ps.available, asof_i, side="right"))
        orig_counts[sid] = n
        lo_b = max(0, n - need_b)
        if min_ref_ns is not None and n > 0:
            lo_t = int(np.searchsorted(ps.close_time[:n], min_ref_ns, side="left"))
            lo = max(0, min(lo_b, lo_t) - 2)
        else:                                      # no target row anchors a window: the stream's own tail suffices
            lo = max(0, lo_b - 2)
        streams[sid] = PreparedStream(
            sid=ps.sid, bar_seconds=ps.bar_seconds, close_time=ps.close_time[lo:n].copy(), available=ps.available[lo:n].copy(),
            logc=ps.logc[lo:n].copy(), vol=ps.vol[lo:n].copy(), X=ps.X[lo:n].copy(), obs=ps.obs[lo:n].copy(),
            ohlc_present=ps.ohlc_present[lo:n].copy(),
            scale_state=None if ps.scale_state is None else ps.scale_state[lo:n].copy(),
            vol_fallback=None if ps.vol_fallback is None else ps.vol_fallback[lo:n].copy(),
            vol_ref=None if ps.vol_ref is None else ps.vol_ref[lo:n].copy(),
            har_state=None if ps.har_state is None else ps.har_state[lo:n].copy(),
            rv_state=None if ps.rv_state is None else ps.rv_state[lo:n].copy(),
            slot_state=None,
            funding_state=None if ps.funding_state is None else ps.funding_state[lo:n].copy(),
            ladder_state=None if ps.ladder_state is None else ps.ladder_state[lo:n].copy(),
            rough_state=None if getattr(ps, "rough_state", None) is None else ps.rough_state[lo:n].copy(),
            close_position=None if getattr(ps, "close_position", None) is None else ps.close_position[lo:n].copy(),
        )
    cut_prep = Prepared(
        streams, prepared.data_version, prepared.feature_hash, prepared.meta, seasonality=prepared.seasonality,
        calendar_har=prepared.calendar_har, rv_state=prepared.rv_state, rv_data_version=prepared.rv_data_version,
        slot_season=False, funding_state=prepared.funding_state,
        funding_data_version=prepared.funding_data_version, ladder=prepared.ladder,
        ladder_halflife_seconds=tuple(prepared.ladder_halflife_seconds),
        ladder_data_versions=dict(prepared.ladder_data_versions),
        slot_layout=getattr(prepared, "slot_layout", "auto"),
        rough_vol_features=bool(getattr(prepared, "rough_vol_features", False)),
    )
    res_tail = (cut_prep, orig_counts)
    if isinstance(p_cache, dict):
        # Publish the cutoff and the corresponding arrays together. Concurrent
        # readers can safely use their local snapshot even if another cutoff wins.
        p_cache["_tail_upto"] = (tail_key, res_tail)
    return res_tail


def _store_upto(store: Store, asof_ns: int) -> Store:
    """The effective bars of a Store for one request at ``asof_ns``: every revised bar at its first-release vintage, the
    rule of ``features.prepare`` / ``FeatureState`` (store.first_release), so a cold request equals the warm state and
    ``evaluate`` bit for bit; a store without revisions is unchanged."""
    return store.first_release().view(asof_ns)._forecast_snapshot()


def load_members(artifacts, dev) -> list[Member]:
    """Artifact path(s) or already loaded ``Member`` objects -> compatible neural members (a list = a seed ensemble)."""
    items = [artifacts] if isinstance(artifacts, (str, os.PathLike, Member)) else list(artifacts)
    if not items:
        raise ApiError("no artifact given")
    members = [m if isinstance(m, Member) else load_member(m, dev) for m in items]
    if any(m.kind != KIND_NET for m in members):
        raise ApiError("rmf.api.predict serves neural artifacts only (family A is a reference system)")
    # Path loads already call eval(). Do not change training state or move
    # tensors of an in-memory network owned by another caller.
    for m in items:
        if not isinstance(m, Member):
            continue
        import torch
        from itertools import chain
        if m.net is None or any(layer.training for layer in m.net.modules()):
            raise ApiError("a preloaded prediction member and all its layers must be in eval() mode")
        if m.net.mode != m.mode:
            raise ApiError("a preloaded prediction member must use its artifact mode")
        if "ternary" in m.art.configs or "ternary_order" in m.art.configs:
            from .evaluate import _validate_ternary
            _validate_ternary(m.art, m.net.cfg)
        expected = torch.device(dev)
        if expected.type == "cuda" and expected.index is None and torch.cuda.is_available():
            expected = torch.device("cuda", torch.cuda.current_device())
        if expected.type == "cpu":
            expected = torch.device("cpu")
        if any(t.device != expected for t in chain(m.net.parameters(), m.net.buffers())):
            raise ApiError(f"a preloaded prediction member must be on the requested device {expected}")
    try:
        _check_compatible(members)
    except Exception as exc:  # noqa: BLE001 - evaluate's error type -> a request error
        raise ApiError(f"incompatible artifacts: {exc}") from exc
    return sorted(members, key=member_order_key)


# --------------------------------------------------------------------------------------------------------------------
def predict_limits_of(members: Sequence[Member]) -> dict:
    """The freshness limits ``{"max_age_bars", "max_store_age_bars"}`` of an artifact (ensemble): a schema-v2 artifact
    carries the ``data.*`` values in force at its training (``predict_limits``; no defaults file is read); a v1 artifact
    has none, and the limits are the ``data.*`` values of ``configs/defaults.json`` as before."""
    lims = [m.art.predict_limits for m in members]
    if lims[0] is None:
        return dict(load_defaults()["data"])
    if any(x != lims[0] for x in lims[1:]):
        raise ApiError("incompatible artifacts: ensemble members carry different predict_limits")
    return dict(lims[0])


def scope_mode_of(members: Sequence[Member], requested: str | None = None) -> tuple[str, dict | None]:
    """``(mode, dh_range)`` of a request (range scope).  ``requested`` None = the artifact's own
    ``scope.scope_mode`` (``forecast.scope_mode`` at its training; a v1 artifact has none = ``"grid"``).  ``"range"`` needs
    the trained range ``scope.dh_range`` of a schema-v2 artifact (the same in every member), else the request is refused."""
    scopes = [m.art.scope for m in members]
    mode = requested if requested is not None else (scopes[0].get("scope_mode") or SCOPE_GRID)
    if mode not in SCOPE_MODES:
        raise ApiError(f"scope_mode must be one of {SCOPE_MODES}, got {mode!r}")
    if mode == SCOPE_GRID:
        return mode, None
    rng = scopes[0].get("dh_range")
    if rng is None or any(s.get("dh_range") != rng for s in scopes[1:]):
        raise ApiError("scope_mode='range' needs schema-v2 artifacts that carry the same scope.dh_range (the trained "
                       "(d, h) range); these artifacts do not")
    return mode, {"delays": [int(d) for d in rng["delays"]], "h_min": int(rng["h_min"]), "h_max": int(rng["h_max"])}


def _dh_scope(members: Sequence[Member], scope_mode: str | None) -> tuple[set, dict | None]:
    _, trained_range = scope_mode_of(members, scope_mode)
    grid = {tuple(map(int, cell)) for cell in members[0].art.scope["supported"][0]["dh"]}
    if any(m.art.calibration["method"] not in RANGE_CALIBRATIONS for m in members):
        trained_range = None
    return grid, trained_range


def _dh_supported(d: int, h: int, grid: set, trained_range: dict | None) -> bool:
    return (d, h) in grid or (trained_range is not None and d in trained_range["delays"]
                              and trained_range["h_min"] <= h <= trained_range["h_max"])


def predict(artifacts, store, targets: Sequence[str], context: Sequence[str] | None, *, asof, queries: Sequence,
            device: str, history_bars: int | None = None, issued_at=None, limits: Mapping | None = None,
            prepared: Prepared | None = None, scope_mode: str | None = None,
            sources: Mapping | None = None, state: FeatureState | None = None,
            target_chunk: int | None = None, stable_cpu: bool = False,
            serving: Mapping | None = None, registry=None, require_promoted: bool = False) -> list[Prediction]:
    """Forecasts for ``targets`` x ``queries`` at ``asof`` (see the module docstring).

    ``registry`` (a ``rmf.registry.Registry`` or its directory) with ``require_promoted=True``: the live precondition of
    every member must be a current champion of the registry, else ``ApiError`` with code
    ``ARTIFACT_NOT_PROMOTED`` (nothing is computed). Default: not checked, as before.

    ``serving`` (opt-in, default None = unchanged output): ``forecast_extras.apply_serving`` options -- an online
    calibration sidecar (``sidecar``), pre-emit health checks and the latency SLA (``bar_seconds``), the risk
    enrichment (``cost``: a simple-return fraction in [0, 1), e.g. 0.0027 for 27 bps); results go to
    ``Prediction.numbers["serving"]`` only; the mixture is never modified.

    ``artifacts``: a ``model.rmf`` path, a list of paths (seed ensemble) or loaded members.  ``store``: a Store directory, a
    ``Store`` or None with ``prepared`` (features of the artifact's feature config). A revised base Store uses the last
    published OHLC values at the request time with each bar's original publication time. ``context``: None = every stream of the
    store view that the artifact's context contract admits; ``[]`` = no context; else the selected stream ids (nothing else
    is read).  ``history_bars``: None = the artifact's trained window; any other value must be supported (a history-free
    artifact supports every value >= ``scope.min_history_bars``; module docstring).  ``issued_at``:
    None = now (live); a value before ``asof`` is refused.  ``limits``: ``{"max_age_bars", "max_store_age_bars"}`` (defaults:
    the artifact's ``predict_limits`` for a schema-v2 artifact, else ``configs/defaults.json`` ``data.*``).
    ``scope_mode``: None = the artifact's own (``"grid"`` for every v1 artifact); ``"grid"`` | ``"range"`` overrides it
    (module docstring, "Range scope").  ``sources``: ``{bar_seconds: Store | store directory}`` = the finer stores of a
    ladder artifact (module docstring, "Ladder sources"; with ``prepared`` / ``state`` they are already inside it and this
    is ignored); a required source that is not given leaves the rows ``OK`` with ``SOURCE_MISSING``.
    ``state``: a ``rmf.state.FeatureState`` advanced to ``asof`` or beyond it, within its tail (module docstring, "Warm
    state"): the features come from its rows available at ``asof`` instead of a ``prepare`` pass over the store
    (``store`` / ``prepared`` are then not read).
    ``target_chunk``: targets per model batch (None = ``budget.target_chunk`` of the defaults file, 256; module docstring,
    "Scale"). ``stable_cpu``: opt-in, CPU-only batch-invariant inference using FP64
    internal arithmetic rounded to FP32 network outputs. It changes the numerical
    mixture slightly but preserves the forecast_key: the ledger must never count
    two numerical versions of the same information as independent observations.
    The default FP32 path remains unmodified and faster on many devices.
    """
    t0_serving = time.perf_counter()
    if isinstance(targets, (str, bytes)) or (context is not None and isinstance(context, (str, bytes))):
        raise ApiError("targets / context are lists of stream ids")
    if isinstance(queries, (str, bytes, Mapping, Query)):
        raise ApiError("queries must be a sequence of Query objects or mappings")
    targets = list(targets)
    qs = [_as_query(q) for q in queries]
    if not targets or not qs:
        raise ApiError("targets and queries must not be empty")
    asof_ns = _to_ns(asof)
    now_ns = time.time_ns()
    issued_ns = now_ns if issued_at is None else _to_ns(issued_at)
    if issued_ns < asof_ns:
        raise ApiError("issued_at is before asof (a forecast cannot be issued before its information cut)")
    chunk = default_target_chunk() if target_chunk is None else target_chunk
    if isinstance(chunk, bool) or not isinstance(chunk, (int, np.integer)) or int(chunk) < 1:
        raise ApiError(f"target_chunk must be an integer >= 1, got {target_chunk!r}")
    chunk = int(chunk)
    dev = resolve_device(device)
    if not isinstance(stable_cpu, bool):
        raise ApiError("stable_cpu must be bool")
    if stable_cpu and dev.type != "cpu":
        raise ApiError("stable_cpu requires device='cpu'")
    # A caller may pass already-loaded shared Member objects. Stable inference
    # converts network tensors to FP64, so isolate those members; a path-loaded
    # model belongs to this request and may be converted in place without a copy.
    items = [artifacts] if isinstance(artifacts, (str, os.PathLike, Member)) else list(artifacts)
    shared_ids = {id(m) for m in items if isinstance(m, Member)} if stable_cpu else set()
    members = load_members(items, dev)
    if require_promoted:
        _require_promoted(registry, members)
    if shared_ids:
        members = [replace(m, net=copy.deepcopy(m.net).double()) if id(m) in shared_ids and m.net is not None else m
                   for m in members]
    art = members[0].art
    dcfg = _dcfg_of(art)
    fcfg = FeatureConfig(**art.configs["feature"])
    lim = predict_limits_of(members)                    # v2: the artifact's own; v1: configs/defaults.json (as before)
    lim.update(limits or {})

    def parse_limit(name: str) -> float:
        v = lim.get(name)
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise ApiError(f"limits[{name!r}] must be a non-negative number, got {v!r}")
        try:
            fv = float(v)
        except OverflowError:
            fv = float("inf")
        if np.isnan(fv) or fv < 0.0:
            raise ApiError(f"limits[{name!r}] must be >= 0 and not NaN, got {v!r}")
        return fv
    max_age, max_store_age = parse_limit("max_age_bars"), parse_limit("max_store_age_bars")
    mode, dh_range = scope_mode_of(members, scope_mode)
    cal_methods = [m.art.calibration["method"] for m in members]
    # range scope: an off-grid cell needs a calibration that is defined between its knots (sigma_scale is log-linear in h;
    # stack_loglinear / conformal_quantile hold exact (d, h) knots only -> such a cell stays UNSUPPORTED_SCOPE)
    range_cal_ok = all(meth in RANGE_CALIBRATIONS for meth in cal_methods)

    # ---- the artifact's scope (no data is read here) ----
    sup = art.scope["supported"]
    entry = sup[0]
    scope_bar, scope_hist = float(entry["target_bar_seconds"]), int(entry["history_bars"])
    scope_dh = {tuple(int(v) for v in x) for x in entry["dh"]}
    contract = entry["context_contract"]
    ctx_bars = contract_bar_seconds(contract)
    validated = [m.art.scope.get("validated") or [] for m in members]
    net_mode = members[0].mode
    if history_bars is None:
        hist = scope_hist
    elif isinstance(history_bars, (bool, np.bool_)) or not isinstance(history_bars, (int, np.integer)):
        raise ApiError(f"history_bars must be an integer or None, got {history_bars!r}")
    else:
        hist = int(history_bars)
    # history-free artifacts (module docstring): every member must declare it; the ensemble needs the largest minimum
    history_free = all(m.art.scope.get("history_free") is True and m.art.scope.get("min_history_bars") is not None
                       for m in members)
    min_hist = max(int(m.art.scope["min_history_bars"]) for m in members) if history_free else None
    no_context_request = context is not None and len(context) == 0
    # Resolve the cell before taking a snapshot: only an eligible one-bar
    # query can need the separate flat-return calibration history.
    q_prob = [_query_problem(q) for q in qs]
    q_dh = [(int(q.d), int(q.h)) if pr is None else None for q, pr in zip(qs, q_prob)]
    q_in_scope = [x is not None and _dh_supported(*x, scope_dh, dh_range if range_cal_ok else None) for x in q_dh]
    flat_history_bars = 0
    flat_delays = {x[0] for x, ok in zip(q_dh, q_in_scope) if x is not None and x[1] == 1 and ok}
    interval_bars = 0
    if 0 in flat_delays and any(method == CONFORMAL and m.art.calibration["conformal"].get("recent_interval")
                                for method, m in zip(cal_methods, members)):
        from .recent_interval import HISTORY_BARS
        interval_bars = HISTORY_BARS
    regime_bars = 0
    if any(q_in_scope) and any(m.art.calibration.get("group_by") in ("regime", "calendar_regime") for m in members):
        from .calibration import REGIME_WINDOW
        regime_bars = REGIME_WINDOW
    if flat_delays and any(
            method == CONFORMAL and (span := m.art.calibration.get("conformal", {}).get("flat_return_span"))
            and (not span.get("immediate_only") or 0 in flat_delays)
            for method, m in zip(cal_methods, members)):
        from .flat_return import FLAT_RETURN_HISTORY_BARS

        flat_history_bars = FLAT_RETURN_HISTORY_BARS
    flat_prepared = None

    # ---- data known at asof (nothing later is loaded) ----
    try:                                                # L35: {bar_seconds: optional} the artifact was trained with
        req_src = ladder_requires(members)
    except EvaluationError as exc:
        raise ApiError(f"incompatible artifacts: {exc}") from exc
    # forecast key (rmf.forecast_key): where the content identities of the streams come from -- the state (warm and cold
    # paths), the store's arrays (prepare path, computed below before the store is released) or nowhere (``prepared=``)
    idents: dict | None = None
    reads_ctx = not no_context_request and net_mode != "self"
    if not reads_ctx and dcfg.xs_target_peers_only:
        # An explicit empty context disables both the ordinary and the
        # frozen peer path, without changing the loaded artifact.
        dcfg = replace(dcfg, xs_target_peers_only=False, xs_peer_universe=())
    frozen = list(dcfg.xs_peer_universe)
    from .xs import DIRECTED_STATS
    directed_cols = [i for i, s in enumerate(dcfg.xs_stat_names) if s in DIRECTED_STATS] if reads_ctx and dcfg.xs_stats else []
    ctx_need = members_batch_need(members, semantic=True) if reads_ctx else frozenset()
    pair_window = None
    if ctx_need is None or {"pair_z", "pair_obs"}.intersection(ctx_need):
        pair_window = dcfg.pair_window
    elif any(k.startswith("fresh_") for k in ctx_need):
        pair_window = 0
    needs_grid = pair_window is not None or bool(directed_cols)
    if state is None and prepared is None:
        if store is None:
            raise ApiError("store or prepared is required")
        st = store if isinstance(store, Store) else load_store_cut(Path(store), asof_ns + 1, allow_sealed=True)
        source_version = st.data_version
        needs_snapshot = isinstance(store, Store) or any(st.data(s).has_revisions for s in st.streams)
        if needs_snapshot:
            st = _store_upto(st, asof_ns)
        src = {}
        if fcfg.ladder and sources:                     # only the sources the artifact reads are opened (cut at asof)
            try:
                given = {float(f): v for f, v in dict(sources).items()}
                src = source_stores({f: v for f, v in given.items() if f in req_src and v is not None},
                                    lambda p: load_store_cut(p, asof_ns + 1, allow_sealed=True), end_ns=asof_ns + 1)
            except (TypeError, ValueError, FileNotFoundError) as exc:
                raise ApiError(f"sources: {exc}") from exc
        if history_free:
            # cold path of a history-free (pooled-head) artifact: the request reads the last rows of every stream only,
            # so the recursions run through a FeatureState that keeps a tail -- memory O(one stream), not O(all rows)
            # (module docstring, "Cold path").  The rows are the warm path's, which are prepare's (bit-equal; tests).
            need_bars = max(state_bars_needed(dcfg, hist, scope_hist, min_hist), interval_bars, regime_bars)
            if flat_history_bars:
                at_asof = 0
                for sid in set(targets).intersection(st.streams):
                    av = st.data(sid).available
                    at_asof = max(at_asof, len(av) - int(np.searchsorted(av, asof_ns, side="left")))
                need_bars = max(need_bars, flat_history_bars + at_asof)
            if needs_grid:
                data = {s: st.data(s) for s in st.streams}
                current = []
                for sid in set(targets).intersection(data):
                    ps = data[sid]
                    if not len(ps.available) or float(ps.bar_seconds) != scope_bar:
                        continue
                    bar_ns = int(round(float(ps.bar_seconds) * 1e9))
                    slack, _ = _freshness_slack_ns(st.meta, sid, ps.close_time, len(ps.close_time) - 1, hist, bar_ns,
                                                   asof_ns)
                    if math.isinf(max_age) or asof_ns - int(ps.close_time[-1]) <= int(max_age * bar_ns) + slack:
                        current.append(sid)
                bounds = _peer_time_bounds(data, current, pair_window, directed_cols, st.meta)
                readers = {s for s in (data if context is None else context)
                           if s in data and float(data[s].bar_seconds) in ctx_bars}.union(frozen)
                if directed_cols:
                    from .directed_rel import N_HISTORY
                    need_bars = max(need_bars, N_HISTORY + 2)
                for peer in readers.intersection(data):
                    need_bars = max(need_bars, _peer_rows(data[peer], bounds(peer)))
            state = FeatureState.from_store(st, fcfg, sources=src, tail_bars=max(need_bars, 2),
                                            block_rows=COLD_BLOCK_ROWS, _rv_end_ns=asof_ns + 1)
            state.data_version = str(source_version)     # identify the source archive, including its vintages
        else:
            rv_source = load_rv_store(fcfg.rv_store, end_ns=asof_ns + 1) if fcfg.rv_store else None
            prepared = prepare(st, fcfg, sources=src, _rv_source=rv_source)
            if needs_snapshot:
                prepared = replace(prepared, data_version=source_version)
            # the content identities of the streams this request can read, from the store's own bars (O(bars), as the
            # preparation itself); a state gives the same numbers incrementally
            fine = _fine_index(src, rv_source)
            want = list(dict.fromkeys(list(targets) + frozen + ((list(st.streams) if context is None else list(context))
                                                       if reads_ctx else [])))
            idents = {s: store_identity(st, s, asof_ns, fine) for s in want if s in st.streams}
        del st
    if state is not None:
        # warm path: the last rows of an incremental FeatureState (bit-equal to the rows ``prepare`` gives)
        if prepared is not None:
            raise ApiError("give state or prepared, not both")
        if not isinstance(state, FeatureState):
            raise ApiError(f"state must be a rmf.state.FeatureState, got {type(state).__name__}")
        need_bars = max(state_bars_needed(dcfg, hist, scope_hist, min_hist), interval_bars)
        if directed_cols:
            from .directed_rel import N_HISTORY
            need_bars = max(need_bars, N_HISTORY + 2)
        if state.tail_bars < need_bars:
            raise ApiError(f"the FeatureState keeps tail_bars={state.tail_bars} rows per stream but this request reads "
                           f"{need_bars} (windows of the artifact / history_bars); build the state with a larger tail_bars")
        want = None                                     # every stream: the context universe of the request
        if no_context_request or (context is None and net_mode == "self"):
            want = list(targets)                        # no context stream is read
        elif context is not None:
            want = list(dict.fromkeys(list(targets) + list(context) + frozen))
        try:                                            # the L29 factor comes from the state's slot levels (below)
            prepared = state.snapshot(asof_ns, streams=want, bars=need_bars, slot_state=False)
            if regime_bars > need_bars:
                # Regime percentiles read targets only. A young series may
                # legitimately be shorter, but not a truncated mature series.
                if state.tail_bars < regime_bars and any(
                        state.n_bars(sid, asof_ns) > state.tail_bars for sid in set(targets)):
                    raise ApiError(f"regime calibration needs up to {regime_bars} rows per target, "
                                   f"but the FeatureState keeps tail_bars={state.tail_bars}")
                extra = state.snapshot(asof_ns, streams=targets, bars=regime_bars, slot_state=False)
                for sid, ps in extra.streams.items():
                    if sid not in prepared.streams or len(ps.available) > len(prepared.streams[sid].available):
                        prepared.streams[sid] = ps
            if flat_history_bars and asof_ns > np.iinfo(np.int64).min + 1:
                before_asof = asof_ns - 1
                # Rows at or after the as-of also occupy the tail; the snapshot below
                # refuses ("older bars are no longer held") when too few remain before it.
                if state.tail_bars < flat_history_bars and any(
                        state.n_bars(sid, before_asof) > state.tail_bars for sid in targets):
                    raise ApiError(f"the FeatureState keeps tail_bars={state.tail_bars} rows per stream but one-bar calibration "
                                   f"needs {flat_history_bars} rows strictly before asof; build the state with a larger tail_bars")
                flat_prepared = state.snapshot(before_asof, streams=targets, bars=flat_history_bars, slot_state=False)
        except StateError as exc:
            raise ApiError(str(exc)) from exc
    if flat_prepared is None:
        flat_prepared = prepared
    if prepared.feature_hash != prepared_feature_hash(fcfg, getattr(prepared, "rv_data_version", ""),
                                                      getattr(prepared, "funding_data_version", ""),
                                                      getattr(prepared, "ladder_data_versions", None)):
        raise ApiError("prepared data was built with a different feature config than the artifact")
    try:                                                # required sources that are not bound -> SOURCE_MISSING below
        missing_src = missing_ladder_sources(prepared, fcfg, req_src, scope_bar)
    except EvaluationError as exc:
        raise ApiError(str(exc)) from exc
    # schema v2: category codes are mapped through the ARTIFACT's vocabulary (a v1 artifact keeps the store's codes)
    # (a state snapshot already holds exactly the bars with available <= its head <= asof: no truncation, no copy)
    orig_counts: dict[str, int] | None = None
    if state is not None:
        prep = bind_artifact_vocab(prepared, members)
    else:
        cut_prep, orig_counts = _prepared_tail_upto(prepared, asof_ns, targets, dcfg, hist, scope_hist, min_hist,
                                                   members, calibration_bars=max(interval_bars, regime_bars))
        prep = bind_artifact_vocab(cut_prep, members)
    data_version = prep.data_version
    if state is not None:
        data_as_of = int(state.head_at(asof_ns))        # over every stream of the state, as the store view's
    else:
        data_as_of = max((int(p.available[-1]) for p in prep.streams.values() if p.available.shape[0]), default=-1)

    def n_total(sid: str, k: int) -> int:
        """Bars of the stream visible at asof (a state snapshot holds the last rows only; the state knows the count)."""
        if state is not None:
            return int(state.n_bars(sid, asof_ns))
        if orig_counts is not None:
            return int(orig_counts.get(sid, k + 1))
        return k + 1

    # REL (L33): below net.rel_min_peers same-market peers the relational term is absent (NO_CONTEXT below)
    rel_min_peers = max((int(m.net.cfg.rel_min_peers) for m in members if m.net is not None and m.net.cfg.rel == "xs"),
                        default=1)
    self_only_ok = all(bool(m.art.scope.get("self_only_supported", False)) for m in members)
    seen, avail_from = ensemble_provenance(members)
    model_id = ensemble_model_id(members)
    label_version = art.scope["versions"].get("label", "")
    scope_version = short_hash(sup, 12)
    sup_ref = sup if dh_range is None else [{**e, "dh_range": dh_range} for e in sup]   # UNSUPPORTED_SCOPE.supported_ref

    cal_version = short_hash([calibration_version(select_calibration(m.art.calibration, meth))
                              for m, meth in zip(members, cal_methods)], 12)
    issued_mode = ISSUED_LIVE if issued_at is None or issued_ns >= now_ns - 1 else ISSUED_RETRO
    # ---- forecast key: the request part (once); the target / context parts are added per target below ----
    key_state = state
    have_ident = key_state is not None or idents is not None
    key_base = None
    if have_ident:
        # Numerically different inference precision is NOT different market
        # evidence. Keep the same information key, so the append-only ledger
        # rejects reissuing the same forecast with another distribution.
        key_base = FK.digest_hex(FK.KEY_SCHEMA, "model", *sorted(m.art.model_id for m in members), str(label_version),
                                 str(scope_version), fcfg.hash(), str(cal_version), str(contract), str(int(asof_ns)),
                                 str(getattr(prep, "funding_data_version", "")) if fcfg.funding_table else "")

    def ident(sid: str):
        """``(m, digest, finer digest)`` of a stream at the as-of, or None (unknown)."""
        if key_state is not None:
            return key_state.stream_identity(sid, asof_ns)
        return idents.get(sid, (0, FK.ZERO, FK.ZERO)) if idents is not None else None

    # ---- context selection (only selected streams are ever read) ----
    visible = {s for s, p in prep.streams.items() if p.available.shape[0]}
    if context is None:
        ctx_sel = sorted(s for s in visible if float(prep.streams[s].bar_seconds) in ctx_bars)
        ctx_bad = False
    else:
        # A prepared-data cutoff can leave an empty stream entry. It is not context at this as-of.
        ctx_sel = sorted(visible.intersection(context))
        ctx_bad = any(float(prep.streams[s].bar_seconds) not in ctx_bars for s in ctx_sel)

    # ---- per query: what does not depend on the target (computed once, not once per row) ----
    # a cell off the evaluation grid (range scope) was never measured: always unvalidated
    q_unvalidated = [x is None or x not in scope_dh or not all(any(
        float(e.get("target_bar_seconds", -1)) == scope_bar and int(e.get("history_bars", -1)) == scope_hist
        and list(x) in [list(map(int, c)) for c in e.get("dh", [])] for e in entries)
        for entries in validated) for x in q_dh]

    # ---- per (target, query) status before the model runs ----
    def blank(sid: str, qi: int, status: str, *, k: int = -1, reason: str | None = None) -> Prediction:
        q = qs[qi]
        ps = prep.streams[sid] if sid in visible else None
        inst = split_stream_id(sid)[0] if "@" in sid else sid
        mm = prep.meta.as_of(inst, asof_ns) if ps is not None else None
        d_, h_ = (int(q.d), int(q.h)) if q_prob[qi] != "UNSUPPORTED_QUERY" else (-1, -1)
        last_ev = int(ps.close_time[k]) if ps is not None and k >= 0 else -1
        bar_s = float(ps.bar_seconds) if ps is not None else float("nan")
        f = Forecast(
            forecast_id=forecast_id(model_id, data_version, sid, asof_ns, d_, h_), model_id=model_id,
            data_version=data_version, label_version=label_version, scope_version=scope_version,
            calibration_version=cal_version, target_stream=sid, asof=asof_ns, issued_at=issued_ns,
            last_target_event_time=last_ev, reference_price=float("nan"), reference_time=last_ev,
            currency=mm.quote_currency if mm is not None else "UNKNOWN", return_start=return_start_text(max(d_, 0)),
            d=d_, h=h_, horizon_nominal_seconds=(bar_s * h_ if h_ > 0 and np.isfinite(bar_s) else float("nan")),
            clock=CLOCK_TARGET_BARS, status=status, context_contract=contract)
        return Prediction(f, issued_mode, reason=reason, supported_ref=sup_ref if reason else None)

    out: dict[tuple[int, int], Prediction] = {}
    member_laws: dict = {}                 # serving + seed ensemble: (target, query) -> per-member laws
    run: dict[str, dict] = {}                 # target -> {"k", "slack", "qidx", "tis"} for rows that reach the model
    hist_bad = (hist < min(min_hist, scope_hist)) if history_free else (hist != scope_hist)
    cal_known: set = set()                    # targets whose freshness used a session calendar
    tstat: dict[str, tuple] = {}              # per distinct target: (has_bar, k, slack, scope reason, status after scope)
    for ti, sid in enumerate(targets):
        ts = tstat.get(sid)
        if ts is None:
            ps = prep.streams.get(sid)
            has_bar = ps is not None and ps.available.shape[0] > 0
            k, slack, t_reason, t_status = -1, 0, None, None
            if has_bar:
                k = int(ps.available.shape[0] - 1)
                bar_ns = int(round(float(ps.bar_seconds) * 1e9))
                cal_id = getattr(prep.meta.as_of(split_stream_id(sid)[0] if "@" in sid else sid, asof_ns),
                                 "calendar_id", None)
                expected = expected_last_close(cal_id, float(ps.bar_seconds), asof_ns)
                # A known session calendar replaces the stream-gap slack: a target is current when its last close is
                # at most max_age_bars bars before the calendar's expected last close (no CALENDAR_UNKNOWN warning).
                slack = (_gap_slack_ns(ps.close_time, k, hist, bar_ns) if expected is None
                         else max(0, asof_ns - int(expected)))
                if expected is not None:
                    cal_known.add(sid)
                if abs(float(ps.bar_seconds) - scope_bar) > 1e-9:
                    t_reason = "bar_seconds"
                elif hist_bad:
                    t_reason = "history_bars"
                # an infinite limit disables its check (int(inf) would overflow)
                store_limit = math.inf if math.isinf(max_store_age) else int(max_store_age * bar_ns) + slack
                age_limit = math.inf if math.isinf(max_age) else int(max_age * bar_ns) + slack
                if asof_ns - data_as_of > store_limit:
                    t_status = "STALE_DATA"
                elif asof_ns - int(ps.close_time[k]) > age_limit:
                    t_status = "TARGET_NOT_CURRENT"
                else:
                    if history_free:         # the network reads no window: its inputs need bar k observable only
                        short = not bool(ps.obs[k]) or n_total(sid, k) < min_hist
                    else:
                        lo = max(k - scope_hist + 1, 0)
                        short = not bool(ps.obs[k]) or int(ps.obs[lo:k + 1].sum()) < int(dcfg.min_observed)
                    if short:
                        t_status = "INSUFFICIENT_HISTORY"
                    elif no_context_request and not self_only_ok:
                        t_status = "NO_CONTEXT_UNSUPPORTED"
            ts = tstat[sid] = (has_bar, k, slack, t_reason, t_status)
        has_bar, k, slack, t_reason, t_status = ts
        for qi in range(len(qs)):
            key = (ti, qi)
            if not has_bar:
                out[key] = blank(sid, qi, "UNKNOWN_TARGET")
            elif q_prob[qi] is not None:
                out[key] = blank(sid, qi, q_prob[qi], k=k)
            elif t_reason is not None or not q_in_scope[qi] or ctx_bad:
                reason = t_reason or ("dh" if not q_in_scope[qi] else "context_contract")
                out[key] = blank(sid, qi, "UNSUPPORTED_SCOPE", k=k, reason=reason)
            elif t_status is not None:
                out[key] = blank(sid, qi, t_status, k=k)
            else:
                r = run.setdefault(sid, {"k": k, "slack": slack, "qidx": [], "tis": []})
                if not r["tis"] or r["tis"][-1] != ti:
                    r["tis"].append(ti)
                if len(r["tis"]) == 1:
                    r["qidx"].append(qi)

    # ---- model pass: batches of ``chunk`` targets over the targets that have at least one admissible query ----
    if run:
        missing_peers = set(frozen).difference(visible)
        if missing_peers:
            raise ApiError(f"REL frozen peer universe is missing from the store: {sorted(missing_peers)}")
        run_sids = sorted(run)
        batch_prep = prep
        if state is not None and needs_grid:
            bounds = _peer_time_bounds(prep.streams, run_sids, pair_window, directed_cols, prep.meta)
            readers = set(ctx_sel).union(frozen)
            expand = [sid for sid, ps in prep.streams.items() if sid in readers
                      and _peer_rows(ps, bounds(sid)) > len(ps.available)
                      and state.n_bars(sid, asof_ns) > len(ps.available)]
            if expand:
                # A sparse target can span many more peer bars than pair_window.
                # Keep status/report indices relative to the original snapshots.
                try:
                    extra = state.snapshot(asof_ns, streams=expand, slot_state=False)
                except StateError as exc:
                    raise ApiError(str(exc)) from exc
                for sid, ps in extra.streams.items():
                    if (_peer_rows(ps, bounds(sid)) > len(ps.available)
                            and state.n_bars(sid, asof_ns) > len(ps.available)):
                        raise ApiError(f"peer history for {sid} is incomplete, increase FeatureState tail_bars")
                batch_prep = replace(prep, streams={**prep.streams, **extra.streams})
        dh = sorted({q_dh[qi] for r in run.values() for qi in r["qidx"]})
        d_q = np.array([a for a, _ in dh], dtype=np.int64)
        h_q = np.array([b for _, b in dh], dtype=np.int64)
        col = {x: i for i, x in enumerate(dh)}
        use_ctx = [] if (net_mode == "self" or no_context_request) else ctx_sel
        need = members_batch_need(members)  # only the context arrays the members read are built (None = the full batch)
        from .external_signals import feed_for_members
        ext_feed = feed_for_members(members, split_end_ns=int(asof_ns) + 1)
        if ext_feed is not None:
            if state is not None:
                ext_feed.bind_universe(s for s in state.streams if state.n_bars(s, asof_ns) > 0)
            else:
                ext_feed.bind_universe(s for s, ps in prep.streams.items() if len(ps.available))
        uses_external = any(getattr(getattr(m.net, "cfg", None), "external_families", ()) for m in members)
        Q = len(dh)
        hash_cache: dict = {}
        key_need = members_batch_need(members, semantic=True) if key_base is not None else need
        kctx = _key_context(prep, list(use_ctx), dcfg, key_need, scope_bar, asof_ns, ident) if key_base is not None else None
        for c0 in range(0, len(run_sids), chunk):
            sids_c = run_sids[c0:c0 + chunk]
            panel = PanelSpec("api", sids_c, list(use_ctx), scope_bar)
            items = [(s, len(batch_prep.streams[s].available) - 1, asof_ns) for s in sids_c]
            batch = build_batch(batch_prep, items, panel, d_q, h_q, dcfg, exit_before_ns=None, augment=False, placebo=False,
                                with_labels=False, need=need, external=ext_feed)
            if state is not None and fcfg.slot_season:
                # L29: a slot's latest contributing bar can be older than the tail; the state holds every slot's level
                # (the same float32 [B, Q] array the sampler builds from the full history)
                batch[SLOT_KEY] = state.slot_log_g(batch["target_sid"], d_q, h_q, asof=asof_ns)
            elif orig_counts is not None and fcfg.slot_season:
                slot_lay = getattr(prepared, "slot_layout", "auto")
                batch[SLOT_KEY] = (
                    np.stack([
                        slot_season_log_g_at_bar(
                            prepared.streams[s].slot_state,
                            prepared.streams[s].close_time,
                            float(prepared.streams[s].bar_seconds),
                            orig_counts[s] - 1,
                            d_q,
                            h_q,
                            layout=slot_lay,
                        )
                        for s in batch["target_sid"]
                    ], axis=0).astype(np.float32)
                    if len(batch["target_sid"])
                    else np.zeros((0, len(d_q)), dtype=np.float32)
                )
            order = {s: i for i, s in enumerate(batch["target_sid"])}
            B = len(sids_c)
            learned = {}
            specs = [m.art.configs.get("ternary") for m in members]
            if all(spec is not None for spec in specs):
                from .ternary import ensemble
                learned = ensemble(specs, batch, dcfg, d_q, h_q)
            scale = np.asarray(batch["scale"], dtype=np.float64)
            stack_x: dict = {}                  # stack_loglinear inputs by season flag (built once per flag)
            sc_prot = protocol_scale(prep, batch, h_q, scale) if STACK in cal_methods else None
            flat_cache, flat_support = {}, {}
            split_flat = True
            lw_p, loc_p, sc_p, diag0 = [], [], [], None
            calibrated = [] if CONFORMAL in cal_methods else None
            clamped = np.zeros((B, Q), dtype=bool)
            cal_groups = {}                     # one row-label vector per grouping rule
            mem_mix = [] if (serving is not None and len(members) > 1) else None   # per-member laws (uncertainty)
            sqf = None                          # net.sqf_knots (one member): the spline quantiles in log-return units
            # Members read the same tensors. Transfer once per target chunk,
            # as evaluate.write_records does, and keep the per-member dict private.
            shared_tb = batch_to_torch(batch, dev) if len(members) > 1 else None
            peer_signal = None
            for mi, mem in enumerate(members):
                lw, mu, sg, mult, diag = _member_predict(mem, batch, dev, d_q, h_q, np.arange(Q),
                                                           stable_cpu=stable_cpu, _torch_batch=shared_tb)
                diag0 = diag0 or diag
                clamped |= _scale_clamped(mem, mult)
                km = mu.shape[-1]
                eff = effective_scale({"scale": scale}, {"scale_mult": mult})
                if "sqf_q" in diag and len(members) == 1:
                    xi = diag["sqf_xi"]
                    xi = np.broadcast_to(xi if xi.ndim == 3 else xi[:, None, :], (B, Q, 2))
                    sqf = (diag["sqf_tau"], diag["sqf_q"] * eff[:, :, None], xi)
                params = {"weights": np.exp(lw).reshape(B * Q, km), "loc": mu.reshape(B * Q, km),
                          "scale": sg.reshape(B * Q, km), "d": np.tile(d_q, B), "h": np.tile(h_q, B)}
                if cal_methods[mi] == STACK:
                    # calibration.py stack_loglinear: the reference inputs of every target's anchor bar k (the same
                    # prepared data the network reads) and s_net in the evaluation units the record was fitted in
                    season = bool(mem.art.calibration["stack"]["season"])
                    if season not in stack_x:
                        stack_x[season] = np.repeat(stack_feature_matrix(prep, batch["target_sid"], batch["asof"], season),
                                                    Q, axis=0)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        lsn = mixture_log_std(np.exp(lw), mu, sg) + np.log(eff) - np.log(sc_prot)     # [B,Q]
                    params.update(stack_x=stack_x[season], stack_log_snet=lsn.reshape(B * Q))
                kind = mem.art.calibration.get("group_by")
                if kind not in (None, "none"):
                    if kind not in cal_groups:
                        from .calibration import row_groups

                        cal_groups[kind] = np.repeat(row_groups(kind, prep, batch["target_sid"], batch["asof"]), Q)
                    params["groups"] = cal_groups[kind]
                # flat rates feed only the conformal map (flat_history_bars is reserved for it alone)
                if cal_methods[mi] == CONFORMAL and (
                        span := mem.art.calibration.get("conformal", {}).get("flat_return_span")):
                    from .flat_return import attach_flat_rates
                    attach_flat_rates(params, flat_prepared, np.repeat(batch["target_sid"], Q), np.repeat(batch["asof"], Q),
                                      span, flat_cache, support_cache=flat_support)
                    split_flat &= bool(span.get("local") and span.get("continuous"))
                else:
                    split_flat = False
                if cal_methods[mi] == CONFORMAL and mem.art.calibration["conformal"].get("peer_reversal"):
                    from .calibration import peer_reversal_signal
                    if peer_signal is None:
                        signal = peer_reversal_signal(batch, dcfg.xs_stat_names, dcfg.xs_min_peers)
                        peer_signal = np.repeat(signal, Q)
                    params["peer_reversal"] = peer_signal
                if cal_methods[mi] == CONFORMAL and mem.art.calibration["conformal"].get("recent_interval"):
                    params["recent_interval"] = (prep, np.repeat(batch["target_sid"], Q),
                                                 np.repeat(batch["asof"], Q), mult.reshape(-1))
                cm = apply_calibration(params, cal_methods[mi], mem.art.calibration)
                lw_p.append(lw - np.log(len(members)))
                # A PIT map on probabilities is invariant to conversion to physical log-return units.
                loc_p.append(cm.loc.reshape(B, Q, km) * eff[:, :, None])
                sc_p.append(cm.scale.reshape(B, Q, km) * eff[:, :, None])
                if mem_mix is not None:
                    mem_mix.append((lw, loc_p[-1], sc_p[-1]))
                if calibrated is not None:
                    mw = cm.weights / cm.weights.sum(axis=-1, keepdims=True)
                    calibrated.append(CalibratedMixture(mw, loc_p[-1].reshape(B * Q, km),
                                                       sc_p[-1].reshape(B * Q, km), cm.recal_u, cm.recal_g,
                                                       n_grid=cm.n_grid, n_sigmas=cm.n_sigmas))
            lw, loc, scl = (np.concatenate(x, axis=-1) for x in (lw_p, loc_p, sc_p))
            w = D._return_math.get().exp(lw)
            w = w / w.sum(-1, keepdims=True)
            ok_row = (scale > 0) & np.isfinite(scale) & np.isfinite(loc).all(-1) & np.isfinite(scl).all(-1) & (scl > 0).all(-1)
            valid_rows = batch["ctx_valid"] & ~batch["econ_excl"]
            truncated = _context_truncated(batch, B)
            ctx_cols = batch.get(CONTEXT_COLS_KEY)   # with a context cap the slots hold these context columns
            # ---- the rows of this batch: (target index, query index, batch row, query column) ----
            rows: list[tuple] = []
            tinfo: dict = {}
            ctx_hex = (kctx.rows(batch["target_sid"], valid_rows, ctx_cols) if kctx is not None
                       else None)                    # forecast key: the realised context part of every batch row
            for sid in sids_c:
                r = run[sid]
                i = order[sid]
                ps = prep.streams[sid]
                k = r["k"]
                inst = split_stream_id(sid)[0]
                mm = prep.meta.as_of(inst, asof_ns)
                cur = mm.quote_currency if mm is not None else "UNKNOWN"
                n_pooled = int(diag0["n_pooled"][i])
                warn = []
                if net_mode == "placebo":
                    warn.append("PLACEBO_MODEL")
                # "xs_market": n_pooled is the peer count xs_n of a REL network; every other method: the pooled contexts
                min_pooled = rel_min_peers if str(diag0["selection_method"]) == "xs_market" else 1
                # a SELF network reads no context by design: a missing peer context is no limit of its forecast
                if net_mode != "self" and (no_context_request or n_pooled < min_pooled):
                    warn.append("NO_CONTEXT")
                if prep.meta.economic_id(inst) not in seen:
                    warn.append("UNSEEN_TARGET")
                if avail_from is not None and asof_ns < int(avail_from):
                    warn.append("RETROSPECTIVE")
                if cur == "UNKNOWN":
                    warn.append("CURRENCY_UNKNOWN")
                if bool(truncated[i]):           # the sampler cut the context universe of this row (data.context_max)
                    warn.append(CONTEXT_TRUNCATED)
                extra = [CALENDAR_UNKNOWN] if r["slack"] > 0 and sid not in cal_known else []
                if history_free and min(hist, n_total(sid, k)) < scope_hist:
                    extra.append(SHORT_HISTORY)
                if missing_src:              # L35: the ladder columns are the no-source rows (own-stream rungs, presence 0)
                    extra.append(SOURCE_MISSING)
                if ctx_cols is None:
                    hb = valid_rows[i].tobytes()
                    sel_hash = hash_cache.get(hb)
                    if sel_hash is None:
                        sel_hash = hash_cache[hb] = _ctx_hash(valid_rows[i])
                else:                        # the same hash as the uncapped batch gives when nothing was cut
                    cols_i = np.asarray(ctx_cols[i])
                    sel_hash = short_hash(np.sort(cols_i[valid_rows[i] & (cols_i >= 0)]).tolist(), 8)
                if uses_external:
                    row_ext = batch["ext"][i] if ext_feed is not None else None
                    if row_ext is None or not np.split(row_ext, 3)[1].any():
                        extra.append("EXTERNAL_SIGNAL_MISSING")
                thex = None                  # forecast key: request | target (bars, finer bars, metadata) | context
                if ctx_hex is not None and ctx_hex[i] is not None:
                    idt = ident(sid)
                    if idt is not None:
                        thex = FK.digest_hex(key_base, sid, repr(mm), str(int(idt[0])), FK.hex2(idt[1]), FK.hex2(idt[2]),
                                             ctx_hex[i])
                        if directed_cols and batch.get("xs_stat") is not None:
                            # Historical group revisions can change an edge even
                            # with identical bars and identical current groups.
                            values = np.asarray(batch["xs_stat"][i], dtype="<f4")[directed_cols]
                            thex = FK.digest_hex(thex, "directed-v1", values.tobytes().hex())
                        if uses_external:
                            signal = (ext_feed.digest_at(sid, asof_ns, features=row_ext)
                                      if ext_feed is not None else "EXTERNAL_MISSING")
                            thex = FK.digest_hex(thex, "external-v1", signal)
                tinfo[sid] = (i, int(ps.close_time[k]), float(np.exp(ps.logc[k])), float(ps.bar_seconds), cur, n_pooled,
                              int(diag0["n_attended"][i]), sel_hash, warn, extra, thex, mm)
                for ti in r["tis"]:
                    for qi in r["qidx"]:
                        j = col[q_dh[qi]]
                        if not bool(ok_row[i, j]):
                            out[(ti, qi)] = blank(sid, qi, "INSUFFICIENT_HISTORY", k=k)
                        else:
                            rows.append((ti, qi, i, j))
            if not rows:
                continue
            ii = np.array([x[2] for x in rows], dtype=np.int64)
            jj = np.array([x[3] for x in rows], dtype=np.int64)
            w_r, loc_r, scl_r = w[ii, jj], loc[ii, jj], scl[ii, jj]                 # [n, K]
            thr = np.array([np.nan if qs[x[1]].threshold_bps is None else float(qs[x[1]].threshold_bps) for x in rows])
            conf = np.array([float(qs[x[1]].confidence) for x in rows])
            row_queries = [qs[x[1]] for x in rows]
            row_pools = {}
            pit_stats = {}
            plain = np.arange(len(rows))           # rows answered by the GMM closed forms
            nums: list = [None] * len(rows)
            if calibrated is not None:
                flat = ii * Q + jj
                active_mask = np.logical_or.reduce([m.active_recal[flat] for m in calibrated])
                active = np.flatnonzero(active_mask)
                plain = np.flatnonzero(~active_mask)
                if active.size:
                    pools = PITPool([m.take(flat[active]) for m in calibrated])
                    if mem_mix is not None:
                        from .uncertainty import calibrated_rows
                        pit_stats = dict(zip(active, calibrated_rows(pools), strict=True))
                    for idx, (row, summary) in enumerate(zip(active, _pit_pool_numbers(pools, [row_queries[a] for a in active]))):
                        nums[row] = summary
                        row_pools[row] = pools.take(slice(idx, idx + 1))
            if plain.size == len(rows):
                nums = numbers_dicts(numbers_rows(D._np_log_weights(w_r), loc_r, scl_r, conf, thr), row_queries)
            elif plain.size:                        # numbers_rows is row-local: a subset gives the same rows
                sub_nums = numbers_dicts(numbers_rows(D._np_log_weights(w_r[plain]), loc_r[plain], scl_r[plain],
                                                      conf[plain], thr[plain]), [row_queries[a] for a in plain])
                for row, summary in zip(plain, sub_nums):
                    nums[row] = summary
            all_pit = len(row_pools) == len(rows)
            w_l, loc_l, scl_l = (None, None, None) if all_pit else (w_r.tolist(), loc_r.tolist(), scl_r.tolist())
            # Forecast.validate of every OK row, for all rows at once (a failing row is validated singly: it raises)
            mix_ok = (np.isfinite(w_r).all(-1) & (w_r >= 0).all(-1) & (np.abs(w_r.sum(-1) - 1.0) <= WEIGHT_SUM_TOL))
            sel_method = str(diag0["selection_method"])
            # Mixed sign conventions or label spans do not define one common tie rate.
            split_flat = split_flat and len(flat_cache) == 1
            if split_flat:
                flat_key = next(iter(flat_cache))
                flat_rates, flat_counts = flat_cache[flat_key], flat_support[flat_key]
            for n_, (ti, qi, i, j) in enumerate(rows):
                sid = targets[ti]
                q = qs[qi]
                _, last_ev, ref_price, bar_s, cur, n_pooled, n_att, sel_hash, warn, extra, thex, mm = tinfo[sid]
                wq = warn + ["UNVALIDATED_COMBINATION"] if q_unvalidated[qi] else list(warn)
                row_pool = row_pools.get(n_)
                if calibrated is not None and row_pool is None:
                    extra = [*extra, PIT_MAP_IDENTITY]
                f = Forecast(
                    forecast_id=forecast_id(model_id, data_version, sid, asof_ns, q.d, q.h), model_id=model_id,
                    data_version=data_version, label_version=label_version, scope_version=scope_version,
                    calibration_version=cal_version, target_stream=sid, asof=asof_ns, issued_at=issued_ns,
                    last_target_event_time=last_ev, reference_price=ref_price,
                    reference_time=last_ev, currency=cur, return_start=return_start_text(q.d), d=int(q.d),
                    h=int(q.h), horizon_nominal_seconds=bar_s * int(q.h), clock=CLOCK_TARGET_BARS,
                    status=STATUS_OK, n_context_pooled=n_pooled, n_context_attended=n_att,
                    selection_method=sel_method, selection_hash=sel_hash,
                    context_contract=contract, warnings=wq,
                    forecast_key=None if thex is None else FK.key_of(thex, q.d, q.h),
                    pit_pool=row_pool, weights=None if row_pool is not None else w_l[n_],
                    loc=None if row_pool is not None else loc_l[n_], scale=None if row_pool is not None else scl_l[n_])
                if not bool(mix_ok[n_]):
                    f.validate()
                nb_ = nums[n_]
                if sqf is not None and nb_ is not None:
                    # the model's spline quantile layer (raw network law: the calibration is not applied to it)
                    nb_ = {**nb_, "sqf_quantiles": {"tau": sqf[0].tolist(), "log_return": sqf[1][i, j].tolist(),
                                                    "xi_lower": float(sqf[2][i, j, 0]),
                                                    "xi_upper": float(sqf[2][i, j, 1]), "calibrated": False}}
                tie_rate = None
                if split_flat and q.d == 0 and q.h == 1 and flat_counts[i * Q + j] > 0:
                    tie_rate = float(flat_rates[i * Q + j])
                signs = tuple(map(float, learned[j][i])) if j in learned and SHORT_HISTORY not in extra else None
                out[(ti, qi)] = Prediction(f, issued_mode, numbers=nb_, _flat_rate=tie_rate,
                                           _learned_direction=signs,
                                           extra_warnings=extra + [SCALE_CLAMPED] if bool(clamped[i, j]) else list(extra),
                                           _target_meta=mm)
                if n_ in pit_stats:
                    member_laws[(ti, qi)] = pit_stats[n_]
                elif mem_mix is not None:
                    member_laws[(ti, qi)] = [(np.exp(mlw[i, j]) / np.exp(mlw[i, j]).sum(), mloc[i, j], msc[i, j])
                                             for mlw, mloc, msc in mem_mix]
            del batch, shared_tb
    preds = [out[(ti, qi)] for ti in range(len(targets)) for qi in range(len(qs))]
    if serving is not None:
        from .forecast_extras import apply_serving
        opts = dict(serving)
        if opts.get("latency_ms") is None:      # measured: the whole predict call up to here
            opts["latency_ms"] = 1e3 * (time.perf_counter() - t0_serving)
        if member_laws:
            opts["members"] = [member_laws.get((ti, qi)) for ti in range(len(targets)) for qi in range(len(qs))]
        apply_serving(preds, **opts)
    return preds


def predict_blended(artifact_path, har_record_path, store, targets, context, *, asof, queries, device="cpu",
                    har_weight=0.5, prepared=None, history_bars=None, issued_at=None, limits=None,
                    target_chunk=None):
    """Opt-in, content-identified HAR+SELF forecast; see rmf.har_ensemble_api.

    The reference must be fitted on the parent model's earlier TRAIN data.
    Default predict() and existing artifacts remain unchanged.
    """
    from .har_ensemble_api import predict_blended as _predict_blended
    return _predict_blended(artifact_path, har_record_path, store, targets, context,
                            asof=asof, queries=queries, device=device, har_weight=har_weight,
                            prepared=prepared, history_bars=history_bars,
                            issued_at=issued_at, limits=limits, target_chunk=target_chunk)


class _KeyContext:
    """The realised-context part of the forecast key (``rmf.forecast_key``) for one request: the context universe ``U``
    (the sampler's context order), with stream hashes for the valid context columns of a row and separately for the
    ``rmf.xs`` peer set (``net.rel="xs"``)."""

    def __init__(self, n: int, cid=None, valid_cid=None, xs=None, unknown: bool = False):
        self.n, self.cid, self.valid_cid, self.xs, self.unknown = n, cid, valid_cid, xs, unknown

    @staticmethod
    def _sums(mask: np.ndarray, cid: np.ndarray) -> list:
        with np.errstate(over="ignore"):                 # the set sums, modulo 2**64 (integer matmul wraps)
            s = np.asarray(mask, dtype=np.uint64) @ cid
        return [f"{int(a):016x}{int(c):016x}" for a, c in s.tolist()]

    def rows(self, target_sids, valid_rows: np.ndarray, ctx_cols) -> list:
        B = len(target_sids)
        if self.unknown:
            return [None] * B
        if self.n == 0 and self.xs is None:
            return ["-"] * B
        parts = []
        if self.valid_cid is not None:
            vr = np.asarray(valid_rows, dtype=bool).reshape(B, -1)
            if ctx_cols is None:
                mask = vr[:, :self.n]
            else:                                        # the slots hold context columns (data.context_max)
                cols = np.asarray(ctx_cols, dtype=np.int64).reshape(B, -1)
                mask = np.zeros((B, self.n), dtype=bool)
                r, c = np.nonzero(vr & (cols >= 0))
                mask[r, cols[r, c]] = True
            parts.append(["v" + x for x in self._sums(mask, self.valid_cid)])
        if self.xs is not None:
            ok, g, econ, meta, col, codes = self.xs
            insts = [split_stream_id(s)[0] for s in target_sids]
            gt = meta.category_codes_grid(insts, np.array([self.xs_asof], dtype=np.int64))[0, :, col]
            et = np.array([codes.get(meta.economic_id(i), -1) for i in insts], dtype=np.int64)
            mask = ok[None, :] & (g[None, :] == gt[:, None]) & (gt[:, None] > 0) & (econ[None, :] != et[:, None])
            parts.append(["x" + x for x in self._sums(mask, self.cid)])
        return ["|".join(p[i] for p in parts) if parts else "-" for i in range(B)]


def _key_context(prep: Prepared, use_ctx: Sequence[str], dcfg: DataConfig, need, bar_seconds: float, asof_ns: int,
                 ident) -> _KeyContext:
    """The :class:`_KeyContext` of a request (computed once; the per-row parts are set sums over ``U``)."""
    from . import xs as XS
    from .ids import CATEGORY_FIELDS

    # Context columns index only the requested universe. Frozen XS peers
    # contribute to the key independently and must not shift these indices.
    regular = sorted(set(use_ctx))
    frozen = set(dcfg.xs_peer_universe)
    valid_on = need is None or bool(set(need) - set(XS.XS_KEYS))
    U = sorted(frozen.union(regular if valid_on else ())) if frozen else regular
    if not U:
        return _KeyContext(0)
    ids = [ident(s) for s in U]
    if any(x is None for x in ids):
        return _KeyContext(len(U), unknown=True)
    cid = FK.identity_hashes(U, [x[0] for x in ids], np.stack([x[1] for x in ids]), np.stack([x[2] for x in ids]),
                             FK.TAG_PEER)
    reads_categories = need is None or "ctx_cat" in need
    xs_on = bool(getattr(dcfg, "xs_stats", False))
    if reads_categories or xs_on:
        insts = [split_stream_id(s)[0] for s in U]
        categories = prep.meta.category_codes_grid(insts, np.array([int(asof_ns)], dtype=np.int64))[0]
    valid_cid = None
    if valid_on and regular:
        # The ordinary context paths can read category embeddings and match peers on these codes.
        valid_cid = FK.mix_words([*cid.T, *categories.T], FK.TAG_CTX) if reads_categories else cid
        if frozen:
            valid_cid = valid_cid[np.searchsorted(U, regular)]
    xs = None
    if xs_on:
        col = CATEGORY_FIELDS.index(XS.group_field(str(dcfg.xs_group)))
        g = categories[:, col]
        fns = XS.fresh_ns(float(bar_seconds), float(dcfg.xs_fresh_bars))
        ok = np.zeros(len(U), dtype=bool)
        for j, s in enumerate(U):                        # rmf.xs: same bar size, last visible bar observed and fresh
            if frozen and s not in frozen:
                continue
            ps = prep.streams[s]
            n = int(ps.available.shape[0])
            ok[j] = (n > 0 and abs(float(ps.bar_seconds) - float(bar_seconds)) <= XS.BAR_TOL and bool(ps.obs[n - 1])
                     and int(asof_ns) - int(ps.close_time[n - 1]) <= fns)
        ok &= g > XS.UNKNOWN
        codes: dict = {}
        econ = np.array([codes.setdefault(prep.meta.economic_id(i), len(codes)) for i in insts], dtype=np.int64)
        xs = (ok, g, econ, prep.meta, col, codes)
    kc = _KeyContext(len(regular), cid, valid_cid, xs)
    kc.xs_asof = int(asof_ns)
    return kc


def train_relational(self_artifact, config: Mapping, out_dir, *, device: str, store=None, **kw) -> dict:
    """Stage C of LATVORA-1: fit the per-market relational loadings on a frozen SELF artifact and write
    the REL artifact; returns the JSON-able report.  A facade of :func:`rmf.relational.train_relational` (see there for
    the contract and the further keyword arguments ``prepared`` / ``weights`` / ``meta``)."""
    from .relational import train_relational as _train_relational

    return _train_relational(self_artifact, config, out_dir, device=device, store=store, **kw)


# ====================================================================================================================
# Multi-resolution pool
# ====================================================================================================================
POOL_RULE = "equal_weight_union_v1"
POOL_GROUP_SKIPPED = "POOL_GROUP_SKIPPED"            # a configured group did not contribute to an OK pooled row
POOL_REFERENCE_MISMATCH = "POOL_REFERENCE_MISMATCH"  # contributing groups report different closes at the same reference time
# why a group did not contribute (``PoolGroupRow.skip``)
SKIP_STATUS = "status"                               # the group's own ``predict`` row is not OK (its status / reason)
SKIP_HORIZON = "horizon_not_bar_multiple"            # horizon_seconds / bar_seconds is not a positive integer
SKIP_DELAY = "delay_not_bar_multiple"                # delay_seconds / bar_seconds is not a non-negative integer
SKIP_REFERENCE = "reference_time"                    # OK, but its return starts at another bar close than the pool's
SKIP_CURRENCY = "currency"                           # OK and aligned, but quoted in another currency
SKIP_TARGET_CONTRACT = "target_contract"              # OK groups disagree on the identity or price/clock contract
SKIP_QUERY = "query"                                 # the pooled query itself is malformed (no group was asked)
SKIP_ROUTING = "routing"                             # the horizon lies outside the group's own (h_min, h_max) seconds
_NUMBER_KEYS = ("expected_return_pct", "expected_return_bps", "median_return_bps", "p_up", "p_down", "p_above_threshold",
                "threshold_bps", "interval", "return_std_bps")
_GROUP_LOCAL_KEYS = ("data_version", "target_stream", "d", "h", "n_context_pooled", "n_context_attended", "selection_method",
                     "selection_hash", "context_contract")


def pool_model_id(model_ids: Sequence[str]) -> str:
    """Identity of a pooled mixture: the model's own id when ONE group makes the numbers, else a hash of the rule and the
    sorted group ids. The union uses a canonical contributor order."""
    ids = [str(x) for x in model_ids]
    if len(ids) == 1:
        return ids[0]
    return "pool:" + short_hash({"rule": POOL_RULE, "models": sorted(ids)}, 24)


def pool_forecast_id(model_id: str, instrument: str, asof_ns: int, delay_seconds: float, horizon_seconds: float) -> str:
    return f"{model_id[:12]}:{instrument}:{int(asof_ns)}:{float(delay_seconds):g}s:{float(horizon_seconds):g}s"


def _bar_multiple(seconds: float, bar_seconds: float) -> int | None:
    """``seconds / bar_seconds`` if it is an integer (relative tolerance 1e-9), else None."""
    n = float(seconds) / float(bar_seconds)
    if not np.isfinite(n):
        return None
    r = round(n)
    return int(r) if abs(n - r) <= 1e-9 * max(1.0, abs(n)) else None


def _instrument(target) -> str:
    if not isinstance(target, str) or not target:
        raise ApiError("pool targets are instrument ids (or stream ids, whose '@bar_seconds' suffix is dropped)")
    return split_stream_id(target)[0] if "@" in target else target


def _is_num(x) -> bool:
    if not isinstance(x, (int, float, np.integer, np.floating)) or isinstance(x, bool):
        return False
    try:
        return bool(np.isfinite(float(x)))
    except OverflowError:
        return False


@dataclass
class PoolGroupRow:
    """One group's answer to one pooled row."""
    group: int
    model_id: str
    bar_seconds: float
    n_members: int
    target_stream: str
    d: int | None
    h: int | None
    status: str
    reason: str | None = None
    prediction: Prediction | None = None      # the group's unchanged ``predict`` row (None when the group was not asked)
    contributed: bool = False
    skip: str | None = None
    _law_order: str | None = field(default=None, repr=False, compare=False, init=False)

    def event_contract(self) -> dict:
        """Reference and label contract of a contributing forecast in its own target-bar clock."""
        f = self.prediction.forecast
        return {"target_stream": f.target_stream, "clock": f.clock, "d": f.d, "h": f.h,
                "label_version": f.label_version, "reference_time_ns": f.reference_time,
                "reference_price": f.reference_price, "currency": f.currency}

    def to_dict(self, include_distribution: bool = False, *, include_event: bool = False) -> dict:
        p = self.prediction
        f = p.forecast if p is not None else None
        ok = f is not None and f.status == STATUS_OK
        out = {"group": self.group, "model_id": self.model_id, "bar_seconds": self.bar_seconds, "n_members": self.n_members,
               "target_stream": self.target_stream, "d": self.d, "h": self.h, "status": self.status, "reason": self.reason,
               "contributed": self.contributed, "skip": self.skip,
               "forecast_id": f.forecast_id if f is not None else None,
               "forecast_key": f.forecast_key if f is not None else None,
               "data_version": f.data_version if f is not None else None,
               "last_target_event_time": _bar_time(f.last_target_event_time, f.status) if f is not None else None,
               "reference_time": _bar_time(f.reference_time, f.status) if f is not None else None,
               "reference_price": f.reference_price if ok else None, "currency": f.currency if f is not None else None,
               "n_context_pooled": f.n_context_pooled if ok else None,
               "n_context_attended": f.n_context_attended if ok else None,
               "selection_method": f.selection_method if ok else None, "warnings": p.warnings if p is not None else []}
        if include_event and self.contributed:
            out["event"] = self.event_contract()
        if include_distribution and ok and self.contributed:
            out["distribution"] = f.distribution_dict()
        return out


@dataclass
class PoolPrediction:
    """One pooled row (target x horizon).  ``fields`` holds the ``Prediction.to_dict`` keys of the pooled row (numbers only
    when OK); ``weights/loc/scale`` are the union mixture (log-return units), ``groups`` every configured group's answer."""
    target: str
    delay_seconds: float
    horizon_seconds: float
    fields: dict
    groups: list
    numbers: dict | None = None
    weights: list | None = None
    loc: list | None = None
    scale: list | None = None
    pooling_rule: str = POOL_RULE
    pit_pool: PITPool | None = field(default=None, repr=False, kw_only=True)

    def distribution_dict(self) -> dict:
        if self.pit_pool is not None:
            return self.pit_pool.as_dict()
        return {"type": "gmm_v1", "weights": list(self.weights), "loc": list(self.loc), "scale": list(self.scale)}

    @property
    def status(self) -> str:
        return self.fields["status"]

    @property
    def warnings(self) -> list:
        return list(self.fields["warnings"])

    @property
    def model_id(self) -> str:
        return self.fields["model_id"]

    @property
    def event_alignment(self) -> str | None:
        return self.fields.get("event_alignment")

    @property
    def contributors(self) -> list:
        return sorted((g for g in self.groups if g.contributed), key=_pool_member_order)

    @property
    def learned_direction_probabilities(self) -> dict | None:
        """Pool only supported forecasts for the same event."""
        if self.status != STATUS_OK or self.event_alignment == "UNVERIFIED":
            return None
        contributors = self.contributors
        if not contributors:
            return None
        weights = (self.numbers or {}).get("group_weights", [1. / len(contributors)] * len(contributors))
        total = np.zeros(3)
        for group, weight in zip(contributors, weights, strict=True):
            if weight == 0:
                continue
            p = group.prediction.learned_direction_probabilities
            if p is None:
                return None
            total += weight * np.array([p["p_up"], p["p_flat"], p["p_strict_down"]])
        return dict(zip(("p_up", "p_flat", "p_strict_down"), map(float, total)))

    def to_dict(self, include_distribution: bool = False, *, include_learned_direction: bool = False) -> dict:
        out = dict(self.fields)
        if include_learned_direction:
            out["learned_direction_probabilities"] = self.learned_direction_probabilities
        out["warnings"] = list(out["warnings"])
        out.update({"target": self.target, "delay_seconds": self.delay_seconds, "horizon_seconds": self.horizon_seconds,
                    "pooling_rule": self.pooling_rule, "pool_model_ids": [g.model_id for g in self.contributors],
                    "pool_groups": [g.to_dict(include_distribution, include_event=self.event_alignment is not None)
                                    for g in self.groups]})
        if include_distribution and self.status == STATUS_OK:
            out["distribution"] = self.distribution_dict()
        return out


def _pool_states(state, gspec) -> dict:
    """``predict_pool(state=...)`` checked: ``{float bar_seconds: FeatureState}`` whose every key is a group's bar size
    and whose every state holds streams of that bar size (or none at all)."""
    if state is None:
        return {}
    if not isinstance(state, Mapping):
        raise ApiError("state is a mapping {bar_seconds: rmf.state.FeatureState}")
    out: dict = {}
    for k, st in state.items():
        try:
            bar = float(k)
        except (TypeError, ValueError):
            raise ApiError(f"state keys are bar sizes in seconds, got {k!r}") from None
        if bar in out:
            raise ApiError(f"state: bar size {bar:g} is given twice")
        if not isinstance(st, FeatureState):
            raise ApiError(f"state[{bar:g}] must be a rmf.state.FeatureState, got {type(st).__name__}")
        sizes = st.bar_sizes
        if sizes and not any(abs(b - bar) <= 1e-9 for b in sizes):
            raise ApiError(f"state[{bar:g}] holds streams of bar sizes {sorted(sizes)}, not {bar:g}")
        out[bar] = st
    bars = {g["bar"] for g in gspec}
    extra = sorted(b for b in out if b not in bars)
    if extra:
        raise ApiError(f"state has bar sizes {extra} that no group serves (groups: {sorted(bars)})")
    return out


def _route_of(gi: int, g) -> tuple | None:
    """``(h_min_seconds, h_max_seconds)`` of a pool group (its 4th element), or None = every horizon."""
    if len(g) < 4 or g[3] is None:
        return None
    try:
        lo, hi = (float(x) for x in g[3])
    except (TypeError, ValueError):
        raise ApiError(f"group {gi}: the routing range is (h_min_seconds, h_max_seconds)") from None
    if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 <= lo <= hi):
        raise ApiError(f"group {gi}: the routing range needs 0 <= h_min_seconds <= h_max_seconds, got {g[3]!r}")
    return lo, hi


def _routing_blank_fields(hsec, asof_ns: int, issued_ns: int, issued_mode: str) -> dict:
    """Top-level fields of a pooled row no group is routed to: ``UNSUPPORTED_SCOPE`` (reason ``routing``), no identity of
    a model (none was asked) and no number."""
    out = {"forecast_id": None, "forecast_key": None, "model_id": None, "horizon_nominal_seconds": hsec,
           "clock": CLOCK_TARGET_BARS,
           "status": "UNSUPPORTED_SCOPE", "warnings": [], "reason": SKIP_ROUTING, "supported_ref": None,
           "asof": _iso(asof_ns), "issued_at": _iso(issued_ns), "issued_mode": issued_mode}
    out.update({k: None for k in ("data_version", "target_stream", "last_target_event_time", "reference_price",
                                  "reference_time", "currency", "return_start", "d", "h", "n_context_pooled",
                                  "n_context_attended", "selection_method", "selection_hash", "context_contract")})
    out.update({k: None for k in _NUMBER_KEYS})
    return out


def predict_pool(groups, targets: Sequence[str], *, asof, horizon_seconds: Sequence[float], device: str,
                 delay_seconds: float = 0.0, threshold_bps: float | None = None, confidence: float = 0.8, issued_at=None,
                 limits: Mapping | None = None, sources: Mapping | None = None, scope_mode: str | None = None,
                 target_chunk: int | None = None, state: Mapping | None = None,
                 stable_cpu: bool = False, _prefer_coarsest: bool = False,
                 member_weights: Sequence[float] | None = None, registry=None,
                 require_promoted: bool = False) -> list[PoolPrediction]:
    """Equal-weight multi-resolution pool of ``predict`` answers; one ``PoolPrediction`` per (target, horizon), request order.

    ``member_weights`` (opt-in; default None = ``equal_weight_union_v1``): one non-negative weight per group (e.g.
    ``uncertainty.crps_stack(...)["weights"]`` or a ``Hedge`` state), renormalised over the groups that contribute to
    a row; the pool is then ``uncertainty.weighted_union`` of the group laws (rule ``weighted_union_v1``).

    ``groups``: a non-empty list of ``(artifacts, store)``, ``(artifacts, store, context)`` or ``(artifacts, store,
    context, (h_min_seconds, h_max_seconds))``; ``artifacts`` as in
    ``predict`` (a path, a seed-ensemble list or loaded members; its bar size is the artifact's ``target_bar_seconds``),
    ``store`` a Store directory or ``Store`` holding that bar size, ``context`` as in ``predict`` (default None).
    The optional 4th element is the group's horizon ROUTING range in seconds (None = every horizon): for a well-formed
    horizon outside it the group is not asked and appears in the row's groups with ``skip = "routing"`` (status
    ``UNSUPPORTED_SCOPE``, reason ``routing``); that is the caller's design, not a failure, so such a group neither
    raises ``POOL_GROUP_SKIPPED`` nor counts as a configured group of that row (the row is the one a pool of the routed
    groups alone gives); a row no group is routed to is ``UNSUPPORTED_SCOPE`` (reason ``routing``) without identity or
    numbers.  ``scope_mode`` / ``target_chunk``: handed to every group's ``predict``.
    ``targets``: instrument ids (a stream id's ``@bar_seconds`` suffix is dropped); group g reads stream
    ``<instrument>@<bar_seconds of g>``. ``horizon_seconds`` / ``delay_seconds`` are nominal and translate to bar
    counts for each group, starting from the last target bar visible at ``asof``. Each group counts its own observed
    future bars. ``threshold_bps`` / ``confidence`` / ``issued_at`` / ``limits``: as the ``Query`` fields / ``predict``.
    ``sources``: as ``predict`` (``{bar_seconds: Store | store directory}``), handed to every group; a group opens only the
    ladder sources its own artifact requires.
    ``state``: ``{bar_seconds: rmf.state.FeatureState}`` -- the warm path per resolution (module docstring, "Warm state"):
    a group whose bar size has an entry is served by ``predict(..., state=that state)`` (its ``store`` element must then
    be None; the state already holds that group's ladder sources, so ``sources`` is not read for it), every other group
    by its store.  A state must hold streams of its key's bar size (an empty state is allowed: UNKNOWN_TARGET rows), and
    every key must be the bar size of a group.  The rows are those of the store path at the same as-of, field by field
    (``data_version`` is the state's own, as for ``predict``).

    Per group and horizon: ``h = horizon_seconds / bar_seconds`` must be a positive integer and ``d = delay_seconds /
    bar_seconds`` a non-negative integer, else the group is skipped (``skip`` = ``horizon_not_bar_multiple`` /
    ``delay_not_bar_multiple``, status ``UNSUPPORTED_SCOPE``); otherwise the group answers ``Query(d, h)`` through the
    unchanged ``predict`` at the SAME ``asof`` (its own scope / freshness / history rules; a non-OK row skips the group with
    ``skip = "status"``).  Alignment: among the OK groups the pool's return starts at the LATEST reference time (the close of
    bar k; freshest information); an OK group whose bar k closed earlier forecasts another interval and is skipped
    (``skip = "reference_time"``), as is an aligned group quoted in another currency (``skip = "currency"``).
    A known target contract conflict among OK groups gives ``UNSUPPORTED_SCOPE`` with reason ``target_contract``.

    Pooling (``equal_weight_union_v1``): with G contributing groups, the union mixture holds every component of every
    contributing group's (already seed-unioned, calibrated) log-return mixture with its weight divided by G; every output
    number is computed from the union exactly as ``predict`` computes it (``_numbers``).  One contributor: the row equals that
    group's ``predict`` row (same identity, same numbers).  Several: ``model_id = pool_model_id(contributor ids)``,
    ``forecast_id = pool_forecast_id(...)``, the group-local fields (``d, h, target_stream, data_version``, context trace) are
    None at the top level and given per group in ``groups``; reference price / time / currency are those of the first
    contributor.  Warnings: the contributors' warnings (order kept, no repeats) + ``POOL_GROUP_SKIPPED`` if any configured
    group did not contribute + ``POOL_REFERENCE_MISMATCH`` if contributors' reference prices differ (relative > 1e-6).
    Contributors at different bar sizes give ``event_alignment="UNVERIFIED"`` and ``POOL_EVENT_ALIGNMENT_UNVERIFIED``:
    their reference closes align, while their entry and exit bars can differ. Each contributing group exposes its event
    contract. Actual endpoint times are unknown when issuing the forecast.
    No contributor: the row is not OK and carries no number; its status is the status reached furthest in the section 14
    order by a group that ``predict`` was asked (first group on ties; only when no group could be asked, the bar-multiple
    skip ``UNSUPPORTED_SCOPE``), with that group's ``reason``; a malformed pooled query (horizon <= 0, delay < 0, bad
    threshold / confidence) is ``UNSUPPORTED_QUERY`` without asking any group.  ``asof`` / ``issued_at`` / ``issued_mode``
    of every row are the pool's (one call = one issue time, taken after every group answered when ``issued_at`` is None).
    """
    if isinstance(targets, (str, bytes)):
        raise ApiError("targets is a list of instrument ids")
    if isinstance(horizon_seconds, (str, bytes)):
        raise ApiError("horizon_seconds must be a number or a sequence of numbers")
    insts = [_instrument(t) for t in targets]
    hs_req = [horizon_seconds] if isinstance(horizon_seconds, (int, float, np.integer, np.floating)) else list(horizon_seconds)
    if not insts or not hs_req:
        raise ApiError("targets and horizon_seconds must not be empty")
    if isinstance(groups, (str, bytes, os.PathLike)) or not groups:
        raise ApiError("groups is a non-empty list of (artifacts, store[, context])")
    if member_weights is not None:
        try:
            supplied = tuple(member_weights)
        except TypeError as exc:
            raise ApiError("member_weights needs one number per group") from exc
        if (len(supplied) != len(groups) or not all(_is_num(w) and w >= 0 for w in supplied)
                or not any(w > 0 for w in supplied)):
            raise ApiError("member_weights needs one finite non-negative number per group, not all zero")
        member_weights = np.asarray(supplied, dtype=np.float64)
    # checked before any group loads its models (a group that predicts nothing would not see them)
    if target_chunk is not None and (isinstance(target_chunk, (bool, np.bool_))
                                     or not isinstance(target_chunk, (int, np.integer)) or int(target_chunk) < 1):
        raise ApiError(f"target_chunk must be an integer >= 1, got {target_chunk!r}")
    if not isinstance(stable_cpu, bool):
        raise ApiError("stable_cpu must be bool")
    asof_ns = _to_ns(asof)
    now_ns = time.time_ns()
    issued_req = None if issued_at is None else _to_ns(issued_at)
    if (now_ns if issued_req is None else issued_req) < asof_ns:
        raise ApiError("issued_at is before asof (a forecast cannot be issued before its information cut)")
    dev = resolve_device(device)
    if stable_cpu and dev.type != "cpu":
        raise ApiError("stable_cpu requires device='cpu'")
    gspec = []
    for gi, g in enumerate(groups):
        if not isinstance(g, (tuple, list)) or len(g) not in (2, 3, 4):
            raise ApiError(f"group {gi}: expected (artifacts, store[, context[, (h_min_seconds, h_max_seconds)]])")
        route = _route_of(gi, g)
        members = load_members(g[0], dev)
        if require_promoted:                     # every group's members: the live precondition of predict
            _require_promoted(registry, members)
        gspec.append({"members": members, "store": g[1], "context": g[2] if len(g) >= 3 else None,
                      "bar": float(members[0].art.scope["supported"][0]["target_bar_seconds"]),
                      "model_id": ensemble_model_id(members), "order": _pool_law_order(members),
                      "route": route, "state": None})
    states = _pool_states(state, gspec)
    for gi, g in enumerate(gspec):
        st = states.get(g["bar"])
        if st is not None:
            if g["store"] is not None:
                raise ApiError(f"group {gi}: a store and a state (state[{g['bar']:g}]) were both given; give one")
            g["state"] = st
        elif g["store"] is None:
            raise ApiError(f"group {gi}: no store and no state for bar size {g['bar']:g}")

    qbase = Query(0, 1, threshold_bps=threshold_bps, confidence=confidence)
    qprob = _query_problem(qbase)
    delay_ok = _is_num(delay_seconds) and float(delay_seconds) >= 0.0
    row_prob = [qprob or (None if delay_ok and _is_num(h) and float(h) > 0.0 else "UNSUPPORTED_QUERY") for h in hs_req]

    cells: list[dict] = []          # per group: horizon index -> (d, h) or skip code
    for gi, g in enumerate(gspec):
        cg: dict = {}
        contract = _dh_scope(g["members"], scope_mode) if _prefer_coarsest else None
        for hi, hsec in enumerate(hs_req):
            if row_prob[hi] is not None:
                continue
            if g["route"] is not None and not (g["route"][0] <= float(hsec) <= g["route"][1]):
                cg[hi] = SKIP_ROUTING                   # not asked: outside the group's routing range
                continue
            if member_weights is not None and member_weights[gi] == 0:
                # No call to predict, no feature reads, no claim on routing.
                cg[hi] = "zero_weight"
                continue
            h = _bar_multiple(hsec, g["bar"])
            d = _bar_multiple(delay_seconds, g["bar"])
            if h is None or h < 1:
                cg[hi] = SKIP_HORIZON
            elif d is None or d < 0:
                cg[hi] = SKIP_DELAY
            elif contract is not None and not _dh_supported(d, h, *contract):
                cg[hi] = "dh"
            else:
                cg[hi] = (d, h)
        cells.append(cg)

    if _prefer_coarsest:
        priority = sorted(range(len(gspec)), key=lambda gi: gspec[gi]["bar"], reverse=True)
        for hi, problem in enumerate(row_prob):
            if problem is not None:
                continue
            winner = next((gi for gi in priority if isinstance(cells[gi][hi], tuple)), None)
            if winner is not None:
                for gi, cg in enumerate(cells):
                    if gi != winner:
                        cg[hi] = SKIP_ROUTING

    # ---- each group answers its admitted cells through predict (one call per group) ----
    answers: list[dict] = []        # per group: (target index, (d, h)) -> Prediction
    for g, cg in zip(gspec, cells):
        dh = sorted({v for v in cg.values() if isinstance(v, tuple)})
        ans: dict = {}
        if dh:
            preds = predict(g["members"], g["store"], [stream_id(i, g["bar"]) for i in insts], g["context"], asof=asof_ns,
                            queries=[Query(d, h, threshold_bps=threshold_bps, confidence=confidence) for d, h in dh],
                            device=device, issued_at=issued_at, limits=limits,
                            sources=None if g["state"] is not None else sources, scope_mode=scope_mode,
                            target_chunk=target_chunk, state=g["state"], stable_cpu=stable_cpu)
            for ti in range(len(insts)):
                for qi, x in enumerate(dh):
                    ans[(ti, x)] = preds[ti * len(dh) + qi]
        answers.append(ans)
    issued_ns = issued_req if issued_req is not None else time.time_ns()
    issued_mode = ISSUED_LIVE if issued_req is None or issued_ns >= now_ns - 1 else ISSUED_RETRO

    out: list[PoolPrediction] = []
    for ti, inst in enumerate(insts):
        for hi, hsec in enumerate(hs_req):
            rows: list[PoolGroupRow] = []
            routed_out: list[PoolGroupRow] = []
            for gi, g in enumerate(gspec):
                base = dict(group=gi, model_id=g["model_id"], bar_seconds=g["bar"], n_members=len(g["members"]),
                            target_stream=stream_id(inst, g["bar"]))
                if row_prob[hi] is not None:
                    rows.append(PoolGroupRow(**base, d=None, h=None, status=row_prob[hi], skip=SKIP_QUERY))
                    continue
                c = cells[gi][hi]
                if c == SKIP_ROUTING:
                    routed_out.append(PoolGroupRow(**base, d=None, h=None, status="UNSUPPORTED_SCOPE", reason=c, skip=c))
                    continue
                if not isinstance(c, tuple):
                    rows.append(PoolGroupRow(**base, d=None, h=None, status="UNSUPPORTED_SCOPE", reason=c, skip=c))
                    continue
                p = answers[gi][(ti, c)]
                rows.append(PoolGroupRow(**base, d=c[0], h=c[1], status=p.status, reason=p.reason, prediction=p,
                                         skip=None if p.status == STATUS_OK else SKIP_STATUS))
                rows[-1]._law_order = g["order"]
            hval = float(hsec) if _is_num(hsec) else hsec
            if not rows:                                # no group is routed to this horizon
                out.append(PoolPrediction(inst, delay_seconds, hval, _routing_blank_fields(hval, asof_ns, issued_ns,
                                                                                         issued_mode), routed_out))
                continue
            # the row of the ROUTED groups alone (ids and group count as if only they had been configured)
            row = _pool_row(inst, hval, delay_seconds, rows, qbase, asof_ns, issued_ns, issued_mode,
                            pool_model_id([r.model_id for r in rows]), len(rows), member_weights=member_weights)
            if routed_out:
                row.groups = sorted(list(row.groups) + routed_out, key=lambda r: r.group)
            out.append(row)
    return out


def _pool_law_order(members) -> str:
    ids = sorted(member_order_key(m)[0] for m in members)
    return ids[0] if len(ids) == 1 else "ens:" + short_hash(ids, 24)


def _pool_member_order(row) -> tuple:
    forecast = row.prediction.forecast
    return (row.bar_seconds, getattr(row, "_law_order", None) or row.model_id, row.model_id,
            forecast.forecast_key or "", forecast.selection_hash, forecast.data_version)


def _conflicting_target_contract(rows) -> bool:
    known = [m for r in rows if (m := r.prediction._target_meta) is not None]
    for attr in ("economic_id", "asset_class", "venue", "calendar_id", "price_adjustment", "roll_policy"):
        values = {value for m in known
                  if (value := getattr(m, attr, None)) is not None and str(value) and str(value).lower() != "unknown"}
        if len(values) > 1:
            return True
    return False


def _pool_row(inst, hsec, delay_seconds, rows, qbase, asof_ns, issued_ns, issued_mode, all_id, n_groups, *,
              member_weights=None) -> PoolPrediction:
    eligible = rows
    if member_weights is not None:
        # Only a member with mass can set the reference time or constrain the target contract.
        eligible = [r for r in rows if member_weights[r.group] > 0]
        for r in rows:
            if member_weights[r.group] == 0:
                r.skip = "zero_weight"
        if not eligible:
            fields = _routing_blank_fields(hsec, asof_ns, issued_ns, issued_mode)
            fields["reason"] = "zero_weight"
            return PoolPrediction(inst, delay_seconds, hsec, fields, rows)
    ok = [r for r in eligible if r.status == STATUS_OK]
    pool_time = {"asof": _iso(asof_ns), "issued_at": _iso(issued_ns), "issued_mode": issued_mode}
    if not ok:
        asked = [r for r in eligible if r.prediction is not None] or eligible
        decide = max(asked, key=lambda r: (STATUS_CODES.index(r.status), -r.group))
        if n_groups == 1 and decide.prediction is not None:
            fields = decide.prediction.to_dict()
        else:
            valid_times = _is_num(delay_seconds) and _is_num(hsec)
            fields = {"forecast_id": pool_forecast_id(all_id, inst, asof_ns, delay_seconds, hsec) if valid_times else None,
                      "forecast_key": None, "model_id": all_id, "data_version": None,
                      "target_stream": decide.target_stream if n_groups == 1 else None,
                      "last_target_event_time": None, "reference_price": None, "reference_time": None, "currency": None,
                      "return_start": None, "d": decide.d if n_groups == 1 else None,
                      "h": decide.h if n_groups == 1 else None,
                      "horizon_nominal_seconds": hsec if _is_num(hsec) else None, "clock": CLOCK_TARGET_BARS,
                      "status": decide.status, "n_context_pooled": None, "n_context_attended": None,
                      "selection_method": None, "selection_hash": None, "context_contract": None, "warnings": []}
            if decide.status == "UNSUPPORTED_SCOPE":
                fields["reason"] = decide.reason
                fields["supported_ref"] = decide.prediction.supported_ref if decide.prediction is not None else None
            for k in _NUMBER_KEYS:
                fields[k] = None
        fields.update(pool_time)
        return PoolPrediction(inst, delay_seconds, hsec, fields, rows)

    if _conflicting_target_contract(ok):
        for r in ok:
            r.skip = SKIP_TARGET_CONTRACT
        fields = _routing_blank_fields(hsec, asof_ns, issued_ns, issued_mode)
        fields.update(model_id=all_id, forecast_id=pool_forecast_id(all_id, inst, asof_ns, delay_seconds, hsec),
                      reason=SKIP_TARGET_CONTRACT, warnings=[POOL_GROUP_SKIPPED])
        return PoolPrediction(inst, delay_seconds, hsec, fields, rows)

    # ---- alignment: the pool's return starts at the latest reference time among the OK groups ----
    ref = max(int(r.prediction.forecast.reference_time) for r in ok)
    cur = None
    for r in sorted(ok, key=_pool_member_order):
        f = r.prediction.forecast
        if int(f.reference_time) != ref:
            r.skip = SKIP_REFERENCE
        elif cur is not None and f.currency != cur:
            r.skip = SKIP_CURRENCY
        else:
            cur = f.currency if cur is None else cur
            r.contributed = True
    con = sorted((r for r in rows if r.contributed), key=_pool_member_order)
    G = len(con)
    # Resolution weights are independent of the number of seeds in each resolution.
    gw = None
    if member_weights is not None:
        raw = np.asarray([member_weights[r.group] for r in con], dtype=np.float64)
        if not np.any(raw > 0):
            raise ApiError("member_weights are all zero over the contributing groups")
        gw = raw / raw.max()
        gw /= gw.sum()
        if np.any((raw > 0) & (gw == 0)):
            raise ApiError("member_weights underflow after normalization")
    forecasts = [r.prediction.forecast for r in con]
    if G == 1:
        # One contributor: its own predict row, numbers and distribution (no recomputation).
        f0 = forecasts[0]
        nums = copy.deepcopy(con[0].prediction.numbers)
        distribution = ({"pit_pool": pool_for_forecast(f0)} if f0.pit_pool is not None else
                        {"weights": list(f0.weights), "loc": list(f0.loc), "scale": list(f0.scale)})
    elif any(f.pit_pool is not None for f in forecasts):
        pools = [pool_for_forecast(f) for f in forecasts]
        if gw is None:
            pit_pool = PITPool.union(pools)
        else:
            active = [(p, w) for p, w in zip(pools, gw) if w > 0]
            pit_pool = PITPool([m for p, _ in active for m in p.members],
                               [w * v for p, w in active for v in p.weights])
        distribution = {"pit_pool": pit_pool}
        nums = _pit_pool_numbers(pit_pool, [qbase])[0]
    elif gw is not None:
        from .uncertainty import weighted_union
        w, loc, scl = weighted_union([(np.asarray(f.weights, dtype=np.float64).reshape(1, -1),
                                       np.asarray(f.loc, dtype=np.float64).reshape(1, -1),
                                       np.asarray(f.scale, dtype=np.float64).reshape(1, -1)) for f in forecasts], gw)
        w, loc, scl = w[0], loc[0], scl[0]
        check_mixture(w, loc, scl)
        distribution = {"weights": w.tolist(), "loc": loc.tolist(), "scale": scl.tolist()}
        nums = _numbers(D._np_log_weights(w), loc, scl, qbase)
    else:
        w = np.concatenate([np.asarray(f.weights, dtype=np.float64) / G for f in forecasts])
        loc = np.concatenate([np.asarray(f.loc, dtype=np.float64) for f in forecasts])
        scl = np.concatenate([np.asarray(f.scale, dtype=np.float64) for f in forecasts])
        check_mixture(w, loc, scl)
        distribution = {"weights": w.tolist(), "loc": loc.tolist(), "scale": scl.tolist()}
        nums = _numbers(D._np_log_weights(w), loc, scl, qbase)
    if gw is not None:
        nums["group_weights"] = gw.tolist()
        distribution["pooling_rule"] = "weighted_union_v1"
    fields = con[0].prediction.to_dict()
    fields.update({k: nums[k] for k in _NUMBER_KEYS})
    warn: list = []
    for r in con:
        warn += [x for x in r.prediction.warnings if x not in warn]
    if any(not r.contributed for r in rows):
        warn.append(POOL_GROUP_SKIPPED)
    prices = np.array([r.prediction.forecast.reference_price for r in con], dtype=np.float64)
    if G > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.abs(prices / prices[0] - 1.0)
        if not (np.isfinite(rel).all() and float(rel.max()) <= 1e-6):    # a zero / NaN price is a mismatch too
            warn.append(POOL_REFERENCE_MISMATCH)
    if abs(float(con[0].bar_seconds) - float(con[-1].bar_seconds)) > 1e-9:
        # Mixed bar sizes stay UNVERIFIED at issue: a missing fine bar moves the fine member's exit (h bars ahead) off
        # the coarse close, which no as-of information can rule out (tests/test_pool_event_alignment.py, missing_hour).
        fields["event_alignment"] = "UNVERIFIED"
        warn.append(POOL_EVENT_ALIGNMENT_UNVERIFIED)
    fields["warnings"] = warn
    if G > 1:
        pid = pool_model_id([r.model_id for r in con])
        fields.update({k: None for k in _GROUP_LOCAL_KEYS})
        # These optional member outputs describe only the first distribution.
        for key in ("sqf_quantiles", "serving"):
            fields.pop(key, None)
        mkeys = [r.prediction.forecast.forecast_key for r in con]
        owner = POOL_RULE
        if gw is not None:
            rule = distribution["pooling_rule"]
            weighted_ids = sorted((r.model_id, float(w)) for r, w in zip(con, gw))
            pid = "pool:" + short_hash({"rule": rule, "members": weighted_ids}, 24)
            owner = rule + ":" + short_hash(sorted((k or "", float(w)) for k, w in zip(mkeys, gw)), 24)
        fields.update({"model_id": pid, "forecast_id": pool_forecast_id(pid, inst, asof_ns, delay_seconds, hsec),
                       "forecast_key": (FK.pool_key("pool", owner, mkeys, delay_seconds, hsec)
                                        if all(k is not None for k in mkeys) else None),
                       "horizon_nominal_seconds": hsec,
                       "return_start": ("close of bar k" if float(delay_seconds) == 0.0
                                        else f"close of bar k + {float(delay_seconds):g} s")})
    fields.update(pool_time)
    return PoolPrediction(inst, delay_seconds, hsec, fields, rows, numbers=nums, **distribution)
