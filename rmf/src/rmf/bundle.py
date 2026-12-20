"""Bundle: the product layer over per-resolution members.

A bundle is a small JSON manifest (no pickle, written atomically, never overwritten) that names per-resolution members
(each a seed ensemble of ``model.rmf`` artifacts at one bar size), the pooling rule and the routing:

    {"schema": "rmf-bundle/v1", "bundle_id", "variant", "pool_rule": "equal_weight_union_v1", "core_version",
     "package_version", "created_at",
     "members": [{"bar_seconds", "model_id" (the member's ensemble id), "model_ids" (seeds, sorted),
                  "artifacts": [{"model_id", "path" (relative to the manifest), "sha256" (whole file)}], "requires"}],
     "routing": [{"bar_seconds", "h_min_seconds", "h_max_seconds"}]}

``bundle_id = sha256({"members": sorted member ids, "rule": pool_rule, "routing": routing sorted by bar size})``: it does
not depend on the order in which members / seeds are given, on ``variant``, on paths or on the creation time, and it
changes with the rule and with the routing.  Members and artifacts are stored sorted, one member per bar size.

``predict_bundle`` uses ``api.predict_pool``. A member whose ``data`` entry is a ``rmf.state.FeatureState``
is served from that warm state.

* routing: a member is asked for a horizon only if ``h_min_seconds <= horizon <= h_max_seconds`` of its routing entry
  (default entry: the smallest / largest horizon of the artifact's supported ``(d, h)`` cells times its bar size, i.e.
  every horizon it can serve).  A routed-out member appears in the row's groups with ``skip = "routing"``; that is the
  bundle's design, not a failure, so it does not raise ``POOL_GROUP_SKIPPED``.
  The default ``equal_weight_union_v1`` rule pools eligible members after reference-time alignment.
  ``coarsest_native_v1`` selects the coarsest member whose native grid or calibrated range supports the exact
  delay and horizon. The selected member's data quality and freshness checks still determine the forecast status.
* the canonical record: every row is a ``BundlePrediction`` (a ``PoolPrediction``) whose ``to_forecast()`` is a
  canonical ``Forecast`` with ``model_id = bundle_id`` and whose ``to_prediction()`` can be issued to the ledger
  (``Ledger.issue`` accepts the row itself).  Settlement needs ONE stream and one ``(d, h)`` in bars: the *settlement
  member* is the contributing member with the smallest bar size; the record carries its ``target_stream, d, h,
  data_version, label_version, reference_price / time, last_target_event_time, currency`` and context counts.  The ledger
  settles by the settlement member's bar identity. Aligned reference times and nominal seconds allow distinct endpoints
  when observed bar clocks differ. Mixed resolutions carry ``event_alignment="UNVERIFIED"``. Their finest-member
  settlement can be scored as an explicit diagnostic proxy. Pool provenance in the record: ``selection_method = pool_rule``,
  ``selection_hash = hash(sorted contributor (model_id, selection_hash))``, ``context_contract =
  "bundle-v1:<contributing bar sizes>;rule=<pool_rule>;settle=<bar size>"``, ``scope_version`` /
  ``calibration_version`` = hashes over the contributors' versions; ``forecast_id`` is the pilot formula of
  ``api.forecast_id`` on (bundle_id, settlement stream, asof, d, h); ``forecast_key`` (1.1, ``rmf.forecast_key``) =
  ``pool_key("bundle", bundle_id, contributing member keys, delay, horizon, settlement cell)`` -- None when a member
  has no key -- and ``BundlePrediction.pool_record()`` (members, status, event contracts and disagreement) is what the ledger
  stores next to the record (``Issued.pool``).  Warnings outside the canonical list
  (``POOL_GROUP_SKIPPED``, ``POOL_REFERENCE_MISMATCH``, ``CALENDAR_UNKNOWN``, ``SHORT_HISTORY``) go to the
  prediction's ``extra_warnings`` (the ledger stores them next to the record).
* the disagreement diagnostic of the contributing member mixtures (below).

Disagreement.  For two distributions with CDFs F_a, F_b and independent X, X' ~ F_a, Y, Y' ~ F_b:

    E|X - Y| = int [F_a (1 - F_b) + F_b (1 - F_a)] dx      =>
    int (F_a - F_b)^2 dx = E|X - Y| - 1/2 E|X - X'| - 1/2 E|Y - Y'|                       (Cramer distance)

and for Gaussian mixtures every expectation is a double sum of the CRPS kernel
``A(m, s) = E|N(m, s^2)| = m erf(m / (s sqrt 2)) + s sqrt(2 / pi) exp(-m^2 / (2 s^2))``:

    E|X - Y| = sum_i sum_j w_i v_j A(mu_i - nu_j, sqrt(sigma_i^2 + tau_j^2)).

It is reported per pooled row in log-return units; with more than two contributors the mean over pairs.  It is exactly
the pool's CRPS gain: for G equally weighted members, ``CRPS(pool, y) = mean_g CRPS(F_g, y) - (G - 1) / (2 G) *
mean pairwise disagreement`` for every common y (``pool_gain_crps``). This algebraic identity supplies no evidence that
the members' labels represent a common event.

Not here: fitted pool weights (none, by design), a spread factor, ``scope.validated`` for a bundle (every row keeps its
members' ``UNVALIDATED_COMBINATION``), the registry (``rmf.registry``).
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy import special as _sp

from . import __version__
from . import api
from . import artifact as _artifact
from . import dist as D
from . import forecast_key as FK
from .api import POOL_RULE, PoolPrediction, Prediction
from .artifact import KIND_NET, Artifact, file_sha256, load_artifact
from .config import iso_to_ns
from .device import resolve_device
from .evaluate import ensemble_model_id
from .forecast import (CLOCK_TARGET_BARS, STATUS_CODES, STATUS_OK, WARNING_CODES, Forecast, canonical_json,
                       return_start_text, short_hash)
from .forecast_distribution import pool_for_forecast
from .ids import split_stream_id, stream_id
from .state import FeatureState
from .store import Store

BUNDLE_SCHEMA = "rmf-bundle/v1"
CORE_VERSION = getattr(_artifact, "CORE_VERSION", "latvora-core/1")   # same as artifact v2
CONTRACT_PREFIX = "bundle-v1"
COARSEST_NATIVE_RULE = "coarsest_native_v1"
WEIGHTED_RULE = "weighted_union_v1"   # opt-in: manifest "member_weights" (crps_stack / Hedge), uncertainty.weighted_union
RULES = (POOL_RULE, COARSEST_NATIVE_RULE, WEIGHTED_RULE)
SKIP_ROUTING = api.SKIP_ROUTING                # "routing": the member's routing range does not contain the horizon
_SQRT2 = float(np.sqrt(2.0))
_SQRT_2_OVER_PI = float(np.sqrt(2.0 / np.pi))
_NUMBER_KEYS = ("expected_return_pct", "expected_return_bps", "median_return_bps", "p_up", "p_down", "p_above_threshold",
                "threshold_bps", "interval", "return_std_bps")
_BLANK_KEYS = ("data_version", "target_stream", "last_target_event_time", "reference_price", "reference_time", "currency",
               "return_start", "d", "h", "n_context_pooled", "n_context_attended", "selection_method", "selection_hash",
               "context_contract")


class BundleError(ValueError):
    """A malformed bundle or bundle request (not a per-row status)."""


# ====================================================================================================================
# closed forms: disagreement and pooled dispersion
# ====================================================================================================================
def _abs_kernel(m, s):
    """``E|N(m, s^2)|`` (the CRPS kernel of ``rmf.dist``)."""
    return m * _sp.erf(m / (s * _SQRT2)) + s * _SQRT_2_OVER_PI * np.exp(-0.5 * (m / s) ** 2)


def _mix(m) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w, loc, scl = (np.asarray(x, dtype=np.float64).reshape(-1) for x in m)
    if (not (w.size and w.size == loc.size == scl.size) or not all(np.isfinite(x).all() for x in (w, loc, scl))
            or (w < 0).any() or (scl <= 0).any() or not (w > 0).any()):
        raise BundleError("a mixture is (weights, loc, scale): equal non-zero length, finite weights >= 0, finite scale > 0")
    positive = w > 0.
    with np.errstate(over="ignore", under="ignore"):
        total = w.sum()
        if not np.isfinite(total):
            w = w / w.max()
            total = w.sum()
        normalized = w / total
    if (positive & (normalized == 0.)).any():
        raise BundleError("positive mixture weights must remain representable after normalization")
    # Structural zero components have no probability mass. Remove them before
    # kernel/CDF arithmetic so unused extreme coordinates cannot produce 0*NaN.
    if not positive.all():
        return normalized[positive], loc[positive], scl[positive]
    return normalized, loc, scl


def _mean_abs_diff(a, b) -> float:
    """``E|X - Y|`` for independent X ~ mixture a, Y ~ mixture b."""
    (wa, la, sa), (wb, lb, sb) = a, b
    dm = la[:, None] - lb[None, :]
    s = D._crps_pair_scale_np(sa, sb)
    return float((wa[:, None] * wb[None, :] * _abs_kernel(dm, s)).sum())


def cramer_distance(a, b) -> float:
    """``int (F_a - F_b)^2 dx`` of two Gaussian mixtures ``(weights, loc, scale)`` in closed form (module docstring)."""
    a, b = _mix(a), _mix(b)
    return max(_mean_abs_diff(a, b) - 0.5 * _mean_abs_diff(a, a) - 0.5 * _mean_abs_diff(b, b), 0.0)


def disagreement(mixtures: Sequence) -> dict | None:
    """Pairwise disagreement of G >= 2 member mixtures: ``{"n_members", "mean", "max", "pairs": [{"a", "b", "value"}],
    "pool_gain_crps"}`` (``a`` / ``b`` index ``mixtures``; ``pool_gain_crps = (G - 1) / (2 G) * mean`` is the amount by
    which the equal-weight pool's CRPS lies below the members' mean CRPS, for every outcome).  None for fewer than two."""
    ms = [_mix(m) for m in mixtures]
    g = len(ms)
    if g < 2:
        return None
    pairs = [{"a": i, "b": j, "value": cramer_distance(ms[i], ms[j])} for i in range(g) for j in range(i + 1, g)]
    return _disagreement_summary(pairs, g)


def _disagreement_summary(pairs, g):
    mean = float(np.mean([p["value"] for p in pairs]))
    return {"n_members": g, "mean": mean, "max": float(max(p["value"] for p in pairs)), "pairs": pairs,
            "pool_gain_crps": (g - 1) / (2.0 * g) * mean}


def _calibrated_disagreement(forecasts: Sequence[Forecast]) -> dict | None:
    if len(forecasts) < 2:
        return None
    pools = [pool_for_forecast(f) for f in forecasts]
    from .forecast_distribution import PITPool
    from ._pit_crps import PITCRPSNumericalError
    from .uncertainty import calibrated_gain
    # A fixed grid over the union of supports can miss narrow central components.
    # The equal-pair pooling gain is exactly one fourth of the Cramer distance.
    pairs = []
    try:
        for i, a in enumerate(pools):
            for j in range(i + 1, len(pools)):
                b = pools[j]
                pair = PITPool.union([a, b])
                reference = pair.quantiles_rows(np.array([[.5]]))[:, 0]
                gain = calibrated_gain(pair, (a, b), (.5, .5), reference)
                pairs.append({"a": i, "b": j, "value": 4 * float(gain[0])})
    except PITCRPSNumericalError:
        return None
    return _disagreement_summary(pairs, len(pools))


def pooled_pit(row, y) -> float:
    """PIT of the pooled (union) mixture at a realised log return ``y``: ``F_pool(y)``.  ``row``: a ``PoolPrediction`` /
    ``BundlePrediction`` with status OK, a canonical ``Forecast``, or ``(weights, loc, scale)``."""
    if isinstance(row, (PoolPrediction, Forecast)):
        if row.status != STATUS_OK:
            raise BundleError(f"no distribution on a {row.status} row")
        if row.pit_pool is not None:
            return float(row.pit_pool.cdf(np.array([float(y)]))[0])
        row = (row.weights, row.loc, row.scale)
    w, loc, scl = _mix(row)
    with np.errstate(divide="ignore"):
        lg = np.log(w)
    return float(D.gmm_cdf_np(lg[None, :], loc[None, :], scl[None, :], np.asarray([float(y)]))[0])


def dispersion_diagnostics(pit, levels: Sequence[float] = (0.01, 0.05)) -> dict:
    """Dispersion of a sample of PIT values (a linear pool of calibrated members is
    over-dispersed, which shows as PIT variance below 1/12 and tail exceedance below nominal).

    Returns ``{"n", "pit_mean", "pit_var", "pit_var_ratio" (= var / (1/12); 1 for a calibrated forecast, < 1
    over-dispersed, > 1 under-dispersed), "exceedance": {level: {"lower": share of PIT < level, "upper": share of
    PIT > 1 - level, "two_sided": share outside the central 1 - 2 level interval}}}``.  Numbers are None for n == 0."""
    p = np.asarray(pit, dtype=np.float64).reshape(-1)
    if p.size and not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):
        raise BundleError("PIT values must lie in [0, 1]")
    lv = [float(x) for x in levels]
    if any(not (0.0 < x < 0.5) for x in lv):
        raise BundleError("exceedance levels must lie in (0, 0.5)")
    if p.size == 0:
        return {"n": 0, "pit_mean": None, "pit_var": None, "pit_var_ratio": None,
                "exceedance": {repr(x): {"lower": None, "upper": None, "two_sided": None} for x in lv}}
    var = float(p.var())
    return {"n": int(p.size), "pit_mean": float(p.mean()), "pit_var": var, "pit_var_ratio": 12.0 * var,
            "exceedance": {repr(x): {"lower": float((p < x).mean()), "upper": float((p > 1.0 - x).mean()),
                                     "two_sided": float(((p < x) | (p > 1.0 - x)).mean())} for x in lv}}


# ====================================================================================================================
# manifest
# ====================================================================================================================
def group_model_id(model_ids: Sequence[str]) -> str:
    """Identity of one member (a seed ensemble); the formula of ``evaluate.ensemble_model_id``."""
    ids = sorted(str(x) for x in model_ids)
    return ids[0] if len(ids) == 1 else "ens:" + short_hash(ids, 24)


def _routing_canon(routing: Sequence[Mapping]) -> list[dict]:
    return sorted(({"bar_seconds": float(r["bar_seconds"]), "h_min_seconds": float(r["h_min_seconds"]),
                    "h_max_seconds": float(r["h_max_seconds"])} for r in routing), key=lambda r: r["bar_seconds"])


def compute_bundle_id(member_ids: Sequence[str], rule: str, routing: Sequence[Mapping],
                      member_weights: Sequence[float] | None = None) -> str:
    """``sha256(sorted member ids, rule, routing[, weights by member id])`` (64 hex characters, like an artifact's
    ``model_id``); the weights enter only for the weighted rule, so earlier bundle ids are unchanged."""
    body = {"members": sorted(str(x) for x in member_ids), "rule": str(rule), "routing": _routing_canon(routing)}
    if member_weights is not None:
        body["weights"] = {str(i): float(w) for i, w in zip(member_ids, member_weights)}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def artifact_variant(art: Artifact) -> str:
    """``SELF`` / ``REL`` from the artifact: its own ``variant`` field when it has one (artifact
    v2), else the network mode (``self`` -> SELF, ``relational`` -> REL, any other mode in upper case)."""
    v = getattr(art, "variant", None) or (art.meta or {}).get("variant")
    if v:
        return str(v)
    mode = str((art.configs.get("net") or {}).get("mode", art.kind))
    return {"self": "SELF", "relational": "REL"}.get(mode, mode.upper())


def _requires(art: Artifact) -> dict:
    """What the member needs at inference, read from the artifact (informative; ``api.predict`` enforces it)."""
    e = art.scope["supported"][0]
    feat = art.configs.get("feature", {})
    out = {"bar_seconds": float(e["target_bar_seconds"]), "history_bars": int(e["history_bars"]),
           "min_history_bars": art.scope.get("min_history_bars"), "context_contract": str(e["context_contract"]),
           "dh": [[int(d), int(h)] for d, h in e["dh"]], "rv_store": feat.get("rv_store"),
           "funding_store": feat.get("funding_store")}
    for k in ("requires", "dh_range", "scope_mode"):    # artifact v2 scope fields, passed through when present
        if art.scope.get(k) is not None:
            out["sources" if k == "requires" else k] = art.scope[k]
    return out


def _default_route(art: Artifact) -> dict:
    """Every horizon the member can serve: the smallest .. largest ``h`` of its supported cells (a range-scope artifact,
    ``scope.scope_mode == "range"``: its trained ``dh_range``) times the bar size."""
    e = art.scope["supported"][0]
    bar = float(e["target_bar_seconds"])
    hs = [int(h) for _, h in e["dh"]]
    lo, hi = min(hs), max(hs)
    rng = art.scope.get("dh_range")
    if art.scope.get("scope_mode") == "range" and isinstance(rng, Mapping):
        lo, hi = int(rng["h_min"]), int(rng["h_max"])
    return {"bar_seconds": bar, "h_min_seconds": bar * lo, "h_max_seconds": bar * hi}


@dataclass(frozen=True)
class BundleMember:
    bar_seconds: float
    model_id: str                 # the member's (seed ensemble's) id
    model_ids: tuple              # its artifacts' model ids, sorted
    paths: tuple                  # absolute artifact paths, in ``model_ids`` order
    sha256: tuple                 # whole-file digests, same order
    requires: dict
    h_min_seconds: float
    h_max_seconds: float
    weight: float | None = None

    def routed(self, horizon_seconds: float) -> bool:
        return self.h_min_seconds <= float(horizon_seconds) <= self.h_max_seconds


@dataclass(frozen=True)
class Bundle:
    path: str | None
    bundle_id: str
    variant: str | None
    pool_rule: str
    core_version: str
    members: tuple                # BundleMember, ascending bar size
    manifest: dict = field(repr=False, default_factory=dict)
    _device: str | None = field(default=None, repr=False, compare=False)
    _loaded: tuple | None = field(default=None, repr=False, compare=False)

    @property
    def routing(self) -> list[dict]:
        return [{"bar_seconds": m.bar_seconds, "h_min_seconds": m.h_min_seconds, "h_max_seconds": m.h_max_seconds}
                for m in self.members]


def _member_items(members) -> list[list]:
    if isinstance(members, (str, os.PathLike)) or not members:
        raise BundleError("members is a non-empty list; each member is an artifact path or a list of paths (seeds)")
    out = []
    for m in members:
        if isinstance(m, Mapping):
            m = m.get("artifacts")
        items = [m] if isinstance(m, (str, os.PathLike)) else list(m or [])
        if not items:
            raise BundleError("a member without artifacts")
        out.append(items)
    return out


def _write_new(path: Path, text: str) -> None:
    """Publish a complete manifest atomically without replacing an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} exists (a bundle manifest is never overwritten)")
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        try:
            _artifact._publish_new_file(tmp, path)
        except FileExistsError:
            raise FileExistsError(f"{path} exists (a bundle manifest is never overwritten)") from None
    finally:
        Path(tmp).unlink(missing_ok=True)


def make_bundle(members, out_path, *, variant: str | None = None, rule: str = POOL_RULE,
                routing: Sequence[Mapping] | None = None, member_weights: Sequence[float] | None = None) -> str:
    """Write a bundle manifest to ``out_path`` (a new file) and return its ``bundle_id``.

    ``members``: one item per resolution -- a ``model.rmf`` path, a list of paths (seed ensemble) or
    ``{"artifacts": [...]}``; every artifact is loaded with integrity verification.  One member per bar size; the seeds
    of a member share kind (neural), bar size and the panel / data / feature / label configs.  ``variant``: None = the
    members' common variant (``artifact_variant``), null in the manifest if they differ.  ``rule``:
    ``equal_weight_union_v1`` (default) or ``coarsest_native_v1``.  ``routing``: None = every member's default range; else entries
    ``{bar_seconds, h_min_seconds, h_max_seconds}`` for members (a member without an entry keeps its default).
    """
    if rule not in RULES:
        raise BundleError(f"unknown pool rule {rule!r} (supported: {RULES})")
    if (member_weights is not None) != (rule == WEIGHTED_RULE):
        raise BundleError(f"member_weights go with rule {WEIGHTED_RULE!r} and only with it")
    out = Path(out_path)
    if out.exists():
        raise FileExistsError(f"{out} exists (a bundle manifest is never overwritten)")
    base = out.resolve().parent
    rows, routes, variants = [], {}, []
    for items in _member_items(members):
        arts = [load_artifact(p) for p in items]
        first = arts[0]
        bar = float(first.scope["supported"][0]["target_bar_seconds"])
        for a in arts:
            if a.kind != KIND_NET:
                raise BundleError(f"{a.path}: a bundle member is a neural artifact (kind {a.kind!r} is a reference system)")
            if float(a.scope["supported"][0]["target_bar_seconds"]) != bar:
                raise BundleError(f"{a.path}: the seeds of one member must share the bar size")
            if any(a.configs.get(k) != first.configs.get(k) for k in ("panel", "data", "feature", "label")):
                raise BundleError(f"{a.path}: the seeds of one member must share panel / data / feature / label configs")
            if a.scope["supported"] != first.scope["supported"]:
                raise BundleError(f"{a.path}: the seeds of one member must share the supported scope")
        ids = [a.model_id for a in arts]
        if len(set(ids)) != len(ids):
            raise BundleError(f"member at {bar:g} s: the same artifact is listed twice")
        if bar in routes:
            raise BundleError(f"two members at bar size {bar:g} s (one member per resolution)")
        files = []
        for a in sorted(arts, key=lambda a: a.model_id):
            ap = Path(a.path).resolve()
            try:
                rel = Path(os.path.relpath(ap, base)).as_posix()
            except ValueError:                 # another drive: no relative path exists
                rel = ap.as_posix()
            files.append({"model_id": a.model_id, "path": rel, "sha256": file_sha256(ap)})
        rows.append({"bar_seconds": bar, "model_id": group_model_id(ids), "model_ids": sorted(ids), "artifacts": files,
                     "requires": _requires(first)})
        routes[bar] = _default_route(first)
        variants.append(artifact_variant(first))
    for r in routing or []:
        try:
            bar, lo, hi = float(r["bar_seconds"]), float(r["h_min_seconds"]), float(r["h_max_seconds"])
        except (KeyError, TypeError, ValueError) as exc:
            raise BundleError("a routing entry is {bar_seconds, h_min_seconds, h_max_seconds}") from exc
        if set(r) - {"bar_seconds", "h_min_seconds", "h_max_seconds"}:
            raise BundleError(f"unknown routing fields {sorted(set(r) - {'bar_seconds', 'h_min_seconds', 'h_max_seconds'})}")
        if bar not in routes:
            raise BundleError(f"routing names bar size {bar:g} s, which no member has")
        if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 < lo <= hi):
            raise BundleError(f"routing for {bar:g} s: need 0 < h_min_seconds <= h_max_seconds (finite)")
        routes[bar] = {"bar_seconds": bar, "h_min_seconds": lo, "h_max_seconds": hi}
    if member_weights is not None:
        mw = [float(x) for x in member_weights]
        if len(mw) != len(rows) or not all(np.isfinite(x) and x >= 0 for x in mw) or sum(mw) <= 0:
            raise BundleError("member_weights: one finite non-negative weight per member, not all zero")
        for m, x in zip(rows, mw):             # weights follow the members as given, before the bar-size sort
            m["weight"] = x
    rows.sort(key=lambda m: m["bar_seconds"])
    route_list = _routing_canon(routes.values())
    wts = [m["weight"] for m in rows] if member_weights is not None else None
    bundle_id = compute_bundle_id([m["model_id"] for m in rows], rule, route_list, wts)
    if variant is None and len(set(variants)) == 1:
        variant = variants[0]
    manifest = {"schema": BUNDLE_SCHEMA, "bundle_id": bundle_id, "variant": variant, "pool_rule": rule,
                "core_version": CORE_VERSION, "package_version": __version__,
                "created_at": datetime.now(timezone.utc).isoformat(), "members": rows, "routing": route_list}
    _write_new(out, json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return bundle_id


def _read_manifest(path: Path) -> dict:
    from . import security as SEC

    try:                                   # bounded read (rmf.security.MAX_MANIFEST_BYTES); UnsafeFile is a ValueError
        man = json.loads(SEC.read_bytes_bounded(path, SEC.MAX_MANIFEST_BYTES, "bundle manifest").decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise BundleError(f"{path}: not a bundle manifest ({exc})") from exc
    if not isinstance(man, dict) or man.get("schema") != BUNDLE_SCHEMA:
        raise BundleError(f"{path}: unsupported bundle schema {man.get('schema') if isinstance(man, dict) else None!r}")
    for k in ("bundle_id", "pool_rule", "members", "routing"):
        if k not in man:
            raise BundleError(f"{path}: manifest without {k!r}")
    return man


def _resolve(base: Path, rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else (base / p).resolve()


def _load_bundle_members(bundle: Bundle, device: str) -> tuple:
    dev = resolve_device(device)
    loaded = tuple(tuple(api.load_members(m.paths, dev)) for m in bundle.members)
    for m, members in zip(bundle.members, loaded):
        if any(float(item.art.scope["supported"][0]["target_bar_seconds"]) != m.bar_seconds for item in members):
            raise BundleError(f"member at {m.bar_seconds:g} s: artifact bar size differs from manifest")
        if ensemble_model_id(members) != m.model_id:
            raise BundleError(f"member at {m.bar_seconds:g} s: the loaded artifacts are not the manifest's ({m.model_id})")
    return loaded


def load_bundle(path, *, verify: bool = True, device: str | None = None) -> Bundle:
    """Read a manifest.  Always checked: schema, rule, one member per bar size, a routing entry per member, each member
    id = the id of its seeds, and ``bundle_id`` recomputed from members / rule / routing.  ``verify`` (default): every
    artifact file exists and has the recorded whole-file digest (a changed or missing member is a ``BundleError``).
    With ``device``, also load and pin the networks in memory for repeated predictions on that device. Load a new
    bundle to use a different snapshot."""
    path = Path(path)
    man = _read_manifest(path)
    if man["pool_rule"] not in RULES:
        raise BundleError(f"{path}: unknown pool rule {man['pool_rule']!r}")
    base = path.resolve().parent
    try:
        routes = {r["bar_seconds"]: r for r in _routing_canon(man["routing"])}
        members = []
        for m in sorted(man["members"], key=lambda m: float(m["bar_seconds"])):
            bar = float(m["bar_seconds"])
            ids = [str(a["model_id"]) for a in m["artifacts"]]
            if sorted(ids) != sorted(str(x) for x in m["model_ids"]) or group_model_id(ids) != m["model_id"]:
                raise BundleError(f"{path}: member at {bar:g} s: ids do not match its artifacts")
            if bar not in routes:
                raise BundleError(f"{path}: no routing entry for the member at {bar:g} s")
            files = sorted(m["artifacts"], key=lambda a: str(a["model_id"]))
            paths = tuple(str(_resolve(base, a["path"])) for a in files)
            if verify:
                for a, p in zip(files, paths):
                    if not os.path.isfile(p):
                        raise BundleError(f"{path}: member artifact {p} is missing")
                    if file_sha256(p) != a["sha256"]:
                        raise BundleError(f"{path}: member artifact {p} changed (digest mismatch)")
            members.append(BundleMember(bar, str(m["model_id"]), tuple(str(a["model_id"]) for a in files), paths,
                                        tuple(str(a["sha256"]) for a in files), dict(m.get("requires") or {}),
                                        routes[bar]["h_min_seconds"], routes[bar]["h_max_seconds"],
                                        float(m["weight"]) if man["pool_rule"] == WEIGHTED_RULE else None))
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, BundleError):
            raise
        raise BundleError(f"{path}: malformed manifest ({exc!r})") from exc
    bars = [m.bar_seconds for m in members]
    if not members or len(set(bars)) != len(bars) or set(routes) != set(bars):
        raise BundleError(f"{path}: need one member and one routing entry per bar size")
    weights = None
    if man["pool_rule"] == WEIGHTED_RULE:
        weights = [m.weight for m in members]
        if not all(np.isfinite(w) and w >= 0 for w in weights) or not any(weights):
            raise BundleError(f"{path}: invalid bundle weights")
    want = compute_bundle_id([m.model_id for m in members], man["pool_rule"], man["routing"], weights)
    if want != man["bundle_id"]:
        raise BundleError(f"{path}: bundle_id does not match members / rule / routing (manifest edited?)")
    bundle = Bundle(str(path), str(man["bundle_id"]), man.get("variant"), str(man["pool_rule"]),
                    str(man.get("core_version", "")), tuple(members), man)
    if device is None:
        return bundle
    return replace(bundle, _device=device, _loaded=_load_bundle_members(bundle, device))


def inspect_bundle(path) -> dict:
    """The manifest plus an integrity report; never raises for a missing / changed member (it reports it):
    ``{"path", "manifest", "bundle_id_ok", "members": [{"bar_seconds", "model_id", "n_seeds", "h_min_seconds",
    "h_max_seconds", "artifacts": [{"model_id", "path", "exists", "digest_ok"}]}], "ok"}``."""
    path = Path(path)
    man = _read_manifest(path)
    try:
        b = load_bundle(path, verify=False)
        id_ok, err = True, None
    except BundleError as exc:
        b, id_ok, err = None, False, str(exc)
    out = {"path": str(path), "manifest": man, "bundle_id_ok": id_ok, "error": err, "members": []}
    ok = id_ok
    for m in (b.members if b is not None else ()):
        files = []
        for mid, p, dg in zip(m.model_ids, m.paths, m.sha256):
            exists = os.path.isfile(p)
            good = exists and file_sha256(p) == dg
            ok = ok and good
            files.append({"model_id": mid, "path": p, "exists": exists, "digest_ok": good})
        out["members"].append({"bar_seconds": m.bar_seconds, "model_id": m.model_id, "n_seeds": len(m.model_ids),
                               "h_min_seconds": m.h_min_seconds, "h_max_seconds": m.h_max_seconds, "artifacts": files})
    out["ok"] = bool(ok)
    return out


# ====================================================================================================================
# prediction
# ====================================================================================================================
def _iso(ns: int) -> str:
    """The time format of the API rows (``api.Prediction.to_dict``): whole seconds, or nine fractional digits."""
    s, frac = divmod(int(ns), 1_000_000_000)
    base = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(s))
    return f"{base}.{frac:09d}+00:00" if frac else f"{base}+00:00"


def _is_num(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) and bool(np.isfinite(x))


def _to_ns(x) -> int:
    return api._to_ns(x)


def _instrument(target) -> str:
    if not isinstance(target, str) or not target:
        raise api.ApiError("bundle targets are instrument ids (or stream ids, whose '@bar_seconds' suffix is dropped)")
    return split_stream_id(target)[0] if "@" in target else target


def _iso_ns(text: str) -> int:
    """Inverse of ``_iso`` (nanosecond-exact; ``iso_to_ns`` alone keeps microseconds)."""
    head, dot, rest = text.partition(".")
    if not dot:
        return iso_to_ns(text)
    digits = rest[:9]
    if not digits.isdigit() or len(rest) < 9:
        return iso_to_ns(text)
    return iso_to_ns(head + rest[9:]) + int(digits)


@dataclass
class BundlePrediction(PoolPrediction):
    """One bundle row = the pool row of ``api.predict_pool`` (same numbers, mixture and per-member ``groups``) whose
    identity is the canonical record: ``fields["model_id"] = bundle_id``, ``forecast_id / target_stream / d / h /
    data_version`` and the context trace are those of ``record`` (module docstring); ``pool_model_id`` keeps the id
    ``predict_pool`` gave the same mixture.  ``disagreement``: ``bundle.disagreement`` of the contributing member
    mixtures with ``pairs[].a / .b`` = the two members' bar sizes (None with fewer than two contributors)."""
    bundle_id: str = ""
    pool_model_id: str | None = None
    record: Forecast | None = field(default=None, repr=False)
    issued_mode: str = api.ISSUED_LIVE
    extra_warnings: list = field(default_factory=list)
    disagreement: dict | None = None

    def to_forecast(self) -> Forecast:
        """The canonical ``Forecast`` (``model_id = bundle_id``); a non-OK row carries identity / time / status only."""
        return self.record

    def to_prediction(self) -> Prediction:
        """The row as an ``api.Prediction`` (what ``Ledger.issue`` records)."""
        ok = self.status == STATUS_OK
        signs = self.learned_direction_probabilities if ok else None
        learned = None if signs is None else (signs["p_strict_down"], signs["p_flat"], signs["p_up"])
        return Prediction(self.record, self.issued_mode, numbers=dict(self.numbers) if ok else None,
                          _learned_direction=learned,
                          reason=self.fields.get("reason"), supported_ref=self.fields.get("supported_ref"),
                          extra_warnings=list(self.extra_warnings))

    def to_dict(self, include_distribution: bool = False, *, include_learned_direction: bool = False) -> dict:
        out = super().to_dict(include_distribution, include_learned_direction=include_learned_direction)
        out.update({"bundle_id": self.bundle_id, "pool_model_id": self.pool_model_id, "disagreement": self.disagreement})
        return out

    def pool_record(self) -> dict:
        """What the pooled record is made of, for the ledger (``Ledger.issue`` stores it next to the canonical record):
        the rule, the bundle / pool ids, EVERY member with its status and whether it contributed (``skip`` = why not),
        each member forecast's identity (``forecast_id`` / ``forecast_key``), and the disagreement summary of the
        contributing member mixtures (``None`` with fewer than two contributors).  The record's mixture itself is the
        equal-weight UNION of the contributors' mixtures (``api.predict_pool``), never averaged parameters."""
        members = []
        for g in sorted(self.groups, key=lambda r: r.group):
            f = g.prediction.forecast if g.prediction is not None else None
            member = {"bar_seconds": float(g.bar_seconds), "model_id": g.model_id, "status": g.status,
                      "reason": g.reason, "contributed": bool(g.contributed), "skip": g.skip,
                      "forecast_id": f.forecast_id if f is not None else None,
                      "forecast_key": f.forecast_key if f is not None else None}
            if self.event_alignment is not None and g.contributed:
                member["event"] = g.event_contract()
            members.append(member)
        dis = self.disagreement
        record = {"pool_rule": self.pooling_rule, "bundle_id": self.bundle_id, "pool_model_id": self.pool_model_id,
                  "members": members,
                  "disagreement": None if dis is None else {k: dis[k] for k in ("n_members", "mean", "max", "pool_gain_crps")}}
        if self.event_alignment is not None:
            record["event_alignment"] = self.event_alignment
        return record


def _record(bundle: Bundle, p: PoolPrediction, inst: str, asof_ns: int) -> tuple[Forecast, list]:
    """Canonical record of a pooled row and the warnings that are outside the canonical list."""
    issued_ns = _iso_ns(p.fields["issued_at"])
    con = sorted(p.contributors, key=lambda g: g.bar_seconds)
    if p.status == STATUS_OK and con:
        s = con[0].prediction.forecast                                        # settlement member: the finest contributor
        bars = ",".join(f"{g.bar_seconds:g}" for g in con)
        fs = [g.prediction.forecast for g in con]
        mkeys = [f.forecast_key for f in fs]
        rec = replace(
            s, forecast_id=api.forecast_id(bundle.bundle_id, s.data_version, s.target_stream, asof_ns, s.d, s.h),
            forecast_key=(FK.pool_key("bundle", bundle.bundle_id, mkeys, p.delay_seconds, p.horizon_seconds,
                                      extra=f"settle={s.target_stream}:{s.d}:{s.h}")
                          if all(k is not None for k in mkeys) else None),
            model_id=bundle.bundle_id,
            scope_version=short_hash(sorted([g.model_id, f.scope_version] for g, f in zip(con, fs)), 12),
            calibration_version=short_hash(sorted([g.model_id, f.calibration_version] for g, f in zip(con, fs)), 12),
            asof=asof_ns, issued_at=issued_ns, return_start=return_start_text(s.d),
            horizon_nominal_seconds=float(p.horizon_seconds), selection_method=bundle.pool_rule,
            selection_hash=short_hash(sorted([g.model_id, f.selection_hash] for g, f in zip(con, fs)), 16),
            context_contract=f"{CONTRACT_PREFIX}:{bars};rule={bundle.pool_rule};settle={con[0].bar_seconds:g}",
            weights=None if p.weights is None else list(p.weights), loc=None if p.loc is None else list(p.loc),
            scale=None if p.scale is None else list(p.scale), pit_pool=p.pit_pool,
            warnings=[w for w in p.warnings if w in WARNING_CODES])
        rec.validate()
        return rec, [w for w in p.warnings if w not in WARNING_CODES]
    asked = [g for g in p.groups if g.prediction is not None and g.skip != "zero_weight"]
    if asked:                                                                 # identity / time of the deciding member
        g = max(asked, key=lambda g: (STATUS_CODES.index(g.status), -g.group))
        f = g.prediction.forecast
        rec = replace(f, forecast_id=api.forecast_id(bundle.bundle_id, f.data_version, f.target_stream, asof_ns, f.d, f.h),
                      model_id=bundle.bundle_id, asof=asof_ns, issued_at=issued_ns, status=p.status, weights=None,
                      loc=None, scale=None, pit_pool=None, warnings=[], forecast_key=None)
    else:
        hsec = p.horizon_seconds
        hnom = float(hsec) if _is_num(hsec) else float("nan")
        rec = Forecast(forecast_id=f"{bundle.bundle_id[:12]}:{inst}:{int(asof_ns)}:{p.delay_seconds!r}s:{hsec!r}s",
                       model_id=bundle.bundle_id, data_version="", label_version="", scope_version="",
                       calibration_version="", target_stream=inst, asof=asof_ns, issued_at=issued_ns,
                       last_target_event_time=-1, reference_price=float("nan"), reference_time=-1, currency="UNKNOWN",
                       return_start="", d=-1, h=-1, horizon_nominal_seconds=hnom, clock=CLOCK_TARGET_BARS, status=p.status)
    return rec, []


def _wrap(bundle: Bundle, p: PoolPrediction, inst: str, asof_ns: int) -> BundlePrediction:
    rec, extra = _record(bundle, p, inst, asof_ns)
    fields = dict(p.fields)
    pool_id = fields.get("model_id")
    fields.update({"model_id": bundle.bundle_id, "forecast_id": rec.forecast_id, "forecast_key": rec.forecast_key})
    dis = None
    if p.status == STATUS_OK:
        fields.update({"data_version": rec.data_version, "target_stream": rec.target_stream, "d": rec.d, "h": rec.h,
                       "return_start": rec.return_start, "horizon_nominal_seconds": rec.horizon_nominal_seconds,
                       "n_context_pooled": rec.n_context_pooled, "n_context_attended": rec.n_context_attended,
                       "selection_method": rec.selection_method, "selection_hash": rec.selection_hash,
                       "context_contract": rec.context_contract})
        con = p.contributors
        forecasts = [g.prediction.forecast for g in con]
        dis = (_calibrated_disagreement(forecasts) if p.pit_pool is not None else
               disagreement([(f.weights, f.loc, f.scale) for f in forecasts]))
        if dis is not None:
            if "group_weights" in p.numbers:
                gw = p.numbers["group_weights"]
                dis["pool_gain_crps"] = sum(gw[x["a"]] * gw[x["b"]] * x["value"] for x in dis["pairs"])
            for pair in dis["pairs"]:
                pair["a"], pair["b"] = con[pair["a"]].bar_seconds, con[pair["b"]].bar_seconds
    return BundlePrediction(p.target, p.delay_seconds, p.horizon_seconds, fields, p.groups, numbers=p.numbers,
                            weights=None if p.weights is None else list(p.weights), loc=None if p.loc is None else list(p.loc),
            scale=None if p.scale is None else list(p.scale), pit_pool=p.pit_pool, pooling_rule=bundle.pool_rule,
                            bundle_id=bundle.bundle_id, pool_model_id=pool_id, record=rec,
                            issued_mode=p.fields["issued_mode"], extra_warnings=extra, disagreement=dis)


def predict_bundle(bundle, data: Mapping, targets: Sequence[str], *, asof, horizon_seconds: Sequence[float], device: str,
                   delay_seconds: float = 0.0, threshold_bps: float | None = None, confidence: float = 0.8,
                   context: Sequence[str] | None = None, issued_at=None, limits: Mapping | None = None,
                   sources: Mapping | None = None, scope_mode: str | None = None,
                   stable_cpu: bool = False, registry=None, require_promoted: bool = False) -> list[BundlePrediction]:
    """Bundle forecasts, one ``BundlePrediction`` per (target, horizon) in request order (module docstring).

    ``bundle``: a manifest path or a loaded ``Bundle`` (a path is loaded with digest verification). A bundle loaded
    with ``load_bundle(path, device=...)`` reuses the pinned artifact snapshot.  ``data``:
    ``{bar_seconds: Store | store directory | rmf.state.FeatureState}`` with exactly the members' bar sizes (a missing or
    an unknown bar size is a ``BundleError``: a member is never dropped silently).  A ``FeatureState`` serves its member
    from the warm path (``api.predict_pool(state=...)``; the state holds that member's ladder sources, ``sources`` is not
    read for it); the rows equal the store path's at the same as-of, field by field (``data_version`` is the
    state's).  ``targets`` / ``asof`` / ``horizon_seconds`` /
    ``delay_seconds`` / ``threshold_bps`` / ``confidence`` / ``issued_at`` / ``limits``: as ``api.predict_pool``.
    ``context``: instrument ids or exact stream ids. Each instrument id expands to the context bar sizes in that
    member's contract. None uses the member's whole store view and ``[]`` uses no context.
    ``sources``: ``{bar_seconds: Store | store directory}`` = the finer stores of ladder members
    (``api.predict``; each member opens only the sources its own artifacts require; a required source that is not given
    leaves its rows ``OK`` with ``SOURCE_MISSING``).  ``scope_mode``: as ``api.predict``, handed to every member.

    Routing: ONE ``api.predict_pool`` call; every member carries its routing range ``(h_min_seconds, h_max_seconds)`` as
    the group's 4th element, so a member is asked exactly the horizons inside its range (one ``predict`` per member) and
    each row is the pool of the members routed to its horizon.  A malformed query (horizon, delay, threshold or
    confidence) is not routed, so that its ``UNSUPPORTED_QUERY`` row is kept.  A horizon no member is routed to gives an
    ``UNSUPPORTED_SCOPE`` row (``reason = "routing"``) without numbers.
    With ``coarsest_native_v1``, only the largest bar size with an exact, supported delay/horizon pair inside its
    routing range is asked. That choice depends on the artifact contract and query. Its data/status checks then apply.
    """
    b = bundle if isinstance(bundle, Bundle) else load_bundle(bundle)
    if not isinstance(data, Mapping):
        raise BundleError("data is a mapping {bar_seconds: Store | store directory}")
    try:
        stores = {float(k): v for k, v in data.items()}
    except (TypeError, ValueError) as exc:
        raise BundleError("data keys are bar sizes in seconds") from exc
    bars = [m.bar_seconds for m in b.members]
    if len(stores) != len(data) or set(stores) != set(bars):
        raise BundleError(f"data must hold exactly the members' bar sizes {sorted(bars)}, got {sorted(stores)}")
    for k, v in stores.items():
        if not isinstance(v, (Store, str, os.PathLike, FeatureState)):
            raise BundleError(f"data[{k:g}] must be a Store, a store directory or a FeatureState, got {type(v).__name__}")
    warm = {k: v for k, v in stores.items() if isinstance(v, FeatureState)}
    if isinstance(targets, str):
        raise api.ApiError("targets is a list of instrument ids")
    if context is not None:
        if isinstance(context, str):
            raise api.ApiError("context is a sequence of instrument or stream ids")
        try:
            context = tuple(context)
        except TypeError as exc:
            raise api.ApiError("context is a sequence of instrument or stream ids") from exc
        if any(not isinstance(s, str) or not s for s in context):
            raise api.ApiError("context is a sequence of instrument or stream ids")
    targets = list(targets)
    insts = [_instrument(t) for t in targets]
    hs = [horizon_seconds] if isinstance(horizon_seconds, (int, float, np.integer, np.floating)) else list(horizon_seconds)
    if not insts or not hs:
        raise api.ApiError("targets and horizon_seconds must not be empty")
    asof_ns = _to_ns(asof)
    if b._loaded is not None and b._device != device:
        raise BundleError(f"bundle is loaded on {b._device!r}; requested device is {device!r}")
    loaded = b._loaded if b._loaded is not None else _load_bundle_members(b, device)

    # ---- one pool call: each member carries its routing range (a malformed query is not routed: UNSUPPORTED_QUERY) ----
    instruments = [s for s in (context or ()) if "@" not in s]
    streams = [s for s in (context or ()) if "@" in s]
    groups = []
    for m, models in zip(b.members, loaded):
        use_ctx = context
        if instruments:
            contract = models[0].art.scope["supported"][0]["context_contract"]
            sizes = sorted(api.contract_bar_seconds(contract))
            use_ctx = streams + [stream_id(s, bar) for s in instruments for bar in sizes]
        groups.append((models, None if m.bar_seconds in warm else stores[m.bar_seconds],
                       use_ctx, (m.h_min_seconds, m.h_max_seconds)))
    got = api.predict_pool(groups, targets, asof=asof_ns, horizon_seconds=hs, device=device, delay_seconds=delay_seconds,
                           threshold_bps=threshold_bps, confidence=confidence, issued_at=issued_at, limits=limits,
                           sources=sources, scope_mode=scope_mode, state=warm or None, stable_cpu=stable_cpu,
                           _prefer_coarsest=b.pool_rule == COARSEST_NATIVE_RULE,
                           member_weights=([m.weight for m in b.members]
                                           if b.pool_rule == WEIGHTED_RULE else None), registry=registry,
                           require_promoted=require_promoted)
    out = []
    for ti, inst in enumerate(insts):
        for hi in range(len(hs)):
            p = got[ti * len(hs) + hi]
            p.groups.sort(key=lambda g: g.group)
            out.append(_wrap(b, p, inst, asof_ns))
    return out


__all__ = ["BUNDLE_SCHEMA", "CORE_VERSION", "SKIP_ROUTING", "Bundle", "BundleError", "BundleMember", "BundlePrediction",
           "COARSEST_NATIVE_RULE", "artifact_variant", "compute_bundle_id", "cramer_distance", "disagreement", "dispersion_diagnostics",
           "group_model_id", "inspect_bundle", "load_bundle", "make_bundle", "pooled_pit", "predict_bundle"]
