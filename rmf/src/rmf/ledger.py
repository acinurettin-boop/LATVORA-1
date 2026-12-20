"""Forecast ledger: issue -> settle -> metrics, append-only.

A forecast is recorded when it is issued and is never changed afterwards.  Once the exit bar of its label has become
available, the forecast is settled against a versioned ``Store``; the ledger derives the realised log-return itself.
Quality and calibration numbers are computed from settled rows only.  Nothing in this module trains, recalibrates or
promotes anything: :meth:`Ledger.settled_rows` hands the matured rows to a later recalibration step.

Storage: one SQLite file with four tables, every one append-only at the SCHEMA level (``BEFORE UPDATE`` / ``BEFORE DELETE``
triggers abort; a ``BEFORE INSERT`` trigger aborts on an existing key, which also closes ``INSERT OR REPLACE`` /
``REPLACE INTO`` -- SQLite would otherwise delete the old row without firing the delete trigger):

* ``ledger_meta``  schema version and creation time;
* ``forecasts``    the canonical Forecast fields (``rmf.forecast``) + ``issued_mode`` + the ledger's own ``recorded_at``;
* ``outcomes``     one row per settled forecast: the verified bars, the derived log-return, the evidence version;
* ``rejections``   the reason record of refused settlements.

The schema objects are compared with the expected definitions every time a ledger file is opened; a missing or edited
table / trigger is an error (``LedgerError``).  SQLite cannot stop someone with write access to the file from dropping a
trigger; the check makes that visible instead of silent.

Rules (each one tested in ``tests/test_ledger.py``)
---------------------------------------------------
issue
    Only ``status == "OK"`` forecasts with a distribution; ``issued_mode`` is ``live`` or ``retrospective`` (taken from the
    ``rmf.api.Prediction`` or passed explicitly with a bare ``Forecast``).  ``asof <= issued_at <= ledger clock``.
    Keyed forecast (``Forecast.forecast_key``, ``rmf.forecast_key``; every OK row of ``api.predict`` / ``predict_bundle``
    made from bars): the ledger is idempotent on the key -- the same key with the same distribution (and the same
    ``forecast_id``) writes nothing and returns the key (the first record, its issue time and evidence class stand); the
    same key with another distribution is refused (``ForecastKeyConflict``, reason ``forecast_key_conflict``: the key says
    the information, the model and the query were the same, so this must not happen); another key is another row, also
    when the ``forecast_id`` is the same (same model / target / time, other information).  The confidence level and the
    threshold of a query are not in the key: two such views of one distribution are ONE row.
    Unkeyed forecast (``forecast_key`` None: a hand-made ``Forecast``, a ``prepared=`` request): a ``forecast_id`` that is
    already in the ledger is ALWAYS refused (``IssueRejected("duplicate_forecast_id")``), also when the content is
    identical: the pilot id does not contain the information set, so "same id" does not imply "same forecast".
reference
    ``issue`` returns the row's reference: its ``forecast_key``, or its ``forecast_id`` when it has no key.  ``settle``,
    ``due_at``, ``forecast``, ``outcome`` take a reference: a key, or a ``forecast_id`` that names ONE row (several keyed
    rows under one id: ``SettleRejected("ambiguous_forecast_id")``); ``pending`` / ``settle_due`` list references.
due
    By bar identity, not by nominal time: the forecast is due when bar ``k + d + h`` of its target stream (``k`` = the last
    bar visible at ``asof``) is available.  ``due_at`` returns that bar's first availability, or None while it does not exist.
settle
    Evidence is a ``Store``.  The ledger finds ``k`` in the evidence as-of the recorded ``asof``, verifies that this bar is the
    recorded reference bar (close time equal, close equal to ``reference_price`` within ``REFERENCE_PRICE_RTOL``), reads
    the entry bar ``k + d`` and the exit bar ``k + d + h`` from the evidence as-of ``received_at`` (so a bar or a revision
    that was not available at ``received_at`` is never used), and derives ``y = log C[k+d+h] - log C[k+d]`` (section 7).
    There is no parameter for a caller-supplied return.  ``received_at`` may not lie after the ledger clock.  A forecast
    whose exit bar is not available at ``received_at`` is refused (``not_due``).  A repeated settlement never writes: the
    same truth returns the stored outcome unchanged, a different truth is refused (``conflicting_outcome``).
metrics
    ``metrics(asof)`` uses outcomes whose settled entry and exit vintages were available and recorded by ``asof``.
    Rows are split into three evidence classes that are never pooled:
    ``live``            issued as live AND recorded by the ledger before the exit bar became available;
    ``live_unverified`` issued as live but recorded when the outcome was already knowable (not forward evidence);
    ``retrospective``   issued as retrospective.
    Per class, per (d, h) and pooled: n, CRPS, sCRPS = CRPS / (vol_k sqrt(h)) (the volatility standardiser: the causal
    close-to-close EWMA at bar k, derived by the ledger from the evidence as-of ``asof`` and stored with the outcome), NLL,
    PIT values, PIT-KS, central-interval coverage at ``calibration.coverage_levels``, direction hit rate, mean predicted and
    mean realised log-return.  "Pooled" is the row mean over all (d, h); it is not the evaluation balanced score L.
    With a ``LabelConfig`` the label span rule of section 7 is applied and the excluded rows are counted.

Bundle rows (``rmf.bundle.predict_bundle``): ``issue`` accepts a ``BundlePrediction`` and
records its canonical record (``model_id = bundle_id``; target stream / d / h of the bundle's settlement member) exactly
like a member forecast -- same checks, same table, same settlement. A bare ``api.predict_pool`` row has no
canonical record and is refused (``invalid_forecast``).  ``metrics`` / ``settled_rows`` take an optional ``model_id``
filter (None = all models), so a bundle and its members can share one ledger. Mixed-bar rows without common-event evidence
are excluded from quality metrics and recalibration rows. ``metrics(include_unverified_pool=True)`` includes them as
finest-member settlement diagnostics, with their original evidence class and an explicit count.

A bundle row is keyed too (``bundle_id`` + the contributing member keys); its ``pool`` column holds
``BundlePrediction.pool_record()`` -- every member with its status / skip reason / forecast identity and the members'
disagreement -- next to the union mixture of the record (``Issued.pool``).

Schema versions. New files use v3 and store a PIT pool in a separate distribution column. Legacy v2 files
retain keys and the Gaussian format. Legacy v1 files use forecast ids. Older schemas keep their DDL and are
opened in place without migration. Use a new v3 file to issue PIT-mapped forecasts.

Forward-period manifest (``Ledger(forward_manifest=...)``): inside its window a retrospective row, or a model it does not
freeze, is refused (``retrospective_under_forward_manifest``). Signed bar evidence: ``SignedStore(store, signature)``
(HMAC-SHA256 of the store's content hash, :func:`sign_store`) is verified with the ledger's trusted provider key
(``Ledger(bar_signing_key=...)``) before settlement (``bar_signature_invalid``); :func:`sign_bars` / :func:`verify_bars`
sign the light ``k, k+d, k+d+h`` bar records.
Register / promote live in ``rmf.registry``; the CLI commands in ``rmf.cli``.  The recorded ``data_version`` stays the pilot whole-store hash (``same_data_version`` only records whether
the evidence happens to be the same store); the information identity of a forecast is its ``forecast_key``.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

from . import dist as D
from . import forecast_key as FK
from .api import ISSUED_LIVE, ISSUED_RETRO, PoolPrediction, Prediction
from .calibration import coverage_of_pit, ks_uniform
from .config import iso_to_ns, load_defaults
from .features import _vol_series
from .forecast import STATUS_OK, Forecast, ForecastSchemaError, pool_event_alignment
from .forecast_distribution import PIT_POOL_TYPE, PITPool, _canonical_wire_pool_weights
from .labels import LabelConfig, _span_limit_ns
from .store import Store

LEDGER_SCHEMA = "rmf-ledger/v3"
LEDGER_SCHEMA_V2 = "rmf-ledger/v2"
LEDGER_SCHEMA_V1 = "rmf-ledger/v1"
LEDGER_SCHEMAS = (LEDGER_SCHEMA_V1, LEDGER_SCHEMA_V2, LEDGER_SCHEMA)
DIST_TYPE = "gmm_v1"
EVIDENCE_STORE = "store"
ISSUED_MODES = (ISSUED_LIVE, ISSUED_RETRO)
CLASS_LIVE, CLASS_LIVE_UNVERIFIED, CLASS_RETRO = "live", "live_unverified", "retrospective"
EVIDENCE_CLASSES = (CLASS_LIVE, CLASS_LIVE_UNVERIFIED, CLASS_RETRO)
REFERENCE_PRICE_RTOL = 1e-9                # numerical guard: the API stores exp(log C[k]), not C[k] itself
SCORE_CHUNK = 20000                        # rows per closed-form CRPS block (memory only; no effect on any number)

# reason codes
R_DUPLICATE = "duplicate_forecast_id"
R_STATUS = "status_not_ok"
R_INVALID = "invalid_forecast"
R_MODE = "issued_mode"
R_TIME = "issue_time"
R_UNKNOWN_FORECAST = "unknown_forecast"
R_EVIDENCE = "unsupported_evidence"
R_RECEIVED = "received_at_after_ledger_clock"
R_UNKNOWN_STREAM = "unknown_stream"
R_REFERENCE_MISSING = "reference_bar_missing"
R_REFERENCE_TIME = "reference_time_mismatch"
R_REFERENCE_PRICE = "reference_price_mismatch"
R_NOT_DUE = "not_due"
R_INCONSISTENT = "evidence_inconsistent"
R_CONFLICT = "conflicting_outcome"
R_FORWARD_MANIFEST = "retrospective_under_forward_manifest"
R_SIGNATURE = "bar_signature_invalid"
R_KEY_CONFLICT = "forecast_key_conflict"   # one forecast_key, another distribution (or another record identity)
R_AMBIGUOUS = "ambiguous_forecast_id"      # a forecast_id that names several keyed rows: give the forecast_key

_TABLES = ("ledger_meta", "forecasts", "outcomes", "rejections")
_KEYS_V1 = {"ledger_meta": "key", "forecasts": "forecast_id", "outcomes": "forecast_id", "rejections": "rejection_id"}
_KEYS_V2 = {"ledger_meta": "key", "forecasts": "row_key", "outcomes": "row_key", "rejections": "rejection_id"}
_FORECAST_COLS = (
    "model_id TEXT NOT NULL, data_version TEXT NOT NULL, "
    "label_version TEXT NOT NULL, scope_version TEXT NOT NULL, calibration_version TEXT NOT NULL, "
    "target_stream TEXT NOT NULL, asof_ns INTEGER NOT NULL, issued_at_ns INTEGER NOT NULL, "
    "issued_mode TEXT NOT NULL CHECK (issued_mode IN ({modes})), "
    "last_target_event_time_ns INTEGER NOT NULL, reference_price REAL NOT NULL, reference_time_ns INTEGER NOT NULL, "
    "currency TEXT NOT NULL, return_start TEXT NOT NULL, d INTEGER NOT NULL CHECK (d >= 0), "
    "h INTEGER NOT NULL CHECK (h >= 1), horizon_nominal_seconds REAL NOT NULL, clock TEXT NOT NULL, "
    "status TEXT NOT NULL CHECK (status = '{ok}'), n_context_pooled INTEGER NOT NULL, "
    "n_context_attended INTEGER NOT NULL, selection_method TEXT NOT NULL, selection_hash TEXT NOT NULL, "
    "context_contract TEXT NOT NULL, dist_type TEXT NOT NULL, weights TEXT NOT NULL, loc TEXT NOT NULL, "
    "scale TEXT NOT NULL, warnings TEXT NOT NULL, extra_warnings TEXT NOT NULL, recorded_at_ns INTEGER NOT NULL")
_OUTCOME_COLS = (
    "evidence_kind TEXT NOT NULL, "
    "evidence_source TEXT NOT NULL, evidence_data_version TEXT NOT NULL, same_data_version INTEGER NOT NULL, "
    "bar_seconds REAL NOT NULL, ref_k INTEGER NOT NULL, ref_bar_close_ns INTEGER NOT NULL, ref_close REAL NOT NULL, "
    "entry_bar_close_ns INTEGER NOT NULL, entry_available_ns INTEGER NOT NULL, entry_close REAL NOT NULL, "
    "exit_bar_close_ns INTEGER NOT NULL, exit_available_ns INTEGER NOT NULL, exit_due_ns INTEGER NOT NULL, "
    "exit_close REAL NOT NULL, realized_log_return REAL NOT NULL, standardiser REAL, "
    "standardiser_rule TEXT NOT NULL, received_at_ns INTEGER NOT NULL, recorded_at_ns INTEGER NOT NULL")


def _ddl(schema: str = LEDGER_SCHEMA) -> dict[str, str]:
    """The expected schema objects of a ledger file of ``schema`` (``rmf-ledger/v1``: exactly the 1.0.0 file, kept so
    that an existing ledger opens and keeps working; ``rmf-ledger/v2``: the keyed ledger, module docstring)."""
    if schema not in LEDGER_SCHEMAS:
        raise LedgerError(f"unsupported ledger schema {schema!r}")
    keyed = schema != LEDGER_SCHEMA_V1
    modes = ", ".join(f"'{m}'" for m in ISSUED_MODES)
    fcols = _FORECAST_COLS.format(modes=modes, ok=STATUS_OK)
    keys = _KEYS_V2 if keyed else _KEYS_V1
    payload = ""
    if schema == LEDGER_SCHEMA:
        payload = (f", distribution TEXT, CHECK ((dist_type = '{DIST_TYPE}' AND distribution IS NULL) OR "
                   f"(dist_type = '{PIT_POOL_TYPE}' AND distribution IS NOT NULL))")
    if keyed:
        forecasts = ("CREATE TABLE forecasts (row_key TEXT PRIMARY KEY NOT NULL, forecast_id TEXT NOT NULL, "
                     f"forecast_key TEXT, {fcols}, pool TEXT{payload})")
        outcomes = ("CREATE TABLE outcomes (row_key TEXT PRIMARY KEY NOT NULL REFERENCES forecasts(row_key), "
                    f"forecast_id TEXT NOT NULL, {_OUTCOME_COLS})")
    else:
        forecasts = f"CREATE TABLE forecasts (forecast_id TEXT PRIMARY KEY NOT NULL, {fcols})"
        outcomes = (f"CREATE TABLE outcomes (forecast_id TEXT PRIMARY KEY NOT NULL REFERENCES forecasts(forecast_id), "
                    f"{_OUTCOME_COLS})")
    out = {
        "ledger_meta": "CREATE TABLE ledger_meta (key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)",
        "forecasts": forecasts,
        "outcomes": outcomes,
        "rejections": (
            "CREATE TABLE rejections ("
            "rejection_id INTEGER PRIMARY KEY AUTOINCREMENT, forecast_id TEXT NOT NULL, reason TEXT NOT NULL, "
            "detail TEXT NOT NULL, evidence_kind TEXT NOT NULL, evidence_data_version TEXT NOT NULL, "
            "received_at_ns INTEGER NOT NULL, recorded_at_ns INTEGER NOT NULL)"),
    }
    for t in _TABLES:
        key = keys[t]
        out[f"{t}_no_update"] = (f"CREATE TRIGGER {t}_no_update BEFORE UPDATE ON {t} "
                                 f"BEGIN SELECT RAISE(ABORT, '{t} is append-only: UPDATE refused'); END")
        out[f"{t}_no_delete"] = (f"CREATE TRIGGER {t}_no_delete BEFORE DELETE ON {t} "
                                 f"BEGIN SELECT RAISE(ABORT, '{t} is append-only: DELETE refused'); END")
        out[f"{t}_no_replace"] = (f"CREATE TRIGGER {t}_no_replace BEFORE INSERT ON {t} "
                                  f"WHEN EXISTS (SELECT 1 FROM {t} WHERE {key} = NEW.{key}) "
                                  f"BEGIN SELECT RAISE(ABORT, '{t} is append-only: {key} already recorded'); END")
    k = keys["outcomes"]
    out["outcomes_need_forecast"] = (
        "CREATE TRIGGER outcomes_need_forecast BEFORE INSERT ON outcomes "
        f"WHEN NOT EXISTS (SELECT 1 FROM forecasts WHERE {k} = NEW.{k}) "
        "BEGIN SELECT RAISE(ABORT, 'outcomes: forecast_id was never issued'); END")
    if keyed:
        out["forecasts_by_id"] = "CREATE INDEX forecasts_by_id ON forecasts (forecast_id)"
    return out


def _norm_sql(sql: str) -> str:
    return " ".join(str(sql).split())


# --------------------------------------------------------------------------------------------------------------------
class LedgerError(RuntimeError):
    """The ledger file is not a valid ledger, or a request is malformed."""


class _Refusal(LedgerError):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


class IssueRejected(_Refusal):
    """The forecast was not recorded (``reason`` is one of the ``R_*`` codes)."""


class SettleRejected(_Refusal):
    """No outcome was recorded (``reason`` is one of the ``R_*`` codes); the reason is kept in ``rejections``."""


class ForecastKeyConflict(IssueRejected):
    """``reason = "forecast_key_conflict"``: a forecast whose ``forecast_key`` is already recorded with ANOTHER
    distribution (or another ``forecast_id``).  The key says the information, the model and the query were the same, so
    the distribution must be too; the first record stands and nothing is written."""


@dataclass(frozen=True)
class Issued:
    """A recorded forecast: the canonical ``Forecast`` exactly as issued + what the ledger added."""
    forecast: Forecast
    issued_mode: str
    extra_warnings: tuple
    recorded_at: int                 # the ledger's own clock when the row was written (int64 UTC ns)
    pool: dict | None = None         # a bundle row: its members, their statuses, the disagreement (BundlePrediction.pool_record)

    @property
    def ref(self) -> str:
        """The ledger reference of the row: its ``forecast_key`` when it has one, else its ``forecast_id``."""
        return self.forecast.forecast_key or self.forecast.forecast_id


@dataclass(frozen=True)
class Outcome:
    """A settled forecast.  Times are int64 UTC ns; closes are the evidence closes; ``realized_log_return`` is derived."""
    forecast_id: str
    evidence_kind: str
    evidence_source: str
    evidence_data_version: str
    same_data_version: bool          # the evidence store is the store version the forecast was made from (informative)
    bar_seconds: float
    ref_k: int                       # bar counter of the reference bar in the evidence stream
    ref_bar_close: int
    ref_close: float
    entry_bar_close: int             # bar k + d
    entry_available: int
    entry_close: float
    exit_bar_close: int              # bar k + d + h
    exit_available: int              # availability of the exit row that was used (its revision visible at received_at)
    exit_due: int                    # first availability of the exit bar = the instant the forecast became due
    exit_close: float
    realized_log_return: float       # log C[k+d+h] - log C[k+d]
    standardiser: float | None       # vol_k * sqrt(h) (None while bar k is inside the volatility warm-up)
    standardiser_rule: str
    received_at: int
    recorded_at: int
    forecast_key: str | None = None  # the settled row's forecast_key (None: an unkeyed row, every row of a v1 ledger)

    @property
    def ref(self) -> str:
        return self.forecast_key or self.forecast_id

    def truth(self) -> tuple:
        """What a repeated settlement must reproduce: the identities and closes of the bars and the derived return."""
        return (self.ref_bar_close, self.entry_bar_close, self.entry_close, self.exit_bar_close, self.exit_close,
                self.realized_log_return)


def evidence_class(issued_mode: str, issue_recorded_at: int, exit_due: int) -> str:
    """``live`` only if the ledger itself recorded the forecast before its exit bar became available."""
    if issued_mode == ISSUED_RETRO:
        return CLASS_RETRO
    return CLASS_LIVE if int(issue_recorded_at) < int(exit_due) else CLASS_LIVE_UNVERIFIED


def _ns(x, what: str) -> int:
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return int(x)
    if isinstance(x, str):
        return iso_to_ns(x)
    raise LedgerError(f"{what} must be a tz-aware ISO-8601 string or int64 UTC ns, got {type(x).__name__}")


def _is_int(v) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


# --------------------------------------------------------------------------------------------------------------------
class _StoreEvidence:
    """Read access to a ``Store`` through as-of views only (a bar / revision is used only if visible at the given instant)."""
    kind = EVIDENCE_STORE

    def __init__(self, store: Store, halflife: float, warmup: int, floor: float):
        self.store = store
        self.source = str(store.name)
        self.data_version = str(store.data_version)
        self._sids = set(store.streams)
        self._vol = (float(halflife), int(warmup), float(floor))
        self._recv: dict = {}        # (sid, received_at) -> bars visible then
        self._state: dict = {}       # (sid, asof) -> (n visible, close time, close, vol of the last visible bar)

    def has(self, sid: str) -> bool:
        return sid in self._sids

    def _bars(self, sid: str, asof_ns: int):
        n = self.store.visible_count(sid, asof_ns)
        w = self.store.view(asof_ns).window(sid, n_bars=n)
        if not bool(w.mask.all()):
            raise SettleRejected(R_INCONSISTENT, f"{sid}: the as-of view does not return every visible bar")
        return w.close_time, w.available, w.ohlcv[:, 3]

    def bars_at(self, sid: str, received_ns: int):
        key = (sid, int(received_ns))
        if key not in self._recv:
            self._recv[key] = self._bars(sid, int(received_ns))
        return self._recv[key]

    def asof_state(self, sid: str, asof_ns: int) -> tuple:
        key = (sid, int(asof_ns))
        if key not in self._state:
            ct, _, cl = self._bars(sid, int(asof_ns))
            n = int(ct.shape[0])
            if n == 0:
                self._state[key] = (0, -1, float("nan"), None)
            else:
                halflife, warmup, floor = self._vol
                vol_k = None
                if n - 1 >= warmup and bool(np.isfinite(cl).all()) and bool((cl > 0).all()):
                    r = np.full(n, np.nan)
                    r[1:] = np.diff(np.log(cl))
                    v = float(_vol_series(r, halflife, floor)[n - 1])
                    vol_k = v if np.isfinite(v) and v > 0 else None
                self._state[key] = (n, int(ct[n - 1]), float(cl[n - 1]), vol_k)
        return self._state[key]

    def first_available(self, sid: str) -> np.ndarray:
        return self.store.data(sid).first_avail

    def bar_seconds(self, sid: str) -> float:
        return float(self.store.bar_seconds(sid))


# --------------------------------------------------------------------------------------------------------------------
def _read_pit_pool(payload: str) -> PITPool:
    try:
        return PITPool.from_dict(json.loads(payload))
    except (KeyError, TypeError, ValueError) as exc:
        raise LedgerError(f"invalid stored PIT pool: {exc}") from exc


def _same_pit_pool(left: str, right: str) -> bool:
    if left == right:
        return True

    def signature(value):
        members = json.loads(value)["members"]
        weights = _canonical_wire_pool_weights(m["weight"] for m in members)
        return sorted((w, sorted(zip(m["weights"], m["loc"], m["scale"])),
                       m.get("pit_u", []), m.get("pit_g", [])) for w, m in zip(weights, members))

    try:
        return signature(left) == signature(right)
    except (KeyError, TypeError, ValueError):
        return False


def _scrps_by_rule(rules: np.ndarray, values: np.ndarray) -> list[dict]:
    """Use only like-standardised rows in each aggregate, retaining warm-up counts."""
    out = []
    for rule in sorted(set(rules)):
        take = rules == rule
        valid = take & np.isfinite(values)
        out.append({"standardiser_rule": str(rule), "n": int(take.sum()), "n_scrps": int(valid.sum()),
                    "scrps": float(values[valid].mean()) if valid.any() else None})
    return out


def load_forward_manifest(manifest) -> dict | None:
    """A forward-period manifest: ``{"id", "start", "end", "model_ids"?}`` (a dict or a JSON
    file; times tz-aware ISO-8601 or int ns). Inside ``[start, end)`` the ledger records live rows only, and only of the
    frozen ``model_ids`` when given."""
    if manifest is None:
        return None
    m = json.loads(Path(manifest).read_text(encoding="utf-8")) if isinstance(manifest, (str, os.PathLike)) else dict(manifest)
    from .config import iso_to_ns

    def ns(v):
        return int(v) if isinstance(v, (int, np.integer)) else iso_to_ns(str(v))
    try:
        out = {"id": str(m["id"]), "start": ns(m["start"]), "end": ns(m["end"]),
               "model_ids": frozenset(map(str, m.get("model_ids") or ()))}
    except (KeyError, TypeError, ValueError) as exc:
        raise LedgerError(f"forward manifest needs id / start / end: {exc}") from exc
    if out["end"] <= out["start"]:
        raise LedgerError("forward manifest: end must be after start")
    return out


def sign_store(store: Store, key: bytes) -> str:
    """HMAC-SHA256 of the store's content hash (``data_version``): the data provider's bar signature."""
    import hashlib
    import hmac
    return hmac.new(bytes(key), str(store.data_version).encode(), hashlib.sha256).hexdigest()


class SignedStore:
    """Settlement evidence with a provider signature. The verification key is the LEDGER's (``Ledger(bar_signing_key=)``,
    the trusted provider's key), never the evidence's: ``Ledger.settle`` verifies it before reading any bar."""

    def __init__(self, store: Store, signature: str):
        self.store, self.signature = store, str(signature)

    def verify(self, key: bytes) -> bool:
        import hmac
        return hmac.compare_digest(sign_store(self.store, bytes(key)), self.signature)


def sign_bars(rows, key: bytes) -> str:
    """HMAC-SHA256 of a light bar record (the bars ``k, k+d, k+d+h`` of one forecast, each
    ``{stream, close_time, close}``), in canonical JSON."""
    import hashlib
    import hmac
    body = json.dumps(sorted(({"stream": str(r["stream"]), "close_time": int(r["close_time"]), "close": float(r["close"])}
                              for r in rows), key=lambda r: (r["stream"], r["close_time"])), separators=(",", ":"))
    return hmac.new(bytes(key), body.encode(), hashlib.sha256).hexdigest()


def verify_bars(rows, signature: str, key: bytes) -> bool:
    """The light signed bar evidence of :func:`sign_bars` (the ledger's trusted key)."""
    import hmac
    return hmac.compare_digest(sign_bars(rows, key), str(signature))


class Ledger:
    """Append-only forecast ledger in one SQLite file (see the module docstring for the rules).

    ``path``: the ledger file. Unless ``must_exist``, a new empty database is initialised under a write transaction.  ``config``: a validated config
    mapping; only ``calibration.coverage_levels`` and ``feature.vol_halflife_bars / vol_warmup_bars / vol_floor`` (the
    the volatility standardiser) are read; None = ``configs/defaults.json``.  ``clock``: the ledger's own clock
    (int64 UTC ns; default ``time.time_ns``); every ``recorded_at`` comes from it and no request may be dated after it.
    ``durable`` opts an owned file-backed writer into synchronous commits.
    """

    def __init__(self, path: str | os.PathLike, *, config: Mapping | None = None, clock: Callable[[], int] | None = None,
                 must_exist: bool = False, reference_rtol: float = REFERENCE_PRICE_RTOL,
                 durable: bool = False, forward_manifest: Mapping | str | os.PathLike | None = None,
                 bar_signing_key: bytes | None = None):
        self.path = Path(path)
        self._bar_key = None if bar_signing_key is None else bytes(bar_signing_key)
        self.forward_manifest = load_forward_manifest(forward_manifest)
        cfg = load_defaults() if config is None else config
        self.coverage_levels = [float(x) for x in cfg["calibration"]["coverage_levels"]]
        feat = cfg["feature"]
        self._vol = (float(feat["vol_halflife_bars"]), int(feat["vol_warmup_bars"]), float(feat["vol_floor"]))
        self.standardiser_rule = "ewma_close_to_close:halflife={}:warmup={}:floor={}".format(*self._vol)
        self._clock = clock if clock is not None else time.time_ns
        self._rtol = float(reference_rtol)
        if must_exist and not self.path.exists():
            raise LedgerError(f"no ledger at {self.path}")
        self._con = sqlite3.connect(str(self.path), isolation_level=None)
        # bound every string / blob SQLite hands back (a ledger value is a JSON list of a few numbers; rmf.security)
        from .security import MAX_LEDGER_VALUE_BYTES

        self._con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_LEDGER_VALUE_BYTES)
        self._con.row_factory = sqlite3.Row
        try:
            if durable:
                mode = self._con.execute("PRAGMA journal_mode").fetchone()[0]
                if not self._con.execute("PRAGMA database_list").fetchone()[2] or mode not in {"delete", "wal"}:
                    raise LedgerError("durable ledger requires a file with DELETE or WAL journaling")
                self._con.execute("PRAGMA synchronous = EXTRA")
                if self._con.execute("PRAGMA synchronous").fetchone()[0] != 3:
                    raise LedgerError("could not enable durable SQLite commits")
            self._con.execute("PRAGMA foreign_keys = ON")
            rows = self._schema_rows()
            if not rows and not must_exist:
                with self._tx() as con:
                    # Another opener can have completed setup before the write lock was acquired.
                    rows = self._schema_rows()
                    if not rows and not con.execute("PRAGMA application_id").fetchone()[0] \
                            and not con.execute("PRAGMA user_version").fetchone()[0]:
                        self._create(con)
                        rows = self._schema_rows()
                    self._verify_schema(rows)
            else:
                self._verify_schema(rows)
        except Exception:
            self._con.close()
            raise

    # ------------------------------------------------------------------ file / schema
    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> "Ledger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def now(self) -> int:
        return int(self._clock())

    @contextmanager
    def _tx(self):
        self._con.execute("BEGIN IMMEDIATE")
        try:
            yield self._con
            self._con.execute("COMMIT")
        except BaseException:
            if self._con.in_transaction:
                self._con.execute("ROLLBACK")
            raise

    def _create(self, con) -> None:
        for sql in _ddl(LEDGER_SCHEMA).values():
            con.execute(sql)
        con.execute("INSERT INTO ledger_meta (key, value) VALUES (?, ?)", ("schema_version", LEDGER_SCHEMA))
        con.execute("INSERT INTO ledger_meta (key, value) VALUES (?, ?)", ("created_at_ns", str(self.now())))

    def _schema_rows(self):
        try:
            return self._con.execute(
                "SELECT name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
        except sqlite3.DatabaseError as exc:
            raise LedgerError(f"{self.path} is not a ledger file: {exc}") from exc

    def _verify_schema(self, rows) -> None:
        have = {r["name"]: _norm_sql(r["sql"]) for r in rows}
        ver = None
        if "ledger_meta" in have:
            try:
                ver = self._con.execute("SELECT value FROM ledger_meta WHERE key = 'schema_version'").fetchone()
            except sqlite3.DatabaseError:
                ver = None
        schema = ver["value"] if ver is not None and ver["value"] in LEDGER_SCHEMAS else LEDGER_SCHEMA
        want = {k: _norm_sql(v) for k, v in _ddl(schema).items()}
        if have != want:
            missing = sorted(set(want) - set(have))
            extra = sorted(set(have) - set(want))
            changed = sorted(k for k in set(want) & set(have) if want[k] != have[k])
            raise LedgerError(f"{self.path}: ledger schema integrity check failed "
                              f"(missing={missing}, unexpected={extra}, altered={changed})")
        if ver is None or ver["value"] not in LEDGER_SCHEMAS:
            raise LedgerError(f"{self.path}: unsupported ledger schema {None if ver is None else ver['value']!r}")
        self._keyed = schema != LEDGER_SCHEMA_V1
        self._supports_pit_pool = schema == LEDGER_SCHEMA
        self._kc = "row_key" if self._keyed else "forecast_id"          # the row identity column of forecasts / outcomes

    @property
    def keyed(self) -> bool:
        """Whether forecast identity uses keys (v2 and later)."""
        return self._keyed

    @property
    def schema_version(self) -> str:
        return str(self._con.execute("SELECT value FROM ledger_meta WHERE key = 'schema_version'").fetchone()["value"])

    # ------------------------------------------------------------------ issue
    def issue(self, forecast, *, issued_mode: str | None = None) -> str:
        """Record one forecast; returns its reference (its ``forecast_key``; its ``forecast_id`` when it has no key or
        the file is a v1 ledger).

        ``forecast``: a ``rmf.api.Prediction`` (its ``issued_mode`` is used), a ``rmf.bundle.BundlePrediction`` (its
        canonical record, ``model_id = bundle_id``, is recorded like any prediction, with its ``pool_record``) or a
        canonical ``Forecast`` with an explicit ``issued_mode``.  Refused with ``IssueRejected``: a status other than OK,
        a missing / malformed distribution, an unknown ``issued_mode``, ``issued_at`` before ``asof`` or after the ledger
        clock, a pool row without a canonical record; a keyed forecast whose key is recorded with another distribution
        (``ForecastKeyConflict``; the same key and distribution again is a no-op); an unkeyed forecast whose
        ``forecast_id`` is already recorded (identical content included).  Module docstring, "issue".
        """
        pool = None
        if isinstance(forecast, PoolPrediction):           # a bundle row carries its canonical record; a bare pool row none
            conv = getattr(forecast, "to_prediction", None)
            if conv is None:
                raise IssueRejected(R_INVALID, "a pool row of api.predict_pool has no canonical record; issue the rows of "
                                               "rmf.bundle.predict_bundle")
            rec = getattr(forecast, "pool_record", None)
            pool = rec() if rec is not None and forecast.status == STATUS_OK else None
            forecast = conv()
        if isinstance(forecast, Prediction):
            f, mode, extra = forecast.forecast, forecast.issued_mode, list(forecast.extra_warnings)
            if issued_mode is not None and issued_mode != mode:
                raise IssueRejected(R_MODE, f"issued_mode={issued_mode!r} contradicts the prediction's {mode!r}")
        elif isinstance(forecast, Forecast):
            f, mode, extra = forecast, issued_mode, []
        else:
            raise IssueRejected(R_INVALID, f"expected a Prediction or a Forecast, got {type(forecast).__name__}")
        if mode not in ISSUED_MODES:
            raise IssueRejected(R_MODE, f"issued_mode must be one of {ISSUED_MODES}, got {mode!r}")
        fm = self.forward_manifest
        if fm is not None and fm["start"] <= int(f.asof) < fm["end"]:
            if mode == ISSUED_RETRO:
                raise IssueRejected(R_FORWARD_MANIFEST, f"asof {int(f.asof)} lies in the forward period of manifest "
                                                        f"{fm['id']!r}: only live rows are recorded there")
            if fm["model_ids"] and f.model_id not in fm["model_ids"]:
                raise IssueRejected(R_FORWARD_MANIFEST, f"model {f.model_id!r} is not frozen in manifest {fm['id']!r}")
        if f.status != STATUS_OK:
            raise IssueRejected(R_STATUS, f"only OK forecasts are recorded, got status {f.status!r}")
        if f.pit_pool is not None and not self._supports_pit_pool:
            raise IssueRejected(R_INVALID, "PIT pool forecasts require a v3 ledger")
        try:
            f.validate()                                   # OK row => a well-formed mixture (weights / loc / scale)
        except ForecastSchemaError as exc:
            raise IssueRejected(R_INVALID, str(exc)) from exc
        if not (isinstance(f.forecast_id, str) and f.forecast_id and isinstance(f.target_stream, str) and f.target_stream):
            raise IssueRejected(R_INVALID, "forecast_id and target_stream must be non-empty strings")
        if not (_is_int(f.d) and _is_int(f.h) and f.d >= 0 and f.h >= 1):
            raise IssueRejected(R_INVALID, f"need integer d >= 0 and h >= 1, got d={f.d!r}, h={f.h!r}")
        if not all(_is_int(t) for t in (f.asof, f.issued_at, f.reference_time, f.last_target_event_time)):
            raise IssueRejected(R_INVALID, "asof / issued_at / reference_time / last_target_event_time must be int64 ns")
        ref = float(f.reference_price)
        if not (np.isfinite(ref) and ref > 0):
            raise IssueRejected(R_INVALID, f"reference_price must be a positive finite number, got {f.reference_price!r}")
        if int(f.reference_time) > int(f.asof):
            raise IssueRejected(R_TIME, "reference_time is after asof")
        if int(f.issued_at) < int(f.asof):
            raise IssueRejected(R_TIME, "issued_at is before asof")
        now = self.now()
        if int(f.issued_at) > now:
            raise IssueRejected(R_TIME, "issued_at is after the ledger clock")
        key = f.forecast_key
        if key is not None and not FK.is_key(key):
            raise IssueRejected(R_INVALID, f"forecast_key must be None or a {FK.KEY_SCHEMA} key, got {key!r}")
        dist_type, distribution = DIST_TYPE, None
        if f.pit_pool is None:
            dist = tuple(json.dumps([float(x) for x in term]) for term in (f.weights, f.loc, f.scale))
        else:
            try:
                doc = f.pit_pool.as_dict()
                PITPool.from_dict(doc)
                distribution = json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":"))
            except (TypeError, ValueError, KeyError) as exc:
                raise IssueRejected(R_INVALID, f"invalid PIT pool: {exc}") from exc
            dist_type, dist = PIT_POOL_TYPE, ("[]", "[]", "[]")
        row = (
            str(f.model_id), str(f.data_version), str(f.label_version), str(f.scope_version),
            str(f.calibration_version), f.target_stream, int(f.asof), int(f.issued_at), mode,
            int(f.last_target_event_time), ref, int(f.reference_time), str(f.currency), str(f.return_start), int(f.d),
            int(f.h), float(f.horizon_nominal_seconds), str(f.clock), f.status, int(f.n_context_pooled),
            int(f.n_context_attended), str(f.selection_method), str(f.selection_hash), str(f.context_contract), dist_type,
            *dist, json.dumps([str(x) for x in f.warnings]), json.dumps([str(x) for x in extra]), now,
        )
        pool_json = json.dumps(pool, sort_keys=True) if self._keyed and pool else None
        if not self._keyed:                                   # a 1.0.0 file: the v1 rules (the key is not stored there)
            row, key = (f.forecast_id,) + row, None
        elif key is None:                                  # an unkeyed row: the v1 rule on its forecast_id
            row = ("i:" + f.forecast_id, f.forecast_id, None) + row + (pool_json,)
        else:
            row = ("k:" + key, f.forecast_id, key) + row + (pool_json,)
        if self._supports_pit_pool:
            row += (distribution,)
        try:
            with self._tx() as con:
                if key is not None:
                    old = con.execute("SELECT * FROM forecasts WHERE row_key = ?", ("k:" + key,)).fetchone()
                    if old is not None:
                        if old["forecast_id"] == f.forecast_id and old["dist_type"] == dist_type:
                            if distribution is not None:
                                if _same_pit_pool(old["distribution"], distribution):
                                    return key
                            else:
                                stored = tuple(old[name] for name in ("weights", "loc", "scale"))
                                if stored == dist or sorted(zip(*(json.loads(x) for x in stored))) == sorted(
                                    zip(f.weights, f.loc, f.scale)
                                ):
                                    return key
                        raise ForecastKeyConflict(R_KEY_CONFLICT, f"{key} is recorded with another distribution or "
                                                                  "forecast_id; a ledger row is never replaced")
                    if con.execute("SELECT 1 FROM forecasts WHERE row_key = ?", ("i:" + f.forecast_id,)).fetchone():
                        raise IssueRejected(R_DUPLICATE, f"{f.forecast_id} is already recorded without a forecast_key")
                elif con.execute("SELECT 1 FROM forecasts WHERE forecast_id = ?", (f.forecast_id,)).fetchone() is not None:
                    raise IssueRejected(R_DUPLICATE, f"{f.forecast_id} is already recorded; a ledger row is never replaced")
                con.execute("INSERT INTO forecasts VALUES (" + ", ".join("?" * len(row)) + ")", row)
        except sqlite3.IntegrityError as exc:              # a schema constraint or the append-only trigger said no
            raise IssueRejected(R_DUPLICATE if "already recorded" in str(exc) else R_INVALID, str(exc)) from exc
        return key if key is not None else f.forecast_id

    def _forecast_row(self, ref: str):
        """The forecasts row a reference names: a ``forecast_key`` (v2), else an unkeyed row's ``forecast_id`` or the id of the only keyed
        row with that id.  None when nothing matches; ``SettleRejected("ambiguous_
        forecast_id")`` when a forecast_id names several keyed rows (the caller must give the key)."""
        ref = str(ref)
        if not self._keyed:
            return self._con.execute("SELECT * FROM forecasts WHERE forecast_id = ?", (ref,)).fetchone()
        if FK.is_key(ref):
            r = self._con.execute("SELECT * FROM forecasts WHERE row_key = ?", ("k:" + ref,)).fetchone()
            if r is not None:
                return r
        # Older v2 writers could mix an unkeyed row with keyed rows under the same ID.
        unkeyed = self._con.execute("SELECT * FROM forecasts WHERE row_key = ?", ("i:" + ref,)).fetchone()
        if unkeyed is not None:
            return unkeyed
        rows = self._con.execute("SELECT * FROM forecasts WHERE forecast_id = ? LIMIT 2", (ref,)).fetchall()
        if len(rows) > 1:
            raise SettleRejected(R_AMBIGUOUS, f"{ref} names several recorded forecasts (different forecast_key: other "
                                              "information); give the forecast_key")
        return rows[0] if rows else None

    def _row_key_of(self, r) -> str | None:
        return r["forecast_key"] if self._keyed else None

    def forecast(self, ref: str) -> Issued | None:
        """The recorded forecast (None if never issued).  ``ref``: its ``forecast_key`` or its ``forecast_id`` (a
        forecast_id that names several keyed rows is refused, ``SettleRejected("ambiguous_forecast_id")``)."""
        r = self._forecast_row(ref)
        if r is None:
            return None
        pool = json.loads(r["pool"]) if self._keyed and r["pool"] is not None else None
        pit = _read_pit_pool(r["distribution"]) if r["dist_type"] == PIT_POOL_TYPE and self._supports_pit_pool else None
        if r["dist_type"] != DIST_TYPE and pit is None:
            raise LedgerError(f"unsupported stored distribution {r['dist_type']!r}")
        f = Forecast(
            forecast_id=r["forecast_id"], model_id=r["model_id"], data_version=r["data_version"],
            label_version=r["label_version"], scope_version=r["scope_version"], calibration_version=r["calibration_version"],
            target_stream=r["target_stream"], asof=r["asof_ns"], issued_at=r["issued_at_ns"],
            last_target_event_time=r["last_target_event_time_ns"], reference_price=r["reference_price"],
            reference_time=r["reference_time_ns"], currency=r["currency"], return_start=r["return_start"], d=r["d"], h=r["h"],
            horizon_nominal_seconds=r["horizon_nominal_seconds"], clock=r["clock"], status=r["status"],
            n_context_pooled=r["n_context_pooled"], n_context_attended=r["n_context_attended"],
            selection_method=r["selection_method"], selection_hash=r["selection_hash"], context_contract=r["context_contract"],
            **({"pit_pool": pit} if pit is not None else {name: json.loads(r[name]) for name in ("weights", "loc", "scale")}),
            warnings=json.loads(r["warnings"]), forecast_key=self._row_key_of(r))
        return Issued(f, r["issued_mode"], tuple(json.loads(r["extra_warnings"])), int(r["recorded_at_ns"]), pool)

    def pending(self) -> list[str]:
        """References of the recorded forecasts that have no outcome yet (oldest ``asof`` first): the ``forecast_key`` of a
        keyed row, the ``forecast_id`` of an unkeyed one (every row of a v1 ledger)."""
        k = self._kc
        ref = "COALESCE(f.forecast_key, f.forecast_id)" if self._keyed else "f.forecast_id"
        rows = self._con.execute(
            f"SELECT {ref} AS ref FROM forecasts f LEFT JOIN outcomes o ON o.{k} = f.{k} "
            f"WHERE o.{k} IS NULL ORDER BY f.asof_ns, {ref}").fetchall()
        return [r["ref"] for r in rows]

    # ------------------------------------------------------------------ evidence / due rule
    def _evidence(self, evidence) -> _StoreEvidence:
        if isinstance(evidence, _StoreEvidence):
            return evidence
        if isinstance(evidence, SignedStore):
            if self._bar_key is None:
                raise SettleRejected(R_SIGNATURE, "signed evidence needs a ledger opened with bar_signing_key")
            if not evidence.verify(self._bar_key):
                raise SettleRejected(R_SIGNATURE, f"the bar signature of store {evidence.store.name!r} does not verify")
            evidence = evidence.store
        if not isinstance(evidence, Store):
            raise SettleRejected(R_EVIDENCE, f"evidence must be a versioned rmf.store.Store, got {type(evidence).__name__}")
        return _StoreEvidence(evidence, *self._vol)

    def _reference(self, row, ev: _StoreEvidence) -> tuple[int, int, float, float | None]:
        """Find bar k in the evidence as-of the recorded asof and verify it IS the recorded reference bar."""
        sid = row["target_stream"]
        if not ev.has(sid):
            raise SettleRejected(R_UNKNOWN_STREAM, f"the evidence has no stream {sid!r}")
        n, ct_k, c_k, vol_k = ev.asof_state(sid, row["asof_ns"])
        if n == 0:
            raise SettleRejected(R_REFERENCE_MISSING, f"{sid}: no bar is visible in the evidence at the forecast's asof")
        if ct_k != int(row["reference_time_ns"]):
            raise SettleRejected(R_REFERENCE_TIME, f"{sid}: the last bar visible at asof closes at {ct_k}, the forecast's "
                                                   f"reference bar at {int(row['reference_time_ns'])}")
        ref = float(row["reference_price"])
        if not (np.isfinite(c_k) and c_k > 0 and abs(c_k - ref) <= self._rtol * abs(ref)):
            raise SettleRejected(R_REFERENCE_PRICE, f"{sid}: evidence close {c_k!r} of the reference bar differs from the "
                                                    f"recorded reference_price {ref!r}")
        return n - 1, ct_k, c_k, vol_k

    def due_at(self, forecast_id: str, evidence) -> int | None:
        """First availability (int64 ns) of the exit bar ``k + d + h`` in ``evidence``; None while that bar does not exist.
        The reference bar is verified first (``SettleRejected`` if the evidence is not about this forecast).
        ``forecast_id``: the row's reference (its ``forecast_key`` or a ``forecast_id`` that names one row)."""
        row = self._forecast_row(forecast_id)
        if row is None:
            raise SettleRejected(R_UNKNOWN_FORECAST, f"{forecast_id} was never issued")
        ev = self._evidence(evidence)
        k = self._reference(row, ev)[0]
        first = ev.first_available(row["target_stream"])
        kx = k + int(row["d"]) + int(row["h"])
        return int(first[kx]) if kx < first.shape[0] else None

    def _derive(self, row, ev: _StoreEvidence, received: int) -> Outcome:
        sid, d, h = row["target_stream"], int(row["d"]), int(row["h"])
        k, ref_ct, ref_close, vol_k = self._reference(row, ev)
        ct, av, cl = ev.bars_at(sid, received)
        first = ev.first_available(sid)
        ke, kx = k + d, k + d + h
        if kx >= ct.shape[0]:
            if kx < first.shape[0]:
                raise SettleRejected(R_NOT_DUE, f"{sid}: exit bar k+d+h is available at {int(first[kx])}, after "
                                                f"received_at {received}")
            raise SettleRejected(R_NOT_DUE, f"{sid}: exit bar k+d+h does not exist in the evidence yet")
        if int(ct[k]) != ref_ct:
            raise SettleRejected(R_INCONSISTENT, f"{sid}: bar counter {k} is a different bar at asof and at received_at")
        if not (int(ct[ke]) < int(ct[kx]) and int(first[ke]) <= int(first[kx]) <= received
                and int(av[ke]) <= received and int(av[kx]) <= received):
            raise SettleRejected(R_INCONSISTENT, f"{sid}: entry / exit bars violate bar_close or availability order")
        pair = np.asarray(cl[[ke, kx]], dtype=np.float64)
        if not (bool(np.isfinite(pair).all()) and bool((pair > 0).all())):
            raise SettleRejected(R_INCONSISTENT, f"{sid}: entry / exit close is not a positive finite price")
        logc = np.log(pair)
        return Outcome(
            forecast_id=row["forecast_id"], evidence_kind=ev.kind, evidence_source=ev.source,
            evidence_data_version=ev.data_version, same_data_version=ev.data_version == row["data_version"],
            bar_seconds=ev.bar_seconds(sid), ref_k=k, ref_bar_close=ref_ct, ref_close=ref_close,
            entry_bar_close=int(ct[ke]), entry_available=int(av[ke]), entry_close=float(pair[0]),
            exit_bar_close=int(ct[kx]), exit_available=int(av[kx]), exit_due=int(first[kx]), exit_close=float(pair[1]),
            realized_log_return=float(logc[1] - logc[0]),
            standardiser=None if vol_k is None else float(vol_k * np.sqrt(float(h))),
            standardiser_rule=self.standardiser_rule, received_at=received, recorded_at=-1,
            forecast_key=self._row_key_of(row))

    # ------------------------------------------------------------------ settle
    def _log_rejection(self, forecast_id: str, exc: SettleRejected, ev, received: int) -> None:
        kind = getattr(ev, "kind", "")
        version = getattr(ev, "data_version", "")
        with self._tx() as con:
            seen = con.execute("SELECT 1 FROM rejections WHERE forecast_id = ? AND reason = ? AND evidence_data_version = ?",
                               (str(forecast_id), exc.reason, version)).fetchone()
            if seen is None:                   # one reason record per (forecast, reason, evidence version)
                con.execute("INSERT INTO rejections (forecast_id, reason, detail, evidence_kind, evidence_data_version, "
                            "received_at_ns, recorded_at_ns) VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (str(forecast_id), exc.reason, exc.detail, kind, version, int(received), self.now()))

    def _outcome_from_row(self, r) -> Outcome:
        key = None
        if self._keyed and str(r["row_key"]).startswith("k:"):
            key = str(r["row_key"])[2:]
        return Outcome(
            forecast_id=r["forecast_id"], evidence_kind=r["evidence_kind"], evidence_source=r["evidence_source"],
            evidence_data_version=r["evidence_data_version"], same_data_version=bool(r["same_data_version"]),
            bar_seconds=r["bar_seconds"], ref_k=r["ref_k"], ref_bar_close=r["ref_bar_close_ns"], ref_close=r["ref_close"],
            entry_bar_close=r["entry_bar_close_ns"], entry_available=r["entry_available_ns"], entry_close=r["entry_close"],
            exit_bar_close=r["exit_bar_close_ns"], exit_available=r["exit_available_ns"], exit_due=r["exit_due_ns"],
            exit_close=r["exit_close"], realized_log_return=r["realized_log_return"], standardiser=r["standardiser"],
            standardiser_rule=r["standardiser_rule"], received_at=r["received_at_ns"], recorded_at=r["recorded_at_ns"],
            forecast_key=key)

    def outcome(self, forecast_id: str) -> Outcome | None:
        """The recorded outcome (None while the forecast is not settled); ``forecast_id``: the row's reference."""
        row = self._forecast_row(forecast_id)
        if row is None:
            return None
        k = self._kc
        r = self._con.execute(f"SELECT * FROM outcomes WHERE {k} = ?", (row[k],)).fetchone()
        return None if r is None else self._outcome_from_row(r)

    def _settle_one(self, forecast_id: str, ev: _StoreEvidence, received: int) -> Outcome:
        row = self._forecast_row(forecast_id)
        if row is None:
            raise SettleRejected(R_UNKNOWN_FORECAST, f"{forecast_id} was never issued")
        derived = self._derive(row, ev, received)
        k = self._kc
        with self._tx() as con:
            old = con.execute(f"SELECT * FROM outcomes WHERE {k} = ?", (row[k],)).fetchone()
            if old is not None:
                stored = self._outcome_from_row(old)
                if stored.truth() == derived.truth():
                    return stored                          # same truth again: nothing is written, the first record stands
                raise SettleRejected(R_CONFLICT, f"{forecast_id} is settled with realised log-return "
                                                 f"{stored.realized_log_return!r}; this evidence gives "
                                                 f"{derived.realized_log_return!r}.  A recorded outcome is never changed")
            o = replace(derived, recorded_at=self.now())
            vals = (o.evidence_kind, o.evidence_source, o.evidence_data_version, int(o.same_data_version),
                    o.bar_seconds, o.ref_k, o.ref_bar_close, o.ref_close, o.entry_bar_close, o.entry_available,
                    o.entry_close, o.exit_bar_close, o.exit_available, o.exit_due, o.exit_close, o.realized_log_return,
                    o.standardiser, o.standardiser_rule, o.received_at, o.recorded_at)
            vals = ((row["row_key"], o.forecast_id) if self._keyed else (o.forecast_id,)) + vals
            con.execute("INSERT INTO outcomes VALUES (" + ", ".join("?" * len(vals)) + ")", vals)
        return o

    def _received(self, received_at) -> tuple[int, int]:
        now = self.now()
        return (now if received_at is None else _ns(received_at, "received_at")), now

    @staticmethod
    def _check_received(received: int, now: int) -> None:
        if received > now:
            raise SettleRejected(R_RECEIVED, f"received_at {received} is after the ledger clock {now}")

    def settle(self, forecast_id: str, evidence, received_at=None) -> Outcome:
        """Settle one forecast against ``evidence`` (a versioned ``Store``) as known at ``received_at`` (None = now).

        The ledger verifies the reference bar, reads entry and exit bars from the evidence and derives the realised
        log-return; nothing else is accepted.  ``SettleRejected`` (and a ``rejections`` row) if the evidence is not a
        Store, the forecast is unknown, the stream or the reference bar does not match, the exit bar is not available at
        ``received_at`` (``not_due``), ``received_at`` is after the ledger clock, or the forecast is already settled with a
        different truth.  Settling again with the same truth returns the stored outcome and writes nothing.
        """
        received, now = self._received(received_at)
        ev = evidence
        try:
            self._check_received(received, now)
            ev = self._evidence(evidence)
            return self._settle_one(forecast_id, ev, received)
        except SettleRejected as exc:
            self._log_rejection(forecast_id, exc, ev, received)
            raise

    def settle_due(self, evidence, received_at=None) -> dict:
        """Settle every pending forecast that is due in ``evidence`` at ``received_at``.

        Returns ``{"settled": [refs], "not_due": [refs], "no_evidence": [refs], "rejected": {ref: reason}}`` (``ref`` =
        the row's ``forecast_key``, or its ``forecast_id`` when it has none: :meth:`pending`): ``not_due`` rows
        wait for their exit bar, ``no_evidence`` rows have a target stream the evidence does not carry (neither is an error
        nor logged), ``rejected`` rows could not be verified (logged in ``rejections``)."""
        received, now = self._received(received_at)
        self._check_received(received, now)
        ev = self._evidence(evidence)
        out: dict = {"settled": [], "not_due": [], "no_evidence": [], "rejected": {}}
        for fid in self.pending():
            try:
                self._settle_one(fid, ev, received)
                out["settled"].append(fid)
            except SettleRejected as exc:
                if exc.reason == R_NOT_DUE:
                    out["not_due"].append(fid)
                elif exc.reason == R_UNKNOWN_STREAM:
                    out["no_evidence"].append(fid)
                else:
                    self._log_rejection(fid, exc, ev, received)
                    out["rejected"][fid] = exc.reason
        return out

    def rejections(self) -> list[dict]:
        """The reason records of refused settlements, oldest first."""
        return [dict(r) for r in self._con.execute("SELECT * FROM rejections ORDER BY rejection_id").fetchall()]

    # ------------------------------------------------------------------ settled rows -> scores
    def _settled(self, asof_ns: int, label_cfg: LabelConfig | None, model_id: str | None = None, *,
                 include_unverified_pool: bool = False) -> tuple[dict, dict, dict]:
        """Outcome rows usable at ``asof``, label-span exclusions, and unverified event-alignment counts.
        ``model_id``: only the rows of this model / bundle (None = every row)."""
        k = self._kc
        fkey = "f.forecast_key" if self._keyed else "NULL"
        ref = "COALESCE(f.forecast_key, f.forecast_id)" if self._keyed else "f.forecast_id"
        payload = "f.distribution" if self._supports_pit_pool else "NULL"
        rows = self._con.execute(
            f"SELECT f.forecast_id, {fkey} AS forecast_key, {ref} AS ref, f.model_id, f.calibration_version, "
            f"f.dist_type, {payload} AS distribution, "
            "f.target_stream, f.asof_ns, f.issued_mode, f.d, f.h, f.warnings, f.context_contract, "
            "f.weights, f.loc, f.scale, f.recorded_at_ns AS issue_recorded_at_ns, o.bar_seconds, o.ref_bar_close_ns, "
            "o.exit_bar_close_ns, o.exit_due_ns, o.entry_available_ns, o.exit_available_ns, "
            "o.realized_log_return, o.standardiser, o.standardiser_rule, o.recorded_at_ns "
            f"FROM outcomes o JOIN forecasts f ON f.{k} = o.{k} "
            "WHERE o.entry_available_ns <= ? AND o.exit_available_ns <= ? AND o.recorded_at_ns <= ? "
            "AND (? IS NULL OR f.model_id = ?) "
            f"ORDER BY o.exit_due_ns, {ref}",
            (asof_ns, asof_ns, asof_ns, model_id, model_id)).fetchall()
        by = {c: [] for c in EVIDENCE_CLASSES}
        span_out = {c: 0 for c in EVIDENCE_CLASSES}
        event_counts = {"UNVERIFIED": 0, "LEGACY_UNVERIFIED": 0}
        for r in rows:
            c = evidence_class(r["issued_mode"], r["issue_recorded_at_ns"], r["exit_due_ns"])
            if label_cfg is not None and (int(r["exit_bar_close_ns"]) - int(r["ref_bar_close_ns"])
                                          > _span_limit_ns(label_cfg, int(r["d"]), int(r["h"]), float(r["bar_seconds"]))):
                span_out[c] += 1
                continue
            alignment = pool_event_alignment(json.loads(r["warnings"]), r["context_contract"])
            if alignment is not None:
                event_counts[alignment] += 1
                if not include_unverified_pool:
                    continue
            by[c].append(r)
        return by, span_out, event_counts

    @staticmethod
    def _arrays(rows, *, scores=True) -> dict:
        """Per-row arrays and per-row scores of settled rows (closed forms of ``rmf.dist``, log-return space)."""
        n = len(rows)
        plain = np.array([r["dist_type"] == DIST_TYPE for r in rows], dtype=bool)
        mix = [tuple(json.loads(r[k]) for k in ("weights", "loc", "scale")) if gmm else ([], [], [])
               for r, gmm in zip(rows, plain)]
        kmax = max((len(m[0]) for m in mix), default=1)
        w, loc, scl = np.zeros((n, kmax)), np.zeros((n, kmax)), np.ones((n, kmax))   # padding: weight 0, N(0, 1)
        for i, (wi, li, si) in enumerate(mix):
            w[i, :len(wi)], loc[i, :len(li)], scl[i, :len(si)] = wi, li, si
        y = np.array([r["realized_log_return"] for r in rows], dtype=np.float64)
        a = {
            "forecast_id": np.array([r["forecast_id"] for r in rows], dtype=object),
            "forecast_key": np.array([r["forecast_key"] for r in rows], dtype=object),      # None: an unkeyed row
            "ref": np.array([r["ref"] for r in rows], dtype=object),                      # forecast_key or forecast_id
            "model_id": np.array([r["model_id"] for r in rows], dtype=object),
            "calibration_version": np.array([r["calibration_version"] for r in rows], dtype=object),
            "target_stream": np.array([r["target_stream"] for r in rows], dtype=object),
            "d": np.array([r["d"] for r in rows], dtype=np.int64),
            "h": np.array([r["h"] for r in rows], dtype=np.int64),
            "asof": np.array([r["asof_ns"] for r in rows], dtype=np.int64),
            "exit_due": np.array([r["exit_due_ns"] for r in rows], dtype=np.int64),
            "entry_available": np.array([r["entry_available_ns"] for r in rows], dtype=np.int64),
            "exit_available": np.array([r["exit_available_ns"] for r in rows], dtype=np.int64),
            "recorded_at": np.array([r["recorded_at_ns"] for r in rows], dtype=np.int64),
            "y": y,
            "standardiser": np.array([np.nan if r["standardiser"] is None else r["standardiser"] for r in rows],
                                     dtype=np.float64),
            "standardiser_rule": np.array([r["standardiser_rule"] for r in rows], dtype=object),
            "n_components": np.array([len(m[0]) for m in mix], dtype=np.int64),
            "weights": w, "loc": loc, "scale": scl,
        }
        if not scores:
            # Sigma feedback only consumes issued GMM parameters. Still
            # authenticate mapped distributions and preserve cell padding.
            if not plain.all():
                a["pit_distribution"] = np.full(n, None, dtype=object)
                for i in np.flatnonzero(~plain):
                    if rows[i]["dist_type"] != PIT_POOL_TYPE:
                        raise LedgerError(f"unsupported stored distribution {rows[i]['dist_type']!r}")
                    a["pit_distribution"][i] = _read_pit_pool(rows[i]["distribution"]).as_dict()
            return a
        logits = np.full(w.shape, -np.inf)
        logits[w > 0] = np.log(w[w > 0])
        for name in ("crps", "nll", "pit", "p_up", "mean", "std"):
            a[name] = np.empty(n)
        idx = None if plain.all() else np.flatnonzero(plain)
        count = n if idx is None else len(idx)
        for s in range(0, count, SCORE_CHUNK):
            e = min(s + SCORE_CHUNK, count)
            take = slice(s, e) if idx is None else idx[s:e]
            t = (logits[take], loc[take], scl[take])
            a["crps"][take] = D.gmm_crps_np(*t, y[take])
            a["nll"][take] = D.gmm_nll_np(*t, y[take])
            a["pit"][take] = D.gmm_cdf_np(*t, y[take])
            a["p_up"][take] = D.gmm_prob_above_np(*t, np.zeros(e - s))
            a["mean"][take] = D.gmm_mean_np(*t)
            a["std"][take] = np.sqrt(np.maximum(D.gmm_var_np(*t), 0.0))
        mapped = np.flatnonzero(~plain)
        if mapped.size:
            a["pit_distribution"] = np.full(n, None, dtype=object)
            for i in mapped:
                row = rows[i]
                if row["dist_type"] != PIT_POOL_TYPE:
                    raise LedgerError(f"unsupported stored distribution {row['dist_type']!r}")
                pool = _read_pit_pool(row["distribution"])
                a["pit_distribution"][i] = pool.as_dict()
                for name, score in pool.metrics(y[i:i + 1]).items():
                    a[name][i] = score[0]
        a["z"] = (y - a["mean"]) / a["std"]
        with np.errstate(invalid="ignore", divide="ignore"):
            a["scrps"] = a["crps"] / a["standardiser"]                 # NaN where the standardiser is unknown (warm-up)
        return a

    def settled_rows(self, asof=None, *, evidence: str = CLASS_LIVE, label_cfg: LabelConfig | None = None,
                     model_id: str | None = None) -> dict:
        """Matured rows for a later recalibration step: ``{(d, h): {name: array[n]}}``, one evidence class per call.

        Only outcomes with both settled bar vintages available and the outcome recorded by ``asof``
        (None = the ledger clock now); rows are
        ordered by the availability of their exit bar.  ``evidence``: ``"live"`` (default: verified forward rows only),
        ``"live_unverified"`` or ``"retrospective"`` -- classes are never mixed.  Arrays per (d, h):
        ``forecast_id, forecast_key`` (None for an unkeyed row), ``ref`` (the key, else the id: the row's ledger
        reference), ``model_id, calibration_version, target_stream, asof, exit_due, entry_available, exit_available,
        recorded_at`` (identity / time; ``exit_due`` is first exit bar availability; ``entry_available`` and
        ``exit_available`` are the settled vintages' availability),
        ``y`` (realised log-return), ``weights / loc / scale`` ``[n, K]`` (the issued mixture, K = the largest component
        count of the cell; a row with fewer components -- ``n_components`` -- is padded with weight 0, loc 0, scale 1),
        ``pit = F(y)``, ``z = (y - E[r]) / sd[r]`` of the issued mixture, ``mean, std, p_up``, ``crps, nll``,
        ``standardiser`` (vol_k sqrt(h); NaN if unknown), its stored ``standardiser_rule`` and ``scrps``.  ``model_id``: only the rows of this model or
        bundle id (None = every row).  This function changes nothing.
        A cell containing PIT pools also has a pit_distribution array. Mapped rows have n_components = 0
        and their scores are computed from the persisted calibrated CDF; their GMM arrays contain only padding.
        Mixed-bar pools without common-event evidence are excluded from these recalibration rows.
        """
        if evidence not in EVIDENCE_CLASSES:
            raise LedgerError(f"evidence must be one of {EVIDENCE_CLASSES}, got {evidence!r}")
        asof_ns = self.now() if asof is None else _ns(asof, "asof")
        rows = self._settled(asof_ns, label_cfg, self._model_filter(model_id))[0][evidence]
        return self._group_settled(rows)

    def feedback_snapshot(self, asof_ns, label_cfg):
        """One settlement pass for the GMM feedback fit, without scoring unrelated laws."""
        by, excluded, _ = self._settled(asof_ns, label_cfg)
        issued = {m: int(self._con.execute(
            "SELECT COUNT(*) FROM forecasts WHERE issued_mode = ? AND recorded_at_ns <= ?",
            (m, asof_ns)).fetchone()[0]) for m in ISSUED_MODES}
        settled = {c: len(by[c]) for c in EVIDENCE_CLASSES}
        counts = {"issued": issued, "settled": settled,
                  "unsettled_or_excluded": sum(issued.values()) - sum(settled.values())}
        span = None if label_cfg is None else {"max_span_factor": float(label_cfg.max_span_factor),
                                               "span_slack_seconds": float(label_cfg.span_slack_seconds),
                                               "excluded": excluded}
        return {"counts": counts, "span_rule": span}, {c: self._group_settled(by[c], scores=False)
                                                       for c in EVIDENCE_CLASSES}

    def _group_settled(self, rows, *, scores=True):
        a = self._arrays(rows, scores=scores)
        out = {}
        for d, h in sorted({(int(r["d"]), int(r["h"])) for r in rows}):
            sel = (a["d"] == d) & (a["h"] == h)
            cell = {k: v[sel] for k, v in a.items() if k not in ("d", "h")}
            kc = int(cell["n_components"].max())
            if (cell["n_components"] > 0).all():
                cell.pop("pit_distribution", None)
            for name in ("weights", "loc", "scale"):
                cell[name] = cell[name][:, :kc]
            out[(d, h)] = cell
        return out

    # ------------------------------------------------------------------ metrics
    def _cell(self, a: dict, sel: np.ndarray, levels: list) -> dict:
        n = int(sel.sum())
        groups = _scrps_by_rule(a["standardiser_rule"][sel], a["scrps"][sel])
        sc_info = {
            "standardiser_rule": groups[0]["standardiser_rule"] if len(groups) == 1 else None,
            "scrps": groups[0]["scrps"] if len(groups) == 1 else None,
            "n_scrps": sum(g["n_scrps"] for g in groups),
            "scrps_by_standardiser_rule": groups,
        }
        if n == 0:
            return {"n": 0, "crps": None, **sc_info, "nll": None, "pit": [], "pit_ks": None,
                    "coverage": {repr(L): None for L in levels}, "dir_hit_rate": None, "dir_brier": None, "mean_pred_log_return": None,
                    "mean_realized_log_return": None}
        y, pit = a["y"][sel], a["pit"][sel]
        cov = coverage_of_pit(pit, levels)
        return {
            "n": n, "crps": float(a["crps"][sel].mean()), **sc_info, "nll": float(a["nll"][sel].mean()), "pit": [float(x) for x in pit],
            "pit_ks": ks_uniform(pit), "coverage": {repr(L): float(c) for L, c in zip(levels, cov)},
            "dir_hit_rate": float(((a["p_up"][sel] > 0.5) == (y > 0)).mean()),
            "dir_brier": float(((a["p_up"][sel] - (y > 0)) ** 2).mean()),
            "mean_pred_log_return": float(a["mean"][sel].mean()), "mean_realized_log_return": float(y.mean()),
        }

    @staticmethod
    def _model_filter(model_id) -> str | None:
        if model_id is not None and not (isinstance(model_id, str) and model_id):
            raise LedgerError(f"model_id must be a non-empty string or None, got {model_id!r}")
        return model_id

    def metrics(self, asof=None, *, coverage_levels=None, label_cfg: LabelConfig | None = None,
                model_id: str | None = None, include_unverified_pool: bool = False) -> dict:
        """Quality of the settled forecasts as known at ``asof`` (None = the ledger clock now); see the module docstring.

        The report's ``standardiser_rule`` is the unique stored rule, or None if no such rule exists. The
        configured rule for new settlements is ``settlement_standardiser_rule``. Per-cell ``scrps`` is None
        if multiple stored rules occur, and ``scrps_by_standardiser_rule`` gives the separate counts and scores.
        ``classes[c] = {"overall": cell, "by_dh": [cell + d + h, ...]}`` for ``c`` in ``live``, ``live_unverified``,
        ``retrospective`` (kept apart, never pooled).  A cell holds ``n, crps, scrps (+ n_scrps), nll, pit, pit_ks,
        coverage{level}, dir_hit_rate, dir_brier, mean_pred_log_return, mean_realized_log_return``; numbers are None for ``n == 0``.
        ``model_id``: only the forecasts of this model or bundle id (the result then also carries ``"model_id"``); None =
        all models.
        ``include_unverified_pool``: include mixed-bar pools as finest-member settlement diagnostics. The result
        identifies these rows in ``"event_alignment"`` whenever present, including otherwise eligible legacy rows.
        """
        mid = self._model_filter(model_id)
        asof_ns = self.now() if asof is None else _ns(asof, "asof")
        levels = [float(x) for x in (self.coverage_levels if coverage_levels is None else coverage_levels)]
        if not levels or any(not (0.0 < L < 1.0) for L in levels):
            raise LedgerError("coverage levels must lie strictly inside (0, 1)")
        if not isinstance(include_unverified_pool, bool):
            raise LedgerError("include_unverified_pool must be a boolean")
        by, span_out, event_counts = self._settled(asof_ns, label_cfg, mid, include_unverified_pool=include_unverified_pool)
        issued = {m: int(self._con.execute("SELECT COUNT(*) FROM forecasts WHERE issued_mode = ? AND recorded_at_ns <= ? "
                                           "AND (? IS NULL OR model_id = ?)", (m, asof_ns, mid, mid)).fetchone()[0])
                  for m in ISSUED_MODES}
        classes = {}
        for c in EVIDENCE_CLASSES:
            a = self._arrays(by[c])
            cells = []
            for d, h in sorted({(int(r["d"]), int(r["h"])) for r in by[c]}):
                cells.append({"d": d, "h": h, **self._cell(a, (a["d"] == d) & (a["h"] == h), levels)})
            classes[c] = {"overall": self._cell(a, np.ones(len(by[c]), dtype=bool), levels), "by_dh": cells}
        n_settled = {c: len(by[c]) for c in EVIDENCE_CLASSES}
        rules = sorted({row["standardiser_rule"] for rows in by.values() for row in rows})
        out = {
            "asof": asof_ns, "coverage_levels": levels,
            "standardiser_rule": rules[0] if len(rules) == 1 else None, "standardiser_rules": rules,
            "settlement_standardiser_rule": self.standardiser_rule,
            "span_rule": None if label_cfg is None else {"max_span_factor": float(label_cfg.max_span_factor),
                                                         "span_slack_seconds": float(label_cfg.span_slack_seconds),
                                                         "excluded": span_out},
            "counts": {"issued": issued, "settled": n_settled,
                       "unsettled_or_excluded": sum(issued.values()) - sum(n_settled.values())},
            "classes": classes,
        }
        if mid is not None:
            out["model_id"] = mid
        if any(event_counts.values()):
            out["event_alignment"] = {"counts": event_counts, "included_as_finest_settlement_proxy": include_unverified_pool}
        return out


__all__ = ["Ledger", "LedgerError", "IssueRejected", "SettleRejected", "ForecastKeyConflict", "Issued", "Outcome",
           "evidence_class", "LEDGER_SCHEMA", "LEDGER_SCHEMA_V1", "LEDGER_SCHEMA_V2", "LEDGER_SCHEMAS", "EVIDENCE_CLASSES", "CLASS_LIVE",
           "CLASS_LIVE_UNVERIFIED", "CLASS_RETRO", "REFERENCE_PRICE_RTOL", "R_KEY_CONFLICT", "R_AMBIGUOUS"]
