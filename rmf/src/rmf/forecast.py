"""Canonical Forecast record, pilot subset.

The pilot parquet and ledger formats carry the identity/time/context fields
and a log-return Gaussian mixture (``weights``/``loc``/``scale``).  Every derived number (E[exp r]-1, p_up,
intervals, ...) must be computed from that one distribution; none is stored here.
Live forecasts may also carry a PIT-mapped CDF pool through the served JSON distribution.
Rows whose ``status != "OK"`` carry identity/time/status only (numbers are null).

Timestamps are int64 UTC nanoseconds in memory and ``timestamp[ns, UTC]`` in
parquet (tz-aware at every external boundary).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from decimal import Decimal
import hashlib
import json
import math
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
import pyarrow as pa

if TYPE_CHECKING:
    from .forecast_distribution import PITPool

STATUS_OK = "OK"
POOL_EVENT_ALIGNMENT_UNVERIFIED = "POOL_EVENT_ALIGNMENT_UNVERIFIED"
STATUS_CODES = (
    "OK",
    "UNKNOWN_TARGET",
    "UNSUPPORTED_QUERY",
    "UNSUPPORTED_CLOCK",
    "UNSUPPORTED_SCOPE",
    "STALE_DATA",
    "TARGET_NOT_CURRENT",
    "INSUFFICIENT_HISTORY",
    "NO_CONTEXT_UNSUPPORTED",
)
WARNING_CODES = (
    "NO_CONTEXT",
    "UNSEEN_TARGET",
    "RETROSPECTIVE",
    "UNVALIDATED_COMBINATION",
    "CONTEXT_TRUNCATED",
    "VINTAGE_UNAVAILABLE",
    "CURRENCY_UNKNOWN",
    "PLACEBO_MODEL",
    POOL_EVENT_ALIGNMENT_UNVERIFIED,
)
_STATUS_CODE_SET = frozenset(STATUS_CODES)
_WARNING_CODE_SET = frozenset(WARNING_CODES)
CLOCK_TARGET_BARS = "target_bars"


def pool_event_alignment(warnings, context_contract: str | None) -> str | None:
    """Identify a current or legacy mixed-bar forecast without common-event evidence."""
    if warnings and POOL_EVENT_ALIGNMENT_UNVERIFIED in warnings:
        return "UNVERIFIED"
    bars = (context_contract or "").partition(";")[0]
    # Bundle members have distinct resolutions, even when the old :g formatting rounded two sizes alike.
    if bars.startswith("bundle-v1:") and "," in bars:
        return "LEGACY_UNVERIFIED"
    return None


TS = pa.timestamp("ns", tz="UTC")
LIST_F64 = pa.list_(pa.float64())

# Canonical flat schema (field order is part of the contract).
FORECAST_SCHEMA = pa.schema(
    [
        pa.field("forecast_id", pa.string()),
        pa.field("model_id", pa.string()),
        pa.field("data_version", pa.string()),
        pa.field("label_version", pa.string()),
        pa.field("scope_version", pa.string()),
        pa.field("calibration_version", pa.string()),
        pa.field("target_stream", pa.string()),
        pa.field("asof", TS),
        pa.field("issued_at", TS),
        pa.field("last_target_event_time", TS),
        pa.field("reference_price", pa.float64()),
        pa.field("reference_time", TS),
        pa.field("currency", pa.string()),
        pa.field("return_start", pa.string()),
        pa.field("d", pa.int32()),
        pa.field("h", pa.int32()),
        pa.field("horizon_nominal_seconds", pa.float64()),
        pa.field("clock", pa.string()),
        pa.field("status", pa.string()),
        pa.field("n_context_pooled", pa.int32()),
        pa.field("n_context_attended", pa.int32()),
        pa.field("selection_method", pa.string()),
        pa.field("selection_hash", pa.string()),
        pa.field("context_contract", pa.string()),
        pa.field("weights", LIST_F64),
        pa.field("loc", LIST_F64),
        pa.field("scale", LIST_F64),
        pa.field("warnings", pa.list_(pa.string())),
    ]
)
# Record-file extras: flat Forecast + system/variant/seed/fold/panel (+ ref_close).
RECORD_EXTRA_FIELDS = [
    pa.field("ref_close", pa.float64()),
    pa.field("system", pa.string()),
    pa.field("variant", pa.string()),
    pa.field("seed", pa.int32()),
    pa.field("fold", pa.string()),
    pa.field("panel", pa.string()),
]
RECORD_SCHEMA = pa.schema(list(FORECAST_SCHEMA) + RECORD_EXTRA_FIELDS)

TIME_COLUMNS = ("asof", "issued_at", "last_target_event_time", "reference_time")
_TIME_COLUMN_SET = frozenset(TIME_COLUMNS)
LIST_COLUMNS = ("weights", "loc", "scale")
NUMBER_COLUMNS = LIST_COLUMNS  # sums/derived numbers exist only for OK rows

WEIGHT_SUM_TOL = 1e-5
DISTRIBUTION_SHAPE_INVALID = "FORECAST_DISTRIBUTION_SHAPE_INVALID"
DISTRIBUTION_VALUE_INVALID = "FORECAST_DISTRIBUTION_VALUE_INVALID"
DISTRIBUTION_NONFINITE = "FORECAST_DISTRIBUTION_NONFINITE"
DISTRIBUTION_UNREPRESENTABLE = "FORECAST_DISTRIBUTION_UNREPRESENTABLE"
DISTRIBUTION_BUDGET_EXCEEDED = "FORECAST_DISTRIBUTION_BUDGET_EXCEEDED"
DISTRIBUTION_ERROR_CODES = (
    DISTRIBUTION_SHAPE_INVALID,
    DISTRIBUTION_VALUE_INVALID,
    DISTRIBUTION_NONFINITE,
    DISTRIBUTION_UNREPRESENTABLE,
    DISTRIBUTION_BUDGET_EXCEEDED,
)


class ForecastSchemaError(ValueError):
    def __init__(self, *args, code: str = "LATVORA_FORECAST_SCHEMA_INVALID"):
        super().__init__(*args)
        self.code = code


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=_json_default)


def _json_default(o: Any):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o, key=canonical_json)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def short_hash(obj: Any, n: int = 16) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()[:n]


def forecast_id(model_id: str, data_version: str, target_stream: str, asof_ns: int, d: int, h: int) -> str:
    """Deterministic id: same (model, data version, target, asof, d, h) -> same id."""
    return short_hash([model_id, data_version, target_stream, int(asof_ns), int(d), int(h)], 24)


def return_start_text(d: int) -> str:
    """the return starts at the close of bar k+d (never 'C[k]' for d>0)."""
    d_int = int(d)
    return "close of bar k" if d_int == 0 else f"close of bar k+{d_int}"


@dataclass
class Forecast:
    forecast_id: str
    model_id: str
    data_version: str
    label_version: str
    scope_version: str
    calibration_version: str
    target_stream: str
    asof: int
    issued_at: int
    last_target_event_time: int
    reference_price: float
    reference_time: int
    currency: str
    return_start: str
    d: int
    h: int
    horizon_nominal_seconds: float
    clock: str
    status: str
    n_context_pooled: int = 0
    n_context_attended: int = 0
    selection_method: str = ""
    selection_hash: str = ""
    context_contract: str = ""
    weights: list | None = None
    loc: list | None = None
    scale: list | None = None
    warnings: list = field(default_factory=list)
    # The identity of the information the forecast used (``rmf.forecast_key``, schema latvora-forecast-key/v1; added in
    # 1.1).  Not a column of FORECAST_SCHEMA (record files keep their exact schema); None = unknown (a record built without
    # the bars: ``prepared=`` requests, evaluation records, rows written before 1.1) and on every non-OK row.
    forecast_key: str | None = None
    pit_pool: PITPool | None = field(default=None, repr=False, kw_only=True)

    def distribution_dict(self) -> dict:
        if self.pit_pool is not None:
            return self.pit_pool.as_dict()
        if self.weights is None or self.loc is None or self.scale is None:
            raise ForecastSchemaError(
                "forecast has no distribution to serialize", code=DISTRIBUTION_SHAPE_INVALID
            )
        return {
            "type": "gmm_v1",
            "weights": [float(x) for x in self.weights],
            "loc": [float(x) for x in self.loc],
            "scale": [float(x) for x in self.scale],
        }

    def validate(self) -> None:
        if self.status not in _STATUS_CODE_SET:
            raise ForecastSchemaError(f"unknown status {self.status!r}")
        for w in self.warnings:
            if w not in _WARNING_CODE_SET:
                raise ForecastSchemaError(f"unknown warning {w!r}")
        if self.clock != CLOCK_TARGET_BARS:
            raise ForecastSchemaError(f"unsupported clock {self.clock!r}")
        if self.status == STATUS_OK:
            if self.pit_pool is None:
                check_mixture(self.weights, self.loc, self.scale)
            elif self.pit_pool.n != 1 or any(x is not None for x in (self.weights, self.loc, self.scale)):
                raise ForecastSchemaError("PIT pool forecasts need a single distribution row")
        elif any(x is not None for x in (self.weights, self.loc, self.scale, self.pit_pool)):
            raise ForecastSchemaError("numbers present on a non-OK row")

    def to_row(self) -> dict:
        self.validate()
        if self.pit_pool is not None:
            raise ForecastSchemaError("PIT pools require a different record schema from FORECAST_SCHEMA")
        row = asdict(self)
        del row["pit_pool"]
        return row


def _distribution_parameter(value, name: str, *, ndim: int) -> np.ndarray:
    """Read a real float64 field without losing shape, booleans, or imaginary parts."""
    if isinstance(value, (bool, np.bool_)):
        raise ForecastSchemaError(f"{name} must contain real numbers", code=DISTRIBUTION_VALUE_INVALID)
    if isinstance(value, (list, tuple)) and any(isinstance(item, (bool, np.bool_)) for item in value):
        raise ForecastSchemaError(f"{name} must contain real numbers", code=DISTRIBUTION_VALUE_INVALID)
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ForecastSchemaError(f"{name} must be a rectangular numeric field", code=DISTRIBUTION_SHAPE_INVALID) from exc
    if raw.ndim != ndim:
        shape = "a scalar" if ndim == 0 else "one-dimensional"
        raise ForecastSchemaError(f"{name} must be {shape}", code=DISTRIBUTION_SHAPE_INVALID)
    if raw.dtype.kind in "bcmM":
        raise ForecastSchemaError(f"{name} must contain real numbers", code=DISTRIBUTION_VALUE_INVALID)
    obj_items = None
    try:
        if raw.dtype.kind in "OSU":
            # Object/string inference can hide a complex NumPy scalar or boolean in a mixed sequence.
            obj_items = np.asarray(value, dtype=object)
            if any(
                isinstance(item, (bool, np.bool_, complex, np.complexfloating))
                or (isinstance(item, np.ndarray) and item.dtype.kind in "bc")
                for item in obj_items.flat
            ):
                raise TypeError("non-real distribution parameter")
        result = raw
        if raw.dtype != np.float64:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                result = (
                    raw.astype(np.float64, copy=False)
                    if raw.dtype.kind in "iuf"
                    else np.asarray(value, dtype=np.float64)
                )
    except OverflowError as exc:
        raise ForecastSchemaError(
            f"{name} contains a value outside float64 range", code=DISTRIBUTION_UNREPRESENTABLE
        ) from exc
    except (TypeError, ValueError) as exc:
        raise ForecastSchemaError(f"{name} must contain real numbers", code=DISTRIBUTION_VALUE_INVALID) from exc
    if not np.isfinite(result).all():
        if raw.dtype.kind == "f" and (np.isfinite(raw) & ~np.isfinite(result)).any():
            raise ForecastSchemaError(
                f"{name} contains a value outside float64 range", code=DISTRIBUTION_UNREPRESENTABLE
            )
        if obj_items is not None and any(
            isinstance(item, Decimal) and item.is_finite() and not math.isfinite(float(item))
            for item in obj_items.flat
        ):
            raise ForecastSchemaError(
                f"{name} contains a value outside float64 range", code=DISTRIBUTION_UNREPRESENTABLE
            )
        raise ForecastSchemaError(f"non-finite mixture parameter: {name}", code=DISTRIBUTION_NONFINITE)
    return result


def _mixture_arrays(weights, loc, scale) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fields = ((weights, "weights"), (loc, "loc"), (scale, "scale"))
    if weights is None or loc is None or scale is None:
        missing = ", ".join(name for value, name in fields if value is None)
        raise ForecastSchemaError(f"OK row without distribution ({missing})", code=DISTRIBUTION_SHAPE_INVALID)
    w, m, s = (_distribution_parameter(value, name, ndim=1) for value, name in fields)
    if w.size == 0 or w.shape != m.shape or w.shape != s.shape:
        raise ForecastSchemaError("mixture arrays must be non-empty and equal length", code=DISTRIBUTION_SHAPE_INVALID)
    if (w < 0.0).any() or (s <= 0.0).any():
        raise ForecastSchemaError("mixture weights must be >= 0 and scales > 0", code=DISTRIBUTION_VALUE_INVALID)
    try:
        total = math.fsum(w)
    except OverflowError:
        total = math.inf
    if abs(total - 1.0) > WEIGHT_SUM_TOL:
        raise ForecastSchemaError(
            f"weights sum to {total!r}, tolerance {WEIGHT_SUM_TOL}", code=DISTRIBUTION_VALUE_INVALID
        )
    return w, m, s


def check_mixture(weights, loc, scale) -> None:
    """Validate one predictive mixture, raising ``ForecastSchemaError`` on malformed input."""
    _mixture_arrays(weights, loc, scale)


def _timestamp_array(vals: Any) -> pa.Array:
    """Build a UTC nanosecond Arrow timestamp array while preserving nulls."""
    return pa.array(vals, type=pa.int64()).cast(TS)


def rows_to_table(rows: Sequence[Mapping[str, Any]], *, record: bool = True) -> pa.Table:
    """Rows (dicts keyed by schema field names; time columns int64 ns) -> Arrow table in exact schema."""
    schema = RECORD_SCHEMA if record else FORECAST_SCHEMA
    cols = {}
    for f in schema:
        vals = [r.get(f.name) for r in rows]
        if f.name in _TIME_COLUMN_SET:
            cols[f.name] = _timestamp_array(vals)
        else:
            cols[f.name] = pa.array(vals, type=f.type)
    return pa.table(cols, schema=schema)


def columns_to_table(cols: Mapping[str, Any], *, record: bool = True) -> pa.Table:
    """Column-oriented builder (fast path for evaluate).  ``cols[name]`` is a numpy array / list; time
    columns int64 ns; list columns a list of lists (None allowed for non-OK rows)."""
    schema = RECORD_SCHEMA if record else FORECAST_SCHEMA
    out = {}
    for f in schema:
        v = cols[f.name]
        if isinstance(v, (pa.Array, pa.ChunkedArray)):
            out[f.name] = v if v.type == f.type else v.cast(f.type)
        elif f.name in _TIME_COLUMN_SET:
            out[f.name] = _timestamp_array(v)
        elif pa.types.is_list(f.type):
            out[f.name] = pa.array(list(v), type=f.type)
        else:
            out[f.name] = pa.array(v, type=f.type)
    return pa.table(out, schema=schema)


def check_table_schema(table: pa.Table, *, record: bool = True) -> None:
    """Exact schema check (names, order, types); raises ForecastSchemaError."""
    schema = RECORD_SCHEMA if record else FORECAST_SCHEMA
    if table.schema.names != schema.names:
        missing = [n for n in schema.names if n not in table.schema.names]
        extra = [n for n in table.schema.names if n not in schema.names]
        order_mismatch = not (missing or extra)
        raise ForecastSchemaError(
            f"column mismatch: missing={missing} extra={extra} order_mismatch={order_mismatch}"
        )
    for f in schema:
        got = table.schema.field(f.name).type
        if got != f.type:
            raise ForecastSchemaError(f"column {f.name}: type {got} != {f.type}")


def ns_column(table: pa.Table, name: str) -> np.ndarray:
    """int64 UTC ns of a timestamp column without any pandas datetime round trip."""
    col = table.column(name)
    if col.null_count:
        raise ForecastSchemaError(f"timestamp column {name!r} contains {col.null_count} null value(s)")
    return np.asarray(col.cast(pa.int64()).to_numpy(zero_copy_only=False), dtype=np.int64)