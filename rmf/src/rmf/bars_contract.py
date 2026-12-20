"""Input contract ``latvora-bars/v1``: the one validator of the bars a LATVORA-1 model is fitted on or predicts from.

Used by integrating applications (request rows -> bars, BEFORE the store is built) and by the facade (``rmf.latvora.validate_bars`` / ``validate_store`` / ``minimum_history``).  The contract is
written out in ``PUBLIC_API.md`` ("Input contract"); this module is its implementation.  Nothing is repaired, filled,
sorted or dropped here: a value that breaks the contract is REFUSED with a typed reason (:class:`BarsRefusal`: ``reason``
from :data:`REASONS`, the offending ``row`` and ``column``, a message naming both).

The table
---------
One row per bar.  Columns (anything else is ``BARS_COLUMN_UNKNOWN``):

=================  ===========  =========================================================================================
column             required     type / unit
=================  ===========  =========================================================================================
``instrument_id``  yes          non-empty string
``bar_close``      yes          the bar's close instant: int64 UTC nanoseconds, or a tz-aware datetime / ISO-8601 text
``available_at``   yes          when the bar was published (same types); ``bar_close <= available_at``
``received_at``    no           when the system received the row (same types); ``available_at <= received_at``
``close``          yes          last price, finite and > 0
``open``/``high``  no           finite and > 0; ``open``, ``high``, ``low`` are all present or all absent (NaN / None)
``low``                         (close-only bars); ``low <= min(open, close)``, ``high >= max(open, close)``, exactly
``volume``         no           finite and >= 0; absent (NaN / None) = no volume
``bar_seconds``    no           if given, equal to the request's bar size
=================  ===========  =========================================================================================

Rules (checked in this order; the first violation is the refusal)
-----------------------------------------------------------------
1. columns: the four required columns exist, no unknown column, at least one row      (``BARS_EMPTY`` /
   ``BARS_COLUMN_MISSING`` / ``BARS_COLUMN_UNKNOWN``);
2. types: ids are non-empty strings, prices / volume are numbers (not booleans, not text), times are int64 ns or
   tz-aware; a naive datetime has no time zone and is refused                       (``BARS_DTYPE`` / ``BARS_TIME_NAIVE``);
3. values: finite prices and times, ``close > 0`` (and ``open``/``high``/``low`` > 0 when present), ``volume >= 0``,
   OHLC complete or absent, OHLC consistent with NO tolerance                        (``BARS_NOT_FINITE`` /
   ``BARS_PRICE_NOT_POSITIVE`` / ``BARS_VOLUME_NEGATIVE`` / ``BARS_OHLC_PARTIAL`` / ``BARS_OHLC_INCONSISTENT``);
4. point in time: ``bar_close <= available_at <= received_at``. The operational access time is ``received_at`` when
   provided (``available_at`` otherwise) and must be at or before the decision time when given
   (``BARS_AVAILABLE_BEFORE_CLOSE`` / ``BARS_RECEIVED_BEFORE_AVAILABLE`` / ``BARS_AVAILABLE_AFTER_DECISION``);
5. one bar size: a ``bar_seconds`` column equals the request's                       (``BARS_BAR_SECONDS_MISMATCH``);
6. per instrument: no two rows with the same ``bar_close`` (``BARS_DUPLICATE``); with ``ordered=True`` the rows of an
   instrument come in strictly increasing ``bar_close`` order as given (``BARS_NOT_ORDERED``: nothing is sorted for the
   caller);
7. regularity: consecutive closes of one instrument lie MORE than half a bar apart (``BARS_IRREGULAR``), and a later bar
   is never available before an earlier one (``BARS_AVAILABLE_NOT_MONOTONE``).  Gaps (weekends,
   holidays, halts, missing bars) are allowed and never filled; a daylight-saving shift of a daily close (23 h or 25 h)
   is allowed; a finer series sent under a coarser bar size (for example 30-minute bars as hourly) is refused.

The REL variant needs ``calendar_id`` in the instruments' metadata for every target (the relational group;
``BARS_CALENDAR_MISSING``).  Minimum history (``BARS_HISTORY_TOO_SHORT``): :func:`minimum_history`.

Minimum history (derived from the config, not a constant)
---------------------------------------------------------
* prediction: the release network reads bar ``k`` only (pooled head without a scale encoder, ``scope.history_free``);
  bar ``k`` is observable when the previous bar's volatility is past its warm-up (``features.py``: ``obs[k] = (k - 1) >=
  feature.vol_warmup_bars``), so ``predict_bars = feature.vol_warmup_bars + 2`` visible bars of the target
  (``trainer.pooled_min_history_bars``; the artifact records it as ``scope.min_history_bars``).  A network with a scale
  encoder reads the window: ``feature.vol_warmup_bars + 1 + data.min_observed`` (the API's window rule);
* fit: at least one row that is observable AND has a complete label of the longest trained cell
  (``max(data.delays) + data.horizon_max`` bars after it): ``fit_bars = predict_bars + max(data.delays) +
  data.horizon_max`` bars of each target.  This is a NECESSARY condition (below it nothing can be learned or scored for
  the longest cell); it is not a statement that so few bars give a useful model -- no such number is measured.

Standard library + numpy / pandas (no torch).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ._timestamps import elapsed_ns

BARS_SCHEMA = "latvora-bars/v1"
REQUIRED_COLUMNS = ("instrument_id", "bar_close", "available_at", "close")
OPTIONAL_COLUMNS = ("open", "high", "low", "volume", "bar_seconds", "received_at")
PRICE_COLUMNS = ("open", "high", "low", "close")
COLUMNS = REQUIRED_COLUMNS + OPTIONAL_COLUMNS
HALF_BAR = 0.5                       # rule 7: consecutive closes more than half a bar apart

# typed reasons (stable; listed in the public-API snapshot)
REASONS = {
    "BARS_EMPTY": "no row",
    "BARS_FRAMES_MISMATCH": "not one context frame per feature row (adapter requests)",
    "BARS_COLUMN_MISSING": "a required column is missing",
    "BARS_COLUMN_UNKNOWN": "a column the contract does not define",
    "BARS_DTYPE": "a value of the wrong type (text or boolean for a number, a float for a time, an empty id)",
    "BARS_TIME_NAIVE": "a datetime without a time zone",
    "BARS_NOT_FINITE": "NaN or infinity where a number is required",
    "BARS_PRICE_NOT_POSITIVE": "a price <= 0",
    "BARS_VOLUME_NEGATIVE": "a volume < 0",
    "BARS_OHLC_PARTIAL": "open / high / low partly present",
    "BARS_OHLC_INCONSISTENT": "high < max(open, close) or low > min(open, close)",
    "BARS_AVAILABLE_BEFORE_CLOSE": "available_at (or the decision time of the row) before the bar close",
    "BARS_RECEIVED_BEFORE_AVAILABLE": "received_at before available_at",
    "BARS_AVAILABLE_AFTER_DECISION": "operational access time after the decision time",
    "BARS_BAR_SECONDS_MISMATCH": "a bar of another bar size",
    "BARS_DUPLICATE": "two rows of one instrument with the same bar_close",
    "BARS_NOT_ORDERED": "the rows of an instrument are not in increasing bar_close order",
    "BARS_IRREGULAR": "two closes of one instrument at most half a bar apart",
    "BARS_AVAILABLE_NOT_MONOTONE": "a later bar of one instrument known before an earlier one",
    "BARS_METADATA": "instrument metadata with a field the contract does not define",
    "BARS_FINE_INVALID": "a finer bar size that is not finer than the request's (fine extension)",
    "BARS_FINE_OUTSIDE_BAR": "a finer bar that does not close inside its row's bar (fine extension)",
    "BARS_PEER_CONFLICT": "one peer bar reported with two different values",
    "BARS_CHANNELS": "the context channels are not a subset of open/high/low/close/volume containing close",
    "BARS_CALENDAR_MISSING": "variant REL without calendar_id for a target",
    "BARS_HISTORY_TOO_SHORT": "fewer bars of a target than the fit or the prediction needs",
}


class BarsRefusal(ValueError):
    """Input that breaks ``latvora-bars/v1``.  ``reason`` is a key of :data:`REASONS`; ``row`` (0-based position or a
    label) and ``column`` name the offending value where there is one."""

    def __init__(self, reason: str, message: str, *, row=None, column: str | None = None) -> None:
        if reason not in REASONS:
            raise KeyError(f"unknown bars-contract reason {reason!r}")
        where = []
        if row is not None:
            where.append(f"row {row}")
        if column is not None:
            where.append(f"column {column!r}")
        text = f"{reason}: " + (f"{', '.join(where)}: " if where else "") + message
        super().__init__(text)
        self.reason, self.row, self.column, self.message = reason, row, column, message


@dataclass
class ValidatedBars:
    """The validated table: times as int64 UTC ns, prices as float64 (NaN = absent).  Nothing was changed."""
    frame: pd.DataFrame
    bar_seconds: float
    report: dict = field(default_factory=dict)


def _label(labels, i: int):
    return i if labels is None else labels[i]


def _is_number(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def to_ns(value, *, column: str, row=None) -> int:
    """One instant -> int64 UTC ns.  int = ns; tz-aware datetime / pandas Timestamp / ISO-8601 text with an offset; a
    naive one is ``BARS_TIME_NAIVE``; anything else (a float, a boolean) is ``BARS_DTYPE``."""
    if (value is None or value is pd.NA or value is pd.NaT
            or (isinstance(value, (float, np.floating)) and math.isnan(value))):
        raise BarsRefusal("BARS_NOT_FINITE", "missing time", row=row, column=column)
    if isinstance(value, (bool, np.bool_)):
        raise BarsRefusal("BARS_DTYPE", f"a time must be int64 UTC ns or tz-aware, got {value!r}", row=row, column=column)
    if isinstance(value, (int, np.integer)):
        ns = int(value)
        bounds = np.iinfo(np.int64)
        if ns == bounds.min:
            raise BarsRefusal("BARS_NOT_FINITE", "missing time", row=row, column=column)
        if not bounds.min < ns <= bounds.max:
            raise BarsRefusal("BARS_DTYPE", "time is outside the int64 nanosecond range", row=row, column=column)
        return ns
    if isinstance(value, np.datetime64):
        raise BarsRefusal("BARS_TIME_NAIVE", "numpy datetime64 carries no time zone", row=row, column=column)
    if isinstance(value, (datetime, pd.Timestamp, str)):
        try:
            ts = pd.Timestamp(value)
        except (ValueError, TypeError):
            raise BarsRefusal("BARS_DTYPE", f"not a time: {value!r}", row=row, column=column) from None
        if ts is pd.NaT or pd.isna(ts):
            raise BarsRefusal("BARS_NOT_FINITE", "missing time", row=row, column=column)
        if ts.tzinfo is None:
            raise BarsRefusal("BARS_TIME_NAIVE", f"{value!r} has no time zone (times are instants: UTC ns or tz-aware)",
                              row=row, column=column)
        try:
            return int(ts.tz_convert("UTC").value)
        except (ValueError, OverflowError) as exc:
            raise BarsRefusal("BARS_DTYPE", "time is outside the int64 nanosecond range", row=row, column=column) from exc
    raise BarsRefusal("BARS_DTYPE", f"a time must be int64 UTC ns or tz-aware, got {type(value).__name__}", row=row,
                      column=column)


def _time_column(values, column: str, labels) -> np.ndarray:
    if isinstance(values, pd.Series) and isinstance(values.dtype, pd.DatetimeTZDtype):
        try:
            arr = values.array.as_unit("ns").asi8
        except (ValueError, OverflowError):
            # Fall back to the scalar path to report the offending row.
            arr = np.asarray(values, dtype=object)
    elif isinstance(values, pd.Series) and pd.api.types.is_integer_dtype(values.dtype):
        missing = values.isna().to_numpy()
        if missing.any():
            raise BarsRefusal("BARS_NOT_FINITE", "missing time", row=_label(labels, _first(missing)), column=column)
        arr = values.to_numpy()
    else:
        arr = np.asarray(values)
    if arr.dtype.kind in "iu":
        missing = arr == np.iinfo(np.int64).min if arr.dtype.kind == "i" else None
        outside = arr > np.iinfo(np.int64).max if arr.dtype.kind == "u" else None
        if missing is not None and missing.any():
            raise BarsRefusal("BARS_NOT_FINITE", "missing time", row=_label(labels, _first(missing)), column=column)
        if outside is not None and outside.any():
            raise BarsRefusal("BARS_DTYPE", "time is outside the int64 nanosecond range",
                              row=_label(labels, _first(outside)), column=column)
        return arr.astype(np.int64, copy=False)
    if arr.dtype.kind == "M":
        raise BarsRefusal("BARS_TIME_NAIVE", "numpy datetime64 carries no time zone", row=_label(labels, 0), column=column)
    out = np.empty(len(arr), dtype=np.int64)
    for i, v in enumerate(arr.tolist() if arr.dtype.kind != "O" else list(values)):
        out[i] = to_ns(v, column=column, row=_label(labels, i))
    return out


def _num_column(values, column: str, labels, *, optional: bool) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind in "fiu":
        return arr.astype(np.float64)
    if arr.dtype.kind == "b":
        raise BarsRefusal("BARS_DTYPE", "a boolean is not a number", row=_label(labels, 0), column=column)
    out = np.empty(len(arr), dtype=np.float64)
    for i, v in enumerate(list(values)):
        if v is None and optional:
            out[i] = np.nan
        elif _is_number(v):
            out[i] = float(v)
        else:
            raise BarsRefusal("BARS_DTYPE", f"{v!r} is not a number", row=_label(labels, i), column=column)
    return out


def _first(mask: np.ndarray) -> int:
    return int(np.flatnonzero(mask)[0])


def validate_bars(table, *, bar_seconds: float, decision_time=None, ordered: bool = False,
                  labels: Sequence | None = None, per_instrument: bool = True) -> ValidatedBars:
    """Validate a bars table (module docstring).  ``table``: a ``pandas.DataFrame`` or a sequence of mappings.
    ``decision_time``: rule 4's upper bound -- one instant (int ns or tz-aware) for every row, or an int64 ns array with
    one per row.  ``ordered``: rule 6's order check.  ``labels``: how to name row ``i`` in a refusal (default: its 0-based
    position).  ``per_instrument=False`` skips rules 6-7 (a list of observations in which one bar may be reported more
    than once).  Raises :class:`BarsRefusal`."""
    if not (_is_number(bar_seconds) and math.isfinite(float(bar_seconds)) and float(bar_seconds) > 0):
        raise BarsRefusal("BARS_DTYPE", f"bar_seconds must be a finite number > 0, got {bar_seconds!r}", column="bar_seconds")
    bar_s = float(bar_seconds)
    if isinstance(table, pd.DataFrame):
        df = table
        cols = [str(c) for c in df.columns]
    else:
        rows = list(table or [])
        if any(not isinstance(r, Mapping) for r in rows):
            raise BarsRefusal("BARS_DTYPE", "every row must be a mapping {column: value}")
        cols = sorted({str(k) for r in rows for k in r})
        df = pd.DataFrame({c: [r.get(c) for r in rows] for c in cols}) if rows else pd.DataFrame()
    n = len(df)
    if labels is not None and len(labels) != n:
        raise ValueError("labels must have one entry per row")
    # 1. columns
    if n == 0:
        raise BarsRefusal("BARS_EMPTY", f"{BARS_SCHEMA} needs at least one bar")
    for c in REQUIRED_COLUMNS:
        if c not in cols:
            raise BarsRefusal("BARS_COLUMN_MISSING", f"{BARS_SCHEMA} requires {list(REQUIRED_COLUMNS)}", column=c)
    unknown = sorted(c for c in cols if c not in COLUMNS)
    if unknown:
        raise BarsRefusal("BARS_COLUMN_UNKNOWN", f"{BARS_SCHEMA} defines {list(COLUMNS)} only", column=unknown[0])
    # 2. types
    ids = df["instrument_id"].tolist()
    for i, v in enumerate(ids):
        if not isinstance(v, str) or not v.strip():
            raise BarsRefusal("BARS_DTYPE", f"instrument_id must be a non-empty string, got {v!r}", row=_label(labels, i),
                              column="instrument_id")
    bc = _time_column(df["bar_close"], "bar_close", labels)
    av = _time_column(df["available_at"], "available_at", labels)
    access_column = "received_at" if "received_at" in cols else "available_at"
    access = _time_column(df["received_at"], "received_at", labels) if "received_at" in cols else av
    num = {c: _num_column(df[c], c, labels, optional=c != "close") if c in cols else np.full(n, np.nan)
           for c in ("open", "high", "low", "close", "volume")}
    # 3. values
    c = num["close"]
    bad = ~np.isfinite(c)
    if bad.any():
        raise BarsRefusal("BARS_NOT_FINITE", "close must be finite", row=_label(labels, _first(bad)), column="close")
    bad = c <= 0
    if bad.any():
        raise BarsRefusal("BARS_PRICE_NOT_POSITIVE", f"close must be > 0, got {c[_first(bad)]!r}",
                          row=_label(labels, _first(bad)), column="close")
    o, h, lo = num["open"], num["high"], num["low"]
    for name, arr in (("open", o), ("high", h), ("low", lo)):
        bad = np.isinf(arr)
        if bad.any():
            raise BarsRefusal("BARS_NOT_FINITE", f"{name} must be finite", row=_label(labels, _first(bad)), column=name)
    present = np.stack([~np.isnan(o), ~np.isnan(h), ~np.isnan(lo)])
    partial = present.any(axis=0) & ~present.all(axis=0)
    if partial.any():
        i = _first(partial)
        miss = [nm for nm, p in zip(("open", "high", "low"), present[:, i]) if not p]
        raise BarsRefusal("BARS_OHLC_PARTIAL", "open, high and low are all present or all absent (close-only bar)",
                          row=_label(labels, i), column=miss[0])
    full = present.all(axis=0)
    for name, arr in (("open", o), ("high", h), ("low", lo)):
        bad = full & (arr <= 0)
        if bad.any():
            raise BarsRefusal("BARS_PRICE_NOT_POSITIVE", f"{name} must be > 0", row=_label(labels, _first(bad)), column=name)
    with np.errstate(invalid="ignore"):
        bad_h = full & (h < np.maximum(o, c))
        bad_l = full & (lo > np.minimum(o, c))
    if bad_h.any():
        i = _first(bad_h)
        raise BarsRefusal("BARS_OHLC_INCONSISTENT", f"high {h[i]!r} < max(open, close) {max(o[i], c[i])!r}",
                          row=_label(labels, i), column="high")
    if bad_l.any():
        i = _first(bad_l)
        raise BarsRefusal("BARS_OHLC_INCONSISTENT", f"low {lo[i]!r} > min(open, close) {min(o[i], c[i])!r}",
                          row=_label(labels, i), column="low")
    v = num["volume"]
    bad = np.isinf(v)
    if bad.any():
        raise BarsRefusal("BARS_NOT_FINITE", "volume must be finite or absent", row=_label(labels, _first(bad)),
                          column="volume")
    bad = v < 0
    if bad.any():
        raise BarsRefusal("BARS_VOLUME_NEGATIVE", f"volume must be >= 0, got {v[_first(bad)]!r}",
                          row=_label(labels, _first(bad)), column="volume")
    # 4. point in time
    bad = av < bc
    if bad.any():
        i = _first(bad)
        raise BarsRefusal("BARS_AVAILABLE_BEFORE_CLOSE", f"available_at {_iso(av[i])} < bar_close {_iso(bc[i])}",
                          row=_label(labels, i), column="available_at")
    bad = access < av
    if bad.any():
        i = _first(bad)
        raise BarsRefusal("BARS_RECEIVED_BEFORE_AVAILABLE", f"received_at {_iso(access[i])} < available_at {_iso(av[i])}",
                          row=_label(labels, i), column="received_at")
    if decision_time is not None:
        if isinstance(decision_time, np.ndarray):
            if decision_time.shape != (n,) or decision_time.dtype.kind not in "iu":
                raise ValueError("a decision_time array must hold one int64 ns value per row")
            dt_ns = _time_column(decision_time, "decision_time", labels)
        else:
            dt_ns = np.full(n, to_ns(decision_time, column="decision_time"), dtype=np.int64)
        bad = access > dt_ns
        if bad.any():
            i = _first(bad)
            raise BarsRefusal("BARS_AVAILABLE_AFTER_DECISION",
                              f"{access_column} {_iso(access[i])} > decision time {_iso(dt_ns[i])}", row=_label(labels, i),
                              column=access_column)
    # 5. one bar size
    if "bar_seconds" in cols:
        bs = _num_column(df["bar_seconds"], "bar_seconds", labels, optional=False)
        bad = ~(np.abs(bs - bar_s) <= 1e-9 * max(1.0, bar_s))
        if bad.any():
            raise BarsRefusal("BARS_BAR_SECONDS_MISMATCH", f"bar_seconds {bs[_first(bad)]!r} != the request's {bar_s:g}",
                              row=_label(labels, _first(bad)), column="bar_seconds")
    # 6. duplicates / order, 7. regularity -- per instrument
    codes, uniq = pd.factorize(pd.Series(ids), sort=False)
    half = np.uint64(round(min(HALF_BAR * bar_s * 1e9, int(np.iinfo(np.uint64).max))))
    pos = np.arange(n)
    for g in range(len(uniq) if per_instrument else 0):
        idx = pos[codes == g]
        t = bc[idx]
        if ordered:
            same = t[1:] == t[:-1]
            if same.any():
                j = _first(same) + 1
                raise BarsRefusal("BARS_DUPLICATE", f"{uniq[g]}: a second bar closing at {_iso(t[j])}",
                                  row=_label(labels, int(idx[j])), column="bar_close")
            reversed_order = t[1:] < t[:-1]
            if reversed_order.any():
                j = _first(reversed_order) + 1
                raise BarsRefusal("BARS_NOT_ORDERED", f"{uniq[g]}: bar_close {_iso(t[j])} comes after {_iso(t[j - 1])} "
                                  "(rows are taken in the order given; nothing is sorted)",
                                  row=_label(labels, int(idx[j])), column="bar_close")
            order = np.arange(idx.size)
        else:
            order = np.argsort(t, kind="mergesort")
        ts = t[order]
        step = elapsed_ns(ts[1:], ts[:-1])
        if (step == 0).any():
            j = _first(step == 0) + 1
            raise BarsRefusal("BARS_DUPLICATE", f"{uniq[g]}: a second bar closing at {_iso(ts[j])}",
                              row=_label(labels, int(idx[order[j]])), column="bar_close")
        if (step <= half).any():
            j = _first(step <= half) + 1
            raise BarsRefusal("BARS_IRREGULAR", f"{uniq[g]}: closes {_iso(ts[j - 1])} and {_iso(ts[j])} are "
                              f"{step[j - 1] / 1e9:g} s apart, not more than half a bar ({bar_s / 2:g} s): a finer series "
                              "or overlapping bars", row=_label(labels, int(idx[order[j]])), column="bar_close")
        clocks = {"available_at": av, access_column: access}
        for column, values in clocks.items():
            times = values[idx][order]
            backwards = times[1:] < times[:-1]
            if backwards.any():
                j = _first(backwards) + 1
                raise BarsRefusal("BARS_AVAILABLE_NOT_MONOTONE", f"{uniq[g]}: {column} {_iso(times[j])} precedes "
                                  f"the earlier bar's {_iso(times[j - 1])}",
                                  row=_label(labels, int(idx[order[j]])), column=column)
    out = pd.DataFrame({"instrument_id": ids, "bar_close": bc, "available_at": av, **num})
    if "received_at" in cols:
        out["received_at"] = access
    report = {"schema": BARS_SCHEMA, "n_rows": n, "n_instruments": int(len(uniq)),
              "close_only_rows": int((~full).sum()), "volume_missing_rows": int(np.isnan(v).sum())}
    return ValidatedBars(out, bar_s, report)


def _iso(ns) -> str:
    return pd.Timestamp(int(ns), unit="ns", tz="UTC").isoformat()


def check_channels(channels: Sequence[str]) -> tuple[str, ...]:
    """The context channels of a request: a subset of OHLCV containing ``close`` (``BARS_CHANNELS``)."""
    ch = tuple(channels)
    allowed = ("open", "high", "low", "close", "volume")
    if "close" not in ch or any(c not in allowed for c in ch) or len(set(ch)) != len(ch):
        raise BarsRefusal("BARS_CHANNELS", f"context channels must be distinct names of {allowed} including 'close', "
                                           f"got {ch}", column="channels")
    return ch


def check_calendars(targets: Sequence[str], calendar_of: Mapping[str, str], *, unknown: str = "UNKNOWN") -> None:
    """REL: every target names its market (``calendar_id``); without it instruments would silently form one market."""
    from .ids import missing_category
    missing = sorted(t for t in targets if missing_category(calendar_of.get(t)) or calendar_of.get(t) == unknown)
    if missing:
        raise BarsRefusal("BARS_CALENDAR_MISSING", f"variant REL needs instruments[<id>]['calendar_id'] for every target "
                                                   f"(the relational group); missing for {missing}", column="calendar_id")


# ---------------------------------------------------------------------------------------------------------------------
# minimum history
# ---------------------------------------------------------------------------------------------------------------------
def minimum_history_of(*, vol_warmup_bars: int, delays: Sequence[int], horizon_max: int, history_free: bool = True,
                       min_observed: int | None = None) -> dict:
    """The two minima of the module docstring from the config values they depend on.  ``history_free`` (a pooled head
    without a scale encoder -- the release default; the trainer then writes ``scope.history_free``): bar ``k`` observable,
    ``vol_warmup_bars + 2``.  Otherwise the network reads the target's window and the API's window rule applies: at least
    ``data.min_observed`` observable bars in it, ``vol_warmup_bars + 1 + min_observed``."""
    if history_free:
        p = int(vol_warmup_bars) + 2
        why = "feature.vol_warmup_bars + 2 visible bars of the target (bar k observable; trainer.pooled_min_history_bars)"
    else:
        p = int(vol_warmup_bars) + 1 + int(min_observed)
        why = ("feature.vol_warmup_bars + 1 + data.min_observed visible bars (the network reads the target's window: the "
               "API's data.min_observed rule)")
    dmax = max(int(d) for d in delays)
    inputs = {"feature.vol_warmup_bars": int(vol_warmup_bars), "max(data.delays)": dmax, "data.horizon_max": int(horizon_max)}
    if not history_free:
        inputs["data.min_observed"] = int(min_observed)
    return {"predict_bars": p, "fit_bars": p + dmax + int(horizon_max), "history_free": bool(history_free),
            "inputs": inputs,
            "rule": {"predict_bars": why,
                     "fit_bars": "predict_bars + max(data.delays) + data.horizon_max bars of each target: at least one "
                                 "observable row with a complete label of the longest trained cell (a necessary "
                                 "condition, not a measured sufficient one)"}}


def minimum_history_for_config(cfg: Mapping) -> dict:
    """:func:`minimum_history_of` of a merged config (``feature`` / ``data`` sections)."""
    net = cfg.get("net") or {}
    free = str(net.get("head_shape", "pooled")) == "pooled" and str(net.get("scale_encoder", "none")) == "none"
    return minimum_history_of(vol_warmup_bars=cfg["feature"]["vol_warmup_bars"], delays=cfg["data"]["delays"],
                              horizon_max=cfg["data"]["horizon_max"], history_free=free,
                              min_observed=(cfg.get("data") or {}).get("min_observed"))


def recommended_training_context_bars(cfg: Mapping, bar_seconds: float) -> int:
    """Causal pre-training prefix budget for a sliced history, not a serving minimum.

    Keep the full model windows, at least one day of bars, and eight half-lives
    of the short/medium/slow volatility EWMAs. These extra bars precede the
    first training anchor; they are feature history, not additional targets.
    Eight half-lives leave at most 1/256 of an initial exponential weight.
    This is a conservative operational recommendation, not a guarantee of
    convergence of HAR/seasonality or coverage of newly listed instruments.
    Never fabricate bars when less native history exists.
    """
    b = float(bar_seconds)
    if not math.isfinite(b) or b <= 0:
        raise ValueError("bar_seconds must be positive and finite")
    feature, data = cfg["feature"], cfg["data"]
    h = tuple(float(feature[k]) for k in ("vol_halflife_bars", "vol_fast_halflife", "vol_slow_halflife"))
    if any(not math.isfinite(v) or v <= 0 for v in h):
        raise ValueError("volatility half-lives must be positive and finite")
    windows = [int(data.get(k, 0)) for k in ("lookback", "context_lookback", "pair_window")]
    return max(minimum_history_for_config(cfg)["predict_bars"], *windows,
               math.ceil(8 * max(h)), math.ceil(86400.0 / b))


def minimum_history_for_profile(variant: str, bar_seconds: float, **sized) -> dict:
    """:func:`minimum_history_of` of a release profile (its keys over the schema defaults; ``sized``: the opt-in size
    arguments of ``rmf.profiles``)."""
    from . import profiles as P
    from .config import load_defaults

    prof = P.release_profile(variant, bar_seconds, **sized)
    d = load_defaults()
    warm = prof.get("feature.vol_warmup_bars", d["feature"]["vol_warmup_bars"])
    free = (str(prof.get("net.head_shape", d["net"]["head_shape"])) == "pooled"
            and str(prof.get("net.scale_encoder", d["net"]["scale_encoder"])) == "none")
    out = minimum_history_of(vol_warmup_bars=warm, delays=prof.get("data.delays", d["data"]["delays"]),
                             horizon_max=prof.get("data.horizon_max", d["data"]["horizon_max"]), history_free=free,
                             min_observed=prof.get("data.min_observed", d["data"]["min_observed"]))
    out.update(variant=P._variant(variant), bar_seconds=float(bar_seconds), profile=P.profile_name(variant, bar_seconds))
    return out


def minimum_history_for_artifact(art) -> dict:
    """The minima of a trained artifact: ``scope.min_history_bars`` when it declares it (a history-free network; the API
    refuses fewer bars with ``INSUFFICIENT_HISTORY``), else ``None`` for prediction (an encoder network: the API's window
    rule ``data.min_observed`` applies and is not pre-checked); the fit minimum of its config."""
    data, feat = art.configs.get("data") or {}, art.configs.get("feature") or {}
    free = art.scope.get("history_free") is True and art.scope.get("min_history_bars") is not None
    out = minimum_history_of(vol_warmup_bars=int(feat.get("vol_warmup_bars", 10)), delays=data.get("delays") or [0],
                             horizon_max=int(data.get("horizon_max", 1)), history_free=free,
                             min_observed=int(data.get("min_observed", 1)))
    if free:
        out["predict_bars"] = int(art.scope["min_history_bars"])
    else:
        out["predict_bars"] = None
        out["rule"]["predict_bars"] = "not pre-checked: the artifact encodes a window (the API's data.min_observed rule)"
    return out


def check_history(n_bars: Mapping[str, int], need: int, *, what: str) -> None:
    """``BARS_HISTORY_TOO_SHORT`` naming the first target with fewer than ``need`` bars."""
    short = sorted((t, int(k)) for t, k in n_bars.items() if int(k) < int(need))
    if short:
        t, k = short[0]
        raise BarsRefusal("BARS_HISTORY_TOO_SHORT", f"{t} has {k} bar(s); a {what} needs at least {int(need)} "
                                                    f"(minimum_history: {what}_bars)", column="bar_close")


__all__ = ["BARS_SCHEMA", "REQUIRED_COLUMNS", "OPTIONAL_COLUMNS", "COLUMNS", "REASONS", "BarsRefusal", "ValidatedBars",
           "validate_bars", "to_ns", "check_channels", "check_calendars", "check_history", "minimum_history_of",
           "minimum_history_for_config", "minimum_history_for_profile", "minimum_history_for_artifact"]
