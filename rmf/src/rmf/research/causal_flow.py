"""As-of safe, research-only directed-flow panel from the closed-market CSV contract.

A row for trading day D becomes visible at D+1 00:00 UTC.  Its label is the
next day's close and becomes visible at D+2 00:00 UTC.  No rows from the
supplied test period are constructed.  This is not a replacement for rmf-store.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

DAY_NS = 86_400_000_000_000
CASH_UNIT = 100_000.0
SYMBOL_COLUMNS = (
    "daily_return", "today_volume_tl", "pool_cash_tl", "pool_inventory_units",
    "liquidity_events", "net_liquidity_flow_tl", "ytrmc_held_units",
    "ytrmc_equity_tl",
)


class FlowDataError(ValueError):
    """Source contract or point-in-time restriction has been violated."""


@dataclass(frozen=True)
class FlowPanel:
    symbols: tuple[str, ...]
    dates: tuple[str, ...]
    # [days, targets, 4], strictly available by the end of that trading day
    own: np.ndarray
    # [days, targets, targets], directed paid cash: source -> destination
    graph: np.ndarray
    # [days, targets, 3]: investor signed flow, ownership share, equity change
    investor: np.ndarray
    # [days, targets], prior-only standardiser for log returns
    scale: np.ndarray
    # [days, targets], next-day log return, zero at masked rows
    y: np.ndarray
    train_mask: np.ndarray
    validation_mask: np.ndarray
    asof_ns: np.ndarray
    source_sha256: str

    def rows(self, split: str) -> np.ndarray:
        if split == "train":
            return np.flatnonzero(self.train_mask.any(axis=1))
        if split == "validation":
            return np.flatnonzero(self.validation_mask.any(axis=1))
        raise FlowDataError("Only train/validation can be accessed: test is withheld")


def _utc(s: str) -> datetime:
    try:
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError as exc:
        raise FlowDataError(f"Invalid timestamp: {s!r}") from exc
    if d.tzinfo is None:
        raise FlowDataError(f"Timestamp must include UTC timezone: {s!r}")
    return d.astimezone(timezone.utc)


def _day(s: str) -> datetime:
    try:
        d = datetime.strptime(s, "%Y-%m-%d")
    except ValueError as exc:
        raise FlowDataError(f"Invalid UTC day: {s!r}") from exc
    return d.replace(tzinfo=timezone.utc)


def _records(path: Path):
    if not path.is_file():
        raise FlowDataError(f"Missing source CSV: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise FlowDataError(f"CSV is empty: {path}")
        yield from reader


def _finite(row: dict, field: str) -> float:
    try:
        x = float(row[field])
    except (KeyError, ValueError, TypeError) as exc:
        raise FlowDataError(f"Invalid {field} on {row.get('date_utc')}") from exc
    if not math.isfinite(x):
        raise FlowDataError(f"Non-finite {field} on {row.get('date_utc')}")
    return x


def load_flow_panel(dataset_dir: str | Path, protocol_file: str | Path) -> FlowPanel:
    """Load only chronological training and validation from the supplied data.

    Graph nodes are exactly the target symbols. YTRMC is an exogenous investor
    with signed trade flow, NEVER a target or tradable graph node.
    """
    folder, protocol_path = Path(dataset_dir), Path(protocol_file)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    symbols = tuple(protocol["target_symbols"])
    if len(symbols) < 2 or len(set(symbols)) != len(symbols) or "YTRMC" in symbols:
        raise FlowDataError("Expected unique tradable targets, YTRMC must not be a target")
    if "YTRMC" not in protocol["context_only_symbols"]:
        raise FlowDataError("The investor must be declared context-only")
    if int(protocol["resolution_seconds"]) != 86400:
        raise FlowDataError("This research prototype accepts daily bars only")
    split = protocol["split"]
    train_start = _utc(split["train_start"])
    train_end = _utc(split["train_end"])
    val_start = _utc(split["validation_start"])
    val_end = _utc(split["validation_end"])
    if not (train_start < train_end <= val_start < val_end):
        raise FlowDataError("Invalid chronological train/validation boundaries")
    # Test cutoff intentionally not used to construct features or outcomes.
    symbol_idx = {s: i for i, s in enumerate(symbols)}
    feature_rows: dict[str, dict[str, dict]] = {}
    for row in _records(folder / "ml_features_1d.csv"):
        day, sym = row["date_utc"], row["symbol"]
        if row["split"] not in ("train", "validation") or sym not in symbol_idx:
            continue
        asof = _day(day) + timedelta(days=1)
        if not (train_start <= asof < val_end):
            continue
        if any(field not in row for field in SYMBOL_COLUMNS):
            raise FlowDataError("Missing mandatory feature columns")
        by_symbol = feature_rows.setdefault(day, {})
        if sym in by_symbol:
            raise FlowDataError(f"Duplicate symbol/day feature: {sym}/{day}")
        by_symbol[sym] = row
    dates = tuple(sorted(feature_rows))
    if not dates:
        raise FlowDataError("No train/validation days in the requested protocol")
    n, t = len(symbols), len(dates)
    own = np.zeros((t, n, 4), dtype=np.float32)
    inv = np.zeros((t, n, 3), dtype=np.float32)
    graph = np.zeros((t, n, n), dtype=np.float32)
    scale = np.zeros((t, n), dtype=np.float32)
    y = np.zeros((t, n), dtype=np.float32)
    m_train = np.zeros((t, n), dtype=np.bool_)
    m_val = np.zeros((t, n), dtype=np.bool_)
    asof_ns = np.zeros(t, dtype=np.int64)
    raw_return = np.zeros((t, n), dtype=np.float64)
    date_idx = {s: i for i, s in enumerate(dates)}

    for di, day in enumerate(dates):
        by_symbol = feature_rows[day]
        if set(by_symbol) != set(symbols):
            raise FlowDataError(f"Missing tradable symbols on {day}: {set(symbols)-set(by_symbol)}")
        available = _day(day) + timedelta(days=1)
        asof_ns[di] = int(available.timestamp() * 1_000_000_000)
        for sym, si in symbol_idx.items():
            row = by_symbol[sym]
            ret = _finite(row, "daily_return")
            volume = _finite(row, "today_volume_tl")
            cash = _finite(row, "pool_cash_tl")
            units = _finite(row, "pool_inventory_units")
            holdings = _finite(row, "ytrmc_held_units")
            if volume < 0 or cash <= 0 or units < 0 or holdings < 0:
                raise FlowDataError(f"Negative volume/inventory or nonpositive cash: {day}/{sym}")
            raw_return[di, si] = ret
            own[di, si, :] = (
                float(np.clip(ret, -0.5, 0.5)),
                math.log1p(volume / CASH_UNIT),
                math.log(max(cash / CASH_UNIT, 1e-8)),
                math.log1p(_finite(row, "liquidity_events")),
            )
            # Flow itself comes from the timestamp-checked ledger, not this
            # redundant daily feature. Zero investment remains zero.
            inv[di, si, 1] = holdings / max(holdings + units, 1e-8)
            inv[di, si, 2] = _finite(row, "ytrmc_equity_tl") / 20_000.0 - 1.0
        # Fixed, strictly trailing scale; no learned global scaler that could
        # observe the validation distribution or the test period.
        prev = raw_return[max(0, di - 6):di + 1]
        scale[di, :] = np.maximum(np.std(prev, axis=0), 0.003).astype(np.float32)

    for row in _records(folder / "transactions_ledger.csv"):
        day = row["date_utc"]
        if day not in date_idx:
            continue
        event_at = _utc(row["timestamp_utc"])
        start = _day(day)
        if not (start <= event_at < start + timedelta(days=1)):
            raise FlowDataError(f"Event occurred outside declared trading day: {row['event_id']}")
        amount = _finite(row, "amount_tl")
        if amount < 0:
            raise FlowDataError("Negative transferred cash")
        di = date_idx[day]
        kind, frm, to, sym = row["kind"], row["cash_from"], row["cash_to"], row["symbol"]
        if kind == "POOL_REBALANCE":
            if frm not in symbol_idx or to not in symbol_idx or frm == to:
                raise FlowDataError(f"Invalid directed pool edge: {row['event_id']}")
            graph[di, symbol_idx[frm], symbol_idx[to]] += amount / CASH_UNIT
        elif kind in ("YTRMC_BUY", "YTRMC_SELL"):
            if sym not in symbol_idx:
                raise FlowDataError(f"Invalid investor instrument: {row['event_id']}")
            expected = ("YTRMC_CASH", sym) if kind == "YTRMC_BUY" else (sym, "YTRMC_CASH")
            if (frm, to) != expected:
                raise FlowDataError(f"Investor trade direction mismatch: {row['event_id']}")
            inv[di, symbol_idx[sym], 0] += (1 if kind == "YTRMC_BUY" else -1) * amount / CASH_UNIT
        else:
            raise FlowDataError(f"Unexpected event type: {kind}")

    target_rows: set[tuple[str, str]] = set()
    for row in _records(folder / "ml_targets_next_day.csv"):
        day, sym = row["date_utc"], row["symbol"]
        if day not in date_idx or sym not in symbol_idx:
            continue
        key = (day, sym)
        if key in target_rows:
            raise FlowDataError(f"Duplicate next-day outcome: {key}")
        target_rows.add(key)
        if row["split"] not in ("train", "validation") or row["target_available"] != "1":
            continue
        di, si = date_idx[day], symbol_idx[sym]
        available = _day(day) + timedelta(days=1)
        label_available = available + timedelta(days=1)
        cutoff = train_end if available < train_end else val_end
        if not label_available < cutoff:
            continue
        simple_return = _finite(row, "target_next_day_return")
        if simple_return <= -1.0:
            raise FlowDataError("Impossible log-return label")
        y[di, si] = math.log1p(simple_return) / float(scale[di, si])
        if available < train_end:
            m_train[di, si] = True
        elif val_start <= available < val_end:
            m_val[di, si] = True
    if not m_train.any() or not m_val.any():
        raise FlowDataError("No mature labels in one of the development splits")
    names = ("ml_features_1d.csv", "transactions_ledger.csv", "ml_targets_next_day.csv")
    checksum = hashlib.sha256()
    for name in (*names,):
        checksum.update(name.encode())
        with (folder / name).open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                checksum.update(chunk)
    checksum.update(protocol_path.read_bytes())
    return FlowPanel(symbols, dates, own, graph, inv, scale, y,
                     m_train, m_val, asof_ns, checksum.hexdigest())
