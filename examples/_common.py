"""Shared helpers of the examples: the bundled synthetic bars (package data of ``rmf.smoke``) as a store."""
from __future__ import annotations

from pathlib import Path

from rmf.bars import validate_bars
from rmf.ids import MetaTable, stream_id
from rmf.smoke import load_smoke_bars
from rmf.store import Store


def synthetic_store(root: Path, bar_seconds: float = 3600.0) -> tuple[str, list[str]]:
    """Write the bundled synthetic bars (two markets x four instruments; NOT market data) as a store under ``root``."""
    bars, instruments = load_smoke_bars(bar_seconds)
    clean, _ = validate_bars(bars, ohlc_tol=0.0, allow_close_only=False, build_cutoff_ns=None)
    path = Path(root) / "store"
    Store.build(clean, MetaTable.from_dict(instruments), name="example").save(path)
    targets = sorted(stream_id(r["instrument_id"], bar_seconds) for r in instruments["instruments"])
    return str(path), targets
