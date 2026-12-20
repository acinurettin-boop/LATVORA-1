# Data format

LATVORA reads bars from a **store**: a directory of per-instrument bar streams plus instrument metadata. You build it
from your own data.

## Bars (`latvora-bars/v1`)

One row per bar:

| Column | Required | Type / rule |
|---|---|---|
| `instrument_id` | yes | non-empty string |
| `bar_close` | yes | the bar's close instant: int64 UTC nanoseconds, or a tz-aware datetime / ISO-8601 text |
| `available_at` | yes | when the bar was published; `bar_close <= available_at` |
| `received_at` | no | when your system received it; `available_at <= received_at` |
| `close` | yes | finite, > 0 |
| `open`, `high`, `low` | no | all present or all absent; > 0; `low <= min(open, close)`, `high >= max(open, close)` |
| `volume` | no | finite, >= 0 |
| `bar_seconds` | no | equal to the request's bar size |

Nothing is repaired, filled, sorted or dropped by the validator. A violation is refused with a typed reason such as
`BARS_OHLC_INCONSISTENT` or `BARS_AVAILABLE_AFTER_DECISION`. The full list is in
[PUBLIC_API.md](../PUBLIC_API.md#3-input-contract-latvora-barsv1).

```python
from rmf import latvora as L
L.validate_bars(bars_dataframe, 3600.0)          # raises rmf.bars_contract.BarsRefusal on the first violation
L.validate_store("data/stores/hourly")           # every stream of a store
L.minimum_history("SELF", 3600.0)                # bars per target needed to fit and to predict
```

## Instrument metadata

Each instrument carries category fields: `asset_class`, `quote_currency`, `calendar_id` (the market; REL groups peers
by it), `volume_kind` and `price_adjustment`. REL needs a `calendar_id` for every target.

## Building a store

```python
from rmf.bars import validate_bars
from rmf.ids import MetaTable
from rmf.store import Store

clean, report = validate_bars(bars, ohlc_tol=0.0, allow_close_only=False, build_cutoff_ns=None)
Store.build(clean, MetaTable.from_dict({"instruments": [...]}), name="my-hourly").save("data/stores/hourly")
```

`examples/_common.py` builds a store from the bundled synthetic bars and can serve as a template.

## Point-in-time rules

* A bar is visible at a decision time only if its access time (`received_at`, else `available_at`) is at or before
  it.
* Training labels are purged at split boundaries.
* REL peer statistics use only peers whose latest bar is visible at the same decision time and fresh enough
  (`net.rel_fresh_bars`).

## Stream ids and targets

A stream id is `<instrument_id>@<bar_seconds>`, for example `AAA@3600.0`. Predictions take a list of stream ids, an
as-of time and a list of `[d, h]` query cells in bars.
