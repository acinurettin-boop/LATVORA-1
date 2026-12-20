"""As-of bar store.

Per stream: ``close_time i64[R], available i64[R], revision i32[R], ohlcv f64[R,5], ohlc_present bool[R]``.
``available`` is the operational access time, ``received_at`` when supplied and ``available_at`` otherwise.
When the two differ, ``published`` preserves the original ``available_at``. Rows are ordered by
``(available, bar_close, revision)``.  For a single-revision stream (the normal case) rows
are bars, bar_close is strictly increasing and availability is non-decreasing, so *any as-of view is a prefix*.
A stream with revisions keeps every revision row (vintage); the as-of view then returns, per bar, the highest
revision whose ``available <= asof``.

``data_version`` = sha256 over every stream's arrays (times, revisions, availability, values) and the metadata
digest: it changes if any bar, revision, availability or metadata changes.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .bars import _revision_ids
from .ids import MetaTable, stream_id

STORE_FORMAT = "rmf-store/v1"
OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")


@dataclass
class StreamData:
    instrument_id: str
    bar_seconds: float
    close_time: np.ndarray  # i64[R]
    available: np.ndarray  # i64[R]
    revision: np.ndarray  # i32[R]
    ohlcv: np.ndarray  # f64[R,5]
    ohlc_present: np.ndarray  # bool[R]
    has_revisions: bool
    first_avail: np.ndarray  # i64[K] availability of the first revision of each distinct bar (K <= R)
    published: np.ndarray | None = None  # i64[R] original publication clocks when they differ from available

    @property
    def n_rows(self) -> int:
        return int(self.close_time.shape[0])


def first_release(sd: StreamData) -> StreamData:
    """Point-in-time single-revision view of a revised stream: every bar at its FIRST published revision.

    A later correction (``revision_id > 0``, published later) never reaches a feature, so preparation over many as-of
    times stays causal for each of them; a stream without revisions is returned as is.
    Rows are ordered by close time, the bar counter of the prepared stream."""
    if not sd.has_revisions:
        return sd
    order = np.lexsort((sd.revision, sd.available, sd.close_time))
    ct = sd.close_time[order]
    first = order[np.r_[True, ct[1:] != ct[:-1]]] if ct.size else order
    pub = None if sd.published is None else sd.published[first]
    return StreamData(sd.instrument_id, sd.bar_seconds, sd.close_time[first], sd.available[first],
                      np.zeros(first.size, dtype=sd.revision.dtype), sd.ohlcv[first], sd.ohlc_present[first], False,
                      sd.available[first], pub)


@dataclass(frozen=True)
class BarRef:
    sid: str
    k: int
    close_time: int
    available: int


@dataclass
class Window:
    close_time: np.ndarray  # i64[n]
    available: np.ndarray  # i64[n]
    ohlcv: np.ndarray  # f64[n,5] (NaN where padded)
    ohlc_present: np.ndarray  # bool[n]
    mask: np.ndarray  # bool[n]  True = real bar


def _no_duplicates(ct: np.ndarray) -> bool:
    """``numpy.unique(ct).size == ct.size`` (no bar close appears twice), decided in O(n) when the closes are strictly
    increasing -- the normal single-revision stream, whose rows are in close order -- instead of by a sort."""
    if ct.size < 2 or bool((ct[1:] > ct[:-1]).all()):
        return True
    return bool(np.unique(ct).size == ct.size)


def _canon(a: np.ndarray) -> bytes:
    a = np.ascontiguousarray(a)
    if a.dtype.kind == "f":
        nan = np.isnan(a)
        return np.where(nan, 0.0, a).tobytes() + nan.tobytes()
    return a.tobytes()


def _hash_stream(h, sid: str, sd: StreamData) -> None:
    h.update(sid.encode("utf-8") + b"\x00")
    for arr in (sd.close_time, sd.available, sd.revision, sd.ohlcv, sd.ohlc_present):
        h.update(_canon(arr))
        h.update(b"\x01")
    if sd.published is not None and np.any(sd.published != sd.available):
        h.update(b"published\x00")
        h.update(_canon(sd.published))
        h.update(b"\x01")


def _stream_from_table(t, instrument_id: str, bar_seconds: float) -> StreamData:
    """Decode a stream's parquet columns after an optional operational-time filter."""
    ct = t["close_time"].to_numpy().astype(np.int64)
    av = t["available"].to_numpy().astype(np.int64)
    rv = t["revision"].to_numpy().astype(np.int32)
    ov = np.column_stack([t[c].to_numpy().astype(np.float64) for c in OHLCV_COLUMNS])
    present = np.isfinite(ov[:, :3]).all(axis=1)
    published = t["published"].to_numpy().astype(np.int64) if "published" in t.column_names else None
    if _no_duplicates(ct):
        has_rev, first_av = False, av.copy()
    else:
        has_rev = True
        _, indices = np.unique(ct, return_index=True)
        first_av = av[indices]
    return StreamData(instrument_id, float(bar_seconds), ct, av, rv, ov, present, has_rev, first_av, published)


class Store:
    """Immutable as-of bar store."""

    def __init__(self, name: str, meta: MetaTable, streams: dict[str, StreamData]):
        self.name = name
        self.meta = meta
        self._sd: dict[str, StreamData] = dict(sorted(streams.items()))
        self._data_version: str | None = None

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, bars_df: pd.DataFrame, meta: MetaTable, *, name: str) -> "Store":
        need = ["instrument_id", "bar_seconds", "bar_close", "available_at", "open", "high", "low", "close", "volume"]
        miss = [c for c in need if c not in bars_df.columns]
        if miss:
            raise ValueError(f"bars table missing columns {miss}")
        n = len(bars_df)
        inst = bars_df["instrument_id"].astype(object).to_numpy()
        bsec = bars_df["bar_seconds"].to_numpy(dtype=np.float64)
        for key in ("bar_close", "available_at"):
            ts = bars_df[key]
            if n and (not pd.api.types.is_integer_dtype(ts.dtype) or ts.isna().any()
                      or (ts > np.iinfo(np.int64).max).any() or (ts == np.iinfo(np.int64).min).any()):
                raise ValueError(f"{key} must contain int64 nanoseconds")
        close_t = bars_df["bar_close"].to_numpy(dtype=np.int64)
        published = bars_df["available_at"].to_numpy(dtype=np.int64)
        if (published < close_t).any():
            raise ValueError("bar_close > available_at")
        avail = published
        if "received_at" in bars_df.columns:
            received = bars_df["received_at"]
            if (not pd.api.types.is_integer_dtype(received.dtype) or received.isna().any()
                    or (received > np.iinfo(np.int64).max).any() or (received == np.iinfo(np.int64).min).any()):
                raise ValueError("received_at must contain int64 nanoseconds")
            avail = received.to_numpy(dtype=np.int64)
            if (avail < published).any():
                raise ValueError("available_at > received_at")
            if np.array_equal(avail, published):
                avail = published
        rev = (
            _revision_ids(bars_df["revision_id"])
            if "revision_id" in bars_df.columns
            else np.zeros(n, dtype=np.int32)
        )
        ohlcv = np.column_stack(
            [bars_df[c].to_numpy(dtype=np.float64) for c in OHLCV_COLUMNS]
        ) if n else np.zeros((0, 5))
        ic, _ = pd.factorize(inst, sort=True)
        bc, bu = pd.factorize(bsec, sort=True)
        scode = ic.astype(np.int64) * max(len(bu), 1) + bc.astype(np.int64)
        order = np.lexsort((rev, close_t, avail, scode))
        scode_s = scode[order]
        bounds = np.flatnonzero(np.r_[True, scode_s[1:] != scode_s[:-1], True]) if n else np.array([0])
        streams: dict[str, StreamData] = {}
        for a, b in zip(bounds[:-1], bounds[1:]):
            sel = order[a:b]
            iid = str(inst[sel[0]])
            bs = float(bsec[sel[0]])
            sid = stream_id(iid, bs)
            if sid in streams:
                raise ValueError(f"stream {sid} appears twice (instrument id / bar_seconds collision)")
            ct, av, rv = close_t[sel], avail[sel], rev[sel]
            ov = ohlcv[sel]
            present = np.isfinite(ov[:, :3]).all(axis=1)
            pub = published[sel] if avail is not published else None
            if pub is not None and np.array_equal(pub, av):
                pub = None
            if _no_duplicates(ct):
                has_rev = False
                if not (ct[1:] > ct[:-1]).all():
                    raise ValueError(f"{sid}: bar_close order disagrees with operational availability order")
                if pub is not None and (pub[1:] < pub[:-1]).any():
                    raise ValueError(f"{sid}: available_at decreases along the stream")
                first_av = av.copy()
            else:
                has_rev = True
                # The first receipt for each bar need not be its lowest revision.
                _, indices = np.unique(ct, return_index=True)
                first_av = av[indices]
                if not (first_av[1:] >= first_av[:-1]).all():
                    raise ValueError(f"{sid}: availability of first revisions is not monotone in bar_close")
            streams[sid] = StreamData(iid, bs, ct, av, rv, ov, present, has_rev, first_av, pub)
        return cls(name, meta, streams)

    # ------------------------------------------------------------------ queries
    @property
    def streams(self) -> list[str]:
        return list(self._sd)

    def data(self, sid: str) -> StreamData:
        try:
            return self._sd[sid]
        except KeyError:
            raise KeyError(f"unknown stream {sid!r}") from None

    def bar_seconds(self, sid: str) -> float:
        return self.data(sid).bar_seconds

    def instrument_id(self, sid: str) -> str:
        return self.data(sid).instrument_id

    def asof_latest(self, sid: str) -> int:
        """Latest availability instant in the stream (the as-of after which the stream no longer changes)."""
        sd = self.data(sid)
        return int(sd.available[-1]) if sd.n_rows else -1

    def visible_count(self, sid: str, asof_ns: int) -> int:
        """Number of distinct bars received by ``asof`` (a prefix in close order)."""
        return int(np.searchsorted(self.data(sid).first_avail, int(asof_ns), side="right"))

    @property
    def data_version(self) -> str:
        if self._data_version is None:
            h = hashlib.sha256()
            h.update(STORE_FORMAT.encode())
            for sid, sd in self._sd.items():
                _hash_stream(h, sid, sd)
            h.update(self.meta.digest().encode())
            self._data_version = h.hexdigest()
        return self._data_version

    def _raw_prefix(self, end_ns: int, *, keep_empty=False) -> "Store":
        """Read-only rows before end_ns, retaining every *visible* revision.

        Unlike a forecast snapshot this never replaces a historical bar by
        a later vintage. Consumers that cannot process revisions still refuse
        them. Arrays are immutable store views, not copies of a large panel.
        """
        if int(end_ns) > np.iinfo(np.int64).max:
            return self
        streams = {}
        for sid, sd in self._sd.items():
            n = int(np.searchsorted(sd.available, int(end_ns), side="left"))
            if not n and not keep_empty:
                continue
            if n == sd.n_rows:
                streams[sid] = sd
                continue
            k = int(np.searchsorted(sd.first_avail, int(end_ns), side="left")) if sd.has_revisions else n
            pub = sd.published[:n] if sd.published is not None else None
            if pub is not None and np.array_equal(pub, sd.available[:n]):
                pub = None
            streams[sid] = StreamData(sd.instrument_id, sd.bar_seconds, sd.close_time[:n], sd.available[:n],
                                      sd.revision[:n], sd.ohlcv[:n], sd.ohlc_present[:n], n > k, sd.first_avail[:k], pub)
        return Store(self.name, self.meta, streams)

    def first_release(self) -> "Store":
        """The store with every revised stream replaced by its :func:`first_release` view."""
        if not any(sd.has_revisions for sd in self._sd.values()):
            return self
        return Store(self.name, self.meta, {sid: first_release(sd) for sid, sd in self._sd.items()})

    def view(self, asof_ns: int) -> "AsOfView":
        return AsOfView(self, int(asof_ns))

    # ------------------------------------------------------------------ persistence
    def save(self, directory: str | os.PathLike) -> Path:
        d = Path(directory)
        if d.exists() and any(d.iterdir()):
            raise FileExistsError(f"refusing to overwrite non-empty directory {d}")
        d.mkdir(parents=True, exist_ok=True)
        entries = []
        for i, (sid, sd) in enumerate(self._sd.items()):
            fname = f"stream_{i:05d}.parquet"
            tbl = pa.table(
                {
                    "close_time": sd.close_time,
                    "available": sd.available,
                    "revision": sd.revision,
                    "open": sd.ohlcv[:, 0],
                    "high": sd.ohlcv[:, 1],
                    "low": sd.ohlcv[:, 2],
                    "close": sd.ohlcv[:, 3],
                    "volume": sd.ohlcv[:, 4],
                }
            )
            if sd.published is not None and np.any(sd.published != sd.available):
                tbl = tbl.append_column("published", pa.array(sd.published))
            pq.write_table(tbl, d / fname)
            entries.append(
                {"sid": sid, "instrument_id": sd.instrument_id, "bar_seconds": sd.bar_seconds,
                 "rows": sd.n_rows, "file": fname}
            )
        with open(d / "meta.json", "w", encoding="utf-8") as fh:
            json.dump({"records": self.meta.to_records(), "vocab": self.meta.vocab}, fh, sort_keys=True)
        with open(d / "manifest.json", "w", encoding="utf-8") as fh:
            json.dump(
                {"format": STORE_FORMAT, "name": self.name, "data_version": self.data_version, "streams": entries},
                fh, indent=1,
            )
        return d

    @classmethod
    def load(cls, directory: str | os.PathLike) -> "Store":
        d = Path(directory)
        with open(d / "manifest.json", "r", encoding="utf-8") as fh:
            man = json.load(fh)
        if man.get("format") != STORE_FORMAT:
            raise ValueError(f"unsupported store format {man.get('format')!r}")
        with open(d / "meta.json", "r", encoding="utf-8") as fh:
            mj = json.load(fh)
        meta = MetaTable.from_records(mj["records"], vocab=mj["vocab"])
        streams: dict[str, StreamData] = {}
        for e in man["streams"]:
            t = pq.read_table(d / e["file"])
            streams[e["sid"]] = _stream_from_table(t, e["instrument_id"], e["bar_seconds"])
        store = cls(man["name"], meta, streams)
        if store.data_version != man["data_version"]:
            raise ValueError("store on disk does not match its recorded data_version (corrupted or edited)")
        return store


class AsOfView:
    """Rows received by ``asof_ns`` (highest visible revision per bar)."""

    def __init__(self, store: Store, asof_ns: int):
        self.store = store
        self.asof_ns = int(asof_ns)

    def streams(self) -> list[str]:
        return [s for s in self.store.streams if self.store.visible_count(s, self.asof_ns) > 0]

    def _rows(self, sid: str) -> np.ndarray:
        """Row indices (ascending bar_close) of the visible bars at asof."""
        sd = self.store.data(sid)
        r = int(np.searchsorted(sd.available, self.asof_ns, side="right"))
        if not sd.has_revisions:
            return np.arange(r)
        visible = np.lexsort((sd.available[:r], sd.revision[:r], sd.close_time[:r]))
        by_close = sd.close_time[visible]
        last = np.r_[by_close[1:] != by_close[:-1], True] if r else np.empty(0, dtype=bool)
        return visible[last]

    def _forecast_snapshot(self) -> Store:
        """One snapshot for inference at this cutoff, with the first operational access clocks.

        Prices come from the highest visible vintage. Keeping the first access
        times preserves bar order, feature ages and historical finer-source cutoffs.
        The result must only be used at this cutoff, never as a vintage archive.
        """
        streams = {}
        for sid in self.store.streams:
            sd = self.store.data(sid)
            if sd.has_revisions:
                rows = self._rows(sid)
                n = rows.size
            else:
                n = self.store.visible_count(sid, self.asof_ns)
                rows = slice(0, n)
            if n:
                first = sd.first_avail[:n]
                published = sd.published[rows] if sd.published is not None and not sd.has_revisions else None
                streams[sid] = StreamData(sd.instrument_id, sd.bar_seconds, sd.close_time[rows], first,
                                          sd.revision[rows], sd.ohlcv[rows], sd.ohlc_present[rows], False, first, published)
        return Store(self.store.name, self.store.meta, streams)

    def last_bar(self, sid: str) -> BarRef | None:
        rows = self._rows(sid)
        if rows.size == 0:
            return None
        sd = self.store.data(sid)
        j = int(rows[-1])
        return BarRef(sid, int(rows.size - 1), int(sd.close_time[j]), int(sd.available[j]))

    def window(self, sid: str, n_bars: int | None = None, *, span_seconds: float | None = None) -> Window:
        """Last ``n_bars`` visible bars, right-aligned and left-padded (mask False, ohlcv NaN).
        With ``span_seconds`` instead: the visible bars with close_time > asof - span (no padding)."""
        if (n_bars is None) == (span_seconds is None):
            raise ValueError("pass exactly one of n_bars / span_seconds")
        sd = self.store.data(sid)
        rows = self._rows(sid)
        if span_seconds is not None:
            lo = self.asof_ns - int(round(span_seconds * 1e9))
            rows = rows[sd.close_time[rows] > lo]
            n_bars = int(rows.size)
        take = rows[-n_bars:] if n_bars > 0 else rows[:0]
        m = int(take.size)
        n_bars = int(n_bars)
        ct = np.zeros(n_bars, dtype=np.int64)
        av = np.zeros(n_bars, dtype=np.int64)
        ov = np.full((n_bars, 5), np.nan)
        op = np.zeros(n_bars, dtype=bool)
        mask = np.zeros(n_bars, dtype=bool)
        if m:
            ct[n_bars - m:] = sd.close_time[take]
            av[n_bars - m:] = sd.available[take]
            ov[n_bars - m:] = sd.ohlcv[take]
            op[n_bars - m:] = sd.ohlc_present[take]
            mask[n_bars - m:] = True
        return Window(ct, av, ov, op, mask)
