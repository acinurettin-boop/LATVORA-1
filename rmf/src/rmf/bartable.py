"""Out-of-core data path: a store directory read one stream at a time, and prepared features in a memory-mapped table
for chunked processing.

    sd   = StoreDir("data/stores/m1", max_available_ns=cut)     # a store directory, no stream kept in memory
    prep = prepare_streaming(sd, fcfg, out_dir="runs/x/prepared")  # = features.prepare(Store.load(dir) [cut], fcfg)
    prep = load_prepared("runs/x/prepared")                     # the same Prepared again (memory-mapped, read-only)

``features.prepare`` needs the whole ``Store`` in memory (store ~69 bytes per bar) and returns every prepared row in
memory (~110 bytes per bar for the release feature set).  :func:`prepare_streaming` gives the SAME ``Prepared`` -- every
column of every stream bit-equal, the same ``data_version`` and ``feature_hash`` -- while holding one stream of the store
at a time:

* the target store is a :class:`StoreDir` (or a ``Store`` already in memory); its streams are read in stream-id order
  through the cut of ``load_store_cut`` (``available < max_available_ns``; parquet filter, later rows never
  materialised) and hashed one by one into the store's own ``data_version`` (an uncut directory is checked against its
  manifest, as ``Store.load`` does);
* every stream is prepared by ``features.prepare_stream`` -- the function ``prepare`` calls, with the same arguments: the
  L26 intraday stream of its instrument, its L31 funding events, its L35 finer streams -- so the rows are the rows of
  ``prepare`` by construction; finer stores given as directories (:class:`StoreDir`, and ``feature.rv_store``) are read
  per instrument as well, never whole;
* with ``out_dir`` the rows go into ONE flat array per column (streams back to back in stream-id order, ``.npy`` files,
  written through ``numpy.lib.format.open_memmap``) and every ``PreparedStream`` array is a read-only view of it: the
  process holds no prepared row in private memory (the pages are the file cache's), and the sampler's flat index
  (``sampler._Flat``) takes these columns as they are instead of concatenating a second copy.  ``out_dir=None`` keeps the
  rows in memory (no store copy is held either).

Peak memory: one stream of the store + the transient of ``prepare_stream`` for that stream (~480 bytes per bar of the
LONGEST stream) + the counts pass (8 bytes per bar of one stream) -- independent of the number of streams and, with
``out_dir``, of the total number of rows.  ``block_rows``: a stream longer than that is prepared in blocks of at most
``block_rows`` bars through ``rmf.state``'s recursions (continued from block to block exactly; before each block the
finer bars it can see are appended), so the transient is bounded by the block, not by the stream -- the rows are the
same bits (``rmf.state``'s contract; tests).  The stream's own bars (69 bytes per bar) are still read whole.
``load_prepared`` reopens a table written by ``prepare_streaming``.

Not here: bar revisions (refused, as ``prepare``).
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np

from . import controls as CTL
from . import features as FT
from . import ladder as LD
from .features import FeatureConfig, Prepared, PreparedStream
from .ids import MetaTable, split_stream_id, stream_id
from .store import STORE_FORMAT, Store, StreamData, _hash_stream, _stream_from_table, first_release

TABLE_FORMAT = "rmf-prepared-table/v1"
COLUMNS = ("close_time", "available", "logc", "vol", "X", "obs", "ohlc_present", "scale_state", "vol_fallback", "vol_ref",
           "har_state", "rv_state", "slot_state", "funding_state", "ladder_state", "rough_state", "close_position")


def read_parquet_filtered(path, *, available_op: str | None = None, available_ns: int | None = None,
                          columns: Sequence[str] | None = None):
    """Read parquet ``path``, optionally filtered on ``available <available_op> available_ns``.

    Uses pyarrow dataset pushdown when available and falls back to ``pyarrow.compute.filter`` if
    ``pyarrow.dataset`` cannot be imported.
    """
    import pyarrow.parquet as pq

    filters = None if available_op is None else [("available", available_op, int(available_ns))]
    try:
        return pq.read_table(path, columns=columns, filters=filters)
    except (ImportError, ValueError) as exc:
        if available_op is None or "pyarrow.dataset" not in str(exc):
            raise
    import pyarrow.compute as pc

    read_cols = None if columns is None else (list(columns) if "available" in columns else list(columns) + ["available"])
    t = pq.read_table(path, columns=read_cols)
    pred = pc.less(t["available"], int(available_ns)) if available_op == "<" else pc.greater(t["available"], int(available_ns))
    t = t.filter(pred)
    return t.select(list(columns)) if columns is not None and len(read_cols) != len(columns) else t


class StoreDir:
    """A store directory read one stream at a time (nothing is cached).  ``max_available_ns``: keep rows with
    ``available < max_available_ns`` only (the cut of ``trainer.load_store_cut``; a stream left without rows is not a
    stream of the cut store).  ``streams``, ``meta``, ``bar_seconds(sid)``, ``instrument_id(sid)`` come from the
    manifest; ``data(sid)`` reads one stream; ``data_version`` is the ``data_version`` of the store ``Store.load`` /
    ``load_store_cut`` would build (computed by reading every stream once, one at a time; an uncut directory is checked
    against its manifest).  The research seal is not checked here (it is the caller's: ``trainer.load_store_cut``)."""

    def __init__(self, directory, max_available_ns: int | None = None):
        self.dir = Path(directory)
        man = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        if man.get("format") != STORE_FORMAT:
            raise ValueError(f"unsupported store format {man.get('format')!r}")
        mj = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        self.meta = MetaTable.from_records(mj["records"], vocab=mj["vocab"])
        self.name = man["name"]
        self.cut = None if max_available_ns is None else int(max_available_ns)
        self._man_version = man.get("data_version")
        self._e = {e["sid"]: e for e in man["streams"]}
        self._counts: dict | None = None
        self._version: str | None = None
        self.streams = sorted(self._e) if self.cut is None else [s for s in sorted(self._e) if self.n_rows(s) > 0]

    def n_rows(self, sid: str) -> int:
        """Rows of a stream (after the cut): the manifest's count, or one read of the ``available`` column."""
        if self.cut is None:
            return int(self._e[sid]["rows"])
        if self._counts is None:
            self._counts = {}
        if sid not in self._counts:
            self._counts[sid] = int(read_parquet_filtered(
                self.dir / self._e[sid]["file"], available_op="<", available_ns=self.cut,
                columns=["available"]).num_rows)
        return self._counts[sid]

    def __contains__(self, sid) -> bool:
        return sid in self.streams

    def bar_seconds(self, sid: str) -> float:
        return float(self._e[sid]["bar_seconds"])

    def instrument_id(self, sid: str) -> str:
        return str(self._e[sid]["instrument_id"])

    def data(self, sid: str) -> StreamData:
        if sid not in self._e or (self.cut is not None and sid not in self.streams):
            raise KeyError(f"unknown stream {sid!r}")
        e = self._e[sid]
        op = "<" if self.cut is not None else None
        t = read_parquet_filtered(self.dir / e["file"], available_op=op, available_ns=self.cut)
        return _stream_from_table(t, e["instrument_id"], e["bar_seconds"])

    def hash_streams(self, h, sids=None) -> None:
        for sid in (self.streams if sids is None else sids):
            _hash_stream(h, sid, self.data(sid))

    @property
    def data_version(self) -> str:
        if self._version is None:
            h = hashlib.sha256()
            h.update(STORE_FORMAT.encode())
            self.hash_streams(h)
            h.update(self.meta.digest().encode())
            self._finish_version(h.hexdigest())
        return self._version

    def _finish_version(self, v: str) -> None:
        if self.cut is None and v != self._man_version:
            raise ValueError(f"store {self.dir} on disk does not match its recorded data_version (corrupted or edited)")
        self._version = v


def _open(source):
    """A target / finer store argument -> ``Store`` or :class:`StoreDir` (a path is opened uncut)."""
    if isinstance(source, (Store, StoreDir)):
        return source
    return StoreDir(source)


def _bar_s(st, sid) -> float:
    return float(st.bar_seconds(sid))


def _column(col, a, K, out, flat, spec, off, i):
    """The destination of stream ``i``'s rows of column ``col`` (``a``: some rows of it, for dtype and width): its
    slice of the flat memory-mapped column (created on first use) with ``out``, else a new array of ``K`` rows."""
    if out is None:
        return np.empty((K,) + tuple(a.shape[1:]), dtype=a.dtype)
    if col not in flat:
        spec[col] = {"dtype": a.dtype.str, "shape": list(a.shape[1:])}
        flat[col] = np.lib.format.open_memmap(out / f"{col}.npy", mode="w+", dtype=a.dtype,
                                              shape=(int(off[-1]),) + tuple(a.shape[1:]))
    return flat[col][off[i]:off[i + 1]]


def _prefix(sd: StreamData, n: int) -> StreamData:
    return StreamData(sd.instrument_id, sd.bar_seconds, sd.close_time[:n], sd.available[:n], sd.revision[:n],
                      sd.ohlcv[:n], sd.ohlc_present[:n], False, sd.first_avail[:n])


def _rows(sd: StreamData, a: int, b: int) -> StreamData:
    return StreamData(sd.instrument_id, sd.bar_seconds, sd.close_time[a:b], sd.available[a:b], sd.revision[a:b],
                      sd.ohlcv[a:b], sd.ohlc_present[a:b], False, sd.first_avail[a:b])


def _prepare_blocks(sid, sd, cfg, meta, rv_sd, rv_sid, fev, lb, block_rows: int, sink) -> None:
    """The rows of ``features.prepare_stream(sid, sd, cfg, rv_sd, fev, lb)`` delivered to ``sink`` in blocks of at most
    ``block_rows`` bars, through ``rmf.state``'s recursions (one stream, a two-row tail): before each block, the finer
    bars with ``available`` not after the block's last bar are appended (every finer bar a bar of the block can see; a
    later one is appended with a later block, as ``prepare`` treats it).  ``fev`` is not passed: the state reads the L31
    events of the stream's instrument from ``feature.funding_table`` itself (the same events)."""
    from .state import FeatureState

    st = FeatureState(cfg, meta, tail_bars=2)
    s = st._new_stream(sid, sd)
    s.sink = sink
    K = sd.n_rows
    fine = {f: fsd for f, fsd in (lb or {}).items()}
    for a in range(0, K, block_rows):
        b = min(K, a + block_rows)
        A = int(sd.available[b - 1])
        kw = {}
        if rv_sd is not None:
            kw["rv"] = {rv_sid: _prefix(rv_sd, int(np.searchsorted(rv_sd.available, A, side="right")))}
        if fine:
            kw["sources"] = {f: {stream_id(sd.instrument_id, fsd.bar_seconds): _prefix(fsd, int(np.searchsorted(fsd.available, A,
                                                                                                  side="right")))}
                             for f, fsd in fine.items()}
        st.append({sid: _rows(sd, a, b)}, **kw)


def prepare_streaming(store, cfg: FeatureConfig, sources=None, *, max_available_ns: int | None = None,
                      out_dir=None, block_rows: int | None = None) -> Prepared:
    """``features.prepare(store, cfg, sources)`` holding one stream at a time (module docstring); with ``out_dir`` the
    rows are written to a memory-mapped table there (a NEW directory) and the returned ``Prepared`` reads from it.

    ``store``: a store directory, a :class:`StoreDir` or a ``Store``; ``max_available_ns``: the cut of a directory given
    as a path (rows with ``available < max_available_ns``; for a ``StoreDir`` / ``Store`` the cut is theirs).
    ``sources``: as ``prepare`` (``{bar_seconds: Store | StoreDir | store directory}``; read only with ``cfg.ladder``; a
    directory is read per stream).  ``feature.rv_store`` is read per instrument from its directory.  ``block_rows``:
    streams longer than this are prepared in blocks (module docstring); None = every stream at once."""
    if max_available_ns is not None and isinstance(store, (Store, StoreDir)):
        raise ValueError("max_available_ns cuts a store DIRECTORY; a Store / StoreDir carries its own cut")
    target = StoreDir(store, max_available_ns) if not isinstance(store, (Store, StoreDir)) else store
    out = Path(out_dir) if out_dir is not None else None
    if out is not None and out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to write into the non-empty directory {out}")
    # ---- finer inputs, matched per stream as prepare does (rv_matches / funding_matches / ladder.bind_sources)
    rv = StoreDir(FT.resolve_rv_store(cfg.rv_store), getattr(target, "cut", None)) if cfg.rv_store else None
    rv_by_inst: dict = {}
    if rv is not None:
        for isid in rv.streams:
            inst = split_stream_id(isid)[0]
            if inst in rv_by_inst:
                raise ValueError(f"feature.rv_store: instrument {inst} has several streams ({rv_by_inst[inst]}, {isid}); "
                                 "the intraday store must hold one stream per instrument")
            rv_by_inst[inst] = isid
    ftab = FT.load_funding_table(cfg.funding_table) if cfg.funding_table else None
    lsrc: dict = {}
    if cfg.ladder and sources:
        pairs = list(sources.items()) if hasattr(sources, "items") else [(e["bar_seconds"], e["path"]) for e in sources]
        for key, val in pairs:
            f = float(key)
            if not (np.isfinite(f) and f > 0):
                raise ValueError(f"source bar_seconds must be a positive number, got {key!r}")
            if f in lsrc:
                raise ValueError(f"two sources are bound as bar_seconds={f:g}")
            if val is None:
                continue
            st = val if isinstance(val, (Store, StoreDir)) else StoreDir(FT.resolve_source_store(val))
            bars = {_bar_s(st, s) for s in st.streams}
            if bars and not any(abs(x - f) <= 1e-9 for x in bars):
                raise ValueError(f"the source bound as bar_seconds={f:g} holds no stream of that bar size (it holds "
                                 f"{sorted(bars)})")
            lsrc[f] = st
        LD.check_roles(lsrc)
    sids = list(target.streams)
    if cfg.calendar_har:
        for bs in sorted({_bar_s(target, s) for s in sids}):
            dup = FT.har_duplicate_rungs(bs, cfg.har_halflife_days)
            if dup:
                warnings.warn(f"feature.har_halflife_days: for bar_seconds={bs:g} the rungs {dup} (days) resolve to the "
                              "same half-life in bars (floor: one bar), so their har_state columns are equal; list "
                              "half-lives of at least one bar for this bar size", UserWarning, stacklevel=2)
    # ---- the flat table: rows per stream (manifest / one column read), offsets in stream-id order
    lens = np.array([_release_rows(target, s) for s in sids], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    flat: dict = {}
    spec: dict = {}
    h = hashlib.sha256()
    h.update(STORE_FORMAT.encode())
    streams: dict = {}
    created = out is not None and not out.exists()
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    try:
        return _prepare_rows(target, cfg, sids, lens, off, out, flat, spec, h, streams, rv, rv_by_inst, ftab, lsrc,
                             block_rows)
    except CTL.TrainingStopped as exc:
        # rmf.controls: a stop between two streams leaves NO half table (no table.json is written before the last
        # stream): the memory maps are closed (also the views held by the stopped frames) and the directory this call
        # created is removed
        if out is not None:
            import traceback

            flat.clear()
            traceback.clear_frames(exc.__traceback__)
            gc.collect()
            if created:
                try:
                    shutil.rmtree(out)
                except OSError as err:       # still no table.json: never a table a resume could read (it rebuilds)
                    warnings.warn(f"{out} could not be removed after the stop ({err})", RuntimeWarning, stacklevel=2)
        raise


def _release_rows(target, sid: str) -> int:
    """Rows of a stream at its first-release vintage (one bar per close time): the flat table's allocation."""
    if not isinstance(target, StoreDir):
        return int(first_release(target.data(sid)).n_rows)
    e = target._e[sid]
    op = "<" if target.cut is not None else None
    ct = read_parquet_filtered(target.dir / e["file"], available_op=op, available_ns=target.cut,
                               columns=["close_time"]).column("close_time").to_numpy()
    return int(np.unique(ct).size) if ct.size else 0


def _prepare_rows(target, cfg, sids, lens, off, out, flat, spec, h, streams, rv, rv_by_inst, ftab, lsrc,
                  block_rows) -> Prepared:
    """The stream loop of :func:`prepare_streaming` and the table's head (``table.json`` last)."""
    indices = {f: LD.source_index(st, f) for f, st in lsrc.items()}
    for i, sid in enumerate(sids):
        CTL.poll("prepare")                  # rmf.controls: a cooperative cancel between two streams (no-op without)
        CTL.emit("prepare", step=i, steps_per_epoch=len(sids), out_dir=None if out is None else str(out))
        sd = target.data(sid)
        _hash_stream(h, sid, sd)                 # the store's own rows (data_version), then the first-release vintage
        sd = first_release(sd)                   # revised bars: as features.prepare (no later correction leaks)
        if sd.n_rows != int(lens[i]):
            raise ValueError(f"{sid}: {sd.n_rows} rows read, {int(lens[i])} counted (the store changed while reading)")
        inst = split_stream_id(sid)[0]
        rv_sd = None
        if rv is not None:
            isid = rv_by_inst.get(inst)
            if isid is not None and _bar_s(rv, isid) < float(sd.bar_seconds):
                rv_sd = first_release(rv.data(isid))       # revised intraday bars: first-release vintage
        fev = ftab.events[inst] if ftab is not None and inst in ftab.events else None
        lb = None
        if cfg.ladder:
            lb = {}
            for f, st in lsrc.items():
                fsid = indices[f].get(sd.instrument_id)
                if f < float(sd.bar_seconds) and fsid is not None:
                    lb[f] = first_release(st.data(fsid))       # revised source bars: first-release vintage
        K = int(lens[i])
        if block_rows is not None and K > int(block_rows):
            # one stream in blocks: the state's recursions continued block by block (the rows of prepare_stream bit for
            # bit -- rmf.state's contract), the finer bars a block can see fed before it
            dest = {}

            def put(rows, _dest=dest, _pos=[0]):
                n = int(rows["close_time"].shape[0])
                for col in COLUMNS:
                    a = rows.get(col)
                    if a is None:
                        continue
                    if col not in _dest:
                        _dest[col] = _column(col, a, K, out, flat, spec, off, i)
                    _dest[col][_pos[0]:_pos[0] + n] = a
                _pos[0] += n

            _prepare_blocks(sid, sd, cfg, target.meta, rv_sd, rv_by_inst.get(inst), fev, lb, int(block_rows), put)
            del sd, rv_sd, lb
            for col in COLUMNS:
                if col not in dest:
                    spec.setdefault(col, None)
            if out is None:
                streams[sid] = PreparedStream(sid=sid, bar_seconds=float(_bar_s(target, sid)),
                                              **{c: dest.get(c) for c in COLUMNS})
            else:
                streams[sid] = float(_bar_s(target, sid))
            continue
        ps = FT.prepare_stream(sid, sd, cfg, rv_sd, fev, lb)
        del sd, rv_sd, lb
        if out is None:
            streams[sid] = ps
            continue
        for col in COLUMNS:
            a = getattr(ps, col)
            if a is None:
                spec.setdefault(col, None)
                continue
            _column(col, a, K, out, flat, spec, off, i)[:] = a
        streams[sid] = ps.bar_seconds
    h.update(target.meta.digest().encode())
    data_version = h.hexdigest()
    if isinstance(target, StoreDir):
        target._finish_version(data_version)
    elif data_version != target.data_version:
        raise ValueError("the store's data_version differs from the hash of its streams")
    # The feature version identifies the complete archive, as in prepare().
    rv_version = ""
    if rv is not None:
        rv_version = rv.data_version if rv.cut is None else StoreDir(rv.dir).data_version
        if rv_version != rv._man_version:
            raise ValueError("RV source archive changed during streamed preparation")
    f_version = ftab.version if ftab is not None else ""
    l_versions = {f: str(st.data_version) for f, st in sorted(lsrc.items())}
    flags = dict(seasonality=bool(cfg.seasonality), calendar_har=bool(cfg.calendar_har), rv_state=bool(cfg.rv_store),
                 rv_data_version=rv_version, slot_season=bool(cfg.slot_season), funding_state=bool(cfg.funding_table),
                 funding_data_version=f_version, ladder=bool(cfg.ladder),
                 ladder_halflife_seconds=tuple(cfg.ladder_halflife_seconds) if cfg.ladder else (),
                 ladder_data_versions=l_versions, slot_layout=str(cfg.slot_layout) if cfg.slot_season else "auto",
                 rough_vol_features=bool(cfg.rough_vol_features))
    fhash = FT.prepared_feature_hash(cfg, rv_version, f_version, l_versions)
    if out is None:
        return Prepared(streams, data_version, fhash, target.meta, **flags)
    for a in flat.values():
        a.flush()
    flat.clear()                             # the writable maps are closed before the table is reopened read-only
    head = {"format": TABLE_FORMAT, "data_version": data_version, "feature_hash": fhash, "feature": cfg.to_dict(),
            "streams": [{"sid": s, "bar_seconds": float(streams[s]), "offset": int(off[i]), "rows": int(lens[i])}
                        for i, s in enumerate(sids)],
            "columns": spec, "flags": {**flags, "ladder_halflife_seconds": list(flags["ladder_halflife_seconds"]),
                                       "ladder_data_versions": {repr(float(k)): v for k, v in l_versions.items()}},
            "meta": {"records": target.meta.to_records(), "vocab": target.meta.vocab}}
    tmp = out / "table.json.tmp"
    tmp.write_text(json.dumps(head, sort_keys=True), encoding="utf-8")
    os.replace(tmp, out / "table.json")
    return load_prepared(out)


def load_prepared(directory) -> Prepared:
    """The ``Prepared`` of a table written by :func:`prepare_streaming` (read-only memory maps; every stream's arrays
    are views of one flat array per column, in stream-id order)."""
    d = Path(directory)
    head = json.loads((d / "table.json").read_text(encoding="utf-8"))
    if head.get("format") != TABLE_FORMAT:
        raise ValueError(f"unsupported prepared-table format {head.get('format')!r}")
    cols = {c: (np.load(d / f"{c}.npy", mmap_mode="r") if s is not None else None)
            for c, s in head["columns"].items()}
    streams = {}
    for e in head["streams"]:
        a, b = int(e["offset"]), int(e["offset"]) + int(e["rows"])
        kw = {c: (None if cols.get(c) is None else cols[c][a:b]) for c in COLUMNS}
        streams[e["sid"]] = PreparedStream(sid=e["sid"], bar_seconds=float(e["bar_seconds"]), **kw)
    fl = dict(head["flags"])
    fl["ladder_halflife_seconds"] = tuple(fl["ladder_halflife_seconds"])
    fl["ladder_data_versions"] = {float(k): v for k, v in fl["ladder_data_versions"].items()}
    meta = MetaTable.from_records(head["meta"]["records"], vocab=head["meta"]["vocab"])
    return Prepared(streams, head["data_version"], head["feature_hash"], meta, **fl)


__all__ = ["COLUMNS", "TABLE_FORMAT", "StoreDir", "load_prepared", "prepare_streaming"]
