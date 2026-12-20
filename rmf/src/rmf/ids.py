"""Identity and metadata contract.

* ``stream_id`` helpers.
* ``InstrumentMeta`` / ``MetaTable``: as-of metadata with the two-clock rule
  (economic validity ``effective_from <= asof < effective_to`` AND knowledge ``available_at <= asof``;
  the highest revision per key wins).  A later metadata correction can never leak into an older cutoff.
* Category vocabularies for the model-visible fields (UNKNOWN = 0).  ``instrument_id``, ``economic_id``,
  ``venue`` and symbols are never model inputs.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .config import iso_to_ns

CATEGORY_FIELDS = ("asset_class", "quote_currency", "calendar_id", "volume_kind", "price_adjustment")
N_CAT = 5
UNKNOWN = 0


def missing_category(value) -> bool:
    """Missing identifiers never define a shared market or instrument class."""
    return value is None or str(value).strip().casefold() in ("", "unknown", "none", "nan", "<na>")



# --------------------------------------------------------------------------- stream ids
def stream_id(instrument_id: str, bar_seconds: float) -> str:
    return f"{instrument_id}@{float(bar_seconds)}"


def split_stream_id(sid: str) -> tuple[str, float]:
    inst, sep, bs = sid.rpartition("@")
    if not sep or not inst:
        raise ValueError(f"not a stream id: {sid!r}")
    return inst, float(bs)


# --------------------------------------------------------------------------- meta
@dataclass(frozen=True)
class InstrumentMeta:
    instrument_id: str
    economic_id: str
    asset_class: str
    quote_currency: str
    venue: str
    calendar_id: str
    volume_kind: str
    price_adjustment: str
    roll_policy: str | None
    effective_from_ns: int
    effective_to_ns: int | None  # economic validity (when it was so)
    available_at_ns: int
    revision_id: int  # knowledge (when it was learned / vintage)


_STR_DEFAULT = "unknown"


def _to_ns(v: Any, what: str) -> int | None:
    if v is None:
        return None
    if isinstance(v, bool):
        raise ValueError(f"{what}: bool is not a timestamp")
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, float):
        if not np.isfinite(v) or float(v) != int(v):
            raise ValueError(f"{what}: non-integral timestamp {v!r}")
        return int(v)
    if isinstance(v, str):
        return iso_to_ns(v)
    raise ValueError(f"{what}: unsupported timestamp {v!r}")


def _record_to_meta(rec: dict) -> InstrumentMeta:
    def pick(*names, default=None):
        for n in names:
            if n in rec and rec[n] is not None:
                return rec[n]
        return default

    iid = pick("instrument_id")
    if not isinstance(iid, str) or not iid:
        raise ValueError(f"metadata record without instrument_id: {rec!r}")
    eff_from = _to_ns(pick("effective_from_ns", "effective_from"), "effective_from")
    if eff_from is None:
        raise ValueError(f"{iid}: effective_from is required")
    eff_to = _to_ns(pick("effective_to_ns", "effective_to"), "effective_to")
    avail = _to_ns(pick("available_at_ns", "available_at"), "available_at")
    if avail is None:
        avail = eff_from
    rev = int(pick("revision_id", "revision", default=0))
    if eff_to is not None and eff_to <= eff_from:
        raise ValueError(f"{iid}: effective_to <= effective_from")
    return InstrumentMeta(
        instrument_id=iid,
        economic_id=str(pick("economic_id", default=iid)),
        asset_class=str(pick("asset_class", default=_STR_DEFAULT)),
        quote_currency=str(pick("quote_currency", default=_STR_DEFAULT)),
        venue=str(pick("venue", default=_STR_DEFAULT)),
        calendar_id=str(pick("calendar_id", default=_STR_DEFAULT)),
        volume_kind=str(pick("volume_kind", default=_STR_DEFAULT)),
        price_adjustment=str(pick("price_adjustment", default=_STR_DEFAULT)),
        roll_policy=(None if pick("roll_policy") is None else str(pick("roll_policy"))),
        effective_from_ns=eff_from,
        effective_to_ns=eff_to,
        available_at_ns=avail,
        revision_id=rev,
    )


def _records_from_obj(obj: Any) -> list[dict]:
    """Accept: list of records | {"instruments": list|dict} | {instrument_id: record|list[record]}."""
    if isinstance(obj, list):
        return list(obj)
    if isinstance(obj, dict):
        if "instruments" in obj:
            return _records_from_obj(obj["instruments"])
        recs: list[dict] = []
        for key, val in obj.items():
            vals = val if isinstance(val, list) else [val]
            for v in vals:
                if not isinstance(v, dict):
                    raise ValueError(f"cannot interpret metadata entry for {key!r}")
                r = dict(v)
                r.setdefault("instrument_id", key)
                recs.append(r)
        return recs
    raise ValueError("unsupported instruments object")


class MetaTable:
    """As-of instrument metadata table."""

    def __init__(self, rows: Iterable[InstrumentMeta], *, vocab: dict[str, Sequence[str]] | None = None):
        self._rows: list[InstrumentMeta] = sorted(
            rows, key=lambda m: (m.instrument_id, m.effective_from_ns, m.revision_id)
        )
        seen = set()
        self._by_inst: dict[str, list[InstrumentMeta]] = {}
        self._econ: dict[str, str] = {}
        for m in self._rows:
            key = (m.instrument_id, m.effective_from_ns, m.revision_id)
            if key in seen:
                raise ValueError(f"duplicate metadata row {key}")
            seen.add(key)
            self._by_inst.setdefault(m.instrument_id, []).append(m)
            prev = self._econ.setdefault(m.instrument_id, m.economic_id)
            if prev != m.economic_id:
                raise ValueError(f"{m.instrument_id}: economic_id must not change across revisions")
        if vocab is None:
            vocab = {
                f: sorted({getattr(m, f) for m in self._rows}) for f in CATEGORY_FIELDS
            }
        else:
            if set(vocab) != set(CATEGORY_FIELDS):
                raise ValueError("vocab must cover exactly CATEGORY_FIELDS")
        self._vocab: dict[str, list[str]] = {f: list(v) for f, v in vocab.items()}
        self._code: dict[str, dict[str, int]] = {
            f: {val: i + 1 for i, val in enumerate(vs)} for f, vs in self._vocab.items()
        }
        self._timeline: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._grid_cache: dict[tuple[str, ...], tuple[np.ndarray, np.ndarray, int, list[tuple[int, np.ndarray, np.ndarray]]]] = {}

    # ---- construction
    @classmethod
    def from_records(cls, records: Iterable[dict], *, vocab=None) -> "MetaTable":
        return cls((_record_to_meta(r) for r in records), vocab=vocab)

    @classmethod
    def from_dict(cls, obj: Any, *, vocab=None) -> "MetaTable":
        return cls.from_records(_records_from_obj(obj), vocab=vocab)

    @classmethod
    def from_json(cls, path: str | Path, *, vocab=None) -> "MetaTable":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh), vocab=vocab)

    def to_records(self) -> list[dict]:
        return [asdict(m) for m in self._rows]

    def with_vocab(self, vocab) -> "MetaTable":
        return MetaTable(self._rows, vocab=vocab)

    # ---- inspection
    @property
    def vocab(self) -> dict[str, list[str]]:
        return {f: list(v) for f, v in self._vocab.items()}

    @property
    def instruments(self) -> list[str]:
        return sorted(self._by_inst)

    def __contains__(self, instrument_id: str) -> bool:
        return instrument_id in self._by_inst

    def digest(self) -> str:
        blob = json.dumps(
            {"rows": self.to_records(), "vocab": self._vocab}, sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    # ---- as-of
    def economic_id(self, instrument_id: str) -> str:
        """Time-invariant economic id; an instrument without metadata is its own economic entity."""
        return self._econ.get(instrument_id, instrument_id)

    def as_of(self, instrument_id: str, asof_ns: int) -> InstrumentMeta | None:
        rows = self._by_inst.get(instrument_id)
        if not rows:
            return None
        asof_ns = int(asof_ns)
        best_per_key: dict[int, InstrumentMeta] = {}
        for m in rows:
            if m.available_at_ns > asof_ns:
                continue
            cur = best_per_key.get(m.effective_from_ns)
            if cur is None or m.revision_id > cur.revision_id:
                best_per_key[m.effective_from_ns] = m
        cands = [
            m
            for m in best_per_key.values()
            if m.effective_from_ns <= asof_ns and (m.effective_to_ns is None or asof_ns < m.effective_to_ns)
        ]
        if not cands:
            return None
        return max(cands, key=lambda m: (m.effective_from_ns, m.revision_id))

    def _codes_of(self, m: InstrumentMeta | None) -> np.ndarray:
        out = np.zeros(N_CAT, dtype=np.int64)
        if m is None:
            return out
        for i, f in enumerate(CATEGORY_FIELDS):
            value = getattr(m, f)
            if f in ("asset_class", "calendar_id") and missing_category(value):
                continue
            out[i] = self._code[f].get(value, UNKNOWN)
        return out

    def category_codes(self, instrument_id: str, asof_ns: int) -> np.ndarray:
        return self._codes_of(self.as_of(instrument_id, asof_ns))

    def _get_timeline(self, instrument_id: str) -> tuple[np.ndarray, np.ndarray]:
        tl = self._timeline.get(instrument_id)
        if tl is None:
            rows = self._by_inst.get(instrument_id, [])
            bps = sorted(
                {m.effective_from_ns for m in rows}
                | {m.effective_to_ns for m in rows if m.effective_to_ns is not None}
                | {m.available_at_ns for m in rows}
            )
            table = np.zeros((len(bps) + 1, N_CAT), dtype=np.int64)  # row 0 = before first breakpoint
            for i, bp in enumerate(bps):
                table[i + 1] = self._codes_of(self.as_of(instrument_id, bp))
            tl = (np.asarray(bps, dtype=np.int64), table)
            self._timeline[instrument_id] = tl
        return tl

    def category_codes_grid(self, instrument_ids: Sequence[str], asofs: np.ndarray) -> np.ndarray:
        """Codes for every (asof, instrument) pair -> int64[len(asofs), len(ids), N_CAT]."""
        asofs = np.asarray(asofs, dtype=np.int64)
        n_rows = int(asofs.shape[0])
        n_inst = len(instrument_ids)
        if n_rows == 0 or n_inst == 0:
            return np.zeros((n_rows, n_inst, N_CAT), dtype=np.int64)
        key = tuple(instrument_ids)
        entry = self._grid_cache.get(key)
        if entry is None:
            static_cols: list[int] = []
            static_rows: list[np.ndarray] = []
            dynamic: list[tuple[int, np.ndarray, np.ndarray]] = []
            min_steady_asof = -1
            has_steady_bp = False
            for j, iid in enumerate(key):
                bps, table = self._get_timeline(iid)
                if bps.size == 0:
                    static_cols.append(j)
                    static_rows.append(table[0])
                elif bps.size == 1:
                    static_cols.append(j)
                    static_rows.append(table[1])
                    bp0 = int(bps[0])
                    if not has_steady_bp or bp0 > min_steady_asof:
                        min_steady_asof = bp0
                        has_steady_bp = True
                else:
                    dynamic.append((j, bps, table))
            static_idx = np.asarray(static_cols, dtype=np.int64)
            static_mat = (np.stack(static_rows, axis=0) if static_rows
                          else np.zeros((0, N_CAT), dtype=np.int64))
            entry = (static_idx, static_mat, min_steady_asof if has_steady_bp else np.iinfo(np.int64).min, dynamic)
            self._grid_cache[key] = entry
        static_idx, static_mat, min_steady_asof, dynamic = entry
        if int(asofs.min()) >= min_steady_asof:
            if not dynamic:
                return np.broadcast_to(static_mat[None, :, :], (n_rows, n_inst, N_CAT)).copy()
            out = np.empty((n_rows, n_inst, N_CAT), dtype=np.int64)
            if static_idx.size:
                out[:, static_idx, :] = static_mat[None, :, :]
            for j, bps, table in dynamic:
                idx = np.searchsorted(bps, asofs, side="right")
                out[:, j, :] = table[idx]
            return out
        out = np.zeros((n_rows, n_inst, N_CAT), dtype=np.int64)
        for j, iid in enumerate(key):
            bps, table = self._get_timeline(iid)
            idx = np.searchsorted(bps, asofs, side="right")
            out[:, j, :] = table[idx]
        return out
