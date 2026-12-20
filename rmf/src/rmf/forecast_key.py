"""Forecast key: the identity of the information a forecast used (schema ``latvora-forecast-key/v1``).

``forecast_id`` (``api.forecast_id``) is the pilot identity ``model_id[:12]:target:asof:d:h`` and stays exactly that.  It
does not contain the information the forecast was made from: the same model, target and time with a revised bar, another
peer set or another finer-source binding give another distribution under the same id.  ``forecast_key`` is a second,
additive identity that is determined by what shaped the distribution:

    forecast_key = "fk1-" + sha256(REQUEST | TARGET | CONTEXT)[:40] + ":" + d + ":" + h          (pooled: ":<delay>s:<h>s")

* REQUEST (once per request): the schema name, the FULL model ids of every member (sorted), the label / scope / feature
  config / calibration versions, the context contract, the as-of, and the funding-table version when ``feature.
  funding_table`` is set (the table is versioned as a whole; module "Limits").
* TARGET (once per target): the stream id, its as-of metadata record, and the content digest of its visible bars and of
  the bound finer bars it can read (below).
* CONTEXT (once per target): the realised context.  A SELF model / ``context=[]``: none.  For ``net.rel="xs"``, the
  PEER SET of ``rmf.xs`` at the as-of (same bar size, same market group != UNKNOWN, another
  economic id, last visible bar observed and fresh) as a set digest of the peers' identities (stream id + content
  digests). For networks that read context arrays, the valid columns of the row (``ctx_valid & ~econ_excl``, the slots
  kept by ``data.context_max``) enter with their content digests and their as-of category codes when ``ctx_cat`` is read.
* ``d, h`` (the query cell) in clear.  The confidence level and the threshold of a query are NOT in the key: they are
  views of the same distribution, so two queries that differ only there are the same forecast (one learning example).

Content digest of a stream (incremental, no history re-hash).  Every bar row is hashed to 128 bits by a vectorised mixing
function of its words ``close_time, available, open, high, low, close, volume, ohlc_present`` (int64 / float64 bit
patterns; one canonical NaN) and a role tag; the digest of a set of rows is the SUM of the row hashes modulo 2**64 per
64-bit lane.  The sum does not depend on how the rows were split into blocks, so ``FeatureState`` keeps it as a running
value per stream (cumulative per held row: an as-of inside the tail is exact) and the store path computes it from the
store's arrays in one pass -- the same number for the same rows (tests).  Rows: the target's bars with ``available <=
asof`` (a later bar never enters); finer bars (``feature.ladder`` sources, ``feature.rv_store``): the rows the target's
last visible bar ``k`` can read, ``close <= close_k`` and ``available <= available_k`` (the as-of rule of ``rmf.ladder``
/ ``rmf.state``), tagged by role and bar size.  The count of target rows is part of the digest.

This is a content identity (accidental collisions ~2**-128 per pair of different row sets), not a security digest: it is
not designed to resist a party that crafts bars to collide.

Limits (explicit): a request through ``prepared=`` (pre-computed features, no bars) has no key (None) -- the API does not
see the bars; the funding table (L31) enters with its whole-table version, so a later funding event changes the key of
a funding-configured artifact (conservative: it never merges different information).
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import math
import struct

import numpy as np

KEY_SCHEMA = "latvora-forecast-key/v1"
KEY_PREFIX = "fk1-"
HASH_HEX = 40                                  # characters of the sha256 in a key (160 bits)

TAG_BARS = 0x5441524745540001                  # the target's own bars
TAG_RV = 0x5256535452450002                    # L26 intraday rows (feature.rv_store)
TAG_LADDER = 0x4C41444445520003                # L35 ladder rows (xor the bar size in milliseconds)
TAG_PEER = 0x5045455253455404                  # a peer's identity inside a context set digest
TAG_CTX = 0x434F4E5445585405                   # a context stream's identity with its category codes

_SEEDS = np.array([0x243F6A8885A308D3, 0x13198A2E03707344], dtype=np.uint64)[:, None]
_MUL = np.array([0xBF58476D1CE4E5B9, 0x94D049BB133111EB], dtype=np.uint64)[:, None]
_FIN = np.uint64(0xFF51AFD7ED558CCD)
_S31, _S29, _S32 = np.uint64(31), np.uint64(29), np.uint64(32)
_NAN = np.array([np.nan], dtype=np.float64).view(np.uint64)[0]
ZERO = np.zeros(2, dtype=np.uint64)

_SEEDS.setflags(write=False)
_MUL.setflags(write=False)
ZERO.setflags(write=False)


def ladder_tag(bar_seconds: float) -> int:
    """The role tag of an L35 source of this bar size."""
    seconds = float(bar_seconds)
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError(f"bar_seconds must be positive and finite, got {bar_seconds!r}")
    # Keep exact millisecond tags. Distinguish all remaining binary64
    # durations with the high bit, which no legacy millisecond tag uses.
    if seconds < (1 << 53) / 1000:
        ms = int(round(seconds * 1000.0))
        if ms / 1000.0 == seconds:
            return TAG_LADDER ^ ms
    return (1 << 63) | struct.unpack(">Q", struct.pack(">d", seconds))[0]


def rv_tag(bar_seconds: float) -> int:
    """L26 duration affects coverage, even for identical bars with gaps."""
    seconds = float(bar_seconds)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("RV bar_seconds must be positive and finite")
    raw = struct.pack(">Qd", TAG_RV, seconds)
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") & ((1 << 62) - 1)


def _f64_words(a: np.ndarray) -> np.ndarray:
    """float64 bit patterns as uint64 with every NaN mapped to one canonical pattern."""
    f = np.array(a, dtype=np.float64, copy=True, order="C")
    w = f.view(np.uint64)
    w[np.isnan(f)] = _NAN
    return w


def mix_words(words, tag: int) -> np.ndarray:
    """``uint64 [n, 2]``: the 128-bit hash of n rows given as a list of equal-length word columns (uint64 / int64 arrays)."""
    if not words:
        raise ValueError("mix_words requires at least one word column")
    first = np.asarray(words[0])
    if first.ndim != 1:
        raise ValueError(f"word column 0 must be 1-dimensional, got shape {first.shape}")
    n = int(first.shape[0])
    x = np.empty((2, n), dtype=np.uint64)
    x[:] = _SEEDS ^ np.uint64(int(tag) & 0xFFFFFFFFFFFFFFFF)
    with np.errstate(over="ignore"):
        for i, raw in enumerate(words):
            w = first if i == 0 else np.asarray(raw)
            if w.ndim != 1 or w.shape[0] != n:
                raise ValueError(f"word column {i} has shape {w.shape}, expected ({n},)")
            if w.dtype == np.uint64:
                u = w
            elif w.dtype == np.int64:
                u = w.view(np.uint64)
            elif w.dtype.kind in "iu":
                u = w.astype(np.uint64, copy=False)
            else:
                raise TypeError(f"word column {i} must have an integer dtype, got {w.dtype}")
            np.bitwise_xor(x, u, out=x)
            np.multiply(x, _MUL, out=x)
            np.bitwise_xor(x, x >> _S31, out=x)
        np.bitwise_xor(x, x >> _S29, out=x)
        np.multiply(x, _FIN, out=x)
        np.bitwise_xor(x, x >> _S32, out=x)
    return np.ascontiguousarray(x.T)


def row_hashes(close_time, available, ohlcv, ohlc_present, tag: int) -> np.ndarray:
    """``uint64 [n, 2]``: the hash of every bar row (module docstring)."""
    ct = np.ascontiguousarray(close_time, dtype=np.int64)
    if ct.ndim != 1:
        raise ValueError(f"close_time must be 1-dimensional, got shape {ct.shape}")
    n = int(ct.shape[0])
    av = np.ascontiguousarray(available, dtype=np.int64)
    ohl = np.asarray(ohlcv, dtype=np.float64)
    pres_bool = np.asarray(ohlc_present, dtype=bool)
    if av.shape != (n,) or ohl.shape != (n, 5) or pres_bool.shape != (n,):
        raise ValueError(
            f"bar column shape mismatch: close_time={ct.shape}, available={av.shape}, "
            f"ohlcv={ohl.shape}, ohlc_present={pres_bool.shape}"
        )
    if n == 0:
        return np.zeros((0, 2), dtype=np.uint64)
    pres = pres_bool.astype(np.uint64)
    words = [ct, av] + [_f64_words(ohl[:, j]) for j in range(5)] + [pres]
    return mix_words(words, tag)


def hsum(h: np.ndarray) -> np.ndarray:
    """``uint64 [2]``: the set digest (sum modulo 2**64 per lane) of row hashes ``[n, 2]``."""
    arr = np.asarray(h, dtype=np.uint64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"row hashes must have shape [n, 2], got {arr.shape}")
    if arr.shape[0] == 0:
        return ZERO.copy()
    with np.errstate(over="ignore"):
        return arr.sum(axis=0, dtype=np.uint64)


def hcum(h: np.ndarray, base: np.ndarray) -> np.ndarray:
    """``uint64 [n, 2]``: ``base`` plus the running sum of row hashes (row i = base + h[0] + ... + h[i])."""
    arr = np.asarray(h, dtype=np.uint64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"row hashes must have shape [n, 2], got {arr.shape}")
    base_arr = np.asarray(base, dtype=np.uint64)
    if base_arr.shape != (2,):
        raise ValueError(f"base digest must have shape (2,), got {base_arr.shape}")
    if arr.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.uint64)
    with np.errstate(over="ignore"):
        c = np.cumsum(arr, axis=0, dtype=np.uint64)
        c += base_arr[None, :]
        return c


def hadd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return np.add(np.asarray(a, dtype=np.uint64), np.asarray(b, dtype=np.uint64))


def hex2(v) -> str:
    arr = np.asarray(v, dtype=np.uint64).reshape(-1)
    if arr.size != 2:
        raise ValueError(f"digest must contain 2 uint64 lanes, got {arr.size}")
    return f"{int(arr[0]):016x}{int(arr[1]):016x}"


def _visible_rows(sd, upto_available: int) -> np.ndarray:
    """Indices of the rows of a stream with ``available <= upto_available`` (a prefix for a single-revision stream)."""
    av = np.asarray(sd.available, dtype=np.int64)
    if not getattr(sd, "has_revisions", False):
        return np.arange(int(np.searchsorted(av, int(upto_available), side="right")))
    return np.flatnonzero(av <= int(upto_available))


def _pres_slice(sd, ohl_view: np.ndarray, *, idx: np.ndarray | None = None, stop: int | None = None) -> np.ndarray:
    """Return ``ohlc_present`` only for the visible slice, avoiding full-history scans."""
    pres = getattr(sd, "ohlc_present", None)
    if pres is None:
        return np.isfinite(ohl_view[:, :3]).all(axis=1)
    pres_arr = np.asarray(pres, dtype=bool)
    if idx is not None:
        return pres_arr[idx]
    return pres_arr[:stop]


def bars_digest(sd, asof_ns: int) -> tuple[int, np.ndarray, int, int]:
    """``(m, digest uint64[2], close_k, available_k)`` of a stream's rows with ``available <= asof`` (store path); ``m`` =
    their number, ``close_k / available_k`` of the last of them (-1 when there is none)."""
    idx = _visible_rows(sd, asof_ns)
    m = int(idx.shape[0])
    if m == 0:
        return 0, ZERO.copy(), -1, -1
    ct = np.asarray(sd.close_time, dtype=np.int64)
    av = np.asarray(sd.available, dtype=np.int64)
    ohl = np.asarray(sd.ohlcv, dtype=np.float64)
    if idx[-1] == m - 1:                               # a prefix: views
        ohl_view = ohl[:m]
        pres_view = _pres_slice(sd, ohl_view, stop=m)
        h = row_hashes(ct[:m], av[:m], ohl_view, pres_view, TAG_BARS)
    else:
        ohl_view = ohl[idx]
        pres_view = _pres_slice(sd, ohl_view, idx=idx)
        h = row_hashes(ct[idx], av[idx], ohl_view, pres_view, TAG_BARS)
    last = int(idx[-1])
    return m, hsum(h), int(ct[last]), int(av[last])


def fine_digest(sd, tag: int, close_k: int, available_k: int) -> np.ndarray:
    """``uint64[2]``: the digest of the finer rows a target bar ``(close_k, available_k)`` can read (``close <= close_k``
    and ``available <= available_k``; a prefix of a single-revision finer stream)."""
    ct = np.asarray(sd.close_time, dtype=np.int64)
    av = np.asarray(sd.available, dtype=np.int64)
    ohl = np.asarray(sd.ohlcv, dtype=np.float64)
    if not getattr(sd, "has_revisions", False):
        n = min(
            int(np.searchsorted(ct, int(close_k), side="right")),
            int(np.searchsorted(av, int(available_k), side="right")),
        )
        if n == 0:
            return ZERO.copy()
        ohl_view = ohl[:n]
        pres_view = _pres_slice(sd, ohl_view, stop=n)
        return hsum(row_hashes(ct[:n], av[:n], ohl_view, pres_view, tag))
    idx = np.flatnonzero((ct <= int(close_k)) & (av <= int(available_k)))
    m = int(idx.shape[0])
    if m == 0:
        return ZERO.copy()
    if idx[-1] == m - 1:
        ohl_view = ohl[:m]
        pres_view = _pres_slice(sd, ohl_view, stop=m)
        return hsum(row_hashes(ct[:m], av[:m], ohl_view, pres_view, tag))
    ohl_view = ohl[idx]
    pres_view = _pres_slice(sd, ohl_view, idx=idx)
    return hsum(row_hashes(ct[idx], av[idx], ohl_view, pres_view, tag))


@lru_cache(maxsize=4096)
def _sid_word_cached(sid: str) -> int:
    return int.from_bytes(hashlib.sha256(sid.encode("utf-8")).digest()[:8], "little")


def sid_word(sid: str) -> int:
    """64 bits of sha256 of a stream id (a word of a context identity)."""
    return _sid_word_cached(str(sid))


def identity_hashes(sids, m, dig, src, tag: int) -> np.ndarray:
    """``uint64 [n, 2]``: one hash per stream identity ``(stream id, row count, digest, finer digest)`` (``dig`` / ``src``
    ``uint64 [n, 2]``), the elements of a context set digest."""
    n = len(sids)
    if n == 0:
        return np.zeros((0, 2), dtype=np.uint64)
    dig = np.asarray(dig, dtype=np.uint64).reshape(n, 2)
    src = np.asarray(src, dtype=np.uint64).reshape(n, 2)
    words = [
        np.fromiter((sid_word(s) for s in sids), dtype=np.uint64, count=n),
        np.asarray(m, dtype=np.int64).astype(np.uint64),
        dig[:, 0],
        dig[:, 1],
        src[:, 0],
        src[:, 1],
    ]
    return mix_words(words, tag)


def digest_hex(*parts: str) -> str:
    """The first ``HASH_HEX`` hex characters of sha256 over ``parts`` joined by a separator (text only)."""
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:HASH_HEX]


def key_of(base_hex: str, d: int, h: int) -> str:
    """A model forecast's key: the request+target+context digest and the query cell in clear."""
    return f"{KEY_PREFIX}{base_hex}:{int(d)}:{int(h)}"


def _canonical_seconds(value: float, name: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return 0.0 if seconds == 0.0 else seconds


def pool_key(kind: str, owner: str, member_keys, delay_seconds: float, horizon_seconds: float, extra: str = "") -> str:
    """The key of a pooled row: ``kind`` (``"pool"`` | ``"bundle"``), the owner id (pool rule / bundle id), the sorted
    keys of the contributing member forecasts and the pooled query in seconds."""
    delay = _canonical_seconds(delay_seconds, "delay_seconds")
    horizon = _canonical_seconds(horizon_seconds, "horizon_seconds")
    keys = sorted(str(k) for k in member_keys)
    body = digest_hex(KEY_SCHEMA, str(kind), str(owner), str(extra), *keys)
    return f"{KEY_PREFIX}{body}:{delay:g}s:{horizon:g}s"


def is_key(x) -> bool:
    return isinstance(x, str) and x.startswith(KEY_PREFIX) and len(x) > len(KEY_PREFIX)


__all__ = [
    "KEY_SCHEMA",
    "KEY_PREFIX",
    "TAG_BARS",
    "TAG_RV",
    "TAG_LADDER",
    "TAG_PEER",
    "TAG_CTX",
    "ladder_tag",
    "rv_tag",
    "row_hashes",
    "mix_words",
    "hsum",
    "hcum",
    "hadd",
    "hex2",
    "bars_digest",
    "fine_digest",
    "identity_hashes",
    "digest_hex",
    "key_of",
    "pool_key",
    "is_key",
    "sid_word",
]