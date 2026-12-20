"""Point-in-time contract for external signals (funding, open interest, order book, on-chain) - opt-in.

Every channel enters as the triple (value, availability mask, log staleness seconds), aligned to a bar's as-of time
by a backward as-of join on the provider's AVAILABILITY time (``available_ts`` <= asof, never the event or block time;
on-chain rows add ``confirm_delay_s``). Missing channels are zero with mask 0, so assets without the data (stocks / FX
for funding or on-chain) silently get a zero branch, the same rule as the cross-sectional ``has=False -> 0``.

``FAMILIES`` lists the derived columns per family; ``derive`` builds them from raw provider tables:
- perp: funding rate, its 24h / 7d z-score, spot-perp basis, OI log change, OI / volume, liquidation imbalance;
- book: multi-level order-flow imbalance (Cont et al. 2014), microprice - mid (bps), spread (bps), depth slope;
- onchain: exchange netflow z-score, stablecoin supply ratio, whale transfer intensity, SOPR.
No provider data ships with the package; ``derive`` works on whichever raw columns are present.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ._timestamps import elapsed_ns

FAMILIES = {
    "perp": ["funding", "funding_z24h", "funding_z7d", "basis_bps", "oi_dlog", "oi_volume", "liq_imbalance"],
    "book": ["ofi", "microprice_bps", "spread_bps", "depth_slope"],
    "onchain": ["netflow_z", "ssr", "whale_intensity", "sopr"],
}
NS = 1_000_000_000


def _z(x: pd.Series, ts_ns: np.ndarray, window: str) -> pd.Series:
    """Rolling z-score over a TIME window (``"24h"``, ``"7D"``, ...) of the availability times: a provider's row cadence
    (8h funding, 1h OI, gaps) does not change the window's length."""
    xs = pd.Series(x.to_numpy(dtype=float), index=pd.DatetimeIndex(pd.to_datetime(np.asarray(ts_ns, np.int64))))
    roll = xs.rolling(window, min_periods=2)
    z = (xs - roll.mean()) / roll.std().replace(0.0, np.nan)
    return pd.Series(z.to_numpy(), index=x.index)


def _dlog_guarded(x: pd.Series, ts_ns: np.ndarray) -> np.ndarray:
    """Reject gaps longer than three times the prior positive median spacing.

    No cadence is assumed before observing the first positive interval.
    """
    d = np.array(np.log(x.astype(float)).diff().to_numpy(), dtype=float)
    t = np.asarray(ts_ns, np.int64)
    if len(t) > 2:
        # Sorted timestamps can span more than the signed int64 range.
        gap = np.diff(t.view(np.uint64)).astype(float)
        prior = pd.Series(np.where(gap > 0., gap, np.nan)).expanding().median().shift(1)
        d[1:][gap > 3.0 * prior.to_numpy()] = np.nan
    return d


def _available_ns(values: pd.Series) -> np.ndarray:
    """Never round epoch ns through float64 or interpret NaT as an ancient release."""
    if not len(values):
        return np.empty(0, dtype=np.int64)
    if (not pd.api.types.is_integer_dtype(values.dtype) or values.isna().any()
            or (values.dtype.kind == "u" and (values > np.iinfo(np.int64).max).any())):
        raise ValueError("available_ts must be exact integer nanoseconds")
    ts = values.to_numpy(np.int64)
    if (ts == np.iinfo(np.int64).min).any():
        raise ValueError("available_ts cannot be NaT")
    return ts


def derive(raw: pd.DataFrame, family: str, *, per_day: int | None = None) -> pd.DataFrame:
    """raw: one stream's provider rows (``available_ts`` int ns; sorted here) -> the family's derived columns.  The
    rolling windows are time windows of ``available_ts`` (24h, 7 days, 30 days); ``per_day`` is accepted for callers of
    the former row-count windows and ignored."""
    raw = raw.sort_values("available_ts", kind="stable").reset_index(drop=True)
    ts = _available_ns(raw["available_ts"])
    # Infer neither precision nor arithmetic dtype from unrelated (possibly future) rows.
    numeric = {"funding", "perp_price", "spot_price", "open_interest_contracts", "open_interest",
               "volume", "liq_long", "liq_short", "bid", "ask", "exchange_netflow", "ssr", "whale_intensity", "sopr"}
    raw = raw.astype({c: np.float64 for c in raw.columns if c in numeric
                      or c.startswith(("bid_price_", "ask_price_", "bid_size_", "ask_size_"))})
    out = pd.DataFrame({"available_ts": ts})
    c = raw.columns
    if family == "perp":
        if "funding" in c:
            out["funding"] = raw["funding"].to_numpy()
            out["funding_z24h"] = _z(raw["funding"], ts, "24h").to_numpy()
            out["funding_z7d"] = _z(raw["funding"], ts, "7D").to_numpy()
        if {"perp_price", "spot_price"} <= set(c):
            out["basis_bps"] = (1e4 * (raw["perp_price"] / raw["spot_price"] - 1.0)).to_numpy()
        if "open_interest_contracts" in c or "open_interest" in c:
            # Prefer contract counts only where published. Never difference across units.
            counts = raw.get("open_interest_contracts", pd.Series(np.nan, index=raw.index))
            use_count = np.isfinite(counts)
            oi = counts.where(use_count, raw.get("open_interest", np.nan))
            changes = _dlog_guarded(oi, ts)
            changes[use_count.ne(use_count.shift()).to_numpy()] = np.nan
            out["oi_dlog"] = changes
            if "volume" in c:
                out["oi_volume"] = (oi / raw["volume"].replace(0.0, np.nan)).to_numpy()
        if {"liq_long", "liq_short"} <= set(c):
            tot = (raw["liq_long"] + raw["liq_short"]).replace(0.0, np.nan)
            out["liq_imbalance"] = ((raw["liq_short"] - raw["liq_long"]) / tot).to_numpy()
    elif family == "book":
        def lvl(col):
            try:
                return int(str(col).rsplit("_", 1)[-1])
            except ValueError:
                return 10 ** 9
        bids = sorted((x for x in c if x.startswith("bid_size_")), key=lvl)     # numeric level order (2 < 10)
        levels = [(b, b.replace("bid_size_", "ask_size_", 1)) for b in bids
                  if b.replace("bid_size_", "ask_size_", 1) in c]
        if levels:
            ofi = np.zeros(len(raw))
            any_flow = np.zeros(len(raw), dtype=bool)
            for b, a in levels:
                j = lvl(b)
                def price(side):
                    quoted = raw.get(f"{side}_price_{j}")
                    if j == 1 and side in c:
                        return raw[side] if quoted is None else quoted.fillna(raw[side])
                    return quoted
                pb, pa = price("bid"), price("ask")
                qb, qa = raw[b].astype(float), raw[a].astype(float)
                if pb is not None and pa is not None:
                    # Cont, Kukanov & Stoikov (2014) price-aware level OFI: e_b = 1{Pb >= Pb-} qb - 1{Pb <= Pb-} qb-,
                    # e_a = 1{Pa <= Pa-} qa - 1{Pa >= Pa-} qa-; OFI = e_b - e_a (summed over levels: MLOFI)
                    pb0, pa0, qb0, qa0 = pb.shift(), pa.shift(), qb.shift(), qa.shift()
                    eb = (pb >= pb0) * qb - (pb <= pb0) * qb0
                    ea = (pa <= pa0) * qa - (pa >= pa0) * qa0
                    e = (eb - ea).to_numpy(dtype=float)
                    prices = np.isfinite(pb) & np.isfinite(pa) & np.isfinite(pb0) & np.isfinite(pa0)
                    # Depth-only feeds may start publishing prices partway through.
                    priced = (np.isfinite(pb) & np.isfinite(pa)).cummax()
                    depth_change = (qb.diff() - qa.diff()).to_numpy(dtype=float)
                    e = np.where(prices, e, np.where(priced, np.nan, depth_change))
                else:                                   # sizes only: depth change at a fixed price ladder
                    e = (qb.diff() - qa.diff()).to_numpy(dtype=float)
                any_flow |= np.isfinite(e)
                ofi += np.where(np.isfinite(e), e, 0.)
            ofi[~any_flow] = np.nan
            out["ofi"] = np.arcsinh(ofi)              # concave: extreme OFI pins, it does not extrapolate
        if {"bid", "ask"} <= set(c):
            mid = (raw["bid"] + raw["ask"]) / 2
            out["spread_bps"] = (1e4 * (raw["ask"] - raw["bid"]) / mid).to_numpy()
        if {"bid", "ask", "bid_size_1", "ask_size_1"} <= set(c):
            micro = (raw["bid"] * raw["ask_size_1"] + raw["ask"] * raw["bid_size_1"]) / (
                raw["bid_size_1"] + raw["ask_size_1"])
            out["microprice_bps"] = (1e4 * (micro / mid - 1)).to_numpy()
        if levels:
            # Fit only the paired depth present in each snapshot. A new level
            # listed tomorrow must not erase the slope of yesterday's ladder.
            bid, ask = zip(*levels)
            qb, qa = raw[list(bid)].to_numpy(), raw[list(ask)].to_numpy()
            both = np.isfinite(qb) & np.isfinite(qa)
            depth = np.where(both, qb, 0.).cumsum(1) + np.where(both, qa, 0.).cumsum(1)
            count = both.sum(1)
            slope = np.where(count == 1, 0., np.nan)
            for n in np.unique(count[count > 1]):
                rows = count == n
                ld = np.log(np.maximum(depth[rows][both[rows]].reshape(-1, n), 1e-12))
                lv = np.arange(1, n + 1, dtype=float)
                lc = lv - lv.mean()
                slope[rows] = ((ld - ld.mean(1, keepdims=True)) * lc).sum(1) / (lc * lc).sum()
            out["depth_slope"] = slope
    elif family == "onchain":
        if "exchange_netflow" in c:
            out["netflow_z"] = _z(raw["exchange_netflow"], ts, "30D").to_numpy()
        for k in ("ssr", "whale_intensity", "sopr"):
            if k in c:
                out[k] = raw[k].to_numpy()
    else:
        raise ValueError(f"unknown family {family!r}: {sorted(FAMILIES)}")
    return out


def align(asof_ns: Sequence[int], table: pd.DataFrame | None, columns: Sequence[str], *, max_staleness_s: float,
          confirm_delay_s: float = 0.0) -> dict:
    """Backward as-of join on available_ts + confirm delay <= asof -> {"value" [N, C], "mask" [N, C],
    "log_staleness" [N, C]}; rows older than ``max_staleness_s`` are masked; missing table / column = zeros."""
    asof = np.asarray(asof_ns, dtype=np.int64)
    n, k = len(asof), len(columns)
    val = np.zeros((n, k))
    mask = np.zeros((n, k))
    stale = np.zeros((n, k))
    if not np.isfinite(confirm_delay_s) or confirm_delay_s < 0:
        raise ValueError("confirm_delay_s must be finite and nonnegative")
    limit = np.iinfo(np.int64).max
    missing = {"value": val, "mask": mask, "log_staleness": stale}
    if table is None or len(table) == 0 or confirm_delay_s > (2**64 - 1) / NS:
        return missing
    delay = int(confirm_delay_s * NS)
    t = _available_ns(table["available_ts"])
    if delay >= 2**64:
        return missing
    # A confirmation beyond the last representable timestamp is never
    # visible. Drop it before addition, preserving the original row IDs.
    eligible = np.flatnonzero(t <= limit - delay)
    if not len(eligible):
        return missing
    order = eligible[np.argsort(t[eligible], kind="stable")]
    t = (t[order].view(np.uint64) + np.uint64(delay)).view(np.int64)
    pos = np.searchsorted(t, asof, side="right") - 1
    ok = pos >= 0
    age = np.where(ok, elapsed_ns(asof, t[np.maximum(pos, 0)]) / NS, np.inf)
    ok &= age <= max_staleness_s
    for j, col in enumerate(columns):
        if col not in table.columns:
            continue
        v = table[col].to_numpy(np.float64)[order][np.maximum(pos, 0)]
        good = ok & np.isfinite(v)
        val[:, j] = np.where(good, v, 0.0)
        mask[:, j] = good
        stale[:, j] = np.where(good, np.log1p(np.where(good, age, 0.0)), 0.0)
    return {"value": val, "mask": mask, "log_staleness": stale}


def stack(aligned: Mapping[str, dict]) -> np.ndarray:
    """Concatenate families -> [N, 3 * C_total] in the layout ``ExternalBranch`` reads: [values of every family |
    masks of every family | log staleness of every family] (families in the given order; one family is the former
    layout exactly; the former per-family triples put a second family's values where the branch reads masks)."""
    if not aligned:
        return np.zeros((0, 0))
    a = list(aligned.values())
    return np.concatenate([np.concatenate([x[k] for x in a], 1) for k in ("value", "mask", "log_staleness")], 1)


def n_columns(families) -> int:
    if len(set(families)) != len(families) or not all(f in FAMILIES for f in families):
        raise ValueError("expected distinct, known external families")
    return 3 * sum(len(FAMILIES[f]) for f in families)


class ExternalFeed:
    """Point-in-time feed for the batch builder (``sampler.EXTERNAL``): raw provider files
    ``<root>/<family>/<stream id>.parquet`` (or ``.csv``) with an ``available_ts`` (int ns) column -> ``derive`` ->
    ``align`` at each row's as-of -> [B, 3 C] (value, mask, log staleness per column, families in the given order).
    A stream / family without a file contributes zeros with mask 0 (the Net branch is then silent for it)."""

    def __init__(self, root, families, *, max_staleness_s: float = 86_400.0, confirm_delay_s: dict | None = None,
                 split_end_ns: int | None = None):
        from pathlib import Path
        self.split_end_ns = None if split_end_ns is None else int(split_end_ns)
        self.root = Path(root)
        self.families = list(families)
        n_columns(self.families)
        self.max_staleness_s = float(max_staleness_s)
        self.confirm = {"onchain": 600.0, **(confirm_delay_s or {})}
        self._cache: dict = {}
        self._owners: dict = {}
        self._names: dict = {}
        self._ambiguous: set = set()

    @staticmethod
    def _filename(sid):
        return str(sid).replace("/", "_").replace(":", "_").replace("\\", "_")

    def bind_universe(self, sids):
        """Recognize filename aliases even when targets arrive in separate batches."""
        from pathlib import Path
        for sid in sids:
            key = Path(self._filename(sid))
            if self._names.setdefault(key, sid) != sid:
                self._ambiguous.add(key)
        if self._ambiguous:
            self._cache.clear()

    def _cutoff(self, family, end):
        delay = self.confirm.get(family, 0.)
        if not np.isfinite(delay) or delay < 0:
            raise ValueError("confirm_delay_s must be finite and nonnegative")
        if delay > (2**64 - 1) / NS:
            return -(2**63)
        return int(end) - int(delay * NS)

    def _read(self, path, family):
        # Only the visible prefix reaches derive() or the cache. CSV has no
        # predicate pushdown and may be unordered, so stream bounded chunks.
        end = self._cutoff(family, self.split_end_ns) if self.split_end_ns is not None else 2**63
        if end <= -(2**63):
            return None
        if path.suffix == ".parquet":
            filters = [("available_ts", "<", end)] if end < 2**63 else None
            raw = pd.read_parquet(path, filters=filters)
        else:
            chunks = []
            # Even one empty CSV field can make pandas round the full timestamp column.
            with pd.read_csv(path, chunksize=8192, dtype="string") as reader:
                for chunk in reader:
                    chunk = chunk.dropna(subset=["available_ts"])
                    if chunk.empty:
                        continue
                    try:
                        ts = chunk["available_ts"].astype(np.int64)
                    except (ValueError, OverflowError) as exc:
                        raise ValueError("available_ts must be exact integer nanoseconds") from exc
                    _available_ns(ts)
                    chunk = chunk.assign(available_ts=ts)
                    visible = chunk if end >= 2**63 else chunk.loc[ts < end]
                    if len(visible):
                        chunks.append(visible.copy())
            if not chunks:
                return None
            raw = pd.concat(chunks, ignore_index=True)
        return derive(raw, family) if len(raw) else None

    def _table(self, family: str, sid: str):
        key = (family, sid)
        if key not in self._cache:
            tab = None
            safe = self._filename(sid)
            for ext in (".parquet", ".csv"):
                p = self.root / family / f"{safe}{ext}"
                if p.exists():
                    owner = self._owners.setdefault(p.resolve(), sid)
                    from pathlib import Path
                    if Path(safe) in self._ambiguous:
                        raise ValueError(f"ambiguous external signal filename {safe!r}")
                    if owner != sid:
                        raise ValueError(f"ambiguous external signal filename for {owner!r} and {sid!r}")
                    tab = self._read(p, family)
                    break
            self._cache[key] = tab
        return self._cache[key]

    def digest_at(self, sid: str, asof_ns: int, *, features=None) -> str:
        """Bind the key to confirmed history and the actual feature vector, independent of paths."""
        import hashlib
        digest = hashlib.sha256(b"external-v1")
        for family in self.families:
            tab = self._table(family, sid)
            end = self._cutoff(family, int(asof_ns) + 1)
            n = 0
            if tab is not None and end > -(2**63):
                ts = tab["available_ts"].to_numpy(np.int64)
                n = len(ts) if end >= 2**63 else int(np.searchsorted(ts, end))
            digest.update(f"|{family}|{n}|".encode())
            if n:
                rows = tab.iloc[:n]
                digest.update(rows["available_ts"].to_numpy("<i8").tobytes())
                values = rows.reindex(columns=FAMILIES[family]).to_numpy("<f8", copy=True)
                values[np.isnan(values)] = np.nan
                digest.update(values.tobytes())
        if features is None:
            features = self.features([sid], [asof_ns])[0]
        digest.update(np.asarray(features, dtype="<f4").tobytes())
        return digest.hexdigest()

    def features(self, sids, asof) -> np.ndarray:
        sids = list(sids)
        asof = np.asarray(asof, dtype=np.int64)
        out = np.zeros((len(sids), n_columns(self.families)), dtype=np.float32)
        for sid in set(sids):
            rows = np.flatnonzero(np.asarray([s == sid for s in sids]))
            parts = {f: align(asof[rows], self._table(f, sid), FAMILIES[f], max_staleness_s=self.max_staleness_s,
                              confirm_delay_s=self.confirm.get(f, 0.0)) for f in self.families}
            out[rows] = np.nan_to_num(stack(parts)).astype(np.float32)
        return out


def feed_for_members(members, *, split_end_ns: int | None = None):
    """The one ``ExternalFeed`` the network members of an evaluation / prediction read (``None`` without external
    families). A member trained with ``net.external_families`` whose ``train.external_dir`` is missing or unreadable here,
    or members that need different families, warn ``EXTERNAL_SIGNAL_MISSING`` (the branch then adds nothing)."""
    import warnings
    from pathlib import Path
    fams = []
    for m in members:
        net = getattr(m, "net", None)
        f = tuple(getattr(getattr(net, "cfg", None), "external_families", ()) or ())
        if f:
            fams.append((f, m))
    if not fams:
        return None
    if len({f for f, _ in fams}) > 1:
        warnings.warn("EXTERNAL_SIGNAL_MISSING: members read different external families; no external key is built",
                      RuntimeWarning, stacklevel=2)
        return None
    roots = {str(m.art.configs.get("train", {}).get("external_dir") or "") for _, m in fams}
    if len(roots) != 1:
        warnings.warn("EXTERNAL_SIGNAL_MISSING: members require different external directories", RuntimeWarning,
                      stacklevel=2)
        return None
    feed = feed_from_config(fams[0][1].art.configs, split_end_ns=split_end_ns)
    if feed is None or not Path(feed.root).is_dir():
        warnings.warn("EXTERNAL_SIGNAL_MISSING: the members were trained with net.external_families but their "
                      "train.external_dir is not available here; the external branch adds nothing", RuntimeWarning,
                      stacklevel=2)
        return None
    return feed


def feed_from_config(cfg, *, split_end_ns: int | None = None):
    """The ``ExternalFeed`` a config asks for (``net.external_families`` + ``train.external_dir``), else None."""
    fam = list(((cfg or {}).get("net") or {}).get("external_families") or [])
    root = str(((cfg or {}).get("train") or {}).get("external_dir", "") or "")
    return ExternalFeed(root, fam, split_end_ns=split_end_ns) if fam and root else None
