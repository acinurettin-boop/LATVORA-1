"""Out-of-sample comparison of the LATVORA-1 REL 4 h example weights with simple volatility methods.

    python benchmark.py download --work work                 # public 4 h spot bars (Binance Vision API)
    python benchmark.py predict  --work work --weights DIR    # DIR holds s11.rmf, s23.rmf, s47.rmf
    python benchmark.py score    --work work --out results

The weights were trained on 2026-05-25..2026-08-01 and calibrated / selected on 2026-08-01..2026-10-01. Every method
here is fitted on bars that closed before 2026-10-01 and scored on forecasts issued after it. Market data is not
included in the repository; it is downloaded from the provider under the provider's own terms.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BAR = 14400
NS = 1_000_000_000
STEP = BAR * NS
HORIZONS = (1, 3, 6)                       # 4 h, 12 h, 24 h
HISTORY = pd.Timestamp("2026-02-01", tz="UTC")     # warm-up of the features
FIT_FROM = pd.Timestamp("2026-05-25", tz="UTC")    # the first training day of the weights
CUT = pd.Timestamp("2026-10-01", tz="UTC")         # nothing after this instant is used to fit anything
ASOF_STEP = 5                              # one forecast every 5 bars (20 h): the hour of day rotates
API = "https://data-api.binance.vision/api/v3"
QUANTILES = (np.arange(200) + 0.5) / 200
SEEDS = (11, 23, 47)


# ------------------------------------------------------------------ data
def get(url: str):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 400:          # the symbol is not listed any more
                return []
            time.sleep(5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"no answer from {url}")


def bars_of(symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    cursor, stop, rows = int(start.timestamp() * 1000), int(end.timestamp() * 1000), []
    while cursor < stop:
        page = get(f"{API}/klines?symbol={urllib.parse.quote(symbol)}&interval=4h&startTime={cursor}"
                   f"&endTime={stop - 1}&limit=1000")
        rows += page
        if len(page) < 1000:
            break
        cursor = int(page[-1][0]) + BAR * 1000
    if not rows:
        return pd.DataFrame()
    close = np.array([r[0] for r in rows], dtype=np.int64) * 1_000_000 + STEP
    ohlcv = np.array([r[1:6] for r in rows], dtype=np.float64)
    frame = pd.DataFrame(ohlcv, columns=["open", "high", "low", "close", "volume"])
    frame.insert(0, "available_at", close)
    frame.insert(0, "bar_close", close)
    frame.insert(0, "bar_seconds", BAR)
    frame.insert(0, "instrument_id", symbol)
    return frame[close <= int(end.timestamp()) * NS]       # finished bars only


def download(symbols: list[str], end: pd.Timestamp, workers: int = 8) -> pd.DataFrame:
    with ThreadPoolExecutor(workers) as pool:
        frames = [f for f in pool.map(lambda s: bars_of(s, HISTORY, end), symbols) if len(f)]
    return pd.concat(frames, ignore_index=True)


def make_store(bars: pd.DataFrame):
    from rmf.bars import validate_bars
    from rmf.ids import MetaTable
    from rmf.store import Store

    clean, _ = validate_bars(bars.assign(bar_open=bars.bar_close - STEP), ohlc_tol=0.0, allow_close_only=False, build_cutoff_ns=None)
    first = bars.groupby("instrument_id").bar_close.min()
    records = [{"instrument_id": s, "economic_id": s.removesuffix("USDT"), "asset_class": "crypto_spot",
                "venue": "BINANCE", "calendar_id": "crypto_24x7", "quote_currency": "USDT",
                "volume_kind": "base_asset", "price_adjustment": "none", "effective_from_ns": int(t) - STEP,
                "available_at_ns": int(t) - STEP} for s, t in first.items()]
    return Store.build(clean, MetaTable.from_records(records), name="crypto-4h")


# ------------------------------------------------------------------ LATVORA
def quantiles_of(forecast) -> np.ndarray:
    """The 200 quantiles of one forecast: a Gaussian mixture, or a calibrated pool of mixtures."""
    from scipy.special import ndtr

    if forecast.pit_pool is not None:
        return forecast.pit_pool.quantiles_rows(QUANTILES[None])[0]
    w, m, s = (np.asarray(v, dtype=np.float64) for v in (forecast.weights, forecast.loc, forecast.scale))
    lo, hi = np.full(len(QUANTILES), (m - 12 * s).min()), np.full(len(QUANTILES), (m + 12 * s).max())
    for _ in range(45):
        mid = (lo + hi) / 2
        below = ndtr((mid[:, None] - m) / s) @ w < QUANTILES
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return (lo + hi) / 2


def predict(store, weights: list[str], asofs: np.ndarray, targets: list[str], device: str = "cpu") -> pd.DataFrame:
    """One row per target x horizon x asof; the equal-weight mixture of the three seeds."""
    from rmf import api

    members = api.load_members(weights, api.resolve_device(device))
    rows = []
    for n, asof in enumerate(asofs):
        for p in api.predict(members, store, targets, None, asof=int(asof), device=device,
                             queries=[api.Query(0, h) for h in HORIZONS]):
            if p.status == "OK":
                f = p.forecast
                rows.append((f.target_stream.split("@")[0], int(asof), f.h, quantiles_of(f)))
        if n % 10 == 0:
            print(f"asof {n + 1}/{len(asofs)}", flush=True)
    return pd.DataFrame(rows, columns=["symbol", "asof", "h", "q"])


# ------------------------------------------------------------------ simple methods
def ewma(r2: np.ndarray, halflife: float) -> np.ndarray:
    return pd.Series(r2).ewm(halflife=halflife, min_periods=10).mean().to_numpy()


def garch(r: np.ndarray, fit: np.ndarray) -> tuple[np.ndarray, float, float]:
    """GARCH(1,1) with variance targeting, Gaussian quasi-likelihood on the fit window; next-bar variance per bar."""
    from scipy.optimize import minimize
    from scipy.signal import lfilter

    r = np.where(np.isfinite(r), r, 0.0)
    mean = max(float(np.mean(r[fit] ** 2)), 1e-10)

    def path(theta):
        a, b = theta
        return lfilter([1.0], [1.0, -b], mean * (1 - a - b) + a * r ** 2, zi=[b * mean])[0]

    def loss(theta):
        if min(theta) < 1e-4 or sum(theta) > 0.9995:
            return 1e6
        v = np.maximum(path(theta)[:-1], 1e-12)
        keep = fit[1:]
        return float(np.mean(np.log(v[keep]) + r[1:][keep] ** 2 / v[keep]))

    best = min((minimize(loss, x0, method="Nelder-Mead", options={"maxiter": 150}) for x0 in ((.05, .9), (.15, .7))),
               key=lambda s: s.fun)
    return path(best.x), float(sum(best.x)), mean


def panel(bars: pd.DataFrame) -> pd.DataFrame:
    """Causal features and h-bar returns, one row per symbol x bar x horizon."""
    out = []
    for symbol, g in bars.groupby("instrument_id", sort=True):
        g = g.sort_values("bar_close")
        t = g.bar_close.to_numpy()
        logc = np.log(g.close.to_numpy())
        r = np.diff(logc, prepend=np.nan)
        r2 = r ** 2
        gk = np.log(g.high.to_numpy() / g.low.to_numpy()) ** 2 / (4 * np.log(2))
        fit = (t > FIT_FROM.value) & (t < CUT.value) & np.isfinite(r)
        if fit.sum() < 200:
            continue
        v_next, persistence, mean = garch(r, fit)
        f = pd.DataFrame({"symbol": symbol, "asof": t, "v20": np.maximum(ewma(r2, 20), 1e-12),
                          "v94": np.maximum(pd.Series(r2).ewm(alpha=.06, min_periods=10).mean().to_numpy(), 1e-12),
                          "d1": ewma(r2, 6), "d7": ewma(r2, 42), "d30": ewma(r2, 180),
                          "gk1": ewma(gk, 3), "gk7": ewma(gk, 42), "slot": (t // STEP) % 6})
        for h in HORIZONS:
            x = f.copy()
            x["h"] = h
            y = np.full(len(t), np.nan)
            y[:-h] = logc[h:] - logc[:-h]
            y[:-h][t[h:] - t[:-h] != h * STEP] = np.nan         # a gap in the bars
            x["y"] = y
            geometric = sum(persistence ** i for i in range(h))
            x["v_garch"] = np.maximum(h * mean + geometric * (v_next - mean), 1e-12)
            out.append(x)
    return pd.concat(out, ignore_index=True).dropna()


def har_scale(p: pd.DataFrame, fit: np.ndarray) -> np.ndarray:
    """Pooled log-linear HAR: log|y| on daily / weekly / monthly volatility, range and hour of day."""
    scale = np.zeros(len(p))
    for h in HORIZONS:
        m = (p.h == h).to_numpy()
        q = p[m]
        columns = [np.log(np.maximum(q[c].to_numpy(), 1e-12)) for c in ("d1", "d7", "d30", "gk1", "gk7")]
        x = np.column_stack(columns + [(q.slot == s).to_numpy(float) for s in range(6)])
        target = np.log(np.maximum(np.abs(q.y.to_numpy()), 1e-5))
        beta, *_ = np.linalg.lstsq(x[fit[m]], target[fit[m]], rcond=None)
        scale[m] = np.exp(x @ beta)
    return scale


def simple_methods(p: pd.DataFrame) -> dict[str, np.ndarray]:
    """name -> [rows, 200] quantiles.  Shapes and coefficients come from labels that ended before CUT."""
    fit = ((p["asof"] > FIT_FROM.value) & (p["asof"] + p.h * STEP < CUT.value)).to_numpy()
    test = ~fit & (p["asof"] >= CUT.value).to_numpy()
    from scipy.stats import norm

    y, h = p.y.to_numpy(), p.h.to_numpy()
    out = {"EWMA normal": np.sqrt(p.v94.to_numpy() * h)[test, None] * norm.ppf(QUANTILES)}
    scales = {"EWMA + empirical shape": np.sqrt(p.v20.to_numpy() * h),
              "GARCH(1,1) + empirical shape": np.sqrt(p.v_garch.to_numpy()), "HAR + empirical shape": har_scale(p, fit)}
    for name, scale in scales.items():
        z = np.empty((test.sum(), len(QUANTILES)))
        for k in HORIZONS:
            z[h[test] == k] = np.quantile((y / scale)[fit & (h == k)], QUANTILES)
        out[name] = scale[test, None] * z
    static = np.empty((test.sum(), len(QUANTILES)))
    frame = p[["symbol", "h", "y"]]
    where = {key: idx for key, idx in frame[test].reset_index(drop=True).groupby(["symbol", "h"]).groups.items()}
    for key, group in frame[fit].groupby(["symbol", "h"]):
        if key in where:
            static[where[key]] = np.quantile(group.y, QUANTILES)
    out["Fixed historical distribution"] = static
    return out


# ------------------------------------------------------------------ scores
def crps_quantiles(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = q.shape[1]
    weight = 2 * np.arange(1, n + 1) - n - 1
    return np.abs(q - y[:, None]).mean(1) - (np.sort(q, 1) @ weight) / n ** 2


def bootstrap(delta: np.ndarray, block: np.ndarray, n: int = 4000) -> list[float]:
    """95 % interval of a mean difference; whole calendar weeks are resampled."""
    g = pd.DataFrame({"b": block, "x": delta}).groupby("b").x.agg(["sum", "count"]).to_numpy()
    pick = np.random.default_rng(20261226).integers(0, len(g), (n, len(g)))
    return np.quantile(g[pick, 0].sum(1) / g[pick, 1].sum(1), (.025, .975)).round(5).tolist()


def auc(score: np.ndarray, up: np.ndarray) -> float:
    rank = pd.Series(score).rank().to_numpy()
    n = up.sum()
    return float((rank[up].sum() - n * (n + 1) / 2) / (n * (~up).sum()))


def auc_interval(score: np.ndarray, up: np.ndarray, block: np.ndarray, n: int = 400) -> list[float]:
    """95 % interval of the AUC; whole calendar weeks are resampled."""
    rng, rows = np.random.default_rng(20261226), [np.flatnonzero(block == b) for b in np.unique(block)]
    draws = (np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))]) for _ in range(n))
    return np.quantile([auc(score[d], up[d]) for d in draws], (.025, .975)).round(4).tolist()


def evaluate(bars: pd.DataFrame, forecasts: pd.DataFrame) -> tuple[dict, dict, pd.DataFrame]:
    p = panel(bars)
    quantiles = simple_methods(p)
    test = p[(p["asof"] >= CUT.value).to_numpy()].reset_index(drop=True)
    test["row"] = np.arange(len(test))
    common = test.merge(forecasts, on=["symbol", "asof", "h"])
    quantiles = {name: q[common.row] for name, q in quantiles.items()}
    quantiles = {"LATVORA-1 REL 4h": np.stack(common.q.to_numpy()), **quantiles}
    y, h = common.y.to_numpy(), common.h.to_numpy()
    unit = np.sqrt(common.v20.to_numpy() * h)              # the same volatility unit for every method
    week = common["asof"].to_numpy() // (7 * 86400 * NS)
    losses = {name: crps_quantiles(q, y) / unit for name, q in quantiles.items()}
    ours = losses["LATVORA-1 REL 4h"]
    pin = {k: int(np.argmin(np.abs(QUANTILES - k))) for k in (.025, .05, .10, .25, .75, .90, .975)}
    table = {}
    for name, q in quantiles.items():
        at = {k: (q[:, max(i - 1, 0)] + q[:, i]) / 2 if QUANTILES[i] > k else (q[:, i] + q[:, i + 1]) / 2
              for k, i in pin.items()}
        var5 = (np.where(y < at[.05], .95, -.05) * (at[.05] - y)) / unit
        table[name] = {
            "scrps": float(losses[name].mean()), "scrps_by_horizon": {int(k): float(losses[name][h == k].mean()) for k in HORIZONS},
            "coverage": {c: float(((y >= at[a]) & (y <= at[b])).mean()) for c, a, b in
                         (("50", .25, .75), ("80", .10, .90), ("95", .025, .975))},
            "var5_breach_rate": float((y < at[.05]).mean()), "var5_loss": float(var5.mean()),
            "latvora_minus_method": None if name.startswith("LATVORA") else {
                "scrps": float((ours - losses[name]).mean()), "ci95": bootstrap(ours - losses[name], week),
                "by_horizon": {int(k): {"scrps": float((ours - losses[name])[h == k].mean()),
                                        "ci95": bootstrap((ours - losses[name])[h == k], week[h == k])} for k in HORIZONS}}}
    p_up = (quantiles["LATVORA-1 REL 4h"] > 0).mean(1)
    moved = y != 0
    info = {"forecasts": len(common), "symbols": int(common.symbol.nunique()), "issue_times": int(common["asof"].nunique()),
            "first_issue": str(pd.Timestamp(common["asof"].min(), tz="UTC")), "last_issue": str(pd.Timestamp(common["asof"].max(), tz="UTC")),
            "weeks": len(np.unique(week)),
            "direction_auc": {int(k): {"auc": auc(p_up[m], (y > 0)[m]), "ci95": auc_interval(p_up[m], (y > 0)[m], week[m])}
                              for k in HORIZONS for m in [moved & (h == k)]}}
    common = common.drop(columns="q")
    return {"info": info, "methods": table}, quantiles, common


def issue_times(bars: pd.DataFrame) -> np.ndarray:
    last = int(bars.bar_close.max()) - max(HORIZONS) * STEP
    return np.arange(CUT.value, last + 1, ASOF_STEP * STEP)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("download", "predict", "score"))
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--end", default="2026-12-26")
    ap.add_argument("--part", default="0/1", help="i/n: predict every n-th issue time, to run n processes")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    if a.step == "download":
        symbols = json.loads((here / "symbols.json").read_text(encoding="utf-8"))
        bars = download(symbols, pd.Timestamp(a.end, tz="UTC"))
        bars.to_parquet(a.work / "bars.parquet")
        print(len(bars), "bars,", bars.instrument_id.nunique(), "symbols")
        return
    bars = pd.read_parquet(a.work / "bars.parquet")
    if a.step == "predict":
        i, n = map(int, a.part.split("/"))
        store = make_store(bars)
        out = predict(store, [str(a.weights / f"s{s}.rmf") for s in SEEDS], issue_times(bars)[i::n], sorted(store.streams))
        out.to_parquet(a.work / f"forecasts_{i}.parquet")
        print(len(out), "forecasts")
        return
    forecasts = pd.concat([pd.read_parquet(f) for f in sorted(a.work.glob("forecasts_*.parquet"))], ignore_index=True)
    result, _, _ = evaluate(bars, forecasts)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
