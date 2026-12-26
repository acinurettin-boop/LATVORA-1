"""Forecast the next 4, 12 and 24 hours of one coin with the example weights and draw the result.

    python demo.py --weights DIR --symbol BTCUSDT

DIR holds s11.rmf, s23.rmf and s47.rmf from the GitHub release. The peers in COINS give the relational block its
same-market context. The weights were trained with 395 coins, so a small peer set is an approximation.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import benchmark as B
import numpy as np
import pandas as pd

COINS = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "AVAX", "LINK", "DOT", "LTC", "BCH", "TRX", "ATOM", "NEAR", "UNI", "AAVE", "FIL", "ETC", "ALGO", "APT", "ARB", "OP", "INJ", "SUI", "HBAR", "ICP", "VET", "TIA", "SEI"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--out", type=Path, default=Path("forecast.png"))
    a = ap.parse_args()
    symbols = sorted({c + "USDT" for c in COINS} | {a.symbol})
    now = pd.Timestamp.now(tz="UTC").floor("4h")
    bars = B.download(symbols, now)
    if a.symbol not in set(bars.instrument_id):
        raise SystemExit(f"no 4 h spot bars for {a.symbol}")
    asof = int(bars.bar_close.max())
    rows = B.predict(B.make_store(bars), [str(a.weights / f"s{s}.rmf") for s in B.SEEDS], np.array([asof]),
                     [f"{a.symbol}@{float(B.BAR)}"])
    if rows.empty:
        raise SystemExit("the model refused the request (too little or too old history)")
    past = bars[bars.instrument_id == a.symbol].sort_values("bar_close").tail(60)
    last = float(past.close.iloc[-1])
    q = {int(r.h): last * np.exp(np.interp([.025, .10, .25, .5, .75, .90, .975], B.QUANTILES, r.q))
         for r in rows.itertuples()}
    issued = pd.Timestamp(asof, tz="UTC")
    print(f"{a.symbol}, issued {issued:%Y-%m-%d %H:%M} UTC, last close {last:g}")
    for h, v in sorted(q.items()):
        print(f"  {h * 4:>2} h: 80 % interval {v[1]:g} to {v[5]:g}, 95 % interval {v[0]:g} to {v[6]:g}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [issued] + [issued + pd.Timedelta(hours=4 * h) for h in sorted(q)]
    band = np.vstack([np.full(7, last)] + [q[h] for h in sorted(q)])
    fig, ax = plt.subplots(figsize=(10, 5), dpi=130)
    ax.plot(pd.to_datetime(past.bar_close, utc=True), past.close, color="#1f2937", lw=1.6)
    for lo, hi, alpha, name in ((0, 6, .15, "95 %"), (1, 5, .25, "80 %"), (2, 4, .40, "50 %")):
        ax.fill_between(t, band[:, lo], band[:, hi], color="#2563eb", alpha=alpha, lw=0, label=f"{name} interval")
    ax.set_title(f"{a.symbol}: range of the next 24 hours, issued {issued:%Y-%m-%d %H:%M} UTC", loc="left")
    ax.set_ylabel("USDT")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
