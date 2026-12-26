"""Draw results/results.json: average score per method and the coverage of the 80 % interval."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results")
data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
rows = sorted(data["methods"].items(), key=lambda kv: -kv[1]["scrps"])
names = [k for k, _ in rows]
colors = ["#2563eb" if k.startswith("LATVORA") else "#9ca3af" for k in names]
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), dpi=130, sharey=True, gridspec_kw={"width_ratios": (1.25, 1)})
scores = [v["scrps"] for _, v in rows]
a.scatter(scores, names, color=colors, s=70, zorder=3)
for y, s in enumerate(scores):
    a.annotate(f"{s:.4f}", (s, y), xytext=(9, 0), textcoords="offset points", va="center", fontsize=10)
a.set_xlim(min(scores) * .997, max(scores) * 1.006)
a.set_title("Forecast error (scaled CRPS), lower is better", loc="left", fontsize=11)
cover = [100 * v["coverage"]["80"] for _, v in rows]
b.axvline(80, color="#111827", lw=1, ls="--")
b.scatter(cover, names, color=colors, s=70, zorder=3)
for y, c in enumerate(cover):
    b.annotate(f"{c:.1f} %", (c, y), xytext=(9 if c >= 80 else -9, 0), textcoords="offset points", va="center",
               ha="left" if c >= 80 else "right", fontsize=10)
b.set_xlim(min(cover + [80]) - 4, max(cover + [80]) + 5)
b.set_title("Outcomes inside the 80 % interval (target: 80 %)", loc="left", fontsize=11)
for ax in (a, b):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    ax.grid(axis="x", color="#e5e7eb", lw=.8)
    ax.set_axisbelow(True)
i = data["info"]
fig.text(.01, .01, f"{i['forecasts']:,} forecasts, {i['symbols']} coins, {i['first_issue'][:10]} to {i['last_issue'][:10]}, "
         "4 h bars, horizons 4 h, 12 h and 24 h. The left axis does not start at zero.", fontsize=9, color="#4b5563")
fig.tight_layout(rect=(0, .05, 1, 1))
fig.savefig(folder / "comparison.png")
