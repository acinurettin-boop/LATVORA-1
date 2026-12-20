"""Forecasts of a trained member: one row per target x (delay, horizon) cell, numbers only when the status is OK.

    python examples/05_predict.py runs/example        # the directory written by 04_train_self.py
"""
import sys
from pathlib import Path

from rmf import latvora as L
from rmf.store import Store

out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/example")
cells = [[int(d), int(h)] for d, h in L.profile("SELF", 3600.0)["overrides"]["data.eval_dh"]]  # the trained grid
targets = sorted(Store.load(out / "store").streams)[:2]
rows = L.predict(str(out / "self" / "model.rmf"), str(out / "store"), targets, context=[],
                 asof="2015-02-25T23:00:00+00:00", queries=cells, device="cpu")["rows"]
for r in rows:
    print(f"{r['target_stream']:16s} d={r['d']} h={r['h']:<3d} {r['status']:18s} p_up={r['p_up']} "
          f"median_bps={r['median_return_bps']} std_bps={r['return_std_bps']}")
