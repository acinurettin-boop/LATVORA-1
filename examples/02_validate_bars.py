"""The input contract ``latvora-bars/v1``: a valid table passes, a broken one is refused with a typed reason.

    python examples/02_validate_bars.py
"""
import pandas as pd

from rmf import latvora as L
from rmf.bars_contract import BarsRefusal

closes = pd.date_range("2024-01-01", periods=40, freq="h", tz="UTC")
bars = pd.DataFrame({"instrument_id": "DEMO", "bar_close": closes, "available_at": closes,
                     "close": [100.0 + 0.1 * i for i in range(40)]})
print("valid table:", L.validate_bars(bars, 3600.0))

broken = bars.copy()
broken.loc[5, "close"] = -1.0
try:
    L.validate_bars(broken, 3600.0)
except BarsRefusal as refusal:
    print("refused:", refusal.reason, "-", refusal)
