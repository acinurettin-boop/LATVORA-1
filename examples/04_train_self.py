"""Train one LATVORA-1-SELF member (Full Hybrid default) on bundled synthetic hourly bars, CPU, a few minutes.

    python examples/04_train_self.py runs/example
"""
import sys
from pathlib import Path

from _common import synthetic_store
from rmf import latvora as L

out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/example")
out.mkdir(parents=True, exist_ok=False)
store, targets = synthetic_store(out)
split = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-02-12T00:00:00+00:00",
         "validation_start": "2015-02-12T00:00:00+00:00", "validation_end": "2015-02-26T00:00:00+00:00"}
report = L.train("SELF", 3600.0, panels=[{"name": "P-EXAMPLE", "path": store, "bar_seconds": 3600.0}], split=split,
                 out_dir=out / "self", device="cpu",
                 extra={"train.max_epochs": 2, "train.deterministic": True, "data.batch": 256})
print("model id:", report["model_id"])
print("artifact:", report["artifacts"]["self"])
