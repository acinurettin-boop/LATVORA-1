#!/usr/bin/env python
"""adapt.py - thin launcher of ``rmf.adapt`` that works without installing the package (adds ``rmf/src`` to the path).

    # (a) more training of a finished model on its own spans (epoch 0 = the parent; a child only if it beats the parent)
    python rmf/scripts/adapt.py fine-tune --parent runs/x/model.rmf --config configs/exp.json --out runs/x_ft1 \
        --device cuda --what-is-new "20 more epochs at lr 1e-4" [--trainable all|core|rel] [--rows calendar_id=XNYS ...] \
        [--set update.lr=1e-4 --set update.epochs=20 ...] [--register runs/registry --actor me]

    # (b) which requested targets are new to the model (nothing is trained; only the store's meta.json is read)
    python rmf/scripts/adapt.py unseen --parent runs/x/model.rmf --store data/stores/hourly --targets AAA@3600.0 BBB@3600.0

    # (c) a new market: append its category values to a schema-v2 artifact (no training, existing predictions unchanged)
    python rmf/scripts/adapt.py extend-vocab --parent runs/x/model.rmf --out runs/x_v/model.rmf \
        --what-is-new "XNYS equities" --store data/stores/hourly_with_equities [--init unknown|zero]

    # (d) a new resolution: a new member started from the explicit core of the nearest-resolution parent
    python rmf/scripts/adapt.py new-resolution --parents runs/h1/model.rmf runs/d1/model.rmf --config configs/m15.json \
        --out runs/m15 --device cuda

Nothing is promoted; ``--register <registry dir>`` records the child as a candidate.  See ``rmf/src/rmf/adapt.py``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rmf.adapt import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
