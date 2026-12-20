#!/usr/bin/env python
"""update.py - thin launcher of ``rmf.update`` that works without installing the package (adds ``rmf/src`` to the path).

    python rmf/scripts/update.py --parent runs/x/model.rmf --config configs/exp.json --out runs/x_u1 --device cuda \
        --new-start 2024-01-01T00:00:00+00:00 --new-end 2024-07-01T00:00:00+00:00 \
        --old-eval-start 2023-07-01T00:00:00+00:00 --old-eval-end 2024-01-01T00:00:00+00:00 [--set update.lr=1e-4 ...] \
        [--register runs/registry --actor <name>]

Continues the training of a finished model on a newer period (parent weights, fresh optimizer, replay of the parent's
training span, the last part of the new period held out), measures the old block before and after, and writes a child
artifact with ``parent_model_id`` - or reports "parent_kept" when no epoch beat the parent.  Nothing is promoted;
``--register <registry dir>`` records the child as a CANDIDATE in that registry (``rmf.registry``; nothing is recorded
when the parent is kept).  Growth of the model: ``--set update.grow=true`` (added blocks), ``--set
update.extend_range=true`` (a wider trained query range).  See ``rmf/src/rmf/update.py`` for the contract.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rmf.update import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
