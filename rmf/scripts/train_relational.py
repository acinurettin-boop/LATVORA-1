#!/usr/bin/env python
"""train_relational.py - thin launcher of ``rmf.relational`` that works without installing the package (adds ``rmf/src`` to
the path).

    python rmf/scripts/train_relational.py --self-run <run dir | model.rmf> [--config <config.json of that run>] \
        --out <new dir> --device cpu [--set train.rel_l2=0.001 --set net.rel_stats=["z2","gk","f9","har1"] ...] \
        [--weights <protocol weights file>] [--tag system=D-rel --tag fold=F1] [--threads N]

Stage C of LATVORA-1: fits the per-market relational loadings ``xs.B`` on the frozen tensors of
a trained SELF artifact (dense training rows, deterministic full-batch L-BFGS), writes a REL artifact = the parent's tensors
(byte-equal) + ``xs.B`` with ``parent_model_id`` = the SELF model id, and reports the dense selection score of REL and of
the SELF parent with the paired difference and its day-clustered standard error.  The relational keys ``net.mode=relational
net.rel=xs net.context_pool=none data.xs_stats=true`` are applied to the SELF run's config automatically; ``--config``
defaults to ``<run dir>/config.json``.  Nothing is overwritten, registered or promoted.  CPU is enough.  See
``rmf/src/rmf/relational.py`` for the contract.

``--set train.rel_forward_gate=true`` (REL v2; see the documentation): a market's loading is fitted only if it helped
forward inside the training span (``train.rel_gate_blocks`` rolling-origin blocks, admitted iff the pooled held-out REL -
SELF < ``-train.rel_gate_se_mult`` standard errors with ``train.rel_gate_block_days``-day clusters); the other loadings
stay exactly 0.  The decision of every market is in ``training.json -> relational.gate``.

    python rmf/scripts/train_relational.py score --rel-run <REL run dir> --self-run <SELF run dir> \
        --start <ISO> --end <ISO> [--block-days 21] [--device cpu] [--weights <file>] [--threads N] [--out <new json>]

scores an existing REL run and its SELF parent on the dense rows of another window WITHOUT refitting (paired REL - SELF,
total and per market, day and block standard errors); the store is cut at ``--end`` and a window beyond the research seal
(daily panels: 2025-01-01) is refused.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rmf.relational import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
