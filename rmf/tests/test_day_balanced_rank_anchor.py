import numpy as np
import pytest

from rmf import trainer
from rmf.artifact import load_artifact
from test_relational_training import WEIGHTS, build_store, planted_parts, self_cfg


def test_day_balanced_rank_budget_retains_a_mature_same_time_pair(tmp_path):
    frames, records = planted_parts(seed=19)
    store = build_store(frames, records, "rank-cut")

    def cfg(repair):
        return self_cfg(str(tmp_path/"store"), **{
            "train.max_epochs": 2, "train.patience": 2, "train.w_rank": .05,
            "train.anchor_cap_mode": "day_balanced", "train.anchor_max_rows": 16,
            "train.rank_batch_repair": repair, "data.batch": 16,
        })

    opts = dict(device="cpu", weights=WEIGHTS, store=store)
    original, reserved = [], []

    def capture(to):
        return {"epoch_anchors": lambda epoch, rows: to.append(rows)}

    with pytest.raises(trainer.TrainingError, match="no eligible pairs"):
        trainer.train(cfg(False),tmp_path/"original",hooks=capture(original),**opts)
    a = trainer.train(cfg(True),tmp_path/"candidate",hooks=capture(reserved),**opts)
    assert len({row[2] for row in original[0]}) == len(original[0]) == 16
    assert len(set(reserved[0])) == 16 and len(set(reserved[0])-set(original[0])) == 1
    assert all(e["rank_pairs_scored"] > 0 for e in a["history"])
    assert reserved[0] == reserved[1]

    s = trainer.train(cfg(True),tmp_path/"continued",hooks={"stop_after_epoch":1},**opts)
    assert s["interrupted"]
    b = trainer.train(cfg(True),tmp_path/"continued",resume=True,**opts)
    assert a["model_id"] == b["model_id"]
    left,right = [load_artifact(tmp_path/name/"model.rmf") for name in ("candidate","continued")]
    assert all(np.array_equal(left.tensors[key],right.tensors[key]) for key in left.tensors)
