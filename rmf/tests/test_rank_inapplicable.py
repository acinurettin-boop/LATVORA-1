"""``train.w_rank`` on data that can never form a rank pair (one instrument): the fit runs and records it."""
import json

from rmf import latvora
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars


def test_a_single_instrument_trains_with_the_public_self_profile_and_records_no_rank_pairs(tmp_path):
    bars, inst = make_synthetic_bars("leadlag", 1, 360, 86400.0, 1)
    store = Store.build(bars, MetaTable.from_dict(inst), name="one")
    sid = sorted(store.streams)[0]
    panels = [{"name": "P-ONE", "path": "one", "bar_seconds": 86400.0, "target_streams": [sid], "context_streams": [sid]}]
    split = {"train_start": "2015-01-01T00:00:00Z", "train_end": "2015-09-01T00:00:00Z",
             "validation_start": "2015-09-01T00:00:00Z", "validation_end": "2015-11-15T00:00:00Z"}
    extra = {"train.max_epochs": 1, "train.anchor_max_rows": 64, "train.anchor_cap_mode": "day_balanced", "data.batch": 16}
    latvora.train("SELF", 86400.0, panels=panels, split=split, out_dir=tmp_path / "m", device="cpu", seed=11,
                  extra=extra, store=store)
    tr = json.loads(next((tmp_path / "m").rglob("training.json")).read_bytes())
    assert tr["config"]["train"]["anchor_phase"] == "fixed"
    assert tr["config"]["train"]["anchor_cap_mode"] == "day_balanced"
    assert tr["config"]["train"]["w_rank"] > 0
    assert tr["history"][0]["rank_pairs_scored"] == 0 and tr["history"][0]["rank_pairs_possible"] is False
