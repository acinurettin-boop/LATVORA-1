"""train.null_direction_flip (opt-in research null): training labels get a deterministic random sign per
(target, as-of), so magnitudes (the scale signal) survive and direction does not. Defaults stay hash-neutral."""
from __future__ import annotations

import copy

import numpy as np
import torch
from test_latvora_v2 import v2_store  # noqa: F401  (fixture)

from rmf import config as C
from rmf.trainer import OPTIONAL_TRAIN_ARTIFACT_DEFAULTS, direction_flip_signs


def test_default_is_hash_neutral():
    d = C.load_config()
    assert d["train"]["null_direction_flip"] is False
    assert C.HASH_NEUTRAL_DEFAULTS["train.null_direction_flip"] is False
    assert OPTIONAL_TRAIN_ARTIFACT_DEFAULTS["null_direction_flip"] is False
    stripped = copy.deepcopy(d)
    stripped["train"].pop("null_direction_flip")
    assert C.config_hash(d) == C.config_hash(stripped)


def test_signs_are_deterministic_balanced_and_keyed_by_row():
    sids = [f"S{i % 7}" for i in range(4000)]
    asof = np.arange(4000, dtype=np.int64) * 86_400_000_000_000
    s = direction_flip_signs(sids, asof)
    assert s.dtype == torch.float64 and set(s.unique().tolist()) == {-1.0, 1.0}
    assert torch.equal(s, direction_flip_signs(list(sids), asof.copy()))
    assert abs(float(s.mean())) < 0.05
    perm = np.random.default_rng(0).permutation(4000)
    assert torch.equal(direction_flip_signs([sids[i] for i in perm], asof[perm]), s[torch.as_tensor(perm)])


def test_null_training_runs_resumes_and_differs(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import trainer
    store, _ = v2_store
    base = trainer.train(_train_cfg(mode="self", epochs=2), tmp_path / "b", device="cpu", weights=V2_WEIGHTS,
                         store=store)
    kw = dict(train__null_direction_flip=True)
    res = trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "n", device="cpu", weights=V2_WEIGHTS,
                        store=store)
    assert res["model_id"] != base["model_id"]
    trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "r", device="cpu", weights=V2_WEIGHTS,
                  store=store, hooks={"stop_after_epoch": 1})
    rr = trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "r", device="cpu", weights=V2_WEIGHTS,
                       store=store, resume=True)
    assert rr["model_id"] == res["model_id"]
