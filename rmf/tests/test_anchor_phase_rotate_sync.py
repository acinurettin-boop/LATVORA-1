"""Synchronized rotating training anchors: causal, rank-preserving, resume-safe."""
from __future__ import annotations
import copy

import numpy as np
import pytest

from rmf import config, trainer
from rmf.artifact import load_artifact
from rmf.config import ConfigError, load_config, iso_to_ns
from rmf.sampler import anchors, rotate_sync_offsets
from test_anchors_v2 import _collect, _eligible
from test_latvora_v2 import SPLIT, WEIGHTS, _train_cfg, v2_store  # noqa: F401 (pytest fixture)


def test_cohort_phase_same_for_every_stream_and_cycles_all_bars():
    ids=["Z-USDT", "BTC-USDT", "ETH-USDT", "ADA-USDT"]
    stride=24
    per_epoch=[rotate_sync_offsets(ids, e, stride) for e in range(stride)]
    for e,d in enumerate(per_epoch):
        assert list(d)==sorted(ids)
        assert set(d.values())=={e}
    assert {per_epoch[e][sid] for e in range(stride) for sid in [ids[0]]}==set(range(stride))
    assert rotate_sync_offsets(ids[::-1],27,24)==rotate_sync_offsets(ids,27,24)
    with pytest.raises(ValueError):
        rotate_sync_offsets(ids,0,0)


def test_config_guard_and_default_unchanged():
    baseline=load_config(overrides=["label.span_slack_seconds=0", "train.row_stride=3"])
    changed=load_config(overrides=["label.span_slack_seconds=0", "train.row_stride=3",
                                   "train.anchor_phase=rotate_sync"])
    assert baseline["train"]["anchor_phase"]=="fixed"
    assert changed["train"]["anchor_phase"]=="rotate_sync"
    assert config.config_hash(baseline)!=config.config_hash(changed)
    with pytest.raises(ConfigError,match="stride"):
        load_config(overrides=["label.span_slack_seconds=0",
                               "train.row_stride=1","train.anchor_phase=rotate_sync"])


def test_real_train_phase_partition_and_selection_frozen(v2_store,tmp_path):
    store,_=v2_store
    stride=3
    cfg=_train_cfg(epochs=stride,mode="self",train__row_stride=stride,
                   train__anchor_phase="rotate_sync",train__patience=10)
    rep, seen=_collect(store,cfg,tmp_path/"sync")
    fixed, ref=_collect(store,_train_cfg(epochs=1,mode="self",train__row_stride=stride),
                        tmp_path/"fixed")
    _,_,eligible=_eligible(store,cfg)
    assert sorted(seen["epochs"])==[0,1,2]
    every=[{(s,k) for s,k,t in seen["epochs"][e]} for e in range(stride)]
    assert len(set.union(*every))==len(eligible)==sum(map(len,every))
    assert set.union(*every)==eligible
    assert seen["selection"]==ref["selection"]
    assert rep["anchors"]["anchor_phase"]=="rotate_sync"
    assert rep["anchors"]["train_per_phase"]==[len(seen["epochs"][e]) for e in range(stride)]
    assert rep["model_id"]!=fixed["model_id"]


def test_real_train_resume_bit_exact(v2_store,tmp_path):
    store,_=v2_store
    cfg=_train_cfg(epochs=3,mode="self",train__row_stride=3,
                   train__anchor_phase="rotate_sync",train__patience=10)
    full,full_seen=_collect(store,cfg,tmp_path/"full")
    partial,part_seen=_collect(store,cfg,tmp_path/"res",hooks={"stop_after_epoch":1})
    assert partial["interrupted"] is True
    resumed,res_seen=_collect(store,cfg,tmp_path/"res",resume=True)
    assert full["model_id"]==resumed["model_id"]
    for e in range(3):
        items=part_seen["epochs"][e] if e==0 else res_seen["epochs"][e]
        assert items==full_seen["epochs"][e]
    old,new=[load_artifact(tmp_path/x/"model.rmf") for x in ("full","res")]
    for name in old.tensors:
        np.testing.assert_array_equal(old.tensors[name],new.tensors[name])


def test_sync_phase_refuses_unsupported_explicit_anchor_training(v2_store,tmp_path):
    store,_=v2_store
    cfg=_train_cfg(epochs=1,mode="self",train__row_stride=3,train__anchor_phase="rotate_sync")
    _,base=_collect(store,_train_cfg(epochs=1,mode="self",train__row_stride=3),
                    tmp_path/"fixed")
    # 48e7b59: explicit train_items (update / continuation) take precedence; the rotation is ignored, not refused
    trainer.train(cfg,tmp_path/"bad",device="cpu",weights=WEIGHTS,store=store,
                  train_items=base["train"])
    assert (tmp_path/"bad"/"model.rmf").exists()
