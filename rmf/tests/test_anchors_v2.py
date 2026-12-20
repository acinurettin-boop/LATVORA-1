"""Training anchors v2: ``train.dedupe_bars`` and ``train.anchor_phase``.  Synthetic panels
only; CPU; tiny nets.

Contract under test: both keys are off by default and then the anchors, the generator stream, the config hash, the artifact
and the model id are exactly the earlier ones.  ``dedupe_bars`` keeps one training anchor per (stream, bar) -- the close
anchor -- and is refused for a network that reads context; ``anchor_phase="rotate"`` moves the per-stream stride offset of
the TRAINING anchors every epoch so that over ``stride`` epochs every eligible bar is used exactly once, deterministically
(resume reproduces it); selection anchors never change.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rmf import artifact as art
from rmf import config as C
from rmf import trainer
from rmf.calibration import ProtocolWeights
from rmf.config import ConfigError, iso_to_ns, load_config
from rmf.features import FeatureConfig, prepare
from rmf.labels import LabelConfig, label
from rmf.sampler import PanelSpec, anchors, anchors_for, dedupe_bar_anchors, rotate_offsets
from rmf.trainer import TrainingError
from test_latvora_v2 import PILOT_V2, DAY_NS, SPLIT, WEIGHTS, _train_cfg, async_world, v2_store  # noqa: F401  (fixtures)

L23_KEYS = ("train.dedupe_bars", "train.anchor_phase")


def _collect(store, cfg, out, **kw):
    """Train; returns (report, {"train": first-epoch list, "selection": list, "epochs": {epoch: list}})."""
    seen = {"epochs": {}}
    hooks = {"anchors": lambda kind, items: seen.__setitem__(kind, list(items)),
             "epoch_anchors": lambda e, items: seen["epochs"].__setitem__(e, list(items))}
    hooks.update(kw.pop("hooks", {}))
    rep = trainer.train(cfg, out, device="cpu", weights=WEIGHTS, store=store, hooks=hooks, **kw)
    return rep, seen


def _eligible(store, cfg):
    """Every eligible training bar (stride 1, close anchors only) of the training split, as a set of (sid, k)."""
    prep = prepare(store, FeatureConfig.from_config(cfg))
    panel = trainer.panel_from_config(cfg["panels"][0], prep)
    items = anchors(prep, panel, iso_to_ns(SPLIT["train_start"]), iso_to_ns(SPLIT["train_end"]), stride=1)
    return prep, panel, {(s, k) for s, k, _ in items}


# ===================================================================================================== config / defaults
def test_keys_default_off_are_hash_neutral_and_schema_checked():
    cfg = load_config(overrides=["label.span_slack_seconds=0"])
    assert cfg["train"]["dedupe_bars"] is False and cfg["train"]["anchor_phase"] == "fixed"
    stripped = copy.deepcopy(cfg)
    for path in L23_KEYS:
        C._del_path(stripped, path)
    assert C.config_hash(cfg) == C.config_hash(stripped)
    base = ["label.span_slack_seconds=0", "train.row_stride=3"]
    for on in ("train.dedupe_bars=true", "train.anchor_phase=rotate"):
        assert C.config_hash(load_config(overrides=base + [on])) != C.config_hash(load_config(overrides=base))
    for bad in (["train.anchor_phase=random"], ["train.dedupe_bars=1"],
                ["train.anchor_phase=rotate"],                                          # stride 1: nothing to rotate
                ["train.anchor_phase=rotate", "data.row_stride=1", "train.row_stride=1"]):
        with pytest.raises(ConfigError):
            load_config(overrides=["label.span_slack_seconds=0"] + bad)
    assert load_config(overrides=["label.span_slack_seconds=0", "train.anchor_phase=rotate", "data.row_stride=4"])
    assert trainer.artifact_train_config(cfg["train"]) == {k: v for k, v in cfg["train"].items()
                                                           if k not in ("dedupe_bars", "anchor_phase")}


def test_defaults_train_bit_identically_to_a_config_without_the_keys(v2_store, tmp_path):
    """Defaults: the same anchors, generator stream (checkpointed RNG state), history, artifact and model id as a config in
    which the two keys do not exist (= the code before them); the artifact does not serialise them."""
    store, _ = v2_store
    plain = _train_cfg(epochs=2, mode="self")
    stripped = copy.deepcopy(plain)
    for path in L23_KEYS:
        C._del_path(stripped, path)
    explicit = _train_cfg(epochs=2, mode="self", train__dedupe_bars=False, train__anchor_phase="fixed")
    assert C.config_hash(plain) == C.config_hash(stripped) == C.config_hash(explicit)
    reps, seen = {}, {}
    for name, cfg in (("plain", plain), ("stripped", stripped), ("explicit", explicit)):
        reps[name], seen[name] = _collect(store, cfg, tmp_path / name)
    arts = {n: art.load_artifact(tmp_path / n / "model.rmf") for n in reps}
    for name in ("stripped", "explicit"):
        assert reps[name]["model_id"] == reps["plain"]["model_id"]
        assert seen[name]["train"] == seen["plain"]["train"] and seen[name]["selection"] == seen["plain"]["selection"]
        assert [h["train_loss"] for h in reps[name]["history"]] == [h["train_loss"] for h in reps["plain"]["history"]]
        assert arts[name].configs == arts["plain"].configs
        ck0 = torch.load(tmp_path / "plain" / "last.pt", weights_only=True)
        ck1 = torch.load(tmp_path / name / "last.pt", weights_only=True)
        assert ck0["rng"]["numpy"] == ck1["rng"]["numpy"] and torch.equal(ck0["rng"]["torch"], ck1["rng"]["torch"])
        assert ck0["state"]["step"] == ck1["state"]["step"]
    assert not ({"dedupe_bars", "anchor_phase"} & set(arts["plain"].configs["train"]))
    # fixed phase: every epoch trains on the same list; the report carries no L23 entry
    assert all(v == seen["plain"]["train"] for v in seen["plain"]["epochs"].values()) and len(seen["plain"]["epochs"]) == 2
    assert not ({"dedupe_bars", "anchor_phase", "train_per_phase"} & set(reps["plain"]["anchors"]))


# ===================================================================================================== dedupe
def test_dedupe_keeps_one_anchor_per_stream_and_bar_and_the_close_anchor(async_world):
    w = async_world
    lo = w.truth["t0_ns"] + 100 * DAY_NS
    items = anchors(w.prepared, w.panel, lo, lo + 120 * DAY_NS, mode="event", event_max=2)
    keys = [(s, k) for s, k, _ in items]
    assert len(keys) > len(set(keys))                                     # the event panel really has duplicates
    kept = dedupe_bar_anchors(items)
    assert len(kept) == len(set(keys)) and len({(s, k) for s, k, _ in kept}) == len(kept)
    for s, k, t in kept:                                                  # the close anchor when present (always, here)
        assert t == int(w.prepared.streams[s].available[k])
    assert [it for it in items if it in set(kept)] == kept                # order of the input is kept
    # without the close anchors: the earliest event anchor of each bar
    ev = [it for it in items if it[2] != int(w.prepared.streams[it[0]].available[it[1]])]
    got = dedupe_bar_anchors(ev)
    best = {}
    for s, k, t in ev:
        best[(s, k)] = min(t, best.get((s, k), t))
    assert sorted(got) == sorted((s, k, t) for (s, k), t in best.items())
    assert dedupe_bar_anchors([]) == []


def test_dedupe_in_training_changes_only_the_training_anchors(v2_store, tmp_path):
    store, _ = v2_store
    rep0, s0 = _collect(store, _train_cfg(epochs=1, mode="self"), tmp_path / "plain")
    rep1, s1 = _collect(store, _train_cfg(epochs=1, mode="self", train__dedupe_bars=True), tmp_path / "dedupe")
    assert s1["train"] == dedupe_bar_anchors(s0["train"]) and len(s1["train"]) < len(s0["train"])
    assert len({(s, k) for s, k, _ in s1["train"]}) == len(s1["train"])
    assert {(s, k) for s, k, _ in s1["train"]} == {(s, k) for s, k, _ in s0["train"]}    # every bar is still trained
    assert s1["selection"] == s0["selection"]                                         # selection anchors never change
    assert rep1["anchors"]["dedupe_bars"] is True and rep1["anchors"]["train_before_dedupe"] == len(s0["train"])
    assert rep1["anchors"]["train"] == len(s1["train"]) and rep1["model_id"] != rep0["model_id"]
    for key, items in (("train_first_epoch", s1["train"]), ("selection", s1["selection"])):
        by_stream = {}
        for sid, _, asof in items:
            by_stream.setdefault(sid, []).append(asof)
        assert rep1["anchor_coverage"][key] == {
            sid: {"count": len(times), "min_asof": min(times), "max_asof": max(times)}
            for sid, times in by_stream.items()
        }
    assert art.load_artifact(tmp_path / "dedupe" / "model.rmf").configs["train"]["dedupe_bars"] is True


@pytest.mark.parametrize("mode", ["relational", "placebo"])
def test_dedupe_is_refused_for_a_network_that_reads_context(v2_store, tmp_path, mode):
    store, _ = v2_store
    with pytest.raises(TrainingError, match="dedupe_bars"):
        trainer.train(_train_cfg(epochs=1, mode=mode, train__dedupe_bars=True, **({"shape": PILOT_V2} if mode == "placebo" else {})),
                      tmp_path / "x", device="cpu",
                      weights=WEIGHTS, store=store)


def test_family_a_refuses_the_l23_options(v2_store, tmp_path):
    store, _ = v2_store
    for kw in (dict(train__dedupe_bars=True), dict(train__anchor_phase="rotate", train__row_stride=3)):
        cfg = _train_cfg(epochs=1, mode="self", shape=PILOT_V2, net__family="A", net__cross_channel=False,
                         net__scale_pool_stats=["mean"], net__scale_har_skip=False, **kw)
        with pytest.raises(TrainingError, match="neural families"):
            trainer.train(cfg, tmp_path / f"a{len(kw)}", device="cpu", weights=WEIGHTS, store=store)


# ===================================================================================================== rotate
def test_rotate_offsets_cycle_through_every_residue_and_are_deterministic():
    sids = ["A@86400.0", "B@86400.0", "C@86400.0", "D@86400.0"]
    for stride in (2, 3, 7):
        offs = [rotate_offsets(sids, e, stride) for e in range(stride)]
        for s in sids:
            assert sorted(o[s] for o in offs) == list(range(stride))
        assert rotate_offsets(sids, stride + 1, stride) == offs[1] == rotate_offsets(list(reversed(sids)), 1, stride)
    assert len({rotate_offsets(sids, 0, 7)[s] for s in sids}) > 1                       # the streams are spread over phases
    with pytest.raises(ValueError):
        rotate_offsets(sids, 0, 0)


def test_offset_anchors_partition_the_eligible_bars_within_the_split(async_world):
    w = async_world
    lo = w.truth["t0_ns"] + 50 * DAY_NS
    hi = lo + 200 * DAY_NS
    full = anchors(w.prepared, w.panel, lo, hi, stride=1)
    stride = 3
    assert anchors(w.prepared, w.panel, lo, hi, stride=stride) == anchors(
        w.prepared, w.panel, lo, hi, stride=stride, offsets={s: 0 for s in w.panel.target_streams})
    union = []
    for e in range(stride):
        part = anchors(w.prepared, w.panel, lo, hi, stride=stride, offsets=rotate_offsets(w.panel.target_streams, e, stride))
        assert all(lo <= t < hi for _, _, t in part)
        union += part
    assert sorted(union) == sorted(full)                                  # every eligible bar exactly once
    with pytest.raises(ValueError):
        anchors(w.prepared, w.panel, lo, hi, stride=stride, offsets={w.panel.target_streams[0]: stride})
    # event anchors follow their bar: the same partition holds for the (sid, k) of the event set
    ev_full = anchors_for(w.prepared, w.panel, lo, hi, w.dcfg, stride=1)
    ev_union = []
    for e in range(stride):
        ev_union += anchors_for(w.prepared, w.panel, lo, hi, w.dcfg, stride=stride,
                                offsets=rotate_offsets(w.panel.target_streams, e, stride))
    assert sorted(ev_union) == sorted(ev_full)


def test_rotate_covers_every_bar_once_over_stride_epochs_and_keeps_selection(v2_store, tmp_path):
    store, _ = v2_store
    stride = 3
    cfg = _train_cfg(epochs=stride, mode="self", train__row_stride=stride, train__anchor_phase="rotate", train__patience=10)
    rep, seen = _collect(store, cfg, tmp_path / "rot")
    fixed_rep, fixed = _collect(store, _train_cfg(epochs=1, mode="self", train__row_stride=stride), tmp_path / "fix")
    _, _, elig = _eligible(store, cfg)
    assert sorted(seen["epochs"]) == list(range(stride)) and seen["epochs"][0] == seen["train"]
    ts, te = iso_to_ns(SPLIT["train_start"]), iso_to_ns(SPLIT["train_end"])
    per_epoch = []
    for e in range(stride):
        items = seen["epochs"][e]
        assert all(ts <= t < te for _, _, t in items)                     # split / purge bounds kept
        per_epoch.append({(s, k) for s, k, _ in items})
    assert sum(len(p) for p in per_epoch) == len(elig) and set().union(*per_epoch) == elig    # each bar exactly once
    assert seen["epochs"][0] != seen["epochs"][1]
    assert seen["selection"] == fixed["selection"]                       # selection anchors never change
    assert rep["anchors"]["stride"] == fixed_rep["anchors"]["stride"] == cfg["data"]["row_stride"]
    assert rep["anchors"]["train_stride"] == fixed_rep["anchors"]["train_stride"] == stride
    assert rep["anchors"]["anchor_phase"] == "rotate" and rep["anchors"]["rotation_stride"] == stride
    assert rep["anchors"]["train_per_phase"] == [len(seen["epochs"][e]) for e in range(stride)]
    assert [h["steps"] for h in rep["history"]] == [int(np.ceil(len(seen["epochs"][e]) / 32)) for e in range(stride)]
    assert rep["model_id"] != fixed_rep["model_id"]


def test_rotate_is_deterministic_across_an_interruption_and_resume(v2_store, tmp_path):
    store, _ = v2_store
    cfg = _train_cfg(epochs=3, mode="self", train__row_stride=3, train__anchor_phase="rotate", train__patience=10,
                     train__dedupe_bars=True)
    full, s_full = _collect(store, cfg, tmp_path / "full")
    part, s_part = _collect(store, cfg, tmp_path / "res", hooks={"stop_after_epoch": 1})
    assert part["interrupted"] is True and sorted(s_part["epochs"]) == [0]
    res, s_res = _collect(store, cfg, tmp_path / "res", resume=True)
    assert sorted(s_res["epochs"]) == [1, 2]
    for e in range(3):
        got = s_part["epochs"][e] if e == 0 else s_res["epochs"][e]
        assert got == s_full["epochs"][e], e
        assert len({(s, k) for s, k, _ in got}) == len(got)               # dedupe applies to every rotated list
    assert res["model_id"] == full["model_id"]
    assert [h["selection_score"] for h in res["history"]] == [h["selection_score"] for h in full["history"]]
    a, b = art.load_artifact(tmp_path / "full" / "model.rmf"), art.load_artifact(tmp_path / "res" / "model.rmf")
    for k in a.tensors:
        np.testing.assert_array_equal(np.asarray(a.tensors[k]), np.asarray(b.tensors[k]), err_msg=k)


def test_rotate_is_refused_with_stride_one_and_with_explicit_train_items(v2_store, tmp_path):
    store, _ = v2_store
    cfg = _train_cfg(epochs=1, mode="self", train__row_stride=3, train__anchor_phase="rotate")
    one = copy.deepcopy(cfg)
    one["train"]["row_stride"] = 0                                        # data.row_stride = 1 (bypassing the schema)
    with pytest.raises(TrainingError, match="stride"):
        trainer.train(one, tmp_path / "one", device="cpu", weights=WEIGHTS, store=store)
    _, seen = _collect(store, _train_cfg(epochs=1, mode="self", train__row_stride=3), tmp_path / "items")
    # 48e7b59: explicit train_items take precedence; the rotation is ignored, not refused
    trainer.train(cfg, tmp_path / "expl", device="cpu", weights=WEIGHTS, store=store, train_items=seen["train"])
    assert (tmp_path / "expl" / "model.rmf").exists()


def test_resume_restores_exact_explicit_anchor_order(v2_store, tmp_path):
    store, _ = v2_store
    cfg = _train_cfg(epochs=2, mode="self")
    prep, panel, _ = _eligible(store, cfg)
    lo, hi = (iso_to_ns(SPLIT[k]) for k in ("train_start", "train_end"))
    explicit = anchors(prep, panel, lo, hi, stride=3, visible_only=True)[::-1]
    assert len(explicit) > 2

    ref_dir, resumed_dir = tmp_path / "uninterrupted", tmp_path / "resumed"
    full, _ = _collect(store, cfg, ref_dir, train_items=explicit)
    stopped, _ = _collect(store, cfg, resumed_dir, train_items=explicit, hooks={"stop_after_epoch": 1})
    assert stopped["interrupted"]

    with pytest.raises(trainer.CheckpointError, match="explicit training anchors differ"):
        _collect(store, cfg, resumed_dir, train_items=explicit[::-1], resume=True)

    checkpoint_path = resumed_dir / "last.pt"
    saved = checkpoint_path.read_bytes()
    legacy = trainer.load_last_checkpoint(resumed_dir)
    legacy.pop("explicit_anchors")
    torch.save(legacy, checkpoint_path)
    with pytest.raises(trainer.CheckpointError, match="legacy checkpoint has a different training batch count"):
        _collect(store, cfg, resumed_dir, resume=True)
    checkpoint_path.write_bytes(saved)

    resumed, observed = _collect(store, cfg, resumed_dir, resume=True)
    assert observed["train"] == observed["epochs"][1] == explicit
    assert resumed["model_id"] == full["model_id"]
    a, b = (art.load_artifact(folder / "model.rmf") for folder in (ref_dir, resumed_dir))
    for key in a.tensors:
        np.testing.assert_array_equal(a.tensors[key], b.tensors[key], err_msg=key)


@pytest.mark.parametrize("items", [
    [("a",1.9,100)], [("a",True,100)], [("a",1,100.)],
    [("a",1,np.uint64(2**63+1))], [(42,1,100)], [("a",-1,100)],
])
def test_explicit_training_anchor_refuses_lossy_coercion(items):
    with pytest.raises(TrainingError,match="explicit training anchor"):
        trainer._resolve_explicit_items(items,None)

def test_checkpoint_rejects_duplicate_anchor_sid_dictionary():
    record={"sids":["a","a"],"sidx":torch.tensor([0,1],dtype=torch.int32),
            "k":torch.tensor([1,2]),"asof":torch.tensor([100,200])}
    with pytest.raises(trainer.CheckpointError,match="explicit training anchors"):
        trainer.AnchorArray.from_checkpoint_record(record)

def test_anchor_budget_is_hash_neutral_when_off_and_preserves_explicit_replay(v2_store,tmp_path):
    store,_=v2_store
    cfg=_train_cfg(epochs=2,mode="self")
    neutral=copy.deepcopy(cfg);neutral["train"]["anchor_max_rows"]=0
    assert C.config_hash(cfg)==C.config_hash(neutral)
    assert trainer.artifact_train_section(cfg["train"])==trainer.artifact_train_section(neutral["train"])
    run=trainer.prepare_run(cfg,tmp_path/"base",device="cpu",weights=WEIGHTS,store=store)
    trainer.prepare_fit(run)
    want=run.train_items
    assert len(want)>32
    capped=copy.deepcopy(cfg);capped["train"]["anchor_max_rows"]=32
    assert C.config_hash(capped)!=C.config_hash(cfg)
    r=trainer.prepare_run(capped,tmp_path/"cap",device="cpu",weights=WEIGHTS,store=store)
    trainer.prepare_fit(r)
    assert r.train_items.tolist()==trainer.thin_items(want,32).tolist()
    assert r.sel_items.tolist()==run.sel_items.tolist()
    assert r.anchors_extra["train_before_cap"]==len(want)
    stats=r.anchors_extra["train_time_support"]
    assert stats["anchors"]==32 and 1<=stats["effective_issue_days"]<=stats["unique_issue_days"]+1e-12
    assert 0<stats["largest_day_share"]<=1
    explicit=want.tolist()[::-1]
    r=trainer.prepare_run(capped,tmp_path/"explicit",device="cpu",weights=WEIGHTS,store=store)
    trainer.prepare_fit(r,train_items=explicit)
    assert r.train_items.tolist()==explicit
    assert "train_anchor_max_rows" not in r.anchors_extra

def test_capped_anchor_budget_resume_is_identical(v2_store,tmp_path):
    store,_=v2_store
    cfg=_train_cfg(epochs=2,mode="self");cfg["train"]["anchor_max_rows"]=64
    full,seen=_collect(store,cfg,tmp_path/"full")
    part,part_seen=_collect(store,cfg,tmp_path/"part",hooks={"stop_after_epoch":1})
    assert part["interrupted"]
    resumed,reseen=_collect(store,cfg,tmp_path/"part",resume=True)
    assert len(seen["train"])==64
    assert seen["train"]==part_seen["train"]==reseen["train"]
    assert seen["selection"]==reseen["selection"]
    assert full["model_id"]==resumed["model_id"]
    a,b=(art.load_artifact(tmp_path/x/"model.rmf") for x in ("full","part"))
    assert all(np.array_equal(a.tensors[k],b.tensors[k]) for k in a.tensors)

def test_anchor_budget_refuses_unsupported_configurations():
    with pytest.raises(ConfigError,match="anchor_max_rows"):
        load_config(overrides=["label.span_slack_seconds=0","train.anchor_max_rows=64","train.anchor_phase=rotate","train.row_stride=2"])
    with pytest.raises(ConfigError,match="anchor_max_rows"):
        load_config(overrides=["label.span_slack_seconds=0","train.anchor_max_rows=-1"])

def test_temporal_support_distinguishes_concentrated_correlated_samples():
    a=trainer.AnchorArray.from_items([("a",i,0) for i in range(20)])
    b=trainer.AnchorArray.from_items([("a",i,i*DAY_NS) for i in range(20)])
    x,y=trainer.anchor_time_support(a),trainer.anchor_time_support(b)
    assert x["anchors"]==y["anchors"]==20
    assert x["effective_issue_days"]==1 and y["effective_issue_days"]==pytest.approx(20)
    assert x["largest_day_share"]==1 and y["largest_day_share"]==pytest.approx(.05)


@pytest.mark.parametrize("cap", [1, 3, 8, 19, 40, 0])
def test_day_balanced_budget_exact_and_deterministic(cap):
    items = [("a", i, day * DAY_NS + i) for day, n in enumerate([30, 1, 2, 5, 6, 4, 8, 3])
             for i in range(n)]
    a = trainer.AnchorArray.from_items(items)
    got = trainer.thin_items_day_balanced(items, cap)
    assert got == trainer.thin_items_day_balanced(a, cap).tolist()
    assert len(got) == (len(items) if cap == 0 else cap)
    assert len(set(got)) == len(got)
    assert got == [x for x in items if x in set(got)]
    assert set(got) == set(trainer.thin_items_day_balanced(items[::-1], cap))
    if cap > 0:
        assert len({x[2] // DAY_NS for x in got}) == min(cap, 8)
    if cap == 3:
        assert [x[2] // DAY_NS for x in got] == [1, 4, 6]


def test_day_balanced_config_is_opt_in_and_explicit_replay_unchanged(v2_store,tmp_path):
    store,_=v2_store
    cfg=_train_cfg(epochs=2,mode="self")
    neutral=copy.deepcopy(cfg);neutral["train"]["anchor_cap_mode"]="hash"
    assert C.config_hash(cfg)==C.config_hash(neutral)
    assert trainer.artifact_train_section(cfg["train"])==trainer.artifact_train_section(neutral["train"])
    run=trainer.prepare_run(cfg,tmp_path/"base",device="cpu",weights=WEIGHTS,store=store)
    trainer.prepare_fit(run)
    balanced=copy.deepcopy(cfg);balanced["train"].update(anchor_max_rows=32,anchor_cap_mode="day_balanced")
    assert C.config_hash(balanced)!=C.config_hash(neutral)
    r=trainer.prepare_run(balanced,tmp_path/"balanced",device="cpu",weights=WEIGHTS,store=store)
    trainer.prepare_fit(r)
    assert r.train_items.tolist()==trainer.thin_items_day_balanced(run.train_items,32).tolist()
    assert r.sel_items.tolist()==run.sel_items.tolist()
    assert r.anchors_extra["train_anchor_cap_mode"]=="day_balanced"
    r=trainer.prepare_run(balanced,tmp_path/"explicit",device="cpu",weights=WEIGHTS,store=store)
    trainer.prepare_fit(r,train_items=run.train_items.tolist())
    assert r.train_items.tolist()==run.train_items.tolist()
    assert "train_anchor_cap_mode" not in r.anchors_extra


def test_day_balanced_config_rejects_no_cap():
    with pytest.raises(ConfigError,match="anchor_cap_mode"):
        load_config(overrides=["label.span_slack_seconds=0","train.anchor_cap_mode=day_balanced"])


def test_day_balanced_resume_matches_uninterrupted(v2_store,tmp_path):
    store,_=v2_store
    cfg=_train_cfg(epochs=2,mode="self")
    cfg["train"].update(anchor_max_rows=64,anchor_cap_mode="day_balanced")
    full,seen=_collect(store,cfg,tmp_path/"full")
    part,part_seen=_collect(store,cfg,tmp_path/"part",hooks={"stop_after_epoch":1})
    assert part["interrupted"]
    resumed,reseen=_collect(store,cfg,tmp_path/"part",resume=True)
    assert seen["train"]==part_seen["train"]==reseen["train"]
    assert seen["selection"]==reseen["selection"]
    assert full["model_id"]==resumed["model_id"]
    a,b=(art.load_artifact(tmp_path/x/"model.rmf") for x in ("full","part"))
    assert all(np.array_equal(a.tensors[k],b.tensors[k]) for k in a.tensors)

@pytest.mark.parametrize("n,cap", [(20,5),(23,5),(7,10),(7,7),(1,1)])
def test_epoch_disjoint_exact_budget_and_full_coverage(n,cap):
    items=[("a",i,i*DAY_NS) for i in range(n)]
    a=trainer.AnchorArray.from_items(items)
    k=min(n,cap)
    got=[trainer.thin_items_epoch_disjoint(a,cap,e).tolist() for e in range((n+k-1)//k)]
    assert got[0]==trainer.thin_items(items,cap)
    assert all(len(g)==k and len(set(g))==k for g in got)
    assert len(set().union(*map(set,got)))==n
    assert all(set(got[i]).isdisjoint(got[j]) for i in range(n//k) for j in range(i))
    assert all(g==trainer.thin_items_epoch_disjoint(items,cap,e) for e,g in enumerate(got))
    for e,g in enumerate(got):
        assert set(g)==set(trainer.thin_items_epoch_disjoint(items[::-1],cap,e))


def test_epoch_disjoint_same_steps_and_resume(v2_store,tmp_path):
    store,_=v2_store
    cfg=_train_cfg(epochs=3,mode="self")
    cfg["train"].update(anchor_max_rows=32,anchor_cap_mode="epoch_disjoint")
    full,seen=_collect(store,cfg,tmp_path/"full")
    part,part_seen=_collect(store,cfg,tmp_path/"part",hooks={"stop_after_epoch":1})
    assert part["interrupted"]
    resumed,reseen=_collect(store,cfg,tmp_path/"part",resume=True)
    assert len(seen["epochs"])==3
    assert all(len(g)==32 for g in seen["epochs"].values())
    assert set(seen["epochs"][0]).isdisjoint(seen["epochs"][1])
    assert seen["epochs"]=={**part_seen["epochs"],**reseen["epochs"]}
    assert seen["selection"]==reseen["selection"]
    assert full["anchors"]["train_anchor_pool_time_support"]["anchors"]>=64
    assert full["model_id"]==resumed["model_id"]
    a,b=(art.load_artifact(tmp_path/x/"model.rmf") for x in ("full","part"))
    assert all(np.array_equal(a.tensors[k],b.tensors[k]) for k in a.tensors)


def test_epoch_disjoint_explicit_replay_is_not_rotated(v2_store,tmp_path):
    store,_=v2_store
    cfg=_train_cfg(epochs=2,mode="self")
    base=trainer.prepare_run(cfg,tmp_path/"base",device="cpu",weights=WEIGHTS,store=store)
    trainer.prepare_fit(base)
    explicit=base.train_items.tolist()[:64]
    cfg["train"].update(anchor_max_rows=32,anchor_cap_mode="epoch_disjoint")
    _,seen=_collect(store,cfg,tmp_path/"explicit",train_items=explicit)
    assert all(g==explicit for g in seen["epochs"].values())

@pytest.mark.parametrize("temporal_batches", [False, True])
def test_epoch_disjoint_resume_mid_second_epoch(v2_store,tmp_path,temporal_batches):
    store,_=v2_store
    cfg=_train_cfg(epochs=3,mode="self")
    cfg["train"].update(anchor_max_rows=64,anchor_cap_mode="epoch_disjoint",ckpt_every_steps=1,
                        temporal_batches=temporal_batches)
    full,seen=_collect(store,cfg,tmp_path/"full")
    steps=full["history"][0]["steps"]
    assert steps>1
    class Crash(Exception):
        pass
    def crash(step):
        if step==steps+1:
            raise Crash()
    with pytest.raises(Crash):
        _collect(store,cfg,tmp_path/"crash",hooks={"step_end":crash})
    ck=trainer.load_checkpoint_file(tmp_path/"crash"/"last.pt")
    assert ck["state"]["epoch"]==1
    assert ck["state"]["mid"]["step_in_epoch"]==1
    resumed,reseen=_collect(store,cfg,tmp_path/"crash",resume=True)
    assert reseen["epochs"][1]==seen["epochs"][1]
    assert full["model_id"]==resumed["model_id"]
    a,b=(art.load_artifact(tmp_path/x/"model.rmf") for x in ("full","crash"))
    assert all(np.array_equal(a.tensors[k],b.tensors[k]) for k in a.tensors)


def test_rotating_budget_preserves_cohorts_and_rotates_distinct_times():
    rows = [("s" + str(s), t, t * DAY_NS) for s in range(3) for t in range(100)]
    items = trainer.AnchorArray.from_items(rows)
    phases = [trainer._cohort_rotation(items, 30, 4, e) for e in range(4)]
    assert [len(p) for p in phases] == [30] * 4
    assert all(len(np.unique(p.asof)) == 10 for p in phases)
    assert len(np.unique(np.concatenate([p.asof for p in phases]))) == 40
    assert trainer._cohort_rotation(items, 30, 4, 5).tolist() == phases[1].tolist()

    # Sparse cohorts with variable population retain the fixed budget and order.
    sparse = [row for row in rows if row[0] == "s0" or row[1] % (2 if row[0] == "s1" else 3) == 0]
    items = trainer.AnchorArray.from_items(sparse)
    for epoch in range(4):
        out = trainer._cohort_rotation(items, 49, 4, epoch).tolist()
        assert len(out) == len(set(out)) == 49
        assert out == [row for row in sparse if row in set(out)]


@pytest.mark.parametrize("phases", [8, 24, 120])
def test_rotating_budget_visits_each_cohort_in_a_full_cycle(phases):
    times = 10 * phases
    items = trainer.AnchorArray.from_items(
        [(sid, t, t * DAY_NS) for t in range(times) for sid in ("a", "b")]
    )
    choices = [trainer._cohort_rotation(items, 20, phases, phase) for phase in range(phases)]
    assert all(len(choice) == 20 for choice in choices)
    assert len(np.unique(np.concatenate([choice.asof for choice in choices]))) == times
    assert trainer._cohort_rotation(items, 20, phases, phases).tolist() == choices[0].tolist()


def test_rotating_budget_checks_actual_stream_on_time_sorted_rows():
    def stream(sid, days):
        closes = np.asarray(days, dtype=np.int64) * DAY_NS
        return SimpleNamespace(sid=sid, close_time=closes, available=closes, logc=np.arange(len(days)),
                               obs=np.ones(len(days), dtype=bool), bar_seconds=86400)

    streams = {"a": stream("a", range(9)), "b": stream("b", [0, 1, 3, 4, 5, 7, 8])}
    panel = PanelSpec("staggered", list(streams), list(streams), 86400.)
    prep = SimpleNamespace(streams=streams)
    dcfg = SimpleNamespace(delays=(0,), horizon_max=2, eval_dh=((0, 2),), event_anchor_max=1)
    run = SimpleNamespace(prep=prep, panel=panel, dcfg=dcfg, lcfg=LabelConfig(1., 0.),
                          train_start=0, train_end=8 * DAY_NS, policy={"dedupe": False}, cohort_anchor_version=1)
    pool = trainer.anchor_arrays(prep, panel, run.train_start, run.train_end, dcfg, stride=1, mode="target_close")
    assert np.any(pool.sidx[1:] < pool.sidx[:-1])
    expected = [row for row in pool
                if label(streams[row[0]], row[1], 0, 2, run.lcfg, exit_before_ns=run.train_end)[1]]
    assert trainer._mature_cohort_anchors(run).tolist() == expected


def test_rotating_budget_requires_short_grid_label_after_gap():
    closes = np.array([0, 1, 3, 4, 5, 6, 7, 8, 9]) * DAY_NS
    stream = SimpleNamespace(sid="a", close_time=closes, available=closes, logc=np.arange(len(closes)),
                             obs=np.ones(len(closes), dtype=bool), bar_seconds=86400)
    dcfg = SimpleNamespace(delays=(0, 1), horizon_min=1, horizon_max=3,
                           eval_dh=((0, 1), (1, 1), (1, 3)), event_anchor_max=1)
    run = SimpleNamespace(prep=SimpleNamespace(streams={"a": stream}),
                          panel=PanelSpec("gap", ["a"], ["a"], 86400.), dcfg=dcfg, lcfg=LabelConfig(1.5, 0.),
                          train_start=0, train_end=9 * DAY_NS, policy={"dedupe": False}, cohort_anchor_version=2)
    assert label(stream, 1, 1, 3, run.lcfg, exit_before_ns=run.train_end)[1]
    assert not label(stream, 1, 0, 1, run.lcfg, exit_before_ns=run.train_end)[1]
    assert [k for _, k, _ in trainer._mature_cohort_anchors(run)] == [0, 2, 3]


def test_rotating_budget_purges_latest_label_and_resumes_exactly(v2_store, tmp_path):
    store, _ = v2_store
    cfg = _train_cfg(epochs=3, mode="self", train__anchor_phase="rotate_sync",
                     train__row_stride=3, train__anchor_max_rows=36, train__patience=4)
    opts = dict(device="cpu", weights=WEIGHTS, store=store)
    run = trainer.prepare_fit(trainer.prepare_run(cfg, tmp_path / "probe", **opts))
    phases = [trainer._train_items_for(run, i).tolist() for i in range(3)]
    dh = max(max(run.dcfg.delays) + run.dcfg.horizon_max, max(d + h for d, h in run.dcfg.eval_dh))
    assert len(set(map(tuple, phases))) > 1
    assert all(len(items) == 36 for items in phases)
    assert all(run.prep.streams[s].available[k + dh] < run.train_end for phase in phases for s, k, _ in phase)
    assert run.cohort_anchors is None

    fixed = copy.deepcopy(cfg)
    fixed["train"]["anchor_phase"] = "fixed"
    baseline = trainer.prepare_fit(trainer.prepare_run(fixed, tmp_path / "fixed", **opts))
    assert run.sel_items.tolist() == baseline.sel_items.tolist()

    full, seen = _collect(store, cfg, tmp_path / "full")
    partial, _ = _collect(store, cfg, tmp_path / "part", hooks={"stop_after_epoch": 1})
    assert partial["interrupted"]
    checkpoint = trainer.load_checkpoint_file(tmp_path / "part" / "last.pt")
    assert checkpoint["cohort_anchor_version"] == trainer.COHORT_ANCHOR_VERSION
    resumed, again = _collect(store, cfg, tmp_path / "part", resume=True)
    assert seen["epochs"][1] == again["epochs"][1]
    assert full["model_id"] == resumed["model_id"]
    assert full["anchors"]["train_anchor_budget_unit"] == "mature_same_asof_cohorts"
    a, b = (art.load_artifact(tmp_path / name / "model.rmf") for name in ("full", "part"))
    assert all(np.array_equal(a.tensors[k], b.tensors[k]) for k in a.tensors)


@pytest.mark.parametrize("old_version", [0, 1])
def test_rotating_budget_resumes_legacy_checkpoint(v2_store, tmp_path, monkeypatch, old_version):
    store, _ = v2_store
    cfg = _train_cfg(epochs=2, mode="self", train__anchor_phase="rotate_sync",
                     train__row_stride=3, train__anchor_max_rows=36)
    with monkeypatch.context() as old:
        old.setattr(trainer, "COHORT_ANCHOR_VERSION", old_version)
        full, seen = _collect(store, cfg, tmp_path / "full")
        interrupted, _ = _collect(store, cfg, tmp_path / "part", hooks={"stop_after_epoch": 1})
    assert interrupted["interrupted"]
    checkpoint = trainer.load_checkpoint_file(tmp_path / "part" / "last.pt")
    assert checkpoint.get("cohort_anchor_version", 0) == old_version
    resumed, again = _collect(store, cfg, tmp_path / "part", resume=True)
    assert resumed["anchors"]["train_anchor_version"] == old_version
    assert again["epochs"][1] == seen["epochs"][1]
    assert resumed["model_id"] == full["model_id"]


def test_resume_rejects_changed_selection_weights_with_the_same_version(v2_store, tmp_path):
    store, _ = v2_store
    cfg = _train_cfg(epochs=2, mode="self")
    out = tmp_path / "part"
    partial, _ = _collect(store, cfg, out, hooks={"stop_after_epoch": 1})
    assert partial["interrupted"]
    ckpt = out / "last.pt"
    before = ckpt.read_bytes()
    table = dict(WEIGHTS.table)
    table[next(iter(table))] *= 3.
    changed = ProtocolWeights(table, version=WEIGHTS.version)
    with pytest.raises(trainer.CheckpointError, match="selection weights changed"):
        trainer.train(cfg, out, device="cpu", store=store, weights=changed, resume=True)
    assert ckpt.read_bytes() == before
    resumed, _ = _collect(store, cfg, out, resume=True)
    assert resumed["epochs_run"] == 2


@pytest.mark.parametrize("mode", ["day_balanced", "epoch_disjoint"])
def test_capped_rotate_sync_refuses_other_cap_modes(mode):
    with pytest.raises(ConfigError, match="anchor_cap_mode"):
        load_config(overrides=["label.span_slack_seconds=0", "train.anchor_max_rows=36",
                               "train.anchor_phase=rotate_sync", "train.row_stride=3",
                               f"train.anchor_cap_mode={mode}"])


def test_uncapped_temporal_learning_is_reported_and_does_not_change_anchors(v2_store,tmp_path):
    store,_=v2_store
    cfg=_train_cfg(epochs=1,mode="self")
    rep,seen=_collect(store,cfg,tmp_path/"uncapped")
    a=rep["anchors"];v=a["temporal_learning"]
    assert a["train_time_support"]==v["first_epoch"]
    assert a["train_time_support"]["anchors"]==len(seen["train"])
    assert a["selection_time_support"]["anchors"]==len(seen["selection"])
    assert v["planned_first_epoch_steps"]==rep["history"][0]["steps"]
    assert v["fixed_anchor_pool_repeated"] and v["anchor_cap"]==0
    assert v["effective_train_stride"]==(cfg["train"].get("row_stride",0) or cfg["data"]["row_stride"])
    assert "temporal_learning" not in art.load_artifact(tmp_path/"uncapped"/"model.rmf").configs["train"]


def test_temporal_support_detects_wide_synchronized_daily_panel():
    data = SimpleNamespace(delays=(0, 1), horizon_max=21, eval_dh=((1, 21),), batch=16, row_stride=10)
    policy = dict(phase="rotate_sync", cap=0, stride=6)

    def diagnostics(days, streams, seconds=86400.):
        a = trainer.AnchorArray.from_items([(f"s{j}", i, i * 6 * DAY_NS)
                                            for i in range(days) for j in range(streams)])
        return trainer.temporal_learning_diagnostics(a, data, seconds, policy)

    info = diagnostics(5, 377)
    assert not info["issue_span_shorter_than_label_span"]
    assert info["concentrated_daily_issues"]
    assert info["planned_first_epoch_steps"] == 118
    assert not diagnostics(5, 377, 3600.)["concentrated_daily_issues"]
    assert not diagnostics(5, 1)["concentrated_daily_issues"]
    assert not diagnostics(22, 32)["concentrated_daily_issues"]


def test_sparse_day_backoff_keeps_first_pass_and_old_hash():
    cfg = _train_cfg(train__lr_schedule="exposure_cosine", train__exposure_warmup_guard=True)
    old = copy.deepcopy(cfg)
    old["train"].pop("sparse_day_backoff", None)
    off = copy.deepcopy(old)
    off["train"]["sparse_day_backoff"] = False
    assert C.config_hash(old) == C.config_hash(off)
    cfg["train"]["sparse_day_backoff"] = True
    assert C.config_hash(cfg) != C.config_hash(old)
    timing = dict(concentrated_daily_issues=True, first_epoch=dict(unique_issue_days=5),
                  anchor_cap=0, anchor_phase="rotate_sync")

    def schedule(c, t, steps=118):
        return trainer._effective_schedule(c["train"], 100, steps, temporal=t)
    assert schedule(old, timing) == schedule(off, timing) == "cosine"
    assert schedule(cfg, timing) == "exposure_cosine"
    for other in (None, dict(timing, concentrated_daily_issues=False), dict(timing, anchor_cap=50),
                  dict(timing, anchor_phase="rotate"), dict(timing, first_epoch=dict(unique_issue_days=118))):
        assert schedule(cfg, other) == "cosine"
    assert schedule(cfg, timing, 100) == "cosine"
    assert schedule(cfg, timing, 201) == "exposure_cosine"

    def lr(c):
        return trainer._lr_lambda(100, 1888, schedule(c, timing), epoch_steps=118)
    a, b = lr(old), lr(cfg)
    assert all(a(i) == b(i) for i in range(118))
    assert b(236) == pytest.approx(.25 * a(236))


def test_sparse_day_resume_and_first_pass(v2_store, tmp_path):  # noqa: F811 - pytest fixture
    store, _ = v2_store
    cfg = _train_cfg(epochs=3, data__batch=2, data__horizon_max=21, train__dedupe_bars=True,
                     train__row_stride=24, train__anchor_phase="rotate_sync", train__warmup_steps=15,
                     train__lr_schedule="exposure_cosine", train__exposure_warmup_guard=True,
                     train__sparse_day_backoff=True)
    full, _ = _collect(store, cfg, tmp_path / "full")
    assert full["lr_budget"]["effective_schedule"] == "exposure_cosine"
    assert full["anchors"]["temporal_learning"]["concentrated_daily_issues"]
    off = copy.deepcopy(cfg)
    off["train"]["sparse_day_backoff"] = False
    base, _ = _collect(store, off, tmp_path / "base")
    assert base["lr_budget"]["effective_schedule"] == "cosine"
    for metric in ("train_loss", "selection_score"):
        assert base["history"][0][metric] == full["history"][0][metric]
    _collect(store, cfg, tmp_path / "resume", hooks={"stop_after_epoch": 1})
    resumed, _ = _collect(store, cfg, tmp_path / "resume", resume=True)
    assert resumed["model_id"] == full["model_id"]
    assert [e["train_loss"] for e in full["history"]] == [e["train_loss"] for e in resumed["history"]]


def test_temporal_learning_exposes_overlap_and_effective_stride():
    d=SimpleNamespace(delays=(0,1),horizon_max=21,eval_dh=((1,21),),batch=16,row_stride=10)
    p={"phase":"fixed","cap":0,"cap_mode":"hash","stride":1}
    a=trainer.AnchorArray.from_items([(f"s{s}",i,i*DAY_NS) for i in range(15) for s in range(16)])
    v=trainer.temporal_learning_diagnostics(a,d,86400.,p)
    assert v["first_epoch"]["unique_issue_days"]==15
    assert v["first_epoch_issue_span_seconds"]==14*86400
    assert v["longest_nominal_label_span_bars"]==22
    assert v["issue_span_shorter_than_label_span"]
    assert v["planned_first_epoch_steps"]==15 and v["planned_steps_per_issue_day"]==1.
    assert v["effective_train_stride"]==1 and v["data_row_stride"]==10
    q=trainer.temporal_learning_diagnostics(a,d,86400.,dict(p,cap=64,cap_mode="epoch_disjoint"))
    assert not q["fixed_anchor_pool_repeated"]

    for mode, phase, cap in (("epoch_disjoint", "fixed", 0),
                             ("epoch_disjoint", "fixed", 240),
                             ("hash", "rotate_sync", 240)):
        q=trainer.temporal_learning_diagnostics(
            a,d,86400.,dict(p,cap=cap,phase=phase,cap_mode=mode),source_pool_rows=240)
        assert q["fixed_anchor_pool_repeated"]
