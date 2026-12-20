"""Training options: the trainer's structure and its default-off options.

Synthetic panels only; CPU; tiny family D networks in the release shape (self mode, pooled head, explicit scale skip, L32).

Under test: (1) the defaults match the reference scores within FP32 roundoff and the optional keys are hash-neutral and absent
from a default artifact; (2) resume is bit-equal at an epoch end, inside an epoch (step
checkpoint, after a simulated crash, from either generation of ``last.pt``) and at the A -> B stage boundary; (3) the stage
guarantees; (4) parameter groups and the anchor gradient; (5) dense selection against ``scripts/dense_diagnostic.py``, the
row cap and ``selection_weights="ema"``; (6) anchors held as arrays give the same anchors and bit-identical batches.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rmf import artifact as art
from rmf import config as C
from rmf import dist as D
from rmf import trainer
from rmf.bars import validate_bars
from rmf.calibration import ProtocolWeights
from rmf.config import iso_to_ns, load_config
from rmf.features import SLOT_KEY, FeatureConfig, prepare
from rmf.ids import MetaTable
from rmf.labels import LabelConfig
from rmf.models.net import Net
from rmf.models.scale_branch import last_bar_features
from rmf.sampler import DataConfig, anchors, anchors_for, build_batch, eval_queries
from rmf.store import Store
from rmf.synthetic import make_async_bars

DAY = 86400.0
HOUR = 3600.0
PANEL = "P-TRAIN"
WEIGHTS = ProtocolWeights({(PANEL, 0, 1): 1.0, (PANEL, 0, 3): 1.0, (PANEL, 1, 1): 1.0})
SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-09-01T00:00:00+00:00",
         "validation_start": "2015-09-01T00:00:00+00:00", "validation_end": "2015-11-15T00:00:00+00:00"}
H_SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-03-01T00:00:00+00:00",
           "validation_start": "2015-03-01T00:00:00+00:00", "validation_end": "2015-03-25T00:00:00+00:00"}
TRAIN_OPTIONS = {"selection_stride": 0, "selection_max_rows": 0, "selection_weights": "best_of", "ckpt_every_steps": 0,
             "param_groups": "single", "anchor_l2": 0.0, "stage_a_epochs": 0, "stage_a_lr": 0.0, "selection_rows_scale": "fixed"}
UPDATE_OPTIONS = {"gate": "strict", "gate_se_mult": 2.0, "forget_tol_se": 2.0, "gate_block_days": 0, "trainable": "all",
              "anchor_l2": 0.0}

# Values from the reference CPU release. Masked-mixture scoring fixes can change
# floating-point reductions and tensor hashes. Exact comparisons still apply
# between equivalent workflows using the same version of the code.
# Reference implementation with the P-TRAIN fixture name, which is part of the hash.
GOLDEN_CONFIG_HASH = "aac818af212d31b5530ba0abf8cbc22eb3694611848354c9087e9d7a259dcfda"
GOLDEN_HISTORY = [[2.2291204014762505, 0.574811164351754, 0.5768436813065141, 0.574811164351754],
                  [2.2346374286672486, 0.5699152214268146, 0.5699152214268146, 0.5699986041070967]]      # [[train_loss, selection_score, selection_score_raw, selection_score_ema], ...]
GOLDEN_RAW_SCORE = 0.5699152214268146


def release_cfg(path="<memory>", *, epochs=2, bar_seconds=DAY, split=None, **extra):
    """The release shape (R0) at test size: family D, self mode, pooled unit-variance head, explicit
    horizon-smooth scale skip over the last bar and the query scalars, L32, EMA, all-bar de-duplicated training."""
    exp = {
        "schema_version": "rmf-config/v1",
        "data": {"lookback": 16, "context_lookback": 16, "pair_window": 32, "min_observed": 8, "horizon_max": 3,
                 "eval_dh": [[0, 1], [0, 3], [1, 1]], "batch": 32, "horizons_per_step": 2, "delays": [0, 1], "row_stride": 4},
        "feature": {"vol_estimator": "yang_zhang", "extra_scale_features": True, "calendar_har": True},
        "net": {"family": "D", "mode": "self", "d_model": 16, "heads": 2, "layers": 2, "r_latent": 4, "mixture_k": 4,
                "head_shape": "pooled", "loc_mode": "structured", "head_scale": "unit", "drift_mode": "zero",
                "scale_skip": "termstruct_q", "shape_state": True, "dropout": 0.0},
        "train": {"max_epochs": epochs, "patience": 5, "warmup_steps": 5, "seed": 11, "deterministic": True, "lr": 3e-3,
                  "row_stride": 1, "dedupe_bars": True, "ema_decay": 0.9},
        "label": {"span_slack_seconds": 0.0},
        "device": {"name": "cpu"},
        "panels": [{"name": PANEL, "path": str(path), "bar_seconds": bar_seconds}],
        "split": split or SPLIT,
    }
    for k, v in extra.items():
        sec, key = k.split("__")
        exp.setdefault(sec, {})[key] = v
    return load_config(exp, command="train")


def daily_store() -> Store:
    bars, inst = make_async_bars(4, 340, DAY, 7)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    return Store.build(bars, MetaTable.from_dict(inst), name="training")


@pytest.fixture(scope="module")
def store():
    return daily_store()


@pytest.fixture(scope="module")
def store_dir(store, tmp_path_factory):
    d = tmp_path_factory.mktemp("training_store") / "store"
    store.save(d)
    return d


@pytest.fixture(scope="module")
def hourly_store():
    """Three hourly streams with an intraday volatility pattern (the store of ``test_slot_season``): slot_w exists."""
    import pandas as pd

    from test_slot_season import NAMES, _frame, _store

    rng = np.random.default_rng(29)
    return _store(pd.concat([_frame(n, i, HOUR, 100 * 24, rng) for i, n in enumerate(NAMES)], ignore_index=True), "h1")


def _run(cfg, out, store, **kw):
    return trainer.train(copy.deepcopy(cfg), out, device="cpu", weights=WEIGHTS, store=store, **kw)


def _tensors_equal(a: art.Artifact, b: art.Artifact) -> bool:
    return set(a.tensors) == set(b.tensors) and all(np.array_equal(a.tensors[k], b.tensors[k]) for k in a.tensors)


def _same_run(rep_a, dir_a, rep_b, dir_b) -> None:
    """Two finished runs are the same training: model id, every tensor, the whole history (wall time aside)."""
    a, b = art.load_artifact(dir_a / "model.rmf"), art.load_artifact(dir_b / "model.rmf")
    assert a.model_id == b.model_id == rep_a["model_id"] == rep_b["model_id"]
    assert _tensors_equal(a, b)
    strip = lambda h: [{k: v for k, v in e.items() if k != "wall_s"} for e in h]      # noqa: E731
    assert strip(rep_a["history"]) == strip(rep_b["history"])
    assert rep_a["best_epoch"] == rep_b["best_epoch"] and rep_a["selection"] == rep_b["selection"]
    assert a.calibration == b.calibration


def _net_of(cfg, store):
    """``(net, prep, panel, dcfg, lcfg)`` of a config on a store: the trainer's own construction, untrained."""
    run = trainer.prepare_run(cfg, "unused", device="cpu", weights=WEIGHTS, store=store)
    trainer.prepare_fit(run)
    return run


def _batch(run, items, with_labels=True):
    d_q, h_q = eval_queries(run.dcfg)
    b = build_batch(run.prep, items, run.panel, d_q, h_q, run.dcfg, exit_before_ns=run.sel_end, augment=False,
                    placebo=False, with_labels=with_labels, label_cfg=run.lcfg, need=run.net.batch_need())
    return trainer.batch_to_torch(b, "cpu")


# ================================================================================================ 1. defaults
def test_keys_default_to_the_earlier_trainer_and_are_hash_neutral():
    cfg = load_config(overrides=["label.span_slack_seconds=0"])
    for key, default in TRAIN_OPTIONS.items():
        assert cfg["train"][key] == default == C.HASH_NEUTRAL_DEFAULTS[f"train.{key}"]      # defaults.json holds the default
        assert trainer.OPTIONAL_TRAIN_ARTIFACT_DEFAULTS[key] == default
    for key, default in UPDATE_OPTIONS.items():
        assert cfg["update"][key] == default == C.HASH_NEUTRAL_DEFAULTS[f"update.{key}"]
    assert C.SCHEMA["train.selection_weights"].enum == ["best_of", "ema"]
    assert C.SCHEMA["train.param_groups"].enum == ["single", "structured"]
    # ("se_bound" = the one-sided forgetting bound; test_update_bound_gate.py; the default stays strict)
    assert C.SCHEMA["update.gate"].enum == ["strict", "se", "se_bound"] and C.SCHEMA["update.trainable"].enum == ["all", "core"]
    # a config written before the keys existed hashes like one holding the explicit defaults
    stripped = copy.deepcopy(cfg)
    for key in TRAIN_OPTIONS:
        del stripped["train"][key]
    for key in UPDATE_OPTIONS:
        del stripped["update"][key]
    assert C.config_hash(cfg) == C.config_hash(stripped)
    # every non-default value enters the hash
    base = ["label.span_slack_seconds=0"]
    for on in ("train.selection_stride=1", "train.selection_max_rows=100", "train.selection_weights=ema",
               "train.ckpt_every_steps=50", "train.param_groups=structured", "train.anchor_l2=0.01",
               "train.stage_a_epochs=2", "train.stage_a_lr=0.01", "update.gate=se", "update.gate_se_mult=1.0",
               "update.forget_tol_se=1.0", "update.gate_block_days=5", "update.trainable=core", "update.anchor_l2=0.01"):
        assert C.config_hash(load_config(overrides=base + [on])) != C.config_hash(cfg), on
    for bad in ("train.selection_weights=raw", "train.param_groups=two", "train.selection_stride=-1",
                "train.anchor_l2=-1", "update.gate=t", "update.trainable=mlp", "train.ckpt_every_steps=-5"):
        with pytest.raises(C.ConfigError):
            load_config(overrides=base + [bad])
    # the artifact's train section leaves the keys out at their default and keeps them otherwise
    sec = trainer.artifact_train_section(cfg["train"])
    assert not (set(TRAIN_OPTIONS) & set(sec)) and sec == trainer.artifact_train_section(stripped["train"])
    on = load_config(overrides=base + ["train.selection_stride=1", "train.anchor_l2=0.5"])
    assert trainer.artifact_train_section(on["train"])["selection_stride"] == 1
    assert trainer.artifact_train_section(on["train"])["anchor_l2"] == 0.5
    assert trainer.training_options({}) == TRAIN_OPTIONS                     # a train section without the keys reads as the defaults


@pytest.fixture(scope="module")
def default_run(store, tmp_path_factory):
    out = tmp_path_factory.mktemp("training_default") / "r"
    seen = {}
    rep = _run(release_cfg(), out, store, hooks={"anchors": lambda kind, items: seen.__setitem__(kind, list(items))})
    return rep, out, seen


def test_pre_isolation_checkpoint_replays_the_legacy_scores(store, tmp_path):
    from test_release_identity import legacy_self_checkpoint_replay
    with legacy_self_checkpoint_replay():
        rep = _run(release_cfg(), tmp_path / "legacy", store)
    hist = [[e["train_loss"], e["selection_score"], e["selection_score_raw"], e["selection_score_ema"]] for e in rep["history"]]
    np.testing.assert_allclose(hist, GOLDEN_HISTORY, rtol=0.0, atol=1e-7)
    assert rep["selection"]["raw_score"] == pytest.approx(GOLDEN_RAW_SCORE, rel=0.0, abs=1e-7)


def test_default_training_is_peer_invariant_and_hash_neutral(default_run, store, tmp_path):
    rep, out, _ = default_run
    assert rep["config_hash"] == GOLDEN_CONFIG_HASH
    assert rep["model_id"] == art.load_artifact(out / "model.rmf").model_id
    own_only = release_cfg()
    own_only["panels"][0]["context_streams"] = []
    own = _run(own_only, tmp_path / "own", store)
    for key in ("train_loss", "selection_score", "selection_score_raw", "selection_score_ema"):
        assert [e[key] for e in own["history"]] == [e[key] for e in rep["history"]]
    # the report and the artifact omit optional settings at the defaults
    a = art.load_artifact(out / "model.rmf")
    assert not (set(TRAIN_OPTIONS) & set(a.configs["train"]))
    for key in ("stages", "param_groups", "anchor", "trainable"):
        assert key not in rep
    assert "selection_stride" not in rep["anchors"] and all("stage" not in e for e in rep["history"])
    ck = torch.load(out / "last.pt", weights_only=True)
    assert "anchor" not in ck and "mid" not in ck["state"] and "stage" not in ck["state"]
    assert sorted(p.name for p in out.iterdir()) == ["best.pt", "config.json", "last.pt", "model.rmf", "training.json"]
    assert json.loads(ck["data_versions"])["train"] == rep["data_version"] and ck["torch_version"] == str(torch.__version__)
    # a config written before the keys existed (no optional key in its train section) is the same training
    old = release_cfg()
    for key in TRAIN_OPTIONS:
        del old["train"][key]
    del old["train"]["rel_gate_schedule"]
    rep2 = _run(old, tmp_path / "old", store)
    assert rep2["model_id"] == rep["model_id"] and rep2["config_hash"] == GOLDEN_CONFIG_HASH


def test_the_steps_of_a_training_are_the_public_train(default_run, store, tmp_path):
    """``train`` = prepare_run -> prepare_fit -> fit_loop -> finalize on one TrainRun (what ``rmf.update`` drives)."""
    rep, _, _ = default_run
    out = tmp_path / "steps"
    out.mkdir()
    run = trainer.prepare_run(release_cfg(), out, device="cpu", weights=WEIGHTS, store=store)
    assert not any(out.iterdir())                                   # the data step writes nothing
    trainer.prepare_fit(run)
    assert not any(out.iterdir())                                   # ... nor does the model step
    assert trainer.fit_loop(run) is None
    rep2 = trainer.finalize(run)
    assert rep2["model_id"] == rep["model_id"]
    assert set(rep2) == set(rep)                                    # the report format is the earlier one
    # the hook between the fit and the final step (rmf.update's gate): it sees the finished fit and can add to the report
    seen = {}

    def before_finalize(r):
        seen.update(best=r.state["best_epoch"], files=sorted(p.name for p in r.out.iterdir()))
        return {"report_extra": {"note": "x"}}

    rep3 = _run(release_cfg(), tmp_path / "hook", store, hooks={"before_finalize": before_finalize})
    assert rep3["model_id"] == rep["model_id"] and rep3["note"] == "x" and seen["best"] == rep["best_epoch"]
    assert seen["files"] == ["best.pt", "config.json", "last.pt"]   # nothing final was written before it ran
    with pytest.raises(trainer.TrainingError, match="warm-started"):   # only a warm-started run has something to keep
        _run(release_cfg(), tmp_path / "rej", store, hooks={"before_finalize": lambda r: {"reject": "no"}})
    with pytest.raises(trainer.TrainingError, match="neural"):
        trainer.prepare_run(load_config({**{k: v for k, v in release_cfg().items()}, "net": {"family": "A", "mode": "self"},
                                         "feature": {}}, command="train"), out, device="cpu", weights=WEIGHTS, store=store)


def test_non_default_keys_are_refused_where_they_would_be_ignored(store, tmp_path):
    a_cfg = load_config({"schema_version": "rmf-config/v1", "net": {"family": "A", "mode": "self"},
                         "data": {"lookback": 16, "context_lookback": 16, "pair_window": 32, "min_observed": 8,
                                  "horizon_max": 3, "eval_dh": [[0, 1], [1, 1]], "delays": [0, 1]},
                         "train": {"selection_stride": 1}, "label": {"span_slack_seconds": 0.0}, "device": {"name": "cpu"},
                         "panels": [{"name": PANEL, "path": "<memory>", "bar_seconds": DAY}], "split": SPLIT}, command="train")
    with pytest.raises(trainer.TrainingError, match="selection_stride"):          # family A: never ignored silently
        trainer.train(a_cfg, tmp_path / "a", device="cpu", weights=WEIGHTS, store=store)
    with pytest.raises(trainer.TrainingError, match="anchor"):                    # an anchor weight without an anchor
        _run(release_cfg(train__anchor_l2=0.1), tmp_path / "b", store)
    cond = release_cfg(net__head_shape="conditional", net__scale_skip="none", net__shape_state=False, net__drift_mode="free",
                       train__dedupe_bars=False)
    with pytest.raises(trainer.TrainingError, match="explicit core"):             # stage A needs an explicit core
        _run({**cond, "train": {**cond["train"], "stage_a_epochs": 1}}, tmp_path / "c", store)
    with pytest.raises(trainer.TrainingError, match="init_tensors"):              # a staged fit starts untrained
        run = _net_of(release_cfg(), store)
        _run(release_cfg(train__stage_a_epochs=1), tmp_path / "d", store,
             init_tensors={k: v.detach().numpy() for k, v in run.net.state_dict().items()})


# ================================================================================================ 2. resume
OPTIONS_ON = dict(train__param_groups="structured", train__selection_weights="ema", train__selection_stride=1,
                  train__selection_max_rows=150)


def test_resume_at_an_epoch_end_is_bit_equal_with_the_options_on(store, tmp_path):
    cfg = release_cfg(epochs=3, **OPTIONS_ON)
    full = _run(cfg, tmp_path / "full", store)
    part = _run(cfg, tmp_path / "part", store, hooks={"stop_after_epoch": 2})
    assert part["interrupted"] and part["epoch"] == 2 and not (tmp_path / "part" / "model.rmf").exists()
    res = _run(cfg, tmp_path / "part", store, resume=True)
    _same_run(full, tmp_path / "full", res, tmp_path / "part")
    assert not (tmp_path / "part" / trainer.LAST_PREV_FILE).exists()    # without step checkpoints: the single last.pt


@pytest.mark.parametrize("stage_a_epochs", [0, 1])
def test_resume_keeps_the_historical_adamw_groups(store, tmp_path, monkeypatch, stage_a_epochs):
    cfg = release_cfg(train__param_groups="single", train__decay_loc=True, train__loc_lr_mult=0.5,
                      net__loc_own=True, train__stage_a_epochs=stage_a_epochs)
    full_dir, part_dir = tmp_path / "legacy_full", tmp_path / "legacy_part"
    def old_single_group(net, mode, weight_decay, lr=None, loc_lr_mult=1.0, decay_loc=True, **kwargs):
        assert mode == "single" and decay_loc and loc_lr_mult == 0.5
        return [p for p in net.parameters() if p.requires_grad]

    with monkeypatch.context() as legacy:
        legacy.setattr(trainer, "optimizer_param_groups", old_single_group)
        full = _run(cfg, full_dir, store)
        part = _run(cfg, part_dir, store, hooks={"stop_after_epoch": stage_a_epochs + 1})
    assert part["interrupted"]
    saved = trainer.read_checkpoint(part_dir / "last.pt")
    assert len(saved["optimizer"]["param_groups"]) == 1 and saved["optimizer"]["state"]
    assert saved["state"].get("stage") == ("B" if stage_a_epochs else None)
    # A real historical checkpoint had no name manifest. Preserve the
    # historical-layout path rather than testing only newly written files.
    assert saved.pop("optimizer_parameter_names")
    torch.save(saved, part_dir / "last.pt")

    resumed = _run(cfg, part_dir, store, resume=True)
    _same_run(full, full_dir, resumed, part_dir)
    assert len(trainer.read_checkpoint(part_dir / "last.pt")["optimizer"]["param_groups"]) == 1

    modern_dir = tmp_path / "modern"
    modern = _run(cfg, modern_dir, store, hooks={"stop_after_epoch": stage_a_epochs + 1})
    assert modern["interrupted"]
    assert len(trainer.read_checkpoint(modern_dir / "last.pt")["optimizer"]["param_groups"]) == 2
    _run(cfg, modern_dir, store, resume=True)
    assert len(trainer.read_checkpoint(modern_dir / "last.pt")["optimizer"]["param_groups"]) == 2


class _Crash(RuntimeError):
    pass


def _crash_at(step):
    def hook(s):
        if s == step:
            raise _Crash(f"simulated crash after step {s}")
    return hook


def test_resume_inside_an_epoch_from_a_step_checkpoint_is_bit_equal(store, tmp_path):
    cfg = release_cfg(epochs=2, train__ckpt_every_steps=7)
    steps = []
    full = _run(cfg, tmp_path / "full", store, hooks={"step_end": steps.append})
    per_epoch = full["history"][0]["steps"]
    assert steps == list(range(1, 2 * per_epoch + 1)) and per_epoch > 20
    # a crash in the middle of the first epoch (between two step checkpoints) and one in the second epoch
    for name, crash in (("e1", 17), ("e2", per_epoch + 11)):
        out = tmp_path / name
        with pytest.raises(_Crash):
            _run(cfg, out, store, hooks={"step_end": _crash_at(crash)})
        ck = torch.load(out / "last.pt", weights_only=True)
        mid = ck["state"]["mid"]
        assert ck["state"]["step"] == (crash // 7) * 7 and ck["state"]["epoch"] == (0 if name == "e1" else 1)
        assert mid["step_in_epoch"] == ck["state"]["step"] - ck["state"]["epoch"] * per_epoch
        assert json.loads(mid["perm_rng"])["bit_generator"] == "PCG64" and ck["state"]["finished"] is False
        prev = torch.load(out / trainer.LAST_PREV_FILE, weights_only=True)      # the generation before it
        assert prev["state"]["step"] < ck["state"]["step"]
        assert not (out / "model.rmf").exists() and not (out / "training.json").exists()
        res = _run(cfg, out, store, resume=True)
        _same_run(full, tmp_path / "full", res, out)
    # a torn last.pt: the previous generation is read and the result is still the same
    out = tmp_path / "torn"
    with pytest.raises(_Crash):
        _run(cfg, out, store, hooks={"step_end": _crash_at(16)})
    step_last = torch.load(out / "last.pt", weights_only=True)["state"]["step"]
    bad_rng = trainer.read_checkpoint(out / "last.pt")
    del bad_rng["rng"]["cuda"]
    torch.save(bad_rng, out / "last.pt")
    assert trainer.load_last_checkpoint(out)["state"]["step"] == step_last - 7
    (out / "last.pt").write_bytes((out / "last.pt").read_bytes()[:200])
    assert trainer.load_last_checkpoint(out)["state"]["step"] == step_last - 7
    res = _run(cfg, out, store, resume=True)
    _same_run(full, tmp_path / "full", res, out)
    (tmp_path / "empty").mkdir()
    with pytest.raises(trainer.TrainingError, match="no readable checkpoint"):
        trainer.load_last_checkpoint(tmp_path / "empty")
    # writing step checkpoints draws no random number: the tensors are those of the run without them (another config
    # hash, hence another model id)
    plain = _run(release_cfg(epochs=2), tmp_path / "plain", store)
    a, b = art.load_artifact(tmp_path / "full" / "model.rmf"), art.load_artifact(tmp_path / "plain" / "model.rmf")
    assert _tensors_equal(a, b) and a.model_id != b.model_id
    assert b.model_id == plain["model_id"] and plain["config_hash"] == GOLDEN_CONFIG_HASH
    assert [e["selection_score"] for e in full["history"]] == [e["selection_score"] for e in plain["history"]]


STAGED = dict(train__stage_a_epochs=2, train__stage_a_lr=0.01, train__param_groups="structured", train__anchor_l2=0.01)


def test_sam_rejects_infinite_replay_before_optimizer_step(store, tmp_path, monkeypatch):
    import contextlib
    perturb, reduce_loss = trainer._sam_perturb, trainer.horizon_loss_mean
    perturbed = False

    @contextlib.contextmanager
    def second_pass(parameters, rho):
        nonlocal perturbed
        with perturb(parameters, rho):
            perturbed = True
            yield

    def inject(*args, **kwargs):
        loss = reduce_loss(*args, **kwargs)
        return loss + float("inf") if perturbed else loss  # finite derivatives

    monkeypatch.setattr(trainer, "_sam_perturb", second_pass)
    monkeypatch.setattr(trainer, "horizon_loss_mean", inject)
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *a, **kw: pytest.fail("invalid optimizer step"))
    with pytest.raises(trainer.TrainingLossError, match="non-finite SAM loss"):
        _run(release_cfg(epochs=1, train__sam_rho=.05), tmp_path / "sam", store)


def test_probe_grid_respects_decimal_boundaries_and_is_bounded_by_the_batches():
    assert trainer._probe_steps(10, .1) == set(range(1, 10))
    assert trainer._probe_steps(10, .1, legacy=True) == {1, 2, 4, 5, 7, 8, 9}
    assert trainer._probe_steps(5, .2) == {1, 2, 3, 4}
    assert trainer._probe_steps(10, .34) == {4, 7}
    assert trainer._probe_steps(10, 1e-13) == set(range(1, 10))
    assert trainer._probe_steps(10, 1.) == set()


def test_resume_rejects_invalid_scheduler_before_the_first_update(store, tmp_path):
    cfg = release_cfg(epochs=2)
    out = tmp_path / "resume"
    _run(cfg, out, store, hooks={"stop_after_epoch": 1})
    ck = trainer.read_checkpoint(out / "last.pt")
    original = ck["scheduler"]
    for bad in [[], {**original, "base_lrs": [float("nan")] * len(original["base_lrs"])},
                {**original, "_last_lr": []}, {**original, "last_epoch": -7},
                {**original, "direction_stage": (0, 0)},
                {**original, "base_lrs": [0.] * len(original["base_lrs"])}]:
        torch.save({**ck, "scheduler": bad}, out / "last.pt")
        with pytest.raises(trainer.CheckpointError, match="scheduler"):
            _run(cfg, out, store, resume=True)


def test_shortened_stage_a_keeps_the_whole_direction_window(store, tmp_path):
    cfg = release_cfg(epochs=2, **{**STAGED,"train__stage_a_epochs":6},
                      net__loc_own=True, train__patience=2, train__validation_min_delta=1.,
                      train__dir_stage_epochs=2, train__dir_stage_lr=.0002)
    full = _run(cfg, tmp_path/"full", store)
    b = [row for row in full["history"] if row["stage"] == "B"]
    assert len(b) == 2 and b[0]["epoch"] < 7
    assert all(row.get("dir_stage") for row in b)
    assert b[0]["dir_stage_start"]["lr"] == .0002 and "dir_stage_start" not in b[1]
    part = _run(cfg, tmp_path/"resume", store, hooks={"stop_after_epoch":b[0]["epoch"]})
    assert part["interrupted"]
    resumed = _run(cfg, tmp_path/"resume", store, resume=True)
    _same_run(full, tmp_path/"full", resumed, tmp_path/"resume")


def test_resume_at_the_stage_boundary_and_inside_each_stage_is_bit_equal(store, tmp_path):
    cfg = release_cfg(epochs=2, train__ckpt_every_steps=9, **STAGED)
    full = _run(cfg, tmp_path / "full", store)
    assert [e["stage"] for e in full["history"]] == ["A", "A", "B", "B"] and full["epochs_run"] == 4
    for name, hooks in (("boundary", {"stop_after_epoch": 2}),      # the last epoch of stage A
                        ("in_a", {"stop_after_epoch": 1}), ("in_b", {"stop_after_epoch": 3})):
        out = tmp_path / name
        part = _run(cfg, out, store, hooks=hooks)
        assert part["interrupted"] and part["epoch"] == hooks["stop_after_epoch"]
        ck = torch.load(out / "last.pt", weights_only=True)
        assert ck["state"]["stage"] == ("B" if name == "in_b" else "A") and ("anchor" in ck) == (name == "in_b")
        res = _run(cfg, out, store, resume=True)
        _same_run(full, tmp_path / "full", res, out)
        assert res["stages"] == full["stages"]
    # a crash inside stage B, between two step checkpoints
    per_epoch = full["history"][0]["steps"]
    out = tmp_path / "crash_b"
    with pytest.raises(_Crash):
        _run(cfg, out, store, hooks={"step_end": _crash_at(2 * per_epoch + 13)})
    ck = torch.load(out / "last.pt", weights_only=True)
    crash = 2 * per_epoch + 13                                       # the cadence counts the run's optimizer steps
    assert ck["state"]["stage"] == "B" and ck["state"]["stage_b_start"] == 2 and ck["state"]["step"] == (crash // 9) * 9
    assert ck["state"]["mid"]["step_in_epoch"] == ck["state"]["step"] - 2 * per_epoch > 0
    assert sorted(ck["anchor"]) == sorted(full["anchor"]["tensors"])
    res = _run(cfg, out, store, resume=True)
    _same_run(full, tmp_path / "full", res, out)


# ================================================================================================ 3. stage guarantees
@pytest.fixture(scope="module")
def staged(hourly_store, tmp_path_factory):
    """A staged hourly training with the slot factor (stage A = shape_lin, skip_w, slot_w), stopped at the boundary."""
    root = tmp_path_factory.mktemp("training_staged")
    cfg = release_cfg(bar_seconds=HOUR, split=H_SPLIT, epochs=2, feature__slot_season=True, feature__seasonality=True,
                      feature__calendar_har=False, data__row_stride=6, data__horizon_max=4,
                      data__eval_dh=[[0, 1], [0, 4], [1, 1]], train__row_stride=3, **STAGED)
    weights = ProtocolWeights({(PANEL, 0, 1): 1.0, (PANEL, 0, 4): 1.0, (PANEL, 1, 1): 1.0})
    seen = {}

    def grab(key):
        return lambda run: seen.__setitem__(key, {k: v.detach().clone() for k, v in run.net.state_dict().items()})

    kw = dict(device="cpu", weights=weights, store=hourly_store)
    part = trainer.train(copy.deepcopy(cfg), root / "run", hooks={"fit_start": grab("start"), "stop_after_epoch": 2}, **kw)
    assert part["interrupted"]
    theta_a = {k: v.clone() for k, v in torch.load(root / "run" / "best.pt", weights_only=True)["model"].items()}
    rep = trainer.train(copy.deepcopy(cfg), root / "run", resume=True, hooks={"stage_boundary": grab("boundary")}, **kw)
    plain = dict(cfg, train={**cfg["train"], **{k: TRAIN_OPTIONS[k] for k in ("stage_a_epochs", "stage_a_lr", "param_groups",
                                                                         "anchor_l2")}})
    trainer.train(plain, root / "plain", hooks={"fit_start": grab("plain_start"), "stop_after_epoch": 1}, **kw)
    return {"cfg": cfg, "rep": rep, "root": root, "seen": seen, "theta_a": theta_a, "weights": weights, "kw": kw}


def test_stage_a_starts_at_the_untrained_baseline(staged):
    """Start of A == the start of the unstaged trainer (the same draws) == the EWMA x sqrt(h) baseline (scale_mult == 1)."""
    start, plain = staged["seen"]["start"], staged["seen"]["plain_start"]
    assert set(start) == set(plain) and all(torch.equal(start[k], plain[k]) for k in start)
    run = _net_of(staged["cfg"], staged["kw"]["store"])
    assert all(torch.equal(v, start[k]) for k, v in run.net.state_dict().items())
    out = run.net.eval()(_batch(run, run.sel_items[:64]))
    assert torch.equal(out["scale_mult"], torch.ones_like(out["scale_mult"]))
    for name in ("scale_branch.skip_w", "scale_branch.slot_w", "scale_branch.out.weight", "scale_branch.out.bias",
                 "head.shape_state_w", "head.shape_state_b", "head.shape_lin.weight"):
        assert not start[name].any(), name


def test_after_stage_a_only_the_explicit_core_has_moved(staged):
    start, theta_a = staged["seen"]["start"], staged["theta_a"]
    core = set(trainer.STAGE_A_CORE)
    assert core <= set(theta_a) and staged["rep"]["stages"]["stage_a_params"] == [n for n in theta_a if n in core]
    for name, v in theta_a.items():
        if name in core:
            assert not torch.equal(v, start[name]), name            # trained
        else:
            assert torch.equal(v, start[name]), name                # byte-equal to the initialisation
    # the MLP output layer and L32 are exactly zero
    for name in ("scale_branch.out.weight", "scale_branch.out.bias", "head.shape_state_w", "head.shape_state_b"):
        assert theta_a[name].abs().max() == 0.0, name
    # ... so the scale path is the explicit log-linear model: scale_mult == exp(skip + slot terms)
    run = _net_of(staged["cfg"], staged["kw"]["store"])
    run.net.load_state_dict(theta_a)
    tb = _batch(run, run.sel_items[:96])
    out = run.net.eval()(tb)
    sb = run.net.scale_branch
    x = torch.cat([last_bar_features(tb["tgt_x"], tb["tgt_mask"]), tb["tgt_q"]], dim=-1)
    f = sb.skip_term(tb["queries"], x) + sb.slot_term(tb["queries"], tb[SLOT_KEY])
    assert f.abs().max() > 1e-3 and torch.equal(out["scale_mult"], torch.exp(torch.clamp(f, -sb.clip, sb.clip)))
    assert float(sb.slot_w.detach().abs().sum()) > 0 and float(sb.skip_w.detach().abs().sum()) > 0


def test_the_epoch_0_candidate_of_stage_b_is_the_stage_a_model(staged):
    rep, theta_a, seen = staged["rep"], staged["theta_a"], staged["seen"]
    st = rep["stages"]
    hist_a = [e for e in rep["history"] if e["stage"] == "A"]
    assert len(hist_a) == st["stage_a"]["epochs_run"] == st["stage_b_start"] == 2
    best_a = st["stage_a"]["best_epoch"]
    assert st["stage_a"]["selection_score"] == rep["history"][best_a - 1]["selection_score"] == min(
        e["selection_score"] for e in hist_a)
    # the candidate's score is the stage-A model's, exactly, and stage B starts from exactly those weights
    assert st["stage_b_epoch0"]["selection_score"] == st["stage_a"]["selection_score"]
    assert all(torch.equal(seen["boundary"][k], theta_a[k]) for k in theta_a)
    run = _net_of(staged["cfg"], staged["kw"]["store"])
    run.net.load_state_dict(theta_a)
    run.wts = staged["weights"]
    _, score = trainer._selection_score(run)
    assert score == st["stage_b_epoch0"]["selection_score"]
    # the anchor of stage B is theta_A on the explicit blocks
    ck = torch.load(staged["root"] / "run" / "last.pt", weights_only=True)
    assert sorted(ck["anchor"]) == sorted(trainer.explicit_param_names(run.net)) == sorted(rep["anchor"]["tensors"])
    assert all(torch.equal(ck["anchor"][k], theta_a[k]) for k in ck["anchor"])
    # the residual is kept only if it beat the explicit core on the selection score
    assert st["residual_kept"] == (rep["best_epoch"] > best_a)
    assert (rep["selection"]["raw_score"] < st["stage_a"]["selection_score"]) == st["residual_kept"]


def test_a_residual_stage_that_does_not_beat_the_core_is_dropped(staged, tmp_path):
    """Stage B with a vanishing learning rate cannot beat theta_A: the artifact IS the stage-A model.  (Without EMA: the
    average of identical weights differs from them in the last bit, which the strict epoch rule would count as a gain.)"""
    cfg = dict(staged["cfg"], train={**staged["cfg"]["train"], "lr": 1e-30, "ema_decay": 0.0})
    seen = {}
    rep = trainer.train(cfg, tmp_path / "r", **staged["kw"], hooks={"stage_boundary": lambda run: seen.update(
        theta_a={k: v.detach().clone() for k, v in run.net.state_dict().items()})})
    a = art.load_artifact(tmp_path / "r" / "model.rmf")
    assert rep["stages"]["residual_kept"] is False and rep["best_epoch"] == rep["stages"]["stage_a"]["best_epoch"]
    assert [e["stage"] for e in rep["history"]] == ["A", "A", "B", "B"]
    assert rep["model_id"] is not None and all(np.array_equal(a.tensors[k], v.numpy()) for k, v in seen["theta_a"].items())
    assert rep["selection"]["raw_score"] == rep["stages"]["stage_a"]["selection_score"]
    assert all(e["selection_score"] >= rep["stages"]["stage_a"]["selection_score"] - 1e-12 for e in rep["history"][2:])


def test_a_very_large_anchor_reproduces_theta_a(staged, tmp_path):
    """anchor_l2 -> very large: after stage B the explicit blocks are still theta_A (AdamW moves a tensor by at most about
    lr per step, and the anchor pulls it straight back); without the anchor they move away."""
    dev = {}
    for name, lam in (("free", 0.0), ("tight", 1e8)):
        cfg = dict(staged["cfg"], train={**staged["cfg"]["train"], "anchor_l2": lam})
        rep = trainer.train(cfg, tmp_path / name, **staged["kw"])
        ck = torch.load(tmp_path / name / "last.pt", weights_only=True)
        explicit = trainer.explicit_param_names(_net_of(cfg, staged["kw"]["store"]).net)
        assert rep["stages"]["stage_a"] == staged["rep"]["stages"]["stage_a"]     # the same stage A (the anchor acts in B)
        dev[name] = max(float((ck["model"][k] - staged["theta_a"][k]).abs().max()) for k in explicit)
        assert ("anchor" in ck) == (lam > 0)
    lr = staged["cfg"]["train"]["lr"]
    print(f"anchor test: max |theta - theta_A| free {dev['free']:.3e}, anchored {dev['tight']:.3e}, lr {lr}")
    assert dev["tight"] <= 2.0 * lr                                  # within the step size of theta_A
    assert dev["free"] > 10.0 * dev["tight"]


# ================================================================================================ 4. parameter groups
def test_structured_groups_give_explicit_blocks_and_biases_no_weight_decay(store):
    run = _net_of(release_cfg(net__scale_class=True), store)
    net = run.net
    names = {id(p): n for n, p in net.named_parameters()}
    explicit = trainer.explicit_param_names(net)
    assert set(explicit) == {"head.shape_lin.weight", "head.shape_lin.bias", "head.shape_state_w", "head.shape_state_b",
                             "scale_branch.skip_w", "scale_branch.class_w"}
    assert trainer.stage_a_param_names(net) == ["head.shape_lin.weight", "head.shape_lin.bias", "scale_branch.skip_w"]
    # "single": the earlier one group over every parameter
    opt = torch.optim.AdamW(trainer.optimizer_param_groups(net, "single", 0.01), lr=1e-3, weight_decay=0.01)
    assert len(opt.param_groups) == 1 and opt.param_groups[0]["weight_decay"] == 0.01
    assert [id(p) for p in opt.param_groups[0]["params"]] == [id(p) for p in net.parameters()]
    # "structured"
    groups = trainer.optimizer_param_groups(net, "structured", 0.01)
    opt = torch.optim.AdamW(groups, lr=1e-3, weight_decay=0.01)
    wd = {names[id(p)]: g["weight_decay"] for g in opt.param_groups for p in g["params"]}
    assert set(wd) == set(names.values())                           # every parameter is in exactly one group
    assert sum(len(g["params"]) for g in opt.param_groups) == len(names)
    for n in explicit:
        assert wd[n] == 0.0, n
    mlp_weights = [n for n in wd if n.startswith("scale_branch.mlp.") and n.endswith(".weight")] + ["scale_branch.out.weight"]
    assert len(mlp_weights) == 3 and all(wd[n] == 0.01 for n in mlp_weights)
    assert all(wd[n] == 0.0 for n in wd if n.endswith(".bias"))
    assert {n for n, v in wd.items() if v > 0} == set(mlp_weights)   # nothing else decays in the release network
    assert set(trainer.no_decay_param_names(net)) == {n for n, v in wd.items() if v == 0.0}
    # the trainer builds exactly these groups, and frozen tensors are left out of the optimizer
    run2 = _net_of(release_cfg(train__param_groups="structured"), store)
    got = {n: g["weight_decay"] for g in run2.opt.param_groups for p in g["params"]
           for n, q in run2.net.named_parameters() if q is p}
    assert got == {n: v for n, v in wd.items() if n != "scale_branch.class_w"}
    for n, p in net.named_parameters():
        p.requires_grad_(n in explicit)
    frozen = trainer.optimizer_param_groups(net, "single", 0.01)
    assert sorted(names[id(p)] for p in frozen) == sorted(explicit)
    # an encoder block's zero-initialised output weights are explicit; its matrices decay; its vectors do not
    from rmf.models.scale_encoder import ScaleEncoder

    class WithEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = ScaleEncoder(9, 5, kind="summary", width=8, depth=2)
            self.lin = torch.nn.Linear(4, 4)

    m = WithEncoder()
    assert trainer.explicit_param_names(m) == ["enc.scale_w"]
    nd = set(trainer.no_decay_param_names(m))
    assert "enc.scale_w" in nd and "lin.bias" in nd and "lin.weight" not in nd
    assert all((n in nd) == (p.ndim < 2 or n == "enc.scale_w") for n, p in m.named_parameters())


@pytest.mark.parametrize("decay_loc", [False, True])
def test_structured_group_report_uses_the_training_location_decay_policy(store, decay_loc):
    cfg = release_cfg(net__loc_own=True, train__param_groups="structured", train__decay_loc=decay_loc,
                      train__weight_decay=0.02, train__loc_lr_mult=0.12)
    run = _net_of(cfg, store)
    report = trainer._training_options_report(run)["param_groups"]
    names = {id(p): name for name, p in run.net.named_parameters()}
    exempt = {names[id(p)] for group in run.opt.param_groups if group["weight_decay"] == 0.0 for p in group["params"]}
    assert report["mode"] == "structured"
    assert set(report["no_decay"]) == exempt
    assert ("loc_own.own_weight" in exempt) == (not decay_loc)


def test_the_anchor_gradient_is_two_lambda_times_the_distance(store):
    run = _net_of(release_cfg(), store)
    net = run.net
    g = torch.Generator().manual_seed(3)
    explicit = trainer.explicit_param_names(net)
    anchor = {n: p.detach().clone() for n, p in net.named_parameters() if n in explicit}
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=g))
    lam = 0.37
    pen = trainer.anchor_penalty(net, anchor)
    assert float(pen.detach()) == pytest.approx(sum(float(((p.detach() - anchor[n]) ** 2).sum())
                                                    for n, p in net.named_parameters() if n in explicit), rel=1e-6)
    (lam * pen).backward()
    for n, p in net.named_parameters():
        if n in explicit:
            assert torch.allclose(p.grad, 2.0 * lam * (p.detach() - anchor[n]), rtol=1e-6, atol=0.0), n
        else:
            assert p.grad is None, n                                 # the anchor touches the explicit blocks only
    # a frozen tensor carries no penalty; nothing anchored -> None
    for n, p in net.named_parameters():
        p.requires_grad_(n == "scale_branch.skip_w")
    only = trainer.anchor_penalty(net, anchor)
    params = dict(net.named_parameters())
    assert float(only.detach()) == pytest.approx(
        float(((params["scale_branch.skip_w"].detach() - anchor["scale_branch.skip_w"]) ** 2).sum()))
    assert trainer.anchor_penalty(net, {}) is None


def test_frozen_tensors_keep_their_ema_shadow_byte_equal():
    lin = torch.nn.Linear(3, 2)
    lin.bias.requires_grad_(False)
    ema = trainer.WeightEMA(lin, 0.9)
    b0, w0 = lin.bias.detach().clone(), lin.weight.detach().clone()
    for _ in range(5):
        with torch.no_grad():
            lin.weight.add_(1.0)
        ema.update(lin)
    assert torch.equal(ema.shadow["bias"], b0) and not torch.equal(ema.shadow["weight"], w0)


# ================================================================================================ 5. dense selection
def _diagnostic():
    cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import dense_diagnostic as dd                # the script hides the GPU from its own process when it is imported ...

    if cuda_env is None:                         # ... which must not leak into the other tests of this session
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_env
    return dd


def test_dense_selection_is_the_diagnostics_dense_slice_and_score(store_dir, tmp_path):
    dd = _diagnostic()
    seen = {}
    cfg = release_cfg(store_dir, epochs=2, train__selection_stride=1)
    rep = trainer.train(cfg, tmp_path / "dense", device="cpu", weights=WEIGHTS,
                        hooks={"anchors": lambda kind, items: seen.__setitem__(kind, list(items))})
    spec = dd.load_run_spec(str(tmp_path / "dense"), "dense")
    ctx = dd.Context(spec)
    # the items: every observed target bar of the selection slice as a close anchor
    assert seen["selection"] == ctx.dense == dd.dense_anchors(ctx.prep, ctx.panel, ctx.se_s, ctx.se_e)
    assert rep["anchors"]["selection"] == len(ctx.dense) and rep["anchors"]["selection_stride"] == 1
    sparse = anchors_for(ctx.prep, ctx.panel, ctx.se_s, ctx.se_e, spec.dcfg)
    assert len(ctx.dense) > 3 * len(sparse) and set(sparse) <= set(ctx.dense)
    # the score: the diagnostic's dense primary score of the selected weights (its own rows, its own estimator)
    cells = [(int(d), int(h)) for d, h in spec.dcfg.eval_dh]
    wq = np.array([WEIGHTS.weight(PANEL, d, h) for d, h in cells])

    def dense_score(net):
        rows = dd.model_rows(net, ctx, ctx.dense, spec.dcfg, spec.lcfg, ctx.se_e, 256)
        L = D.gmm_crps_np(np.log(np.maximum(rows.W, 1e-300)), rows.M, rows.S, rows.Z)
        return dd.cells_score_se(L, rows.V, wq, dd.cluster_ids(rows.asof))["score"]

    net, info = dd.load_network(spec, ctx, "best")
    assert rep["selection"]["raw_score"] == pytest.approx(dense_score(net), abs=1e-9)
    assert info["recorded_selection_score"] == rep["selection"]["raw_score"]
    assert rep["history"][rep["best_epoch"] - 1]["selection_score"] == pytest.approx(dense_score(net), abs=1e-9)
    # ... and every epoch's score is the dense score of that epoch's weights (the last epoch from last.pt)
    net_l, info_l = dd.load_network(spec, ctx, "last")
    assert rep["history"][-1]["selection_score"] == pytest.approx(dense_score(net_l), abs=1e-9)
    # early stopping / best checkpoint read this slice: the sparse default selects on other rows
    assert rep["history"][0]["selection_rows"] > 3 * sum(
        trainer.selection_pass(net, ctx.prep, ctx.panel, sparse, spec.dcfg, spec.lcfg, exit_before_ns=ctx.se_e,
                               split_start_ns=ctx.tr_s, device="cpu", placebo=False, eval_seed=0, batch_size=256,
                               collect=False)["counts"].values())


def test_paired_cpu_selection_skips_fp64_scale_transfer(store, monkeypatch):
    run = _net_of(release_cfg(), store)
    run.sel_items = run.sel_items[:8]
    single_raw, single_score = trainer._selection_score(run)
    tensor_to = torch.Tensor.to

    def reject_fp64_transfer(tensor, *args, **kwargs):
        assert not (kwargs.get("device") == run.dev and kwargs.get("dtype") == torch.float64), (
            "paired CPU selection requested an unused FP64 scale transfer"
        )
        return tensor_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", reject_fp64_transfer)
    raw, raw_score, _, _, _ = trainer._selection_score_pair(run, run.ema)

    assert sum(raw["counts"].values()) > 0
    assert raw == single_raw
    assert raw_score == single_score


def test_selection_items_and_the_row_cap(store):
    run = _net_of(release_cfg(), store)
    prep, panel, dcfg = run.prep, run.panel, run.dcfg
    lo, hi = run.sel_start, run.sel_end
    default, info = trainer.selection_items(prep, panel, lo, hi, dcfg, {})
    assert default == anchors_for(prep, panel, lo, hi, dcfg) == run.sel_items.tolist() and info == {}
    dense, info = trainer.selection_items(prep, panel, lo, hi, dcfg, {"selection_stride": 1})
    assert dense == anchors(prep, panel, lo, hi, stride=1, mode="target_close") and info == {"selection_stride": 1}
    third, _ = trainer.selection_items(prep, panel, lo, hi, dcfg, {"selection_stride": 3})
    assert third == anchors(prep, panel, lo, hi, stride=3, mode="target_close") and len(third) < len(dense)
    # the cap: exactly max_rows anchors, a subset in the original order, the same on every call
    cap, info = trainer.selection_items(prep, panel, lo, hi, dcfg, {"selection_stride": 1, "selection_max_rows": 100})
    assert len(cap) == 100 and info == {"selection_stride": 1, "selection_max_rows": 100, "selection_before_cap": len(dense)}
    arr, info_a = trainer.selection_anchors(prep, panel, lo, hi, dcfg, {"selection_stride": 1, "selection_max_rows": 100})
    assert isinstance(arr, trainer.AnchorArray) and arr.tolist() == cap and info_a == info
    pos = [dense.index(i) for i in cap]
    assert pos == sorted(pos) and cap == trainer.thin_items(dense, 100)
    assert trainer.thin_items(dense, len(dense)) is dense and trainer.thin_items(dense, 0) is dense
    # hash thinning: an anchor's membership depends on its own hash only -- a larger cap keeps every anchor of a smaller
    # one, the order of the list does not matter, and every stream keeps a share
    assert set(trainer.thin_items(dense, 60)) <= set(cap) <= set(trainer.thin_items(dense, 200))
    assert set(trainer.thin_items(dense[::-1], 100)) == set(cap)
    h = trainer.anchor_hashes(dense)
    assert h.dtype == np.uint64 and np.unique(h).size == len(dense)
    assert sorted(h[pos].tolist()) == sorted(h.tolist())[:100]
    assert {i[0] for i in cap} == {i[0] for i in dense}


def test_selection_weights_ema_scores_only_the_averaged_weights(store, tmp_path, default_run):
    base, _, _ = default_run
    rep = _run(release_cfg(train__selection_weights="ema"), tmp_path / "ema", store)
    for e, b in zip(rep["history"], base["history"]):
        assert e["selection_weights"] == "ema" and e["selection_score_raw"] is None
        assert e["selection_score"] == e["selection_score_ema"] == b["selection_score_ema"]     # the same training
        assert e["train_loss"] == b["train_loss"]
    assert rep["selection_weights"] == "ema"
    # best.pt holds the averaged weights of the best epoch; the artifact is that model
    ck_best = torch.load(tmp_path / "ema" / "best.pt", weights_only=True)
    ck_last = torch.load(tmp_path / "ema" / "last.pt", weights_only=True)
    assert rep["best_epoch"] == int(np.argmin([e["selection_score"] for e in rep["history"]])) + 1
    if rep["best_epoch"] == rep["epochs_run"]:
        assert all(torch.equal(ck_best["model"][k], ck_last["ema"]["shadow"][k]) for k in ck_last["ema"]["shadow"])
    a = art.load_artifact(tmp_path / "ema" / "model.rmf")
    assert all(np.array_equal(a.tensors[k], v.numpy()) for k, v in ck_best["model"].items())
    assert rep["selection"]["raw_score"] == pytest.approx(rep["history"][rep["best_epoch"] - 1]["selection_score"], rel=1e-9)
    # without EMA there is nothing to choose: the run is the default one (another config hash only)
    off = _run(release_cfg(train__ema_decay=0.0, train__selection_weights="ema"), tmp_path / "off", store)
    ref = _run(release_cfg(train__ema_decay=0.0), tmp_path / "ref", store)
    assert _tensors_equal(art.load_artifact(tmp_path / "off" / "model.rmf"), art.load_artifact(tmp_path / "ref" / "model.rmf"))
    assert [e["selection_score"] for e in off["history"]] == [e["selection_score"] for e in ref["history"]]
    assert "selection_weights" not in off and all("selection_weights" not in e for e in off["history"])


# ================================================================================================ 6. array anchors
def _event_world():
    """An asynchronous daily panel with event anchors (two venues): close and event anchors of the same bar exist."""
    cfg = release_cfg(data__anchor_mode="event", data__event_anchor_max=2, data__row_stride=3, train__dedupe_bars=False,
                      net__mode="relational", net__head_shape="conditional", net__scale_skip="none", net__shape_state=False,
                      net__drift_mode="free", net__loc_mode="free", net__head_scale="free")
    store = daily_store()
    prep = prepare(store, FeatureConfig.from_config(cfg))
    return cfg, prep, trainer.panel_from_config(cfg["panels"][0], prep), DataConfig.from_config(cfg)


def test_anchor_arrays_hold_the_anchors_of_the_list_path_in_the_same_order(store):
    from rmf.sampler import dedupe_bar_anchors, rotate_offsets

    cfg, prep, panel, dcfg = _event_world()
    lo, hi = iso_to_ns(SPLIT["train_start"]), iso_to_ns(SPLIT["train_end"])
    close = DataConfig.from_config(release_cfg())
    cases = 0
    for d in (dcfg, close):                                         # event anchors (list path) and close anchors (native)
        for stride in (None, 1, 2, 5):
            for epoch in (None, 0, 1, 4):
                s = int(d.row_stride if stride is None else stride)
                offs = None if epoch is None else rotate_offsets(panel.target_streams, epoch, s)
                want = anchors_for(prep, panel, lo, hi, d, stride=stride, offsets=offs)
                got = trainer.anchor_arrays(prep, panel, lo, hi, d, stride=stride, offsets=offs)
                assert isinstance(got, trainer.AnchorArray) and len(got) == len(want) > 100
                assert got.tolist() == want and list(got) == want
                assert [type(v) for v in got[0]] == [type(v) for v in want[0]] == [str, int, int]
                assert got.max_asof() == max(i[2] for i in want)
                assert got.dedupe_bars().tolist() == dedupe_bar_anchors(want)
                cases += 1
    assert cases == 32
    want = anchors_for(prep, panel, lo, hi, dcfg)
    got = trainer.anchor_arrays(prep, panel, lo, hi, dcfg)
    assert len(got.dedupe_bars()) < len(got)                        # event anchors of an already anchored bar were dropped
    # indexing: an int gives the tuple, a slice or an index array the list of tuples
    idx = np.random.default_rng(0).permutation(len(want))[:50]
    assert got.take(idx) == [want[i] for i in idx] == got[idx]
    assert got[7] == want[7] and got[-1] == want[-1] and got[5:40:3] == want[5:40:3] and got[len(want) - 3:] == want[-3:]
    assert trainer.AnchorArray.from_items(want).tolist() == want and trainer.AnchorArray.from_items(got) is got
    assert trainer.AnchorArray.from_items([]).tolist() == [] and len(trainer.AnchorArray.from_items([])) == 0
    assert got.subset(idx).tolist() == [want[i] for i in idx]
    np.testing.assert_array_equal(trainer.anchor_hashes(got), trainer.anchor_hashes(want))
    assert got.sidx.dtype == np.int32 and got.k.dtype == np.int64 and got.asof.dtype == np.int64
    assert got.sidx.nbytes + got.k.nbytes + got.asof.nbytes == 20 * len(want)        # 20 bytes per anchor
    # the same refusals as the list path
    for bad in (dict(stride=0), dict(stride=3, offsets={panel.target_streams[0]: 3})):
        with pytest.raises(ValueError):
            trainer.anchor_arrays(prep, panel, lo, hi, close, **bad)
        with pytest.raises(ValueError):
            anchors_for(prep, panel, lo, hi, close, **bad)


def test_batches_from_array_anchors_are_bit_identical_to_batches_from_the_list(store):
    """One training step's batch (the trainer's own calls: permutation, sample_queries, build_batch with augmentation) from
    the list and from the arrays: every key equal, and the generator in the same state afterwards."""
    from rmf.sampler import sample_queries

    for cfg in (release_cfg(), _event_world()[0]):
        run = trainer.prepare_run(cfg, "unused", device="cpu", weights=WEIGHTS, store=store)
        trainer.prepare_fit(run)
        want = anchors_for(run.prep, run.panel, run.train_start, run.train_end, run.dcfg, stride=run.train_stride)
        if run.policy["dedupe"]:
            from rmf.sampler import dedupe_bar_anchors
            want = dedupe_bar_anchors(want)
        assert isinstance(run.train_items, trainer.AnchorArray) and run.train_items.tolist() == want

        def step(items_of):
            rng = np.random.default_rng(11)
            perm = rng.permutation(len(want))
            out = []
            for si in range(3):
                idx = perm[si * run.bsz:(si + 1) * run.bsz]
                d_q, h_q = sample_queries(run.dcfg, rng)
                out.append(build_batch(run.prep, items_of(idx), run.panel, d_q, h_q, run.dcfg, exit_before_ns=run.train_end,
                                       rng=rng, augment=True, placebo=False, with_labels=True, label_cfg=run.lcfg,
                                       split_start_ns=run.train_start, need=run.need))
            return out, rng.bit_generator.state

        a, state_a = step(lambda idx: [want[i] for i in idx])
        b, state_b = step(run.train_items.take)
        assert state_a == state_b
        for ba, bb in zip(a, b):
            assert list(ba) == list(bb)
            for key in ba:
                if isinstance(ba[key], np.ndarray):
                    assert ba[key].dtype == bb[key].dtype and np.array_equal(ba[key], bb[key], equal_nan=True), key
                else:
                    assert ba[key] == bb[key], key

def test_optimizer_restore_refuses_same_size_reordered_named_parameters():
    import copy
    net=torch.nn.Sequential(torch.nn.Linear(2,2,bias=False),torch.nn.Linear(2,2,bias=False))
    opt=torch.optim.AdamW(net.parameters(),lr=.01)
    net(torch.ones(1,2)).sum().backward();opt.step()
    state=opt.state_dict()
    names=trainer._optimizer_parameter_names(net,opt)
    assert names==[["0.weight","1.weight"]]
    trainer._validate_optimizer_state(net,opt,state,names)
    with pytest.raises(ValueError,match="parameter names"):
        trainer._validate_optimizer_state(net,opt,state,[list(reversed(names[0]))])
    corrupt=copy.deepcopy(state)
    first=corrupt["param_groups"][0]["params"][0]
    corrupt["state"][first]["exp_avg"]=torch.zeros(3,3)
    with pytest.raises(ValueError,match="shape"):
        trainer._validate_optimizer_state(net,opt,corrupt,None)
    duplicate=copy.deepcopy(state)
    duplicate["param_groups"][0]["params"][1]=first
    with pytest.raises(ValueError,match="duplicate"):
        trainer._validate_optimizer_state(net,opt,duplicate,None)
    # Historical unnamed checkpoints are still supported.
    trainer._validate_optimizer_state(net,opt,state,None)

def test_named_optimizer_checkpoint_rejects_corrupt_resume(store,tmp_path):
    cfg=release_cfg(epochs=2)
    path=tmp_path/"named"
    rep=_run(cfg,path,store,hooks={"stop_after_epoch":1})
    assert rep["interrupted"]
    checkpoint=trainer.read_checkpoint(path/"last.pt")
    names=checkpoint["optimizer_parameter_names"]
    assert all(isinstance(name,str) for group in names for name in group)
    assert [len(g) for g in names]==[len(g["params"]) for g in checkpoint["optimizer"]["param_groups"]]
    names[0][0]="not.the.saved.parameter"
    torch.save(checkpoint,path/"last.pt")
    from rmf.trainer import CheckpointError
    with pytest.raises(CheckpointError,match="parameter names"):
        _run(cfg,path,store,resume=True)

@pytest.mark.parametrize("damage",["missing","shape","dtype","nan","negative_count","bad_decay"])
def test_ema_restore_rejects_corruption_without_mutating_live_shadow(damage):
    import copy
    net=torch.nn.Linear(3,2);ema=trainer.WeightEMA(net,.9)
    before=ema.state_dict();st=copy.deepcopy(before)
    key=next(iter(st["shadow"]))
    if damage=="missing":del st["shadow"][key]
    elif damage=="shape":st["shadow"][key]=torch.zeros(())
    elif damage=="dtype":st["shadow"][key]=st["shadow"][key].double()
    elif damage=="nan":st["shadow"][key].fill_(float("nan"))
    elif damage=="negative_count":st["n"]=-1
    else:st["decay"]=float("nan")
    with pytest.raises(ValueError,match="EMA"):
        ema.load_state_dict(st)
    after=ema.state_dict()
    assert after["n"]==before["n"] and after["decay"]==before["decay"]
    assert set(after["shadow"])==set(before["shadow"])
    assert all(torch.equal(v,after["shadow"][k]) for k,v in before["shadow"].items())

@pytest.mark.parametrize("damage",["nan_moment","negative_variance","nan_step","missing_moment"])
def test_optimizer_restore_rejects_nonfinite_or_incomplete_moments(damage):
    net=torch.nn.Linear(3,2);opt=torch.optim.AdamW(net.parameters(),lr=.01)
    net(torch.ones(1,3)).sum().backward();opt.step()
    st=opt.state_dict();slot=next(iter(st["state"].values()))
    if damage=="nan_moment":slot["exp_avg"].fill_(float("nan"))
    elif damage=="negative_variance":slot["exp_avg_sq"].fill_(-1.)
    elif damage=="nan_step":slot["step"].fill_(float("nan"))
    else:del slot["exp_avg"]
    with pytest.raises(ValueError,match="AdamW"):
        trainer._validate_optimizer_state(net,opt,st,trainer._optimizer_parameter_names(net,opt))
