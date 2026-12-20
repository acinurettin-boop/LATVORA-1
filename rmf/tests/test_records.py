"""Record keeping of a training (D1 / D4): the evaluation weights version flows from ``--weights`` into the config, its
hash, the artifact and the calibration; ``defaults.json`` is read once per process; the code identity (git commit, dirty
flag, diff hash) and the weights file SHA-256 are recorded but enter neither the config hash nor the model id.
Synthetic data only; CPU; tiny nets."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import release_shape as RS
from reference_golden_runtime import require_reference_runtime
from rmf import config as C
from rmf import trainer
from rmf.artifact import file_sha256, load_artifact
from rmf.calibration import ProtocolWeights
from rmf.config import ConfigError, config_hash, iso_to_ns, load_config
from rmf.controls import TrainControls
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars
from rmf.update import UpdateError, check_compatible

PANEL = "P-TEST"
WEIGHTS = ProtocolWeights({(PANEL, 1, 1): 1.0, (PANEL, 1, 3): 1.0, (PANEL, 0, 1): 0.0, (PANEL, 0, 3): 0.0})
SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-08-01T00:00:00+00:00",
         "validation_start": "2015-08-01T00:00:00+00:00", "validation_end": "2015-10-01T00:00:00+00:00"}
ALT_VERSION = "protocol_weights_alt_test"

# Historical values measured before D1/D4. The config hash is portable; exact
# trained model identity is verified on the CPU reference runtime.
GOLDEN_TRAIN_CONFIG_HASH = "a60bb688a3cdd1f4ee489994eb2769615eb9dc1ea19835531260456db96d88b6"
GOLDEN_TRAIN_MODEL_ID = "da5b268f00c3b7262bbe915e4adfc33fccbe146dc0d91a7bccc5bdb6ecde9e6b"
# Measured from the published latvora-v1.9.1 tag on the reference CPU.
RELEASE_TRAIN_MODEL_ID = "2f89f87c51f2e7a50df48802d544312fc03fd158eb50764b0e139dde5d0939b4"
GOLDEN_CREATED_AT = "2020-01-01T00:00:00+00:00"
GOLDEN_GRID_CONFIG_HASH = "c80c626c22f407b32e060983c90eb52d5a1574bc5303bc5fe4a965aa8edf954e"
CODE_KEYS = ("git_commit", "git_dirty", "git_diff_sha256")


# The golden ids above are of the PILOT network (family B, relational, conditional head): a removed model whose ids the
# identity cut of purge phase 3 re-pins.  Every use of them asks for that network explicitly: golden_cfg(shape=GOLDEN_PILOT).
GOLDEN_PILOT = "pilot_b"


def golden_cfg(shape="release", **calibration):
    """``shape="release"`` (default): the release SELF network (``release_shape.py``) at this fixture's sizes;
    ``shape=GOLDEN_PILOT``: the pilot network the golden ids were computed with."""
    if shape == GOLDEN_PILOT:
        net = {"family": "B", "mode": "relational", "d_model": 16, "heads": 2, "layers": 1, "r_latent": 4, "k_attend": 3,
               "mixture_k": 3}
        data_extra = {"placebo": {"shift_min_bars": 5, "shift_max_bars": 40}}
    elif shape == "release":
        net, data_extra = {**RS.net_section("self"), "mixture_k": 3}, RS.data_section("self")
    else:
        raise ValueError(f"golden_cfg: unknown shape {shape!r}")
    exp = {
        "schema_version": "rmf-config/v1",
        "data": {"lookback": 16, "context_lookback": 16, "pair_window": 32, "min_observed": 8, "horizon_max": 5,
                 "eval_dh": [[1, 1], [1, 3], [0, 1]], "batch": 16, "horizons_per_step": 2, "delays": [0, 1], **data_extra},
        "net": net,
        "train": {"max_epochs": 1, "patience": 5, "warmup_steps": 5, "seed": 11, "deterministic": True},
        "label": {"span_slack_seconds": 0.0},
        "device": {"name": "cpu"},
        "panels": [{"name": PANEL, "path": "golden-store", "bar_seconds": 86400.0}],   # in-memory store (store=)
        "split": SPLIT,
    }
    if calibration:
        exp["calibration"] = dict(calibration)
    return load_config(exp, command="train")


@pytest.fixture(scope="module")
def golden_store():
    bars, inst = make_synthetic_bars("leadlag", 4, 360, 86400.0, 1)
    return Store.build(bars, MetaTable.from_dict(inst), name="syn")


@pytest.fixture(scope="module")
def golden_run(golden_store, tmp_path_factory):
    out = tmp_path_factory.mktemp("golden") / "r"
    rep = trainer.train(golden_cfg(GOLDEN_PILOT), out, device="cpu", weights=WEIGHTS, store=golden_store,
                        controls=TrainControls(created_at=GOLDEN_CREATED_AT))
    return out, rep


def _grid():
    from test_score import load_script

    return load_script("grid")


def _fold():
    return SimpleNamespace(train_start=iso_to_ns("2015-01-01T00:00:00+00:00"),
                           selection_start=iso_to_ns("2015-08-01T00:00:00+00:00"),
                           selection_end=iso_to_ns("2015-10-01T00:00:00+00:00"))


def _grid_cfg(grid, extra_sets):
    return grid.build_config(store_dir="store", panel_name=PANEL, bar_seconds=86400.0, universe=None, f=_fold(),
                             overrides=grid.PILOTS["pilot_daily"]["overrides"], extra_sets=extra_sets, device="cpu",
                             seed=11, family="D", mode="self", system="D2-self")


def _write_weights(path: Path, version: str) -> Path:
    path.write_text(json.dumps({"version": version, "cells": {PANEL: {"1,1": 1.0, "1,3": 1.0}}}), encoding="utf-8")
    return path


# ------------------------------------------------------------------------------------------------ default flow: golden
def test_default_flow_keeps_the_golden_config_hash_and_loads_its_model_id(golden_run):
    out, rep = golden_run
    assert rep["config_hash"] == GOLDEN_TRAIN_CONFIG_HASH
    assert load_artifact(out / "model.rmf").model_id == rep["model_id"]




def test_default_flow_keeps_the_reference_runtime_model_id(request):
    require_reference_runtime()
    out, rep = request.getfixturevalue("golden_run")
    assert rep["model_id"] == RELEASE_TRAIN_MODEL_ID
    assert load_artifact(out / "model.rmf").model_id == RELEASE_TRAIN_MODEL_ID


def test_default_grid_cell_config_is_unchanged(tmp_path):
    grid = _grid()
    assert config_hash(_grid_cfg(grid, [])) == GOLDEN_GRID_CONFIG_HASH
    # without --weights the per-cell set list is the user's list, unchanged
    assert grid.weights_version_sets(None, trainer.load_weights(WEIGHTS), ["train.lr=0.001"]) == ["train.lr=0.001"]
    # --weights pointing at a file of the DEFAULT version gives the same config (and hash) as the default flow
    w = trainer.load_weights(_write_weights(tmp_path / "w.json", "protocol_weights_v1"))
    assert config_hash(_grid_cfg(grid, grid.weights_version_sets(tmp_path / "w.json", w, []))) == GOLDEN_GRID_CONFIG_HASH


# ------------------------------------------------------------------------------------------------ D1: weights version
def test_load_weights_checks_the_version_of_a_ready_object_too():
    alt = ProtocolWeights(dict(WEIGHTS.table), version=ALT_VERSION)
    with pytest.raises(trainer.TrainingError, match="weights_version"):
        trainer.load_weights(alt, "protocol_weights_v1")
    assert trainer.load_weights(alt, ALT_VERSION) is alt
    assert trainer.load_weights(alt) is alt                     # no version asked: unchanged
    assert trainer.weights_sha256(alt) is None                  # built in memory: no file digest


def test_train_refuses_a_weights_object_of_another_version(golden_store, tmp_path):
    alt = ProtocolWeights(dict(WEIGHTS.table), version=ALT_VERSION)
    with pytest.raises(trainer.TrainingError, match="weights_version"):
        trainer.train(golden_cfg(GOLDEN_PILOT), tmp_path / "x", device="cpu", weights=alt, store=golden_store)


def test_grid_refuses_a_set_that_contradicts_the_weights_file(tmp_path):
    grid = _grid()
    wf = _write_weights(tmp_path / "alt.json", ALT_VERSION)
    w = trainer.load_weights(wf)
    with pytest.raises(grid.GridRefusal, match="contradicts"):
        grid.weights_version_sets(wf, w, ["calibration.weights_version=protocol_weights_v1"])
    with pytest.raises(grid.GridRefusal, match="contradicts"):     # also without --weights (default table, v1)
        grid.weights_version_sets(None, trainer.load_weights(WEIGHTS), [f"calibration.weights_version={ALT_VERSION}"])
    sets = grid.weights_version_sets(wf, w, [f"calibration.weights_version={ALT_VERSION}"])   # agreeing: accepted
    assert sets[-1] == f"calibration.weights_version={json.dumps(ALT_VERSION)}"
    with pytest.raises(grid.GridRefusal, match="contradicts"):     # run_grid refuses before any cell
        grid.run_grid(store_dir=tmp_path / "nostore", panel_name=PANEL, bar_seconds=86400.0, universe=None, folds={},
                      fold_names=[], seeds=(11,), systems=("B-rel",), out_dir=tmp_path / "runs",
                      results_dir=tmp_path / "res", device="cpu", weights=str(wf),
                      extra_sets=["calibration.weights_version=protocol_weights_v1"], baselines=False)


def test_grid_cell_with_a_non_default_weights_file_records_one_version_everywhere(tmp_path_factory):
    from test_score import _tiny_overrides, load_script
    from test_trainer import build_store

    grid, score = _grid(), load_script("score")
    d, _ = build_store(tmp_path_factory, name="recsyn", n_streams=4, n_bars=360, seed=3)
    root = Path(tmp_path_factory.mktemp("recroot"))
    folds = root / "folds.json"
    folds.write_text(json.dumps({"panel": PANEL, "folds": {
        "F1": {"train_start": "2015-01-01T00:00:00+00:00", "selection_start": "2015-08-01T00:00:00+00:00",
               "selection_end": "2015-10-01T00:00:00+00:00", "evaluation_start": "2015-10-01T00:00:00+00:00",
               "evaluation_end": "2015-12-10T00:00:00+00:00"}}}))
    wf = _write_weights(root / "protocol_weights_alt.json", ALT_VERSION)
    summary = grid.run_grid(store_dir=d, panel_name=PANEL, bar_seconds=86400.0, universe=None,
                            folds=score.load_folds(folds), fold_names=["F1"], seeds=(11,), systems=("B-rel",),
                            out_dir=root / "runs", results_dir=root / "results", device="cpu",
                            overrides=_tiny_overrides(), weights=str(wf), seal="2015-12-10T00:00:00+00:00",
                            panel_tag="tiny", baselines=False)
    assert summary["failures"] == [], summary["failures"]
    run = root / "runs" / "tiny" / "F1" / "B-rel" / "s11"
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    rep = json.loads((run / "training.json").read_text(encoding="utf-8"))
    a = load_artifact(run / "model.rmf")
    assert cfg["calibration"]["weights_version"] == ALT_VERSION
    assert rep["config"]["calibration"]["weights_version"] == ALT_VERSION
    assert a.configs["calibration"]["weights_version"] == ALT_VERSION
    assert a.calibration["weights_version"] == ALT_VERSION == rep["calibration"]["weights_version"]
    assert rep["weights_version"] == ALT_VERSION == summary["weights_version"]
    # the weights file digest: training.json, artifact provenance, grid summary
    sha = file_sha256(wf)
    assert rep["weights_sha256"] == sha == a.scope["versions"]["weights_sha256"] == summary["weights_sha256"]
    # the config hash names the table: it differs from the same cell built without --weights
    assert rep["config_hash"] == config_hash(cfg) == a.configs["config_hash"]
    f = score.load_folds(folds)["F1"]
    default_cell = grid.build_config(store_dir=d, panel_name=PANEL, bar_seconds=86400.0, universe=None, f=f,
                                     overrides=_tiny_overrides(), extra_sets=[], device="cpu", seed=11, family="B",
                                     mode="relational", system="B-rel")
    assert default_cell["calibration"]["weights_version"] == "protocol_weights_v1"
    assert config_hash(default_cell) != rep["config_hash"]
    assert config_hash({**default_cell, "calibration": {**default_cell["calibration"], "weights_version": ALT_VERSION}}) \
        == rep["config_hash"]                                       # ... and that is the only difference


def test_update_refuses_a_config_whose_weights_version_differs_from_the_parent(golden_run):
    out, rep = golden_run
    parent = load_artifact(out / "model.rmf")
    cfg = json.loads(json.dumps(rep["config"]))
    check_compatible(parent, cfg)                                   # same table: accepted
    cfg["calibration"]["weights_version"] = ALT_VERSION
    with pytest.raises(UpdateError, match="weights_version"):
        check_compatible(parent, cfg)


# ------------------------------------------------------------------------------------------------ D4: code identity
def test_code_identity_is_recorded_and_outside_the_hash_and_the_model_id(golden_run, golden_store, tmp_path, monkeypatch):
    out, rep = golden_run
    ident = rep["code_identity"]
    assert set(ident) == set(CODE_KEYS)
    assert ident["git_commit"] is None or re.fullmatch(r"[0-9a-f]{40}", ident["git_commit"])
    assert ident["git_dirty"] in (None, True, False)
    assert ident["git_diff_sha256"] is None or re.fullmatch(r"[0-9a-f]{16}", ident["git_diff_sha256"])
    assert rep["weights_sha256"] is None                            # in-memory table
    a = load_artifact(out / "model.rmf")
    v = a.scope["versions"]
    assert (v["code_commit"], v["code_dirty"], v["code_diff_sha256"]) == tuple(ident[k] for k in CODE_KEYS)
    assert v["code"] and v["weights_sha256"] is None                # the existing keys are kept
    # nothing of it is a config key
    assert rep["config_hash"] == config_hash(rep["config"])
    blob = json.dumps(rep["config"]) + json.dumps(a.configs)
    for k in (*CODE_KEYS, "code_identity", "weights_sha256"):
        assert k not in blob
    # another code identity: same config hash, same model id, other recorded identity
    fake = {"git_commit": "f" * 40, "git_dirty": True, "git_diff_sha256": "0" * 16}
    monkeypatch.setattr(trainer, "_CODE_IDENTITY", dict(fake))
    rep2 = trainer.train(golden_cfg(GOLDEN_PILOT), tmp_path / "r2", device="cpu", weights=WEIGHTS, store=golden_store)
    assert rep2["code_identity"] == fake
    assert load_artifact(tmp_path / "r2" / "model.rmf").scope["versions"]["code_commit"] == "f" * 40
    assert rep2["config_hash"] == rep["config_hash"] == GOLDEN_TRAIN_CONFIG_HASH
    assert rep2["model_id"] == rep["model_id"]
    assert load_artifact(tmp_path / "r2" / "model.rmf").model_id == rep["model_id"]


@pytest.mark.parametrize("exc", [FileNotFoundError("git"), subprocess.CalledProcessError(128, ["git"]),
                                 subprocess.TimeoutExpired(["git"], 60), OSError("no exec")])
def test_code_identity_is_null_when_git_fails(exc, monkeypatch):
    def boom(*a, **k):
        raise exc

    monkeypatch.setattr(trainer, "_CODE_IDENTITY", None)
    monkeypatch.setattr(trainer.subprocess, "run", boom)
    assert trainer.code_identity(refresh=True) == {k: None for k in CODE_KEYS}


def test_training_succeeds_with_null_code_identity_when_git_is_unavailable(golden_run, golden_store, tmp_path,
                                                                         monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(trainer, "_CODE_IDENTITY", None)
    monkeypatch.setattr(trainer.subprocess, "run", boom)
    rep = trainer.train(golden_cfg(GOLDEN_PILOT), tmp_path / "r", device="cpu", weights=WEIGHTS, store=golden_store)
    assert rep["code_identity"] == {k: None for k in CODE_KEYS}
    assert json.loads((tmp_path / "r" / "training.json").read_text(encoding="utf-8"))["code_identity"] == rep["code_identity"]
    assert re.fullmatch(r"[0-9a-f]{64}", rep["package_source_sha256"])
    assert rep["package_source_sha256"] == trainer._package_source_digest(Path(trainer.__file__).resolve().parent)
    a = load_artifact(tmp_path / "r" / "model.rmf")
    v = a.scope["versions"]
    assert v["code_commit"] is None and v["code_dirty"] is None and v["code_diff_sha256"] is None
    assert rep["config_hash"] == golden_run[1]["config_hash"] == GOLDEN_TRAIN_CONFIG_HASH
    assert a.model_id == rep["model_id"] == golden_run[1]["model_id"]


def test_weights_file_digest_is_recorded_when_training_from_a_path(golden_store, tmp_path):
    wf = _write_weights(tmp_path / "w.json", "protocol_weights_v1")
    rep = trainer.train(golden_cfg(GOLDEN_PILOT), tmp_path / "r", device="cpu", weights=str(wf), store=golden_store)
    assert rep["weights_sha256"] == file_sha256(wf)
    assert load_artifact(tmp_path / "r" / "model.rmf").scope["versions"]["weights_sha256"] == file_sha256(wf)
    assert rep["config_hash"] == GOLDEN_TRAIN_CONFIG_HASH          # the digest is not a config key


# ------------------------------------------------------------------------------------------------ D4: defaults snapshot
def test_defaults_file_is_read_once_per_process(tmp_path):
    p = tmp_path / "defaults.json"
    shutil.copyfile(C.DEFAULTS_PATH, p)
    first = load_config(defaults_path=p)
    first_lookback = first["data"]["lookback"]
    d = json.loads(p.read_text(encoding="utf-8"))
    d["data"]["lookback"] = first_lookback + 7
    d["train"]["a_key_the_schema_does_not_know"] = True           # what broke a running grid
    p.write_text(json.dumps(d), encoding="utf-8")
    later = load_config(defaults_path=p)                           # the snapshot: no ConfigError, same values
    assert later == first and config_hash(later) == config_hash(first)
    # the returned dict is a copy: changing it does not change the snapshot
    C.load_defaults(p)["data"]["lookback"] = -1
    assert C.load_defaults(p)["data"]["lookback"] == first_lookback
    # an explicit reload reads the edited file (and the unknown key is then refused as before)
    assert C.load_defaults(p, reload=True)["data"]["lookback"] == first_lookback + 7
    with pytest.raises(ConfigError, match="a_key_the_schema_does_not_know"):
        load_config(defaults_path=p)


def test_default_defaults_path_is_snapshotted_too(tmp_path, monkeypatch):
    p = tmp_path / "defaults_default.json"
    shutil.copyfile(C.DEFAULTS_PATH, p)
    monkeypatch.setattr(C, "DEFAULTS_PATH", p)
    first = load_config()
    d = json.loads(p.read_text(encoding="utf-8"))
    d["net"]["d_model"] = 4242
    p.write_text(json.dumps(d), encoding="utf-8")
    assert load_config() == first and load_config()["net"]["d_model"] != 4242
