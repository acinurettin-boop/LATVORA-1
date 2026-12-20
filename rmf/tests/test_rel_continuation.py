"""Continuing a trained model through the facade (``rmf.latvora.fine_tune`` / ``update``) for BOTH variants -- the fix of
the REL refusal (the trainer admits ``train.dedupe_bars`` only for a network without context input; the release profile
sets it for both variants, so the facade must switch it off for a REL continuation: ``latvora.continuation_keys``) --
at the default size and at one sized profile; and the ledger feedback wired into the facade and its command line
(``rmf.latvora.feedback``, ``rmf/scripts/latvora.py feedback``).  CPU, a small synthetic hourly store, two epochs.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from rmf import latvora as L
from rmf.artifact import load_artifact
from rmf.config import iso_to_ns
from rmf.ids import MetaTable
from rmf.ledger import Ledger
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars

BAR = 3600.0
SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-02-20T00:00:00+00:00",
         "validation_start": "2015-02-20T00:00:00+00:00", "validation_end": "2015-03-05T00:00:00+00:00"}
NEW = ("2015-03-05T00:00:00+00:00", "2015-04-05T00:00:00+00:00")
EXTRA = {"train.max_epochs": 2, "train.warmup_steps": 5, "train.deterministic": True, "data.batch": 256,
         "train.rel_min_group_rows": 500, "net.rel_min_peers": 3}
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "latvora.py"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("rel_continuation")
    bars, inst = make_synthetic_bars("leadlag", 6, 2300, BAR, 5)
    Store.build(bars, MetaTable.from_dict(inst), name="syn").save(root / "store")
    panels = [{"name": "P-SYN", "path": str(root / "store"), "bar_seconds": BAR}]
    runs = {}
    for name, variant, size in (("self", "SELF", None), ("rel", "REL", None), ("rel_w64", "REL", "w64")):
        runs[name] = L.train(variant, BAR, panels=panels, split=SPLIT, out_dir=root / name, device="cpu", extra=EXTRA,
                             external=True, size=size, preset="core")
    return {"root": root, "store": str(root / "store"), "runs": runs, "sids": inst["truth"]["sids"]}


def test_the_continuation_keys_are_set_for_rel_only():
    assert L.continuation_keys({"net": {"mode": "relational"}, "train": {"dedupe_bars": True}}) == {"train.dedupe_bars": False}
    assert L.continuation_keys({"net": {"mode": "self"}, "train": {"dedupe_bars": True}}) == {}
    assert L.continuation_keys({"net": {"mode": "relational"}, "train": {"dedupe_bars": True}},
                               {"train.dedupe_bars": True}) == {}            # an explicit choice is the caller's
    assert L.continuation_keys({"net": {"mode": "relational"}, "train": {"dedupe_bars": False}}) == {}


@pytest.mark.parametrize("name", ["self", "rel", "rel_w64"])
def test_fine_tune_and_update_produce_children_for_both_variants_and_a_sized_profile(world, tmp_path, name):
    """Deterministic CPU runs: with these settings both continuations pass their gate and write a child."""
    rep = world["runs"][name]
    art = rep["artifact"]
    parent = load_artifact(art)
    keys = {"train.dedupe_bars": False} if parent.variant == "REL" else {}
    ft = L.fine_tune(art, out_dir=tmp_path / "ft", device="cpu", what_is_new="two more epochs",
                     extra={"update.epochs": 2, "update.lr": 0.003})
    assert ft["outcome"] == "fine_tuned" and ft["parent_model_id"] == rep["model_id"] and ft["path_keys"] == keys
    child = load_artifact(ft["artifact_path"])
    assert child.variant == parent.variant and child.parent_model_id == rep["model_id"] and child.update_kind == "fine_tune"
    assert set(child.tensors) == set(parent.tensors) and child.configs["net"] == parent.configs["net"]
    up = L.update(art, out_dir=tmp_path / "up", device="cpu", new_start=NEW[0], new_end=NEW[1],
                  old_eval_start=SPLIT["validation_start"], old_eval_end=SPLIT["validation_end"],
                  extra={"update.epochs": 2, "update.lr": 0.003})
    assert up["outcome"] == "updated" and up["parent_unchanged"] is True and up["path_keys"] == keys
    uc = load_artifact(up["artifact_path"])
    assert uc.variant == parent.variant and uc.parent_model_id == rep["model_id"] and uc.update_kind == "incremental"
    assert load_artifact(art).model_id == rep["model_id"]            # the parent file still verifies, untouched
    json.dumps(ft), json.dumps(up)


def test_a_continuation_that_does_not_pass_the_gate_writes_nothing(world, tmp_path):
    art = world["runs"]["rel"]["artifact"]
    gate = {"update.epochs": 2, "update.lr": 0.003, "update.gate": "se", "update.gate_se_mult": 1e6}
    ft = L.fine_tune(art, out_dir=tmp_path / "ft", device="cpu", what_is_new="unpassable gate", extra=gate)
    assert ft["outcome"] == "parent_kept" and ft.get("artifact_path") is None and ft["path_keys"] == {"train.dedupe_bars": False}
    up = L.update(art, out_dir=tmp_path / "up", device="cpu", new_start=NEW[0], new_end=NEW[1],
                  old_eval_start=SPLIT["validation_start"], old_eval_end=SPLIT["validation_end"], extra=gate)
    assert up["outcome"] == "parent_kept" and up.get("artifact_path") is None


def _cli():
    spec = importlib.util.spec_from_file_location("_rmf_script_latvora_rel_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ledger_feedback_through_the_facade_and_the_command_line(world, tmp_path, capsys):
    rs = world["runs"]["self"]
    ledger = tmp_path / "ledger.sqlite"
    Ledger(ledger).close()
    t0 = iso_to_ns("2015-03-05T00:00:00+00:00")
    for k in range(60):
        t = t0 + k * 6 * 3600 * 10 ** 9
        r = L.predict(rs["artifact"], world["store"], world["sids"], asof=int(t), queries=[[0, 1]], device="cpu",
                      issued_at=int(t) + 60 * 10 ** 9, ledger=ledger, include_distribution=False)
        assert r["ledger"]["n_issued"] == 6
    L.settle(ledger, world["store"])
    rep = L.feedback(rs["artifact"], ledger, tmp_path / "child.rmf", evidence="retrospective")
    assert rep["action"] == "feedback" and rep["schema"] == "rmf-feedback/v1" and rep["decision"] in ("recalibrated",
                                                                                                          "parent_kept")
    assert rep["evidence_class"] == "retrospective" and rep["forward_evidence"] is False
    assert rep["parent"]["model_id"] == rs["model_id"] and rep["evidence"]["model_rows"]["retrospective"] == 360
    assert (tmp_path / "child.rmf").is_file() == (rep["decision"] == "recalibrated")
    live = L.feedback(rs["artifact"], ledger, tmp_path / "child_live.rmf")        # no live row: nothing to learn from
    assert live["decision"] == "parent_kept" and not (tmp_path / "child_live.rmf").exists()
    cli = _cli()
    with pytest.raises(SystemExit) as e:
        cli.main(["feedback", "--help"])
    assert e.value.code == 0 and "ledger" in capsys.readouterr().out
    out = tmp_path / "cli_child.rmf"
    assert cli.main(["feedback", "--parent", rs["out_dir"], "--ledger", str(ledger), "--out", str(out),
                     "--evidence", "retrospective"]) == 0
    got = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert got["decision"] == rep["decision"] and got["parent"]["model_id"] == rs["model_id"]
    for cmd in ("fine-tune-space", "min-history", "validate-store", "evidence"):
        with pytest.raises(SystemExit) as e:
            cli.main([cmd, "--help"])
        assert e.value.code == 0
    capsys.readouterr()
    assert cli.main(["validate-store", "--store", world["store"], "--need", "fit"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert cli.main(["evidence"]) == 0
    ev = json.loads(capsys.readouterr().out)
    assert ev["pretraining"]["status"] == "NONE" and ev["weights_shipped"] is False and "use_ceiling" in ev
