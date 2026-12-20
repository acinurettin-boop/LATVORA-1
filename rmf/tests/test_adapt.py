"""Fine-tuning and adaptation (rmf/adapt.py).

Synthetic market panels (``test_update_grow.market_store``: every market has its own volatility regime); CPU; the
release shape at test size with the class offset and the relational term, plus one small encoder network for the
category embeddings.  Under test, case by case:

(a) ``fine_tune``: a finished run is continued on its OWN spans in a new directory -- epoch 0 is the parent, a child is
    written only if it beats the parent (strict rule / SE gate), the finished run is not touched; ``trainable`` "core" /
    "rel" move only their tensors; an interrupted fine-tune resumes to the same child.
(b) ``unseen_targets``: names what ``api.predict`` warns ``UNSEEN_TARGET`` for, and the category values the artifact does
    not hold; nothing is trained.
(c) ``extend_vocabulary``: appended codes, grown rows, and predictions bit-equal to the parent's for every target; then
    ``fine_tune(rows=...)`` trains only the rows of the new market.
(d) ``init_from_resolution`` / ``train_new_resolution``: the explicit core of the nearest-resolution parent with the same
    feature schema; a clear refusal when the schemas differ.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from rmf import adapt
from rmf import artifact as art
from rmf import trainer
from rmf.adapt import AdaptError, extend_vocabulary, fine_tune, init_from_resolution, train_new_resolution, unseen_targets
from rmf.api import Query, predict
from rmf.calibration import ProtocolWeights
from rmf.config import iso_to_ns, load_config
from rmf.ids import CATEGORY_FIELDS
from rmf.registry import Registry, candidate_entry
from rmf.update import UpdateError
from test_trainer import WEIGHTS as ENC_WEIGHTS
from test_trainer import make_cfg
from test_update_gate import PANEL, SPLIT, WEIGHTS, gate_cfg
from test_update_grow import CRYPTO, EQUITY, REL, market_store

FX = ("F", 3, "fx", "FX24", 0.6)               # the NEW market: its own regime, autocorrelated returns
NEW_CRYPTO = ("N", 1, "crypto", "24x7", 0.0)   # a new instrument of a KNOWN market
ASOF = "2016-04-20T00:00:00+00:00"
QS = [Query(0, 1), Query(0, 3), Query(1, 1)]
HOUR = 3600.0
PANEL_H, PANEL_M = "P-HOUR", "P-M15"
WEIGHTS_H = ProtocolWeights({(p, d, h): 1.0 for p in (PANEL_H, PANEL_M) for d, h in ((0, 1), (0, 3), (1, 1))})
SPLIT_H = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-01-28T00:00:00+00:00",
           "validation_start": "2015-01-28T00:00:00+00:00", "validation_end": "2015-02-10T00:00:00+00:00"}
SPLIT_M = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-01-08T00:00:00+00:00",
           "validation_start": "2015-01-08T00:00:00+00:00", "validation_end": "2015-01-11T00:00:00+00:00"}


def mk_cfg(command="adapt", **extra) -> dict:
    """The release shape at test size with the class offset (L30) and the relational term (L33)."""
    return gate_cfg(command=command, **{"net__scale_class": True, **REL, **extra})


def res_cfg(panel: str, bar_seconds: float, split: dict, **extra) -> dict:
    """The training config of a member of another resolution (same features and network keys)."""
    cfg = json.loads(json.dumps(mk_cfg("train", artifact__schema="v2", **extra)))
    cfg["panels"][0].update(name=panel, bar_seconds=bar_seconds)
    cfg["split"] = dict(split)
    return load_config(cfg, command="train")


def _triples(preds):
    return [(p.status, p.forecast.weights, p.forecast.loc, p.forecast.scale, p.numbers) for p in preds]


def _sids(store, prefix: str) -> list[str]:
    return sorted(s for s in store.streams if s.startswith(prefix))


def _listing(d) -> dict:
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(d.iterdir())}


@pytest.fixture(scope="module")
def stores():
    a = market_store(1, [CRYPTO, EQUITY], name="a")
    b = market_store(1, [CRYPTO, EQUITY, FX, NEW_CRYPTO], name="b")
    assert a.meta.vocab["asset_class"] == ["crypto", "equity"] and b.meta.vocab["asset_class"] == ["crypto", "equity", "fx"]
    for sid in a.streams:                                            # the common streams are the same bars in both stores
        assert np.array_equal(a.data(sid).ohlcv, b.data(sid).ohlcv)
    return {"a": a, "b": b}


@pytest.fixture(scope="module")
def base(stores, tmp_path_factory):
    """A FINISHED, deliberately under-trained run (one epoch; schema v1): the parent of the fine-tunes of case (a)."""
    root = tmp_path_factory.mktemp("adapt_a")
    rep = trainer.train(mk_cfg("train", train__max_epochs=1), root / "p", device="cpu", weights=WEIGHTS, store=stores["a"])
    parent = root / "p" / "model.rmf"
    return {"root": root, "parent": parent, "sha": art.file_sha256(parent), "report": rep, "listing": _listing(root / "p")}


@pytest.fixture(scope="module")
def trained(stores, tmp_path_factory):
    """A schema-v2 parent trained on the two known markets: the parent of cases (b), (c) and (d)."""
    root = tmp_path_factory.mktemp("adapt_c")
    trainer.train(mk_cfg("train", artifact__schema="v2", train__max_epochs=5), root / "p", device="cpu", weights=WEIGHTS,
                  store=stores["a"])
    parent = root / "p" / "model.rmf"
    a = art.load_artifact(parent)
    assert a.tensors["scale_branch.class_w"][1:].any() and a.tensors["xs.B"][1:].any()        # both blocks are trained
    return {"root": root, "parent": parent, "sha": art.file_sha256(parent)}


FT = dict(update__lr=3e-3, update__epochs=4)
WHAT = "four more epochs at the same learning rate"


@pytest.fixture(scope="module")
def tuned(stores, base):
    """The reference fine-tune of the under-trained parent (in-memory store; the config's own split is NOT the parent's)."""
    cfg = json.loads(json.dumps(mk_cfg(**FT)))
    cfg["split"]["train_end"] = cfg["split"]["validation_start"] = "2015-05-01T00:00:00+00:00"     # ignored: the parent's spans
    out = base["root"] / "ft"
    rep = fine_tune(base["parent"], cfg, out, device="cpu", what_is_new=WHAT, store=stores["a"], weights=WEIGHTS)
    return rep, out, cfg


# ================================================================================================ (a) fine-tune
@pytest.mark.parametrize("options", [
    {"calibration__method": "stack_loglinear", "calibration__stack_min_rows": 16},
    {"calibration__method": "sigma_scale", "calibration__group_by": "calendar"},
])
def test_fine_tune_preserves_both_artifacts_calibrated_scores(stores, tmp_path, options):
    parent = tmp_path / "p"
    base = trainer.train(mk_cfg("train", train__max_epochs=1, **options), parent,
                         device="cpu", weights=WEIGHTS, store=stores["a"])
    child = tmp_path / "ft"
    rep = fine_tune(parent / "model.rmf", mk_cfg(**FT, **options), child, device="cpu",
                    what_is_new=WHAT, store=stores["a"], weights=WEIGHTS)
    assert rep["outcome"] == "fine_tuned"
    final = json.loads((child / "training.json").read_text(encoding="utf-8"))
    assert rep["selection_block"]["before"]["score_calibrated"] == pytest.approx(base["selection"]["calibrated_score"], rel=1e-9)
    assert rep["selection_block"]["after"]["score_calibrated"] == pytest.approx(final["selection"]["calibrated_score"], rel=1e-9)


def test_fine_tune_gate_rejects_mismatched_targets_on_the_same_asof(stores, base, tmp_path, monkeypatch):
    original = adapt.selection_pass
    calls = 0

    def change_candidate(*args, **kwargs):
        nonlocal calls
        out = original(*args, **kwargs)
        calls += 1
        if calls == 2:
            out["rows"]["sid"][0] = "different-target"
        return out

    monkeypatch.setattr(adapt, "selection_pass", change_candidate)
    out = tmp_path / "ft"
    with pytest.raises(AdaptError, match="different rows"):
        fine_tune(base["parent"], mk_cfg(update__gate="se", **FT), out, device="cpu",
                  what_is_new=WHAT, store=stores["a"], weights=WEIGHTS)
    assert not (out / "model.rmf").exists()


def test_fine_tune_continues_a_finished_run_on_its_own_spans(stores, base, tuned):
    rep, out, _ = tuned
    parent, child = art.load_artifact(base["parent"]), art.load_artifact(out / "model.rmf")
    print("fine-tune of a one-epoch parent: selection " + " -> ".join(f"{h['selection_score']:.5f}" for h in rep["history"]))
    assert rep["outcome"] == "fine_tuned" and rep["kind"] == "fine_tune" and rep["what_is_new"] == WHAT
    # epoch 0 IS the parent: the score its own training reported for its selection span, on the same data
    assert rep["history"][0]["candidate"] == "parent" and rep["same_data"] is True
    assert rep["history"][0]["selection_score"] == base["report"]["selection"]["raw_score"]
    assert rep["selection_block"]["before"]["score"] == base["report"]["selection"]["raw_score"]
    assert rep["selection_block"]["after"]["score"] < rep["selection_block"]["before"]["score"] and rep["best_epoch"] >= 1
    assert rep["selection_block"]["is_test_set"] is False and rep["selection_block"]["improved"] is True
    # the spans are the parent's own, whatever split the config holds
    p_split = parent.configs["split"]
    assert child.configs["split"] == p_split == {k: SPLIT[k] for k in adapt.SPLIT_KEYS}
    assert rep["spans"]["train"] == parent.scope["train_span"] == child.scope["train_span"]
    assert rep["spans"]["selection"] == parent.scope["selection_span"] == child.scope["selection_span"]
    assert rep["spans"]["train"] == [iso_to_ns(p_split["train_start"]), iso_to_ns(p_split["train_end"])]
    # lineage
    assert child.model_id == rep["child_model_id"] != parent.model_id and child.parent_model_id == parent.model_id
    assert child.update_kind == "fine_tune" and child.scope["validated"] == [] and not child.is_v2
    assert child.scope["parent_validated"] == parent.scope["validated"] and child.scope["fine_tune"]["same_data"] is True
    ft = child.configs["fine_tune"]
    assert ft["what_is_new"] == WHAT and ft["parent_model_id"] == parent.model_id
    assert ft["settings"] == {"lr": 3e-3, "epochs": 4, "seed": 11, "trainable": "all"} == rep["settings"]
    assert child.configs["net"] == parent.configs["net"] and child.configs["cat_vocab"] == stores["a"].meta.vocab
    assert child.scope["data_versions"] == {"train": rep["data_version"], "parent_train": rep["parent_data_version"]}
    assert rep["trainable"]["all_tensors"] is True and rep["growth"] is None and rep["gate"] is None
    assert any(child.tensors[k].tobytes() != v.tobytes() for k, v in parent.tensors.items())
    # report / registry
    assert json.loads((out / "fine_tune.json").read_text(encoding="utf-8")) == rep
    assert rep["registry_entry"] == candidate_entry(out / "model.rmf") and rep["registry_entry"]["update_kind"] == "fine_tune"
    assert rep["registered"] is False and rep["promoted"] is False and rep["validated"] == []
    # the finished run was only read: same bytes, same files, same modification times
    assert rep["parent_unchanged"] is True and art.file_sha256(base["parent"]) == base["sha"]
    assert _listing(base["root"] / "p") == base["listing"]
    # ... and it can still not be extended in place: more training is a fine-tune in a NEW directory
    for epochs, msg in ((1, "never extended"), (5, "config hash mismatch")):     # its own config / one asking for more epochs
        with pytest.raises(trainer.TrainingError, match=msg):
            trainer.train(mk_cfg("train", train__max_epochs=epochs), base["root"] / "p", device="cpu", weights=WEIGHTS,
                          store=stores["a"], resume=True)
    assert _listing(base["root"] / "p") == base["listing"]


def test_fine_tune_refusals(stores, base, tuned, tmp_path):
    _, out, cfg = tuned
    kw = dict(device="cpu", store=stores["a"], weights=WEIGHTS)
    with pytest.raises(FileExistsError):
        fine_tune(base["parent"], cfg, out, what_is_new=WHAT, **kw)
    with pytest.raises(AdaptError, match="never extended"):
        fine_tune(base["parent"], cfg, out, what_is_new=WHAT, resume=True, **kw)
    with pytest.raises(AdaptError, match="what_is_new"):
        fine_tune(base["parent"], cfg, tmp_path / "x", what_is_new="  ", **kw)
    with pytest.raises(AdaptError, match="trainable must be one of"):
        fine_tune(base["parent"], cfg, tmp_path / "x", what_is_new=WHAT, trainable="mlp", **kw)
    with pytest.raises(FileNotFoundError):
        fine_tune(tmp_path / "none.rmf", cfg, tmp_path / "x", what_is_new=WHAT, **kw)
    # the contract of the parent holds as for an update (AdaptError is an UpdateError)
    assert issubclass(AdaptError, UpdateError)
    with pytest.raises(UpdateError, match="architecture must be identical"):
        fine_tune(base["parent"], mk_cfg(net__scale_hidden=48, **FT), tmp_path / "x", what_is_new=WHAT, **kw)
    with pytest.raises(UpdateError, match="cannot change"):
        fine_tune(base["parent"], mk_cfg(data__horizon_max=5, **FT), tmp_path / "x", what_is_new=WHAT, **kw)
    with pytest.raises(UpdateError, match="feature config differs"):
        fine_tune(base["parent"], mk_cfg(feature__vol_estimator="yang_zhang", **FT), tmp_path / "x", what_is_new=WHAT, **kw)
    # rows need a recorded vocabulary (this parent is schema v1)
    with pytest.raises(AdaptError, match="records its vocabulary"):
        fine_tune(base["parent"], cfg, tmp_path / "x", what_is_new=WHAT, trainable="core",
                  rows={"asset_class": ["crypto"]}, **kw)
    assert not (tmp_path / "x").exists() or not any((tmp_path / "x").iterdir())
    assert art.file_sha256(base["parent"]) == base["sha"]


def test_a_fine_tune_that_does_not_beat_the_parent_writes_nothing(stores, base, tmp_path):
    rep = fine_tune(base["parent"], mk_cfg(update__lr=1e-30, update__epochs=2), tmp_path / "k", device="cpu",
                    what_is_new="nothing can move", store=stores["a"], weights=WEIGHTS)
    assert rep["outcome"] == "parent_kept" and rep["child_model_id"] is None and rep["artifact_path"] is None
    assert not (tmp_path / "k" / "model.rmf").exists() and rep["registry_entry"] is None and rep["best_epoch"] == 0
    assert rep["selection_block"]["after"] == rep["selection_block"]["before"] and rep["epochs_run"] == 2
    assert json.loads((tmp_path / "k" / "fine_tune.json").read_text(encoding="utf-8")) == rep
    assert art.file_sha256(base["parent"]) == base["sha"]


def test_se_gate_of_a_fine_tune(stores, base, tuned, tmp_path):
    ref, _, _ = tuned
    kw = dict(device="cpu", what_is_new=WHAT, store=stores["a"], weights=WEIGHTS)
    hi = fine_tune(base["parent"], mk_cfg(update__gate="se", update__gate_se_mult=1e6, **FT), tmp_path / "hi", **kw)
    g = hi["gate"]
    assert hi["outcome"] == "parent_kept" and g["promoted"] is False and g["candidate_epoch"] == ref["best_epoch"] >= 1
    assert g["selection"]["pass"] is False and "selection block" in g["reason"] and not (tmp_path / "hi" / "model.rmf").exists()
    # the statistic is the difference of the two selection scores, on the same rows
    assert g["selection"]["mean_delta"] == pytest.approx(ref["selection_block"]["change"], abs=1e-9)
    assert g["selection"]["rows"] == sum(ref["selection_block"]["before"]["rows"].values()) and g["selection"]["clusters"] > 30
    lo = fine_tune(base["parent"], mk_cfg(update__gate="se", update__gate_se_mult=1.0, **FT), tmp_path / "lo", **kw)
    print(f"fine-tune SE gate: delta {lo['gate']['selection']['mean_delta']:+.5f} +- {lo['gate']['selection']['se']:.5f}")
    assert lo["outcome"] == "fine_tuned" and lo["gate"]["promoted"] is True and lo["gate"]["selection"]["pass"] is True
    assert lo["gate"]["selection"]["mean_delta"] < -lo["gate"]["selection"]["se"] < 0
    child = art.load_artifact(tmp_path / "lo" / "model.rmf")
    assert child.configs["fine_tune"]["settings"]["gate"] == {"mode": "se", "se_mult": 1.0, "block_days": 0}
    assert adapt.one_sided_gate({"mean_delta": -0.01, "se": 0.004, "clusters": 9, "rows": 90}, 2.0)["pass"] is True
    assert adapt.one_sided_gate({"mean_delta": -0.01, "se": 0.004, "clusters": 9, "rows": 90}, 2.5)["pass"] is False
    assert adapt.one_sided_gate({"mean_delta": -0.01, "se": float("nan"), "clusters": 1, "rows": 9}, 0.0)["pass"] is False


def test_trainable_core_and_rel_move_only_their_tensors(stores, base, tmp_path):
    parent = art.load_artifact(base["parent"])
    explicit = {"head.shape_lin.weight", "head.shape_lin.bias", "scale_branch.skip_w", "scale_branch.class_w", "xs.B"}
    for mode, moved in (("core", explicit), ("rel", {"xs.B"})):
        rep = fine_tune(base["parent"], mk_cfg(update__lr=1e-2, update__epochs=4, update__anchor_l2=1e-4, train__ema_decay=0.9),
                        tmp_path / mode, device="cpu", what_is_new=f"{mode} only", trainable=mode, store=stores["a"],
                        weights=WEIGHTS)
        assert rep["outcome"] == "fine_tuned", mode
        assert set(rep["trainable"]["tensors"]) == moved and rep["trainable"]["mode"] == mode
        child = art.load_artifact(tmp_path / mode / "model.rmf")
        for k, v in parent.tensors.items():
            if k in moved:
                assert child.tensors[k].tobytes() != v.tobytes(), (mode, k)          # trained
            else:
                assert child.tensors[k].tobytes() == v.tobytes(), (mode, k)          # byte-equal to the parent
        assert not child.tensors["xs.B"][0].any()                                    # the UNKNOWN market: never a loading
        assert child.configs["fine_tune"]["settings"]["trainable"] == mode
        assert child.configs["fine_tune"]["settings"]["anchor_l2"] == 1e-4
        tj = json.loads((tmp_path / mode / "training.json").read_text(encoding="utf-8"))
        assert set(tj["trainable"]["tensors"]) == moved and set(tj["anchor"]["tensors"]) == explicit
    # the config key is the fallback of the argument
    cfg_core = fine_tune(base["parent"], mk_cfg(update__trainable="core", update__lr=1e-2, update__epochs=2),
                         tmp_path / "cfg_core", device="cpu", what_is_new="core by config", store=stores["a"], weights=WEIGHTS)
    assert cfg_core["trainable"]["mode"] == "core" and set(cfg_core["trainable"]["tensors"]) == explicit


def test_an_interrupted_fine_tune_resumes_to_the_same_child(stores, base, tuned, tmp_path):
    ref, _, cfg = tuned
    kw = dict(device="cpu", what_is_new=WHAT, store=stores["a"], weights=WEIGHTS)
    part = fine_tune(base["parent"], cfg, tmp_path / "r", hooks={"stop_after_epoch": 2}, **kw)
    assert part["outcome"] == "interrupted" and part["child_model_id"] is None and not (tmp_path / "r" / "model.rmf").exists()
    done = fine_tune(base["parent"], cfg, tmp_path / "r", resume=True, **kw)
    assert done["outcome"] == "fine_tuned" and done["child_model_id"] == ref["child_model_id"]
    assert [h["selection_score"] for h in done["history"]] == [h["selection_score"] for h in ref["history"]]
    a, b = art.load_artifact(tmp_path / "r" / "model.rmf"), art.load_artifact(ref["artifact_path"])
    assert all(a.tensors[k].tobytes() == b.tensors[k].tobytes() for k in b.tensors) and a.calibration == b.calibration


def test_command_line_fine_tune_registers_a_candidate_and_never_promotes(stores, base, tmp_path, capsys):
    stores["a"].save(tmp_path / "store")
    exp = json.loads(json.dumps(mk_cfg(**FT)))
    exp["panels"][0]["path"] = str(tmp_path / "store")
    (tmp_path / "exp.json").write_text(json.dumps(exp), encoding="utf-8")
    (tmp_path / "w.json").write_text(json.dumps({"version": "protocol_weights_v1",
                                                 "cells": {PANEL: {"0,1": 1.0, "0,3": 1.0, "1,1": 1.0}}}), encoding="utf-8")
    reg = tmp_path / "registry"
    code = adapt.main(["fine-tune", "--parent", str(base["parent"]), "--config", str(tmp_path / "exp.json"), "--out",
                       str(tmp_path / "cli"), "--device", "cpu", "--what-is-new", "from the command line", "--trainable",
                       "core", "--weights", str(tmp_path / "w.json"), "--set", "update.epochs=3", "--register", str(reg),
                       "--actor", "cli", "--tag", "system=test"])
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    rep = json.loads((tmp_path / "cli" / "fine_tune.json").read_text(encoding="utf-8"))
    assert code == 0 and line["outcome"] == rep["outcome"] == "fine_tuned" and line["child_model_id"] == rep["child_model_id"]
    assert rep["trainable"]["mode"] == "core" and rep["settings"]["epochs"] == 3 and rep["what_is_new"] == "from the command line"
    # the store read from disk is the cut store: not the in-memory store the parent was trained on (said, not refused)
    assert line["same_data"] is False and any("differs from the parent's" in w for w in rep["warnings"])
    entries = Registry(reg).entries()
    assert line["registry"] == {"dir": str(reg), "id": rep["child_model_id"], "status": "candidate", "variant": "REL",
                                "slot": "86400"}
    assert len(entries) == 1 and entries[0]["update_kind"] == "fine_tune" and entries[0]["registered_by"] == "cli"
    assert Registry(reg).champions() == {} and art.load_artifact(tmp_path / "cli" / "model.rmf").meta["system"] == "test"
    # a second run into the same directory is refused with a non-zero exit code
    assert adapt.main(["fine-tune", "--parent", str(base["parent"]), "--config", str(tmp_path / "exp.json"), "--out",
                       str(tmp_path / "cli"), "--device", "cpu", "--what-is-new", "again"]) == 1
    assert len(Registry(reg).entries()) == 1 and art.file_sha256(base["parent"]) == base["sha"]


# ================================================================================================ (b) new instruments
def test_unseen_targets_names_what_the_api_warns_and_trains_nothing(stores, trained, tmp_path):
    b = stores["b"]
    known, new_inst, new_mkt = _sids(b, "C")[0], _sids(b, "N")[0], _sids(b, "F")[0]
    targets = [known, new_inst, new_mkt, "GHOST@86400.0"]
    before = _listing(trained["root"] / "p")
    rep = unseen_targets(trained["parent"], targets, b)
    rows = {r["target"]: r for r in rep["targets"]}
    assert [rows[t]["case"] for t in targets] == ["seen", "b_new_instrument", "c_new_market", "b_new_instrument"]
    assert rep["unseen_targets"] == [new_inst, new_mkt, "GHOST@86400.0"] and rep["new_market_targets"] == [new_mkt]
    assert rows[new_mkt]["unknown_categories"] == {"asset_class": "fx", "calendar_id": "FX24"}
    assert rows[new_inst]["unknown_categories"] == {} and rows["GHOST@86400.0"]["metadata_known"] is False
    assert rep["new_values"] == {"asset_class": ["fx"], "calendar_id": ["FX24"]} == adapt.new_category_values(trained["parent"], b)
    assert rep["trained"] is False and rep["vocabulary_recorded"] is True
    # the same rule as the API: UNSEEN_TARGET is warned for exactly the targets the helper calls unseen
    preds = predict(trained["parent"], b, targets[:3], None, asof=ASOF, queries=QS[:1], device="cpu")
    assert [p.status for p in preds] == ["OK"] * 3
    assert ["UNSEEN_TARGET" in p.forecast.warnings for p in preds] == [rows[t]["unseen"] for t in targets[:3]]
    # a store directory is enough (only its metadata is read); nothing was written next to the parent
    b.save(tmp_path / "store_b")
    from_dir = unseen_targets(trained["parent"], targets, tmp_path / "store_b", asof=ASOF)
    assert from_dir["targets"] == rep["targets"] and from_dir["asof"] == iso_to_ns(ASOF)
    assert _listing(trained["root"] / "p") == before and art.file_sha256(trained["parent"]) == trained["sha"]
    assert unseen_targets(trained["parent"], [known], stores["a"])["unseen_targets"] == []
    assert adapt.new_category_values(trained["parent"], stores["a"]) == {}
    assert adapt.main(["unseen", "--parent", str(trained["parent"]), "--store", str(tmp_path / "store_b"), "--targets",
                       known, new_mkt]) == 0


# ================================================================================================ (c) new market
def test_vocabulary_extension_keeps_every_prediction_bit_equal(stores, trained, tmp_path):
    a, b = stores["a"], stores["b"]
    parent = art.load_artifact(trained["parent"])
    rep = extend_vocabulary(trained["parent"], tmp_path / "v" / "model.rmf", what_is_new="the FX market", store=b)
    child = art.load_artifact(tmp_path / "v" / "model.rmf")
    assert rep["outcome"] == "extended" and rep["added"] == {"asset_class": ["fx"], "calendar_id": ["FX24"]}
    # existing codes are unchanged: the old vocabulary is a prefix of the new one
    for f in CATEGORY_FIELDS:
        assert child.cat_vocab[f][:len(parent.cat_vocab[f])] == parent.cat_vocab[f]
    assert child.cat_vocab["asset_class"] == ["crypto", "equity", "fx"] and child.cat_vocab["calendar_id"][-1] == "FX24"
    assert child.configs["net"]["cat_vocab_sizes"] == [4, 2, 4, 2, 2] and parent.configs["net"]["cat_vocab_sizes"] == [3, 2, 3, 2, 2]
    # the code-indexed tensors grew by one row; every old row and every other tensor is byte-equal
    assert rep["grown"] == {
        "scale_branch.class_w": {"field": "asset_class", "rows_before": 3, "rows_after": 4, "new_rows": "copy_of_unknown_row",
                                 "new_rows_all_zero": True},
        "xs.B": {"field": "calendar_id", "rows_before": 3, "rows_after": 4, "new_rows": "zero", "new_rows_all_zero": True}}
    for k, v in parent.tensors.items():
        got = child.tensors[k][:v.shape[0]] if k in rep["grown"] else child.tensors[k]
        assert got.tobytes() == v.tobytes(), k
    assert set(child.tensors) == set(parent.tensors)
    # lineage: a new id that proves nothing by itself; the parent is untouched; nothing was trained
    assert child.parent_model_id == parent.model_id and child.update_kind == "vocab_extension" and child.is_v2
    assert child.scope["validated"] == [] and child.scope["supported"] == parent.scope["supported"]
    assert child.calibration == parent.calibration and child.configs["split"] == parent.configs["split"]
    assert child.configs["vocab_extension"]["what_is_new"] == "the FX market" and rep["trained"] is False
    assert child.scope["seen_economic_ids"] == parent.scope["seen_economic_ids"]
    assert rep["registry_entry"] == candidate_entry(tmp_path / "v" / "model.rmf") and rep["parent_unchanged"] is True
    assert art.file_sha256(trained["parent"]) == trained["sha"]
    # predictions: every target of the extended store -- the two known markets, the new instrument, the NEW market --
    # gets the parent's numbers, bit for bit (lists of Python floats)
    targets = sorted(b.streams)
    pp = predict(trained["parent"], b, targets, None, asof=ASOF, queries=QS, device="cpu")
    pc = predict(tmp_path / "v" / "model.rmf", b, targets, None, asof=ASOF, queries=QS, device="cpu")
    assert all(p.status == "OK" for p in pp) and len(pp) == 13 * 3
    assert _triples(pp) == _triples(pc)
    assert _triples(predict(trained["parent"], a, sorted(a.streams), None, asof=ASOF, queries=QS, device="cpu")) == \
        _triples(predict(tmp_path / "v" / "model.rmf", a, sorted(a.streams), None, asof=ASOF, queries=QS, device="cpu"))
    # explicit values: appended in the order given, duplicates and known values dropped; nothing new -> no file
    r2 = extend_vocabulary(trained["parent"], tmp_path / "v2.rmf", what_is_new="two calendars",
                           add={"calendar_id": ["XLON", "24x7", "XLON", "XTKS"]}, init="zero")
    assert r2["added"] == {"calendar_id": ["XLON", "XTKS"]} and list(r2["grown"]) == ["xs.B"]
    assert art.load_artifact(tmp_path / "v2.rmf").tensors["xs.B"].shape[0] == 5
    r3 = extend_vocabulary(trained["parent"], tmp_path / "v3.rmf", what_is_new="nothing", store=a)
    assert r3["outcome"] == "parent_kept" and r3["artifact_path"] is None and not (tmp_path / "v3.rmf").exists()
    # refusals
    with pytest.raises(FileExistsError):
        extend_vocabulary(trained["parent"], tmp_path / "v2.rmf", what_is_new="again", store=b)
    with pytest.raises(AdaptError, match="exactly one of"):
        extend_vocabulary(trained["parent"], tmp_path / "x.rmf", what_is_new="x")
    with pytest.raises(AdaptError, match="unknown category field"):
        extend_vocabulary(trained["parent"], tmp_path / "x.rmf", what_is_new="x", add={"venue": ["V"]})
    with pytest.raises(AdaptError, match="what_is_new"):
        extend_vocabulary(trained["parent"], tmp_path / "x.rmf", what_is_new="", store=b)
    assert not (tmp_path / "x.rmf").exists()


def test_new_rows_copy_the_unknown_row_so_the_new_market_is_served_as_before(stores, trained, tmp_path):
    """A parent whose UNKNOWN class row is NOT zero (as after training on rows of an unknown class): the two initial
    values of the new rows differ, and only the default keeps the new market's numbers."""
    b = stores["b"]
    p = art.load_artifact(trained["parent"])
    tensors = {k: v.copy() for k, v in p.tensors.items()}
    tensors["scale_branch.class_w"][0] = np.linspace(0.3, -0.2, tensors["scale_branch.class_w"].shape[1], dtype=np.float32)
    art.save_artifact(tmp_path / "p.rmf", kind=p.kind, tensors=tensors, configs=p.configs, scope=p.scope,
                      calibration=p.calibration, meta=p.meta, schema="v2", v2=art.v2_fields_of(p))
    known, new = _sids(b, "C") + _sids(b, "E"), _sids(b, "F")

    def run(path, targets):
        return _triples(predict(path, b, targets, None, asof=ASOF, queries=QS, device="cpu"))

    ru = extend_vocabulary(tmp_path / "p.rmf", tmp_path / "unknown.rmf", what_is_new="fx", store=b)
    rz = extend_vocabulary(tmp_path / "p.rmf", tmp_path / "zero.rmf", what_is_new="fx", store=b, init="zero")
    assert ru["grown"]["scale_branch.class_w"]["new_rows_all_zero"] is False and rz["grown"]["scale_branch.class_w"]["new_rows"] == "zero"
    assert np.array_equal(art.load_artifact(tmp_path / "unknown.rmf").tensors["scale_branch.class_w"][3], tensors["scale_branch.class_w"][0])
    assert run(tmp_path / "unknown.rmf", known + new) == run(tmp_path / "p.rmf", known + new)       # everything, bit-equal
    assert run(tmp_path / "zero.rmf", known) == run(tmp_path / "p.rmf", known)                       # the known markets
    assert run(tmp_path / "zero.rmf", new) != run(tmp_path / "p.rmf", new)                           # ... not the new one


def test_vocabulary_extension_of_an_encoder_network_and_its_refusals(stores, base, tmp_path):
    """The category embeddings of an encoder network: the target's AND the contexts' codes select rows."""
    a, b = stores["a"], stores["b"]
    # an ENCODER network (the pilot family B, removed in the network phase): asked for explicitly
    trainer.train(make_cfg("<memory>", epochs=1, family="B", mode="relational", artifact__schema="v2"), tmp_path / "enc",
                  device="cpu", weights=ENC_WEIGHTS, store=a)
    enc = tmp_path / "enc" / "model.rmf"
    qs = [Query(1, 1), Query(0, 1)]
    ru = extend_vocabulary(enc, tmp_path / "eu.rmf", what_is_new="fx", store=b)
    rz = extend_vocabulary(enc, tmp_path / "ez.rmf", what_is_new="fx", store=b, init="zero")
    assert set(ru["grown"]) == {"encoder.cat_emb.0.weight", "encoder.cat_emb.2.weight"}
    assert all(g["new_rows"] == "copy_of_unknown_row" and not g["new_rows_all_zero"] for g in ru["grown"].values())
    assert adapt.vocab_indexed_tensors(art.load_artifact(enc).tensors, {}) == {
        f"encoder.cat_emb.{i}.weight": f for i, f in enumerate(CATEGORY_FIELDS)}
    known, new = _sids(b, "C")[:2] + _sids(b, "E")[:1], _sids(b, "F")[:1]

    def run(path, targets, ctx):
        return _triples(predict(path, b, targets, ctx, asof=ASOF, queries=qs, device="cpu"))

    # default: every target with every context (the new market's streams are context of the known targets)
    assert run(tmp_path / "eu.rmf", known + new, None) == run(enc, known + new, None)
    # zero rows: bit-equal while no stream of the new market is read; with one in the context the numbers move
    ctx_known = sorted(a.streams)
    assert run(tmp_path / "ez.rmf", known, ctx_known) == run(enc, known, ctx_known)
    assert run(tmp_path / "ez.rmf", known, None) != run(enc, known, None)
    assert rz["init"] == "zero" and all(g["new_rows_all_zero"] for g in rz["grown"].values())
    # a schema-v1 artifact does not own its vocabulary; an unknown init
    with pytest.raises(AdaptError, match="schema-v2 parent"):
        extend_vocabulary(base["parent"], tmp_path / "x.rmf", what_is_new="fx", store=b)
    with pytest.raises(AdaptError, match="init must be one of"):
        extend_vocabulary(enc, tmp_path / "x.rmf", what_is_new="fx", store=b, init="random")
    with pytest.raises(AdaptError, match="no category vocabulary"):
        adapt.new_category_values(base["parent"], b)
    # the command line registers the child as a candidate and never promotes
    reg = tmp_path / "registry"
    assert adapt.main(["extend-vocab", "--parent", str(enc), "--out", str(tmp_path / "cli.rmf"), "--what-is-new", "cli",
                       "--add", "calendar_id=XLON", "--register", str(reg), "--actor", "tester"]) == 0
    entries = Registry(reg).entries()
    assert len(entries) == 1 and entries[0]["update_kind"] == "vocab_extension" and entries[0]["status"] == "candidate"
    assert Registry(reg).champions() == {} and entries[0]["registered_by"] == "tester"


def test_only_the_rows_of_the_new_market_train(stores, trained, tmp_path):
    b = stores["b"]
    rep_v = extend_vocabulary(trained["parent"], tmp_path / "v.rmf", what_is_new="the FX market", store=b)
    v = art.load_artifact(tmp_path / "v.rmf")
    # the new market's class offset trains; its relational loading does not: FX24 is not admitted by the parent's REL
    # acceptance policy (rmf.rel_acceptance; inferred here from the non-zero loadings), so admitting it is a
    # new stage-C run, never a fine-tune (refused below)
    rows = {"asset_class": ["fx"]}
    kw = dict(device="cpu", store=b, weights=WEIGHTS)
    cfg = dict(artifact__schema="v2", update__lr=1e-2, update__epochs=5, update__anchor_l2=1e-4,
               update__min_history_bars=150)       # the synthetic FX streams hold 180 bars (default floor 200)
    with pytest.raises(AdaptError, match="min_history_bars"):
        fine_tune(tmp_path / "v.rmf", mk_cfg(**{**cfg, "update__min_history_bars": 500}), tmp_path / "short",
                  what_is_new="too short", trainable="core", rows=rows, **kw)
    for name, extra in (("plain", {}), ("ema", {"train__ema_decay": 0.9, "train__weight_decay": 0.05})):
        rep = fine_tune(tmp_path / "v.rmf", mk_cfg(**cfg, **extra), tmp_path / name, what_is_new="train the FX rows",
                        trainable="core", rows=rows, **kw)
        print(f"new-market rows ({name}): selection " + " -> ".join(f"{h['selection_score']:.5f}" for h in rep["history"]))
        assert rep["outcome"] == "fine_tuned" and rep["same_data"] is False and rep["best_epoch"] >= 1
        assert rep["trainable"] == {"mode": "core", "tensors": ["scale_branch.class_w"], "all_tensors": False,
                                    "rows": {"scale_branch.class_w": [3]}, "parent_calibration_kept": True}
        assert art.load_artifact(tmp_path / name / "model.rmf").calibration == v.calibration   # known numbers kept
        assert rep["rel_acceptance"]["inferred"] is True and "FX24" in rep["rel_acceptance"]["pinned"]
        child = art.load_artifact(tmp_path / name / "model.rmf")
        for k, t in v.tensors.items():
            if k == "scale_branch.class_w":
                assert child.tensors[k][:3].tobytes() == t[:3].tobytes(), k        # every other row: byte-equal
            else:
                assert child.tensors[k].tobytes() == t.tobytes(), k                # every other tensor: byte-equal
        assert child.tensors["scale_branch.class_w"][3].any()                      # the new class offset left zero
        assert child.parent_model_id == v.model_id and child.update_kind == "fine_tune" and child.cat_vocab == v.cat_vocab
        assert child.configs["fine_tune"]["settings"]["rows"] == rows and child.configs["fine_tune"]["settings"]["anchor_l2"] == 1e-4
        assert sorted(child.scope["seen_economic_ids"]) != sorted(v.scope["seen_economic_ids"])     # the new streams were read
        assert any("differs from the parent's" in w for w in rep["warnings"])
    # the loading of the new market: not admitted, refused -- with the relational block alone and with the core
    for mode, r in (("rel", {"calendar_id": ["FX24"]}), ("core", {"asset_class": ["fx"], "calendar_id": ["FX24"]})):
        with pytest.raises(AdaptError, match=r"\['FX24'\] are not admitted"):
            fine_tune(tmp_path / "v.rmf", mk_cfg(**cfg), tmp_path / f"rel_{mode}", what_is_new="FX loading",
                      trainable=mode, rows=r, **kw)
    # refusals: a value the vocabulary does not hold, a field without a code-indexed tensor in the set
    with pytest.raises(AdaptError, match="extend_vocabulary first"):
        fine_tune(tmp_path / "v.rmf", mk_cfg(**cfg), tmp_path / "x", what_is_new="x", trainable="core",
                  rows={"calendar_id": ["XLON"]}, **kw)
    with pytest.raises(AdaptError, match="no tensor indexed by these fields"):
        fine_tune(tmp_path / "v.rmf", mk_cfg(**cfg), tmp_path / "x", what_is_new="x", trainable="rel",
                  rows={"asset_class": ["fx"]}, **kw)
    assert rep_v["child_model_id"] == v.model_id and art.file_sha256(trained["parent"]) == trained["sha"]


# ================================================================================================ (d) new resolution
@pytest.fixture(scope="module")
def hourly():
    return market_store(1, [CRYPTO, EQUITY], n_days=24 * 45, bar_seconds=HOUR, name="h")


def test_a_new_resolution_starts_from_the_explicit_core_of_the_nearest_parent(stores, trained, hourly, tmp_path):
    cfg_h = res_cfg(PANEL_H, HOUR, SPLIT_H, train__max_epochs=3)
    daily = art.load_artifact(trained["parent"])
    seed = init_from_resolution(trained["parent"], cfg_h, device="cpu", store=hourly)
    rep, init = seed["report"], seed["init_tensors"]
    copied = ["head.shape_lin.weight", "head.shape_lin.bias", "scale_branch.skip_w", "scale_branch.class_w", "xs.B"]
    assert rep["copied"] == copied and rep["left_at_initial_value"] == {} and rep["trained"] is False
    assert rep["parent_model_id"] == daily.model_id and rep["parent_bar_seconds"] == 86400.0 and rep["bar_seconds"] == HOUR
    assert rep["feature_schema"] == daily.feature_schema and rep["basis_version"] == daily.basis_version
    # the copied tensors are the parent's bytes; every other tensor is the new network's own initial value
    fresh = trainer.prepare_fit(trainer.prepare_run(cfg_h, "unused", device="cpu", weights=WEIGHTS_H, store=hourly)).net
    own = {k: v.numpy() for k, v in fresh.state_dict().items()}
    assert set(init) == set(own)
    for k in own:
        assert init[k].tobytes() == (daily.tensors[k] if k in copied else own[k]).tobytes(), k
    assert seed["lineage"]["update_kind"] == "resolution_init" and seed["lineage"]["parent_model_id"] == daily.model_id
    # the normal trainer takes it: the transferred start is its epoch-0 candidate
    out = train_new_resolution(trained["parent"], cfg_h, tmp_path / "h", device="cpu", store=hourly, weights=WEIGHTS_H)
    assert out["resolution_init"]["copied"] == copied and "epoch0" in out
    print(f"new hourly member from the daily core: epoch 0 {out['epoch0']['selection_score']:.5f}, "
          f"initial_kept {out.get('initial_kept')}, best epoch {out['best_epoch']}")
    if out.get("initial_kept"):
        assert out["artifact_path"] is None and out["registry_entry"] is None
    else:
        member = art.load_artifact(tmp_path / "h" / "model.rmf")
        assert member.update_kind == "resolution_init" and member.parent_model_id == daily.model_id
        assert member.scope["supported"][0]["target_bar_seconds"] == HOUR and member.scope["validated"] == []
        assert member.configs["resolution_init"]["copied"] == copied and out["registry_entry"]["slot"] == "3600"
    # the NEAREST resolution among several candidates with the schema: an hourly parent seeds a 15-minute member
    trainer.train(res_cfg(PANEL_H, HOUR, SPLIT_H, train__max_epochs=1), tmp_path / "hp", device="cpu", weights=WEIGHTS_H,
                  store=hourly)
    m15 = market_store(1, [CRYPTO, EQUITY], n_days=96 * 12, bar_seconds=900.0, name="m15")
    near = init_from_resolution([trained["parent"], tmp_path / "hp" / "model.rmf"], res_cfg(PANEL_M, 900.0, SPLIT_M),
                                device="cpu", store=m15)["report"]
    assert near["parent_bar_seconds"] == HOUR and [c["bar_seconds"] for c in near["candidates"]] == [HOUR, 86400.0]
    assert near["parent_model_id"] == art.load_artifact(tmp_path / "hp" / "model.rmf").model_id
    assert art.file_sha256(trained["parent"]) == trained["sha"]


def test_a_new_resolution_with_another_feature_schema_is_refused(stores, base, trained, hourly, tmp_path):
    # more query scalars than the parent has columns for
    with pytest.raises(AdaptError) as e:
        init_from_resolution(trained["parent"], res_cfg(PANEL_H, HOUR, SPLIT_H, feature__seasonality=True), device="cpu",
                             store=hourly)
    msg = str(e.value)
    assert "no parent has the new member's feature schema" in msg and "query_scalars differ" in msg and "sin_hour" in msg
    # other per-bar features
    with pytest.raises(AdaptError, match="features differ.*vr_fast_mid"):
        init_from_resolution(trained["parent"], res_cfg(PANEL_H, HOUR, SPLIT_H, feature__extra_scale_features=True),
                             device="cpu", store=hourly)
    # a schema-v1 parent names no columns
    with pytest.raises(AdaptError, match="schema-v1 artifact"):
        init_from_resolution(base["parent"], res_cfg(PANEL_H, HOUR, SPLIT_H), device="cpu", store=hourly)
    # same schema, another shape: the tensor is left at its initial value and named; nothing fitting -> refused
    k6 = init_from_resolution(trained["parent"], res_cfg(PANEL_H, HOUR, SPLIT_H, net__mixture_k=6), device="cpu",
                              store=hourly)["report"]
    assert set(k6["left_at_initial_value"]) == {"head.shape_lin.weight", "head.shape_lin.bias"}
    assert k6["copied"] == ["scale_branch.skip_w", "scale_branch.class_w", "xs.B"]
    assert adapt.schema_mismatch(art.load_artifact(trained["parent"]),
                                 art.load_artifact(trained["parent"]).feature_schema, "termstruct-v1") != []
    with pytest.raises(AdaptError, match="no parent artifact"):
        init_from_resolution([], res_cfg(PANEL_H, HOUR, SPLIT_H), device="cpu", store=hourly)
    assert PANEL == "P-GATE"
