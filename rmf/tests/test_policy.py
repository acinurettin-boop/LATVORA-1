"""Seal policy (contract F1; rmf/policy.py).

``protocol.seal_policy="research"`` (default) is the trainer's earlier seal guard, unchanged (the existing seal tests of
test_trainer.py / test_update.py run untouched).  ``"external"`` trains on data beyond the research seal on every data path,
still MEASURES ``sealed_data_used``, and marks the artifact ``scope.research_evidence=false`` -- part of its model id -- so
``evaluate.write_records`` (the only producer of the records ``scripts/score.py`` scores) refuses it.
Synthetic data only; CPU; tiny nets."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from rmf import artifact as art
from rmf import config as C
from rmf import policy, trainer, update
from rmf.api import Query, predict
from rmf.bars import validate_bars
from rmf.calibration import ProtocolWeights
from rmf.config import ConfigError, config_hash, iso_to_ns, load_config
from rmf.evaluate import EvaluationError, write_records
from rmf.features import FeatureConfig, prepare
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import make_async_bars, make_synthetic_bars
from test_trainer import PANEL, WEIGHTS, make_cfg

SEAL = iso_to_ns("2025-01-01T00:00:00+00:00")
# a daily panel that crosses the research seal of daily bars
BEYOND = {"train_start": "2024-11-01T00:00:00+00:00", "train_end": "2024-12-10T00:00:00+00:00",
          "validation_start": "2024-12-10T00:00:00+00:00", "validation_end": "2025-01-20T00:00:00+00:00"}
BEFORE = dict(BEYOND, validation_end="2024-12-31T00:00:00+00:00")


@pytest.fixture(scope="module")
def sealed_world(tmp_path_factory):
    bars, inst = make_synthetic_bars("null", 3, 100, 86400.0, 3, t0_ns=iso_to_ns("2024-11-01T00:00:00+00:00"))
    store = Store.build(bars, MetaTable.from_dict(inst), name="ext")
    d = Path(tmp_path_factory.mktemp("ext")) / "store"
    store.save(d)
    assert max(int(store.data(s).available.max()) for s in store.streams) >= SEAL       # rows after the seal exist
    return d, store, inst["truth"]["sids"]


def _cfg(path, policy_name=None, **kw):
    extra = {} if policy_name is None else {"protocol__seal_policy": policy_name}
    return make_cfg(path, epochs=1, **extra, **kw)


@pytest.fixture(scope="module")
def external_run(sealed_world, tmp_path_factory):
    """One training under the external policy on a split whose selection slice reaches beyond the research seal."""
    d, store, sids = sealed_world
    out = Path(tmp_path_factory.mktemp("ext_run")) / "r"
    rep = trainer.train(_cfg("<memory>", "external", split=BEYOND), out, device="cpu", weights=WEIGHTS, store=store)
    return out, rep


# ------------------------------------------------------------------------------------------------- the policy object
def test_policy_object_holds_the_research_dates_and_the_trainer_names_are_aliases():
    assert policy.RESEARCH_SEAL_DAILY_NS == SEAL == trainer.SEAL_DAILY_NS
    assert policy.RESEARCH_SEAL_HOURLY_NS == iso_to_ns("2025-07-01T00:00:00+00:00") == trainer.SEAL_HOURLY_NS
    assert trainer.SealViolation is policy.SealViolation and update.SealViolation is policy.SealViolation
    assert issubclass(policy.SealViolation, RuntimeError)
    for bar in (60.0, 900.0, 3600.0, 86399.0, 86400.0, 7 * 86400.0):
        assert trainer.seal_ns_for(bar) == policy.research_seal_ns(bar) == policy.RESEARCH.seal_ns_for(bar)
        assert policy.EXTERNAL.seal_ns_for(bar) == policy.RESEARCH.seal_ns_for(bar)    # the dates do not depend on the policy
    r, e = policy.RESEARCH, policy.EXTERNAL
    assert (r.name, r.enforced, r.research_evidence, r.scope_entries()) == ("research", True, True, {})
    assert (e.name, e.enforced, e.research_evidence) == ("external", False, False)
    assert e.scope_entries() == {"research_evidence": False, "seal_policy": "external"}
    with pytest.raises(ValueError, match="seal_policy"):
        policy.SealPolicy("off")
    assert policy.is_research_evidence({}) and policy.is_research_evidence(None)
    assert policy.is_research_evidence({"research_evidence": True})
    assert not policy.is_research_evidence({"research_evidence": False})


def test_seal_policy_config_key_default_enum_and_absent_key():
    cfg = load_config(overrides=["label.span_slack_seconds=0"])
    assert cfg["protocol"]["seal_policy"] == "research"
    assert policy.SealPolicy.from_config(cfg) == policy.RESEARCH
    old = copy.deepcopy(cfg)
    del old["protocol"]                                              # a config written before the key existed
    assert policy.SealPolicy.from_config(old) == policy.RESEARCH and policy.SealPolicy.from_config({}) == policy.RESEARCH
    assert config_hash(old) == config_hash(cfg)                      # explicit default == absent key
    ext = load_config(overrides=["label.span_slack_seconds=0", "protocol.seal_policy=external"])
    assert policy.SealPolicy.from_config(ext) == policy.EXTERNAL and config_hash(ext) != config_hash(cfg)
    with pytest.raises(ConfigError, match="seal_policy"):
        load_config(overrides=["protocol.seal_policy=none"])
    assert C.HASH_NEUTRAL_DEFAULTS["protocol.seal_policy"] == "research"


# ------------------------------------------------------------------------------------------------- "research" (default)
def test_research_policy_refuses_on_the_three_data_paths_explicit_or_default(sealed_world, tmp_path):
    d, store, _ = sealed_world
    prep = prepare(store, FeatureConfig.from_config(_cfg("<memory>", split=BEYOND)))
    for i, name in enumerate((None, "research")):                    # key absent from the experiment / explicit default
        for path, kw in ((str(d), {}), ("<memory>", {"store": store}), ("<memory>", {"prepared": prep})):
            out = tmp_path / f"r{i}_{len(kw)}_{'d' if path != '<memory>' else 'm'}{'p' if 'prepared' in kw else ''}"
            with pytest.raises(trainer.SealViolation):
                trainer.train(_cfg(path, name, split=BEYOND), out, device="cpu", weights=WEIGHTS, **kw)
            assert not (out / "model.rmf").exists()
    with pytest.raises(trainer.SealViolation):                       # family A shares the guard
        trainer.train(_cfg("<memory>", "research", family="A", mode="self", split=BEYOND), tmp_path / "a", device="cpu",
                      weights=WEIGHTS, store=store)
    panel = trainer.panel_from_config(_cfg("<memory>")["panels"][0], prep)
    cut = trainer.truncate_prepared(prep, iso_to_ns(BEYOND["validation_end"]))
    with pytest.raises(trainer.SealViolation):
        trainer.check_seal(cut, panel, iso_to_ns(BEYOND["validation_end"]))                       # default argument
    with pytest.raises(trainer.SealViolation):
        trainer.check_seal(cut, panel, iso_to_ns(BEYOND["validation_end"]), policy.RESEARCH)
    assert trainer.check_seal(cut, panel, iso_to_ns(BEYOND["validation_end"]), policy.EXTERNAL) is True   # measured


# ------------------------------------------------------------------------------------------------- "external"
def test_external_policy_trains_past_the_seal_measures_it_and_marks_the_artifact(external_run):
    out, rep = external_run
    tj = json.loads((out / "training.json").read_text(encoding="utf-8"))
    assert rep["sealed_data_used"] is True and tj["sealed_data_used"] is True              # measured, and written
    assert torch.load(out / "last.pt", weights_only=True)["sealed_data_used"] is True
    assert rep["anchors"]["max_available_loaded"] >= SEAL                                  # sealed bars really were loaded
    assert rep["anchors"]["max_available_loaded"] < iso_to_ns(BEYOND["validation_end"])    # the split still bounds the data
    assert tj["seal_policy"] == "external" and tj["research_evidence"] is False
    a = art.load_artifact(out / "model.rmf")                                               # integrity verified
    assert a.scope["research_evidence"] is False and a.scope["seal_policy"] == "external" and a.research_evidence is False
    assert a.schema == art.SCHEMA and a.model_id == rep["model_id"]
    # the flag is part of the model id: the same content without it has another id (it cannot be stripped silently)
    plain = art.compute_model_id(a.kind, a.tensors, a.configs, a.scope["supported"], a.calibration, a.parent_model_id,
                                 a.update_kind)
    marked = art.compute_model_id(a.kind, a.tensors, a.configs, a.scope["supported"], a.calibration, a.parent_model_id,
                                  a.update_kind, extra=art.identity_extra(a.schema, a.scope))
    assert marked == a.model_id != plain
    assert art.identity_extra(art.SCHEMA, {}) == {} and art.identity_extra(art.SCHEMA, {"research_evidence": True}) == {}


def test_external_policy_runs_on_the_disk_and_prepared_paths_and_for_family_a(sealed_world, external_run, tmp_path):
    d, store, _ = sealed_world
    _, rep0 = external_run
    cfg = _cfg(str(d), "external", split=BEYOND)
    prep = prepare(store, FeatureConfig.from_config(cfg))
    r_disk = trainer.train(cfg, tmp_path / "disk", device="cpu", weights=WEIGHTS)
    r_prep = trainer.train(_cfg("<memory>", "external", split=BEYOND), tmp_path / "prep", device="cpu", weights=WEIGHTS,
                           prepared=prep)
    for r, name in ((r_disk, "disk"), (r_prep, "prep")):
        assert r["sealed_data_used"] is True and r["research_evidence"] is False
        assert art.load_artifact(tmp_path / name / "model.rmf").scope["research_evidence"] is False
    # the in-memory paths see the same data as the store= run: same selection score (the disk cut has another data_version)
    assert r_prep["selection"]["raw_score"] == rep0["selection"]["raw_score"]
    assert r_disk["selection"]["raw_score"] == rep0["selection"]["raw_score"]
    r_a = trainer.train(_cfg("<memory>", "external", family="A", mode="self", split=BEYOND), tmp_path / "a", device="cpu",
                        weights=WEIGHTS, store=store)
    assert r_a["sealed_data_used"] is True and r_a["research_evidence"] is False
    assert art.load_artifact(tmp_path / "a" / "model.rmf").scope["research_evidence"] is False


def test_external_policy_before_the_seal_measures_false_but_is_still_not_research_evidence(sealed_world, tmp_path):
    _, store, _ = sealed_world
    ext = trainer.train(_cfg("<memory>", "external", split=BEFORE), tmp_path / "e", device="cpu", weights=WEIGHTS, store=store)
    res = trainer.train(_cfg("<memory>", split=BEFORE), tmp_path / "r", device="cpu", weights=WEIGHTS, store=store)
    assert ext["sealed_data_used"] is False and res["sealed_data_used"] is False            # measured from the data
    a_ext, a_res = art.load_artifact(tmp_path / "e" / "model.rmf"), art.load_artifact(tmp_path / "r" / "model.rmf")
    assert a_ext.scope["research_evidence"] is False and "research_evidence" not in a_res.scope
    assert "seal_policy" not in res and "research_evidence" not in res                     # the default report is unchanged
    assert all(torch.equal(torch.from_numpy(a_ext.tensors[k]), torch.from_numpy(a_res.tensors[k])) for k in a_res.tensors)
    assert a_ext.model_id != a_res.model_id                                                # the policy names the model


def test_the_record_writer_refuses_an_external_artifact_and_live_predict_still_serves_it(sealed_world, external_run,
                                                                                         tmp_path):
    d, store, sids = sealed_world
    out, _ = external_run
    with pytest.raises(EvaluationError, match="research_evidence"):
        write_records([out / "model.rmf"], None, None, start="2024-12-20T00:00:00+00:00", end="2024-12-30T00:00:00+00:00",
                      dh=None, out_parquet=tmp_path / "rec.parquet", system="B-rel", variant="s11", seed=11, fold="X",
                      panel=PANEL, device="cpu",
                      prepared=prepare(store, FeatureConfig.from_config(_cfg("<memory>", split=BEYOND))))
    assert not (tmp_path / "rec.parquet").exists()
    p = predict(out / "model.rmf", store, [sids[0]], None, asof="2025-01-25T00:00:00+00:00", queries=[Query(1, 1)],
                device="cpu")[0]
    assert p.status == "OK" and p.numbers is not None                # live_predict is not protocol evidence: unchanged


# ------------------------------------------------------------------------------------------------- rmf.update
def test_update_applies_the_seal_policy_and_a_non_evidence_parent_has_a_non_evidence_child(tmp_path, monkeypatch):
    import test_update as tu

    lineages, real_train = [], trainer.train

    def recording_train(*a, **kw):                                   # the lineage rmf.update hands to the trainer
        if kw.get("lineage") is not None:
            lineages.append(kw["lineage"])
        return real_train(*a, **kw)

    monkeypatch.setattr(update.trainer, "train", recording_train)

    bars, inst = make_async_bars(4, 420, tu.DAY, 7, t0_ns=iso_to_ns("2024-01-01T00:00:00+00:00"))
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    store = Store.build(bars, MetaTable.from_dict(inst), name="updext")
    split = {"train_start": "2024-01-01T00:00:00+00:00", "train_end": "2024-07-01T00:00:00+00:00",
             "validation_start": "2024-07-01T00:00:00+00:00", "validation_end": "2024-09-01T00:00:00+00:00"}
    spans = dict(new_start="2024-09-01T00:00:00+00:00", new_end="2025-02-01T00:00:00+00:00",          # crosses the seal
                 old_eval_start=split["validation_start"], old_eval_end=split["validation_end"])

    def cfg(command, **extra):
        # four update epochs: re-derived for the release network of test_update (purge phase 2); with three the strict
        # gate keeps the parent on this 2024 panel
        exp = tu._exp(**{"update__epochs": 4, **extra})
        exp["split"] = split
        return load_config(exp, command=command)

    trainer.train(cfg("train"), tmp_path / "parent", device="cpu", weights=tu.WEIGHTS, store=store)
    parent = tmp_path / "parent" / "model.rmf"
    assert art.load_artifact(parent).research_evidence is True
    for extra in ({}, {"protocol__seal_policy": "research"}):                                         # default: refused
        with pytest.raises(trainer.SealViolation):
            update.incremental_update(parent, cfg("update", **extra), tmp_path / "u_res", device="cpu", weights=tu.WEIGHTS,
                                      store=store, **spans)
    assert not (tmp_path / "u_res").exists()
    with pytest.raises(trainer.SealViolation):
        update.cut_store(store, SEAL + 1)
    assert update.cut_store(store, SEAL + 1, enforce_seal=False).data_version != store.data_version
    rep = update.incremental_update(parent, cfg("update", protocol__seal_policy="external"), tmp_path / "u_ext",
                                    device="cpu", weights=tu.WEIGHTS, store=store, **spans)
    tj = json.loads((tmp_path / "u_ext" / "training.json").read_text(encoding="utf-8"))
    assert rep.max_available_loaded >= SEAL
    assert tj["sealed_data_used"] is True and tj["seal_policy"] == "external" and tj["research_evidence"] is False
    assert rep.outcome == update.OUTCOME_UPDATED
    child = art.load_artifact(rep.artifact_path)
    assert child.scope["research_evidence"] is False and child.parent_model_id == art.load_artifact(parent).model_id
    assert "research_evidence" not in lineages[-1]["scope"]          # research parent: the flag came from the policy alone
    # a parent that is not research evidence never has a child that is: a PRE-seal update under the research policy hands
    # the trainer the flag through the lineage (the trainer merges lineage["scope"] into the child's scope)
    trainer.train(cfg("train", protocol__seal_policy="external"), tmp_path / "parent_ext", device="cpu", weights=tu.WEIGHTS,
                  store=store)
    pre = dict(spans, new_end="2024-12-28T00:00:00+00:00")
    r_ext = update.incremental_update(tmp_path / "parent_ext" / "model.rmf", cfg("update"), tmp_path / "u_pre_ext",
                                      device="cpu", weights=tu.WEIGHTS, store=store, **pre)
    assert lineages[-1]["scope"]["research_evidence"] is False
    tj2 = json.loads((tmp_path / "u_pre_ext" / "training.json").read_text(encoding="utf-8"))
    assert tj2["sealed_data_used"] is False and "seal_policy" not in tj2                       # research policy, pre-seal
    assert r_ext.outcome in (update.OUTCOME_UPDATED, update.OUTCOME_PARENT_KEPT)
    if r_ext.outcome == update.OUTCOME_UPDATED:                      # (a kept parent writes no artifact at all)
        c_ext = art.load_artifact(r_ext.artifact_path)
        assert c_ext.scope["research_evidence"] is False and "seal_policy" not in c_ext.scope
