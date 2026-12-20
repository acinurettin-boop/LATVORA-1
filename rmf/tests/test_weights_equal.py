"""Trainer-side limits (rmf/calibration.py, rmf/policy.py, rmf/trainer.py):

* ``calibration.weights_version = "equal_eval_dh"``: the built-in evaluation table (equal weights over the d = 1 cells
  of the run's evaluation grid, any panel name) reproduces the hand-written tables on their panels' grids and lets a new
  panel train without a weight file; the weight-table check happens before the first training step;
* the seal dates as keys (``protocol.seal_daily`` / ``protocol.seal_intraday``);
* a checkpoint records the bound ladder sources' data versions and a resume with another source is refused.
Synthetic hourly panel of ``test_state``; CPU; tiny nets.
"""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from rmf import calibration as cal
from rmf import config as C
from rmf import trainer
from rmf.calibration import EQUAL_EVAL_DH, EqualEvalWeights, ProtocolWeights
from rmf.config import iso_to_ns
from rmf.features import FeatureConfig, prepare
from rmf.ids import MetaTable
from rmf.policy import (RESEARCH, RESEARCH_SEAL_DAILY_ISO, RESEARCH_SEAL_DAILY_NS, RESEARCH_SEAL_HOURLY_NS,
                        RESEARCH_SEAL_INTRADAY_ISO, SealPolicy, SealViolation, is_research_evidence)
from rmf.store import Store
from test_state import NAMES, PANEL, Q, WEIGHTS, _frames, _records, _train_cfg

PILOT_GRIDS = {          # the evaluation grids the three hand-written tables were written for
    ("protocol_weights.json", "P-GLOBAL"): [[1, 1], [1, 5], [1, 21], [0, 1], [0, 5], [0, 21]],
    ("protocol_weights.json", "P-C1h"): [[1, 1], [1, 4], [1, 24], [0, 1], [0, 4], [0, 24]],
    ("protocol_weights_m15.json", "P-C15m"): [[1, 4], [1, 16], [1, 96], [0, 4], [0, 16], [0, 96]],
}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("weights")
    dfh, dff = _frames()
    meta = MetaTable.from_dict(_records(NAMES))
    fine = Store.build(dff, meta, name="fine")
    fine.save(root / "fine")
    return {"root": root, "hourly": Store.build(dfh, meta, name="hourly"), "fine": fine, "dff": dff, "meta": meta,
            "fine_dir": (root / "fine").as_posix()}


def _plain_cfg(world, **extra):
    """A pooled SELF model without the ladder (no source store is opened)."""
    cfg = _train_cfg(world, feature__ladder=False, **extra)
    cfg["panels"][0].pop("sources")
    return cfg


# ----------------------------------------------------------------------------------------------------- the rule
@pytest.mark.parametrize("fname,panel", sorted(PILOT_GRIDS))
def test_equal_eval_dh_reproduces_the_existing_tables(fname, panel):
    grid = PILOT_GRIDS[(fname, panel)]
    file = ProtocolWeights.load(trainer.weights_table_path(fname))
    eq = EqualEvalWeights().bind(panel, grid)
    assert eq.version == EQUAL_EVAL_DH and trainer.weights_sha256(eq) is None
    primary = sorted((d, h) for d, h in grid if d == 1)
    assert eq.cells(panel) == primary == sorted(c for c in file.cells(panel) if list(c) in grid)
    assert cal.equal_eval_dh_cells(grid) == primary
    for d, h in grid:                                        # the same cells carry weight; equal within the panel
        assert (eq.weight(panel, d, h) > 0) == (file.weight(panel, d, h) > 0)
    assert len({file.weight(panel, d, h) for d, h in primary}) == 1
    rng = np.random.default_rng(0)
    for trial in range(20):
        per = {(d, h): float(rng.uniform(0.3, 0.9)) for d, h in grid}
        if trial % 5 == 4:
            per[primary[0]] = float("nan")                   # a cell without rows: both renormalise over the rest
        assert eq.balanced_single_panel(panel, per) == pytest.approx(file.balanced_single_panel(panel, per), rel=1e-12)
        assert eq.balanced_single_panel(panel, per) == pytest.approx(
            np.nanmean([per[c] for c in primary]), rel=1e-12)
    # any panel name and any grid: no file is needed; an unbound panel follows the same rule
    other = EqualEvalWeights()
    assert other.weight("P-NEW", 1, 7) == 1.0 and other.weight("P-NEW", 0, 7) == 0.0 and other.cells("P-NEW")
    assert other.balanced_single_panel("P-NEW", {(1, 7): 0.5, (1, 9): 0.7, (0, 7): 9.0}) == pytest.approx(0.6)
    assert other.bind("P-NEW", [[0, 1], [2, 5]]).cells("P-NEW") == []        # a grid without a d = 1 cell


def test_existing_weight_files_and_versions_are_unchanged():
    w = trainer.load_weights(None, "protocol_weights_v1")
    assert type(w) is ProtocolWeights and w.version == "protocol_weights_v1" and trainer.weights_sha256(w)
    assert w.weight("P-GLOBAL", 1, 5) == pytest.approx(1 / 6) and w.weight("P-GLOBAL", 0, 5) == 0.0
    assert w.balanced({("P-GLOBAL", 1, 1): 0.4, ("P-GLOBAL", 1, 5): 0.6, ("P-GLOBAL", 0, 1): 5.0}) == pytest.approx(0.5)
    with pytest.raises(trainer.TrainingError, match="version"):
        trainer.load_weights(None, "some_other_version")
    with pytest.raises(trainer.TrainingError, match="version"):           # a file never passes as the built-in table
        trainer.load_weights(trainer.DEFAULT_WEIGHTS_PATH, EQUAL_EVAL_DH)
    assert isinstance(trainer.load_weights(None, EQUAL_EVAL_DH), EqualEvalWeights)
    assert isinstance(ProtocolWeights.load(EQUAL_EVAL_DH), EqualEvalWeights)      # scripts' --weights takes the rule by name
    assert trainer.load_weights(WEIGHTS, None) is WEIGHTS


# ----------------------------------------------------------------------------------------------------- training
def test_a_new_panel_trains_without_a_weight_file(world, tmp_path):
    cfg = _plain_cfg(world, calibration__weights_version=EQUAL_EVAL_DH)
    cfg["panels"][0]["name"] = "P-NEVER-SEEN-4h"             # no table anywhere names this panel
    rep = trainer.train(cfg, tmp_path / "run", device="cpu", store=world["hourly"])
    assert rep["weights_version"] == EQUAL_EVAL_DH and rep["weights_sha256"] is None
    sel = rep["selection"]
    assert sel["raw_score"] == pytest.approx(sel["per_dh_raw"]["1,1"], rel=1e-12)         # the only d = 1 cell of the grid
    assert rep["calibration"]["weights_version"] == EQUAL_EVAL_DH
    # the same run with the default (file) table: the panel is unknown there -> refused BEFORE anything is trained
    out = tmp_path / "refused"
    seen = []
    with pytest.raises(trainer.TrainingError, match="no cell with weight > 0 for panel 'P-NEVER-SEEN-4h'.*equal_eval_dh"):
        bad = _plain_cfg(world)
        bad["panels"][0]["name"] = "P-NEVER-SEEN-4h"
        trainer.train(bad, out, device="cpu", store=world["hourly"], hooks={"anchors": lambda kind, items: seen.append(kind)})
    assert not any(out.iterdir()) and seen == []              # no anchor was built, no step taken, nothing written


def test_weight_table_is_checked_before_the_first_step(world, tmp_path):
    cfg = _plain_cfg(world)
    seen = []
    kw = dict(device="cpu", store=world["hourly"], hooks={"anchors": lambda kind, items: seen.append(kind)})
    # a table that names the panel but weights no cell of the run's grid: the score would be undefined
    off = ProtocolWeights({(PANEL, 1, 24): 1.0})
    with pytest.raises(trainer.TrainingError, match="weight 0 to every cell of data.eval_dh"):
        trainer.train(cfg, tmp_path / "a", weights=off, **kw)
    with pytest.raises(trainer.TrainingError, match="no cell with weight > 0"):
        trainer.train(cfg, tmp_path / "b", weights=ProtocolWeights({("P-X", 0, 1): 1.0}), **kw)
    # the built-in table on a grid without a d = 1 cell
    no_d1 = _plain_cfg(world, calibration__weights_version=EQUAL_EVAL_DH, data__eval_dh=[[0, 1], [0, 4]])
    with pytest.raises(trainer.TrainingError, match="has none"):
        trainer.train(no_d1, tmp_path / "c", **kw)
    # refused before any anchor was built or anything was written (the run directory is empty)
    assert seen == [] and not any(any((tmp_path / x).iterdir()) for x in "abc")
    # prepare_run alone is a data set-up (rmf.adapt uses it so): it refuses nothing, it binds the built-in table's grid
    r = trainer.prepare_run(cfg, tmp_path / "ok", device="cpu", weights=off, store=world["hourly"])
    assert r.wts is off and not (tmp_path / "ok").exists()
    eq = trainer.prepare_run(_plain_cfg(world, calibration__weights_version=EQUAL_EVAL_DH), tmp_path / "d", device="cpu",
                             store=world["hourly"]).wts
    assert isinstance(eq, EqualEvalWeights) and eq.cells(PANEL) == [(1, 1)] and eq.table[(PANEL, 0, 4)] == 0.0
    trainer.check_weights(WEIGHTS, PANEL, [[0, 1]])
    assert not (tmp_path / "d").exists()


# ----------------------------------------------------------------------------------------------------- seal dates
def test_seal_dates_are_keys_with_the_research_dates_as_defaults(world, tmp_path):
    base = C.load_config(overrides=["label.span_slack_seconds=0"])
    assert base["protocol"]["seal_daily"] == RESEARCH_SEAL_DAILY_ISO
    assert base["protocol"]["seal_intraday"] == RESEARCH_SEAL_INTRADAY_ISO
    assert iso_to_ns(RESEARCH_SEAL_DAILY_ISO) == RESEARCH_SEAL_DAILY_NS == trainer.SEAL_DAILY_NS
    assert iso_to_ns(RESEARCH_SEAL_INTRADAY_ISO) == RESEARCH_SEAL_HOURLY_NS == trainer.SEAL_HOURLY_NS
    pol = SealPolicy.from_config(base)
    assert pol == RESEARCH == SealPolicy.from_config({}) and pol.scope_entries() == {} and pol.research_evidence
    without = json.loads(json.dumps(base))
    del without["protocol"]["seal_daily"], without["protocol"]["seal_intraday"]
    assert C.config_hash(without) == C.config_hash(base)                    # hash-neutral at the defaults
    # an earlier date: a stricter seal; still research evidence, recorded in the scope
    early = C.load_config(overrides=["label.span_slack_seconds=0", "protocol.seal_intraday=2015-03-10T00:00:00+00:00"])
    pe = SealPolicy.from_config(early)
    assert C.config_hash(early) != C.config_hash(base) and pe.research_evidence and pe.enforced
    assert pe.seal_ns_for(3600.0) == iso_to_ns("2015-03-10T00:00:00+00:00") and pe.seal_ns_for(86400.0) == RESEARCH_SEAL_DAILY_NS
    assert pe.scope_entries() == {"seal_dates": {"daily": RESEARCH_SEAL_DAILY_NS, "intraday": pe.intraday_ns}}
    # a later date reaches into this campaign's closed period: never research evidence, whatever the policy name
    late = SealPolicy.from_config({"protocol": {"seal_daily": "2026-01-01T00:00:00Z"}})
    assert not late.research_evidence and late.enforced and late.seal_ns_for(86400.0) > RESEARCH_SEAL_DAILY_NS
    assert late.scope_entries()["research_evidence"] is False and not is_research_evidence(late.scope_entries())
    ext = SealPolicy.from_config({"protocol": {"seal_policy": "external"}})
    assert ext.scope_entries() == {"research_evidence": False, "seal_policy": "external"}          # as before
    with pytest.raises(C.ConfigError):
        C.load_config(overrides=["label.span_slack_seconds=0", "protocol.seal_daily=2025-01-01"])   # not tz-aware
    # the trainer enforces the policy's dates on every data path
    cfg = _plain_cfg(world, protocol__seal_intraday="2015-03-10T00:00:00+00:00")
    with pytest.raises(SealViolation, match="beyond the seal"):             # validation_end = 2015-03-25 > the seal
        trainer.train(cfg, tmp_path / "sealed", device="cpu", weights=WEIGHTS, store=world["hourly"])
    assert not any((tmp_path / "sealed").iterdir())
    world["hourly"].save(tmp_path / "store")
    cut = iso_to_ns("2015-03-25T00:00:00+00:00")
    assert trainer.load_store_cut(tmp_path / "store", cut).streams          # the research seal (2025): fine
    with pytest.raises(SealViolation):
        trainer.load_store_cut(tmp_path / "store", cut, seal_policy=pe)
    assert trainer.load_store_cut(tmp_path / "store", cut, seal_policy=replace(pe, intraday_ns=cut)).streams


# ----------------------------------------------------------------------------------------------------- checkpoints
def test_checkpoint_records_ladder_sources_and_resume_refuses_another_source(world, tmp_path):
    cfg = _train_cfg(world)                                   # ladder on, the 15-minute store bound by role
    fcfg = FeatureConfig.from_config(cfg)
    p1 = prepare(world["hourly"], fcfg, sources={Q: world["fine"]})
    out = tmp_path / "run"
    trainer.train(cfg, out, device="cpu", weights=WEIGHTS, prepared=p1)
    ck = torch.load(out / "last.pt", weights_only=True)
    vers = json.loads(ck["data_versions"])
    assert vers["train"] == world["hourly"].data_version and vers["ladder"] == {"900": world["fine"].data_version}
    # the same data: the resume gets past the data check (and stops at "finished")
    with pytest.raises(trainer.TrainingError, match="finished"):
        trainer.train(cfg, out, device="cpu", weights=WEIGHTS, prepared=p1, resume=True)
    # another 15-minute store behind the same role: refused, and the message names the source
    other = Store.build(world["dff"].iloc[:-50], world["meta"], name="fine2")
    p2 = prepare(world["hourly"], fcfg, sources={Q: other})
    assert p2.data_version == p1.data_version and p2.ladder_data_versions != p1.ladder_data_versions
    with pytest.raises(trainer.TrainingError, match=r"secondary data source changed: \['ladder'\]"):
        trainer.train(cfg, out, device="cpu", weights=WEIGHTS, prepared=p2, resume=True)
    # a checkpoint written before the sources were recorded still resumes on the other data versions
    old = dict(ck)
    old["data_versions"] = json.dumps({k: v for k, v in vers.items() if k != "ladder"})
    torch.save(old, out / "last.pt")
    with pytest.raises(trainer.TrainingError, match="finished"):
        trainer.train(cfg, out, device="cpu", weights=WEIGHTS, prepared=p2, resume=True)
