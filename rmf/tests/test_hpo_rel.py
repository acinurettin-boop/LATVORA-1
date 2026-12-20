"""The REL hyper-parameter search runs the real two-step procedure (``rmf/hpo_rel.py``).

CPU only; a small synthetic daily store of six streams of one market, the REL release profile with a tiny budget and the
support rule scaled to that market.  Under test:

* the defect: the REL profile handed to ``trainer.train`` fails before training (``train.dedupe_bars`` on a network that
  reads the xs keys), and without that key the trainer trains the REL network JOINTLY (no stage C, no forward gate) --
  so ``rmf.hpo.run_study`` now refuses a frozen-base REL config before anything is written;
* ``run_rel_study``: the SELF study on ``profiles.self_base_config`` and its clean re-rank complete; stage C is
  ``relational.train_relational`` on the frozen clean SELF finalist, once per grid point; the SELF search never holds a
  relational tensor, and stage C changes nothing but the relational tensors (the SELF tensors byte for byte);
* a market the forward gate rejects keeps a loading of exactly zero (with the gate off the same market is fitted);
* the record (``rel_study.json``) states its output kind and holds the configs of the training path that ran: the
  stage-C run's own config is the REL config of the recorded overrides, its SELF base is the frozen run's config;
* the published space (``profiles.hpo_space``) says what runs.
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from rmf import hpo, hpo_rel, trainer
from rmf import profiles as P
from rmf.artifact import load_artifact
from rmf.calibration import ProtocolWeights
from rmf.config import config_hash
from rmf.hpo import FoldSplit
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars

PANEL = "P-TEST"
WEIGHTS = ProtocolWeights({(PANEL, 1, 1): 0.5, (PANEL, 1, 3): 0.5, (PANEL, 0, 1): 0.0})
T0 = "2015-01-01T00:00:00+00:00"
F1 = FoldSplit("F1", T0, "2015-05-01T00:00:00+00:00", "2015-05-01T00:00:00+00:00", "2015-07-01T00:00:00+00:00")
# a tiny budget; the relational support rule scaled to six streams of one market; a gate that cannot admit
EXTRA = {"data.eval_dh": [[1, 1], [1, 3], [0, 1]], "data.horizon_max": 5, "train.max_epochs": 1, "train.warmup_steps": 5,
         "train.deterministic": True, "data.batch": 64, "net.rel_min_peers": 3, "train.rel_min_group_rows": 50,
         "train.rel_gate_se_mult": 1.0e6}
SPACE = {"train.lr": {"choices": [0.0003, 0.003]}}
ENQ = [{"train.lr": 0.0003}, {"train.lr": 0.003}]
GRID = {"train.rel_l2": [0.001, 0.1]}


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    d = tmp_path_factory.mktemp("hpo_rel_store") / "A"
    bars, inst = make_synthetic_bars("leadlag", 6, 300, 86400.0, 3)
    Store.build(bars, MetaTable.from_dict(inst), name="syn").save(d)
    return d


def rel_cfg(store_dir, **extra) -> dict:
    cfg = P.profile_config("REL", 86400, panels=[{"name": PANEL, "path": str(store_dir), "bar_seconds": 86400.0}],
                           split=F1.split(), extra={**EXTRA, **extra})
    cfg.pop("split")
    cfg["hpo"]["space"] = SPACE
    return cfg


def _counting():
    calls = {"self": [], "rel": []}

    def train_fn(cfg, out_dir, **kw):
        calls["self"].append((kw["meta"]["kind"], cfg["net"]["mode"], cfg["net"]["rel"]))
        return trainer.train(cfg, out_dir, **kw)

    def rel_fn(parent, cfg, out_dir, **kw):
        from rmf import relational

        calls["rel"].append((str(parent), cfg["train"]["rel_l2"]))
        return relational.train_relational(parent, cfg, out_dir, **kw)

    return calls, train_fn, rel_fn


KW = dict(folds=[F1], seeds=[11], rerank_seeds=[23], top_k=1, n_trials=2, enqueue=ENQ, grid=GRID, weights=WEIGHTS)


@pytest.fixture(scope="module")
def gated(store, tmp_path_factory):
    out = tmp_path_factory.mktemp("hpo_rel") / "rel"
    calls, train_fn, rel_fn = _counting()
    cfg = rel_cfg(store)
    rec = hpo_rel.run_rel_study(cfg, device="cpu", out_dir=out, train_fn=train_fn, rel_fn=rel_fn, **KW)
    return out, cfg, rec, calls


# ------------------------------------------------------------------------------------------------ the defect
def test_the_rel_profile_cannot_be_searched_by_the_one_step_trainer(store, tmp_path):
    split = F1.split()
    panels = [{"name": PANEL, "path": str(store), "bar_seconds": 86400.0}]
    cfg = P.profile_config("REL", 86400, panels=panels, split=split, extra=EXTRA)
    assert cfg["train"]["dedupe_bars"] is True and cfg["train"]["rel_stage"] == "frozen_base"
    with pytest.raises(trainer.TrainingError, match="dedupe_bars"):
        trainer.train(cfg, tmp_path / "t", device="cpu", weights=WEIGHTS)
    # run_study refuses the config before a directory or a training exists (trainer.train and any replacement)
    calls = []
    for fn in (None, lambda *a, **k: calls.append(1)):
        with pytest.raises(hpo.HPOError, match="run_rel_study"):
            hpo.run_study(rel_cfg(store), device="cpu", out_dir=tmp_path / "s", folds=[F1], seeds=[11], weights=WEIGHTS,
                          objective=hpo.OBJECTIVE_DENSE, train_fn=fn)
    assert not calls and not (tmp_path / "s").exists()
    # a joint REL training (train.rel_stage="joint") is an ordinary trainer run and stays searchable
    joint = rel_cfg(store, **{"train.rel_stage": "joint", "train.dedupe_bars": False})
    hpo.run_study(joint, device="cpu", out_dir=tmp_path / "j", folds=[F1], seeds=[11], weights=WEIGHTS, n_trials=1,
                  enqueue=ENQ[:1], objective=hpo.OBJECTIVE_DENSE)
    meta = json.loads((tmp_path / "j" / "study.json").read_text(encoding="utf-8"))
    assert meta["output_kind"]["kind"] == "joint_trainer_hyperparameters"
    with pytest.raises(hpo.HPOError, match="frozen-base REL config"):
        hpo_rel.run_rel_study(joint, device="cpu", out_dir=tmp_path / "r", **KW)


# ------------------------------------------------------------------------------------------------ the procedure
def test_trials_rerank_and_stage_c_complete(gated):
    out, cfg, rec, calls = gated
    # the SELF search: every trial complete, every training is a SELF network (no relational term anywhere)
    for n in (0, 1):
        t = json.loads((out / f"trial_{n}" / "trial.json").read_text(encoding="utf-8"))
        assert t["state"] == "complete" and t["mode"] == "self", t["reason"]
    assert {(m, r) for _, m, r in calls["self"]} == {("self", "none")}
    assert {k for k, _, _ in calls["self"]} == {"hpo", "rerank_clean"}
    rr = json.loads((out / hpo.RERANK_FILE).read_text(encoding="utf-8"))
    assert rr["clean_reranked"] is True and rec["self_study"]["finalist"] == rr["finalist"]
    # stage C: the frozen clean SELF finalist, once per grid point (one fold x one re-rank seed)
    fin = rr["finalist"]["trial"]
    tag = hpo.CONTROL_DIR if fin == hpo.CONTROL_TRIAL else f"trial_{fin}"
    parent = out / hpo.RERANK_DIR / tag / "F1" / "s23" / "model.rmf"
    assert calls["rel"] == [(str(parent), 0.001), (str(parent), 0.1)]
    st = rec["stage_c"]["trials"][str(fin)]
    assert [p["point"] for p in st["points"]] == [{"train.rel_l2": 0.001}, {"train.rel_l2": 0.1}]
    assert rec["stage_c"]["grid"] == [{"train.rel_l2": 0.001}, {"train.rel_l2": 0.1}] and rec["stage_c"]["on"] == "finalist"
    for p in st["points"]:
        rep = json.loads((out / p["cells"][0]["run_dir"] / "training.json").read_text(encoding="utf-8"))
        assert rep["kind"] == "relational_head" and rep["stage"] == "frozen_base"
        assert rep["relational"]["gate"]["blocks"] == 3                         # the profile's forward gate ran
        assert p["cells"][0]["diff"] == rep["selection"]["rel_minus_self"]["block21"]["diff"]
    assert rec["stage_c"]["fixed"]["train.rel_forward_gate"] is True and rec["stage_c"]["evaluation"] == "selection"
    # asked again: the finished record is read back, nothing is trained
    n_self, n_rel = len(calls["self"]), len(calls["rel"])
    again = hpo_rel.run_rel_study(cfg, device="cpu", out_dir=out, resume=True, **KW)
    assert again == rec and len(calls["self"]) == n_self and len(calls["rel"]) == n_rel
    with pytest.raises(FileExistsError):
        hpo_rel.run_rel_study(cfg, device="cpu", out_dir=out, resume=True, **{**KW, "grid": {"train.rel_l2": [0.01]}})

    for changed in ({"seeds": [17]}, {"n_trials": 3},
                    {"weights": ProtocolWeights({(PANEL, 1, 1): 1.0})}):
        with pytest.raises(FileExistsError):
            hpo_rel.run_rel_study(cfg, device="cpu", out_dir=out, resume=True, **{**KW, **changed})


def test_holdout_study_selects_self_before_rel_admission(store, tmp_path):
    out = tmp_path / "holdout"
    cfg = rel_cfg(store, **{"train.rel_gate_holdout": 0.25})
    kw = {**KW, "n_trials": 1, "enqueue": ENQ[:1], "grid": {"train.rel_l2": [0.001]}}
    rec = hpo_rel.run_rel_study(cfg, device="cpu", out_dir=out, **kw)
    trial = str(rec["self_study"]["finalist"]["trial"])
    cell = rec["stage_c"]["trials"][trial]["points"][0]["cells"][0]
    parent = load_artifact(out / cell["self_run_dir"] / "model.rmf")
    rep = json.loads((out / cell["run_dir"] / "training.json").read_text(encoding="utf-8"))
    assert parent.scope["selection_span"][1] == rep["relational"]["gate"]["holdout_start"]


def test_a_market_the_gate_rejects_stays_exactly_zero_and_only_stage_c_touches_relational_tensors(gated):
    out, cfg, rec, calls = gated
    fin = rec["self_study"]["finalist"]["trial"]
    for p in rec["stage_c"]["trials"][str(fin)]["points"]:
        cell = p["cells"][0]
        rep = json.loads((out / cell["run_dir"] / "training.json").read_text(encoding="utf-8"))
        markets = rep["relational"]["gate"]["markets"]
        assert markets and all(m["decision"] == "rejected" and m["fitted_folds"] >= 1 for m in markets.values())
        assert cell["gate_rejected"] == sorted(markets) and cell["fitted"] == [] and cell["zero_loading"] == sorted(markets)
        a_rel = load_artifact(out / cell["run_dir"] / "model.rmf")
        a_self = load_artifact(out / cell["self_run_dir"] / "model.rmf")
        assert not any(k.startswith("xs.") for k in a_self.tensors)              # the SELF search: no relational tensor
        assert set(a_rel.tensors) - set(a_self.tensors) == {"xs.B"}
        for k, v in a_self.tensors.items():                                     # stage C: the SELF tensors unchanged
            assert a_rel.tensors[k].tobytes() == v.tobytes(), k
        assert np.all(a_rel.tensors["xs.B"] == 0.0)                             # rejected => exactly zero
        assert a_rel.parent_model_id == a_self.model_id and cell["parent_model_id"] == a_self.model_id
        assert cell["diff"] == 0.0                                               # nothing admitted: REL == SELF
    # every point ties at zero: the first point (the profile's ridge) is kept
    assert rec["stage_c"]["trials"][str(fin)]["chosen"] == 0 and rec["procedure"]["stage_c"] == {"train.rel_l2": 0.001}


def test_with_the_gate_off_stage_c_fits_the_same_market(gated, store, tmp_path):
    """The same SELF study (copied: its identity is the SELF base's, unchanged by the gate keys), stage C without the
    gate: the market is fitted, so the relational tensor moves -- in stage C only."""
    out, _, rec, _ = gated
    other = tmp_path / "copy" / out.name
    shutil.copytree(out, other, ignore=shutil.ignore_patterns(hpo_rel.STAGE_C_DIR, hpo_rel.REL_STUDY_FILE))
    cfg = rel_cfg(store, **{"train.rel_forward_gate": False})
    calls, train_fn, rel_fn = _counting()
    rec2 = hpo_rel.run_rel_study(cfg, device="cpu", out_dir=other, resume=True, train_fn=train_fn, rel_fn=rel_fn, **KW)
    assert calls["self"] == [] and len(calls["rel"]) == 2                        # the SELF study and re-rank are reused
    fin = rec2["self_study"]["finalist"]["trial"]
    assert fin == rec["self_study"]["finalist"]["trial"]
    for p in rec2["stage_c"]["trials"][str(fin)]["points"]:
        cell = p["cells"][0]
        a_rel = load_artifact(other / cell["run_dir"] / "model.rmf")
        a_self = load_artifact(other / cell["self_run_dir"] / "model.rmf")
        assert cell["fitted"] and np.any(a_rel.tensors["xs.B"] != 0.0)
        for k, v in a_self.tensors.items():
            assert a_rel.tensors[k].tobytes() == v.tobytes(), k
    assert rec2["procedure"]["stage_c"] == rec2["stage_c"]["trials"][str(fin)]["chosen_point"]
    pts = rec2["stage_c"]["trials"][str(fin)]["points"]
    assert rec2["stage_c"]["trials"][str(fin)]["chosen"] == hpo_rel.choose_point(pts)
    assert pts[hpo_rel.choose_point(pts)]["diff"] == min(p["diff"] for p in pts)


def test_the_record_holds_the_configs_of_the_training_path_that_ran(gated):
    out, cfg, rec, _ = gated
    assert rec["output_kind"] == P.HPO_OUTPUT_REL == "self_hyperparameters_plus_stage_c"
    assert "NOT a per-trial full-REL objective" in rec["statement"]
    assert "relational.train_relational" in rec["trains"]["rel"] and "self_base_config" in rec["trains"]["self"]
    proc = rec["procedure"]
    fin = rec["self_study"]["finalist"]
    assert proc["self_overrides"] == fin["overrides"] and proc["rel_overrides"] == {**fin["overrides"], **proc["stage_c"]}
    self_cfg = hpo_rel.self_base_study_config(cfg, F1)
    assert proc["self_config_hash"] == fin["config_hash"] == hpo.trial_config_hash(self_cfg, fin["overrides"])
    assert proc["rel_config_hash"] == hpo.trial_config_hash(cfg, proc["rel_overrides"])
    # the chosen stage-C run: its config IS the REL config of the recorded overrides, its SELF base the frozen run's
    st = rec["stage_c"]["trials"][str(fin["trial"])]
    cell = st["points"][st["chosen"]]["cells"][0]
    run_cfg = json.loads((out / cell["run_dir"] / "config.json").read_text(encoding="utf-8"))
    want = hpo.cell_config(cfg, proc["rel_overrides"], fold=F1, seed=23, device="cpu")
    assert run_cfg == json.loads(json.dumps(want)) and config_hash(run_cfg) == cell["config_hash"]
    assert run_cfg["net"]["mode"] == "relational" and run_cfg["train"]["rel_stage"] == "frozen_base"
    self_run = json.loads((out / cell["self_run_dir"] / "config.json").read_text(encoding="utf-8"))
    assert config_hash(P.self_base_config(run_cfg)) == config_hash(self_run) == cell["self_config_hash"]
    assert self_run["net"]["mode"] == "self" and self_run["net"]["rel"] == "none"
    # the SELF study says what it is
    meta = json.loads((out / "study.json").read_text(encoding="utf-8"))
    assert meta["output_kind"]["kind"] == "self_hyperparameters" and "rel_study.json" in meta["output_kind"]["statement"]






def test_cli_rel_search_runs_stage_c(store, tmp_path, capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location("_rmf_script_hpo_rel_test", Path(__file__).resolve().parents[1] / "scripts" / "hpo.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    folds = tmp_path / "folds.json"
    folds.write_text(json.dumps({"folds": [{"name": "F1", "train_start": T0, "selection_start": F1.validation_start,
                                            "selection_end": F1.validation_end, "eval_start": F1.validation_end,
                                            "eval_end": "2015-08-01T00:00:00+00:00"}]}), encoding="utf-8")
    space = tmp_path / "space.json"
    space.write_text(json.dumps(SPACE), encoding="utf-8")
    base = ["--panel", PANEL, "--bar-seconds", "86400", "--store", str(store), "--folds", str(folds), "--fold", "F1",
            "--seeds", "11", "--device", "cpu", "--n-trials", "2", "--trials", str(tmp_path / "trials.jsonl")]
    sets = [x for k, v in EXTRA.items() for x in ("--set", f"{k}={json.dumps(v)}")]
    with pytest.raises(SystemExit):                                          # REL needs the re-rank (stage C runs there)
        cli.main(["--profile", "REL", "--preset", "core", *base, "--space", str(space), "--study-dir", str(tmp_path / "x"), *sets])
    with pytest.raises(SystemExit):                                          # the option belongs to a profile space
        cli.main(["--profile", "SELF", *base, "--space", str(space), "--unmeasured-options",
                  "--study-dir", str(tmp_path / "y"), *sets])
    out = tmp_path / "cli"
    argv = ["--profile", "REL", "--preset", "core", *base, "--space", str(space), "--study-dir", str(out), "--rerank-seeds", "23",
            "--rerank-top-k", "1", "--stage-c-grid", "train.rel_l2=[0.001,0.1]", *sets]
    try:
        code = cli.main(argv)
    except SystemExit as exc:                                               # trainer.finish may exit
        code = exc.code
    rep = json.loads([ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("{")][-1])
    assert code == 0 and rep["output_kind"] == P.HPO_OUTPUT_REL and rep["procedure"]["stage_c"] == {"train.rel_l2": 0.001}
    rec = json.loads((out / hpo_rel.REL_STUDY_FILE).read_text(encoding="utf-8"))
    assert rec["procedure"] == rep["procedure"] and rec["stage_c"]["grid"] == [{"train.rel_l2": 0.001}, {"train.rel_l2": 0.1}]
    assert json.loads((out / "study.json").read_text(encoding="utf-8"))["meta"] == {"system": "LATVORA-1-REL"}


def complete_train_config(cfg):
    """Supply only the required training envelope for isolated parent-isolation tests."""
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("device", {})["name"] = "cpu"
    cfg.setdefault("label", {})["span_slack_seconds"] = 0.0
    cfg["panels"] = [{"name": PANEL, "path": "unused-in-config-test", "bar_seconds": 86400.0}]
    cfg["split"] = F1.split()
    return cfg


def test_signed_location_can_be_searched_as_an_opt_in_stage_c_candidate():
    from rmf import hpo_rel as REL_HPO
    from rmf import profiles as P
    from rmf.config import load_config
    base = load_config()
    grid = {"net.rel_loc": [False, True], "net.rel_loc_bound": [0.25, 0.5],
            "net.rel_stats": [["z2"], ["z2", "ret", "breadth"]]}
    points = REL_HPO.stage_c_grid(base, grid)
    assert len(points) == 8
    assert any(p["net.rel_loc"] is True and p["net.rel_stats"] == ["z2", "ret", "breadth"] for p in points)
    # An opt-in REL location candidate must not leak into the SELF parent's architecture.
    cfg = load_config(overrides=[
        "net.mode=relational", "net.family=D", "net.head_shape=pooled", "net.loc_mode=structured",
        "net.head_scale=unit", "net.drift_mode=zero", "feature.extra_scale_features=true", 'net.rel_stats=["z2"]', "net.rel=xs", "data.xs_stats=true",
        "net.context_pool=none", "net.rel_loc=true", "net.rel_loc_bound=0.25"])
    parent = P.self_base_config(complete_train_config(cfg))
    assert parent["net"]["mode"] == "self" and parent["net"]["rel"] == "none"
    assert parent["net"]["rel_loc"] is False and parent["net"]["rel_loc_bound"] == 0.5


def test_stage_c_quality_label_never_claims_independent_proof():
    from rmf.hpo_rel import stage_quality
    assert stage_quality({})["status"] == "no_usable_comparison"
    assert stage_quality({"diff": 0.03, "se": 0.01})["status"] == "no_mean_gain_vs_self"
    assert stage_quality({"diff": -0.02, "se": 0.03})["status"] == "gain_not_statistically_resolved"
    assert stage_quality({"diff": -0.20, "se": 0.01})["status"] == "candidate_gain_needs_independent_test"
    assert stage_quality({"diff": -0.20, "se": None})["status"] == "mean_gain_without_usable_uncertainty"
    for candidate in ({"diff": -0.20, "se": 0.01}, {"diff": 0.03, "se": 0.01}):
        q = stage_quality(candidate)
        assert q["independent_confirmation"] is False and q["production_proven"] is False


def test_conditional_rel_location_hpo_grid_and_self_parent_isolation():
    from rmf import profiles as Profile
    from rmf.config import load_config
    base = load_config()
    with pytest.raises(hpo.HPOError, match="net.rel_loc_own"):
        hpo_rel.stage_c_grid(base, {"net.rel_loc": [False, True], "net.rel_loc_own": [False, True]})
    pts = hpo_rel.stage_c_grid(base, {"net.rel_loc": [True], "net.rel_loc_own": [False, True]})
    assert len(pts) == 2
    assert any(p["net.rel_loc_own"] for p in pts)
    rel = load_config(overrides=["net.mode=relational", "net.family=D", "net.rel=xs", "data.xs_stats=true",
                                 "net.loc_mode=structured", "feature.extra_scale_features=true", 'net.rel_stats=["z2"]', "net.rel_loc=true", "net.rel_loc_own=true"])
    own = Profile.self_base_config(complete_train_config(rel))
    assert not own["net"]["rel_loc"] and not own["net"]["rel_loc_own"] and own["net"]["rel"] == "none"


def test_stage_c_direction_gate_grid_checks_dependency_before_training():
    from rmf.config import load_config
    base = load_config()
    with pytest.raises(hpo.HPOError, match="direction gate requires"):
        hpo_rel.stage_c_grid(base, {"train.rel_gate_direction": ["off", "improve"]})
    ready = load_config(overrides=["train.rel_forward_gate=true", "net.family=D",
                                   "net.rel=xs", "data.xs_stats=true",
                                   "net.rel_loc=true", "feature.extra_scale_features=true", 'net.rel_stats=["z2"]', "net.loc_mode=structured"])
    grid = hpo_rel.stage_c_grid(ready, {"train.rel_gate_direction": ["off", "improve"]})
    assert len(grid) == 2 and grid[-1]["train.rel_gate_direction"] == "improve"


def test_direction_gate_is_rel_only_not_in_frozen_self_study():
    from rmf import profiles as P
    from rmf.config import load_config
    rel = load_config(overrides=[
        "net.family=D", "net.mode=relational", "net.rel=xs",
        "net.loc_mode=structured", "net.rel_loc=true", "net.rel_loc_own=true",
        "data.xs_stats=true", "feature.extra_scale_features=true", 'net.rel_stats=["z2"]', "train.rel_forward_gate=true",
        "train.rel_gate_direction=improve"])
    base = P.self_base_config(complete_train_config(rel))
    assert base["net"]["rel"] == "none"
    assert base["net"]["rel_loc"] is False and base["net"]["rel_loc_own"] is False
    assert base["train"]["rel_gate_direction"] == "off"
    assert rel["train"]["rel_gate_direction"] == "improve"
