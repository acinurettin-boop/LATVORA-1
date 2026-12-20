"""Required architecture and actual joint-fit dispatch of the fresh HPO profiles."""
from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rmf import profiles as P


SPLIT = {"train_start": "2015-01-01T00:00:00Z", "train_end": "2015-05-01T00:00:00Z",
         "validation_start": "2015-05-01T00:00:00Z", "validation_end": "2015-07-01T00:00:00Z"}


def hybrid_config(variant="REL", bar=86400, *, external=False, extra=None):
    return P.profile_config(variant, bar, panels=[{"name": "P-TEST", "path": "unused", "bar_seconds": bar}],
                            split=SPLIT, external=external,
                            extra={**P.preset_overrides(P.FULL_HYBRID_PRESET, variant, bar), **(extra or {})})


@pytest.mark.parametrize("variant", ("SELF", "REL"))
@pytest.mark.parametrize("bar", (60, 300, 900, 3600, 86400))
def test_space_matches_the_actual_full_hybrid_profile(variant, bar):
    for external in (False, True):
        cfg = hybrid_config(variant, bar, external=external)
        out = P.full_hybrid_hpo_space(variant, bar, external=external)
        assert out == P.full_hybrid_hpo_space(variant, bar, external=external, config=cfg)
        assert out["preset"] == "full-hybrid" and out["measured"] is False
        assert out["procedure"]["output_kind"] == (P.HPO_OUTPUT_SELF if variant == "SELF" else "joint_trainer_hyperparameters")
        rows = cfg["train"]["selection_max_rows"]
        assert out["selection"]["stride"] == 1 and out["selection"]["max_rows"] == rows
        # intraday REL selects on 2048 (4096 at <= 15m) rows
        assert rows == (768 if variant == "SELF" or bar >= 86400 else (4096 if bar <= 900 else 2048))
        assert "stage_c" not in out and "net.scale_encoder" not in out["space"]
        assert out["base"]["data.batch"] == 16 and out["base"]["train.ema_decay"] == .985
        assert out["fixed_architecture"]["calibration.method"] == "conformal_quantile"
        assert "conformal" in out["non_searchable"]["calibration."]
        assert all(k % 2 == 0 for k in out["space"]["net.mixture_k"]["choices"])
        assert all(w % cfg["net"]["scale_encoder_heads"] == 0 for w in out["space"]["net.scale_encoder_width"]["choices"])
        assert out["base"].get("net.rel_hidden") == (256 if variant == "REL" else None)
        for key, spec in out["space"].items():
            assert (spec["choices"][0] == out["base"][key] if "choices" in spec else
                    spec["low"] <= out["base"][key] <= spec["high"])


@pytest.mark.parametrize("key", ("data.batch", "net.scale_encoder_depth", "net.rel_hidden"))
def test_integer_dimensions_refuse_float_sampling(key):
    cfg = hybrid_config()
    space = P.full_hybrid_hpo_space("REL", 86400, config=cfg)
    bounds = (256, 768) if key == "net.rel_hidden" else (2, 5)
    with pytest.raises(P.ProfileError, match="integer range"):
        P.check_full_hybrid_hpo_space(cfg, space, {key: {"type": "float", "low": bounds[0], "high": bounds[1]}})
    P.check_full_hybrid_hpo_space(cfg, space, {key: {"type": "int", "low": bounds[0], "high": bounds[1]}})


@pytest.mark.parametrize("key,values", [("net.scale_encoder", ["none"]), ("net.mixture_k", [3]),
                                         ("net.scale_encoder_width", [31]), ("train.ema_decay", [0.0]),
                                         ("net.rel_hidden", [0])])
def test_custom_space_preserves_the_required_modules(key, values):
    cfg = hybrid_config()
    space = P.full_hybrid_hpo_space("REL", 86400, config=cfg)
    with pytest.raises(P.ProfileError):
        P.check_full_hybrid_hpo_space(cfg, space, {key: {"choices": values}})


@pytest.mark.parametrize("key,value", [("net.rel_loc", False), ("data.fresh_pairs", False),
                                        ("net.loc_own", False), ("net.shape_state", False),
                                        ("net.scale_pool_stats", ["mean"]), ("calibration.method", "none")])
def test_base_cannot_disable_full_hybrid_paths(key, value):
    extra = {key: value}
    if key == "net.loc_own":
        # Verify both configuration and HPO guards. The daily impulse now
        # depends on loc_own, so isolate the second check from the first.
        with pytest.raises(P.ProfileError, match="dir_impulse needs net.loc_own"):
            hybrid_config(extra=extra)
        extra["net.dir_impulse"] = 0.
        extra["net.dir_impulse_eval_only"] = False
    cfg = hybrid_config(extra=extra)
    with pytest.raises(P.ProfileError, match=f"requires {key}"):
        P.full_hybrid_hpo_space("REL", 86400, config=cfg)


def cli_module():
    spec = importlib.util.spec_from_file_location("_rmf_script_full_hybrid_hpo_test",
                                                  Path(__file__).resolve().parents[1] / "scripts" / "hpo.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


def test_resume_resolves_existing_preset_and_fresh_does_not(tmp_path):
    cli = cli_module()
    args = SimpleNamespace(profile="REL", preset=None, resume=True, study_dir=tmp_path)
    study = tmp_path / "study.json"
    assert cli._profile_preset(args) == "full-hybrid"
    study.write_text('{"meta":{"system":"LATVORA-1-REL"}}', encoding="utf-8")
    assert cli._profile_preset(args) == "core"
    study.write_text('{"meta":null}', encoding="utf-8")
    assert cli._profile_preset(args) == "core"
    study.write_text('{"meta":{"profile_preset":"full-hybrid"}}', encoding="utf-8")
    assert cli._profile_preset(args) == "full-hybrid"
    args.preset = "core"
    assert cli._profile_preset(args) == "core"


def test_integer_enqueue_preserves_integral_float_and_refuses_fractional_before_storage(tmp_path, monkeypatch):
    from rmf import hpo, latvora

    cfg = hybrid_config(extra={"train.selection_stride": 1})
    cfg["hpo"]["objective_weights"] = cfg["calibration"]["weights_version"]
    cfg["hpo"]["space"] = {"data.batch": {"type": "int", "low": 8, "high": 32}}
    out = tmp_path / "never-created"
    def capture_identity(self):
        return self.identity

    monkeypatch.setattr(hpo._Runner, "run", capture_identity)
    args = dict(device="cpu", out_dir=out, folds=[hpo.FoldSplit("F1", **SPLIT)], seeds=[11],
                weights=latvora.protocol_weights(cfg, None)[0], objective=hpo.OBJECTIVE_DENSE)
    original = hpo.run_study(cfg, **args, enqueue=[{"data.batch": 16.0}])["enqueue"]
    assert type(original[0]["data.batch"]) is float and original[0]["data.batch"] == 16.0
    with pytest.raises(hpo.HPOError, match=r"enqueue: data.batch=16\.5 must be an integer"):
        hpo.run_study(cfg, **args, enqueue=[{"data.batch": 16.5}])
    with pytest.raises(hpo.HPOError, match=r"enqueue: data.batch=True must be an integer"):
        hpo.run_study(cfg, **args, enqueue=[{"data.batch": True}])
    assert not out.exists()


def test_cli_fresh_joint_rel_runs_one_native_hybrid_cell(tmp_path, capsys, monkeypatch):
    from rmf.artifact import load_artifact
    from rmf.ids import MetaTable
    from rmf.store import Store
    from rmf.synthetic import make_synthetic_bars

    cli = cli_module()
    bars, instruments = make_synthetic_bars("leadlag", 3, 206, 86400., 1)
    store = tmp_path / "store"
    Store.build(bars, MetaTable.from_dict(instruments), name="syn").save(store)
    folds = tmp_path / "folds.json"
    folds.write_text(json.dumps({"folds": [{"name": "F1", "train_start": SPLIT["train_start"],
                                             "selection_start": SPLIT["validation_start"], "selection_end": SPLIT["validation_end"],
                                             "eval_start": SPLIT["validation_end"], "eval_end": "2015-08-01T00:00:00Z"}]}), encoding="utf-8")
    space = tmp_path / "space.json"
    space.write_text('{"train.lr":{"choices":[0.00015]}}', encoding="utf-8")
    study = tmp_path / "study"
    argv = ["--profile", "REL", "--panel", "P-TEST", "--bar-seconds", "86400", "--store", str(store),
            "--folds", str(folds), "--fold", "F1", "--seeds", "11", "--space", str(space),
            "--study-dir", str(study), "--device", "cpu", "--n-trials", "1", "--trials", str(tmp_path / "trials.jsonl")]
    sets = {"net.rel_min_peers": 1, "data.horizon_max": 3, "data.eval_dh": [[1, 1], [1, 3], [0, 1]],
            "train.max_epochs": 1, "train.deterministic": True, "train.selection_max_rows": 37}
    for key, value in sets.items():
        argv += ["--set", f"{key}={json.dumps(value)}"]
    assert cli.main(argv) == 0
    report = json.loads([s for s in capsys.readouterr().out.splitlines() if s.startswith("{")][-1])
    assert report["counts"]["complete"] == 1
    meta = json.loads((study / "study.json").read_text("utf-8"))
    assert meta["meta"]["profile_preset"] == "full-hybrid" and meta["output_kind"]["kind"] == "joint_trainer_hyperparameters"
    assert meta["objective"]["selection_anchor_policy"] == {"mode": "target_close", "stride": 1, "max_rows": 37}
    path, = study.rglob("model.rmf")
    artifact_bytes = hashlib.sha256(path.read_bytes()).digest()
    art = load_artifact(path)
    assert art.variant == "REL" and art.configs["train"]["rel_stage"] == "joint"
    assert art.configs["net"]["head_shape"] == "hybrid" and art.configs["net"]["rel_hidden"] == 256
    assert art.configs["calibration"]["method"] == "conformal_quantile"
    assert art.configs["train"]["selection_max_rows"] == 37
    assert not (study / "rel_study.json").exists()

    def unexpected_fit(*args, **kwargs):
        pytest.fail("HPO resume must reuse its finished cell")

    monkeypatch.setattr(cli.trainer, "train", unexpected_fit)
    assert cli.main([*argv, "--resume"]) == 0
    assert hashlib.sha256(path.read_bytes()).digest() == artifact_bytes

@pytest.mark.parametrize("variant",["SELF","REL"])
@pytest.mark.parametrize("bar",[60,300,900,3600,14400,86400])
def test_tailguard_preset_promotion_is_full_hybrid_rel(variant,bar):
    # measured per resolution: {daily,intraday,5m}; 1m: dcc9125
    active=variant=="REL"
    assert P.preset_overrides("full-hybrid",variant,bar).get("net.tailguard",False) is active
    assert not P.preset_overrides("v2",variant,bar).get("net.tailguard",False)
    h=P.full_hybrid_hpo_space(variant,bar)
    if active:
        assert h["base"]["net.tailguard"] is True
        assert h["space"]["net.tailguard"]["choices"]==[True,False]
        old=hybrid_config(variant,bar,extra={"net.tailguard":False})
        assert old["net"]["tailguard"] is False
        old_h=P.full_hybrid_hpo_space(variant,bar,config=old)
        assert old_h["space"]["net.tailguard"]["choices"]==[False,True]
        P.check_full_hybrid_hpo_space(old,old_h,{"net.tailguard":{"choices":[False,True]}})
    else:
        assert "net.tailguard" not in h["space"]
