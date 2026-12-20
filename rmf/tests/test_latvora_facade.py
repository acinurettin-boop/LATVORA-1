"""The LATVORA-1 facade end to end (``rmf/latvora.py``; ``rmf/scripts/latvora.py``).

CPU, a small synthetic hourly store written to disk (six streams of one market), the release profiles with a tiny epoch
budget.  One chain, in the order an operator would run it:

    train SELF -> train REL on it -> fine-tune -> update -> make bundle -> predict bundle -> register / promote /
    rollback -> predict into a ledger -> settle -> monitor

Checked along the way: the configs are the profile configs; the REL artifact holds the SELF tensors byte for byte plus
the loadings; REL forecasts without context are bit-equal to SELF forecasts; every facade return value is JSON-able; a
panel without a hand-written weight table trains (equal primary weights, reported); nothing is overwritten.
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from rmf import adapt
from rmf import latvora as L
from rmf import profiles as P
from rmf.artifact import load_artifact
from rmf.config import config_hash, iso_to_ns
from rmf.ids import MetaTable
from rmf.ledger import Ledger
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars

BAR = 3600.0
PANEL = "P-SYN"
N_STREAMS, N_BARS = 6, 2300                       # 2015-01-01 .. 2015-04-06, hourly
SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-02-20T00:00:00+00:00",
         "validation_start": "2015-02-20T00:00:00+00:00", "validation_end": "2015-03-05T00:00:00+00:00"}
NEW = ("2015-03-05T00:00:00+00:00", "2015-04-05T00:00:00+00:00")
# a tiny budget; the relational support rule scaled to the size of the synthetic market (the profile's 20 000 rows / 10
# peers would leave nothing to fit on 6 streams)
EXTRA = {"train.max_epochs": 2, "train.warmup_steps": 5, "train.deterministic": True, "data.batch": 256,
         "train.rel_min_group_rows": 500, "net.rel_min_peers": 3}
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "latvora.py"


def _json(obj):
    return json.loads(json.dumps(obj, allow_nan=False))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("latvora_facade")
    bars, inst = make_synthetic_bars("leadlag", N_STREAMS, N_BARS, BAR, 5)
    store_dir = root / "store"
    Store.build(bars, MetaTable.from_dict(inst), name="syn").save(store_dir)
    panels = [{"name": PANEL, "path": str(store_dir), "bar_seconds": BAR}]
    rep_self = L.train("SELF", BAR, panels=panels, split=SPLIT, out_dir=root / "self", device="cpu", extra=EXTRA,
                       external=True, preset="core")
    rep_rel = L.train("REL", BAR, panels=panels, split=SPLIT, out_dir=root / "rel", device="cpu", extra=EXTRA,
                      external=True, self_artifact=rep_self["artifact"])
    return {"root": root, "store": str(store_dir), "panels": panels, "self": rep_self, "rel": rep_rel,
            "sids": inst["truth"]["sids"]}


# ----------------------------------------------------------------------------------------------------- training
def test_self_training_uses_the_profile_config_and_reports_the_weight_rule(world):
    rep = _json(world["self"])
    assert rep["release"] == "LATVORA-1" and rep["variant"] == "SELF" and rep["profile"] == "latvora1_self_3600"
    assert rep["interrupted"] is False and Path(rep["artifact"]).is_file() and rep["model_id"]
    # no table carries this panel: equal weights over the d = 1 cells of the profile's evaluation grid
    assert rep["weights"]["source"] == "equal_primary" and rep["weights"]["cells"] == [[1, 1], [1, 4], [1, 24]]
    cfg = json.loads((Path(rep["out_dir"]) / "config.json").read_text(encoding="utf-8"))
    want = P.profile_config("SELF", BAR, panels=world["panels"], split=SPLIT, device="cpu", external=True, extra=EXTRA)
    assert cfg == want and rep["config_hash"] == config_hash(want)
    assert cfg["train"]["selection_stride"] == 1 and cfg["calibration"]["method"] == "none"
    art = load_artifact(rep["artifact"])
    assert art.is_v2 and art.scope.get("research_evidence") is False and art.calibration["method"] == "none"
    # dense selection: every observed target bar of the selection slice (6 streams x 13 days x 24 bars)
    assert rep["selection_rows"] == N_STREAMS * 13 * 24
    with pytest.raises(FileExistsError):
        L.train("SELF", BAR, panels=world["panels"], split=SPLIT, out_dir=rep["out_dir"], device="cpu", extra=EXTRA)


def test_rel_is_the_self_base_plus_loadings_and_degrades_exactly(world):
    rs, rr = world["self"], _json(world["rel"])
    assert rr["variant"] == "REL" and rr["base_model_id"] == rs["model_id"] and rr["model_id"] != rs["model_id"]
    assert rr["artifacts"]["self"] == rs["artifact"] and rr["steps"]["self"]["reused"] is True
    assert "NOT shown" in rr["statement"] and rr["steps"]["rel"]["forward_gate"] is True
    a_self, a_rel = load_artifact(rs["artifact"]), load_artifact(rr["artifact"])
    assert set(a_rel.tensors) - set(a_self.tensors) == {"xs.B"}
    for name, t in a_self.tensors.items():                        # the base tensors, byte for byte
        assert a_rel.tensors[name].dtype == t.dtype and a_rel.tensors[name].tobytes() == t.tobytes(), name
    assert a_rel.variant == "REL" and a_rel.base_model_id == a_self.model_id and a_rel.parent_model_id == a_self.model_id
    market = rr["steps"]["rel"]["markets"]["24x7"]
    assert market["supported"] is True and isinstance(market["admitted"], bool) and market["trained"] == market["admitted"]
    # without context the REL forecast IS the SELF forecast
    asof = "2015-03-04T12:00:00+00:00"
    kw = dict(asof=asof, queries=[[0, 1], [1, 4], [1, 24]], device="cpu", issued_at=asof)
    p_self = L.predict(rs["artifact"], world["store"], world["sids"][:3], context=[], **kw)
    p_rel = L.predict(rr["artifact"], world["store"], world["sids"][:3], context=[], **kw)
    assert p_self["status"] == {"OK": 9} == p_rel["status"]
    for a, b in zip(p_self["rows"], p_rel["rows"]):
        assert a["distribution"] == b["distribution"] and a["expected_return_bps"] == b["expected_return_bps"]
        assert a["model_id"] == rs["model_id"] and b["model_id"] == rr["model_id"]
    _json(p_rel)
    # with the peers in context the relational term is live exactly when the market's loading was admitted
    p_ctx = L.predict(rr["artifact"], world["store"], world["sids"][:3], **kw)
    same = all(a["distribution"] == b["distribution"] for a, b in zip(p_ctx["rows"], p_rel["rows"]))
    assert same == (not market["trained"])


def test_two_step_rel_training_and_resume(world, tmp_path):
    hooks = {"stop_after_epoch": 1}
    out = tmp_path / "rel2"
    first = L.train("REL", BAR, panels=world["panels"], split=SPLIT, out_dir=out, device="cpu", extra=EXTRA,
                    external=True, hooks=hooks, preset="core")
    assert first["interrupted"] is True and first["artifact"] is None and (out / "latvora.json").is_file()
    done = _json(L.resume(out, "cpu"))
    assert done["interrupted"] is False and done["action"] == "resume" and done["variant"] == "REL"
    # the same profile, binding and seed: the SELF base is the model of the stand-alone SELF training
    assert done["base_model_id"] == world["self"]["model_id"] and done["model_id"] == world["rel"]["model_id"]
    assert Path(done["artifacts"]["self"]).is_file() and Path(done["artifacts"]["rel"]).is_file()
    again = L.resume(out, "cpu")                                   # nothing left to do: the finished steps are read back
    assert again["model_id"] == done["model_id"]
    info = _json(L.inspect(out))
    assert info["kind"] == "run_directory" and info["variant"] == "REL" and set(info["steps"]) == {"self", "rel"}
    with pytest.raises(FileNotFoundError):
        L.resume(tmp_path / "nothing", "cpu")


def test_joint_hybrid_rel_trains_and_resumes_via_facade(world, tmp_path):
    out = tmp_path / "joint"
    extra = {**EXTRA, "train.rel_stage": "joint", "net.head_shape": "hybrid",
             "net.context_fusion": True, "train.row_stride": 8, "train.rel_forward_gate": False}
    first = L.train("REL", BAR, panels=world["panels"], split=SPLIT, out_dir=out, device="cpu",
                    extra=extra, external=True, hooks={"stop_after_epoch": 1}, preset="core")
    assert first["interrupted"] and first["artifacts"] == {}
    assert (out / "rel" / "last.pt").is_file()
    assert not (out / "self").exists()
    done = _json(L.resume(out, "cpu"))
    art = load_artifact(done["artifacts"]["rel"])
    assert done["rel_stage"] == "joint" and done["variant"] == "REL" and not done["measured_member"]
    assert done["model_id"] == L.resume(out, "cpu")["model_id"]
    assert art.variant == "REL" and art.base_model_id is None
    assert art.configs["net"]["head_shape"] == "hybrid"
    assert L.inspect(out)["steps"].keys() == {"rel"}
    before = tmp_path / "frozen-parent-not-usable"
    with pytest.raises(L.LatvoraError, match="self_artifact requires"):
        L.train("REL", BAR, panels=world["panels"], split=SPLIT, out_dir=before, device="cpu",
                extra=extra, self_artifact=world["self"]["artifact"])
    assert not before.exists()




@pytest.mark.parametrize("variant", ("SELF", "REL"))
def test_full_hybrid_fresh_vocab_and_recorded_v1_resume(variant, tmp_path):
    bar = 86400
    bars, inst = make_synthetic_bars("null", 6, 130, bar, 23)
    store = Store.build(bars, MetaTable.from_dict(inst), name="vocab-fixture")
    t0 = inst["truth"]["t0_ns"]

    def when(offset):
        return datetime.fromtimestamp(t0 / 1e9 + offset * bar, timezone.utc).isoformat()

    panels = [{"name": "fixture", "path": str(tmp_path / "unused"), "bar_seconds": bar}]
    split = {"train_start": when(55), "train_end": when(89),
             "validation_start": when(89), "validation_end": when(124)}
    extra = {"train.max_epochs": 1, "train.stage_a_epochs": 0, "train.row_stride": 8, "train.cold_start_bars": 0,
             "train.deterministic": True, "train.selection_max_rows": 16, "net.rel_min_peers": 3}
    run = dict(panels=panels, split=split, device="cpu", store=store)

    fresh = L.train(variant, bar, out_dir=tmp_path / "fresh", extra=extra, **run)
    art = load_artifact(fresh["artifact"])
    assert art.is_v2 and art.variant == variant and art.cat_vocab == store.meta.vocab
    assert art.scope["scope_mode"] == "grid" and art.configs["net"]["head_shape"] == "hybrid"

    asof = iso_to_ns(when(125))
    records = inst["instruments"]
    future_revision = {**records[0], "asset_class": "aaa-future", "available_at_ns": asof + 1, "revision_id": 1}
    shifted = Store.build(bars, MetaTable.from_records([*records, future_revision]), name=store.name)
    assert shifted.meta.vocab["asset_class"] == ["aaa-future", *store.meta.vocab["asset_class"]]
    target, *peers = inst["truth"]["sids"]
    request = dict(asof=asof, issued_at=asof, queries=[[1, 1]], device="cpu", stable_cpu=True,
                   context=peers if variant == "REL" else [])
    original = L.predict(fresh["artifact"], store, [target], **request)["rows"][0]
    replay = L.predict(fresh["artifact"], shifted, [target], **request)["rows"][0]
    assert original["status"] == replay["status"] == "OK"
    assert original["forecast_key"] == replay["forecast_key"] and original["forecast_key"] is not None
    assert original["distribution"] == replay["distribution"]

    old = tmp_path / "v1"
    first = L.train(variant, bar, out_dir=old, extra={**extra, "artifact.schema": "v1", "train.max_epochs": 2},
                    hooks={"stop_after_epoch": 1}, **run)
    assert first["interrupted"]
    if variant == "REL":
        cfg = json.loads((old / "latvora.json").read_text(encoding="utf-8"))["config_rel"]
    else:
        cfg = json.loads((old / "config.json").read_text(encoding="utf-8"))
    assert cfg["artifact"]["schema"] == "v1"
    done = L.resume(old, "cpu", store=store)
    assert not done["interrupted"] and done["config_hash"] == config_hash(cfg)
    assert not load_artifact(done["artifact"]).is_v2

    fresh_cfg = json.loads((Path(fresh["artifact"]).parent / "config.json").read_text(encoding="utf-8"))
    with pytest.raises(adapt.AdaptError, match="parent is a schema-v1 artifact"):
        adapt.init_from_resolution(done["artifact"], fresh_cfg, device="cpu", store=store)


def test_lagged_peer_holdout_builds_a_chronological_self_parent(world, tmp_path):
    report = L.train("REL", BAR, panels=world["panels"], split=SPLIT, out_dir=tmp_path / "held",
                     device="cpu", external=True, preset="core", extra={**EXTRA, "train.max_epochs": 1,
                     "train.rel_gate_holdout": .25, "train.rel_gate_placebo_days": 7})
    parent = load_artifact(report["artifacts"]["self"])
    child = load_artifact(report["artifacts"]["rel"])
    gate = child.configs["relational"]["forward_gate"]
    assert gate["placebo_days"] == 7
    assert child.base_model_id == parent.model_id
    assert parent.scope["available_from"] < parent.scope["selection_span"][1] == gate["holdout_start"]


# ----------------------------------------------------------------------------------------- continuing a model
def test_fine_tune_update_bundle_registry_and_monitor(world, tmp_path):
    rs = world["self"]
    # ---- fine-tune: more epochs on the parent's own spans; the parent is the epoch-0 candidate
    ft = _json(L.fine_tune(rs["artifact"], out_dir=tmp_path / "ft", device="cpu", what_is_new="two more epochs",
                           extra={"update.epochs": 2, "update.lr": 0.001}))
    assert ft["action"] == "fine_tune" and ft["outcome"] in ("fine_tuned", "parent_kept")
    assert ft["parent_model_id"] == rs["model_id"]
    if ft["outcome"] == "fine_tuned":
        assert load_artifact(ft["artifact_path"]).parent_model_id == rs["model_id"]
    # ---- incremental update with the bars after the parent's selection span
    up = _json(L.update(rs["artifact"], out_dir=tmp_path / "up", device="cpu", new_start=NEW[0], new_end=NEW[1],
                        old_eval_start=SPLIT["validation_start"], old_eval_end=SPLIT["validation_end"],
                        extra={"update.epochs": 2}))
    assert up["action"] == "update" and up["outcome"] in ("updated", "parent_kept") and up["parent_unchanged"] is True
    assert up["parent_model_id"] == rs["model_id"] and up["promoted"] is False and up["registered"] is False
    assert up["spans"]["new"] == [iso_to_ns(NEW[0]), iso_to_ns(NEW[1])] if "new" in up["spans"] else True
    if up["outcome"] == "updated":
        assert up["registry_entry"]["id"] == up["child_model_id"]
    assert load_artifact(rs["artifact"]).model_id == rs["model_id"]          # the parent file still verifies
    # ---- bundle of the hourly member
    bpath = tmp_path / "bundle.json"
    b = _json(L.make_bundle([rs["artifact"]], bpath))
    assert b["ok"] is True and b["bundle_id"] and b["members"][0]["model_id"] == rs["model_id"]
    assert L.inspect(bpath)["kind"] == "bundle" and L.inspect(bpath)["ok"] is True
    asof = "2015-03-04T12:00:00+00:00"
    insts = [s.split("@")[0] for s in world["sids"][:2]]
    pb = _json(L.predict_bundle(bpath, {BAR: world["store"]}, insts, asof=asof, horizon_seconds=[3600.0, 14400.0],
                                device="cpu", issued_at=asof))
    assert pb["n"] == 4 and pb["status"] == {"OK": 4} and all(r["bundle_id"] == b["bundle_id"] for r in pb["rows"])
    single = L.predict(rs["artifact"], world["store"], world["sids"][:1], asof=asof, queries=[[0, 1]], device="cpu",
                       issued_at=asof)["rows"][0]
    assert pb["rows"][0]["distribution"]["weights"] == single["distribution"]["weights"]
    # ---- registry: candidates, an explicit promotion, a rollback
    reg = tmp_path / "registry"
    e_self = _json(L.register(reg, rs["artifact"], actor="test"))["entry"]
    e_rel = L.register(reg, world["rel"]["artifact"], actor="test")["entry"]
    assert e_self["status"] == "candidate" and e_self["variant"] == "SELF" and e_rel["variant"] == "REL"
    second = up["artifact_path"] if up["outcome"] == "updated" else (ft.get("artifact_path") if ft["outcome"] == "fine_tuned"
                                                                     else None)
    pr = _json(L.promote(reg, rs["model_id"], "owner", "first release"))
    assert pr["entry"]["status"] == "champion" and pr["champions"]
    if second is not None:
        e2 = L.register(reg, second, actor="test")["entry"]
        assert L.promote(reg, e2["id"], "owner", "update passed its gate")["entry"]["status"] == "champion"
        rb = _json(L.rollback(reg, rs["model_id"], "owner", "back to the first release"))
        assert rb["entry"]["id"] == rs["model_id"] and rb["entry"]["status"] == "champion"
    with pytest.raises(Exception, match="actor|reason"):
        L.promote(reg, e_rel["id"], "", "")
    # ---- forecasts into a ledger, outcomes, the drift monitor
    ledger = tmp_path / "ledger.sqlite"
    Ledger(ledger).close()
    t0 = iso_to_ns("2015-03-05T00:00:00+00:00")
    n = 0
    for k in range(40):
        t = t0 + k * 6 * 3600 * 10 ** 9
        r = L.predict(rs["artifact"], world["store"], world["sids"], asof=int(t), queries=[[0, 1]], device="cpu",
                      issued_at=int(t) + 60 * 10 ** 9, ledger=ledger, include_distribution=False)
        assert r["status"] == {"OK": N_STREAMS} and r["ledger"]["n_issued"] == N_STREAMS and not r["ledger"]["rejected"]
        n += N_STREAMS
    st = _json(L.settle(ledger, world["store"]))
    assert st["settled"] == n and st["rejected"] == {}
    mon = _json(L.monitor(ledger, rs["model_id"], evidence="retrospective", artifact=rs["artifact"]))
    assert mon["action"] == "monitor" and mon["n"] == n and mon["changes_nothing"] is True and mon["evidence"] == "retrospective"
    assert mon["by_dh"][0]["d"] == 0 and mon["by_dh"][0]["h"] == 1 and mon["recommendation"] in ("none", "core_refit", "investigate")
    assert L.monitor(ledger, rs["model_id"])["n"] == 0             # nothing was issued live: historical forecasts are not live evidence


# ------------------------------------------------------------------------------------------- profile / inspect
def test_profile_hpo_space_and_inspect_are_json_reports(world):
    pr = _json(L.profile("REL", 900, preset="core"))
    assert pr["name"] == "latvora1_rel_900" and pr["measured"] is True and pr["overrides"]["net.rel"] == "xs"
    assert pr["overrides"] == P.release_profile("REL", 900) and pr["inert_keys"] == P.inert_keys("REL", 900)
    assert _json(L.profile("SELF", 300, preset="core"))["measured"] is False
    sp = _json(L.hpo_space("SELF", 3600, preset="core"))
    assert sp["objective"] == "sel_dense_forward" and sp["constraints"] == {"max_params": None}
    info = _json(L.inspect(world["self"]["artifact"]))
    assert info["kind"] == "artifact" and info["model_id"] == world["self"]["model_id"] and info["variant"] == "SELF"
    assert info["scope_mode"] == "range" and info["research_evidence"] is False and info["integrity_ok"] is True
    assert info["n_params"] == world["self"]["n_params"] and info["bar_seconds"] == BAR
    run = L.inspect(world["self"]["out_dir"])
    assert run["kind"] == "run_directory" and run["artifact"]["model_id"] == world["self"]["model_id"]
    with pytest.raises(FileNotFoundError):
        L.inspect(world["root"] / "missing")
    with pytest.raises(P.ProfileError):
        L.profile("XL", 3600)


# ------------------------------------------------------------------------------------------------ command line
def _cli():
    spec = importlib.util.spec_from_file_location("_rmf_script_latvora_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("variant", ["SELF", "REL"])
def test_scratch_default_matches_full_hybrid_for_cli_and_facade(tmp_path, monkeypatch, variant):
    class ConfigCaptured(Exception):
        pass

    configs = []

    def capture(cfg, *args, **kwargs):
        configs.append(cfg)
        raise ConfigCaptured

    monkeypatch.setattr(L, "_fit_network", capture)
    bar = 3600.0
    panel = "LATVORA-3600"
    cli = _cli()
    args = cli.build_parser().parse_args([
        "train", "--variant", variant, "--bar-seconds", str(bar), "--store", str(tmp_path / "data"),
        "--train-start", SPLIT["train_start"], "--train-end", SPLIT["train_end"],
        "--validation-end", SPLIT["validation_end"], "--out", str(tmp_path / "cli"), "--device", "cpu",
        "--external",
    ])
    args.panel = panel
    args.validation_start = SPLIT["validation_start"]
    with pytest.raises(ConfigCaptured):
        cli.run(args)
    common = dict(panels=[{"name": panel, "path": args.store, "bar_seconds": bar}], split=SPLIT, device="cpu",
                  external=True)
    for i, options in enumerate(({}, {"extra": {}}, {"extra": None}, {"preset": "full-hybrid"},
                                 {"size": "core"}, {"policy": "balanced"}, {"dims": {"n_classes": 3}})):
        with pytest.raises(ConfigCaptured):
            L.train(variant, bar, out_dir=tmp_path / f"facade-{i}", **common, **options)
        assert configs[-1] == configs[0]
    optimizer_only = {"train.lr": 0.00021}
    for preset in (None, "full-hybrid"):
        with pytest.raises(ConfigCaptured):
            L.train(variant, bar, out_dir=tmp_path / f"optimizer-{preset}", extra=optimizer_only,
                    preset=preset, **common)
    assert configs[-1] == configs[-2] == {**configs[0], "train": {**configs[0]["train"], "lr": 0.00021}}
    cfg = configs[0]
    assert (cfg["net"]["head_shape"], cfg["net"]["encoder"], cfg["net"]["scale_encoder"]) == (
        "hybrid", "tcn", "transformer")
    assert cfg["net"]["context_fusion"] and cfg["net"]["scale_har_skip"]
    assert cfg["calibration"]["method"] == "conformal_quantile"
    if variant == "REL":
        assert cfg["train"]["rel_stage"] == "joint"
        assert cfg["net"]["rel_hidden"] == 256 and cfg["net"]["cross_channel"]


def test_fresh_facade_keeps_explicit_presets_sizing_and_parents(tmp_path, monkeypatch):
    panel = [{"name": PANEL, "path": str(tmp_path / "data"), "bar_seconds": BAR}]
    common = dict(panels=panel, split=SPLIT, device="cpu")
    configs = []

    def capture(cfg, *args, **kwargs):
        configs.append(cfg)
        return {"interrupted": True}, None

    monkeypatch.setattr(L, "_fit_network", capture)
    base = P.profile_config("SELF", BAR, **common)
    report = L.train("SELF", BAR, out_dir=tmp_path / "core", preset="core", **common)
    assert configs[-1] == base and report["measured_member"]
    L.train("SELF", BAR, out_dir=tmp_path / "named-v2", preset="v2", **common)
    assert configs[-1] == P.profile_config("SELF", BAR, extra=P.preset_overrides("v2", "SELF", BAR), **common)
    for preset in (None, "full-hybrid"):
        out = tmp_path / f"sized-{preset}"
        with pytest.raises(L.LatvoraError, match="preset='core'"):
            L.train("SELF", BAR, out_dir=out, size="w128", preset=preset, **common)
        assert not out.exists()
    dims = {"n_classes": 3, "n_groups": 4}
    L.train("SELF", BAR, out_dir=tmp_path / "sized-core", preset="core", size="w128", dims=dims, **common)
    assert configs[-1] == P.profile_config("SELF", BAR, size="w128", dims=dims, **common)

    legacy = tmp_path / "model.rmf"
    legacy.touch()

    def capture_transfer(parent, cfg, **kwargs):
        assert parent == legacy and cfg == base
        return {"init_tensors": {}, "lineage": {}}

    monkeypatch.setattr(adapt, "init_from_resolution", capture_transfer)
    L.train("SELF", BAR, out_dir=tmp_path / "transfer", init_from=legacy, **common)
    assert configs[-1] == base

    def capture_rel(out, manifest, head, **kwargs):
        return manifest

    monkeypatch.setattr(L, "_train_rel_steps", capture_rel)
    result = L.train("REL", BAR, out_dir=tmp_path / "frozen", self_artifact=legacy, **common)
    assert result["self_artifact"] == str(legacy)
    assert result["config_self"] == base
    assert result["config_rel"]["train"]["rel_stage"] == "frozen_base"
    assert result["config_rel"]["net"]["head_shape"] == "pooled"

    # The measured flag follows the selected recipe, including an explicit head override.
    report = L.train("SELF", BAR, out_dir=tmp_path / "head-override",
                     extra={"net.head_shape": "pooled", "budget.compact_hybrid_context": False}, **common)
    assert configs[-1]["net"]["head_shape"] == "pooled" and not report["measured_member"]


@pytest.mark.parametrize("variant", ["SELF", "REL"])
def test_fresh_discovery_matches_full_hybrid_without_building(monkeypatch, variant):
    def unexpected_build(*args):
        pytest.fail("build=False must skip network construction")

    monkeypatch.setattr(L, "_built_counts", unexpected_build)
    cli = _cli()
    for command in ("profile", "hpo-space", "plan", "min-history"):
        args = [command, "--variant", variant, "--bar-seconds", "3600"]
        if command == "plan":
            args.append("--no-build")
        result = cli.run(cli.build_parser().parse_args(args))
        assert result["preset"] == "full-hybrid"
    pr = L.profile(variant, BAR, external=True)
    assert pr == L.profile(variant, BAR, external=True, preset="full-hybrid")
    assert not pr["measured"] and pr["inert_keys"] is None
    assert pr["overrides"] == {**P.release_profile(variant, BAR, external=True),
                               **P.preset_overrides("full-hybrid", variant, BAR)}
    assert pr["describe"]["calibration_method"] == "conformal_quantile"
    assert pr["describe"]["eval_dh"] == [[d, h] for d in (1, 0) for h in (1, 6, 24)]
    history = L.minimum_history(variant, BAR)
    assert not history["history_free"] and history["fit_bars"] == 52
    no_build = L.plan(variant, BAR, size="core", dims={"n_classes": 7}, build=False)
    assert no_build["dims"]["n_classes"] == 7 and no_build["architecture"] == pr["describe"]["architecture"]
    assert no_build["closed_form"] is no_build["equals_closed_form"] is no_build["built"] is None
    if variant == "REL":
        assert pr["inactive_train_options"] == no_build["inactive_train_options"]
        assert pr["inactive_train_options"]["train.rel_l2"] == 0.35
    else:
        assert "inactive_train_options" not in pr and "inactive_train_options" not in no_build
    for discover in (L.profile, L.hpo_space, L.plan, L.minimum_history):
        with pytest.raises(L.LatvoraError, match="preset='core'"):
            discover(variant, BAR, size="w128")
    legacy = L.profile(variant, BAR, preset="v2")
    assert legacy["preset"] == "v2" and not legacy["measured"]
    assert "inactive_train_options" not in legacy
    assert legacy["describe"]["architecture"]["scale_encoder"] == "summary"
    assert L.plan(variant, BAR, preset="v2", build=False)["closed_form"]["total"] > 0
    assert L.minimum_history(variant, BAR, preset="v2")["fit_bars"] == 76
    with pytest.raises(L.LatvoraError, match="fresh HPO supports"):
        L.hpo_space(variant, BAR, preset="v2")
    with pytest.raises(L.LatvoraError, match="policy must"):
        L.hpo_space(variant, BAR, policy="unknown")
    with pytest.raises(L.LatvoraError, match="unknown dimensions"):
        L.hpo_space(variant, BAR, dims={"unknown": 4})


@pytest.mark.parametrize("variant", ["SELF", "REL"])
def test_full_hybrid_plan_reports_built_counts(variant):
    import torch

    torch.set_num_threads(1)
    plan = L.plan(variant, BAR, dims={"n_classes": 5, "n_groups": 4})
    assert plan["architecture"]["head_shape"] == "hybrid"
    assert plan["closed_form"] is plan["equals_closed_form"] is None
    assert plan["built"]["total"] == sum(plan["built"]["blocks"].values())
    assert plan["built"]["blocks"]["scale_encoder"] > 0
    if variant == "REL":
        assert plan["built"]["blocks"]["xs"] > 0


def test_cli_has_every_sub_command_with_help_and_prints_json(world, tmp_path, capsys):
    cli = _cli()
    for cmd in ("train", "resume", "relational", "fine-tune", "update", "predict", "bundle", "predict-bundle", "inspect",
                "profile", "hpo-space", "register", "promote", "rollback", "settle", "monitor"):
        with pytest.raises(SystemExit) as exc:
            cli.main([cmd, "--help"])
        assert exc.value.code == 0 and "usage" in capsys.readouterr().out
    assert cli.main(["profile", "--variant", "SELF", "--bar-seconds", "86400", "--preset", "core"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["name"] == "latvora1_self_86400" and out["overrides"]["train.lr"] == 0.0003
    assert cli.main(["inspect", world["self"]["artifact"]]) == 0
    assert json.loads(capsys.readouterr().out)["model_id"] == world["self"]["model_id"]
    js = tmp_path / "pred.json"
    assert cli.main(["predict", "--artifact", world["self"]["artifact"], "--store", world["store"], "--targets",
                     world["sids"][0], "--asof", "2015-03-04T12:00:00+00:00", "--issued-at", "2015-03-04T12:00:00+00:00",
                     "--query", "0,1", "--query", "1,4", "--device", "cpu", "--json", str(js)]) == 0
    capsys.readouterr()
    assert json.loads(js.read_text(encoding="utf-8"))["status"] == {"OK": 2}
    # the relational stage alone, from the SELF run directory, through the command line
    rel_out = tmp_path / "rel_cli"
    assert cli.main(["relational", "--self", world["self"]["out_dir"], "--out", str(rel_out), "--device", "cpu",
                     "--set", "train.rel_min_group_rows=500", "--set", "net.rel_min_peers=3"]) == 0
    rep = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rep["model_id"] == world["rel"]["model_id"]              # deterministic stage: the same REL model
    assert cli.main(["inspect", str(tmp_path / "missing")]) == 2
    assert "error" in json.loads(capsys.readouterr().out)
    # a universe file gives the panel entry scripts/grid.py builds (stream lists and an explicit empty exclusion list)
    uni = tmp_path / "universe.json"
    uni.write_text(json.dumps({"panel": PANEL, "streams": world["sids"][:2]}), encoding="utf-8")
    assert cli._universe(uni, PANEL) == {"target_streams": world["sids"][:2], "context_streams": world["sids"][:2],
                                         "exclude_streams": []}
    assert cli._universe(None, PANEL) == {} and cli._query("1,4,25") == [1, 4, 25.0] and cli._pairs(["900=x"], "--source") == {900.0: "x"}
    with pytest.raises(SystemExit):
        cli.main(["train", "--help"])
    assert "Full Hybrid" in capsys.readouterr().out
    train_argv = ["train", "--variant", "REL", "--bar-seconds", str(BAR), "--store", str(world["store"]),
                  "--train-start", SPLIT["train_start"], "--train-end", SPLIT["train_end"],
                  "--validation-end", SPLIT["validation_end"], "--out", str(tmp_path / "new"), "--device", "cpu"]
    for old_preset in ("v2", "core"):
        with pytest.raises(SystemExit):
            cli.main([*train_argv, "--preset", old_preset])
        assert "invalid choice" in capsys.readouterr().err
    assert cli.main([*train_argv, "--set", "net.head_shape=pooled"]) == 2
    assert "Full Hybrid architecture" in json.loads(capsys.readouterr().out)["error"]
    assert not (tmp_path / "new").exists()
