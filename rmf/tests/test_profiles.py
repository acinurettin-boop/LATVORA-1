"""LATVORA-1 release profiles (``rmf/profiles.py``; see the documentation).

CPU.  No training.  Under test:

* the SELF profiles of the three measured members (900 s, 3600 s, 86400 s) reproduce the merged config of the measured
  command lines (``runs/full/{h1_shprv, m15_shp, pf1_uself, wf1_uself}.cmd``, copied below) key by key, except for the
  three stated differences ``calibration.method``, ``train.selection_stride`` and ``net.loc_own`` (L25, switched on by
  the signed return requirement; zero-initialised); where the run directories exist the
  stored ``config.json`` and the recorded config hash are compared as well.  Nothing is skipped in the comparison: the
  data binding (panel path and streams, split, device, seed, the finer store's path) is GIVEN to ``profile_config`` and
  must come back equal;
* every profile validates for the bar sizes 60, 300, 900, 3600, 14400, 86400, 604800 s (and unusual ones);
* the JSON files of ``configs/models/`` are the function's output;
* ``external=True`` adds exactly three keys; REL = SELF + the relational keys;
* the inert keys change neither the network's tensors nor its batch need;
* the search space is searchable, holds the profile's value of every key, and its capacity dial passes 1e6 parameters;
* sizes (network sizing): the default IS the measured core; a size is opt-in, resolves to explicit keys (the
  config hash depends on the keys, never on the size text), is labelled ``measured: false``, keeps REL = SELF + the
  relational keys, and has its own search space.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rmf import hpo
from rmf import profiles as P
from rmf import trainer
from rmf.config import HASH_NEUTRAL_DEFAULTS, _flatten, config_hash, iso_to_ns, load_config
from rmf.features import FeatureConfig, prepare
from rmf.ids import MetaTable
from rmf.models.net import batch_need
from rmf.models.scale_encoder import ScaleEncoder
from rmf.sampler import DataConfig
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars

REPO = Path(__file__).resolve().parents[2]
BARS = (60, 300, 900, 3600, 14400, 86400, 604800)
SPLIT = {"train_start": "2021-01-01T00:00:00+00:00", "train_end": "2023-07-01T00:00:00+00:00",
         "validation_start": "2023-07-01T00:00:00+00:00", "validation_end": "2024-01-01T00:00:00+00:00"}
# the differences between a profile and the measured runs (module text of rmf/profiles.py): the two of the release
# design, and L25 (net.loc_own; a signed expected return is required; zero-initialised)
STATED_DIFFERENCES = {"calibration.method": ("none", "sigma_scale"), "train.selection_stride": (1, 0),
                      "net.loc_own": (True, False)}


@pytest.mark.parametrize("bar, horizons", [(60, (1, 5, 15, 60)), (300, (1, 3, 12, 72)), (900, (1, 4, 24, 96)),
                                           (3600, (1, 6, 24)), (86400, (1, 5, 21))])
@pytest.mark.parametrize("variant", ("REL", "SELF"))
def test_full_hybrid_preset_wires_the_native_architecture(bar, horizons, variant):
    overrides = P.preset_overrides(P.FULL_HYBRID_PRESET, variant, bar)
    panel = [{"name": "N", "path": "store", "bar_seconds": bar}]
    cfg = P.profile_config(variant, bar, panels=panel, split=SPLIT, extra=overrides)
    ladder = {(60, "REL"), (900, "SELF"), (900, "REL"), (3600, "SELF")}
    assert cfg["net"]["gmm_init"] == ("lepto_ladder" if (bar, variant) in ladder else "equal")
    if bar == 60:
        assert cfg["net"]["dir_core"] == ("dual_stream" if variant == "REL" else "none")
        assert cfg["net"]["dir_temporal_tcd"] is (variant == "REL")
    daily_rel = bar == 86400 and variant == "REL"
    assert cfg["net"]["scale_patch_size"] == (4 if daily_rel else 0)
    assert cfg["train"]["repeated_time_lr"] is daily_rel
    assert cfg["train"]["validation_min_delta"] == (1e-5 if daily_rel else 0.)
    assert cfg["net"]["variance_persistence"] is daily_rel
    # every Full Hybrid REL bar size selects with forward spread and restarts from the best state
    assert cfg["train"]["selection_spread"] == ("forward" if variant == "REL" else "raw")
    # pruning round: daily REL drops the restart (plateau patience = stop patience, it never fired)
    assert cfg["train"]["plateau_restart_best"] is (variant == "REL" and not daily_rel)
    if daily_rel:
        assert (cfg["net"]["layers"], cfg["net"]["scale_layers"], cfg["net"]["scale_encoder_depth"]) == (3, 3, 2)
    assert cfg["artifact"]["schema"] == "v2" and cfg["forecast"]["scope_mode"] == "grid"
    legacy_overrides = {k: v for k, v in overrides.items() if k != "artifact.schema"}
    legacy = P.profile_config(variant, bar, panels=panel, split=SPLIT, extra=legacy_overrides)
    explicit_v1 = P.profile_config(variant, bar, panels=panel, split=SPLIT,
                                   extra={**overrides, "artifact.schema": "v1"})
    assert explicit_v1 == legacy and explicit_v1["artifact"]["schema"] == "v1"
    assert cfg == {**legacy, "artifact": {**legacy["artifact"], "schema": "v2"}}
    external = P.profile_config(variant, bar, panels=panel, split=SPLIT, external=True, extra=overrides)
    external_before = P.profile_config(variant, bar, panels=panel, split=SPLIT, external=True, extra=legacy_overrides)
    assert external == external_before and external["forecast"]["scope_mode"] == "range"
    core = P.profile_config(variant, bar, panels=panel, split=SPLIT, extra=P.preset_overrides("core", variant, bar))
    assert core["artifact"]["schema"] == "v1"
    net = cfg["net"]
    assert (net["head_shape"], net["encoder"], net["scale_encoder"]) == ("hybrid", "tcn", "transformer")
    assert all(net[key] for key in ("shape_state", "scale_encoder_loc", "scale_encoder_shape",
                                    "scale_har_skip", "scale_class", "scale_mlp"))
    assert cfg["data"]["eval_dh"] == [[d, h] for d in (1, 0) for h in horizons]
    assert cfg["calibration"]["method"] == "conformal_quantile"
    assert cfg["calibration"]["fit_rows"] == "dense"
    assert cfg["budget"]["compact_hybrid_context"] is True
    if variant == "REL":
        assert net["cross_channel"] and net["context_fusion"] and net["context_pool"] == "state"
        assert net["rel_hidden"] == 256 and cfg["data"]["fresh_pairs"]
        assert cfg["train"]["rel_stage"] == "joint" and not cfg["train"]["dedupe_bars"]
    else:
        assert net["mode"] == "self" and net["rel"] == "none"
    assert P.release_profile(variant, bar)["net.head_shape"] == "pooled"
    assert P.preset_overrides("v2", variant, bar)["net.scale_encoder"] == "summary"
    assert "budget.compact_hybrid_context" not in P.preset_overrides("v2", variant, bar)

# ---- the measured command lines (runs/full/*.cmd), their --set lists verbatim ----------------
H_SETS = ("--set data.row_stride=40 --set net.dropout=0.3 --set train.ema_decay=0.999 --set net.loc_mode=structured "
          "--set net.head_scale=unit --set net.head_shape=pooled --set net.drift_mode=zero --set train.max_epochs=8 "
          "--set feature.calendar_har=true --set train.row_stride=1 --set train.dedupe_bars=true --set data.batch=512 "
          "--set net.scale_skip=termstruct_q --set feature.vol_estimator=yang_zhang --set feature.extra_scale_features=true "
          "--set train.lr=0.003 --set feature.seasonality=true --set feature.slot_season=true --set net.shape_state=true "
          "--set feature.rv_store=data/stores/m15")
M_SETS = ("--set calibration.weights_version=protocol_weights_m15_v1 --set data.row_stride=160 --set net.dropout=0.3 "
          "--set train.ema_decay=0.999 --set net.loc_mode=structured --set net.head_scale=unit --set net.head_shape=pooled "
          "--set net.drift_mode=zero --set train.max_epochs=8 --set feature.calendar_har=true --set train.row_stride=8 "
          "--set train.dedupe_bars=true --set data.batch=512 --set net.scale_skip=termstruct_q "
          "--set feature.vol_estimator=yang_zhang --set feature.extra_scale_features=true --set train.lr=0.003 "
          "--set feature.seasonality=true --set feature.slot_season=true --set net.shape_state=true")
D_SETS = ("--set data.anchor_mode=event --set data.row_stride=10 --set data.event_anchor_max=1 --set net.dropout=0.3 "
          "--set train.lr=0.0003 --set train.ema_decay=0.999 --set net.context_dropout=0.3 --set net.loc_mode=structured "
          "--set net.head_scale=unit --set net.head_shape=pooled --set net.drift_mode=zero --set train.max_epochs=8 "
          "--set train.row_stride=1 --set data.batch=512 --set feature.calendar_har=true --set net.scale_skip=termstruct_q "
          "--set net.shape_state=true --set train.dedupe_bars=true")
H_SPLIT = ("2021-01-01T00:00:00+00:00", "2023-07-01T00:00:00+00:00", "2024-01-01T00:00:00+00:00")       # folds H1
D_SPLIT = ("2011-01-01T00:00:00+00:00", "2019-01-01T00:00:00+00:00", "2020-01-01T00:00:00+00:00")       # folds F1
MEASURED = {
    "h1_shprv": dict(preset="pilot_hourly", store="data/stores/hourly", sets=H_SETS, split=H_SPLIT,
                     run="runs/full/h1_shprv/pilot_hourly/H1/D-self/s11", finer={900.0: "data/stores/m15"}),
    "m15_shp": dict(preset="pilot_m15", store="data/stores/m15", sets=M_SETS, split=H_SPLIT,
                    run="runs/full/m15_shp/pilot_m15/H1/D-self/s11", finer=None),
    "pf1_uself": dict(preset="pilot_daily", store="data/stores/daily", sets=D_SETS, split=D_SPLIT,
                      run="runs/full/pf1_uself/pilot_daily/F1/D-self/s11", finer=None),
    "wf1_uself": dict(preset="pilot_daily", store="data/stores/daily_wide", sets=D_SETS, split=D_SPLIT,
                      run="runs/full/wf1_uself/pilot_daily/F1/D-self/s11", finer=None),
}


def _grid():
    key = "_rmf_script_grid_profiles_test"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, REPO / "rmf" / "scripts" / "grid.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


def _sets(text: str) -> list[str]:
    return re.findall(r"--set (\S+)", text)


def _measured_config(m: dict) -> dict:
    """The merged config the measured command line produces (``grid.build_config``: defaults + budget +
    the panel preset + family D overrides + the ``--set`` list), for seed 11."""
    grid = _grid()
    spec = grid.PILOTS[m["preset"]]
    fold = SimpleNamespace(train_start=iso_to_ns(m["split"][0]), selection_start=iso_to_ns(m["split"][1]),
                           selection_end=iso_to_ns(m["split"][2]))
    return grid.build_config(store_dir=m["store"], panel_name=spec["panel"], bar_seconds=spec["bar_seconds"], universe=None,
                             f=fold, overrides=spec["overrides"], extra_sets=_sets(m["sets"]), device="cuda", seed=11,
                             family="D", mode="self", system="D-self")


def _profile_for(measured: dict, finer) -> dict:
    """The SELF profile config with the measured run's data binding (panel entry, split, device, seed; the finer store,
    where the run has one, as a panel source)."""
    entry = dict(measured["panels"][0])
    if finer:
        entry["sources"] = [{"bar_seconds": k, "path": v} for k, v in finer.items()]
    return P.profile_config("SELF", entry["bar_seconds"], panels=[entry], split=measured["split"],
                            device=measured["device"]["name"], seed=measured["train"]["seed"])


def _neutral(cfg: dict) -> dict:
    """Flat view without the keys that sit at their hash-neutral default (a key that did not exist when a run was made)."""
    flat = _flatten(cfg)
    return {k: v for k, v in flat.items() if not (k in HASH_NEUTRAL_DEFAULTS and v == HASH_NEUTRAL_DEFAULTS[k])}


def _differences(profile_cfg: dict, measured_cfg: dict) -> dict:
    a, b = _neutral(profile_cfg), _neutral(measured_cfg)
    get = lambda d, k: d.get(k, HASH_NEUTRAL_DEFAULTS.get(k))                  # noqa: E731  (absent = the neutral default)
    return {k: (get(a, k), get(b, k)) for k in sorted(set(a) | set(b)) if get(a, k) != get(b, k)}


# ------------------------------------------------------------------------------------- the measured members
@pytest.mark.parametrize("name", sorted(MEASURED))
def test_self_profile_reproduces_the_measured_command_line(name):
    m = MEASURED[name]
    measured = _measured_config(m)
    prof = _profile_for(measured, m["finer"])
    diff = _differences(prof, measured)
    assert {k: tuple(v) for k, v in diff.items()} == STATED_DIFFERENCES, diff
    # with the three stated keys set back, the profile config IS the measured config (same hash => same model identity)
    back = load_config(prof, overrides=[f"{k}={json.dumps(v[1])}" for k, v in STATED_DIFFERENCES.items()])
    assert config_hash(back) == config_hash(measured)
    # every key the profile sets is the measured value (the stated differences aside)
    flat = _flatten(measured)
    for k, v in P.release_profile("SELF", measured["panels"][0]["bar_seconds"], sources=m["finer"]).items():
        if k not in STATED_DIFFERENCES:
            assert flat.get(k, HASH_NEUTRAL_DEFAULTS.get(k)) == v, k
    # the command line copied above is the file's (where the run directory is present)
    cmd = REPO / "runs" / "full" / f"{name}.cmd"
    if cmd.is_file():
        assert sorted(_sets(cmd.read_text(encoding="utf-8", errors="replace"))) == sorted(_sets(m["sets"]))


@pytest.mark.parametrize("name", sorted(MEASURED))
def test_self_profile_reproduces_the_stored_config_of_the_measured_run(name):
    m = MEASURED[name]
    run = REPO / m["run"]
    if not (run / "config.json").is_file():
        pytest.skip(f"measured run directory {m['run']} is not present in this checkout (runs/ is local output); the "
                    "command-line test above covers the same keys")
    stored = json.loads((run / "config.json").read_text(encoding="utf-8"))
    prof = _profile_for(stored, m["finer"])
    assert prof["panels"] == stored["panels"] and prof["split"] == stored["split"]      # the binding, streams included
    diff = _differences(prof, stored)
    assert {k: tuple(v) for k, v in diff.items()} == STATED_DIFFERENCES, diff
    back = load_config(prof, overrides=[f"{k}={json.dumps(v[1])}" for k, v in STATED_DIFFERENCES.items()])
    recorded = json.loads((run / "training.json").read_text(encoding="utf-8"))["config_hash"]
    assert config_hash(back) == config_hash(stored) == recorded


def test_grid_rules_are_exact_at_the_measured_members_and_defined_everywhere():
    grid = _grid()
    for preset, bar in (("pilot_hourly", 3600.0), ("pilot_m15", 900.0), ("pilot_daily", 86400.0)):
        g = P.grid_keys(bar)
        for k, v in grid.PILOTS[preset]["overrides"].items():
            assert g[k] == v, (preset, k)
    assert P.eval_horizons(60) == [60, 240, 1440] and P.eval_horizons(300) == [12, 48, 288]
    assert P.eval_horizons(14400) == [1, 6, 42] and P.eval_horizons(604800) == [1, 4, 13]
    assert [P.grid_keys(b)["train.row_stride"] for b in (60, 900, 3600, 86400)] == [120, 8, 1, 1]
    for b in (0.5, 7, 59.9, 7200, 43200, 172800, 2592000, 31536000):       # unusual bar sizes: three distinct horizons >= 1
        hs = P.eval_horizons(b)
        assert len(hs) == 3 == len(set(hs)) and hs[0] >= 1 and hs == sorted(hs)
        assert P.bar_class(b) == ("intraday" if b < 86400 else "daily")


# ------------------------------------------------------------------------------------- validity, variants, binding
@pytest.mark.parametrize("variant", P.VARIANTS)
@pytest.mark.parametrize("bar", BARS + (0.5, 31536000))
def test_every_profile_validates_for_any_bar_size(variant, bar):
    panels = [{"name": "ANY", "path": "p", "bar_seconds": float(bar)}]
    plain = P.profile_config(variant, bar, panels=panels, split=SPLIT)
    ext = P.profile_config(variant, bar, panels=panels, split=SPLIT, external=True, device="cuda", seed=47)
    assert plain["net"]["mode"] == ("self" if variant == "SELF" else "relational")
    assert plain["train"]["seed"] == 11 and ext["train"]["seed"] == 47 and ext["device"]["name"] == "cuda"
    assert plain["calibration"]["method"] == "none" and plain["train"]["selection_stride"] == 1
    assert plain["net"]["head_shape"] == "pooled" and plain["net"]["scale_encoder"] == "none"
    intraday = bar < 86400
    assert plain["feature"]["seasonality"] is intraday and plain["feature"]["slot_season"] is intraday
    assert plain["train"]["lr"] == (0.003 if intraday else 0.0003)
    prof = P.release_profile(variant, bar)
    flat = _flatten(plain)
    assert all(flat[k] == v for k, v in prof.items())                          # the config carries the whole profile
    json.dumps(prof), json.dumps(P.describe(variant, bar))
    # Accept legacy model aliases.
    assert P.release_profile(f"Latrova-1-{variant}", bar) == prof == P.release_profile(f"LATVORA-1-{variant.lower()}", bar)


def test_external_adds_exactly_three_keys():
    for variant in P.VARIANTS:
        for bar in BARS:
            a, b = P.release_profile(variant, bar), P.release_profile(variant, bar, external=True)
            added = {k: v for k, v in b.items() if a.get(k) != v}
            assert added == {"protocol.seal_policy": "external", "artifact.schema": "v2", "forecast.scope_mode": "range"}
            assert set(a) - set(b) == set() and len(b) == len(a) + 3


def test_rel_is_self_plus_the_relational_keys_and_states_its_evidence():
    for bar in BARS:
        s, r = P.release_profile("SELF", bar), P.release_profile("REL", bar)
        changed = {k for k in r if s.get(k) != r[k]}
        assert changed == set(P.REL_KEYS) and set(s) <= set(r)
        assert (r["net.mode"], r["net.rel"], r["data.xs_stats"], r["net.context_pool"]) == ("relational", "xs", True, "none")
        assert r["train.rel_forward_gate"] is True and r["train.rel_stage"] == "frozen_base"
        assert (r["train.rel_gate_blocks"], r["train.rel_gate_se_mult"], r["train.rel_gate_block_days"]) == (3, 1.0, 21)
        assert (r["net.rel_stats"], r["net.rel_min_peers"], r["train.rel_l2"], r["train.rel_min_group_rows"]) == (
            ["z2", "gk", "f9", "har1"], 10, 0.001, 20000)
        d = P.describe("REL", bar)
        assert "NOT shown" in d["relational"]["statement"]
        assert "two steps" in d["training"] and any(e["id"] == "L33" and e["on"] is True for e in d["elements"])
        assert any(e["id"] == "L33" and e["on"] is False for e in P.describe("SELF", bar)["elements"])
    # the SELF base of a REL config is the SELF profile config
    panels = [{"name": "ANY", "path": "p", "bar_seconds": 86400.0}]
    rel = P.profile_config("REL", 86400, panels=panels, split=SPLIT)
    assert P.self_base_config(rel) == P.profile_config("SELF", 86400, panels=panels, split=SPLIT)


def test_self_base_omits_opt_in_rel_keys_absent_from_defaults():
    bar = 3600
    panels = [{"name": "ANY", "path": "p", "bar_seconds": bar}]
    hybrid = P.preset_overrides(P.FULL_HYBRID_PRESET, "REL", bar)
    opts = {"net.cross_loc_mass_floor": True, "net.cross_loc_bound": 0.05, "train.joint_rel_l2": 0.01}
    baseline = P.profile_config("REL", bar, panels=panels, split=SPLIT, extra=hybrid)
    active = P.profile_config("REL", bar, panels=panels, split=SPLIT, extra={**hybrid, **opts})

    baseline_parent = P.self_base_config(baseline)
    parent = P.self_base_config(active)
    assert parent == baseline_parent
    assert config_hash(parent) == config_hash(baseline_parent)
    assert opts.keys().isdisjoint(_flatten(parent))
    assert {key: _flatten(active)[key] for key in opts} == opts


def test_finer_store_bindings_and_refusals():
    src = {900.0: "stores/m15", 60.0: "stores/m1"}
    by_path = P.release_profile("SELF", 3600, sources=src)
    assert by_path["feature.rv_store"] == "stores/m15" and by_path["feature.ladder"] is False      # the coarsest finer one
    by_role = P.release_profile("SELF", 3600, sources=src, external=True)
    assert by_role["feature.ladder"] is True and by_role["feature.rv_store"] == ""
    assert P.release_profile("SELF", 3600, sources=src, binding="ladder")["feature.ladder"] is True
    assert P.release_profile("SELF", 3600, sources=src, external=True, binding="rv_store")["feature.rv_store"] == "stores/m15"
    none = P.release_profile("SELF", 3600)
    assert none["feature.rv_store"] == "" and none["feature.ladder"] is False
    # profile_config: a panel's sources stay bound by role with the ladder and are dropped with the path binding
    entry = {"name": "ANY", "path": "p", "bar_seconds": 3600.0, "sources": [{"bar_seconds": 900.0, "path": "stores/m15"}]}
    lad = P.profile_config("SELF", 3600, panels=[entry], split=SPLIT, external=True)
    assert lad["feature"]["ladder"] is True and lad["panels"][0]["sources"] == entry["sources"]
    rv = P.profile_config("SELF", 3600, panels=[entry], split=SPLIT)
    assert rv["feature"]["rv_store"] == "stores/m15" and "sources" not in rv["panels"][0]
    for bad in (dict(sources={3600.0: "x"}), dict(sources={7200.0: "x"}), dict(sources={900.0: ""}),
                dict(sources={900.0: "x"}, binding="other")):
        with pytest.raises(P.ProfileError):
            P.release_profile("SELF", 3600, **bad)
    for bad_bar in (0, -60, float("nan"), float("inf"), "x", None, True):
        with pytest.raises(P.ProfileError):
            P.release_profile("SELF", bad_bar)
    with pytest.raises(P.ProfileError):
        P.release_profile("XL", 3600)
    with pytest.raises(P.ProfileError):                           # one member = one panel of the member's bar size
        P.profile_config("SELF", 3600, panels=[{"name": "A", "path": "p", "bar_seconds": 900.0}], split=SPLIT)
    with pytest.raises(P.ProfileError):
        P.profile_config("SELF", 3600, panels=[{"name": "A", "path": "p", "bar_seconds": 3600.0}], split=SPLIT,
                         extra={"net.no_such_key": 1})
    # extra wins over the profile
    cfg = P.profile_config("SELF", 3600, panels=[{"name": "A", "path": "p", "bar_seconds": 3600.0}], split=SPLIT,
                           extra={"train.max_epochs": 3, "data.eval_dh": [[1, 2]], "data.horizon_max": 2})
    assert cfg["train"]["max_epochs"] == 3 and cfg["data"]["eval_dh"] == [[1, 2]]


def test_weight_table_binding():
    assert P.weights_version_for("P-GLOBAL") == P.weights_version_for("P-C1h") == "protocol_weights_v1"
    assert P.weights_version_for("P-C15m") == "protocol_weights_m15_v1"
    assert P.weights_version_for("anything-else") == "protocol_weights_v1"


# ------------------------------------------------------------------------------------------------ JSON files
def test_profile_files_are_the_function_output(tmp_path):
    for variant in P.VARIANTS:
        for bar in P.RELEASE_BARS:
            path = P.MODELS_DIR / P.profile_file_name(variant, bar)
            assert path.is_file(), f"{path} is missing: python -c \"from rmf import profiles; profiles.write_profile_files()\""
            assert path.read_bytes() == P.profile_text(variant, bar).encode("utf-8"), path.name
            doc = P.load_profile_file(variant, bar)
            assert doc == P.profile_document(variant, bar) and doc["overrides"] == P.release_profile(variant, bar)
            assert doc["external_overrides"] == P.EXTERNAL_KEYS and doc["inert_keys"] == P.inert_keys(variant, bar)
            assert not any(k in doc["overrides"] for k in ("panels", "split", "device.name", "train.seed"))
    assert sorted(p.name for p in P.MODELS_DIR.glob("latvora1_*.json")) == sorted(
        P.profile_file_name(v, b) for v in P.VARIANTS for b in P.RELEASE_BARS)
    assert {P.profile_file_name("SELF", b) for b in P.RELEASE_BARS} == {
        "latvora1_self_60.json", "latvora1_self_900.json", "latvora1_self_3600.json",
        "latvora1_self_14400.json", "latvora1_self_86400.json"}
    written = P.write_profile_files(tmp_path)                      # regenerating gives the same bytes
    assert len(written) == 2 * len(P.RELEASE_BARS)
    for p in written:
        assert Path(p).read_bytes() == (P.MODELS_DIR / Path(p).name).read_bytes()


# ------------------------------------------------------------------------------------------------ inert keys
@pytest.fixture(scope="module")
def prepared_hourly():
    bars, inst = make_synthetic_bars("null", 3, 400, 3600.0, 3)
    store = Store.build(bars, MetaTable.from_dict(inst), name="syn")
    cfg = P.profile_config("SELF", 3600, panels=[{"name": "A", "path": "p", "bar_seconds": 3600.0}], split=SPLIT)
    return prepare(store, FeatureConfig.from_config(cfg)), cfg


def _net(prep, cfg):
    ncfg = trainer.net_config_from(cfg["net"], prep.meta, n_features=prep.n_features, n_q=prep.n_q,
                                   slot_season=prep.slot_season, funding_state=prep.funding_state)
    torch.manual_seed(5)
    return trainer.build_net(ncfg, DataConfig.from_config(cfg), cfg, torch.device("cpu")), ncfg


INERT_VALUES = {
    "net.d_model": 32, "net.layers": 3, "net.heads": 2, "net.tcn_kernel": 5,
    "net.tcn_dilations": [1, 2, 4, 8, 16, 64], "net.patch_len": 4, "net.r_latent": 8, "net.r_target_latents": 1,
    "net.k_attend": 7, "net.summary_scales": [1, 2], "net.lead_lags": [1], "net.pair_shrinkage": 3.0, "net.a_lags": 2,
    "net.a_top_pairs": 3, "net.dropout": 0.0, "net.gate_bias_init": 0.5, "net.cross_dim": 8, "data.context_lookback": 32,
}


@pytest.mark.parametrize("variant", P.VARIANTS)
def test_inert_keys_change_neither_the_tensors_nor_the_batch_need(prepared_hourly, variant):
    prep, _ = prepared_hourly
    panels = [{"name": "A", "path": "p", "bar_seconds": 3600.0}]
    assert set(INERT_VALUES) == set(P.inert_keys(variant, 3600)) == set(P.inert_keys(variant, 86400))
    base_cfg = P.profile_config(variant, 3600, panels=panels, split=SPLIT)
    base, ncfg = _net(prep, base_cfg)
    need = batch_need(ncfg)
    assert need is not None and not any(k.startswith("ctx_") for k in need)     # no context window is ever built
    if variant == "SELF":
        assert not [k for k in need if k.startswith("xs_")]
    else:
        assert [k for k in need if k.startswith("xs_")]
    assert not [m for m in base.modules() if isinstance(m, torch.nn.Dropout) and m.p > 0]
    ref = {k: v.clone() for k, v in base.state_dict().items()}
    for key, value in INERT_VALUES.items():
        flat = _flatten(base_cfg)
        assert flat[key] != value, key                                         # a real change of the key
        cfg = P.profile_config(variant, 3600, panels=panels, split=SPLIT, extra={key: value})
        net, nc = _net(prep, cfg)
        sd = net.state_dict()
        assert list(sd) == list(ref) and all(torch.equal(sd[k], ref[k]) for k in ref), key
        assert batch_need(nc) == need, key
        assert config_hash(cfg) != config_hash(base_cfg)                       # ... yet the key is part of the identity
    # a live key, for contrast
    live, _ = _net(prep, P.profile_config(variant, 3600, panels=panels, split=SPLIT, extra={"net.scale_hidden": 16}))
    assert {k: tuple(v.shape) for k, v in live.state_dict().items()} != {k: tuple(v.shape) for k, v in ref.items()}


# ------------------------------------------------------------------------------------------------ search space
@pytest.mark.parametrize("variant", P.VARIANTS)
@pytest.mark.parametrize("bar", (900, 3600, 86400, 300))
def test_hpo_space_is_searchable_holds_the_profile_and_has_no_ceiling(variant, bar):
    sp = P.hpo_space(variant, bar)
    json.dumps(sp)
    space, prof = sp["space"], P.release_profile(variant, bar)
    hpo.check_space(space)                                                    # nothing non-searchable inside
    assert sp["objective"] == hpo.OBJECTIVE_DENSE == "sel_dense_forward" and sp["constraints"] == {"max_params": None}
    assert sp["non_searchable"] == hpo.NON_SEARCHABLE and sp["simplicity_order"] == hpo.SIMPLICITY_ORDER
    for must in ("net.scale_hidden", "net.scale_layers", "net.mixture_k", "net.scale_encoder", "net.scale_encoder_width",
                 "net.scale_encoder_depth", "net.shape_state", "train.lr", "train.weight_decay", "train.ema_decay",
                 "train.anchor_l2", "train.stage_a_epochs", "data.batch", "train.max_epochs"):
        assert must in space, must
    assert ("feature.slot_halflife_days" in space) == (bar < 86400)
    assert space["net.scale_encoder"]["choices"] == ["none", "summary", "tcn", "gru", "transformer"]
    for key, spec in space.items():                                            # the profile's own value is in the space
        assert sp["base"][key] == prof[key]
        if "choices" in spec:
            assert spec["choices"][0] == prof[key], key
        else:
            assert spec["low"] <= prof[key] <= spec["high"], key
    hpo.check_inactive(sp["inactive"], space)
    assert hpo.apply_inactive({"train.stage_a_epochs": 0, "train.anchor_l2": 0.01, "net.scale_encoder": "none",
                               "net.scale_encoder_width": 512, "net.scale_encoder_depth": 8}, sp["inactive"]) == {
        "train.stage_a_epochs": 0, "train.anchor_l2": 0.0, "net.scale_encoder": "none", "net.scale_encoder_width": 32,
        "net.scale_encoder_depth": 1}
    assert ("stage_c" in sp) == (variant == "REL")
    # every listed value is a valid config value of the member
    panels = [{"name": "A", "path": "p", "bar_seconds": float(bar)}]
    for key, spec in space.items():
        for value in spec.get("choices", [spec.get("low"), spec.get("high")]):
            extra = {key: value}
            if key in ("net.scale_encoder_width", "net.scale_encoder_depth"):
                extra["net.scale_encoder"] = "transformer"
            if key == "train.anchor_l2":
                extra["train.stage_a_epochs"] = 2
            P.profile_config(variant, bar, panels=panels, split=SPLIT, extra=extra)


def test_the_capacity_dial_passes_one_million_parameters(prepared_hourly):
    prep, cfg = prepared_hourly
    sp = P.hpo_space("SELF", 3600)["space"]
    widths, depths = sp["net.scale_encoder_width"]["choices"], sp["net.scale_encoder_depth"]["choices"]
    top = {kind: ScaleEncoder.param_count(prep.n_features, prep.n_q, kind=kind, width=max(widths), depth=max(depths))
           for kind in ("summary", "tcn", "gru", "transformer")}
    assert all(n >= 1_000_000 for n in top.values()), top
    base, _ = _net(prep, cfg)
    n_base = sum(p.numel() for p in base.parameters())
    assert n_base < 5000                                                       # the small measured core is the START ...
    # ... and a searched configuration is built as it is: no ceiling in the schema, the network or the search space
    big_cfg = P.profile_config("SELF", 3600, panels=cfg["panels"], split=SPLIT,
                               extra={"net.scale_encoder": "tcn", "net.scale_encoder_width": 256, "net.scale_encoder_depth": 1})
    big, _ = _net(prep, big_cfg)
    n_big = sum(p.numel() for p in big.parameters())
    assert n_big >= 1_000_000 and n_big - n_base == ScaleEncoder.param_count(prep.n_features, prep.n_q, kind="tcn",
                                                                             width=256, depth=1)
    for name, p in big.state_dict().items():                                   # the encoder starts as an exact zero term:
        if name in base.state_dict():                                          # the measured core's tensors are unchanged
            assert torch.equal(p, base.state_dict()[name]), name


# ------------------------------------------------------------------------------------------------ L25 in the release
def test_release_profile_carries_the_own_return_location_and_says_why():
    for variant in P.VARIANTS:
        for bar in BARS:
            prof = P.release_profile(variant, bar)
            assert prof["net.loc_own"] is True and prof["net.loc_mode"] == "structured" and prof["net.drift_mode"] == "zero"
            assert prof["data.pair_window"] >= 21 and prof["net.loc_signals"] == "none" and prof["net.loc_funding"] is False
            d = P.describe(variant, bar)
            (e,) = [x for x in d["elements"] if x["id"] == "L25"]
            assert e["on"] is True and "requirement" in e["why"] and "not because a gain was shown" in e["why"]
            assert "unresolved" in e["why"] and "intraday not measured" in e["why"] and "L25" not in d["off"]
            assert any("net.loc_own=true" in x for x in d["differences_from_measured_runs"])


# ------------------------------------------------------------------------------------------------ sizes
SIZED = [("w1024", None), ("1m", None), ("10m", None), (2_500_000, None), ("1m", "balanced"), ("10m", "balanced"),
         (40_000, "balanced")]


def test_the_default_size_is_the_measured_core_and_sizing_is_opt_in():
    assert P.DEFAULT_SIZE == P.CORE == "core" and P.is_core() and P.is_core("core", "none") and not P.is_core("w64")
    assert not P.is_core(None, "default")
    panels = [{"name": "ANY", "path": "p", "bar_seconds": 3600.0}]
    for variant in P.VARIANTS:
        for bar in BARS:
            prof = P.release_profile(variant, bar)
            assert prof == P.release_profile(variant, bar, size="core") == P.release_profile(variant, bar, size="default")
            assert prof == P.release_profile(variant, bar, size=None, rel_size="none", policy="balanced")
            assert (prof["net.scale_hidden"], prof["net.scale_layers"], prof["net.scale_encoder"]) == (32, 2, "none")
            assert not any(k in prof for k in P.REL_BLOCK_KEYS) and "net.scale_dropout" not in prof
            assert P.size_plan(variant, bar) is None and P.size_suffix() == "" and "size" not in P.describe(variant, bar)
            assert P.profile_name(variant, bar) == P.profile_name(variant, bar, "core") and "size" not in P.profile_document(variant, bar)
            assert P.hpo_space(variant, bar) == P.hpo_space(variant, bar, size="core")
        cfg = P.profile_config(variant, 3600, panels=panels, split=SPLIT)
        assert cfg == P.profile_config(variant, 3600, panels=panels, split=SPLIT, size="core", rel_size=None)
        assert cfg["net"]["rel_hidden"] == 0 and cfg["net"]["scale_dropout"] == 0.0 and cfg["train"]["param_groups"] == "single"
        assert cfg["hpo"]["constraints"]["max_params"] == 5_000_000          # the schema default is untouched


@pytest.mark.parametrize("variant", P.VARIANTS)
@pytest.mark.parametrize("size,policy", SIZED)
def test_a_size_resolves_to_explicit_keys_and_is_labelled_unmeasured(variant, size, policy):
    panels = [{"name": "ANY", "path": "p", "bar_seconds": 3600.0}]
    kw = dict(size=size, policy=policy)
    for bar in (3600, 86400, 60):
        core, prof = P.release_profile(variant, bar), P.release_profile(variant, bar, **kw)
        plan = P.size_plan(variant, bar, **kw)
        changed = {k: v for k, v in prof.items() if core.get(k) != v}
        want = {**plan["keys"], **plan["train_keys"]}
        if plan["achieved"] > 5_000_000:                                     # no search objective refuses the profile's model
            want["hpo.constraints.max_params"] = 0
        assert changed == {k: v for k, v in want.items() if core.get(k) != v} and set(core) <= set(prof)
        assert all(k.startswith(("net.", "train.", "hpo.")) for k in changed) and not any("size" in k for k in prof)
        if plan["target"] is not None:
            assert abs(plan["base_params"] - plan["target"]) / plan["target"] <= 0.02
        d = P.describe(variant, bar, **kw)
        assert d["evidence"]["measured"] is False and d["evidence"]["reference"] == P.SIZED_MEASUREMENT
        assert d["evidence"]["core_evidence"] == P.describe(variant, bar)["evidence"]
        assert "+0.00008 +- 0.00023 (not resolved)" in P.SIZED_MEASUREMENT and "memorisation" in P.SIZED_MEASUREMENT
        assert d["size"]["measured"] is False and d["size"]["keys"] == plan["keys"] and d["size"]["policy"] == (policy or "width")
        assert d["name"] == P.profile_name(variant, bar, size, None, policy) != P.profile_name(variant, bar)
        json.dumps(d)
    # the config (and its hash) depends on the resolved keys, never on how the size was written
    a = P.profile_config(variant, 3600, panels=panels, split=SPLIT, **kw)
    explicit = {k: v for k, v in P.release_profile(variant, 3600, **kw).items() if P.release_profile(variant, 3600).get(k) != v}
    b = P.profile_config(variant, 3600, panels=panels, split=SPLIT, extra=explicit)
    assert a == b and config_hash(a) == config_hash(b) != config_hash(P.profile_config(variant, 3600, panels=panels, split=SPLIT))
    if not isinstance(size, str) or not size.startswith("w"):
        n = P._size(size)
        for other in (n, str(n), f"{n:_}", float(n)):
            assert P.release_profile(variant, 3600, size=other, policy=policy) == P.release_profile(variant, 3600, **kw)
    # REL = SELF + the relational keys at every size; the SELF base of a sized REL config is the sized SELF config
    s, r = P.release_profile("SELF", 3600, **kw), P.release_profile("REL", 3600, **kw)
    assert {k for k in r if s.get(k) != r[k]} == set(P.REL_KEYS) and set(s) <= set(r)
    rel = P.profile_config("REL", 3600, panels=panels, split=SPLIT, **kw)
    assert P.self_base_config(rel) == P.profile_config("SELF", 3600, panels=panels, split=SPLIT, **kw)


def test_the_relational_hidden_term_is_its_own_opt_in_dial():
    panels = [{"name": "ANY", "path": "p", "bar_seconds": 86400.0}]
    for size in (None, "w1024", "10m"):
        s = P.release_profile("SELF", 86400, size=size)
        base = P.release_profile("REL", 86400, size=size)
        assert not any(k in base for k in P.REL_BLOCK_KEYS)                  # off unless asked for
        for rel_size, hidden, layers in (("default", 64, 2), ("w128", 128, 2), ("200k", None, 3)):
            r = P.release_profile("REL", 86400, size=size, rel_size=rel_size)
            assert {k for k in r if s.get(k) != r[k]} == set(P.REL_KEYS) | set(P.REL_BLOCK_KEYS)
            assert {k: r[k] for k in base} == base and r["net.rel_layers"] == layers and r["train.rel_hidden_l2"] == 1.0
            assert hidden is None or r["net.rel_hidden"] == hidden
            plan = P.size_plan("REL", 86400, size, rel_size=rel_size)
            assert plan["rel_params"] > 0 and plan["achieved"] == plan["base_params"] + plan["loading_params"] + plan["rel_params"]
            cfg = P.profile_config("REL", 86400, panels=panels, split=SPLIT, size=size, rel_size=rel_size)
            assert P.self_base_config(cfg) == P.profile_config("SELF", 86400, panels=panels, split=SPLIT, size=size)
            d = P.describe("REL", 86400, size=size, rel_size=rel_size)
            assert d["evidence"]["measured"] is False and any(e["id"] == "L36" and e["on"] is True for e in d["elements"])
            assert d["relational"]["keys"]["net.rel_hidden"] == r["net.rel_hidden"] and "_rel" in d["name"]
        # more markets in the data: the same keys for a width, another width for a count (the read-out has a row per market)
        assert P.release_profile("REL", 86400, size=size, rel_size="w64", dims={"n_groups": 40}) == P.release_profile(
            "REL", 86400, size=size, rel_size="w64")
        assert P.release_profile("REL", 86400, size=size, rel_size="200k", dims={"n_groups": 40})["net.rel_hidden"] < \
            P.release_profile("REL", 86400, size=size, rel_size="200k")["net.rel_hidden"]
    for bad in (dict(size="w0"), dict(size="huge"), dict(size=100), dict(size="w64", policy="balanced"),
                dict(size="1m", rel_size="w8"), dict(size="1m", policy="fat"), dict(size="1m", policy={"nope": 1}),
                dict(rel_size="w8"), dict(size="1m", dims={"n_markets": 3})):
        with pytest.raises(P.ProfileError):
            P.release_profile("SELF", 3600, **bad)


def test_sized_profile_documents_are_written_on_request_and_never_join_the_versioned_set(tmp_path):
    written = P.write_profile_files(tmp_path, bars=(3600.0,), sizes=("core", "w1024", "10m"))
    assert sorted(Path(w).name for w in written) == sorted(
        f"latvora1_{v}_3600{suffix}.json" for v in ("self", "rel") for suffix in ("", "_w1024", "_10m"))
    assert (tmp_path / "latvora1_self_3600.json").read_bytes() == (P.MODELS_DIR / "latvora1_self_3600.json").read_bytes()
    doc = P.load_profile_file("SELF", 3600, tmp_path, size="w1024")
    assert doc == P.profile_document("SELF", 3600, "w1024") and doc["overrides"] == P.release_profile("SELF", 3600, size="w1024")
    assert doc["size"]["measured"] is False and doc["describe"]["evidence"]["measured"] is False
    assert doc["size"]["keys"] == {"net.scale_dropout": 0.2, "net.scale_hidden": 1024}
    bal = P.write_profile_files(tmp_path / "b", bars=(86400.0,), sizes=("1m",), policy="balanced")
    assert sorted(Path(w).name for w in bal) == ["latvora1_rel_86400_1m_balanced.json", "latvora1_self_86400_1m_balanced.json"]
    # the repository's versioned files are the eight measured-core files, nothing else
    assert sorted(p.name for p in P.MODELS_DIR.glob("latvora1_*.json")) == sorted(
        P.profile_file_name(v, b) for v in P.VARIANTS for b in P.RELEASE_BARS)


@pytest.mark.parametrize("variant", P.VARIANTS)
@pytest.mark.parametrize("size,policy", [("w1024", None), ("10m", None), ("1m", "balanced"), ("10m", "balanced")])
def test_sized_hpo_space_starts_at_the_sized_profile_and_searches_its_size_keys(variant, size, policy):
    kw = dict(size=size, policy=policy)
    rel = {"rel_size": "default"} if variant == "REL" else {}
    sp = P.hpo_space(variant, 3600, **kw, **rel)
    prof = P.release_profile(variant, 3600, **kw, **rel)
    space = sp["space"]
    json.dumps(sp)
    hpo.check_space(space)
    hpo.check_inactive(sp["inactive"], space)
    assert sp["constraints"] == {"max_params": None} and sp["name"] == P.profile_name(variant, 3600, size, rel.get("rel_size"), policy)
    assert set(P.hpo_space(variant, 3600)["space"]) <= set(space)             # every dimension of the core's space ...
    extra = set(space) - set(P.hpo_space(variant, 3600)["space"])             # ... plus the size keys the profile states
    assert extra == ({"net.scale_dropout"} if policy is None else {
        "net.scale_encoder_heads", "net.scale_encoder_ff_mult", "net.scale_encoder_ff_dim", "net.scale_encoder_latents",
        "net.scale_encoder_dropout", "net.scale_encoder_drop_path", "net.scale_encoder_shape"})
    assert set(sp["capacity"]["keys"]) >= extra | {"net.scale_hidden", "net.scale_encoder_width", "net.scale_encoder_depth"}
    panels = [{"name": "A", "path": "p", "bar_seconds": 3600.0}]
    for key, spec in space.items():
        assert sp["base"][key] == prof[key], key
        if "choices" in spec:
            assert spec["choices"][0] == prof[key], key
        else:
            assert spec["low"] <= prof[key] <= spec["high"], key
        for value in spec.get("choices", [spec.get("low"), spec.get("high")]):
            trial = dict(sp["base"])                                           # one trial: every key sampled, this one moved
            trial[key] = value
            if key in ("net.scale_encoder_width", "net.scale_encoder_depth", "net.scale_encoder_shape") and (
                    trial["net.scale_encoder"] == "none"):
                trial["net.scale_encoder"] = "transformer"
            if key == "train.anchor_l2":
                trial["train.stage_a_epochs"] = max(2, trial["train.stage_a_epochs"])
            trial = hpo.apply_inactive(trial, sp["inactive"])
            P.profile_config(variant, 3600, panels=panels, split=SPLIT, extra=trial, **kw, **rel)
    if variant == "REL":
        assert set(sp["stage_c"]["space"]) == {"train.rel_l2", "train.rel_hidden_l2", "net.rel_hidden", "net.rel_layers"}
        assert sp["stage_c"]["space"]["net.rel_hidden"]["choices"][0] == 64
        assert set(P.hpo_space("REL", 3600, **kw)["stage_c"]["space"]) == {"train.rel_l2"}

