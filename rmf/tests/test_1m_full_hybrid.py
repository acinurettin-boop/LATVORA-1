"""verified 1m Full Hybrid preset contract and end-to-end serving tests.

CPU-only, synthetic bars, fast execution. Verifies:
* 1m (bar_seconds <= 60) Full Hybrid REL & SELF keep ALL Full Hybrid components active
  (TCN, Transformer ScaleEncoder, Latent Fusion, Context Pool, Cross-Channel, Hidden REL 256,
  HAR skips, Conformal Calibration) while applying the verified 1m defaults;
* 5m, 15m, 1h, 4h, 1d, 1w Full Hybrid presets and all core/v2/release_profile configs stay
  100% unchanged;
* self_base_config strips all 1m REL-only keys back to SELF defaults while keeping shared 1m keys;
* full_hybrid_hpo_space remains consistent for 1m REL & SELF;
* end-to-end 1m Full Hybrid REL & SELF training, artifact reload, store prediction, and
  incremental FeatureState prediction match field-for-field with vol_estimator="close" and
  rough_vol_features=True.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from rmf import api, trainer
from rmf import profiles as P
from rmf.api import Query, predict
from rmf.artifact import load_artifact
from rmf.bars import validate_bars
from rmf.config import _flatten, config_hash
from rmf.features import FeatureConfig
from rmf.ids import MetaTable
from rmf.state import FeatureState
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars

SPLIT = {
    "train_start": "2021-01-01T00:00:00+00:00",
    "train_end": "2023-07-01T00:00:00+00:00",
    "validation_start": "2023-07-01T00:00:00+00:00",
    "validation_end": "2024-01-01T00:00:00+00:00",
}
NON_1M_BARS = (300, 900, 3600, 14400, 86400, 604800)


def _cfg(variant: str, bar: float, *, preset: str = P.FULL_HYBRID_PRESET, extra: dict | None = None) -> dict:
    panel = [{"name": "P-TEST", "path": "store", "bar_seconds": float(bar)}]
    overrides = P.preset_overrides(preset, variant, bar)
    if extra:
        overrides = {**overrides, **extra}
    return P.profile_config(variant, bar, panels=panel, split=SPLIT, extra=overrides)


@pytest.mark.parametrize("variant", ("REL", "SELF"))
def test_1m_full_hybrid_wires_all_components_and_verified_overrides(variant):
    overrides = P.preset_overrides(P.FULL_HYBRID_PRESET, variant, 60)
    cfg = _cfg(variant, 60)

    # All Full Hybrid architectural components remain ON
    net = cfg["net"]
    assert (net["head_shape"], net["encoder"], net["scale_encoder"]) == ("hybrid", "tcn", "transformer")
    assert net["context_fusion"] is True and net["context_pool"] == "state"
    assert net["scale_har_skip"] is True and net["scale_class"] is True and net["scale_mlp"] is True
    assert net["shape_state"] is True and net["head_symmetric"] is True
    assert cfg["feature"]["calendar_har"] is True and cfg["feature"]["extra_scale_features"] is True
    assert cfg["calibration"]["method"] == "conformal_quantile"
    assert cfg["calibration"]["fit_loss"] in ("nll", "crps")  # crps for REL
    assert cfg["calibration"]["forward_gate"] is False

    # Verified 1m shared overrides
    assert cfg["feature"]["vol_estimator"] == "close"
    assert cfg["feature"]["rough_vol_features"] is True
    assert net["mixture_k"] == 8
    assert cfg["train"]["lr"] == pytest.approx(0.0003)
    assert cfg["train"]["warmup_steps"] == 25

    if variant == "REL":
        assert net["cross_channel"] is True and net["rel"] == "xs" and net["rel_hidden"] == 256
        assert net["loc_signals"] == "relative_v2" and net["rel_loc"] is True
        assert net["rel_norm_readout"] is True
        assert net["rel_dropout"] == pytest.approx(0.4)
        assert cfg["train"]["joint_rel_l2"] == pytest.approx(0.20)
        assert net["cross_loc_bound"] == pytest.approx(0.03)
        assert net["cross_loc_mass_floor"] is True
    else:
        for rel_key in P._FULL_HYBRID_1M_REL:
            assert rel_key not in overrides
        assert net["mode"] == "self" and net["rel"] == "none"
        assert not net.get("rel_norm_readout", False)
        assert net.get("cross_loc_bound", 0.0) == 0.0
        assert not net.get("cross_loc_mass_floor", False)


@pytest.mark.parametrize("bar", NON_1M_BARS)
@pytest.mark.parametrize("variant", ("REL", "SELF"))
def test_non_1m_resolutions_stay_completely_unchanged(bar, variant):
    overrides = P.preset_overrides(P.FULL_HYBRID_PRESET, variant, bar)
    cfg = _cfg(variant, bar)
    # daily REL, and 4h REL, bound the cross-channel location themselves (0.05)
    daily_rel = variant == "REL" and bar <= 86400   # every REL bar size to 1d bounds it
    for k in ("feature.vol_estimator", "feature.rough_vol_features", "net.mixture_k", "train.warmup_steps",
              "net.cross_loc_bound", "net.cross_loc_mass_floor"):
        if daily_rel and k.startswith("net.cross_loc"):
            continue
        assert k not in overrides, (bar, variant, k)
    coarse_rel = variant == "REL" and bar >= 300   # 5m
    for k in ("net.rel_norm_readout", "net.rel_dropout", "train.joint_rel_l2"):
        assert (k in overrides) is coarse_rel, (bar, variant, k)
    assert cfg["feature"]["vol_estimator"] == "yang_zhang"
    assert cfg["feature"]["rough_vol_features"] is False
    assert cfg["net"]["mixture_k"] == 4
    assert cfg["train"]["lr"] == pytest.approx(0.00015)
    assert cfg["train"]["warmup_steps"] == 100
    assert cfg["net"].get("rel_norm_readout", False) is coarse_rel
    assert cfg["net"].get("cross_loc_bound", 0.0) == (0.05 if daily_rel else 0.0)
    assert cfg["net"].get("cross_loc_mass_floor", False) is daily_rel


@pytest.mark.parametrize("variant", ("REL", "SELF"))
def test_1m_core_v2_and_release_profile_stay_unchanged(variant):
    rel_prof = P.release_profile(variant, 60)
    assert rel_prof["feature.vol_estimator"] == "yang_zhang"
    assert rel_prof["net.mixture_k"] == 4
    assert "feature.rough_vol_features" not in rel_prof
    for preset in ("core", "v2"):
        cfg = _cfg(variant, 60, preset=preset)
        assert cfg["feature"]["vol_estimator"] == "yang_zhang"
        assert cfg["feature"]["rough_vol_features"] is False
        assert cfg["net"]["mixture_k"] == 4


def test_1m_self_base_config_strips_all_1m_rel_only_overrides():
    rel_cfg = _cfg("REL", 60)
    parent = P.self_base_config(rel_cfg)
    flat_parent = _flatten(parent)

    # Shared 1m settings survive into the derived SELF base
    assert parent["feature"]["vol_estimator"] == "close"
    assert parent["feature"]["rough_vol_features"] is True
    assert parent["net"]["mixture_k"] == 8
    assert parent["train"]["lr"] == pytest.approx(0.0003)
    assert parent["train"]["warmup_steps"] == 25

    # Opt-in 1m REL-only keys are stripped / reset to SELF defaults
    assert not parent["net"].get("rel_norm_readout", False)
    assert parent["net"].get("rel_dropout", 0.0) == 0.0
    assert "train.joint_rel_l2" not in flat_parent or flat_parent["train.joint_rel_l2"] == 0.0
    assert "net.cross_loc_bound" not in flat_parent or flat_parent["net.cross_loc_bound"] == 0.0
    assert "net.cross_loc_mass_floor" not in flat_parent or not flat_parent["net.cross_loc_mass_floor"]

    # Stripping extra 1m REL overrides explicitly gives the exact same SELF parent hash
    stripped_rel = _cfg("REL", 60)
    for k in P._FULL_HYBRID_1M_REL:
        sec, name = k.split(".", 1)
        stripped_rel[sec].pop(name, None)
    assert config_hash(parent) == config_hash(P.self_base_config(stripped_rel))


@pytest.mark.parametrize("bar", [60, 300, 900, 3600, 86400, 604800])
def test_full_hybrid_derived_self_matches_same_resolution_preset(bar):
    rel, own = _cfg("REL", bar), _cfg("SELF", bar)
    own_base = P.self_base_config(rel)
    for section, keys in {
        "net": ("cross_channel", "loc_signals", "tailguard"),
        "data": ("fresh_pairs",),
        "train": ("dedupe_bars", "plateau_lr_patience", "plateau_lr_factor"),
        "calibration": ("conformal_shape",),
    }.items():
        assert all(own_base[section].get(key) == own[section].get(key) for key in keys)
    if bar >= 86400:
        assert rel["calibration"]["conformal_shape"] == "ecdf"


def test_derived_self_keeps_explicit_shared_variant_values():
    rel = _cfg("REL", 900, extra={"calibration.conformal_shape": "smooth_probit",
                                 "train.plateau_lr_patience": 3, "train.plateau_lr_factor": .75})
    own = P.self_base_config(rel)
    assert own["calibration"]["conformal_shape"] == "smooth_probit"
    assert own["train"]["plateau_lr_patience"] == 3
    assert own["train"]["plateau_lr_factor"] == .75


@pytest.mark.parametrize("variant", ("REL", "SELF"))
def test_1m_full_hybrid_hpo_space_stays_valid(variant):
    cfg = _cfg(variant, 60)
    space = P.full_hybrid_hpo_space(variant, 60, config=cfg)
    assert space == P.full_hybrid_hpo_space(variant, 60)
    assert space["base"]["net.mixture_k"] == 8
    assert space["space"]["net.mixture_k"]["choices"][0] == 8
    assert space["base"]["train.lr"] == pytest.approx(0.0003)
    assert space["space"]["train.lr"]["low"] <= 0.0003 <= space["space"]["train.lr"]["high"]


@pytest.mark.parametrize("variant", ("REL", "SELF"))
def test_1m_full_hybrid_end_to_end_train_reload_predict_and_state_parity(tmp_path, variant):
    bar = 60.0
    bars, instruments = make_synthetic_bars("leadlag", 3, 260, bar, seed=11)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    store = Store.build(bars, MetaTable.from_dict(instruments), name="syn_1m")
    store_dir = tmp_path / f"store_{variant}"
    store.save(store_dir)

    sids = sorted(store.streams)
    times = store.data(sids[0]).close_time
    iso = lambda ns: str(np.datetime64(int(ns), "ns")) + "Z"
    split = {
        "train_start": iso(times[0]),
        "train_end": iso(times[185]),
        "validation_start": iso(times[185]),
        "validation_end": iso(times[235]),
    }
    overrides = P.preset_overrides(P.FULL_HYBRID_PRESET, variant, bar)
    overrides.update({
        "data.eval_dh": [[1, 1], [1, 5], [0, 1], [0, 5]],
        "data.horizon_max": 5,
        "data.row_stride": 2,
        "train.row_stride": 2,
        "train.max_epochs": 1,
        "train.patience": 1,
        "train.deterministic": True,
        "train.selection_stride": 1,
        "train.selection_max_rows": 32,
        "calibration.fit_stride": 1,
        "net.rel_min_peers": 1,
    })
    panel = [{"name": "P-1M", "path": str(store_dir), "bar_seconds": bar}]
    cfg = P.profile_config(variant, bar, panels=panel, split=split, device="cpu", seed=11, extra=overrides)

    out_dir = tmp_path / f"run_{variant}"
    trainer.train(cfg, out_dir, device="cpu", store=store)

    art_path = out_dir / "model.rmf"
    art = load_artifact(art_path)
    assert art.configs["feature"]["vol_estimator"] == "close"
    assert art.configs["feature"]["rough_vol_features"] is True
    assert art.configs["net"]["mixture_k"] == 8
    if variant == "REL":
        assert art.configs["net"]["rel_norm_readout"] is True
        assert art.configs["net"]["cross_loc_bound"] == pytest.approx(0.03)
        assert art.configs["net"]["cross_loc_mass_floor"] is True

    asof = iso(times[245])
    queries = [Query(1, 1), Query(0, 5)]
    preds_store = predict(art_path, store, [sids[0]], None, asof=asof, queries=queries, device="cpu")
    assert len(preds_store) == 2
    expected_k = 16 if art.configs["net"].get("tailguard") else 8
    for p in preds_store:
        assert p.status == "OK"
        assert len(p.forecast.weights) == expected_k
        assert math.isfinite(p.numbers["expected_return_bps"])
        assert math.isfinite(p.numbers["return_std_bps"]) and p.numbers["return_std_bps"] > 0.0
        assert 0.0 <= p.numbers["p_up"] <= 1.0

    # Incremental FeatureState must produce bit-close identical forecasts to the Store path
    fcfg = FeatureConfig(**art.configs["feature"])
    state = FeatureState.from_store(store, fcfg)
    preds_state = predict(art_path, None, [sids[0]], None, asof=asof, queries=queries, device="cpu", state=state)
    assert len(preds_state) == len(preds_store)
    for ps, pt in zip(preds_store, preds_state):
        assert ps.forecast.d == pt.forecast.d and ps.forecast.h == pt.forecast.h
        assert np.allclose(ps.forecast.weights, pt.forecast.weights, rtol=1e-5, atol=1e-6)
        assert np.allclose(ps.forecast.loc, pt.forecast.loc, rtol=1e-5, atol=1e-6)
        assert np.allclose(ps.forecast.scale, pt.forecast.scale, rtol=1e-5, atol=1e-6)
        assert json.dumps(pt.to_dict(include_distribution=True))
