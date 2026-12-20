"""Full Hybrid numerical, performance-parity, calibration, and architecture contract tests."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch

from rmf import _pit_crps, calibration as cal_mod, config as C, profiles as P, trainer
from rmf.api import Query, predict
from rmf.bars import validate_bars
from rmf.calibration import CalibratedMixture, pit_ecdf_map
from rmf.features import FeatureConfig, SlotLookup, prepare, slot_season_log_g, slot_season_log_g_at_bar
from rmf.forecast_distribution import PITCRPSNumericalError, PITPool
from rmf.ids import MetaTable
from rmf.models.net import Net, NetConfig
from rmf.state import FeatureState
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars

SPLIT = {
    "train_start": "2021-01-01T00:00:00+00:00",
    "train_end": "2021-01-04T00:00:00+00:00",
    "validation_start": "2021-01-04T00:00:00+00:00",
    "validation_end": "2021-01-06T00:00:00+00:00",
}


def test_pit_pool_refuses_positive_weight_underflow_to_zero():
    m1 = CalibratedMixture(np.array([[1.0]]), np.array([[0.0]]), np.array([[1.0]]))
    m2 = CalibratedMixture(np.array([[1.0]]), np.array([[2.0]]), np.array([[1.0]]))
    with pytest.raises(PITCRPSNumericalError, match="representable and positive"):
        PITPool([m1, m2], weights=[1e-320, 1e300])


def test_slot_season_log_g_at_bar_matches_full_lookup_bit_for_bit():
    rng = np.random.default_rng(2026)
    n_bars = 3600
    bar_s = 60.0
    bar_ns = int(bar_s * 1e9)
    t0 = C.iso_to_ns("2024-01-01T00:00:00+00:00")
    close_time = t0 + np.arange(1, n_bars + 1, dtype=np.int64) * bar_ns
    # Inject realistic missing bars / gaps
    obs = rng.random(n_bars) > 0.08
    f0 = np.where(obs, rng.standard_normal(n_bars) * 1.2, 0.0)
    from rmf.features import slot_state_series

    st = slot_state_series(f0, obs, close_time, bar_s, halflife_days=28.0, layout="auto")
    lookup = SlotLookup([close_time], [st], [bar_s], "auto")
    d = np.array([1, 1, 0, 0], dtype=np.int64)
    h = np.array([1, 15, 5, 60], dtype=np.int64)

    test_ks = [0, 5, 59, 60, 420, 1440, 2900, n_bars - 1]
    ref = slot_season_log_g(st, close_time, bar_s, np.array(test_ks), d, h, lookup=lookup, layout="auto")
    for idx, k in enumerate(test_ks):
        got = slot_season_log_g_at_bar(st, close_time, bar_s, k, d, h, layout="auto")
        assert np.array_equal(got, ref[idx]), f"Bit mismatch at bar {k}: {got} vs {ref[idx]}"


def test_mapped_crps_multithreaded_matches_single_threaded_bit_for_bit():
    rng = np.random.default_rng(42)
    n = 34_000  # > 32,768 threshold so ThreadPoolExecutor path activates
    k = 4
    logits = rng.standard_normal((n, k))
    w = np.exp(logits - logits.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    mu = rng.standard_normal((n, k)) * 0.2
    sigma = 0.4 + rng.random((n, k)) * 0.9
    u_fit = rng.beta(1.15, 1.15, size=2000)
    uk, gk = pit_ecdf_map(u_fit, 41, 50.0)
    G = np.tile(gk, (n, 1))
    cm = CalibratedMixture(w, mu, sigma, uk, G)
    y = rng.standard_normal(n)

    rows_all = np.arange(n, dtype=np.intp)
    threaded = _pit_crps.mapped_crps((cm,), (1.0,), y, rows_all)

    # Compare against small chunks (< 32,768) that execute on the sequential single-thread path
    seq_parts = []
    for lo in range(0, n, 8192):
        hi = min(lo + 8192, n)
        seq_parts.append(_pit_crps.mapped_crps((cm,), (1.0,), y[lo:hi], rows_all[lo:hi]))
    for parallel, serial in zip(threaded, zip(*seq_parts, strict=True), strict=True):
        np.testing.assert_array_equal(parallel, np.concatenate(serial))


def test_new_config_keys_are_hash_neutral_and_validated():
    panel = [{"name": "P-TEST", "path": "store", "bar_seconds": 900.0}]
    cfg = P.profile_config("REL", 900.0, panels=panel, split=SPLIT)
    stripped = copy.deepcopy(cfg)
    for sec, keys in (
        ("net", ("rel_structured_mask", "loc_own_bound", "loc_signals_bound", "hybrid_shape_bound")),
        ("calibration", ("loc_shrink",)),
    ):
        for k in keys:
            stripped[sec].pop(k, None)
    assert C.config_hash(cfg) == C.config_hash(stripped)
    assert trainer.artifact_calibration_config(cfg["calibration"]) == trainer.artifact_calibration_config(stripped["calibration"])

    # Invalid parent combinations are cleanly refused
    bad_own = copy.deepcopy(cfg)
    bad_own["net"]["loc_own"] = False
    bad_own["net"]["loc_own_bound"] = 0.02
    with pytest.raises(C.ConfigError, match="loc_own_bound"):
        C.validate_config(bad_own)

    bad_sig = copy.deepcopy(cfg)
    bad_sig["net"]["loc_signals"] = "none"
    bad_sig["net"]["loc_signals_bound"] = 0.02
    with pytest.raises(C.ConfigError, match="loc_signals_bound"):
        C.validate_config(bad_sig)

    bad_hyb = copy.deepcopy(cfg)
    bad_hyb["net"]["head_shape"] = "pooled"
    bad_hyb["net"]["hybrid_shape_bound"] = 0.5
    with pytest.raises(C.ConfigError, match="hybrid_shape_bound"):
        C.validate_config(bad_hyb)

    # self_base_config strips REL-only keys
    rel_cfg = P.profile_config(
        "REL", 60.0, panels=[{"name": "P-1M", "path": "store", "bar_seconds": 60.0}], split=SPLIT,
        extra={**P.preset_overrides(P.FULL_HYBRID_PRESET, "REL", 60.0),
               "net.rel_structured_mask": True, "net.loc_signals_bound": 0.02},
    )
    self_parent = P.self_base_config(rel_cfg)
    assert not self_parent["net"].get("rel_structured_mask", False)
    assert self_parent["net"].get("loc_signals_bound", 0.0) == 0.0


def test_empirical_bayes_loc_shrink_zeroes_anticorrelated_mean_and_keeps_correlated_mean():
    rng = np.random.default_rng(123)
    n = 1200
    w = np.full((n, 2), 0.5, dtype=np.float64)
    shape = np.column_stack([-0.3 * np.ones(n), 0.3 * np.ones(n)])
    sig = np.full((n, 2), np.sqrt(1.0 - 0.09), dtype=np.float64)
    d = np.ones(n, dtype=np.int64)
    h = np.ones(n, dtype=np.int64)
    z = rng.standard_normal(n)
    sig_signal = 0.08 * np.sign(z)

    # Anti-correlated mean -> shrunk to 0.0, guaranteeing Brier == 0.25 exactly
    mu_bad = shape - sig_signal[:, None]
    cal_bad = cal_mod.fit_sigma_scale(w, mu_bad, sig, z, d, h, [(1, 1)], loc_shrink=True)
    assert cal_bad["knots"][0]["loc_scale"] == 0.0
    cm_bad = cal_mod.apply_calibration({"weights": w, "loc": mu_bad, "scale": sig, "d": d, "h": h},
                                       "sigma_scale", cal_bad)
    np.testing.assert_allclose(cm_bad.mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(cm_bad.prob_above(np.zeros(n)), 0.5, atol=1e-12)

    # Strongly correlated mean -> positive loc_scale retained
    mu_good = shape + sig_signal[:, None]
    cal_good = cal_mod.fit_sigma_scale(w, mu_good, sig, z, d, h, [(1, 1)], loc_shrink=True)
    assert cal_good["knots"][0]["loc_scale"] > 0.5


def test_interior_prepared_predict_with_slot_season_matches_store_and_state(tmp_path):
    bar = 60.0
    bars, truth = make_synthetic_bars("leadlag", 3, 1800, bar, seed=7, missing_fraction=0.04)
    bars_v, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    store = Store.build(bars_v, MetaTable.from_dict(truth["instruments"]), name="syn_hybrid_1m")
    store_dir = tmp_path / "store"
    store.save(store_dir)

    sids = sorted(store.streams)
    times = store.data(sids[0]).close_time
    iso = lambda ns: str(np.datetime64(int(ns), "ns")) + "Z"
    split = {
        "train_start": iso(times[0]),
        "train_end": iso(times[900]),
        "validation_start": iso(times[900]),
        "validation_end": iso(times[1200]),
    }
    ov = P.preset_overrides(P.FULL_HYBRID_PRESET, "REL", bar)
    ov.update({
        "feature.slot_season": True,
        "data.eval_dh": [[1, 1], [1, 5], [0, 1], [0, 5]],
        "data.horizon_max": 5,
        "data.row_stride": 30,
        "train.row_stride": 30,
        "train.max_epochs": 1,
        "train.patience": 1,
        "train.deterministic": True,
        "train.selection_stride": 30,
        "train.selection_max_rows": 64,
        "calibration.fit_stride": 30,
        "net.rel_min_peers": 1,
    })
    panel = [{"name": "P-SYN-1M", "path": str(store_dir), "bar_seconds": bar,
              "target_streams": sids, "context_streams": sids}]
    cfg = P.profile_config("REL", bar, panels=panel, split=split, device="cpu", seed=11, extra=ov)
    out_dir = tmp_path / "run"
    rep = trainer.train(cfg, out_dir, device="cpu", store=store)
    assert "prefix_context_diagnostics" in rep
    assert rep["prefix_context_diagnostics"]["n_targets"] == 3

    fcfg = FeatureConfig.from_config(cfg)
    prep = prepare(store, fcfg)
    # Interior timestamp strictly before the end of the 1,800-bar store -> exercises _prepared_tail_upto with slot_season=True!
    asof_interior = iso(times[1350])
    queries = [Query(1, 1), Query(1, 5), Query(0, 5)]

    res_store = predict(out_dir / "model.rmf", store, sids[:2], None, asof=asof_interior, queries=queries, device="cpu")
    res_prep1 = predict(out_dir / "model.rmf", None, sids[:2], None, asof=asof_interior, queries=queries, device="cpu", prepared=prep)
    # Second call exercises the cached tail slice on prep._cache
    res_prep2 = predict(out_dir / "model.rmf", None, sids[:2], None, asof=asof_interior, queries=queries, device="cpu", prepared=prep)
    fstate = FeatureState.from_store(store, fcfg, tail_bars=640)
    res_state = predict(out_dir / "model.rmf", None, sids[:2], None, asof=asof_interior, queries=queries, device="cpu", state=fstate)

    # Prepared interior tail slice + cached tail slice must match full-store prepare to FP64 precision!
    for cand in (res_prep1, res_prep2):
        assert len(cand) == len(res_store)
        for a, b in zip(res_store, cand):
            assert a.status == b.status == "OK"
            np.testing.assert_allclose(a.forecast.weights, b.forecast.weights, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(a.forecast.loc, b.forecast.loc, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(a.forecast.scale, b.forecast.scale, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(a.numbers["expected_return_bps"], b.numbers["expected_return_bps"], rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(a.numbers["p_up"], b.numbers["p_up"], rtol=1e-12, atol=1e-12)

    # Incremental FeatureState matches within single-precision (FP32) feature recursion tolerance (~1e-4 bps = 1e-8 log return)
    assert len(res_state) == len(res_store)
    for a, b in zip(res_store, res_state):
        assert a.status == b.status == "OK"
        np.testing.assert_allclose(a.forecast.weights, b.forecast.weights, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(a.forecast.loc, b.forecast.loc, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(a.forecast.scale, b.forecast.scale, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(a.numbers["expected_return_bps"], b.numbers["expected_return_bps"], rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(a.numbers["p_up"], b.numbers["p_up"], rtol=1e-5, atol=1e-6)
