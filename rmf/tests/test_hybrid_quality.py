"""Unit, causality, streaming-parity, and hash-neutrality tests for Full Hybrid upgrades:
1. net.rel_norm_readout (1/sqrt(hidden) width-normalized hidden REL readout)
2. calibration.group_by="calendar" (causal Mondrian per-market calibration)
3. feature.rough_vol_features (causal 4-factor Markovian rough log-volatility + VoV)
"""
from __future__ import annotations

import gc
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from rmf import api, calibration as cal, config as C, features as FT, profiles, sizing, state as ST, trainer
from rmf.flat_return import FLAT_RETURN_HISTORY_BARS
from rmf.ids import MetaTable
from rmf.models.net import Net, NetConfig
from rmf.models.xs import XsTerm
from rmf.store import Store
from rmf.synthetic import make_async_bars


@pytest.fixture(scope="module", autouse=True)
def _release_rocm_cache():
    yield
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def test_hybrid_quality_keys_are_hash_neutral_at_defaults():
    base = C.load_config(overrides=[])
    h0 = C.config_hash(base)
    assert base["net"]["rel_norm_readout"] is False
    assert base["calibration"]["group_by"] == "none"
    assert base["feature"]["rough_vol_features"] is False
    # Changing any of them to non-default must change config_hash
    for ov in (
        "net.rel_norm_readout=true",
        "calibration.group_by=calendar",
        "feature.rough_vol_features=true",
    ):
        alt = C.load_config(overrides=[ov])
        assert C.config_hash(alt) != h0, ov
    # FeatureConfig hash neutrality
    fc0 = FT.FeatureConfig.from_config(base)
    fc1 = FT.FeatureConfig.from_config(C.load_config(overrides=["feature.rough_vol_features=true"]))
    assert fc1.hash() != fc0.hash()
    assert fc1.n_q == fc0.n_q + FT.S_ROUGH
    assert sizing.feature_dims(C.load_config(overrides=["feature.rough_vol_features=true"])["feature"])["n_q"] == fc1.n_q


def test_xs_norm_readout_exact_sqrt_w_scaling_and_zero_init():
    torch.manual_seed(11)
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for dev in devices:
        w_dim = 256
        xs_plain = XsTerm(4, 4, hidden=w_dim, layers=1, bound=math.inf, n_own=6, seed=23, norm_readout=False).to(dev)
        xs_norm = XsTerm(4, 4, hidden=w_dim, layers=1, bound=math.inf, n_own=6, seed=23, norm_readout=True).to(dev)
        xs_norm.load_state_dict(xs_plain.state_dict())

        q = torch.tensor([[[1.0, 1.0], [1.0, 5.0], [1.0, 21.0]]] * 8, device=dev)
        stat = torch.randn(8, 4, device=dev)
        grp = torch.tensor([0, 1, 2, 3, 1, 2, 3, 1], device=dev)
        has = torch.tensor([True, True, True, True, False, True, True, True], device=dev)
        xs_n = torch.full((8,), 15.0, device=dev)
        own = torch.randn(8, 6, device=dev)

        # Zero-init: exact zero output
        y0 = xs_norm(q, stat, grp, has, xs_n=xs_n, own=own)
        assert torch.equal(y0, torch.zeros_like(y0))

        # Non-zero R: exact 1/sqrt(W) ratio vs unnormalized readout
        with torch.no_grad():
            xs_plain.R.normal_(0.0, 0.05)
            xs_norm.R.copy_(xs_plain.R)
        y_plain = xs_plain(q, stat, grp, has, xs_n=xs_n, own=own)
        y_norm = xs_norm(q, stat, grp, has, xs_n=xs_n, own=own)
        torch.testing.assert_close(y_norm, y_plain / math.sqrt(w_dim), atol=1e-6, rtol=1e-5)
        # Group 0 and has=False remain exact zero
        assert torch.equal(y_norm[0], torch.zeros_like(y_norm[0]))
        assert torch.equal(y_norm[4], torch.zeros_like(y_norm[4]))


def test_mondrian_calendar_calibration_sigma_and_conformal_with_fallback():
    rng = np.random.default_rng(47)
    n_per_mkt = 1200
    day_ns = 86400 * 10**9
    t0 = 1_700_000_000 * 10**9
    # Two markets with dramatically different realized dispersion: MKT_TIGHT (0.65x) vs MKT_WIDE (1.55x)
    w = np.ones((2 * n_per_mkt, 1), dtype=np.float64)
    mu = np.zeros((2 * n_per_mkt, 1), dtype=np.float64)
    sg = np.ones((2 * n_per_mkt, 1), dtype=np.float64)
    z = np.concatenate([rng.normal(0.0, 0.65, n_per_mkt), rng.normal(0.0, 1.55, n_per_mkt)])
    d = np.ones(2 * n_per_mkt, dtype=np.int64)
    h = np.ones(2 * n_per_mkt, dtype=np.int64)
    asof = np.concatenate([t0 + np.arange(n_per_mkt) * day_ns, t0 + np.arange(n_per_mkt) * day_ns])
    avail = asof + day_ns
    groups = np.array(["XIST"] * n_per_mkt + ["BINANCE"] * n_per_mkt)
    fit_span = [int(t0), int(t0 + (n_per_mkt + 2) * day_ns)]

    sig_pool = cal.fit_sigma_scale(w, mu, sg, z, d, h, [(1, 1)], loss="crps", forward_gate=True,
                                   asof=asof, label_avail=avail, fit_span=fit_span, group_by="none")
    sig_mond = cal.fit_sigma_scale(w, mu, sg, z, d, h, [(1, 1)], loss="crps", forward_gate=True,
                                   asof=asof, label_avail=avail, fit_span=fit_span, group_by="calendar", groups=groups)
    assert "groups" not in sig_pool
    assert sig_mond["group_by"] == "calendar"
    assert set(sig_mond["groups"]) == {"BINANCE", "XIST"}
    assert sig_mond["groups"]["XIST"]["knots"][0]["scale"] < 0.80
    assert sig_mond["groups"]["BINANCE"]["knots"][0]["scale"] > 1.30
    assert cal.calibration_version(sig_mond) != cal.calibration_version(sig_pool)

    # Apply to known markets + unseen market (falls back cleanly to pooled knot)
    test_groups = np.array(["XIST", "BINANCE", "UNSEEN_MKT", "UNKNOWN"])
    cm = cal.apply_calibration(
        {"weights": w[:4], "loc": mu[:4], "scale": sg[:4], "d": d[:4], "h": h[:4], "groups": test_groups},
        "sigma_scale", sig_mond,
    )
    pooled_c = sig_mond["knots"][0]["scale"]
    assert abs(cm.scale[0, 0] - sig_mond["groups"]["XIST"]["knots"][0]["scale"]) < 1e-12
    assert abs(cm.scale[1, 0] - sig_mond["groups"]["BINANCE"]["knots"][0]["scale"]) < 1e-12
    assert abs(cm.scale[2, 0] - pooled_c) < 1e-12
    assert abs(cm.scale[3, 0] - pooled_c) < 1e-12

    # Conformal Mondrian roundtrip
    conf_mond = cal.fit_conformal_quantile(
        w, mu, sg, z, d, h, asof, [(1, 1)], base_cal=sig_mond, base="sigma_scale",
        label_avail=avail, fit_span=fit_span, conformal_shape="auto", group_by="calendar", groups=groups,
    )
    assert conf_mond["group_by"] == "calendar"
    cm_c = cal.apply_calibration(
        {"weights": w[:4], "loc": mu[:4], "scale": sg[:4], "d": d[:4], "h": h[:4], "groups": test_groups},
        cal.CONFORMAL, conf_mond,
    )
    assert np.isfinite(cm_c.cdf(np.zeros(4))).all()


def test_rough_vol_features_causality_and_streaming_bit_parity(tmp_path: Path):
    bars, meta_dict = make_async_bars(4, 260, 3600.0, 17)
    meta = MetaTable.from_dict(meta_dict)
    store = Store.build(bars, meta, name="rough-test")
    cfg = C.load_config(overrides=[
        "feature.vol_estimator=yang_zhang",
        "feature.extra_scale_features=true",
        "feature.calendar_har=true",
        "feature.rough_vol_features=true",
    ])
    fcfg = FT.FeatureConfig.from_config(cfg)
    prep_full = FT.prepare(store, fcfg)

    # 1. Strict causality: truncating bars after bar 180 leaves prefix 0..180 bit-identical
    cut_ns = int(min(store.data(sid).available[180] for sid in store.streams))
    bars_cut = bars[bars["available_at"] <= cut_ns].copy()
    store_cut = Store.build(bars_cut, meta, name="rough-cut")
    prep_cut = FT.prepare(store_cut, fcfg)
    for sid, ps_c in prep_cut.streams.items():
        n = ps_c.close_time.shape[0]
        assert ps_c.rough_state is not None and ps_c.rough_state.shape == (n, FT.S_ROUGH)
        assert np.isfinite(ps_c.rough_state).all()
        np.testing.assert_array_equal(ps_c.rough_state, prep_full.streams[sid].rough_state[:n])

    # 2. Streaming FeatureState (bulk init + save/load + 1-bar incremental advance) matches offline prepare()
    t_split = int(min(store.data(sid).available[199] for sid in store.streams))
    st = ST.FeatureState.from_store(
        Store.build(bars[bars["available_at"] <= t_split].copy(), meta, name="rough-init"),
        fcfg, tail_bars=300,
    )
    state_file = tmp_path / "rough_state.npz"
    st.save(state_file)
    st2 = ST.FeatureState.load(state_file)
    tail_bars_df = bars[bars["available_at"] > t_split].sort_values("available_at")
    uniq_avails = np.unique(tail_bars_df["available_at"].to_numpy())
    prev = t_split
    for t_av in uniq_avails:
        chunk = tail_bars_df[(tail_bars_df["available_at"] > prev) & (tail_bars_df["available_at"] <= int(t_av))]
        if len(chunk):
            st2.append(Store.build(chunk.copy(), meta, name="rough-step"))
        prev = int(t_av)
    snap = st2.snapshot()
    assert snap.rough_vol_features is True
    assert snap.n_q == prep_full.n_q
    for sid, ps_full in prep_full.streams.items():
        ps_snap = snap.streams[sid]
        assert ps_snap.rough_state is not None
        np.testing.assert_allclose(ps_snap.rough_state, ps_full.rough_state, atol=1e-6, rtol=1e-6)


def test_hybrid_quality_end_to_end_train_calibrate_and_predict_all_three_upgrades(tmp_path: Path):
    """End-to-end Full Hybrid training + Mondrian calendar calibration + cold/warm predict."""
    import json
    from datetime import datetime, timezone

    day = 86400.0
    bars, meta_dict = make_async_bars(6, 150, day, 29, factor_vol=True)
    # Assign two distinct calendars so Mondrian per-market calibration fits per-calendar knots
    recs = []
    for i, rec in enumerate(meta_dict["instruments"]):
        r = dict(rec)
        r["calendar_id"] = "XIST" if i < 3 else "BINANCE"
        recs.append(r)
    meta = MetaTable.from_dict({"instruments": recs})
    store = Store.build(bars, meta, name="hybrid-e2e")
    sids = sorted(store.streams)

    t0_ns = int(meta_dict["truth"]["t0_ns"])
    day_ns = int(day * 1e9)
    def _iso(ns: int) -> str:
        return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).isoformat()

    split = {
        "train_start": _iso(t0_ns + 40 * day_ns),
        "train_end": _iso(t0_ns + 100 * day_ns),
        "validation_start": _iso(t0_ns + 100 * day_ns),
        "validation_end": _iso(t0_ns + 140 * day_ns),
    }
    prof = dict(profiles.release_profile("REL", day))
    prof.update(profiles.preset_overrides(profiles.FULL_HYBRID_PRESET, "REL", day))
    prof.update({
        "train.max_epochs": 1,
        "train.warmup_steps": 2,
        "train.joint_rel_l2": 0.1,
        "train.selection_stride": 1,
        "train.anchor_phase": "fixed",      # tiny fixture: the report-v2 daily rotation / 90-bar cold start empty it
        "train.cold_start_bars": 0,
        "train.seed": 11,
        "data.lookback": 32,
        "data.context_lookback": 32,
        "data.pair_window": 32,
        "data.min_observed": 8,
        "data.batch": 8,
        "data.row_stride": 4,
        "data.eval_dh": [[1, 1], [1, 5]],
        "data.horizon_max": 5,
        "data.delays": [1],
        "net.d_model": 16,
        "net.scale_hidden": 16,
        "net.scale_encoder_width": 16,
        "net.scale_encoder_depth": 1,
        "net.scale_encoder_heads": 2,
        "net.rel_hidden": 64,
        "net.rel_norm_readout": True,
        "net.rel_dropout": 0.4,
        "feature.rough_vol_features": True,
        "calibration.group_by": "calendar",
        "calibration.fit_loss": "crps",
        "calibration.forward_gate": True,
        "calibration.conformal_shape": "auto",
        "calibration.fit_stride": 1,
        "device.name": "cpu",
    })
    exp = {
        "schema_version": "rmf-config/v1",
        "panels": [{"name": "P-HYBRID", "path": "<memory>", "bar_seconds": day}],
        "split": split,
    }
    cfg = C.load_config(exp, overrides=[f"{k}={json.dumps(v)}" for k, v in prof.items()], command="train")
    out_dir = tmp_path / "run"
    trainer.train(cfg, out_dir, device="cpu", weights=None, store=store)
    art_path = out_dir / "model.rmf"
    assert art_path.exists()

    loaded = api.load_members(art_path, api.resolve_device("cpu"))
    assert len(loaded) == 1
    art = loaded[0].art
    assert art.configs["net"]["rel_norm_readout"] is True
    assert art.configs["feature"]["rough_vol_features"] is True
    assert art.configs["calibration"]["group_by"] == "calendar"
    assert art.calibration.get("group_by") == "calendar"
    if art.calibration.get("method") == cal.CONFORMAL and isinstance(art.calibration.get("base"), dict):
        assert art.calibration["base"].get("group_by") == "calendar"

    asof = int(bars["available_at"].max())
    fcfg = FT.FeatureConfig.from_config(art.configs)
    # Keep the strictly prior closes for one-bar calibration plus the current bar.
    st = ST.FeatureState.from_store(store, fcfg, tail_bars=FLAT_RETURN_HISTORY_BARS + 1)
    qs = [api.Query(1, 1), api.Query(1, 5)]
    cold = api.predict(art_path, store, sids, sids, asof=asof, queries=qs, device="cpu", issued_at=asof)
    warm = api.predict(art_path, None, sids, sids, state=st, asof=asof, queries=qs, device="cpu", issued_at=asof)
    assert len(cold) == len(sids) * 2
    assert all(p.status == "OK" for p in cold)
    for a, b in zip(warm, cold, strict=True):
        assert a.status == b.status == "OK"
        assert a.numbers["p_up"] == pytest.approx(b.numbers["p_up"], abs=1e-8, rel=1e-5)
        for field in ("weights", "loc", "scale"):
            np.testing.assert_allclose(getattr(a.forecast, field), getattr(b.forecast, field), rtol=1e-5, atol=1e-8)
