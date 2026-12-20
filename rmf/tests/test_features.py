"""features.py: causal per-stream features, warm-up, scale-freeness, query scalars."""
from __future__ import annotations

import math
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from conftest import DAY_S, HOUR_S, build_world, meta_for, mk_bars
from rmf import config as C
from rmf.api import _gap_slack_ns
from rmf.bars import validate_bars
from rmf.features import (
    F, FEATURE_NAMES, S_QUERY, YEAR_SECONDS, FeatureConfig, prepare, query_scalars, realised_variance,
)
from rmf.ids import MetaTable, stream_id
from rmf.state import FeatureState
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars

NS_DAY = 86_400 * 10**9


@pytest.fixture(scope="module")
def fcfg() -> FeatureConfig:
    return FeatureConfig.from_config(C.load_config())


def prep_from(bars: pd.DataFrame, inst: dict, fcfg: FeatureConfig, *, close_only=True):
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=close_only, build_cutoff_ns=None)
    store = Store.build(bars, MetaTable.from_dict(inst), name="t")
    return store, prepare(store, fcfg)


def naive_features(ct, o, h, l, c, v, bar_s, cfg: FeatureConfig):
    """Direct reference implementation with plain Python loops (Adam-style bias correction)."""
    K = len(c)
    logc = [math.log(x) for x in c]
    r = [float("nan")] + [logc[k] - logc[k - 1] for k in range(1, K)]

    def vols(hl):
        a = 1.0 - 0.5 ** (1.0 / hl)
        m, n, out = 0.0, 0, [float("nan")]
        for k in range(1, K):
            m = (1 - a) * m + a * r[k] ** 2
            n += 1
            out.append(max(math.sqrt(m / (1 - (1 - a) ** n)), cfg.vol_floor))
        return out

    vol, vf, vs = vols(cfg.vol_halflife_bars), vols(cfg.vol_fast_halflife), vols(cfg.vol_slow_halflife)
    d = 0.5 ** (1.0 / cfg.volume_halflife_bars)
    S = W = 0.0
    ew_before = []
    for k in range(K):
        ew_before.append(S / W if W > 0 else float("nan"))
        valid = (not math.isnan(v[k])) and v[k] > 0
        S = d * S + (v[k] if valid else 0.0)
        W = d * W + (1.0 if valid else 0.0)
    X = np.zeros((K, F))
    obs = np.zeros(K, dtype=bool)
    clip = lambda x, lim: max(-lim, min(lim, x))  # noqa: E731
    for k in range(1, K):
        if k - 1 < cfg.vol_warmup_bars:
            continue
        obs[k] = True
        prev = vol[k - 1]
        pres = not (math.isnan(o[k]) or math.isnan(h[k]) or math.isnan(l[k]))
        X[k, 0] = clip(r[k] / prev, cfg.clip_ret)
        if pres:
            X[k, 1] = clip(math.log(h[k] / l[k]) / prev, cfg.clip_range)
            X[k, 2] = clip(math.log(c[k] / o[k]) / prev, cfg.clip_body)
            X[k, 3] = clip(math.log(o[k] / c[k - 1]) / prev, cfg.clip_gap)
        vp = (not math.isnan(v[k])) and v[k] > 0 and not math.isnan(ew_before[k])
        if vp:
            X[k, 4] = clip(math.log(v[k] / ew_before[k]), cfg.clip_vol)
        X[k, 5] = float(vp)
        X[k, 6] = float(pres)
        X[k, 7] = math.log1p((ct[k] - ct[k - 1]) * 1e-9 / bar_s - 1.0)
        X[k, 8] = clip(math.log(vf[k - 1] / vs[k - 1]), cfg.clip_vr)
    vol_arr = np.array(vol)
    vol_arr[: cfg.vol_warmup_bars] = np.nan
    return X, obs, vol_arr, np.array(logc)


def messy_bars(seed=7, n=400):
    """Synthetic stream with gaps, zero/missing volume and close-only bars."""
    bars, inst = make_synthetic_bars("null", 2, n, DAY_S, seed, missing_fraction=0.1)
    rng = np.random.default_rng(seed)
    idx = bars.index[bars["instrument_id"] == "SYN00"].to_numpy()
    bars.loc[rng.choice(idx, 25, replace=False), "volume"] = np.nan
    bars.loc[rng.choice(idx, 10, replace=False), "volume"] = 0.0
    co = rng.choice(idx, 15, replace=False)
    bars.loc[co, ["open", "high", "low"]] = np.nan
    return bars, inst


def test_feature_names_and_dims():
    assert FEATURE_NAMES == ("ret", "range", "body", "gap", "relvol", "vol_present", "ohlc_present", "gap_obs", "vol_ratio")
    assert F == 9 and S_QUERY == 5


def test_matches_naive_reference_incl_gaps_closeonly_and_volume_holes(fcfg):
    bars, inst = messy_bars()
    store, prep = prep_from(bars, inst, fcfg)
    for sid in store.streams:
        sd = store.data(sid)
        X, obs, vol, logc = naive_features(
            sd.close_time, sd.ohlcv[:, 0], sd.ohlcv[:, 1], sd.ohlcv[:, 2], sd.ohlcv[:, 3], sd.ohlcv[:, 4],
            DAY_S, fcfg,
        )
        ps = prep.streams[sid]
        assert np.array_equal(ps.obs, obs)
        np.testing.assert_allclose(ps.X, X, rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(ps.vol, vol, rtol=2e-6, equal_nan=True)
        np.testing.assert_allclose(ps.logc, logc, rtol=0, atol=1e-12)
        assert ps.X.dtype == np.float32 and ps.vol.dtype == np.float32 and ps.logc.dtype == np.float64
        assert ps.X.shape == (sd.n_rows, F)
    assert prep.streams["SYN00@86400.0"].X[:, 6].min() == 0.0  # close-only bars flagged


def bits(ps, upto):
    return tuple(a[: upto + 1].tobytes() for a in (ps.X, ps.vol, ps.logc, ps.obs, ps.close_time, ps.available))


def test_causality_future_bars_do_not_change_past_features(fcfg):
    bars, inst = messy_bars(11, 500)
    store, prep = prep_from(bars, inst, fcfg)
    rng = np.random.default_rng(0)
    for sid in store.streams:
        sd = store.data(sid)
        t_idx = int(rng.integers(40, sd.n_rows - 40))
        t_close = int(sd.close_time[t_idx])
        inst_id = store.instrument_id(sid)
        # perturb every bar of this instrument closing after t, and drop others
        pert = bars.copy()
        m = (pert["instrument_id"] == inst_id) & (pert["bar_close"] > t_close)
        n_m = int(m.sum())
        scale = np.exp(rng.standard_normal(n_m) * 0.3)
        for col in ("open", "high", "low", "close"):
            pert.loc[m, col] = pert.loc[m, col].to_numpy() * scale
        pert.loc[m, "volume"] = rng.random(n_m) * 1e7
        _, prep2 = prep_from(pert, inst, fcfg)
        assert bits(prep.streams[sid], t_idx) == bits(prep2.streams[sid], t_idx)
        assert prep.streams[sid].X[t_idx + 1 :].tobytes() != prep2.streams[sid].X[t_idx + 1 :].tobytes()  # sanity


def test_prefix_equals_truncated_store(fcfg):
    """Availability monotone => an as-of view is a prefix: preparing the truncated table gives identical bits."""
    bars, inst = messy_bars(5, 450)
    store, prep = prep_from(bars, inst, fcfg)
    for sid in store.streams:
        sd = store.data(sid)
        t_idx = sd.n_rows // 2
        inst_id = store.instrument_id(sid)
        cut = bars[~((bars["instrument_id"] == inst_id) & (bars["bar_close"] > int(sd.close_time[t_idx])))]
        _, prep2 = prep_from(cut, inst, fcfg)
        assert prep2.streams[sid].X.shape[0] == t_idx + 1
        assert bits(prep.streams[sid], t_idx) == bits(prep2.streams[sid], t_idx)


def test_other_streams_do_not_influence_a_stream(fcfg):
    bars, inst = messy_bars(3, 300)
    store, prep = prep_from(bars, inst, fcfg)
    only = bars[bars["instrument_id"] == "SYN00"]
    _, prep2 = prep_from(only, inst, fcfg)
    assert bits(prep.streams["SYN00@86400.0"], 299) == bits(prep2.streams["SYN00@86400.0"], 299)


def test_scale_freeness_prices_and_volume(fcfg):
    bars, inst = messy_bars(9, 350)
    _, prep = prep_from(bars, inst, fcfg)
    scaled = bars.copy()
    for col in ("open", "high", "low", "close"):
        scaled[col] = scaled[col] * 137.25
    scaled["volume"] = scaled["volume"] * 0.003
    _, prep2 = prep_from(scaled, inst, fcfg)
    for sid, ps in prep.streams.items():
        np.testing.assert_allclose(ps.X, prep2.streams[sid].X, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(ps.vol, prep2.streams[sid].vol, rtol=1e-5, equal_nan=True)
        assert np.array_equal(ps.obs, prep2.streams[sid].obs)


def test_warmup_rule(fcfg):
    bars, inst = make_synthetic_bars("null", 1, 60, DAY_S, 1)
    _, prep = prep_from(bars, inst, fcfg)
    ps = prep.streams["SYN00@86400.0"]
    w = fcfg.vol_warmup_bars  # 10
    assert not ps.obs[: w + 1].any() and ps.obs[w + 1 :].all()  # bar k needs k-1 >= warmup
    assert np.isnan(ps.vol[:w]).all() and np.isfinite(ps.vol[w:]).all()
    assert (ps.X[~ps.obs] == 0).all()
    # prev vol strictly before bar k: ret_k = r_k / vol_{k-1}
    k = w + 5
    r = ps.logc[k] - ps.logc[k - 1]
    assert abs(ps.X[k, 0] - np.clip(r / ps.vol[k - 1], -fcfg.clip_ret, fcfg.clip_ret)) < 1e-4
    short = replace(fcfg, vol_warmup_bars=3)
    _, prep3 = prep_from(bars, inst, short)
    ps3 = prep3.streams["SYN00@86400.0"]
    assert not ps3.obs[:4].any() and ps3.obs[4:].all()


def test_stream_shorter_than_warmup_has_no_observations(fcfg):
    bars, inst = make_synthetic_bars("null", 1, 8, DAY_S, 1)
    _, prep = prep_from(bars, inst, fcfg)
    ps = prep.streams["SYN00@86400.0"]
    assert not ps.obs.any() and (ps.X == 0).all() and np.isnan(ps.vol).all()


def test_close_only_and_no_volume(fcfg):
    n = 80
    ct = 1_600_000_000 * 10**9 + (np.arange(n, dtype=np.int64) + 1) * NS_DAY
    rng = np.random.default_rng(2)
    c = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(n)))
    df = mk_bars(c, ct, ohlc=False)  # close only, no volume
    store = Store.build(validate_bars(df, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)[0],
                        meta_for("X"), name="co")
    ps = prepare(store, fcfg).streams[stream_id("X", DAY_S)]
    o = ps.obs
    assert o.sum() == n - 11
    assert (ps.X[:, 1:4] == 0).all() and (ps.X[:, 6] == 0).all()  # no OHLC => 0 + flag
    assert (ps.X[:, 4] == 0).all() and (ps.X[:, 5] == 0).all()  # no volume => 0 + flag
    assert np.abs(ps.X[o, 0]).max() > 0 and np.isfinite(ps.X).all()
    assert not ps.ohlc_present.any()


def test_zero_volume_counts_as_missing(fcfg):
    n = 60
    ct = 1_600_000_000 * 10**9 + (np.arange(n, dtype=np.int64) + 1) * NS_DAY
    rng = np.random.default_rng(4)
    c = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(n)))
    vol = np.full(n, 500.0)
    vol[30] = 0.0
    store = Store.build(validate_bars(mk_bars(c, ct, volume=vol), ohlc_tol=1e-6, allow_close_only=False,
                                      build_cutoff_ns=None)[0], meta_for("X"), name="z")
    ps = prepare(store, fcfg).streams[stream_id("X", DAY_S)]
    assert ps.X[30, 5] == 0 and ps.X[30, 4] == 0 and ps.X[31, 5] == 1
    assert abs(ps.X[31, 4]) < 1e-9  # constant volume => log(V / EWMA) == 0 (the zero bar is not averaged in)


def test_relative_volume_survives_underflow_of_both_ewma_sums(fcfg, tmp_path):
    cfg = replace(fcfg, volume_halflife_bars=2.)
    n = 2500
    ct = 1_600_000_000 * 10**9 + (np.arange(n, dtype=np.int64) + 1) * NS_DAY
    v = np.zeros(n)
    v[[0,-2,-1]] = [100., 100., 50.]
    bars = mk_bars(100*np.exp(.001*np.sin(np.arange(n))), ct, volume=v)
    bars = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=False, build_cutoff_ns=None)[0]
    store = Store.build(bars, meta_for("X"), name="sparse")
    sid = stream_id("X", DAY_S)
    expected = prepare(store, cfg).streams[sid].X
    assert expected[-2, 4] == pytest.approx(0., abs=1e-10)
    assert expected[-1, 4] == pytest.approx(np.log(.5))
    assert np.all(expected[-2:, 5] == 1) and not expected[:-2, 5].any()
    online = FeatureState.from_store(store, cfg, block_rows=37)
    np.testing.assert_array_equal(online.snapshot().streams[sid].X[-2:], expected[-2:])
    prefix = Store.build(bars.iloc[:-2], meta_for("X"), name="sparse")
    state = FeatureState.from_store(prefix, cfg)
    state.save(tmp_path / "state")
    state = FeatureState.load(tmp_path / "state")
    for j in (-2, -1):
        state.append(Store.build(bars.iloc[[j]], meta_for("X"), name="sparse"))
    np.testing.assert_array_equal(state.snapshot().streams[sid].X[-2:], expected[-2:])


def test_features_clipped(fcfg):
    n = 60
    ct = 1_600_000_000 * 10**9 + (np.arange(n, dtype=np.int64) + 1) * NS_DAY
    c = np.full(n, 100.0) * np.exp(np.cumsum(np.where(np.arange(n) == 40, 1.5, 0.001)))
    store = Store.build(validate_bars(mk_bars(c, ct, volume=np.full(n, 10.0)), ohlc_tol=1e-6, allow_close_only=False,
                                      build_cutoff_ns=None)[0], meta_for("X"), name="c")
    ps = prepare(store, fcfg).streams[stream_id("X", DAY_S)]
    assert ps.X[40, 0] == fcfg.clip_ret  # a 150% log jump after calm bars is clipped
    assert np.abs(ps.X[:, 8]).max() <= fcfg.clip_vr + 1e-6


def test_gap_obs_with_dst_weekend(fcfg):
    """US close 16:00 ET -> 21:00Z/20:00Z; gap_obs = log(dt / bar_seconds): 0 for 24 h, log(3) weekend, log(71/24) across DST."""
    days = []
    d = datetime(2024, 2, 19)
    while d < datetime(2024, 3, 29):
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    ct = np.array(
        [((datetime(x.year, x.month, x.day, 16, 0, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
           - datetime(1970, 1, 1, tzinfo=timezone.utc)) // timedelta(microseconds=1)) * 1000 for x in days],
        dtype=np.int64,
    )
    n = len(ct)
    rng = np.random.default_rng(1)
    c = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(n)))
    df = mk_bars(c, ct, available_lag_ns=15 * 60 * 10**9)
    df["bar_open"] = ct - int(6.5 * 3600 * 1e9)
    store = Store.build(validate_bars(df, ohlc_tol=1e-6, allow_close_only=False, build_cutoff_ns=None)[0],
                        meta_for("X"), name="dst")
    ps = prepare(store, fcfg).streams[stream_id("X", DAY_S)]
    gaps_h = np.diff(ct) / 3.6e12
    dst_idx = int(np.flatnonzero(np.isclose(gaps_h, 71.0))[0]) + 1
    assert ps.obs[dst_idx] and ps.obs[dst_idx + 1]
    assert abs(ps.X[dst_idx, 7] - math.log(71 / 24)) < 1e-6
    normal_weekend = int(np.flatnonzero(np.isclose(gaps_h, 72.0))[-1]) + 1
    assert abs(ps.X[normal_weekend, 7] - math.log(3.0)) < 1e-6
    assert abs(ps.X[dst_idx + 1, 7]) < 1e-6 and ps.X[dst_idx, 7] != ps.X[normal_weekend, 7]
    # available_at = close + 15 min (US vendor delay) is carried through
    assert ((ps.available - ps.close_time) == 15 * 60 * 10**9).all()


def test_very_long_gap_preserves_batch_streaming_and_visible_age(fcfg):
    start, end = -8_000_000_000_000_000_000, 8_000_000_000_000_000_000
    ct = np.r_[start + np.arange(40) * NS_DAY, end, end + NS_DAY].astype(np.int64)
    bars = mk_bars(np.linspace(100.0, 120.0, ct.size), ct)
    accepted, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=False, build_cutoff_ns=None)
    sid = stream_id("X", DAY_S)
    store = Store.build(accepted, meta_for("X"), name="gap")
    packed = prepare(store, fcfg).streams[sid]
    streamed = FeatureState.from_store(store, fcfg).snapshot().streams[sid]
    expected = math.log((end - int(ct[39])) / NS_DAY)
    assert packed.X[40, 7] == pytest.approx(expected)
    np.testing.assert_array_equal(packed.X, streamed.X)
    age = query_scalars(packed, 39, end)[0]
    assert age == pytest.approx(math.log1p((end - int(ct[39])) / NS_DAY))
    assert _gap_slack_ns(ct, 40, 1, NS_DAY) == end - int(ct[39]) - NS_DAY
    rv, coverage = realised_variance(ct, ct, store.data(sid))
    assert math.isnan(rv[40]) and coverage[40] == 0.0 and coverage[41] == 1.0


def test_query_scalars_formula_and_guards(fcfg):
    n = 80
    ct = 1_600_000_000 * 10**9 + (np.arange(n, dtype=np.int64) + 1) * int(HOUR_S * 1e9)
    rng = np.random.default_rng(6)
    c = 100 * np.exp(np.cumsum(0.002 * rng.standard_normal(n)))
    lag = 90 * 60 * 10**9  # available 1.5 bars after close
    store = Store.build(validate_bars(mk_bars(c, ct, bar_seconds=HOUR_S, available_lag_ns=lag, volume=np.full(n, 5.0)),
                                      ohlc_tol=1e-6, allow_close_only=False, build_cutoff_ns=None)[0],
                        meta_for("X"), name="q")
    ps = prepare(store, fcfg).streams[stream_id("X", HOUR_S)]
    k = 50
    asof = int(ps.available[k]) + 3 * 3600 * 10**9
    q = query_scalars(ps, k, asof)
    assert q.shape == (S_QUERY,) and q.dtype == np.float32
    age = math.log1p((asof - ps.close_time[k]) / 1e9 / HOUR_S)
    exp = [age, 1.5, math.log(HOUR_S) / 16.0, math.log(float(ps.vol[k]) * math.sqrt(YEAR_SECONDS / HOUR_S)), 0.0]
    np.testing.assert_allclose(q, exp, rtol=1e-6, atol=1e-6)
    assert abs(q[1] - 1.5) < 1e-6  # avail_lag in bars
    with pytest.raises(ValueError):
        query_scalars(ps, k, int(ps.available[k]) - 1)  # bar not yet available => look-ahead
    with pytest.raises(IndexError):
        query_scalars(ps, n, asof)
    # age grows with the as-of, avail_lag does not
    q2 = query_scalars(ps, k, asof + 10 * 3600 * 10**9)
    assert q2[0] > q[0] and q2[1] == q[1]


def test_feature_config_hash_and_from_config(fcfg):
    assert fcfg.vol_halflife_bars == 20.0 and fcfg.clip_vr == 3.0
    assert fcfg.hash() == FeatureConfig.from_config(C.load_config()).hash()
    assert replace(fcfg, clip_ret=9.0).hash() != fcfg.hash()
    assert FeatureConfig.from_config(C.load_config(overrides=["feature.vol_warmup_bars=5"])).hash() != fcfg.hash()
    _, prep = prep_from(*make_synthetic_bars("null", 1, 30, DAY_S, 1), fcfg)
    assert prep.feature_hash == fcfg.hash() and len(prep.data_version) == 64


def test_prepare_performance_budget(fcfg):
    """70 x 4500 daily bars and 16 x 50k hourly bars: a few seconds at most (measured values go to the development log)."""
    bars, inst = make_synthetic_bars("null", 70, 4500, DAY_S, 1)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=False, build_cutoff_ns=None)
    store = Store.build(bars, MetaTable.from_dict(inst), name="p")
    t0 = time.perf_counter()
    prepare(store, fcfg)
    t_daily = time.perf_counter() - t0
    bars, inst = make_synthetic_bars("null", 16, 50_000, HOUR_S, 1)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=False, build_cutoff_ns=None)
    store = Store.build(bars, MetaTable.from_dict(inst), name="p2")
    t0 = time.perf_counter()
    prepare(store, fcfg)
    t_hourly = time.perf_counter() - t0
    print(f"\nprepare 70x4500: {t_daily:.3f}s   16x50k: {t_hourly:.3f}s")
    assert t_daily < 5.0 and t_hourly < 10.0

def test_ohlc_ratio_extremes_do_not_corrupt_the_volatility_state(fcfg):
    from rmf.features import gk_bar_variance, yz_bar_variance
    from rmf.state import FeatureState

    low, high = 1e-300, 1e300
    o = np.array([low, high, high, low])
    c = np.array([low, high, low, low])
    h, l = np.maximum(o, c), np.minimum(o, c)
    present = np.ones(c.size, dtype=bool)
    k = .34
    distance = math.log(high) - math.log(low)
    yz, fallback = yz_bar_variance(o, h, l, c, present, k)
    np.testing.assert_allclose(yz[1:], [distance**2, k * distance**2, 0.], rtol=1e-14)
    assert not fallback.any()
    expected_gk = (0.5 - (2 * math.log(2) - 1)) * distance**2
    np.testing.assert_allclose(gk_bar_variance(o, h, l, c, present), [0., 0., expected_gk, 0.], rtol=1e-14)

    sid = stream_id("EXTREME:USD", HOUR_S)
    ns = int(HOUR_S * 1e9)
    ct = np.arange(1, c.size + 1, dtype=np.int64) * ns
    frame = pd.DataFrame({"instrument_id": "EXTREME:USD", "bar_seconds": HOUR_S,
                          "bar_open": ct - ns, "bar_close": ct, "available_at": ct,
                          "open": o, "high": h, "low": l, "close": c, "volume": 1.})
    cfg = replace(fcfg, vol_estimator="yang_zhang", k_yz=k, vol_warmup_bars=1, extra_scale_features=True)
    bars, _ = validate_bars(frame, ohlc_tol=1e-6, allow_close_only=False, build_cutoff_ns=None)
    store = Store.build(bars, meta_for("EXTREME:USD"), name="extreme-prices")
    prepared = prepare(store, cfg)
    p = prepared.streams[sid]
    assert p.obs[2:].all() and np.isfinite(p.vol[2:]).all()
    assert 0. < p.X[2, 1] < cfg.clip_range
    assert -cfg.clip_body < p.X[2, 2] < 0.
    streamed = FeatureState.from_store(store, cfg, block_rows=1).snapshot().streams[sid]
    np.testing.assert_array_equal(streamed.vol, p.vol)
    np.testing.assert_array_equal(streamed.X, p.X)
