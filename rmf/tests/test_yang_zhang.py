"""Yang-Zhang volatility and the extra scale features (``feature.vol_estimator="yang_zhang"``,
``feature.extra_scale_features``): the feature contract, a plain-python reference, hand-computed bar variances, the
close-to-close fallback, causality and scale freedom.  Kept behaviour of both release models (every release profile uses
them); moved here unchanged from ``test_family_d.py`` (purge plan phase 2).  Synthetic data, CPU."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from conftest import DAY_S
from rmf import config as C
from rmf.features import (EXTRA_FEATURE_NAMES, F, F_ALL, FEATURE_NAMES, FEATURE_NAMES_ALL, GK_COEF, FeatureConfig,
                          _vol_from_bar_var, gk_bar_variance, yz_bar_variance)
from rmf.synthetic import make_synthetic_bars

from test_features import messy_bars, prep_from

YZ = dict(vol_estimator="yang_zhang")
YZX = dict(vol_estimator="yang_zhang", extra_scale_features=True)


def fc_with(**kw) -> FeatureConfig:
    return replace(FeatureConfig.from_config(C.load_config()), **kw)


# =====================================================================================================
# features: base contract untouched, Yang-Zhang, extra scale features
# =====================================================================================================
def test_base_contract_is_untouched_and_legacy_hashes_are_pinned():
    fc = fc_with()
    assert fc.vol_estimator == "close" and fc.extra_scale_features is False and fc.n_features == F == 9
    assert FEATURE_NAMES == ("ret", "range", "body", "gap", "relvol", "vol_present", "ohlc_present", "gap_obs", "vol_ratio")
    assert EXTRA_FEATURE_NAMES == ("vr_fast_mid", "vr_mid_slow", "gk_ratio") and F_ALL == 12
    assert FEATURE_NAMES_ALL == FEATURE_NAMES + EXTRA_FEATURE_NAMES
    # the feature hash and the config hash of a configuration that cannot differ from the pre-family-D contract are the
    # values the first campaign runs were written with (pinned: checkpoints stay resumable, model ids of B/C stay valid)
    assert fc.hash().startswith("0a445fcc8faed394")
    assert C.config_hash(C.load_config(overrides=["label.span_slack_seconds=0"])).startswith("5c2e19fc04d9")
    # irrelevant knobs do not enter the hash; relevant ones do
    assert replace(fc, k_yz=0.5).hash() == fc.hash()
    assert replace(fc, vol_estimator="yang_zhang").hash() != fc.hash()
    assert replace(fc, extra_scale_features=True).hash() != fc.hash()
    assert replace(fc, vol_estimator="yang_zhang", k_yz=0.5).hash() != replace(fc, vol_estimator="yang_zhang").hash()
    base = C.load_config(overrides=["label.span_slack_seconds=0"])
    same = C.load_config(overrides=["label.span_slack_seconds=0", "feature.vol_estimator=\"close\"", "net.sigma_term_clip=1.0"])
    assert C.config_hash(base) == C.config_hash(same)
    assert C.config_hash(C.load_config(overrides=["label.span_slack_seconds=0", "feature.vol_estimator=\"yang_zhang\""])) \
        != C.config_hash(base)
    with pytest.raises(ValueError):
        fc_with(vol_estimator="parkinson")
    with pytest.raises(ValueError):
        fc_with(k_yz=1.5)


def naive_yz(ct, o, h, l, c, bar_s, cfg: FeatureConfig):
    """Plain-python reference implementation (Adam-style bias-corrected EWMAs, per-bar loops)."""
    K = len(c)
    nan = float("nan")
    lg = math.log
    pres = [not (math.isnan(o[k]) or math.isnan(h[k]) or math.isnan(l[k])) for k in range(K)]
    bar = [nan] * K
    fb = [False] * K
    gk = [0.0] * K
    for k in range(K):
        if pres[k]:
            cc, hl = lg(c[k] / o[k]), lg(h[k] / l[k])
            gk[k] = max(0.5 * hl * hl - (2 * lg(2.0) - 1.0) * cc * cc, 0.0)
        if k == 0:
            continue
        if pres[k]:
            ov, cc = lg(o[k] / c[k - 1]), lg(c[k] / o[k])
            u, dn = lg(h[k] / o[k]), lg(l[k] / o[k])
            rs = u * (u - cc) + dn * (dn - cc)
            bar[k] = ov * ov + cfg.k_yz * cc * cc + (1.0 - cfg.k_yz) * rs
        else:
            bar[k] = (lg(c[k]) - lg(c[k - 1])) ** 2
            fb[k] = True

    def vols(hl):
        a = 1.0 - 0.5 ** (1.0 / hl)
        m, n, out = 0.0, 0, [nan]
        for k in range(1, K):
            m = (1 - a) * m + a * bar[k]
            n += 1
            out.append(max(math.sqrt(m / (1 - (1 - a) ** n)), cfg.vol_floor))
        return out

    vol, vf, vs = vols(cfg.vol_halflife_bars), vols(cfg.vol_fast_halflife), vols(cfg.vol_slow_halflife)
    clip = lambda x, lim: max(-lim, min(lim, x))  # noqa: E731
    X = np.zeros((K, F_ALL))
    obs = np.zeros(K, dtype=bool)
    for k in range(1, K):
        if k - 1 < cfg.vol_warmup_bars:
            continue
        obs[k] = True
        prev = vol[k - 1]
        X[k, 0] = clip((lg(c[k]) - lg(c[k - 1])) / prev, cfg.clip_ret)
        if pres[k]:
            X[k, 1] = clip(lg(h[k] / l[k]) / prev, cfg.clip_range)
            X[k, 2] = clip(lg(c[k] / o[k]) / prev, cfg.clip_body)
            X[k, 3] = clip(lg(o[k] / c[k - 1]) / prev, cfg.clip_gap)
        X[k, 8] = clip(lg(vf[k - 1] / vs[k - 1]), cfg.clip_vr)
        X[k, 9] = clip(2.0 * (lg(vf[k]) - lg(vol[k])), cfg.clip_vr)
        X[k, 10] = clip(2.0 * (lg(vol[k]) - lg(vs[k])), cfg.clip_vr)
        if pres[k]:
            X[k, 11] = clip(lg(max(gk[k], cfg.vol_floor ** 2) / vol[k] ** 2), cfg.clip_vr)
    v = np.array(vol)
    v[: cfg.vol_warmup_bars] = np.nan
    return {"X": X, "obs": obs, "vol": v, "fallback": np.array(fb), "scale_state": np.where(obs, X[:, 9], 0.0)}


def test_yang_zhang_streams_match_the_plain_python_reference():
    bars, inst = messy_bars(7, 420)                 # gaps, close-only bars, missing/zero volume
    fcfg = fc_with(**YZX)
    store, prep = prep_from(bars, inst, fcfg)
    assert fcfg.n_features == 12
    saw_fallback = False
    for sid in store.streams:
        sd = store.data(sid)
        ref = naive_yz(sd.close_time, sd.ohlcv[:, 0], sd.ohlcv[:, 1], sd.ohlcv[:, 2], sd.ohlcv[:, 3], DAY_S, fcfg)
        ps = prep.streams[sid]
        assert ps.X.shape == (sd.n_rows, 12) and ps.X.dtype == np.float32
        assert np.array_equal(ps.obs, ref["obs"])
        np.testing.assert_allclose(ps.vol, ref["vol"], rtol=3e-6, equal_nan=True)
        cols = [0, 1, 2, 3, 8, 9, 10, 11]
        np.testing.assert_allclose(ps.X[:, cols], ref["X"][:, cols], rtol=2e-5, atol=2e-6)
        assert np.array_equal(ps.vol_fallback, ref["fallback"])
        np.testing.assert_allclose(ps.scale_state, ref["scale_state"], rtol=2e-5, atol=2e-6)
        saw_fallback |= bool(ps.vol_fallback.any())
        # f9 is the stored scale state; f11 is exactly 0 where there is no OHLC; clipped to feature.clip_vr
        o = ps.obs
        np.testing.assert_array_equal(ps.X[o, 9], ps.scale_state[o])
        assert (ps.X[o & ~ps.ohlc_present, 11] == 0).all()
        assert np.abs(ps.X[:, 8:]).max() <= fcfg.clip_vr + 1e-6
        assert (ps.X[~o] == 0).all() and (ps.scale_state[~o] == 0).all()
    assert saw_fallback                                # the messy stream really exercises the fallback


def test_extra_features_only_append_and_scale_state_exists_without_them():
    bars, inst = messy_bars(3, 300)
    _, p9 = prep_from(bars, inst, fc_with(**YZ))
    _, p12 = prep_from(bars, inst, fc_with(**YZX))
    _, c9 = prep_from(bars, inst, fc_with())
    for sid, ps in p9.streams.items():
        assert ps.X.shape[1] == 9 and p12.streams[sid].X.shape[1] == 12 and p9.n_features == 9 and p12.n_features == 12
        assert ps.X.tobytes() == np.ascontiguousarray(p12.streams[sid].X[:, :9]).tobytes()
        assert ps.vol.tobytes() == p12.streams[sid].vol.tobytes()
        # the 5/20 log-variance ratio is always available to the sampler, whatever the feature width
        assert ps.scale_state.tobytes() == p12.streams[sid].scale_state.tobytes()
        assert np.abs(ps.scale_state).max() > 0 and c9.streams[sid].scale_state.shape == ps.scale_state.shape
        assert c9.streams[sid].X.shape[1] == 9 and not c9.streams[sid].vol_fallback.any()
    # the close estimator (default) has no separate protocol standardiser; Yang-Zhang carries the close-to-close one
    assert all(ps.vol_ref is None for ps in c9.streams.values())
    for sid, ps in p9.streams.items():
        np.testing.assert_array_equal(ps.vol_ref, c9.streams[sid].vol)
        assert not np.array_equal(ps.vol, ps.vol_ref)


def test_yang_zhang_bar_variance_hand_computed():
    k = 0.34
    o = np.array([100.0, 100.0, 103.0, 99.0, 98.0])
    h = np.array([101.0, 102.0, 104.0, 100.0, 98.0])
    l = np.array([99.0, 99.0, 100.5, 96.5, 98.0])
    c = np.array([100.0, 101.0, 101.0, 97.0, 98.0])
    pres = np.array([True, True, True, True, False])
    bv, fb = yz_bar_variance(o, h, l, c, pres, k)
    assert np.isnan(bv[0]) and not fb[0]
    lg = math.log
    # bar 1: open == previous close -> no overnight term
    u, dn, cc = lg(102 / 100), lg(99 / 100), lg(101 / 100)
    assert bv[1] == pytest.approx(k * cc * cc + (1 - k) * (u * (u - cc) + dn * (dn - cc)), rel=1e-12)
    # bar 2: gap up from 101 to 103
    ov, u, dn, cc = lg(103 / 101), lg(104 / 103), lg(100.5 / 103), lg(101 / 103)
    assert bv[2] == pytest.approx(ov * ov + k * cc * cc + (1 - k) * (u * (u - cc) + dn * (dn - cc)), rel=1e-12)
    # bar 3: gap down from 101 to 99
    ov, u, dn, cc = lg(99 / 101), lg(100 / 99), lg(96.5 / 99), lg(97 / 99)
    assert bv[3] == pytest.approx(ov * ov + k * cc * cc + (1 - k) * (u * (u - cc) + dn * (dn - cc)), rel=1e-12)
    # bar 4: no OHLC -> close-to-close r^2 of that bar, flagged
    assert fb[4] and not fb[1:4].any()
    assert bv[4] == pytest.approx(lg(98 / 97) ** 2, rel=1e-12)
    # a symmetric bar that opens at the previous close and closes at its open: overnight 0, c = 0, rs = 2 x^2
    x = 0.01
    s_o = np.array([100.0, 100.0]); s_c = np.array([100.0, 100.0])
    s_h = np.array([100.0, 100.0 * math.exp(x)]); s_l = np.array([100.0, 100.0 * math.exp(-x)])
    bv2, _ = yz_bar_variance(s_o, s_h, s_l, s_c, np.array([True, True]), k)
    assert bv2[1] == pytest.approx((1 - k) * 2 * x * x, rel=1e-12)
    # EWMA: with half-life 1 the decay is 1/2, so the bias-corrected variance after bar 3 is (v3 + v2/2 + v1/4) / 1.75
    vol = _vol_from_bar_var(bv, 1.0, 1e-12)
    assert vol[3] == pytest.approx(math.sqrt((bv[3] + 0.5 * bv[2] + 0.25 * bv[1]) / 1.75), rel=1e-12)
    assert vol[1] == pytest.approx(math.sqrt(bv[1]), rel=1e-12) and np.isnan(vol[0])
    # Garman-Klass per bar
    gk = gk_bar_variance(o, h, l, c, pres)
    hl, cc = lg(h[2] / l[2]), lg(c[2] / o[2])
    assert gk[2] == pytest.approx(0.5 * hl * hl - GK_COEF * cc * cc, rel=1e-12) and gk[4] == 0.0


def test_missing_ohlc_falls_back_to_the_close_to_close_estimator_bit_exactly():
    bars, inst = make_synthetic_bars("null", 1, 200, DAY_S, 5)
    bars[["open", "high", "low"]] = np.nan                                  # close-only stream
    _, p_yz = prep_from(bars, inst, fc_with(**YZX))
    _, p_cl = prep_from(bars, inst, fc_with())
    a, b = p_yz.streams["SYN00@86400.0"], p_cl.streams["SYN00@86400.0"]
    assert a.vol.tobytes() == b.vol.tobytes() and np.array_equal(a.vol_ref, b.vol, equal_nan=True)
    assert a.vol_fallback[1:].all() and not a.vol_fallback[0] and not b.vol_fallback.any()
    o = a.obs
    assert (a.X[:, 11] == 0).all() and (a.X[:, 1:4] == 0).all()               # no gk ratio, no range/body/gap without OHLC
    np.testing.assert_array_equal(a.X[:, 8], b.X[:, 8])                        # f8 identical (same vols)
    # mixed stream: the fallback bars use r^2 of that bar, the others the Yang-Zhang bar variance
    bars2, inst2 = make_synthetic_bars("null", 1, 200, DAY_S, 5)
    drop = np.arange(len(bars2)) % 7 == 3
    bars2.loc[drop, ["open", "high", "low"]] = np.nan
    store, p_mix = prep_from(bars2, inst2, fc_with(**YZX))
    sd = store.data("SYN00@86400.0")
    pm = p_mix.streams["SYN00@86400.0"]
    assert np.array_equal(pm.vol_fallback[1:], ~sd.ohlc_present[1:]) and pm.vol_fallback.any()
    assert (pm.X[pm.obs & ~sd.ohlc_present, 11] == 0).all() and (pm.X[pm.obs & sd.ohlc_present, 11] != 0).any()


def _bits(ps, upto):
    return tuple(a[: upto + 1].tobytes() for a in (ps.X, ps.vol, ps.logc, ps.obs, ps.close_time, ps.available, ps.scale_state,
                                                    ps.vol_fallback, ps.vol_ref))


def test_yang_zhang_features_are_causal():
    fcfg = fc_with(**YZX)
    bars, inst = messy_bars(11, 500)
    store, prep = prep_from(bars, inst, fcfg)
    rng = np.random.default_rng(0)
    for sid in store.streams:
        sd = store.data(sid)
        t_idx = int(rng.integers(40, sd.n_rows - 40))
        t_close = int(sd.close_time[t_idx])
        inst_id = store.instrument_id(sid)
        pert = bars.copy()
        m = (pert["instrument_id"] == inst_id) & (pert["bar_close"] > t_close)
        scale = np.exp(rng.standard_normal(int(m.sum())) * 0.3)
        for col in ("open", "high", "low", "close"):
            pert.loc[m, col] = pert.loc[m, col].to_numpy() * scale
        _, prep2 = prep_from(pert, inst, fcfg)
        assert _bits(prep.streams[sid], t_idx) == _bits(prep2.streams[sid], t_idx)          # future perturbed: bit-equal
        assert prep.streams[sid].X[t_idx + 1:].tobytes() != prep2.streams[sid].X[t_idx + 1:].tobytes()   # sanity
        # prefix == truncated store
        cut = bars[~((bars["instrument_id"] == inst_id) & (bars["bar_close"] > t_close))]
        _, prep3 = prep_from(cut, inst, fcfg)
        assert prep3.streams[sid].X.shape[0] == t_idx + 1 and _bits(prep.streams[sid], t_idx) == _bits(prep3.streams[sid], t_idx)


def test_yang_zhang_features_are_scale_free_in_prices():
    fcfg = fc_with(**YZX)
    bars, inst = messy_bars(9, 350)
    _, prep = prep_from(bars, inst, fcfg)
    scaled = bars.copy()
    for col in ("open", "high", "low", "close"):
        scaled[col] = scaled[col] * 137.25
    _, prep2 = prep_from(scaled, inst, fcfg)
    for sid, ps in prep.streams.items():
        q = prep2.streams[sid]
        np.testing.assert_allclose(ps.X, q.X, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(ps.vol, q.vol, rtol=1e-5, equal_nan=True)
        np.testing.assert_allclose(ps.scale_state, q.scale_state, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(ps.vol_ref, q.vol_ref, rtol=1e-5, equal_nan=True)
        assert np.array_equal(ps.vol_fallback, q.vol_fallback)
