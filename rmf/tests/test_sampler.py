"""sampler.py: anchors, batch dictionary, as-of visibility, pair anchor rule, economic-id exclusion,
order invariance, placebo (+audit), augmentation, performance."""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from conftest import DAY_S, HOUR_S, build_world, dh_arrays, merge_synthetic
from rmf import config as C
from rmf.features import query_scalars
from rmf.labels import label, labels_batch
from rmf.sampler import (
    BATCH_KEYS, DataConfig, PanelSpec, _get_flat, _valid_frac_bucket, _get_panel_ctx, anchors, build_batch,
    eval_queries, placebo_audit, sample_queries,
)
from rmf.synthetic import T0_NS, make_synthetic_bars

NS_DAY = 86_400 * 10**9
NS_HOUR = 3_600 * 10**9
DH = [(1, 1), (1, 5), (0, 1), (0, 3)]


def test_empty_target_stream_has_no_batch_labels(make_world):
    world = make_world(n_streams=2, n_bars=40)
    ps = world.prepared.streams[world.panel.target_streams[0]]
    empty = replace(ps, logc=ps.logc[:0], close_time=ps.close_time[:0], available=ps.available[:0])
    y, valid = labels_batch(empty, np.array([0, 1]), np.array([0]), np.array([1]), world.lcfg, None)
    np.testing.assert_array_equal(y, np.zeros((2, 1), dtype=np.float32))
    assert not valid.any()


@pytest.mark.parametrize("delay,horizon", [(-1, 1), (0, 0)])
def test_prediction_batch_rejects_invalid_query_coordinates(make_world, delay, horizon):
    world = make_world(n_streams=2, n_bars=40)
    sid = world.panel.target_streams[0]
    anchor = (sid, 30, int(world.prepared.streams[sid].available[30]))
    with pytest.raises(ValueError, match="need d >= 0 and h >= 1"):
        build_batch(world.prepared, [anchor], world.panel, [delay], [horizon],
                    world.dcfg, exit_before_ns=None, with_labels=False)


@pytest.mark.parametrize("path", ["scalar", "vector", "sampler"])
def test_unreachable_query_cannot_overflow_into_a_label(make_world, path):
    world = make_world(n_streams=2, n_bars=70)
    sid = world.panel.target_streams[0]
    ps = world.prepared.streams[sid]
    items = [(sid, 45, int(ps.available[45]))]
    d = np.array([0, 1, 0], dtype=np.int64)
    h = np.array([1, np.iinfo(np.int64).max, np.iinfo(np.int64).max], dtype=np.int64)
    if path == "scalar":
        for dd, hh in zip(d[1:], h[1:], strict=True):
            _, ok, available = label(ps, np.int64(45), dd, hh, world.lcfg)
            assert not ok and available == -1
        return
    expected = ps.logc[46] - ps.logc[45]
    if path == "vector":
        y, valid = labels_batch(ps, np.array([45]), d, h, world.lcfg, None)
    else:
        batch = build_batch(world.prepared, items, world.panel, d, h, world.dcfg,
                            label_cfg=world.lcfg, exit_before_ns=None)
        y, valid = batch["y"], batch["y_valid"]
    np.testing.assert_array_equal(valid, [[True, False, False]])
    np.testing.assert_array_equal(y, np.array([[expected, 0, 0]], dtype=np.float32))


# ----------------------------------------------------------------------------- worlds / helpers
def daily_world(cfg, n_streams=6, n_bars=300, seed=1, kind="null", lag_ns=0, **kw):
    bars, inst = make_synthetic_bars(kind, n_streams, n_bars, DAY_S, seed, **kw)
    if lag_ns:
        bars["available_at"] += lag_ns
        bars["received_at"] += lag_ns
    return build_world(bars, inst, cfg, bar_seconds=DAY_S)


def mixed_world(cfg, hourly_lag_ns=0, daily_lag_ns=0, n_days=70):
    """3 daily + 3 hourly streams on one aligned grid (daily targets, hourly contexts and vice versa)."""
    d_bars, d_inst = make_synthetic_bars("leadlag", 3, n_days, DAY_S, 1, prefix="D")
    h_bars, h_inst = make_synthetic_bars("leadlag", 3, n_days * 24, HOUR_S, 2, prefix="H")
    for df, lag in ((d_bars, daily_lag_ns), (h_bars, hourly_lag_ns)):
        df["available_at"] += lag
        df["received_at"] += lag
    bars, inst = merge_synthetic([(d_bars, d_inst), (h_bars, h_inst)])
    return build_world(bars, inst, cfg, bar_seconds=DAY_S)


def panel_for(world, bar_seconds, targets=None, contexts=None, exclude=True):
    st = world.store
    tg = targets if targets is not None else [s for s in st.streams if abs(st.bar_seconds(s) - bar_seconds) < 1e-9]
    cx = contexts if contexts is not None else st.streams
    return PanelSpec("p", list(tg), list(cx), bar_seconds, exclude)


def pick(items, n, seed=0, lo=0.2, hi=0.9):
    rng = np.random.default_rng(seed)
    a, b = int(len(items) * lo), int(len(items) * hi)
    return [items[i] for i in rng.choice(np.arange(a, b), size=n, replace=False)]


def batch(world, items, panel=None, dh=DH, **kw):
    d, h = dh_arrays(dh)
    panel = panel or world.panel
    kw.setdefault("exit_before_ns", None)
    kw.setdefault("label_cfg", world.lcfg)
    return build_batch(world.prepared, items, panel, d, h, kw.pop("dcfg", world.dcfg), **kw)


def assert_batch_equal(a, b, keys=None, skip=()):
    for key in keys or BATCH_KEYS:
        if key in skip:
            continue
        if key == "meta":
            continue
        if key == "target_sid":
            assert a[key] == b[key], key
        else:
            assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape, key
            assert a[key].tobytes() == b[key].tobytes(), key


def naive_pair(world, tsid, k, asof, ctx_sid, Lp, anchor_k=None):
    """Literal anchor rule: sum standardized returns of ctx bars with close in (a_{i-1}, a_i] and available <= asof."""
    pt, pc = world.prepared.streams[tsid], world.prepared.streams[ctx_sid]
    ak = k if anchor_k is None else anchor_k
    z = np.zeros(Lp)
    o = np.zeros(Lp, dtype=bool)
    for i in range(Lp):
        lo_i, hi_i = ak - Lp + i, ak - Lp + i + 1
        if lo_i < 0:
            continue
        lo, hi = pt.close_time[lo_i], pt.close_time[hi_i]
        s, n = 0.0, 0
        for m in range(len(pc.close_time)):
            if pc.available[m] <= asof and lo < pc.close_time[m] <= hi and pc.obs[m]:
                s += float(pc.X[m, 0])
                n += 1
        if n:
            z[i], o[i] = s, True
    return z, o


# ----------------------------------------------------------------------------- anchors / queries
def test_anchors_are_target_bar_availability_times_inside_window(cfg_small):
    lag = 15 * 60 * 10**9
    w = daily_world(cfg_small, 4, 200, lag_ns=lag)
    sids = w.store.streams
    panel = panel_for(w, DAY_S)
    start = int(w.prepared.streams[sids[0]].available[60])
    end = int(w.prepared.streams[sids[0]].available[120])
    its = anchors(w.prepared, panel, start, end)
    expect = set()
    for sid in sids:
        ps = w.prepared.streams[sid]
        for k in range(len(ps.close_time)):
            if ps.obs[k] and start <= ps.available[k] < end:
                expect.add((sid, k, int(ps.available[k])))
    assert set(its) == expect and len(its) == len(expect)
    assert all(a == w.prepared.streams[s].available[k] for s, k, a in its)  # target-centric decision clock
    assert all(a != w.prepared.streams[s].close_time[k] for s, k, a in its)  # not the close time
    assert its == sorted(its, key=lambda t: (t[2], t[0]))
    # [start, end): start inclusive, end exclusive
    assert any(a == start for _, _, a in its) and not any(a == end for _, _, a in its)
    # warm-up bars never anchor
    all_its = anchors(w.prepared, panel, 0, 2**62)
    assert min(k for _, k, _ in all_its) == w.fcfg.vol_warmup_bars + 1
    # stride
    strided = anchors(w.prepared, panel, start, end, stride=3)
    for sid in sids:
        full = [t for t in its if t[0] == sid]
        sub = [t for t in strided if t[0] == sid]
        assert sub == full[::3]
    with pytest.raises(ValueError):
        anchors(w.prepared, panel, start, end, stride=0)
    with pytest.raises(ValueError):
        anchors(w.prepared, PanelSpec("p", sids, sids, 3600.0), start, end)  # wrong bar_seconds
    with pytest.raises(ValueError):
        anchors(w.prepared, PanelSpec("p", ["nope@86400.0"], sids, DAY_S), start, end)


def test_eval_and_sample_queries(cfg_small):
    dcfg = DataConfig.from_config(cfg_small)
    d, h = eval_queries(dcfg)
    assert d.dtype == h.dtype == np.int64
    assert list(zip(d.tolist(), h.tolist())) == [(1, 1), (1, 5), (1, 21), (0, 1), (0, 5), (0, 21)]
    rng = np.random.default_rng(0)
    d, h = sample_queries(dcfg, rng)
    assert len(d) == len(h) == len(dcfg.delays) * dcfg.horizons_per_step
    assert d.tolist() == [0] * 6 + [1] * 6
    assert h.min() >= dcfg.horizon_min and h.max() <= dcfg.horizon_max
    # log-uniform: mass on short horizons is larger than on long ones
    hs = np.concatenate([sample_queries(dcfg, np.random.default_rng(s))[1] for s in range(300)])
    assert (hs <= 4).mean() > (hs >= 17).mean() * 2
    assert (hs == dcfg.horizon_min).any() and (hs == dcfg.horizon_max).any()
    d1, h1 = sample_queries(dcfg, np.random.default_rng(7))
    d2, h2 = sample_queries(dcfg, np.random.default_rng(7))
    assert (h1 == h2).all()


def test_data_config_from_config_types(cfg_small):
    dc = DataConfig.from_config(cfg_small)
    assert dc.lookback == 16 and dc.pair_window == 32 and dc.placebo_shift_min_bars == 20
    assert isinstance(dc.delays, tuple) and isinstance(dc.eval_dh, tuple) and isinstance(dc.placebo_match_keys, tuple)
    with pytest.raises(Exception):
        dc.lookback = 3  # frozen


# ----------------------------------------------------------------------------- batch structure
def test_batch_keys_shapes_dtypes_and_finiteness(cfg_small):
    w = daily_world(cfg_small, 6, 300)
    items = pick(anchors(w.prepared, w.panel, 0, 2**62), 10)
    b = batch(w, items)
    assert set(b) == set(BATCH_KEYS) and len(b) == len(BATCH_KEYS)
    B, Q, Nc = 10, len(DH), 6
    L, Lc, Lp, F, S, NC = 16, 16, 32, 9, 5, 5
    shapes = {
        "tgt_x": (B, L, F), "tgt_mask": (B, L), "tgt_q": (B, S), "tgt_cat": (B, NC),
        "ctx_x": (B, Nc, Lc, F), "ctx_mask": (B, Nc, Lc), "ctx_valid": (B, Nc), "ctx_q": (B, Nc, S),
        "ctx_cat": (B, Nc, NC), "ctx_dt": (B, Nc), "ctx_bar": (B, Nc), "pair_z": (B, Nc, Lp), "pair_obs": (B, Nc, Lp),
        "tgt_pair_z": (B, Lp), "tgt_pair_obs": (B, Lp), "queries": (B, Q, 2), "y": (B, Q), "y_valid": (B, Q),
        "scale": (B, Q), "econ_excl": (B, Nc), "n_pooled": (B,), "asof": (B,), "placebo_asof": (B,),
        "ctx_scale_state": (B, Nc), "tgt_scale_state": (B,),
    }
    dtypes = {
        "tgt_x": np.float32, "tgt_mask": bool, "tgt_q": np.float32, "tgt_cat": np.int64, "ctx_x": np.float32,
        "ctx_mask": bool, "ctx_valid": bool, "ctx_q": np.float32, "ctx_cat": np.int64, "ctx_dt": np.float32,
        "ctx_bar": np.float32, "pair_z": np.float32, "pair_obs": bool, "tgt_pair_z": np.float32, "tgt_pair_obs": bool,
        "queries": np.float32, "y": np.float32, "y_valid": bool, "scale": np.float32, "econ_excl": bool,
        "n_pooled": np.int32, "asof": np.int64, "placebo_asof": np.int64,
        "ctx_scale_state": np.float32, "tgt_scale_state": np.float32,
    }
    for key, shp in shapes.items():
        assert b[key].shape == shp, key
        assert b[key].dtype == dtypes[key], key
        if b[key].dtype.kind == "f":
            assert np.isfinite(b[key]).all(), key  # nothing the trainer multiplies by a mask may be NaN
    assert b["target_sid"] == [t[0] for t in items] and isinstance(b["target_sid"], list)
    assert b["meta"]["selection_method"] == "full"
    assert (b["placebo_asof"] == -1).all()
    assert (b["n_pooled"] == b["ctx_valid"].sum(1)).all()
    assert np.array_equal(b["asof"], [t[2] for t in items])
    assert (b["queries"][0, :, 0] == [d for d, _ in DH]).all() and (b["queries"][0, :, 1] == [h for _, h in DH]).all()
    # an invalid context slot is fully blank
    inv = ~b["ctx_valid"]
    assert not b["ctx_mask"][inv].any() and not b["pair_obs"][inv].any()
    assert (b["ctx_x"][inv] == 0).all() and (b["pair_z"][inv] == 0).all() and (b["ctx_q"][inv] == 0).all()
    assert (b["ctx_cat"][inv] == 0).all() and (b["ctx_dt"][inv] == 0).all()
    # the target's own slot is always excluded
    sidx = {s: i for i, s in enumerate(sorted(w.panel.context_streams))}
    for i, (sid, _, _) in enumerate(items):
        assert b["econ_excl"][i, sidx[sid]] and not b["ctx_valid"][i, sidx[sid]]


def test_target_block_labels_scale_and_partial_windows(cfg_small):
    w = daily_world(cfg_small, 3, 120)
    sid = w.panel.target_streams[0]
    ps = w.prepared.streams[sid]
    first = w.fcfg.vol_warmup_bars + 1  # first observable bar
    items = [(sid, first + 1, int(ps.available[first + 1])), (sid, 60, int(ps.available[60])), (sid, 118, int(ps.available[118]))]
    b = batch(w, items)
    # partially filled window near the start
    assert b["tgt_mask"][0].tolist() == [False] * (16 - 2) + [True, True]
    assert (b["tgt_x"][0, :14] == 0).all()
    assert np.array_equal(b["tgt_x"][0, 14:], ps.X[first : first + 2])
    assert abs(b["tgt_q"][0, 4] - 2 / 16) < 1e-7
    # full window
    assert b["tgt_mask"][1].all() and np.array_equal(b["tgt_x"][1], ps.X[45:61])
    np.testing.assert_allclose(b["tgt_q"][1, :4], query_scalars(ps, 60, items[1][2])[:4], rtol=1e-6)
    assert b["tgt_q"][1, 4] == 1.0
    # labels / scale
    d, h = dh_arrays(DH)
    y, v = labels_batch(ps, np.array([first + 1, 60, 118]), d, h, w.lcfg, None)
    assert np.array_equal(b["y"], y) and np.array_equal(b["y_valid"], v)
    np.testing.assert_allclose(b["scale"][1], ps.vol[60] * np.sqrt(h), rtol=1e-6)
    assert not b["y_valid"][2].all() and b["y_valid"][2, 2]  # near the end: long horizons unavailable
    assert (b["y"][~b["y_valid"]] == 0).all()
    # without labels
    b2 = batch(w, items, with_labels=False)
    assert not b2["y_valid"].any() and (b2["y"] == 0).all()
    assert np.array_equal(b2["scale"], b["scale"]) and np.array_equal(b2["tgt_x"], b["tgt_x"])
    # purge: only labels whose exit bar is available before exit_before survive
    eb = int(ps.available[62])
    b3 = batch(w, items, exit_before_ns=eb)
    # exits are bars 62, 66, 61, 63: only bar 61 became available strictly before bar 62 did
    assert b3["y_valid"][1].tolist() == [False, False, True, False]


# ----------------------------------------------------------------------------- context windows
@pytest.mark.parametrize("hourly_lag_ns", [0, 5 * NS_HOUR])
@pytest.mark.parametrize("target_bar", [DAY_S, HOUR_S])
def test_context_windows_are_last_visible_bars_via_store_view(cfg_small, hourly_lag_ns, target_bar):
    w = mixed_world(cfg_small, hourly_lag_ns=hourly_lag_ns, daily_lag_ns=15 * 60 * 10**9)
    panel = panel_for(w, target_bar)
    items = pick(anchors(w.prepared, panel, 0, 2**62), 10, seed=3)
    b = batch(w, items, panel)
    ctx = sorted(panel.context_streams)
    Lc, min_obs = w.dcfg.context_lookback, w.dcfg.min_observed
    n_valid = 0
    for i, (tsid, k, asof) in enumerate(items):
        view = w.store.view(asof)
        for j, sid in enumerate(ctx):
            ps = w.prepared.streams[sid]
            win = view.window(sid, Lc)
            assert (win.available[win.mask] <= asof).all()  # late-available bars never appear
            idx = np.searchsorted(ps.close_time, win.close_time[win.mask])
            exp_obs = np.zeros(Lc, dtype=bool)
            exp_obs[Lc - len(idx):] = ps.obs[idx]
            exp_valid = bool(exp_obs.sum() >= min_obs and sid != tsid)
            assert bool(b["ctx_valid"][i, j]) == exp_valid, (tsid, sid)
            if not exp_valid:
                continue
            n_valid += 1
            exp_x = np.zeros((Lc, 9), dtype=np.float32)
            exp_x[Lc - len(idx):] = ps.X[idx]
            exp_x *= exp_obs[:, None]
            assert np.array_equal(b["ctx_x"][i, j], exp_x)
            assert np.array_equal(b["ctx_mask"][i, j], exp_obs)
            kl = len(ps.close_time[ps.available <= asof]) - 1
            q = query_scalars(ps, kl, asof).copy()
            q[4] = exp_obs.sum() / Lc
            np.testing.assert_allclose(b["ctx_q"][i, j], q, rtol=1e-5, atol=1e-6)
            dt = np.log1p((asof - ps.close_time[kl]) / 1e9 / target_bar)
            assert abs(b["ctx_dt"][i, j] - dt) < 1e-5
            assert abs(b["ctx_bar"][i, j] - np.log(ps.bar_seconds / target_bar)) < 1e-6
            inst = w.store.instrument_id(sid)
            assert np.array_equal(b["ctx_cat"][i, j], w.meta.category_codes(inst, asof))
            if hourly_lag_ns and ps.bar_seconds == HOUR_S:
                assert ps.close_time[kl] <= asof - hourly_lag_ns  # availability, not close, decides visibility
    assert n_valid > 20


def test_k_must_be_the_last_visible_bar(cfg_small):
    w = daily_world(cfg_small, 3, 120, lag_ns=15 * 60 * 10**9)
    sid = w.panel.target_streams[0]
    ps = w.prepared.streams[sid]
    ok = (sid, 50, int(ps.available[50]))
    batch(w, [ok])
    later_same_bar = (sid, 50, int(ps.available[50]) + 3600 * 10**9)  # still before bar 51 is available
    b = batch(w, [later_same_bar])
    assert b["asof"][0] == later_same_bar[2]
    for bad in [
        (sid, 49, int(ps.available[50])),  # stale index
        (sid, 51, int(ps.available[50])),  # bar 51 not yet available (look-ahead)
        (sid, 50, int(ps.available[51])),  # bar 51 is available at that asof
        (sid, 50, int(ps.available[50]) - 1),
    ]:
        with pytest.raises(ValueError):
            batch(w, [bad])
    with pytest.raises(ValueError):
        batch(w, [("ghost@86400.0", 50, 0)])
    with pytest.raises(ValueError):
        batch(w, [ok], panel=PanelSpec("p", ["SYN01@86400.0"], w.panel.context_streams, DAY_S))  # not a panel target
    with pytest.raises(ValueError):
        batch(w, [ok], label_cfg=None)
    with pytest.raises(ValueError):
        batch(w, [ok], augment=True)  # rng missing
    with pytest.raises(ValueError):
        batch(w, [])


# ----------------------------------------------------------------------------- pair anchor rule
@pytest.mark.parametrize("target_bar,hourly_lag_ns", [(DAY_S, 0), (DAY_S, 5 * NS_HOUR), (HOUR_S, 0), (HOUR_S, 5 * NS_HOUR)])
def test_pair_alignment_matches_naive_anchor_rule(cfg_small, target_bar, hourly_lag_ns):
    w = mixed_world(cfg_small, hourly_lag_ns=hourly_lag_ns, daily_lag_ns=15 * 60 * 10**9)
    panel = panel_for(w, target_bar)
    its = pick(anchors(w.prepared, panel, 0, 2**62), 8, seed=11)
    b = batch(w, its, panel)
    Lp = w.dcfg.pair_window
    ctx = sorted(panel.context_streams)
    multi = empty_inside = 0
    for i, (tsid, k, asof) in enumerate(its):
        pt = w.prepared.streams[tsid]
        # target series
        exp_tz = np.zeros(Lp, dtype=np.float32)
        exp_to = np.zeros(Lp, dtype=bool)
        for t in range(Lp):
            m = k - Lp + 1 + t
            if m >= 1 and pt.obs[m]:
                exp_tz[t], exp_to[t] = pt.X[m, 0], True
        assert np.array_equal(b["tgt_pair_obs"][i], exp_to) and np.array_equal(b["tgt_pair_z"][i], exp_tz)
        for j, sid in enumerate(ctx):
            if not b["ctx_valid"][i, j]:
                assert not b["pair_obs"][i, j].any() and (b["pair_z"][i, j] == 0).all()
                continue
            z, o = naive_pair(w, tsid, k, asof, sid, Lp)
            assert np.array_equal(b["pair_obs"][i, j], o), (tsid, sid)
            np.testing.assert_allclose(b["pair_z"][i, j], z, atol=1e-4)
            pc = w.prepared.streams[sid]
            if pc.bar_seconds < target_bar and o.any():
                multi += 1
            if pc.bar_seconds > target_bar:
                empty_inside += int(((~o) & exp_to).any()) and int(o.any())
    if target_bar == DAY_S:
        assert multi > 10  # daily anchors over hourly bars: multi-bar intervals are summed
    else:
        assert empty_inside > 5  # hourly anchors over daily bars: most intervals are empty -> masked, not carried


def test_pair_multi_bar_sum_hand_example(cfg_small):
    """Daily anchors over a 12-hour context: every interval holds two bars whose standardized returns add up."""
    from conftest import mk_bars
    n_t, n_c = 80, 160
    rng = np.random.default_rng(8)
    t_ct = T0_NS + np.arange(1, n_t + 1, dtype=np.int64) * NS_DAY
    c_ct = T0_NS + np.arange(1, n_c + 1, dtype=np.int64) * (NS_DAY // 2)
    t_bars = mk_bars(100 * np.exp(np.cumsum(0.01 * rng.standard_normal(n_t))), t_ct, iid="T")
    c_bars = mk_bars(100 * np.exp(np.cumsum(0.005 * rng.standard_normal(n_c))), c_ct, iid="C", bar_seconds=DAY_S / 2)
    bars = pd.concat([t_bars, c_bars], ignore_index=True)
    inst = {"instruments": [{"instrument_id": i, "effective_from_ns": 0} for i in ("T", "C")]}
    w = build_world(bars, inst, cfg_small, bar_seconds=DAY_S, targets=["T@86400.0"], contexts=["C@43200.0"])
    pc = w.prepared.streams["C@43200.0"]
    k = 70
    b = batch(w, [("T@86400.0", k, int(w.prepared.streams["T@86400.0"].available[k]))])
    Lp = w.dcfg.pair_window
    for i in range(Lp):
        day = k - Lp + 1 + i + 1  # anchor closes at the end of day `day`
        if day < 2:
            continue
        m_hi, m_lo = 2 * day - 1, 2 * day - 2  # ctx bars closing at day-0.5 and day
        assert b["pair_obs"][0, 0, i] == (pc.obs[m_hi] or pc.obs[m_lo])
        exp = (pc.X[m_hi, 0] if pc.obs[m_hi] else 0.0) + (pc.X[m_lo, 0] if pc.obs[m_lo] else 0.0)
        assert abs(b["pair_z"][0, 0, i] - exp) < 1e-4


def test_pair_empty_intervals_are_masked_not_carried_hand_example(cfg_small):
    """Context bars every 2 days at +12 h; target daily anchors.  Bar m closes at day 1.5+2m which belongs to the
    interval (day 2m+1, day 2m+2]: pair_obs is true on every second anchor only, with the bar's own value."""
    from conftest import mk_bars
    n_t, n_c = 120, 60
    rng = np.random.default_rng(3)
    t_ct = T0_NS + (np.arange(1, n_t + 1, dtype=np.int64)) * NS_DAY
    c_ct = T0_NS + (np.arange(n_c, dtype=np.int64) * 2 * NS_DAY + int(1.5 * NS_DAY))
    t_bars = mk_bars(100 * np.exp(np.cumsum(0.01 * rng.standard_normal(n_t))), t_ct, iid="T")
    c_bars = mk_bars(100 * np.exp(np.cumsum(0.01 * rng.standard_normal(n_c))), c_ct, iid="C", bar_seconds=2 * DAY_S)
    bars = pd.concat([t_bars, c_bars], ignore_index=True)
    inst = {"instruments": [{"instrument_id": i, "effective_from_ns": 0} for i in ("T", "C")]}
    w = build_world(bars, inst, cfg_small, bar_seconds=DAY_S, targets=["T@86400.0"], contexts=["C@172800.0"])
    pc = w.prepared.streams["C@172800.0"]
    k = 100  # anchor day index: target bar 100 closes at day 101
    asof = int(w.prepared.streams["T@86400.0"].available[k])
    b = batch(w, [("T@86400.0", k, asof)])
    Lp = w.dcfg.pair_window
    assert b["ctx_valid"][0, 0]
    day_of_anchor = np.arange(k - Lp + 1, k + 1) + 1  # anchor i closes at day (index+1)
    for i, day in enumerate(day_of_anchor):
        if day < 3:
            assert not b["pair_obs"][0, 0, i]
            continue
        if day % 2 == 0:  # interval (day-1, day] contains bar m = (day-2)/2 at day 1.5+2m = day-0.5
            m = (day - 2) // 2
            assert b["pair_obs"][0, 0, i] == bool(pc.obs[m])
            if pc.obs[m]:
                assert b["pair_z"][0, 0, i] == pc.X[m, 0]
        else:
            assert not b["pair_obs"][0, 0, i] and b["pair_z"][0, 0, i] == 0.0  # empty: no carry, no nearest
    assert b["pair_obs"][0, 0].sum() >= 10


def test_late_availability_bar_enters_pair_series_only_after_it_is_available(cfg_small):
    """Hourly target; a daily context bar closing at midnight is available 15 minutes later."""
    w = mixed_world(cfg_small, hourly_lag_ns=0, daily_lag_ns=15 * 60 * 10**9)
    panel = PanelSpec("p", [s for s in w.store.streams if s.endswith("@3600.0")], ["D00@86400.0"], HOUR_S)
    ph = w.prepared.streams["H00@3600.0"]
    midnight = np.flatnonzero((ph.close_time - T0_NS) % NS_DAY == 0)
    k = int(midnight[midnight > 24 * 30][0])  # hourly bar closing exactly at a day boundary
    asof0 = int(ph.available[k])
    asof1 = int(ph.available[k + 1])
    b0 = batch(w, [("H00@3600.0", k, asof0)], panel)
    b1 = batch(w, [("H00@3600.0", k + 1, asof1)], panel)
    Lp = w.dcfg.pair_window
    assert b0["ctx_valid"][0, 0] and b1["ctx_valid"][0, 0]
    # at asof0 the day bar that just closed is not available: the last anchor interval is empty
    assert not b0["pair_obs"][0, 0, Lp - 1]
    # one hour later it is available and sits in the interval of the anchor that closed at midnight (index Lp-2)
    assert b1["pair_obs"][0, 0, Lp - 2]
    pd_ = w.prepared.streams["D00@86400.0"]
    m = int(np.flatnonzero(pd_.close_time == ph.close_time[k])[0])
    assert b1["pair_z"][0, 0, Lp - 2] == pd_.X[m, 0]


# ----------------------------------------------------------------------------- economic id exclusion
def test_same_economic_id_is_never_context(cfg_small):
    bars, inst = make_synthetic_bars("null", 4, 200, DAY_S, 2)
    alias = bars[bars["instrument_id"] == "SYN01"].copy()
    alias["instrument_id"] = "ALIAS01"
    bars = pd.concat([bars, alias], ignore_index=True)
    recs = list(inst["instruments"]) + [dict(inst["instruments"][1], instrument_id="ALIAS01", economic_id="SYN01")]
    inst = {"instruments": recs}
    sid = lambda i: f"{i}@86400.0"  # noqa: E731
    w = build_world(bars, inst, cfg_small, bar_seconds=DAY_S)
    ctx = sorted(w.panel.context_streams)
    items = [(s, 100, int(w.prepared.streams[s].available[100])) for s in (sid("SYN01"), sid("ALIAS01"), sid("SYN02"))]
    b = batch(w, items)
    col = {s: j for j, s in enumerate(ctx)}
    # target SYN01: its alias and itself are excluded and flagged; others are valid
    assert b["econ_excl"][0, col[sid("ALIAS01")]] and b["econ_excl"][0, col[sid("SYN01")]]
    assert not b["ctx_valid"][0, col[sid("ALIAS01")]] and not b["ctx_valid"][0, col[sid("SYN01")]]
    assert b["ctx_valid"][0, col[sid("SYN02")]] and not b["econ_excl"][0, col[sid("SYN02")]]
    # target ALIAS01: symmetric
    assert not b["ctx_valid"][1, col[sid("SYN01")]] and b["econ_excl"][1, col[sid("SYN01")]]
    # an unrelated target sees both
    assert b["ctx_valid"][2, col[sid("SYN01")]] and b["ctx_valid"][2, col[sid("ALIAS01")]]
    assert b["n_pooled"].tolist() == [3, 3, 4]
    # without the exclusion rule only the target's own stream is removed (the alias is a legitimate input then)
    w2 = build_world(bars, inst, cfg_small, bar_seconds=DAY_S, exclude_same_economic_id=False)
    b2 = batch(w2, items)
    assert b2["ctx_valid"][0, col[sid("ALIAS01")]] and not b2["ctx_valid"][0, col[sid("SYN01")]]


def test_same_instrument_other_bar_size_is_excluded(cfg_small):
    d_bars, d_inst = make_synthetic_bars("null", 3, 70, DAY_S, 1, prefix="D")
    h_bars, h_inst = make_synthetic_bars("null", 3, 70 * 24, HOUR_S, 2, prefix="D")  # same instrument ids
    bars, inst = merge_synthetic([(d_bars, d_inst), (h_bars, h_inst)])
    inst["instruments"] = d_inst["instruments"]  # one metadata row per instrument
    w = build_world(bars, inst, cfg_small, bar_seconds=DAY_S)
    assert "D00@86400.0" in w.store.streams and "D00@3600.0" in w.store.streams
    panel = panel_for(w, DAY_S)
    its = pick(anchors(w.prepared, panel, 0, 2**62), 6, seed=1)
    b = batch(w, its, panel)
    ctx = sorted(panel.context_streams)
    for i, (tsid, _, _) in enumerate(its):
        iid = tsid.split("@")[0]
        for j, s in enumerate(ctx):
            same = s.split("@")[0] == iid
            assert bool(b["econ_excl"][i, j]) == same
            if same:
                assert not b["ctx_valid"][i, j]


# ----------------------------------------------------------------------------- order invariance
def test_stream_list_order_does_not_change_the_batch(cfg_small):
    w = mixed_world(cfg_small, hourly_lag_ns=5 * NS_HOUR, daily_lag_ns=15 * 60 * 10**9)
    panel = panel_for(w, DAY_S)
    its = pick(anchors(w.prepared, panel, 0, 2**62), 8, seed=2)
    ref = batch(w, its, panel)
    rng = np.random.default_rng(0)
    for _ in range(3):
        p2 = PanelSpec(
            "other-name", list(rng.permutation(panel.target_streams)), list(rng.permutation(panel.context_streams)),
            DAY_S, True,
        )
        assert_batch_equal(ref, batch(w, its, p2))
    # a duplicated entry changes nothing either
    p3 = PanelSpec("dup", panel.target_streams + panel.target_streams[:1], panel.context_streams + panel.context_streams[:2], DAY_S)
    assert_batch_equal(ref, batch(w, its, p3))
    # anchors do not depend on list order
    a1 = anchors(w.prepared, panel, 0, 2**62)
    a2 = anchors(w.prepared, PanelSpec("x", panel.target_streams[::-1], panel.context_streams, DAY_S), 0, 2**62)
    assert a1 == a2


def test_item_order_permutes_rows_only(cfg_small):
    w = daily_world(cfg_small, 5, 250)
    its = pick(anchors(w.prepared, w.panel, 0, 2**62), 9, seed=4)
    perm = np.random.default_rng(1).permutation(len(its))
    b1 = batch(w, its)
    b2 = batch(w, [its[i] for i in perm])
    for key in BATCH_KEYS:
        if key in ("meta", "target_sid"):
            continue
        assert np.array_equal(b1[key][perm], b2[key]), key
    assert b2["target_sid"] == [b1["target_sid"][i] for i in perm]


def test_batch_is_deterministic(cfg_small):
    w = daily_world(cfg_small, 5, 250)
    its = pick(anchors(w.prepared, w.panel, 0, 2**62), 9, seed=4)
    assert_batch_equal(batch(w, its), batch(w, its))


# ----------------------------------------------------------------------------- zero look-ahead (end to end)
@pytest.mark.parametrize("variant", ["perturb", "truncate"])
def test_nothing_after_asof_reaches_any_input_tensor(cfg_small, variant):
    lag_h, lag_d = 5 * NS_HOUR, 15 * 60 * 10**9
    d_bars, d_inst = make_synthetic_bars("leadlag", 3, 70, DAY_S, 1, prefix="D")
    h_bars, h_inst = make_synthetic_bars("leadlag", 3, 70 * 24, HOUR_S, 2, prefix="H")
    for df, lag in ((d_bars, lag_d), (h_bars, lag_h)):
        df["available_at"] += lag
        df["received_at"] += lag
    bars, inst = merge_synthetic([(d_bars, d_inst), (h_bars, h_inst)])
    w = build_world(bars, inst, cfg_small, bar_seconds=DAY_S)
    T = T0_NS + 50 * NS_DAY + 7 * NS_HOUR
    future = (bars["available_at"] > T).to_numpy()
    rng = np.random.default_rng(0)
    if variant == "perturb":
        pert = bars.copy()
        scale = np.exp(rng.standard_normal(int(future.sum())) * 0.25)
        for col in ("open", "high", "low", "close"):
            pert.loc[future, col] = pert.loc[future, col].to_numpy() * scale
        pert.loc[future, "volume"] = rng.random(int(future.sum())) * 1e9
    else:
        pert = bars.loc[~future].copy()
    w2 = build_world(pert, inst, cfg_small, bar_seconds=DAY_S)
    assert w2.store.data_version != w.store.data_version
    for target_bar in (DAY_S, HOUR_S):
        panel = panel_for(w, target_bar)
        its = [t for t in anchors(w.prepared, panel, 0, T + 1) if t[2] <= T]
        its = pick(its, 24, seed=5, lo=0.3, hi=1.0)
        a, b = batch(w, its, panel), batch(w2, its, panel)
        assert_batch_equal(a, b, skip=("y", "y_valid"))
        assert a["ctx_valid"].any() and a["pair_obs"].any()


# ----------------------------------------------------------------------------- variable universe
@pytest.mark.parametrize("n_ctx", [0, 1, 2, 5])
def test_variable_number_of_context_streams_and_empty_context(cfg_small, n_ctx):
    w = daily_world(cfg_small, 7, 200)
    sids = w.store.streams
    target = sids[0]
    panel = PanelSpec("p", [target], sids[1 : 1 + n_ctx], DAY_S)
    its = pick(anchors(w.prepared, w.panel, 0, 2**62), 5, seed=1)
    its = [(target, k, a) for (_, k, a) in its]
    its = [(target, k, int(w.prepared.streams[target].available[k])) for (_, k, _) in its]
    b = batch(w, its, panel)
    assert b["ctx_x"].shape[1] == n_ctx and b["pair_z"].shape[1] == n_ctx
    for key, v in b.items():
        if isinstance(v, np.ndarray) and v.dtype.kind == "f":
            assert np.isfinite(v).all(), key
    assert b["n_pooled"].tolist() == b["ctx_valid"].sum(1).tolist()
    if n_ctx == 0:
        assert (b["n_pooled"] == 0).all()
    # adding context never changes the target block
    full = batch(w, its, PanelSpec("p", [target], sids[1:], DAY_S))
    for key in ("tgt_x", "tgt_mask", "tgt_q", "tgt_cat", "tgt_pair_z", "tgt_pair_obs", "y", "y_valid", "scale", "queries"):
        assert np.array_equal(b[key], full[key]), key
    # ... and the slot of a given stream is the same whatever else is in the context set
    if n_ctx:
        sub = {s: j for j, s in enumerate(sorted(sids[1 : 1 + n_ctx]))}
        allc = {s: j for j, s in enumerate(sorted(sids[1:]))}
        for s in sub:
            for key in ("ctx_x", "ctx_mask", "ctx_valid", "ctx_q", "ctx_cat", "ctx_dt", "pair_z", "pair_obs"):
                assert np.array_equal(b[key][:, sub[s]], full[key][:, allc[s]]), (key, s)


def test_ragged_histories_long_history_stays_visible(cfg_small):
    """A stream that starts later is invalid as context before it has min_observed bars; a long history is kept."""
    long_bars, inst_l = make_synthetic_bars("null", 2, 400, DAY_S, 1, prefix="L")
    late_bars, inst_s = make_synthetic_bars("null", 1, 400, DAY_S, 2, prefix="S")
    late_bars = late_bars[late_bars["bar_close"] > T0_NS + 250 * NS_DAY]  # starts at bar 250
    bars, inst = merge_synthetic([(long_bars, inst_l), (late_bars, inst_s)])
    w = build_world(bars, inst, cfg_small, bar_seconds=DAY_S)
    panel = PanelSpec("p", ["L00@86400.0"], ["L01@86400.0", "S00@86400.0"], DAY_S)
    pl = w.prepared.streams["L00@86400.0"]
    early = ("L00@86400.0", 100, int(pl.available[100]))
    late = ("L00@86400.0", 390, int(pl.available[390]))
    b = batch(w, [early, late], panel)
    col = {"L01@86400.0": 0, "S00@86400.0": 1}
    assert b["ctx_valid"][0, col["L01@86400.0"]] and not b["ctx_valid"][0, col["S00@86400.0"]]  # not yet existing
    assert b["ctx_valid"][1].all()
    # the early item sees nothing of S00, not even a padded window
    assert not b["ctx_mask"][0, col["S00@86400.0"]].any() and (b["ctx_x"][0, col["S00@86400.0"]] == 0).all()


# ----------------------------------------------------------------------------- placebo
def placebo_world(cfg, kind="null", n_streams=8, n_bars=900, seed=3, bar_seconds=DAY_S, **kw):
    bars, inst = make_synthetic_bars(kind, n_streams, n_bars, bar_seconds, seed, **kw)
    w = build_world(bars, inst, cfg, bar_seconds=bar_seconds)
    return w


def pbatch(w, items, split_start, seed=0, **kw):
    kw.setdefault("rng", np.random.default_rng(seed))
    return batch(w, items, placebo=True, split_start_ns=split_start, **kw)


def late_items(w, split_start, n=64, seed=0, lo_days=150, span_days=420, bar_ns=NS_DAY):
    its = anchors(w.prepared, w.panel, split_start + lo_days * bar_ns, split_start + (lo_days + span_days) * bar_ns)
    return pick(its, n, seed=seed, lo=0.0, hi=1.0)


def donor_k(w, sid, pa):
    ps = w.prepared.streams[sid]
    return int(np.searchsorted(ps.available, pa, side="right")) - 1


def test_placebo_donor_constraints_and_context_built_at_donor_time(cfg_small):
    w = placebo_world(cfg_small)
    ss = T0_NS + 300 * NS_DAY
    items = late_items(w, ss)
    b = pbatch(w, items, ss, audit=True)
    n = len(b["target_sid"])
    assert n > 0.9 * len(items) and b["meta"]["placebo_no_donor"] == len(items) - n
    Lc, Lp = w.dcfg.context_lookback, w.dcfg.pair_window
    pa, asof = b["placebo_asof"], b["asof"]
    assert b["meta"]["placebo"] and (pa >= 0).all()
    assert (pa < asof).all()  # donors lie in the past
    assert (pa >= ss + Lc * NS_DAY).all()  # inside the split, with a full context window available
    assert ((asof - pa) % NS_DAY == 0).all()
    delta = (asof - pa) // NS_DAY
    assert delta.min() >= w.dcfg.placebo_shift_min_bars and delta.max() <= w.dcfg.placebo_shift_max_bars
    assert (delta % 7 == 0).all()  # weekday key (daily clock) honoured
    # target vol_ratio bucket (computed from the target's own past at each time) is matched
    fl = _get_flat(w.prepared)
    vrb = fl.vr_bucket(Lp)
    k_of = {(sid, a): k for sid, k, a in items}
    for i, sid in enumerate(b["target_sid"]):
        s = fl.sidx[sid]
        k = k_of[(sid, int(asof[i]))]
        kd = donor_k(w, sid, int(pa[i]))
        assert vrb[fl.off[s] + k] >= 0 and vrb[fl.off[s] + k] == vrb[fl.off[s] + kd]
        assert w.prepared.streams[sid].obs[kd]
    # context tensors = a normal batch at the donor time; target tensors and labels untouched
    don_items = [(sid, donor_k(w, sid, int(pa[i])), int(pa[i])) for i, sid in enumerate(b["target_sid"])]
    real_items = [(sid, k_of[(sid, int(asof[i]))], int(asof[i])) for i, sid in enumerate(b["target_sid"])]
    nb_don, nb_real = batch(w, don_items), batch(w, real_items)
    for key in ("ctx_x", "ctx_mask", "ctx_valid", "ctx_q", "ctx_cat", "ctx_dt", "ctx_bar", "pair_z", "pair_obs", "econ_excl", "n_pooled"):
        assert np.array_equal(b[key], nb_don[key]), key
    for key in ("tgt_x", "tgt_mask", "tgt_q", "tgt_cat", "tgt_pair_z", "tgt_pair_obs", "queries", "y", "y_valid", "scale", "asof"):
        assert np.array_equal(b[key], nb_real[key]), key
    assert b["target_sid"] == nb_real["target_sid"]
    # the donor's context is not the real one
    assert not np.array_equal(b["ctx_x"], nb_real["ctx_x"])
    # normal batches carry no donor
    assert (nb_real["placebo_asof"] == -1).all() and not nb_real["meta"]["placebo"]
    # reproducible and rng-dependent
    b2 = pbatch(w, items, ss, audit=True)
    assert np.array_equal(b2["placebo_asof"], pa)
    b3 = pbatch(w, items, ss, seed=99, audit=True)
    assert not np.array_equal(b3["placebo_asof"], pa)
    with pytest.raises(ValueError):
        batch(w, items, placebo=True, rng=np.random.default_rng(0))  # split_start missing
    with pytest.raises(ValueError):
        batch(w, items, placebo=True, split_start_ns=ss)  # rng missing


def test_placebo_destroys_the_lead_lag_alignment_but_keeps_target_side(cfg_small):
    w = placebo_world(cfg_small, kind="leadlag", n_streams=3, n_bars=1800, seed=5)
    leader, follower = w.truth["leader"], w.truth["followers"][0]
    panel = PanelSpec("p", [follower], [leader], DAY_S)
    ss = T0_NS + 300 * NS_DAY
    its = anchors(w.prepared, panel, ss + 150 * NS_DAY, ss + 1500 * NS_DAY)
    its = pick(its, 400, seed=1, lo=0.0, hi=1.0)

    def pooled_corr(bt):
        ok = bt["ctx_valid"][:, 0]
        tz, tz_o = bt["tgt_pair_z"][ok], bt["tgt_pair_obs"][ok]
        pz, pz_o = bt["pair_z"][ok, 0], bt["pair_obs"][ok, 0]
        lag = w.truth["lag_bars"]
        m = tz_o[:, lag:] & pz_o[:, :-lag]
        return np.corrcoef(tz[:, lag:][m], pz[:, :-lag][m])[0, 1]

    real = batch(w, its, panel)
    plc = batch(w, its, panel, placebo=True, rng=np.random.default_rng(0), split_start_ns=ss)
    assert pooled_corr(real) > 0.3  # strength 0.6 attenuated by standardisation
    assert abs(pooled_corr(plc)) < 0.08  # same marginals, no alignment
    assert len(plc["target_sid"]) > 0.9 * len(its)


def test_placebo_uses_signed_donor_time_for_peer_features(cfg_small):
    start = -160 * NS_DAY
    bars, inst = make_synthetic_bars("leadlag", 4, 140, DAY_S, 11)
    for name in ("bar_open", "bar_close", "available_at", "received_at"):
        bars[name] += start - T0_NS
    world = build_world(bars, inst, cfg_small, bar_seconds=DAY_S)
    sid = world.panel.target_streams[0]
    available = world.prepared.streams[sid].available
    k, shift = 110, 28
    cfg = replace(world.dcfg, placebo_shift_min_bars=shift, placebo_shift_max_bars=shift,
                  placebo_match_keys=())
    actual = batch(world, [(sid, k, int(available[k]))], dcfg=cfg, placebo=True,
                   split_start_ns=start, rng=np.random.default_rng(11))
    donor = batch(world, [(sid, k - shift, int(available[k - shift]))], dcfg=cfg)
    real = batch(world, [(sid, k, int(available[k]))], dcfg=cfg)
    np.testing.assert_array_equal(actual["placebo_asof"], [available[k - shift]])
    assert not np.array_equal(donor["ctx_x"], real["ctx_x"])
    np.testing.assert_array_equal(actual["ctx_x"], donor["ctx_x"])
    np.testing.assert_array_equal(actual["tgt_x"], real["tgt_x"])


def test_placebo_no_donor_is_dropped_and_counted(cfg_small):
    w = placebo_world(cfg_small)
    ss = T0_NS + 300 * NS_DAY
    items = late_items(w, ss)
    # (a) impossible shift range: every item is dropped, nothing is silently kept
    dc = replace(w.dcfg, placebo_shift_min_bars=5000, placebo_shift_max_bars=5100)
    b = pbatch(w, items, ss, dcfg=dc, audit=True)
    assert b["meta"]["placebo_no_donor"] == len(items) and b["meta"]["n_items"] == 0
    assert b["tgt_x"].shape == (0, 16, 9) and b["ctx_x"].shape[0] == 0 and b["target_sid"] == [] and b["asof"].shape == (0,)
    assert b["meta"]["placebo_dropped"] == list(range(len(items)))
    a = placebo_audit([b])
    assert a["coverage"] == 0.0 and a["n_no_donor"] == len(items) and a["valid"] is False and not a["checks"]["min_coverage"]
    # (b) items too close to the split start have no admissible donor and are the ones dropped
    early = anchors(w.prepared, w.panel, ss, ss + 60 * NS_DAY)
    mixed = early[:20] + items[:20]
    b2 = pbatch(w, mixed, ss)
    forced = {i for i, (_, _, a_) in enumerate(mixed) if a_ - w.dcfg.placebo_shift_min_bars * NS_DAY < ss + 16 * NS_DAY}
    assert forced <= set(b2["meta"]["placebo_dropped"]) and len(forced) >= 15
    assert b2["meta"]["placebo_no_donor"] == len(b2["meta"]["placebo_dropped"]) == len(mixed) - len(b2["target_sid"])
    kept = [m for j, m in enumerate(mixed) if j not in b2["meta"]["placebo_dropped"]]
    assert b2["target_sid"] == [m[0] for m in kept] and b2["asof"].tolist() == [m[2] for m in kept]  # order preserved


def test_placebo_match_keys_are_honoured(cfg_small):
    w = placebo_world(cfg_small)
    ss = T0_NS + 300 * NS_DAY
    items = late_items(w, ss, n=96)
    k_of = {(sid, a): k for sid, k, a in items}
    fl = _get_flat(w.prepared)
    vrb = fl.vr_bucket(w.dcfg.pair_window)

    def stats(keys):
        b = pbatch(w, items, ss, dcfg=replace(w.dcfg, placebo_match_keys=keys))
        delta = (b["asof"] - b["placebo_asof"]) // NS_DAY
        same_bucket = []
        for i, sid in enumerate(b["target_sid"]):
            s = fl.sidx[sid]
            same_bucket.append(vrb[fl.off[s] + k_of[(sid, int(b["asof"][i]))]] == vrb[fl.off[s] + donor_k(w, sid, int(b["placebo_asof"][i]))])
        return delta, np.array(same_bucket), b

    d_none, sb_none, b_none = stats(())
    assert len(b_none["target_sid"]) == len(items)  # no key, no constraint beyond the split
    assert (d_none % 7 != 0).any() and not sb_none.all()
    d_wd, sb_wd, _ = stats(("weekday",))
    assert (d_wd % 7 == 0).all() and not sb_wd.all()
    d_vr, sb_vr, _ = stats(("vol_ratio_bucket",))
    assert sb_vr.all() and (d_vr % 7 != 0).any()
    d_all, sb_all, _ = stats(("weekday", "hour_bucket", "vol_ratio_bucket"))
    assert (d_all % 7 == 0).all() and sb_all.all()


def test_placebo_hourly_matches_hour_and_weekday(cfg_small):
    w = placebo_world(cfg_small, n_streams=5, n_bars=2400, seed=2, bar_seconds=HOUR_S)
    ss = T0_NS + 400 * NS_HOUR
    items = late_items(w, ss, n=64, lo_days=300, span_days=1500, bar_ns=NS_HOUR)
    b = pbatch(w, items, ss, dcfg=replace(w.dcfg, placebo_match_keys=("weekday", "hour_bucket")))
    assert len(b["target_sid"]) == len(items)
    dh = (b["asof"] - b["placebo_asof"]) // NS_HOUR
    assert ((b["asof"] - b["placebo_asof"]) % NS_HOUR == 0).all()
    assert (dh % 24 == 0).all() and dh.min() >= 20 and dh.max() <= 200  # same weekday AND same hour => whole days
    assert (((b["asof"] // NS_HOUR) % 24) == ((b["placebo_asof"] // NS_HOUR) % 24)).all()


def test_placebo_ctx_obs_bucket_key(cfg_small):
    """Context streams start at staggered dates, so the share of valid contexts changes over time."""
    bars, inst = make_synthetic_bars("null", 8, 900, DAY_S, 7)
    starts = bars["instrument_id"].map({f"SYN0{i}": T0_NS + i * 90 * NS_DAY for i in range(8)})
    bars = bars[bars["bar_close"] > starts].reset_index(drop=True)
    w = build_world(bars, inst, cfg_small, bar_seconds=DAY_S, targets=["SYN00@86400.0"])
    ss = T0_NS + 300 * NS_DAY
    items = late_items(w, ss, n=120, seed=2, lo_days=100, span_days=470)
    fl = _get_flat(w.prepared)
    pc = _get_panel_ctx(w.prepared, fl, w.panel)
    b = pbatch(w, items, ss, dcfg=replace(w.dcfg, placebo_match_keys=("weekday", "ctx_obs_bucket")))
    assert len(b["target_sid"]) > 0.25 * len(items)
    real_b = _valid_frac_bucket(fl, pc, w.dcfg, b["asof"], b["econ_excl"])
    don_b = _valid_frac_bucket(fl, pc, w.dcfg, b["placebo_asof"], b["econ_excl"])
    assert (real_b == don_b).all()
    assert len(set(real_b.tolist())) > 1  # the bucket really varies in this panel
    b2 = pbatch(w, items, ss, dcfg=replace(w.dcfg, placebo_match_keys=("weekday",)))
    real2 = _valid_frac_bucket(fl, pc, w.dcfg, b2["asof"], b2["econ_excl"])
    don2 = _valid_frac_bucket(fl, pc, w.dcfg, b2["placebo_asof"], b2["econ_excl"])
    assert (real2 != don2).any()  # without the key the bucket would not be matched


def test_placebo_audit_metrics_pass_on_stationary_panel_and_detect_violations(cfg_small):
    w = placebo_world(cfg_small, n_streams=8, n_bars=1100, seed=11)
    ss = T0_NS + 300 * NS_DAY
    batches = [pbatch(w, late_items(w, ss, n=64, seed=s, span_days=700), ss, seed=s, audit=True) for s in range(6)]
    a = placebo_audit(batches)
    for key in ("n_items", "n_no_donor", "coverage", "ks_ret", "miss_real", "miss_donor", "miss_diff", "weekday_tv",
                "hour_tv", "vr_bucket_tv", "checks", "valid", "tolerances"):
        assert key in a
    assert a["tolerances"] == {"ks_ret": 0.05, "miss_diff": 0.02, "weekday_tv": 0.05, "hour_tv": 0.05,
                               "vr_bucket_tv": 0.05, "min_coverage": 0.90}
    assert a["valid"] is True, a
    assert a["ks_ret"] <= 0.05 and a["miss_diff"] <= 0.02 and a["coverage"] >= 0.9
    assert a["weekday_tv"] == 0.0 and a["hour_tv"] == 0.0 and a["vr_bucket_tv"] == 0.0  # matched keys
    assert a["n_items"] == sum(len(bt["target_sid"]) for bt in batches)

    # donors with a different return marginal (e.g. a column-scaled "placebo") must be flagged
    def scale_ret(x):
        x[..., 0] *= 3.0
        return x

    bad_all = []
    for bt in batches:
        c = dict(bt)
        c["ctx_x"] = scale_ret(bt["ctx_x"].copy())
        bad_all.append(c)
    a_bad = placebo_audit(bad_all)
    assert a_bad["ks_ret"] > 0.05 and a_bad["checks"]["ks_ret"] is False and a_bad["valid"] is False
    # missingness mismatch
    def drop_mask(m):
        m[:, :, : m.shape[2] // 2] = False
        return m

    bad_m = []
    for bt in batches:
        c = dict(bt)
        c["ctx_mask"] = drop_mask(bt["ctx_mask"].copy())
        bad_m.append(c)
    a_m = placebo_audit(bad_m)
    assert a_m["miss_diff"] > 0.02 and a_m["checks"]["miss_diff"] is False and a_m["valid"] is False
    # a placebo batch without the audit payload is refused
    plain = pbatch(w, late_items(w, ss, n=8), ss)
    with pytest.raises(ValueError):
        placebo_audit([plain])
    # weekday / hour distributions that differ are measured
    shifted = []
    for bt in batches:
        c = dict(bt)
        c["placebo_asof"] = bt["placebo_asof"] - NS_DAY  # donors one day off => weekday distribution rotated by a day
        shifted.append(c)
    a_s = placebo_audit(shifted)
    assert a_s["weekday_tv"] > 0.0
    # tolerances are overridable and checked
    a_t = placebo_audit(batches, tolerances={**a["tolerances"], "min_coverage": 1.01})
    assert a_t["valid"] is False and a_t["checks"]["min_coverage"] is False


# ----------------------------------------------------------------------------- augmentation
def test_augmentation_only_removes_context(cfg_small):
    w = daily_world(cfg_small, 9, 300, seed=4)
    items = pick(anchors(w.prepared, w.panel, 0, 2**62), 40, seed=6)
    dc_aug = replace(w.dcfg, universe_dropout_p=0.9, universe_keep_min=0.3, context_dropout=0.0)
    b0 = batch(w, items, dcfg=dc_aug)
    b1 = batch(w, items, dcfg=dc_aug, augment=True, rng=np.random.default_rng(5))
    v0, v1 = b0["ctx_valid"], b1["ctx_valid"]
    assert (v1 <= v0).all() and (v1 < v0).any()  # subset, and something was removed
    assert (v1.any(1) == v0.any(1)).all()  # sub-sampling never empties a non-empty universe
    assert (v1.sum(1) >= 1).sum() == (v0.sum(1) >= 1).sum()
    keep = v1
    drop = v0 & ~v1
    for key in ("ctx_x", "ctx_mask", "ctx_q", "ctx_cat", "ctx_dt", "ctx_bar", "pair_z", "pair_obs"):
        a, b = b0[key], b1[key]
        assert np.array_equal(a[keep], b[keep]), key  # surviving contexts are untouched
        assert (b[drop] == 0).all(), key  # dropped contexts are blank, not partially visible
    # nothing on the target side changes (the target is never dropped)
    for key in ("tgt_x", "tgt_mask", "tgt_q", "tgt_cat", "tgt_pair_z", "tgt_pair_obs", "queries", "y", "y_valid", "scale", "asof", "econ_excl", "placebo_asof"):
        assert np.array_equal(b0[key], b1[key]), key
    assert b1["target_sid"] == b0["target_sid"] and (b1["n_pooled"] == v1.sum(1)).all()
    assert b1["meta"]["augment"] and not b0["meta"]["augment"]
    # sub-sampling keeps between keep_min and 1 of the contexts on average
    frac = v1.sum() / v0.sum()
    assert 0.35 < frac < 0.95
    # independent dropout
    dc_drop = replace(w.dcfg, universe_dropout_p=0.0, universe_keep_min=1.0, context_dropout=0.5)
    c1 = batch(w, items, dcfg=dc_drop, augment=True, rng=np.random.default_rng(1))
    c0 = batch(w, items, dcfg=dc_drop)
    assert (c1["ctx_valid"] <= c0["ctx_valid"]).all()
    assert 0.35 < c1["ctx_valid"].sum() / c0["ctx_valid"].sum() < 0.65
    # augmentation switched off by the config => identical to the plain batch
    dc_off = replace(w.dcfg, universe_dropout_p=0.0, context_dropout=0.0)
    assert_batch_equal(batch(w, items, dcfg=dc_off), batch(w, items, dcfg=dc_off, augment=True, rng=np.random.default_rng(3)))
    # reproducible
    assert_batch_equal(b1, batch(w, items, dcfg=dc_aug, augment=True, rng=np.random.default_rng(5)))
    # works together with the placebo and still only removes
    ss = T0_NS + 100 * NS_DAY
    its2 = late_items(w, ss, n=32, lo_days=130, span_days=160)
    p0 = pbatch(w, its2, ss, dcfg=dc_aug)
    p1 = pbatch(w, its2, ss, dcfg=dc_aug, augment=True)
    assert p1["target_sid"] == p0["target_sid"] and (p1["ctx_valid"] <= p0["ctx_valid"]).all()
    assert p1["ctx_valid"].sum() < p0["ctx_valid"].sum()


# ----------------------------------------------------------------------------- performance
def test_build_batch_speed_budget():
    cfg = C.load_config(overrides=["label.span_slack_seconds=0"])  # default windows: L=64, Lc=64, Lp=128
    bars, inst = make_synthetic_bars("null", 70, 1500, DAY_S, 1)
    w = build_world(bars, inst, cfg, bar_seconds=DAY_S)
    sids = w.store.streams
    panel = PanelSpec("perf", sids[:8], sids[1:], DAY_S)  # Nc = 69
    its = [(s, 800, int(w.prepared.streams[s].available[800])) for s in sids[:8]] * 4
    d, h = eval_queries(w.dcfg)
    kw = dict(exit_before_ns=None, label_cfg=w.lcfg)
    b = build_batch(w.prepared, its, panel, d, h, w.dcfg, **kw)  # warm-up (flat index, caches)
    assert b["ctx_x"].shape == (32, 69, 64, 9) and b["pair_z"].shape == (32, 69, 128)
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        build_batch(w.prepared, its, panel, d, h, w.dcfg, **kw)
        times.append(time.perf_counter() - t0)
    med = float(np.median(times))
    bars, inst = make_synthetic_bars("null", 16, 50_000, HOUR_S, 1)
    wh = build_world(bars, inst, cfg, bar_seconds=HOUR_S)
    sh = wh.store.streams
    ph = PanelSpec("perf-h", sh[:4], sh[1:], HOUR_S)
    ith = [(s, 40_000, int(wh.prepared.streams[s].available[40_000])) for s in sh[:4]] * 8
    dh, hh = eval_queries(wh.dcfg)
    build_batch(wh.prepared, ith, ph, dh, hh, wh.dcfg, **kw)
    th = []
    for _ in range(20):
        t0 = time.perf_counter()
        build_batch(wh.prepared, ith, ph, dh, hh, wh.dcfg, **kw)
        th.append(time.perf_counter() - t0)
    print(f"\nbuild_batch B=32 Nc=69 L=64 Lp=128 (70x1500): median {med*1e3:.1f} ms, max {max(times)*1e3:.1f} ms; "
          f"hourly 16x50k Nc=15: median {np.median(th)*1e3:.1f} ms")
    assert med < 0.1 and float(np.median(th)) < 0.1  # design target 50 ms; 2x slack for a loaded machine


@pytest.mark.parametrize("d,h", [
    ([.9],[1]), ([0],[1.9]), ([True],[1]), ([0,True],[1,1]),
    ([[0]],[1]), ([0],[[1]]), ([0],np.array([2**63+1],dtype=np.uint64)),
])
def test_batch_rejects_noninteger_or_ambiguous_queries(make_world,d,h):
    w=make_world(n_streams=2,n_bars=70)
    sid=w.panel.target_streams[0];ps=w.prepared.streams[sid]
    with pytest.raises(ValueError,match="integer|int64|one-dimensional"):
        build_batch(w.prepared,[(sid,45,int(ps.available[45]))],w.panel,d,h,w.dcfg,
                    exit_before_ns=None,label_cfg=w.lcfg)

@pytest.mark.parametrize("index_kind",["fractional_bar","fractional_time","boolean_bar","uint64_overflow"])
def test_batch_refuses_noninteger_anchor_identity(make_world,index_kind):
    w=make_world(n_streams=2,n_bars=70)
    sid=w.panel.target_streams[0];ps=w.prepared.streams[sid]
    k=45;t=int(ps.available[k])
    if index_kind=="fractional_bar":k=45.9
    elif index_kind=="fractional_time":t=float(t)
    elif index_kind=="boolean_bar":k=True;t=int(ps.available[1])
    else:k=np.uint64(2**63+1)
    with pytest.raises(ValueError,match="integer|int64"):
        build_batch(w.prepared,[(sid,k,t)],w.panel,[0],[1],w.dcfg,
                    exit_before_ns=None,label_cfg=w.lcfg)

def test_batch_accepts_exact_integer_scalars(make_world):
    w=make_world(n_streams=2,n_bars=70)
    sid=w.panel.target_streams[0];ps=w.prepared.streams[sid]
    it=[(sid,45,int(ps.available[45]))]
    a=build_batch(w.prepared,it,w.panel,np.int64(0),np.int64(1),w.dcfg,
                    exit_before_ns=None,label_cfg=w.lcfg)
    b=build_batch(w.prepared,it,w.panel,[0],[1],w.dcfg,exit_before_ns=None,label_cfg=w.lcfg)
    assert_batch_equal(a,b)
