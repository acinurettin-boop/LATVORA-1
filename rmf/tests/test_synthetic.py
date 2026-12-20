"""synthetic.py: panels with known ground truth must be recoverable (and absent in the null panel)."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import DAY_S, HOUR_S, build_world, dh_arrays, tstat
from rmf import config as C
from rmf.bars import validate_bars
from rmf.ids import stream_id
from rmf.sampler import anchors, build_batch
from rmf.synthetic import make_synthetic_bars


def std_returns(world, sid):
    ps = world.prepared.streams[sid]
    return ps.X[:, 0].astype(np.float64), ps.obs


def lagged_t(world, follower, leader, lag):
    """t-stat of the follower's standardized return at s on the leader's at s - lag (complete grids)."""
    xf, of = std_returns(world, follower)
    xl, ol = std_returns(world, leader)
    n = len(xf)
    f_idx = np.arange(max(lag, 0), n)
    l_idx = f_idx - lag
    ok = of[f_idx] & ol[l_idx]
    return tstat(xl[l_idx][ok], xf[f_idx][ok])


@pytest.fixture(scope="module")
def cfg():
    return C.load_config(overrides=["label.span_slack_seconds=0"])


def world(kind, cfg, n_streams=4, n_bars=3000, seed=1, bar_seconds=DAY_S, **kw):
    bars, inst = make_synthetic_bars(kind, n_streams, n_bars, bar_seconds, seed, **kw)
    return build_world(bars, inst, cfg, bar_seconds=bar_seconds)


def test_structure_availability_and_ohlc(cfg):
    bars, inst = make_synthetic_bars("leadlag", 5, 400, HOUR_S, 3)
    assert len(bars) == 5 * 400
    clean, rep = validate_bars(bars, ohlc_tol=0.0, allow_close_only=False, build_cutoff_ns=None)
    assert rep["ohlc_repaired_high"] == rep["ohlc_repaired_low"] == 0 and rep["close_only_rows"] == 0  # proper OHLC
    assert (bars["available_at"] == bars["bar_close"]).all() and (bars["received_at"] == bars["bar_close"]).all()
    assert (bars["volume"] > 0).all() and (bars["revision_id"] == 0).all()
    assert (bars["high"] >= bars[["open", "close"]].max(axis=1)).all() and (bars["low"] <= bars[["open", "close"]].min(axis=1)).all()
    assert (bars["bar_close"] - bars["bar_open"] == 3_600 * 10**9).all()
    recs = inst["instruments"]
    assert len(recs) == 5 and {r["instrument_id"] for r in recs} == set(bars["instrument_id"])
    assert len({r["asset_class"] for r in recs}) == 2  # category variety
    truth = inst["truth"]
    assert truth["leader"] == stream_id("SYN00", HOUR_S) and len(truth["followers"]) == 4
    assert truth["lag_bars"] == 2 and truth["strength"] == 0.6 and bars.attrs["truth"] is truth
    again, _ = make_synthetic_bars("leadlag", 5, 400, HOUR_S, 3)
    assert again.equals(bars)  # deterministic in the seed
    other, _ = make_synthetic_bars("leadlag", 5, 400, HOUR_S, 4)
    assert not other["close"].equals(bars["close"])


def test_invalid_arguments():
    for kw in (dict(kind="bogus"), dict(strength=1.0), dict(missing_fraction=1.0), dict(n_bars=2), dict(n_streams=0)):
        args = dict(kind="leadlag", n_streams=3, n_bars=50, bar_seconds=DAY_S, seed=1)
        args.update(kw)
        with pytest.raises(ValueError):
            make_synthetic_bars(**args)


def test_missing_bars_are_absent_not_filled(cfg):
    bars, inst = make_synthetic_bars("null", 3, 1000, DAY_S, 2, missing_fraction=0.2)
    counts = bars.groupby("instrument_id").size()
    assert ((counts > 700) & (counts < 900)).all()
    for iid, g in bars.groupby("instrument_id"):
        assert g["bar_close"].is_unique and g["bar_close"].is_monotonic_increasing
        assert g["bar_close"].iloc[0] == inst["truth"]["t0_ns"] + 86400 * 10**9  # first bar kept
    # the three streams are missing different bars
    sets = [set(g["bar_close"]) for _, g in bars.groupby("instrument_id")]
    assert sets[0] != sets[1]
    w = build_world(bars, inst, cfg, bar_seconds=DAY_S)
    assert all(ps.obs.sum() > 600 for ps in w.prepared.streams.values())


def test_volatility_clusters():
    bars, _ = make_synthetic_bars("null", 2, 6000, DAY_S, 5)
    c = bars[bars["instrument_id"] == "SYN00"]["close"].to_numpy()
    r2 = np.diff(np.log(c)) ** 2
    ac = np.corrcoef(r2[:-1], r2[1:])[0, 1]
    assert ac > 0.05  # GARCH-like clustering


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_leadlag_truth_is_recoverable_by_lagged_regression(cfg, seed):
    w = world("leadlag", cfg, seed=seed)
    truth = w.truth
    lag = truth["lag_bars"]
    for f in truth["followers"]:
        assert lagged_t(w, f, truth["leader"], lag) > 12.0  # strength 0.6, ~3000 bars
        for wrong in (0, 1, 3, 4):
            assert abs(lagged_t(w, f, truth["leader"], wrong)) < 4.5, (f, wrong)
    # correlation of the standardized returns is of the order of the true strength (EWMA standardisation attenuates)
    xf, of = std_returns(w, truth["followers"][0])
    xl, ol = std_returns(w, truth["leader"])
    m = of[lag:] & ol[:-lag]
    corr = np.corrcoef(xl[:-lag][m], xf[lag:][m])[0, 1]
    assert 0.3 < corr < 0.75
    # followers do not follow each other
    a, b = truth["followers"][:2]
    assert abs(lagged_t(w, a, b, lag)) < 4.5


@pytest.mark.parametrize("lag_bars,strength", [(1, 0.6), (3, 0.6), (2, 0.8)])
def test_leadlag_parameters_are_honoured(cfg, lag_bars, strength):
    w = world("leadlag", cfg, n_streams=3, seed=4, lag_bars=lag_bars, strength=strength)
    f, L = w.truth["followers"][0], w.truth["leader"]
    assert lagged_t(w, f, L, lag_bars) > 12.0
    assert abs(lagged_t(w, f, L, lag_bars + 1)) < 4.5


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_null_panel_has_no_cross_link(cfg, seed):
    w = world("null", cfg, seed=seed)
    sids = w.store.streams
    for a in sids:
        for b in sids:
            if a != b:
                for lag in (0, 1, 2, 3):
                    assert abs(lagged_t(w, a, b, lag)) < 4.5, (a, b, lag)
    assert w.truth["strength"] == 0.0


def test_regime_link_only_in_the_on_regime(cfg):
    w = world("regime", cfg, n_bars=6000, seed=2)
    regime = w.truth["regime"]
    assert 0.2 < regime.mean() < 0.8  # both regimes occur
    f, L, lag = w.truth["followers"][0], w.truth["leader"], w.truth["lag_bars"]
    xf, of = std_returns(w, f)
    xl, ol = std_returns(w, L)
    idx = np.arange(lag, len(xf))
    ok = of[idx] & ol[idx - lag]
    on = ok & regime[idx]
    off = ok & ~regime[idx]
    assert tstat(xl[idx - lag][on], xf[idx][on]) > 8.0
    assert abs(tstat(xl[idx - lag][off], xf[idx][off])) < 4.5


@pytest.mark.parametrize("lag_bars,visible", [(2, True), (3, True), (1, False)])
def test_label_predictable_from_visible_bars_iff_lag_ge_d_plus_1(cfg, lag_bars, visible):
    """With d=1, h=1 the follower's label at anchor k is r_{k+2}; it depends on the leader's innovation at
    k+2-lag.  Leader bars <= k are visible at asof=available[k] iff lag >= 2 = d+1."""
    w = world("leadlag", cfg, n_streams=3, n_bars=3000, seed=6, lag_bars=lag_bars)
    leader, follower = w.truth["leader"], w.truth["followers"][0]
    panel = type(w.panel)("p", [follower], [leader], DAY_S)
    its = anchors(w.prepared, panel, 0, 2**62)
    d, h = dh_arrays([(1, 1)])
    Lp = w.dcfg.pair_window
    off = 2 - lag_bars  # leader bar k+off drives the label
    ys, z_latest, z_driver = [], [], []
    ps = w.prepared.streams[leader]
    for i in range(0, len(its), 32):
        chunk = its[i : i + 32]
        b = build_batch(w.prepared, chunk, panel, d, h, w.dcfg, exit_before_ns=None, label_cfg=w.lcfg)
        ok = b["y_valid"][:, 0] & b["ctx_valid"][:, 0]  # early anchors lack min_observed leader bars
        ys.append((b["y"][:, 0] / b["scale"][:, 0])[ok])
        z_latest.append(b["pair_z"][:, 0, -1][ok])  # leader's standardized return at bar k: the latest visible one
        ks = np.array([c[1] for c in chunk])[ok]
        if off <= 0:  # the driver is inside the visible pair series
            z_driver.append(b["pair_z"][:, 0, Lp - 1 + off][ok])
        else:  # the driver is a future leader bar: read it straight from the prepared data
            z_driver.append(ps.X[ks + off, 0])
    y, zl, zd = np.concatenate(ys), np.concatenate(z_latest), np.concatenate(z_driver)
    assert len(y) > 0.9 * len(its)
    assert tstat(zd, y) > 10.0  # the relation exists in the data
    if visible:
        assert off <= 0  # ... and its driver is knowable at decision time
    else:
        assert abs(tstat(zl, y)) < 4.5  # nothing visible predicts the label
