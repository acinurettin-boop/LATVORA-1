"""Review fixes after 1.36.0: loc_R lifecycle, vintages, widths, zero mass, calendars, history floor, CLI."""
import numpy as np
import pandas as pd
import pytest
import torch

from conftest import meta_for, mk_bars
from rmf import calendars as CAL
from rmf.models.xs import XsTerm

NS, H = 10**9, 3_600_000_000_000


def test_loc_r_is_penalised_pinned_and_counted():
    kw = dict(hidden=4, n_own=9, seed=1, loc=True)
    x = XsTerm(3, 4, **kw, hidden_loc=True)
    with torch.no_grad():
        x.loc_R.fill_(2.0)
    assert float(x.l2_penalty()) > 0
    snap = x.pinned_state()
    assert "loc_R" in snap
    x.set_trainable_groups([False, True, False])
    with torch.no_grad():
        x.loc_R.add_(1.0)
    x.restore_pinned(snap)
    assert torch.all(x.loc_R[2] == 2.0) and torch.all(x.loc_R[1] == 3.0)
    n = sum(p.numel() for p in x.parameters())
    assert XsTerm.param_count(3, 4, **kw, hidden_loc=True) == n
    from rmf.models.net import NetConfig
    with pytest.raises(ValueError, match="rel_hidden_loc"):
        NetConfig.from_dict({**NetConfig().to_dict(), "rel_hidden_loc": True})
    from rmf import adapt, sizing
    assert "xs.loc_R" in adapt.XS_CODE_INDEXED and "xs.loc_R" in sizing.CODE_INDEXED_REL


def test_cold_api_store_cut_is_the_first_release_vintage():
    from rmf.api import _store_upto
    from rmf.store import Store
    bars = mk_bars([100., 101., 102., 103.], H * np.arange(1, 5), bar_seconds=3600, iid="SYNTH")
    rev = bars.iloc[[1]].copy()
    rev["revision_id"] = np.int32(1)
    rev["available_at"] = rev["available_at"] + 10 * H
    rev["received_at"] = rev["available_at"]
    rev["close"] = rev["close"] * 1.05
    st = Store.build(pd.concat([bars, rev], ignore_index=True), meta_for("SYNTH"), name="r")
    sid = st.streams[0]
    snap = _store_upto(st, int(20 * H))
    assert snap.data(sid).ohlcv[1, 3] == pytest.approx(101.)                 # the correction is not used


def test_regime_width_box_and_zero_mass_is_a_proper_law():
    from rmf.daily_width import apply_regime_width
    with pytest.raises(ValueError, match="daily-width box"):
        apply_regime_width(None, {"global": 1.}, np.ones(1), lo=.5, hi=2.)
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool
    from rmf.zero_mass import ZeroInflatedLaw
    n = 1
    m = CalibratedMixture(np.ones((n, 1)), np.zeros((n, 1)), np.full((n, 1), .01), None, None)
    pool = PITPool([m], np.ones(1))
    law = ZeroInflatedLaw(pool, .2, tol=.002)
    grid = np.linspace(-.08, .08, 160001)
    dens = np.exp(-np.array([law.nll(np.array([g]))[0] for g in grid[::40]]))
    moving = dens[np.abs(grid[::40]) > .002]
    mass = .2 + np.trapezoid(np.where(np.abs(grid[::40]) > .002, dens, 0.), grid[::40])
    assert mass == pytest.approx(1., abs=2e-3) and moving.size
    assert law.cdf(np.array([.08]))[0] == pytest.approx(1., abs=1e-6)


def test_daily_bar_on_a_25_hour_session_and_history_floor_uses_availability():
    CAL.register_calendar({"id": "TEST_25H", "tz": "UTC", "open": "00:00", "close": "23:59"})
    cal = CAL.get_calendar("TEST_25H")
    assert CAL.expected_last_close("TEST_25H", 86400, int(pd.Timestamp("2024-07-05T12:00Z").value)) is not None
    from types import SimpleNamespace
    from rmf.adapt import short_history_streams
    rec = SimpleNamespace(asset_class="crypto")
    ct = np.arange(1, 300) * H
    prep = SimpleNamespace(streams={"A@3600": SimpleNamespace(close_time=ct, available=ct + 500 * H),
                                    "B@3600": SimpleNamespace(close_time=ct, available=ct)},
                           meta=SimpleNamespace(as_of=lambda i, t: rec))
    short, named = short_history_streams(prep, {"asset_class": ["crypto"]}, 200, 400 * H, with_named=True)
    assert named == 2 and set(short) == {"A@3600"}            # A's bars are published late: not counted
    assert cal is not None


def test_cli_import_bars_validates_with_the_config(tmp_path):
    from rmf import cli
    bars = mk_bars([100., 101., 102.], H * np.arange(1, 4), bar_seconds=3600, iid="SYNTH")
    p = tmp_path / "b.parquet"
    bars.to_parquet(p, index=False)
    assert cli.main(["import-bars", "--bars", str(p), "--out", str(tmp_path / "clean.parquet"),
                     "--set", "bars.build_cutoff=2030-01-01T00:00:00Z", "--set", "bars.ohlc_tol=0.01"]) == 0
    assert len(pd.read_parquet(tmp_path / "clean.parquet")) == 3


def test_d0h1_selection_table_weights_the_trained_immediate_cell():
    from rmf import calibration as C
    from rmf.trainer import load_weights
    w = C.ProtocolWeights.load("equal_eval_dh_d0h1")
    assert isinstance(w, C.EqualEvalWeights) and w.version == "equal_eval_dh_d0h1"
    assert w.weight("P", 0, 1) == 1. and w.weight("P", 1, 5) == 1. and w.weight("P", 0, 5) == 0.
    assert C.EqualEvalWeights().weight("P", 0, 1) == 0.               # legacy rule unchanged
    assert isinstance(load_weights(None, "equal_eval_dh_d0h1"), C.EqualEvalWeightsD0H1)


def test_full_hybrid_report_v2_defaults():
    from rmf import profiles as P
    for v in ("SELF", "REL"):
        o = P.preset_overrides("full-hybrid", v, 86400.)
        assert o["calibration.weights_version"] == "equal_eval_dh_d0h1"
        assert (o["train.cold_start_bars"], o["train.row_stride"], o["train.anchor_phase"]) == (90, 6, "rotate_sync")
        m = P.preset_overrides("full-hybrid", v, 900.)
        assert "train.cold_start_bars" not in m and m.get("train.anchor_phase", "fixed") == "fixed"
    assert P.preset_overrides("full-hybrid", "REL", 86400.)["train.rel_stage"] == "joint"   # Stage C: core REL path
    assert P.preset_overrides("dir_boost", "SELF", 86400.).get("train.cold_start_bars") is None


def test_rotation_waits_a_full_phase_cycle_and_acmcp_tracks():
    from rmf import profiles as P
    o = P.preset_overrides("full-hybrid", "SELF", 14400.)
    assert o["train.patience"] == o["train.validation_stall_limit"] == o["train.row_stride"] == 6
    from rmf.online_calibration import AcMCPCalibrator, replay_online_coverage
    rng = np.random.default_rng(0)
    c = AcMCPCalibrator(target=.8, h=5)
    for _ in range(400):
        c.update_weighted(rng.random(1), .2)
    assert 0. <= c.level() <= 1. and c.n == 400
    assert AcMCPCalibrator(target=.8, h=1).level() == .8
    n = 600
    a = np.arange(n) * H
    out = replay_online_coverage(rng.random(n), a, a + 5 * H, np.full(n, 5), method="acmcp")
    assert abs(out["coverage_online"][.8] - .8) < .06


def test_online_calibration_p0_delayed_prefix_and_order():
    from rmf.online_calibration import (CentralPITAutocorrTracker, ConformalPIDCalibrator, replay_online_coverage)
    # P0-01: two forecasts issued at .8, both miss when they mature -> two misses (.832), not miss + hit
    c = CentralPITAutocorrTracker(target=.8, h=1, gamma=.02)
    lv = [c.issue_state(), c.issue_state()]
    for sc, l0 in ((.810, lv[0]), (.802, lv[1])):
        c.update_weighted(np.array([(1 + sc) / 2]), 1., issued=l0)
    assert c.level() == pytest.approx(.832)
    p = ConformalPIDCalibrator(target=.8)
    p.update_weighted(np.array([.905]), 1., issued=.95)        # inside the issued interval: a hit
    assert p._int == pytest.approx(-.2)
    # P0-02: appending a later h=21 query does not change earlier issued levels
    rng = np.random.default_rng(1)
    u = rng.random(150)
    a = np.arange(150) * 10
    base = replay_online_coverage(u, a, a + 1, np.ones(150, int), method="acmcp")
    more = replay_online_coverage(np.r_[u, .5], np.r_[a, 2000], np.r_[a + 1, 3000], np.r_[np.ones(150, int), 21],
                                  method="acmcp")
    np.testing.assert_array_equal(base["issued_level"][.8], more["issued_level"][.8][:150])
    # P0-03: rows maturing at one time are order-free
    def run(pits):
        return replay_online_coverage(np.r_[pits, .5], np.r_[[0] * 4, 10], np.r_[[5] * 4, 15], np.ones(5, int),
                                      method="acmcp")["issued_level"][.8][-1]
    assert run([.99, .9, .901, .902]) == run([.902, .901, .9, .99])
    # P0-04: invalid horizons are refused
    for bad in ([0], [1.9], [-4]):
        with pytest.raises(ValueError):
            replay_online_coverage([.5], [0], [1], bad, method="acmcp")
    with pytest.raises(ValueError):
        CentralPITAutocorrTracker(h=1.9)
    with pytest.raises(ValueError):
        CentralPITAutocorrTracker(gamma=float("inf"))


def test_all_cells_policy_and_4h_scope():
    from rmf import calibration as C, profiles as P
    w = C.ProtocolWeights.load("equal_all_supported_dh").bind("P", [(0, 5), (1, 21)])
    assert w.weight("P", 0, 5) == w.weight("P", 1, 21) == 1. and w.weight("Q", 0, 5) == 0.
    assert P.preset_overrides("full-hybrid", "REL", 14400.)["train.scale_readout_scope"] == "all"
    # 1.39 pruned the ineffective plateau override only for daily REL.
    from rmf.config import load_defaults
    daily = P.preset_overrides("full-hybrid", "REL", 86400.)
    for name in ("plateau_lr_patience", "plateau_lr_factor", "plateau_restart_best"):
        assert f"train.{name}" not in daily
    defaults = load_defaults()["train"]
    assert defaults["plateau_lr_patience"] == 0 and defaults["plateau_restart_best"] is False
    for seconds in (3600., 14400., 604800.):
        assert P.preset_overrides("full-hybrid", "REL", seconds)["train.plateau_lr_patience"] == 6


def test_spec_rev2_research_cores():
    import torch
    from rmf import core_research as R
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool
    from rmf.online_calibration import AcMCP, replay_online_quality
    n = 3
    pool = PITPool([CalibratedMixture(np.ones((n, 1)), np.full((n, 1), .001), np.full((n, 1), .01), None, None)],
                   np.ones(1))
    law = R.HurdleSignLaw(pool, [.8, .5, 1.], [.6, .5, .4])
    pd_, p0, pu = law.probabilities()
    np.testing.assert_allclose(pd_ + p0 + pu, 1.)
    np.testing.assert_allclose(law.cdf(np.zeros(n)), pd_ + p0)
    np.testing.assert_allclose(law.cdf_left(np.zeros(n)), pd_)
    q = law.quantile(pd_ + p0 / 2 + 1e-9 * (p0 == 0))
    assert q[0] == 0 and q[1] == 0
    x = law.quantile(np.full(n, .9))
    np.testing.assert_allclose(law.cdf(x), .9, atol=1e-6)
    grid = np.linspace(-.2, .2, 400001)                       # mixed density integrates to one
    f = np.diff(np.column_stack([law.cdf(np.full(n, v)) for v in grid[::100]]), axis=1).sum(1) + p0 * 0
    np.testing.assert_allclose(f, 1., atol=1e-6)
    y = np.array([0., .01, -.01])
    assert np.isfinite(law.nll(y)).all() and np.isfinite(law.crps(y)).all() and np.isfinite(law.mean()).all()
    u = law.pit(y)
    assert ((u >= 0) & (u <= 1)).all()
    # gate: g = 0 is SELF exactly
    peer = PITPool([CalibratedMixture(np.ones((n, 1)), np.full((n, 1), .005), np.full((n, 1), .02), None, None)],
                   np.ones(1))
    gl = R.GatedCDFLaw(pool, peer, np.zeros(n))
    np.testing.assert_array_equal(gl.cdf(y), pool.cdf(y))
    np.testing.assert_array_equal(gl.nll(y), pool.nll(y))
    rng = np.random.default_rng(0)
    d = np.repeat(np.arange(60), 5)
    good = R.fit_rel_gate(rng.normal(1, .1, 300), rng.normal(.8, .1, 300), np.zeros(300), d)
    bad = R.fit_rel_gate(rng.normal(.8, .1, 300), rng.normal(1, .1, 300), np.zeros(300), d)
    assert 0 < good[0] <= 1 and bad[0] == 0 and R.gate_for(good, [0, 7]).tolist()[1] == 0
    pv = R.peer_marginal_value(rng.normal(1, .1, 300), rng.normal(.8, .1, 300), rng.normal(1, .1, 300), d)
    assert pv["useful"]
    # paths: endpoints add up per scenario; scores finite and lower for the right law
    P = R.simulate_factor_paths(np.full(6, .01), 1., factor_sigma=np.full(6, .01), n_samples=200)
    assert P.shape == (200, 6)
    tru = R.simulate_factor_paths(np.full(6, .01), 1., factor_sigma=np.full(6, .01), n_samples=1, seed=9)[0]
    wide = R.simulate_factor_paths(np.full(6, .2), 1., factor_sigma=np.full(6, .2), n_samples=200)
    assert R.energy_score(P, tru) < R.energy_score(wide, tru)
    assert np.isfinite(R.variogram_score(P, tru))
    # gradients: conflict matrix and PCGrad removes the conflicting component
    w = torch.zeros(2, requires_grad=True)
    out = R.gradient_conflict({"a": (w - 1).pow(2).sum(), "b": (w + 1).pow(2).sum()}, [w])
    assert out["cosine"][0][1] == pytest.approx(-1.)
    g = R.pcgrad(torch.tensor([[1., 0.], [-1., 1.]]))
    assert torch.isfinite(g).all()
    assert np.allclose(R.har_residual_log_scale(np.ones(3), np.zeros(3)), 1.)
    assert R.encoder_ablation_overrides("tcn_only")["net.scale_encoder"] == "none"
    # true AcMCP on signed scores: coverage near 80 % for i.i.d. normal scores; quality table rewards no inflation
    a = AcMCP(alpha=.2, h=3, gamma=.05)
    hit = []
    for s in rng.standard_normal(3000):
        lo, hi = a.issue_state()
        hit.append(lo <= s <= hi)
        a.observe(s, (lo, hi))
    assert abs(np.mean(hit[500:]) - .8) < .05
    with pytest.raises(ValueError):
        AcMCP(h=2.5)
    uu = rng.random(400)
    t = np.arange(400) * 10
    tab = replay_online_quality(uu, t, t + 1, np.ones(400, int), methods=("noop", "conformal_pid"), targets=(.8,))
    assert abs(tab["methods"]["noop"][.8]["coverage"] - .8) < .06
    assert "interval_score_pit" in tab["methods"]["conformal_pid"][.8]


def test_linear_zero_is_a_default_candidate():
    from rmf import decision as D
    assert "linear_zero" in D.DEFAULT_EXPECTED_CANDIDATES


def test_v3_online_calibration_bugs():
    from rmf import online_calibration as O
    # BUG-01: direct PID delayed feedback against issued levels, idempotent ledger
    p = O.ConformalPIDCalibrator(kp=.02, ki=0)
    p.update_matured([.95, .905], [0, 1], [5, 6], 10, issued=[.8, .8], forecast_ids=["a", "b"])
    assert p.level() == pytest.approx(.832)
    q = p.q
    for _ in range(10):
        p.update_matured([.95, .905], [0, 1], [5, 6], 10, issued=[.8, .8], forecast_ids=["a", "b"])
    assert p.q == q and p.n == 2
    with pytest.raises(ValueError, match="different outcome"):
        p.update_matured([.5], [0], [5], 10, issued=[.8], forecast_ids=["a"])
    # BUG-06: invalid tickets and hyperparameters refused, no broadcasting
    with pytest.raises(ValueError):
        O.ConformalPIDCalibrator().update_weighted([.99], 1., issued=float("nan"))
    with pytest.raises(ValueError):
        O.MultiQTCalibrator(targets=(.5, .8, .95)).update_weighted([.9], 1., issued=[.8])
    for bad in (dict(gammas=()), dict(eta=float("nan")), dict(target=1.2)):
        with pytest.raises(ValueError):
            O.AgACICalibrator(**bad)
    # BUG-02/03: signed tracker never crosses, singular data does not crash
    t = O.SignedResidualLagTracker(init=0.)
    lo, hi = t.observe(0.)
    assert lo <= hi
    t2 = O.SignedResidualLagTracker(h=2, ridge=1e-9, warmup=1)
    for _ in range(20):
        lo, hi = t2.observe(0.)
    assert lo <= hi and np.isfinite([lo, hi]).all()
    with pytest.raises(ValueError):
        O.SignedResidualLagTracker(ridge=0.)
    # BUG-04: MultiQT same-maturity batch is order-free
    def run(order):
        u = np.r_[np.linspace(.4, .99, 20)[order], .5]
        a = np.r_[np.zeros(20, int), 10]
        la = np.r_[np.full(20, 5), 15]
        r = O.replay_online_coverage(u, a, la, np.ones(21, int), method="multiqt", targets=(.5, .501, .502))
        return [r["issued_level"][t][-1] for t in (.5, .501, .502)]
    assert run(np.arange(20)) == run(np.arange(20)[::-1])
    # BUG-05: tail replay and quality validate every input
    for bad in ([0], [1.9], [-4]):
        with pytest.raises(ValueError):
            O.replay_tail_transport([.5], [.5], [0], [1], bad)
    with pytest.raises(ValueError):
        O.replay_online_quality([.5], [5], [1], [1], methods=("noop",))
    with pytest.raises(ValueError):
        O.replay_online_quality([.5], [0], [1], [1], methods=("static",))
    assert O.replay_online_quality([.5], [0], [1], [1], methods=("noop",), score_from=99)["status"] == "NO_SUPPORT"
    # R-01: one step per maturity time, not per asset
    lv = []
    for n in (1, 100, 1000):
        c = O.CentralPITAutocorrTracker(target=.8, gamma=.02)
        c.update_batch(np.full(n, .999), np.full(n, .8))
        lv.append(c.level())
    assert lv[0] == lv[1] == lv[2] == pytest.approx(.816)
    # R-04: versioned name accepted
    assert O.replay_online_coverage([.5, .6], [0, 1], [1, 2], [1, 1], method="central_pit_autocorr_v1")["n"] == 2


def test_v3_equal_all_and_paired_stats():
    from rmf import calibration as C, stat_tests as S
    w = C.EqualAllWeights().bind("P", [(0, 1), (1, 1)])
    assert np.isnan(w.balanced({("P", 0, 1): .1})) and w.incomplete == {"P": [("P", 1, 1)]}
    assert w.balanced({("P", 0, 1): .1, ("P", 1, 1): .3, ("P", 999, 999): .9}) == pytest.approx(.2)
    with pytest.raises(ValueError):
        C.EqualAllWeights().cells("unbound")
    with pytest.raises(ValueError):
        S.diebold_mariano([.1, .2, .3], [.2])
    with pytest.raises(ValueError):
        S.pesaran_timmermann([1, -1, 1], [1])
    with pytest.raises(ValueError):
        S.giacomini_white(np.arange(4.), np.zeros(4), instruments=np.ones((2, 2)))
    with pytest.raises(ValueError):
        S.pbo(np.random.default_rng(0).random((2, 3)), n_splits=8)
    assert S.diebold_mariano([1., 1.], [0., 0.])["status"] == "UNRESOLVED_CONSTANT"


def test_v4_bug_round():
    import torch
    from rmf import online_calibration as O, calibration as C, stat_tests as S, core_research as R
    from rmf.dist import tmm_crps
    # B01: tickets mandatory; same id + different issued level is a conflict
    p = O.ConformalPIDCalibrator(kp=.02, ki=0)
    with pytest.raises(ValueError):
        p.update_matured([.95], [0], [5], 10)
    p.update_matured([.95], [0], [5], 10, issued=[.8], forecast_ids=["a"])
    with pytest.raises(ValueError):
        p.update_matured([.95], [0], [5], 10, issued=[.7], forecast_ids=["a"])
    # B02: nested published levels for independent trackers
    rng = np.random.default_rng(28)
    u = rng.random(300)
    t = np.arange(300)
    tg = (.5, .501, .502, .8, .81, .95)
    for m in ("acmcp", "conformal_pid", "agaci", "central_pit_autocorr_aw_v1"):
        r = O.replay_online_coverage(u, t, t + 5, np.full(300, 5), method=m, targets=tg)
        L = np.array([r["issued_level"][x] for x in tg])
        assert (np.diff(L, axis=0) >= -1e-15).all(), m
    # B03: multiqt_phase same-maturity order-free
    def run(order):
        uu = np.r_[np.linspace(.4, .99, 20)[order], .5]
        a = np.r_[np.zeros(20, int), 10]
        la = np.r_[np.full(20, 5), 15]
        rr = O.replay_online_coverage(uu, a, la, np.ones(21, int), method="multiqt_phase", targets=(.5, .501, .502))
        return [rr["issued_level"][x][-1] for x in (.5, .501, .502)]
    assert run(np.arange(20)) == run(np.arange(20)[::-1])
    # B04: anti-windup arm stays bounded under a stale-miss backlog
    c = O.CentralPITAutocorrTracker(target=.8, q_bound=.05)
    for _ in range(100):
        c.update_batch([1.], [.8])
    assert c.q <= 1.05
    # B05: transport validation, ledger, reserved key, scalar update
    for bad in (dict(prior=0), dict(bins=1), dict(decay=0)):
        with pytest.raises(ValueError):
            O.OnlinePITTransport(**bad)
    tr = O.OnlinePITTransport()
    tr.update_matured([.3], [0], [1], 5, forecast_ids=["x"])
    tr.update_matured([.3], [0], [1], 5, forecast_ids=["x"])
    assert tr.n == 1
    tt = O.OnlineTailTransport()
    with pytest.raises(ValueError):
        tt.update([.1, .2], 1)
    # B06: noop shares validation; unknown methods refused
    with pytest.raises(ValueError):
        O.replay_online_quality([.5], [0], [1], [1], methods=("noop",), d=-1)
    with pytest.raises(ValueError):
        O.replay_online_quality([.5], [0], [1], [1], methods=("noop",), group=["a", "b"])
    with pytest.raises(ValueError):
        O.replay_online_quality([.5], [0], [1], [1], methods=("nope",))
    # B07/B08: unknown panel ignored, rebind idempotent, bad grids refused
    w = C.EqualAllWeights().bind("P", [(0, 1)])
    assert w.balanced({("P", 0, 1): .1, ("UNKNOWN", 0, 1): .9}) == pytest.approx(.1) and w.unknown == ["UNKNOWN"]
    w.bind("P", [(0, 1)])
    assert w.table == {("P", 0, 1): 1.0} and w.cells("P") == [(0, 1)]
    for grid in ([], [(0, 1), (0, 1)], [(-1, 1)], [(0, 0)], [(0, 1.5)]):
        with pytest.raises(ValueError):
            C.EqualAllWeights().bind("P", grid)
    assert np.isnan(C.EqualAllWeights().balanced({("P", 0, 1): .1}))
    # B09/B10: singular GW unresolved; strict h; MCS / CPCV validation
    assert S.giacomini_white(np.ones(10), np.zeros(10), instruments=np.ones((10, 1)))["status"] == "UNRESOLVED_SINGULAR"
    with pytest.raises(ValueError):
        S.giacomini_white(np.arange(10.), np.zeros(10), h=1.9)
    with pytest.raises(ValueError):
        S.model_confidence_set(rng.random((30, 3)), alpha=2)
    with pytest.raises(ValueError):
        S.cpcv_splits(2, n_groups=6, k_test=2)
    # B11: Student-t CRPS keeps growing beyond the grid
    one = lambda y: float(tmm_crps(torch.zeros(1, 1, dtype=torch.float64), torch.zeros(1, 1, dtype=torch.float64),
                                   torch.ones(1, 1, dtype=torch.float64), torch.full((1, 1), 3., dtype=torch.float64),
                                   torch.tensor([float(y)], dtype=torch.float64))[0])
    assert one(1000) > one(100) + 800 > one(10) + 800
    # causal zero rate ignores unmatured outcomes
    p0 = R.causal_zero_rate([0, 0, 1], ["k"] * 3, [10, 20, 30], [15, 25, 35], prior_rows=1)
    assert p0.tolist() == [0., .5, 2 / 3]


def test_hurdle_law_on_api_prediction():
    from rmf.api import Prediction
    from rmf.forecast import Forecast, STATUS_OK
    f = Forecast("id", "m", "dv", "lv", "sv", "cv", "S", 0, 0, 0, 1., 0, "USD", "close", 0, 1, 60., "target_bars",
                 STATUS_OK, weights=[1.], loc=[0.001], scale=[0.01])
    pr = Prediction(f, "live", numbers={"p_up": .54, "p_down": .46})
    assert pr.hurdle_probabilities() is None                    # no causal zero rate known
    hp = pr.hurdle_probabilities(.2)
    assert hp["p_zero"] == pytest.approx(.2) and sum(hp[k] for k in ("p_up", "p_zero", "p_strict_down")) == pytest.approx(1)
    assert hp["p_up"] / (hp["p_up"] + hp["p_strict_down"]) == pytest.approx(.5398, abs=1e-3)
    law = pr.hurdle_law(.2)
    assert float(law.cdf(0.)[0]) - float(law.cdf_left(0.)[0]) == pytest.approx(.2)
    with pytest.raises(ValueError):
        pr.hurdle_law(1.)


def test_rank_warning_is_quiet_under_rotate_sync():
    import warnings
    from rmf import config as C
    msg = "rank loss is mostly 0"
    base = {"train.w_rank": .02, "train.rank_batch_repair": False, "train.temporal_batches": False}
    for phase, expect in (("fixed", True), ("rotate_sync", False)):
        flat = {**base, "train.anchor_phase": phase}
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            C._cross_checks({"train": {k.split(".", 1)[1]: v for k, v in flat.items()}}, flat)
        assert any(msg in str(w.message) for w in rec) is expect
