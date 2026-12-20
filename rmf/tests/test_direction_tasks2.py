"""CausalSRS, branch consistency, factor contrast, direction stage start, fast-location EMA,
selection direction metrics, composite read-out acceptance, REL residual-IC Stage C, zero-anchored conformal map,
Brier forward gate, MultiQT / online replay / sidecar method, Giacomini-White and tail calibration."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from test_latvora_v2 import v2_store  # noqa: F401  (fixture)
from test_loc_signals import SU, _its, _nb, _net, rel_world  # noqa: F401  (fixture)

from rmf.models import dir_core as DC
from rmf.models.net import NetConfig
from rmf.trainer import batch_to_torch

CORE = dict(dir_core="dual_stream", dir_temporal_tcd=True, dir_odd_equivariant=True, dir_horizon_band=True,
            dir_core_experts=2)


def _perturb(core, scale=0.3, seed=5):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in core.zero_init_params():
            p.copy_(torch.randn(p.shape, generator=g) * scale)


def _series(b=6, lp=80, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, lp, generator=g), torch.rand(b, lp, generator=g) > 0.1


def test_new_keys_hash_neutral():
    from rmf import config as C
    from rmf.trainer import CAL_ARTIFACT_NEUTRAL, OPTIONAL_TRAIN_ARTIFACT_DEFAULTS
    d = C.load_config()
    new = {"net": {"dir_core_srs": False, "regime_loc_split": False},
           "train": {"lambdarank_beta_neutral": False, "dir_stage_lr": 0.0, "ema_loc_decay": 0.9, "w_branch_cons": 0.0, "w_factor_cl": 0.0,
                     "factor_cl_shift": 5, "factor_cl_temperature": 0.2, "selection_direction_metrics": False,
                     "loc_readout_accept_metric": "scrps", "rel_fit_direction_lbfgs": False},
           "calibration": {"preserve_zero_prob": False, "forward_gate_brier": False, "forward_gate_brier_tol": 0.0,
                           "online_method": "none"}}
    stripped = copy.deepcopy(d)
    for sec, kv in new.items():
        for k, v in kv.items():
            assert d[sec][k] == v and C.HASH_NEUTRAL_DEFAULTS[f"{sec}.{k}"] == v, k
            if sec == "train":
                assert OPTIONAL_TRAIN_ARTIFACT_DEFAULTS[k] == v, k
            if sec == "calibration":
                assert CAL_ARTIFACT_NEUTRAL[k] == v, k
            stripped[sec].pop(k)
    assert C.config_hash(d) == C.config_hash(stripped)


# ------------------------------------------------------------------------------------------------------------- CausalSRS
def test_srs_odd_causal_and_contract(rel_world):
    z, obs = _series()
    cfg = NetConfig(**{**SU, "mode": "self", **CORE, "dir_core_srs": True})
    core = DC.DirectionCore(cfg, "self")
    _perturb(core)
    q = torch.tensor([[0.0, 1.0], [0.0, 21.0]]).expand(6, 2, 2).contiguous()
    lg, mu, sg = torch.zeros(6, 2, 2), torch.tensor([-0.5, 0.5]).expand(6, 2, 2), torch.ones(6, 2, 2)
    run = lambda zz: core({"tgt_pair_z": zz, "tgt_pair_obs": obs, "queries": q}, None, lg, mu, sg)[0]  # noqa: E731
    d1, d2 = run(z), run(-z)
    assert d1.abs().max() > 1e-4 and torch.allclose(d2, -d1, atol=1e-5)         # sign selection is even
    s1 = core.srs(z, obs)
    z2 = z.clone(); z2[:, -1] += 2.0
    assert not torch.allclose(core.srs(z2, obs), s1)                              # the newest patch is read
    z3 = z.clone(); z3[:, :3] += 5.0                                              # bars outside every patch
    r = (z.shape[-1] - DC.SRS_PATCH) % DC.SRS_STRIDE
    if r >= 3:
        assert torch.equal(core.srs(z3, obs), s1)
    w = rel_world
    base = _net(w, mode="self", head_shape="pooled", loc_own=True, **CORE, **SU)
    on = _net(w, mode="self", head_shape="pooled", loc_own=True, **CORE, dir_core_srs=True, **SU)
    assert not any(".srs." in k for k in base.state_dict())
    for k, v in base.state_dict().items():                                        # every earlier draw is kept
        assert torch.equal(on.state_dict()[k], v), k
    with pytest.raises(ValueError, match="dual_stream"):
        _net(w, mode="self", head_shape="pooled", dir_core_srs=True, **SU)


def test_branch_consistency_and_factor_contrast(rel_world):
    w = rel_world
    net = _net(w, mode="relational", head_shape="pooled", loc_own=True, dir_core_xs="market_gated", **CORE, **SU).train()
    _perturb(net.dir_core)
    net.dir_core.cons_on = True
    tb = batch_to_torch(_nb(w, _its(w, n=24)), "cpu")
    net(tb)
    c = net.dir_core.last_cons
    assert c is not None and torch.isfinite(c) and float(c) > 0.0
    g = torch.autograd.grad(c, [p for p in net.dir_core.parameters() if p.requires_grad], allow_unused=True)
    assert any(x is not None and float(x.abs().max()) > 0 for x in g)
    fc = net.dir_core.factor_contrastive(tb, None, shift=5, temperature=0.2)
    assert torch.isfinite(fc)
    if float(fc) > 0.0:
        gx = torch.autograd.grad(fc, list(net.dir_core.xs.parameters()), allow_unused=True)
        assert any(x is not None for x in gx)
    self_net = _net(w, mode="self", head_shape="pooled", loc_own=True, **CORE, **SU)
    with pytest.raises(ValueError, match="market_gated"):
        self_net.dir_core.factor_contrastive(tb, None)


# --------------------------------------------------------------------------------------------------- training options
TRAIN2 = dict(net__dir_core="dual_stream", net__dir_temporal_tcd=True, net__dir_odd_equivariant=True,
              net__dir_core_srs=True, net__dir_core_experts=2, train__w_branch_cons=0.1, train__dir_stage_epochs=1,
              train__dir_stage_lr=5e-4, train__ema_decay=0.99, train__ema_dir_mode="fast_loc",
              train__selection_direction_metrics=True)


def test_second_pass_training_runs_and_resumes(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import trainer
    store, _ = v2_store
    res = trainer.train(_train_cfg(mode="self", epochs=2, **TRAIN2), tmp_path / "a", device="cpu", weights=V2_WEIGHTS,
                        store=store)
    assert np.isfinite(res["selection"]["raw_score"])
    h = res["history"]
    assert "selection_direction" in h[0]
    cell = next(iter(h[0]["selection_direction"].values()))
    assert {"brier", "mcb", "dsc", "unc", "auc"} <= set(cell)
    assert abs(cell["brier"] - (cell["mcb"] - cell["dsc"] + cell["unc"])) < 1e-9
    assert h[1].get("dir_stage") and h[1].get("dir_stage_start", {}).get("lr") == 5e-4
    trainer.train(_train_cfg(mode="self", epochs=2, **TRAIN2), tmp_path / "r", device="cpu", weights=V2_WEIGHTS,
                  store=store, hooks={"stop_after_epoch": 1})
    rr = trainer.train(_train_cfg(mode="self", epochs=2, **TRAIN2), tmp_path / "r", device="cpu", weights=V2_WEIGHTS,
                       store=store, resume=True)
    assert rr["model_id"] == res["model_id"]


def test_factor_cl_needs_the_cross_sectional_core(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import trainer
    from rmf.trainer import TrainingError
    store, _ = v2_store
    with pytest.raises(TrainingError, match="w_factor_cl"):
        trainer.train(_train_cfg(mode="self", epochs=1, net__dir_core="dual_stream", train__w_factor_cl=0.1),
                      tmp_path / "x", device="cpu", weights=V2_WEIGHTS, store=store)


def test_fast_loc_ema_undoes_the_shared_step():
    from rmf.trainer import WeightEMA
    net = torch.nn.Linear(3, 1)
    ema = WeightEMA(net, 0.99)
    for _ in range(30):
        ema.update(net)
    prev = {k: v.clone() for k, v in ema.shadow.items()}
    with torch.no_grad():
        net.weight.add_(1.0)
    ema.update(net)
    d = min(ema.decay, (1.0 + ema.n - 1) / (10.0 + ema.n - 1))
    s = ema.shadow["weight"]
    rec = (s - (1.0 - d) * net.weight.detach()) / d
    assert torch.allclose(rec, prev["weight"], atol=1e-6)


def test_selection_brier_decomposition_identity():
    from rmf.trainer import _brier_decomposition
    rng = np.random.default_rng(0)
    p = rng.uniform(0.3, 0.7, 500)
    y = (rng.uniform(size=500) < p).astype(float)
    r = _brier_decomposition(p, y)
    assert r["mcb"] >= -1e-12 and r["dsc"] >= -1e-12
    assert abs(r["brier"] - (r["mcb"] - r["dsc"] + r["unc"])) < 1e-12


# -------------------------------------------------------------------------------------------------- REL residual IC
def test_rel_residual_ic_stage_c_toy():
    from rmf import relational as R
    n, q, k = 240, 1, 2
    gen = torch.Generator().manual_seed(3)
    asof = torch.arange(n) // 8
    x = torch.randn(n, generator=gen)
    y = (0.4 * x + 0.9 * torch.randn(n, generator=gen) + 2.0 * (asof % 3 - 1)).unsqueeze(-1)   # cohort-common term
    lg, mu, sg = torch.zeros(n, q, k), torch.zeros(n, q, k), torch.ones(n, q, k)
    cache = {"logits": lg, "mu": mu, "sigma": sg, "pair": R.crps_pair(lg, mu, sg), "f": torch.zeros(n, q),
             "scale": torch.ones(n, q), "y": y, "valid": torch.ones(n, q, dtype=torch.bool), "asof": asof,
             "group": torch.zeros(n, dtype=torch.long)}
    yt = R.cohort_residual_target(cache, cache["valid"])
    for a in range(int(asof.max()) + 1):
        assert abs(float(yt[asof == a].sum())) < 1e-4                   # centred within each cohort
    lb = {"lr": 1.0, "max_iter": 40, "max_eval": 60, "history_size": 10, "line_search_fn": "strong_wolfe"}
    fits = {}
    for icw in (0.0, 1.0):
        loc = {"bound": 0.5, **({"ic_weight": icw} if icw else {})}
        R.fit_loadings(cache, x[:, None], torch.zeros(n, dtype=torch.long), torch.ones(q, 1), n_fit_groups=1,
                       clip=1.0, w_nll=1.0, w_crps=0.0, l2=1e-3, dev=torch.device("cpu"), lbfgs=lb, location=loc)
        assert "ytil" not in loc
        fits[icw] = float(loc["P"][0, 0, 0])
    assert fits[1.0] > fits[0.0] > -1e-6


# --------------------------------------------------------------------------------------------------- calibration
def test_zero_anchored_map_and_conformal_candidates():
    from rmf import calibration as C
    rng = np.random.default_rng(1)
    u = rng.uniform(size=800) ** 1.4
    uk, g = C.pit_ecdf_map_zero_anchored(u, 41, 50.0)
    assert g[20] == 0.5 and g[0] == 0.0 and g[-1] == 1.0 and np.all(np.diff(g) > 0)
    with pytest.raises(C.CalibrationError, match="knot at 1/2"):
        C.pit_ecdf_map_zero_anchored(u, 40, 50.0)


def test_forward_gate_brier_fields():
    from rmf import calibration as C
    rng = np.random.default_rng(2)
    n = 3000
    asof = np.sort(rng.integers(0, 300, n)).astype(np.int64) * 86_400_000_000_000
    w = np.full((n, 2), 0.5)
    mu = np.stack([np.full(n, -0.2), np.full(n, 0.3)], 1)
    sg = np.ones((n, 2))
    z = rng.normal(size=n) * 1.4
    span = [int(asof.min()), int(asof.max()) + 1]
    kw = dict(bounds=(0.5, 2.0), fit_span=span, loss="crps", forward_gate=True, asof=asof, label_avail=asof + 1,
              min_rows=50)
    a = C.fit_sigma_scale(w, mu, sg, z, np.ones(n, int), np.ones(n, int), [(1, 1)], **kw)
    b = C.fit_sigma_scale(w, mu, sg, z, np.ones(n, int), np.ones(n, int), [(1, 1)], forward_gate_brier_tol=1e9, **kw)
    assert a["knots"][0]["scale"] == b["knots"][0]["scale"]
    gb = b["knots"][0]["gate"]
    assert "holdout_brier_before" in gb and "holdout_brier_before" not in a["knots"][0]["gate"]


# ---------------------------------------------------------------------------------------------------- online coverage
def test_multiqt_monotone_and_replay_causal():
    from rmf.online_calibration import MultiQTCalibrator, replay_online_coverage
    rng = np.random.default_rng(0)
    m = MultiQTCalibrator(gamma=0.05)
    for u in rng.uniform(size=500):
        m.update_weighted(u, 1.0)
        assert np.all(np.diff(m.levels()) >= 0)
    n = 400
    a = np.arange(n, dtype=np.int64) * 10
    u = rng.uniform(size=n) ** 1.3
    base = replay_online_coverage(u, a, a + 25, np.ones(n, int), method="multiqt")
    u2 = u.copy(); u2[-1] = 0.5                                                     # the last row's own outcome
    alt = replay_online_coverage(u2, a, a + 25, np.ones(n, int), method="multiqt")
    assert base["mean_level"] == alt["mean_level"]                                  # never used before it is scored
    with pytest.raises(ValueError, match="after asof"):
        replay_online_coverage(u, a, a, np.ones(n, int))


def test_sidecar_method_roundtrip():
    from rmf.online_sidecar import OnlineCalibrationSidecar
    for method in ("multiqt", "conformal_pid"):
        s = OnlineCalibrationSidecar(method=method)
        rng = np.random.default_rng(1)
        for i, u in enumerate(rng.uniform(size=60) ** 1.5):
            s.record(1, 1, float(u), i)
        s.advance(100)
        t = OnlineCalibrationSidecar.from_json(s.to_json())
        assert t.method == method and t.level(1, 1) == pytest.approx(s.level(1, 1))
    assert "method" not in OnlineCalibrationSidecar().to_json()


def test_giacomini_white_and_tail_calibration():
    from scipy.stats import norm
    from rmf.signal_significance import giacomini_white, tail_calibration
    rng = np.random.default_rng(4)
    ps = [giacomini_white(rng.normal(size=250), 1)["p"] for _ in range(200)]
    assert 0.01 < np.mean(np.array(ps) < 0.05) < 0.12
    assert giacomini_white(rng.normal(size=250) + 0.4, 1)["p"] < 1e-3
    y = rng.normal(size=20000)
    ok = tail_calibration(norm.cdf(y), np.full(y.size, norm.cdf(1.2816)), y, 1.2816)
    assert abs(ok["rate_predicted"] - ok["rate_realised"]) < 0.01 and ok["severity_ks"] < 0.05
    bad = tail_calibration(norm.cdf(y / 1.5), np.full(y.size, norm.cdf(1.2816 / 1.5)), y, 1.2816)
    assert bad["severity_ks"] > ok["severity_ks"]


def test_composite_readout_acceptance_rule():
    from rmf.trainer import READOUT_SCRPS_TOL, readout_accept
    assert readout_accept(0.5, 0.5) and not readout_accept(0.5, 0.50001)
    tol = 0.5 * READOUT_SCRPS_TOL
    assert readout_accept(0.5, 0.5 * (1 + tol), 0.25, 0.249, composite=True)          # Brier gain, sCRPS in tolerance
    assert not readout_accept(0.5, 0.5 * (1 + 3 * READOUT_SCRPS_TOL), 0.25, 0.2, composite=True)
    assert not readout_accept(0.5, 0.49, 0.25, 0.25, composite=True)                   # no Brier gain


# ------------------------------------------------------------------------------------------- remaining items (3rd pass)
def test_directed_scale_free_ridge():
    from rmf import directed_rel as DR
    rng = np.random.default_rng(0)
    a, x = rng.normal(size=40), rng.normal(size=40)
    y = 0.6 * x + 0.8 * rng.normal(size=40)
    c1 = DR._partial_coefficient(a, x, y)
    small = DR._partial_coefficient(0.1 * a, 0.1 * x, 0.1 * y)
    assert abs(small) < 0.5 * abs(c1)                                    # constant RIDGE crushes a low-vol edge
    f1 = DR._partial_coefficient(a, x, y, DR.RIDGE_FRAC)
    f2 = DR._partial_coefficient(0.1 * a, 0.1 * x, 0.1 * y, DR.RIDGE_FRAC)
    assert f1 == pytest.approx(f2, rel=1e-9) and abs(f1) > 0.3
    m = np.ones((1, 40), bool)
    v = DR._partial_coef_vec(m, 0.1 * a[None], 0.1 * x[None], 0.1 * y[None], DR.RIDGE_FRAC)
    assert v[0] == pytest.approx(f2, rel=1e-9)
    sums = [np.array([float(t)]) for t in (40, a.sum(), x.sum(), y.sum(), a @ a, a @ x, a @ y, x @ x, y @ y, x @ y)]
    assert DR._partial_coef_sums(*sums, ridge_frac=DR.RIDGE_FRAC)[0] == pytest.approx(f1, rel=1e-9)
    assert DR._partial_coef_sums(*sums)[0] == pytest.approx(c1, rel=1e-9)
    assert set(DR.SF_STATS) <= set(DR.STATS) and all("_sf" in n for n in DR.SF_STATS)
    from rmf import config as C
    from rmf.models.xs import UNSIGNED_REL_STATS
    assert set(DR.SF_STATS) <= set(C.REL_STATS_OPTIONAL)
    assert {"lead1_sf_strength", "lead2_sf_coverage"} <= UNSIGNED_REL_STATS


def test_sign_consistent_direction_shift():
    from rmf import dist as D
    from rmf.direction_calibration import shift_direction_probability
    lg = np.log(np.array([[0.9, 0.1]] * 3))
    mu = np.array([[0.3, -4.0]] * 3)                                     # median > 0 but mean < 0
    sg = np.ones((3, 2))
    tgt = np.array([0.6, 0.5, 0.4])
    _, m0, _ = shift_direction_probability(lg, mu, sg, tgt)
    _, m1, _ = shift_direction_probability(lg, mu, sg, tgt, sign_consistent=True)
    w = np.exp(lg)
    for m in (m1,):
        e = (w * m).sum(-1)
        p = D.gmm_prob_above_np(lg, m, sg, np.zeros(3))
        assert np.all((e > 1e-9) == (p > 0.5 + 1e-9)) or np.all(np.abs(e) < 1e-6) or np.all(np.abs(p - .5) < 1e-6)
        assert np.all(np.sign(e) * np.sign(p - 0.5) >= -1e-12) or np.all((np.abs(e) < 1e-6) | (np.abs(p - .5) < 1e-6))
    e0 = (w * m0).sum(-1); p0 = D.gmm_prob_above_np(lg, m0, sg, np.zeros(3))
    assert np.any(np.sign(e0) != np.sign(p0 - 0.5))                     # the default law was inconsistent
    _, m2, _ = shift_direction_probability(lg, mu, sg, D.gmm_prob_above_np(lg, mu, sg, np.zeros(3)), sign_consistent=True)
    assert np.array_equal(m2, mu)                                        # identity target stays bit-exact
    mixed = tgt.copy()
    mixed[1] = D.gmm_prob_above_np(lg, mu, sg, np.zeros(3))[1]
    _, together, _ = shift_direction_probability(lg, mu, sg, mixed, sign_consistent=True)
    np.testing.assert_array_equal(together[1], mu[1])
    np.testing.assert_array_equal(together[[0, 2]], m1[[0, 2]])


def test_beta_neutral_target():
    from rmf.rank_loss import beta_neutral_target
    g = torch.Generator().manual_seed(0)
    b, lp = 8, 60
    mkt = torch.randn(lp, generator=g)
    betas = torch.tensor([0.5, 1.0, 1.5, 2.0, 0.5, 1.0, 1.5, 2.0])
    hist = betas[:, None] * mkt[None] + 0.05 * torch.randn(b, lp, generator=g)
    obs = torch.ones(b, lp, dtype=torch.bool)
    y = torch.randn(b, 1, generator=g)
    gid = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]).unsqueeze(-1)
    valid = torch.ones(b, 1, dtype=torch.bool)
    t = beta_neutral_target(y, valid, gid, hist, obs)
    for c in (0, 1):
        sl = slice(4 * c, 4 * c + 4)
        mb = betas[sl].mean()
        lam = lp / (lp + 20.0)
        exp_beta = lam * betas[sl] / mb + (1 - lam)
        assert torch.allclose(t[sl, 0], y[sl, 0] - exp_beta * y[sl, 0].mean(), atol=0.03)
    same = beta_neutral_target(y, valid, gid, mkt.expand(b, lp).clone(), obs)        # every beta = 1
    for c in (0, 1):
        sl = slice(4 * c, 4 * c + 4)
        assert torch.equal(torch.argsort(same[sl, 0]), torch.argsort(y[sl, 0]))
    invalid = beta_neutral_target(y, torch.zeros_like(valid), gid, hist, obs)
    assert torch.equal(invalid, y)


def test_regime_loc_split_contract(rel_world):
    from rmf.trainer import _is_loc_param
    w = rel_world
    base = _net(w, mode="self", head_shape="pooled", regime_head=True, **SU)
    on = _net(w, mode="self", head_shape="pooled", regime_head=True, regime_loc_split=True, **SU)
    extra = set(on.state_dict()) - set(base.state_dict())
    assert extra and all(k.startswith("regime_mod.loc_experts.") for k in extra)
    for k, v in base.state_dict().items():
        assert torch.equal(on.state_dict()[k], v), k
    tb = batch_to_torch(_nb(w, _its(w, n=16)), "cpu")
    with torch.no_grad():
        a, b = base(tb), on(tb)
    for k in ("logits", "mu", "sigma"):
        assert torch.equal(a[k], b[k]), k
    assert _is_loc_param("regime_mod.loc_experts.experts.0.weight") and not _is_loc_param("regime_mod.experts.experts.0.weight")
    with pytest.raises(ValueError, match="regime_loc_split needs regime_head"):
        _net(w, mode="self", head_shape="pooled", regime_loc_split=True, **SU)


def test_beta_neutral_lambdarank_and_regime_split_train(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import trainer
    store, _ = v2_store
    res = trainer.train(_train_cfg(mode="self", epochs=1, train__w_lambdarank_ic=0.2, train__lambdarank_beta_neutral=True,
                                   net__regime_head=True, net__regime_loc_split=True, train__loc_lr_mult=2.0),
                        tmp_path / "bn", device="cpu", weights=V2_WEIGHTS, store=store)
    assert np.isfinite(res["selection"]["raw_score"])
