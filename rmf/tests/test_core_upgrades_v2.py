"""Core upgrades v2: regime-head symmetry break and causal regime vector v2, exact SQF GPD tails,
Muon zero-init routing / NorMuon, conditional skew, GRPO-SimPO, linear_zero, option checks. Short tests."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from test_latvora_v2 import v2_store  # noqa: F401  (fixture)


def test_regime_head_breaks_symmetry_and_vector_v2_is_causal():
    from rmf.models.regime_head import RegimeHead, regime_vector
    torch.manual_seed(0)
    h = RegimeHead(4, n_experts=3)
    r = torch.randn(32, 6)
    mu, sg = torch.randn(32, 2, 4), torch.rand(32, 2, 4) + 0.5
    m2, s2, _ = h(r, mu, sg)
    assert torch.equal(m2, mu) and torch.equal(s2, sg)                  # exactly unchanged at step 0
    opt = torch.optim.SGD(h.parameters(), lr=0.5)
    for step in range(2):
        opt.zero_grad()
        m2, s2, _ = h(r, mu, sg)
        (m2.pow(2).sum() + (s2 - 1).pow(2).sum() + m2[..., 0].sum()).backward()
        if step == 1:
            assert float(h.gate.weight.grad.norm()) > 0.0                # the gate learns from step 2
        opt.step()
    w = [e.weight for e in h.experts.experts]
    assert not torch.equal(w[0], w[1])                                   # experts differ
    # v2: unobserved last bars give no artificial vol shock; Gaussian noise gives no jump
    x = torch.randn(64, 96)
    m = torch.ones(64, 96, dtype=torch.bool)
    m[:, -6:] = False
    v1, v2 = regime_vector(x, m), regime_vector(x, m, version=2)
    assert float(v1[:, 0].min()) < -10.0 and float(v2[:, 0].abs().max()) < 2.0
    assert torch.isfinite(v2).all() and float(regime_vector(x, torch.ones_like(m), version=2)[:, 1].mean()) < 0.15
    x2 = x.clone()
    x2[:, -6:] = 1e6                                                     # masked values are never read
    assert torch.equal(regime_vector(x2, m, version=2), v2)


def test_sqf_tails_closed_form_es_le_var_and_xi_gradient():
    from rmf.fast_crps import _gpd_tail_crps, gpd_tail_quantile, sqf_var_es
    tau = torch.linspace(0.02, 0.98, 9, dtype=torch.float64)
    q = torch.sort(torch.randn(3, 9, dtype=torch.float64), -1).values
    for xi in (0.0, 1e-8, 1e-4, 0.15, 0.35):
        for al in (0.005, 0.01, 0.02, 0.05, 0.10):
            v, es = sqf_var_es(tau, q, al, lo_xi=torch.full((3,), xi, dtype=torch.float64))
            assert bool((es <= v + 1e-12).all())
    v, es = sqf_var_es(tau, torch.full((1, 9), -2.0, dtype=torch.float64), 0.05)
    assert torch.allclose(v, es) and torch.allclose(v, torch.tensor([-2.0], dtype=torch.float64))
    xi = torch.zeros((), dtype=torch.float64, requires_grad=True)
    gpd_tail_quantile(torch.tensor(0.005, dtype=torch.float64), 0.02, torch.tensor(-1.0, dtype=torch.float64),
                      0.3, xi).backward()
    assert float(xi.grad) != 0.0                                         # no dead gradient at xi = 0
    xi2 = torch.zeros((), dtype=torch.float64, requires_grad=True)
    c = _gpd_tail_crps(0.02, torch.tensor(-1.0, dtype=torch.float64), torch.tensor(-3.0, dtype=torch.float64),
                       torch.tensor(0.3, dtype=torch.float64), xi2)
    c.backward()
    assert torch.isfinite(xi2.grad) and float(xi2.grad) != 0.0
    u = np.linspace(np.log(1e-14), np.log(0.02), 200001)
    t = np.exp(u)
    Q = -1.0 - 0.3 * np.log(0.02 / t)
    assert abs(float(c) - np.trapezoid(2 * ((-3.0 < Q) - t) * (Q + 3.0) * t, u)) < 1e-6


def test_muon_routing_normuon_skew_grpo_and_linear_zero():
    from rmf.optim_muon import MuonHybrid, split_muon_groups
    from rmf.models.tailguard import apply_conditional_skew
    from rmf.rank_loss import grpo_simpo_direction_loss
    from rmf.decision import ExpectedReturnCalibration

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = torch.nn.Linear(32, 32)
            self.fusion = torch.nn.Module()
            self.fusion.mlp2 = torch.nn.Linear(32, 32)
            self.head = torch.nn.Module()
            self.head.shape_lin = torch.nn.Linear(32, 32)
    net = M()
    gr = split_muon_groups(net.parameters(), net)
    mu = {id(p) for g in gr if g["muon"] for p in g["params"]}
    assert mu == {id(net.enc.weight)}                                     # zero-init readouts / heads stay AdamW
    lin = torch.nn.Linear(32, 32, bias=False)
    xb = torch.randn(256, 32)
    yb = xb @ (torch.randn(32, 32) / 6).t()
    opt = MuonHybrid(split_muon_groups(lin.parameters(), lin), lr=0.02, weight_decay=0.0, variant="normuon")
    l0 = float(((lin(xb) - yb) ** 2).mean())
    for _ in range(100):
        opt.zero_grad()
        loss = ((lin(xb) - yb) ** 2).mean()
        loss.backward()
        opt.step()
    assert float(loss) < 0.3 * l0 and {"row_v", "rms_ema"} <= set(opt.state[lin.weight])
    # conditional skew keeps mean and variance; gamma = 0 is the identity
    lg, m, s = torch.randn(5, 3, 6), torch.randn(5, 3, 6), torch.rand(5, 3, 6) + 0.2
    w = torch.softmax(lg, -1)

    def mom(mm, ss):
        mean = (w * mm).sum(-1)
        return mean, (w * (ss ** 2 + (mm - mean[..., None]) ** 2)).sum(-1)
    m0, s0 = apply_conditional_skew(lg, m, s, torch.zeros(5, 3))
    assert torch.allclose(m0, m, atol=1e-6) and torch.allclose(s0, s, atol=1e-6)
    m1, s1 = apply_conditional_skew(lg, m, s, torch.full((5, 3), -0.35))
    a, b = mom(m, s), mom(m1, s1)
    assert torch.allclose(a[0], b[0], atol=1e-6) and torch.allclose(a[1], b[1], atol=1e-5)
    third = (w * ((m1 - b[0][..., None]) ** 3 + 3 * (m1 - b[0][..., None]) * s1 ** 2)).sum(-1)
    third0 = (w * ((m - a[0][..., None]) ** 3 + 3 * (m - a[0][..., None]) * s ** 2)).sum(-1)
    assert bool((third < third0).all())                                  # gamma < 0 moves skew left
    # GRPO-SimPO: invariant to a common market move, nonzero on a real cross-section
    torch.manual_seed(3)
    sc = torch.randn(12, 1, requires_grad=True)
    y = torch.randn(12, 1) * 0.02
    gid = torch.zeros(12, 1, dtype=torch.long)
    va = torch.ones(12, 1, dtype=torch.bool)
    l1 = grpo_simpo_direction_loss(sc, y, gid, va, 0.0027)
    l2 = grpo_simpo_direction_loss(sc, y + 0.05, gid, va, 0.0027)
    assert torch.allclose(l1, l2) and float(l1) > 0.0
    l1.backward()
    assert float(sc.grad.abs().sum()) > 0.0
    # linear_zero carries no calibration-period drift
    rng = np.random.default_rng(0)
    e = rng.normal(size=400)
    yy = 0.5 * e + 30.0 + rng.normal(size=400)                            # strong positive drift in the fit window
    cal = ExpectedReturnCalibration.fit(e, yy, np.arange(400) * 86_400_000_000_000, cost_bps=10.0,
                                        methods=("linear_zero",))
    assert cal.method == "linear_zero" and set(cal.params) == {"b"} and 0.0 <= cal.params["b"] <= 2.0
    assert cal.apply(np.array([0.0]))[0] == 0.0


def test_option_checks_and_short_training(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import config as C, trainer, update as U
    from rmf.models.net import NetConfig
    with pytest.raises(U.UpdateError):
        U.update_options({**U.UPDATE_DEFAULTS, "peft_mode": "dora", "lora_rank": 0})
    with pytest.raises(C.ConfigError):
        C.load_config(overrides={"train": {"w_sqf": 0.5}})
    with pytest.raises(ValueError):
        NetConfig(tailguard_mode="learned_t").validate()
    store, _ = v2_store
    res = trainer.train(_train_cfg(mode="self", epochs=1, net__regime_head=True, net__regime_vector_version=2,
                                   net__regime_loc_bound=0.35, net__conditional_skew=True,
                                   train__w_regime_balance=1e-3, train__w_cost_brier=0.1, train__cost_bps=27.0,
                                   train__optimizer="muon_hybrid", train__muon_variant="normuon",
                                   train__w_gmadl=0.1, train__dir_uncertainty_weighting=True),
                        tmp_path / "v2", device="cpu", weights=V2_WEIGHTS, store=store)
    assert res["model_id"]
    ck = torch.load(tmp_path / "v2" / "last.pt", weights_only=False)
    assert ck["dir_uw"].shape == (3,) and any("row_v" in s for s in ck["optimizer"]["state"].values())


def test_decision_fit_forwards_expected_methods_and_skew_gain():
    """1.25.1: DecisionCalibration.fit passes expected_methods on (1.25.0 dropped it); ConditionalSkew moves at the
    GAIN-scaled rate from its zero start."""
    from test_decision_profitability import COST, _rows
    from rmf import decision
    from rmf.models.tailguard import ConditionalSkew
    forecast, realised, _, _, issue, maturity = _rows()
    cal = decision.DecisionCalibration.fit(forecast, realised, issue, label_available=maturity,
                                           expected_methods=("linear_zero",))
    assert cal.expected.method == "linear_zero" and set(cal.expected.params) == {"b"}
    with pytest.raises(decision.DecisionError):
        decision.DecisionCalibration.fit(forecast, realised, issue, label_available=maturity,
                                         expected_methods=("drift",))
    sk = ConditionalSkew(6)
    r, h = torch.randn(4, 6), torch.full((4, 2), 3.0)
    assert torch.equal(sk(r, h), torch.zeros(4, 2))
    with torch.no_grad():
        sk.lin.bias.fill_(0.01)
    assert torch.allclose(sk(r, h), torch.full((4, 2), 0.35 * float(np.tanh(ConditionalSkew.GAIN * 0.01))))
