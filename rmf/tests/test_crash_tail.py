"""net.crash_tail: state-conditioned left-tail component."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from test_latvora_v2 import v2_store  # noqa: F401  (fixture)
from test_loc_signals import SU, _its, _nb, _net, rel_world  # noqa: F401  (fixture)

from rmf.models.tailguard import CrashTail
from rmf.trainer import batch_to_torch


def test_crash_tail_hash_neutral():
    from rmf import config as C
    d = C.load_config()
    assert d["net"]["crash_tail"] is False and C.HASH_NEUTRAL_DEFAULTS["net.crash_tail"] is False
    s = {k: dict(v) if isinstance(v, dict) else v for k, v in d.items()}
    s["net"].pop("crash_tail")
    assert C.config_hash(d) == C.config_hash(s)


def test_crash_component_shape_mass_and_start():
    m = CrashTail()
    b, q, k = 5, 3, 4
    lg, mu, sg = torch.zeros(b, q, k), torch.linspace(-1, 1, k).expand(b, q, k), torch.ones(b, q, k) * 0.5
    r2, dd = torch.randn(b, 6), torch.zeros(b)
    queries = torch.tensor([[0.0, 1.0], [0.0, 5.0], [1.0, 21.0]]).expand(b, q, 2)
    l2, m2, s2, pi = m(lg, mu, sg, r2, dd, queries)
    assert l2.shape == (b, q, k + 1) and torch.allclose(torch.logsumexp(l2, -1), torch.zeros(b, q), atol=1e-6)
    assert torch.allclose(pi, torch.full_like(pi, CrashTail.PI0))            # state-independent at the start
    assert torch.all(m2[..., -1] < m2[..., :-1].mean(-1))                    # left of the mixture mean
    loss = -(torch.logsumexp(l2 - 0.5 * ((-3.0 - m2) / s2) ** 2 - torch.log(s2), -1)).mean()
    loss.backward()
    assert m.lin.weight.grad.abs().sum() > 0                                 # the state gate learns from step 1


def test_saturated_crash_gate_has_a_finite_log_mass_and_gradient():
    layer = CrashTail()
    with torch.no_grad():
        layer.lin.weight[0, 6] = 1.5
    x = torch.zeros(2, 1, 2)
    logits, _, _, pi = layer(x, x, x + 1., torch.zeros(2, 6), torch.tensor([-10.,0.]),
                             torch.tensor([[[0.,1.]], [[0.,1.]]]))
    assert torch.isfinite(logits).all() and logits[0,0,-1] < -120.
    assert torch.equal(logits[1,:, -1], pi[1].log())
    logits.softmax(-1).square().sum().backward()
    assert torch.isfinite(layer.lin.weight.grad).all()


def test_drawdown_causal_and_signed():
    x = torch.zeros(2, 60); mask = torch.ones(2, 60, dtype=torch.bool)
    x[0, -10:] = -1.0
    dd = CrashTail.drawdown(x, mask)
    assert dd[0] < 0 and dd[1] == 0
    x2 = x.clone(); x2[:, :5] = 9.0                                          # outside the 48-bar window
    assert torch.equal(CrashTail.drawdown(x2, mask), dd)


def test_crash_tail_net_contract(rel_world):
    w = rel_world
    base = _net(w, mode="self", head_shape="pooled", **SU)
    on = _net(w, mode="self", head_shape="pooled", crash_tail=True, **SU)
    extra = set(on.state_dict()) - set(base.state_dict())
    assert extra and all(k.startswith("crash_mod.") for k in extra)
    for k, v in base.state_dict().items():
        assert torch.equal(on.state_dict()[k], v), k
    tb = batch_to_torch(_nb(w, _its(w, n=16)), "cpu")
    with torch.no_grad():
        o = on(tb)
    w_ = torch.softmax(o["logits"], -1)
    var = (w_ * (o["sigma"] ** 2 + (o["mu"] - (w_ * o["mu"]).sum(-1, keepdim=True)) ** 2)).sum(-1)
    assert o["logits"].shape[-1] == base(tb)["logits"].shape[-1] + 1
    assert torch.allclose(var, torch.ones_like(var), atol=1e-4)               # unit variance kept
    with pytest.raises(ValueError, match="crash_tail needs"):
        _net(w, mode="self", head_shape="pooled", crash_tail=True, **{**SU, "sqf_knots": 4})


def test_crash_tail_trains_and_resumes(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import trainer
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=2, net__crash_tail=True)
    res = trainer.train(cfg, tmp_path / "a", device="cpu", weights=V2_WEIGHTS, store=store)
    assert np.isfinite(res["selection"]["raw_score"])
    pis = [e["model_diag"]["crash_tail_pi_mean"][0] for e in res["history"]]      # per-epoch gate telemetry
    assert len(pis) == 2 and all(0.0 < p < CrashTail.PI_MAX for p in pis)
    off = trainer.train(_train_cfg(mode="self", epochs=1), tmp_path / "o", device="cpu", weights=V2_WEIGHTS, store=store)
    assert all("model_diag" not in e for e in off["history"])                      # default history unchanged
    trainer.train(cfg, tmp_path / "r", device="cpu", weights=V2_WEIGHTS, store=store, hooks={"stop_after_epoch": 1})
    rr = trainer.train(cfg, tmp_path / "r", device="cpu", weights=V2_WEIGHTS, store=store, resume=True)
    assert rr["model_id"] == res["model_id"]


@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("u", [0., 1.])
def test_tail_map_is_invertible_even_when_all_mass_is_at_the_boundary(lower, u):
    from rmf.online_calibration import OnlineTailTransport
    t = OnlineTailTransport(prior=1e-8, lower_only=lower)
    x = np.linspace(0., 1., 1001)
    np.testing.assert_array_equal(t.transform(x), x)
    t.update(u, 0, group="*")
    assert t.state["*"][1] == 1.
    y = t.transform(x)
    assert y[0] == 0 and y[-1] == 1 and np.all(np.diff(y) > 0)
    assert np.isfinite(t.log_slope(x)).all()
    np.testing.assert_allclose(t.quantile_level(y), x, rtol=0, atol=1e-9)
    if lower:
        np.testing.assert_array_equal(t.transform(x[x >= .35]), x[x >= .35])


def test_tail_projection_uses_one_clock_and_refuses_future_state():
    from rmf.online_calibration import OnlineTailTransport, replay_tail_transport, DAY_NS_ONLINE
    t = OnlineTailTransport(half_life_days=1., prior=1., cell_prior=1.)
    t.update(.001, 0, "A")
    t.update(.99, 10 * DAY_NS_ONLINE, "B")
    assert t.rates("A")[0] == pytest.approx((2**-10 + t.rates()[0]) / (1 + 2**-10))
    state = t.to_json()
    with pytest.raises(ValueError, match="after the first asof"):
        replay_tail_transport([.5], [.5], [100], [150], [1], transport=OnlineTailTransport.from_json(state))
    with pytest.raises(ValueError, match="nondecreasing"):
        t.update(.1, 1)
    assert t.to_json() == state
    for bad in ((np.nan,), (1e-18,)):
        with pytest.raises(ValueError):
            OnlineTailTransport(knots=bad)


def test_tail_forecast_clock_decays_both_levels_without_changing_state():
    from rmf.online_calibration import OnlineTailTransport, replay_tail_transport, DAY_NS_ONLINE
    t = OnlineTailTransport(half_life_days=1., prior=1., cell_prior=1.)
    t.update(0., 0, "g")
    before = t.to_json()
    now = 10 * DAY_NS_ONLINE
    pool = (.5 + 2**-10) / (1 + 2**-10)
    cell = (pool + 2**-10) / (1 + 2**-10)
    actual = replay_tail_transport([.5, .5], [.5, .5], [now]*2, [now+1]*2, [1, 1], ["other", "g"], transport=t)
    np.testing.assert_allclose(actual["u"], [pool, cell], rtol=1e-14)
    np.testing.assert_array_equal(actual["cdf0"], actual["u"])
    np.testing.assert_allclose(np.exp(actual["log_slope"]), [(1+2**-10)**-1, (1+2**-10)**-2])
    assert t.quantile_level(cell, "g", asof=now) == pytest.approx(.5)
    assert t.transform(.5, asof=DAY_NS_ONLINE//2) == pytest.approx(2**-.5)
    assert t.to_json() == before
    t.update(.5, 1)
    with pytest.raises(ValueError, match="nondecreasing"):
        t.transform(.1, asof=0)
    for index, value in ((0, [0.]), (0, [np.nan]*len(t.knots)), (1, -1.), (2, None), (2, -1)):
        bad = t.to_json()
        bad["state"]["*"][index] = value
        with pytest.raises(ValueError):
            OnlineTailTransport.from_json(bad)


def test_tail_decay_stays_finite_and_atomic_for_extreme_weights():
    from rmf.online_calibration import OnlineTailTransport, DAY_NS_ONLINE
    t = OnlineTailTransport(half_life_days=1., prior=1e308)
    t.update(0., 0, w=1e308)
    assert t.transform(.5) == pytest.approx(.75)
    saved = t.to_json()
    with pytest.raises(ValueError, match="overflow"):
        t.update(0., 0, "new", w=1e308)
    assert t.to_json() == saved
    t = OnlineTailTransport(half_life_days=1., prior=1e-16)
    t.update(0., 0, w=1e308)
    t.update(.99, 1075 * DAY_NS_ONLINE, w=1e-16)
    old = np.ldexp(1e308, -1075)
    assert t.transform(.5) == pytest.approx((old + .5e-16) / (old + 2e-16))


def test_online_tail_transport_contract():
    from rmf.online_calibration import OnlineTailTransport, replay_tail_transport
    rng = np.random.default_rng(0)
    t = OnlineTailTransport(half_life_days=1e6)
    day = 86_400_000_000_000
    for i, u in enumerate(rng.uniform(size=4000) ** 1.3):
        t.update(u, i * day // 10, group="1,1", w=1.0)
    r = t.rates("1,1")
    assert np.all(np.diff(r) > 0) and r[2] > 0.01                       # heavier lower tail is tracked
    x = np.linspace(0, 1, 101)
    g = t.transform(x, "1,1")
    assert g[0] == 0 and g[-1] == 1 and np.all(np.diff(g) > 0)
    assert np.allclose(t.quantile_level(g, "1,1"), x, atol=1e-9)
    lo = OnlineTailTransport(lower_only=True)
    lo.update(0.001, 0); lo.update(0.6, 0)
    assert np.allclose(lo.transform([0.4, 0.7]), [0.4, 0.7])               # identity above the last lower knot
    t2 = OnlineTailTransport.from_json(t.to_json())
    assert np.allclose(t2.rates("1,1"), r)
    n = 300
    a = np.arange(n, dtype=np.int64) * day
    u = rng.uniform(size=n)
    out = replay_tail_transport(u, np.full(n, 0.5), a, a + 3 * day, np.ones(n, int))
    u2 = u.copy(); u2[-1] = 0.0001
    out2 = replay_tail_transport(u2, np.full(n, 0.5), a, a + 3 * day, np.ones(n, int))
    assert np.array_equal(out["u"][:-1], out2["u"][:-1]) or np.allclose(out["u"][:-3], out2["u"][:-3])
    with pytest.raises(ValueError, match="after asof"):
        replay_tail_transport(u, np.full(n, 0.5), a, a, np.ones(n, int))


def test_crash_tail_registries_and_gate_gain_identity():
    """crash_mod loads as a new block from a parent without it, stays on AdamW, is refused by the closed-form sizing, and
    the gate gain is part of the network config (the trained gate's meaning is never a code constant only)."""
    from test_size_keys import build, ncfg_of, randomise
    from rmf import sizing
    from rmf.models.net import load_parent_tensors
    from rmf.optim_muon import MUON_EXCLUDE
    from rmf import config as C
    base = randomise(build(ncfg_of()), 3, 0.3).eval()
    ch = build(ncfg_of("net.crash_tail=true")).eval()
    new = load_parent_tensors(ch, base.state_dict())            # the keys initialised fresh (not in the parent)
    assert new and all(k.startswith("crash_mod.") for k in new)
    for k, v in base.state_dict().items():
        assert torch.equal(ch.state_dict()[k], v), k
    assert any(p.startswith("crash_mod.") for p in MUON_EXCLUDE)
    with pytest.raises(sizing.SizingError):
        sizing.net_parts({"family": "D", "head_shape": "pooled", "crash_tail": True}, {"n_features": 4, "n_q": 2})
    assert ch.crash_mod.w_gain == 8.0 and C.HASH_NEUTRAL_DEFAULTS["net.crash_tail_gate_gain"] == 8.0
    g = build(ncfg_of("net.crash_tail=true", "net.crash_tail_gate_gain=32")).eval()
    assert g.crash_mod.w_gain == 32.0


def test_self_daily_full_hybrid_preset_enables_crash_tail():
    from rmf import profiles
    for v in ("SELF", "REL"):
        assert profiles.preset_overrides("full-hybrid", v, 86400.0)["net.crash_tail"] is True
    for v, b in (("REL", 3600.0), ("SELF", 3600.0), ("SELF", 14400.0), ("REL", 14400.0)):
        assert "net.crash_tail" not in profiles.preset_overrides("full-hybrid", v, b)
    assert "net.crash_tail" not in profiles.preset_overrides("core", "SELF", 86400.0)


def test_crash_v2_calm_start_and_cold_start_exclusion_train(v2_store, tmp_path):
    """Opt-in CRASH_V2 starts at a 0.05 % calm mass and trains; train.cold_start_bars drops early-stream anchors only
    from the gradient; both keys are hash-neutral at their defaults."""
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import config as C, trainer
    from rmf.models.tailguard import CRASH_V2
    assert C.HASH_NEUTRAL_DEFAULTS["net.crash_tail_spec"] == [] and C.HASH_NEUTRAL_DEFAULTS["train.cold_start_bars"] == 0
    tail = CrashTail(spec=CRASH_V2)
    assert tail.PI0 == .0005 and tail.PI0 < CrashTail.PI0
    with pytest.raises(ValueError):
        CrashTail(spec=(8.0, .2, .01, 2, 48))
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, net__crash_tail=True, net__crash_tail_spec=list(CRASH_V2),
                     train__cold_start_bars=60)
    res = trainer.train(cfg, tmp_path / "v2", device="cpu", weights=V2_WEIGHTS, store=store)
    assert np.isfinite(res["selection"]["raw_score"])
    assert 0.0 < res["history"][0]["model_diag"]["crash_tail_pi_mean"][0] < CrashTail.PI_MAX
    base = trainer.train(_train_cfg(mode="self", epochs=1, net__crash_tail=True), tmp_path / "v1", device="cpu",
                         weights=V2_WEIGHTS, store=store)
    assert base["model_id"] != res["model_id"]


def test_cold_start_bars_drops_only_early_stream_anchors(monkeypatch):
    from types import SimpleNamespace
    from rmf import trainer
    items = trainer.AnchorArray(["a", "b"], [0, 0, 1, 1], [10, 70, 59, 60], [1, 2, 3, 4])
    monkeypatch.setattr(trainer, "_train_items_all", lambda r, e: items)
    kept = trainer._train_items_for(SimpleNamespace(cfg={"train": {"cold_start_bars": 60}}), 0)
    assert kept.k.tolist() == [70, 60] and kept.asof.tolist() == [2, 4]
    assert trainer._train_items_for(SimpleNamespace(cfg={"train": {}}), 0) is items


def test_crash_tail_market_stress_starts_neutral_and_moves_the_gate(rel_world):
    torch.manual_seed(0)
    B, Q, K = 6, 3, 8
    logits, mu, sigma = torch.zeros(B, Q, K), torch.randn(B, Q, K) * .3, torch.rand(B, Q, K) + .5
    r2, dd = torch.randn(B, 6), -torch.rand(B)
    queries = torch.stack((torch.zeros(B, Q), torch.tensor([1., 3., 6.]).expand(B, Q)), -1)
    market = torch.randn(B, 2)
    on, ref = CrashTail(market_in=2), CrashTail()
    ref.load_state_dict({k: v for k, v in on.state_dict().items() if k in ref.state_dict()})
    a, b = on(logits, mu, sigma, r2, dd, queries, market), ref(logits, mu, sigma, r2, dd, queries)
    assert all(torch.equal(x, y) for x, y in zip(a, b))                            # zero start = the V1 law
    with torch.no_grad():
        on.market_weight.fill_(.5)
    pi_on = on(logits, mu, sigma, r2, dd, queries, market)[3]
    assert not torch.allclose(pi_on, b[3])
    assert ((pi_on > b[3]) == (torch.tanh(market).sum(-1, keepdim=True) > 0).expand(B, Q)).all()
    with pytest.raises(ValueError, match="crash_tail_market needs"):
        _net(rel_world, mode="self", head_shape="pooled", crash_tail=True, crash_tail_market=True, **SU)


def test_zero_inflated_law_crps_pit_and_nll():
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool
    from rmf.zero_mass import ZeroInflatedLaw, zero_mass_rate
    n = 4000
    rng = np.random.default_rng(1)
    pool = PITPool([CalibratedMixture(np.ones((n, 1)), np.zeros((n, 1)), np.ones((n, 1)))])
    y = np.where(rng.random(n) < .2, 0., rng.normal(size=n))
    p0 = zero_mass_rate(y)
    law = ZeroInflatedLaw(pool, p0)
    grid = np.linspace(-12, 12, 24001)
    for yi in (0., .7, -2.):        # exact CRPS against the integral of (F - 1{x >= y})^2
        F = p0 * (grid >= 0) + (1 - p0) * 0.5 * (1 + np.vectorize(math.erf)(grid / math.sqrt(2)))
        ref = np.trapezoid((F - (grid >= yi)) ** 2, grid)
        assert law.crps(np.full(n, yi))[0] == pytest.approx(ref, abs=1e-3)   # grid step 1e-3 at two jumps
    u = law.pit(y)
    assert abs(np.mean(u < .5) - .5) < .03 and abs(np.mean(u < .1) - .1) < .02
    assert np.mean(law.nll(y)) < np.mean(ZeroInflatedLaw(pool, 1e-6).nll(np.where(y == 0, 1e-9, y))) + 1.
    assert np.mean(law.crps(y)) < np.mean(pool.crps(y))


def test_regime_width_scales_crisis_rows_more():
    from rmf.calibration import CalibratedMixture
    from rmf.daily_width import apply_regime_width
    from rmf.forecast_distribution import PITPool
    from rmf.regime import fit_regime_scales
    rng = np.random.default_rng(2)
    P = rng.dirichlet(np.ones(3), 3000)
    z = rng.normal(size=3000) * np.where(P[:, 2] > .5, 1.5, 1.)
    fit = fit_regime_scales(z, P)
    pool = PITPool([CalibratedMixture(np.ones((2, 1)), np.zeros((2, 1)), np.ones((2, 1)))])
    wide, m = apply_regime_width(pool, fit, np.array([[1., 0., 0.], [0., 0., 1.]]))
    assert m[1] > m[0] and .75 <= m.min() and m.max() <= 1.6
    assert wide.members[0].scale[1, 0] > wide.members[0].scale[0, 0]
