"""Numerical and directional contracts for the downside review."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_latvora_v2 import v2_store  # noqa: F401  (fixture)

from rmf import dist, trainer
from rmf.models.net import Net
from rmf.models.regime_head import regime_vector
from rmf.models.tailguard import CrashTail, LearnedTail, apply_conditional_skew


def test_split_is_exact_for_tiny_signed_locations_and_separates_gradients():
    logits = torch.zeros((2, 2), requires_grad=True)
    mu = torch.tensor([[1.e-9, 1.5], [-1.e-9, -1.5]], requires_grad=True)
    shape, location = trainer._faithful_mu(logits, mu)
    assert torch.equal(shape, mu) and torch.equal(location, mu)
    w = logits.softmax(-1)
    g = torch.autograd.grad((w * shape).sum(), (logits, mu), retain_graph=True)
    assert all(torch.equal(x, torch.zeros_like(x)) for x in g)
    torch.testing.assert_close(torch.autograd.grad(location[:, 0].sum(), mu)[0], w)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA or ROCm"))])
def test_flat_half_precision_regime_backward(version, device):
    x = torch.zeros((9, 64), device=device, dtype=torch.float16)
    x[3:, -1] = x.new_tensor([1e-7, -1e-6, 1e-5, -1e-7, 1e-6, -1e-5])
    x.requires_grad_()
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[1, 1:] = False
    mask[2, :] = False
    mask[6:, :-2] = False
    v = regime_vector(x, mask, version=version)
    assert v.dtype == x.dtype and torch.isfinite(v).all()
    v.sum().backward()
    assert torch.isfinite(x.grad).all() and torch.count_nonzero(x.grad[~mask]) == 0


@pytest.mark.parametrize("mode", ["crash", "skew", "learned", "gate", "unit"])
def test_disabled_mixture_slot_cannot_poison_tail_or_active_gradients(mode):
    logits = torch.tensor([[[0., -torch.inf]]], requires_grad=True)
    module = LearnedTail(2, regimes=2, query_gate=True) if mode == "gate" else LearnedTail(2)
    def run(pad):
        mu = torch.tensor([[[-.1, pad]]], requires_grad=True)
        sd = torch.tensor([[[.9, pad]]], requires_grad=True)
        if mode == "crash":
            ll, m, s, _ = CrashTail()(logits, mu, sd, torch.zeros(1, 6), torch.zeros(1),
                                       torch.tensor([[[0., 1.]]]))
        elif mode == "skew":
            ll = logits
            m, s = apply_conditional_skew(logits, mu, sd, torch.ones(1, 1) * .1)
        elif mode == "unit":
            obj = SimpleNamespace(cfg=SimpleNamespace(head_scale="unit", mu_bound=3.),
                                  head=SimpleNamespace(sigma_floor=1.e-5), scale_branch=None)
            out = Net._renormalise_unit(obj, dict(logits=logits, mu=mu, sigma=sd, scale_mult=torch.ones(1, 1)))
            ll, m, s = out["logits"], out["mu"], out["sigma"]
        else:
            ll, m, s, _, _ = module(logits, mu, sd, torch.ones(1, 1))
        value = dist.gmm_cdf(ll, m, s, torch.tensor([[-1.]]))
        grad = torch.autograd.grad(value.sum(), (logits, mu, sd))
        assert torch.isfinite(value).all() and all(torch.isfinite(t).all() for t in grad)
        assert grad[1][0, 0, 1] == 0 and grad[2][0, 0, 1] == 0
        return (value, *grad)
    for ref, got in zip(run(1.), run(torch.nan)):
        assert torch.equal(ref, got)


@pytest.mark.parametrize("side", ["both", "upper", "lower"])
def test_one_sided_twcrps_exact_orientation_and_gradients(side):
    from scipy.integrate import quad
    from scipy.special import ndtr, ndtri
    mu = torch.tensor([[-.8, .6]], dtype=torch.double, requires_grad=True)
    sigma = torch.tensor([[.3, .8]], dtype=torch.double, requires_grad=True)
    lg = torch.zeros_like(mu, requires_grad=True)
    y = torch.tensor([-1.7], dtype=torch.double, requires_grad=True)
    def fn(*args):
        return dist.gmm_twcrps(*args, side=side, tail_q=.1)
    assert torch.autograd.gradcheck(fn, (lg, mu, sigma, y))
    def integrand(x):
        return (.5 * (ndtr((x + .8) / .3) + ndtr((x - .6) / .8)) - float(x >= -1.7))**2
    lower = quad(integrand, -np.inf, -1.7)[0] + quad(integrand, -1.7, ndtri(.1))[0]
    upper = quad(integrand, -ndtri(.1), np.inf)[0]
    expected = dict(both=lower+upper, lower=lower, upper=upper)[side]
    assert fn(lg, mu, sigma, y).item() == pytest.approx(expected, abs=1e-10)
    with pytest.raises(ValueError, match="side"):
        dist.gmm_twcrps(lg, mu, sigma, y, side="bad")


def test_conditional_severity_neutral_init_then_depends_on_state():
    old = CrashTail()
    new = CrashTail(conditional=True)
    logits = mu = torch.zeros((2, 1, 2))
    sg = torch.ones_like(mu)
    state = torch.zeros(2, 6)
    state[0, 4] = .2
    dd = torch.tensor([-.8, 0.])
    q = torch.tensor([[[0., 5.]], [[0., 5.]]])
    args = logits, mu, sg, state, dd, q
    got = new(*args)
    assert all(torch.equal(a, b) for a, b in zip(old(*args), got))
    loss = dist.gmm_nll(*got[:3], torch.full((2, 1), -3.))
    loss.sum().backward()
    assert torch.isfinite(new.state_weight.grad).all()
    assert torch.all(new.state_weight.grad[:, [4, 6]] != 0.)
    with torch.no_grad():
        new.state_weight[:, 6].fill_(-.1)
        _, m, s, pi = new(*args)
    assert m[0, 0, -1] < m[1, 0, -1] and s[0, 0, -1] > s[1, 0, -1]
    assert torch.equal(pi, got[3])


def test_new_tail_options_neutral_and_checked():
    from rmf.config import load_config, config_hash, ConfigError
    from copy import deepcopy
    cfg = load_config()
    base = deepcopy(cfg)
    del base["net"]["crash_tail_cond_loc"], base["train"]["twcrps_side"]
    assert config_hash(cfg) == config_hash(base)
    cfg["train"]["twcrps_side"] = "lower"
    assert config_hash(cfg) != config_hash(base)
    with pytest.raises(ConfigError, match="crash_tail"):
        load_config(overrides=["net.crash_tail_cond_loc=true"])


def test_downside_ties_flat_mass_tail_and_disagreement():
    from rmf.signal_significance import downside_diagnostics
    y = np.r_[-np.ones(50), np.zeros(10), np.ones(40)]
    p = (y < 0).astype(float)
    u = (np.arange(100) + .5) / 100
    good = downside_diagnostics(y, np.stack([p, p]), pit=np.stack([u, u]))
    assert good["auc"] == good["average_precision"] == good["seed_spearman"] == pytest.approx(1.)
    assert good["score"] == good["mcb"] == good["epistemic_down_std"] == 0.
    assert good["left"]["q05"]["n_exceed"] == 5
    assert good["left"]["q10"]["severity_ks"] == pytest.approx(.05)
    uninformative = downside_diagnostics(y, np.stack([p, 1.-p]))
    assert uninformative["auc"] == uninformative["average_precision"] == .5
    assert uninformative["seed_spearman"] == pytest.approx(-1.)
    assert uninformative["epistemic_down_std"] == .5
    assert downside_diagnostics(y, p, strict=False)["realised"] == .6
    constant = downside_diagnostics([0., 1.], [.1, .1])
    assert constant["auc"] is constant["average_precision"] is constant["recall"] is None
    with pytest.raises(ValueError, match="aligned"):
        downside_diagnostics(y, p[:-1])
    with pytest.raises(ValueError, match="aligned"):
        downside_diagnostics(y, p, pit=np.full_like(p, np.nan))


def test_intraday_crash_component_limited_to_validated_profile():
    from rmf import profiles as P
    from test_profiles import SPLIT
    for bar in (60, 300, 900, 3600, 14400):
        for variant in ("SELF", "REL"):
            opts = P.preset_overrides(P.FULL_HYBRID_PRESET, variant, bar)
            assert opts.get("net.crash_tail", False) == (variant == "SELF" and bar == 900)
    assert not P.preset_overrides("core", "SELF", 900).get("net.crash_tail")
    panels = [{"name": "ANY", "path": "p", "bar_seconds": 900}]
    for enabled in (False, True):
        extra = {"net.head_shape": "hybrid", "net.crash_tail": enabled, "train.rel_stage": "frozen_base"}
        cfg = P.profile_config("REL", 900, panels=panels, split=SPLIT, extra=extra)
        assert P.self_base_config(cfg)["net"]["crash_tail"] is enabled


def test_tail_severity_and_lower_loss_resume(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=2, net__crash_tail=True, net__crash_tail_cond_loc=True,
                     train__w_twcrps=.05, train__twcrps_side="lower")
    kw = dict(device="cpu", weights=V2_WEIGHTS, store=store)
    full = trainer.train(cfg, tmp_path / "full", **kw)
    trainer.train(cfg, tmp_path / "resume", hooks={"stop_after_epoch": 1}, **kw)
    resumed = trainer.train(cfg, tmp_path / "resume", resume=True, **kw)
    assert np.isfinite(full["selection"]["raw_score"])
    assert resumed["model_id"] == full["model_id"]
