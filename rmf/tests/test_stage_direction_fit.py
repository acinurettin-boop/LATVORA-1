"""Stage C must actually consume the requested within-cohort direction target."""
import numpy as np
import pytest
import torch

from rmf import profiles, relational as rel, trainer
from rmf.config import joint_rel_config_diagnostics
from test_relational_training import rel_cfg


def test_zero_residuals_count_towards_pooled_variance():
    # The middle return is exactly at its cohort mean. The second cohort
    # has only two observations and must not contribute to the normalizer.
    y = torch.tensor([0., 1., 2., 3., 5., float("nan")])[:, None]
    cache = dict(y=y, scale=torch.ones_like(y), asof=np.arange(6)//3, group=torch.ones(6))
    got = rel.cohort_residual_target(cache, torch.isfinite(y))
    expected = torch.tensor([-1., 0., 1., 0., 0., 0.])[:, None] / np.sqrt(2. / 3.)
    torch.testing.assert_close(got, expected.float())
    assert float(got[:3].square().mean()) == pytest.approx(1.)


def test_direction_fit_is_not_inherited_by_self_or_silently_ignored_in_joint(tmp_path):
    cfg = rel_cfg(str(tmp_path), **{"net.rel_loc": True, "train.rel_fit_direction_lbfgs": True})
    assert not profiles.self_base_config(cfg)["train"].get("rel_fit_direction_lbfgs", False)
    cfg["train"]["rel_stage"] = "joint"
    assert joint_rel_config_diagnostics(cfg)["inactive_train_options"]["train.rel_fit_direction_lbfgs"]
    with pytest.raises(trainer.TrainingError, match="rel_fit_direction_lbfgs"):
        trainer.check_new_joint_rel_gates(cfg)


def test_pruned_loss_matches_replaying_only_stored_market_loadings():
    x = torch.tensor([-1., .25, 1., -.4, .7, 1.])[:, None]
    group = torch.tensor([1, 1, 1, 2, 2, 2])
    z = torch.zeros(6, 1, 1)
    cache = dict(logits=z, mu=z, sigma=torch.ones_like(z), f=z[..., 0],
                 scale=torch.ones_like(x), valid=torch.ones_like(x, dtype=torch.bool),
                 y=1.8 * x, group=group)
    psi = torch.ones(1, 1)
    kw = dict(w_nll=1., w_crps=0., clip=1., dev=torch.device("cpu"), chunk=2)
    loc = {"bound": .5, "shape": (3, 1, 1)}
    b, fit = rel.fit_stage(cache, x, 3, [1, 2], [1, 2], psi, (3, 1, 1), kw=kw, location=loc,
                           l2=.1, lbfgs=dict(max_iter=12, line_search_fn="strong_wolfe"))
    for retained in ([1], [2], []):
        stored = b.clone()
        shifts = loc["result"].clone()
        for g in {1, 2}.difference(retained):
            stored[g].zero_()
            shifts[g].zero_()
        expected = rel.data_loss(cache, x, group, psi, stored,
                                 location=dict(bound=.5, P=shifts), **kw)
        rel._retain_fit_loss(fit, retained)
        assert fit["loss_after"] == pytest.approx(expected, abs=1e-12)


def test_rejected_market_cannot_rescale_admitted_direction():
    # Both markets still participate in the reported distribution loss.
    # Only market 1 can train a direction loading.
    x = torch.tensor([-1., 0., 1.] * 2)[:, None]
    group = torch.tensor([1, 1, 1, 2, 2, 2])
    z = torch.zeros(6, 1, 1)
    cache = dict(logits=z, mu=z, sigma=torch.ones_like(z), f=z[..., 0],
                 scale=torch.ones_like(x), valid=torch.ones_like(x, dtype=torch.bool),
                 asof=np.zeros(6, dtype=np.int64), group=group)
    def fit(amplitude):
        loc = {"bound": .5, "shape": (3, 1, 1), "ic_weight": 1.}
        y = x * torch.tensor([.2] * 3 + [amplitude] * 3)[:, None]
        rel.fit_stage(dict(cache, y=y), x, 3, [1, 2], [1], torch.ones(1, 1),
                      (3, 1, 1), kw=dict(w_nll=1., w_crps=0., clip=1., dev=torch.device("cpu")),
                      location=loc, l2=.1, lbfgs=dict(max_iter=20, line_search_fn="strong_wolfe"))
        return loc["result"][1].item()

    assert fit(.2) == pytest.approx(fit(5.), abs=1e-6)


@pytest.mark.parametrize("chunk", [7, 256])
def test_stage_c_matches_direct_direction_fit_on_filtered_rows(chunk):
    n = 72
    x = torch.tensor([-.8, -.4, .4, .8, 0., 0.] * 12)[:, None]
    group = torch.tensor([1, 1, 1, 1, 1, 2] * 12)
    valid = torch.ones(n, 2, dtype=torch.bool)
    valid[4::6] = False
    asof = (np.arange(n)//6 + 1) * 10**12
    y = x.expand(n, 2) * torch.tensor([-.6, .1]) + torch.tensor(np.arange(n)//6 % 3 - 1)[:, None]
    y[~valid] = torch.nan
    zero = torch.zeros(n, 2, 1)
    cache = dict(logits=zero, mu=zero, sigma=torch.ones_like(zero), f=torch.zeros_like(y),
                 scale=torch.ones_like(y), y=y, valid=valid, asof=asof, group=group)
    basis = torch.ones(2, 1)
    kw = dict(w_nll=1., w_crps=0., w_brier=.25, clip=1., dev=torch.device("cpu"),
              chunk=chunk, fit_query_mask=[False, True])
    fit = dict(l2=.1, lbfgs={"max_iter": 20, "line_search_fn": "strong_wolfe"})
    idx = (group == 1) & valid.any(dim=1)
    sub = {key: value[idx] for key, value in cache.items()}
    direct = {"bound": .5, "ic_weight": 1.}
    rel.fit_loadings(sub, x[idx], torch.zeros_like(group[idx]), basis, n_fit_groups=1,
                     location=direct, **kw, **fit)
    def stage(weight):
        loc = {"bound": .5, "shape": (3, 1, 1), "ic_weight": weight}
        _, info = rel.fit_stage(cache, x, 3, [1], [1], basis, (3, 1, 1), kw=kw, location=loc, **fit)
        assert info["n_valid"] == 48
        assert "ytil" not in loc
        return loc["result"][1].item()
    off, on = stage(0.), stage(1.)
    assert on == pytest.approx(direct["P"].item(), abs=1.e-6), (off, on, direct["P"].item())
    assert on > off > 0.


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_direction_gradient_matches_bounded_covariance(seed):
    # Independent derivative of -mean(b*tanh(x*p/b)*residual).
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(12, 1, generator=gen, dtype=torch.float64)
    y = torch.randn(12, 1, generator=gen, dtype=torch.float64)
    valid = torch.ones_like(y, dtype=torch.bool)
    valid[-1] = False
    y[-1] = torch.nan
    one, zero = torch.ones_like(y), torch.zeros_like(y)
    cache = dict(logits=zero[..., None], mu=zero[..., None], sigma=one[..., None],
                 scale=one, f=zero, y=y, valid=valid)
    residual = y[:-1] - y[:-1].mean()
    expected = -(x[:-1] * residual * (1. - torch.tanh(.2 * x[:-1] / .5).square())).mean()
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for name in devices:
        p = torch.full((1, 1, 1), .2, dtype=torch.float64, device=name, requires_grad=True)
        loc = dict(P=p, bound=.5, ic_weight=1., ytil=y - y[:-1].mean())
        rel.data_loss(cache, x, torch.zeros(len(y), dtype=torch.long), one[:1], torch.zeros_like(p),
                      clip=1., w_nll=0., w_crps=0., dev=torch.device(name), chunk=5, backward=True,
                      location=loc)
        assert p.grad.item() == pytest.approx(expected.item(), abs=1e-12, rel=1e-12)


def test_self_parent_resets_rel_hidden_location(tmp_path):
    cfg = rel_cfg(str(tmp_path), **{"net.rel_loc": True, "net.rel_hidden": 8, "net.rel_hidden_loc": True,
                                    "net.rel_unknown_fallback": "pooled_prior"})
    parent = profiles.self_base_config(cfg)["net"]
    assert not parent.get("rel_hidden_loc", False)
    assert parent.get("rel_unknown_fallback", "zero") == "zero"
    assert cfg["net"]["rel_hidden_loc"]


@pytest.mark.parametrize("fast", [True, False])
def test_hidden_location_matches_bounded_gaussian_gradient_with_frozen_market(fast):
    # Frozen rows share index zero with a fitted market but must receive no shift.
    x = torch.tensor([.3, .8, -.5], dtype=torch.float64)[:, None]
    live = torch.tensor([True, False, True])
    z = torch.zeros(3, 1, 1, dtype=torch.float64)
    cache = dict(logits=z, mu=z, sigma=torch.ones_like(z), f=z[..., 0],
                 scale=torch.ones_like(x), valid=torch.ones_like(x, dtype=torch.bool), y=2 * x)
    r = torch.tensor([[[.7]]], dtype=torch.float64, requires_grad=True)
    p = torch.zeros_like(r)
    block = dict(trunk=torch.nn.Identity(), x=x, R=p, loc_R=r, live=live, bound=.5, readout_scale=.25)
    value = rel.data_loss(cache, x * live[:, None], torch.zeros(3, dtype=torch.long), torch.ones(1, 1), p,
                          block=block, location=dict(P=p + .1, bound=.5), w_nll=1., w_crps=0., clip=1.,
                          dev=torch.device("cpu"), chunk=2, backward=True, single_group_fast=fast)
    mu = .5 * torch.tanh(x * live[:, None] * (.1 + .25 * r.flatten()) / .5)
    expected = -torch.distributions.Normal(mu, 1.).log_prob(cache["y"]).mean()
    assert value == pytest.approx(expected.item(), abs=1e-12)
    torch.testing.assert_close(r.grad, torch.autograd.grad(expected, r)[0], atol=1e-12, rtol=0.)
