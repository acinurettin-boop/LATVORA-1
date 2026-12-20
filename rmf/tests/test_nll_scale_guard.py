"""Keep a robust scale objective from rewarding scale collapse in its tail."""
import math

import pytest
import torch

from rmf.config import ConfigError, load_config
from rmf.dist import gmm_nll
from rmf.loss_options import LossOptionError, robust_nll_options, temper_nll_z

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("tau", [0.01, 0.25, 0.5])
def test_active_tail_refused_in_config_options_and_direct_call(tau):
    with pytest.raises(ConfigError, match=r"nll_tail_tau must be > 0.5"):
        load_config(overrides=["label.span_slack_seconds=0", "train.nll_soft_cap=40",
                               f"train.nll_tail_tau={tau}"])
    with pytest.raises(LossOptionError, match=r"nll_tail_tau must be > 0.5"):
        robust_nll_options({"nll_soft_cap": 40., "nll_tail_tau": tau})
    with pytest.raises(LossOptionError, match=r"nll_tail_tau must be > 0.5"):
        temper_nll_z(torch.tensor([100.]), 40., tau)


@pytest.mark.parametrize("tau", [0.01, 0.25, 0.5, 5.])
def test_inactive_tail_retains_its_identity_contract(tau):
    cfg = load_config(overrides=["label.span_slack_seconds=0", "train.nll_soft_cap=0",
                                 f"train.nll_tail_tau={tau}"])
    assert robust_nll_options(cfg["train"])["nll_tail_tau"] == tau
    value = torch.tensor([0., 50., 1e7], requires_grad=True)
    assert temper_nll_z(value, 0., tau) is value
    assert temper_nll_z(value, -1., tau) is value


@pytest.mark.parametrize("soft_cap,tau", [(math.inf, 5.), (math.nan, 5.),
                                          (40., math.inf), (40., math.nan), (40., -math.inf)])
def test_direct_active_nonfinite_options_are_typed_errors(soft_cap, tau):
    with pytest.raises(LossOptionError, match="finite"):
        temper_nll_z(torch.tensor([100.]), soft_cap, tau)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tau", [0.5001, 1., 2., 5., 64.])
def test_admitted_tail_expands_scale_for_extreme_errors(device, tau):
    log_scale = torch.tensor(0., dtype=torch.float64, device=device, requires_grad=True)
    z = torch.tensor([1e5, -1e5], dtype=torch.float64, device=device) / log_scale.exp()
    nll = gmm_nll(torch.zeros(2, 1, dtype=z.dtype, device=device),
                  torch.zeros(2, 1, dtype=z.dtype, device=device),
                  torch.ones(2, 1, dtype=z.dtype, device=device), z)
    loss = temper_nll_z(nll, 40., tau).mean() + log_scale
    grad, = torch.autograd.grad(loss, log_scale)
    assert grad.item() < 0.
    assert grad.item() == pytest.approx(1. - 2. * tau, rel=2e-6, abs=2e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("seed", [11, 23, 47])
def test_default_values_and_gradients_are_bit_equal(device, dtype, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.cat([torch.rand(300, generator=gen, dtype=dtype) * 200.,
                   torch.tensor([-10., 0., 39.999, 40., 40.001, 1e7], dtype=dtype)]).to(device)
    old = x.clone().requires_grad_(True)
    new = x.clone().requires_grad_(True)
    # Frozen prior expression: the fix only validates scalar configuration.
    expected = torch.where(old > 40., 40. + 5. * torch.log1p((old - 40.).clamp_min(0.) / 5.), old)
    actual = temper_nll_z(new, 40., 5.)
    expected_grad, = torch.autograd.grad(expected.sum(), old)
    actual_grad, = torch.autograd.grad(actual.sum(), new)
    assert torch.equal(actual, expected)
    assert torch.equal(actual_grad, expected_grad)
