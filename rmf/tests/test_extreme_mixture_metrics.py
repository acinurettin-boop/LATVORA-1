"""Extreme but representable distributions with independent reference values."""
import math

import numpy as np
import pytest
import torch
from scipy.special import ndtr

from rmf import dist as D
from rmf.calibration import CalibratedMixture
from rmf.forecast_distribution import PITPool


@pytest.mark.parametrize("mapped", [False, True])
def test_copying_a_forecast_does_not_invent_uncertainty(mapped):
    m = (CalibratedMixture([[1.]], [[.1256262626262626]], [[1e-20]], [0., .5, 1.], [[0., .25, 1.]])
         if mapped else CalibratedMixture([[1.]], [[.005]], [[1e-20]]))
    for method in ("log_moments", "arithmetic_moments"):
        before = getattr(PITPool([m]), method)()[1]
        after = getattr(PITPool([m]*3), method)()[1]
        np.testing.assert_allclose(after, before, rtol=1e-12, atol=0)


def test_tight_right_pit_cell_uses_unrounded_survival_for_all_operations():
    u = 1. - 2.2e-15
    m = CalibratedMixture([[1.]], [[0.]], [[1.]], [0., u, 1.], [[0., .25, 1.]])
    x = np.array([7.858543092410044])
    p = 1. - .75 * ndtr(-x) / (1. - u)
    np.testing.assert_allclose(m.cdf(x), p, rtol=2e-13)
    np.testing.assert_allclose(m.cdf(x) + m.prob_above(x), 1., rtol=2e-14)
    np.testing.assert_allclose(m.quantile(p)[:, 0], x, atol=1e-11, rtol=0.)
    y = np.array([7.84056320325417])
    assert ndtr(-y) > 1. - u
    np.testing.assert_allclose(m.logpdf(y), -.5*y**2 - .5*math.log(2*math.pi) + math.log(.25/u), atol=1e-12)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("case", ["far", "broad", "both"])
def test_small_weight_components_keep_finite_positive_crps_and_gradients(case, device):
    # As q grows, p=1/q and displacement q² give a unit contribution
    # to the integrated CDF error. Terms linear in q cancel analytically.
    q = 2e16 if case=="both" else 1e20
    logw = np.array([[0., -math.log(q)] + ([-math.log(q)] if case=="both" else [])])
    sigma = np.ones_like(logw)
    m = np.zeros_like(logw)
    gaussian = (math.sqrt(2.)-1.)/math.sqrt(math.pi)
    if case=="broad":
        sigma[0,1] = q*q
        expected = 2.*gaussian
    else:
        m[0,1] = q*q
        if case=="both":
            m[0,2] = -q*q
        expected = gaussian + logw.shape[1]-1
    args = [logw,m,sigma,np.zeros(1)]
    got_np = D.gmm_crps_np(*args)
    tensors = [torch.tensor(a, device=device, requires_grad=True) for a in args]
    got = D.gmm_crps(*tensors)
    np.testing.assert_allclose(got_np, expected, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(got.detach().cpu(), expected, atol=1e-12, rtol=0.)
    got.sum().backward()
    assert all(torch.isfinite(t.grad).all() for t in tensors)
    assert abs(tensors[0].grad.sum().item()) < 1e-12
    axis = tensors[2] if case == "broad" else tensors[1]
    contribution = gaussian if case == "broad" else 1.
    assert (axis.grad[0, 1] * axis[0, 1]).item() == pytest.approx(contribution, abs=1.e-12)
    assert tensors[0].grad[0, 1].item() == pytest.approx(2. * contribution, abs=1.e-12)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_far_component_retains_signed_displacement(device):
    q = 1e8
    a = [np.array([[0., -math.log(q)]]*2), np.array([[0., q*q]]*2),
         np.ones((2, 2)), np.array([-1., 1.])]
    expected = 2. / (q + 1.)
    for scores in (D.gmm_crps_np(*a), D.gmm_crps(*(torch.tensor(x, device=device) for x in a)).cpu().numpy()):
        assert scores[0] - scores[1] == pytest.approx(expected, abs=2e-15)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("dtype,log_mass", [(torch.float32, -208.), (torch.float64, -1490.)])
@pytest.mark.parametrize("score", [D.gmm_nll, D.gmm_brier_up])
def test_gradient_when_responsibility_rounds_to_zero(device, dtype, log_mass, score):
    tiny = torch.finfo(dtype).tiny * torch.finfo(dtype).eps
    nll = score is D.gmm_nll
    l = log_mass if nll else log_mass / 2. - 3.
    logits = torch.tensor([0., l], dtype=dtype, device=device)
    mu = logits.new_tensor([0., tiny]).requires_grad_()
    sigma = logits.new_tensor([1., tiny]).requires_grad_()
    y = logits.new_tensor(0.).requires_grad_()
    score(logits, mu, sigma, y).backward()
    expected = (math.exp(l - .5 - 2. * math.log(tiny)) if nll else
                math.exp(l - .5 - math.log(tiny)) / math.sqrt(2.*math.pi))
    assert mu.grad[1].item() == pytest.approx(expected, rel=2.e-5)
    assert sigma.grad[1].item() == pytest.approx(0. if nll else -expected, rel=2.e-5)
    if nll:
        assert y.grad.item() == pytest.approx(-expected, rel=2.e-5)
