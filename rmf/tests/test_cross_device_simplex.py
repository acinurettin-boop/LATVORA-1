"""Differential checks for mixture logits, including the saturated softmax regime."""
import math

import pytest
import torch

from rmf import dist as D

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm required"))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,gap", [(torch.float32, 20.), (torch.float64, 40.)])
@pytest.mark.parametrize("label", ["nll", "crps", "cdf", "prob_above", "brier_up", "mean"])
def test_dominant_logit_has_the_opposite_derivative(device, dtype, gap, label):
    # With two live atoms every logit gradient is (+g, -g). Evaluate g from
    # the minority mass, which is representable even after p_max rounds to 1.
    l = torch.tensor([[0., -gap, -torch.inf], [-gap, 0., -torch.inf]], dtype=dtype, device=device, requires_grad=True)
    m = torch.tensor([[1., 11., torch.nan], [11., 1., torch.nan]], dtype=dtype, device=device)
    s = torch.ones_like(m)
    y = l.new_zeros(2)
    fn = getattr(D, "gmm_" + label)
    args = () if label == "mean" else (y,)
    score = fn(l, m, s, *args)
    with torch.no_grad():
        torch.testing.assert_close(score, fn(l, m, s, *args), atol=0., rtol=0.)
    gradient, = torch.autograd.grad(score.sum(), l)
    p = math.exp(-gap) / (1 + math.exp(-gap))
    q = 1 - p
    phi = lambda x: math.exp(-.5*x*x) / math.sqrt(2*math.pi)
    cdf = lambda x: .5 * math.erfc(-x/math.sqrt(2))
    moment = lambda x, s: x * (2*cdf(x/s)-1) + 2*s*phi(x/s)
    dp = cdf(11.) - cdf(1.)
    derivative = {
        "mean": 10., "cdf": -dp, "prob_above": dp, "brier_up": 2*(q*cdf(1.) + p*cdf(11.))*dp,
        "nll": (phi(1.)-phi(11.)) / (q*phi(1.)+p*phi(11.)),
        "crps": moment(11., 1.)-moment(1., 1.)-(q-p)*(moment(10., math.sqrt(2))-moment(0., math.sqrt(2))),
    }[label]
    g = derivative * p*q
    expected = l.new_tensor([[-g, g, 0.], [g, -g, 0.]])
    torch.testing.assert_close(gradient, expected, atol=0., rtol=5e-6 if dtype == torch.float32 else 1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,gap,width", [(torch.float16, 20., 1.e-4),
                                              (torch.float32, 110., 1.e-20),
                                              (torch.float64, 760., 1.e-200)])
@pytest.mark.parametrize("label", ["cdf", "prob_above", "brier_up", "cached_brier"])
def test_underflowing_weight_keeps_representable_density(device, dtype, gap, width, label):
    l = torch.tensor([[0., -gap, -torch.inf]], dtype=dtype, device=device, requires_grad=True)
    m = l.new_tensor([[0., width, torch.nan]], requires_grad=True)
    s = l.new_tensor([[1., width, 0.]], requires_grad=True)
    y = l.new_zeros(1)
    if label == "cached_brier":
        val = D.gmm_brier_up(l, m, s, y, _w=D.mixture_weights(l))
    else:
        val = getattr(D, "gmm_" + label)(l, m, s, y)
    dm, ds = torch.autograd.grad(val.sum(), (m, s))
    # z=1 at the rare atom. For Brier(y=0), 2*P(up) rounds to 1.
    density = math.exp(-gap - .5 - .5*math.log(2*math.pi) - math.log(s[0,1].item()))
    sign = -1. if label == "cdf" else 1.
    for v, expected in [(dm, sign*density), (ds, -sign*density)]:
        assert v.isfinite().all() and v[0, 2] == 0
        tol = {torch.float16: .02, torch.float32: 3e-5, torch.float64: 2e-12}[dtype]
        torch.testing.assert_close(v[0, 1], l.new_tensor(expected), rtol=tol, atol=0.)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_smallest_saturated_mass_survives_tail_evaluation(device, dtype):
    tiny = torch.finfo(dtype).tiny * torch.finfo(dtype).eps
    logits = torch.tensor([[0., math.log(tiny)]], device=device, dtype=dtype)
    locations = logits.new_tensor([[-50., 50.]])
    widths = torch.ones_like(logits)
    threshold = logits.new_zeros(1)
    assert D.gmm_prob_above(logits, locations, widths, threshold).item() == tiny
    assert D.gmm_cdf(logits, -locations, widths, threshold).item() == tiny


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", [11, 23, 47])
def test_noncontiguous_component_indices_and_masked_band_power(device, seed):
    from rmf.models.dir_extras import spectral_features
    generator = torch.Generator().manual_seed(seed)
    # Every component wins a row. Read non-contiguous inputs on both devices.
    mu = torch.arange(5., device=device).expand(5, 5)
    y = torch.arange(5., device=device)
    logits = torch.zeros_like(mu, requires_grad=True)
    sigma = torch.full_like(mu, .05)
    loss = D.gmm_nll(logits, mu, sigma, y)
    expected = math.log(5 * .05 * math.sqrt(2 * math.pi))
    torch.testing.assert_close(loss, torch.full_like(loss, expected))
    grad, = torch.autograd.grad(loss.sum(), logits)
    torch.testing.assert_close(grad, .2 - torch.eye(5, device=device))
    x = torch.randn(7, 64, generator=generator)
    mask = torch.rand(7, 64, generator=generator) > .3
    mask[0] = False
    x[~mask] = torch.nan
    for n in (31, 64):
        got = spectral_features(x[:, :n].to(device), mask[:, :n].to(device))
        expected = spectral_features(x[:, :n].double(), mask[:, :n]).float()
        torch.testing.assert_close(got.cpu(), expected, atol=3e-6, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,gap,width,z", [(torch.float32, 80., 1e-17, 9.),
                                               (torch.float64, 650., 1e-140, 16.),
                                               (torch.float32, 103., 1e-18, 1.)])
def test_tail_density_survives_intermediate_underflow(device, dtype, gap, width, z):
    logits = torch.tensor([[0., -gap]], dtype=dtype, device=device)
    s = logits.new_tensor([[1., width]], requires_grad=True)
    m = logits.new_tensor([[0., width*z]], requires_grad=True)
    assert logits.softmax(-1)[0, 1] > 0
    z = m[0, 1].item() / s[0, 1].item()
    density = math.exp(-gap - .5*z*z - .5*math.log(2*math.pi) - math.log(s[0, 1].item()))
    for fn in [D.gmm_prob_above, D.gmm_brier_up]:
        dm, ds = torch.autograd.grad(fn(logits, m, s, logits.new_zeros(1)).sum(), (m, s))
        for v, expected in [(dm, density), (ds, -density*z)]:
            torch.testing.assert_close(v[0, 1], logits.new_tensor(expected), rtol=3e-5, atol=0.)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["var", "arith_mean", "arith_var"])
def test_saturated_logit_moment_gradient(device, name):
    # Both conditional variances are one on the log scale. On the
    # arithmetic scale the second distribution is e times the first
    # before subtracting the common offset of 1.
    logits = torch.tensor([[0., -45.]], dtype=torch.float64, device=device, requires_grad=True)
    loc = logits.new_tensor([[0., 1.]])
    p = math.exp(-45.) / (1 + math.exp(-45.))
    diff = math.exp(.5) * math.expm1(1.)
    within = math.e * math.expm1(1.) * math.expm1(2.)
    slope = {"var": 1 - 2*p, "arith_mean": diff, "arith_var": within + (1-2*p)*diff**2}[name]
    value = getattr(D, "gmm_" + name)(logits, loc, torch.ones_like(loc))
    grad, = torch.autograd.grad(value.sum(), logits)
    target = p * (1-p) * slope
    torch.testing.assert_close(grad, logits.new_tensor([[-target, target]]), rtol=2e-13, atol=0.)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,gap", [(torch.float32, 20.), (torch.float64, 45.)])
@pytest.mark.parametrize("name", ["sign_loss", "median", "var50", "es50"])
def test_direction_and_risk_share_mixture_gradients(device, dtype, gap, name):
    from rmf import tailrisk, trainer
    from rmf.models.regime_head import gmm_quantiles

    logits = torch.tensor([[0., -gap]], dtype=dtype, device=device, requires_grad=True)
    loc = logits.new_tensor([[0., 11.]])
    s = torch.ones_like(loc)
    # At the dominant median the distant component has negligible
    # lower-tail mass. Slopes below are the limits as p tends to zero.
    phi = 1 / math.sqrt(2*math.pi)
    if name == "sign_loss":
        val = trainer._direction_bce(logits, loc, s, logits.new_ones(1))
        slope = -1.
    elif name == "median":
        val = gmm_quantiles(logits, loc, s, logits.new_tensor([.5]))
        slope = .5/phi
    else:
        v, es = tailrisk.gmm_var_es(logits, loc, s, alpha=.5)
        val, slope = (v, .5/phi) if name == "var50" else (es, 2*phi)
    grad, = torch.autograd.grad(val.sum(), logits)
    target = math.exp(-gap)*slope
    torch.testing.assert_close(grad, logits.new_tensor([[-target, target]]), rtol=2e-6, atol=0.)
