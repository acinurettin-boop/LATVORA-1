"""Analytic gradient and forward checks for tail scores and training quantiles."""
import math
import pytest
import torch
from scipy import special, stats

from rmf import dist, tailrisk
from rmf.models.regime_head import gmm_quantiles


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm required"))])
def device(request):
    return request.param


@pytest.mark.parametrize("scale,level", [(1., 1e-9), (1e6, .05), (1e6, .95)])
@pytest.mark.parametrize("quantity", ["quantile", "var", "es"])
def test_tail_location_scale_equivariance(device, scale, level, quantity):
    logits = torch.zeros(1, 1, device=device)
    mu = torch.zeros_like(logits, requires_grad=True)
    sigma = torch.full_like(logits, scale, requires_grad=True)
    tau = logits.new_tensor([level])
    z = special.ndtri(tau.item())
    if quantity == "quantile":
        value = gmm_quantiles(logits, mu, sigma, tau)
    else:
        v, e = tailrisk.gmm_var_es(logits, mu, sigma, level)
        value = v if quantity == "var" else e
        if quantity == "es":
            z = -stats.norm.pdf(z) / tau.item()
    dm, ds = torch.autograd.grad(value.sum(), (mu, sigma))
    assert value.item() / scale == pytest.approx(z, rel=2e-5)
    assert dm.item() == pytest.approx(1., abs=2e-5)
    assert ds.item() == pytest.approx(z, rel=3e-5)


def test_tail_median_agrees_with_training_on_split_mixture(device):
    m = torch.tensor([[-10., 10.]], device=device, requires_grad=True)
    s = torch.full_like(m, .1)
    l = torch.zeros_like(m)
    v, e = tailrisk.gmm_var_es(l, m, s, .5)
    assert v.item() == pytest.approx(0., abs=1e-6)
    assert e.item() == pytest.approx(-10.)
    dm, = torch.autograd.grad(v.sum(), m)
    torch.testing.assert_close(dm, torch.full_like(dm, .5))


@pytest.mark.parametrize("y0", [.7, -2., 100.])
def test_student_crps_location_scale_and_outcome(device, y0):
    m = torch.zeros(1, 1, device=device, dtype=torch.float64, requires_grad=True)
    s = torch.ones_like(m, requires_grad=True)
    y = m.new_tensor([y0], requires_grad=True)
    df = 5.
    score = dist.tmm_crps(torch.zeros_like(m), m, s, torch.full_like(m, df), y)
    dm, ds, dy = torch.autograd.grad(score.sum(), (m, s, y))
    slope = 2*stats.t.cdf(y0, df) - 1
    offset = 2*math.sqrt(df)/(df-1)*special.beta(.5, df-.5)/special.beta(.5, df/2)**2
    ref = y0*slope + 2*(df+y0*y0)/(df-1)*stats.t.pdf(y0, df) - offset
    assert score.item() == pytest.approx(ref, abs=2e-6)
    assert dy.item() == pytest.approx(slope, abs=2e-6)
    assert dm.item() == pytest.approx(-slope, abs=2e-6)
    assert ds.item() == pytest.approx(ref-y0*slope, abs=2e-6)


@pytest.mark.parametrize("score", ["nll", "cdf", "crps"])
def test_student_masked_component_is_absent(device, score):
    params = [torch.tensor([x], device=device, dtype=torch.float64, requires_grad=True) for x in
              ([0., -torch.inf], [.25, torch.nan], [1., 0.], [3., 0.])]
    y = params[0].new_tensor([.4])
    fn = getattr(dist, "tmm_" + score)
    kwargs = {"n": 40} if score == "crps" else {}
    value = fn(*params, y, **kwargs)
    ref = fn(*(x[:, :1] for x in params), y, **kwargs)
    torch.testing.assert_close(value, ref)
    for g in torch.autograd.grad(value.sum(), params):
        assert g.isfinite().all() and g[0, 1] == 0.


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_extreme_quantile_has_valid_bracket(device, dtype):
    l = torch.zeros(1, 1, device=device, dtype=dtype)
    tau = l.new_tensor([1.e-35, 1.e-9, .25, .999999])
    result = gmm_quantiles(l, l, torch.ones_like(l), tau)
    expected = torch.special.ndtri(tau.cpu().double()).to(l)
    torch.testing.assert_close(result[0], expected, rtol=2e-6, atol=1.e-6)


def test_student_nearly_gaussian_centre_is_normalised(device):
    mu = torch.zeros(1, 1, device=device)
    sigma = torch.ones_like(mu)
    df = torch.full_like(mu, 10000., requires_grad=True)
    y = mu.new_zeros(1, requires_grad=True)
    val = dist.tmm_cdf(mu, mu, sigma, df, y)
    assert val.item() == pytest.approx(.5, abs=1e-6)
    dy, ddf = torch.autograd.grad(val.sum(), (y, df))
    assert dy.item() == pytest.approx(stats.t.pdf(0., 10000.), abs=2e-6)
    assert abs(ddf.item()) < 1e-8
    assert dist.tmm_logpdf(mu, mu, sigma, df, y).item() == pytest.approx(stats.t.logpdf(0., 10000.), abs=1.e-6)


def test_drawdown_preserves_small_variance_at_large_offset(device):
    from rmf.trainer import _drawdown_quantiles

    m = torch.tensor([[1.e4, torch.nan]], device=device, requires_grad=True)
    s = torch.tensor([[.5, 0.]], device=device, requires_grad=True)
    l = m.new_tensor([[0., -torch.inf]])
    levels = m.new_tensor([.05, .25, .45])
    ref = torch.special.ndtri(levels.cpu()).to(m)
    q = _drawdown_quantiles(l, m, s, m.new_ones(1))
    torch.testing.assert_close(q[0], .5*ref)
    dm, ds = torch.autograd.grad(q.sum(), (m, s))
    torch.testing.assert_close(dm, torch.zeros_like(m))
    torch.testing.assert_close(ds, m.new_tensor([[ref.sum().item(), 0.]]))


@pytest.mark.parametrize("fn", [dist.tmm_crps, dist.tmm_cdf, dist.tmm_logpdf, gmm_quantiles, tailrisk.gmm_var_es])
def test_mixture_autograd_matches_finite_differences(fn):
    def row(data):
        return torch.tensor([data], dtype=torch.float64, requires_grad=True)

    args = [row([-.1, .3]), row([-.4, .9]), row([.5, 1.5])]
    if fn is gmm_quantiles:
        args.append(torch.tensor([.05, .5, .95], dtype=torch.float64))
    elif fn is not tailrisk.gmm_var_es:
        args.extend((row([5., 8.]), row(.2)))
    assert torch.autograd.gradcheck(fn, args, atol=2e-6, rtol=1e-4)
