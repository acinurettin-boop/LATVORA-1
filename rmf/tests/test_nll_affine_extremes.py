import math

import pytest
import torch

from rmf import dist


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("dtype,unit,tol", [(torch.float16, 50000., .006),
                                           (torch.float32, 3.e38, 3.e-6),
                                           (torch.float64, 1.5e308, 1.e-12)])
@pytest.mark.parametrize("centers,widths", [([-1.], [1.]), ([1., -1.], [.5, 1.])])
def test_finite_density_and_gradients_under_rescaling(dtype, unit, tol, centers, widths, device):
    logits = torch.arange(len(centers), dtype=dtype, device=device).requires_grad_()
    mu, sigma, outcome = [torch.tensor(x, dtype=dtype, device=device).requires_grad_()
                          for x in ([v*unit for v in centers], [v*unit for v in widths], unit)]
    lp = dist.gmm_logpdf(logits, mu, sigma, outcome)
    gradients = torch.autograd.grad(lp, (logits, mu, sigma, outcome))

    # Compare in coordinates small enough to use the textbook log density
    # directly. Preserve the actual rounded inputs at each precision.
    u = outcome.item()
    l = logits.detach().double().requires_grad_()
    m, s, y = [(x.detach().double()/u).requires_grad_() for x in (mu, sigma, outcome)]
    component = -.5*((y-m)/s).square() - s.log() - .5*math.log(2.*math.pi)
    expected = torch.logsumexp(l.log_softmax(-1) + component, -1)
    target = expected-math.log(u)
    torch.testing.assert_close(lp.double(), target, rtol=0., atol=max(tol, abs(target.item())*torch.finfo(dtype).eps))
    reference = torch.autograd.grad(expected, (l, m, s, y))
    for i,(actual,want) in enumerate(zip(gradients, reference, strict=True)):
        scaled = actual.double() * (u if i>0 else 1.)
        torch.testing.assert_close(scaled, want, rtol=tol, atol=tol)


def test_mixed_precision_density_divides_before_overflowing_half_precision_subtraction():
    mu = torch.tensor([-60000.], dtype=torch.float16)
    y = torch.tensor(60000., dtype=torch.float16)
    sigma = torch.tensor([2.], dtype=torch.float64)
    log_density = dist.gmm_logpdf(torch.zeros(1), mu, sigma, y)
    assert log_density.item() == pytest.approx(-.5*60000.**2-math.log(2.)-.5*math.log(2.*math.pi), abs=1.e-6, rel=0.)


def test_batched_transform_retains_extreme_and_ordinary_rows():
    scale = torch.tensor([[1.], [1.5e308]], dtype=torch.float64)
    args = (torch.zeros_like(scale), -scale, scale, scale[:, 0])
    torch.testing.assert_close(torch.vmap(dist.gmm_logpdf)(*args), dist.gmm_logpdf(*args))
