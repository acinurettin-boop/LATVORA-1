"""A small posterior can still make a representable contribution to the NLL gradient."""
import math

import pytest
import torch

from rmf.dist import gmm_nll


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("dtype,width,residual", [
    (torch.float16, .001, 7.5),
    (torch.float16, .0001, 8.),
    (torch.bfloat16, .001, 14.25),
    (torch.bfloat16, .000001, 15.6),
])
def test_narrow_component_has_correct_nll_gradient(device, autocast, dtype, width, residual):
    args = [torch.tensor(v, dtype=dtype, device=device, requires_grad=True)
            for v in ([0., 0.], [0., -width*residual], [1., width], 0.)]
    with torch.autocast(device, enabled=autocast, dtype=dtype):
        actual = gmm_nll(*args)
    grad = torch.autograd.grad(actual, args)

    logits, means, scales, y = (v.detach().double() for v in args)
    z = (y-means) / scales
    joint = logits.log_softmax(-1) - scales.log() - .5*z.square() - .5*math.log(2*math.pi)
    responsibility = joint.softmax(-1)
    dm = -responsibility*z/scales
    ds = responsibility*(1.-z.square())/scales
    assert actual.dtype == (torch.float32 if autocast and device=="cuda" else dtype)
    torch.testing.assert_close(actual, -joint.logsumexp(-1).to(actual.dtype), atol=0., rtol=.012)
    assert dm[1].to(dtype) != 0 and ds[1].to(dtype) != 0
    for observed, expected in zip(grad, (logits.softmax(-1)-responsibility, dm, ds, -dm.sum())):
        torch.testing.assert_close(observed, expected.to(dtype), atol=0., rtol=.012)


def test_mixed_precision_nll_preserves_float64_and_explicit_logweights():
    logits = torch.tensor([.12, -.2], dtype=torch.float16, requires_grad=True)
    means = torch.tensor([0., .006], dtype=torch.float16, requires_grad=True)
    scales = torch.tensor([1., .001], dtype=torch.float64, requires_grad=True)
    y = torch.tensor(.001, dtype=torch.float32, requires_grad=True)
    log_weights = logits.double().log_softmax(-1)
    nll = gmm_nll(logits, means, scales, y, _lw=log_weights)
    expected = -torch.logsumexp(log_weights - scales.log() - .5*((y.double()-means.double())/scales).square()
                                - .5*math.log(2*math.pi), -1)
    assert nll.dtype == torch.float64
    torch.testing.assert_close(nll, expected, atol=1e-12, rtol=1e-12)
