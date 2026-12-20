import math

import pytest
import torch
from rmf.models.persistent_scale import persistent_scale


def test_closed_form_and_short_identity_have_correct_gradients():
    h = torch.tensor([1,5,6,21,185], dtype=torch.float64)
    d = torch.tensor([1,0,0,1,8], dtype=torch.float64)
    queries = torch.stack([d,h],-1).unsqueeze(0)
    base = torch.tensor([[.5,-.25,-.12,.15,.7]], dtype=torch.float64, requires_grad=True)
    state = torch.tensor([math.log(3.)],dtype=torch.float64)
    value,scale = persistent_scale(base,state,torch.tensor([True]),queries,1.)
    direct=[]
    for delay,horizon in zip(d.to(torch.int64),h.to(torch.int64)):
        rates=[2**(-j/10) for j in range(int(delay)+1,int(delay+horizon)+1)]
        variance=sum(p+(1-p)/3. for p in rates)/len(rates)
        direct.append(.5*math.log(variance))
    fraction=.65*(1-5/h).clamp_min(0.)
    expected=base*(1-fraction)+fraction*torch.tensor(direct, dtype=base.dtype)
    torch.testing.assert_close(value,expected,rtol=1e-13,atol=1e-13)
    assert torch.equal(value[:,:2],base[:,:2])
    assert torch.equal(scale[:,:2],base[:,:2].exp())
    torch.testing.assert_close(torch.autograd.grad(value.sum(),base)[0],(1-fraction).unsqueeze(0))


def test_missing_state_and_boundaries():
    q=torch.tensor([[[1.,21.],[5.,200.]]]*3)
    x=torch.tensor([[.4,-.2],[.5,-.3],[1.8,-2.]])
    r=torch.tensor([3.,-3.,float("nan")])
    f,m=persistent_scale(x,r,torch.tensor([True,True,False]),q,1.)
    assert torch.isfinite(m).all()
    assert (f[0]<x[0]).all() and (f[1]>x[1]).all()
    torch.testing.assert_close(f[-1],x[-1])
    torch.testing.assert_close(m[-1],x[-1].clamp(-1.,1.).exp())


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_extreme_variance_ratio_and_long_delay_remain_finite(dtype):
    q = torch.tensor([[[360., 1.], [360., 21.]], [[360., 1.], [360., 21.]]], dtype=torch.float32)
    baseline = torch.full((2, 2), .2, dtype=dtype, requires_grad=True)
    ratio = torch.tensor([20., -100.], dtype=dtype, requires_grad=True)
    f, scale = persistent_scale(baseline, ratio, torch.ones(2, dtype=torch.bool), q, 2.)
    assert torch.isfinite(f).all() and torch.isfinite(scale).all()
    assert torch.equal(f[:, 0], baseline[:, 0])
    persistence = sum(2 ** (-j / 10.) for j in range(361, 382)) / 21.
    prior = [.5 * math.log(persistence + (1. - persistence) * math.exp(-r)) for r in (20., -100.)]
    weight = .65 * (1. - 5. / 21.)
    expected = [float(baseline.detach()[i, 1]) * (1. - weight) + value * weight for i, value in enumerate(prior)]
    tolerance = 2e-3 if dtype==torch.float16 else 3e-6
    torch.testing.assert_close(f[:, 1].double(), torch.tensor(expected, dtype=torch.float64), rtol=tolerance, atol=tolerance)
    for grad in torch.autograd.grad(f.sum(), (baseline, ratio)):
        assert torch.isfinite(grad).all()


def test_default_clipped_features_preserve_values_and_gradients():
    horizon = torch.tensor([1., 5., 21., 185.])
    delay = torch.tensor([0., 1., 1., 360.])
    queries = torch.stack((delay,horizon), dim=-1)[None].expand(201,-1,-1)
    ratio = torch.linspace(-3.,3.,201,requires_grad=True)
    initial = torch.linspace(-.8,.8,804).reshape(201,4).requires_grad_()
    observed = torch.arange(201) % 7 != 0
    f,m = persistent_scale(initial,ratio,observed,queries,1.)
    rate = math.log(2.)/10.
    p = torch.exp(-(delay+1.)*rate) * (-torch.expm1(-horizon*rate)) / (horizon*(-math.expm1(-rate)))
    prior = .5*torch.log1p((1.-p)*torch.expm1(-torch.where(observed,ratio,0.)[:,None]))
    old = torch.lerp(initial,prior,.65*(1.-5./horizon).clamp_min(0.)*observed[:,None])
    assert torch.equal(f,old) and torch.equal(m,old.clamp(-1.,1.).exp())
    for actual,reference in zip(torch.autograd.grad(f.sum(),(initial,ratio)), torch.autograd.grad(old.sum(),(initial,ratio))):
        assert torch.equal(actual,reference)
