"""NLL/CRPS sibling probability-gradient contracts on all train query cells."""
import math
import numpy as np
import pytest
import torch
from rmf import dist as D

GRIDS=[(60,60),(300,72),(900,96),(3600,24),(86400,21)]
DEVICES=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])
DTYPES=[torch.float32,torch.float64]

@pytest.mark.parametrize("sec,horizon",GRIDS)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("device",DEVICES)
def test_saturated_probability_gradients(sec,horizon,dtype,device):
    shape=(2,2*horizon,2)
    logits=torch.zeros(shape,device=device,dtype=dtype,requires_grad=True)
    loc=torch.zeros_like(logits);loc[...,1]=1.;loc.requires_grad_()
    width=torch.ones_like(logits);width[...,1]=1e-20 if dtype==torch.float32 else 1e-200;width.requires_grad_()
    y=torch.full(shape[:-1],2.,device=device,dtype=dtype);y[:,1::2]=-2.
    for fn in (D.gmm_brier_up,D.gmm_cdf,D.gmm_prob_above):
        score=fn(logits,loc,width,y)
        grads=torch.autograd.grad(score.sum(),(logits,loc,width),retain_graph=True)
        assert torch.isfinite(score).all()
        assert all(torch.isfinite(g).all() for g in grads)
        # The saturated narrow component's width/location derivatives are
        # unrepresentably small; its weight derivative still contributes.
        assert torch.equal(grads[1][...,1],torch.zeros_like(grads[1][...,1]))
        assert torch.equal(grads[2][...,1],torch.zeros_like(grads[2][...,1]))
        assert (grads[0][...,1].abs()>0).all()

@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("device",DEVICES)
def test_zero_weight_remote_component_probability(dtype,device):
    big=torch.finfo(dtype).max*.8
    l=torch.tensor([[0.,-torch.inf]],device=device,dtype=dtype,requires_grad=True)
    m=torch.tensor([[big,-big]],device=device,dtype=dtype,requires_grad=True)
    s=torch.tensor([[1.,big]],device=device,dtype=dtype,requires_grad=True)
    y=torch.tensor([big],device=device,dtype=dtype)
    for fn in (D.gmm_cdf,D.gmm_prob_above,D.gmm_brier_up):
        got=fn(l,m,s,y);want=fn(l[:,:1],m[:,:1],s[:,:1],y)
        torch.testing.assert_close(got,want,rtol=0.,atol=0.)
        g=torch.autograd.grad(got.sum(),(l,m,s),retain_graph=True)
        assert all(torch.isfinite(v).all() and v[0,1]==0. for v in g)

def test_numpy_zero_weight_remote_component_probability():
    big=np.finfo(float).max*.8
    l=np.array([[0.,-np.inf]]);m=np.array([[big,-big]]);s=np.array([[1.,big]]);y=np.array([big])
    for fn in (D.gmm_cdf_np,D.gmm_prob_above_np,D.gmm_brier_up_np):
        np.testing.assert_array_equal(fn(l,m,s,y),fn(l[:,:1],m[:,:1],s[:,:1],y))

@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("device",DEVICES)
def test_large_finite_width_tail_uses_representable_ratio(dtype,device):
    big=torch.finfo(dtype).max*.8
    l=torch.zeros((1,1),device=device,dtype=dtype)
    m=torch.zeros_like(l)
    s=torch.full_like(l,big)
    y=torch.full((1,),big,device=device,dtype=dtype)
    expected=.5*math.erfc(-1./math.sqrt(2.))
    torch.testing.assert_close(D.gmm_cdf(l,m,s,y),torch.full_like(y,expected),rtol=2e-7,atol=0.)
    torch.testing.assert_close(D.gmm_prob_above(l,m,s,y),torch.full_like(y,1.-expected),rtol=2e-7,atol=0.)

def test_numpy_large_finite_width_tail_uses_representable_ratio():
    big=np.finfo(float).max*.8
    l=np.zeros((1,1));m=np.zeros_like(l);s=np.full_like(l,big);y=np.array([big])
    np.testing.assert_allclose(D.gmm_cdf_np(l,m,s,y),[.5*math.erfc(-1./math.sqrt(2.))],rtol=2e-15,atol=0.)


@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("device",DEVICES)
def test_underflowed_probability_retains_representable_gradient(dtype,device):
    # phi(z) itself is below the dtype's range, but division by a tiny
    # positive sigma recovers a finite derivative. It must not be set to zero.
    w,z=(1e-20,16.) if dtype==torch.float32 else (1e-200,40.5)
    l=torch.zeros(1,1,device=device,dtype=dtype)
    m=torch.zeros_like(l,requires_grad=True)
    s=torch.full_like(l,w,requires_grad=True)
    x=torch.full((1,),w*z,device=device,dtype=dtype)
    prob=D.gmm_prob_above(l,m,s,x)
    g_m,g_s=torch.autograd.grad(prob.sum(),(m,s))
    actual_z=float(x.detach().cpu())/float(s.detach().cpu())
    expected=math.exp(-.5*actual_z**2-.5*math.log(2*math.pi)-math.log(float(s.detach().cpu())))
    torch.testing.assert_close(g_m,torch.full_like(g_m,expected),rtol=4e-5 if dtype==torch.float32 else 2e-12,atol=0.)
    torch.testing.assert_close(g_s,torch.full_like(g_s,expected*actual_z),rtol=4e-5 if dtype==torch.float32 else 2e-12,atol=0.)
    assert (g_m>0).all() and (g_s>0).all()
