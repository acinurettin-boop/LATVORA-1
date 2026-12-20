"""Core numeric contracts: finite mixture scores must not lose their gradients."""
import math
import numpy as np
import pytest
import torch
from rmf import dist as D
from rmf.loss_options import temper_nll_z

# Match every Full Hybrid query grid, including both delays.  These are
# mathematical stress tests, not a fit or market performance claim.
GRIDS=[(60,(1,5,15,60)),(300,(1,3,12,72)),(900,(1,4,24,96)),(3600,(1,6,24)),(86400,(1,5,21))]
DEVICES=["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
DTYPES=[torch.float32,torch.float64]

@pytest.mark.parametrize("sec,hs",GRIDS)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("device",DEVICES)
def test_narrow_tail_gradients_across_query_cells(sec,hs,dtype,device):
    # Train-time sampling can reach every integer horizon, not only eval_dh.
    shape=(2,2*max(hs),2)
    width=1e-20 if dtype==torch.float32 else 1e-200
    l=torch.zeros(shape,dtype=dtype,device=device)
    # One row with a structural zero, the other with a positive narrow component.
    l[0,:,1]=-torch.inf
    l.requires_grad_()
    m=torch.zeros_like(l,requires_grad=True)
    s=torch.ones_like(l);s[...,1]=width;s.requires_grad_()
    y=torch.ones(shape[:-1],dtype=dtype,device=device)
    y[:,1::2]=-1.;y.requires_grad_()
    nn=D.gmm_nll(l,m,s,y)
    cr=D.gmm_crps(l,m,s,y)
    br=D.gmm_brier_up(l,m,s,y)
    np.testing.assert_allclose(nn.detach().cpu().numpy()[0],.5+.5*math.log(2*math.pi),rtol=3e-7)
    np.testing.assert_allclose(nn.detach().cpu().numpy()[1],.5+.5*math.log(2*math.pi)+math.log(2),rtol=3e-7)
    for v in (nn,cr,br):
        grads=torch.autograd.grad(v.sum(),(l,m,s),retain_graph=True)
        assert torch.isfinite(v).all()
        assert all(torch.isfinite(g).all() for g in grads)
        for g in grads:assert torch.equal(g[0,:,1],torch.zeros_like(g[0,:,1]))
    g=torch.autograd.grad(nn.sum(),s)[0]
    assert torch.equal(g[...,1],torch.zeros_like(g[...,1]))
    # The narrow positive component still has CRPS self-interaction:
    # its scale gradient must not be suppressed merely because the NLL is tiny.
    g=torch.autograd.grad(cr.sum(),s)[0]
    torch.testing.assert_close(g[1,:,1],torch.full_like(g[1,:,1],-0.25/math.sqrt(math.pi)),rtol=3e-6,atol=1e-7)

@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("device",DEVICES)
def test_extreme_finite_tempered_loss_keeps_value_and_gradient(dtype,device):
    x=torch.tensor([torch.finfo(dtype).max],dtype=dtype,device=device,requires_grad=True)
    tau=.75;cap=40.
    got=temper_nll_z(x,cap,tau)
    expected=cap+tau*(math.log(float(x.detach().cpu()))-math.log(tau))
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got,torch.tensor([expected],dtype=dtype,device=device),rtol=2e-7,atol=0.)
    grad,=torch.autograd.grad(got.sum(),x)
    assert torch.isfinite(grad).all() and (grad>0).all()
    torch.testing.assert_close(grad,torch.full_like(grad,tau/torch.finfo(dtype).max),rtol=2e-6,atol=0.)

@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("device",DEVICES)
def test_narrow_variance_translation_and_arithmetic_moments(dtype,device):
    # Same component width, different mean: variance must not depend on the common translation.
    l=torch.zeros(2,1,dtype=dtype,device=device)
    m=torch.tensor([[1.],[10.]],dtype=dtype,device=device,requires_grad=True)
    s=torch.full_like(m,1e-4,requires_grad=True)
    var=D.gmm_var(l,m,s)
    torch.testing.assert_close(var,s[...,0].square(),rtol=1e-7,atol=0.)
    a=D.gmm_arith_var(l,m,s)
    expected=torch.exp(2*m[...,0]+s[...,0].square())*torch.expm1(s[...,0].square())
    torch.testing.assert_close(a,expected,rtol=2e-6,atol=0.)
    g=torch.autograd.grad((var+a).sum(),(m,s))
    assert all(torch.isfinite(x).all() for x in g)

@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("device",DEVICES)
def test_arithmetic_variance_of_nearly_equal_components(dtype,device):
    l=torch.zeros(1,2,dtype=dtype,device=device)
    m=torch.tensor([[1.,1.00001]],dtype=dtype,device=device,requires_grad=True)
    s=torch.full_like(m,1e-5,requires_grad=True)
    result=D.gmm_arith_var(l,m,s)
    ref=D.gmm_arith_var_np(l.cpu().numpy(),m.detach().cpu().numpy(),s.detach().cpu().numpy())
    assert np.all(ref>0)
    np.testing.assert_allclose(result.detach().cpu().numpy(),ref,rtol=3e-6,atol=0.)
    g=torch.autograd.grad(result.sum(),(m,s))
    assert all(torch.isfinite(x).all() for x in g)


@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("device",DEVICES)
def test_near_zero_expected_return_retains_jensen_term(dtype,device):
    l=torch.zeros((2,4),dtype=dtype,device=device)
    m=torch.zeros_like(l,requires_grad=True)
    s=torch.full_like(l,1e-9,requires_grad=True)
    result=D.gmm_arith_mean(l,m,s)
    want=torch.expm1(0.5*s[...,0].square())
    torch.testing.assert_close(result,want,rtol=3e-7,atol=0.)
    assert (result>0).all()
    np.testing.assert_allclose(D.gmm_arith_mean_np(l.cpu().numpy(),m.detach().cpu().numpy(),s.detach().cpu().numpy()),
                               want.detach().cpu().double().numpy(),rtol=3e-7,atol=0.)
    grads=torch.autograd.grad(result.sum(),(m,s))
    torch.testing.assert_close(grads[0],torch.full_like(m,.25),rtol=3e-7,atol=0.)
    torch.testing.assert_close(grads[1],s*.25,rtol=3e-7,atol=0.)

def test_rare_weighted_remote_component_variance_remains_finite():
    l=torch.tensor([[0.,-1400.]],dtype=torch.float64)
    m=torch.tensor([[1e308,-1e308]],dtype=torch.float64)
    s=torch.ones_like(m)
    actual=D.gmm_var(l,m,s)
    expected=1.+math.exp(-1400.+2.*(math.log(1e308)+math.log(2.)))
    torch.testing.assert_close(actual,torch.tensor([expected],dtype=torch.float64),rtol=2e-13,atol=0.)
    assert torch.isfinite(actual).all()

def test_large_finite_tail_temperature_does_not_become_inf_in_float32():
    x=torch.tensor([40.,41.,100.,1e7],requires_grad=True)
    y=temper_nll_z(x,40.,1e100)
    torch.testing.assert_close(x,y,rtol=0.,atol=0.)
    grad,=torch.autograd.grad(y.sum(),x)
    torch.testing.assert_close(grad,torch.ones_like(grad),rtol=0.,atol=0.)
