"""Frozen REL cache and neural objective must score the same valid labels."""
import numpy as np
import pytest
import torch
from rmf import dist as D,relational as R

@pytest.mark.parametrize("sec,hmax",[(60,60),(300,72),(900,96),(3600,24),(86400,21)])
@pytest.mark.parametrize("loss_weights",[(.5,1.5,.05),(1.,0.,0.),(0.,1.,.05)])
@pytest.mark.parametrize("persistent", [False, True])
def test_frozen_stage_c_ignores_masked_labels_before_math(sec,hmax,loss_weights,persistent):
    q=2*hmax;dev=torch.device("cpu");dt=torch.float64
    # One valid row, one completely invalid row. Within the first row,
    # deliberately omit a fraction of the queries.
    v=torch.ones((2,q),dtype=torch.bool);v[0,1::3]=False;v[1]=False
    l=torch.zeros((2,q,2),dtype=dt);m=torch.zeros_like(l);s=torch.ones_like(l)
    f=torch.zeros((2,q),dtype=dt);sc=torch.ones_like(f)*.01;y=torch.ones_like(f)*.003
    pair=R.crps_pair(l,m,s);ref=torch.ones_like(f)
    cache=dict(logits=l,mu=m,sigma=s,f=f,scale=sc,y=y,valid=v,pair=pair,ref=ref)
    if persistent:
        cache.update(loading_gain=torch.full_like(f,.6),scale_reserve=torch.full_like(f,1.1))
    xs=torch.tensor([[.3],[.5]],dtype=dt);g=torch.zeros(2,dtype=torch.long)
    psi=torch.linspace(.2,1.,q,dtype=dt).unsqueeze(-1)
    def run(c,x):
        load=torch.tensor([[[.15]]],dtype=dt,requires_grad=True)
        kw=dict(clip=1.,w_nll=loss_weights[0],w_crps=loss_weights[1],w_brier=loss_weights[2],
                dev=dev,chunk=1,ref_max=4.,nll_soft_cap=40.,nll_tail_tau=5.)
        score=R.data_loss(c,x,g,psi,load,backward=True,**kw)
        return score,load.grad
    a,ga=run(cache,xs)
    dirty={k:x.clone() for k,x in cache.items()}
    for k in ("logits","mu","sigma","f","scale","y","pair","ref","loading_gain","scale_reserve"):
        if k in dirty:
            dirty[k][~v]=torch.nan
    dirty_xs=xs.clone();dirty_xs[1]=torch.nan
    b,gb=run(dirty,dirty_xs)
    assert np.isfinite(b) and torch.isfinite(gb).all()
    assert a==b
    torch.testing.assert_close(ga,gb,rtol=0,atol=0)

@pytest.mark.parametrize("sec,hmax",[(60,60),(300,72),(900,96),(3600,24),(86400,21)])
def test_frozen_crps_pair_uses_exact_structural_zero_contract(sec,hmax):
    q=2*hmax
    l=torch.tensor([0.,-torch.inf],dtype=torch.float64).expand(1,q,2)
    m=torch.tensor([.25,1e308],dtype=torch.float64).expand_as(l)
    s=torch.tensor([1.,1e308],dtype=torch.float64).expand_as(l)
    y=torch.zeros((1,q),dtype=torch.float64)
    want=R.crps_pair(l[...,:1],m[...,:1],s[...,:1])
    got=R.crps_pair(l,m,s)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got,want,rtol=0,atol=0)
    # Native cached objective must be exactly the same CRPS as the primary
    # objective even when a component is structurally absent.
    cache=dict(logits=l,mu=m,sigma=s,f=y.clone(),scale=torch.ones_like(y),y=y,
               valid=torch.ones_like(y,dtype=torch.bool),pair=got)
    x=torch.zeros((1,1),dtype=torch.float64);g=torch.zeros(1,dtype=torch.long)
    psi=torch.ones((q,1),dtype=torch.float64);P=torch.zeros((1,1,1),dtype=torch.float64,requires_grad=True)
    val=R.data_loss(cache,x,g,psi,P,clip=1.,w_nll=0.,w_crps=1.,dev=torch.device("cpu"),backward=True)
    assert val==float(D.gmm_crps(l,m,s,y).mean())
    assert torch.isfinite(P.grad).all()
