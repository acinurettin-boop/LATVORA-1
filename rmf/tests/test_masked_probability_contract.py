"""Regressions for structural zero mass and unread masked context."""
import math
import numpy as np
import pytest
import torch
from rmf import dist as D, calibration as C
from rmf.models.latent_set import MaskedMHA
from rmf.models.scale_encoder import _Attention
from rmf.models.cross_channel import cross_tokens

DEVICES=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])
GRIDS=[(60,60),(300,72),(900,96),(3600,24),(86400,21)]

@pytest.mark.parametrize("cls",[MaskedMHA,_Attention])
@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
def test_attention_masked_keys_and_empty_rows(cls,device,dtype):
    torch.manual_seed(11)
    module=cls(4,2).to(device=device,dtype=dtype).eval()
    q=torch.randn(2,3,4,device=device,dtype=dtype)
    k=torch.randn(2,3,4,device=device,dtype=dtype)
    mask=torch.tensor([[True,False,False],[False,False,False]],device=device)
    k[~mask]=0
    clean=module(q,k,mask)
    dirty=k.clone();dirty[~mask]=torch.nan;dirty.requires_grad_()
    out=module(q,dirty,mask)
    assert torch.isfinite(clean).all() and torch.isfinite(out).all()
    torch.testing.assert_close(out,clean,rtol=0.,atol=0.)
    assert torch.equal(out[1],torch.zeros_like(out[1]))
    out.sum().backward()
    assert torch.isfinite(dirty.grad).all() and torch.equal(dirty.grad[~mask],torch.zeros_like(dirty.grad[~mask]))
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())

@pytest.mark.parametrize("device",DEVICES)
def test_masked_attention_finite_negative_bias_cannot_give_mass_to_invalid_keys(device):
    torch.manual_seed(23)
    m=MaskedMHA(4,2).to(device).eval()
    q=torch.randn(1,3,4,device=device);k=torch.randn(1,3,4,device=device)
    mask=torch.tensor([[True,False,False]],device=device)
    bias=torch.full((1,2,3,3),-2e30,device=device)
    expected=m(q,k[:,:1],torch.ones(1,1,dtype=torch.bool,device=device))
    torch.testing.assert_close(m(q,k,mask,bias),expected,atol=1e-7,rtol=1e-6)

def test_cross_channel_ignores_invalid_metadata_and_absent_fresh_bars():
    valid=torch.tensor([[True,False]])
    batch=dict(pair_z=torch.ones(1,2,4),pair_obs=torch.ones(1,2,4,dtype=torch.bool),
        tgt_pair_z=torch.ones(1,4),tgt_pair_obs=torch.ones(1,4,dtype=torch.bool),
        ctx_dt=torch.zeros(1,2),ctx_bar=torch.ones(1,2),fresh_n=torch.zeros(1,2),
        fresh_z=torch.zeros(1,2),fresh_sq=torch.zeros(1,2))
    base=cross_tokens(batch,valid,[1],2.,2)
    batch["ctx_dt"][0,1]=torch.nan;batch["ctx_bar"][0,1]=torch.nan
    batch["fresh_z"][:]=torch.nan;batch["fresh_sq"][:]=torch.nan
    got=cross_tokens(batch,valid,[1],2.,2)
    for a,b in zip(base,got):
        assert torch.isfinite(b).all()
        torch.testing.assert_close(a,b,rtol=0.,atol=0.)

@pytest.mark.parametrize("sec,max_h",GRIDS)
def test_calibration_zero_mass_is_not_reintroduced(sec,max_h):
    n=2*max_h
    w=np.tile([1.,0.],(n,1));mu=np.tile([0.,1.e308],(n,1));s=np.tile([1.,1.],(n,1))
    y=np.zeros(n)
    expected=D.gmm_crps_np(np.zeros((n,1)),mu[:,:1],s[:,:1],y)
    np.testing.assert_array_equal(C._mean_crps(w,mu,s,y,1.),expected)
    assert C._scale_loss_fn(w,mu,s,y,"crps")(1.)==expected.mean()

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
def test_structural_zero_components_cannot_contaminate_crps(device,dtype):
    large=torch.finfo(dtype).max*.75
    l=torch.tensor([[0.,-torch.inf]],device=device,dtype=dtype,requires_grad=True)
    m=torch.tensor([[0.,large]],device=device,dtype=dtype,requires_grad=True)
    s=torch.tensor([[1.,large]],device=device,dtype=dtype,requires_grad=True)
    y=torch.zeros(1,device=device,dtype=dtype)
    val=D.gmm_crps(l,m,s,y)
    expected=D.gmm_crps(l[:,:1],m[:,:1],s[:,:1],y)
    assert torch.isfinite(val).all()
    torch.testing.assert_close(val,expected,rtol=0.,atol=0.)
    g=torch.autograd.grad(val.sum(),(l,m,s))
    assert all(torch.isfinite(a).all() and a[0,1]==0 for a in g)
    ln,mn,sn,yn=[a.detach().cpu().double().numpy() for a in (l,m,s,y)]
    np.testing.assert_array_equal(D.gmm_crps_np(ln,mn,sn,yn),D.gmm_crps_np(ln[:,:1],mn[:,:1],sn[:,:1],yn))

@pytest.mark.parametrize("device",DEVICES)
def test_half_precision_attention_does_not_overflow_mask_sentinel(device):
    m=MaskedMHA(4,2).to(device=device,dtype=torch.float16).eval()
    q=torch.ones((2,2,4),device=device,dtype=torch.float16)
    k=q.clone();mask=torch.tensor([[True,False],[False,False]],device=device)
    out=m(q,k,mask)
    assert torch.isfinite(out).all()
    assert torch.equal(out[1],torch.zeros_like(out[1]))
