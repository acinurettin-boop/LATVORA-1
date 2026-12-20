"""Score only mature cells, fail explicitly on broken forecasts for those cells."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from rmf import dist as D, trainer as T
from rmf.loss_domain import loss_inputs
from rmf.horizon_loss import horizon_loss_mean
from rmf.gradient_clip import clip_grad_norm_stable_
from test_trainer_options import release_cfg, daily_store, WEIGHTS

GRIDS=[(60,60),(300,72),(900,96),(3600,24),(86400,21)]
DEVICES=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])

def tensors(q,dev,dtype):
    b={"y":torch.full((2,q),.003,device=dev,dtype=dtype),
       "scale":torch.full((2,q),.01,device=dev,dtype=dtype),
       "y_valid":torch.ones((2,q),device=dev,dtype=torch.bool)}
    b["y_valid"][0,1::3]=False;b["y_valid"][1]=False
    o={"scale_mult":torch.full((2,q),1.2,device=dev,dtype=dtype),
       "logits":torch.zeros((2,q,2),device=dev,dtype=dtype),
       "mu":torch.full((2,q,2),.1,device=dev,dtype=dtype),
       "sigma":torch.ones((2,q,2),device=dev,dtype=dtype)}
    return b,o

@pytest.mark.parametrize("sec,hmax",GRIDS)
@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
@pytest.mark.parametrize("dev",DEVICES)
def test_unlabeled_rows_masked_before_loss_math(sec,hmax,dtype,dev):
    def run(dirty):
        b,o=tensors(2*hmax,dev,dtype);mask=b["y_valid"]
        if dirty:
            b["scale"][~mask]=torch.nan;b["y"][~mask]=torch.inf
            for x in o.values():x[~mask]=torch.nan
        for x in o.values():x.requires_grad_()
        a=loss_inputs(b,o)
        assert a.domain_ok and torch.equal(a.valid,mask)
        n=D.gmm_nll(a.logits,a.mu,a.sigma,a.z)+a.mult.log()
        c=D.gmm_crps(a.logits,a.mu,a.sigma,a.z)*a.mult
        br=D.gmm_brier_up(a.logits,a.mu,a.sigma,a.y)
        v=horizon_loss_mean(.5*n+1.5*c+.05*br,a.valid,None)
        g=torch.autograd.grad(v,tuple(o.values()))
        assert torch.isfinite(v)
        assert all(torch.isfinite(x).all() and (x[~mask]==0).all() for x in g)
        return v,g
    a,ga=run(False);b,gb=run(True)
    assert torch.equal(a,b)
    assert all(torch.equal(x,y) for x,y in zip(ga,gb))

@pytest.mark.parametrize("key,bad",[("scale_mult",float("nan")),("scale_mult",0.),("scale_mult",-1.),
                                     ("scale_mult",float("inf")),("logits",float("nan")),
                                     ("logits",-float("inf")),("logits",float("inf")),
                                     ("mu",float("inf")),("sigma",0.),("sigma",float("nan"))])
@pytest.mark.parametrize("dev",DEVICES)
def test_mature_broken_prediction_cannot_become_an_ignored_label(key,bad,dev):
    b,o=tensors(3,dev,torch.float32)
    o[key][0,0]=bad
    a=loss_inputs(b,o)
    assert not a.domain_ok
    assert not a.valid[0,0]
    p=torch.nn.Parameter(torch.tensor([1.,2.],device=dev));p.grad=torch.tensor([3.,4.],device=dev)
    with pytest.raises(FloatingPointError,match="mature label"):
        clip_grad_norm_stable_([p],.5,prediction_valid=a.domain_ok)
    torch.testing.assert_close(p.grad,torch.tensor([3.,4.],device=dev),rtol=0,atol=0)

def test_before_first_reference_never_reads_last_bar():
    p=SimpleNamespace(streams={"a":SimpleNamespace(available=np.array([10,20,30]),vol_ref=np.array([.01,.02,999.]))})
    b={"target_sid":["a","a","a"],"asof":np.array([9,10,29]),"scale":np.ones((3,2))}
    got=T.protocol_scale(p,b,np.array([1,4]),np.ones((3,2)))
    np.testing.assert_array_equal(got,[[0.,0.],[.01,.02],[.02,.04]])

def test_actual_neural_training_refuses_bad_mature_prediction_before_first_step(tmp_path):
    cfg=release_cfg(epochs=1,train__w_rank=0.)
    st=daily_store()
    def inject(r):
        old=r.net.forward
        def faulty(batch,*args,**kwargs):
            out=old(batch,*args,**kwargs)
            # The input labels are still mature and valid. The network must
            # not be allowed to discard a difficult cell through its scale.
            m=out["scale_mult"]
            out["scale_mult"]=torch.where(batch["y_valid"],torch.full_like(m,float("nan")),m)
            return out
        r.net.forward=faulty
    steps=[]
    with pytest.raises(FloatingPointError,match="mature label"):
        T.train(cfg,tmp_path/"bad",device="cpu",weights=WEIGHTS,store=st,
                hooks={"fit_start":inject,"step_end":steps.append})
    assert not steps
    assert not (tmp_path/"bad"/"model.rmf").exists()

def test_active_structural_zero_mass_keeps_valid_cell():
    b,o=tensors(3,"cpu",torch.float64)
    o["logits"][0,0,1]=-torch.inf;o["mu"][0,0,1]=torch.nan;o["sigma"][0,0,1]=torch.inf
    a=loss_inputs(b,o)
    assert a.domain_ok and a.valid[0,0]
    assert a.logits[0,0,1]==-torch.inf
    assert a.mu[0,0,1]==0. and a.sigma[0,0,1]==1.
