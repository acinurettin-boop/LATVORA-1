"""Numerical and optimizer parity for one-market REL Stage C fast contraction."""
from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from rmf import relational as R


def _sample(seed=123, n=57, q=6, k=4, s=7, m=10):
    torch.manual_seed(seed)
    lg = torch.randn(n, q, k, dtype=torch.float32) * .2
    mu = torch.randn(n, q, k, dtype=torch.float32) * .1
    sigma = torch.rand(n, q, k, dtype=torch.float32) + .3
    cache = {
        "logits": lg, "mu": mu, "sigma": sigma,
        "pair": R.crps_pair(lg, mu, sigma),
        "f": torch.randn(n, q, dtype=torch.float32) * .05,
        "scale": torch.rand(n, q, dtype=torch.float32) + .4,
        "y": torch.randn(n, q, dtype=torch.float32) * .5,
        "valid": torch.rand(n, q) > .12,
        "ref": torch.full((n, q), 1.1, dtype=torch.float64),
        "group": torch.ones(n, dtype=torch.long),
    }
    xs = torch.randn(n, s, dtype=torch.float32) * .2
    gidx = torch.zeros(n, dtype=torch.long)
    psi = torch.randn(q, m, dtype=torch.float32) * .15
    return cache, xs, gidx, psi


def _loss_grad(fast, *, with_loc=False, with_hidden=False, with_reference=False):
    cache, xs, g, psi = _sample()
    torch.manual_seed(991)
    p = (torch.randn(1, 7, 10, dtype=torch.float64)*.02).requires_grad_()
    loc = None
    params = [p]
    if with_loc:
        lp=(torch.randn(1,7,10,dtype=torch.float64)*.02).requires_grad_()
        lq=(torch.randn(1,7,10,dtype=torch.float64)*.02).requires_grad_()
        loc={"P":lp,"Q":lq,"own":torch.randn(xs.shape[0]),"bound":.5}
        params.extend([lp,lq])
    blk = None
    if with_hidden:
        trunk=nn.Sequential(nn.Linear(5, 8), nn.Tanh()).double()
        rr=(torch.randn(1,8,10,dtype=torch.float64)*.02).requires_grad_()
        blk={"trunk":trunk,"x":torch.randn(xs.shape[0],5),"width":8,
             "R":rr,"bound":.5,"live":torch.arange(xs.shape[0])%5!=0}
        params.extend([rr,*trunk.parameters()])
    mask=torch.tensor([1,1,0,0,1,1],dtype=torch.bool)
    loss=R.data_loss(cache,xs,g,psi,p,clip=2.0,w_nll=1.,w_crps=1.,
        dev=torch.device("cpu"),chunk=16,backward=True,
        location=loc,block=blk,w_brier=.15 if with_loc else 0,
        ref_max=4.0 if with_reference else None,
        fit_query_mask=mask,single_group_fast=fast)
    return loss, [v.grad.detach().clone() for v in params]


@pytest.mark.parametrize("with_loc,with_hidden,with_reference", [
    (False,False,False),(True,False,False),(False,True,False),
    (True,True,False),(True,True,True),
])
def test_gmm_data_loss_and_every_gradient_match(with_loc,with_hidden,with_reference):
    old,g0=_loss_grad(False,with_loc=with_loc,with_hidden=with_hidden,with_reference=with_reference)
    new,g1=_loss_grad(True,with_loc=with_loc,with_hidden=with_hidden,with_reference=with_reference)
    assert new == pytest.approx(old, rel=1e-12, abs=1e-12)
    assert len(g0)==len(g1)
    for a,b in zip(g0,g1):
        torch.testing.assert_close(a,b,rtol=1e-11,atol=1e-11)


def test_single_market_lbfgs_fit_reproduces_original(monkeypatch):
    cache,xs,g,psi=_sample(n=71)
    kw=dict(n_fit_groups=1,clip=2.,w_nll=1.,w_crps=1.,l2=.003,
        dev=torch.device("cpu"),chunk=24,
        lbfgs={**R.LBFGS, "max_iter":9})
    # Production fitting must keep the row-wise contraction. The experimental
    # GEMM is only approximately equal and changed historical REL model IDs.
    original=R.data_loss
    def slow(*args,**kwargs):
        assert not kwargs.get("single_group_fast", False)
        kwargs.pop("single_group_fast",None)
        return original(*args,**kwargs)
    monkeypatch.setattr(R,"data_loss",slow)
    expected,preport=R.fit_loadings(cache,xs,g,psi,**kw)
    monkeypatch.setattr(R,"data_loss",original)
    result,report=R.fit_loadings(cache,xs,g,psi,**kw)
    assert torch.equal(result, expected)
    assert result.dtype==torch.float64
    for name in ("n_rows","n_valid"):
        assert report[name]==preport[name]
    assert report["loss_after"]==pytest.approx(preport["loss_after"],abs=1e-11)


def test_multi_market_keeps_original_contraction():
    cache,xs,g,psi=_sample()
    torch.manual_seed(2)
    gg=torch.randint(0,2,(xs.shape[0],),dtype=torch.long)
    p=torch.randn(2,7,10,dtype=torch.float64)*.01
    before=R.data_loss(cache,xs,gg,psi,p,clip=2.,w_nll=1.,w_crps=1.,
        dev=torch.device("cpu"),chunk=13)
    after=R.data_loss(cache,xs,gg,psi,p,clip=2.,w_nll=1.,w_crps=1.,
        dev=torch.device("cpu"),chunk=13,single_group_fast=False)
    assert before==after


@pytest.mark.parametrize("signed_location", [False, True])
def test_real_one_market_gate_and_model_artifact_unchanged(tmp_path,monkeypatch,signed_location):
    """Run the ACTUAL frozen-base REL gate twice, including the directional v2 path."""
    from test_relational_gate import gate_parts, build_store, gated_cfg, gate_of
    from test_relational_training import self_cfg, WEIGHTS
    from rmf import trainer
    from rmf.artifact import load_artifact

    frames,recs=gate_parts()
    one_market=[x for x in frames if str(x["instrument_id"].iloc[0]).startswith("GA")]
    one_meta=[x for x in recs if str(x["instrument_id"]).startswith("GA")]
    assert len(one_market)==8 and len(one_meta)==8
    store=build_store(one_market,one_meta,"one_market")
    spath=str(store.save(tmp_path/"store"))
    trainer.train(self_cfg(spath),tmp_path/"self",device="cpu",weights=WEIGHTS)
    parent=tmp_path/"self"/"model.rmf"
    options={"train.rel_min_group_rows":100}
    if signed_location:
        options.update({"net.rel_loc":True, "net.rel_loc_own":True,
                        "net.rel_loc_bound":.35, "train.w_brier":.2})
    cfg=gated_cfg(spath,**options)

    old_func=R.data_loss
    def force_legacy(*args,**kwargs):
        kwargs.pop("single_group_fast",None)
        return old_func(*args,**kwargs)
    monkeypatch.setattr(R,"data_loss",force_legacy)
    old=R.train_relational(parent,cfg,tmp_path/"old",device="cpu",weights=WEIGHTS)
    monkeypatch.setattr(R,"data_loss",old_func)
    new=R.train_relational(parent,cfg,tmp_path/"new",device="cpu",weights=WEIGHTS)

    assert old["model_id"]==new["model_id"]
    assert gate_of(old)==gate_of(new)
    for k in ("trained_groups","loadings","groups"):
        assert old["relational"][k]==new["relational"][k]
    for k in ("self","rel","rel_minus_self","by_group","per_cell","raw_score"):
        assert old["selection"][k]==new["selection"][k]
    art_old=load_artifact(tmp_path/"old"/"model.rmf")
    art_new=load_artifact(tmp_path/"new"/"model.rmf")
    assert set(art_old.tensors)==set(art_new.tensors)
    assert all(art_old.tensors[k].tobytes()==art_new.tensors[k].tobytes()
               for k in art_old.tensors)
