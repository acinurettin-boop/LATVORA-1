"""Tailguard research law and opt-in detached objective diagnostics."""
from __future__ import annotations
import copy
import math
import numpy as np
import pytest
import torch
from rmf import dist as D, trainer as T
from rmf.artifact import load_artifact
from rmf.config import config_hash, load_config
from rmf.controls import TrainControls, TrainingStopped
from rmf.models.net import Net, NetConfig
from rmf.models.tailguard import expand_mixture, CENTRAL_SCALE, TAIL_SCALE, TAIL_WEIGHT
from rmf.loss_diagnostics import LossDiagnostics
from test_full_hybrid import inputs
from test_trainer import world, make_cfg, WEIGHTS


@pytest.mark.parametrize("dtype,offset", [(torch.float32, 2**28), (torch.float64, 2**56)])
def test_tailguard_preserves_common_logit_shift(dtype, offset):
    logits = torch.zeros((1, 2), dtype=dtype)
    mu = torch.tensor([[-.2, .2]], dtype=dtype)
    sigma = torch.tensor([[.5, 1.3]], dtype=dtype)
    a = expand_mixture(logits, mu, sigma)
    b = expand_mixture(logits + offset, mu, sigma)
    wa, wb = (torch.softmax(x[0], dim=-1) for x in (a, b))
    expected = (torch.softmax(logits, dim=-1) * (mu.square() + sigma.square())).sum(-1)
    actual = (wb * (b[1].square() + b[2].square())).sum(-1)
    torch.testing.assert_close(wa, wb, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(wb[..., 2:].sum(-1), torch.full((1,), TAIL_WEIGHT, dtype=dtype),
                               rtol=1e-6, atol=1e-7)


def test_tailguard_loss_gradient_matches_finite_differences():
    logits = torch.tensor([[.2, -.1]], dtype=torch.float64, requires_grad=True)
    mu = torch.tensor([[-.1, .3]], dtype=torch.float64, requires_grad=True)
    sigma = torch.tensor([[.5, 1.1]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([1.4], dtype=torch.float64)

    def objective(l, m, s):
        L, M, S = expand_mixture(l, m, s)
        return (.5 * D.gmm_nll(L, M, S, y) + 1.5 * D.gmm_crps(L, M, S, y)
                + .05 * D.gmm_brier_up(L, M, S, y))

    assert torch.autograd.gradcheck(objective, (logits, mu, sigma), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_expand_mixture_preserves_second_moment_sign_and_gradients():
    l=torch.tensor([[.1,-.2]],dtype=torch.float64,requires_grad=True)
    m=torch.tensor([[.2,-.3]],dtype=torch.float64,requires_grad=True)
    s=torch.tensor([[.9,1.1]],dtype=torch.float64,requires_grad=True)
    L,M,S=expand_mixture(l,m,s)
    assert math.isclose((1-TAIL_WEIGHT)*CENTRAL_SCALE**2+TAIL_WEIGHT*TAIL_SCALE**2,1.,rel_tol=1e-15)
    w,ww=torch.softmax(l,dim=-1),torch.softmax(L,dim=-1)
    torch.testing.assert_close((w*(m*m+s*s)).sum(-1),(ww*(M*M+S*S)).sum(-1),rtol=1e-14,atol=1e-14)
    torch.testing.assert_close(D.gmm_brier_up(l,m,s,torch.ones(1)),D.gmm_brier_up(L,M,S,torch.ones(1)),rtol=1e-14,atol=1e-14)
    y=torch.tensor([12.],dtype=torch.float64)
    assert D.gmm_nll(L,M,S,y).item()<D.gmm_nll(l,m,s,y).item()
    (.5*D.gmm_nll(L,M,S,y)+1.5*D.gmm_crps(L,M,S,y)).sum().backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (l,m,s))

def test_native_full_hybrid_tailguard_roundtrip_and_rng(inputs):
    cfg, raw=inputs
    assert cfg.head_symmetric and cfg.head_scale=="unit"
    torch.manual_seed(11)
    base=Net(cfg,lookback=64).eval()
    rng=torch.get_rng_state()
    torch.manual_seed(11)
    candidate=Net(cfg.replace(tailguard=True),lookback=64).eval()
    assert torch.equal(rng,torch.get_rng_state())
    assert list(base.state_dict())==list(candidate.state_dict())
    assert all(torch.equal(v,candidate.state_dict()[k]) for k,v in base.state_dict().items())
    assert base.n_params()==candidate.n_params()
    batch=T.batch_to_torch(raw,"cpu")
    with torch.no_grad():
        a,b=base(batch),candidate(batch)
        L,M,S=expand_mixture(a["logits"],a["mu"],a["sigma"])
        for key,v in zip(("logits","mu","sigma"),(L,M,S)):
            torch.testing.assert_close(v,b[key],atol=0,rtol=0)
        torch.testing.assert_close(a["scale_mult"],b["scale_mult"],atol=0,rtol=0)
        assert b["mu"].shape[-1]==2*a["mu"].shape[-1]
    assert "tailguard" not in cfg.to_dict()
    assert candidate.cfg.to_dict()["tailguard"] is True
    restored=Net(NetConfig.from_dict(candidate.cfg.to_dict()),lookback=64).eval()
    restored.load_state_dict(candidate.state_dict(),strict=True)
    with torch.no_grad(): torch.testing.assert_close(restored(batch)["sigma"],b["sigma"],atol=0,rtol=0)

def test_tailguard_flag_hash_and_invalid_heads(world):
    store,_=world
    cfg=make_cfg(store)
    old=config_hash(cfg)
    explicit=copy.deepcopy(cfg)
    explicit["net"]["tailguard"]=False
    explicit["train"]["loss_diagnostics"]=False
    assert config_hash(explicit)==old
    explicit["train"]["loss_diagnostics"]=True
    assert config_hash(explicit)!=old
    with pytest.raises(ValueError,match="tailguard"):
        NetConfig(tailguard=True).validate()
    with pytest.raises(Exception,match="tailguard"):
        load_config(cfg,overrides=["net.tailguard=true"])

def test_loss_diag_count_weighting_invalid_and_snapshot():
    a=LossDiagnostics("cpu")
    terms=tuple(torch.tensor(x) for x in (1.,2.,3.,4.,5.))
    valid=torch.tensor([[True,False]])
    a.observe(terms,torch.tensor(15.),torch.tensor(1),valid,torch.tensor([[3.,999.]]),torch.tensor([[2.,999.]]))
    b=LossDiagnostics("cpu",a.snapshot())
    b.observe(tuple(torch.tensor(x*2.) for x in (1.,2.,3.,4.,5.)),torch.tensor(30.),torch.tensor(2),torch.tensor([[True,True]]),torch.tensor([[5.,-6.]]),torch.tensor([[4.,5.]]))
    r=b.report(3)
    assert r["valid_labels"]==3 and r["total"]==25.
    assert r["max_batch_loss"]==30. and r["max_abs_standardized_target"]==6. and r["max_valid_nll"]==5.
    assert math.isclose(sum(r[k] for k in ("weighted_nll","weighted_crps","weighted_brier","weighted_rank","regularization")),r["total"])

def test_native_train_diagnostics_preserve_weights_and_resume(world,tmp_path):
    d,store=world
    cfg=make_cfg(d,epochs=2,train__w_brier=.05,train__loc_mean_l2=1.0)
    before=T.train(copy.deepcopy(cfg),tmp_path/"base",device="cpu",weights=WEIGHTS,store=store)
    c=copy.deepcopy(cfg);c["train"]["loss_diagnostics"]=True
    events=[]
    ctrl=TrainControls(on_progress=events.append,checkpoint_every_steps=2,progress_every_steps=2)
    after=T.train(copy.deepcopy(c),tmp_path/"diag",device="cpu",weights=WEIGHTS,store=store,controls=ctrl)
    a,b=load_artifact(tmp_path/"base/model.rmf"),load_artifact(tmp_path/"diag/model.rmf")
    assert set(a.tensors)==set(b.tensors)
    assert all(a.tensors[k].tobytes()==b.tensors[k].tobytes() for k in a.tensors)
    assert before["selection"]==after["selection"]
    for x,y in zip(before["history"],after["history"]):
        assert x["train_loss"]==y["train_loss"]
        z=y["loss_diagnostics"]
        assert z["valid_labels"]==y["train_rows"]
        assert z["total"]==y["train_loss"]
        assert abs(sum(z[k] for k in ("weighted_nll","weighted_crps","weighted_brier","weighted_rank","regularization"))-z["total"])<1e-6
        assert z["max_batch_loss"]>=z["total"]-1e-7 and z["max_abs_standardized_target"]>=0.
    steps=[e["loss_diagnostics"]["step"] for e in events if e["phase"]=="train_step"]
    assert steps and all(s["valid_labels"]>0 and s["applied_lrs"] for s in steps)
    for s in steps:
        assert not s["direction_stage"] and s["restart_warmup_left"]==0
        assert abs(sum(s[k] for k in ("weighted_nll","weighted_crps","weighted_brier","weighted_rank","regularization"))-s["total"])<1e-6
    assert all("step" not in e["loss_diagnostics"] for e in after["history"])
    stop={"yes":False}
    def callback(e):
        if e["phase"]=="train_step" and e["step_in_epoch"]>=2:
            stop["yes"]=True
    with pytest.raises(TrainingStopped):
        T.train(copy.deepcopy(c),tmp_path/"resume",device="cpu",weights=WEIGHTS,store=store,
                controls=TrainControls(on_progress=callback,should_stop=lambda:stop["yes"],checkpoint_every_steps=2,progress_every_steps=2))
    resumed=T.train(copy.deepcopy(c),tmp_path/"resume",device="cpu",weights=WEIGHTS,store=store,resume=True)
    r=load_artifact(tmp_path/"resume/model.rmf")
    assert all(b.tensors[k].tobytes()==r.tensors[k].tobytes() for k in b.tensors)
    assert [x["loss_diagnostics"] for x in after["history"]]==[x["loss_diagnostics"] for x in resumed["history"]]

@pytest.mark.parametrize("seed",[11,23,47])
def test_frozen_tailguard_numpy_matches_native_and_preserves_sign(seed):
    import numpy as np
    from rmf import dist as D
    from rmf.models.tailguard import expand_mixture_np
    rng=np.random.default_rng(seed)
    l=rng.normal(size=(32,8));m=rng.normal(size=l.shape)*.2;s=np.exp(rng.normal(size=l.shape))
    l[0,-1],m[0,-1],s[0,-1]=-np.inf,0.,1.
    native=tuple(v.detach().numpy() for v in expand_mixture(*(torch.from_numpy(v) for v in (l,m,s))))
    replay=expand_mixture_np(l,m,s)
    y=rng.normal(size=len(l))
    for fn in (D.gmm_crps_np,D.gmm_nll_np,D.gmm_brier_up_np,D.gmm_cdf_np):
        np.testing.assert_allclose(fn(*native,y),fn(*replay,y),atol=2e-12,rtol=2e-12)
    np.testing.assert_allclose(D.gmm_prob_above_np(*replay,np.zeros(len(l))),
                               D.gmm_prob_above_np(l,m,s,np.zeros(len(l))),atol=2e-15)
    before=np.sum(D._np_softmax(l)*(m*m+s*s),axis=1)
    ll,mm,ss=replay
    np.testing.assert_allclose(np.sum(D._np_softmax(ll)*(mm*mm+ss*ss),axis=1),before,rtol=2e-15)
    l[0,-1],m[0,-1],s[0,-1]=-np.inf,np.nan,-1.
    np.testing.assert_allclose(D.gmm_crps_np(*expand_mixture_np(l,m,s),y),D.gmm_crps_np(*replay,y),atol=1e-12)
    with pytest.raises(ValueError):
        expand_mixture_np([[0.]],[[1.6e308]],[[1.]])
