"""Regression cases for the Full Hybrid exposure default and the paired model review."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_trainer_options import hourly_store  # noqa: F401
from rmf import profiles, trainer
from rmf.models.context_attention import ContextAttention
from rmf.models.dir_extras import XsReversal, OddSequence


@pytest.mark.parametrize("bar", [60, 300, 900, 3600, 14400, 86400])
@pytest.mark.parametrize("variant", ["SELF", "REL"])
def test_full_hybrid_clock_and_explicit_override(variant, bar):
    from rmf.config import config_hash
    from test_trainer_options import SPLIT
    opts = profiles.preset_overrides("full-hybrid", variant, bar)
    args = dict(panels=[dict(name="P", path="x", bar_seconds=bar, target_streams=["A"],
                             context_streams=["B"])], split=SPLIT)
    def make(extra):
        return profiles.profile_config(variant, bar, **args, extra=extra)
    current = make(opts)
    assert current["train"]["lr_schedule"] == "exposure_cosine"
    assert current["train"]["exposure_warmup_guard"]
    old = make({**opts, "train.lr_schedule": "cosine"})
    assert old["train"]["lr_schedule"] == "cosine"
    assert config_hash(old) != config_hash(current)
    assert config_hash(old) == config_hash(make({k:v for k,v in opts.items() if k != "train.lr_schedule"}))
    assert make({**opts, "train.lr_schedule": "wsd"})["train"]["lr_schedule"] == "wsd"
    if variant == "REL":
        assert opts["train.rank_batch_repair"]
        if bar == 300:
            assert opts["net.rel_norm_readout"] and opts["train.joint_rel_l2"] == .2
            assert opts["net.cross_loc_bound"] == .05 and opts["calibration.conformal_guard_raw"]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA or ROCm"))])
def test_masked_context_gradient_matches_zero_fill(device):
    cfg = SimpleNamespace(d_model=8, heads=2, k_attend=3, lead_lags=(1,), summary_scales=(1,5), dropout=0.)
    att = ContextAttention(cfg).to(device)
    valid = torch.tensor([[True,False,True],[False]*3], device=device)
    q = torch.randn(2,8,device=device)
    x = torch.randn(2,3,2,8,device=device)
    f = torch.randn(2,3,att.n_pair,device=device)
    def run(pad):
        xs = x.masked_fill(~valid[...,None,None], pad).requires_grad_()
        fs = f.masked_fill(~valid[...,None], pad).requires_grad_()
        out = att(q,xs,fs,valid)[0]
        return (out, *torch.autograd.grad(out.square().sum(), (xs,fs,*att.parameters())))
    ref = run(0.)
    for pad in [float("nan"), float("inf")]:
        for a,b in zip(ref,run(pad)):
            assert torch.isfinite(a).all() and torch.equal(a,b)


def test_reversal_drops_invalid_peers_but_keeps_own_history():
    head = XsReversal(1)
    head.coef.fill_(.1)
    x = torch.full((5,1,1),.7)
    stat = torch.tensor([[0.,a] for a in (2.,float("nan"),float("inf"),-2.,2.)],requires_grad=True)
    q = torch.tensor([[[0,1]]]).expand(5,-1,-1)
    obs = torch.ones(5,1,dtype=torch.bool)
    ref = head(x,obs,torch.zeros_like(stat),q)
    got = head(x,obs,stat,q,xs_n=torch.tensor([1,20,20,0,10]),min_peers=10)
    assert torch.equal(got[:4],ref[:4]) and got[-1]>ref[-1]
    assert torch.equal(head(x,obs,stat,q)[1:3],ref[1:3])
    got.sum().backward()
    assert torch.count_nonzero(stat.grad[:4])==0 and stat.grad[4,1]>0


def test_selection_reports_distinguish_z_and_return_and_flat_labels():
    n = 24
    w = np.ones((n,1))
    z = np.linspace(1.,2.,n)
    mu = z[::-1].copy()
    rows = dict(w=np.c_[w,w*0], mu=np.c_[mu,w*np.nan], sigma=np.c_[w,w*np.nan],
                z=z, d=np.zeros(n,int), h=np.ones(n,int), asof=np.repeat([1,2],n//2),
                return_scale=np.geomspace(.001,.1,n))
    def metrics():
        return trainer.selection_direction_report(rows,{(0,1):1.})["0,1"]
    rec = metrics()
    assert rec["ic_pooled"] == pytest.approx(-1.)
    assert rec["ic_return_pooled"] == pytest.approx(1.)
    assert rec["ic_return_within_asof"] == pytest.approx(1.)
    assert rec["lower_tail"]["n_exceed"] == 0
    assert 0. <= rec["lower_tail"]["brier"] <= 1.
    assert rec["strict_down_rate"] == 0. and rec["down_auc_nonflat"] is None
    assert rec["upper_tail"]["n_exceed"] > 0
    rows["z"] = np.zeros(n)
    rec = metrics()
    assert rec["ic_pooled"] is None and rec["ic_return_pooled"] is None and rec["auc"] is None
    assert rec["flat_rate"] == 1. and rec["down_auc_nonflat"] is None
    rows["z"] = np.repeat([1., 0., -1.], 8)
    rec = metrics()
    assert rec["strict_down_rate"] == pytest.approx(1./3)
    assert rec["down_auc_nonflat"] == 1.
    import json
    json.dumps(rec,allow_nan=False)


def test_gru_complete_and_gapped_paths_match_step_reference():
    model = OddSequence(torch.Generator().manual_seed(123), "gru", 12)
    clean = torch.randn(4,64,generator=torch.Generator().manual_seed(91))
    for gap in (False, True):
        keep = torch.ones_like(clean,dtype=torch.bool)
        if gap:
            keep[0, ::2] = False
            keep[1] = False
        x = clean.masked_fill(~keep,float("nan")).requires_grad_()
        z = torch.where(keep,x,0.)
        inputs = torch.stack([torch.cat((z,-z)), 2.*keep.repeat(2,1)-1.],-1)
        h = x.new_zeros((1,8,12))
        for i in range(64):
            _, hn = model.gru(inputs[:,i:i+1], h)
            h = torch.where(keep[:,i].repeat(2).reshape(1,-1,1),hn,h)
        ref = (h[0,:4]-h[0,4:])*.5
        calls=[]
        hook = model.gru.register_forward_hook(lambda *_: calls.append(1))
        got = model(x,keep)
        hook.remove()
        assert len(calls) == (64 if gap else 1)
        args = (x,*model.parameters())
        def results(y):
            return (y, *torch.autograd.grad(y.sum(),args))
        for a,b in zip(results(ref),results(got)):
            torch.testing.assert_close(a,b,atol=1e-6 if not gap else 0.,rtol=1e-6 if not gap else 0.)


@pytest.mark.parametrize("gap",[False,True])
@pytest.mark.parametrize("device",["cpu",pytest.param("cuda",marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="requires CUDA or ROCm"))])
def test_gru_portable_backward_matches_native_cpu(device,gap):
    import copy
    gen = torch.Generator().manual_seed(1147)
    ref = OddSequence(gen,"gru",16)
    model = copy.deepcopy(ref).to(device)
    data = torch.randn(8,64,generator=gen)
    mask = torch.ones_like(data,dtype=torch.bool)
    if gap:
        mask[1::2,::3] = False
        mask[0] = False
    def run(m, x, keep, portable):
        x = x.requires_grad_()
        if portable:
            inputs = torch.stack([x,2.*keep-1.],-1)
            out = m._gru_steps(inputs,keep)
        else:
            out = m._g(x,keep.float())
        return (out.detach(),*torch.autograd.grad(out.square().mean(),(x,*m.parameters())))
    baseline = run(ref,data.clone(),mask,False)
    for portable in [True,False]:
        result = run(model,data.clone().to(device),mask.to(device),portable)
        for a,b in zip(baseline,result):
            torch.testing.assert_close(a,b.cpu(),atol=1e-6,rtol=1e-6)


def test_warmup_limit_counts_actual_updates_and_is_optional(tmp_path):
    from rmf.config import config_hash
    from test_trainer_options import release_cfg, daily_store, WEIGHTS
    def config(limit):
        return release_cfg(epochs=3,train__lr_schedule="exposure_cosine",train__warmup_steps=10000,
                           train__accum_steps=3,train__warmup_max_fraction=limit)
    cfg = config(0.)
    identity = config_hash(cfg)
    del cfg["train"]["warmup_max_fraction"]
    assert identity == config_hash(cfg) != config_hash(config(.2))
    for limit in (0.,.2):
        result = trainer.train(config(limit),tmp_path/str(limit),device="cpu",store=daily_store(),weights=WEIGHTS)
        info = result["lr_budget"]
        assert info["warmup_only"] is (limit==0.)
        assert info["planned_updates"] == 3*info["first_epoch_updates"]
        assert info["effective_warmup"] == (10000 if limit==0. else int(.2*info["planned_updates"]))
        assert result["selection"]["raw_tails"]["lower_tail"]["n"] == sum(result["selection"]["counts"].values())


def test_joint_muon_direction_core_and_faithful_split_train(tmp_path):
    from test_trainer_options import release_cfg, daily_store, WEIGHTS
    steps = []
    def monitor(r):
        named = {id(p):k for k,p in r.net.named_parameters()}
        excluded = {id(p) for p in r.net.dir_core.zero_init_params()}
        assert excluded
        for g in r.opt.param_groups:
            if g["muon"]:
                for p in g["params"]:
                    assert id(p) not in excluded
                    if named[id(p)].startswith("dir_core."):
                        assert min(p.shape) >= 16
        def record(opt,*_):
            grads = [p.grad for p in r.net.parameters() if p.grad is not None]
            assert grads and all(torch.isfinite(x).all() for x in grads)
            steps.append(1)
        r.opt.register_step_pre_hook(record)
    cfg = release_cfg(epochs=2,train__optimizer="muon_hybrid", net__dir_core="dual_stream",
                      net__dir_temporal_tcd=True,net__dir_core_init="tiny_lin",
                      train__faithful_loc_scale_split=True,train__selection_direction_metrics=True)
    rep = trainer.train(cfg,tmp_path,device="cpu",store=daily_store(),weights=WEIGHTS,hooks={"fit_start":monitor})
    assert len(steps)>=10 and all(np.isfinite(row["train_loss"]) for row in rep["history"])
    assert all("ic_return_pooled" in stats for stats in rep["history"][0]["selection_direction"].values())


@pytest.mark.parametrize("size",[40,80,320])
def test_quiet_prefix_floor_diagnostics_and_finite_gradients(size):
    from rmf.config import load_defaults
    from rmf.features import _vol_series
    from rmf.loss_options import temper_nll_z
    cfg=load_defaults()
    ret=np.zeros(size+1)
    ret[0],ret[-1]=np.nan,.005
    floor=cfg["feature"]["vol_floor"]
    vol=_vol_series(ret,20.,floor)
    assert vol[size-1]==floor
    prep=SimpleNamespace(streams={"a":SimpleNamespace(available=np.arange(size+1),vol=vol)})
    panel=SimpleNamespace(target_streams=["a"],bar_seconds=900)
    info=trainer._prefix_context_diagnostics(cfg,prep,panel,size)
    assert info["last_prefix_bar_at_vol_floor"]==1 and info["prefix_vol_floor_rows"]>=size-1
    log_scale=torch.tensor(0.,requires_grad=True)
    z=ret[-1]/vol[size-1]/torch.exp(log_scale)
    raw=.5*z.square()+.5*np.log(2.*np.pi)
    loss=temper_nll_z(raw,40.,5.)+log_scale
    loss.backward()
    assert raw.detach()>1.e7 and torch.isfinite(loss)
    assert torch.isfinite(log_scale.grad) and log_scale.grad<0.


def test_hourly_pairs_survive_five_small_capped_epochs(tmp_path, hourly_store):
    from test_trainer_options import release_cfg, WEIGHTS
    from test_trainer_options import H_SPLIT
    store = hourly_store
    cfg=release_cfg(epochs=5,bar_seconds=3600,split=H_SPLIT,train__selection_max_rows=64,train__rank_batch_repair=True,train__w_rank=.05,
                    train__anchor_max_rows=64,data__batch=8, train__row_stride=1)
    rep=trainer.train(cfg,tmp_path,store=store,device="cpu",weights=WEIGHTS)
    assert len(rep["history"]) == 5 and all(row["rank_pairs_scored"] > 0 for row in rep["history"])
    resume = tmp_path / "continued"
    kw = dict(store=store, device="cpu", weights=WEIGHTS)
    assert trainer.train(cfg, resume, hooks={"stop_after_epoch": 1}, **kw)["interrupted"]
    assert trainer.train(cfg, resume, resume=True, **kw)["model_id"] == rep["model_id"]


@pytest.mark.parametrize("steps,warmup,expected", [
    (728, 100, "exposure_cosine"), (201, 100, "exposure_cosine"), (200, 100, "cosine"),
    (48, 25, "cosine"), (108, 100, "cosine"), (98, 100, "cosine"), (5, 0, "exposure_cosine"),
])
def test_exposure_guard_matches_reference_at_every_step(steps, warmup, expected):
    cfg = dict(lr_schedule="exposure_cosine", exposure_warmup_guard=True)
    actual = trainer._effective_schedule(cfg, warmup, steps)
    assert actual == expected
    total = steps * 16
    fn = trainer._lr_lambda(warmup, total, actual, epoch_steps=steps)
    ref = trainer._lr_lambda(warmup, total, expected, epoch_steps=steps)
    assert all(fn(i) == ref(i) for i in range(total + 1))
    assert trainer._effective_schedule({"lr_schedule": "exposure_cosine"}, warmup, steps) == "exposure_cosine"
    for other in ("cosine", "wsd"):
        assert trainer._effective_schedule(dict(cfg, lr_schedule=other), warmup, steps) == other


def test_pit_check_support_distinguishes_many_peers_from_new_issues():
    a = np.array([0, 3, 3, 4, 6, 9, 10, 12])
    rows = dict(d=a*0, h=np.array([5]*4 + [1]*4), asof=a, label_avail=a+2, z=a*.1)
    cells = [dict(d=0, h=h, check_start=3) for h in (5, 1)]
    trainer._report_check_support(rows, cells)
    assert cells[0]["check_independent_blocks"] == 1
    assert cells[0]["check_issues_after_first_maturity"] == 0
    assert cells[1]["check_independent_blocks"] == 3
    assert cells[1]["check_issues_after_first_maturity"] == 3
