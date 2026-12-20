"""Full Hybrid stopping, LR amplitude and no-data-augmentation contracts."""
import copy
import pytest
import torch
from rmf import trainer as T, profiles as P
from rmf.config import config_hash,load_config
from rmf.training_schedule import ValidationCosineLR,effective_patience
from test_trainer_options import release_cfg,daily_store,WEIGHTS


@pytest.mark.parametrize("sec",[60,300,900,3600,86400])
@pytest.mark.parametrize("variant",["SELF","REL"])
def test_full_hybrid_stall_limit_caps_explicit_caller_budget(sec,variant):
    x=P.preset_overrides("full-hybrid",variant,sec)
    assert x["train.context_augmentation"] is False
    lim=P.REPORT_V2_STRIDE if sec>=3600 else 3   # report v2: one full phase cycle of rotated epochs
    assert x["train.patience"]==x["train.validation_stall_limit"]==lim
    t={"patience":12,"validation_stall_limit":x["train.validation_stall_limit"]}
    assert effective_patience(t)==lim
    assert effective_patience({"patience":2,"validation_stall_limit":3})==2
    assert effective_patience({"patience":12})==12


def test_scheduler_plateau_preserves_step_clock_and_group_ratios_after_resume():
    def init():
        p=torch.nn.Parameter(torch.ones(1));q=torch.nn.Parameter(torch.ones(1))
        o=torch.optim.SGD([{"params":[p],"lr":.01},{"params":[q],"lr":.001}])
        s=ValidationCosineLR(o,T._lr_lambda(4,40),patience=2,factor=.5)
        return o,s
    o,s=init()
    assert o.param_groups[0]["lr"]==.0025
    for _ in range(8):o.step();s.step()
    step=s.last_epoch
    assert not s.observe(True)
    assert not s.observe(False)
    old=s.get_last_lr()
    assert s.observe(False)
    assert s.last_epoch==step
    assert s.get_last_lr()==[x*.5 for x in old]
    assert s.plateau_reductions==1
    o2,s2=init()
    o2.load_state_dict(copy.deepcopy(o.state_dict()))
    s2.load_state_dict(copy.deepcopy(s.state_dict()))
    for improved in (True,False,False,True,False,False):
        for _ in range(2):
            o.step();s.step();o2.step();s2.step()
            assert s.get_last_lr()==s2.get_last_lr()
        assert s.observe(improved)==s2.observe(improved)
        assert s.get_last_lr()==s2.get_last_lr()
        assert s.get_last_lr()[0]==pytest.approx(s.get_last_lr()[1]*10)


def test_legacy_option_defaults_are_hash_and_artifact_neutral():
    c=load_config()
    x=copy.deepcopy(c)
    x["train"].pop("validation_min_delta")
    x["train"].update(validation_stall_limit=0,plateau_lr_patience=0,plateau_lr_factor=.5,context_augmentation=True)
    assert config_hash(c)==config_hash(x)
    assert T.artifact_train_section(c["train"])==T.artifact_train_section(x["train"])


def test_native_training_stops_after_three_bad_epochs_and_keeps_best_checkpoint(tmp_path,monkeypatch):
    c=release_cfg(epochs=12,train__patience=12,train__validation_stall_limit=3,
                  train__plateau_lr_patience=2,train__context_augmentation=False,
                  train__selection_weights="ema",train__ema_decay=0.)
    st=daily_store()
    real=T._selection_score
    original_batch=T.build_batch
    seen=[]
    # Inject a deterministic validation sequence into the real trainer loop,
    # not its checkpoint/optimizer logic. Finalization is still real.
    def selection(r,*args,**kw):
        out,score=real(r,*args,**kw)
        if r.state["epoch"] < 4 and not kw.get("collect",False):
            score=[.5,.51,.52,.53][r.state["epoch"]]
        return out,score
    def batch(*a,**k):
        if k.get("with_labels"):
            seen.append(k.get("augment",False))
        return original_batch(*a,**k)
    monkeypatch.setattr(T,"_selection_score",selection)
    monkeypatch.setattr(T,"build_batch",batch)
    # Work through prepare/fit directly so the synthetic validation score
    # is not mistaken for a real finalized research score.
    (tmp_path/"run").mkdir()
    r=T.prepare_run(c,tmp_path/"run",device="cpu",weights=WEIGHTS,store=st)
    T.prepare_fit(r)
    T.fit_loop(r)
    assert r.state["epoch"]==4 and r.state["best_epoch"]==1 and r.state["bad"]==3
    assert r.state["history"][2]["plateau_lr_reduced"]
    assert all(not x for x in seen) and seen
    best=T.read_checkpoint(r.best_path,map_location="cpu")
    last=T.read_checkpoint(r.last_path,map_location="cpu")
    assert best["state"]["best_epoch"]==best["state"]["epoch"]==1
    assert last["state"]["finished"] and last["state"]["epoch"]==4
    assert last["scheduler"]["plateau_reductions"]==1
    assert any(not torch.equal(best["model"][k],last["model"][k]) for k in best["model"])

def test_prefetch_terminal_packet_does_not_hang_after_cancel():
    import queue,threading
    q=queue.Queue(maxsize=1);q.put("already full");stop=threading.Event();got=[]
    worker=threading.Thread(target=lambda:got.append(T._prefetch_put(q,stop,RuntimeError("producer error"))),daemon=True)
    worker.start()
    stop.set();worker.join(1.)
    assert not worker.is_alive() and got==[False]
    assert q.get_nowait()=="already full"


def test_prefetch_preserves_fifo_and_delivers_error_when_consumer_live():
    import queue,threading
    q=queue.Queue(maxsize=1);stop=threading.Event();err=RuntimeError("producer error")
    seq=[1,2,err,None]
    def produce():
        for item in seq:assert T._prefetch_put(q,stop,item)
    worker=threading.Thread(target=produce,daemon=True);worker.start()
    assert [q.get(timeout=1.) for _ in seq]==seq
    worker.join(1.);assert not worker.is_alive()

@pytest.mark.parametrize("restart,stop,joint", [(False,2,False),(True,2,False),(True,3,False),(True,3,True)])
def test_native_plateau_resume_preserves_best_and_last_weights(tmp_path,monkeypatch,restart,stop,joint):
    c=release_cfg(epochs=12,train__patience=12,train__validation_stall_limit=3,
                  train__plateau_lr_patience=2,train__context_augmentation=False,
                  train__selection_weights="ema",train__ema_decay=.9 if restart else 0.)
    c["train"]["plateau_restart_best"]=restart
    c["train"]["dir_uw_joint"]=joint
    store=daily_store()
    real=T._selection_score
    def selection(r,*args,**kw):
        out,score=real(r,*args,**kw)
        if r.state["epoch"] < 4 and not kw.get("collect",False):
            score=[.5,.51,.52,.53][r.state["epoch"]]
        return out,score
    monkeypatch.setattr(T,"_selection_score",selection)
    def fit(dest,resume=False,stop=None):
        if not resume:dest.mkdir()
        hooks={} if stop is None else {"stop_after_epoch":stop}
        r=T.prepare_run(c,dest,device="cpu",weights=WEIGHTS,store=store,resume=resume,hooks=hooks)
        T.prepare_fit(r)
        T.fit_loop(r)
        return r
    full=fit(tmp_path/"full")
    part=fit(tmp_path/"resume",stop=stop)
    assert part.state["epoch"]==stop
    if restart and stop==3:
        ck=T.read_checkpoint(part.last_path,map_location="cpu")
        best=T.read_checkpoint(part.best_path,map_location="cpu")
        assert ck["optimizer"]["state"]=={}
        assert ck["ema"]["n"]==0
        if joint:
            assert torch.count_nonzero(best["dir_uw"]) > 0
            assert torch.equal(ck["dir_uw"],best["dir_uw"])
        assert all(torch.equal(v,ck["model"][k]) for k,v in ck["ema"]["shadow"].items())
        assert all(torch.equal(v,best["model"][k]) for k,v in ck["model"].items())
        assert part.state["history"][-1]["restarted_from_epoch"]==1
    else:
        assert part.sched.plateau_bad==1
    resumed=fit(tmp_path/"resume",resume=True)
    assert resumed.state["epoch"]==full.state["epoch"]==4
    assert resumed.state["best_epoch"]==full.state["best_epoch"]==1
    assert resumed.sched.state_dict()==full.sched.state_dict()
    for ck in ("best.pt","last.pt"):
        a,b=[T.read_checkpoint(tmp_path/d/ck,map_location="cpu") for d in ("full","resume")]
        assert a["model"].keys()==b["model"].keys()
        assert all(torch.equal(v,b["model"][k]) for k,v in a["model"].items())
        assert a["scheduler"]==b["scheduler"]
    hist=lambda r:[{k:v for k,v in h.items() if k!="wall_s"} for h in r.state["history"]]
    assert hist(full)==hist(resumed)


@pytest.mark.parametrize("scores, best_epoch, stop_epoch", [
    ([.6, .599998, .599996, .599995], 4, 4),
    ([.6, .599994, .599989, .61, .62, .63], 3, 6),
])
def test_small_gains_keep_best_weights_but_only_cumulative_progress_resets_patience(
        tmp_path, monkeypatch, scores, best_epoch, stop_epoch):
    cfg = release_cfg(epochs=10, train__patience=3, train__validation_min_delta=1e-5,
                      train__selection_weights="ema", train__ema_decay=0.)
    original = T._selection_score

    def selection(run, *args, **kwargs):
        result, _ = original(run, *args, **kwargs)
        return result, scores[run.state["epoch"]]

    monkeypatch.setattr(T, "_selection_score", selection)
    run = T.prepare_run(cfg, tmp_path, device="cpu", weights=WEIGHTS, store=daily_store())
    T.prepare_fit(run)
    T.fit_loop(run)
    best = T.read_checkpoint(run.best_path, map_location="cpu")
    assert best["state"]["epoch"] == best_epoch
    assert best["state"]["best"] == min(scores)
    assert run.state["epoch"] == stop_epoch
    assert run.state["bad"] == 3
    assert run.state["history"][1]["patience_reset"] is False
    assert run.state["history"][2]["patience_reset"] is (best_epoch == 3)


def test_patience_survives_resume_with_a_better_subepoch_probe(tmp_path, monkeypatch):
    cfg = release_cfg(epochs=8, train__patience=3, train__validation_min_delta=1e-5,
                      train__eval_every_fraction=.5, train__ema_decay=0.)
    store = daily_store()
    original = T._evaluate_epoch_selection

    def measured(run, ema):
        sel, _, weights, best, raw, smooth = original(run, ema)
        # Probe beats epoch end by a wide margin, but each new probe is only
        # two millionths better. A resume must keep the original reference.
        half = int(run.state["epoch"])
        score = .60 - half * .000002
        if run.state.get("sub_evals") and run.state["sub_evals"][-1]["epoch"] == half + 1:
            score += .01
        return sel, score, weights, best, raw, smooth

    monkeypatch.setattr(T, "_evaluate_epoch_selection", measured)
    args = dict(device="cpu", weights=WEIGHTS, store=store)
    run = T.prepare_run(cfg, tmp_path, **args)
    T.prepare_fit(run)
    run.hooks["stop_after_epoch"] = 2
    assert T.fit_loop(run)["interrupted"]
    resumed = T.prepare_run(cfg, tmp_path, resume=True, **args)
    T.prepare_fit(resumed)
    T.fit_loop(resumed)
    assert resumed.state["epoch"] == 4
    assert resumed.state["best_epoch"] == 4
    assert resumed.state["best_step"] < resumed.state["step"]
    assert resumed.state["patience_reference"] == .60
    assert resumed.state["bad"] == 3
