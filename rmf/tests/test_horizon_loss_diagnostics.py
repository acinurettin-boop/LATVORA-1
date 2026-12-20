"""Horizon-specific training telemetry is observational, resumable and opt-in."""
import copy
import math
import numpy as np
import pytest
import torch
from rmf import trainer as T
from rmf.artifact import load_artifact
from rmf.config import config_hash,load_config
from rmf.controls import TrainControls,TrainingStopped
from rmf.horizon_loss_diagnostics import HorizonLossDiagnostics
from test_trainer import world, make_cfg, WEIGHTS

def test_duplicate_cells_mask_invalid_labels_and_restore():
    obj=HorizonLossDiagnostics()
    valid=torch.tensor([[True,False,True],[True,True,False]])
    z=torch.tensor([[2.,float("nan"),4.],[-3.,5.,float("inf")]],dtype=torch.float64)
    nll=torch.tensor([[1.,float("nan"),3.],[5.,7.,float("inf")]],dtype=torch.float64)
    crps=torch.tensor([[2.,float("nan"),4.],[6.,8.,float("inf")]],dtype=torch.float64)
    brier=torch.tensor([[.01,float("nan"),.02],[.03,.04,float("inf")]],dtype=torch.float64)
    obj.observe([0,1,0],[1,3,1],valid,z,nll,crps,brier,.5,1.5)
    got=obj.report()
    assert got["0,1"]["valid_labels"]==3
    assert got["0,1"]["weighted_nll"]==1.5
    assert got["0,1"]["weighted_crps"]==6.
    assert got["0,1"]["weighted_brier"]==pytest.approx(.02)
    assert got["0,1"]["max_abs_standardized_target"]==4.
    assert got["0,1"]["max_valid_nll"]==5.
    assert got["1,3"]["valid_labels"]==1
    assert got["1,3"]["max_valid_nll"]==7.
    resumed=HorizonLossDiagnostics(obj.snapshot())
    assert resumed.report()==got
    resumed.observe([0,1,0],[1,3,1],valid,z,nll,crps,brier,.5,1.5)
    assert resumed.report()["0,1"]["valid_labels"]==6
    assert resumed.report()["0,1"]["data_loss"]==got["0,1"]["data_loss"]

def test_disabled_objective_component_has_null_max():
    obj=HorizonLossDiagnostics()
    z=torch.tensor([[2.]])
    obj.observe([1],[5],torch.ones_like(z,dtype=torch.bool),z,None,z,None,0.,1.)
    r=obj.report()["1,5"]
    assert r["max_valid_nll"] is None
    assert r["weighted_nll"]==0. and r["data_loss"]==2.

def test_config_contract(world):
    d,_=world;c=make_cfg(d)
    old=config_hash(c);c["train"]["loss_horizon_diagnostics"]=False
    assert config_hash(c)==old
    c["train"]["loss_horizon_diagnostics"]=True
    with pytest.raises(ValueError,match="loss_horizon_diagnostics"):
        load_config(c)

def test_training_horizon_telemetry_native_resume_and_weights(world,tmp_path):
    d,store=world
    c=make_cfg(d,epochs=2,train__w_brier=.05,train__loc_mean_l2=1.0,
               train__loss_diagnostics=True)
    base=T.train(copy.deepcopy(c),tmp_path/"base",device="cpu",weights=WEIGHTS,store=store)
    c["train"]["loss_horizon_diagnostics"]=True
    events=[]
    full=T.train(copy.deepcopy(c),tmp_path/"full",device="cpu",weights=WEIGHTS,store=store,
                  controls=TrainControls(on_progress=events.append,checkpoint_every_steps=2,progress_every_steps=2))
    a,b=[load_artifact(tmp_path/name/"model.rmf") for name in ("base","full")]
    assert a.tensors.keys()==b.tensors.keys()
    assert all(a.tensors[k].tobytes()==b.tensors[k].tobytes() for k in a.tensors)
    for old,new in zip(base["history"],full["history"]):
        assert old["train_loss"]==new["train_loss"]
        assert old["loss_diagnostics"]==new["loss_diagnostics"]
        cells=new["horizon_loss_diagnostics"]
        assert sum(r["valid_labels"] for r in cells.values())==new["train_rows"]
        for k in ("weighted_nll","weighted_crps","weighted_brier"):
            value=sum(r[k]*r["valid_labels"] for r in cells.values())/new["train_rows"]
            assert abs(value-new["loss_diagnostics"][k])<1e-6
    assert any(e["phase"]=="train_step" and "horizon_loss_diagnostics" in e for e in events)
    stop={"yes":False}
    def callback(e):
        if e["phase"]=="train_step" and e["step_in_epoch"]>=2:stop["yes"]=True
    with pytest.raises(TrainingStopped):
        T.train(copy.deepcopy(c),tmp_path/"resume",device="cpu",weights=WEIGHTS,store=store,
                controls=TrainControls(on_progress=callback,should_stop=lambda:stop["yes"],checkpoint_every_steps=2,progress_every_steps=2))
    resumed=T.train(copy.deepcopy(c),tmp_path/"resume",device="cpu",weights=WEIGHTS,store=store,resume=True)
    x=load_artifact(tmp_path/"resume/model.rmf")
    assert all(x.tensors[k].tobytes()==b.tensors[k].tobytes() for k in b.tensors)
    assert [h["horizon_loss_diagnostics"] for h in full["history"]]==[h["horizon_loss_diagnostics"] for h in resumed["history"]]
