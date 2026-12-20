"""Invalid mature predictions must not silently remove a primary score cell."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from rmf import trainer as T
from rmf.calibration import ProtocolWeights

DEVICES=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])

def run(device,collect,bad_kind=None,unlabeled=False,deferred=False):
    q=3
    valid=np.array([[True,True,False],[True,True,True]])
    y=np.full((2,q),.002,dtype=np.float32)
    scale=np.full((2,q),.01,dtype=np.float32)
    sc=scale.astype('f8')
    t=lambda x:torch.as_tensor(x,device=device)
    out={"logits":torch.zeros((2,q,2),device=device),"mu":torch.zeros((2,q,2),device=device),
         "sigma":torch.ones((2,q,2),device=device),"scale_mult":torch.ones((2,q),device=device)}
    ix=(0,2) if unlabeled else (0,0)
    if bad_kind=="negative_width":out["sigma"][ix]=-1.
    if bad_kind=="nan_logits":out["logits"][ix]=torch.nan
    if bad_kind=="underflowed_active_width":
        out["logits"][ix][1]=-10000.
        out["sigma"][ix][1]=float("nan")
    if bad_kind=="zero_scale":out["scale_mult"][ix]=0.
    if bad_kind=="infinite_reference":sc[ix]=np.inf
    if bad_kind=="nan_outcome":y[ix]=np.nan
    batch={"y_valid":valid,"y":y,"scale":scale,"asof":np.array([1,2]),"target_sid":["a","b"]}
    tb={"y_valid":t(valid),"y":t(y),"scale":t(scale)}
    cols={k:[] for k in ("w","mu","sigma","z","d","h","asof","sid")} if collect else None
    d,h=np.array([1,1,0]),np.array([1,5,21])
    s,c=np.zeros(q),np.zeros(q)
    pending=[] if deferred else None
    T._accum_selection_batch(SimpleNamespace(cfg=None),batch,out,d,h,y.astype('f8'),scale.astype('f8'),sc,
                              s,c,None,cols,collect,tb=tb,deferred_reds=pending)
    if pending is not None:T._flush_deferred_selection_reds(pending,s,c,None)
    return T._finalize_selection(d,h,s,c,None,0,cols,collect)

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("collect",[False,True])
@pytest.mark.parametrize("bad",["negative_width","nan_logits","zero_scale","infinite_reference","nan_outcome","underflowed_active_width"])
def test_invalid_scored_forecast_is_refused(device,collect,bad):
    with pytest.raises(FloatingPointError,match="mature") as err:
        run(device,collect,bad,deferred=device=="cuda" and not collect)
    assert err.value.code == "LATVORA_TRAINING_SCORE_NONFINITE"

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("collect",[False,True])
def test_invalid_unlabeled_forecast_does_not_change_scores(device,collect):
    baseline=run(device,collect)
    for bad in ("negative_width","nan_logits","zero_scale","infinite_reference","nan_outcome","underflowed_active_width"):
        actual=run(device,collect,bad,unlabeled=True)
        assert baseline["per_dh"]==actual["per_dh"]
        assert baseline["counts"]==actual["counts"]
        if collect:
            for key in baseline["rows"]:np.testing.assert_array_equal(actual["rows"][key],baseline["rows"][key])

def test_no_label_cell_remains_distinct_from_broken_score():
    d=np.array([1,1]);h=np.array([1,5])
    v=T._finalize_selection(d,h,np.array([1.,0.]),np.array([2.,0.]),None,0,None,False)
    assert np.isnan(v["per_dh"][(1,5)])
    w=ProtocolWeights({("P",1,1):.5,("P",1,5):.5})
    assert T.balanced_score(w,"P",v["per_dh"])==.5
    with pytest.raises(FloatingPointError,match="mature labels"):
        T._finalize_selection(d,h,np.array([1.,np.nan]),np.array([2.,2.]),None,0,None,False)
