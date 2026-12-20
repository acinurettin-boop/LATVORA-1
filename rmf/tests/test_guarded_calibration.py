"""The entire emitted calibration law must be the law tested on later rows."""
import copy
import json
import numpy as np
import pytest
from scipy.special import ndtri
from rmf import calibration as C, trainer as T
from rmf.config import load_config,config_hash

GRIDS=[(60,(1,5,15,60)),(300,(1,3,12,72)),(900,(1,4,24,96)),(3600,(1,6,24)),(86400,(1,5,21))]

def fixture(early,late):
    y=np.r_[early,late]
    t=10*np.arange(len(y),dtype=np.int64)
    w=np.ones((len(y),1));mu=w*0
    base=C.identity_calibration([(1,1)],method="sigma_scale")
    base["bounds"]=[.5,3.]
    base["fit"]={"loss":"nll","rows":"anchors","forward_gate":False}
    base["knots"][0]["scale"]=2.5  # must not affect guarded result
    return w,mu,w,y,t,base

def fit(early,late,**kw):
    w,m,s,y,t,base=fixture(early,late)
    args=dict(base="sigma_scale",base_cal=base,n_blocks=2,fit_fraction=.5,
              min_rows=16,n_knots=17,prior_count=50.,fit_span=[0,len(y)*10],
              label_avail=t+1,bounds=(.5,3.),guard_raw=True)
    args.update(kw)
    result=C.fit_conformal_quantile(w,m,s,y,t*0+1,t*0+1,t,[(1,1)],**args)
    json.dumps(result,allow_nan=False)
    return result

@pytest.mark.parametrize("sec,hs",GRIDS)
def test_base_regression_and_unverified_refit_are_refused(sec,hs):
    q=ndtri((np.arange(120)+.5)/120)
    w,m,s,y,t,base=fixture(q*.5,q*1.6)
    # Each native query-grid cell exercises exactly the same causal contract.
    # Keep every cell in the fit at once, with aligned decision/maturity dates.
    cells=[(d,h) for d in (0,1) for h in hs]
    n=len(y);N=len(cells)
    ds=np.repeat([c[0] for c in cells],n);hh=np.repeat([c[1] for c in cells],n)
    ww=np.tile(w,(N,1));mm=np.tile(m,(N,1));ss=np.tile(s,(N,1));yy=np.tile(y,N);tt=np.tile(t,N)
    base=C.identity_calibration(cells,method="sigma_scale")
    base["bounds"]=[.5,3.]
    for k in base["knots"]:k["scale"]=1.7
    result=C.fit_conformal_quantile(ww,mm,ss,yy,ds,hh,tt,cells,base_cal=base,base="sigma_scale",
             n_blocks=2,fit_fraction=.5,min_rows=16,n_knots=17,prior_count=50.,
             fit_span=[0,n*10],label_avail=tt+1,guard_raw=True)
    assert result["conformal"]["refit_on_check"] is False
    for k in result["knots"]:
        assert k["raw_base_guard"]["decision"]=="base_crps_no_gain"
        assert k["scale"]==1.0 and k["check_scale"]==1.0
        assert not k["accepted"] and k["pit_u"]==k["pit_g"]
    # Full-window base parameters cannot influence the guarded result.
    for k in base["knots"]:k["scale"]=.6
    other=C.fit_conformal_quantile(ww,mm,ss,yy,ds,hh,tt,cells,base_cal=base,base="sigma_scale",
             n_blocks=2,fit_fraction=.5,min_rows=16,n_knots=17,prior_count=50.,
             fit_span=[0,n*10],label_avail=tt+1,guard_raw=True)
    assert result==other

def test_admitted_base_is_exact_check_law():
    q=ndtri((np.arange(240)+.5)/240)*1.75
    result=fit(q,q)
    k=result["knots"][0];guard=k["raw_base_guard"]
    assert guard["kept"] and guard["crps_delta"]<0 and guard["nll_delta"]<=0
    assert guard["brier_delta"]<=0
    assert k["scale"]==k["check_scale"]==guard["candidate_scale"]
    assert k["scale"]==pytest.approx(1.75,rel=.015)
    raw=C.CalibratedMixture(np.ones((len(q),1)),np.zeros((len(q),1)),np.ones((len(q),1)))
    final=C.apply_calibration({"weights":raw.weights,"loc":raw.loc,"scale":raw.scale,
                               "d":np.ones(len(q),int),"h":np.ones(len(q),int)},
                              result["method"],result)
    assert final.crps(q).mean()<=raw.crps(q).mean()
    assert final.nll(q).mean()<=raw.nll(q).mean()

def test_pit_map_is_not_refit_on_its_check_rows():
    u=np.r_[np.repeat([.109375,.484375,.515625,.890625],2),np.repeat([.453125,.546875],28)]
    check=np.r_[np.full(60,.5),np.repeat([.109375,.890625],2)]
    q=ndtri(u);z=ndtri(check)
    w,m,s,y,t,base=fixture(q,z)
    r=fit(q,z,base="raw",base_cal=None,n_knots=33,prior_count=64.,min_rows=10)
    k=r["knots"][0]
    assert k["accepted"]
    expected=C.pit_ecdf_map(C.D.gmm_cdf_np(np.zeros((len(q),1)),m[:len(q)],s[:len(q)],q),33,64.)[1]
    np.testing.assert_array_equal(k["pit_g"],expected)
    pooled=C.pit_ecdf_map(C.D.gmm_cdf_np(np.zeros_like(w),m,s,y),33,64.)[1]
    assert not np.array_equal(expected,pooled)

def test_guarded_missing_independent_check_keeps_raw_law():
    q=np.linspace(-1.,1.,20)
    k=fit(q,q,min_rows=21)["knots"][0]
    assert k["scale"]==1.0 and k["pit_g"]==k["pit_u"]
    assert k["raw_base_guard"]["decision"]=="no_check"

def test_guarded_option_is_identity_neutral_by_default_and_avoids_full_fit(monkeypatch):
    cfg=load_config()
    other=copy.deepcopy(cfg);other["calibration"]["conformal_guard_raw"]=False
    assert config_hash(cfg)==config_hash(other)
    assert T.artifact_calibration_config(cfg["calibration"])==T.artifact_calibration_config(other["calibration"])
    q=ndtri((np.arange(240)+.5)/240)*1.75
    w,m,s,y,t,base=fixture(q,q)
    rows={"w":w,"mu":m,"sigma":s,"z":y,"d":t*0+1,"h":t*0+1,"asof":t,"label_avail":t+1}
    # The trainer's full-window sigma wrapper must not be called; the
    # calibration module still fits the strictly earlier subset.
    monkeypatch.setattr(T,"fit_sigma_scale",lambda *a,**k:pytest.fail("full-window sigma fit"))
    cc={**cfg["calibration"],"conformal_guard_raw":True,"method":"conformal_quantile",
        "conformal_fit_fraction":.5,"conformal_blocks":2,"conformal_min_rows":16}
    rec=T._fit_one_calibration("conformal_quantile",cc,rows,[(1,1)],
                      C.ProtocolWeights({("P",1,1):1.}),[0,len(t)*10],"fixture")
    assert rec["conformal"]["guard_raw"]

def test_report_uses_raw_and_exact_deployed_law_on_matched_check_rows():
    q=ndtri((np.arange(240)+.5)/240)*1.75
    w,m,s,y,t,base=fixture(q,q)
    rows={"w":w,"mu":m,"sigma":s,"z":y,"d":t*0+1,"h":t*0+1,"asof":t,"label_avail":t+1}
    cc={**load_config()["calibration"],"method":"conformal_quantile","conformal_guard_raw":True,
        "conformal_fit_fraction":.5,"conformal_blocks":2,"conformal_min_rows":16}
    weights=C.ProtocolWeights({("P",1,1):1.})
    raw=C.CalibratedMixture(w,m,s)
    cal,rep=T.fit_calibrations(cc,rows,[(1,1)],weights,"P",[0,len(y)*10],"fixture",
                              raw_per_dh={(1,1):float(raw.crps(y).mean())})
    k=cal["knots"][0];ix=np.flatnonzero(t>=k["check_start"])
    fitted=C.apply_calibration(dict(weights=w,loc=m,scale=s,d=rows["d"],h=rows["h"]),cal["method"],cal)
    check=rep["methods"][cal["method"]]["raw_guard_check"]
    assert check["cells"]==1
    assert check["balanced_raw"]==pytest.approx(raw.take(ix).crps(y[ix]).mean(),abs=1e-12)
    assert check["balanced_deployed"]==pytest.approx(fitted.take(ix).crps(y[ix]).mean(),abs=1e-12)
    assert check["balanced_deployed"]<=check["balanced_raw"]
