import numpy as np
import pytest
from types import SimpleNamespace
from rmf import dist as D
from rmf.direction_calibration import (
    relative_last_return, momentum_probability, causal_climatology, shift_direction_probability,
)
from rmf.adaptive_pool import DAY_NS

def _prepared():
    t=np.arange(50,dtype=np.int64)*DAY_NS
    streams={}
    for i,sid in enumerate(("a","b","c","d")):
        x=np.arange(50,dtype=float)*(.01*(i+1))
        streams[sid]=SimpleNamespace(bar_seconds=86400,available=t.copy(),close_time=t.copy(),logc=x,
                                      obs=np.ones(50,bool),vol=np.full(50,.01),vol_ref=None)
    return SimpleNamespace(streams=streams),t

def test_relative_signal_excludes_self_and_is_prefix_invariant():
    prep,t=_prepared()
    peers=tuple(prep.streams)
    a=relative_last_return(prep,["a","d"],[t[20],t[20]],peer_sids=peers,bar_seconds=86400)
    np.testing.assert_allclose(a,[-2.,2.],atol=1e-12)
    for ps in prep.streams.values():ps.logc[21:]+=10000.
    np.testing.assert_array_equal(a,relative_last_return(prep,["a","d"],[t[20],t[20]],peer_sids=peers,bar_seconds=86400))
    for s in ("b","c","d"):prep.streams[s].obs[:]=False
    np.testing.assert_array_equal(relative_last_return(prep,["a"],[t[20]],peer_sids=peers,bar_seconds=86400),[0.])

def test_momentum_direction_and_horizon_attenuation():
    p=momentum_probability([2.,2.,2.,-2.,0.],[0,0,1,0,0],[1,4,1,1,1])
    assert p[0]>p[2]>p[1]>.5
    assert p[3]==pytest.approx(1-p[0])
    assert p[4]==.5

def test_relative_direction_does_not_treat_late_publication_as_fresh_close():
    prep,t=_prepared()
    peers=tuple(prep.streams)
    prep.streams["b"].close_time -= 3 * DAY_NS
    prep.streams["b"].logc[20] += 100.
    # Peers c and d are fresh, while b only has a delayed quote.
    result=relative_last_return(prep,["a","b"],[t[20],t[20]],peer_sids=peers,bar_seconds=86400)
    np.testing.assert_allclose(result,[-2.5,0.],atol=1e-12)


def test_relative_direction_refuses_a_return_across_a_long_close_gap():
    prep,t=_prepared()
    # Arrival times are a day apart but the log return spans four closes.
    prep.streams["a"].close_time[:20] -= 3 * DAY_NS
    np.testing.assert_array_equal(relative_last_return(
        prep,["a"],[t[20]],peer_sids=tuple(prep.streams),bar_seconds=86400),[0.])


def _hist():
    a=np.repeat(np.arange(20,dtype=np.int64)*DAY_NS,8)
    return a,np.ones(len(a),np.int64),np.ones(len(a),np.int64),np.ones(len(a))

def _climate(q,a,d,h,y,la=None,qd=None,qh=None):
    q=np.asarray(q,dtype=np.int64)
    return causal_climatology(q,np.ones_like(q) if qd is None else qd,np.ones_like(q) if qh is None else qh,
        history_asof=a,label_available=a+DAY_NS if la is None else la,history_d=d,history_h=h,history_outcome=y,half_life_days=21)

def test_maturity_strict_and_no_future_outcome_dependency():
    a,d,h,y=_hist()
    q=np.array([8,9,15],dtype=np.int64)*DAY_NS
    p,n=_climate(q,a,d,h,y)
    assert n[0]==0 and p[0]==.5
    assert n[1]==64 and p[1]>.5
    changed=y.copy();changed[a+DAY_NS>=q[1]]=-1.
    b,_=_climate(q,a,d,h,changed)
    np.testing.assert_array_equal(p[:2],b[:2])
    cold,_=_climate(q,a,d,h*2,y)
    np.testing.assert_array_equal(cold,.5)

def test_climatology_unsorted_history_same_time_and_prefix():
    a,d,h,y=_hist();q=np.array([10,10,15],dtype=np.int64)*DAY_NS
    p,n=_climate(q,a,d,h,y)
    idx=np.random.default_rng(11).permutation(len(a))
    b,m=_climate(q,a[idx],d[idx],h[idx],y[idx])
    np.testing.assert_allclose(p,b,atol=1e-15)
    np.testing.assert_array_equal(n,m)
    assert p[0]==p[1]
    with pytest.raises(ValueError):_climate(q,a,d,h,y,la=a)

@pytest.mark.parametrize("seed",[11,23,47])
def test_bounded_direction_translation_is_one_coherent_law(seed):
    rng=np.random.default_rng(seed)
    l=rng.normal(size=(24,4));m=rng.normal(size=l.shape)*.1;s=np.exp(rng.normal(size=l.shape)*.1)
    l[1,-1],m[1,-1],s[1,-1]=-np.inf,np.nan,-1.
    p0=D.gmm_prob_above_np(l,m,s,np.zeros(len(l)))
    p=np.full(len(l),.55);p[0]=p0[0]
    out=shift_direction_probability(l,m,s,p)
    np.testing.assert_array_equal(out[0],l)
    np.testing.assert_array_equal(out[1][0],m[0])
    np.testing.assert_allclose(D.gmm_prob_above_np(*out,np.zeros(len(l))),p,atol=1e-10)
    assert np.isfinite(D.gmm_nll_np(*out,np.zeros(len(l)))).all()
    assert np.isfinite(D.gmm_crps_np(*out,np.zeros(len(l)))).all()
    np.testing.assert_allclose(out[2][l!=-np.inf],s[l!=-np.inf])
    limited=shift_direction_probability(l,m,s,np.ones(len(l)),max_shift=.01)
    assert np.max(np.abs(limited[1][l!=-np.inf]-m[l!=-np.inf]))<=.01+1e-12
    assert (D.gmm_prob_above_np(*limited,np.zeros(len(l)))<1.).all()

def test_invalid_inputs():
    with pytest.raises(ValueError):momentum_probability([1.],[0.],[1])
    with pytest.raises(ValueError):shift_direction_probability([[0.]],[[0.]],[[1.]],[np.nan])
    with pytest.raises(ValueError):shift_direction_probability([[0.]],[[0.]],[[0.]],[.5])

def test_daily_direction_hpo_keeps_original_controls():
    from rmf import profiles as P
    spec=P.full_hybrid_hpo_space("REL",86400)
    assert spec["base"]["train.loc_lr_mult"]==.12
    assert spec["space"]["train.loc_lr_mult"]["choices"]==[.12,.5]
    assert spec["base"]["train.w_rank"]==.02
    assert spec["space"]["train.w_rank"]["choices"]==[.02,.2]
    for sec in (60,300,900,3600):
        assert "train.loc_lr_mult" not in P.full_hybrid_hpo_space("REL",sec)["space"]

@pytest.mark.parametrize("variant", ["SELF","REL"])
@pytest.mark.parametrize("seconds", [60,300,900,3600,86400])
def test_direction_lr_default_scope(variant,seconds):
    from rmf import profiles as P
    assert P.preset_overrides("full-hybrid",variant,seconds)["train.loc_lr_mult"]==.12
    assert P.preset_overrides("v2",variant,seconds)["train.loc_lr_mult"]==.12

def test_daily_direction_lr_can_reproduce_previous_control():
    from rmf import profiles as P
    c=P.profile_config("REL",86400,panels=[{"name":"P","path":"unused","bar_seconds":86400}],
        split={"train_start":"2015-01-01T00:00:00Z","train_end":"2015-05-01T00:00:00Z",
               "validation_start":"2015-05-01T00:00:00Z","validation_end":"2015-07-01T00:00:00Z"},
        extra={**P.preset_overrides("full-hybrid","REL",86400),"train.loc_lr_mult":.5})
    assert c["train"]["loc_lr_mult"]==.5
    assert P.full_hybrid_hpo_space("REL",86400,config=c)["space"]["train.loc_lr_mult"]["choices"]==[.5,.12]

def test_relative_direction_requires_both_observed_prices():
    prep,t=_prepared()
    prep.streams["b"].obs[19]=False
    prep.streams["b"].logc[19]=-1000.
    out=relative_last_return(prep,["a","b"],[t[20],t[20]],peer_sids=tuple(prep.streams),bar_seconds=86400)
    np.testing.assert_allclose(out,[-2.5,0.],atol=1e-12)
