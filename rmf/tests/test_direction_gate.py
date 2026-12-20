import numpy as np
import pytest
from rmf import dist as D
from rmf.adaptive_pool import DAY_NS
from rmf.direction_gate import ARMS, direction_laws, score_direction_laws, select_direction, apply_direction_choice

def history():
    a=np.repeat(np.arange(20,dtype=np.int64)*DAY_NS,16)
    d=np.ones(len(a),dtype=np.int64);h=d.copy()
    loss=np.tile([.6,1.5,.25],(len(a),len(ARMS),1))
    loss[:,2,:]-=[.02,.05,.01]
    # Bad NLL, even with strong Brier, is excluded.
    loss[:,3,:]+=[-.1,.2,-.1]
    return a,d,h,loss

def run(q,a,d,h,loss,la=None,qh=None,conservative=True):
    q=np.asarray(q,dtype=np.int64)
    return select_direction(q,np.ones_like(q),np.ones_like(q) if qh is None else qh,
           history_asof=a,label_available=a+DAY_NS if la is None else la,
           history_d=d,history_h=h,history_loss=loss,half_life_days=21,conservative=conservative)

def test_maturity_cold_cell_and_gate():
    a,d,h,l=history();q=np.array([4,5,10,10],np.int64)*DAY_NS
    c,n=run(q,a,d,h,l)
    np.testing.assert_array_equal(c,[0,2,2,2])
    np.testing.assert_array_equal(n,[0,64,144,144])
    bad=l.copy();bad[a+DAY_NS>=q[2],2,:]+=100.
    np.testing.assert_array_equal(run(q,a,d,h,bad)[0],c)
    np.testing.assert_array_equal(run(q,a,d,h,l,qh=np.full(len(q),2))[0],0)
    with pytest.raises(ValueError):run(q,a,d,h,l,la=a)

def test_never_admit_wrong_way_metrics():
    a,d,h,l=history();l[:,2,0]+=.2
    c,n=run([10*DAY_NS],a,d,h,l)
    np.testing.assert_array_equal(c,[0])

@pytest.mark.parametrize("seed",[11,23,47])
def test_selected_law_scores_and_probability_match(seed):
    rng=np.random.default_rng(seed)
    l=rng.normal(size=(24,4));m=rng.normal(size=l.shape)*.2;s=np.exp(rng.normal(size=l.shape)*.1)
    p=np.linspace(.4,.6,len(l))
    laws=direction_laws(l,m,s,p,np.full(len(l),.55),climate_support=np.ones(len(l),dtype=np.int64))
    c=np.arange(len(l))%len(ARMS)
    out=apply_direction_choice(laws,c)
    y=rng.normal(size=len(l));score=score_direction_laws(laws,y)
    expected=score[np.arange(len(l)),c]
    actual=np.stack([D.gmm_crps_np(*out,y),D.gmm_nll_np(*out,y),D.gmm_brier_up_np(*out,y)],axis=-1)
    np.testing.assert_allclose(actual,expected,atol=1e-12)
    np.testing.assert_array_equal(out[0],l)
    np.testing.assert_array_equal(out[2],s)
    with pytest.raises(ValueError):apply_direction_choice(laws,np.full(len(l),len(ARMS)))

def test_unsorted_history_and_day_balance():
    a,d,h,l=history();q=np.array([5,10,15],np.int64)*DAY_NS
    c,n=run(q,a,d,h,l)
    ix=np.random.default_rng(47).permutation(len(a))
    b,k=run(q,a[ix],d[ix],h[ix],l[ix])
    np.testing.assert_array_equal(b,c);np.testing.assert_array_equal(k,n)
    # Equal replication inside every date does not affect selection.
    ix=np.repeat(np.arange(len(a)),3)
    np.testing.assert_array_equal(run(q,a[ix],d[ix],h[ix],l[ix])[0],c)
