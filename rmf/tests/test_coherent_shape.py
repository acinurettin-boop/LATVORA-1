import numpy as np
import pytest
from rmf import dist as D
from rmf.adaptive_pool import DAY_NS
from rmf.coherent_shape import (N,shape_laws,archive_statistics,causal_shape_weights,pool_shape)

@pytest.mark.parametrize("seed",[11,23,47])
def test_exact_score_and_direction_contract(seed):
    rng=np.random.default_rng(seed)
    l=rng.normal(size=(40,3));m=rng.normal(size=l.shape)*.3;s=np.exp(rng.normal(size=l.shape)*.2)
    l[0,-1],m[0,-1],s[0,-1]=-np.inf,np.nan,-1.
    laws,ok=shape_laws(l,m,s)
    y=rng.normal(size=40);A,B,L,_=archive_statistics(laws,y,ok)
    w=rng.dirichlet(np.ones(N),size=40)*.5;w[:,0]+=.5
    t=pool_shape(laws,w,ok)
    np.testing.assert_allclose(D.gmm_prob_above_np(*t,np.zeros(40)),D.gmm_prob_above_np(l,m,s,np.zeros(40)),atol=2e-15)
    np.testing.assert_allclose(D.gmm_crps_np(*t,y),np.sum(A*w,axis=1)-.5*np.einsum("ij,ijk,ik->i",w,B,w),atol=2e-12)
    from scipy.special import logsumexp
    np.testing.assert_allclose(D.gmm_nll_np(*t,y),-logsumexp(L+np.log(w),axis=1),atol=2e-12)

def test_cold_strict_maturity_and_fitted_shape():
    a=np.repeat(np.arange(20,dtype=np.int64)*DAY_NS,32);n=len(a)
    d=np.ones(n,dtype=np.int64);h=d.copy()
    rng=np.random.default_rng(11);y=rng.normal(size=n)*.4
    laws,ok=shape_laws(np.zeros((n,1)),np.zeros((n,1)),np.full((n,1),2.))
    stats=archive_statistics(laws,y,ok);q=np.array([4,5,10,10,10])*DAY_NS+1
    def fit(archive,la=a+DAY_NS,hh=None):
        return causal_shape_weights(q,np.ones(len(q),np.int64),np.ones(len(q),np.int64) if hh is None else hh,np.ones(len(q),bool),
             history_asof=a,label_available=la,history_d=d,history_h=h,statistics=archive,half_life_days=21)
    w,s=fit(stats)
    assert s[0]==0 and s[1]>0 and w[2,0]<1.
    np.testing.assert_array_equal(w[2],w[3])
    changed=y.copy();changed[a+DAY_NS>=10*DAY_NS]*=100.
    w2,_=fit(archive_statistics(laws,changed,ok))
    np.testing.assert_array_equal(w,w2)
    assert (w[:,0]>=.5-1e-10).all()
    with pytest.raises(ValueError):fit(stats,la=a)
    np.testing.assert_array_equal(fit(stats,hh=np.full(len(q),2))[0][:,0],1.)
def test_endpoint_fallback():
    l=np.zeros((2,1));m=np.array([[100.],[-100.]]);s=np.ones_like(l)
    laws,ok=shape_laws(l,m,s);assert not ok.any()
    w=np.zeros((2,N));w[:,0]=.5;w[:,1]=.5
    t=pool_shape(laws,w,ok)
    np.testing.assert_array_equal(D.gmm_prob_above_np(*t,np.zeros(2)),[1.,0.])


def test_explicit_intraday_entrypoint_refuses_daily_and_uses_only_archive():
    from rmf.coherent_shape import calibrate_intraday_shape
    a=np.repeat(np.arange(12,dtype=np.int64)*DAY_NS,20);n=len(a)
    d=np.ones(n,dtype=np.int64);y=np.random.default_rng(23).normal(size=n)*.5
    raw=(np.zeros((n,1)),np.full((n,1),.1),np.full((n,1),1.5))
    q=np.array([7*DAY_NS+1,8*DAY_NS+1],dtype=np.int64)
    query=tuple(v[:2] for v in raw)
    args=dict(history_law=raw,history_asof=a,label_available=a+DAY_NS,
              history_d=d,history_h=d,history_outcome=y)
    got,w,s=calibrate_intraday_shape(query,q,[1,1],[1,1],bar_seconds=300,**args)
    assert (s>0).all()
    np.testing.assert_allclose(D.gmm_prob_above_np(*got,np.zeros(2)),
                               D.gmm_prob_above_np(*query,np.zeros(2)),atol=2e-15)
    with pytest.raises(ValueError,match="intraday"):
        calibrate_intraday_shape(query,q,[1,1],[1,1],bar_seconds=86400,**args)
    changed=y.copy();changed[a+DAY_NS>=8*DAY_NS]*=100.
    args["history_outcome"]=changed
    _,new,_=calibrate_intraday_shape(query,q,[1,1],[1,1],bar_seconds=300,**args)
    np.testing.assert_array_equal(w,new)
