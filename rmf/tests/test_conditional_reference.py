"""Causal features and exact probability mass of the reference research option."""
from types import SimpleNamespace
import numpy as np
import pytest
from rmf import dist as D
from rmf.reference_shape import fit_reference_shape,blend_reference,WIDTHS
from rmf.conditional_reference import state_at_rows,fit_regimes,blend_conditional

@pytest.mark.parametrize("sec,hmax",[(60,60),(300,72),(900,96),(3600,24),(86400,21)])
def test_reference_state_is_prefix_invariant(sec,hmax):
    rng=np.random.default_rng(11);r=rng.normal(size=200)*.01;r[::2]=0.
    t=np.arange(200,dtype=np.int64)*sec*10**9
    ps=SimpleNamespace(available=t,logc=np.cumsum(r),vol=np.full(len(t),.01),vol_ref=None)
    p=SimpleNamespace(streams={"s":ps})
    h=np.arange(1,hmax+1);a=np.full(len(h),t[100]);sid=["s"]*len(h)
    before=state_at_rows(p,sid,a,h)
    ps.logc[101:]+=1e4
    after=state_at_rows(p,sid,a,h)
    for x,y in zip(before,after):np.testing.assert_array_equal(x,y)
    assert (before[1]>0).all()
    with pytest.raises(ValueError):state_at_rows(p,["s"],[t[0]-1],[1])

def test_reference_fit_and_blend_probability_contract():
    rng=np.random.default_rng(23);y=np.r_[rng.normal(0,.15,500),rng.normal(0,1.8,500)]
    regime=np.repeat([0,2],500);scale=np.ones(len(y))
    w,s=fit_reference_shape(y)
    assert (w>0).all() and w.sum()==pytest.approx(1.)
    v=fit_regimes(y,regime,scale)
    np.testing.assert_allclose(v.sum(1),1.,atol=1e-14)
    assert v[0,:3].sum()>v[2,:3].sum()
    lg=np.zeros((len(y),2));mu=np.zeros_like(lg);sg=np.ones_like(lg)
    for alpha in (0.,.25,.5):
        for blend in (blend_reference((lg,mu,sg),(w,s),alpha),blend_conditional((lg,mu,sg),v,regime,scale,alpha)):
            weights=D._np_softmax(blend[0])
            assert np.isfinite(D.gmm_crps_np(*blend,y)).all()
            assert np.isfinite(D.gmm_nll_np(*blend,y)).all()
            np.testing.assert_allclose(weights.sum(-1),1.,atol=1e-14)
            if alpha:np.testing.assert_allclose(weights[:,:2].sum(-1),1-alpha,atol=1e-14)
            else:np.testing.assert_array_equal(blend[0],lg)
    with pytest.raises(ValueError):blend_reference((lg,mu,sg),(w,s),.75)
