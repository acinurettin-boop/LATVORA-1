import numpy as np
import pytest
from scipy.special import ndtri
from rmf import dist as D
from rmf.causal_distribution_reference import (DAY_NS, WIDTHS, STATES, FLOOR, fit, predict, gates, objective)
def dataset():
    t=np.repeat(np.arange(100,180,dtype=np.int64)*DAY_NS,16)
    u=np.tile(np.linspace(.6,1.6,16),80)
    y=u*np.tile(ndtri((np.arange(16)+.5)/16),80)
    return y,u,t,t+DAY_NS
def test_certified_mature_fit_and_future_poison():
    y,u,t,m=dataset();cut=170*DAY_NS
    q=t<cut;y,u,t,m=y[q],u[q],t[q],m[q]
    w,info=fit(y,u,t,m,cut)
    assert info["gap"]<=2e-5 and info["days"]==69
    y[m>=cut]=np.nan;u[m>=cut]=np.nan
    v,i=fit(y,u,t,m,cut)
    assert np.array_equal(w,v) and info==i
    with pytest.raises(ValueError,match="invalid chronological"):
        fit(y,u,t,m,int(t.max()))


def test_numpy_integer_cutoff_matches_python_integer():
    y, u, t, m = dataset()
    cutoff = np.int64(181 * DAY_NS)
    expected, metadata = fit(y, u, t, m, int(cutoff))
    actual, result = fit(y, u, t, m, cutoff)
    np.testing.assert_array_equal(actual, expected)
    assert result == metadata and type(result["fit_end_ns"]) is int
    for invalid in (True, np.bool_(False), float(cutoff)):
        with pytest.raises(ValueError, match="chronological fit boundary"):
            fit(y, u, t, m, invalid)


def test_direction_matched_density_and_valid_gate():
    y,u,t,m=dataset();w,_=fit(y,u,t,m,181*DAY_NS)
    p=np.linspace(.01,.99,len(u))
    law=predict(w,u,p_up=p)
    assert np.allclose(D.gmm_prob_above_np(*law,np.zeros(len(p))),p,atol=2e-15,rtol=0)
    assert np.allclose(gates(u).sum(1),1.)
    assert np.isfinite(D.gmm_nll_np(*law,y)).all()
    with pytest.raises(ValueError):predict(w,u,p_up=np.ones(len(u)))
def test_convex_gradient_and_fit_domain():
    y,u,t,m=dataset();f=objective(y,u,t)
    rng=np.random.default_rng(47);a=rng.dirichlet(np.ones(len(WIDTHS)),size=STATES).ravel()
    b=rng.dirichlet(np.ones(len(WIDTHS)),size=STATES).ravel();d=b-a
    v,g=f(a)
    assert (f(a+1e-6*d)[0]-f(a-1e-6*d)[0])/2e-6==pytest.approx(g@d,abs=2e-8)
    assert f(.6*a+.4*b)[0]<=.6*v+.4*f(b)[0]+1e-12
    with pytest.raises(ValueError,match="insufficient"):fit(y[:16],u[:16],t[:16],m[:16],181*DAY_NS)
