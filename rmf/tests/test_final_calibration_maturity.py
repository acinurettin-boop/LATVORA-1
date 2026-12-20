"""Final calibration fit must use only labels knowable before its cutoff."""
import numpy as np
import pytest
from rmf import calibration as C

DAY=86400_000_000_000

@pytest.mark.parametrize("loss",["nll","crps"])
@pytest.mark.parametrize("forward",[False,True])
def test_sigma_final_fit_purges_future_maturity_and_outside_span(loss,forward):
    rng=np.random.default_rng(20261126)
    # Regular rows at three separate decision-time blocks, plus rows with
    # outcomes that mature exactly at or after the final fit boundary.
    n=300
    asof=np.arange(n,dtype=np.int64)*DAY//4
    end=75*DAY
    maturity=asof+DAY
    maturity[-30:]=end+np.arange(30,dtype=np.int64)*DAY
    asof[0]=-DAY; maturity[0]=0
    d=np.zeros(n,dtype=np.int64);h=np.ones(n,dtype=np.int64)
    w=np.ones((n,1));mu=np.zeros_like(w);sg=np.ones_like(w)
    y=rng.standard_normal(n)
    allowed=(asof>=0)&(asof<end)&(maturity<end)
    kw=dict(loss=loss,forward_gate=forward,fit_span=[0,end],min_rows=20)
    a=C.fit_sigma_scale(w,mu,sg,y,d,h,[(0,1)],asof=asof,label_avail=maturity,**kw)
    y[~allowed]=1000.
    b=C.fit_sigma_scale(w,mu,sg,y,d,h,[(0,1)],asof=asof,label_avail=maturity,**kw)
    c=C.fit_sigma_scale(w[allowed],mu[allowed],sg[allowed],y[allowed],d[allowed],h[allowed],[(0,1)],
                        asof=asof[allowed],label_avail=maturity[allowed],**kw)
    assert a==b==c
    assert a["knots"][0]["n"]==int(allowed.sum())

def test_stack_final_fit_purges_future_maturity():
    rng=np.random.default_rng(11);n=90
    a=np.arange(n,dtype=np.int64)*DAY
    m=a+DAY;end=90*DAY;m[-10:]=end
    w=np.ones((n,1));mu=np.zeros_like(w);sg=np.ones_like(w);y=rng.normal(size=n)
    d=np.zeros(n,dtype=int);h=np.ones(n,dtype=int)
    x=np.zeros((n,len(C.stack_feature_names(False))))
    kw=dict(season=False,min_rows=10,fit_span=[0,end],check_blocks=2)
    good=m<end
    before=C.fit_stack_loglinear(w,mu,sg,y,d,h,a,x,m,[(0,1)],**kw)
    y[~good]=1000.;x[~good]=1000.
    after=C.fit_stack_loglinear(w,mu,sg,y,d,h,a,x,m,[(0,1)],**kw)
    assert before==after
    assert before["knots"][0]["n"]==int(good.sum())

@pytest.mark.parametrize("bad",["fractional_asof","early_maturity","shape"])
def test_fit_time_inputs_are_validated(bad):
    w=np.ones((4,1));mu=np.zeros_like(w);sg=np.ones_like(w);z=np.ones(4)
    a=np.arange(4,dtype=np.int64)*DAY;m=a+1
    if bad=="fractional_asof":a=a.astype(float)+.5
    if bad=="early_maturity":m[1]=a[1]-1
    if bad=="shape":m=m[:-1]
    with pytest.raises(C.CalibrationError,match="timestamp|availability"):
        C.fit_sigma_scale(w,mu,sg,z,np.zeros(4,int),np.ones(4,int),[(0,1)],
                           forward_gate=True,asof=a,label_avail=m,fit_span=[0,4*DAY],min_rows=1)


def test_sigma_fit_cannot_select_a_width_that_overflows():
    # The narrow component can still provide a finite log density after the
    # wide component overflows. That score would not describe a Gaussian law.
    weights = np.full((4, 2), .5)
    loc = np.zeros_like(weights)
    sigma = np.tile([1e308, 1.], (4, 1))
    y = np.full(4, 5.)
    cal = C.fit_sigma_scale(weights, loc, sigma, y, np.zeros(4, int), np.ones(4, int),
                            [(0, 1)], min_rows=1)
    fit = cal["knots"][0]
    assert 1. < fit["scale"] <= np.finfo(np.float64).max / sigma[0, 0]
    assert fit["nll_after"] < fit["nll_before"]
    law = C.apply_calibration({"weights": weights, "loc": loc, "scale": sigma,
                               "d": np.zeros(4, int), "h": np.ones(4, int)}, "sigma_scale", cal)
    assert np.isfinite(law.scale).all()
    np.testing.assert_allclose(law.nll(y), fit["nll_after"], rtol=0., atol=1e-14)
