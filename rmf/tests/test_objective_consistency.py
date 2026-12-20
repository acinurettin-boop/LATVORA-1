"""Cross-horizon consistency of training ranking and calibration densities."""
import math
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from rmf import calibration as C, dist as D
from rmf.rank_loss import cohort_rank_loss

GRIDS=[(60,60),(300,72),(900,96),(3600,24),(86400,21)]
DEVICES=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])

@pytest.mark.parametrize("sec,hmax",GRIDS)
def test_calibration_nll_same_law_as_distribution_and_invariant_to_row_weight_units(sec,hmax):
    n=2*hmax
    rng=np.random.default_rng(11)
    w=rng.uniform(.1,3.,(n,3));mu=rng.normal(size=(n,3));sg=rng.uniform(.2,2.,(n,3));y=rng.normal(size=n)
    reference=D.gmm_nll_np(D._np_log_weights(w),mu,sg,y)
    np.testing.assert_allclose(C.mixture_nll(w,mu,sg,y),reference,atol=3e-14,rtol=3e-14)
    factors=np.geomspace(1e-200,1e200,n)[:,None]
    np.testing.assert_allclose(C.mixture_nll(w*factors,mu,sg,y),reference,atol=3e-13,rtol=3e-13)
    for c in (.5,1.,2.):
        fn=C._scale_loss_fn(w,mu,sg,y,"nll")
        np.testing.assert_allclose(fn(c),C.CalibratedMixture(w,mu,sg*c).nll(y).mean(),atol=3e-14,rtol=3e-14)

@pytest.mark.parametrize("wide", [False, True])
def test_cached_nll_matches_public_scorer_with_inactive_components(wide):
    w = np.array([[1.5, 0.], [0.375, 0.]])
    mu = np.array([[1.6e308 if wide else 0.3, np.nan], [0., np.inf]])
    sigma = np.array([[9.e307 if wide else 1.3, 0.], [2., np.nan]])
    y = np.array([-1.6e308 if wide else -0.3, 2.])
    fn = C._scale_loss_fn(w, mu, sigma, y, "nll")
    for scale in (.5, 1., 1.5):
        expected = C.mixture_nll(w, mu, sigma * scale, y).mean()
        assert np.isfinite(expected)
        assert fn(scale) == expected

@pytest.mark.parametrize("sec,hmax",GRIDS)
def test_calibration_maturity_bounds_are_safe(sec,hmax):
    av=np.arange(1000,dtype=np.int64)*sec*10**9
    p=SimpleNamespace(streams={"a":SimpleNamespace(available=av)})
    d=np.repeat([0,1],hmax);h=np.tile(np.arange(1,hmax+1),2)
    got=C.stack_label_available(p,["a"]*len(d),np.full(len(d),av[4]),d,h)
    np.testing.assert_array_equal(got,av[4+d+h])
    big=np.iinfo(np.int64).max
    got=C.stack_label_available(p,["a"]*3,[av[4]]*3,[big,0,big-1],[2,big,1])
    np.testing.assert_array_equal(got,big)
    for d,h in [([-1],[1]),([0],[0])]:
        with pytest.raises(ValueError):C.stack_label_available(p,["a"],[av[4]],d,h)


@pytest.mark.parametrize("asof,delay,horizon", [
    ([50.5], [0], [1]), ([50], [0.9], [1]), ([50], [0], [1.9]),
    ([50], [False], [1]), ([50], [0], [True]),
])
def test_calibration_maturity_does_not_narrow_query_indices(asof, delay, horizon):
    prepared = SimpleNamespace(streams={"a": SimpleNamespace(available=np.arange(0, 100, 10, dtype=np.int64))})
    with pytest.raises(C.CalibrationError, match="integer"):
        C.stack_label_available(prepared, ["a"], asof, delay, horizon)


def test_calibration_inputs_require_one_stream_for_every_decision():
    prepared = SimpleNamespace(streams={"a": SimpleNamespace(available=np.arange(0, 100, 10, dtype=np.int64))})
    with pytest.raises(C.CalibrationError, match="align"):
        C.stack_label_available(prepared, [], [50], [0], [1])
    with pytest.raises(C.CalibrationError, match="align"):
        C.stack_feature_matrix(prepared, ["a"], [], False)

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype,big",[(torch.float32,1e20),(torch.float64,1e200)])
@pytest.mark.parametrize("sec,hmax",GRIDS)
def test_rank_loss_large_scales_preserve_order_and_gradient(device,dtype,big,sec,hmax):
    q=2*hmax
    def run(v):
        lg=torch.zeros((2,q,1),dtype=dtype,device=device,requires_grad=True)
        mu=torch.tensor([.5,-.25],dtype=dtype,device=device).view(2,1,1).expand_as(lg).clone().requires_grad_()
        sc=torch.full((2,q),v,dtype=dtype,device=device,requires_grad=True)
        y=torch.tensor([1.,-1.],dtype=dtype,device=device).view(2,1).expand_as(sc)
        valid=torch.ones_like(sc,dtype=torch.bool)
        score,n=cohort_rank_loss(lg,mu,sc,y,valid,[10,10],[1,1],["a","b"])
        assert n==q
        g=torch.autograd.grad(score,(lg,mu,sc))
        return score,g
    a,ga=run(1.);b,gb=run(big)
    torch.testing.assert_close(a,b,rtol=2e-6,atol=1e-12)
    torch.testing.assert_close(ga[1],gb[1],rtol=3e-6,atol=1e-12)
    # Scale derivatives transform contravariantly when the unit changes.
    torch.testing.assert_close(ga[2],gb[2]*big,rtol=3e-6,atol=1e-12)
    assert (gb[1][0]<0).all()

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("tensor_count",[False,True])
@pytest.mark.parametrize("cached",[False,True])
def test_invalid_rank_rows_cannot_poison_valid_gradients(device,tensor_count,cached):
    def run(dirty):
        lg=torch.tensor([[[0.,0.]],[[0.,0.]],[[float("nan"),float("nan")] if dirty else [0.,0.]]],device=device,requires_grad=True)
        mu=torch.tensor([[[.5,.5]],[[-.25,-.25]],[[float("nan"),float("nan")] if dirty else [0.,0.]]],device=device,requires_grad=True)
        sc=torch.ones((3,1),device=device,requires_grad=True)
        y=torch.tensor([[1.],[-1.],[float("nan") if dirty else 0.]],device=device)
        valid=torch.tensor([[True],[True],[False]],device=device)
        p=torch.softmax(lg,dim=-1) if cached else None
        loss,n=cohort_rank_loss(lg,mu,sc,y,valid,[10]*3,[1]*3,["a","b","c"],return_tensor_count=tensor_count,_probs=p)
        assert int(n)==1
        g=torch.autograd.grad(loss,(lg,mu,sc))
        assert all(torch.isfinite(x).all() and (x[2]==0).all() for x in g)
        return loss,g
    a,ga=run(False);b,gb=run(True)
    assert torch.equal(a,b)
    for x,y in zip(ga,gb):assert torch.equal(x,y)

def test_rank_tied_or_invalid_all_pairs_zero_without_nan():
    lg=torch.tensor([[[0.,-torch.inf]],[[0.,-torch.inf]]],requires_grad=True)
    mu=torch.tensor([[[0.,0.]],[[float("nan"),float("nan")]]],requires_grad=True)
    sc=torch.ones((2,1),requires_grad=True);y=torch.zeros(2,1);v=torch.tensor([[True],[False]])
    for t in (False,True):
        loss,n=cohort_rank_loss(lg,mu,sc,y,v,[1,1],[1,1],["a","b"],return_tensor_count=t)
        assert int(n)==0 and float(loss)==0.
        assert all(torch.isfinite(x).all() and (x==0.).all() for x in torch.autograd.grad(loss,(lg,mu,sc),retain_graph=True))
