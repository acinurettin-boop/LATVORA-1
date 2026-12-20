"""Regression coverage of sibling probability paths over all native query grids."""
import numpy as np
import pytest
from scipy.special import softmax
from rmf import api, dist as D
from rmf.bundle import BundleError, _mix
from rmf.calibration import CalibratedMixture
from rmf.forecast_distribution import PITPool
from rmf.research_ensemble import blend_gaussian_mixtures

# Native Full Hybrid forecast query cells, with both delays.
GRID = [(60, (1,5,15,60)), (300,(1,3,12,72)), (900,(1,4,24,96)),
        (3600,(1,6,24)), (86400,(1,5,21))]

@pytest.mark.parametrize("seconds,horizons", GRID)
def test_all_query_grids_preserve_mixture_probabilities(seconds,horizons):
    shape=(3,2*len(horizons))
    a=(np.broadcast_to([0.,-2.],shape+(2,)).copy(),
       np.broadcast_to([-.5,.4],shape+(2,)).copy(),np.ones(shape+(2,)))
    b=(np.broadcast_to([0.,-4.,-8.],shape+(3,)).copy(),
       np.broadcast_to([1.,-1.,2.],shape+(3,)).copy(),np.full(shape+(3,),.5))
    # At 2**56 only multiples of 16 are representable in both directions;
    # use equal logits for that extreme witness, and unequal at 2**40.
    aa=(np.full_like(a[0],2.**56),a[1],a[2]);bb=(np.full_like(b[0],-2.**56),b[1],b[2])
    a0=(np.zeros_like(a[0]),a[1],a[2]);b0=(np.zeros_like(b[0]),b[1],b[2])
    for left,right,base1,base2 in ((aa,bb,a0,b0),((a[0]+2.**40,*a[1:]),(b[0]-2.**40,*b[1:]),a,b)):
        mix=blend_gaussian_mixtures(left,right,har_weight=.35)
        np.testing.assert_allclose(softmax(mix[0],axis=-1)[...,:2].sum(-1),.65,rtol=0,atol=3e-15)
        y=np.linspace(-2.,2.,np.prod(shape)).reshape(shape)
        np.testing.assert_allclose(D.gmm_cdf_np(*mix,y),.65*D.gmm_cdf_np(*base1,y)+.35*D.gmm_cdf_np(*base2,y),atol=3e-15,rtol=0)
    lg=np.zeros((np.prod(shape),2));mu=np.zeros_like(lg);sg=np.ones_like(lg)
    p=np.full((len(lg),3),.5);p[-1,1]=np.nan
    with pytest.raises(ValueError,match="quantile levels"):
        api.quantile_rows(lg,mu,sg,p)
    p[-1,1]=.75
    np.testing.assert_array_equal(api.quantile_rows(lg,mu,sg,p),
        np.stack([D.gmm_quantile_np(lg[i],mu[i],sg[i],p[i]) for i in range(len(lg))]))


def test_batched_analytic_medians_match_scalar_on_separated_equal_weights():
    lw = np.array([[0., -1.], [0., 0.], [0., -1.]])
    loc = np.array([[.003, .003], [-100., 100.], [-.7, .9]])
    scale = np.array([[.02, .03], [3., 1.], [.4, .8]])
    levels = np.array([[.25, .5, .75], [.5, .25, .75], [.25, .75, .5]])
    batch = api.quantile_rows(lw, loc, scale, levels)
    scalar = np.stack([D.gmm_quantile_np(*args) for args in zip(lw, loc, scale, levels, strict=True)])
    np.testing.assert_array_equal(batch, scalar)
    assert batch[0, 1] == .003
    assert batch[1, 0] == 50.

def test_pool_does_not_silently_create_zero_weight_members():
    m=CalibratedMixture([[1.]],[[0.]],[[1.]])
    with pytest.raises(ValueError,match="representable"):
        PITPool([m,m],[np.nextafter(0.,1.),np.finfo(float).max])

def test_pool_normalizes_large_finite_members():
    a=CalibratedMixture([[1.]],[[0.]],[[1.]])
    b=CalibratedMixture([[1.]],[[1.]],[[1.]])
    got=PITPool([a,b],[1.e308,1.e308])
    assert got.weights==(.5,.5)
    np.testing.assert_array_equal(got.cdf(np.array([.25])),PITPool([a,b]).cdf(np.array([.25])))


def test_pool_crps_uses_the_same_normalized_members_as_the_cdf():
    loc, widths = [[-.5, 1.], [0., 2.]], [[.8, 1.5], [1.1, .9]]
    large = CalibratedMixture([[1e308, 1e308], [1., 3.]], loc, widths)
    normalized = CalibratedMixture([[.5, .5], [.25, .75]], loc, widths)
    other = CalibratedMixture([[1.], [1.]], [[0.], [.5]], [[1.], [1.]])
    reference, actual = PITPool([normalized, other]), PITPool([large, other])
    y = np.array([.2, -.3])
    np.testing.assert_allclose(actual.cdf(y), reference.cdf(y), rtol=0., atol=1e-15)
    np.testing.assert_allclose(actual.nll(y), reference.nll(y), rtol=0., atol=1e-15)
    np.testing.assert_allclose(actual.crps(y), reference.crps(y), rtol=0., atol=1e-15)


@pytest.mark.parametrize("bad",[
    ([np.inf,1.],[0.,0.],[1.,1.]),
    ([1.,1.],[np.nan,0.],[1.,1.]),
    ([1.,1.],[0.,0.],[np.inf,1.]),
    ([1.,1.],[0.,0.],[np.nan,1.]),
])
def test_bundle_rejects_invalid_mixture(bad):
    with pytest.raises(BundleError,match="mixture"):
        _mix(bad)

def test_bundle_overflowing_weight_total():
    w,_,_=_mix(([1e308,1e308],[0.,1.],[1.,1.]))
    np.testing.assert_array_equal(w,[.5,.5])

@pytest.mark.parametrize(("center", "sigma"), [(1.6e308, 1e306), (0., 1e308)])
def test_quantile_bisection_keeps_representable_extreme_quantiles(center, sigma):
    from scipy.special import ndtri
    import torch

    logits = np.array([[0.]])
    mu = np.array([[center]])
    widths = np.array([[sigma]])
    p = np.array([.25, .5, .75])
    expected = center + sigma * ndtri(p)
    for got in (D.gmm_quantile_np(logits, mu, widths, p)[0],
                D.gmm_quantile(*[torch.from_numpy(a) for a in (logits, mu, widths)], p)[0].numpy(),
                api.quantile_rows(logits, mu, widths, p[None])[0],
                PITPool([CalibratedMixture([[1.]], mu, widths)]).quantiles_rows(p[None])[0]):
        np.testing.assert_allclose(got, expected, rtol=2e-15, atol=sigma*2e-15)


def test_zero_weight_component_cannot_poison_quantile_search():
    import torch

    logits, loc, width = (np.array(a) for a in ([[0., -np.inf]], [[0., np.nan]], [[1., 0.]]))
    p = np.array([[.25, .75]])
    expected = api.quantile_rows(logits[:, :1], loc[:, :1], width[:, :1], p)
    got = (D.gmm_quantile_np(logits, loc, width, p[0]),
           D.gmm_quantile(*[torch.from_numpy(a) for a in (logits, loc, width)], p[0]).numpy(),
           api.quantile_rows(logits, loc, width, p))
    for value in got:
        np.testing.assert_allclose(value, expected, atol=2e-14, rtol=0.)
