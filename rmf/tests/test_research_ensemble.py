"""Research GMM ensemble is a proper convex mixture, not weighted parameters."""
import numpy as np
import pytest
from scipy.special import logsumexp, softmax

from rmf import dist
from rmf.research_ensemble import blend_gaussian_mixtures


def _sample():
    a=(np.array([[1.,2.],[3.,1.]]),
       np.array([[0.,0.5],[-0.4,0.]]),
       np.array([[0.8,1.2],[1.3,0.7]]))
    b=(np.array([[0.,0.,0.],[2.,0.,-1.]]),
       np.array([[0.,-0.2,0.3],[0.1,-0.1,0.]]),
       np.array([[1.,1.1,0.8],[1.3,1.,0.8]]))
    return a,b


def test_convex_combination_has_correct_cdf_up_probabilities_and_weights():
    a,b=_sample()
    w=0.35
    logits,mu,sigma=blend_gaussian_mixtures(a,b,har_weight=w)
    assert logits.shape==(2,5)
    np.testing.assert_allclose(softmax(logits,axis=-1).sum(axis=-1),np.ones(2),atol=1e-14)
    y=np.array([0.2,-0.25])
    ca=dist.gmm_cdf_np(*a,y)
    cb=dist.gmm_cdf_np(*b,y)
    expected=(1-w)*ca+w*cb
    np.testing.assert_allclose(dist.gmm_cdf_np(logits,mu,sigma,y),expected,atol=1e-14)
    # Also check signed P(up) uses the CDF at 0, not variance proxy.
    zeros=np.zeros_like(y)
    p=1-dist.gmm_cdf_np(logits,mu,sigma,zeros)
    np.testing.assert_allclose(p,(1-w)*(1-dist.gmm_cdf_np(*a,zeros))
                                  +w*(1-dist.gmm_cdf_np(*b,zeros)),atol=1e-14)


def test_endpoints_preserve_exact_original_mixture_no_new_components():
    a,b=_sample()
    for inp,weight in ((a,0.),(b,1.)):
        got=blend_gaussian_mixtures(a,b,har_weight=weight)
        for x,y in zip(got,inp):
            np.testing.assert_array_equal(x,y)
        assert got[0].shape==inp[0].shape


def test_same_distribution_remains_same_after_duplicating_components():
    a,_=_sample()
    c=blend_gaussian_mixtures(a,a,har_weight=0.5)
    for y in (np.array([0.2,-0.3]),np.array([1.,-1.])):
        np.testing.assert_allclose(dist.gmm_crps_np(*c,y),
                                   dist.gmm_crps_np(*a,y),rtol=1e-12,atol=1e-12)


def test_reference_logit_offset_does_not_affect_research_combination():
    a,b=_sample()
    a2=(a[0]+19.0,a[1],a[2])
    b2=(b[0]-13.0,b[1],b[2])
    lhs=blend_gaussian_mixtures(a,b)
    rhs=blend_gaussian_mixtures(a2,b2)
    for x,y in zip(lhs,rhs):
        np.testing.assert_allclose(x,y,rtol=0,atol=1e-14)


def test_invalid_weight_shapes_sigma_and_nan_are_rejected():
    a,b=_sample()
    for w in (-0.01,1.01,np.inf,np.nan):
        with pytest.raises(ValueError,match="har_weight"):
            blend_gaussian_mixtures(a,b,har_weight=w)
    with pytest.raises(ValueError,match="same batch"):
        blend_gaussian_mixtures(a,tuple(x[:1] for x in b))
    broken=(a[0],a[1],np.zeros_like(a[2]))
    with pytest.raises(ValueError,match="positive"):
        blend_gaussian_mixtures(broken,b)
    with pytest.raises(ValueError,match="shapes"):
        blend_gaussian_mixtures((a[0],a[1][:,:1],a[2]),b)


def test_unequal_component_counts_allowed_and_finite_crps():
    a,b=_sample()
    m=blend_gaussian_mixtures(a,b,har_weight=0.5)
    crps=dist.gmm_crps_np(*m,np.array([0.2,-0.3]))
    assert np.isfinite(crps).all()
    assert (crps>0).all()


def test_fixed_zero_mean_har_cannot_change_expected_log_return_ranks():
    """This ensemble reduces risk-score error, not directional investment skill."""
    a,b=_sample()
    b=(b[0],np.zeros_like(b[1]),b[2])
    lg,mu,sg=blend_gaussian_mixtures(a,b,har_weight=0.5)
    initial=(softmax(a[0],axis=-1)*a[1]).sum(-1)
    final=(softmax(lg,axis=-1)*mu).sum(-1)
    np.testing.assert_allclose(final,0.5*initial,atol=1e-14)
    np.testing.assert_array_equal(np.argsort(final),np.argsort(initial))
