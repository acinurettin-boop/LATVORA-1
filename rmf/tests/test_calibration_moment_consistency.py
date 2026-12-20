import numpy as np
import pytest
from rmf import calibration as C


@pytest.mark.parametrize("seconds", [60, 300, 900, 3600, 86400])
def test_calibrated_center_and_logstd_are_invariant_to_weight_units(seconds):
    w = np.array([[.25, .75], [.6, .4]])
    mu = np.array([[-2., 6.], [2., -3.]])
    sg = np.array([[.4, 1.], [3., 2.]])
    center = (w * mu).sum(-1, keepdims=True)
    std = np.sqrt((w * ((mu-center)**2 + sg**2)).sum(-1))
    for factors in ([1.,1.], [1.e-200,1.e200]):
        ww = w * np.array(factors)[:, None]
        np.testing.assert_allclose(C._mixture_center(ww,mu),center,rtol=2e-13,atol=1e-13)
        np.testing.assert_allclose(C.mixture_log_std(ww,mu,sg),np.log(std),rtol=2e-13,atol=1e-13)


def test_calibration_logstd_retains_extreme_positive_widths_and_ignores_absent_components():
    w=np.array([[1.,0.], [1.,0.]])
    mu=np.array([[0.,1.e300],[1.e300,-1.e300]])
    sg=np.array([[1.e-200,1.e300],[1.e200,1.e-200]])
    np.testing.assert_allclose(C.mixture_log_std(w,mu,sg),np.log([1.e-200,1.e200]),rtol=1e-14)
    np.testing.assert_array_equal(C._mixture_center(w,mu).ravel(),[0.,1.e300])
