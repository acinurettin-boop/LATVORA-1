"""Invalid probability mass must never turn into structural absence."""
import numpy as np
import pytest
from rmf import dist as D, calibration as C

@pytest.mark.parametrize("weights", [[1.,np.nan],[1.,-0.1],[1.,np.inf],[0.,0.],[[.5,.5],[0.,0.]]])
def test_invalid_probability_mass_rejected(weights):
    with pytest.raises(ValueError,match="weight"):
        D._np_log_weights(weights)

@pytest.mark.parametrize("bad", [np.nan,-.1,np.inf])
def test_calibration_does_not_silently_drop_invalid_components(bad):
    with pytest.raises(ValueError,match="weight"):
        C.mixture_logpdf([[1.,bad]],[[0.,5.]],[[1.,1.]],[0.])

def test_zero_and_positive_mass_preserved():
    w=np.array([[0.,1.,1e-300],[2.,0.,3.]])
    lg=D._np_log_weights(w)
    assert np.array_equal(np.isneginf(lg),w==0.)
    np.testing.assert_array_equal(lg[w>0.],np.log(w[w>0.]))
    assert D._np_log_weights(np.empty((0,3))).shape==(0,3)
