import numpy as np
import pytest
from rmf import dist as D
from rmf.reference_shape import WIDTHS, blend_reference
from rmf.conditional_reference import fit_regimes, blend_conditional, fit_conditional_weights

def test_structural_zero_reference_component_allowed():
    neural=(np.zeros((2,1)),np.zeros((2,1)),np.ones((2,1)))
    result=blend_reference(neural,(np.array([1.,0.]),np.array([1.,2.])),.25)
    np.testing.assert_allclose(D._np_softmax(result[0]),np.broadcast_to([.75,.25,0.],(2,3)))
    np.testing.assert_allclose(D.gmm_crps_np(*result,np.array([.2,-.7])),D.gmm_crps_np(*neural,np.array([.2,-.7])))
    with pytest.raises(ValueError):
        blend_reference(neural,(np.zeros(2),np.ones(2)),.25)

@pytest.mark.parametrize("regime", [[0,1,3], [0,1,-1], [0.,1.,2.], [0,1], [[0],[1],[2]]])
def test_fit_rejects_invalid_regime(regime):
    with pytest.raises(ValueError):
        fit_regimes(np.array([.1,.2,.3]),np.array(regime),np.ones(3))

def test_fit_accepts_list():
    weights=fit_regimes([.1,.2,.3],[0,1,2],[1.,1.,1.])
    np.testing.assert_allclose(weights.sum(axis=1),1.)

@pytest.mark.parametrize("regime", [np.array([0.,1.]),np.array([False,True])])
def test_blend_rejects_noninteger_regime(regime):
    neural=(np.zeros((2,1)),np.zeros((2,1)),np.ones((2,1)))
    w=np.full((3,len(WIDTHS)),1./len(WIDTHS))
    with pytest.raises(ValueError):
        blend_conditional(neural,w,regime,np.ones(2),.25)

@pytest.mark.parametrize("count",[np.nan,np.inf,-1.])
def test_reject_invalid_prior_count(count):
    with pytest.raises(ValueError,match="prior"):
        fit_conditional_weights([.1,.2],[1.,1.],prior_count=count)
