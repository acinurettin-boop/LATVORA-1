"""A constant positive integrand still carries float64 summation uncertainty."""
import numpy as np
from scipy.special import log_ndtr

from rmf import _mapped_moments as M


def test_gk21_error_estimate_includes_quadpack_roundoff_floor():
    # At this scale all chart values round to x=1. The two rules agree exactly;
    # their difference alone must not imply a zero integration error estimate.
    lo, hi = np.array([[-1.]]), np.array([[1.]])
    lp = M._log_p_array(lo, hi)
    ok, _, integral, error = M._gk21_panel_exp_var(
        lo, hi, lp, log_ndtr(lo), log_ndtr(-hi), np.array([[1.]]),
        np.array([[1e-30]]), 0., M._GK21_LOG_U, M._GK21_LOG_1MU, 1.)
    assert ok.all()
    assert integral[0] > 0
    assert error[0] >= 50 * np.finfo(float).eps * integral[0]
