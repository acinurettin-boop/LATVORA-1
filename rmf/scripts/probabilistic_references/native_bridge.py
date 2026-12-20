"""Adapt a research Gaussian mixture to the paired scorer's native plain law."""
from rmf.calibration import CalibratedMixture
from rmf.forecast_distribution import PITPool

from .laws import GaussianMixture


def as_native_plain_pool(law: GaussianMixture) -> PITPool:
    """Copy one Gaussian law in physical log-return units, with no PIT map.

    Call this for each seed's issue law. The paired scorer unions those pools
    before computing any proper score.
    """
    if type(law) is not GaussianMixture:
        raise TypeError("the native plain bridge requires an exact research GaussianMixture")
    member = CalibratedMixture(law.weights[None, :].copy(), law.loc[None, :].copy(), law.scale[None, :].copy())
    return PITPool([member])
