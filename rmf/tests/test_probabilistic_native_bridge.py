"""Synthetic parity for the native Gaussian research-law bridge."""
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import logsumexp
from scipy.stats import norm

from rmf.calibration import CalibratedMixture
from rmf.forecast_distribution import PITPool

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from probabilistic_references.laws import GaussianMixture, StudentTMixture  # noqa: E402
from probabilistic_references.native_bridge import as_native_plain_pool  # noqa: E402




def test_bridge_keeps_tiny_positive_remote_tail_and_copies_parameters():
    source = GaussianMixture([1., 2. ** -75], [0., .5], [.005, .01])
    pool = as_native_plain_pool(source)
    y = np.array([.51])
    tail = float(source.sf(y[0]))
    assert tail > 0. and 1. - float(source.cdf(y[0])) == 0.
    assert pool.prob_above(y)[0] == pytest.approx(tail, rel=2e-14, abs=0.)

    member, = pool.members
    before = tuple(getattr(member, name).tobytes() for name in ("weights", "loc", "scale"))
    for name in ("weights", "loc", "scale"):
        assert not np.shares_memory(getattr(member, name), getattr(source, name))
    source.loc = np.zeros_like(source.loc)
    assert tuple(getattr(member, name).tobytes() for name in ("weights", "loc", "scale")) == before




class _DerivedGaussian(GaussianMixture):
    pass


class _ForeignLaw:
    def cdf(self, y):
        return norm.cdf(y)

    def sf(self, y):
        return norm.sf(y)

    def logpdf(self, y):
        return norm.logpdf(y)

    def crps(self, y):
        return 0.1


@pytest.mark.parametrize("factory", [
    lambda: _DerivedGaussian([1.], [0.], [1.]),
    lambda: StudentTMixture([1.], [0.], [1.], [5.]),
    lambda: PITPool([CalibratedMixture([[1.]], [[0.]], [[1.]], [0., .5, 1.], [[0., .3, 1.]])]),
    _ForeignLaw,
])
def test_bridge_refuses_other_law_types(factory):
    with pytest.raises(TypeError, match="requires an exact research GaussianMixture"):
        as_native_plain_pool(factory())
