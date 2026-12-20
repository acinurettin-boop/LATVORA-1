"""A finite bisection budget must not move reported quantiles into the broad component."""
import numpy as np
import pytest
import torch
from scipy.special import ndtr, ndtri

from rmf import dist
from rmf.api import Query, _pit_pool_numbers, numbers_rows
from rmf.calibration import CalibratedMixture
from rmf.forecast_distribution import PITPool


@pytest.mark.parametrize("width", [1e-40, 1e-100, 1e-275])
def test_mixture_quantiles_converge_across_widths(width):
    weights = np.array([[.9, .1]])
    loc = np.zeros((1, 2))
    scale = np.array([[width, .01]])
    levels = np.array([.1, .9])
    # The broad component has CDF 0.5 to float64 precision at both quantiles.
    expected = width * ndtri((levels - .05) / .9)
    args = np.log(weights), loc, scale
    numpy_q = dist.gmm_quantile_np(*args, levels)[0]
    torch_q = dist.gmm_quantile(*(torch.from_numpy(arg) for arg in args), levels)[0].numpy()
    pool = PITPool([CalibratedMixture(weights, loc, scale)])
    pooled_q = pool.quantiles_rows(levels[None, :])[0]
    summary = _pit_pool_numbers(pool, [Query(0, 1, confidence=.8)])[0]
    interval = summary["interval"]
    api_q = np.log1p(np.array([interval["lower_bps"], interval["upper_bps"]]) / 1e4)
    batch = numbers_rows(*args, [.8])
    batch_q = [batch["q_lo"][0], batch["q_hi"][0]]
    for q in (numpy_q, torch_q, pooled_q, api_q, np.asarray(batch_q)):
        np.testing.assert_allclose(q, expected, atol=0, rtol=1e-12)
        np.testing.assert_allclose(.9 * ndtr(q / width) + .1 * ndtr(q / .01),
                                   levels, atol=1e-14, rtol=0)


def test_mapped_pool_refines_survival_alongside_an_ordinary_row():
    weights = np.array([[.9, .1], [.6, .4]])
    loc = np.array([[0., 0.], [-.01, .02]])
    scales = np.array([[1e-140, .01], [.01, .03]])
    member = CalibratedMixture(weights, loc, scales, [0., .5, 1.],
                               [[0., .4, 1.], [0., .5, 1.]])
    pool = PITPool([member])
    levels = np.array([[.1, .2], [.3, .4]])
    q = pool._quantiles_rows(levels, survival=True)
    np.testing.assert_allclose(pool.prob_above(q), levels, atol=2e-14, rtol=0)
    ordinary = pool.take([1])._quantiles_rows(levels[1:], survival=True)
    np.testing.assert_array_equal(q[1:], ordinary)


def test_pit_moments_resolve_when_a_wide_component_carries_the_knot_density():
    # Components 10x apart under a 41-knot PIT map: at the outer knots the comparator's unresolved band is wider than
    # the narrowest component's probe, which used to refuse the whole API request.
    u = np.linspace(0., 1., 41)
    g = u + .02 * np.sin(2 * np.pi * u) / (2 * np.pi)
    loc = np.array([[-3., -1., 1., 3., -3., -1., 1., 3.]]) * 1e-3
    member = CalibratedMixture(np.full((1, 8), 1 / 8), loc, np.array([[.01] * 4 + [.1] * 4]), u, g[None, :])
    pool = PITPool([member])
    summary = _pit_pool_numbers(pool, [Query(0, 1, confidence=.8)])[0]
    r = np.expm1(pool.quantiles_rows(((np.arange(20000) + .5) / 20000)[None, :])[0])
    sd = r.std()
    assert abs(summary["expected_return_bps"] / 1e4 - r.mean()) < 1e-3 * sd
    assert abs(summary["return_std_bps"] / 1e4 / sd - 1.) < 2e-3
