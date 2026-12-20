"""Pilot-panel reuse must preserve every mapped-CRPS diagnostic bit."""
import numpy as np
import pytest

from rmf import _pit_crps as core
from rmf.calibration import CalibratedMixture


def test_panel_matching_requires_row_both_edges_and_outcome_side():
    row = np.array([0, 0, 1, 1])
    start = np.array([-1., 0., -1., 0.])
    end = np.array([0., 1., 0., 1.])
    previous = (row, start, end, np.array([True, False, True, False]))
    new_row = np.array([0, 0, 0, 1, 1, 2])
    new_start = np.array([-1., -1., 0., -1., 0., 0.])
    new_end = np.array([0., .5, 1., 0., 1., 1.])
    # Row 1 changed its outcome side; identical coordinates cannot be reused.
    got, old = core._matching_panels(previous, new_row, new_start, new_end, np.array([0., -2., 0.]))
    np.testing.assert_array_equal(got, [0, 2, 4])
    np.testing.assert_array_equal(old, [0, 1, 3])


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_reused_panels_match_uncached_score_and_all_bounds(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    n, k = 7, 3
    knots = np.linspace(0., 1., 41)
    maps = knots + rng.uniform(-.4, .4, (n, 1)) * knots * (1. - knots)
    maps[0] = knots
    members = [CalibratedMixture(rng.dirichlet(np.ones(k), n), rng.normal(0., .4, (n, k)),
                               np.exp(rng.normal(-.1, .3, (n, k))), knots, maps),
               CalibratedMixture(np.ones((n, 1)), rng.normal(0., .3, (n, 1)), np.ones((n, 1)))]
    y = rng.normal(size=n)
    cached = core.mapped_crps(members, (.625, .375), y)
    revise = core._evaluate_revised

    def without_reuse(*args, **kwargs):
        return revise(*args, **{**kwargs, "previous": None})

    monkeypatch.setattr(core, "_evaluate_revised", without_reuse)
    reference = core.mapped_crps(members, (.625, .375), y)
    for actual, expected in zip(cached, reference, strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert (cached[1] + cached[2] <= cached[3]).all()


def test_unchanged_panels_skip_gaussian_work_without_changing_work_limits(monkeypatch):
    knots = np.linspace(0., 1., 41)
    mix = CalibratedMixture([[.6, .4]], [[-.2, .3]], [[.8, 1.1]], knots,
                            [knots + .2 * knots * (1. - knots)])
    calls = []
    full, revise = core._evaluate_blocked, core._evaluate_revised

    def record(members, row, *args):
        calls.append(len(row))
        return full(members, row, *args)

    monkeypatch.setattr(core, "_evaluate_blocked", record)
    cached = core.mapped_crps((mix,), (1.,), np.array([.15]))
    reused_work = sum(calls)
    calls.clear()
    monkeypatch.setattr(core, "_evaluate_revised", lambda *a, **kw: revise(*a, **{**kw, "previous": None}))
    reference = core.mapped_crps((mix,), (1.,), np.array([.15]))
    assert reused_work < sum(calls)
    for actual, expected in zip(cached, reference, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_reuse_remains_row_order_and_chunk_independent():
    knots = np.linspace(0., 1., 41)
    maps = np.array([knots, knots + .3 * knots * (1. - knots), knots - .2 * knots * (1. - knots)])
    law = CalibratedMixture([[1.]] * 3, [[-.2], [0.], [.3]], [[.5], [1.], [.7]], knots, maps)
    truth = np.array([-.1, .2, 3.])
    expected = core.mapped_crps((law,), (1.,), truth)
    for order, cells in (([2, 0, 1], 8192), ([1], 16384), ([0, 2], 32768)):
        sub = law.take(order)
        sub.chunk_cells = cells
        actual = core.mapped_crps((sub,), (1.,), truth[order])
        for got, reference in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(got, reference[order])
