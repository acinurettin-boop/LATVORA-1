"""Keep the native pooled quantile fast path bit-exact and call-local."""

import sys

import numpy as np
import pytest

from rmf import dist, forecast_distribution as pools
from rmf.calibration import CalibratedMixture
from test_native_pit_crps import _mixture


LEVELS = np.array([[0.1, 0.5, 0.9]])


def _pool(mapped=True):
    weights, loc, scale = [0.25, 0.75], [-0.02, 0.035], [0.006, 0.012]
    first = (_mixture(weights, loc, scale) if mapped
             else CalibratedMixture([weights], [loc], [scale]))
    second = CalibratedMixture([[1.0]], [[0.01]], [[0.02]])
    return pools.PITPool([first, second], [0.25, 0.75])


def _quantiles(pool):
    normalizer = dist._np_softmax.__code__
    calls = 0

    def count(frame, event, value):
        nonlocal calls
        if event == "call" and frame.f_code is normalizer:
            calls += 1

    previous = sys.getprofile()
    sys.setprofile(count)
    try:
        result = pool.quantiles_rows(LEVELS)
    finally:
        sys.setprofile(previous)
    return result.tobytes(order="C"), calls


def _native_reference(pool, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(pools, "_quantile_pool_cdf", lambda *_: None)
        return _quantiles(pool)


@pytest.mark.parametrize("mapped", [False, True])
def test_quantile_local_weights_preserve_bits_and_reuse_normalization(mapped, monkeypatch):
    pool = _pool(mapped)
    old_bits, old_calls = _native_reference(pool, monkeypatch)
    bits, calls = _quantiles(pool)
    assert bits == old_bits
    assert calls == len(pool.members) < old_calls


def test_quantile_local_weights_observe_mutations_between_calls(monkeypatch):
    pool = _pool()
    before, _ = _quantiles(pool)
    pool.members[0].weights[:] = (1.0, 0.0)
    pool.weights = (0.75, 0.25)
    wanted, _ = _native_reference(pool, monkeypatch)
    actual, calls = _quantiles(pool)
    assert before != actual == wanted
    assert calls == len(pool.members)


@pytest.mark.parametrize("name", ["gmm_cdf_np", "gmm_prob_above_np"])
def test_quantile_local_weights_honor_existing_four_argument_probability_overrides(name, monkeypatch):
    pool = _pool()
    reference, _ = _quantiles(pool)
    threshold = np.array([0.])
    probability = pool.prob_above(threshold)
    original = getattr(dist, name)
    seen = []

    def hook(logits, loc, scale, point):
        seen.append(point)
        return original(logits, loc, scale, point)

    monkeypatch.setattr(dist, name, hook)
    assert _quantiles(pool)[0] == reference
    np.testing.assert_array_equal(pool.prob_above(threshold), probability)
    assert seen


@pytest.mark.parametrize("class_and_method", [(pools.PITPool, "cdf"), (CalibratedMixture, "_tri")])
def test_quantile_local_weights_preserve_method_descriptor_dispatch(class_and_method, monkeypatch):
    pool = _pool()
    wanted = _native_reference(pool, monkeypatch)
    cls, method = class_and_method
    original = cls.__dict__[method]
    object_calls = []

    class Descriptor:
        def __get__(self, instance, owner):
            assert instance is not None, "quantile guard accessed a class descriptor"
            object_calls.append(instance)
            return original.__get__(instance, owner)

    monkeypatch.setattr(cls, method, Descriptor())
    assert _quantiles(pool) == wanted
    assert object_calls


@pytest.mark.parametrize("name", ["erfc", "logsumexp"])
def test_quantile_local_weights_preserve_scipy_hook_mutation(name, monkeypatch):
    clean, _ = _quantiles(_pool())
    original = getattr(dist._sp, name)

    def with_hook(force_native):
        pool = _pool()
        hook_calls = 0

        def mutate(*args, **kwargs):
            nonlocal hook_calls
            if hook_calls == 0:
                pool.members[0].weights[:] = (1.0, 0.0)
            hook_calls += 1
            return original(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(dist._sp, name, mutate)
            if force_native:
                patch.setattr(pools, "_quantile_pool_cdf", lambda *_: None)
            bits, normalization_calls = _quantiles(pool)
        return bits, normalization_calls, hook_calls

    actual = with_hook(False)
    assert actual == with_hook(True)
    assert actual[0] != clean and actual[1] > 2 and actual[2] > 1


def test_quantile_local_weights_observe_log_softmax_recovery_override(monkeypatch):
    original = dist._sp.log_softmax

    def measure(force_dispatch):
        pool = _pool()
        pool.members[0].weights[:] = 1e308
        seen = []

        def mutate(*args, **kwargs):
            seen.append(True)
            pool.members[0].weights[:] = (1., 0.)
            return original(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(dist._sp, "log_softmax", mutate)
            if force_dispatch:
                patch.setattr(pools, "_quantile_pool_cdf", lambda *_: None)
            result = _quantiles(pool)
        assert seen
        return result

    assert measure(False) == measure(True)


def test_quantile_local_weights_do_not_prepare_when_bracket_cannot_move(monkeypatch):
    member = CalibratedMixture([[1.0]], [[1.0]], [[2.0 ** -500]])
    pool = pools.PITPool([member])

    def prepare(*_):
        pytest.fail("a rounded point bracket prepared a CDF")

    monkeypatch.setattr(pools, "_quantile_pool_cdf", prepare)
    result, calls = _quantiles(pool)
    assert result == np.ones_like(LEVELS).tobytes(order="C")
    assert calls == 0
