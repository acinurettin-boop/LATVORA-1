"""CPU regressions for calibration selection and numerical changes in 1.6.1."""

import json
import math
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from rmf import _mapped_moments as moments
from rmf import _pit_crps as pit_crps
from rmf import calibration as cal


def _fit_shape(shape):
    asof = np.arange(60, dtype=np.int64)
    weights = np.ones((asof.size, 1))
    return cal.fit_conformal_quantile(
        weights, np.zeros_like(weights), weights, np.linspace(-2, 2, asof.size),
        asof * 0, asof * 0 + 1, asof, [(0, 1)], base="raw", n_knots=3, n_blocks=2,
        fit_fraction=0.5, min_rows=10, levels=(0.5, 0.8), conformal_shape=shape,
    )["knots"][0]


def _candidate_scores(monkeypatch, coverages, *, unresolved=(), broken_baseline=False):
    # Distinct valid maps identify the candidates while synthetic scores isolate the gate.
    def pit_map(middle, grid):
        expected = np.array([0.0, 0.5, 1.0])
        if grid is not None:
            np.testing.assert_array_equal(grid, expected)
        return expected, np.array([0.0, middle, 1.0])

    def crps(mix, y):
        if not mix.has_recal:
            if broken_baseline:
                raise pit_crps.PITCRPSNumericalError("unresolved baseline")
            return np.ones_like(y)
        if mix.recal_g[0, 1] in unresolved:
            raise pit_crps.PITCRPSNumericalError("unresolved candidate")
        return np.full_like(y, 0.75)

    coverage = iter(coverages)
    monkeypatch.setattr(cal, "coverage_of_pit", lambda *_: np.asarray(next(coverage)))
    monkeypatch.setattr(cal, "pit_ecdf_map", lambda *_, _uk=None: pit_map(0.25, _uk))
    monkeypatch.setattr(cal, "pit_probit_map",
                        lambda *_, symmetric, _uk=None: pit_map(0.375 if symmetric else 0.625, _uk))
    monkeypatch.setattr(cal, "_holdout_pit_nll", lambda *_: (1.0, 0.9, -0.1))
    monkeypatch.setattr(cal.CalibratedMixture, "crps", crps)
    monkeypatch.setattr(cal.CalibratedMixture, "brier_up", lambda _, y: np.full_like(y, 0.25))


def test_auto_and_explicit_ecdf_both_guard_every_coverage_level(monkeypatch):
    base, ecdf, sym, probit = (0.20, 0.80), (0.50, 0.70), (0.35, 0.80), (0.25, 0.80)
    _candidate_scores(monkeypatch, (base, ecdf, sym, probit))
    auto = _fit_shape("auto")
    assert auto["accepted"] and auto["pit_shape"] == "smooth_probit_sym"
    assert auto["pit_candidate_fallbacks"] == {"full": "check_slice_level_coverage_regression"}

    _candidate_scores(monkeypatch, (base, ecdf))
    explicit = _fit_shape("ecdf")
    assert not explicit["accepted"] and explicit["pit_shape"] == "identity"
    assert explicit["fallback"] == "check_slice_level_coverage_regression"
    assert "pit_candidate_fallbacks" not in explicit


def test_auto_can_select_ecdf_when_every_coverage_level_holds(monkeypatch):
    _candidate_scores(monkeypatch, ((0.20, 0.80), (0.50, 0.80), (0.35, 0.80), (0.25, 0.80)))
    knot = _fit_shape("auto")
    assert knot["accepted"] and knot["pit_shape"] == "full"
    assert "pit_candidate_fallbacks" not in knot


@pytest.mark.parametrize("unresolved", [(0.25,), (0.25, 0.375, 0.625)])
def test_auto_audits_crps_refusals_and_keeps_other_candidates(monkeypatch, unresolved):
    _candidate_scores(monkeypatch, ((0.20, 0.80), (0.50, 0.80), (0.35, 0.80), (0.25, 0.80)),
                      unresolved=unresolved)
    knot = _fit_shape("auto")
    reasons = knot["pit_candidate_fallbacks"]
    assert reasons["full"] == "check_slice_crps_unresolved"
    if len(unresolved) == 1:
        assert knot["accepted"] and knot["pit_shape"] == "smooth_probit_sym"
    else:
        assert set(reasons) == {"full", "smooth_probit_sym", "smooth_probit"}
        assert not knot["accepted"] and knot["fallback"] == "check_slice_crps_unresolved"
        assert knot["pit_g"] == knot["pit_u"]
        assert knot["holdout_crps_before"] == 1.0 and knot["holdout_crps_after"] is None
    json.dumps(knot, allow_nan=False)


def test_auto_keeps_common_baseline_refusal_typed(monkeypatch):
    _candidate_scores(monkeypatch, ((0.20, 0.80), (0.50, 0.80)), broken_baseline=True)
    with pytest.raises(pit_crps.PITCRPSNumericalError, match="unresolved baseline"):
        _fit_shape("auto")


@pytest.mark.parametrize("failure_type", ["OSError", "RuntimeError"])
def test_directml_native_import_failure_does_not_block_other_devices(failure_type):
    script = textwrap.dedent("""
        import builtins
        import importlib.abc
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        sys.path.insert(0, sys.argv[1])
        load_error = getattr(builtins, sys.argv[2])("optional DirectML native load failed")

        class BrokenDirectML(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "torch_directml":
                    raise load_error

        sys.meta_path.insert(0, BrokenDirectML())
        from rmf import device

        assert device.resolve_device("cpu").type == "cpu"
        with patch.object(device.torch.cuda, "is_available", return_value=True), \\
                patch.object(device.torch.cuda, "current_device", return_value=0), \\
                patch.object(device, "_verify_matmul") as verify:
            cuda = device.resolve_device("cuda")
            assert cuda.type == "cuda"
            verify.assert_called_once_with(cuda)

        def check_refusal(cause, message):
            try:
                device.resolve_device("directml")
            except device.DeviceError as exc:
                assert exc.__cause__ is cause
                assert message in str(exc)
            else:
                raise AssertionError("the failed DirectML request must be refused")

        check_refusal(load_error, "could not be loaded")
        init_error = RuntimeError("no DirectML adapter")

        def fail_init():
            raise init_error

        device._torch_directml = SimpleNamespace(device=fail_init)
        check_refusal(init_error, "could not be initialized")
        """)
    src = Path(__file__).resolve().parents[1] / "src"
    run = subprocess.run([sys.executable, "-c", script, str(src), failure_type], check=False, timeout=45,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr


def test_adjacent_pit_endpoint_cache_preserves_checked_moments(monkeypatch):
    u, g = cal.pit_probit_map(np.linspace(0.1, 0.85, 61), 13, 10)
    mixture = cal.CalibratedMixture([[0.35, 0.65]], [[-0.02, 0.03]], [[0.03, 0.06]], u, [g])
    hits = []
    cached_log_p = moments._component_log_p

    def check_endpoint(a, b, endpoints, index):
        previous, _ = endpoints[index]
        lp = cached_log_p(a, b, endpoints, index)
        if previous is not None and (a == previous or -a == previous):
            hits.append(lp)
        assert lp == moments._log_p(a, b)
        return lp

    monkeypatch.setattr(moments, "_component_endpoint_cache", lambda size: [(None, 0.0)] * size)
    monkeypatch.setattr(moments, "_component_log_p", check_endpoint)
    cached = (*mixture.log_moments(), *mixture.arithmetic_moments())
    assert hits

    monkeypatch.setattr(moments, "_component_endpoint_cache", lambda _: None)
    uncached = (*mixture.log_moments(), *mixture.arithmetic_moments())
    np.testing.assert_array_equal(np.asarray(cached).view(np.uint64), np.asarray(uncached).view(np.uint64))


def test_pit_crps_tail_only_envelope_preserves_float64_values():
    boundary = math.sqrt(5.0)
    nearest = np.array([[0.0, 2.0, np.nextafter(boundary, 0), boundary], [4.0, 25.0, 1024.0, np.inf]])
    z = np.minimum(nearest, 1024.0)
    tail = z >= boundary
    gaussian = -0.5 * z * z - pit_crps._LOG_NORMALIZER
    actual = pit_crps._density_derivative_logs(nearest)
    for bound, coefficients, constant in zip(actual, pit_crps._HERMITE_COEFFICIENTS,
                                             pit_crps._LOG_HERMITE_BOUNDS, strict=True):
        poly = np.polynomial.polynomial.polyval(z, coefficients)
        with np.errstate(divide="ignore"):
            tail_bound = gaussian + np.log(poly)
        global_bound = constant + (-0.25 * z * z)
        expected = np.where(tail, np.minimum(global_bound, tail_bound), global_bound)
        np.testing.assert_array_equal(bound.view(np.uint64), expected.view(np.uint64))
