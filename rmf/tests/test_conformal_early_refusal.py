"""Refused maps do not need integration; diagnostics retain matched populations."""
import json

import numpy as np
import pytest

from rmf import calibration as cal, trainer as T


def test_coverage_refusal_skips_candidate_integral_but_keeps_base_score(monkeypatch):
    original = cal.CalibratedMixture.crps
    calls = []

    def crps(mixture, outcomes):
        calls.append(mixture.has_recal)
        assert not mixture.has_recal, 'A map already refused by coverage must not be integrated'
        return original(mixture, outcomes)

    monkeypatch.setattr(cal.CalibratedMixture, 'crps', crps)
    monkeypatch.setattr(cal, 'coverage_of_pit', lambda u, levels: np.asarray(levels))
    n = 100
    weights = np.ones((n, 1))
    asof = np.arange(n, dtype=np.int64)
    record = cal.fit_conformal_quantile(weights, weights * 0, weights, np.linspace(-1, 1, n),
        asof * 0, asof * 0 + 1, asof, [(0, 1)], base='raw', min_rows=10, n_blocks=2, fit_fraction=.5)
    knot = record['knots'][0]
    assert calls == [False]
    assert not knot['accepted'] and knot['fallback'] == 'check_slice_no_gain'
    assert knot['holdout_crps_skipped'] == 'check_slice_no_gain'
    assert knot['holdout_crps_before'] is not None and knot['holdout_crps_after'] is None
    assert knot['pit_g'] == knot['pit_u']
    assert knot['holdout_brier_after'] is not None and knot['holdout_nll_after'] is not None
    json.dumps(record, allow_nan=False)


def test_partial_candidate_diagnostics_never_compare_unmatched_cell_sets(monkeypatch):
    record = {'method': cal.CONFORMAL, 'knots': [
        {'d': 1, 'h': 1, 'accepted': False, 'holdout_crps_before': 1., 'holdout_crps_after': None,
         'holdout_crps_skipped': 'check_slice_no_gain'},
        {'d': 1, 'h': 5, 'accepted': True, 'holdout_crps_before': 2., 'holdout_crps_after': 1.5},
    ]}
    monkeypatch.setattr(T, '_fit_one_calibration', lambda *a, **kw: record)
    monkeypatch.setattr(T, 'calibrated_per_dh', lambda *a, **kw: {(1, 1): 1., (1, 5): 1.5})
    weights = cal.ProtocolWeights({('P', 1, 1): .5, ('P', 1, 5): .5})
    _, report = T.fit_calibrations({'method': cal.CONFORMAL}, {}, [(1, 1), (1, 5)], weights, 'P', [0, 100],
                                  'synthetic', raw_per_dh={(1, 1): 1., (1, 5): 2.})
    scores = report['methods'][cal.CONFORMAL]['heldout_check']
    assert scores['balanced_before'] == 1.5
    assert scores['balanced_after'] is None
    assert scores['balanced_after_with_rule'] == 1.25
    assert scores['balanced_before_scored_candidates'] == 2.
    assert scores['balanced_after_scored_candidates'] == 1.5
    assert scores['crps_check_cells'] == 2 and scores['crps_candidate_scored_cells'] == 1
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize('shape', ['ecdf', 'smooth_probit', 'auto'])
@pytest.mark.parametrize('failure', ['level_coverage', 'brier', 'nll'])
def test_necessary_failure_refuses_before_candidate_integration(monkeypatch, shape, failure):
    # The base is well-defined. A rejected candidate's unresolved integral must
    # not prevent the caller from obtaining this unchanged valid distribution.
    base_cov = np.array([.5, .75])
    candidate_cov = np.array([.49 if failure == 'level_coverage' else .5, .8])
    calls = []
    coverage_calls = 0

    def coverage(*_):
        nonlocal coverage_calls
        coverage_calls += 1
        return base_cov if coverage_calls == 1 else candidate_cov

    def crps(mix, outcomes):
        calls.append(mix.has_recal)
        assert not mix.has_recal, 'Necessary condition already proves rejection'
        return np.ones_like(outcomes)

    monkeypatch.setattr(cal, 'coverage_of_pit', coverage)
    monkeypatch.setattr(cal, '_holdout_pit_nll', lambda *_: (1., 1.1, .1) if failure == 'nll' else (1., .9, -.1))
    monkeypatch.setattr(cal.CalibratedMixture, 'crps', crps)
    monkeypatch.setattr(cal.CalibratedMixture, 'brier_up',
        lambda mix, y: np.full_like(y, .36 if mix.has_recal and failure == 'brier' else .25))
    n = 100
    asof = np.arange(n, dtype=np.int64)
    w = np.ones((n, 1))
    result = cal.fit_conformal_quantile(w, w*0, w, np.linspace(.1, 2., n),
        asof*0, asof*0+1, asof, [(0,1)], base='raw', min_rows=10,
        n_blocks=2, fit_fraction=.5, levels=(.5,.8), conformal_shape=shape)
    knot = result['knots'][0]
    reason = f'check_slice_{failure}_regression'
    assert calls and not any(calls)
    assert knot['fallback'] == reason and knot['holdout_crps_skipped'] == reason
    assert knot['holdout_crps_before'] == 1. and knot['holdout_crps_after'] is None
    assert not knot['accepted'] and knot['pit_g'] == knot['pit_u']
    json.dumps(result, allow_nan=False)
