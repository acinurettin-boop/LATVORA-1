"""Calendar calibration edge cases."""
import copy
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest

from rmf import calibration as cal, evaluate as ev
from rmf.ids import MetaTable, stream_id
from test_evaluate import world, arts, _write


def _rows():
    rng = np.random.default_rng(23)
    n = 510
    return (np.ones((n, 1)), np.zeros((n, 1)), np.ones((n, 1)),
            rng.normal(0, 1.6, n), np.zeros(n, dtype=int), np.ones(n, dtype=int),
            np.array(['LARGE'] * 500 + ['SMALL'] * 10))


def test_sparse_calendar_uses_pooled_sigma_instead_of_identity():
    w, mu, sg, z, d, h, groups = _rows()
    fitted = cal.fit_sigma_scale(w, mu, sg, z, d, h, [(0, 1)], min_rows=40,
                                group_by='calendar', groups=groups)
    pooled = cal.sigma_multiplier(fitted, 0, 1)
    assert pooled > 1.3
    got = cal.sigma_multiplier_array(fitted, d[-1:], h[-1:], groups=['SMALL'])
    np.testing.assert_array_equal(got, [pooled])


def test_sparse_calendar_uses_sigma_fallback_without_borrowing_a_pit_map():
    w, mu, sg, z, d, h, groups = _rows()
    base = cal.fit_sigma_scale(w, mu, sg, z, d, h, [(0, 1)], min_rows=40,
                              group_by='calendar', groups=groups)
    fitted = cal.fit_conformal_quantile(w, mu, sg, z, d, h, np.arange(len(z)), [(0, 1)],
                                       base_cal=base, min_rows=40, group_by='calendar', groups=groups)
    p = dict(weights=w[-1:], loc=mu[-1:], scale=sg[-1:], d=d[-1:], h=h[-1:])
    grouped = cal.apply_calibration(dict(p, groups=['SMALL']), cal.CONFORMAL, fitted)
    np.testing.assert_array_equal(grouped.scale, [[cal.sigma_multiplier(base, 0, 1)]])
    np.testing.assert_array_equal(grouped.recal_g[0], grouped.recal_u)


def test_insufficient_pit_check_preserves_the_fitted_group_scale():
    """Too few inner check rows does not mean the group's sigma estimate is missing."""
    pooled = cal.identity_calibration([(0, 1)], method=cal.CONFORMAL)
    pooled['conformal'] = {'integration_points': 1024, 'integration_sigmas': 8.0}
    pooled['knots'][0].update(scale=1.8, pit_u=[0., .5, 1.], pit_g=[0., .6, 1.])
    group = copy.deepcopy(pooled)
    group['knots'][0].update(scale=.7, n=1000, n_fit=900, n_check=10,
                            fallback='too_few_rows', pit_g=[0., .5, 1.])
    pooled.update(group_by='calendar', groups={'SMALL_CHECK': group})
    got = cal.apply_calibration(dict(weights=[[1.]], loc=[[0.]], scale=[[1.]], d=[0], h=[1],
                                    groups=['SMALL_CHECK']), cal.CONFORMAL, pooled)
    np.testing.assert_array_equal(got.scale, [[.7]])
    np.testing.assert_array_equal(got.recal_g[0], [0., .5, 1.])


@pytest.mark.parametrize('method', ['sigma_scale', 'conformal_quantile'])
def test_calendar_fit_refuses_missing_groups(method):
    w, mu, sg, z, d, h, _ = _rows()
    with pytest.raises(cal.CalibrationError, match='groups'):
        if method == 'sigma_scale':
            cal.fit_sigma_scale(w, mu, sg, z, d, h, [(0, 1)], group_by='calendar')
        else:
            cal.fit_conformal_quantile(w, mu, sg, z, d, h, np.arange(len(z)), [(0, 1)],
                                       base='raw', group_by='calendar')


def test_unknown_metadata_calendar_is_not_a_learnable_market():
    meta = MetaTable.from_records([{'instrument_id': 'A', 'effective_from_ns': 0}])
    groups = cal.row_calendar_groups(SimpleNamespace(meta=meta), [stream_id('A', 60)], [1])
    assert groups.tolist() == ['UNKNOWN']
    w, mu, sg, z, d, h, groups = _rows()
    groups = groups.astype(object)
    groups[:500] = 'unknown'
    fitted = cal.fit_sigma_scale(w, mu, sg, z, d, h, [(0, 1)], group_by='calendar', groups=groups)
    assert fitted['groups'] == {}  # Only one actual calendar: retain the pooled model.


def test_calendar_groups_obey_metadata_availability_and_revision():
    meta = MetaTable.from_records([
        {'instrument_id': 'A', 'calendar_id': 'OLD', 'effective_from_ns': 0, 'available_at_ns': 10},
        {'instrument_id': 'A', 'calendar_id': 'NEW', 'effective_from_ns': 0, 'available_at_ns': 20, 'revision_id': 1},
    ])
    groups = cal.row_calendar_groups(SimpleNamespace(meta=meta), [stream_id('A', 60)] * 3, [9, 19, 20])
    assert groups.tolist() == ['UNKNOWN', 'OLD', 'NEW']


def test_group_rejection_is_not_overridden_by_pooled_fallback():
    fitted = cal.identity_calibration([(0, 1)], method='sigma_scale')
    fitted['knots'][0]['scale'] = 1.8
    sub = cal.identity_calibration([(0, 1)], method='sigma_scale')
    sub['knots'][0]['fallback'] = 'forward_gate_no_gain'
    fitted.update(group_by='calendar', groups={'KNOWN': sub})
    np.testing.assert_array_equal(cal.sigma_multiplier_array(fitted, [0], [1], groups=['KNOWN']), [1.0])


@pytest.mark.parametrize('estimator', ['close', 'yang_zhang'])
@pytest.mark.parametrize('chunk_size', [1, 7, 64])
def test_rough_state_from_one_bar_survives_chunk_boundaries_and_restore(tmp_path, estimator, chunk_size):
    from rmf import config, features, state
    from rmf.store import Store
    from rmf.synthetic import make_async_bars
    bars, records = make_async_bars(2, 90, 3600.0, 47)
    meta = MetaTable.from_dict(records)
    full = Store.build(bars, meta, name='rough-boundaries')
    cfg = features.FeatureConfig.from_config(config.load_config(overrides=[
        'feature.rough_vol_features=true', f'feature.vol_estimator={estimator}']))
    expected = features.prepare(full, cfg)
    times = np.unique(bars['available_at'].to_numpy())
    head = bars[bars['available_at'] <= times[0]]
    live = state.FeatureState.from_store(Store.build(head, meta, name='head'), cfg, tail_bars=128)
    for pos in range(1, len(times), chunk_size):
        batch = times[pos:pos + chunk_size]
        block = bars[bars['available_at'].isin(batch)]
        live.append(Store.build(block, meta, name='append'))
        if pos == 1:
            live.save(tmp_path / 'state.npz')
            live = state.FeatureState.load(tmp_path / 'state.npz')
    snapshot = live.snapshot()
    assert snapshot.n_q == expected.n_q
    for sid, want in expected.streams.items():
        np.testing.assert_array_equal(snapshot.streams[sid].rough_state, want.rough_state)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('seed', [11, 23, 47])
def test_cached_scale_search_is_bit_equal_to_original_nll(dtype, seed, monkeypatch):
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(8), size=128).astype(dtype)
    w[::3, 0] = 0
    w /= w.sum(axis=1, keepdims=True)
    mu = rng.normal(size=w.shape).astype(dtype)
    sigma = np.exp(rng.normal(size=w.shape)).astype(dtype)
    z = rng.normal(size=len(w)).astype(dtype)
    original = lambda c: float(np.mean(cal.mixture_nll(w, mu, sigma * c, z)))
    cached = cal._scale_loss_fn(w, mu, sigma, z, 'nll')
    grid = np.geomspace(.5, 2, 61)
    np.testing.assert_array_equal([cached(c) for c in grid], [original(c) for c in grid])
    got = cal._fit_scale(w, mu, sigma, z, .5, 2)
    monkeypatch.setattr(cal, '_scale_loss_fn', lambda *args: original)
    assert got == cal._fit_scale(w, mu, sigma, z, .5, 2)


def test_record_override_uses_selected_calibration_groups(world, arts, tmp_path, monkeypatch):
    """An alternative must give the same records as the identical primary calibration."""
    member = ev.load_member(arts['rel11'], ev.resolve_device('cpu'))
    cells = member.art.configs['data']['eval_dh']
    # The saved network is unchanged; replace only its in-memory calibration for this test.
    grouped = cal.identity_calibration(cells, method='sigma_scale')
    for k in grouped['knots']:
        k['scale'] = 1.2
    sub = copy.deepcopy(grouped)
    for k in sub['knots']:
        k['scale'] = 1.7
    grouped.update(group_by='calendar', groups={g: sub for g in world[1].meta.vocab['calendar_id']})
    monkeypatch.setattr(ev, 'load_member', lambda *args: member)
    member.art.calibration = grouped
    _write(arts, world, ['rel11'], tmp_path, name='primary')
    member.art.calibration = dict(cal.identity_calibration(cells), alternatives={'sigma_scale': grouped})
    _write(arts, world, ['rel11'], tmp_path, name='alternative', calibration_method='sigma_scale')
    a, b = (pq.read_table(tmp_path / f'{s}.parquet')['scale'].to_pylist() for s in ['primary', 'alternative'])
    np.testing.assert_array_equal(a, b)
