"""Parallel preparation must preserve every causal Full Hybrid feature byte."""
from dataclasses import fields
import numpy as np
import pytest

from rmf import features as F, profiles as P
from rmf.bars import validate_bars
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars


@pytest.mark.parametrize('seed', [11, 23, 47])
@pytest.mark.parametrize('bar_seconds', [60., 300., 900., 3600., 86400.])
def test_parallel_full_hybrid_features_match_serial(seed, bar_seconds, monkeypatch):
    bars, inst = make_synthetic_bars('null', 8, 5000, bar_seconds, seed, missing_fraction=0.12)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    store = Store.build(bars, MetaTable.from_dict(inst), name='parallel-feature-regression')
    assert sum(store.data(s).n_rows for s in store.streams) >= 32768
    cfg = P.profile_config('REL', bar_seconds,
        panels=[{'name': 'synthetic', 'path': 'unused', 'bar_seconds': bar_seconds}],
        split={'train_start': '2020-01-01T00:00:00Z', 'train_end': '2021-01-01T00:00:00Z',
               'validation_start': '2021-01-01T00:00:00Z', 'validation_end': '2021-02-01T00:00:00Z'},
        extra=P.preset_overrides('full-hybrid', 'REL', bar_seconds))
    fcfg = F.FeatureConfig.from_config(cfg)
    monkeypatch.setattr(F.os, 'cpu_count', lambda: 1)
    serial = F.prepare(store, fcfg)
    monkeypatch.setattr(F.os, 'cpu_count', lambda: 8)
    parallel = F.prepare(store, fcfg)
    assert serial.feature_hash == parallel.feature_hash
    assert serial.data_version == parallel.data_version
    assert list(serial.streams) == list(parallel.streams)
    for sid in serial.streams:
        for field in fields(serial.streams[sid]):
            a, b = getattr(serial.streams[sid], field.name), getattr(parallel.streams[sid], field.name)
            if isinstance(a, np.ndarray):
                assert a.shape == b.shape and a.dtype == b.dtype
                assert a.tobytes() == b.tobytes(), (sid, field.name)
            else:
                assert a == b
