"""Reproductions for regressions in the model paths."""

import copy
from contextlib import contextmanager

import numpy as np
import pytest
import torch

from rmf import _pit_crps
from rmf.api import _prepared_tail_upto, _prepared_upto
from rmf.calibration import CalibratedMixture, apply_loc_scale_array
from rmf.models.xs import XsTerm
from rmf.sampler import build_batch
from rmf.xs import XsTable


def test_interleaved_prepared_cutoffs_do_not_exchange_tails(make_world):
    world = make_world(n_streams=2, n_bars=240)
    prep = world.prepared
    sid = world.panel.target_streams[0]
    available = prep.streams[sid].available
    before, after = map(int, available[[100, 180]])

    def tail(asof):
        return _prepared_tail_upto(prep, asof, [sid], world.dcfg, 16, 16, None, [])

    # Run an earlier request at the exact point a later caller publishes its
    # cache entry. A single write publishes the entire entry at once.
    class InterleavingCache(dict):
        def __setitem__(self, key, value):
            if key == "_tail_upto_key" and value[1] == before and "_tail_upto_val" in self:
                super().__setitem__(key, value)
                observed.append(tail(before))
            else:
                super().__setitem__(key, value)
                if key == "_tail_upto" and value[0][1] == before:
                    observed.append(tail(before))

    observed = []
    object.__setattr__(prep, "_cache", InterleavingCache())
    tail(after)
    tail(before)
    assert len(observed) == 1
    cut, counts = observed[0]
    assert counts[sid] == 101
    assert cut.streams[sid].available[-1] == before


def test_mixture_slice_reclassifies_identity_after_map_input_changes():
    u = np.array([0.0, 0.5, 1.0])
    g = u[None, :].copy()
    w, loc, scale = np.ones((1, 1)), np.zeros((1, 1)), np.ones((1, 1))
    member = CalibratedMixture(w, loc, scale, u, g)
    g[0, 1] = 0.25
    sliced = member.take(np.array([0]))
    assert sliced.active_recal.tolist() == [True]
    np.testing.assert_array_equal(sliced.cdf(np.array([0.])), [0.25])


def test_xs_lookup_reads_a_consistent_grid_while_it_grows(make_world):
    world = make_world(n_streams=4, n_bars=100, bar_seconds=3600.)
    sid = world.panel.target_streams[0]
    avail = world.prepared.streams[sid].available
    item = (sid, 80, int(avail[80]))
    observed = []

    class InterleavedTable(XsTable):
        def __setattr__(self, key, value):
            super().__setattr__(key, value)
            if key in ("times", "_grid") and len(self.times) == 2:
                observed.append(self.lookup([item], rel_min_peers=1))

    table = InterleavedTable(world.prepared, 3600., [int(avail[60])], stats=("z2",))
    expected = XsTable(world.prepared, 3600., [item[2]], stats=("z2",)).lookup([item], rel_min_peers=1)
    assert table.extend([item[2]]) == 1
    assert len(observed) == 1
    for actual, reference in zip(observed[0], expected, strict=True):
        np.testing.assert_array_equal(actual, reference)

    # Copying a prepared object and its populated table should remain possible.
    original = XsTable(world.prepared, 3600., [item[2]], stats=("z2",))
    copied = copy.deepcopy(original)
    assert copied.extend([int(avail[81])]) == 1
    np.testing.assert_array_equal(original.times, [item[2]])


def test_pruned_prepared_tail_matches_windows_and_pair_series(make_world):
    world = make_world(n_streams=4, n_bars=960, bar_seconds=3600., missing_fraction=0.07)
    prep, panel = world.prepared, world.panel
    sid = panel.target_streams[0]
    cutoff = int(prep.streams[sid].available[780])
    full = _prepared_upto(prep, cutoff)
    tail, counts = _prepared_tail_upto(prep, cutoff, [sid], world.dcfg, 16, 16, None, [])
    assert len(tail.streams[sid].available) < counts[sid]

    def batch(src):
        k = len(src.streams[sid].available) - 1
        return build_batch(src, [(sid, k, cutoff)], panel, np.array([0, 1]), np.array([1, 5]), world.dcfg,
                           exit_before_ns=None, with_labels=False, augment=False)

    a, b = batch(full), batch(tail)
    for key in ("tgt_x", "tgt_mask", "ctx_x", "ctx_mask", "ctx_valid", "ctx_q",
                "pair_z", "pair_obs", "tgt_pair_z", "tgt_pair_obs", "scale"):
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


def test_location_shrinkage_preserves_an_identity_row_in_a_mixed_batch():
    w = np.full((2, 2), 0.5)
    loc = np.array([[1.0, 2.0], [1e-20, 1.0]])
    d, h = np.array([0, 1]), np.ones(2, dtype=int)
    cal = {"method": "sigma_scale", "knots": [
        {"d": 0, "h": 1, "loc_scale": 0.0}, {"d": 1, "h": 1, "loc_scale": 1.0}
    ]}
    out = apply_loc_scale_array(w, loc, cal, d, h)
    np.testing.assert_array_equal(out, [[-0.5, 0.5], [1e-20, 1.0]])


def test_hidden_rel_scale_ignores_a_masked_signed_stat():
    term = XsTerm(2, 2, hidden=2, n_own=1, scale_stat_mask=[1., 0.]).eval()
    with torch.no_grad():
        term.R[1].fill_(0.5)
    x = torch.tensor([[1., 0.], [1., 10.]])
    queries = torch.ones(2, 1, 2)
    output = term(queries, x, torch.ones(2, dtype=torch.long), torch.ones(2, dtype=torch.bool),
                  xs_n=torch.ones(2), own=torch.zeros(2, 1))
    torch.testing.assert_close(output[0], output[1], rtol=0, atol=0)


def test_dense_integrator_does_not_change_process_thread_limits(monkeypatch):
    changed = []

    @contextmanager
    def thread_limiter(**kwargs):
        changed.append(kwargs)
        yield

    monkeypatch.setattr(_pit_crps, "_threadpool_limits", thread_limiter, raising=False)
    monkeypatch.setattr(_pit_crps.os, "cpu_count", lambda: 2)
    monkeypatch.setattr(_pit_crps, "_integrate",
                        lambda members, masses, y, *_: (y, y + 1, y + 2, y + 3))
    y = np.arange(32768, dtype=np.float64)
    shape = (len(y), 1)
    member = CalibratedMixture(np.ones(shape), np.zeros(shape), np.ones(shape))
    for i, array in enumerate(_pit_crps.mapped_crps([member], [1.0], y)):
        np.testing.assert_array_equal(array, y + i)
    assert not changed
