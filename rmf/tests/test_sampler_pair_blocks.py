"""Blocked prefix arithmetic is byte-identical to the original per-peer path."""
from dataclasses import replace

import numpy as np
import pytest

from rmf import sampler as S
from test_batch_need import async_world, gap_world, _mixed_items, _build, _same, CROSS_ONLY_NEED


@pytest.mark.parametrize("seed", [11, 23, 47])
@pytest.mark.parametrize("overlap", [False, True, "cohort"])
def test_dense_prefix_search_retains_per_row_visibility(seed, overlap):
    from types import SimpleNamespace
    rng = np.random.default_rng(seed)
    b, peers, width = 16, 67, 65
    times = np.arange(width)[None, :] * b + (np.zeros((b, 1), dtype=np.int64) if overlap
                                            else np.arange(b)[:, None])
    end = times.max() + 3
    fl = SimpleNamespace(close_s=2 * np.arange(end)[None, :] + rng.integers(0, 2, (peers, 1)),
                         cn_s=rng.integers(0, 2, (peers, end+1)).cumsum(1),
                         cs_s=rng.normal(size=(peers, end+1)).cumsum(1),
                         cq_s=rng.uniform(size=(peers, end+1)).cumsum(1))
    pc = SimpleNamespace(sidx=np.arange(peers))
    vis = rng.integers(0, end, (b, peers))
    valid = rng.random((b, peers)) > .05
    good = rng.random((b, width-1)) > .05

    if overlap == "cohort":
        vis[:] = vis[0]
        good[:] = good[0]
        vis[1, 1] = 0
        good[2, 3] ^= True
        valid[0, 4] = False
        valid[3, 4] = True

    def gather(ix):
        shape = (len(ix), peers)
        out = [np.zeros((*shape, width-1), dtype=t) for t in (np.float32, bool)]
        out.extend(np.zeros(shape, dtype=t) for t in (np.float32, np.int64, np.float32))
        S._dense_pair_prefixes(fl, pc, times[ix], vis[ix], valid[ix], good[ix], *out, True)
        return out
    expected = [np.concatenate(xs) for xs in zip(*(gather([i]) for i in range(b)))]
    _same(gather(np.arange(b)), expected)


@pytest.mark.parametrize("seed", [11, 23, 47])
@pytest.mark.parametrize("world", ["async", "gap"])
@pytest.mark.parametrize("augment,placebo", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("need", [None, CROSS_ONLY_NEED])
def test_pair_blocks_keep_all_bytes_rng_asof_and_missing_values(async_world, gap_world, monkeypatch,
                                                               seed, world, augment, placebo, need):
    w = async_world if world == "async" else gap_world
    items = _mixed_items(w)
    kwargs = dict(seed=seed, augment=augment, placebo=placebo, need=need)
    monkeypatch.setattr(S, "_PAIR_VECTOR_MIN_CONTEXTS", 10**9)
    expected = _build(w, items, **kwargs)
    monkeypatch.setattr(S, "_PAIR_VECTOR_MIN_CONTEXTS", 1)
    actual = _build(w, items, **kwargs)
    _same(actual, expected)


@pytest.mark.parametrize("cap", [0, 3])
def test_pair_blocks_preserve_capped_and_no_fresh_batches(async_world, monkeypatch, cap):
    w = async_world
    cfg = replace(w.dcfg, context_max=cap, fresh_pairs=False)
    items = _mixed_items(w)
    monkeypatch.setattr(S, "_PAIR_VECTOR_MIN_CONTEXTS", 10**9)
    expected = _build(w, items, dcfg=cfg, augment=True, seed=47)
    monkeypatch.setattr(S, "_PAIR_VECTOR_MIN_CONTEXTS", 1)
    actual = _build(w, items, dcfg=cfg, augment=True, seed=47)
    _same(actual, expected)
