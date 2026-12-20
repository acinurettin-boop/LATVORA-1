"""Regression checks for mutable state introduced by the caches."""
import gc
from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np
import pytest
import torch

from rmf import trainer as T
from rmf.models.net import Net
from rmf.xs import XsTable
from test_full_hybrid import inputs  # noqa: F401


@pytest.fixture(scope="module", autouse=True)
def release_cuda():
    yield
    if torch.cuda.is_initialized():
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def test_concurrent_hybrid_locations_use_their_own_queries(inputs, monkeypatch):
    cfg, raw = inputs
    net = Net(cfg.replace(hybrid_loc=True, hybrid_loc_bound=.25), lookback=64).eval()
    a = T.batch_to_torch(raw, torch.device("cpu"))
    b = dict(a, queries=a["queries"].clone())
    b["queries"][..., 1] += 7
    with torch.no_grad():
        for p in net.hybrid_loc.parameters():
            p.normal_(0, .2)
        expected = net(a)["mu"].clone()
    entered_a, entered_b, finished_a = (threading.Event() for _ in range(3))
    original = net._hybrid_shape_term

    def interleave(batch, valid, **kwargs):
        if batch is a:
            entered_a.set()
            assert entered_b.wait(20)
        else:
            assert entered_a.wait(20)
            entered_b.set()
            assert finished_a.wait(20)
        return original(batch, valid, **kwargs)

    monkeypatch.setattr(net, "_hybrid_shape_term", interleave)
    def run(batch):
        try:
            with torch.no_grad():
                return net(batch)["mu"]
        finally:
            if batch is a:
                finished_a.set()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(run, a)
        assert entered_a.wait(20)
        second = pool.submit(run, b)
        actual = first.result(timeout=30)
        second.result(timeout=30)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm cache")
def test_ema_tracks_replaced_parameter_storage():
    net = torch.nn.Linear(3, 2, bias=False).cuda()
    ema = T.WeightEMA(net, .99)
    ema.update(net)
    before = ema.shadow["weight"].clone()
    # Both assign=True checkpoint loads and .data replacement can keep the
    # module and requires_grad mask unchanged while changing parameter storage.
    net.weight.data = torch.full_like(net.weight, 42.)
    decay = min(.99, (1. + ema.n) / (10. + ema.n))
    expected = before.mul(decay).add(net.weight.detach(), alpha=1.-decay)
    ema.update(net)
    torch.testing.assert_close(ema.shadow["weight"], expected, rtol=0, atol=0)


def test_xs_memory_budget_counts_precomputed_values(make_world):
    world = make_world(n_streams=4, n_bars=100)
    table = XsTable(world.prepared, 86400., [], stats=("z2",))
    cached = sum(v.nbytes for v in table._stream_vals if v is not None)
    assert cached > 0
    assert table.nbytes >= cached + table.tot.nbytes + table.cnt.nbytes + table.times.nbytes
