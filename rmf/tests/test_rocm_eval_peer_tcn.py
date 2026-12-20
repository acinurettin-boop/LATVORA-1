"""Exact-input GPU reuse must never alter training or bypass collision checks."""
from contextlib import nullcontext

import pytest
import torch
from torch import nn

from rmf.models import _eval_peer_tcn_rocm as reuse
from rmf.models.net import Net
from rmf.trainer import batch_to_torch
from test_full_hybrid import inputs, OUT


requires_rocm = pytest.mark.skipif(torch.version.hip is None or not torch.cuda.is_available(),
                                  reason="ROCm unavailable")


class Recorder(nn.Module):
    def __init__(self):
        super().__init__()
        self.drop = nn.Dropout(.4)
        self.calls = []

    def encode(self, x, mask, q, cat, *, chunk):
        self.calls.append(len(x))
        return q


def tensors(n=2048, device="cuda"):
    x = torch.ones(n, 7, 3, device=device)
    m = torch.ones(n, 7, device=device, dtype=torch.bool)
    q = torch.zeros(n, 2, device=device)
    c = torch.zeros(n, 5, device=device, dtype=torch.long)
    return x, m, q, c


@requires_rocm
@pytest.mark.parametrize("field", range(4))
def test_all_fields_and_forced_collisions(field, monkeypatch):
    enc = Recorder().eval()
    xs = tensors()
    xs[field][1].fill_(False if field == 1 else 2)
    # Propose that every row is equal; any field difference must reject reuse.
    monkeypatch.setattr(reuse, "_fingerprints", lambda values: torch.zeros(len(values[0]), device="cuda", dtype=torch.long))
    with torch.no_grad():
        actual = reuse.encode_eval_peers(enc, *xs, chunk=4096, model_training=False)
    assert enc.calls == [2048]
    assert actual is xs[2]


@requires_rocm
@pytest.mark.parametrize("reason", ["model_training", "encoder_training", "child_training", "grad", "autocast",
                                    "small", "dtype", "strided", "budget", "compile", "nvidia", "unique"])
def test_native_guards(reason, monkeypatch):
    enc = Recorder().eval()
    x, m, q, c = tensors(n=16 if reason == "small" else 2048)
    cm = nullcontext()
    if reason == "encoder_training": enc.train()
    if reason == "child_training": enc.drop.train()
    if reason == "autocast": cm = torch.autocast("cuda")
    if reason == "dtype": x, q = x.double(), q.double()
    if reason == "strided": x = x.transpose(1, 2).contiguous().transpose(1, 2)
    if reason == "budget": monkeypatch.setattr(reuse, "_MAX_TEMP_BYTES", 1)
    if reason == "compile": monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    if reason == "nvidia": monkeypatch.setattr(torch.version, "hip", None)
    if reason == "unique": q[:, 0] = torch.arange(len(q), device="cuda")
    with torch.set_grad_enabled(reason == "grad"), cm:
        actual = reuse.encode_eval_peers(enc, x, m, q, c, chunk=4096, model_training=reason == "model_training")
    assert enc.calls == [len(x)]
    assert actual is q


def test_cpu_never_uses_gpu_hash(monkeypatch):
    enc = Recorder().eval()
    xs = tensors(device="cpu")
    monkeypatch.setattr(reuse, "_fingerprints", lambda *_: pytest.fail("GPU helper reached on CPU"))
    with torch.no_grad():
        assert reuse.encode_eval_peers(enc, *xs, chunk=4096, model_training=False) is xs[2]


@requires_rocm
def test_chunk_restoration_no_cross_call_cache_and_bitwise_zero():
    enc = Recorder().eval()
    x, m, q, c = xs = tensors(4097)
    q[:, 0] = torch.arange(len(q), device="cuda") % 2
    with torch.inference_mode():
        first = reuse.encode_eval_peers(enc, *xs, chunk=2048, model_training=False)
        assert enc.calls == [2, 2, 1]
        torch.testing.assert_close(first, q, rtol=0, atol=0)
        q[3, 0] = 19
        second = reuse.encode_eval_peers(enc, *xs, chunk=2048, model_training=False)
        assert first[3, 0] == 1
        torch.testing.assert_close(second, q, rtol=0, atol=0)
        # +0/-0 compare equal as floats but must remain distinct here.
        q.zero_(); x[1, 0, 0] = -0.; x[0, 0, 0] = 0.
        enc.calls.clear()
        reuse.encode_eval_peers(enc, *xs, chunk=2048, model_training=False)
        assert enc.calls[0] == 2048


@requires_rocm
@pytest.mark.parametrize("seed", [11, 23, 47])
def test_full_hybrid_reuse_and_training_rng(inputs, seed):
    cfg, raw = inputs
    raw = dict(raw)
    for key in ["ctx_x", "ctx_mask", "ctx_q", "ctx_cat", "ctx_valid", "econ_excl", "ctx_dt", "ctx_bar",
                "pair_z", "pair_obs", "ctx_scale_state", "fresh_n", "fresh_z", "fresh_sq"]:
        if key in raw:
            import numpy as np
            raw[key] = np.tile(raw[key], (1, 64) + (1,) * (raw[key].ndim - 2))
    torch.manual_seed(seed)
    net = Net(cfg, lookback=64, compact_hybrid_context=True).cuda().eval()
    batch = batch_to_torch(raw, "cuda")
    with torch.no_grad():
        for p in net.parameters():
            if p.ndim >= 2 and bool((p == 0).all()): p.normal_(0, .02)
        expected = net(batch)
        rng = torch.cuda.get_rng_state()
        net._reuse_rocm_eval_peers = True
        actual = net(batch)
        assert torch.equal(rng, torch.cuda.get_rng_state())
        for key in OUT: torch.testing.assert_close(actual[key], expected[key], rtol=2e-5, atol=2e-6)
    net.train()
    for enabled in [False, True]:
        torch.cuda.set_rng_state(rng); net.zero_grad(set_to_none=True)
        net._reuse_rocm_eval_peers = enabled
        output = net(batch)
        sum(output[k].square().mean() for k in OUT).backward()
        gradients = {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}
        if not enabled:
            ref, grads, end_rng = output, gradients, torch.cuda.get_rng_state()
        else:
            assert torch.equal(end_rng, torch.cuda.get_rng_state())
            for key in OUT: torch.testing.assert_close(output[key], ref[key], rtol=0, atol=0)
            for key in grads: torch.testing.assert_close(gradients[key], grads[key], rtol=0, atol=0)
