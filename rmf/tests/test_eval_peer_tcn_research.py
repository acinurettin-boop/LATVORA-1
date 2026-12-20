"""Guard, identity, and slot restoration tests for the research-only CPU path."""
from contextlib import nullcontext

import pytest
import torch
from torch import nn

from rmf.models import _eval_peer_tcn_research as research
from rmf.models.encoder_tcn import TCNEncoder
from rmf.models.net import Net, NetConfig
from rmf.trainer import batch_to_torch
from test_full_hybrid import inputs  # native full-hybrid fixture


def _inputs(dtype=torch.float32, n=8):
    x = torch.ones(n, 7, 3, dtype=dtype)
    mask = torch.ones(n, 7, dtype=torch.bool)
    q = torch.zeros(n, 2, dtype=dtype)
    cat = torch.zeros(n, 5, dtype=torch.long)
    return x, mask, q, cat


def _tcn(dtype=torch.float32):
    cfg = NetConfig(d_model=8, layers=1, tcn_dilations=(1, 2), n_features=3, n_q=2,
                    cat_vocab_sizes=(3,) * 5, dropout=0.2)
    return TCNEncoder(cfg, min_receptive_field=1).to(dtype=dtype).eval()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_real_tcn_exact_four_inputs_and_original_slots(dtype, monkeypatch):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(47)
        enc = _tcn(dtype)
    x, mask, q, cat = tensors = _inputs(dtype)
    mask[2, 0] = False
    q[3, 0] = 1.125
    cat[4, 1] = 1
    x[5, 0, 1] = -1.0
    mask[6:] = False
    n_calls = []
    dense = enc.encode

    def trace(*args, **kw):
        n_calls.append(args[0].shape[0])
        return dense(*args, **kw)

    monkeypatch.setattr(enc, "encode", trace)
    with torch.no_grad():
        expected = dense(*tensors, chunk=32)
        # Independent fixture indices, without consulting the deduplication code.
        unique = dense(*(t[[0, 2, 3, 4, 5, 6]] for t in tensors), chunk=32)
        restored = unique[[0, 0, 1, 2, 3, 4, 5, 5]]
        before = torch.get_rng_state()
        actual = research.encode_eval_peers(enc, *tensors, chunk=32, model_training=False)
    assert n_calls == [6]  # 0/1 and 6/7 duplicate; each modified key stays distinct.
    torch.testing.assert_close(actual, restored, rtol=0, atol=0)
    # Six- and eight-row batches can use different CPU accumulation orders.
    eps = torch.finfo(dtype).eps
    torch.testing.assert_close(actual, expected, rtol=8 * eps, atol=4 * eps)
    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.parametrize("n,encoded", [(0, 0), (6, 1)])
def test_empty_and_native_all_invalid(n, encoded, monkeypatch):
    enc = _tcn()
    x, mask, q, cat = tensors = _inputs(n=n)
    mask.zero_()
    calls = []
    dense = enc.encode

    def trace(*args, **kw):
        calls.append(args[0].shape[0])
        return dense(*args, **kw)

    monkeypatch.setattr(enc, "encode", trace)
    with torch.inference_mode():
        expected = dense(*tensors, chunk=32)
        actual = research.encode_eval_peers(enc, *tensors, chunk=32, model_training=False)
    assert calls == [encoded]
    assert torch.equal(actual, expected)


class _Recorder(nn.Module):
    def __init__(self):
        super().__init__()
        self.drop = nn.Dropout()
        self.calls = []

    def encode(self, x, mask, q, cat, *, chunk):
        self.calls.append(x.shape[0])
        return q


@pytest.mark.parametrize("reason", [
    "model_training", "encoder_training", "child_dropout", "grad_enabled", "autocast",
    "noncontiguous", "dtype", "non_cpu", "budget", "digest_collision",
])
def test_falls_back_to_native_for_guards(reason, monkeypatch):
    enc = _Recorder().eval()
    x, mask, q, cat = _inputs(n=4)
    context = nullcontext()
    digests = []
    if reason == "encoder_training":
        enc.train()
    elif reason == "child_dropout":
        enc.drop.train()
    elif reason == "autocast":
        context = torch.autocast(device_type="cpu")
    elif reason == "noncontiguous":
        x = x.transpose(1, 2).contiguous().transpose(1, 2)
    elif reason == "dtype":
        x, q = x.to(torch.bfloat16), q.to(torch.bfloat16)
    elif reason == "non_cpu":
        x, mask, q, cat = [a.to("meta") for a in (x, mask, q, cat)]
        monkeypatch.setattr(torch, "is_autocast_enabled", lambda *_: pytest.fail("non-CPU invoked CPU autocast guard"))
    elif reason == "budget":
        monkeypatch.setattr(research, "_MAX_TEMP_BYTES", 1)
    elif reason == "digest_collision":
        q[1, 1] = 4.0

        def collide(*_):
            digests.append(True)
            return b"forced collision"

        monkeypatch.setattr(research, "_row_key", collide)
    with torch.set_grad_enabled(reason == "grad_enabled"), context:
        output = research.encode_eval_peers(enc, x, mask, q, cat, chunk=8,
                                            model_training=reason == "model_training")
    assert enc.calls == [4]
    assert output is q
    if reason == "digest_collision":
        assert digests == [True, True]


def test_compiler_flag_routes_native_without_hashing(monkeypatch):
    enc = _Recorder().eval()
    inputs = _inputs(n=4)
    observed = []
    native = enc.encode

    def capture(*args, **kwargs):
        observed.append(args)
        return native(*args, **kwargs)

    monkeypatch.setattr(enc, "encode", capture)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(research, "_representatives", lambda *_: pytest.fail("compiler flag reached hashing"))
    with torch.no_grad():
        output = research.encode_eval_peers(enc, *inputs, chunk=8, model_training=False)
    assert enc.calls == [4]
    assert all(a is b for a, b in zip(observed[0], inputs, strict=True))
    assert output is inputs[2]


def test_chunk_local_reuse_preserves_order_without_cross_call_cache():
    enc = _Recorder().eval()
    x, mask, q, cat = tensors = _inputs(n=6)
    q[:, 0] = torch.tensor([0, 1, 0, 1, 2, 1.0])
    with torch.no_grad():
        first = research.encode_eval_peers(enc, *tensors, chunk=3, model_training=False)
        q[1, 0] = 19.0
        second = research.encode_eval_peers(enc, *tensors, chunk=3, model_training=False)
    assert enc.calls == [2, 2, 2, 2]
    assert first[1, 0] == 1.0
    assert torch.equal(second, q)


def test_only_opt_in_full_hybrid_peer_call_changes_work(inputs, monkeypatch):
    cfg, raw = inputs
    net = Net(cfg, lookback=64).eval()
    tb = batch_to_torch(raw, "cpu")
    assert tb["tgt_x"].shape[0] >= 2
    tb = {k: v[:1].expand_as(v).contiguous() for k, v in tb.items()}
    b, n = tb["ctx_mask"].shape[:2]
    assert n > 1
    before = set(net.state_dict())
    with torch.no_grad():
        net.hybrid_shape.weight.normal_(0, 0.05)
        net.fusion.mlp2.weight.normal_(0, 0.05)
    calls = []
    original = net.encoder.encode

    def trace(*args, **kw):
        calls.append(args[0].shape[0])
        return original(*args, **kw)

    monkeypatch.setattr(net.encoder, "encode", trace)
    with torch.no_grad():
        assert not net._research_deduplicate_eval_peers
        native = net(tb)
        assert calls == [b, b * n]
        calls.clear()
        net._research_deduplicate_eval_peers = True
        dedup = net(tb)
    assert len(calls) == 2 and calls[0] == b and 1 <= calls[1] <= n
    assert set(net.state_dict()) == before
    for key in ("logits", "mu", "sigma", "scale_mult"):
        assert torch.equal(native[key], dedup[key]), key
    for key in ("gate", "n_pooled"):
        assert torch.equal(native["diag"][key], dedup["diag"][key]), key
