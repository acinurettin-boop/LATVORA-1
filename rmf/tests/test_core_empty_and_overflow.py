"""Numerical edge cases shared by the direction and scale encoders."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rmf import labels as L
from rmf.models.dir_core import xs_spectral_state
from rmf.models.latent_set import MaskedMHA, masked_softmax
from rmf.models.scale_encoder import _Attention


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("layer,with_mask", [(MaskedMHA, True), (_Attention, True), (_Attention, False)])
@pytest.mark.parametrize("learn_bias", [False, True])
def test_empty_attention_is_per_query_and_per_head(device, layer, with_mask, learn_bias):
    torch.manual_seed(23)
    net = layer(4, 2).to(device)
    q = torch.randn(2, 3, 4, device=device, requires_grad=True)
    x = torch.randn(2, 2, 4, device=device, requires_grad=True)
    key = torch.tensor([[True, False], [True, True]], device=device) if with_mask else None
    bias = torch.zeros(2, 2, 3, 2, device=device)
    bias[0, :, 0, :1 if with_mask else 2] = -torch.inf
    bias[1, 1, 1] = -torch.inf
    bias.requires_grad_(learn_bias)
    out = net(q, x, key, bias)
    assert torch.equal(out[0, 0], torch.zeros_like(out[0, 0]))
    assert torch.isfinite(out).all()
    assert out[1, 1].abs().sum() > 0
    torch.testing.assert_close(out[:, 2], net(q, x, key)[:, 2], atol=1e-6, rtol=1e-5)
    out[0, 0].sum().backward()
    for t in [q, x, *net.parameters(), *([bias] if learn_bias else [])]:
        assert t.grad is not None and torch.equal(t.grad, torch.zeros_like(t))


def test_mixed_attention_bias_preserves_value_dtype_and_gradient():
    net = MaskedMHA(4, 2)
    x = torch.randn(2, 3, 4)
    valid = torch.ones(2, 3, dtype=torch.bool)
    bias = torch.zeros(3, 3, dtype=torch.double, requires_grad=True)
    out = net(x, x, valid, bias)
    torch.testing.assert_close(out, net(x, x, valid))
    out.sum().backward()
    assert torch.isfinite(bias.grad).all()


def test_masked_softmax_double_precision_and_jacobian():
    valid = torch.tensor([[True, False, True]])
    x = torch.tensor([[1.e9, 0., 1.e9 + 1]], dtype=torch.double)
    expected = x.masked_fill(~valid, -torch.inf).softmax(-1)
    torch.testing.assert_close(masked_softmax(x, valid), expected, rtol=1e-14, atol=0.)
    scores = torch.tensor([[.2, -.4, .1]], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda v: masked_softmax(v, valid), scores)


@pytest.mark.parametrize("nc,length", [(0, 30), (8, 0), (8, 30)])
def test_zero_energy_has_no_spectral_evidence(nc, length):
    z = torch.zeros(2, nc, length)
    a, r = xs_spectral_state(z, torch.ones_like(z, dtype=torch.bool),
                             torch.ones(2, nc, dtype=torch.bool), 30)
    assert torch.equal(a, torch.zeros(2)) and torch.equal(r, torch.zeros(2))


def _stream(times):
    t = np.asarray(times, dtype=np.int64)
    return SimpleNamespace(close_time=t, available=t, bar_seconds=1.,
                           logc=np.arange(len(t), dtype=float), ohlc_present=np.ones(len(t), bool))


CFG = L.LabelConfig(3., 0.)
CLOSE = L.ExecutionConfig(0., "close")
MAX = 2**63 - 1


def test_latency_never_wraps_back_to_a_past_entry():
    s = _stream([0, 10, 20])
    y, ok, j = L.execution_labels_batch(s, [-1, MAX], 1, CFG, L.ExecutionConfig(1e-9, "close"))
    assert j.tolist() == [0, -1] and ok.tolist() == [[True], [False]]
    assert y.tolist() == [[1.], [0.]]
    assert L.execution_label(s, 0, 1, CFG, L.ExecutionConfig(1e300, "close"))["entry_k"] == -1


def test_execution_exit_index_does_not_wrap():
    s = _stream([0, 10, 20])
    y, ok, j = L.execution_labels_batch(s, 10, [1, MAX], CFG, CLOSE)
    assert j.tolist() == [1] and ok.tolist() == [[True, False]]
    assert y.tolist() == [[1., 0.]]
    assert L.execution_label(s, 10, MAX, CFG, CLOSE)["exit_k"] == MAX + 1


def test_execution_open_before_int64_min_does_not_hide_a_later_bar():
    s = _stream([-MAX, 0, 10])
    op = L.execution_label(s, -10**9, 1, CFG, L.ExecutionConfig(0., "open"), log_open=s.logc)
    assert op["valid"] and op["entry_k"] == 1
    s = _stream([-MAX, 10, 11])
    assert L.execution_label(s, -MAX, 1, L.LabelConfig(1e12, 0.), CLOSE)["valid"]
    assert not L.execution_label(s, -MAX, 1, CFG, CLOSE)["valid"]


@pytest.mark.parametrize("arg", [True, 1.5, np.uint64(2**63)])
def test_execution_scalar_indices_follow_the_vector_contract(arg):
    s = _stream([0, 10, 20])
    with pytest.raises(ValueError):
        L.execution_label(s, 0, arg, CFG, CLOSE)
    with pytest.raises(ValueError):
        L.execution_label(s, arg, 1, CFG, CLOSE)


def test_constant_peers_cannot_invent_a_factor_from_rounding_noise():
    z = torch.full((2, 8, 30), .1)
    z[1, 0] = torch.arange(30.)
    mask = torch.ones_like(z, dtype=torch.bool)
    mask[:, 1:, ::4] = False
    a, r = xs_spectral_state(z, mask, torch.ones(2, 8, dtype=torch.bool), 30)
    assert torch.equal(a, torch.zeros_like(a))
    assert torch.equal(r, torch.zeros_like(r))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_rnad_keeps_the_wrong_direction_gradient_past_square_overflow(dtype):
    from rmf.trainer import _rnad_direction_loss
    target = torch.tensor([torch.finfo(dtype).max, -torch.finfo(dtype).max], dtype=dtype)
    mean = torch.tensor([-.1, .1], dtype=dtype, requires_grad=True)
    loss = _rnad_direction_loss(mean, target, torch.ones_like(mean), .25, .05)
    expected = torch.nn.functional.softplus(-target.sign() * mean / .05).mean()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, mean)[0], torch.autograd.grad(expected, mean)[0])


def test_execution_matching_across_signed_timestamp_range_and_exact_purge():
    ps = _stream([-MAX, 0, 1, 2])
    latency = 2**63 / 1e9
    ex = L.ExecutionConfig(latency, "close")
    out = L.execution_label(ps, -MAX, 1, CFG, ex)
    assert out["entry_k"] == 2 and out["valid"]
    assert not L.execution_label(ps, -MAX, 1, CFG, ex, exit_before_ns=2)["valid"]
    assert not L.execution_label(ps, 0, 1, CFG, ex)["valid"]
