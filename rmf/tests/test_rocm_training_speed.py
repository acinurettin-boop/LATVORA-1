"""ROCm staging and causal windows preserve values, learning and fallback paths."""
import copy

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from rmf.models import encoder_tcn
from rmf.models.encoder_tcn import CausalConv, _NarrowLayerNorm, _TCNLayerNorm, grouped_matmul
from rmf.models.net import Net
from rmf.trainer import batch_to_torch
from test_full_hybrid import inputs, OUT


requires_rocm = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(), reason="ROCm unavailable")


@requires_rocm
@pytest.mark.parametrize("seed", [11, 23, 47])
def test_large_tcn_norm_keeps_channel_affine_gradients_and_rng(seed):
    torch.manual_seed(seed)
    norm = _TCNLayerNorm(32, eps=3e-5).cuda()
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
        norm.bias.uniform_(-0.1, 0.1)
    x = torch.randn(521, 64, 32, device="cuda")
    x[0].fill_(0.25)
    x[1].mul_(1e-4).add_(0.25)
    x.requires_grad_()
    rng = torch.cuda.get_rng_state()
    actual = norm(x)
    expected = torch.nn.LayerNorm.forward(norm, x)
    assert torch.equal(torch.cuda.get_rng_state(), rng)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    dy = torch.randn_like(actual) / (x.shape[0] * x.shape[1])
    args = x, norm.weight, norm.bias
    first_order = torch.autograd.grad(actual, args, dy, retain_graph=True)
    first_order_ref = torch.autograd.grad(expected, args, dy, retain_graph=True)
    for first, second in zip(first_order, first_order_ref):
        torch.testing.assert_close(first, second, rtol=2e-4, atol=1e-7)
    gradients = torch.autograd.grad(actual, args, dy, create_graph=True)
    reference = torch.autograd.grad(expected, args, dy, create_graph=True)
    for first, second in zip(gradients, reference):
        torch.testing.assert_close(first, second, rtol=2e-4, atol=1e-7)
    hessian = torch.autograd.grad(gradients[0].square().sum(), x)[0]
    ref_hessian = torch.autograd.grad(reference[0].square().sum(), x)[0]
    torch.testing.assert_close(hessian, ref_hessian, rtol=2e-4, atol=1e-7)
    assert list(norm.state_dict()) == ["weight", "bias"]


@requires_rocm
@pytest.mark.parametrize("fallback", ["small", "eval", "no_grad", "float64", "nvidia", "autocast", "new_runtime", "jvp"])
def test_large_tcn_norm_fallbacks_keep_layernorm(fallback, monkeypatch):
    from contextlib import nullcontext

    norm = _TCNLayerNorm(32).cuda()
    x = torch.randn(32 if fallback == "small" else 512, 64, 32, device="cuda")
    if fallback == "eval":
        norm.eval()
    if fallback == "float64":
        norm, x = norm.double(), x.double()
    if fallback == "nvidia":
        monkeypatch.setattr(torch.version, "hip", None)
    if fallback == "new_runtime":
        monkeypatch.setattr(encoder_tcn, "_NARROW_ROCM_LAYER_NORM", False)

    def forbidden(*args, **kwargs):
        raise AssertionError("fallback must keep the original LayerNorm")

    monkeypatch.setattr(_NarrowLayerNorm, "apply", forbidden)
    if fallback == "jvp":
        tangent = torch.randn_like(x)
        actual = torch.func.jvp(norm, (x,), (tangent,))
        expected = torch.func.jvp(lambda t: torch.nn.LayerNorm.forward(norm, t), (x,), (tangent,))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return
    context = (torch.no_grad() if fallback == "no_grad" else
               torch.autocast("cuda", dtype=torch.float16) if fallback == "autocast" else nullcontext())
    with context:
        torch.testing.assert_close(norm(x), torch.nn.LayerNorm.forward(norm, x), rtol=0, atol=0)


def old_conv(self, x):
    length = x.shape[1]
    xp = F.pad(x, (0, 0, self.pad, 0))
    taps = [xp[:, k * self.dilation:k * self.dilation + length] for k in range(self.kernel)]
    return grouped_matmul(torch.cat(taps, -1), self.weight, self.bias, self.legacy_cpu)


@requires_rocm
@pytest.mark.parametrize("shape", [(0, 7, 8), (16, 64, 32), (257, 1, 8), (257, 13, 8), (512, 64, 32)])
@pytest.mark.parametrize("kernel,dilation", [(1, 1), (3, 1), (3, 8), (5, 32)])
def test_causal_windows_values_gradients_and_rng(shape, kernel, dilation):
    torch.manual_seed(23)
    conv = CausalConv(shape[-1], kernel, dilation).cuda()
    old = copy.deepcopy(conv)
    n, length, width = shape
    x = torch.randn(n, length * 2, width, device="cuda")[:, ::2].detach().requires_grad_(True)
    ref = x.detach().clone().requires_grad_(True)
    rng = torch.cuda.get_rng_state()
    actual, expected = conv(x), old_conv(old, ref)
    trimmed = n >= 256 and 0 < length <= conv.pad
    torch.testing.assert_close(actual, expected, rtol=2e-5 if trimmed else 0, atol=2e-6 if trimmed else 0)
    assert torch.equal(rng, torch.cuda.get_rng_state())
    dy = torch.randn_like(actual)
    actual.backward(dy); expected.backward(dy)
    for a, b in [(x.grad, ref.grad), (conv.weight.grad, old.weight.grad), (conv.bias.grad, old.bias.grad)]:
        torch.testing.assert_close(a, b, rtol=3e-5, atol=3e-4)
    if trimmed:
        first = max(0, kernel - 1 - (length - 1) // dilation)
        assert torch.count_nonzero(conv.weight.grad[:first * width]) == 0
    assert list(conv.state_dict()) == ["weight", "bias"]


@requires_rocm
@pytest.mark.parametrize("legacy", [True, False])
def test_double_precision_and_legacy_windows(legacy):
    conv = CausalConv(3, 3, 2, legacy_cpu=legacy).double().cuda()
    x = torch.randn(257, 7, 3, device="cuda", dtype=torch.float64, requires_grad=True)
    actual, expected = conv(x), old_conv(conv, x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    a = torch.autograd.grad(actual.square().sum(), x, create_graph=True)[0]
    b = torch.autograd.grad(expected.square().sum(), x, create_graph=True)[0]
    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    aa = torch.autograd.grad(a.square().sum(), x)[0]
    bb = torch.autograd.grad(b.square().sum(), x)[0]
    torch.testing.assert_close(aa, bb, rtol=1e-11, atol=1e-11)


@requires_rocm
def test_legacy_cpu_contraction_preserves_the_selected_rocm_path():
    torch.manual_seed(47)
    reference = CausalConv(8, 3, 32).cuda()
    candidate = CausalConv(8, 3, 32, legacy_cpu=True, legacy_rocm=False).cuda()
    candidate.load_state_dict(reference.state_dict(), strict=True)
    x = torch.randn(257, 64, 8, device="cuda", requires_grad=True)
    expected, actual = reference(x), candidate(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    dy = torch.randn_like(actual)
    expected_grad = torch.autograd.grad(expected, (x, reference.weight, reference.bias), dy)
    actual_grad = torch.autograd.grad(actual, (x, candidate.weight, candidate.bias), dy)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


@requires_rocm
@pytest.mark.parametrize("path", ["nvidia", "autocast"])
def test_zero_tap_optimization_leaves_other_gpu_paths_unchanged(path, monkeypatch):
    from contextlib import nullcontext
    conv = CausalConv(8, 5, 32).cuda()
    x = torch.randn(257, 13, 8, device="cuda", requires_grad=True)
    if path == "nvidia":
        monkeypatch.setattr(torch.version, "hip", None)
    with torch.autocast("cuda", dtype=torch.float16) if path == "autocast" else nullcontext():
        actual, expected = conv(x), old_conv(conv, x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        a = torch.autograd.grad(actual.square().mean(), (x, conv.weight, conv.bias), retain_graph=True)
        b = torch.autograd.grad(expected.square().mean(), (x, conv.weight, conv.bias))
    for left, right in zip(a, b): torch.testing.assert_close(left, right, rtol=3e-5, atol=3e-5)


@requires_rocm
@pytest.mark.parametrize("fail_pin", [False, True])
def test_large_packed_transfer_is_exact_and_owns_async_storage(inputs, monkeypatch, fail_pin):
    _, raw = inputs
    raw = dict(raw)
    raw["ctx_x"] = np.tile(raw["ctx_x"], (1, 32, 1, 1))
    assert raw["ctx_x"].nbytes > 1024 * 1024
    original = torch.empty
    pins = []
    def empty(*args, **kwargs):
        if kwargs.get("pin_memory"):
            pins.append(True)
            if fail_pin:raise RuntimeError("test pin allocation unavailable")
        return original(*args, **kwargs)
    monkeypatch.setattr(torch, "empty", empty)
    batches = []
    for value in range(12):
        raw["ctx_x"].fill(value)
        batches.append(batch_to_torch(raw, "cuda"))
    raw["ctx_x"].fill(-999)
    assert pins
    for value, batch in enumerate(batches):
        for key, actual in batch.items():
            expected = torch.full_like(actual, value) if key == "ctx_x" else torch.from_numpy(np.ascontiguousarray(raw[key])).cuda()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def test_cpu_transfer_never_pins(inputs, monkeypatch):
    _, raw = inputs
    original = torch.empty
    def empty(*args, **kwargs):
        assert not kwargs.get("pin_memory")
        return original(*args, **kwargs)
    monkeypatch.setattr(torch, "empty", empty)
    for key, value in batch_to_torch(raw, "cpu").items():
        torch.testing.assert_close(value, torch.from_numpy(np.ascontiguousarray(raw[key])), rtol=0, atol=0)


@requires_rocm
@pytest.mark.parametrize("seed", [11, 23, 47])
def test_full_hybrid_large_context_keeps_dropout_outputs_and_gradients(inputs, monkeypatch, seed):
    cfg, raw = inputs
    raw = dict(raw)
    for key in ["ctx_x", "ctx_mask", "ctx_q", "ctx_cat", "ctx_valid", "econ_excl", "ctx_dt", "ctx_bar",
                "pair_z", "pair_obs", "ctx_scale_state", "fresh_n", "fresh_z", "fresh_sq"]:
        if key in raw:raw[key] = np.tile(raw[key], (1, 32) + (1,) * (raw[key].ndim - 2))
    torch.manual_seed(seed)
    net = Net(cfg, lookback=64, compact_hybrid_context=True).cuda().train()
    with torch.no_grad():
        for p in net.parameters():
            if p.ndim >= 2 and bool((p == 0).all()):p.normal_(0, 0.02)
    other = copy.deepcopy(net)
    batch = batch_to_torch(raw, "cuda")
    state = torch.cuda.get_rng_state()
    actual = net(batch)
    after = torch.cuda.get_rng_state()
    monkeypatch.setattr(CausalConv, "forward", old_conv)
    torch.cuda.set_rng_state(state)
    expected = other(batch)
    assert torch.equal(after, torch.cuda.get_rng_state())
    for key in OUT:torch.testing.assert_close(actual[key], expected[key], rtol=2e-5, atol=2e-6)
    sum(actual[k].square().mean() for k in OUT).backward()
    sum(expected[k].square().mean() for k in OUT).backward()
    for (name, a), (_, b) in zip(net.named_parameters(), other.named_parameters()):
        if a.grad is None:assert b.grad is None, name
        else:torch.testing.assert_close(a.grad, b.grad, rtol=5e-5, atol=1e-6, msg=name)
