"""CPU layout optimization preserves convolution, gradients, RNG and old artifacts."""
import copy

import pytest
import torch
import torch.nn.functional as F

from rmf.models.encoder_tcn import CausalConv


def reference(conv, x):
    xp = F.pad(x.transpose(1, 2).contiguous(), (conv.pad, 0))
    return F.conv1d(xp, conv.conv1d_weight().contiguous(), conv.bias,
                    dilation=conv.dilation).transpose(1, 2).contiguous()


@pytest.mark.parametrize("shape", [(0, 7, 8), (1, 1, 1), (7, 13, 8), (16, 64, 32)])
@pytest.mark.parametrize("kernel,dilation", [(1, 1), (3, 1), (3, 8), (5, 32)])
@pytest.mark.parametrize("strided", [False, True])
def test_cpu_layout_matches_conv1d_and_all_gradients(shape, kernel, dilation, strided):
    torch.manual_seed(23)
    n, length, d = shape
    conv = CausalConv(d, kernel, dilation)
    old = copy.deepcopy(conv)
    raw = torch.randn(n, length * (2 if strided else 1), d)
    x = (raw[:, ::2] if strided else raw).detach().requires_grad_(True)
    x_ref = x.detach().clone().requires_grad_(True)
    state = torch.get_rng_state().clone()
    actual, expected = conv(x), reference(old, x_ref)
    assert actual.is_contiguous()
    assert torch.equal(state, torch.get_rng_state())
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-6)
    grad = torch.randn_like(actual)
    actual.backward(grad); expected.backward(grad)
    for a, b in [(x.grad, x_ref.grad), (conv.weight.grad, old.weight.grad), (conv.bias.grad, old.bias.grad)]:
        torch.testing.assert_close(a, b, rtol=3e-5, atol=3e-4)
    assert list(conv.state_dict()) == ["weight", "bias"]


@pytest.mark.parametrize("kind", ["float64", "no_mkldnn", "autocast", "legacy"])
def test_fallbacks_keep_original_path(kind, monkeypatch):
    torch.manual_seed(47)
    conv = CausalConv(8, 3, 4, legacy_cpu=kind == "legacy")
    x = torch.randn(3, 17, 8)
    if kind == "float64":conv, x = conv.double(), x.double()
    if kind == "no_mkldnn":monkeypatch.setattr(torch.backends.mkldnn, "enabled", False)
    def forbidden(*args, **kwargs):raise AssertionError("unsupported CPU fast path")
    monkeypatch.setattr(F, "conv2d", forbidden)
    with torch.autocast("cpu", enabled=kind == "autocast"):
        actual = conv(x)
        if kind != "legacy":
            torch.testing.assert_close(actual, reference(conv, x), rtol=0, atol=0)
    assert torch.isfinite(actual).all()


def test_gpu_path_does_not_call_conv2d(monkeypatch):
    if not torch.cuda.is_available():pytest.skip("CUDA/ROCm unavailable")
    def forbidden(*args, **kwargs):raise AssertionError("GPU must retain grouped matmul")
    monkeypatch.setattr(F, "conv2d", forbidden)
    conv = CausalConv(8, 3, 4).cuda()
    x = torch.randn(7, 13, 8, device="cuda", requires_grad=True)
    y = conv(x); y.square().mean().backward()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
