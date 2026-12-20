"""CPU parity and AMD DirectML compatibility for isolated experiment only.

GPU smoke tests deliberately run before CPU autograd in this test module.
Torch 2.4.1 / torch-directml 0.2.5 can fail to initialise GPU autograd
ready-queues when a CPU backward ran earlier in the same Python process.
The actual DirectML trainer succeeds with isolated processes.
"""
from __future__ import annotations

import os
import numpy as np
import pytest
import torch

from rmf.horizon_loss import horizon_loss_mean
from rmf.directml_optim import DirectMLAdamW
from rmf.models.net import effective_scale
from rmf.trainer import _checkpoint_cpu_safe, _mixture_arrays


def _amd():
    dml = pytest.importorskip("torch_directml")
    if dml.device_count() <= 0 or "AMD" not in dml.device_name(0):
        pytest.skip("requires AMD DirectML GPU at index 0")
    return dml.device(0)


@pytest.mark.skipif(os.environ.get("RMF_DML_GPU_TESTS") != "1",
                    reason="GPU tests are opt-in; run in an isolated process to avoid DML autograd queue issues")
def test_amd_directml_mask_backward_and_safe_checkpoint(tmp_path):
    dev = _amd()
    per = torch.randn((4, 3)).to(dev).detach().requires_grad_(True)
    mask = torch.tensor([[True, False, True]] * 4).to(dev)
    out = horizon_loss_mean(per, mask, torch.zeros((4, 3, 2)).to(dev), 0.0)
    out.backward()
    assert torch.isfinite(per.grad).all().item()
    safe = _checkpoint_cpu_safe({"per": per.detach(), "grad": per.grad})
    path = tmp_path / "directml_safe.pt"
    torch.save(safe, path)
    check = torch.load(path, weights_only=True)
    assert check["per"].device.type == "cpu"
    np.testing.assert_array_equal(check["per"].numpy(), per.detach().cpu().numpy())


@pytest.mark.skipif(os.environ.get("RMF_DML_GPU_TESTS") != "1",
                    reason="GPU tests are opt-in; run in an isolated process to avoid DML autograd queue issues")
def test_amd_directml_selection_numpy_and_effective_scale():
    dev = _amd()
    out = {
        "logits": torch.randn((2, 3, 4), device=dev),
        "mu": torch.randn((2, 3, 4), device=dev),
        "sigma": torch.full((2, 3, 4), 0.8, device=dev),
        "scale_mult": torch.full((2, 3), 1.2, device=dev),
    }
    weights, loc, scale = _mixture_arrays(out, {})
    assert weights.shape == (2, 3, 4) and weights.dtype == np.float64
    np.testing.assert_allclose(weights.sum(-1), 1.0, atol=1e-12)
    assert np.isfinite(loc).all() and np.isfinite(scale).all()
    phys = effective_scale({"scale": np.ones((2, 3), dtype=np.float64)}, out)
    np.testing.assert_allclose(phys, 1.2, atol=1e-6)


@pytest.mark.skipif(os.environ.get("RMF_DML_GPU_TESTS") != "1", reason="requires opt-in AMD DirectML")
@pytest.mark.filterwarnings("error:The operator .*will fall back")
def test_amd_adamw_matches_cpu_and_accepts_original_checkpoint(tmp_path):
    device = _amd()
    initial = torch.tensor([0.625, -0.25, 0.75])
    cpu_param = torch.nn.Parameter(initial.clone())
    gpu_param = torch.nn.Parameter(initial.to(device))
    kwargs = {"lr": 0.003, "betas": (0.85, 0.99), "weight_decay": 0.03}
    cpu = torch.optim.AdamW([cpu_param], **kwargs)
    gpu = DirectMLAdamW([gpu_param], **kwargs)
    for i in range(8):
        gradient = torch.tensor([0.2 * (i - 4), -0.3, 0.12 * (i % 2)])
        cpu_param.grad = gradient
        gpu_param.grad = gradient.to(device)
        cpu.step()
        gpu.step()
        torch.testing.assert_close(gpu_param.detach().cpu(), cpu_param.detach(), atol=1e-6, rtol=1e-6)
        for key in ("exp_avg", "exp_avg_sq"):
            assert gpu.state[gpu_param][key].device == device
            torch.testing.assert_close(gpu.state[gpu_param][key].cpu(), cpu.state[cpu_param][key], atol=1e-6, rtol=1e-6)
        if i == 3:
            path = tmp_path / "adamw.pt"
            torch.save(cpu.state_dict(), path)
            with torch.no_grad():
                gpu_param.copy_(cpu_param.to(device))
            gpu.load_state_dict(torch.load(path, weights_only=True))
    assert gpu.state[gpu_param]["step"].item() == 8


def test_bool_mask_cast_keeps_cpu_default_loss_and_gradient():
    x = torch.tensor([[1., 2., 3.], [4., 5., 6.]], requires_grad=True)
    mask = torch.tensor([[True, False, True], [False, True, True]])
    q = torch.zeros((2, 3, 2))
    expected = (x * mask).sum() / mask.sum().clamp_min(1)
    actual = horizon_loss_mean(x, mask, q, 0)
    assert torch.equal(actual, expected)
    actual.backward()
    assert torch.equal(x.grad, mask.float() / mask.sum())


def test_checkpoint_cpu_conversion_is_safe_and_nonmutating(tmp_path):
    source = {"weights": {"a": torch.randn(2, 3)},
              "optimizer": {"steps": [torch.arange(4), (torch.ones(1),)]}}
    cpu = _checkpoint_cpu_safe(source)
    assert cpu["weights"]["a"].data_ptr() != source["weights"]["a"].data_ptr()
    torch.save(cpu, tmp_path / "safe.pt")
    restored = torch.load(tmp_path / "safe.pt", weights_only=True)
    assert torch.equal(restored["weights"]["a"], source["weights"]["a"])


@pytest.mark.skipif(os.environ.get("RMF_DML_GPU_TESTS") != "1", reason="isolated DirectML process")
@pytest.mark.filterwarnings("error:The operator .*will fall back")
def test_directml_numerical_parity():
    from rmf.dist import gmm_crps, gmm_nll
    from rmf.models.dir_extras import spectral_features
    from rmf.models.persistent_scale import persistent_scale
    from rmf.models.regime_head import gmm_quantiles
    from rmf.shash import project_mixture

    dev = _amd()
    gen = torch.Generator().manual_seed(11)
    x = torch.randn(8, 64, generator=gen)
    mask = torch.rand(8, 64, generator=gen) > .1
    logits = torch.randn(8, 4, generator=gen)
    mu = torch.randn(8, 4, generator=gen)
    sigma = torch.rand(8, 4, generator=gen) + .1
    y = x[:, 0]

    def compare(fn, *values):
        def compute(device):
            args = [v.to(device).detach().requires_grad_() for v in values]
            result = fn(*args)
            return [t.detach().cpu() for t in (result, *torch.autograd.grad(result.sum(), args))]
        got, expected = compute(dev), compute("cpu")
        for a, b in zip(got, expected, strict=True):
            torch.testing.assert_close(a, b, atol=5e-6, rtol=2e-5)

    # Include nonzero peak component indices, which gather(-1) misread as zero.
    for score in (gmm_nll, gmm_crps):
        compare(score, logits, mu, sigma, y)
    compare(lambda *a: sum(project_mixture(*a)), logits, mu, sigma, .1 * y)
    for centres in ([-50., 50.], [-80., -60., 40., 60.]):
        m = torch.tensor([centres])
        compare(lambda l, a, s: gmm_quantiles(l, a, s, l.new_tensor([.5])),
                torch.zeros_like(m), m, torch.ones_like(m))

    for n in (31, 64):
        series, valid = x[:, :n], mask[:, :n]
        got = spectral_features(series.to(dev), valid.to(dev)).cpu()
        torch.testing.assert_close(got, spectral_features(series, valid), rtol=1e-5, atol=2e-6)
    q = torch.tensor([[[0., 1.], [1., 5.], [2., 21.]]]).expand(8, 3, 2).clone()
    args = (x[:, :3], y, mask[:, 0], q)
    got = persistent_scale(*(a.to(dev) for a in args), 3.)[0]
    torch.testing.assert_close(got.cpu(), persistent_scale(*args, 3.)[0], atol=2e-6, rtol=1e-5)
