"""Device policy: explicit names only, real verification, no silent fallback.

GPU tests are not skipped: on a machine without the requested device they fail (that is the policy).
"""
from __future__ import annotations

import importlib.util

import pytest
import torch

from rmf import device as dev_mod
from rmf.device import DeviceError, device_report, resolve_device


@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize("name", ["cpu", "cuda"])
def test_device_probe_is_independent_of_outer_context(name, context):
    with context(), torch.autocast(name):
        before = torch.is_inference_mode_enabled()
        assert resolve_device(name).type == name
        assert not torch.is_grad_enabled() and torch.is_inference_mode_enabled() == before
        assert torch.is_autocast_enabled(name)


def test_cpu_resolves_and_computes():
    d = resolve_device("cpu")
    assert d.type == "cpu"
    assert float((torch.ones(3, device=d) * 2).sum()) == 6.0


@pytest.mark.parametrize("bad", ["auto", "", "gpu", "cuda:0", "CUDA", "mps", None, 3])
def test_unknown_names_rejected_no_auto(bad):
    with pytest.raises(ValueError):
        resolve_device(bad)


def test_cuda_resolves_verifies_and_runs_real_work():
    d = resolve_device("cuda")
    assert d.type == "cuda"
    a = torch.randn(64, 64, device=d)
    out = (a @ a.T).sum()
    torch.cuda.synchronize()
    assert torch.isfinite(out.cpu())
    # a real training step really runs on the GPU
    lin = torch.nn.Linear(8, 8).to(d)
    loss = lin(torch.randn(16, 8, device=d)).pow(2).mean()
    loss.backward()
    assert lin.weight.grad.device.type == "cuda"


def test_cuda_driver_initialization_error_has_device_type(monkeypatch):
    def unavailable():
        raise RuntimeError("driver init")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", unavailable)
    with pytest.raises(DeviceError, match="driver init"):
        resolve_device("cuda")


def test_cuda_unavailable_raises_not_falls_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(DeviceError):
        resolve_device("cuda")


def test_directml_missing_raises_or_verifies():
    if importlib.util.find_spec("torch_directml") is None:
        with pytest.raises(DeviceError):
            resolve_device("directml")
    else:  # installed: it must produce a verified device
        assert resolve_device("directml") is not None


def test_verification_failure_is_an_error():
    """A device that cannot hold/return the matmul result (meta tensors have no data) must not pass verification."""
    with pytest.raises(DeviceError):
        dev_mod._verify_matmul(torch.device("meta"))


def test_verification_detects_wrong_results(monkeypatch):
    real_matmul = torch.Tensor.__matmul__
    # corrupt only the device-side product (the one that requires grad), the CPU reference stays exact
    monkeypatch.setattr(torch.Tensor, "__matmul__",
                        lambda a, b: real_matmul(a, b) + (1.0 if a.requires_grad else 0.0))
    with pytest.raises(DeviceError):
        dev_mod._verify_matmul(torch.device("cpu"))


def test_device_report_cpu_fields():
    rep = device_report("cpu")
    for k in ("device", "type", "torch_version", "hip_version", "python", "name", "peak_memory_bytes"):
        assert k in rep
    assert rep["type"] == "cpu" and rep["torch_version"] == torch.__version__
    assert type(rep["torch_version"]) is str


def test_device_report_cuda_fields_and_peak_memory_tracking():
    d = resolve_device("cuda")
    dev_mod.reset_peak_memory(d)
    base = device_report(d)["peak_memory_bytes"]
    x = torch.empty(32 * 1024 * 1024, dtype=torch.float32, device=d)       # 128 MiB
    x.fill_(1.0)
    torch.cuda.synchronize()
    rep = device_report(d)
    assert rep["type"] == "cuda" and rep["name"]
    assert rep["peak_memory_bytes"] >= base + 128 * 1024 * 1024 - 1
    assert rep["total_memory_bytes"] > 4 * 1024 ** 3
    assert rep["hip_version"] or rep["cuda_version"]
    assert rep["torch_version"] == torch.__version__
    del x
    dev_mod.reset_peak_memory(d)
    assert device_report(d)["peak_memory_bytes"] < rep["peak_memory_bytes"]
