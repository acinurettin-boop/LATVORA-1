"""First-order contract for a zero-row relational trunk."""

import os

import pytest
import torch

from rmf.models.xs import RelTrunk


def _check_empty_trunk(device):
    trunk = RelTrunk(5, 8, layers=2, dropout=0.25).to(device=device, dtype=torch.float32).train()
    trunk.layers[0].weight.requires_grad_(False)
    x = torch.empty((0, 5), device=device, dtype=torch.float32, requires_grad=True)
    rng = torch.get_rng_state().clone()
    y = trunk(x)
    assert y.shape == (0, 8) and y.device == device and y.dtype == torch.float32 and y.requires_grad
    assert torch.equal(torch.get_rng_state(), rng)
    torch.autograd.backward(y, torch.empty((0, 8), device=device, dtype=torch.float32))
    assert torch.equal(torch.get_rng_state(), rng)
    assert x.grad is not None and x.grad.shape == x.shape and x.grad.device == device
    for name, parameter in trunk.named_parameters():
        if name == "layers.0.weight":
            assert parameter.grad is None
        else:
            gradient = parameter.grad
            assert gradient is not None and gradient.shape == parameter.shape and gradient.device == device
            assert gradient.dtype == parameter.dtype
            words = gradient.detach().cpu().contiguous().view(torch.int32)
            assert torch.equal(words, torch.zeros(parameter.shape, dtype=torch.int32))


def test_cpu_empty_xs_trunk_first_order():
    _check_empty_trunk(torch.device("cpu"))


@pytest.mark.skipif(os.environ.get("RMF_DML_GPU_TESTS") != "1",
                    reason="requires opt-in DirectML in an isolated process")
@pytest.mark.filterwarnings("error:The operator .*will fall back")
def test_amd_directml_empty_xs_trunk_first_order():
    dml = pytest.importorskip("torch_directml")
    if dml.device_count() <= 0 or "AMD" not in dml.device_name(0):
        pytest.skip("requires AMD DirectML GPU at index 0")
    _check_empty_trunk(dml.device(0))
