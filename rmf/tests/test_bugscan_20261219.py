import math

import pytest
import torch

from rmf.fast_crps import _gpd_tail_crps




def test_gpd_tail_preserves_python_scalar_precision():
    # At q0 == y, the tail integral reduces to t0**2 * scale / (2 - xi).
    q = torch.tensor(1., dtype=torch.float64)
    scale, xi = .123456789123, .21
    got = _gpd_tail_crps(.1, q, q, scale, xi)
    assert got.item() == pytest.approx(.01 * scale / (2. - xi), rel=1.e-14, abs=0.)


def test_gpd_tail_keeps_input_device_dtype_and_gradient():
    y = torch.tensor([-1.0, 0.2, 2.0], requires_grad=True)
    out = _gpd_tail_crps(0.05, torch.tensor(0.5), y, torch.tensor(0.3), torch.tensor(0.1))
    assert out.dtype == y.dtype and out.device == y.device
    out.sum().backward()
    assert torch.isfinite(y.grad).all()
