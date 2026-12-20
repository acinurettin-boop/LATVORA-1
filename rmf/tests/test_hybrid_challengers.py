"""No-leakage synthetic tests for optional small MoE/MLP/XGBoost challengers."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from rmf.models.regime_experts import RegimeExperts




def _training(n=420):
    rng = np.random.default_rng(11)
    x = rng.standard_normal((n, 6))
    y = 0.6 * x[:, 2] - 0.3 * x[:, 3] + rng.normal(0, 0.03, n)
    times = np.arange(n, dtype=np.int64) * 86_400_000_000_000 + pd.Timestamp(
        "2018-01-01", tz="UTC").value
    return (x, y, times, times + 5 * 86_400_000_000_000)


def test_moe_zero_peer_residual_rng_isolation_and_bounded():
    torch.manual_seed(102)
    before = torch.get_rng_state().clone()
    model = RegimeExperts(input_dim=6, mode="experts", seed=17)
    torch.testing.assert_close(before, torch.get_rng_state())
    x = torch.randn(8, 6)
    y, gate = model(x, with_gate=True)
    torch.testing.assert_close(y, model.shared(x[:, :2]).squeeze(-1), atol=0, rtol=0)
    assert gate.shape == (8, 2)
    torch.testing.assert_close(gate.sum(-1), torch.ones(8))
    assert model.parameter_count() < 1000
    with torch.no_grad():
        model.expert_layers[0][-1].bias.fill_(9.0)
    y_after = model(x)
    assert torch.max(torch.abs(y_after - model.shared(x[:, :2]).squeeze(-1))) <= 0.35 + 1e-6
    with pytest.raises(ValueError, match="nonfinite"):
        model(torch.full((1, 6), float("nan")))
    absent = model(x, peer_valid=torch.zeros(8, dtype=torch.bool))
    torch.testing.assert_close(absent, model.shared(x[:, :2]).squeeze(-1),
                               atol=0, rtol=0)
    with pytest.raises(ValueError, match="peer_valid"):
        model(x, peer_valid=torch.ones(8))


def test_mlp_and_experts_receive_gradients_but_own_has_no_router():
    x = torch.randn(7, 6)
    for mode in ("own", "mlp", "experts"):
        model = RegimeExperts(input_dim=6, mode=mode, seed=41)
        assert model(x).shape == (7,)
        model(x).square().mean().backward()
        assert model.shared.weight.grad is not None
        if mode == "experts":
            assert model.router is not None
        if mode == "own":
            assert model.router is None and not model.expert_layers
















