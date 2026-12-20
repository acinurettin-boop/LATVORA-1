"""train.horizon_support_cap: overlapping labels of a short span are weighted by their independent windows."""
import pytest
import torch

from rmf.config import ConfigError, config_hash, load_config
from types import SimpleNamespace
from rmf.horizon_loss import horizon_loss_mean, support_weights
from rmf.trainer import artifact_train_section, horizon_support


def _tensors():
    per = torch.tensor([[2.0, 4.0, 6.0], [1.0, 3.0, 9.0]], dtype=torch.float64, requires_grad=True)
    valid = torch.tensor([[True, True, False], [True, False, True]])
    q = torch.tensor([[[1., 1.], [1., 5.], [1., 21.]], [[1., 1.], [1., 5.], [1., 21.]]])
    return per, valid, q


def test_support_weights_count_independent_windows_and_cap():
    h = torch.tensor([1., 5., 21.], dtype=torch.float64)
    torch.testing.assert_close(support_weights(h, (31., 100.)), torch.tensor([31., 31. / 5., 31. / 21.], dtype=h.dtype))
    torch.testing.assert_close(support_weights(h, (31., 8.)), torch.tensor([8., 31. / 5., 31. / 21.], dtype=h.dtype))
    with pytest.raises(ValueError):
        support_weights(h, (0.5, 8.))


def test_weighted_mean_and_gradient():
    p, v, q = _tensors()
    w = support_weights(q[..., 1].to(p.dtype), (31., 8.)) * v
    expected = (p * w).sum() / w.sum()
    actual = horizon_loss_mean(p, v, q, 0.0, (31., 8.))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    g, = torch.autograd.grad(actual, p)
    torch.testing.assert_close(g, w / w.sum())
    with pytest.raises(ValueError):
        horizon_loss_mean(p, v, q, 0.45, (31., 8.))


def test_invalid_rows_do_not_leak_non_finite_losses():
    p, v, q = _tensors()
    p = p.detach().clone()
    p[0, 2] = float("nan")
    assert torch.isfinite(horizon_loss_mean(p, v, q, 0.0, (31., 8.)))


def _dcfg():
    return SimpleNamespace(horizon_max=21, eval_dh=((0, 1), (0, 5), (0, 21)))


def test_support_turns_off_when_every_horizon_reaches_the_cap():
    day = 86_400.0
    short = {"first_epoch_issue_span_seconds": 30 * day}
    assert horizon_support(short, _dcfg(), day, 0.0) is None
    assert horizon_support(short, _dcfg(), day, 8.0) == (31.0, 8.0)
    long = {"first_epoch_issue_span_seconds": 3000 * day}       # 3001 / 21 > 8: the plain mean, bit for bit
    assert horizon_support(long, _dcfg(), day, 8.0) is None


def test_default_identity_and_exclusive_options():
    base = load_config()
    assert base["train"]["horizon_support_cap"] == 0
    assert config_hash(base) == config_hash(load_config(overrides=["train.horizon_support_cap=0"]))
    alt = load_config(overrides=["train.horizon_support_cap=8"])
    assert config_hash(base) != config_hash(alt)
    assert "horizon_support_cap" not in artifact_train_section(base["train"])
    assert artifact_train_section(alt["train"])["horizon_support_cap"] == 8
    with pytest.raises(ConfigError):
        load_config(overrides=["train.horizon_support_cap=0.5"])
    with pytest.raises(ConfigError):
        load_config(overrides=["train.horizon_support_cap=8", "train.horizon_loss_power=0.5"])
