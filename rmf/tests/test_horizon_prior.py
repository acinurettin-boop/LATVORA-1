"""Contract for the multi-bar direction prior and slow-volatility reserve."""
import math
from dataclasses import replace

import pytest
import torch

from rmf.config import ConfigError, config_hash, load_config
from rmf.models.net import NetConfig, _long_scale_adjustment, _window_reversal
from rmf.trainer import batch_to_torch
from test_loc_signals import SU, _its, _nb, _net, rel_world  # noqa: F401


def test_new_priors_are_absent_from_old_artifacts():
    for key, value in (("long_scale_recovery", "false"), ("dir_window_reversal", "0")):
        assert key not in NetConfig().to_dict()
        assert config_hash(load_config()) == config_hash(load_config(overrides=[f"net.{key}={value}"]))
    with pytest.raises(ConfigError, match="dir_window_reversal"):
        load_config(overrides=["net.dir_window_reversal=0.5"])
    with pytest.raises(ConfigError, match="long_scale_recovery"):
        load_config(overrides=["net.long_scale_recovery=true", "net.head_shape=pooled"])


def test_variance_recovery_is_masked_bounded_and_horizon_local():
    ratio = torch.tensor([-2., -.4, .7, torch.nan, -1.])
    mask = torch.tensor([True]*4 + [False])
    h = torch.tensor([[1., 5., 13., 21., 365.]])
    out = _long_scale_adjustment(ratio, mask, h)
    torch.testing.assert_close(out[0], torch.tensor([0., 0., .125, .25, .25]))
    torch.testing.assert_close(out[1], torch.tensor([0., 0., .05, .1, .1]))
    assert torch.equal(out[2:], torch.zeros_like(out[2:]))


def test_window_reversal_ignores_old_data_and_abstains_on_missing_returns():
    x = torch.ones(4, 30, 1)
    mask = torch.ones(4, 30, dtype=torch.bool)
    x[0, :9] = torch.nan
    x[1] *= -1
    mask[2, -10] = False
    x[3, -1] = torch.nan
    value = math.tanh((math.sqrt(5) + math.sqrt(21)) / 2)
    torch.testing.assert_close(_window_reversal(x, mask), torch.tensor([value, -value, 0., 0.]))
    assert not _window_reversal(x[:, :20], mask[:, :20]).any()


@pytest.mark.parametrize("mode", ["self", "relational"])
def test_window_reversal_changes_only_24_bar_location_at_eval(rel_world, mode):
    rel_world = replace(rel_world, dcfg=replace(rel_world.dcfg, lookback=32, context_lookback=32))
    kw = dict(mode=mode, head_shape="pooled", loc_own=True, **SU)
    base = _net(rel_world, **kw)
    candidate = _net(rel_world, dir_window_reversal=.025, **kw)
    candidate.load_state_dict(base.state_dict(), strict=True)
    assert NetConfig.from_dict(candidate.cfg.to_dict()) == candidate.cfg
    batch = batch_to_torch(_nb(rel_world, _its(rel_world, n=16)), "cpu")
    assert batch["tgt_x"].shape[1] >= 21
    batch["tgt_mask"][:, -21:] = True
    batch["tgt_x"][:, -21:, 0] = .5
    batch["queries"][..., -1, 1] = 24
    first = batch["queries"][..., 1] != 24
    assert first.any() and (~first).any()
    for training in (True, False):
        torch.manual_seed(47)
        before = base.train(training)(batch)
        torch.manual_seed(47)
        after = candidate.train(training)(batch)
        for key in ("sigma", "logits", "scale_mult"):
            assert torch.equal(before[key], after[key])
        if training:
            assert torch.equal(before["mu"], after["mu"])
        else:
            assert torch.equal(before["mu"][first], after["mu"][first])
            assert (after["mu"][~first] < before["mu"][~first]).all()

def test_scale_recovery_is_eval_only_and_horizon_local(rel_world):
    from rmf.models.net import F_BASE

    kw = dict(mode="self", head_shape="hybrid", **SU)
    base = _net(rel_world, **kw)
    candidate = _net(rel_world, long_scale_recovery=True, **kw)
    candidate.load_state_dict(base.state_dict(), strict=True)
    batch = batch_to_torch(_nb(rel_world, _its(rel_world, n=8)), "cpu")
    batch["tgt_mask"][:, -1] = True
    batch["tgt_x"][:, -1, F_BASE + 1] = -1.0
    batch["queries"][:, -1, 1] = 24
    long = batch["queries"][..., 1] == 24
    short = ~long
    assert long.any() and short.any()
    for training, fit_location in ((True, False), (False, True), (False, False)):
        batch["_fit_location"] = fit_location
        torch.manual_seed(47)
        before = base.train(training)(batch)
        torch.manual_seed(47)
        after = candidate.train(training)(batch)
        for key in ("mu", "sigma", "logits"):
            assert torch.equal(before[key], after[key])
        if training or fit_location:
            assert torch.equal(before["scale_mult"], after["scale_mult"])
        else:
            assert torch.equal(before["scale_mult"][short], after["scale_mult"][short])
            assert (after["scale_mult"][long] > before["scale_mult"][long]).all()
