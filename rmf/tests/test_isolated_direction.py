"""Numerical and compatibility contracts of the daily SELF direction translation."""
from types import SimpleNamespace

import pytest
import torch

from rmf import config
from rmf.models.net import Net


def test_translation_preserves_width_shape_and_respects_bound():
    weights = torch.tensor([[-1., 1.], [0., 0.]])
    base = torch.tensor([[-.2, .2], [.95, 1.03]], requires_grad=True)
    sigma = torch.tensor([[.5, 1.3], [.9, 1.1]])
    quantiles = torch.tensor([[-1., .2, 1.3], [-.4, 1., 2.7]])
    raw = torch.tensor([.5, .8], requires_grad=True)
    for training in (False, True):
        cfg = SimpleNamespace(dir_isolated_shift=.08, mu_bound=1.)
        net = SimpleNamespace(cfg=cfg, training=training)
        out = Net._translate_direction(net, dict(mu=base, logits=weights, sigma=sigma, sqf_q=quantiles), raw)
        w = out["logits"].softmax(-1)
        mean = (w * out["mu"]).sum(-1, keepdim=True)
        delta = mean - (w * base).sum(-1, keepdim=True)
        assert torch.all(mean <= 1.) and torch.all(delta.abs() <= .08)
        assert out["sigma"] is sigma and out["logits"] is weights
        torch.testing.assert_close(out["mu"] - mean, base - (w * base).sum(-1, keepdim=True))
        torch.testing.assert_close(out["sqf_q"], quantiles + delta)
        assert ("dir_base_mu" in out) == training
        if training:
            assert out["dir_base_mu"] is base and out["dir_base_q"] is quantiles
            grad = torch.autograd.grad(out["dir_score"].sum(), (raw, base), allow_unused=True)
            assert grad[0].abs().sum() > 0 and grad[1] is None


def test_legacy_identity():
    cfg = config.load_config()
    before = dict(cfg, net=dict(cfg["net"]))
    assert before["net"].pop("dir_isolated_shift") == 0
    assert config.config_hash(before) == config.config_hash(cfg)



@pytest.mark.parametrize(("preset", "stage"), [("dir_boost", "joint"), ("full-hybrid", "frozen_base")])
def test_rel_parent_retains_compatible_direction_network(preset, stage):
    from rmf import profiles
    from test_profiles import SPLIT
    panel = [{"name": "N", "path": "store", "bar_seconds": 86400}]
    cfg = profiles.profile_config("REL", 86400, panels=panel, split=SPLIT,
                                  extra=profiles.preset_overrides(preset, "REL", 86400))
    cfg["train"]["rel_stage"] = stage
    parent = profiles.self_base_config(cfg)
    for key in ("dir_core", "dir_core_skew", "dir_core_init", "dir_core_experts", "dir_isolated_shift"):
        assert parent["net"][key] == cfg["net"][key]
