"""Bounded immediate direction prior. Only the active query may change."""
import pytest
import torch

from rmf.config import ConfigError, config_hash, load_config
from rmf.models.net import NetConfig
from rmf.trainer import batch_to_torch
from test_loc_signals import SU, _its, _nb, _net, rel_world  # noqa: F401


def test_impulse_is_hash_neutral_and_requires_own_unit_scale():
    base = load_config()
    assert config_hash(base) == config_hash(load_config(overrides=["net.dir_impulse=0"]))
    assert "dir_impulse" not in NetConfig().to_dict()
    assert "dir_impulse_eval_only" not in NetConfig().to_dict()
    assert "dir_impulse_shape" not in NetConfig().to_dict()
    assert config_hash(base) == config_hash(load_config(overrides=["net.dir_impulse_shape=last"]))
    with pytest.raises(ConfigError, match="dir_impulse_shape"):
        load_config(overrides=["net.dir_impulse_shape=unknown"])
    assert config_hash(base) == config_hash(load_config(overrides=["net.dir_impulse_eval_only=false"]))
    with pytest.raises(ConfigError, match="dir_impulse"):
        load_config(overrides=["net.dir_impulse=0.035"])


@pytest.mark.parametrize("mode", ["self", "relational"])
def test_impulse_only_affects_current_one_step_location(rel_world, mode):
    w = rel_world
    kw = dict(mode=mode, head_shape="pooled", loc_own=True, **SU)
    base = _net(w, **kw)
    changed = _net(w, dir_impulse=.035, **kw)
    changed.load_state_dict(base.state_dict(), strict=True)
    batch = batch_to_torch(_nb(w, _its(w, n=16)), "cpu")
    with torch.no_grad():
        before, after = base(batch), changed(batch)
        for key in ("logits", "sigma", "scale_mult"):
            assert torch.equal(before[key], after[key])
        delta = after["mu"] - before["mu"]
        assert torch.equal(delta[:, 1:], torch.zeros_like(delta[:, 1:]))
        last = batch["tgt_pair_z"][:, -1]
        assert delta[:, 0].abs().max() <= .035001
        assert torch.any(delta[:, 0].abs() > .001)
        assert (last[:, None] * delta[:, 0] <= 1e-7).all()
        batch["tgt_pair_obs"][:, -1] = False
        assert torch.equal(base(batch)["mu"], changed(batch)["mu"])


@pytest.mark.parametrize("variant", ["SELF", "REL"])
def test_default_direction_prior_only_in_validated_profiles(variant):
    from rmf.profiles import FLSDA_V2_PRESET, PRESETS, preset_overrides

    for preset in PRESETS:
        for bar in (60, 300, 900, 3600, 14400, 86400):
            values = preset_overrides(preset, variant, bar)
            approved = {("SELF", 60): (.055, "body"),
                        ("SELF", 3600): (.035, "last"), ("REL", 3600): (.035, "last"),
                        ("SELF", 86400): (.025, "last"), ("REL", 86400): (.025, "last")}
            # FLSDA-v2 is a daily-only overlay. Its intraday contract
            # requires all Full Hybrid settings, including the measured priors.
            inherits = preset == FLSDA_V2_PRESET and bar < 86400
            if inherits:
                assert values == preset_overrides("full-hybrid", variant, bar)
            active = preset == "full-hybrid" or inherits
            expected = approved.get((variant, bar)) if active else None
            assert values.get("net.dir_window_reversal", 0.) == (.025 if active and bar == 3600 and variant == "SELF" else 0.)
            assert values.get("net.long_scale_recovery", False) is (active and bar == 86400 and variant == "SELF")
            assert values.get("net.dir_impulse", 0.) == (expected[0] if expected else 0.)
            assert values.get("net.dir_impulse_shape", "last") == (expected[1] if expected else "last")
            assert values.get("net.dir_impulse_eval_only", False) is bool(expected)


@pytest.mark.parametrize("mode", ["self", "relational"])
@pytest.mark.parametrize("shape", ["last", "body"])
def test_eval_only_impulse_preserves_training_outputs_gradients_and_other_queries(rel_world, mode, shape):
    kw = dict(mode=mode, head_shape="pooled", loc_own=True, **SU)
    base = _net(rel_world, **kw)
    readout = _net(rel_world, dir_impulse=.035, dir_impulse_shape=shape, dir_impulse_eval_only=True, **kw)
    assert NetConfig.from_dict(readout.cfg.to_dict()) == readout.cfg
    legacy = readout.cfg.to_dict()
    del legacy["dir_impulse_eval_only"]
    assert NetConfig.from_dict(legacy).dir_impulse_eval_only is False
    with pytest.raises(ValueError, match="dir_impulse_eval_only"):
        NetConfig.from_dict(dict(legacy, dir_impulse_eval_only="false"))
    readout.load_state_dict(base.state_dict(), strict=True)
    batch = batch_to_torch(_nb(rel_world, _its(rel_world, n=16)), "cpu")
    results = []
    for net in (base, readout):
        net.train()
        torch.manual_seed(23)
        out = net(batch)
        (out["mu"].sum() + out["sigma"].sum() + out["logits"].sum()).backward()
        results.append(out)
    for key in ("mu", "sigma", "logits", "scale_mult"):
        assert torch.equal(results[0][key], results[1][key])
    gradients = {k: p.grad for k, p in base.named_parameters() if p.grad is not None}
    other = {k: p.grad for k, p in readout.named_parameters() if p.grad is not None}
    assert gradients and gradients.keys() == other.keys()
    for k, grad in gradients.items():
        assert torch.equal(grad, other[k]), k

    with torch.no_grad():
        old, new = base.eval()(batch), readout.eval()(batch)
        current = (batch["queries"][..., 0] == 0) & (batch["queries"][..., 1] == 1)
        assert current.any() and (~current).any()
        assert torch.equal(old["mu"][~current], new["mu"][~current])
        assert not torch.equal(old["mu"][current], new["mu"][current])
        for key in ("sigma", "logits", "scale_mult"):
            assert torch.equal(old[key], new[key])

def test_direction_score_observation_and_bounds(rel_world):
    net = _net(rel_world, mode="self", head_shape="pooled", loc_own=True, dir_impulse=.055,
               dir_impulse_shape="body", dir_impulse_eval_only=True, **SU)
    batch = batch_to_torch(_nb(rel_world, _its(rel_world, n=16)), "cpu")
    own = batch["tgt_pair_z"].new_zeros((16, 1))
    x = batch["tgt_x"][:, -1]
    x[:, 1], x[:, 2], x[:, 6] = 1.9, 1., 1.
    batch["tgt_pair_obs"][:, -4:] = True
    batch["tgt_mask"][:, -1] = True
    batch["tgt_pair_z"][:, -4:] = x.new_tensor([0., 0., -1., 1.])
    signal = net._direction_impulse(batch, own)
    expected = .5
    torch.testing.assert_close(signal, torch.full_like(signal, expected))
    x[:, 2] *= -1
    batch["tgt_pair_z"] *= -1
    torch.testing.assert_close(net._direction_impulse(batch, own), -signal)
    x[:, 1] = 0.
    x[:, 2] = float("nan")
    batch["tgt_pair_z"].zero_()
    assert not net._direction_impulse(batch, own).any()
    batch["tgt_pair_obs"][:, -1] = False
    batch["tgt_pair_z"][:, -1] = float("nan")
    assert not net._direction_impulse(batch, own).any()
