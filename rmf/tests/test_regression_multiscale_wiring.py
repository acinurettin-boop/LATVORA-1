"""Synthetic checks of patched model wiring, cache invalidation and stage transitions."""
from types import SimpleNamespace

import pytest
import torch

from rmf import trainer
from rmf.models.dir_core import MarketGatedXS
from rmf.models.encoder_patch import PatchEncoder
from rmf.models.net import NetConfig
from rmf.models.persistent_scale import persistent_scale


def test_legacy_patch_checkpoint_keeps_old_width_and_channel_sum():
    torch.manual_seed(134)
    old = PatchEncoder(NetConfig(patch_len=8, d_model=16, dropout=0.)).eval()
    old.normalize_channels = False
    weights = {k: v.clone() for k, v in old.state_dict().items() if k != "patch_layout"}
    model = PatchEncoder(NetConfig(patch_len=3, d_model=16, dropout=0.)).eval()
    assert model.patch_emb.in_features == 3 and model.normalize_channels
    param = model.patch_emb.weight
    model.load_state_dict(weights, strict=True)
    assert model.patch_emb.weight is param and model.patch_len == 8 and not model.normalize_channels
    x = torch.randn(2, 19, 9)
    inputs = (x, torch.ones(2, 19, dtype=torch.bool), torch.randn(2, 5), torch.empty(2, 0, dtype=torch.long))
    for expected, actual in zip(old.forward_seq(*inputs), model.forward_seq(*inputs)):
        assert torch.equal(actual, expected)
    reloaded = PatchEncoder(NetConfig(patch_len=3, d_model=16))
    reloaded.load_state_dict(model.state_dict())
    assert not reloaded.normalize_channels and reloaded.patch_len == 8


def test_eval_basis_cache_tracks_parameter_mutation_and_keeps_training_gradient():
    module = MarketGatedXS(torch.Generator().manual_seed(91), 12).eval()
    with torch.no_grad():
        q = module._orthogonal_basis()
        assert q.data_ptr() == module._orthogonal_basis().data_ptr()
        module.basis[0, 0].add_(0.2)
        updated = module._orthogonal_basis()
        assert not torch.equal(q, updated)
        reference = torch.linalg.qr(module.basis).Q
        torch.testing.assert_close(updated @ updated.T, reference @ reference.T)
    module.train()
    module._orthogonal_basis()[0, 0].backward()
    assert module.basis.grad.norm() > 0


@pytest.mark.parametrize("seconds", [60, 300, 900, 3600, 14400, 86400])
def test_calendar_persistence_matches_explicit_discrete_average(seconds):
    import math
    q = torch.tensor([[[0., 21.]]])
    initial = torch.zeros((1, 1))
    f, _ = persistent_scale(initial, torch.tensor([.8]), torch.tensor([True]), q, 2., seconds)
    persistence = sum(2 ** (-j * seconds / (86400 * 10.)) for j in range(1, 22)) / 21.
    expected = .65 * (1 - 5 / 21.) * .5 * math.log(persistence + (1 - persistence) * math.exp(-.8))
    assert f.item() == pytest.approx(expected, abs=1e-6)


def test_zero_direction_rate_revives_decayed_optimizer():
    p = torch.nn.Parameter(torch.tensor(1.))
    opt = torch.optim.SGD([p], lr=0.)
    run = SimpleNamespace(opt=opt, tcfg={"dir_stage_lr": 0., "lr": .004})
    schedule = trainer._direction_scheduler(run, 3, 5)
    assert opt.param_groups[0]["lr"] == pytest.approx(.001)
    assert schedule.direction_stage == (3, 5)



def test_resolution_defaults_keep_versioned_hashes_and_artifact_layout():
    from rmf import config
    from rmf.features import FeatureConfig, prepared_feature_hash

    original = config.load_config()
    default = config.apply_flat(original, {"net.persistence_bar_seconds": 86400., "net.dir_window_scale": 1.})
    assert config.config_hash(original) == config.config_hash(default)
    assert prepared_feature_hash(FeatureConfig.from_config(original)) == prepared_feature_hash(FeatureConfig.from_config(default))
    cfg = NetConfig()
    assert "persistence_bar_seconds" not in cfg.to_dict() and "dir_window_scale" not in cfg.to_dict()
    changed = config.apply_flat(default, {"net.dir_window_scale": 2.})
    assert config.config_hash(original) != config.config_hash(changed)


@pytest.mark.parametrize("bar", [60, 300, 900, 3600, 14400, 86400])
@pytest.mark.parametrize("variant", ["SELF", "REL"])
def test_multiscale_profile_reaches_each_training_entry(bar, variant):
    from rmf import profiles

    options = profiles.preset_overrides(profiles.MULTISCALE_PRESET, variant, bar)
    assert options["net.dir_core"] == "dual_stream"
    assert options["train.rank_batch_repair"] and options["train.faithful_loc_scale_split"]
    assert options["train.eval_every_fraction"] == (.1 if bar == 3600 else .2)
    if bar >= 3600:
        assert options["net.variance_persistence"] and options.get("net.persistence_bar_seconds", 86400.0) == bar
    if variant == "REL":
        assert options["net.dir_core_xs"] == "market_gated" and options["net.rel_bound"] == .75
