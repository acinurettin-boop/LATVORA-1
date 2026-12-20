"""Native construction, restoration and artifact compatibility for the optional Fusion initializer."""
import pytest
import torch

from rmf import trainer
from rmf.artifact import KIND_NET, save_artifact
from rmf.calibration import identity_calibration
from rmf.config import ConfigError, config_hash, load_config
from rmf.evaluate import load_member
from rmf.sampler import DataConfig
from test_full_hybrid import OUT, V2, inputs  # noqa: F401 (shared native peer batch)
from test_trainer_options import WEIGHTS, release_cfg, store  # noqa: F401 (shared daily Store fixture)


_WEIGHT = "fusion.mlp2.weight"
_ACTIVE = {"train__fusion_output_init": "native_uniform"}


def _bytes(tensor):
    return tensor.detach().cpu().contiguous().numpy().tobytes()


def _assert_state(model, expected, *, except_weight=False):
    actual = model.state_dict()
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        if not (except_weight and name == _WEIGHT):
            assert _bytes(actual[name]) == _bytes(value), name


def _config(**overrides):
    return release_cfg(epochs=1, **{"net__head_shape": "hybrid", "net__mixture_k": 6,
                                   "net__head_symmetric": True, **overrides})


def _prepare(config, output, store, *, init_tensors=None, resume=False):
    run = trainer.prepare_run(config, output, device="cpu", weights=WEIGHTS, store=store, resume=resume)
    return trainer.prepare_fit(run, init_tensors=init_tensors)


@pytest.mark.parametrize("seed", [11, 23, 47])
@pytest.mark.parametrize("mode", ["self", "relational"])
@pytest.mark.parametrize("components", [4, 6])
def test_initializer_retains_the_exact_linear_draw_and_initial_law(inputs, monkeypatch, seed, mode, components):
    ncfg, raw = inputs
    ncfg = ncfg.replace(mode=mode, mixture_k=components)
    dcfg = DataConfig.from_config(load_config(V2))
    draws = {}
    reset_parameters = torch.nn.Linear.reset_parameters

    def capture(layer):
        reset_parameters(layer)
        if (layer.in_features, layer.out_features) == (2 * ncfg.d_model, ncfg.d_model):
            draws[layer] = layer.weight.detach().clone()

    monkeypatch.setattr(torch.nn.Linear, "reset_parameters", capture)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        baseline = trainer.build_net(ncfg, dcfg, {}, "cpu").eval()
        rng = torch.get_rng_state()
        torch.random.default_generator.manual_seed(seed)
        candidate = trainer.build_net(ncfg, dcfg, {}, "cpu", retain_fusion_output_draw=True).eval()
        assert torch.equal(torch.get_rng_state(), rng)

    _assert_state(candidate, baseline.state_dict(), except_weight=True)
    assert _bytes(draws[candidate.fusion.mlp2]) == _bytes(draws[baseline.fusion.mlp2])
    assert _bytes(candidate.fusion.mlp2.weight) == _bytes(draws[candidate.fusion.mlp2])
    assert candidate.fusion.mlp2.weight.count_nonzero() > 0
    assert baseline.fusion.mlp2.weight.count_nonzero() == 0
    assert candidate.fusion.mlp2.bias.count_nonzero() == candidate.hybrid_shape.weight.count_nonzero() == 0
    assert baseline.fusion.zero_init_layers() == [baseline.fusion.mlp2]
    assert candidate.fusion.zero_init_layers() == []
    batch = trainer.batch_to_torch(raw, "cpu")
    with torch.no_grad():
        old, new = baseline(batch), candidate(batch)
    for key in OUT:
        assert _bytes(old[key]) == _bytes(new[key]), key


def test_old_checkpoint_resumes_with_explicit_zero_and_same_rng(store, tmp_path):
    legacy_config = _config()
    del legacy_config["train"]["fusion_output_init"]
    with torch.random.fork_rng(devices=[]):
        old = _prepare(legacy_config, tmp_path, store)
        expected_rng = torch.get_rng_state()
        assert "fusion_output_init" not in old.tcfg
        trainer._save_ckpt(old, old.last_path)
        explicit_zero = _prepare(_config(train__fusion_output_init="zero"), tmp_path, store, resume=True)
        trainer._open_fit(explicit_zero)
        assert torch.equal(torch.get_rng_state(), expected_rng)
    assert old.chash == explicit_zero.chash
    assert explicit_zero.net.fusion.zero_init_layers() == [explicit_zero.net.fusion.mlp2]
    _assert_state(explicit_zero.net, old.net.state_dict())


def test_fresh_option_warm_start_and_checkpoint_restore_use_native_paths(store, tmp_path):
    cfg = _config(**_ACTIVE)
    out = tmp_path / "checkpoint"
    out.mkdir()
    with torch.random.fork_rng(devices=[]):
        fresh = _prepare(cfg, out, store)
        assert fresh.net.fusion.zero_init_layers() == []
        assert fresh.net.fusion.mlp2.weight.count_nonzero() > 0
        with torch.no_grad():
            fresh.net.fusion.mlp2.weight.fill_(0.125)
        expected_rng = torch.get_rng_state()
        trainer._save_ckpt(fresh, fresh.last_path)
        restored = _prepare(cfg, out, store, resume=True)
        assert restored.net.fusion.mlp2.weight.count_nonzero() == 0
        trainer._open_fit(restored)
        assert torch.equal(torch.get_rng_state(), expected_rng)
        warm = _prepare(cfg, tmp_path / "warm", store, init_tensors=fresh.net.state_dict())
    assert not (tmp_path / "warm").exists()
    for run in (restored, warm):
        assert run.ncfg.to_dict() == fresh.ncfg.to_dict()
        assert run.chash == fresh.chash
        assert run.net.fusion.zero_init_layers() == [run.net.fusion.mlp2]
        _assert_state(run.net, fresh.net.state_dict())


def test_initializer_config_and_artifact_identity_neutrality(store, tmp_path):
    default = _config()
    explicit = _config(train__fusion_output_init="zero")
    active = _config(**_ACTIVE)
    assert config_hash(default) == config_hash(explicit) != config_hash(active)
    with torch.random.fork_rng(devices=[]):
        baseline = _prepare(default, tmp_path / "baseline", store)
        candidate = _prepare(active, tmp_path / "candidate", store)
    ids = {}
    artifacts = {}
    for name, cfg, run in (("default", default, baseline), ("explicit", explicit, baseline), ("active", active, candidate)):
        path = tmp_path / f"{name}.rmf"
        ids[name] = save_artifact(path, kind=KIND_NET, tensors=dict(run.net.state_dict()),
                                  configs={"net": run.ncfg.to_dict(), "data": {"lookback": run.dcfg.lookback},
                                           "train": trainer.artifact_train_section(cfg["train"]),
                                           "config_hash": config_hash(cfg)},
                                  scope={}, calibration=identity_calibration(run.dcfg.eval_dh),
                                  created_at="2015-12-01T00:00:00+00:00")
        artifacts[name] = path
    assert ids["default"] == ids["explicit"] != ids["active"]
    assert artifacts["default"].read_bytes() == artifacts["explicit"].read_bytes()
    loaded = load_member(artifacts["active"], "cpu")
    assert loaded.art.configs["train"]["fusion_output_init"] == "native_uniform"
    assert loaded.net.fusion.zero_init_layers() == [loaded.net.fusion.mlp2]
    _assert_state(loaded.net, candidate.net.state_dict())


@pytest.mark.parametrize("unsupported", [{"net__head_shape": "pooled"}, {"net__hybrid_loc": True}])
def test_initializer_refuses_unsupported_fresh_fits_but_keeps_warm_init_inert(store, tmp_path, unsupported):
    legacy = _config(**unsupported)
    enabled = _config(**_ACTIVE, **unsupported)
    with torch.random.fork_rng(devices=[]):
        original = _prepare(legacy, tmp_path / "default", store)
        with pytest.raises(trainer.TrainingError, match=r"train\.fusion_output_init.*fresh Full Hybrid"):
            _prepare(enabled, tmp_path / "bad", store)
        warm = _prepare(enabled, tmp_path / "warm", store, init_tensors=original.net.state_dict())
    _assert_state(warm.net, original.net.state_dict())


def test_family_a_refuses_active_initializer_before_routing(tmp_path, monkeypatch):
    config = _config(**_ACTIVE)
    config["net"]["family"] = "A"

    def unexpected(*args, **kwargs):
        pytest.fail("active Hybrid initializer reached the family A trainer")

    monkeypatch.setattr(trainer, "_train_family_a", unexpected)
    with pytest.raises(trainer.TrainingError, match=r"train\.fusion_output_init.*fresh Full Hybrid"):
        trainer.train(config, tmp_path, device="cpu", weights=WEIGHTS)


def test_invalid_initializer_value_is_rejected_in_schema_and_direct_trainer(store, tmp_path):
    with pytest.raises(ConfigError, match=r"train\.fusion_output_init"):
        _config(train__fusion_output_init="gaussian")
    invalid = _config()
    invalid["train"]["fusion_output_init"] = "gaussian"
    with torch.random.fork_rng(devices=[]):
        with pytest.raises(trainer.TrainingError, match=r"train\.fusion_output_init"):
            _prepare(invalid, tmp_path, store)
