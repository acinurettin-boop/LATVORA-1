"""Horizon contrast activates only the mirrored hybrid projection's dormant lanes."""
import copy
from datetime import datetime, timezone

import numpy as np
import pytest
import torch

from rmf import adapt, api, profiles, trainer, update
from rmf.artifact import load_artifact
from rmf.config import ConfigError, config_hash, load_config
from rmf.controls import TrainControls, TrainingCancelled
from rmf.features import FeatureConfig, prepare
from rmf.ids import MetaTable
from rmf.models.latent_set import LatentSetFusion
from rmf.models.net import Net
from rmf.sampler import PanelSpec, anchors
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars
from test_full_hybrid import OUT, V2, inputs  # noqa: F401 - shared native network and batch fixture


def test_mode_is_opt_in_and_neutral_when_off(inputs):
    cfg, _ = inputs
    merged = load_config(V2, overrides=["net.head_shape=hybrid"])
    missing = copy.deepcopy(merged)
    missing["net"].pop("shape_horizon_mode")
    assert merged["net"]["shape_horizon_mode"] == "off"
    assert config_hash(missing) == config_hash(merged)
    enabled = load_config(V2, overrides=["net.head_shape=hybrid", "net.shape_horizon_mode=contrast"])
    assert config_hash(enabled) != config_hash(merged)
    assert "shape_horizon_mode" not in cfg.to_dict()
    assert cfg.replace(shape_horizon_mode="contrast").to_dict()["shape_horizon_mode"] == "contrast"


@pytest.mark.parametrize("override", ["net.head_shape=pooled", "net.head_symmetric=false"])
def test_contrast_requires_a_symmetric_hybrid(override, inputs):
    _, batch = inputs
    with pytest.raises(ConfigError, match="needs a symmetric hybrid head"):
        load_config(V2, overrides=["net.head_shape=hybrid", "net.shape_horizon_mode=contrast", override])
    cfg, _ = inputs
    field, value = override.removeprefix("net.").split("=")
    with pytest.raises(ValueError, match="needs a symmetric hybrid head"):
        Net(cfg.replace(shape_horizon_mode="contrast", **{field: False if value == "false" else value}))
    model = Net(cfg)
    queries = trainer.batch_to_torch(batch, "cpu")["queries"]
    with pytest.raises(ValueError, match="rank 2 or 3"):
        model.head(None, queries, torch.zeros(queries.shape[0], cfg.n_q), shape_add=torch.zeros(3 * cfg.mixture_k))


@pytest.mark.parametrize("k", [2, 4, 6])
@pytest.mark.parametrize("mode", ["relational", "self"])
def test_zero_contrast_and_legacy_dormant_rows_preserve_outputs(inputs, k, mode):
    cfg, raw = inputs
    cfg = cfg.replace(mixture_k=k, mode=mode)
    torch.manual_seed(711)
    control = Net(cfg).eval()
    rng = torch.get_rng_state()
    torch.manual_seed(711)
    candidate = Net(cfg.replace(shape_horizon_mode="contrast")).eval()
    assert torch.equal(torch.get_rng_state(), rng)
    assert control.param_report() == candidate.param_report()
    for name, value in control.state_dict().items():
        assert torch.equal(value, candidate.state_dict()[name]), name
    batch = trainer.batch_to_torch(raw, "cpu")
    with torch.no_grad():
        # Exercise the summation with an active Transformer shape term and nonzero live TCN lanes.
        control.scale_encoder.shape_w.normal_(0, 0.04)
        weights = control.hybrid_shape.weight.reshape(3, k, cfg.d_model)
        weights[:, :k // 2].normal_(0, 0.04)
        candidate.load_state_dict(control.state_dict())
        before = control(batch)
        after = candidate(batch)
        weights[:, k // 2:].normal_(0, 1)
        arbitrary_unused = control(batch)
    for key in OUT:
        assert torch.equal(before[key], arbitrary_unused[key]), key
        assert torch.equal(before[key], after[key]), key
    half = k // 2
    assert torch.equal(after["logits"][..., :half], after["logits"][..., half:])
    assert torch.equal(after["sigma"][..., :half], after["sigma"][..., half:])
    w = after["logits"].softmax(dim=-1)
    mean = (w * after["mu"]).sum(-1)
    variance = (w * (after["sigma"].square() + after["mu"].square())).sum(-1) - mean.square()
    torch.testing.assert_close(variance, torch.ones_like(variance))


def _opposite_states(model, monkeypatch):
    """Fix representations in the two-state identifiability fixture without changing the head."""
    def fusion(target, context, valid, tgt_q):
        state = torch.zeros_like(target)
        state[::2, 0] = 1
        state[1::2, 0] = -1
        return state, torch.ones_like(state[:, :1]), valid.sum(dim=1)

    monkeypatch.setattr(model.fusion, "forward", fusion)


def _three_horizons(raw):
    batch = trainer.batch_to_torch(raw, "cpu")
    queries = torch.tensor([[0., 1.], [0., 4.], [0., 21.]])
    batch["queries"] = queries[None].expand(batch["tgt_x"].shape[0], -1, -1)
    return batch


def test_two_pair_log_odds_gains_state_by_horizon_interaction(inputs, monkeypatch):
    cfg, raw = inputs
    baseline = Net(cfg).eval()
    candidate = Net(cfg.replace(shape_horizon_mode="contrast")).eval()
    batch = _three_horizons(raw)
    with torch.no_grad():
        # Distinct ordered widths fix the pair labels in this fixture.
        baseline.head.shape_lin.weight.zero_()
        baseline.head.shape_lin.bias.zero_()
        baseline.head.shape_lin.bias[8:10].copy_(torch.tensor([-0.5, 0.5]))
        candidate.load_state_dict(baseline.state_dict())
    _opposite_states(baseline, monkeypatch)
    _opposite_states(candidate, monkeypatch)

    def mixed_difference(out):
        log_odds = out["logits"][..., 0] - out["logits"][..., 1]
        return log_odds[0, 0] - log_odds[0, 2] - log_odds[1, 0] + log_odds[1, 2]

    before = candidate(batch)
    assert mixed_difference(before) == 0
    mixed_difference(before).backward()
    # Dormant lane paired with component 0's live logit becomes trainable at zero initialization.
    assert candidate.hybrid_shape.weight.grad[2, 0] > 3.0
    with torch.no_grad():
        candidate.hybrid_shape.weight[2, 0] = 0.6
        baseline.hybrid_shape.weight[2, 0] = 0.6  # identical tensor assignment, still dormant off
        ctrl, changed = baseline(batch), candidate(batch)
    assert mixed_difference(ctrl) == 0
    assert mixed_difference(changed) > 1.5
    assert torch.all(changed["sigma"][..., 0] < changed["sigma"][..., 1])
    for key in OUT:
        assert torch.equal(changed[key][:, 1], ctrl[key][:, 1]), key  # h=4: exact contrast zero
    assert torch.equal(changed["scale_mult"], ctrl["scale_mult"])


def test_one_pair_can_change_distribution_kurtosis_with_horizon(inputs, monkeypatch):
    cfg, raw = inputs
    model = Net(cfg.replace(shape_horizon_mode="contrast", mixture_k=2)).eval()
    batch = _three_horizons(raw)
    _opposite_states(model, monkeypatch)
    with torch.no_grad():
        model.head.shape_lin.weight.zero_()
        model.head.shape_lin.bias.zero_()
        model.head.shape_lin.bias[2] = 0.3  # identifiable, nonzero mirrored separation

    def kurtosis(out):
        mu, sigma = out["mu"], out["sigma"]
        assert torch.equal(mu[..., 0], -mu[..., 1])
        assert torch.equal(sigma[..., 0], sigma[..., 1])
        variance = mu[..., 0].square() + sigma[..., 0].square()
        torch.testing.assert_close(variance, torch.ones_like(variance))
        return mu[..., 0].pow(4) + 6 * mu[..., 0].square() * sigma[..., 0].square() + 3 * sigma[..., 0].pow(4)

    before = kurtosis(model(batch))
    (before[0, 0] - before[0, 1]).backward()
    grad = model.hybrid_shape.weight.grad[3, 0]
    assert torch.isfinite(grad) and grad < -0.01
    with torch.no_grad():
        model.hybrid_shape.weight[3, 0] = 0.05
        after = kurtosis(model(batch))
    assert after[0, 0] < before[0, 0] - 0.001
    assert torch.equal(after[:, 1], before[:, 1])  # h=4 retains the old density


def _synthetic_run(path, bar=86400, mode="off"):
    frame, meta = make_synthetic_bars("null", 12, 130, bar, 23)
    store = Store.build(frame, MetaTable.from_dict(meta), name="shape-horizon-fixture")
    t0, bar_ns = meta["truth"]["t0_ns"], bar * 10**9

    def when(offset):
        return datetime.fromtimestamp((t0 + offset * bar_ns) / 1e9, timezone.utc).isoformat()

    cfg = load_config(V2, overrides=["net.head_shape=hybrid", "net.context_pool=state",
                                     f"net.shape_horizon_mode={mode}", "data.batch=4", "net.rel_min_peers=3"])
    cfg["panels"] = [{"name": "fixture", "path": str(path), "bar_seconds": bar}]
    cfg["split"] = {"train_start": when(55), "train_end": when(89),
                    "validation_start": when(89), "validation_end": when(124)}
    cfg["device"]["name"] = "cpu"
    cfg["train"].update(max_epochs=1, patience=1, stage_a_epochs=0, selection_max_rows=16,
                        deterministic=True, ema_decay=0.0, ckpt_every_steps=1, seed=11, dedupe_bars=False)
    cfg["calibration"].update(method="sigma_scale", fit_rows="anchors", weights_version="equal_eval_dh")
    cfg["artifact"]["schema"] = "v2"
    cfg = load_config(cfg, command="train")
    prep = prepare(store, FeatureConfig.from_config(cfg))
    panel = PanelSpec("fixture", store.streams, store.streams, bar)
    items = anchors(prep, panel, t0 + 64 * bar_ns, t0 + 65 * bar_ns, mode="target_close")[:8]
    assert len(items) == 8
    return store, cfg, prep, items


@pytest.fixture(scope="module")
def trained_shapes(tmp_path_factory):
    root = tmp_path_factory.mktemp("shape-horizon")
    store, cfg, prep, items = _synthetic_run(root / "unused")
    on = copy.deepcopy(cfg)
    on["net"]["shape_horizon_mode"] = "contrast"
    clock = {"created_at": "2020-01-02T00:00:00+00:00"}

    for mode, config in (("off", cfg), ("contrast", on)):
        out = root / mode
        report = trainer.train(config, out, device="cpu", store=store, train_items=items, controls=TrainControls(**clock))
        assert report["history"][0]["steps"] == 2 and report["history"][0]["skipped_steps"] == 0
    return root, store, cfg, on, prep, items, clock


def test_resolution_starts_from_a_fresh_hybrid_projection(trained_shapes, tmp_path):
    root, _, _, _, _, _, _ = trained_shapes
    store, cfg, _, _ = _synthetic_run(tmp_path / "unused-hourly", bar=3600, mode="contrast")
    parent = root / "off" / "model.rmf"
    transferred = adapt.init_from_resolution(parent, cfg, device="cpu", store=store)
    assert transferred["report"]["copied"]
    assert "hybrid_shape.weight" not in transferred["report"]["copied"]
    assert not np.any(transferred["init_tensors"]["hybrid_shape.weight"])


@pytest.mark.parametrize("parent_mode, child_mode", [("off", "contrast"), ("contrast", "off"), ("contrast", "contrast")])
def test_adapt_preserves_parent_shape_contract(trained_shapes, tmp_path, parent_mode, child_mode):
    root, store, cfg, on, prep, _, _ = trained_shapes
    child = cfg if child_mode == "off" else on
    parent = root / parent_mode / "model.rmf"
    art = load_artifact(parent)
    if parent_mode != child_mode:
        with pytest.raises(update.UpdateError, match="shape_horizon_mode"):
            update._check_net(art, child, prep, grow=True)
        with pytest.raises(update.UpdateError, match="shape_horizon_mode"):
            adapt.fine_tune(parent, child, tmp_path / "refused", device="cpu", what_is_new="mode",
                            store=store)
        assert not (tmp_path / "refused" / "model.rmf").exists()
    else:
        assert update._check_net(art, child, prep).shape_horizon_mode == "contrast"
        child = copy.deepcopy(child)
        child["update"]["epochs"] = 1
        report = adapt.fine_tune(parent, child, tmp_path / "accepted", device="cpu", what_is_new="resume optimization",
                                 store=store)
        assert report["outcome"] in ("fine_tuned", "parent_kept")




