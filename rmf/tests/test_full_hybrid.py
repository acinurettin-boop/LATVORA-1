"""Full Hybrid uses both history encoders and preserves the pooled REL paths."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from rmf import dist
from rmf.config import config_hash, load_config
from rmf.device import device_report
from rmf.features import FeatureConfig, prepare
from rmf.ids import MetaTable
from rmf.labels import LabelConfig
from rmf.models.latent_set import LatentSetFusion
from rmf.models.net import Net, NetConfig
from rmf.sampler import DataConfig, PanelSpec, anchors, build_batch
from rmf.store import Store
from rmf.synthetic import make_async_bars
from rmf.trainer import TrainingError, batch_to_torch, build_net, net_config_from
from test_directml_experiment import _amd

V2 = Path(__file__).resolve().parents[1] / "configs" / "experiments" / "v2_rel_full_transformer_20261119.config.json"
OUT = ("logits", "mu", "sigma", "scale_mult")


@pytest.fixture(scope="module")
def inputs():
    cfg = load_config(V2, overrides=["net.head_shape=hybrid", "net.context_pool=state"])
    day = 86400.0
    df, metadata = make_async_bars(12, 110, day, 23, factor_vol=True)
    store = Store.build(df, MetaTable.from_dict(metadata), name="hybrid-test")
    data = DataConfig.from_config(cfg)
    prepared = prepare(store, FeatureConfig.from_config(cfg))
    net = net_config_from(cfg["net"], prepared.meta, n_features=prepared.n_features, n_q=prepared.n_q)
    panel = PanelSpec("hybrid-test", store.streams, store.streams, day)
    start = metadata["truth"]["t0_ns"] + 75 * int(day * 1e9)
    events = anchors(prepared, panel, start, start + int(day * 1e9), mode="event", event_max=1)
    items = [(sid, k, a) for sid, k, a in events if a > prepared.streams[sid].available[k]][:4]
    batch = build_batch(prepared, items, panel, [0, 1, 1], [1, 5, 21], data, exit_before_ns=None,
                        label_cfg=LabelConfig.from_config(cfg))
    return net, batch


def test_full_hybrid_begins_at_the_pooled_function_and_keeps_its_tensors(inputs):
    cfg, raw = inputs
    torch.manual_seed(11)
    pooled = Net(cfg.replace(head_shape="pooled"), lookback=64).eval()
    after_pool = torch.get_rng_state()
    torch.manual_seed(11)
    hybrid = Net(cfg, lookback=64).eval()
    assert torch.equal(after_pool, torch.get_rng_state())
    for key, weight in pooled.state_dict().items():
        assert torch.equal(hybrid.state_dict()[key], weight), key
    assert set(hybrid.state_dict()) - set(pooled.state_dict()) == {
        key for key in hybrid.state_dict() if key.startswith(("encoder.", "fusion.", "hybrid_shape."))
    }
    current = batch_to_torch(raw, torch.device("cpu"))
    with torch.no_grad():
        former, new = pooled(current), hybrid(current)
        for key in OUT:
            assert torch.equal(former[key], new[key]), key
    assert hybrid.batch_need() >= {"ctx_x", "ctx_mask", "ctx_scale_state", "fresh_z", "xs_stat"}
    assert hybrid.scale_encoder.kind == "transformer" and hybrid.cfg.rel_hidden == 256


def test_return_patches_align_to_issue_bar_and_ignore_missing_values():
    from rmf.models.scale_encoder import return_patches

    source = torch.tensor([[2.0, float("nan"), -3.0, 1.0, float("nan"), float("nan")],
                           [float("nan")] * 6], requires_grad=True)
    valid = source.isfinite()
    tokens, flags = return_patches(source.unsqueeze(-1), valid, 4)
    expected = [[2.0, np.log(5.0), 0.0, 0.25],
                [-2.0 / np.sqrt(2.0), np.log(6.0), np.log(5.5), 0.5]]
    torch.testing.assert_close(tokens[0], tokens.new_tensor(expected))
    assert flags.tolist() == [[True, True], [False, False]]
    assert torch.equal(tokens[1], torch.zeros_like(tokens[1]))
    tokens.sum().backward()
    assert source.grad.isfinite().all() and torch.count_nonzero(source.grad[~valid]) == 0
    longer = torch.nn.functional.pad(source.detach(), (3, 0), value=float("nan"))
    other, _ = return_patches(longer.unsqueeze(-1), longer.isfinite(), 4)
    torch.testing.assert_close(other[:, -2:], tokens)


def test_separate_patch_transformer_learns_long_horizons(inputs):
    cfg, raw = inputs
    batch = batch_to_torch(raw, torch.device("cpu"))
    torch.manual_seed(47)
    shared = Net(cfg, lookback=64).eval()
    torch.manual_seed(47)
    model = Net(cfg.replace(scale_patch_size=4), lookback=64).eval()
    assert model.scale_encoder.trunk is not model.patch_scale_encoder.trunk
    for key, value in shared.state_dict().items():
        assert torch.equal(value, model.state_dict()[key]), key
    with torch.no_grad():
        before = shared(batch)
        actual = model(batch)
        for key in OUT:
            torch.testing.assert_close(actual[key], before[key], rtol=0, atol=0)
        original = model._encoder_all(batch)[0].clone()

    opt = torch.optim.SGD(model.patch_scale_encoder.parameters(), lr=0.05)
    for step in range(2):
        opt.zero_grad()
        result = model._encoder_all(batch)[0]
        result[:, -1].mean().backward()
        encoder = model.patch_scale_encoder
        assert encoder.scale_w.grad.abs().sum() > 0
        if step == 1:
            assert encoder.trunk.blocks[0].ff1.weight.grad.abs().sum() > 0
        opt.step()
    learned = model._encoder_all(batch)[0].detach() - original
    short = batch["queries"][..., 1] <= 5
    assert short.any() and (~short).any()
    assert torch.count_nonzero(learned[short]) == 0 and torch.any(learned[~short] != 0)


@pytest.mark.parametrize("bad", [1, -1, True, 2.5])
def test_patch_encoder_rejects_invalid_size(inputs, bad):
    cfg, _ = inputs
    with pytest.raises(ValueError):
        Net(cfg.replace(scale_patch_size=bad), lookback=64)


def test_hybrid_shape_reads_only_visible_peer_sequences(inputs):
    cfg, raw = inputs
    torch.manual_seed(31)
    net = Net(cfg, lookback=64).eval()
    batch = batch_to_torch(raw, torch.device("cpu"))
    valid = batch["ctx_valid"] & ~batch["econ_excl"] & batch["ctx_mask"].any(dim=-1)
    assert valid.any() and (~valid).any()
    with torch.no_grad():
        net.hybrid_shape.weight.normal_(0, 0.05)
        net.fusion.mlp2.weight.normal_(0, 0.05)
        base = net(batch)
        # Keep pair statistics and XS features fixed to isolate the new sequence path.
        changed = batch["ctx_x"] + 4.0
        bad = net({**batch, "ctx_x": torch.where(valid[..., None, None], batch["ctx_x"], changed)})
        visible = net({**batch, "ctx_x": torch.where(valid[..., None, None], changed, batch["ctx_x"])})
    for key in OUT:
        assert torch.equal(base[key], bad[key]), key
    assert not torch.equal(base["logits"], visible["logits"])


@pytest.mark.parametrize("inference", [torch.no_grad, torch.inference_mode])
def test_cpu_self_empty_fusion_bypasses_only_inference_attention(inputs, inference):
    cfg, raw = inputs
    net = Net(cfg.replace(mode="self"), lookback=64).eval()
    batch = batch_to_torch(raw, "cpu")
    with torch.no_grad():
        net.hybrid_shape.weight.normal_(0, 0.05)
        net.fusion.mlp2.weight.normal_(0, 0.05)
    calls = []
    handles = [m.register_forward_hook(lambda module, *_: calls.append(module))
               for m in (net.fusion.pool, net.fusion.read)]
    try:
        with torch.enable_grad():
            legacy = net(batch)
        assert calls == [net.fusion.pool, net.fusion.read]
        calls.clear()
        rng = torch.get_rng_state()
        with inference():
            fast = net(batch)
        assert not calls
        assert torch.equal(rng, torch.get_rng_state())
        for a, b in [(legacy[key], fast[key]) for key in OUT] + [
                (legacy["diag"][key], fast["diag"][key]) for key in ("gate", "gate_mean")]:
            assert a.detach().contiguous().numpy().tobytes() == b.contiguous().numpy().tobytes()
        net.train()
        with torch.no_grad():
            net(batch)
        assert calls == [net.fusion.pool, net.fusion.read]
        calls.clear()
        net.eval().set_mode("relational")
        with inference():
            net({**batch, "ctx_valid": torch.zeros_like(batch["ctx_valid"])})
        assert calls == [net.fusion.pool, net.fusion.read]
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize("device,training,grad_enabled,skips", [
    ("cpu", False, False, True),
    ("cpu", True, False, False),
    ("cpu", False, True, False),
    ("meta", False, False, False),
])
def test_direct_empty_fusion_flag_respects_inference_mode(device, training, grad_enabled, skips, monkeypatch):
    fusion = LatentSetFusion(NetConfig(d_model=8, heads=2, r_latent=2, n_q=3)).to(device).train(training)
    # Isolate the module's training guard from the attention dropouts' own modes.
    fusion.pool.drop.eval()
    fusion.read.drop.eval()
    seen = []
    pooled_terms = fusion.pooled_terms

    def observe(*args):
        seen.append(True)
        return pooled_terms(*args)

    monkeypatch.setattr(fusion, "pooled_terms", observe)
    target = torch.zeros(1, 8, device=device)
    with torch.set_grad_enabled(grad_enabled):
        fusion(target, target[:, None, :], torch.zeros(1, 1, dtype=torch.bool, device=device),
               torch.zeros(1, 3, device=device), empty_inference=True)
    assert len(seen) == (0 if skips else 1)


@pytest.mark.parametrize("peers", ["none", "one_per_row", "mixed"])
def test_compact_hybrid_context_matches_dense_values_and_gradients(inputs, monkeypatch, peers):
    cfg, raw = inputs
    cfg = cfg.replace(dropout=0.0, context_dropout=0.0, scale_encoder_dropout=0.0, scale_encoder_drop_path=0.0)
    dense = Net(cfg, lookback=64)
    compact = Net(cfg, lookback=64, compact_hybrid_context=True)
    with torch.no_grad():
        dense.hybrid_shape.weight.normal_(0, 0.05)
        dense.fusion.mlp2.weight.normal_(0, 0.05)
    compact.load_state_dict(dense.state_dict(), strict=True)
    batch = batch_to_torch(raw, torch.device("cpu"))
    valid = batch["ctx_valid"] & ~batch["econ_excl"] & batch["ctx_mask"].any(dim=-1)
    if peers == "none":
        valid = torch.zeros_like(valid)
    elif peers == "one_per_row":
        valid = valid & (valid.long().cumsum(1) == 1)
    batch["ctx_valid"] = valid
    encoded_rows = []
    encode = compact.encoder.encode

    def count_rows(x, *args, **kwargs):
        encoded_rows.append(x.shape[0])
        return encode(x, *args, **kwargs)

    monkeypatch.setattr(compact.encoder, "encode", count_rows)
    expected, actual = dense(batch), compact(batch)
    # Without any valid peer the compact path skips the empty peer encode (values and gradients still match below).
    assert encoded_rows == [valid.shape[0]] + ([int(valid.sum())] if bool(valid.any()) else [])
    for key in OUT:
        torch.testing.assert_close(expected[key], actual[key])
    sum(expected[key].square().mean() for key in OUT).backward()
    sum(actual[key].square().mean() for key in OUT).backward()
    grads = dict(compact.named_parameters())
    for name, param in dense.named_parameters():
        torch.testing.assert_close(param.grad, grads[name].grad, atol=2e-6, rtol=1e-4, msg=name)

    encoded_rows.clear()
    with torch.no_grad():
        dense.eval()
        compact.eval()
        expected, actual = dense(batch), compact(batch)
    assert encoded_rows == [valid.shape[0], valid.numel()]
    for key in OUT:
        assert torch.equal(expected[key], actual[key]), key


def test_compact_hybrid_context_respects_training_dropout_mask(inputs, monkeypatch):
    cfg, raw = inputs
    cfg = cfg.replace(context_dropout=0.4)
    net = Net(cfg, lookback=64, compact_hybrid_context=True)
    batch = batch_to_torch(raw, torch.device("cpu"))
    base_valid = batch["ctx_valid"] & ~batch["econ_excl"] & batch["ctx_mask"].any(dim=-1)
    seen = []
    forward = net._hybrid_shape_term

    def observe(batch, valid, **kwargs):
        seen.append(valid.clone())
        return forward(batch, valid, **kwargs)

    monkeypatch.setattr(net, "_hybrid_shape_term", observe)
    with torch.no_grad():
        net.hybrid_shape.weight.normal_(0, 0.05)
        net.fusion.mlp2.weight.normal_(0, 0.05)
        torch.manual_seed(11)
        first = net(batch)
        assert 0 < int(seen[0].sum()) < int(base_valid.sum())
        assert not (seen[0] & ~base_valid).any()
        disturbed = {**batch, "ctx_x": torch.where(seen[0][..., None, None], batch["ctx_x"], batch["ctx_x"] + 4.0)}
        torch.manual_seed(11)
        repeat = net(disturbed)
    assert torch.equal(seen[0], seen[1])
    for key in OUT:
        assert torch.equal(first[key], repeat[key]), key


def test_compact_hybrid_context_is_opt_in_and_changes_checkpoint_identity(inputs):
    net, _ = inputs
    dense = load_config(V2, overrides=["net.head_shape=hybrid"])
    explicit_dense = load_config(V2, overrides=["net.head_shape=hybrid", "budget.compact_hybrid_context=false"])
    compact = load_config(V2, overrides=["net.head_shape=hybrid", "budget.compact_hybrid_context=true"])
    assert "compact_hybrid_context" not in dense.get("budget", {})
    assert config_hash(compact) != config_hash(dense)
    assert config_hash(compact) != config_hash(explicit_dense)
    data_cfg = DataConfig.from_config(dense)
    cpu = torch.device("cpu")
    dense_net = build_net(net, data_cfg, dense, cpu)
    compact_net = build_net(net, data_cfg, compact, cpu)
    assert not dense_net.compact_hybrid_context
    assert compact_net.compact_hybrid_context
    compact_net.load_state_dict(dense_net.state_dict(), strict=True)

    with pytest.raises(TrainingError, match="unsupported"):
        build_net(net, data_cfg, compact, torch.device("meta"))
    with pytest.raises(TrainingError, match="net.head_shape=hybrid"):
        build_net(net.replace(head_shape="pooled"), data_cfg, compact, cpu)
    with pytest.raises(TrainingError, match="must be a boolean"):
        build_net(net, data_cfg, {"budget": {"compact_hybrid_context": "true"}}, cpu)


def _train_and_measure(inputs, device, *, compact_hybrid_context=False):
    cfg, raw = inputs
    torch.manual_seed(23)
    net = Net(cfg, lookback=64, compact_hybrid_context=compact_hybrid_context).to(device)
    batch = batch_to_torch(raw, device)
    assert np.count_nonzero(raw["xs_n"] >= cfg.rel_min_peers) == len(raw["xs_n"])
    assert np.count_nonzero(raw["fresh_n"]) > 0
    # Plain SGD keeps the test focused on model and score operators.
    optimizer = torch.optim.SGD(net.parameters(), lr=0.025)
    found = set()
    fresh_location = False
    fresh_terms = 1 + len(cfg.lead_lags)
    for _ in range(3):
        optimizer.zero_grad()
        output = net(batch)
        multiplier = output["scale_mult"][..., None]
        loss = dist.gmm_crps(output["logits"], output["mu"] * multiplier, output["sigma"] * multiplier,
                             batch["y"] / batch["scale"]).mean()
        loss.backward()
        for name, p in net.named_parameters():
            if p.grad is not None:
                assert p.device == p.grad.device == device
                gradient = p.grad.detach().cpu().numpy()
                assert np.isfinite(gradient).all(), name
                if name == "cross.loc.weight":
                    fresh_location |= bool(np.any(gradient[:fresh_terms]))
                if np.any(gradient):
                    found.add(name)
        optimizer.step()
    for prefix in ("encoder.", "fusion.pool.", "hybrid_shape.", "scale_encoder.", "xs.", "cross.", "scale_branch."):
        assert any(name.startswith(prefix) for name in found), (prefix, sorted(found))
    assert fresh_location, "a fresh peer must train the Cross-Channel location terms"
    net.eval()
    with torch.no_grad():
        expected = net(batch)
        net.set_mode("self")
        actual = net({key: val for key, val in batch.items()
                      if not key.startswith(("ctx_", "xs_", "pair_", "fresh_", "econ_"))})
    assert any(not torch.equal(expected[key].cpu(), actual[key].cpu()) for key in OUT)
    return net.block_param_counts()


def test_full_hybrid_cpu_forward_backward(inputs):
    counts = _train_and_measure(inputs, torch.device("cpu"))
    assert counts["encoder"] > 0 and counts["fusion"] > 0


@pytest.mark.filterwarnings("error:The operator .*will fall back")
@pytest.mark.parametrize("compact", [False, True])
def test_full_hybrid_amd_directml_forward_backward(inputs, compact):
    if os.environ.get("RMF_DML_GPU_TESTS") != "1":
        pytest.skip("requires opt-in AMD DirectML in an isolated test process")
    device = _amd()
    assert "AMD" in device_report(device)["name"]
    _train_and_measure(inputs, device, compact_hybrid_context=compact)
