"""Synthetic representation checks for the optional signed Hybrid location."""
import copy
import json
import math

import numpy as np
import pytest
import torch

from rmf import adapt, dist, latvora
from rmf.config import ConfigError, config_hash, load_config
from rmf.features import FeatureConfig, prepare
from rmf.ids import MetaTable
from rmf.models.fourier import query_basis
from rmf.models.loc_signals import n_psi, own_signals
from rmf.models.net import Net, NetConfig
from rmf.models.scale_encoder import causal_dir_features
from rmf.sampler import DataConfig, PanelSpec, build_batch
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars
from rmf.trainer import (
    anchored_param_names, batch_to_torch, build_net, explicit_param_names,
    net_config_from, optimizer_param_groups,
)
from test_full_hybrid import V2, inputs  # noqa: F401  (shared REL fixture)


_OUTPUTS = ("logits", "mu", "sigma", "scale_mult")
_WEIGHT = "hybrid_loc.weight"


def exact_outputs(old, new):
    for name in _OUTPUTS:
        assert old[name].detach().contiguous().numpy().tobytes() == new[name].detach().contiguous().numpy().tobytes(), name


def summaries(out, batch):
    args = out["logits"], out["mu"], out["sigma"]
    mean = dist.gmm_mean(*args)
    scale = batch["scale"] * out["scale_mult"]
    return scale * mean, dist.gmm_prob_above(*args, torch.zeros_like(mean))


@pytest.fixture(scope="module")
def daily_null():
    bar = 86400.
    profile = latvora.profile("SELF", bar, preset="full-hybrid")
    config = load_config(overrides=[f"{k}={json.dumps(v)}" for k, v in profile["overrides"].items()])
    dcfg = DataConfig.from_config(config)
    assert dcfg.lookback == 64 and dcfg.pair_window == 128
    frame, metadata = make_synthetic_bars("null", 1, 656, bar, 11)
    price = float(frame["close"].iloc[527])
    widths = (3 + np.arange(128)) / 8192.
    perm = np.r_[(37 * np.arange(127) + 11) % 127, 127]
    queries = np.asarray(dcfg.eval_dh)
    tensors = []
    for width in (widths, widths[perm]):
        history = frame.copy()
        history.loc[528:, "open"] = price
        history.loc[528:, "close"] = price
        history.loc[528:, "high"] = price * (1. + width)
        history.loc[528:, "low"] = price / (1. + width)
        store = Store.build(history, MetaTable.from_dict(metadata), name="signed-hybrid-null")
        (sid,) = store.streams
        prep = prepare(store, FeatureConfig.from_config(config))
        panel = PanelSpec("signed-hybrid-null", [sid], [], bar)
        item = (sid, len(history) - 1, int(history["bar_close"].iloc[-1]))
        raw = build_batch(prep, [item], panel, queries[:, 0], queries[:, 1], dcfg,
                          exit_before_ns=None, with_labels=False)
        tensors.append(batch_to_torch(raw, "cpu"))
    batch = {name: torch.cat([row[name] for row in tensors]) for name in tensors[0]}
    assert batch["tgt_mask"].all() and batch["tgt_pair_obs"].all()
    assert not batch["y_valid"].any()
    assert not torch.equal(batch["tgt_x"][0, :, 1], batch["tgt_x"][1, :, 1])
    own, ok = own_signals(batch)
    assert ok.all() and own.count_nonzero() == 0
    assert causal_dir_features(batch["tgt_x"], batch["tgt_mask"]).count_nonzero() == 0
    ncfg = net_config_from(config["net"], prep.meta, n_features=prep.n_features, n_q=prep.n_q,
                           slot_season=prep.slot_season, funding_state=prep.funding_state)
    return config, dcfg, ncfg, batch


@pytest.mark.parametrize("seed", [11, 23, 47])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_zero_hybrid_readout_preserves_native_self_and_can_receive_direction_gradient(daily_null, seed, dtype):
    config, dcfg, ncfg, batch = daily_null
    batch = {name: value.to(dtype) if value.is_floating_point() else value for name, value in batch.items()}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        old = build_net(ncfg, dcfg, config, "cpu").to(dtype)
        after_init = torch.get_rng_state()
        torch.random.default_generator.manual_seed(seed)
        new = build_net(ncfg.replace(hybrid_loc=True), dcfg, config, "cpu").to(dtype)
        assert torch.equal(after_init, torch.get_rng_state())
        other = old.state_dict()
        assert set(new.state_dict()) - set(other) == {_WEIGHT}
        assert all(torch.equal(new.state_dict()[name], tensor) for name, tensor in other.items())
        assert new.hybrid_loc.weight.count_nonzero() == 0
        assert new.hybrid_loc.weight.shape == (ncfg.d_model, n_psi(ncfg.query_basis, *ncfg.basis))
        assert new.n_params() - old.n_params() == new.hybrid_loc.weight.numel()
        assert new.param_report()["blocks"]["hybrid_loc"] == new.hybrid_loc.weight.numel()

        # Training-mode forward checks dropout stream parity without a fitting step.
        torch.random.default_generator.manual_seed(seed)
        old_out = old(batch)
        after_forward = torch.get_rng_state()
        torch.random.default_generator.manual_seed(seed)
        new_out = new(batch)
        assert torch.equal(after_forward, torch.get_rng_state())
        exact_outputs(old_out, new_out)

        old.eval()
        new.eval()
        ref = old(batch)
        state = []
        handle = new.fusion.register_forward_hook(lambda _m, _a, out: state.append(out[0]))
        try:
            current = new(batch)
        finally:
            handle.remove()
        exact_outputs(ref, current)
        assert len(state) == 1
        mean, p_up = summaries(current, batch)
        for values in (mean, p_up):
            for row in range(len(batch["tgt_x"])):
                grad, = torch.autograd.grad(values[row].mean(), new.hybrid_loc.weight, retain_graph=True)
                assert torch.isfinite(grad).all() and grad.count_nonzero() > 0

        # One synthetic, fixed projection of the two distinct fused states.
        delta = (state[0][1] - state[0][0]).detach()
        assert delta.norm() > 0
        with torch.no_grad():
            new.hybrid_loc.weight[:, -1].copy_(.1 * delta / delta.norm())
            shifted = new(batch)
            sign_mean, sign_up = summaries(shifted, batch)
            eps = torch.finfo(dtype).eps
            assert (sign_mean - mean).abs().max() > 32 * eps * batch["scale"].max()
            assert (sign_up[1] - sign_up[0]).abs().max() > 32 * eps
            for name in ("logits", "sigma", "scale_mult"):
                assert torch.equal(current[name], shifted[name])
            new.hybrid_loc.weight.zero_()
            exact_outputs(ref, new(batch))


def test_enabled_hybrid_location_uses_existing_lr_decay_and_resolution_transfer_policy(daily_null):
    config, dcfg, ncfg, _ = daily_null
    model = build_net(ncfg.replace(hybrid_loc=True), dcfg, config, "cpu")
    params = dict(model.named_parameters())
    assert _WEIGHT in explicit_param_names(model)
    assert _WEIGHT not in anchored_param_names(model)
    assert not adapt._is_explicit(_WEIGHT)   # learned coordinates depend on the accompanying fusion body
    for decay_loc in (False, True):
        groups = optimizer_param_groups(model, "structured", .02, lr=.003, loc_lr_mult=.12, decay_loc=decay_loc)

        def options_for(name):
            return next((group["lr"], group["weight_decay"]) for group in groups
                        if any(param is params[name] for param in group["params"]))

        assert options_for(_WEIGHT) == options_for("loc_own.own_weight")
        assert options_for(_WEIGHT) == (.003 * .12, .02 if decay_loc else 0.)
        assert options_for("hybrid_shape.weight")[0] == .003


def test_hybrid_location_is_identity_neutral_when_disabled_and_requires_matching_weights(daily_null):
    config, dcfg, ncfg, _ = daily_null
    legacy = copy.deepcopy(config)
    del legacy["net"]["hybrid_loc"]
    assert config_hash(legacy) == config_hash(config)
    on = copy.deepcopy(config)
    on["net"]["hybrid_loc"] = True
    assert config_hash(on) != config_hash(config)
    legacy_net = ncfg.to_dict()
    assert "hybrid_loc" not in legacy_net
    restored = NetConfig.from_dict(legacy_net)
    assert restored.to_dict() == legacy_net
    assert NetConfig.from_dict({**legacy_net, "hybrid_loc": False}).to_dict() == legacy_net
    assert ncfg.replace(hybrid_loc=True).to_dict()["hybrid_loc"] is True

    off = build_net(ncfg, dcfg, config, "cpu")
    restored_off = Net(restored, lookback=dcfg.lookback)
    restored_off.load_state_dict(off.state_dict(), strict=True)
    enabled = build_net(ncfg.replace(hybrid_loc=True), dcfg, on, "cpu")
    restored_enabled = Net(NetConfig.from_dict(enabled.cfg.to_dict()), lookback=dcfg.lookback)
    restored_enabled.load_state_dict(enabled.state_dict(), strict=True)
    with pytest.raises(RuntimeError, match="hybrid_loc.weight"):
        restored_off.load_state_dict(enabled.state_dict(), strict=True)
    with pytest.raises(RuntimeError, match="hybrid_loc.weight"):
        restored_enabled.load_state_dict(off.state_dict(), strict=True)


@pytest.mark.parametrize("basis", ["fourier", "termstruct"])
def test_hybrid_location_uses_own_location_query_convention(daily_null, basis):
    _, dcfg, ncfg, _ = daily_null
    cfg = ncfg.replace(hybrid_loc=True, query_basis=basis)
    layer = Net(cfg, lookback=dcfg.lookback).hybrid_loc
    state = torch.full((1, cfg.d_model), .25)
    queries = torch.tensor([[[0., 1.], [1., 21.]]])
    psi = query_basis(queries, basis, *cfg.basis)
    if basis == "fourier":
        psi = torch.cat([psi, torch.ones_like(psi[..., :1])], dim=-1)
    assert layer.weight.shape[-1] == psi.shape[-1]
    with torch.no_grad():
        layer.weight[:, -1] = .5
    expected = cfg.mu_bound * torch.tanh((state @ layer.weight @ psi.transpose(1, 2)).squeeze(1) / cfg.mu_bound)
    torch.testing.assert_close(layer(state, queries), expected)


def test_hybrid_location_refuses_missing_hybrid_path_or_invalid_bound(daily_null):
    _, dcfg, ncfg, _ = daily_null
    with pytest.raises(ConfigError, match="hybrid_loc.*hybrid"):
        load_config(V2, overrides=["net.head_shape=pooled", "net.hybrid_loc=true"])
    with pytest.raises(ConfigError, match="hybrid_loc"):
        load_config(V2, overrides=['net.head_shape=hybrid', 'net.hybrid_loc="true"'])
    with pytest.raises(ValueError, match="hybrid_loc"):
        Net(ncfg.replace(head_shape="pooled", hybrid_loc=True), lookback=dcfg.lookback)
    with pytest.raises(ValueError, match="hybrid_loc"):
        Net(ncfg.replace(hybrid_loc=True, mu_bound=math.inf), lookback=dcfg.lookback)


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_active_fusion_rel_location_reads_only_valid_peer_sequences(inputs, seed):
    cfg, raw = inputs
    batch = batch_to_torch(raw, "cpu")
    valid = batch["ctx_valid"] & ~batch["econ_excl"] & batch["ctx_mask"].any(dim=-1)
    assert valid.any() and (~valid).any()
    moved = {**batch, "ctx_x": torch.where(valid[..., None, None], batch["ctx_x"] + 4., batch["ctx_x"])}
    masked = {**batch, "ctx_x": torch.where(valid[..., None, None], batch["ctx_x"], batch["ctx_x"] + 4.)}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(seed)
        model = Net(cfg.replace(hybrid_loc=True), lookback=64).eval()
        mlp = model.fusion.mlp2.weight
        mlp.copy_(.05 * torch.sin(.731 * torch.arange(mlp.numel()).reshape_as(mlp)))
        seen = []
        hook = model.fusion.register_forward_hook(lambda _m, _a, out: seen.append(out[0]))
        try:
            old_base, old_moved = model(batch), model(moved)
        finally:
            hook.remove()
        assert len(seen) == 2
        change = seen[1] - seen[0]
        row = change.norm(dim=1).argmax()
        assert change[row].norm() > 0.
        model.hybrid_loc.weight[:, -1].copy_(.1 * change[row] / change[row].norm())
        updated, updated_move = model(batch), model(moved)
        exact_outputs(updated, model(masked))
        base_delta = summaries(updated, batch)[0] - summaries(old_base, batch)[0]
        peer_delta = summaries(updated_move, moved)[0] - summaries(old_moved, moved)[0]
        roundoff = 32 * torch.finfo(base_delta.dtype).eps * batch["scale"][row].max()
        assert (peer_delta[row] - base_delta[row]).abs().max() > roundoff
        for before, after in ((old_base, updated), (old_moved, updated_move)):
            for name in ("logits", "sigma", "scale_mult"):
                assert torch.equal(before[name], after[name])
        model.hybrid_loc.weight.zero_()
        exact_outputs(old_base, model(batch))
        exact_outputs(old_moved, model(moved))


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_cpu_peer_reuse_preserves_both_hybrid_readouts(inputs, monkeypatch, seed):
    cfg, raw = inputs
    batch = batch_to_torch(raw, "cpu")
    valid = batch["ctx_valid"] & ~batch["econ_excl"] & batch["ctx_mask"].any(dim=-1)
    assert valid.any()
    row = valid.any(dim=1).nonzero(as_tuple=True)[0][0].item()
    batch = {name: value[row:row + 1].expand_as(value).contiguous() for name, value in batch.items()}
    b, n = batch["ctx_mask"].shape[:2]
    assert b > 1 and n > 1 and batch["ctx_x"].dtype == torch.float32
    valid = batch["ctx_valid"] & ~batch["econ_excl"] & batch["ctx_mask"].any(dim=-1)
    for name in ("ctx_x", "ctx_mask", "ctx_q", "ctx_cat"):
        assert torch.equal(batch[name][0], batch[name][1]), name
    moved = {**batch, "ctx_x": torch.where(valid[..., None, None], batch["ctx_x"] + 4., batch["ctx_x"])}
    assert not torch.equal(batch["ctx_x"], moved["ctx_x"])

    def bits(tensor):
        array = tensor.detach().contiguous().numpy()
        return array.dtype, array.shape, array.tobytes()

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(seed)
        model = Net(cfg.replace(hybrid_loc=True), lookback=64).eval()
        assert model.mode == "relational" and model.cfg.context_fusion
        assert not model._research_deduplicate_eval_peers
        for layer in (model.fusion.mlp2, model.hybrid_shape):
            weight = layer.weight
            weight.copy_(.05 * torch.sin(.731 * torch.arange(weight.numel()).reshape_as(weight)))

        calls = []
        encode = model.encoder.encode

        def trace_encode(x, mask, q, cat, *, chunk):
            calls.append((len(x), int(mask.any(dim=1).sum())))
            return encode(x, mask, q, cat, chunk=chunk)

        monkeypatch.setattr(model.encoder, "encode", trace_encode)

        def observe(value, reuse):
            calls.clear()
            fusion, location, shape = [], [], []
            handles = (
                model.fusion.register_forward_hook(lambda _m, _a, out: fusion.append(out[0])),
                model.hybrid_loc.register_forward_hook(lambda _m, args, out: location.append((args[0], out))),
                model.hybrid_shape.register_forward_hook(lambda _m, args, out: shape.append((args[0], out))),
            )
            try:
                model._research_deduplicate_eval_peers = reuse
                result = model(value)
            finally:
                for handle in handles:
                    handle.remove()
            assert len(calls) == 2 and len(fusion) == len(location) == len(shape) == 1
            assert fusion[0] is location[0][0] is shape[0][0]
            diag = {name: bits(item) if torch.is_tensor(item) else item for name, item in result["diag"].items()}
            output = {name: bits(result[name]) for name in _OUTPUTS}
            return output, diag, (fusion[0], location[0][1], shape[0][1]), tuple(calls)

        config = copy.deepcopy(model.cfg.to_dict())
        for shifted in (False, True):
            if shifted:
                weight = model.hybrid_loc.weight
                weight[:, -1].copy_(.1 * torch.cos(.437 * torch.arange(weight.shape[0])))
            state = {name: bits(tensor) for name, tensor in model.state_dict().items()}
            rng = bits(torch.get_rng_state())
            readouts = []
            for value in (batch, moved):
                off, off_diag, off_readouts, off_calls = observe(value, reuse=False)
                assert {name: bits(tensor) for name, tensor in model.state_dict().items()} == state
                assert model.cfg.to_dict() == config and bits(torch.get_rng_state()) == rng
                on, on_diag, on_readouts, on_calls = observe(value, reuse=True)
                assert {name: bits(tensor) for name, tensor in model.state_dict().items()} == state
                assert model.cfg.to_dict() == config and bits(torch.get_rng_state()) == rng
                for name in _OUTPUTS:
                    assert off[name] == on[name], name
                assert off_diag.keys() == on_diag.keys()
                for name in off_diag:
                    assert off_diag[name] == on_diag[name], name
                assert tuple(map(bits, off_readouts)) == tuple(map(bits, on_readouts))
                assert off_calls[0] == on_calls[0] and off_calls[0][0] == b
                assert off_calls[1] == (b * n, int(valid.sum()))
                assert on_calls[1][0] < off_calls[1][0]
                assert 0 < on_calls[1][1] < off_calls[1][1]
                readouts.append(off_readouts)
            (fused, delta, shape), (moved_fused, moved_delta, moved_shape) = readouts
            assert bits(fused) != bits(moved_fused) and bits(shape) != bits(moved_shape)
            if shifted:
                assert bits(delta) != bits(moved_delta)
            else:
                assert delta.count_nonzero() == moved_delta.count_nonzero() == 0
