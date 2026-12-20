"""Boundary regressions for the opt-in 1.6.1 architecture settings."""

import json

import pytest
import torch

from conftest import small_overrides
from rmf.config import ConfigError, config_hash, load_config
from rmf.models.fourier import termstruct_ortho_basis
from rmf.models.net import Head, NetConfig, init_geom_sigma, init_mu
from rmf.models.scale_encoder import ScaleEncoder, causal_rough_vol_features


def test_ortho_grid_width_is_validated_without_limiting_raw_termstruct():
    halflives = tuple(range(1, 32))
    override = "net.termstruct_halflives=" + json.dumps(halflives)
    raw = load_config(overrides=small_overrides() + [override, "net.query_basis=termstruct"])
    assert raw["net"]["termstruct_halflives"] == list(halflives)
    with pytest.raises(ConfigError, match=r"termstruct_ortho supports at most 30"):
        load_config(overrides=small_overrides() + [override, "net.query_basis=termstruct_ortho"])
    with pytest.raises(ValueError, match=r"termstruct_ortho supports at most 30"):
        NetConfig(query_basis="termstruct_ortho", termstruct_halflives=halflives, cat_vocab_sizes=(2,) * 5).validate()


def test_ortho_conditioning_is_validated_before_forward():
    with pytest.raises(ValueError, match=r"termstruct_ortho is ill-conditioned"):
        NetConfig(query_basis="termstruct_ortho", termstruct_halflives=(2.0, 2.00000001, 32.0),
                  cat_vocab_sizes=(2,) * 5).validate()

    halflives = (2.0, 8.0, 32.0, 128.0)
    with torch.inference_mode():
        termstruct_ortho_basis(torch.tensor([[1.0, 17.0]], dtype=torch.float64), halflives)
    query = torch.tensor([[1.0, 17.0]], dtype=torch.float64, requires_grad=True)
    termstruct_ortho_basis(query, halflives).sum().backward()
    assert torch.isfinite(query.grad).all()


@pytest.mark.parametrize("tiny_half_life", [1e-40, 1e-320])
def test_ortho_rejects_unrepresentable_float32_basis(tiny_half_life):
    with pytest.raises(ValueError, match="termstruct_halflives representable in the float32 basis"):
        NetConfig(query_basis="termstruct_ortho", termstruct_halflives=(tiny_half_life, 8.0, 32.0),
                  cat_vocab_sizes=(2,) * 5).validate()


@pytest.mark.parametrize(("k", "symmetric"), [(1, False), (3, False), (4, False), (4, True), (8, True)])
def test_geom_ladder_widths_respect_high_sigma_floor(k, symmetric):
    sigma_floor = 0.79
    mu = torch.tensor(init_mu(k), dtype=torch.float64)
    sigma = init_geom_sigma(k, mu, sigma_floor, symmetric=symmetric)
    assert (sigma > sigma_floor).all()
    assert (mu.square() + sigma.square()).mean().item() == pytest.approx(1.0, abs=1e-14, rel=0.0)
    if symmetric:
        assert torch.equal(sigma[:k // 2], sigma[k // 2:])

    config = NetConfig(family="D", head_shape="hybrid", loc_mode="structured", head_scale="unit",
                       head_symmetric=symmetric, mixture_k=k, sigma_floor=sigma_floor, gmm_init="geom_ladder",
                       cat_vocab_sizes=(2,) * 5).validate()
    logits, means, widths = Head(config)(None, torch.tensor([[[1.0, 4.0]]]), None)
    assert (widths > sigma_floor).all()
    variance = (logits.softmax(dim=-1) * (means.square() + widths.square())).sum()
    assert variance.item() == pytest.approx(1.0, abs=1e-6, rel=0.0)


def test_geom_ladder_rejects_an_infeasible_floor():
    with pytest.raises(ValueError, match="sigma_floor below the common width"):
        init_geom_sigma(1, torch.zeros(1), 1.0)


@pytest.mark.parametrize("rough_vol", [False, True])
def test_directional_and_rough_features_read_raw_base_columns(rough_vol):
    rng = torch.Generator().manual_seed(27)
    encoder = ScaleEncoder(9, 5, width=16, kind="transformer", shape_dim=3, loc=True,
                           dir_feats=True, rough_vol=rough_vol, seed=11).eval()
    with torch.no_grad():
        weights = [encoder.scale_w, encoder.shape_w, encoder.loc_w]
        if rough_vol:
            weights.append(encoder.scale_rough_w)
        for weight in weights:
            weight.copy_(0.1 * torch.randn(weight.shape, generator=rng))

    raw = torch.randn(2, 10, 9, generator=rng)
    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[0, :3] = False
    mask[0, 6] = False
    mask[1] = False
    masked_nan = raw.masked_fill(~mask.unsqueeze(-1), float("nan"))
    query_scalars = torch.randn(2, 5, generator=rng)
    queries = torch.tensor([[[0.0, 1.0], [1.0, 21.0]]] * 2)

    state = encoder.encode(raw, mask, query_scalars)
    expected = encoder.forward_all(raw, mask, queries, query_scalars)
    if rough_vol:
        actual = encoder.forward_all(masked_nan, mask, queries, query_scalars)
        assert torch.equal(encoder.encode(masked_nan, mask, query_scalars), state)
        for got, want in zip(actual, expected):
            assert torch.isfinite(got).all()
            assert torch.equal(got, want)
    scale, shape, _ = expected
    assert torch.equal(shape, encoder.shape_term(state, mask.any(dim=1)))
    assert torch.equal(scale, encoder.scale_term(state, queries, mask.any(dim=1), tgt_x=raw, tgt_mask=mask))

    zeros = causal_rough_vol_features(torch.zeros_like(raw), mask)
    assert zeros[0, 0] < 0.0 and torch.isfinite(zeros).all()
    assert torch.count_nonzero(zeros[1]).item() == 0


def test_cross_location_floor_is_available_for_matched_placebo():
    overrides = small_overrides() + [
        "net.head_shape=hybrid", "net.mode=placebo", "net.cross_channel=true", "net.cross_loc_mass_floor=true",
    ]
    config = load_config(overrides=overrides)
    restored = NetConfig.from_dict({**config["net"], "cat_vocab_sizes": [2] * 5})
    assert restored.mode == "placebo" and restored.cross_loc_mass_floor
    with pytest.raises(ConfigError, match="cross_loc_mass_floor=true"):
        load_config(overrides=overrides + ["net.mode=self"])


def test_new_explicit_neutral_architecture_keys_serialize_like_missing_keys():
    overrides = small_overrides() + ["net.head_shape=hybrid"]
    neutral = [
        "net.scale_encoder_alibi=false", "net.scale_encoder_rough_vol=false", "net.gmm_init=equal",
        "net.hybrid_loc_bound=0.0", "net.cross_loc_bound=0.0", "net.cross_loc_mass_floor=false",
    ]
    old = load_config(overrides=overrides)
    explicit = load_config(overrides=overrides + neutral)
    assert config_hash(old) == config_hash(explicit)
    old_net = NetConfig.from_dict({**old["net"], "cat_vocab_sizes": [2] * 5})
    new_net = NetConfig.from_dict({**explicit["net"], "cat_vocab_sizes": [2] * 5})
    assert old_net.to_dict() == new_net.to_dict()
