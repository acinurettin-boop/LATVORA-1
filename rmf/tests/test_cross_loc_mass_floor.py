"""Opt-in location mass floor: fixed geometry and native compatibility."""
import math

import pytest
import torch

from rmf.artifact import CORE_VERSION, KIND_NET, save_artifact
from rmf.config import ConfigError, config_hash, load_config
from rmf.evaluate import load_member
from rmf.ids import CATEGORY_FIELDS
from rmf.models.cross_channel import _cross_tokens, cross_tokens
from rmf.models.net import Net, NetConfig
from rmf.trainer import batch_to_torch
from test_full_hybrid import OUT, V2, inputs  # noqa: F401  (shared native REL fixture)


KEY = "cross_loc_mass_floor"


def tensor_bytes(x):
    return x.detach().contiguous().numpy().tobytes()


def check_bytes(old, new, keys=OUT):
    for key in keys:
        assert tensor_bytes(old[key]) == tensor_bytes(new[key]), key


def history(dtype, case):
    """Orthonormal zero-mean deterministic histories with known correlations."""
    y = torch.tensor([-1., -1., 1., 1.], dtype=dtype).repeat(8)
    u = torch.tensor([-1., 1., -1., 1.], dtype=dtype).repeat(8)
    v = y * u
    if case == "independent":
        return .25 * u + .5 * v + math.sqrt(1 - .25**2 - .5**2) * y, (u, v)
    if case == "correlated":
        a = .25 * y + math.sqrt(1 - .25**2) * u
        b = .25 * y + math.sqrt(1 - .25**2) * (.5 * u + math.sqrt(.75) * v)
        return y, (a, b)
    if case in ("duplicate", "strong"):
        r = .25 if case == "duplicate" else .75
        p = r * y + math.sqrt(1 - r**2) * u
        return y, (p,) * (2 if case == "duplicate" else 3)
    r = {"zero": 0., "weak": .125, "negative": -.125, "tiny": 2.**-24, "boundary": 1., "missing": .5}[case]
    return y, (r * y + math.sqrt(1 - r**2) * u,)


@pytest.mark.parametrize("case,legacy,candidate", [
    ("weak", 2., .25), ("negative", -2., -.25), ("tiny", 0., 2.**-23), ("zero", 0., 0.),
    ("duplicate", 2., 1.), ("correlated", 2., 1.), ("independent", 2., 1.5),
    ("boundary", 2., 2.), ("strong", 2., 2.), ("missing", 0., 0.),
])
def test_location_summary_stable_mass_and_legacy_consumers(case, legacy, candidate):
    dtype = torch.float64
    y, peers = history(dtype, case)
    x = torch.stack(peers).unsqueeze(0)
    valid = torch.full((1, len(peers)), case != "missing", dtype=torch.bool)
    batch = {"pair_z": x, "tgt_pair_z": y.unsqueeze(0), "pair_obs": torch.ones_like(x, dtype=torch.bool),
             "tgt_pair_obs": torch.ones((1, y.numel()), dtype=torch.bool)}
    for k, value in (("fresh_z", 2.), ("fresh_n", 1.), ("fresh_sq", 4.), ("ctx_dt", 0.), ("ctx_bar", 0.)):
        batch[k] = torch.full(valid.shape, value, dtype=dtype)
    tok, summ = cross_tokens(batch, valid, (1,), 0., 20)
    tok_on, summ_on, location = _cross_tokens(batch, valid, (1,), 0., 20, tokens=True, loc_mass_floor=True)
    assert tensor_bytes(tok) == tensor_bytes(tok_on)
    assert tensor_bytes(summ) == tensor_bytes(summ_on)
    assert summ[0, 0].item() == pytest.approx(legacy, rel=1e-12, abs=2e-15)
    assert location[0, 0].item() == pytest.approx(candidate, rel=1e-12, abs=2e-15)
    if case in ("strong", "boundary", "missing", "zero"):
        assert tensor_bytes(summ[:, :1]) == tensor_bytes(location[:, :1])


@pytest.fixture(scope="module")
def weak_batch(inputs):
    cfg, raw = inputs
    batch = batch_to_torch(raw, "cpu")
    valid = batch["ctx_valid"] & ~batch["econ_excl"] & batch["ctx_mask"].any(dim=-1)
    assert valid.any(dim=1).all() and batch["pair_z"].shape[-1] >= 32
    # Keep a single eligible native sequence and give its Cross Channel an exactly specified pair history.
    # Its 32 observations activate _corr. This fixture changes no upstream feature producer.
    use = valid & (valid.to(torch.int64).cumsum(dim=1) == 1)
    y, (peer,) = history(torch.float32, "weak")
    pair_z = torch.zeros_like(batch["pair_z"])
    pair_z[..., -32:] = peer.expand_as(pair_z[..., -32:]) * use.unsqueeze(-1)
    pair_obs = torch.zeros_like(batch["pair_obs"])
    pair_obs[..., -32:] = use.unsqueeze(-1)
    tgt_pair_z = torch.zeros_like(batch["tgt_pair_z"])
    tgt_pair_z[..., -32:] = y
    tgt_pair_obs = torch.zeros_like(batch["tgt_pair_obs"])
    tgt_pair_obs[..., -32:] = True
    batch.update(ctx_valid=use, pair_z=pair_z, pair_obs=pair_obs, tgt_pair_z=tgt_pair_z,
                 tgt_pair_obs=tgt_pair_obs, fresh_n=use.to(torch.float32),
                 fresh_z=2. * use.to(torch.float32), fresh_sq=4. * use.to(torch.float32))
    return cfg, batch


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_zero_location_identical_parameters_outputs_and_rng(weak_batch, seed):
    cfg, batch = weak_batch
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        legacy = Net(NetConfig.from_dict(cfg.to_dict()), lookback=64)
        init_rng = torch.get_rng_state()
        torch.random.default_generator.manual_seed(seed)
        active = Net(cfg.replace(cross_loc_mass_floor=True), lookback=64)
        assert torch.equal(init_rng, torch.get_rng_state())
        left, right = legacy.state_dict(), active.state_dict()
        assert left.keys() == right.keys()
        assert all(tensor_bytes(left[k]) == tensor_bytes(right[k]) for k in left)
        active.load_state_dict(left, strict=True)
        torch.random.default_generator.manual_seed(seed)
        after_legacy = legacy(batch)
        forward_rng = torch.get_rng_state()
        torch.random.default_generator.manual_seed(seed)
        after_active = active(batch)
        assert torch.equal(forward_rng, torch.get_rng_state())
        check_bytes(after_legacy, after_active)
        check_bytes(after_legacy["diag"], after_active["diag"], ("gate", "gate_mean", "n_pooled"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_only_location_gradient_and_same_weight_self_bypass(weak_batch, dtype):
    cfg, case = weak_batch
    batch = {k: v.to(dtype) if v.is_floating_point() else v for k, v in case.items()}
    legacy = Net(cfg, lookback=64).eval().to(dtype)
    active = Net(cfg.replace(cross_loc_mass_floor=True), lookback=64).eval().to(dtype)
    active.load_state_dict(legacy.state_dict(), strict=True)
    a, b = legacy(batch), active(batch)
    check_bytes(a, b)
    # Native nonzero slope for the signed projection at identical initial predictive laws.
    for model, out, scale in ((legacy, a, 1.), (active, b, .125 * 32 / (32 + cfg.pair_shrinkage))):
        weight, bias = torch.autograd.grad(out["mu"].mean(), (model.cross.loc.weight, model.cross.loc.bias))
        assert torch.isfinite(weight).all() and weight[0].count_nonzero() > 0
        assert torch.isfinite(bias).all() and bias[0].item() == pytest.approx(2. * scale, rel=2e-6)
    with torch.no_grad():
        legacy.cross.loc.bias[0] = .125
        active.cross.loc.bias[0] = .125
        a, b = legacy(batch), active(batch)
        check_bytes(a, b, ("logits", "sigma", "scale_mult"))
        check_bytes(a["diag"], b["diag"], ("gate", "n_pooled", "cross_fresh_signal", "cross_frac_fresh"))
        c = cfg.mu_bound
        expect = c * (math.tanh(.25 / c) - math.tanh(.25 * .125 * 32 / (32 + cfg.pair_shrinkage) / c))
        torch.testing.assert_close(a["mu"] - b["mu"], torch.full_like(a["mu"], expect), rtol=2e-6, atol=2e-7)
        absent = {**batch, "ctx_valid": torch.zeros_like(batch["ctx_valid"])}
        check_bytes(legacy(absent), active(absent))

        legacy.set_mode("self")
        active.set_mode("self")
        own = {k: v for k, v in batch.items() if not k.startswith(("ctx", "pair_", "fresh_", "xs"))
               and k != "econ_excl"}
        check_bytes(legacy(own), active(own))
        legacy.set_mode("pooled")
        active.set_mode("pooled")
        check_bytes(legacy(batch), active(batch))


@pytest.mark.parametrize("extra", ["net.cross_channel=false", "net.head_shape=pooled", "net.mode=self", "net.mode=pooled"])
def test_fresh_option_refuses_inactive_or_other_architectures(extra, inputs):
    cfg, _ = inputs
    overrides = [f"net.{KEY}=true", extra]
    if not extra.startswith("net.head_shape="):
        overrides.append("net.head_shape=hybrid")
    with pytest.raises(ConfigError, match=KEY):
        load_config(V2, overrides=overrides)
    name, value = extra.removeprefix("net.").split("=")
    with pytest.raises(ValueError, match=KEY):
        Net(cfg.replace(cross_loc_mass_floor=True, **{name: False if value == "false" else value}), lookback=64)


def test_explicit_default_and_opt_in_artifact_identity(weak_batch, tmp_path):
    cfg, batch = weak_batch
    control = load_config(V2, overrides=["net.head_shape=hybrid"])
    explicit = load_config(V2, overrides=["net.head_shape=hybrid", f"net.{KEY}=false"])
    selected = load_config(V2, overrides=["net.head_shape=hybrid", f"net.{KEY}=true"])
    assert KEY not in control["net"]
    assert config_hash(control) == config_hash(explicit) != config_hash(selected)
    absent = cfg.to_dict()
    assert KEY not in absent
    explicit_cfg = NetConfig.from_dict({**absent, KEY: False})
    selected_cfg = NetConfig.from_dict({**absent, KEY: True})
    assert explicit_cfg.to_dict() == absent and selected_cfg.to_dict()[KEY] is True

    legacy = Net(cfg, lookback=64).eval()
    with torch.no_grad():
        legacy.cross.loc.bias[0].fill_(.125)
    scope = {"supported": [], "dh_range": {"delays": [0, 1], "h_min": 1, "h_max": 21}, "scope_mode": "grid"}
    v2 = {"cat_vocab": {k: [f"test{i}" for i in range(n - 1)]
                        for k, n in zip(CATEGORY_FIELDS, cfg.cat_vocab_sizes, strict=True)},
          "feature_schema": {"features": [f"f{i}" for i in range(cfg.n_features)],
                             "query_scalars": [f"q{i}" for i in range(cfg.n_q)]},
          "variant": "REL", "core_version": CORE_VERSION,
          "base_model_id": None, "basis_version": cfg.basis_version,
          "predict_limits": {"max_age_bars": None, "max_store_age_bars": None}}
    artifact_ids, loaded = [], []
    for i, n in enumerate((cfg, explicit_cfg, selected_cfg)):
        path = tmp_path / f"cross-{i}.rmf"
        artifact_ids.append(save_artifact(path, kind=KIND_NET, tensors=legacy.state_dict(),
                                          configs={"net": n.to_dict(), "data": {"lookback": 64}},
                                          scope=scope, calibration={"method": "none"}, schema="v2", v2=v2))
        member = load_member(path, "cpu")
        assert member.art.is_v2 and member.net.cfg.to_dict() == n.to_dict()
        assert all(tensor_bytes(t) == tensor_bytes(member.net.state_dict()[k]) for k, t in legacy.state_dict().items())
        loaded.append(member.net)
    assert artifact_ids[0] == artifact_ids[1] != artifact_ids[2]
    with torch.no_grad():
        base, same, active = (net(batch) for net in loaded)
        check_bytes(base, same)
        check_bytes(base, active, ("logits", "sigma", "scale_mult"))
        assert not torch.equal(base["mu"], active["mu"])
