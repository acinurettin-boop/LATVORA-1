"""Model families A / B / C: encoder, latent set, context attention, Net modes, ridge reference.

Random batches are built here (no dependency on the sampler).  GPU variants run for real: ``resolve_device("cuda")``
raises if the device is missing, so those tests fail rather than skip.
"""
from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest
import torch

from rmf import dist
from rmf.device import resolve_device
from rmf.models.context_attention import (ContextAttention, n_pair_features, pair_feature_names, pair_features,
                                           selection_score)
from rmf.models.encoder_tcn import (CausalConv, TCNEncoder, TokenLinear, grouped_matmul, last_n_valid_mean,
                                    receptive_field)
from rmf.models.net import Net, NetConfig, count_params
from rmf.models.reference_a import (ACfg, RidgeA, a_feature_names, a_features, as_gmm, dh_cell_ids, expand_queries,
                                    pair_features_np)

CAT_V = (5, 4, 3, 6, 4)
F_DIM, S_DIM = 9, 5


# ---------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------
def small_cfg(**kw) -> NetConfig:
    base = dict(family="B", d_model=16, layers=1, heads=2, r_latent=4, k_attend=3, cat_vocab_sizes=CAT_V, cat_dim=4,
                dropout=0.0)
    base.update(kw)
    return NetConfig(**base).validate()


def make_batch(seed=0, B=3, Nc=5, L=20, Lc=20, Lp=24, Q=3, p_valid=0.85, p_excl=0.1, p_obs=0.85):
    rng = np.random.default_rng(seed)

    def left_pad(prefix, length, min_len=6):
        lens = rng.integers(min_len, length + 1, size=prefix)
        return np.arange(length) >= (length - lens)[..., None]

    tgt_mask = left_pad((B,), L)
    ctx_mask = left_pad((B, Nc), Lc)
    ctx_valid = rng.random((B, Nc)) < p_valid
    econ_excl = rng.random((B, Nc)) < p_excl
    pair_obs = rng.random((B, Nc, Lp)) < p_obs
    tgt_pair_obs = rng.random((B, Lp)) < p_obs
    f32 = np.float32
    batch = {
        "tgt_x": (rng.normal(size=(B, L, F_DIM)) * tgt_mask[..., None]).astype(f32),
        "tgt_mask": tgt_mask,
        "tgt_q": rng.normal(size=(B, S_DIM)).astype(f32),
        "tgt_cat": np.stack([rng.integers(0, v, size=B) for v in CAT_V], axis=1).astype(np.int64),
        "ctx_x": (rng.normal(size=(B, Nc, Lc, F_DIM)) * ctx_mask[..., None]).astype(f32),
        "ctx_mask": ctx_mask,
        "ctx_valid": ctx_valid,
        "ctx_q": rng.normal(size=(B, Nc, S_DIM)).astype(f32),
        "ctx_cat": np.stack([rng.integers(0, v, size=(B, Nc)) for v in CAT_V], axis=-1).astype(np.int64),
        "ctx_dt": rng.uniform(0, 2, size=(B, Nc)).astype(f32),
        "ctx_bar": rng.uniform(-1, 3, size=(B, Nc)).astype(f32),
        "pair_z": (rng.normal(size=(B, Nc, Lp)) * pair_obs).astype(f32),
        "pair_obs": pair_obs,
        "tgt_pair_z": (rng.normal(size=(B, Lp)) * tgt_pair_obs).astype(f32),
        "tgt_pair_obs": tgt_pair_obs,
        "queries": np.stack([rng.integers(0, 2, size=(B, Q)), rng.choice([1, 5, 21], size=(B, Q))], axis=-1).astype(f32),
        "y": rng.normal(size=(B, Q)).astype(f32),
        "y_valid": rng.random((B, Q)) < 0.9,
        "scale": rng.uniform(0.01, 0.1, size=(B, Q)).astype(f32),
        "econ_excl": econ_excl,
        "n_pooled": (ctx_valid & ~econ_excl).sum(1).astype(np.int32),
    }
    return batch


def to_torch(batch, device):
    return {k: torch.as_tensor(v).to(device) for k, v in batch.items()}


def make_live(net: Net, seed=0, scale=0.3) -> Net:
    """Make the zero-initialised layers (fusion output, head output) non-zero so the context path is observable."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in (net.fusion.mlp2.weight, net.fusion.mlp2.bias, net.head.fc2.weight):
            p.copy_((torch.randn(p.shape, generator=g) * scale).to(p.device))
    return net


def build(cfg: NetConfig, device, live=True, seed=0) -> Net:
    torch.manual_seed(seed)
    net = Net(cfg).to(device).eval()
    return make_live(net, seed) if live else net


def forward_np(net: Net, batch, device):
    with torch.no_grad():
        out = net(to_torch(batch, device))
    return {k: out[k].detach().cpu() for k in ("logits", "mu", "sigma")}, out["diag"]


def perturb_ctx(batch, seed=123, vocab=CAT_V):
    """Replace ALL context-derived inputs (ctx_*, pair_*, tgt_pair_*, econ_excl, n_pooled) by unrelated random values."""
    rng = np.random.default_rng(seed)
    out = dict(batch)
    for k, v in batch.items():
        if k.startswith("ctx_") or k in ("pair_z", "pair_obs", "tgt_pair_z", "tgt_pair_obs", "econ_excl", "n_pooled"):
            if v.dtype == bool:
                out[k] = rng.random(v.shape) < 0.5
            elif v.dtype == np.int64:
                out[k] = np.stack([rng.integers(0, m, size=v.shape[:-1]) for m in vocab], axis=-1).astype(np.int64)
            elif v.dtype == np.int32:
                out[k] = rng.integers(0, 50, size=v.shape).astype(np.int32)
            else:
                out[k] = (rng.normal(size=v.shape) * 10).astype(v.dtype)
    return out


def permute_nc(batch, perm):
    out = dict(batch)
    for k, v in batch.items():
        if k in ("ctx_x", "ctx_mask", "ctx_valid", "ctx_q", "ctx_cat", "ctx_dt", "ctx_bar", "pair_z", "pair_obs", "econ_excl"):
            out[k] = v[:, perm]
    return out


def equal(a, b):
    return all(torch.equal(a[k], b[k]) for k in ("logits", "mu", "sigma"))


def maxdiff(a, b):
    return max(float((a[k] - b[k]).abs().max()) for k in ("logits", "mu", "sigma"))


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def dev(request):
    return resolve_device(request.param)


@pytest.fixture(scope="module")
def cpu():
    return resolve_device("cpu")


# ---------------------------------------------------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------------------------------------------------
def test_config_roundtrip_json_and_validation():
    cfg = small_cfg(family="C")
    d = cfg.to_dict()
    json.dumps(d)                                      # JSON-able (tuples -> lists)
    assert NetConfig.from_dict(d) == cfg
    assert NetConfig.from_dict(json.loads(json.dumps(d))) == cfg
    with pytest.raises(ValueError):
        NetConfig.from_dict({**d, "bogus": 1})
    bad = [dict(d_model=15, heads=2), dict(mu_bound=0.4), dict(sigma_floor=0.9), dict(dropout=1.0), dict(mode="x"),
           dict(family="Z"), dict(cat_vocab_sizes=(3, 3)), dict(mixture_k=0), dict(lead_lags=()), dict(tcn_kernel=1),
           dict(summary_scales=(0,)), dict(encoder="lstm")]
    for kw in bad:
        with pytest.raises(ValueError):
            small_cfg(**kw)
    assert NetConfig(cat_vocab_sizes=CAT_V).tcn_dilations == (1, 2, 4, 8, 16, 32)


def test_net_rejects_family_a_and_builds_the_patch_encoder():
    from rmf.models.encoder_patch import PatchEncoder
    with pytest.raises(ValueError):
        Net(small_cfg(family="A"))
    assert isinstance(Net(small_cfg(encoder="patch")).encoder, PatchEncoder)   # supported since package B


# ---------------------------------------------------------------------------------------------------------------------
# encoder
# ---------------------------------------------------------------------------------------------------------------------
def test_receptive_field_formula_and_assertion():
    assert receptive_field(3, (1, 2, 4, 8, 16, 32), 1) == 127
    assert small_cfg().receptive_field() == 127
    assert NetConfig(cat_vocab_sizes=CAT_V).receptive_field() == 253                    # defaults, 2 blocks
    with pytest.raises(ValueError):
        TCNEncoder(small_cfg(tcn_dilations=(1, 2), layers=1))                           # rf = 7 < 64
    with pytest.raises(ValueError):
        TCNEncoder(small_cfg(tcn_dilations=(1, 2, 4, 8, 16), layers=1))                 # rf = 63 < 64
    assert TCNEncoder(small_cfg(tcn_dilations=(1, 2, 4, 8, 16, 1), layers=1)).rf == 65  # rf >= 64 is accepted
    with pytest.raises(ValueError):
        Net(small_cfg(), lookback=300)                                                  # rf 127 < lookback


@pytest.mark.parametrize("dilation", [1, 2, 8, 32])
@pytest.mark.parametrize("n", [1, 7, 12, 67, 130])
def test_causal_conv_equals_torch_conv1d_and_is_causal(dilation, n):
    """The grouped-matmul conv is exactly nn.functional.conv1d with left padding (weights mapped by conv1d_weight)."""
    torch.manual_seed(0)
    d, length = 8, 40
    conv = CausalConv(d, 3, dilation)
    x = torch.randn(n, length, d)
    ref = torch.nn.functional.conv1d(torch.nn.functional.pad(x.transpose(1, 2), (2 * dilation, 0)),
                                     conv.conv1d_weight(), conv.bias, dilation=dilation).transpose(1, 2)
    assert torch.allclose(conv(x), ref, atol=1e-5, rtol=1e-5)
    x2 = x.clone()
    x2[:, 25:] += 1.0
    assert torch.allclose(conv(x)[:, :25], conv(x2)[:, :25], atol=1e-6)


@pytest.mark.parametrize("n", [1, 5, 64, 67, 128, 2208])
def test_grouped_matmul_equals_flat_matmul_and_gradients(n):
    torch.manual_seed(1)
    lin = TokenLinear(9, 6)
    x = torch.randn(n, 11, 9, requires_grad=True)
    y = lin(x)
    ref = x @ lin.weight + lin.bias
    assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5)
    gw, = torch.autograd.grad(y.pow(2).sum(), lin.weight)
    gw_ref, = torch.autograd.grad(ref.pow(2).sum(), lin.weight)
    assert torch.allclose(gw, gw_ref, atol=1e-3, rtol=1e-4)
    assert torch.equal(grouped_matmul(x[:0], lin.weight, lin.bias), (x[:0] @ lin.weight + lin.bias)) if n == 1 else True


def _enc_inputs(n=4, length=24, seed=0, full=True):
    rng = np.random.default_rng(seed)
    x = torch.tensor(rng.normal(size=(n, length, F_DIM)), dtype=torch.float32)
    mask = torch.ones(n, length, dtype=torch.bool)
    if not full:
        mask[:, :8] = False
        mask[1, :14] = False
    q = torch.tensor(rng.normal(size=(n, S_DIM)), dtype=torch.float32)
    cat = torch.tensor(np.stack([rng.integers(0, v, size=n) for v in CAT_V], 1), dtype=torch.int64)
    return x, mask, q, cat


def test_encoder_is_causal():
    torch.manual_seed(0)
    enc = TCNEncoder(small_cfg()).eval()
    x, mask, q, cat = _enc_inputs()
    with torch.no_grad():
        _, seq0 = enc.forward_seq(x, mask, q, cat)
        x2 = x.clone()
        x2[:, 15:] += torch.randn_like(x2[:, 15:])
        _, seq1 = enc.forward_seq(x2, mask, q, cat)
    assert torch.allclose(seq0[:, :15], seq1[:, :15], atol=1e-6, rtol=0)
    assert (seq0[:, 15:] - seq1[:, 15:]).abs().max() > 1e-3


def test_encoder_masked_positions_never_enter():
    torch.manual_seed(0)
    enc = TCNEncoder(small_cfg()).eval()
    x, mask, q, cat = _enc_inputs(full=False)
    with torch.no_grad():
        s0, seq0 = enc.forward_seq(x, mask, q, cat)
        x2 = x.clone()
        x2[~mask] = torch.nan
        s1, seq1 = enc.forward_seq(x2, mask, q, cat)
    assert torch.equal(s0, s1) and torch.equal(seq0, seq1)
    assert torch.isfinite(s1).all()
    assert (seq1[~mask] == 0).all()
    # an all-masked row gives a finite state and zero sequence
    with torch.no_grad():
        s2, seq2 = enc.forward_seq(x, torch.zeros_like(mask), q, cat)
    assert torch.isfinite(s2).all() and (seq2 == 0).all()


def test_encoder_chunking_tokens_and_empty():
    torch.manual_seed(1)
    enc = TCNEncoder(small_cfg()).eval()
    x, mask, q, cat = _enc_inputs(n=7, full=False)
    with torch.no_grad():
        s_full, t_full = enc.encode(x, mask, q, cat, scales=(1, 4, 16))
        s_ch, t_ch = enc.encode(x, mask, q, cat, scales=(1, 4, 16), chunk=3)
        s_only = enc.encode(x, mask, q, cat)
        _, seq = enc.forward_seq(x, mask, q, cat)
        s_e, t_e = enc.encode(x[:0], mask[:0], q[:0], cat[:0], scales=(1, 4))
    assert torch.allclose(s_full, s_ch, atol=1e-6) and torch.allclose(t_full, t_ch, atol=1e-6)
    assert torch.equal(s_only, s_full) and t_full.shape == (7, 3, 16)
    assert s_e.shape == (0, 16) and t_e.shape == (0, 2, 16)
    # tokens = mean of the last n VALID positions of the sequence output (numpy loop)
    for i in range(7):
        valid_idx = np.flatnonzero(mask[i].numpy())
        for si, n in enumerate((1, 4, 16)):
            ref = seq[i, valid_idx[-n:]].mean(0)
            assert torch.allclose(t_full[i, si], ref, atol=1e-6)
    assert torch.equal(last_n_valid_mean(seq, mask, 1)[0], seq[0, mask[0].nonzero().max()])
    assert (last_n_valid_mean(seq, torch.zeros_like(mask), 4) == 0).all()


# ---------------------------------------------------------------------------------------------------------------------
# initial distribution
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("family", ["B", "C"])
@pytest.mark.parametrize("mode", ["relational", "self"])
@pytest.mark.parametrize("k", [1, 2, 4, 6])
def test_init_distribution_moments_and_distinct_components(family, mode, k, cpu):
    net = build(small_cfg(family=family, mode=mode, mixture_k=k), cpu, live=False)
    batch = make_batch(0, B=4, Nc=4, Q=5)
    out, _ = forward_np(net, batch, cpu)
    lg, mu, sg = out["logits"], out["mu"], out["sigma"]
    assert lg.shape == mu.shape == sg.shape == (4, 5, k)
    mean = dist.gmm_mean(lg, mu, sg)
    var = dist.gmm_var(lg, mu, sg)
    assert float(mean.abs().max()) < 1e-6 and float((var - 1).abs().max()) < 1e-5
    w = torch.softmax(lg, -1)
    assert torch.allclose(w, torch.full_like(w, 1.0 / k), atol=1e-7)
    m0 = mu[0, 0]
    if k > 1:
        gaps = (m0[1:] - m0[:-1])
        assert float(gaps.min()) > 0.9 / (k - 1)                          # distinct, evenly spaced over [-0.5, 0.5]
        assert m0[0].item() == pytest.approx(-0.5, abs=1e-5) and m0[-1].item() == pytest.approx(0.5, abs=1e-5)
    else:
        assert m0.item() == pytest.approx(0.0, abs=1e-6) and sg.min().item() == pytest.approx(1.0, abs=1e-5)
    assert torch.allclose(sg, sg[0, 0].expand_as(sg), atol=1e-6)         # common sigma
    assert torch.equal(mu, mu[:1, :1].expand_as(mu)) or torch.allclose(mu, mu[:1, :1].expand_as(mu), atol=1e-7)


# ---------------------------------------------------------------------------------------------------------------------
# shapes and edge cases
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("family", ["B", "C"])
@pytest.mark.parametrize("mode", ["relational", "pooled", "self", "placebo"])
@pytest.mark.parametrize("b,nc", [(1, 0), (1, 1), (2, 0), (3, 1), (1, 6), (4, 9)])
def test_shapes_and_finiteness_edge_cases(family, mode, b, nc, cpu):
    cfg = small_cfg(family=family, mode=mode, mixture_k=3)
    net = build(cfg, cpu)
    batch = make_batch(1, B=b, Nc=nc, Q=4)
    out, diag = forward_np(net, batch, cpu)
    for k in ("logits", "mu", "sigma"):
        assert out[k].shape == (b, 4, 3) and torch.isfinite(out[k]).all()
    assert (out["sigma"] >= cfg.sigma_floor).all() and (out["mu"].abs() <= cfg.mu_bound).all()
    assert diag["n_pooled"].shape == (b,) and diag["n_pooled"].dtype == torch.int32
    assert diag["n_attended"].shape == (b,) and diag["n_params"] == net.n_params()
    assert 0.0 < float(diag["gate_mean"]) < 1.0
    valid = batch["ctx_valid"] & ~batch["econ_excl"] & batch["ctx_mask"].any(-1)
    if mode == "self":
        assert (diag["n_pooled"] == 0).all() and (diag["n_attended"] == 0).all() and diag["selection_method"] == "self"
    else:
        assert diag["n_pooled"].tolist() == valid.sum(1).tolist()
        if family == "C" and mode != "pooled":
            assert diag["n_attended"].tolist() == np.minimum(valid.sum(1), cfg.k_attend).tolist()
            assert diag["selection_method"] == "full_scan"
        else:
            assert (diag["n_attended"] == 0).all()


def test_batch_with_no_valid_context_has_zero_context_terms(cpu):
    """Zero valid context => c = c' = m = 0 exactly: the output equals that of an empty context set (Nc = 0)."""
    for family in ("B", "C"):
        net = build(small_cfg(family=family), cpu)
        b0 = make_batch(2, B=3, Nc=4)
        b0["ctx_valid"][:] = False
        out0, d0 = forward_np(net, b0, cpu)
        b1 = make_batch(2, B=3, Nc=0)
        b1["tgt_x"], b1["tgt_mask"], b1["tgt_q"], b1["tgt_cat"] = (b0[k] for k in ("tgt_x", "tgt_mask", "tgt_q", "tgt_cat"))
        b1["queries"] = b0["queries"]
        out1, d1 = forward_np(net, b1, cpu)
        assert equal(out0, out1) and (d0["n_pooled"] == 0).all() and (d0["n_attended"] == 0).all()


# ---------------------------------------------------------------------------------------------------------------------
# invariances
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("family", ["B", "C"])
@pytest.mark.parametrize("mode", ["relational", "placebo", "pooled"])
@pytest.mark.parametrize("nc", [5, 9])
def test_order_equivariance_over_context_axis(family, mode, nc, dev):
    net = build(small_cfg(family=family, mode=mode), dev)
    batch = make_batch(3, B=3, Nc=nc)
    perm = np.random.default_rng(4).permutation(nc)
    a, da = forward_np(net, batch, dev)
    b, db = forward_np(net, permute_nc(batch, perm), dev)
    assert maxdiff(a, b) < 1e-5
    assert da["n_pooled"].tolist() == db["n_pooled"].tolist() and da["n_attended"].tolist() == db["n_attended"].tolist()


@pytest.mark.parametrize("family", ["B", "C"])
def test_self_mode_is_bit_identical_under_any_context_change(family, dev):
    net = build(small_cfg(family=family, mode="self"), dev)
    batch = make_batch(5, B=3, Nc=6)
    base, dbase = forward_np(net, batch, dev)
    for seed in (1, 2, 3):
        other, dother = forward_np(net, perturb_ctx(batch, seed), dev)
        assert equal(base, other)
        assert dother["n_pooled"].tolist() == dbase["n_pooled"].tolist() == [0, 0, 0]
    # context of a different SIZE is equally irrelevant
    small = {k: (v[:, :2] if k.startswith("ctx_") or k in ("pair_z", "pair_obs", "econ_excl") else v) for k, v in batch.items()}
    assert equal(base, forward_np(net, small, dev)[0])
    # the target does matter
    tb = dict(batch)
    tb["tgt_x"] = (batch["tgt_x"] + 0.5 * batch["tgt_mask"][..., None]).astype(np.float32)
    assert maxdiff(base, forward_np(net, tb, dev)[0]) > 1e-4


@pytest.mark.parametrize("family", ["B", "C"])
@pytest.mark.parametrize("mode", ["relational", "placebo", "pooled"])
def test_context_modes_respond_to_context(family, mode, dev):
    net = build(small_cfg(family=family, mode=mode), dev)
    batch = make_batch(6, B=3, Nc=6, p_valid=1.0, p_excl=0.0)
    base, _ = forward_np(net, batch, dev)
    changed = dict(batch)
    changed["ctx_x"] = (batch["ctx_x"] + 0.7 * batch["ctx_mask"][..., None]).astype(np.float32)
    assert maxdiff(base, forward_np(net, changed, dev)[0]) > 1e-4
    # removing a context changes the prediction as well (pooled counts and means move)
    drop = dict(batch)
    drop["ctx_valid"] = batch["ctx_valid"].copy()
    drop["ctx_valid"][:, 0] = False
    assert maxdiff(base, forward_np(net, drop, dev)[0]) > 1e-5


def test_pair_inputs_matter_only_for_family_c(dev):
    b_net = build(small_cfg(family="B"), dev)
    c_net = build(small_cfg(family="C"), dev)
    batch = make_batch(7, B=3, Nc=6, p_valid=1.0, p_excl=0.0)
    alt = dict(batch)
    rng = np.random.default_rng(0)
    alt["pair_z"] = (rng.normal(size=batch["pair_z"].shape)).astype(np.float32)
    alt["pair_obs"] = np.ones_like(batch["pair_obs"])
    alt["tgt_pair_z"] = rng.normal(size=batch["tgt_pair_z"].shape).astype(np.float32)
    alt["tgt_pair_obs"] = np.ones_like(batch["tgt_pair_obs"])
    assert equal(forward_np(b_net, batch, dev)[0], forward_np(b_net, alt, dev)[0])
    assert maxdiff(forward_np(c_net, batch, dev)[0], forward_np(c_net, alt, dev)[0]) > 1e-5
    for key in ("ctx_dt", "ctx_bar"):
        alt2 = dict(batch)
        alt2[key] = (batch[key] + 1.0).astype(np.float32)
        assert equal(forward_np(b_net, batch, dev)[0], forward_np(b_net, alt2, dev)[0])
        assert maxdiff(forward_np(c_net, batch, dev)[0], forward_np(c_net, alt2, dev)[0]) > 1e-6


@pytest.mark.parametrize("family", ["B", "C"])
def test_zero_initialised_fusion_makes_relational_equal_self(family, cpu):
    """At init the fusion MLP output layer is zero: h = s_t in every mode, so relational == self (exactly)."""
    torch.manual_seed(0)
    net = Net(small_cfg(family=family)).eval()
    with torch.no_grad():                                   # head alive, fusion untouched (still zero)
        net.head.fc2.weight.copy_(torch.randn_like(net.head.fc2.weight) * 0.3)
    batch = make_batch(8, B=3, Nc=5)
    rel, _ = forward_np(net, batch, cpu)
    selfo, _ = forward_np(net.set_mode("self"), batch, cpu)
    assert equal(rel, selfo)
    make_live(net)                                          # perturbing the fusion layer makes them differ
    net.set_mode("relational")
    rel2, _ = forward_np(net, batch, cpu)
    self2, _ = forward_np(net.set_mode("self"), batch, cpu)
    assert maxdiff(rel2, self2) > 1e-4


@pytest.mark.parametrize("family", ["B", "C"])
def test_invalid_and_same_economic_id_contexts_have_no_influence(family, dev):
    net = build(small_cfg(family=family), dev)
    batch = make_batch(9, B=4, Nc=8, p_valid=0.6, p_excl=0.25)
    dead = ~batch["ctx_valid"] | batch["econ_excl"]
    assert dead.any() and (~dead).any()
    base, _ = forward_np(net, batch, dev)
    rng = np.random.default_rng(10)
    junk = {k: v.copy() for k, v in batch.items()}
    nd = int(dead.sum())
    junk["ctx_x"][dead] = np.nan
    junk["ctx_q"][dead] = np.nan
    junk["ctx_dt"][dead] = np.nan
    junk["ctx_bar"][dead] = rng.normal(size=nd).astype(np.float32) * 1e6
    junk["pair_z"][dead] = np.nan                                   # even where pair_obs says "observed"
    junk["ctx_mask"][dead] = rng.random(junk["ctx_mask"][dead].shape) < 0.5
    junk["pair_obs"][dead] = rng.random(junk["pair_obs"][dead].shape) < 0.5
    junk["ctx_cat"][dead] = np.stack([rng.integers(0, v, size=nd) for v in CAT_V], axis=-1)
    other, _ = forward_np(net, junk, dev)
    assert equal(base, other)
    assert torch.isfinite(other["mu"]).all()
    # econ_excl == "invalid": the two ways of removing a context are the same
    a = dict(batch)
    a["ctx_valid"] = np.ones_like(batch["ctx_valid"])
    a["econ_excl"] = dead
    b2 = dict(batch)
    b2["ctx_valid"] = ~dead
    b2["econ_excl"] = np.zeros_like(batch["econ_excl"])
    assert equal(forward_np(net, a, dev)[0], forward_np(net, b2, dev)[0])


def test_selection_is_top_k_by_rho_score_among_valid(cpu):
    net = build(small_cfg(family="C", k_attend=3), cpu)
    batch = make_batch(11, B=4, Nc=10, Lp=40, p_valid=0.8, p_excl=0.1)
    _, diag = forward_np(net, batch, cpu)
    cfg = net.cfg
    e = pair_features_np(batch["pair_z"], batch["pair_obs"], batch["tgt_pair_z"], batch["tgt_pair_obs"],
                         batch["ctx_dt"], batch["ctx_bar"], cfg.lead_lags, cfg.pair_shrinkage)
    score = np.abs(e[..., 0]) + np.abs(e[..., 1:1 + len(cfg.lead_lags)]).max(-1)
    valid = batch["ctx_valid"] & ~batch["econ_excl"] & batch["ctx_mask"].any(-1)
    for i in range(4):
        sc = np.where(valid[i], score[i], -np.inf)
        want = set(np.argsort(-sc, kind="stable")[:min(3, valid[i].sum())].tolist())
        sel = diag["selected_idx"][i][diag["selected_valid"][i]].tolist()
        assert set(sel) == want
    assert diag["n_attended"].tolist() == np.minimum(valid.sum(1), 3).tolist()


# ---------------------------------------------------------------------------------------------------------------------
# pair features
# ---------------------------------------------------------------------------------------------------------------------
def pair_features_loop(pz, po, tz, to, dt, bar, lags, shrink):
    B, Nc, Lp = pz.shape
    out = np.zeros((B, Nc, len(lags) + 5))

    def corr(pairs):
        n = len(pairs)
        if n == 0:
            return 0.0
        xs, ys = np.array([p[0] for p in pairs], float), np.array([p[1] for p in pairs], float)
        mx, my = xs.mean(), ys.mean()
        sxy, sxx, syy = ((xs - mx) * (ys - my)).sum(), ((xs - mx) ** 2).sum(), ((ys - my) ** 2).sum()
        rho = min(max(sxy / max(math.sqrt(sxx * syy), 1e-8), -1.0), 1.0)
        return rho * n / max(n + shrink, 1e-12)

    for b in range(B):
        for j in range(Nc):
            p0 = [(pz[b, j, i], tz[b, i]) for i in range(Lp) if po[b, j, i] and to[b, i]]
            out[b, j, 0] = corr(p0)
            for li, l in enumerate(lags):
                out[b, j, 1 + li] = corr([(pz[b, j, i - l], tz[b, i]) for i in range(l, Lp) if po[b, j, i - l] and to[b, i]])
            out[b, j, 1 + len(lags)] = corr([(pz[b, j, i], tz[b, i - 1]) for i in range(1, Lp) if po[b, j, i] and to[b, i - 1]])
            out[b, j, 2 + len(lags)] = len(p0) / Lp
            out[b, j, 3 + len(lags)] = dt[b, j]
            out[b, j, 4 + len(lags)] = bar[b, j]
    return out


@pytest.mark.parametrize("p_obs", [1.0, 0.8, 0.1])
@pytest.mark.parametrize("shrink", [10.0, 0.0])
def test_pair_features_match_numpy_loop(p_obs, shrink):
    lags = (1, 2, 3)
    batch = make_batch(12, B=3, Nc=5, Lp=30, p_obs=p_obs)
    batch["pair_z"][~batch["pair_obs"]] = np.nan                    # unobserved entries never enter
    batch["tgt_pair_z"][~batch["tgt_pair_obs"]] = np.nan
    batch["pair_z"][0, 1] = np.where(batch["pair_obs"][0, 1], 0.5, np.nan)   # constant series -> zero variance -> rho 0
    ref = pair_features_loop(batch["pair_z"], batch["pair_obs"], batch["tgt_pair_z"], batch["tgt_pair_obs"],
                             batch["ctx_dt"], batch["ctx_bar"], lags, shrink)
    args = (batch["pair_z"], batch["pair_obs"], batch["tgt_pair_z"], batch["tgt_pair_obs"], batch["ctx_dt"], batch["ctx_bar"])
    got_t = pair_features(*(torch.as_tensor(a) for a in args), lags, shrink).numpy()
    got_n = pair_features_np(*args, lags, shrink)
    assert got_t.shape == (3, 5, n_pair_features(lags)) == (3, 5, len(pair_feature_names(lags)))
    assert np.isfinite(got_t).all()
    assert np.allclose(got_n, ref, atol=1e-9)
    assert np.allclose(got_t, ref, atol=2e-5)
    assert (np.abs(got_t[..., :1 + len(lags) + 1]) <= 1.0 + 1e-6).all()
    assert got_t[0, 1, 0] == 0.0                                     # constant context series


def test_pair_features_detects_planted_lead_lag_and_shrinkage():
    rng = np.random.default_rng(0)
    lp = 400
    zt = rng.normal(size=(1, lp))
    zj = np.zeros((1, 3, lp))
    zj[0, 0, :-2] = zt[0, 2:] + 0.2 * rng.normal(size=lp - 2)      # context leads the target by 2 bars: z_j[i-2] ~ z_t[i]
    zj[0, 1] = zt[0] + 0.2 * rng.normal(size=lp)                   # contemporaneous
    zj[0, 2] = rng.normal(size=lp)                                 # noise
    obs = np.ones((1, 3, lp), bool)
    tobs = np.ones((1, lp), bool)
    e = pair_features(torch.tensor(zj, dtype=torch.float32), torch.tensor(obs), torch.tensor(zt, dtype=torch.float32),
                      torch.tensor(tobs), torch.zeros(1, 3), torch.zeros(1, 3), (1, 2, 3), 10.0).numpy()[0]
    names = pair_feature_names((1, 2, 3))
    col = {n: i for i, n in enumerate(names)}
    assert e[0, col["rho_lead2"]] > 0.9 and abs(e[0, col["rho_lead1"]]) < 0.2 and abs(e[0, col["rho0"]]) < 0.2
    assert e[1, col["rho0"]] > 0.9
    assert abs(e[2, col["rho0"]]) < 0.2 and max(abs(e[2, col[n]]) for n in ("rho_lead1", "rho_lead2", "rho_lead3")) < 0.3
    # shrinkage factor n / (n + 10)
    e0 = pair_features(torch.tensor(zj, dtype=torch.float32), torch.tensor(obs), torch.tensor(zt, dtype=torch.float32),
                       torch.tensor(tobs), torch.zeros(1, 3), torch.zeros(1, 3), (1, 2, 3), 0.0).numpy()[0]
    assert e[1, col["rho0"]] == pytest.approx(e0[1, col["rho0"]] * lp / (lp + 10), rel=1e-5)
    assert e[1, col["overlap"]] == pytest.approx(1.0)
    sc = selection_score(torch.tensor(e)[None], 3)[0].numpy()
    assert sc[2] < sc[0] and sc[2] < sc[1]
    with pytest.raises(ValueError):
        pair_features(torch.zeros(1, 1, 4), torch.ones(1, 1, 4, dtype=torch.bool), torch.zeros(1, 4),
                      torch.ones(1, 4, dtype=torch.bool), torch.zeros(1, 1), torch.zeros(1, 1), (1, 4), 10.0)


# ---------------------------------------------------------------------------------------------------------------------
# parameter counts, gradients, devices
# ---------------------------------------------------------------------------------------------------------------------
def test_parameter_counts_identical_across_modes_and_families_differ_by_c_block(capsys):
    counts = {}
    for family in ("B", "C"):
        per_mode = {m: Net(small_cfg(family=family, mode=m)).n_params() for m in ("relational", "pooled", "self", "placebo")}
        assert len(set(per_mode.values())) == 1, per_mode
        counts[family] = next(iter(per_mode.values()))
        net = Net(small_cfg(family=family))
        assert net.n_params() == count_params(net) == sum(p.numel() for p in net.parameters())
    c_block = count_params(ContextAttention(small_cfg(family="C")))
    assert counts["C"] - counts["B"] == c_block > 0
    # default (pilot) configuration
    full = {f: Net(NetConfig(family=f, cat_vocab_sizes=(16,) * 5)) for f in ("B", "C")}
    nb, nc_ = full["B"].n_params(), full["C"].n_params()
    assert nc_ - nb == full["C"].block_param_counts()["ctx_attn"]
    assert full["B"].set_mode("self").n_params() == nb
    with capsys.disabled():
        print(f"\n[param counts, default cfg d=64 layers=2 r=16 k=32, cat vocab 16x5] B={nb} C={nc_} "
              f"(C block = {nc_ - nb}); blocks C: {full['C'].block_param_counts()}")


@pytest.mark.parametrize("family", ["B", "C"])
@pytest.mark.parametrize("mode", ["relational", "self", "placebo"])
def test_gradients_finite_and_all_parameters_participate(family, mode, dev):
    torch.manual_seed(0)
    net = make_live(Net(small_cfg(family=family, mode=mode, dropout=0.1)).to(dev), seed=1)
    net.train()
    batch = make_batch(13, B=3, Nc=6)
    bt = to_torch(batch, dev)
    # NaN garbage in invalid context slots must not poison gradients
    dead = ~bt["ctx_valid"] | bt["econ_excl"]
    bt["ctx_x"] = torch.where(dead[..., None, None], torch.full_like(bt["ctx_x"], float("nan")), bt["ctx_x"])
    bt["ctx_q"] = torch.where(dead[..., None], torch.full_like(bt["ctx_q"], float("nan")), bt["ctx_q"])
    out = net(bt)
    loss = (dist.gmm_nll(out["logits"], out["mu"], out["sigma"], bt["y"])
            + dist.gmm_crps(out["logits"], out["mu"], out["sigma"], bt["y"])).mean()
    loss.backward()
    assert torch.isfinite(loss)
    for name, p in net.named_parameters():
        assert p.grad is not None, f"{name} not in graph"
        assert torch.isfinite(p.grad).all(), name
    assert net.fusion.mlp2.weight.grad.abs().sum() > 0 and net.head.fc2.weight.grad.abs().sum() > 0
    assert net.encoder.inp.weight.grad.abs().sum() > 0


def test_pooled_mode_gradients_finite(dev):
    net = make_live(Net(small_cfg(family="C", mode="pooled")).to(dev), seed=1).train()
    bt = to_torch(make_batch(14, B=3, Nc=4), dev)
    out = net(bt)
    dist.gmm_nll(out["logits"], out["mu"], out["sigma"], bt["y"]).mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())


@pytest.mark.parametrize("family", ["B", "C"])
@pytest.mark.parametrize("mode", ["relational", "self"])
def test_cpu_and_cuda_agree(family, mode):
    cpu_d, gpu_d = resolve_device("cpu"), resolve_device("cuda")
    net_c = build(small_cfg(family=family, mode=mode), cpu_d, seed=3)
    net_g = copy.deepcopy(net_c).to(gpu_d).eval()
    batch = make_batch(15, B=4, Nc=7)
    a, _ = forward_np(net_c, batch, cpu_d)
    b, _ = forward_np(net_g, batch, gpu_d)
    assert maxdiff(a, b) < 1e-4
    assert b["mu"].abs().max() > 0                          # non-trivial outputs were compared
    # outputs reproduce the bound parameters (still on the GPU) and no NaNs
    assert torch.isfinite(b["logits"]).all()


def test_default_config_forward_on_gpu_with_both_families(dev):
    for family in ("B", "C"):
        net = build(NetConfig(family=family, cat_vocab_sizes=CAT_V, k_attend=8), dev)
        batch = make_batch(16, B=2, Nc=12, L=64, Lc=64, Lp=128, Q=6)
        out, diag = forward_np(net, batch, dev)
        assert out["mu"].shape == (2, 6, 4) and torch.isfinite(out["mu"]).all()
        assert diag["n_params"] == net.n_params()


# ---------------------------------------------------------------------------------------------------------------------
# tiny learning test on a planted signal
# ---------------------------------------------------------------------------------------------------------------------
def make_planted(seed, n, nc=4, length=16):
    """y = 2 * mean_j(last return of context j) + 0.5 noise; target features are pure noise => only context helps."""
    b = make_batch(seed, B=n, Nc=nc, L=length, Lc=length, Lp=16, Q=1, p_valid=1.0, p_excl=0.0)
    b["ctx_mask"][:] = True
    b["tgt_mask"][:] = True
    b["ctx_valid"][:] = True
    b["econ_excl"][:] = False
    b["ctx_x"] = np.random.default_rng(seed + 1).normal(size=b["ctx_x"].shape).astype(np.float32)
    sig = b["ctx_x"][:, :, -1, 0].mean(1)
    noise = np.random.default_rng(seed + 2).normal(size=n)
    b["y"] = (2.0 * sig + 0.5 * noise)[:, None].astype(np.float32)
    b["y_valid"] = np.ones((n, 1), bool)
    b["scale"] = np.ones((n, 1), np.float32)
    b["queries"] = np.tile(np.array([[0.0, 1.0]], np.float32), (n, 1, 1))
    b["n_pooled"] = np.full(n, nc, np.int32)
    return b


def _take(bt, idx):
    return {k: v[idx] for k, v in bt.items()}


def _loss(net, bt):
    out = net(bt)
    return (dist.gmm_nll(out["logits"], out["mu"], out["sigma"], bt["y"])
            + dist.gmm_crps(out["logits"], out["mu"], out["sigma"], bt["y"])).mean()


def _train_eval(cfg, device, test_b, steps=260, bs=64, lr=3e-3, seed=0):
    """Train on fresh planted batches (infinite data: memorising noise is impossible), evaluate on a held-out batch."""
    torch.manual_seed(seed)
    net = Net(cfg).to(device)
    te = to_torch(test_b, device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
    net.eval()
    with torch.no_grad():
        init = float(_loss(net, te))
    net.train()
    for step in range(steps):
        bt = to_torch(make_planted(1000 + step, bs), device)
        opt.zero_grad()
        _loss(net, bt).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    net.eval()
    with torch.no_grad():
        return init, float(_loss(net, te))


@pytest.mark.parametrize("family", ["B", "C"])
def test_relational_learns_planted_signal_and_generalises_better_than_self(family, dev):
    test_b = make_planted(200, 512)
    base = dict(family=family, d_model=32, heads=2, layers=1, r_latent=4, k_attend=4)
    init_r, te_r = _train_eval(small_cfg(mode="relational", **base), dev, test_b)
    init_s, te_s = _train_eval(small_cfg(mode="self", **base), dev, test_b)
    assert abs(init_r - init_s) < 1e-3                               # same initial distribution (zero-init head)
    assert te_r < init_r - 0.5, (init_r, te_r)                       # relational reduces the held-out loss
    assert te_r < te_s - 0.3, (te_r, te_s)                           # and beats the capacity-matched self model out of sample
    assert te_s > init_s - 0.35                                      # self has nothing to learn from noise features
    print(f"[{family} planted/{dev.type}] held-out loss init={init_r:.3f} rel={te_r:.3f} self={te_s:.3f}")


@pytest.mark.parametrize("family", ["B", "C"])
def test_tiny_overfit_on_fixed_batch(family, dev):
    """A fixed 48-sample batch is memorised (training loss falls by > 1.5) in both relational and self mode."""
    batch = to_torch(make_planted(300, 48), dev)
    for mode in ("relational", "self"):
        torch.manual_seed(0)
        net = Net(small_cfg(mode=mode, family=family, d_model=32, heads=2, layers=1, r_latent=4)).to(dev).train()
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.0)
        first = None
        for _ in range(160):
            opt.zero_grad()
            loss = _loss(net, batch)
            first = float(loss.detach()) if first is None else first
            loss.backward()
            opt.step()
        assert float(loss.detach()) < first - 1.5, (family, mode, first, float(loss.detach()))


# ---------------------------------------------------------------------------------------------------------------------
# family A (ridge reference)
# ---------------------------------------------------------------------------------------------------------------------
def test_a_feature_field_order_and_values_hand_computed():
    cfg = ACfg(a_lags=2, lead_lags=(1, 2), a_top_pairs=2, pair_shrinkage=10.0)
    b, nc, lp, length = 1, 3, 6, 5
    x = np.zeros((b, length, 9))
    x[0, :, 0] = [9, 1, 2, 3, 4]
    x[0, 4] = np.arange(10, 19)
    x[0, 4, 0] = 4.0
    mask = np.array([[False, True, True, True, True]])
    pz = np.zeros((b, nc, lp))
    po = np.ones((b, nc, lp), bool)
    rng = np.random.default_rng(0)
    pz[:] = rng.normal(size=pz.shape)
    pz[0, :, 5] = [0.5, -1.5, 2.0]                                   # anchor lag 1 (most recent anchor)
    pz[0, :, 4] = [1.0, 3.0, 99.0]
    po[0, 2, 4] = False                                              # lag 2: only two contexts observed
    tz = rng.normal(size=(b, lp))
    to = np.ones((b, lp), bool)
    to[0, 4] = False
    tz[0, 5] = 0.7
    batch = {"tgt_x": x, "tgt_mask": mask, "ctx_valid": np.ones((b, nc), bool), "econ_excl": np.zeros((b, nc), bool),
             "ctx_mask": np.ones((b, nc, 4), bool), "pair_z": pz, "pair_obs": po, "tgt_pair_z": tz, "tgt_pair_obs": to}
    names = a_feature_names(cfg)
    X = a_features(batch, cfg)
    assert X.shape == (1, len(names)) and len(set(names)) == len(names)
    col = dict(zip(names, X[0]))
    # fixed, documented order
    assert names[:10] == [f"t_f{i}" for i in range(9)] + ["t_has_bar"]
    assert names[10:14] == ["t_ret_lag0", "t_ret_lag1", "t_ret_lag0_obs", "t_ret_lag1_obs"]
    assert names[14:19] == ["c_mean_l1", "c_median_l1", "c_std_l1", "c_count_l1", "c_has_l1"]
    assert names[-4:] == ["c_top_rho_ret", "c_top_rho_ret_obs", "c_leadlag_signal", "c_leadlag_signal_obs"]
    # target block
    assert [col[f"t_f{i}"] for i in range(9)] == [4.0] + list(range(11, 19)) and col["t_has_bar"] == 1.0
    assert col["t_ret_lag0"] == 4.0 and col["t_ret_lag1"] == 3.0 and col["t_ret_lag0_obs"] == col["t_ret_lag1_obs"] == 1.0
    # context stats at anchor lag 1 (all three observed) and lag 2 (two observed)
    v1 = np.array([0.5, -1.5, 2.0])
    assert col["c_mean_l1"] == pytest.approx(v1.mean()) and col["c_median_l1"] == pytest.approx(0.5)
    assert col["c_std_l1"] == pytest.approx(v1.std()) and col["c_count_l1"] == 3 and col["c_has_l1"] == 1
    assert col["c_mean_l2"] == pytest.approx(2.0) and col["c_median_l2"] == pytest.approx(2.0)
    assert col["c_std_l2"] == pytest.approx(1.0) and col["c_count_l2"] == 2
    # target minus context mean (same anchor); lag 2 target anchor unobserved -> 0 with flag 0
    assert col["t_minus_mean_l1"] == pytest.approx(0.7 - v1.mean()) and col["t_minus_mean_l1_obs"] == 1.0
    assert col["t_minus_mean_l2"] == 0.0 and col["t_minus_mean_l2_obs"] == 0.0
    # top-|rho0| peers' rho-weighted last return and lead-lag signal, from loop-computed correlations
    e = pair_features_loop(pz, po, tz, to, np.zeros((b, nc)), np.zeros((b, nc)), (1, 2), 10.0)[0]
    rho0 = e[:, 0]
    top = np.argsort(-np.abs(rho0), kind="stable")[:2]
    assert col["c_top_rho_ret"] == pytest.approx((rho0[top] * pz[0, top, 5]).sum() / np.abs(rho0[top]).sum())
    num = den = 0.0
    for li, l in enumerate((1, 2)):
        for j in range(nc):
            if po[0, j, lp - l]:
                num += e[j, 1 + li] * pz[0, j, lp - l]
                den += abs(e[j, 1 + li])
    assert col["c_leadlag_signal"] == pytest.approx(num / den) and col["c_leadlag_signal_obs"] == 1.0


def test_a_features_masks_missing_context_and_self_variant():
    cfg = ACfg()
    batch = make_batch(17, B=4, Nc=6)
    names, names_self = a_feature_names(cfg), a_feature_names(cfg, self_only=True)
    X, Xs = a_features(batch, cfg), a_features(batch, cfg, self_only=True)
    assert X.shape == (4, len(names)) and Xs.shape == (4, len(names_self)) and names[:len(names_self)] == names_self
    assert np.array_equal(X[:, :len(names_self)], Xs) and np.isfinite(X).all()
    # self variant never sees the context
    assert np.array_equal(Xs, a_features(perturb_ctx(batch), cfg, self_only=True))
    assert not np.array_equal(X, a_features(perturb_ctx(batch), cfg))
    # no valid context: all context columns are 0 and their flags 0
    none = dict(batch)
    none["ctx_valid"] = np.zeros_like(batch["ctx_valid"])
    Xn = a_features(none, cfg)
    ctx_cols = Xn[:, len(names_self):]
    assert (ctx_cols == 0).all()
    # Nc = 0 and a context set containing only excluded streams behave the same
    empty = make_batch(17, B=4, Nc=0)
    assert (a_features(empty, cfg)[:, len(names_self):] == 0).all()
    excl = dict(batch)
    excl["econ_excl"] = np.ones_like(batch["econ_excl"])
    assert (a_features(excl, cfg)[:, len(names_self):] == 0).all()
    # target without any valid bar -> zeros and t_has_bar = 0
    blank = dict(batch)
    blank["tgt_mask"] = np.zeros_like(batch["tgt_mask"])
    xb = a_features(blank, cfg, self_only=True)
    assert (xb == 0).all()
    # config object from NetConfig
    assert a_feature_names(small_cfg()) == names


def test_ridge_a_recovers_planted_mean_and_scale_with_group_cv_and_cells():
    rng = np.random.default_rng(0)
    n, d = 6000, 6
    X = rng.normal(size=(n, d))
    beta = np.array([0.8, -0.5, 0.0, 0.3, 0.0, 0.0])
    sd = np.exp(0.4 * X[:, 0])
    z = X @ beta + sd * rng.normal(size=n)
    groups = np.arange(n) // 100
    m = RidgeA().fit(X, z, groups=groups)
    mu, sg = m.predict(X)
    assert np.corrcoef(mu, X @ beta)[0, 1] > 0.99
    assert np.corrcoef(np.log(sg), 0.4 * X[:, 0])[0, 1] > 0.7             # mean shift inflates log|z|: weaker than zero-mean case below
    assert (sg >= 0.05).all() and (sg <= 50).all()
    z0 = sd * rng.normal(size=n)                                           # zero-mean heteroskedastic target
    _, sg0 = RidgeA().fit(X, z0, groups=groups).predict(X)
    assert np.corrcoef(np.log(sg0), 0.4 * X[:, 0])[0, 1] > 0.9
    assert abs(np.mean(np.log(sg0)) - np.mean(np.log(sd))) < 0.05          # Gaussian log|z| offset removed: level unbiased
    # CRPS of the K=1 Gaussian beats the unconditional N(0, std)
    crps_m = dist.gmm_crps_np(*as_gmm(mu, sg), z).mean()
    crps_u = dist.gmm_crps_np(*as_gmm(np.zeros(n), np.full(n, z.std())), z).mean()
    assert crps_m < crps_u
    # per-cell models with pooled fallback
    cells = (X[:, 5] > 0).astype(int)
    z2 = np.where(cells == 1, -X[:, 1], X[:, 1]) + 0.1 * rng.normal(size=n)
    mc = RidgeA().fit(X, z2, groups=groups, cells=cells)
    pred, _ = mc.predict(X, cells=cells)
    assert np.corrcoef(pred, z2)[0, 1] > 0.99
    pooled, _ = mc.predict(X, cells=np.full(n, 7))                           # unseen cell -> pooled model
    assert abs(np.corrcoef(pooled, z2)[0, 1]) < 0.3
    # state round trip
    m2 = RidgeA.from_state(m.state())
    assert np.array_equal(m2.predict(X)[0], mu) and np.array_equal(m2.predict(X)[1], sg)
    with pytest.raises(ValueError):
        RidgeA().fit(X, np.where(np.arange(n) == 3, np.nan, z))
    with pytest.raises(RuntimeError):
        RidgeA().predict(X)


def test_a_pipeline_rows_cells_and_gmm_triple():
    batch = make_batch(18, B=5, Nc=4, Q=3)
    X = a_features(batch)
    rows = expand_queries(X, batch)
    assert rows["X"].shape == (15, X.shape[1] + 2) and rows["z"].shape == (15,)
    assert np.array_equal(rows["sample_index"], np.repeat(np.arange(5), 3))
    ok = rows["valid"]
    assert np.allclose(rows["z"][ok], (batch["y"] / batch["scale"]).reshape(-1)[ok])
    assert (~ok == ~batch["y_valid"].reshape(-1)).all()
    cells = dh_cell_ids(rows["queries"], [[1, 1], [1, 5], [1, 21], [0, 1], [0, 5], [0, 21]])
    assert set(np.unique(cells)) <= set(range(6)) and (cells >= 0).all()
    assert (dh_cell_ids(np.array([[2.0, 3.0]]), [[1, 1]]) == -1).all()
    m = RidgeA().fit(rows["X"][ok], rows["z"][ok], groups=rows["sample_index"][ok])
    mu, sg = m.predict(rows["X"])
    lg, mm, ss = as_gmm(mu, sg)
    assert lg.shape == mm.shape == ss.shape == (15, 1)
    assert np.isfinite(dist.gmm_crps_np(lg, mm, ss, np.nan_to_num(rows["z"]))).all()


# ---------------------------------------------------------------------------------------------------------------------
# determinism (the trainer's CPU bit-equal resume relies on the model using no nondeterministic op)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("family", ["B", "C"])
def test_cpu_training_is_bit_deterministic_under_deterministic_algorithms(family):
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        runs = []
        for _ in range(2):
            torch.manual_seed(0)
            net = make_live(Net(small_cfg(family=family, dropout=0.1)).train())
            bt = to_torch(make_batch(5, B=4, Nc=6), torch.device("cpu"))
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
            for _ in range(3):
                opt.zero_grad()
                _loss(net, bt).backward()
                opt.step()
            runs.append(torch.cat([p.detach().flatten() for p in net.parameters()]))
        assert torch.equal(runs[0], runs[1])
    finally:
        torch.use_deterministic_algorithms(prev)
