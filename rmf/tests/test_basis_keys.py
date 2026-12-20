"""The horizon basis and two network constants as configuration (#9 ``net.termstruct_halflives``
/ ``net.query_fourier``, #14 ``net.cat_dim``, #29 encoder checks only for a network that builds the encoder).  Synthetic
panels only; CPU; tiny nets.

At the defaults the network tensors, outputs, serialised config, config hash and artifact basis version
match the earlier definitions. Legacy checkpoints retain the historical training trajectory. Fresh fits
with implicit and explicit basis defaults produce the same artifact. A configured basis sizes every
explicit term consistently, stays bounded for horizons up to 1e6 bars and trains end to end.
"""
from __future__ import annotations

import copy
import inspect
import json
import math

import numpy as np
import pytest
import torch

from rmf import artifact as art
from rmf import config as C
from rmf import trainer
from rmf.config import ConfigError, load_config
from rmf.models import fourier as FM
from rmf.models.net import Net, NetConfig
from rmf.models.scale_encoder import ScaleEncoder
from rmf.models.xs import XsTerm
from rmf.trainer import batch_to_torch
from test_latvora_v2 import PILOT_V2, WEIGHTS, _train_cfg, v2_store  # noqa: F401  (fixtures)
from test_limits_sampler import batch, digest, make_world, pick_items
from test_release_identity import REFERENCE, assert_reference_tensors, legacy_self_checkpoint_replay, reference_tensors

OUT_KEYS = ("logits", "mu", "sigma", "scale_mult")
CAT_FIELDS = ("asset_class", "quote_currency", "calendar_id", "volume_kind", "price_adjustment")
STRUCT = dict(family="D", loc_mode="structured", head_scale="unit")
POOLED = dict(head_shape="pooled", **STRUCT)

# name -> (world, NetConfig keywords): one network per block that reads the query basis / the term-structure profile
NETS = {
    "B-fourier": ("async", dict(family="B", mode="relational")),
    "D-cond-ts-cross": ("async", dict(mode="relational", scale_skip="termstruct", query_basis="termstruct",
                                      cross_channel=True, pair_min_obs=8, **STRUCT)),
    "D-pooled-ts-all": ("async", dict(mode="relational", scale_skip="termstruct_q", query_basis="termstruct",
                                      scale_class=True, loc_own=True, loc_signals="relative", shape_state=True, **POOLED)),
    "D-pooled-fourier": ("async", dict(mode="relational", scale_skip="termstruct", loc_own=True, loc_signals="relative",
                                       cross_channel=True, pair_min_obs=8, **POOLED)),
    "D-pooled-enc": ("async", dict(mode="self", scale_skip="termstruct", query_basis="termstruct", scale_encoder="tcn",
                                   scale_encoder_width=8, scale_encoder_shape=True, **POOLED)),
    "D-pooled-slot": ("hourly", dict(mode="self", scale_skip="termstruct", scale_mlp=False, slot_season=True, **POOLED)),
}

# Digests of the default-basis networks (initial tensors; outputs after a fixed perturbation of every parameter),
# computed with the code BEFORE the limits changes (the builders below, unchanged).
GOLDEN = {
    "B-fourier": {"init": "bf841df34ef81c9b", "n_params": 17044, "out": "2dde549d887ce60c"},
    "D-cond-ts-cross": {"init": "a873472e77a4d06d", "n_params": 23087, "out": "7b8948a0094217af"},
    "D-pooled-enc": {"init": "57044b6454982140", "n_params": 3429, "out": "555522a575ad00d1"},
    "D-pooled-fourier": {"init": "031c5848600694c4", "n_params": 2841, "out": "7259f515a74efe32"},
    "D-pooled-slot": {"init": "ff3b106f2b974302", "n_params": 294, "out": "7ffcdaaca91f22b9"},
    "D-pooled-ts-all": {"init": "54f95a983a70ce75", "n_params": 1901, "out": "8f8fa9d4f0f0a610"},
    "terms": {"basis": "02066b94ea0cf45e", "encoder": "ffb19a5b8a041134", "xs": "118fcc4cda9039a4"},
}
# model id / config hash of a default-basis training (schema v2 artifact, pooled term-structure network, event anchors)
GOLDEN_TRAIN = {
    "basis_version": "termstruct-v1",
    "config_hash": "9ee94a92c97521c56be23cb62df01ee0faa9fb1fc13c6b797e4bf61f9f7f4413",
    "model_id": "6bd115278d76a5823a0f67da7f2f95cf3e32f95e1a3c4cdd9bb231d11ac91539",
    "net": "ca3bc3649c4bb7df",
}


# ===================================================================================================== builders
def net_cfg(world, **kw) -> NetConfig:
    base = dict(d_model=16, heads=2, layers=2, r_latent=4, mixture_k=4, dropout=0.0,
                cat_vocab_sizes=tuple(len(world.meta.vocab[f]) + 1 for f in CAT_FIELDS),
                n_features=world.prepared.n_features, n_q=world.prepared.n_q)
    base.update(kw)
    return NetConfig(**base).validate()


def build_net(world, seed: int = 11, **kw) -> Net:
    torch.manual_seed(seed)
    return Net(net_cfg(world, **kw), lookback=world.dcfg.lookback, seed=3)


def perturb(net: Net, seed: int = 5) -> Net:
    """Every parameter moved by a fixed draw (name order), so every zero-initialised term is observable."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, prm in sorted(net.named_parameters()):
            prm.add_(0.05 * torch.randn(prm.shape, generator=g))
    return net.eval()


def torch_batch(world):
    return batch_to_torch(batch(world, pick_items(world, 24)), "cpu")


def golden_net(world, tb, **kw) -> dict:
    net = build_net(world, **kw)
    init = digest({k: v for k, v in net.state_dict().items()})
    with torch.no_grad():
        out = perturb(net)(tb)
    return {"init": init, "out": digest({k: out[k] for k in OUT_KEYS}), "n_params": net.n_params()}


def golden_terms() -> dict:
    """The two blocks that are built outside ``Net`` in some flows (relational stage C, encoder experiments)."""
    g = torch.Generator().manual_seed(2)
    q = torch.stack([torch.randint(0, 3, (6, 5), generator=g).float(), torch.randint(1, 40, (6, 5), generator=g).float()], -1)
    xs = XsTerm(4, 3)
    with torch.no_grad():
        xs.B.copy_(0.1 * torch.randn(xs.B.shape, generator=g))
    xs_out = xs(q, torch.randn(6, 3, generator=g), torch.tensor([0, 1, 2, 3, 1, 2]), torch.tensor([1, 1, 0, 1, 1, 1]).bool())
    enc = ScaleEncoder(9, 5, kind="summary", width=8, seed=1)
    with torch.no_grad():
        enc.scale_w.copy_(0.1 * torch.randn(enc.scale_w.shape, generator=g))
    x = torch.randn(6, 16, 9, generator=g)
    term, _ = enc.eval()(x, torch.ones(6, 16, dtype=torch.bool), q, torch.randn(6, 5, generator=g))
    return {"xs": digest(xs_out), "encoder": digest(term), "basis": digest([FM.termstruct_basis(q), FM.query_features(q)])}


def golden_all() -> dict:
    worlds = {name: make_world(name) for name in ("async", "hourly")}
    tbs = {name: torch_batch(w) for name, w in worlds.items()}
    out = {name: golden_net(worlds[wn], tbs[wn], **kw) for name, (wn, kw) in NETS.items()}
    out["terms"] = golden_terms()
    return out


TRAIN_KW = dict(shape=PILOT_V2, mode="self", epochs=1, net__cross_channel=False, net__scale_pool_stats=["mean"], net__scale_har_skip=False,
                net__loc_mode="structured", net__head_scale="unit", net__head_shape="pooled",
                net__scale_skip="termstruct", net__query_basis="termstruct", net__scale_class=True, net__loc_own=True,
                data__pair_window=32, artifact__schema="v2")


def golden_train(store, out_dir) -> dict:
    with legacy_self_checkpoint_replay():
        rep = trainer.train(_train_cfg(**TRAIN_KW), out_dir, device="cpu", weights=WEIGHTS, store=store)
    a = art.load_artifact(out_dir / "model.rmf")
    return {"config_hash": rep["config_hash"], "model_id": rep["model_id"], "basis_version": a.basis_version,
            "net": digest(a.configs["net"])}


@pytest.fixture(scope="module")
def worlds():
    return {name: make_world(name) for name in ("async", "hourly")}


@pytest.fixture(scope="module")
def tbs(worlds):
    return {name: torch_batch(w) for name, w in worlds.items()}


# ===================================================================================================== defaults: golden
@pytest.mark.parametrize("name", sorted(NETS))
def test_default_basis_networks_are_bit_identical_to_the_code_before(worlds, tbs, name):
    wn, kw = NETS[name]
    assert golden_net(worlds[wn], tbs[wn], **kw) == GOLDEN[name]


def test_default_basis_terms_are_bit_identical_to_the_code_before():
    assert golden_terms() == GOLDEN["terms"]


def test_default_basis_training_keeps_config_basis_and_historical_parameters(v2_store, tmp_path):
    store, _ = v2_store
    got = golden_train(store, tmp_path / "default")
    assert {k: v for k, v in got.items() if k != "model_id"} == {
        k: v for k, v in GOLDEN_TRAIN.items() if k != "model_id"}
    actual = art.load_artifact(tmp_path / "default" / "model.rmf")
    assert actual.model_id == got["model_id"]
    with np.load(REFERENCE, allow_pickle=False) as archive:
        assert json.loads(str(archive["evidence_json"]))["basis"] == GOLDEN_TRAIN
        assert_reference_tensors(actual.tensors, reference_tensors(archive, "basis", "artifact"))


def test_default_basis_training_implicit_and_explicit_defaults_are_identical(v2_store, tmp_path):
    store, _ = v2_store
    got = trainer.train(_train_cfg(**TRAIN_KW), tmp_path / "default", device="cpu", weights=WEIGHTS, store=store)
    explicit = _train_cfg(net__termstruct_halflives=[2, 8, 32], net__query_fourier=4, net__cat_dim=8, **TRAIN_KW)
    assert C.config_hash(explicit) == got["config_hash"] == GOLDEN_TRAIN["config_hash"]
    rep = trainer.train(explicit, tmp_path / "explicit", device="cpu", weights=WEIGHTS, store=store)
    assert rep["model_id"] == got["model_id"]
    ncfg = art.load_artifact(tmp_path / "explicit" / "model.rmf").configs["net"]
    assert "termstruct_halflives" not in ncfg and "query_fourier" not in ncfg and ncfg["cat_dim"] == 8


# ===================================================================================================== keys / schema
def test_keys_default_to_the_constants_are_hash_neutral_and_schema_checked(worlds):
    cfg = load_config(overrides=["label.span_slack_seconds=0"])
    n = cfg["net"]
    assert n["termstruct_halflives"] == [2.0, 8.0, 32.0] == list(FM.TERMSTRUCT_HALFLIVES)
    assert n["query_fourier"] == 4 == FM.HEAD_FOURIER and n["cat_dim"] == 8 == NetConfig().cat_dim
    stripped = copy.deepcopy(cfg)
    for key in ("termstruct_halflives", "query_fourier", "cat_dim"):
        assert C.HASH_NEUTRAL_DEFAULTS[f"net.{key}"] == n[key]
        C._del_path(stripped, f"net.{key}")
    assert C.config_hash(cfg) == C.config_hash(stripped)
    h0 = C.config_hash(cfg)
    for on in ("net.termstruct_halflives=[2, 8, 32, 128]", "net.termstruct_halflives=[8]", "net.query_fourier=6",
               "net.cat_dim=4"):
        assert C.config_hash(load_config(overrides=["label.span_slack_seconds=0", on])) != h0
    assert C.config_hash(load_config(overrides=["label.span_slack_seconds=0", "net.termstruct_halflives=[2, 8, 32]"])) == h0
    for bad in ("net.termstruct_halflives=[]", "net.termstruct_halflives=[2, 0]", "net.termstruct_halflives=[2, -8]",
                "net.termstruct_halflives=[2, 8, 2]", "net.termstruct_halflives=8", "net.query_fourier=0",
                "net.query_fourier=2.5", "net.query_fourier=true", "net.cat_dim=0"):
        with pytest.raises(ConfigError):
            load_config(overrides=["label.span_slack_seconds=0", bad])
    # NetConfig: the defaults are not serialised (earlier artifacts / model ids), an int list is the same setting
    w = worlds["async"]
    c0 = net_cfg(w, **POOLED)
    assert c0.termstruct_halflives == FM.TERMSTRUCT_HALFLIVES and c0.query_fourier == 4 and c0.basis == ((2.0, 8.0, 32.0), 4)
    assert not ({"termstruct_halflives", "query_fourier"} & set(c0.to_dict())) and c0.to_dict()["cat_dim"] == 8
    assert net_cfg(w, termstruct_halflives=[2, 8, 32], **POOLED) == c0
    c1 = net_cfg(w, termstruct_halflives=[2, 8, 32, 128, 512], query_fourier=6, **POOLED)
    d1 = c1.to_dict()
    assert d1["termstruct_halflives"] == [2.0, 8.0, 32.0, 128.0, 512.0] and d1["query_fourier"] == 6
    assert NetConfig.from_dict(d1) == c1 and NetConfig.from_dict(c0.to_dict()) == c0
    for bad in (dict(termstruct_halflives=()), dict(termstruct_halflives=(2.0, 2.0)), dict(termstruct_halflives=(0.0,)),
                dict(termstruct_halflives=(float("nan"),)), dict(termstruct_halflives=3.0), dict(query_fourier=0),
                dict(query_fourier=1.5), dict(query_fourier=True)):
        with pytest.raises(ValueError, match="NetConfig"):
            net_cfg(w, **POOLED, **bad)


def test_basis_version_is_derived_and_unchanged_at_the_defaults(worlds):
    assert FM.BASIS_VERSIONS == trainer.BASIS_VERSIONS == {
        "fourier": "fourier-v1", "termstruct": "termstruct-v1", "termstruct_ortho": "termstruct-ortho-v1"
    }
    assert FM.basis_version("fourier") == "fourier-v1" and FM.basis_version("termstruct") == "termstruct-v1"
    assert FM.basis_version("termstruct_ortho") == "termstruct-ortho-v1"
    assert FM.basis_version("termstruct", [2, 8, 32], 4) == "termstruct-v1"
    assert FM.basis_version("termstruct", [2, 8, 32, 128]) == "termstruct-v1+hl2-8-32-128"
    assert FM.basis_version("termstruct", [0.5, 2048], 9) == "termstruct-v1+hl0.5-2048"        # Fourier setting: not read
    assert FM.basis_version("fourier", n_fourier=6) == "fourier-v1+f6"
    assert FM.basis_version("fourier", [8, 64], 6) == "fourier-v1+f6+hl8-64"                   # explicit terms use them
    assert len({FM.basis_version(b, hl, n) for b in FM.QUERY_BASES for hl in ([2, 8, 32], [2, 8], [8, 2]) for n in (4, 5)}) == 12
    with pytest.raises(ValueError):
        FM.basis_version("spline")
    w = worlds["async"]
    for basis in FM.QUERY_BASES:
        assert net_cfg(w, query_basis=basis, **POOLED).basis_version == trainer.BASIS_VERSIONS[basis]
    assert net_cfg(w, query_basis="termstruct", termstruct_halflives=(4.0, 400.0), **POOLED).basis_version == \
        "termstruct-v1+hl4-400"


# ===================================================================================================== the bases
def test_default_arguments_are_the_constants_and_the_names_follow_the_list():
    q = torch.tensor([[[0.0, 1.0], [1.0, 5.0], [3.0, 250.0]]])
    assert torch.equal(FM.termstruct_basis(q), FM.termstruct_basis(q, FM.TERMSTRUCT_HALFLIVES))
    assert torch.equal(FM.query_features(q), FM.query_features(q, FM.HEAD_FOURIER))
    assert FM.fourier_weights() == FM._FOURIER_W and FM.fourier_weights(6)[:4] == FM._FOURIER_W
    assert FM.termstruct_names() == FM.TERMSTRUCT_NAMES and FM.termstruct_dim() == FM.TERMSTRUCT_DIM == 5
    assert FM.termstruct_names([2, 8, 32, 128.5]) == ("one", "decay_avg_hl2", "decay_avg_hl8", "decay_avg_hl32",
                                                      "decay_avg_hl128.5", "inv_sqrt_h")
    for hl in ([4.0], [2.0, 8.0, 32.0, 128.0, 512.0, 2048.0]):
        assert FM.termstruct_basis(q, hl).shape == (1, 3, len(hl) + 2) == (1, 3, FM.termstruct_dim(hl))
        assert FM.query_basis_dim("termstruct", hl) == len(hl) + 2
        assert torch.equal(FM.query_basis(q, "termstruct", hl, 9), FM.termstruct_basis(q, hl))
    # a longer list only ADDS members: the common columns are the same numbers
    long = FM.termstruct_basis(q, [2.0, 8.0, 32.0, 128.0])
    assert torch.equal(long[..., :4], FM.termstruct_basis(q)[..., :4]) and torch.equal(long[..., 5], FM.termstruct_basis(q)[..., 4])
    for n in (1, 4, 7):
        f = FM.query_features(q, n)
        assert f.shape == (1, 3, 2 * (1 + 2 * n)) == (1, 3, FM.query_basis_dim("fourier", n_fourier=n))
        assert torch.equal(FM.query_basis(q, "fourier", [5.0], n), f)
        assert torch.allclose(f[..., 1:1 + min(n, 4)], FM.query_features(q)[..., 1:1 + min(n, 4)], atol=1e-6)  # same w_i
    # the member definition: g_b(d, h) = rho^d (1 - rho^h) / (h (1 - rho)), rho = 2^(-1/b)
    b, d, h = 128.0, 3.0, 250.0
    rho = 2.0 ** (-1.0 / b)
    want = rho ** d * (1.0 - rho ** h) / (h * (1.0 - rho))
    got = FM.termstruct_basis(torch.tensor([[d, h]], dtype=torch.float64), [b])[0, 1]
    assert abs(float(got) - want) < 1e-13


def test_the_basis_is_bounded_up_to_a_million_bars_and_long_half_lives_separate_long_horizons():
    h = torch.tensor([1.0, 2.0, 7.0, 100.0, 500.0, 5000.0, 1e5, 1e6])
    d = torch.tensor([0.0, 1.0, 24.0, 1e4, 1e6])
    q = torch.stack(torch.meshgrid(d, h, indexing="ij"), dim=-1)                     # [5, 8, 2]
    hls = [0.25, 2.0, 8.0, 32.0, 512.0, 8192.0, 131072.0, 1e6]
    for dt in (torch.float32, torch.float64):
        psi = FM.termstruct_basis(q.to(dt), hls)
        assert psi.shape == (5, 8, 10) and bool(torch.isfinite(psi).all())
        assert float(psi.min()) >= 0.0 and float(psi.max()) <= 1.0 + 1e-6            # every member in [0, 1]
        assert bool((psi[..., 0] == 1).all()) and float(psi[0, 0].min()) > 1.0 - 1e-6   # all members are 1 at (0, 1)
        assert bool((psi[0, 1:, 1:] <= psi[0, :-1, 1:] + 1e-6).all())                # non-increasing in the horizon
        for n in (1, 4, 8):
            f = FM.query_features(q.to(dt), n)
            assert bool(torch.isfinite(f).all())
            trig = torch.cat([f[..., 1:1 + 2 * n], f[..., 2 + 2 * n:]], dim=-1)
            assert float(trig.abs().max()) <= 1.0 + 1e-6
            assert float(f[..., 0].max()) <= math.log(1e6) + 1e-4 and float(f[..., 1 + 2 * n].max()) <= math.log1p(1e6) + 1e-4
    # the reason for the key: beyond a few hundred bars the default decaying members no longer tell horizons
    # apart (changes 0.006 / 0.022 / 0.084 from h = 500 to 5 000), a member with a half-life of that order does
    pts = torch.tensor([[0.0, 500.0], [0.0, 5000.0], [0.0, 100000.0]], dtype=torch.float64)
    dflt = FM.termstruct_basis(pts)[:, 1:4]
    assert [round(float(x), 3) for x in (dflt[0] - dflt[1])] == [0.006, 0.022, 0.084]
    assert float((dflt[1] - dflt[2]).abs().max()) < 0.01
    lng = FM.termstruct_basis(pts, [2048.0, 32768.0])[:, 1:3]
    assert float(lng[0, 0] - lng[1, 0]) > 0.35 and float(lng[1, 1] - lng[2, 1]) > 0.5


# ===================================================================================================== tensor shapes
ALL_TERMS = dict(mode="relational", scale_skip="termstruct_q", scale_class=True, loc_own=True, loc_signals="relative",
                 shape_state=True, cross_channel=True, pair_min_obs=8, scale_encoder="summary", scale_encoder_width=8,
                 **POOLED)


@pytest.mark.parametrize("hl", [(4.0,), (2.0, 8.0, 32.0), (2.0, 8.0, 32.0, 128.0, 512.0, 2048.0)])
@pytest.mark.parametrize("basis", ["termstruct", "fourier"])
def test_every_explicit_term_sizes_itself_from_the_configured_basis(worlds, tbs, hl, basis):
    w, tb = worlds["async"], tbs["async"]
    nf = 6
    m = len(hl) + 2                                                         # members of the term-structure profile
    mq = m if basis == "termstruct" else 2 * (1 + 2 * nf)                   # query columns of the head / MLP / cross
    net = build_net(w, query_basis=basis, termstruct_halflives=hl, query_fourier=nf, **ALL_TERMS)
    f, nq, ncls = w.prepared.n_features, w.prepared.n_q, net.cfg.cat_vocab_sizes[0]
    shapes = {k: tuple(v.shape) for k, v in net.state_dict().items()}
    j = f + 3 + nq                                                          # "termstruct_q": last-bar columns + query scalars
    assert shapes["scale_branch.skip_w"] == (j, m)
    assert shapes["scale_branch.class_w"] == (ncls, m)
    assert shapes["scale_encoder.scale_w"] == (8, m)
    assert shapes["head.shape_lin.weight"] == (12, mq)
    assert shapes["cross.loc.weight"][1] == mq + nq
    # the scale MLP's input: ratios, query scalars, query columns, the two pool terms, the cross channel's shock summaries
    assert shapes["scale_branch.mlp.0.weight"][1] == 3 + nq + mq + 2 + net.scale_branch.n_cross
    n_psi = mq + (1 if basis == "fourier" else 0)
    assert shapes["loc_signals.weight"] == (4, n_psi) and shapes["loc_own.own_weight"] == (4, n_psi)
    # every other tensor has the shape of the default-basis network
    ref = {k: tuple(v.shape) for k, v in build_net(w, query_basis=basis, **ALL_TERMS).state_dict().items()}
    moved = {"scale_branch.skip_w", "scale_branch.class_w", "scale_encoder.scale_w", "head.shape_lin.weight",
             "cross.loc.weight", "scale_branch.mlp.0.weight", "loc_signals.weight", "loc_own.own_weight"}
    assert set(shapes) == set(ref) and all(shapes[k] == ref[k] for k in set(shapes) - moved)
    if hl == FM.TERMSTRUCT_HALFLIVES and basis == "termstruct":
        assert shapes == ref
    # the forward pass runs, is finite, and every explicit term is the documented product with the configured profile
    net = perturb(net)
    with torch.no_grad():
        out = net(tb)
    assert all(bool(torch.isfinite(out[k]).all()) for k in OUT_KEYS)
    psi = FM.termstruct_basis(tb["queries"], hl)
    sb = net.scale_branch
    assert torch.equal(sb.psi(tb["queries"]), psi)
    with torch.no_grad():
        cls = tb["tgt_cat"][:, 0]
        assert torch.allclose(sb.class_term(tb["queries"], cls), torch.einsum("bqm,bm->bq", psi, sb.class_w[cls]), atol=1e-6)
        x = torch.randn(tb["queries"].shape[0], j)
        assert torch.allclose(sb.skip_term(tb["queries"], x), torch.einsum("bj,jm,bqm->bq", x, sb.skip_w, psi), atol=1e-5)
        z = torch.randn(tb["queries"].shape[0], 8)
        has = torch.ones(z.shape[0], dtype=torch.bool)
        raw = torch.einsum("bw,wm,bqm->bq", z, net.scale_encoder.scale_w, psi)
        bound = net.scale_encoder.out_bound
        assert torch.allclose(net.scale_encoder.scale_term(z, tb["queries"], has), bound * torch.tanh(raw / bound), atol=1e-6)
    # the block that is sized without a network
    assert ScaleEncoder.param_count(f, nq, kind="summary", width=8, halflives=hl) == net.block_param_counts()["scale_encoder"]
    assert net.n_params() == sum(net.block_param_counts().values())


def test_the_slot_term_and_the_relational_term_follow_the_basis(worlds, tbs):
    w, tb = worlds["hourly"], tbs["hourly"]
    hl = (2.0, 8.0, 32.0, 168.0, 720.0)
    net = perturb(build_net(w, mode="self", scale_skip="termstruct", scale_mlp=False, slot_season=True,
                            termstruct_halflives=hl, **POOLED))
    psi = FM.termstruct_basis(tb["queries"], hl)
    assert net.scale_branch.slot_w.shape == (7,) and net.scale_branch.skip_w.shape[1] == 7
    with torch.no_grad():
        g = tb["tgt_slot_g"]
        assert torch.allclose(net.scale_branch.slot_term(tb["queries"], g), (psi @ net.scale_branch.slot_w) * g, atol=1e-6)
        assert bool(torch.isfinite(net(tb)["scale_mult"]).all())
    # L33: B [groups, statistics, M]
    xs = XsTerm(3, 4, halflives=hl)
    assert xs.B.shape == (3, 4, 7) and XsTerm(3, 4).B.shape == (3, 4, 5)
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        xs.B.copy_(torch.randn(xs.B.shape, generator=gen))
    stat = torch.randn(tb["queries"].shape[0], 4, generator=gen)
    grp = torch.randint(1, 3, (stat.shape[0],), generator=gen)
    has = torch.ones(stat.shape[0], dtype=torch.bool)
    want = torch.einsum("bs,bsm,bqm->bq", stat, xs.B.detach()[grp], psi)
    assert torch.allclose(xs(tb["queries"], stat, grp, has), want, atol=1e-5)
    wn = net_cfg(worlds["async"], mode="relational", rel="xs", scale_skip="termstruct", termstruct_halflives=hl,
                 context_pool="none", scale_mlp=False, **POOLED)
    rel = Net(wn, lookback=16)
    assert rel.xs.B.shape == (wn.cat_vocab_sizes[2], 4, 7) and rel.xs.halflives == hl == rel.scale_branch.halflives
    with pytest.raises(ValueError, match="distinct"):
        XsTerm(3, 4, halflives=(2.0, 2.0))
    with pytest.raises(ValueError, match="half-life"):
        ScaleEncoder(9, 5, halflives=())


def test_a_configured_basis_starts_at_the_function_of_the_default_basis(worlds, tbs):
    """Every explicit term is zero-initialised and the pooled head's weight is zero, so a network without the scale MLP
    starts at exactly the same outputs whatever the half-life list is (the list only sizes zero tensors)."""
    w, tb = worlds["async"], tbs["async"]
    kw = dict(mode="self", scale_skip="termstruct", scale_mlp=False, scale_class=True, loc_own=True,
              query_basis="termstruct", **POOLED)
    with torch.no_grad():
        ref = build_net(w, **kw).eval()(tb)
        for hl in ((16.0,), (2.0, 8.0, 32.0, 128.0, 512.0, 2048.0, 8192.0)):
            net = build_net(w, termstruct_halflives=hl, **kw).eval()
            out = net(tb)
            assert all(torch.equal(out[k], ref[k]) for k in OUT_KEYS)
            assert not net.scale_branch.skip_w.any() and not net.head.shape_lin.weight.any()
            assert net.n_params() == build_net(w, **kw).n_params() + (len(hl) - 3) * (
                net.scale_branch.skip_w.shape[0] + net.scale_branch.class_w.shape[0] + 12 + 4)


# ===================================================================================================== training
def test_a_longer_half_life_list_trains_end_to_end_and_names_itself_in_the_artifact(v2_store, tmp_path):
    """Long horizons (``data.horizon_max = 64`` on a 340-bar panel) with half-lives up to 128 bars, six Fourier
    frequencies in the location signals' basis and a five-rung HAR list: the training runs, every tensor has the configured
    width, the artifact names the basis, and the artifact's network reloads and reproduces the selection outputs."""
    store, _ = v2_store
    hl = [2.0, 8.0, 32.0, 128.0]
    kw = dict(TRAIN_KW)
    kw.update(epochs=2, net__termstruct_halflives=hl, net__query_fourier=6, data__horizon_max=64,
              data__eval_dh=[[0, 1], [0, 3], [1, 1], [0, 48]], feature__calendar_har=True,
              feature__har_halflife_days=[1.0, 3.0, 7.0, 30.0, 90.0], train__lr=0.01)
    weights = type(WEIGHTS)({**{k: 1.0 for k in ((p, d, h) for p in ("P-V2",) for d, h in ((0, 1), (0, 3), (1, 1), (0, 48)))}})
    cfg = _train_cfg(**kw)
    rep = trainer.train(cfg, tmp_path / "long", device="cpu", weights=weights, store=store)
    a = art.load_artifact(tmp_path / "long" / "model.rmf")
    assert a.basis_version == "termstruct-v1+hl2-8-32-128" and a.configs["net"]["termstruct_halflives"] == hl
    assert a.configs["net"]["n_q"] == 5 + 5 and a.configs["feature"]["har_halflife_days"] == [1.0, 3.0, 7.0, 30.0, 90.0]
    assert a.feature_schema["query_scalars"][5:] == ["har_1", "har_2", "har_3", "har_4", "har_5"]
    m = len(hl) + 2
    t = {k: np.asarray(v) for k, v in a.tensors.items()}
    assert t["scale_branch.skip_w"].shape[1] == m and t["scale_branch.class_w"].shape[1] == m
    assert t["head.shape_lin.weight"].shape[1] == m and t["loc_own.own_weight"].shape == (4, m)
    assert np.abs(t["scale_branch.skip_w"]).sum() > 0                       # the terms were trained
    assert np.abs(t["scale_branch.skip_w"][:, 4]).sum() > 0                 # ... the long member too
    assert all(np.isfinite(h["train_loss"]) for h in rep["history"]) and len(rep["history"]) == 2
    net = Net(NetConfig.from_dict(a.configs["net"]), lookback=16)
    net.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in a.tensors.items()})
    assert net.scale_branch.halflives == tuple(hl) and net.cfg.basis_version == a.basis_version
    assert rep["model_id"] != GOLDEN_TRAIN["model_id"]


# ===================================================================================================== net.cat_dim
def test_cat_dim_is_a_key_with_the_earlier_default(worlds, tbs):
    w, tb = worlds["async"], tbs["async"]
    cfg = load_config(overrides=["label.span_slack_seconds=0", "net.cat_dim=5"])
    assert cfg["net"]["cat_dim"] == 5
    ncfg = trainer.net_config_from(cfg["net"], w.meta, n_features=w.prepared.n_features, n_q=w.prepared.n_q)
    assert ncfg.cat_dim == 5 and ncfg.to_dict()["cat_dim"] == 5
    dflt = trainer.net_config_from(load_config(overrides=["label.span_slack_seconds=0"])["net"], w.meta,
                                   n_features=w.prepared.n_features, n_q=w.prepared.n_q)
    assert dflt.cat_dim == 8 and "termstruct_halflives" not in dflt.to_dict()
    for cd in (1, 5, 8, 24):
        net = build_net(w, family="B", mode="relational", cat_dim=cd)
        assert all(e.weight.shape[1] == cd for e in net.encoder.cat_emb) and net.encoder.cat_proj.weight.shape == (16, cd)
        with torch.no_grad():
            assert bool(torch.isfinite(net.eval()(tb)["mu"]).all())
    n8, n24 = build_net(w, family="B", cat_dim=8).n_params(), build_net(w, family="B", cat_dim=24).n_params()
    assert n24 - n8 == 16 * (sum(net_cfg(w).cat_vocab_sizes) + 16)


# ===================================================================================================== encoder checks
BASE = ["label.span_slack_seconds=0"]
POOLED_SETS = ["net.family=D", "net.loc_mode=structured", "net.head_scale=unit", "net.head_shape=pooled"]
COND_SETS = ["net.family=D", "net.loc_mode=structured", "net.head_scale=unit"]


def test_encoder_window_rules_bind_only_a_network_that_builds_the_encoder(worlds):
    assert C.SCALE_ENCODER_KERNEL == inspect.signature(ScaleEncoder.__init__).parameters["kernel"].default == 3
    # the three settings the audit measured as refused for a pooled-head network (which builds no encoder): accepted
    for ov in (["data.lookback=4096"], ["net.tcn_dilations=[1, 2, 4]"], ["data.lookback=512", "data.pair_window=128"],
               ["data.lookback=100000", "net.tcn_dilations=[1]", "net.tcn_kernel=2"]):
        cfg = load_config(overrides=BASE + POOLED_SETS + ov)
        assert cfg["net"]["head_shape"] == "pooled"
        # ... and refused exactly as before for every conditional-head network (the default head, families B / C / D)
        for cond in (COND_SETS, ["net.family=B"], ["net.family=C"], []):
            with pytest.raises(ConfigError, match="receptive field|pair_window must be >= data.lookback"):
                load_config(overrides=BASE + cond + ov)
    with pytest.raises(ConfigError, match="TCN receptive field 15 < data.lookback 64"):
        load_config(overrides=BASE + ["net.layers=1", "net.tcn_dilations=[1, 2, 4]"])
    with pytest.raises(ConfigError, match="TCN receptive field 29 < data.lookback 64"):
        load_config(overrides=BASE + ["net.layers=2", "net.tcn_dilations=[1, 2, 4]"])
    assert load_config(overrides=BASE + ["net.layers=3", "net.tcn_dilations=[1,2,4,8]"])
    assert load_config(overrides=BASE + ["net.encoder=patch", "net.tcn_dilations=[1]"])
    with pytest.raises(ConfigError, match="512 patches"):
        load_config(overrides=BASE + ["net.encoder=patch", "net.patch_len=1", "data.lookback=513",
                                      "data.pair_window=513"])
    with pytest.raises(ConfigError, match="data.pair_window must be >= data.lookback"):
        load_config(overrides=BASE + ["data.pair_window=32"])
    # the pooled network is built and runs on a window longer than any TCN field of the config
    w = worlds["async"]
    big = Net(net_cfg(w, mode="self", tcn_dilations=(1,), scale_skip="termstruct", **POOLED), lookback=100_000)
    assert big.encoder is None and big.n_params() > 0
    small = net_cfg(w, family="B", layers=2, tcn_dilations=(1, 2, 4))
    assert Net(small, lookback=16).encoder.rf == 29
    with pytest.raises(ValueError, match="receptive field"):
        Net(small, lookback=30)
    patch = BASE + ["net.family=B", "net.encoder=patch", "net.patch_len=1", "net.mode=relational",
                    "data.context_lookback=513", "net.cross_channel=true"]
    with pytest.raises(ConfigError, match="512 patches"):
        load_config(overrides=patch)
    assert load_config(overrides=patch + ["net.context_fusion=false"])
    # the conditional network still refuses a window its encoder cannot see
    with pytest.raises(ValueError, match="receptive field"):
        Net(net_cfg(w, family="B"), lookback=1000)
    # with a scale encoder the rule applies to THAT encoder: its tcn kind reads 1 + depth * 2 * sum(dilations) bars
    enc = ["net.scale_encoder=tcn", "net.scale_skip=termstruct"]
    rf = 1 + 2 * 63
    assert load_config(overrides=BASE + POOLED_SETS + enc + [f"data.lookback={rf}", "data.pair_window=8"])
    with pytest.raises(ConfigError, match=f"scale encoder \\(tcn\\) receptive field {rf} < data.lookback {rf + 1}"):
        load_config(overrides=BASE + POOLED_SETS + enc + [f"data.lookback={rf + 1}"])
    assert load_config(overrides=BASE + POOLED_SETS + enc + [f"data.lookback={2 * rf - 1}", "net.scale_encoder_depth=2"])
    with pytest.raises(ConfigError, match="scale encoder"):
        load_config(overrides=BASE + POOLED_SETS + enc + [f"data.lookback={2 * rf}", "net.scale_encoder_depth=2"])
    for kind in ("summary", "gru", "transformer"):                           # they read the whole window
        assert load_config(overrides=BASE + POOLED_SETS + [f"net.scale_encoder={kind}", "net.scale_skip=termstruct",
                                                           "data.lookback=5000"])
    # the config rule is the one Net applies at construction
    c = net_cfg(w, mode="self", scale_skip="termstruct", scale_encoder="tcn", **POOLED)
    assert Net(c, lookback=rf).scale_encoder.receptive_field == rf
    with pytest.raises(ValueError, match="receptive field"):
        Net(c, lookback=rf + 1)
    # a conditional-head network with a scale encoder is bound by both encoders
    assert load_config(overrides=BASE + COND_SETS + enc + ["net.scale_encoder_depth=4", "data.lookback=200",
                                                           "data.pair_window=256"])
    with pytest.raises(ConfigError, match="TCN receptive field"):
        load_config(overrides=BASE + COND_SETS + enc + ["net.scale_encoder_depth=4", "data.lookback=254",
                                                        "data.pair_window=256"])
