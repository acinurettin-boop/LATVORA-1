"""LATVORA L19 / L20: the pooled shape head (``net.head_shape="pooled"``) and the scale path without its MLP
(``net.scale_mlp=false``).  Synthetic panels only; CPU; tiny nets (one test builds the default-size family-D networks to
count their parameters; it runs no forward pass).

Contract under test: both keys are off by default and then nothing changes (config hash, serialised configs, state-dict
names / shapes / initial values, batch keys, training).  ``head_shape="pooled"``: the head is a linear map of the query
basis followed by the unchanged structured / unit-variance steps, so the mixture starts exactly at the conditional
structured + unit network's and afterwards depends on the query alone (mean ``bounded(drift * sqrt(h) [+ loc_shift])``,
unit variance, the same for every row, bit-invariant to every target-state and context array); the network has no encoder,
no fusion block and no state residual of the cross channel, and never runs one.  ``scale_mlp=false``: the scale branch has
no MLP tensors, ``f_sigma`` is the L17 skip term exactly and ``scale_mult == 1`` at the start; combinations whose inputs
would be dropped silently are refused.  Both compose with the query bases, the modes, the cross channel, EMA, artifacts,
``rmf.api.predict``, ``evaluate.write_records`` and the incremental update (which requires the parent's keys).
"""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from rmf import artifact as art
from rmf import config as C
from rmf import trainer
from rmf.api import Query, predict
from rmf.config import ConfigError, load_config
from rmf.evaluate import write_records
from rmf.features import FeatureConfig, prepare
from rmf.models import net as net_mod
from rmf.models.cross_channel import N_SCALE_FEATS, CrossChannel, lead_pairs
from rmf.models.encoder_tcn import TCNEncoder
from rmf.models.fourier import QUERY_FEATURE_DIM, TERMSTRUCT_DIM, query_basis_dim, termstruct_basis
from rmf.models.latent_set import LatentSetFusion, MaskedMHA
from rmf.models.net import CROSS_ONLY_NEED, MODES, POOLED_HEAD_NEED, SELF_NEED, Net, NetConfig, batch_need
from rmf.models.scale_branch import ScaleBranch, last_bar_features
from rmf.sampler import BATCH_KEYS, FRESH_KEYS
from rmf.synthetic import make_async_bars
from rmf.trainer import TrainingError, batch_to_torch
from rmf.update import UpdateError, incremental_update
from test_latvora_v2 import PILOT_V2, DAY, PANEL, WEIGHTS, _batch, _items, _net_cfg, _train_cfg, async_world, v2_store  # noqa: F401  (fixtures)
from test_update import SPANS as UPD_SPANS
from test_update import WEIGHTS as UPD_WEIGHTS
from test_update import PILOT_V2 as UPD_PILOT
from test_update import _cfg as _upd_cfg
from test_update import _store as _upd_store

OUT_KEYS = ("logits", "mu", "sigma", "scale_mult")
MIX_KEYS = ("logits", "mu", "sigma")
ASOF = "2015-11-20T00:00:00+00:00"
GRID = [(0.0, 1.0), (0.0, 2.0), (0.0, 5.0), (0.0, 21.0), (1.0, 1.0), (1.0, 2.0), (1.0, 5.0), (1.0, 21.0)]
SU = dict(loc_mode="structured", head_scale="unit")                  # what the pooled head requires
POOLED = dict(head_shape="pooled", **SU)
NOMLP = dict(scale_skip="termstruct", scale_mlp=False)
BASE = ["label.span_slack_seconds=0"]
SU_SETS = ["net.family=D", "net.loc_mode=structured", "net.head_scale=unit"]
# config hashes of the code BEFORE the two keys existed (commit a05e1ba; pure functions of the merged JSON)
HASH_DEFAULTS = "5c2e19fc04d9410ddf32494748763395fed8faa77367abe6feaeb26608254f8c"
HASH_FAMILY_D = "d184f8f880e6cf1dc8f16534e6bb2524e0e358a789695c6403da7da981ef15f8"
HASH_V3 = "5ec22e4ba6931f22f8efa669319a00b46a906eea59ef501e7ba09fd81233a4a3"


def _tb(world, queries=None, n=24):
    """Torch batch of the async fixture; ``queries`` (a list of (d, h)) replaces the batch's three queries for every row."""
    tb = batch_to_torch(_batch(world, _items(world, n=n)), torch.device("cpu"))
    if queries is not None:
        q = torch.tensor(queries, dtype=tb["queries"].dtype)
        tb["queries"] = q.unsqueeze(0).expand(tb["tgt_x"].shape[0], *q.shape).clone()
    return tb


def _net(world, seed=0, **kw) -> Net:
    torch.manual_seed(seed)
    return Net(_net_cfg(world, **kw), lookback=world.dcfg.lookback).eval()


def _shapes(net) -> dict:
    return {k: tuple(v.shape) for k, v in net.state_dict().items()}


def _perturb(net: Net, seed=1, drift=0.07) -> Net:
    """Move every head parameter and every zero-initialised block (scale MLP output, L17 skip, cross-channel layers)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in net.head.parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=g))
        net.head.drift.fill_(drift)
        sb = net.scale_branch
        for lin in sb.zero_init_layers():
            lin.weight.copy_(0.3 * torch.randn(lin.weight.shape, generator=g))
        if sb.skip_names:
            sb.skip_w.copy_(0.02 * torch.randn(sb.skip_w.shape, generator=g))
        if net.cross is not None:
            for lin in net.cross.zero_init_layers():
                lin.weight.copy_(0.3 * torch.randn(lin.weight.shape, generator=g))
    return net


def _scramble(tb: dict, seed=5, keep=("queries", "y", "y_valid", "scale")) -> dict:
    """Every array of the batch but the queries (and the labels, which no network reads) changed: floats redrawn, masks
    inverted, category indices pushed out of their vocabularies (an embedding lookup of them would raise)."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for k, v in tb.items():
        if k in keep:
            out[k] = v
        elif v.dtype == torch.bool:
            out[k] = ~v
        elif v.is_floating_point():
            out[k] = (3.0 * torch.randn(v.shape, generator=g)).to(v.dtype)
        else:
            out[k] = v + 7
    return out


def _moments(o):
    wgt = torch.softmax(o["logits"], -1)
    mean = (wgt * o["mu"]).sum(-1)
    var = (wgt * (o["sigma"] ** 2 + (o["mu"] - mean.unsqueeze(-1)) ** 2)).sum(-1)
    return wgt, mean, var


def _same_rows(t: torch.Tensor) -> bool:
    return bool(torch.equal(t, t[:1].expand_as(t)))


def _digest(net) -> str:
    """Platform-independent fingerprint of the state-dict names and shapes (sorted by name)."""
    names = sorted([k, list(v.shape)] for k, v in net.state_dict().items())
    return hashlib.sha256(json.dumps(names, separators=(",", ":")).encode()).hexdigest()[:16]


# ===================================================================================================== config / neutrality
def test_new_keys_are_default_off_hash_neutral_and_not_serialised():
    cfg = load_config(overrides=BASE)
    assert cfg["net"]["head_shape"] == "conditional" and cfg["net"]["scale_mlp"] is True
    stripped = copy.deepcopy(cfg)
    for path in ("net.head_shape", "net.scale_mlp"):
        C._del_path(stripped, path)
    assert C.config_hash(cfg) == C.config_hash(stripped)
    # before / after: the hashes of configurations without the keys are the ones the earlier code gave
    assert C.config_hash(cfg) == HASH_DEFAULTS
    assert C.config_hash(load_config(overrides=BASE + ["net.family=D"])) == HASH_FAMILY_D
    v3 = BASE + SU_SETS + ["net.scale_skip=termstruct", "net.query_basis=termstruct"]
    assert C.config_hash(load_config(overrides=v3)) == HASH_V3
    assert C.config_hash(load_config(overrides=v3 + ["net.head_shape=conditional", "net.scale_mlp=true"])) == HASH_V3
    for on in ("net.head_shape=pooled", "net.scale_mlp=false"):
        assert C.config_hash(load_config(overrides=v3 + [on])) != HASH_V3
    ncfg = NetConfig(family="D", cat_vocab_sizes=(2,) * 5)
    assert ncfg.head_shape == "conditional" and ncfg.scale_mlp is True
    assert not ({"head_shape", "scale_mlp"} & set(ncfg.to_dict())) and {"head_shape", "scale_mlp"} <= set(NetConfig._V2_DEFAULTS)
    d2 = ncfg.replace(head_shape="pooled", scale_skip="termstruct", scale_mlp=False, mode="self", **SU).validate().to_dict()
    assert d2["head_shape"] == "pooled" and d2["scale_mlp"] is False
    back = NetConfig.from_dict(d2)
    assert back.head_shape == "pooled" and back.scale_mlp is False and back.to_dict() == d2
    # an artifact config written before the keys existed loads as the conditional head with the MLP
    old = ncfg.replace(scale_skip="termstruct", **SU).to_dict()
    assert NetConfig.from_dict(old).head_shape == "conditional" and NetConfig.from_dict(old).scale_mlp is True


@pytest.mark.parametrize("bad", [
    ["net.head_shape=mean"], ["net.head_shape=true"], ["net.scale_mlp=0"], ["net.scale_mlp=no"],
    ["net.head_shape=pooled"],                                                        # free location / free head scale
    ["net.loc_mode=structured", "net.head_shape=pooled"],                             # head_scale is not "unit"
    ["net.loc_mode=structured", "net.head_scale=unit", "net.head_shape=pooled", "net.family=B"],
    ["net.loc_mode=structured", "net.head_scale=unit", "net.head_shape=pooled", "net.family=C"],
    ["net.loc_mode=structured", "net.head_scale=unit", "net.head_shape=pooled", "train.gate_l1=0.001"],
    ["net.scale_mlp=false"],                                                          # no explicit skip: no scale path
    ["net.scale_mlp=false", "net.scale_skip=termstruct", "net.cross_channel=true"],
    ["net.scale_mlp=false", "net.scale_skip=termstruct", "net.scale_pool_stats=[\"mean\",\"p90\"]"],
    ["net.scale_mlp=false", "net.scale_skip=termstruct", "net.scale_hidden=16"],
    ["net.scale_mlp=false", "net.scale_skip=termstruct", "net.scale_layers=3"],
    # both elements: no context path is left, so every mode but "self" is refused
    ["net.loc_mode=structured", "net.head_scale=unit", "net.head_shape=pooled", "net.scale_mlp=false",
     "net.scale_skip=termstruct", "net.mode=relational"],
    ["net.loc_mode=structured", "net.head_scale=unit", "net.head_shape=pooled", "net.scale_mlp=false",
     "net.scale_skip=termstruct", "net.mode=placebo"],
])
def test_invalid_values_and_combinations_are_refused_by_the_config(bad):
    sets = BASE + ([] if any(s.startswith("net.family=") for s in bad) else ["net.family=D"]) + bad
    with pytest.raises(ConfigError):
        load_config(overrides=sets)


def test_valid_combinations_load_and_the_network_config_refuses_the_same_combinations():
    for ok in (SU_SETS + ["net.head_shape=pooled"],
               SU_SETS + ["net.head_shape=pooled", "net.cross_channel=true", "net.context_fusion=false"],
               SU_SETS + ["net.head_shape=pooled", "net.mode=placebo", "net.query_basis=termstruct"],
               ["net.family=D", "net.scale_skip=termstruct", "net.scale_mlp=false"],
               ["net.family=D", "net.scale_skip=termstruct", "net.scale_mlp=false", "net.scale_har_skip=true",
                "net.mode=placebo"],
               SU_SETS + ["net.head_shape=pooled", "net.scale_skip=termstruct", "net.scale_mlp=false", "net.mode=self"]):
        cfg = load_config(overrides=BASE + ok)
        NetConfig.from_dict({**cfg["net"], "cat_vocab_sizes": [2] * 5, "n_features": 12, "n_q": 5})
    base = dict(family="D", cat_vocab_sizes=(2,) * 5)
    for kw in (dict(head_shape="mean"), dict(head_shape="pooled"), dict(head_shape="pooled", loc_mode="structured"),
               dict(head_shape="pooled", family="B", **SU), dict(head_shape="pooled", family="C", **SU),
               dict(scale_mlp=False), dict(scale_mlp=0, scale_skip="termstruct"), dict(scale_mlp="false", scale_skip="termstruct"),
               dict(cross_channel=True, **NOMLP), dict(scale_pool_stats=("mean", "max"), **NOMLP),
               dict(scale_hidden=16, **NOMLP), dict(scale_layers=1, **NOMLP),
               dict(mode="relational", **POOLED, **NOMLP), dict(mode="pooled", **POOLED, **NOMLP),
               dict(mode="placebo", **POOLED, **NOMLP)):
        with pytest.raises(ValueError, match="NetConfig"):
            NetConfig(**{**base, **kw}).validate()
        with pytest.raises(ValueError):
            NetConfig.from_dict({**NetConfig(**{**base, **kw}).to_dict()})
    NetConfig(mode="self", **base, **POOLED, **NOMLP).validate()
    NetConfig(mode="relational", **base, **NOMLP).validate()
    # the scale branch itself refuses to be built without a path, or with inputs nobody would read
    plain = NetConfig(**base)
    for kw in (dict(scale_mlp=False), dict(cross_channel=True, **NOMLP), dict(scale_pool_stats=("mean", "p90"), **NOMLP)):
        with pytest.raises(ValueError, match="scale_mlp"):
            ScaleBranch(plain.replace(**kw))


def test_default_networks_keep_their_state_dict_and_batch_keys(async_world):
    w = async_world
    # names / shapes / parameter counts measured on the code before the keys existed (commit a05e1ba, this fixture)
    before = {"B": (dict(family="B"), 16993, 90, "0b1cb7ead19a92c3"), "C": (dict(family="C"), 18251, 105, "c9fbdc9c6ab7f7bd"),
              "D": (dict(), 19010, 96, "dd8ffba63c6b44f5"),
              "D2": (dict(cross_channel=True, scale_pool_stats=("mean", "p90", "max"), scale_har_skip=True), 23781, 109,
                     "8efa7d76cfc9acd3"),
              "D-v3": (dict(cross_channel=True, scale_skip="termstruct", **SU), 23790, 110, "acaad864c864ccb3")}
    for name, (kw, n_params, n_tensors, digest) in before.items():
        net = _net(w, **kw)
        assert (net.n_params(), len(net.state_dict()), _digest(net)) == (n_params, n_tensors, digest), name
        assert not ({"head_shape", "scale_mlp"} & set(net.cfg.to_dict()))
        # explicit defaults are the same network, value for value (same seed)
        same = _net(w, head_shape="conditional", scale_mlp=True, **kw)
        assert _shapes(same) == _shapes(net) and same.cfg.to_dict() == net.cfg.to_dict()
        assert all(torch.equal(v, same.state_dict()[k]) for k, v in net.state_dict().items())
        assert net.encoder is not None and net.fusion is not None
        for mode in MODES:
            assert batch_need(_net_cfg(w, mode=mode, **kw)) == (SELF_NEED if mode == "self" else None)
    assert set(_batch(w, _items(w))) == set(BATCH_KEYS) | set(FRESH_KEYS)             # no batch key is added
    # the conditional network keeps the fusion gate in its diagnostics; the reduced-batch sets did not change
    with torch.no_grad():
        diag = _net(w)(_tb(w))["diag"]
    assert {"gate", "gate_mean", "n_pooled", "n_attended", "selection_method", "scale_f_mean", "n_params"} == set(diag)
    assert CROSS_ONLY_NEED == frozenset({"ctx_valid", "ctx_any", "ctx_dt", "ctx_bar", "pair_z", "pair_obs", "fresh_z",
                                         "fresh_n", "fresh_sq"}) and SELF_NEED == frozenset()


# ===================================================================================================== L19 pooled head
@pytest.mark.parametrize("basis", ["fourier", "termstruct"])
def test_pooled_head_starts_exactly_at_the_conditional_structured_unit_network(async_world, basis):
    w = async_world
    tb = _tb(w, GRID)
    for kw in (dict(mode="self"), dict(mode="relational"), dict(mode="placebo"), dict(mode="pooled"),
               dict(mode="relational", cross_channel=True, pair_min_obs=8, scale_pool_stats=("mean", "p90", "max"),
                    scale_har_skip=True, scale_skip="termstruct"),
               dict(mode="relational", cross_channel=True, pair_min_obs=8, context_fusion=False),
               dict(mode="pooled", cross_channel=True, pair_min_obs=8)):
        cond = _net(w, query_basis=basis, **SU, **kw)
        pool = _net(w, query_basis=basis, **POOLED, **kw)
        assert "head_shape" not in cond.cfg.to_dict() and pool.cfg.to_dict()["head_shape"] == "pooled"
        with torch.no_grad():
            a, b = cond(tb), pool(tb)
        # EXACT equality: both last layers have a zero weight and the same bias, so both heads emit that bias for every
        # row and query, and the structured / unit-variance steps that follow are the same code on the same numbers
        for key in OUT_KEYS:
            assert torch.equal(a[key], b[key]), (kw, key)
        assert torch.equal(pool.head.shape_lin.bias, cond.head.fc2.bias)
        assert not bool(pool.head.shape_lin.weight.any()) and not bool(pool.head.drift.any())
        assert pool.head.shape_lin.weight.shape == (9, query_basis_dim(basis))
        assert not hasattr(pool.head, "fc1") and not hasattr(pool.head, "fc2")
        wgt, mean, var = _moments(b)                       # the symmetric unit-variance mixture of the earlier heads
        assert torch.allclose(wgt, torch.full_like(wgt, 1.0 / 3.0)) and torch.allclose(b["mu"], -b["mu"].flip(-1), atol=1e-6)
        assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-6) and torch.allclose(var, torch.ones_like(var), atol=1e-5)
        assert torch.equal(b["scale_mult"], torch.ones_like(b["scale_mult"]))
        assert a["diag"]["selection_method"] == b["diag"]["selection_method"]
        assert torch.equal(a["diag"]["n_pooled"], b["diag"]["n_pooled"])
        assert torch.equal(a["diag"]["n_attended"], b["diag"]["n_attended"])
        assert "gate" in a["diag"] and "gate" not in b["diag"] and "gate_mean" not in b["diag"]      # no fusion, no gate
        assert b["diag"]["n_params"] == pool.n_params() < cond.n_params()


@pytest.mark.parametrize("basis", ["fourier", "termstruct"])
def test_pooled_mixture_depends_on_the_query_only(async_world, basis):
    w = async_world
    tb = _tb(w, GRID)
    tb2 = _scramble(tb)                     # every target-state and context array changed; the queries kept
    for k in ("tgt_x", "tgt_mask", "tgt_cat", "tgt_q", "tgt_scale_state", "ctx_x", "ctx_mask", "ctx_valid", "ctx_q",
              "ctx_cat", "ctx_dt", "ctx_bar", "pair_z", "pair_obs", "tgt_pair_z", "tgt_pair_obs", "ctx_scale_state",
              "econ_excl") + FRESH_KEYS:
        assert not torch.equal(tb[k], tb2[k]), k
    h = tb["queries"][..., 1]
    for mode in MODES:
        net = _perturb(_net(w, mode=mode, query_basis=basis, scale_pool_stats=("mean", "p90"), **POOLED), drift=0.07)
        mb = net.cfg.mu_bound
        with torch.no_grad():
            o, o2 = net(tb), net(tb2)
            net.train()
            o_train = net(tb)                # no dropout layer is left: training mode is the same function
            net.eval()
        wgt, mean, var = _moments(o)
        assert torch.allclose(mean, mb * torch.tanh(0.07 * torch.sqrt(h) / mb), atol=1e-5), mode      # bounded(drift sqrt h)
        assert torch.allclose(var, torch.ones_like(var), atol=1e-5), mode                              # unit variance
        for key in MIX_KEYS:
            assert _same_rows(o[key]), (mode, key)                       # IDENTICAL for every row: no state dependence
            assert torch.equal(o[key], o2[key]), (mode, key)             # bit-invariant to everything but the query
            assert torch.equal(o[key], o_train[key]), (mode, key)
        assert float(o["logits"].std(dim=1).max()) > 1e-2               # ... and a function of the query
        assert float((o["mu"] - mean.unsqueeze(-1)).abs().max()) > 0.05 and float(o["sigma"].min()) > 0.5 * net.cfg.sigma_floor
        # only the scale path reacts to the state (the target's own inputs; in the context modes also the scale pool)
        assert not torch.equal(o["scale_mult"], o2["scale_mult"]) and float(o["scale_mult"].std(dim=0).min()) > 0
        if mode != "self":
            tb3 = dict(tb)
            tb3["ctx_scale_state"] = tb["ctx_scale_state"] + 0.5
            with torch.no_grad():
                o3 = net(tb3)
            assert not torch.equal(o3["scale_mult"], o["scale_mult"]) and all(torch.equal(o3[k], o[k]) for k in MIX_KEYS)
    # the same query in another column of the batch gives the same mixture; another query gives another one
    net = _perturb(_net(w, mode="self", query_basis=basis, **POOLED))
    tbr = dict(tb)
    tbr["queries"] = tb["queries"].flip(1).clone()
    with torch.no_grad():
        o, orv = net(tb), net(tbr)
    for key in MIX_KEYS:
        assert torch.allclose(orv[key].flip(1), o[key], atol=1e-6, rtol=0)
        assert float((o[key][:, 0] - o[key][:, 3]).abs().max()) > 1e-3


def test_pooled_head_keeps_the_explicit_cross_shift_and_drops_only_the_state_residual(async_world):
    w = async_world
    tb = _tb(w, GRID)
    tb2 = _scramble(tb)
    kw = dict(mode="relational", cross_channel=True, pair_min_obs=8, scale_pool_stats=("mean", "max"))
    net = _perturb(_net(w, **POOLED, **kw), drift=-0.04)
    cross = net.cross
    assert cross.state_residual is False and cross.zero_init_layers() == [cross.loc]
    assert [n for n, _ in cross.named_parameters()] == ["loc.weight", "loc.bias"]
    for name in ("phi1", "phi2", "query", "out1", "out2", "drop"):
        assert not hasattr(cross, name), name
    valid = tb["ctx_valid"] & ~tb["econ_excl"] & tb["ctx_mask"].any(-1)
    with torch.no_grad():
        o, o2 = net(tb), net(tb2)
        delta, loc_shift, scale_feats, diag = cross(None, tb, valid, tb["tgt_q"])
    assert delta is None and loc_shift.shape == tb["queries"].shape[:2] and scale_feats.shape == (len(valid), N_SCALE_FEATS)
    assert float(loc_shift.abs().max()) > 1e-2 and float(loc_shift.std(dim=0).min()) > 0      # the shift is per row
    mb = net.cfg.mu_bound
    wgt, mean, var = _moments(o)
    want = mb * torch.tanh((-0.04 * torch.sqrt(tb["queries"][..., 1]) + loc_shift) / mb)
    assert torch.allclose(mean, want, atol=1e-5) and torch.allclose(var, torch.ones_like(var), atol=1e-5)
    shape = o["mu"] - mean.unsqueeze(-1)
    for t in (o["logits"], o["sigma"]):                     # the SHAPE still is a function of the query alone
        assert _same_rows(t)
    assert torch.allclose(shape, shape[:1].expand_as(shape), atol=1e-5, rtol=0)      # (a difference of two floats)
    assert torch.equal(o["logits"], o2["logits"]) and torch.equal(o["sigma"], o2["sigma"])
    assert o["diag"]["selection_method"] == "pool_all" and int(o["diag"]["n_pooled"].max()) > 0
    assert torch.equal(o["diag"]["cross_fresh_signal"], diag["cross_fresh_signal"])
    # the explicit outputs are exactly the full channel's (same location weights, any state)
    torch.manual_seed(3)
    full = CrossChannel(_net_cfg(w, **SU, **kw)).eval()
    assert full.state_residual is True and len(full.zero_init_layers()) == 2
    with torch.no_grad():
        full.loc.weight.copy_(cross.loc.weight)
        full.loc.bias.copy_(cross.loc.bias)
        d_f, loc_f, sc_f, _ = full(torch.randn(len(valid), 16), tb, valid, tb["tgt_q"])
    assert d_f.shape == (len(valid), 16) and torch.equal(loc_f, loc_shift) and torch.equal(sc_f, scale_feats)
    # the shock summaries still reach the scale MLP, the pool mode still switches the channel off, self reads nothing
    tbp = dict(tb)
    tbp["pair_z"] = torch.roll(tb["pair_z"], 1, dims=-1)
    tbf = dict(tb)
    tbf["fresh_sq"] = tb["fresh_sq"] * 4.0 + 1.0
    with torch.no_grad():
        assert not torch.equal(net(tbp)["mu"], o["mu"]) and not torch.equal(net(tbf)["scale_mult"], o["scale_mult"])
        pooled_mode = net.set_mode("pooled")(tb)
        assert pooled_mode["diag"]["selection_method"] == "pooled_mean" and "cross_fresh_signal" not in pooled_mode["diag"]
        assert _same_rows(pooled_mode["mu"]) and torch.equal(net(tbp)["mu"], pooled_mode["mu"])
        assert torch.equal(net(tbf)["scale_mult"], pooled_mode["scale_mult"])
        self_mode = net.set_mode("self")(tb)
        ctx_scrambled = {k: (tb2[k] if k.startswith(("ctx_", "pair_", "fresh_", "econ_")) else v) for k, v in tb.items()}
        for key in OUT_KEYS:
            assert torch.equal(net(ctx_scrambled)[key], self_mode[key]), key
        assert _same_rows(self_mode["mu"]) and int(self_mode["diag"]["n_pooled"].max()) == 0
        # cross-only (L13): the scale pool sees the target alone, the channel still shifts the location
        co = _net(w, **POOLED, **{**kw, "context_fusion": False})
        co.load_state_dict(net.state_dict())
        oc = co(tb)
        tbs = dict(tb)
        tbs["ctx_scale_state"] = tb["ctx_scale_state"] + 0.5
        assert oc["diag"]["selection_method"] == "cross_only" and torch.equal(oc["mu"], o["mu"])
        assert torch.equal(co(tbs)["scale_mult"], oc["scale_mult"]) and not torch.equal(oc["scale_mult"], o["scale_mult"])


def test_pooled_network_has_no_encoder_or_fusion_and_never_runs_one(async_world, monkeypatch):
    w = async_world
    tb = _tb(w, GRID)
    kw = dict(cross_channel=True, pair_min_obs=8, scale_pool_stats=("mean", "p90"), scale_har_skip=True, context_dropout=0.2)
    cond = _perturb(_net(w, mode="relational", **SU, **kw))                # built before the hooks

    class Built(torch.nn.Module):
        def __init__(self, *a, **k):
            raise AssertionError("an encoder / fusion / attention block was built")

    def run(*a, **k):
        raise AssertionError("an encoder / fusion / attention block was run")

    for name in ("TCNEncoder", "LatentSetFusion", "ContextAttention"):
        monkeypatch.setattr(net_mod, name, Built)
    for cls, meth in ((TCNEncoder, "encode"), (TCNEncoder, "forward"), (LatentSetFusion, "forward"),
                      (LatentSetFusion, "pooled_terms"), (MaskedMHA, "forward")):
        monkeypatch.setattr(cls, meth, run)
    names = {"head.drift", "head.shape_lin.weight", "head.shape_lin.bias", "scale_branch.mlp.0.weight",
             "scale_branch.mlp.0.bias", "scale_branch.mlp.2.weight", "scale_branch.mlp.2.bias", "scale_branch.out.weight",
             "scale_branch.out.bias", "scale_branch.har.weight", "cross.loc.weight", "cross.loc.bias"}
    for mode in MODES:
        net = _perturb(_net(w, mode=mode, **POOLED, **kw))
        assert net.encoder is None and net.fusion is None and net.ctx_attn is None
        assert set(net.state_dict()) == names and set(net.block_param_counts()) == {"head", "scale_branch", "cross"}
        assert not any(k.startswith(("encoder.", "fusion.", "ctx_attn.", "cross.phi", "cross.out", "cross.query"))
                       for k in net.state_dict())
        assert sum(net.block_param_counts().values()) == net.n_params()
        for training in (False, True):
            net.train(training)
            with torch.no_grad():
                o = net(tb)
            assert all(bool(torch.isfinite(o[k]).all()) for k in OUT_KEYS), (mode, training)
        assert o["diag"]["selection_method"] == {"relational": "pool_all", "placebo": "pool_all", "pooled": "pooled_mean",
                                                 "self": "self"}[mode]
    # a lookback beyond any receptive field is no obstacle: there is no encoder whose window could be too short
    assert Net(_net_cfg(w, mode="self", **POOLED), lookback=10_000).n_params() > 0
    # the hooks are effective: the conditional network cannot be built and cannot run
    with pytest.raises(AssertionError, match="built"):
        _net(w, mode="relational", **SU, **kw)
    with pytest.raises(AssertionError, match="run"):
        cond(tb)


def test_pooled_head_receives_gradient_and_nothing_else_needs_the_state(async_world):
    w = async_world
    tb = _tb(w, GRID)
    net = _net(w, mode="relational", cross_channel=True, pair_min_obs=8, scale_skip="termstruct", **POOLED).train()
    out = net(tb)
    z = torch.linspace(-2.0, 2.0, out["mu"].shape[0]).unsqueeze(-1).expand(out["mu"].shape[:2])
    wgt = torch.softmax(out["logits"], -1)
    nll = -torch.logsumexp(torch.log(wgt) - 0.5 * ((z.unsqueeze(-1) - out["mu"]) / out["sigma"]) ** 2
                           - torch.log(out["sigma"]), dim=-1) + torch.log(out["scale_mult"])
    nll.mean().backward()
    grads = {k: p.grad for k, p in net.named_parameters()}
    assert all(g is not None and bool(torch.isfinite(g).all()) for g in grads.values())
    for k in ("head.drift", "head.shape_lin.weight", "head.shape_lin.bias", "cross.loc.weight", "scale_branch.out.weight",
              "scale_branch.skip_w"):
        assert float(grads[k].abs().sum()) > 0, k


def test_parameter_counts_of_the_default_family_d_configuration_are_equal_across_modes():
    """The numbers of the report (printed with ``-s``): ``defaults.json`` + ``net.family=D`` + structured location + unit
    head + the L17 skip, K = 4, d_model 64; F = 12 = with ``feature.extra_scale_features`` (the family-D feature set), F = 9
    without.  ``cat_vocab_sizes = (2,) * 5`` (they only size the encoder's embeddings)."""
    net_d = dict(load_config(overrides=BASE + SU_SETS + ["net.scale_skip=termstruct"])["net"])
    k = net_d["mixture_k"]
    n_lead = 1 + len(net_d["lead_lags"]) + len(lead_pairs(net_d["lead_lags"]))
    rows = []
    for f in (12, 9):
        j = f + 3
        for basis, m in (("fourier", QUERY_FEATURE_DIM), ("termstruct", TERMSTRUCT_DIM)):
            for head in ("conditional", "pooled"):
                for mlp in (True, False):
                    for cross in (False, True):
                        kw = dict(query_basis=basis, head_shape=head, scale_mlp=mlp, cross_channel=cross)

                        def build(mode, **extra):
                            return Net(NetConfig.from_dict({**net_d, **kw, **extra, "mode": mode, "cat_vocab_sizes": [2] * 5,
                                                            "n_features": f, "n_q": 5}))

                        if cross and not mlp:               # refused: the shock summaries would be dropped
                            with pytest.raises(ValueError, match="cross_channel"):
                                build("self")
                            rows.append((f, basis, head, mlp, cross, "refused", {}))
                            continue
                        modes = ("self",) if (head == "pooled" and not mlp) else MODES
                        nets = {mode: build(mode) for mode in modes}
                        counts = {mode: n.n_params() for mode, n in nets.items()}
                        assert len(set(counts.values())) == 1, (kw, counts)             # equal across the modes
                        if cross:                           # ... and for the cross-only network (L13)
                            assert build("relational", context_fusion=False).n_params() == counts["self"]
                        if head == "pooled" and not mlp:
                            for mode in ("relational", "pooled", "placebo"):
                                with pytest.raises(ValueError, match="no context path"):
                                    build(mode)
                        blocks = nets["self"].block_param_counts()
                        assert sum(blocks.values()) == counts["self"]
                        if head == "pooled":
                            assert set(blocks) == {"head", "scale_branch"} | ({"cross"} if cross else set())
                            assert blocks["head"] == 1 + 3 * k * (m + 1)                 # drift + Linear(M, 3K)
                            if cross:
                                assert blocks["cross"] == n_lead * (m + 5 + 1)           # the location skip alone
                        else:
                            assert {"encoder", "fusion", "head", "scale_branch"} <= set(blocks)
                        n_ratio = 3 if f == 12 else 1
                        scale_in = n_ratio + 5 + m + 2 + (N_SCALE_FEATS if cross else 0)
                        mlp_params = (scale_in + 1) * 32 + 33 * 32 + 33
                        assert blocks["scale_branch"] == j * TERMSTRUCT_DIM + (mlp_params if mlp else 0)
                        rows.append((f, basis, head, mlp, cross, counts["self"], blocks))
    print("\nparameter counts, default family-D configuration (structured + unit + scale_skip=termstruct; equal in the "
          "modes self / relational / pooled / placebo unless noted):")
    for f, basis, head, mlp, cross, n, blocks in rows:
        note = "  [mode self only: no context path]" if (head == "pooled" and not mlp and n != "refused") else ""
        print(f"  F={f:<2} {basis:<10} head={head:<11} scale_mlp={str(mlp):<5} cross={str(cross):<5} n_params={n!s:>7}  "
              f"{blocks}{note}")
    by = {r[:5]: r[5] for r in rows}
    assert by[(12, "fourier", "pooled", True, False)] < by[(12, "fourier", "conditional", True, False)] // 50
    assert by[(12, "termstruct", "pooled", False, False)] == 1 + 3 * k * (TERMSTRUCT_DIM + 1) + 15 * TERMSTRUCT_DIM == 148


def test_batch_need_of_pooled_networks_never_names_a_context_sequence(async_world):
    w = async_world
    cross = dict(cross_channel=True, pair_min_obs=8)
    base = frozenset({"ctx_valid", "ctx_any"})
    assert POOLED_HEAD_NEED == base
    assert batch_need(_net_cfg(w, mode="self", **POOLED)) == SELF_NEED
    assert batch_need(_net_cfg(w, mode="self", **POOLED, **cross)) == SELF_NEED
    assert batch_need(_net_cfg(w, mode="self", **POOLED, **NOMLP)) == SELF_NEED
    assert batch_need(_net_cfg(w, **POOLED)) == base | {"ctx_scale_state"}
    assert batch_need(_net_cfg(w, mode="pooled", **POOLED)) == base | {"ctx_scale_state"}
    assert batch_need(_net_cfg(w, **POOLED, **cross)) == CROSS_ONLY_NEED | {"ctx_scale_state"}
    assert batch_need(_net_cfg(w, mode="pooled", **POOLED, **cross)) == base | {"ctx_scale_state"}      # the channel is off
    assert batch_need(_net_cfg(w, context_fusion=False, **POOLED, **cross)) == CROSS_ONLY_NEED
    assert batch_need(_net_cfg(w, mode="pooled", context_fusion=False, **POOLED, **cross)) == base | {"ctx_scale_state"}
    for kw in (dict(mode="placebo"), dict(mode="placebo", **cross)):
        assert batch_need(_net_cfg(w, **POOLED, **kw)) is None                    # the placebo audit reads the sequences
    assert batch_need(_net_cfg(w, **POOLED), placebo=True) is None
    # without the scale MLP nothing pools the context scale state (reachable through set_mode only: the config refuses it)
    both = Net(_net_cfg(w, mode="self", **POOLED, **NOMLP), lookback=w.dcfg.lookback)
    assert both.batch_need() == SELF_NEED and both.set_mode("relational").batch_need() == base
    # the conditional head still reads the sequences, with or without the scale MLP
    assert batch_need(_net_cfg(w, **SU)) is None and batch_need(_net_cfg(w, **NOMLP)) is None
    for cfg in (_net_cfg(w, **POOLED), _net_cfg(w, **POOLED, **cross), _net_cfg(w, mode="pooled", **POOLED)):
        assert not ({"ctx_x", "ctx_mask", "ctx_q", "ctx_cat"} & batch_need(cfg))


# ===================================================================================================== L20 scale path
def test_scale_path_without_the_mlp_is_the_skip_term_exactly(async_world):
    w = async_world
    tb = _tb(w, GRID)
    kw = dict(mode="relational", scale_skip="termstruct")
    full, bare = _net(w, **kw), _net(w, scale_mlp=False, **kw)
    sd_f, sd_b = _shapes(full), _shapes(bare)
    assert "scale_mlp" not in full.cfg.to_dict() and bare.cfg.to_dict()["scale_mlp"] is False
    gone = {k for k in sd_f if k.startswith(("scale_branch.mlp.", "scale_branch.out."))}
    assert len(gone) == 6 and set(sd_b) == set(sd_f) - gone and not any("mlp" in k for k in sd_b if k.startswith("scale_branch"))
    assert [k for k in sd_b if k.startswith("scale_branch.")] == ["scale_branch.skip_w"] and sd_b["scale_branch.skip_w"] == (15, 5)
    # nothing else moves: the scale branch is built after the encoder, the fusion block and the head (same seed)
    assert all(torch.equal(v, full.state_dict()[k]) for k, v in bare.state_dict().items())
    mlp_params = (3 + 5 + 18 + 2 + 1) * 32 + 33 * 32 + 33
    assert bare.n_params() == full.n_params() - mlp_params == full.n_params() - 2017
    sb = bare.scale_branch
    assert sb.has_mlp is False and sb.mlp is None and sb.out is None and sb.zero_init_layers() == []
    assert full.scale_branch.has_mlp is True and len(full.scale_branch.zero_init_layers()) == 1
    assert sum(p.numel() for p in sb.parameters()) == 15 * TERMSTRUCT_DIM == 75
    with torch.no_grad():
        a, b = full(tb), bare(tb)
    for key in OUT_KEYS:                                     # zero skip_w: the same start, bit for bit
        assert torch.equal(a[key], b[key]), key
    assert torch.equal(b["scale_mult"], torch.ones_like(b["scale_mult"])) and float(b["diag"]["scale_f_mean"]) == 0.0
    # f_sigma IS the skip term
    g = torch.Generator().manual_seed(4)
    wr = 0.01 * torch.randn(sb.skip_w.shape, generator=g)
    x = last_bar_features(tb["tgt_x"], tb["tgt_mask"])
    ratios = tb["tgt_x"][:, -1, 9:12]
    psi = termstruct_basis(tb["queries"])
    with torch.no_grad():
        sb.skip_w.copy_(wr)
        bare.head.fc2.weight.copy_(0.2 * torch.randn(bare.head.fc2.weight.shape, generator=g))   # a live conditional head
        f, mult = sb(tb["queries"], ratios, None, None, None, None, x)        # tgt_q, m_sigma, diff, extra are not read
        skip = sb.skip_term(tb["queries"], x)
        o = bare(tb)
    want = torch.einsum("bj,jm,bqm->bq", x, wr, psi)
    assert torch.equal(f, skip) and torch.allclose(f, want, atol=1e-6, rtol=0) and float(f.abs().max()) < bare.cfg.sigma_term_clip
    assert torch.equal(mult, torch.exp(f)) and torch.equal(o["scale_mult"], mult)
    assert float(o["diag"]["scale_f_mean"]) == float(f.mean()) and float(o["scale_mult"].std(dim=1).min()) > 0
    with pytest.raises(ValueError, match="last_x"):
        sb(tb["queries"], ratios, tb["tgt_q"], torch.zeros(len(x)), torch.zeros(len(x)))
    # the scale path reads the target's last bar and nothing else: earlier bars, tgt_q, the scale states, every context
    tb2 = _scramble(tb, keep=("queries", "y", "y_valid", "scale", "tgt_x", "tgt_mask"))
    tb2["tgt_x"] = tb["tgt_x"].clone()
    tb2["tgt_x"][:, :-1] = 3.0 * torch.randn(tb["tgt_x"][:, :-1].shape, generator=g)
    tb2["tgt_mask"] = tb["tgt_mask"].clone()
    tb2["tgt_mask"][:, :-1] = ~tb["tgt_mask"][:, :-1]
    tb2["tgt_cat"] = tb["tgt_cat"]                           # (the encoder of this conditional network embeds them)
    tb2["ctx_cat"] = tb["ctx_cat"]
    with torch.no_grad():
        assert torch.equal(bare(tb2)["scale_mult"], o["scale_mult"])
        assert not torch.equal(bare(tb2)["logits"], o["logits"])                  # the conditional head does read the state
        for mode in ("self", "pooled", "placebo"):
            assert torch.equal(bare.set_mode(mode)(tb)["scale_mult"], o["scale_mult"]), mode
            assert torch.equal(bare(tb2)["scale_mult"], o["scale_mult"]), mode
        bare.set_mode("relational")
        tb3 = dict(tb)
        tb3["tgt_x"] = tb["tgt_x"].clone()
        tb3["tgt_x"][:, -1, 0] = -tb["tgt_x"][:, -1, 0] + 0.5
        assert float((bare(tb3)["scale_mult"] - o["scale_mult"]).abs().max()) > 1e-4          # the last bar does matter
        # the clamp is still applied
        sb.skip_w.mul_(500.0)
        big = torch.log(bare(tb)["scale_mult"])
    clip = bare.cfg.sigma_term_clip
    assert float(big.abs().max()) <= clip + 1e-6 and bool((big.abs() > clip - 1e-6).any())
    # with the L2 skip on as well: f_sigma = skip + har, still no MLP
    both = _net(w, mode="self", scale_skip="termstruct", scale_har_skip=True, scale_mlp=False)
    sb2 = both.scale_branch
    assert sorted(n for n, _ in sb2.named_parameters()) == ["har.weight", "skip_w"]
    with torch.no_grad():
        assert torch.equal(both(tb)["scale_mult"], torch.ones_like(o["scale_mult"]))
        sb2.skip_w.copy_(wr)
        sb2.har.weight.fill_(0.03)
        f2, _ = sb2(tb["queries"], ratios, None, None, None, None, x)
        assert torch.equal(f2, sb2.skip_term(tb["queries"], x) + sb2.har(ratios))
        assert torch.allclose(torch.log(both(tb)["scale_mult"]), want + 0.03 * ratios.sum(-1, keepdim=True), atol=1e-6, rtol=0)


@pytest.mark.parametrize("basis", ["fourier", "termstruct"])
def test_both_elements_together_are_a_function_of_the_query_and_the_last_bar(async_world, basis):
    w = async_world
    tb = _tb(w, GRID)
    net = _net(w, mode="self", query_basis=basis, **POOLED, **NOMLP)
    m = query_basis_dim(basis)
    assert _shapes(net) == {"head.drift": (1,), "head.shape_lin.weight": (9, m), "head.shape_lin.bias": (9,),
                            "scale_branch.skip_w": (15, TERMSTRUCT_DIM)}
    assert net.n_params() == 1 + 9 * (m + 1) + 75
    cond = _net(w, mode="self", query_basis=basis, scale_skip="termstruct", **SU)
    with torch.no_grad():
        a, b = cond(tb), net(tb)
    for key in OUT_KEYS:
        assert torch.equal(a[key], b[key]), key              # the same start as the full network
    assert torch.equal(b["scale_mult"], torch.ones_like(b["scale_mult"]))
    _perturb(net)
    tb2 = _scramble(tb, keep=("queries", "y", "y_valid", "scale", "tgt_x", "tgt_mask"))
    tb2["tgt_x"] = tb["tgt_x"].clone()
    tb2["tgt_x"][:, :-1] = -tb["tgt_x"][:, :-1] + 1.0
    with torch.no_grad():
        o, o2 = net(tb), net(tb2)
    for key in OUT_KEYS:                                     # tgt_q, tgt_cat, the scale state, earlier bars, every context
        assert torch.equal(o[key], o2[key]), key
    assert all(_same_rows(o[k]) for k in MIX_KEYS) and float(o["scale_mult"].std(dim=0).min()) > 0


# ===================================================================================================== training / artifacts
T_SU = dict(net__loc_mode="structured", net__head_scale="unit")
T_NOX = dict(net__cross_channel=False, net__scale_pool_stats=["mean"])            # what scale_mlp=false requires
T_NOMLP = dict(net__scale_skip="termstruct", net__scale_mlp=False, **T_NOX)
ELEMENTS = {
    "pooled+cross+ema": dict(net__head_shape="pooled", train__ema_decay=0.9, net__context_dropout=0.1, **T_SU),
    "pooled+cross_only+termstruct": dict(net__head_shape="pooled", net__context_fusion=False, net__query_basis="termstruct",
                                         net__scale_skip="termstruct", **T_SU),
    "pooled+self": dict(mode="self", net__head_shape="pooled", **T_SU),
    "nomlp+rel": dict(**T_NOMLP),
    "nomlp+self+termstruct+ema": dict(mode="self", net__query_basis="termstruct", train__ema_decay=0.9, **T_SU, **T_NOMLP),
    "both+ema": dict(mode="self", net__head_shape="pooled", net__scale_har_skip=False, train__ema_decay=0.9, **T_SU, **T_NOMLP),
    "both+termstruct": dict(mode="self", net__head_shape="pooled", net__scale_har_skip=False, net__query_basis="termstruct",
                            **T_SU, **T_NOMLP),
}


@pytest.mark.parametrize("name", sorted(ELEMENTS))
def test_each_element_trains_saves_reloads_predicts_and_writes_records(v2_store, tmp_path, name):
    store, truth = v2_store
    kw = ELEMENTS[name]
    cfg = _train_cfg(epochs=1, shape=PILOT_V2, **kw)
    rep = trainer.train(cfg, tmp_path / "run", device="cpu", weights=WEIGHTS, store=store)
    assert rep["epochs_run"] == 1 and all(np.isfinite(h["train_loss"]) and np.isfinite(h["selection_score"]) for h in rep["history"])
    if "train__ema_decay" in kw:
        assert rep["selection_weights"] in ("raw", "ema")
    a = art.load_artifact(tmp_path / "run" / "model.rmf")
    net_cfg = a.configs["net"]
    pooled, no_mlp = "net__head_shape" in kw, "net__scale_mlp" in kw
    basis = kw.get("net__query_basis", "fourier")
    assert net_cfg.get("head_shape", "conditional") == ("pooled" if pooled else "conditional")
    assert net_cfg.get("scale_mlp", True) is (not no_mlp)
    names = set(a.tensors)
    assert rep["n_params"] == int(sum(np.asarray(t).size for t in a.tensors.values()))

    def tensor(suffix):
        hits = [k for k in names if k.endswith(suffix)]
        assert len(hits) == 1, (suffix, hits)
        return np.asarray(a.tensors[hits[0]])

    if pooled:
        assert not any(s in k for k in names for s in ("encoder.", "fusion.", "cross.phi", "cross.out", "cross.query", "head.fc"))
        assert tensor("head.shape_lin.weight").shape == (9, query_basis_dim(basis))
        assert float(np.abs(tensor("head.shape_lin.weight")).max()) > 0             # the pooled head received gradient
        assert float(np.abs(tensor("head.drift")).max()) > 0
    else:
        assert any("encoder." in k for k in names) and any("fusion." in k for k in names)
        assert tensor("head.fc2.weight").shape[0] == 9
    if no_mlp:
        assert not any("scale_branch.mlp" in k or "scale_branch.out" in k for k in names)
        assert tensor("scale_branch.skip_w").shape == (15, TERMSTRUCT_DIM)
        assert float(np.abs(tensor("scale_branch.skip_w")).max()) > 0               # the explicit scale path was trained
    else:
        assert any("scale_branch.mlp" in k for k in names)
    if pooled and no_mlp:
        assert rep["n_params"] == 1 + 9 * (query_basis_dim(basis) + 1) + 15 * TERMSTRUCT_DIM
    # save -> load -> the product API (the network is rebuilt from the artifact's own config)
    sids = truth["sids"][:2]
    qs = [Query(0, 1), Query(1, 1, threshold_bps=50.0), Query(0, 3)]
    preds = predict(tmp_path / "run" / "model.rmf", store, sids, None, asof=ASOF, queries=qs, device="cpu")
    assert len(preds) == len(sids) * len(qs)
    for p in preds:
        assert p.status == "OK", (name, p.status)
        f = p.forecast
        assert f.model_id == rep["model_id"] and np.isfinite(f.loc).all() and np.isfinite(f.scale).all() and min(f.scale) > 0
        assert np.isfinite(p.numbers["expected_return_bps"]) and 0.0 < p.numbers["p_up"] < 1.0
    again = predict(tmp_path / "run" / "model.rmf", store, sids, None, asof=ASOF, queries=qs, device="cpu")
    assert [p.forecast.loc for p in again] == [p.forecast.loc for p in preds]
    # ... and the evaluation records
    out = tmp_path / "rec.parquet"
    info = write_records([tmp_path / "run" / "model.rmf"], None, None, start="2015-11-15T00:00:00+00:00",
                         end="2015-12-05T00:00:00+00:00", dh=None, out_parquet=out, system="S", variant="v", seed=11,
                         fold="T", panel=PANEL, device="cpu", prepared=prepare(store, FeatureConfig.from_config(cfg)))
    tab = pq.read_table(out).to_pandas()
    ok = tab[tab["status"] == "OK"]
    assert info is not None and len(ok) > 0 and np.isfinite(ok["loc"].map(lambda v: np.asarray(v).sum())).all()
    method = "self" if cfg["net"]["mode"] == "self" else ("pool_all" if cfg["net"]["context_fusion"] else "cross_only")
    assert set(ok["selection_method"]) == {method}
    if method != "self" and cfg["net"]["cross_channel"]:
        assert ok["n_context_pooled"].max() > 0


def test_explicit_defaults_train_bit_identically_to_a_config_without_the_keys(v2_store, tmp_path):
    store, _ = v2_store
    plain = _train_cfg(epochs=1, shape=PILOT_V2)
    explicit = _train_cfg(epochs=1, shape=PILOT_V2, net__head_shape="conditional", net__scale_mlp=True)
    assert C.config_hash(plain) == C.config_hash(explicit)
    r0 = trainer.train(plain, tmp_path / "a", device="cpu", weights=WEIGHTS, store=store)
    r1 = trainer.train(explicit, tmp_path / "b", device="cpu", weights=WEIGHTS, store=store)
    a0, a1 = art.load_artifact(tmp_path / "a" / "model.rmf"), art.load_artifact(tmp_path / "b" / "model.rmf")
    assert r0["model_id"] == r1["model_id"] and r0["n_params"] == r1["n_params"] and set(a0.tensors) == set(a1.tensors)
    for k in a0.tensors:
        np.testing.assert_array_equal(np.asarray(a0.tensors[k]), np.asarray(a1.tensors[k]), err_msg=k)
    assert [h["train_loss"] for h in r0["history"]] == [h["train_loss"] for h in r1["history"]]
    assert [h["selection_score"] for h in r0["history"]] == [h["selection_score"] for h in r1["history"]]
    assert not ({"head_shape", "scale_mlp"} & set(a0.configs["net"])) and not any("shape_lin" in k for k in a0.tensors)
    assert a0.configs == a1.configs
    on = trainer.train(_train_cfg(epochs=1, net__head_shape="pooled", **T_SU), tmp_path / "c", device="cpu", weights=WEIGHTS,
                       store=store)
    assert on["model_id"] != r0["model_id"] and on["n_params"] < r0["n_params"] // 5


def test_gate_penalty_is_refused_with_the_pooled_head(v2_store, tmp_path):
    store, _ = v2_store
    with pytest.raises(ConfigError, match="gate_l1"):
        _train_cfg(epochs=1, net__head_shape="pooled", train__gate_l1=1e-3, **T_SU)
    cfg = _train_cfg(epochs=1, net__head_shape="pooled", **T_SU)
    cfg["train"]["gate_l1"] = 1e-3                           # a configuration that bypassed the schema check
    with pytest.raises(TrainingError, match="gate_l1"):
        trainer.train(cfg, tmp_path / "g", device="cpu", weights=WEIGHTS, store=store)
    assert not (tmp_path / "g" / "model.rmf").exists()


# ===================================================================================================== incremental update
U_SU = dict(net__loc_mode="structured", net__head_scale="unit")
U_TS = dict(net__cross_channel=False, net__scale_pool_stats=["mean"], net__scale_skip="termstruct")
UPD = {
    "su": dict(**U_SU),                                                  # conditional head (cross channel on)
    "pooled": dict(net__head_shape="pooled", **U_SU),
    "ts": dict(**U_TS),                                                  # scale MLP + the L17 skip
    "nomlp": dict(net__scale_mlp=False, **U_TS),
    "both": dict(net__mode="self", net__head_shape="pooled", net__scale_mlp=False, **U_SU, **U_TS),
}


@pytest.fixture(scope="module")
def upd_world(tmp_path_factory):
    root = tmp_path_factory.mktemp("pooled_upd")
    bars, inst = make_async_bars(4, 420, DAY, 7)
    store = _upd_store(bars, inst)
    parents = {}
    for name, kw in UPD.items():
        trainer.train(_upd_cfg(shape=UPD_PILOT, command="train", **kw), root / name, device="cpu", weights=UPD_WEIGHTS, store=store)
        parents[name] = root / name / "model.rmf"
    return store, parents, inst["truth"]["sids"]


@pytest.mark.parametrize("name", ["pooled", "nomlp", "both"])
def test_update_continues_a_network_with_identical_net_keys(upd_world, tmp_path, name):
    store, parents, sids = upd_world
    rep = incremental_update(parents[name], _upd_cfg(shape=UPD_PILOT, **UPD[name]), tmp_path / "ok", device="cpu", weights=UPD_WEIGHTS,
                             store=store, **UPD_SPANS)
    assert rep.outcome in ("updated", "parent_kept") and rep.epochs_run >= 1 and rep.parent_unchanged
    parent = art.load_artifact(parents[name])
    assert parent.configs["net"].get("head_shape", "conditional") == ("pooled" if name != "nomlp" else "conditional")
    assert parent.configs["net"].get("scale_mlp", True) is (name == "pooled")
    if rep.outcome == "updated":
        child = art.load_artifact(tmp_path / "ok" / "model.rmf")
        assert child.configs["net"] == parent.configs["net"] and set(child.tensors) == set(parent.tensors)
        preds = predict(tmp_path / "ok" / "model.rmf", store, sids[:2], None, asof="2015-12-20T00:00:00+00:00",
                        queries=[Query(0, 1), Query(1, 1)], device="cpu")
        assert preds and all(p.status == "OK" for p in preds)


@pytest.mark.parametrize("parent, child, key", [("su", "pooled", "head_shape"), ("pooled", "su", "head_shape"),
                                                 ("ts", "nomlp", "scale_mlp"), ("nomlp", "ts", "scale_mlp")])
def test_update_refuses_a_parent_with_another_head_shape_or_scale_path(upd_world, tmp_path, parent, child, key):
    store, parents, _ = upd_world
    with pytest.raises(UpdateError, match=rf"net config differs from the parent's in \['{key}'\]"):
        incremental_update(parents[parent], _upd_cfg(shape=UPD_PILOT, **UPD[child]), tmp_path / "bad", device="cpu", weights=UPD_WEIGHTS,
                           store=store, **UPD_SPANS)
    assert not (tmp_path / "bad").exists()                   # refused before anything is written
