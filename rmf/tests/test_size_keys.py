"""The configuration keys of the network sizing (L34 / L36 / L37).  Synthetic
batches, tiny and wide networks, no data, no training run.

* every new key defaults to the constant it replaces (or to "off"), is hash-neutral at that default -- the default
  configuration's hash is the one measured before this work -- and is dropped from a network's stored config;
* the schema and the cross-checks refuse what cannot act (a TCN that does not cover the window is judged with the kernel
  KEY, attention heads must divide the width, stochastic depth needs a residual branch, the hidden relational term needs
  the relational block, the MLP keys need the MLP, the splits are increasing widths below the hidden width);
  ``hpo.constraints.max_params = 0`` means "no limit" and its default did not move;
* the scale encoder's sizes reach the module, and at their defaults the network builds the module of before, tensor for
  tensor;
* L37 ``net.scale_dropout``: no tensor is added or renamed, nothing changes at inference, training-mode outputs differ;
* L37 ``net.scale_hidden_splits``: the block-wise evaluation is the same function, and a widened MLP that holds a
  narrower one as its leading block gives that network's outputs BIT FOR BIT at every batch shape tried, on CPU and on
  ``cuda`` (the repository's convention: ``resolve_device("cuda")``, no fallback, no skip) -- also widened twice;
* the scale MLP at widths 32 / 1024 / 3200: ``f_sigma == 0`` exactly at the start, hidden activations of the same size at
  every width, a float64 copy agrees with the float32 network, and the clamp report (``trainer.scale_saturated``) sees a
  saturated cell.
"""
from __future__ import annotations

import copy
import inspect
import math

import pytest
import torch

from conftest import small_overrides
from rmf import config as C
from rmf import trainer, update
from rmf.config import ConfigError, config_hash, load_config
from rmf.device import resolve_device
from rmf.models import scale_encoder as SE
from rmf.models.net import Net, NetConfig
from rmf.models.scale_branch import SCALE_HIDDEN
from rmf.models.scale_encoder import KINDS, ScaleEncoder
from rmf.synthetic import random_batch

# sha256 of the default configuration (+ the one key without a default), measured at commit 605f9ad -- before this work
# package -- and unchanged by it: every key it added is hash-neutral
DEFAULT_CONFIG_HASH = "5c2e19fc04d9410ddf32494748763395fed8faa77367abe6feaeb26608254f8c"
OUT = ("logits", "mu", "sigma", "scale_mult")
POOLED = ["net.family=D", "net.head_shape=pooled", "net.loc_mode=structured", "net.head_scale=unit", "net.drift_mode=zero",
          "net.scale_skip=termstruct_q", "net.shape_state=true"]
# the relational block as the release wires it: the term is the only context path (no context array is read)
REL = ["net.rel=xs", "data.xs_stats=true", "net.rel_min_peers=3", "net.mode=relational", "net.context_pool=none",
       'net.rel_stats=["z2"]']
# key -> (default, another valid value)
NEW_KEYS = {
    "net.scale_encoder_heads": (4, 2), "net.scale_encoder_ff_mult": (2, 4), "net.scale_encoder_ff_dim": (0, 48),
    "net.scale_encoder_latents": (8, 16), "net.scale_encoder_kernel": (3, 5), "net.scale_encoder_drop_path": (0.0, 0.1),
    "net.scale_encoder_pool_scales": ([1, 4, 16, 64, 256], [1, 8]), "net.scale_encoder_shape_bound": (1.0, 0.5),
    "net.rel_hidden": (0, 8), "net.rel_layers": (1, 2), "net.rel_bound": (0.5, 0.25), "net.rel_dropout": (0.0, 0.1),
    "net.scale_dropout": (0.0, 0.2), "net.scale_hidden_splits": ([], [16]), "train.rel_hidden_l2": (0.0, 1.0),
}
N_FEATURES, N_Q = 12, 12


def cfg_of(*extra) -> dict:
    mode = [] if any(str(e).startswith("net.mode=") for e in extra) else ["net.mode=self"]
    return load_config(overrides=small_overrides() + POOLED + mode + list(extra))


def ncfg_of(*extra) -> NetConfig:
    return NetConfig.from_dict({**cfg_of(*extra)["net"], "cat_vocab_sizes": [3, 2, 4, 2, 2], "n_features": N_FEATURES,
                                "n_q": N_Q})


def build(ncfg: NetConfig, seed: int = 7) -> Net:
    torch.manual_seed(seed)
    return Net(ncfg, seed=seed)


def randomise(net: Net, seed: int, scale: float = 0.05) -> Net:
    """A trained-looking network: every parameter moved (the zero-initialised read-outs too)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in net.parameters():
            p.add_((scale * torch.randn(p.shape, generator=g)).to(p.device))
    return net.eval()


def run(net: Net, batch) -> dict:
    with torch.no_grad():
        return net(batch)


def same_bits(a: dict, b: dict) -> bool:
    return all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
               and a[k].detach().cpu().numpy().tobytes() == b[k].detach().cpu().numpy().tobytes() for k in OUT)


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def dev(request):
    return resolve_device(request.param)       # cuda missing = DeviceError = a failed test (no silent fallback, no skip)


# =================================================================================================== defaults / hash
def test_new_keys_default_to_the_constants_they_replace_and_are_hash_neutral():
    cfg = load_config(overrides=["label.span_slack_seconds=0"])
    assert config_hash(cfg) == DEFAULT_CONFIG_HASH
    for path, (default, _) in NEW_KEYS.items():
        assert C._get_path(cfg, path) == default == C.HASH_NEUTRAL_DEFAULTS[path], path
    stripped = copy.deepcopy(cfg)
    for path in NEW_KEYS:
        C._del_path(stripped, path)
    assert config_hash(stripped) == DEFAULT_CONFIG_HASH
    for path, (_, other) in NEW_KEYS.items():
        c = copy.deepcopy(cfg)
        C._set_path(c, path, other)
        assert config_hash(c) != DEFAULT_CONFIG_HASH, path
    # the encoder defaults ARE the module's own constants (the earlier, only values)
    sig = inspect.signature(ScaleEncoder.__init__).parameters
    net = cfg["net"]
    assert (net["scale_encoder_heads"], net["scale_encoder_ff_mult"], net["scale_encoder_latents"],
            net["scale_encoder_kernel"], net["scale_encoder_drop_path"], net["scale_encoder_shape_bound"]) == (
        sig["heads"].default, sig["ff_mult"].default, sig["latents"].default, sig["kernel"].default,
        sig["drop_path"].default, sig["shape_bound"].default)
    assert tuple(net["scale_encoder_pool_scales"]) == tuple(SE.POOL_SCALES) == tuple(sig["pool_scales"].default)
    assert net["scale_encoder_kernel"] == C.SCALE_ENCODER_KERNEL and sig["ff_dim"].default is None
    assert net["scale_hidden"] == SCALE_HIDDEN == 32 and net["scale_layers"] == 2
    # a stored network config does not carry them at the defaults, and round-trips with them
    plain = ncfg_of()
    assert not ({p.split(".")[1] for p in NEW_KEYS if p.startswith("net.")} & set(plain.to_dict()))
    on = ncfg_of(*REL, "net.scale_encoder=transformer", "net.scale_encoder_width=8", "net.scale_encoder_heads=2",
                 "net.scale_encoder_ff_dim=24", "net.scale_encoder_latents=4", "net.scale_encoder_pool_scales=[1, 8]",
                 "net.rel_hidden=8", "net.rel_layers=2", "net.scale_dropout=0.1", "net.scale_hidden_splits=[16]")
    d = on.to_dict()
    assert (d["scale_encoder_heads"], d["scale_encoder_ff_dim"], d["scale_encoder_latents"], d["rel_hidden"], d["rel_layers"],
            d["scale_dropout"], list(d["scale_hidden_splits"]), list(d["scale_encoder_pool_scales"])) == (
        2, 24, 4, 8, 2, 0.1, [16], [1, 8])
    assert NetConfig.from_dict(d) == on and NetConfig.from_dict(plain.to_dict()) == plain
    # the HPO parameter ceiling: the default did not move, 0 = no limit, a negative value is no value
    assert cfg["hpo"]["constraints"]["max_params"] == 5_000_000
    assert load_config(overrides=["label.span_slack_seconds=0", "hpo.constraints.max_params=0"])["hpo"]["constraints"][
        "max_params"] == 0
    with pytest.raises(ConfigError):
        load_config(overrides=["label.span_slack_seconds=0", "hpo.constraints.max_params=-1"])


def test_the_schema_and_the_cross_checks_refuse_what_cannot_act():
    def enc(kind, *extra):
        return [f"net.scale_encoder={kind}", "net.scale_encoder_width=8", *extra]

    short = ["net.tcn_dilations=[1, 2, 4]"]                # receptive field 1 + depth * (kernel - 1) * 7; the window is 16
    good = [enc("transformer", "net.scale_encoder_heads=2", "net.scale_encoder_ff_dim=20", "net.scale_encoder_latents=3"),
            enc("tcn", "net.scale_encoder_kernel=4", *short),                       # 22 bars >= 16
            enc("tcn", "net.scale_encoder_depth=2", *short),                        # kernel 3, two blocks: 29 bars
            enc("summary", "net.scale_encoder_depth=2", "net.scale_encoder_drop_path=0.1"),
            enc("gru", "net.scale_encoder_depth=2", "net.scale_encoder_drop_path=0.1"),
            enc("tcn", "net.scale_encoder_drop_path=0.1"), enc("transformer", "net.scale_encoder_drop_path=0.1"),
            enc("summary", "net.scale_encoder_pool_scales=[2]", "net.scale_encoder_shape=true",
                "net.scale_encoder_shape_bound=0"),                                 # 0 = unbounded, as the scale bound
            REL + ["net.rel_hidden=8", "net.rel_layers=3", "net.rel_bound=0", "net.rel_dropout=0.5",
                   "train.rel_hidden_l2=2.5"],
            ["net.scale_dropout=0.5", "net.scale_hidden_splits=[8, 16, 31]"],
            ["net.scale_hidden=1024", "net.scale_hidden_splits=[32]"]]
    for ok in good:
        cfg_of(*ok)
    bad = [enc("transformer", "net.scale_encoder_heads=0"), enc("transformer", "net.scale_encoder_heads=3"),   # 8 % 3
           enc("transformer", "net.scale_encoder_ff_mult=0"), enc("transformer", "net.scale_encoder_ff_dim=-1"),
           enc("transformer", "net.scale_encoder_latents=0"), enc("tcn", "net.scale_encoder_kernel=1"),
           enc("tcn", *short),                                                      # kernel 3: 15 bars < 16
           enc("tcn", "net.scale_encoder_kernel=2", "net.scale_encoder_depth=2", *short),          # 15 bars < 16
           enc("summary", "net.scale_encoder_drop_path=0.1"), enc("gru", "net.scale_encoder_drop_path=0.1"),
           enc("tcn", "net.scale_encoder_drop_path=1.0"), enc("summary", "net.scale_encoder_pool_scales=[]"),
           enc("summary", "net.scale_encoder_pool_scales=[4, 4]"), enc("summary", "net.scale_encoder_pool_scales=[0, 4]"),
           enc("summary", "net.scale_encoder_shape_bound=-1"),
           ["net.rel_hidden=8"],                                                    # no relational block to be a term of
           REL + ["net.rel_hidden=-1"], REL + ["net.rel_hidden=8", "net.rel_layers=0"],
           REL + ["net.rel_hidden=8", "net.rel_bound=-1"], REL + ["net.rel_hidden=8", "net.rel_dropout=1.0"],
           REL + ["train.rel_hidden_l2=-1"],
           ["net.scale_dropout=1.0"], ["net.scale_dropout=-0.1"], ["net.scale_hidden_splits=[16, 16]"],
           ["net.scale_hidden_splits=[24, 16]"], ["net.scale_hidden_splits=[32]"], ["net.scale_hidden_splits=[0]"],
           ["net.scale_hidden_splits=16"], ["net.scale_mlp=false", "net.scale_dropout=0.1"],
           ["net.scale_mlp=false", "net.scale_hidden_splits=[16]"]]
    for b in bad:
        with pytest.raises(ConfigError):
            cfg_of(*b)
    # the same rules in the network's own config (an artifact's config is validated there, not by the schema)
    d = ncfg_of().to_dict()
    for over in ({"scale_hidden_splits": [32]}, {"scale_hidden_splits": [16, 8]}, {"scale_dropout": 1.0},
                 {"rel_hidden": 8}, {"scale_encoder": "transformer", "scale_encoder_width": 8, "scale_encoder_heads": 3},
                 {"scale_encoder": "summary", "scale_encoder_drop_path": 0.2},
                 {"scale_encoder": "summary", "scale_encoder_pool_scales": [3, 3]}):
        with pytest.raises(ValueError):
            Net(NetConfig.from_dict({**d, **over}))
    # the constant the cross-check uses is the module's rule: which kinds have no residual branch at depth 1
    assert {k for k in KINDS if ScaleEncoder._n_residual(k, 1) == 0} == set(C.SCALE_ENCODER_DEPTH1_NO_RESIDUAL)
    assert all(ScaleEncoder._n_residual(k, 2) >= 1 for k in KINDS)


# =================================================================================================== encoder keys
def test_the_encoder_sizes_reach_the_module_and_the_defaults_build_the_module_of_before():
    for kind in KINDS:                           # defaults: the network's encoder IS ScaleEncoder(...) with its own constants
        ncfg = ncfg_of(f"net.scale_encoder={kind}", "net.scale_encoder_width=8", "net.scale_encoder_shape=true")
        net = build(ncfg, seed=21)
        ref = ScaleEncoder(N_FEATURES, N_Q, kind=kind, width=8, depth=1, dilations=tuple(ncfg.tcn_dilations), out_bound=0.5,
                           dropout=0.0, shape_dim=3 * ncfg.mixture_k, seed=21, halflives=ncfg.termstruct_halflives)
        a, b = net.scale_encoder.state_dict(), ref.state_dict()
        assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a), kind
        assert net.scale_encoder.spec == ref.spec, kind

    def enc_of(kind, *extra):
        ncfg = ncfg_of(f"net.scale_encoder={kind}", "net.scale_encoder_width=8", *extra)
        return build(ncfg), ncfg

    count = ScaleEncoder.param_count
    tr, _ = enc_of("transformer", "net.scale_encoder_heads=2", "net.scale_encoder_ff_dim=20", "net.scale_encoder_latents=3",
                   "net.scale_encoder_depth=2", "net.scale_encoder_drop_path=0.1")
    s = tr.scale_encoder.spec
    assert (s["heads"], s["ff_dim"], s["latents"], s["depth"], s["drop_path"]) == (2, 20, 3, 2, 0.1)
    assert tr.scale_encoder.n_params() == count(N_FEATURES, N_Q, kind="transformer", width=8, depth=2, heads=2, ff_dim=20,
                                                latents=3)
    mult, _ = enc_of("transformer", "net.scale_encoder_ff_mult=3")                 # ff_dim 0 = ff_mult * width
    assert mult.scale_encoder.spec["ff_dim"] == 24 and mult.scale_encoder.n_params() == count(
        N_FEATURES, N_Q, kind="transformer", width=8, ff_mult=3) != count(N_FEATURES, N_Q, kind="transformer", width=8)
    tcn, _ = enc_of("tcn", "net.scale_encoder_kernel=5")
    assert tcn.scale_encoder.spec["kernel"] == 5 and tcn.scale_encoder.receptive_field == 1 + 4 * sum(tcn.cfg.tcn_dilations)
    assert tcn.scale_encoder.n_params() == count(N_FEATURES, N_Q, kind="tcn", width=8, kernel=5,
                                                 dilations=tuple(tcn.cfg.tcn_dilations))
    summ, _ = enc_of("summary", "net.scale_encoder_pool_scales=[1, 8]", "net.scale_encoder_shape=true",
                     "net.scale_encoder_shape_bound=0.25")
    assert summ.scale_encoder.spec["pool_scales"] == (1, 8) and summ.scale_encoder.shape_bound == 0.25
    assert summ.scale_encoder.n_params() == count(N_FEATURES, N_Q, kind="summary", width=8, pool_scales=(1, 8),
                                                  shape_dim=3 * summ.cfg.mixture_k)
    free, _ = enc_of("summary", "net.scale_encoder_shape=true", "net.scale_encoder_shape_bound=0")
    assert free.scale_encoder.shape_bound == math.inf
    # a size that holds no parameter still changes the function: the number of attention heads
    h4, ncfg4 = enc_of("transformer")
    h2, _ = enc_of("transformer", "net.scale_encoder_heads=2")
    sa, sb = h4.state_dict(), h2.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    tb = random_batch(ncfg4, 24, 16, 3, seed=2)
    assert same_bits(run(h4.eval(), tb), run(h2.eval(), tb))                       # zero read-out: both are the core
    for net in (h4, h2):
        with torch.no_grad():
            net.scale_encoder.scale_w.add_(0.1)
    assert not same_bits(run(h4, tb), run(h2, tb))
    assert {"scale_encoder_dropout", "scale_encoder_drop_path"} <= set(update.NET_TRAINING_ONLY_KEYS)
    assert {"scale_encoder_heads", "scale_encoder_ff_mult", "scale_encoder_ff_dim", "scale_encoder_latents",
            "scale_encoder_kernel", "scale_encoder_pool_scales", "scale_encoder_shape_bound", "rel_hidden", "rel_layers",
            "rel_bound"} <= set(update.GROW_NET_KEYS)


# =================================================================================================== L37 dropout
def test_scale_dropout_adds_no_tensor_and_acts_in_training_only():
    base, drop = ncfg_of(), ncfg_of("net.scale_dropout=0.3")
    a, b = build(base), build(drop)
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)     # the same tensors, the same start
    assert "scale_dropout" in update.NET_TRAINING_ONLY_KEYS and not [m for m in b.modules() if isinstance(m, torch.nn.Dropout)]
    tb = random_batch(base, 40, 16, 3, seed=1)
    b.train()
    assert bool((b(tb)["scale_mult"] == 1.0).all())                                # zero read-out: nothing to drop yet
    randomise(a, 4), randomise(b, 4)
    ref = run(a, tb)
    assert same_bits(ref, run(b, tb))                                              # inference: the network without the key
    a.train(), b.train()
    torch.manual_seed(0)
    assert same_bits(ref, run(a, tb))                                              # no other block draws anything
    one = run(b, tb)
    two = run(b, tb)
    assert not same_bits(ref, one) and not same_bits(one, two)
    assert all(bool(torch.isfinite(one[k]).all()) for k in OUT)
    torch.manual_seed(0)
    again = run(b, tb)
    torch.manual_seed(0)
    assert same_bits(again, run(b, tb))                                            # the draws follow the global seed
    # with the block-wise evaluation the dropout acts the same way (training only)
    both = build(ncfg_of("net.scale_dropout=0.3", "net.scale_hidden_splits=[16]"))
    randomise(both, 4)
    split_ref = run(build_like(both, "net.scale_hidden_splits=[16]"), tb)
    assert same_bits(split_ref, run(both, tb))
    both.train()
    assert not same_bits(split_ref, run(both, tb))


def build_like(net: Net, *extra) -> Net:
    """A network of ``ncfg_of(*extra)`` holding ``net``'s tensors, in inference mode."""
    twin = build(ncfg_of(*extra))
    twin.load_state_dict(net.state_dict())
    return twin.eval()


# =================================================================================================== L37 widening
SHAPES = [(1, 1), (2, 3), (7, 5), (31, 3), (64, 3), (65, 7), (256, 3), (1000, 4)]


def grow(parent: Net, *extra, seed: int = 9):
    """``update.grown_tensors``: a fresh network of ``ncfg_of(*extra)`` started from ``parent`` (update.grow's own rule)."""
    child = build(ncfg_of(*extra), seed=seed)
    tensors, info = update.grown_tensors(child, {k: v.detach().cpu().numpy() for k, v in parent.state_dict().items()})
    child.load_state_dict({k: torch.from_numpy(v) for k, v in tensors.items()})
    return child.eval(), info


@pytest.mark.parametrize("wide, layers", [(48, 2), (1024, 2), (1024, 3), (3200, 2), (1024, 1)])
def test_a_widened_mlp_is_bit_equal_to_its_parent_at_every_batch_shape(dev, wide, layers):
    depth = f"net.scale_layers={layers}"
    parent = randomise(build(ncfg_of(depth), seed=5), 6)
    child, info = grow(parent, depth, f"net.scale_hidden={wide}", "net.scale_hidden_splits=[32]")
    names = [f"scale_branch.mlp.{2 * i}.{t}" for i in range(layers) for t in ("weight", "bias")] + ["scale_branch.out.weight"]
    assert sorted(info["widened"]) == sorted(names) and info["new_tensors"] == [] and info["padded_rows"] == {}
    assert info["widened"]["scale_branch.out.weight"] == [[1, 32], [1, wide]]
    sd, ps = child.state_dict(), parent.state_dict()
    for k in names:                                        # the parent is the leading block; its units read no new unit
        lead = tuple(slice(0, n) for n in ps[k].shape)
        assert torch.equal(sd[k][lead], ps[k]), k
    assert not sd["scale_branch.out.weight"][:, 32:].any()                         # the new units: zero outgoing weight ...
    assert bool(sd["scale_branch.mlp.0.weight"][32:].abs().sum() > 0)              # ... and their own fresh input weights
    if layers > 1:
        w2 = sd["scale_branch.mlp.2.weight"]
        assert not w2[:32, 32:].any() and bool(w2[32:, :32].abs().sum() > 0) and bool(w2[32:, 32:].abs().sum() > 0)
    assert all(torch.equal(sd[k], ps[k]) for k in ps if k not in names)
    parent.to(dev), child.to(dev)
    for rows, q in SHAPES:
        tb = random_batch(parent.cfg, rows, 8, q, seed=rows, device=dev)
        assert same_bits(run(parent, tb), run(child, tb)), (rows, q)
    # the new units are not dead: with a non-zero output weight they change the function and receive gradient
    with torch.no_grad():
        child.scale_branch.out.weight[:, 32:].add_(0.01)
    tb = random_batch(parent.cfg, 64, 8, 3, seed=1, device=dev)
    assert not same_bits(run(parent, tb), run(child, tb))
    child.train()
    child(tb)["scale_mult"].sum().backward()
    for k, p in child.scale_branch.named_parameters():
        if k.startswith(("mlp.", "out.")):
            assert bool(p.grad.abs().sum() > 0), k
    assert bool(child.scale_branch.mlp[0].weight.grad[32:].abs().sum() > 0)


def test_blockwise_evaluation_is_the_same_function_and_widening_twice_keeps_the_blocks(dev):
    # the same tensors evaluated as one product or block-wise: the same function (not necessarily the same last bit)
    wide = randomise(build(ncfg_of("net.scale_hidden=96"), seed=3), 8).to(dev)
    tb = random_batch(wide.cfg, 200, 8, 3, seed=2, device=dev)
    whole = run(wide, tb)
    for splits in ("[32]", "[32, 64]", "[1, 95]"):
        blocks = run(build_like(wide, "net.scale_hidden=96", f"net.scale_hidden_splits={splits}").to(dev), tb)
        assert all(torch.allclose(whole[k], blocks[k], rtol=1e-5, atol=1e-6) for k in OUT), splits
    # 32 -> 64 with [32], trained on, -> 96 with [32, 64]: bit-equal to the 64-wide network at every shape
    first, _ = grow(randomise(build(ncfg_of(), seed=5), 6), "net.scale_hidden=64", "net.scale_hidden_splits=[32]")
    randomise(first, 12)
    second, info = grow(first, "net.scale_hidden=96", "net.scale_hidden_splits=[32, 64]")
    assert info["widened"]["scale_branch.mlp.2.weight"] == [[64, 64], [96, 96]]
    first.to(dev), second.to(dev)
    for rows, q in SHAPES:
        tb = random_batch(first.cfg, rows, 8, q, seed=rows, device=dev)
        assert same_bits(run(first, tb), run(second, tb)), (rows, q)


def test_widening_is_refused_without_its_declaration():
    parent = randomise(build(ncfg_of(), seed=5), 6)
    for extra in (["net.scale_hidden=64"],                                         # a wider layer, undeclared
                  ["net.scale_hidden=64", "net.scale_hidden_splits=[16]"],         # declared at another width
                  ["net.scale_hidden=64", "net.scale_hidden_splits=[16, 48]"]):
        with pytest.raises(update.UpdateError, match="does not fit the child's"):
            grow(parent, *extra)
    with pytest.raises(update.UpdateError, match="does not fit the child's"):      # a narrower layer is never a growth
        grow(randomise(build(ncfg_of("net.scale_hidden=64"), seed=5), 6), "net.scale_hidden_splits=[16]")
    assert update.GROW_WIDEN_KEYS == ("scale_hidden", "scale_hidden_splits")
    assert not (set(update.GROW_WIDEN_KEYS) & set(update.GROW_NET_KEYS))           # admitted only with the declaration
    # a DEEPER MLP is no growth (a new layer between the parent's is not a zero-output block): the key is not admitted
    assert "scale_layers" not in update.GROW_NET_KEYS + update.GROW_WIDEN_KEYS


# =================================================================================================== wide MLP health
@pytest.mark.parametrize("width", [32, 1024, 3200])
def test_the_scale_mlp_is_healthy_at_every_width(width):
    ncfg = ncfg_of(f"net.scale_hidden={width}")
    net = build(ncfg).eval()
    tb = random_batch(ncfg, 512, 8, 3, seed=3)
    out = run(net, tb)
    assert bool((out["scale_mult"] == 1.0).all()) and all(bool(torch.isfinite(out[k]).all()) for k in OUT)
    assert not net.scale_branch.out.weight.any() and not net.scale_branch.out.bias.any()
    assert not trainer.scale_saturated(net, out).any()
    # hidden activations: the default initialisation keeps their size independent of the width (measured on this
    # synthetic batch: layer 1 about 0.2, layer 2 about 0.07 at 32 / 1024 / 3200) -- neither vanishing nor growing
    acts = []
    hooks = [m.register_forward_hook(lambda _m, _i, o: acts.append(float(o.std()))) for m in net.scale_branch.mlp
             if isinstance(m, torch.nn.SiLU)]
    run(net, tb)
    for h in hooks:
        h.remove()
    assert len(acts) == 2 and 0.1 < acts[0] < 0.4 and 0.03 < acts[1] < 0.16, (width, acts)
    # a float64 copy (the relational stage runs in float64 next to the float32 base) agrees with the float32 network
    randomise(net, 2, scale=0.02)
    out = run(net, tb)
    out64 = run(copy.deepcopy(net).double(), {k: (v.double() if v.is_floating_point() else v) for k, v in tb.items()})
    assert all(out64[k].dtype == torch.float64 for k in OUT)
    assert all(torch.allclose(out[k].double(), out64[k], rtol=1e-4, atol=1e-5) for k in OUT)
    # the clamp report sees a saturated cell: push the output layer until f_sigma leaves +-net.sigma_term_clip
    with torch.no_grad():
        net.scale_branch.out.bias.fill_(2.0 * ncfg.sigma_term_clip)
    sat = trainer.scale_saturated(net, run(net, tb))
    assert sat.shape == (512, 3) and sat.mean() > 0.9
    rep = trainer.saturation_report({"scale_clamped": {(0, 1): int(sat.sum())}, "counts": {(0, 1): int(sat.size)}},
                                    ncfg.sigma_term_clip)
    assert rep["clamped"] == int(sat.sum()) and rep["fraction"] == sat.mean() and rep["clip"] == ncfg.sigma_term_clip
