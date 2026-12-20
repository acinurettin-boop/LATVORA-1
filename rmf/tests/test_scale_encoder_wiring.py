"""The scale encoder wired into the model (``net.scale_encoder``; the module itself: ``test_scale_encoder.py``).  CPU, synthetic data, tiny networks.

Under test: the keys are off by default and hash-neutral; the refusals (family other than D, the shape output without the
pooled head, a TCN that does not cover the window); a network with the encoder starts BIT-EQUAL to the network without it
for every kind, with and without the shape output, in every mode and for both heads -- every other block keeps its initial
values and the global random stream is untouched; the encoder is built from the run seed alone; its term enters
``f_sigma`` before the clamp, bounded, and the shape output enters the pooled head; reduced batch == full batch; a parent
model without the block loads into a network with it (and with the relational term) and gives the parent's outputs; a tiny
CPU training with ``net.scale_encoder="summary"`` trains, saves, reloads and predicts.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch

from conftest import DAY_S, small_overrides
from rmf import config as C
from rmf import trainer
from rmf.api import Query, predict
from rmf.artifact import load_artifact
from rmf.calibration import ProtocolWeights
from rmf.config import ConfigError, config_hash, load_config
from rmf.evaluate import load_member
from rmf.ids import MetaTable
from rmf.models.net import SELF_NEED, Net, NetConfig, batch_need, load_parent_tensors
from rmf.models.scale_encoder import KINDS, ScaleEncoder
from rmf.sampler import anchors, build_batch
from rmf.store import Store
from rmf.synthetic import T0_NS, make_synthetic_bars

OUT = ("logits", "mu", "sigma", "scale_mult")
D_Q, H_Q = np.array([0, 1, 0]), np.array([1, 1, 5])
POOLED = ["net.family=D", "net.head_shape=pooled", "net.loc_mode=structured", "net.head_scale=unit", "net.drift_mode=zero",
          "net.scale_skip=termstruct_q", "net.shape_state=true"]
CONDITIONAL = ["net.family=D", "net.d_model=16", "net.heads=2", "net.layers=1", "net.r_latent=4", "net.k_attend=3"]
ENC_KEYS = {"net.scale_encoder": ("none", "tcn"), "net.scale_encoder_width": (32, 8), "net.scale_encoder_depth": (1, 2),
            "net.scale_encoder_bound": (0.5, 0.25), "net.scale_encoder_shape": (False, True),
            "net.scale_encoder_dropout": (0.0, 0.2)}
LOOKBACK = 16


def cfg_of(*extra):
    # this file names every network itself (POOLED / CONDITIONAL on top of defaults.json): the defaults' base
    return load_config(overrides=small_overrides(net="defaults") + list(extra))


def enc(kind: str, *extra) -> list:
    return [f"net.scale_encoder={kind}", "net.scale_encoder_width=8", *extra]


def ncfg_of(cfg, prepared) -> NetConfig:
    return trainer.net_config_from(cfg["net"], prepared.meta, n_features=prepared.n_features, n_q=prepared.n_q)


def randomise(net: Net, seed: int, scale: float = 0.05, skip: tuple = ("scale_encoder.", "xs.")) -> Net:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if not name.startswith(skip):
                p.add_(scale * torch.randn(p.shape, generator=g))
    return net.eval()


def run(net: Net, batch) -> dict:
    with torch.no_grad():
        return net(trainer.batch_to_torch(batch, torch.device("cpu")))


def same_bits(a: dict, b: dict) -> bool:
    return all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
               and a[k].detach().numpy().tobytes() == b[k].detach().numpy().tobytes() for k in OUT)


@pytest.fixture(scope="module")
def world(make_world):
    return make_world("leadlag", 6, 400, DAY_S, 3, cfg=cfg_of(*POOLED))


@pytest.fixture(scope="module")
def items(world):
    it = anchors(world.prepared, world.panel, T0_NS, T0_NS + 10 ** 6 * int(DAY_S * 1e9))
    return it[300:428]


def batch_of(world, items, need=None):
    return build_batch(world.prepared, items, world.panel, D_Q, H_Q, world.dcfg, exit_before_ns=None, with_labels=False,
                       need=need)


# =================================================================================================== keys
def test_keys_are_off_by_default_hash_neutral_and_refused_where_they_cannot_act():
    cfg = cfg_of()
    for path, (default, other) in ENC_KEYS.items():
        assert C._get_path(cfg, path) == default == C.HASH_NEUTRAL_DEFAULTS[path]
    stripped = copy.deepcopy(cfg)
    for path in ENC_KEYS:
        C._del_path(stripped, path)
    assert config_hash(stripped) == config_hash(cfg)
    for path, (_, other) in ENC_KEYS.items():
        c = copy.deepcopy(cfg)
        C._set_path(c, path, other)
        assert config_hash(c) != config_hash(cfg), path
    ncfg = NetConfig.from_dict({**cfg_of(*POOLED)["net"], "cat_vocab_sizes": [2] * 5, "n_features": 9, "n_q": 5})
    assert not ({p.split(".")[1] for p in ENC_KEYS} & set(ncfg.to_dict()))
    on = NetConfig.from_dict({**cfg_of(*POOLED, *enc("gru", "net.scale_encoder_shape=true"))["net"],
                              "cat_vocab_sizes": [2] * 5, "n_features": 9, "n_q": 5})
    assert {k: on.to_dict()[k] for k in ("scale_encoder", "scale_encoder_width", "scale_encoder_shape")} == {
        "scale_encoder": "gru", "scale_encoder_width": 8, "scale_encoder_shape": True}
    assert NetConfig.from_dict(on.to_dict()) == on
    for bad in (["net.scale_encoder=summary"],                                       # family B: no scale branch
                POOLED + ["net.scale_encoder_shape=true"],                           # the shape output of no encoder
                POOLED + ["net.scale_encoder=lstm"], POOLED + enc("summary") + ["net.scale_encoder_width=1"],
                POOLED + enc("summary") + ["net.scale_encoder_depth=0"], POOLED + enc("summary") + ["net.scale_encoder_bound=-1"],
                POOLED + enc("summary") + ["net.scale_encoder_dropout=1.0"]):
        with pytest.raises(ConfigError):
            load_config(overrides=small_overrides(net="defaults") + bad)
    # the conditional head now takes the encoder shape term too (shape_add); no pooled-head requirement.
    ok = load_config(overrides=small_overrides(net="defaults") + ["net.family=D", "net.scale_encoder=summary",
                                                                  "net.scale_encoder_shape=true"])
    assert ok["net"]["scale_encoder_shape"] is True
    d = {**cfg_of(*POOLED, *enc("summary"))["net"], "cat_vocab_sizes": [2] * 5, "n_features": 9, "n_q": 5}
    for over in ({"family": "B", "head_shape": "conditional", "loc_mode": "free", "head_scale": "free", "drift_mode": "free",
                  "scale_skip": "none", "shape_state": False}, {"scale_encoder": "transformer", "scale_encoder_width": 6},
                 {"scale_encoder_bound": -0.1}, {"scale_encoder": "nope"}):
        with pytest.raises(ValueError, match="NetConfig"):
            NetConfig.from_dict({**d, **over})


# =================================================================================================== zero initialisation
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", [False, True])
def test_a_network_with_the_encoder_starts_bit_equal_to_the_network_without_it(world, items, kind, shape):
    p = world.prepared
    extra = enc(kind, "net.scale_encoder_shape=true") if shape else enc(kind)
    full = batch_of(world, items)
    for mode in ("self", "relational", "pooled"):
        c0 = ncfg_of(cfg_of(*POOLED, f"net.mode={mode}"), p)
        c1 = ncfg_of(cfg_of(*POOLED, *extra, f"net.mode={mode}"), p)
        torch.manual_seed(5)
        n0 = Net(c0, lookback=LOOKBACK)
        st0 = torch.get_rng_state()
        torch.manual_seed(5)
        n1 = Net(c1, lookback=LOOKBACK)
        assert torch.equal(torch.get_rng_state(), st0)                               # the global stream is not consumed
        sd0, sd1 = n0.state_dict(), n1.state_dict()
        new = sorted(set(sd1) - set(sd0))
        assert new and all(k.startswith("scale_encoder.") for k in new) and set(sd0) <= set(sd1)
        assert all(torch.equal(sd0[k], sd1[k]) for k in sd0)                         # every other block: the same start
        assert list(n1.block_param_counts())[-1] == "scale_encoder"
        assert n1.n_params() - n0.n_params() == ScaleEncoder.param_count(
            p.n_features, p.n_q, kind=kind, width=8, depth=1, dilations=c1.tcn_dilations,
            shape_dim=3 * c1.mixture_k if shape else 0)
        assert not sd1["scale_encoder.scale_w"].any() and (("scale_encoder.shape_w" in sd1) == shape)
        assert same_bits(run(n1.eval(), full), run(n0.eval(), full))                 # at the initial values
        randomise(n0, 9)                                                             # ... and with non-trivial base tensors
        assert load_parent_tensors(n1, n0.state_dict()) == new
        o0, o1 = run(n0, full), run(n1, full)
        assert same_bits(o1, o0), (kind, shape, mode)
        assert n1.batch_need() == n0.batch_need()                                    # the encoder reads the target only
        assert same_bits(run(n1, batch_of(world, items, need=n1.batch_need())), o0)   # reduced batch == full batch


def test_bit_equality_with_the_conditional_head_and_with_the_relational_term(world, items):
    p = world.prepared
    full = batch_of(world, items)
    for mode in ("self", "relational"):
        c0 = ncfg_of(cfg_of(*CONDITIONAL, f"net.mode={mode}"), p)
        c1 = ncfg_of(cfg_of(*CONDITIONAL, *enc("summary"), f"net.mode={mode}"), p)
        torch.manual_seed(1)
        n0 = Net(c0, lookback=LOOKBACK)
        torch.manual_seed(1)
        n1 = Net(c1, lookback=LOOKBACK)
        assert all(torch.equal(v, n1.state_dict()[k]) for k, v in n0.state_dict().items())
        assert same_bits(run(n1.eval(), full), run(n0.eval(), full))
    # build order: the scale encoder after every earlier block, the relational term last
    both = ncfg_of(cfg_of(*POOLED, *enc("tcn"), "net.rel=xs", "data.xs_stats=true", "feature.extra_scale_features=true",
                          "feature.calendar_har=true", "net.mode=relational"), _wide(p))
    assert list(Net(both, lookback=LOOKBACK).block_param_counts())[-2:] == ["scale_encoder", "xs"]


def _wide(p):
    class P:
        meta = p.meta
        n_features, n_q = 12, 8
    return P


# =================================================================================================== the term
def test_the_term_is_bounded_enters_before_the_clamp_and_the_shape_output_enters_the_head(world, items):
    p = world.prepared
    full = batch_of(world, items)
    base = randomise(Net(ncfg_of(cfg_of(*POOLED, "net.mode=self"), p), lookback=LOOKBACK), 2, scale=0.02)
    o0 = run(base, full)
    for bound in (0.2, 0.0):
        net = Net(ncfg_of(cfg_of(*POOLED, *enc("summary", f"net.scale_encoder_bound={bound}"), "net.mode=self"), p),
                  lookback=LOOKBACK)
        load_parent_tensors(net, base.state_dict())
        assert net.scale_encoder.out_bound == (bound if bound > 0 else math.inf)
        with torch.no_grad():
            net.scale_encoder.scale_w.copy_(3.0 * torch.randn(net.scale_encoder.scale_w.shape,
                                                              generator=torch.Generator().manual_seed(4)))
        o1 = run(net.eval(), full)
        for k in ("logits", "mu", "sigma"):                                          # the term is a term of the scale path
            assert torch.equal(o1[k], o0[k])
        diff = (torch.log(o1["scale_mult"].double()) - torch.log(o0["scale_mult"].double())).abs()
        assert diff.max() > 0.05
        clip = float(net.scale_branch.clip)
        assert torch.log(o1["scale_mult"]).abs().max() <= clip + 1e-6                # clamped AFTER the term was added
        if bound > 0:
            assert diff.max() <= bound + 1e-5                                        # |term| < bound
        else:
            assert diff.max() > 0.5                                                  # unbounded: larger than the default bound
        assert same_bits(run(net, batch_of(world, items, need=SELF_NEED)), o1)        # reduced == full, encoder live
        assert batch_need(net.cfg) == SELF_NEED
    # the shape output: zero -> the head is untouched; non-zero -> the mixture shape moves, the scale path does not
    net = Net(ncfg_of(cfg_of(*POOLED, *enc("gru", "net.scale_encoder_shape=true"), "net.mode=self"), p), lookback=LOOKBACK)
    load_parent_tensors(net, base.state_dict())
    assert net.scale_encoder.shape_dim == 3 * net.cfg.mixture_k and same_bits(run(net.eval(), full), o0)
    with torch.no_grad():
        net.scale_encoder.shape_w.copy_(0.5 * torch.randn(net.scale_encoder.shape_w.shape,
                                                          generator=torch.Generator().manual_seed(6)))
    o2 = run(net, full)
    assert not torch.equal(o2["logits"], o0["logits"]) and not torch.equal(o2["sigma"], o0["sigma"])
    assert torch.equal(o2["scale_mult"], o0["scale_mult"])
    w = torch.softmax(o2["logits"].double(), -1)
    mean = (w * o2["mu"].double()).sum(-1)
    var = (w * (o2["sigma"].double() ** 2 + o2["mu"].double() ** 2)).sum(-1) - mean ** 2
    assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-5) and torch.allclose(var, torch.ones_like(var), atol=1e-4)


def test_the_encoder_is_built_from_the_run_seed_alone(world):
    p = world.prepared
    c = ncfg_of(cfg_of(*POOLED, *enc("transformer"), "net.mode=self"), p)

    def enc_state(net):
        return {k: v for k, v in net.state_dict().items() if k.startswith("scale_encoder.")}

    def other_state(net):
        return {k: v for k, v in net.state_dict().items() if not k.startswith("scale_encoder.")}

    def equal(a, b):
        return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)

    torch.manual_seed(11)                                                            # what a trainer does with train.seed
    a = Net(c, lookback=LOOKBACK)
    assert torch.initial_seed() == 11
    torch.manual_seed(11)
    b = Net(c, lookback=LOOKBACK)
    assert equal(a.state_dict(), b.state_dict())
    torch.manual_seed(23)
    by_arg = Net(c, lookback=LOOKBACK, seed=11)                                      # the argument wins over the global seed
    assert equal(enc_state(by_arg), enc_state(a))
    other = Net(c, lookback=LOOKBACK)                                                # global seed 23
    assert not equal(enc_state(other), enc_state(a))
    assert any(v.abs().sum() > 0 for k, v in enc_state(a).items() if k not in ("scale_encoder.scale_w",))
    # no other block depends on the encoder's seed
    torch.manual_seed(3)
    x = Net(c, lookback=LOOKBACK, seed=1)
    torch.manual_seed(3)
    y = Net(c, lookback=LOOKBACK, seed=2)
    assert equal(other_state(x), other_state(y)) and not equal(enc_state(x), enc_state(y))


def test_a_tcn_encoder_must_cover_the_window(world):
    p = world.prepared
    c = ncfg_of(cfg_of(*POOLED, *enc("tcn"), "net.mode=self"), p)
    rf = 1 + 2 * sum(c.tcn_dilations)                                                # kernel 3, one block
    assert Net(c, lookback=rf).scale_encoder.receptive_field == rf
    with pytest.raises(ValueError, match="receptive field"):
        Net(c, lookback=rf + 1)
    assert Net(c.replace(scale_encoder_depth=2), lookback=rf + 1).scale_encoder.covers(2 * rf - 1)
    assert Net(c).scale_encoder is not None                                          # no window given (artifact load paths
    for kind in ("summary", "gru", "transformer"):                                   # pass the trained lookback)
        assert Net(c.replace(scale_encoder=kind), lookback=5000).scale_encoder.covers(5000)


def test_a_parent_without_the_blocks_loads_into_a_network_with_them(world, items):
    p = world.prepared
    full = batch_of(world, items)
    parent = randomise(Net(ncfg_of(cfg_of(*POOLED, "net.mode=self"), p), lookback=LOOKBACK), 7)
    child = Net(ncfg_of(cfg_of(*POOLED, *enc("summary", "net.scale_encoder_shape=true"), "net.mode=self"), p),
                lookback=LOOKBACK)
    new = load_parent_tensors(child, {k: v.numpy() for k, v in parent.state_dict().items()})
    assert new == sorted(k for k in child.state_dict() if k.startswith("scale_encoder."))
    assert same_bits(run(child.eval(), full), run(parent, full))
    with pytest.raises(trainer.TrainingError):                                       # the strict loader refuses the new names
        trainer.load_init_tensors(child, parent.state_dict())
    with pytest.raises(ValueError, match="only the blocks"):
        load_parent_tensors(child, {k: v for k, v in parent.state_dict().items() if k != "head.shape_lin.bias"})


# =================================================================================================== training
def test_a_tiny_training_with_the_summary_encoder_trains_saves_reloads_and_predicts(tmp_path):
    panel = "P-ENC"
    weights = ProtocolWeights({(panel, 1, 1): 1.0, (panel, 0, 1): 1.0, (panel, 1, 3): 1.0})
    bars, inst = make_synthetic_bars("leadlag", 4, 360, DAY_S, 1)
    store = Store.build(bars, MetaTable.from_dict(inst), name="syn")

    def cfg(**net):
        exp = {
            "schema_version": "rmf-config/v1",
            "data": {"lookback": 16, "context_lookback": 16, "pair_window": 32, "min_observed": 8, "horizon_max": 5,
                     "eval_dh": [[1, 1], [1, 3], [0, 1]], "batch": 32, "horizons_per_step": 2, "delays": [0, 1],
                     "placebo": {"shift_min_bars": 5, "shift_max_bars": 40}},
            "net": {"family": "D", "mode": "self", "head_shape": "pooled", "loc_mode": "structured", "head_scale": "unit",
                    "drift_mode": "zero", "scale_skip": "termstruct_q", "shape_state": True, "mixture_k": 3, **net},
            "train": {"max_epochs": 2, "patience": 5, "warmup_steps": 5, "seed": 11, "deterministic": True, "lr": 0.003},
            "artifact": {"schema": "v2"},
            "label": {"span_slack_seconds": 0.0},
            "device": {"name": "cpu"},
            "panels": [{"name": panel, "path": "syn-store", "bar_seconds": 86400.0}],
            "split": {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-08-01T00:00:00+00:00",
                      "validation_start": "2015-08-01T00:00:00+00:00", "validation_end": "2015-10-01T00:00:00+00:00"},
        }
        return load_config(exp, command="train")

    on = dict(scale_encoder="summary", scale_encoder_width=8, scale_encoder_shape=True)
    rep = trainer.train(cfg(**on), tmp_path / "enc", device="cpu", weights=weights, store=store)
    base = trainer.train(cfg(), tmp_path / "base", device="cpu", weights=weights, store=store)
    assert rep["model_id"] != base["model_id"] and math.isfinite(rep["selection"]["raw_score"])
    art = load_artifact(tmp_path / "enc" / "model.rmf")
    enc_names = sorted(k for k in art.tensors if k.startswith("scale_encoder."))
    assert "scale_encoder.scale_w" in enc_names and "scale_encoder.shape_w" in enc_names
    assert art.tensors["scale_encoder.scale_w"].any() and art.tensors["scale_encoder.shape_w"].any()   # it was trained
    assert set(art.tensors) - set(enc_names) == set(load_artifact(tmp_path / "base" / "model.rmf").tensors)
    net_cfg = art.configs["net"]
    assert net_cfg["scale_encoder"] == "summary" and net_cfg["scale_encoder_width"] == 8 and net_cfg["scale_encoder_shape"] is True
    assert rep["n_params"] - base["n_params"] == ScaleEncoder.param_count(9, 5, kind="summary", width=8, shape_dim=9)
    # the same config trains to the same model (the encoder is built from train.seed); another seed does not
    again = trainer.train(cfg(**on), tmp_path / "enc2", device="cpu", weights=weights, store=store)
    assert again["model_id"] == rep["model_id"]
    # reload: the member's network holds the artifact's tensors, and predicts
    m = load_member(tmp_path / "enc" / "model.rmf", torch.device("cpu"))
    assert m.net.scale_encoder is not None and m.net.scale_encoder.kind == "summary"
    assert all(np.array_equal(v.numpy(), art.tensors[k]) for k, v in m.net.state_dict().items())
    sids = sorted(store.streams)[:2]
    asof = max(store.asof_latest(s) for s in sids)
    asof = int(min(asof, C.iso_to_ns("2015-09-20T00:00:00+00:00")))
    preds = predict(tmp_path / "enc" / "model.rmf", store, sids, None, asof=asof, queries=[Query(1, 1), Query(0, 1)],
                    device="cpu", limits={"max_age_bars": 10.0, "max_store_age_bars": 10.0})
    assert [x.status for x in preds] == ["OK"] * 4
    assert all(np.isfinite(x.forecast.loc).all() and (np.array(x.forecast.scale) > 0).all() for x in preds)
    ref = predict(tmp_path / "base" / "model.rmf", store, sids, None, asof=asof, queries=[Query(1, 1), Query(0, 1)],
                  device="cpu", limits={"max_age_bars": 10.0, "max_store_age_bars": 10.0})
    assert [x.forecast.scale for x in preds] != [x.forecast.scale for x in ref]


def test_scale_encoder_loc_dir_feats_and_v2_preset_training(tmp_path):
    from rmf import profiles as P

    panel = "P-V2"
    weights = ProtocolWeights({(panel, 1, 1): 1.0, (panel, 0, 1): 1.0})
    bars, inst = make_synthetic_bars("leadlag", 4, 360, DAY_S, 1)
    store = Store.build(bars, MetaTable.from_dict(inst), name="synv2")
    split = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-08-01T00:00:00+00:00",
             "validation_start": "2015-08-01T00:00:00+00:00", "validation_end": "2015-10-01T00:00:00+00:00"}
    rel_over = P.preset_overrides("v2", "REL", DAY_S)
    assert rel_over["net.scale_encoder_loc"] is True and rel_over["net.scale_encoder_dir_feats"] is True
    assert rel_over["net.rel_loc"] is True and "ret" in rel_over["net.rel_stats"]

    self_over = P.preset_overrides("v2", "SELF", DAY_S)
    extra = {**self_over, "data.lookback": 16, "data.context_lookback": 16, "data.pair_window": 32,
             "data.min_observed": 8, "data.horizon_max": 3, "data.eval_dh": [[0, 1], [1, 1]],
             "data.batch": 32, "label.span_slack_seconds": 0.0, "train.max_epochs": 2, "train.warmup_steps": 5,
             "train.deterministic": True}
    cfg_v2 = P.profile_config("SELF", DAY_S, panels=[{"name": panel, "path": "synv2", "bar_seconds": DAY_S}],
                              split=split, external=True, extra=extra)
    rep = trainer.train(cfg_v2, tmp_path / "v2", device="cpu", weights=weights, store=store)
    assert math.isfinite(rep["selection"]["raw_score"])
    art = load_artifact(tmp_path / "v2" / "model.rmf")
    assert "scale_encoder.loc_w" in art.tensors and "scale_encoder.loc_dir_w" in art.tensors
    assert art.tensors["scale_encoder.loc_w"].any() or art.tensors["scale_encoder.loc_dir_w"].any()
