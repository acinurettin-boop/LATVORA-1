"""The relational block wired into the model, trainer-free: ``sampler.build_batch`` builds ``xs_stat`` / ``xs_n`` (``data.xs_stats``), ``Net`` adds the per-market term to
``f_sigma`` before the clamp (``net.rel="xs"``) and ``net.context_pool="none"`` zeroes the scale MLP's context inputs.

Synthetic multi-market daily world of ``test_xs_stats`` (three calendars with different close times, missing bars, a late
publisher, an economic alias pair, a calendar change, a one-member market, an hourly stream).  CPU, tiny networks.

Under test: every new key is off by default and hash-neutral (golden config hash AND golden model id of ``test_records``);
the batch keys (default off = the earlier batch, bit for bit and draw for draw; on = ``xs_batch`` exactly; reduced batches;
peer dropout = the batch's own augmentation mask; shifted peer cutoffs under placebo; the growing cached table); permutation
invariance and variable N of the context through the network; EXACT degradation REL -> SELF (no context, too few peers,
UNKNOWN market, zero loading; the ``-0.0`` case); zero-initialisation equality in every mode / head combination;
``batch_need`` and reduced == full batch; causality; group codes follow the category VALUES of a re-bound vocabulary;
``load_parent_tensors``; the refusals.
"""
from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest
import torch

from conftest import DAY_S, small_overrides
from rmf import config as C
from rmf import sampler, trainer
from rmf.artifact import load_artifact
from rmf.config import ConfigError, config_hash, load_config
from rmf.controls import TrainControls
from rmf.ids import CATEGORY_FIELDS, MetaTable
from rmf.models.fourier import termstruct_basis
from rmf.models.net import (CROSS_ONLY_NEED, POOLED_HEAD_NEED, SELF_NEED, XS_NEED, Net, NetConfig, batch_need,
                            load_parent_tensors)
from rmf.models.scale_branch import add_external_terms
from rmf.sampler import XS_DATA_FIELDS, DataConfig, anchors, build_batch, data_config_dict, xs_rows
from rmf.store import Store
from rmf.synthetic import T0_NS, make_synthetic_bars
from rmf.xs import XS_KEYS, XS_STATS, XS_OPTIONAL_STATS, XsTable, xs_batch, xs_reference
from test_records import GOLDEN_CREATED_AT, GOLDEN_PILOT, GOLDEN_TRAIN_CONFIG_HASH, golden_cfg
from test_records import WEIGHTS as GOLDEN_WEIGHTS
from test_xs_stats import DAY_NS, FEATURE_ON, N_DAYS, _world, assert_bits, item_at, sid

MIN_PEERS = 2
CAL = CATEGORY_FIELDS.index("calendar_id")
OUT = ("logits", "mu", "sigma", "scale_mult")
D_Q, H_Q = np.array([0, 1, 0]), np.array([1, 1, 5])
POOLED = ["net.family=D", "net.head_shape=pooled", "net.loc_mode=structured", "net.head_scale=unit", "net.drift_mode=zero",
          "net.scale_skip=termstruct_q", "net.shape_state=true"]
CONDITIONAL = ["net.family=D", "net.d_model=16", "net.heads=2", "net.layers=1", "net.r_latent=4", "net.k_attend=3"]
REL = ["net.rel=xs", "data.xs_stats=true", f"net.rel_min_peers={MIN_PEERS}"]
# every new key of this work (default, a non-default value): relational block / stage C / scale encoder
NEW_KEYS = {
    "data.xs_stats": (False, True), "net.rel": ("none", "xs"), "net.rel_stats": (["z2", "gk", "f9", "har1"], ["z2"]),
    "net.rel_group": ("calendar", None), "net.rel_min_peers": (10, 3), "net.rel_fresh_bars": (1.5, 2.5),
    "net.context_pool": ("state", "none"), "train.rel_stage": ("frozen_base", "joint"), "train.rel_l2": (0.001, 0.01),
    "train.rel_min_group_rows": (20000, 5), "net.scale_encoder": ("none", "summary"), "net.scale_encoder_width": (32, 8),
    "net.scale_encoder_depth": (1, 2), "net.scale_encoder_bound": (0.5, 0.0), "net.scale_encoder_shape": (False, True),
    "net.scale_encoder_dropout": (0.0, 0.1),
}


def cfg_of(*extra):
    # this file names every network itself (POOLED / CONDITIONAL / REL on top of defaults.json): the defaults' base
    return load_config(overrides=small_overrides(net="defaults") + FEATURE_ON + list(extra))


def ncfg_of(cfg, prepared) -> NetConfig:
    return trainer.net_config_from(cfg["net"], prepared.meta, n_features=prepared.n_features, n_q=prepared.n_q)


def randomise(net: Net, seed: int, scale: float = 0.05) -> Net:
    """A small perturbation of every parameter (the zero-initialised blocks become observable); ``xs.B`` is left alone."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if not name.startswith("xs."):
                p.add_(scale * torch.randn(p.shape, generator=g))
    return net.eval()


def set_loadings(net: Net, seed: int, scale: float = 0.05) -> Net:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        net.xs.B.copy_(scale * torch.randn(net.xs.B.shape, generator=g))
    return net


def tb(batch):
    return trainer.batch_to_torch(batch, torch.device("cpu"))


def run(net: Net, batch) -> dict:
    with torch.no_grad():
        return net(tb(batch))


def same_bits(a: dict, b: dict, rows=None) -> bool:
    """Bit equality of logits, mu, sigma and scale_mult (on ``rows`` when given)."""
    for k in OUT:
        x, y = a[k].detach().numpy(), b[k].detach().numpy()
        if rows is not None:
            x, y = x[rows], y[rows]
        if x.dtype != y.dtype or x.shape != y.shape or np.ascontiguousarray(x).tobytes() != np.ascontiguousarray(y).tobytes():
            return False
    return True


@pytest.fixture(scope="module")
def world():
    return _world()


@pytest.fixture(scope="module")
def items(world):
    it = anchors(world.prepared, world.panel, T0_NS, T0_NS + (N_DAYS + 5) * DAY_NS)
    assert len(it) > 1000
    return it[200:1000]


@pytest.fixture(scope="module")
def dcfg(world):
    """The world's data config with the xs keys on (the ``net.rel_*`` defaults but ``rel_min_peers``)."""
    d = DataConfig.from_config(cfg_of(*POOLED, *REL))
    assert d.xs_stats and d.xs_key == (XS_STATS, "calendar", MIN_PEERS, 1.5)
    return d


@pytest.fixture(scope="module")
def nets(world):
    """SELF parent (random tensors) and its REL child: the SAME tensors plus random loadings."""
    p = world.prepared
    net_self = randomise(Net(ncfg_of(cfg_of(*POOLED, "net.mode=self"), p), lookback=16), 1)
    net_rel = Net(ncfg_of(cfg_of(*POOLED, *REL, "net.context_pool=none", "net.mode=relational"), p), lookback=16)
    assert load_parent_tensors(net_rel, net_self.state_dict()) == ["xs.B"]
    set_loadings(net_rel, 2).eval()
    return net_self, net_rel


def batch_of(world, items, dcfg, panel=None, need=None, prepared=None, **kw):
    return build_batch(world.prepared if prepared is None else prepared, items, world.panel if panel is None else panel,
                       D_Q, H_Q, dcfg, exit_before_ns=None, with_labels=False, need=need, **kw)


# =================================================================================================== keys / hash neutrality
def test_new_keys_are_off_by_default_and_hash_neutral():
    assert C.REL_STATS == XS_STATS and C.REL_STATS_OPTIONAL == XS_OPTIONAL_STATS
    assert tuple(C.SCHEMA["net.rel_stats"].subset) == XS_STATS + XS_OPTIONAL_STATS
    from rmf.models.scale_encoder import SCALE_ENCODERS

    assert tuple(C.SCHEMA["net.scale_encoder"].enum) == SCALE_ENCODERS
    cfg = golden_cfg(GOLDEN_PILOT)
    for path, (default, _) in NEW_KEYS.items():
        assert C._get_path(cfg, path) == default == C.HASH_NEUTRAL_DEFAULTS[path]      # defaults.json holds the default
    assert config_hash(cfg) == GOLDEN_TRAIN_CONFIG_HASH
    stripped = copy.deepcopy(cfg)                                                    # a config written before the keys existed
    for path in NEW_KEYS:
        C._del_path(stripped, path)
    assert config_hash(stripped) == GOLDEN_TRAIN_CONFIG_HASH
    for path, (_, other) in NEW_KEYS.items():                                        # every non-default value enters the hash
        if other is None:
            continue
        c = copy.deepcopy(cfg)
        C._set_path(c, path, other)
        assert config_hash(c) != GOLDEN_TRAIN_CONFIG_HASH, path
    # the serialised forms an artifact holds: none of the keys at the defaults, all of them when on
    ncfg = NetConfig.from_dict({**cfg["net"], "cat_vocab_sizes": [2, 2, 2, 2, 2], "n_features": 9, "n_q": 5})
    new_net = {p.split(".")[1] for p in NEW_KEYS if p.startswith("net.")}
    assert not (new_net & set(ncfg.to_dict()))
    assert NetConfig.from_dict(ncfg.to_dict()) == ncfg
    d0 = DataConfig.from_config(cfg)
    assert not d0.xs_stats and d0.xs_key is None and not (set(XS_DATA_FIELDS) & set(data_config_dict(d0)))
    assert DataConfig(**data_config_dict(d0)) == d0
    on = cfg_of(*POOLED, *REL, 'net.rel_stats=["gk","z2"]', "net.rel_fresh_bars=2.5")
    d1 = DataConfig.from_config(on)
    dd = data_config_dict(d1)
    assert {k: dd[k] for k in XS_DATA_FIELDS} == {"xs_stats": True, "xs_stat_names": ["gk", "z2"], "xs_group": "calendar",
                                                 "xs_min_peers": MIN_PEERS, "xs_fresh_bars": 2.5}
    assert DataConfig(**dd) == d1                                                    # lists restore the tuples (artifact load)
    n1 = ncfg_of(on, _world_meta_only())
    assert {k: n1.to_dict()[k] for k in ("rel", "rel_stats", "rel_min_peers", "rel_fresh_bars")} == {
        "rel": "xs", "rel_stats": ["gk", "z2"], "rel_min_peers": MIN_PEERS, "rel_fresh_bars": 2.5}
    assert NetConfig.from_dict(n1.to_dict()) == n1


def _world_meta_only():
    class P:                                                                         # what net_config_from reads
        meta = MetaTable.from_records([{"instrument_id": "X", "economic_id": "X", "asset_class": "equity",
                                        "quote_currency": "USD", "venue": "V", "calendar_id": "c", "volume_kind": "base",
                                        "price_adjustment": "none", "effective_from_ns": 0}])
        n_features, n_q = 12, 8
    return P


def test_new_keys_at_their_defaults_keep_the_same_model_id_and_bytes(tmp_path):
    """The golden training of ``test_records`` with every new key EXPLICITLY at its default and with every new key absent:
    the same config hash, the same model id, an artifact that holds none of the keys."""
    bars, inst = make_synthetic_bars("leadlag", 4, 360, DAY_S, 1)
    store = Store.build(bars, MetaTable.from_dict(inst), name="syn")
    cfg = golden_cfg(GOLDEN_PILOT)
    stripped = copy.deepcopy(cfg)
    for path in NEW_KEYS:
        C._del_path(stripped, path)
    identities = []
    for name, c in (("explicit", cfg), ("absent", stripped)):
        rep = trainer.train(c, tmp_path / name, device="cpu", weights=GOLDEN_WEIGHTS, store=store,
                            controls=TrainControls(created_at=GOLDEN_CREATED_AT))
        assert rep["config_hash"] == GOLDEN_TRAIN_CONFIG_HASH
        path = tmp_path / name / "model.rmf"
        art = load_artifact(path)
        assert art.model_id == rep["model_id"]
        for sec in ("net", "data", "train"):
            leaked = {p.split(".")[1] for p in NEW_KEYS if p.startswith(sec + ".")} & set(art.configs[sec])
            assert not leaked, (sec, leaked)
        assert not (set(XS_DATA_FIELDS) & set(art.configs["data"]))
        identities.append((art.model_id, path.read_bytes()))
    assert identities[0] == identities[1]


def test_config_refusals():
    ok = cfg_of(*POOLED, *REL)
    assert ok["net"]["rel"] == "xs" and ok["data"]["xs_stats"] is True
    base = small_overrides(net="defaults")
    for bad in (
        POOLED + ["net.rel=xs"] + FEATURE_ON,                                        # no data.xs_stats
        ["net.family=B", "net.rel=xs", "data.xs_stats=true"] + FEATURE_ON,           # not a scale-branch family
        POOLED + REL + ["feature.calendar_har=true"],                                # gk without the extra scale features
        POOLED + REL + ["feature.extra_scale_features=true"],                        # har1 without the HAR state
        POOLED + REL + FEATURE_ON + ["feature.har_halflife_days=[2.0,7.0,30.0]"],    # har1 is the 1-day rung
        POOLED + REL + FEATURE_ON + ['net.rel_stats=["z2","z2"]'],
        POOLED + REL + FEATURE_ON + ['net.rel_stats=["nope"]'],
        POOLED + REL + FEATURE_ON + ["net.rel_stats=[]"],
        POOLED + REL + FEATURE_ON + ["net.rel_min_peers=0"],
        POOLED + REL + FEATURE_ON + ["net.rel_fresh_bars=0"],
        POOLED + FEATURE_ON + ["net.context_pool=sometimes"],
        POOLED + FEATURE_ON + ["net.rel=pairs"],
        POOLED + FEATURE_ON + ["train.rel_stage=later"],
        POOLED + FEATURE_ON + ["train.rel_l2=-1"],
    ):
        with pytest.raises(ConfigError):
            load_config(overrides=base + bad)
    # a statistic whose source is not prepared: only the ones asked for are checked
    assert load_config(overrides=base + POOLED + REL + ['net.rel_stats=["z2"]'])["net"]["rel_stats"] == ["z2"]
    # the pooled head without the scale MLP: the relational term IS a context path
    assert load_config(overrides=base + POOLED + REL + FEATURE_ON + ["net.scale_mlp=false", "net.mode=relational"])
    with pytest.raises(ConfigError, match="no context path"):
        load_config(overrides=base + POOLED + FEATURE_ON + ["net.scale_mlp=false", "net.mode=relational"])
    # the data config refuses a feature configuration without the sources as well (configs that skip load_config)
    raw = copy.deepcopy(ok)
    raw["feature"]["extra_scale_features"] = False
    with pytest.raises(ValueError, match="gk"):
        DataConfig.from_config(raw)
    # the network: family, statistics
    d = {**ok["net"], "cat_vocab_sizes": [2, 2, 3, 2, 2], "n_features": 12, "n_q": 8}
    for over in ({"family": "B", "head_shape": "conditional", "loc_mode": "free", "head_scale": "free", "drift_mode": "free",
                  "scale_skip": "none", "shape_state": False}, {"rel_stats": ["z2", "bad"]}, {"rel_min_peers": 0},
                 {"context_pool": "x"}, {"rel": "y"}):
        with pytest.raises(ValueError, match="NetConfig"):
            NetConfig.from_dict({**d, **over})


# =================================================================================================== batch keys
def test_default_batch_is_unchanged_and_xs_keys_equal_xs_batch(world, items, dcfg):
    p, off = world.prepared, world.dcfg
    assert not off.xs_stats
    b0 = batch_of(world, items, off)
    assert not (set(XS_KEYS) & set(b0))
    b1 = batch_of(world, items, dcfg)
    assert set(b1) == set(b0) | set(XS_KEYS)
    for k in b0:                                                                     # every earlier array: the same bits
        if isinstance(b0[k], np.ndarray):
            assert b0[k].dtype == b1[k].dtype and b0[k].tobytes() == b1[k].tobytes(), k
    ref = xs_batch(p, items, rel_min_peers=MIN_PEERS, context_sids=world.panel.context_streams)
    assert_bits((b1["xs_stat"], b1["xs_n"]), ref)
    assert_bits(ref, xs_reference(p, items, rel_min_peers=MIN_PEERS, context_sids=world.panel.context_streams))
    stat, n, grp = xs_rows(p, world.panel, dcfg, items, chunk=97)
    assert_bits((stat, n), ref) and np.array_equal(grp, b1["tgt_cat"][:, CAL])
    has = b1["xs_n"] >= MIN_PEERS
    assert has.sum() > 300 and (~has).sum() > 20 and (b1["xs_stat"][~has] == 0).all()
    assert b1["xs_stat"].shape == (len(items), len(XS_STATS)) and b1["xs_n"].dtype == np.int32
    # the settings of the statistics are the data config's
    d2 = dataclasses.replace(dcfg, xs_stat_names=("har1", "z2"), xs_min_peers=4, xs_fresh_bars=0.6)
    b2 = batch_of(world, items, d2)
    assert_bits((b2["xs_stat"], b2["xs_n"]), xs_batch(p, items, stats=("har1", "z2"), rel_min_peers=4, rel_fresh_bars=0.6,
                                                     context_sids=world.panel.context_streams))
    with pytest.raises(ValueError, match="xs_rows needs"):
        xs_rows(p, world.panel, off, items)


def test_reduced_batches_carry_the_xs_keys_only_on_request(world, items, dcfg):
    full = batch_of(world, items, dcfg)
    assert not (set(XS_KEYS) & set(batch_of(world, items, dcfg, need=SELF_NEED)))
    for need in (XS_NEED, XS_NEED | POOLED_HEAD_NEED, XS_NEED | CROSS_ONLY_NEED, frozenset({"xs_n"})):
        red = batch_of(world, items, dcfg, need=need)
        assert set(XS_KEYS) <= set(red)
        for k, v in red.items():
            if isinstance(v, np.ndarray) and k in full and full[k] is not None:
                assert v.tobytes() == full[k].tobytes(), k
    with pytest.raises(ValueError, match="data.xs_stats is false"):
        batch_of(world, items, world.dcfg, need=XS_NEED)
    with pytest.raises(ValueError, match="unknown context keys"):
        batch_of(world, items, dcfg, need=frozenset({"xs_nope"}))


def test_peer_dropout_is_the_batch_augmentation_mask_and_costs_no_draw(world, items, dcfg):
    p = world.prepared
    aug = dataclasses.replace(dcfg, universe_dropout_p=0.6, context_dropout=0.3)
    plain = batch_of(world, items, aug)                                              # evaluation: no dropout
    r1, r2, r3 = (np.random.default_rng(5) for _ in range(3))
    b_on = batch_of(world, items, aug, rng=r1, augment=True)
    b_off = batch_of(world, items, dataclasses.replace(aug, xs_stats=False), rng=r2, augment=True)
    assert r1.bit_generator.state == r2.bit_generator.state                          # the xs keys draw nothing
    for k in b_off:
        if isinstance(b_off[k], np.ndarray):
            assert b_off[k].tobytes() == b_on[k].tobytes(), k
    # the mask: the augmentation's own keep mask, recomputed from the same generator state
    keep = sampler._augment_keep(plain["ctx_valid"], aug, r3)
    assert r3.bit_generator.state == r1.bit_generator.state
    assert np.array_equal(b_on["ctx_valid"], plain["ctx_valid"] & keep)
    ref = xs_reference(p, items, rel_min_peers=MIN_PEERS, context_sids=world.panel.context_streams, peer_keep=keep)
    assert_bits((b_on["xs_stat"], b_on["xs_n"]), ref)
    assert (b_on["xs_n"] <= plain["xs_n"]).all() and (b_on["xs_n"] < plain["xs_n"]).sum() > 100
    assert_bits((plain["xs_stat"], plain["xs_n"]),
                xs_reference(p, items, rel_min_peers=MIN_PEERS, context_sids=world.panel.context_streams))
    # ``_augment`` is the earlier function: validity AND the keep mask, the same draws
    ra, rb = np.random.default_rng(9), np.random.default_rng(9)
    assert np.array_equal(sampler._augment(plain["ctx_valid"], aug, ra),
                          plain["ctx_valid"] & sampler._augment_keep(plain["ctx_valid"], aug, rb))
    assert ra.bit_generator.state == rb.bit_generator.state


def test_placebo_shifts_peer_statistics_and_keeps_target_inputs(world, items, dcfg):
    p = world.prepared
    late = [it for it in items if it[2] >= T0_NS + 50 * DAY_NS][:200]
    pl = dataclasses.replace(dcfg, placebo_shift_min_bars=3, placebo_shift_max_bars=15, placebo_match_keys=())
    kwargs = dict(exit_before_ns=int(T0_NS + N_DAYS * DAY_NS), label_cfg=world.lcfg)
    b = build_batch(p, late, world.panel, D_Q, H_Q, pl, rng=np.random.default_rng(3), placebo=True,
                    split_start_ns=T0_NS, **kwargs)
    kept = [it for i, it in enumerate(late) if i not in set(b["meta"]["placebo_dropped"])]
    assert len(kept) == len(b["asof"]) > 100 and (b["placebo_asof"] < b["asof"]).all()
    real = build_batch(p, kept, world.panel, D_Q, H_Q, pl, **kwargs)
    assert real["y_valid"].any()
    for name in ("tgt_x", "tgt_cat", "queries", "y", "y_valid", "scale"):
        np.testing.assert_array_equal(b[name], real[name])

    # Hold the market fixed to give an independent reference at the donor cutoff.
    donors = []
    stable = []
    for row, ((sid_, _, asof), donor) in enumerate(zip(kept, b["placebo_asof"])):
        inst = sid_.split("@")[0]
        if p.meta.as_of(inst, int(asof)).calendar_id == p.meta.as_of(inst, int(donor)).calendar_id:
            k = int(np.searchsorted(p.streams[sid_].available, donor, side="right") - 1)
            donors.append((sid_, k, int(donor)))
            stable.append(row)
    expected = xs_reference(p, donors, rel_min_peers=MIN_PEERS, context_sids=world.panel.context_streams)
    assert_bits((b["xs_stat"][stable], b["xs_n"][stable]), expected)
    assert np.any(b["xs_stat"][stable] != real["xs_stat"][stable])


def test_the_cached_table_grows_and_equals_a_fresh_table(world, items):
    p = world.prepared
    asof = np.array([it[2] for it in items])
    grown = XsTable(p, DAY_S)
    assert grown.times.size == 0
    seen = 0
    for chunk in np.array_split(np.unique(asof)[::-1], 7):                           # any order, repeated times
        seen += grown.extend(np.concatenate([chunk, chunk[:3]]))
        assert grown.extend(chunk) == 0
    fresh = XsTable(p, DAY_S, asof)
    assert seen == fresh.times.size and np.array_equal(grown.times, fresh.times)
    assert grown.tot.tobytes() == fresh.tot.tobytes() and grown.cnt.tobytes() == fresh.cnt.tobytes()
    assert_bits(grown.lookup(items, rel_min_peers=MIN_PEERS), fresh.lookup(items, rel_min_peers=MIN_PEERS))
    assert grown.n_offgrid == 0


# =================================================================================================== invariances
def test_permutation_invariance_and_variable_n_through_the_network(world, items, dcfg, nets):
    _, net_rel = nets
    ctx = sorted(world.panel.context_streams)
    base = batch_of(world, items, dcfg, need=XS_NEED)
    out = run(net_rel, base)
    rng = np.random.default_rng(1)
    for _ in range(3):                                                               # order and duplicates of the context
        shuffled = [ctx[i] for i in rng.permutation(len(ctx))] + ctx[:4]
        b = batch_of(world, items, dcfg, panel=dataclasses.replace(world.panel, context_streams=shuffled), need=XS_NEED)
        assert_bits((b["xs_stat"], b["xs_n"]), (base["xs_stat"], base["xs_n"]))
        assert same_bits(run(net_rel, b), out)
    # a peer of ANOTHER market removed: a target of XNYS is untouched, bit for bit
    cal = base["tgt_cat"][:, CAL]
    nys = np.flatnonzero((cal == base["tgt_cat"][[it[0] for it in items].index(sid("N0")), CAL]) & (base["xs_n"] >= MIN_PEERS))
    assert nys.size > 100
    no_ist = batch_of(world, items, dcfg, panel=dataclasses.replace(world.panel, context_streams=[s for s in ctx
                                                                                                   if s != sid("I0")]),
                      need=XS_NEED)
    assert np.array_equal(no_ist["xs_n"][nys], base["xs_n"][nys])
    assert same_bits(run(net_rel, no_ist), out, nys)
    # a same-market peer removed: the statistic and the output move by the independently computed amount
    no_n1 = batch_of(world, items, dcfg, panel=dataclasses.replace(world.panel, context_streams=[s for s in ctx
                                                                                                  if s != sid("N1")]),
                     need=XS_NEED)
    out2 = run(net_rel, no_n1)
    moved = nys[(no_n1["xs_n"][nys] == base["xs_n"][nys] - 1) & (no_n1["xs_n"][nys] >= MIN_PEERS)]
    assert moved.size > 50 and not same_bits(out2, out, moved)
    psi = termstruct_basis(torch.tensor(np.stack([D_Q, H_Q], -1)[None], dtype=torch.float32))[0].double()   # [Q, M]
    B = net_rel.xs.B.detach().double()
    g = torch.as_tensor(base["tgt_cat"][moved, CAL])
    dx = torch.as_tensor(no_n1["xs_stat"][moved].astype(np.float64) - base["xs_stat"][moved].astype(np.float64))
    want = torch.einsum("ns,nsm,qm->nq", dx, B[g], psi)
    got = torch.log(out2["scale_mult"][moved].double()) - torch.log(out["scale_mult"][moved].double())
    inside = (torch.log(out["scale_mult"][moved]).abs() < 0.95) & (torch.log(out2["scale_mult"][moved]).abs() < 0.95)
    assert inside.float().mean() > 0.5 and torch.allclose(got[inside], want[inside], atol=2e-5)
    assert same_bits(out2, out, np.setdiff1d(np.arange(len(items)), nys))             # the other markets: untouched
    for k in ("logits", "mu", "sigma"):                                              # the term is a term of the scale path
        assert torch.equal(out2[k], out[k])
    # N = 0
    none = batch_of(world, items, dcfg, panel=dataclasses.replace(world.panel, context_streams=[]), need=XS_NEED)
    assert (none["xs_n"] == 0).all() and (none["xs_stat"] == 0).all()
    assert (run(net_rel, none)["diag"]["n_pooled"] == 0).all()


# =================================================================================================== exact degradation
def test_exact_degradation_to_the_self_parent(world, items, dcfg, nets):
    net_self, net_rel = nets
    assert net_rel.mode == "relational" and net_self.mode == "self" and net_rel.xs is not None and net_self.xs is None
    sd_s, sd_r = net_self.state_dict(), net_rel.state_dict()
    assert set(sd_r) == set(sd_s) | {"xs.B"} and all(torch.equal(sd_r[k], sd_s[k]) for k in sd_s)
    full = batch_of(world, items, dcfg, need=XS_NEED)
    self_out = run(net_self, batch_of(world, items, world.dcfg, need=SELF_NEED))      # the parent's own batch: no xs key
    assert same_bits(run(net_self, full), self_out)                                  # ... which it ignores when present
    rel_out = run(net_rel, full)
    has = full["xs_n"] >= MIN_PEERS
    # the term is live: rows with peers differ, rows without are the parent's, bit for bit, in the SAME batch
    assert has.sum() > 300 and (~has).sum() > 20
    assert same_bits(rel_out, self_out, np.flatnonzero(~has))
    d = (rel_out["scale_mult"] != self_out["scale_mult"]).any(dim=1).numpy()
    assert d[has].mean() > 0.95 and not d[~has].any()
    for k in ("logits", "mu", "sigma"):
        assert torch.equal(rel_out[k], self_out[k])
    assert torch.equal(rel_out["diag"]["n_pooled"], torch.as_tensor(full["xs_n"])) and rel_out["diag"]["selection_method"] == "xs_market"
    assert torch.equal(rel_out["diag"]["xs_n"], torch.as_tensor(full["xs_n"]))
    assert self_out["diag"]["selection_method"] == "self" and "xs_n" not in self_out["diag"]
    # (1) context = []
    none = batch_of(world, items, dcfg, panel=dataclasses.replace(world.panel, context_streams=[]), need=XS_NEED)
    assert same_bits(run(net_rel, none), self_out)
    # (2) fewer than rel_min_peers same-market peers: the gate of the NETWORK (the statistics are left in the batch)
    strict = Net(net_rel.cfg.replace(rel_min_peers=50), lookback=16)
    strict.load_state_dict(net_rel.state_dict())
    forged = dict(full)
    forged["xs_stat"] = np.where(full["xs_stat"] == 0, 1.5, full["xs_stat"]).astype(np.float32)   # non-zero everywhere
    assert same_bits(run(strict.eval(), forged), self_out)
    # (3) UNKNOWN market: the network's own gate on the group code, whatever the batch holds
    unk = dict(forged)
    unk["tgt_cat"] = full["tgt_cat"].copy()
    rows = np.flatnonzero(has)[::2]
    unk["tgt_cat"][rows, CAL] = 0
    out_u = run(net_rel, unk)
    assert same_bits(out_u, self_out, rows)
    assert not same_bits(out_u, self_out, np.setdiff1d(np.flatnonzero(has), rows))
    # ... and through the data: a vocabulary without the target's calendar gives code 0 and no peer
    vocab = world.meta.vocab
    vocab["calendar_id"] = [v for v in vocab["calendar_id"] if v != "XNYS"]
    p_u = dataclasses.replace(world.prepared, meta=world.meta.with_vocab(vocab))
    b_u = batch_of(world, items, dcfg, need=XS_NEED, prepared=p_u)
    nys = np.array([world.meta.as_of(it[0].split("@")[0], it[2]).calendar_id == "XNYS" for it in items])
    assert nys.sum() > 200 and (b_u["tgt_cat"][nys, CAL] == 0).all() and (b_u["xs_n"][nys] == 0).all()
    s_u = randomise(Net(ncfg_of(cfg_of(*POOLED, "net.mode=self"), p_u), lookback=16), 1)
    r_u = Net(ncfg_of(cfg_of(*POOLED, *REL, "net.context_pool=none", "net.mode=relational"), p_u), lookback=16)
    load_parent_tensors(r_u, s_u.state_dict())
    set_loadings(r_u, 4).eval()
    assert r_u.xs.n_groups == net_rel.xs.n_groups - 1
    o_s, o_r = run(s_u, b_u), run(r_u, b_u)
    assert same_bits(o_r, o_s, np.flatnonzero(nys)) and not same_bits(o_r, o_s, np.flatnonzero(~nys & (b_u["xs_n"] >= MIN_PEERS)))
    # (4) a market whose loading is zero
    g0 = int(full["tgt_cat"][np.flatnonzero(has)[0], CAL])
    zeroed = Net(net_rel.cfg, lookback=16)
    zeroed.load_state_dict(net_rel.state_dict())
    with torch.no_grad():
        zeroed.xs.B[g0].zero_()
    out_z = run(zeroed.eval(), full)
    in_g0 = full["tgt_cat"][:, CAL] == g0
    assert (in_g0 & has).sum() > 50
    assert same_bits(out_z, self_out, np.flatnonzero(in_g0))
    assert same_bits(out_z, rel_out, np.flatnonzero(~in_g0)) and not same_bits(out_z, self_out, np.flatnonzero(~in_g0 & has))
    # (5) every loading zero: the whole batch
    with torch.no_grad():
        zeroed.xs.B.zero_()
    assert same_bits(run(zeroed, full), self_out)


def test_a_row_without_the_term_keeps_its_bits_also_for_minus_zero():
    f = torch.tensor([[-0.0, 0.25], [-0.0, -0.5], [0.0, 1.0]])
    term = torch.tensor([[0.0, 0.0], [0.3, 0.3], [0.0, -0.0]])
    on = torch.tensor([False, True, True])
    out = add_external_terms(f, None, term, on)
    assert out[0].numpy().tobytes() == f[0].numpy().tobytes() and bool(torch.signbit(out[0, 0]))   # not added to at all
    assert torch.equal(out[1], f[1] + term[1])
    # the plain addition would have lost the sign bit of the first row ...
    assert not bool(torch.signbit((f + term * on.unsqueeze(-1))[0, 0]))
    # ... and where a ZERO term is added (a zero loading) the scale factor is the same number either way
    assert torch.exp(torch.clamp(out[2], -1, 1)).numpy().tobytes() == torch.exp(torch.clamp(f[2], -1, 1)).numpy().tobytes()
    z = add_external_terms(torch.tensor([[-0.0]]), None, torch.tensor([[0.0]]), torch.tensor([True]))
    assert torch.exp(z).numpy().tobytes() == torch.exp(torch.tensor([[-0.0]])).numpy().tobytes()
    assert add_external_terms(f) is f
    assert torch.equal(add_external_terms(f, term), f + term)
    with pytest.raises(ValueError, match="xs_on"):
        add_external_terms(f, None, term)


# =================================================================================================== zero initialisation
@pytest.mark.parametrize("head", ["pooled", "conditional"])
@pytest.mark.parametrize("pool", ["state", "none"])
def test_zero_initialised_block_equals_the_network_without_it_in_every_mode(world, items, dcfg, head, pool):
    p = world.prepared
    base_over = (POOLED if head == "pooled" else CONDITIONAL) + [f"net.context_pool={pool}"]
    sub = items[:96]
    full = batch_of(world, sub, dcfg)                                                # the full batch, xs keys included
    for mode in ("relational", "pooled", "placebo", "self"):
        c0 = ncfg_of(cfg_of(*base_over, f"net.mode={mode}"), p)
        c1 = ncfg_of(cfg_of(*base_over, *REL, f"net.mode={mode}"), p)
        torch.manual_seed(7)
        n0 = Net(c0, lookback=16)
        st0 = torch.get_rng_state()
        torch.manual_seed(7)
        n1 = Net(c1, lookback=16)
        assert torch.equal(torch.get_rng_state(), st0)                               # built last, no random draw
        sd0, sd1 = n0.state_dict(), n1.state_dict()
        assert set(sd1) == set(sd0) | {"xs.B"} and all(torch.equal(sd0[k], sd1[k]) for k in sd0)
        assert not sd1["xs.B"].any() and n1.n_params() == n0.n_params() + sd1["xs.B"].numel()
        assert list(n1.block_param_counts())[-1] == "xs"
        randomise(n0, 3)                                                             # the same non-trivial tensors in both
        assert load_parent_tensors(n1, n0.state_dict()) == ["xs.B"]
        o0, o1 = run(n0, full), run(n1.eval(), full)
        assert same_bits(o1, o0), (head, pool, mode)
        need = n1.batch_need()
        assert (need is None) == (mode == "placebo" or (head == "conditional" and mode != "self"))
        if need is not None:                                                         # reduced batch == full batch
            assert (XS_NEED <= need) == (mode != "self")
            assert same_bits(run(n1, batch_of(world, sub, dcfg, need=need)), o0)
        # the term is live in every mode but 'self' (which reads no context at all)
        set_loadings(n1, 5)
        o2 = run(n1, full)
        if mode == "self":
            assert same_bits(o2, o0) and "xs_n" not in o2["diag"]
        else:
            has = full["xs_n"] >= MIN_PEERS
            assert not same_bits(o2, o0, np.flatnonzero(has)) and same_bits(o2, o0, np.flatnonzero(~has))


def test_batch_need_of_the_relational_network(world, items, dcfg):
    p = world.prepared

    def need(*over):
        return batch_need(ncfg_of(cfg_of(*over), p))

    rel_none = POOLED + REL + ["net.context_pool=none"]
    assert need(*rel_none, "net.mode=relational") == XS_NEED == frozenset({"xs_stat", "xs_n"})
    assert need(*rel_none, "net.mode=pooled") == XS_NEED
    assert need(*rel_none, "net.mode=self") == SELF_NEED == frozenset()
    assert need(*rel_none, "net.mode=placebo") is None
    assert need(*POOLED, *REL, "net.mode=relational") == POOLED_HEAD_NEED | {"ctx_scale_state"} | XS_NEED
    assert need(*POOLED, "net.context_pool=none", "net.mode=relational") == frozenset()
    assert need(*POOLED, "net.mode=relational") == POOLED_HEAD_NEED | {"ctx_scale_state"}       # the earlier set
    assert need(*rel_none, "net.mode=relational", "net.cross_channel=true", "data.fresh_pairs=true") == \
        POOLED_HEAD_NEED | CROSS_ONLY_NEED | XS_NEED
    assert need(*CONDITIONAL, *REL, "net.mode=relational") is None
    assert need(*CONDITIONAL, *REL, "net.context_fusion=false", "net.cross_channel=true", "net.mode=relational") == \
        CROSS_ONLY_NEED | XS_NEED
    # context_pool="none" WITHOUT the relational term: a relational-mode pooled network is its 'self' computation
    c_none = ncfg_of(cfg_of(*POOLED, "net.context_pool=none", "net.mode=relational"), p)
    n_self = randomise(Net(c_none.replace(mode="self"), lookback=16), 8)
    n_none = Net(c_none, lookback=16)
    n_none.load_state_dict(n_self.state_dict())
    b = batch_of(world, items, world.dcfg, need=frozenset())
    o_none = run(n_none.eval(), b)
    assert same_bits(o_none, run(n_self, b))
    assert o_none["diag"]["selection_method"] == "none" and not o_none["diag"]["n_pooled"].any()
    # with the state pool the context inputs are live (the earlier network), with "none" they are exactly zero
    n_state = Net(c_none.replace(context_pool="state"), lookback=16)
    n_state.load_state_dict(n_self.state_dict())
    full = batch_of(world, items, world.dcfg)
    assert not same_bits(run(n_state.eval(), full), run(n_self, full))
    assert same_bits(run(n_none, full), run(n_self, full))
    # a relational network without its batch keys is refused, never run on zeros
    n_rel = Net(ncfg_of(cfg_of(*rel_none, "net.mode=relational"), p), lookback=16).eval()
    with pytest.raises(ValueError, match="xs_stat / xs_n"):
        run(n_rel, b)
    with pytest.raises(ValueError, match="xs_stat / xs_n"):
        run(Net(ncfg_of(cfg_of(*POOLED, *REL, "net.mode=relational"), p), lookback=16).eval(), full)


# =================================================================================================== causality
def test_a_peer_bar_that_is_not_yet_available_changes_nothing(world, dcfg, nets):
    _, net_rel = nets
    p = world.prepared
    day = 40
    its = [item_at(world, i, day) for i in ("N0", "N2", "N3", "I0", "C1")]
    asof = max(it[2] for it in its)
    b = batch_of(world, its, dcfg, need=XS_NEED)
    out = run(net_rel, b)
    assert (b["xs_n"][:3] >= MIN_PEERS).all()

    def changed(stream: str, k_from: int, k_to: int | None = None):
        ps = p.streams[stream]
        X, har = ps.X.copy(), ps.har_state.copy()
        X[k_from:k_to] = X[k_from:k_to] * 3.0 + 1.0
        har[k_from:k_to] += 2.0
        streams = dict(p.streams)
        streams[stream] = dataclasses.replace(ps, X=X, har_state=har)
        return dataclasses.replace(p, streams=streams, _cache={})

    n1 = p.streams[sid("N1")]
    k_vis = int(np.searchsorted(n1.available, its[0][2], side="right") - 1)          # N1's last bar visible to N0
    assert n1.available[k_vis + 1] > asof
    b_future = batch_of(world, its, dcfg, need=XS_NEED, prepared=changed(sid("N1"), k_vis + 1))
    assert_bits((b_future["xs_stat"], b_future["xs_n"]), (b["xs_stat"], b["xs_n"]))
    assert same_bits(run(net_rel, b_future), out)
    # the LATE publisher: its bar of the day closes with the market but is available three hours later -> absent
    nl = p.streams[sid("NL")]
    k_late = int(np.searchsorted(nl.close_time, its[0][2], side="right") - 1)
    assert nl.close_time[k_late] <= its[0][2] < nl.available[k_late]
    b_late = batch_of(world, its, dcfg, need=XS_NEED, prepared=changed(sid("NL"), k_late))
    assert_bits((b_late["xs_stat"], b_late["xs_n"]), (b["xs_stat"], b["xs_n"]))
    assert same_bits(run(net_rel, b_late), out)
    # the visible bar itself DOES enter (the comparison is not vacuous): only its own market moves
    b_now = batch_of(world, its, dcfg, need=XS_NEED, prepared=changed(sid("N1"), k_vis, k_vis + 1))
    out_now = run(net_rel, b_now)
    assert not same_bits(out_now, out, [0, 1, 2]) and same_bits(out_now, out, [3, 4])


# =================================================================================================== vocabulary
def test_loadings_follow_the_category_values_of_a_rebound_vocabulary(world, items, dcfg, nets):
    """The codes of the batch come from the vocabulary bound to the prepared data.  A network whose loading rows sit at
    the codes of a REORDERED vocabulary gives the same outputs once the data is bound to that vocabulary -- the loading
    belongs to the market's VALUE, not to a position in a store's list."""
    _, net_rel = nets
    p = world.prepared
    out = run(net_rel, batch_of(world, items, dcfg, need=XS_NEED))
    vocab = world.meta.vocab
    old = list(vocab["calendar_id"])
    new = list(reversed(old)) + ["ZZZZ"]                                             # reordered, and one more value
    vocab["calendar_id"] = new
    p2 = dataclasses.replace(p, meta=world.meta.with_vocab(vocab))                   # evaluate.bind_artifact_vocab does this
    b2 = batch_of(world, items, dcfg, need=XS_NEED, prepared=p2)
    b1 = batch_of(world, items, dcfg, need=XS_NEED)
    assert not np.array_equal(b2["tgt_cat"][:, CAL], b1["tgt_cat"][:, CAL])
    assert_bits((b2["xs_stat"], b2["xs_n"]), (b1["xs_stat"], b1["xs_n"]))             # the statistics do not depend on codes
    net2 = Net(ncfg_of(cfg_of(*POOLED, *REL, "net.context_pool=none", "net.mode=relational"), p2), lookback=16)
    sd = {k: v for k, v in net_rel.state_dict().items() if k != "xs.B"}
    assert load_parent_tensors(net2, sd) == ["xs.B"]
    with torch.no_grad():
        for i, v in enumerate(old):                                                  # the row of VALUE v under each vocabulary
            net2.xs.B[1 + new.index(v)].copy_(net_rel.xs.B[1 + i])
    assert same_bits(run(net2.eval(), b2), out)
    # the cached table is keyed by the vocabulary values: both bindings share the cache dictionary without mixing
    assert p2._cache is p._cache
    keys = [k for k in p._cache if isinstance(k, tuple) and k and k[0] == "xs_table"]
    assert len({k[-1] for k in keys}) >= 2


# =================================================================================================== parent tensors
def test_load_parent_tensors(world, nets):
    net_self, net_rel = nets
    child = Net(net_rel.cfg, lookback=16)
    assert load_parent_tensors(child, {k: v.numpy() for k, v in net_self.state_dict().items()}) == ["xs.B"]
    assert all(torch.equal(child.state_dict()[k], v) for k, v in net_self.state_dict().items())
    assert not child.xs.B.any()
    with pytest.raises(ValueError, match="unexpected"):
        load_parent_tensors(child, {**net_self.state_dict(), "nope.w": torch.zeros(1)})
    part = {k: v for k, v in net_self.state_dict().items() if k != "scale_branch.skip_w"}
    with pytest.raises(ValueError, match="missing"):
        load_parent_tensors(child, part)
    bad = dict(net_self.state_dict())
    bad["scale_branch.skip_w"] = bad["scale_branch.skip_w"][:, :3]
    with pytest.raises(ValueError, match="skip_w"):
        load_parent_tensors(child, bad)
    assert load_parent_tensors(Net(net_self.cfg, lookback=16), net_self.state_dict()) == []


def test_optional_rel_market_shock_config_is_explicit():
    cfg = load_config(overrides=small_overrides() + POOLED + REL + FEATURE_ON
                      + ['net.rel_stats=["z2","gk","f9","har1","ret","downside"]'])
    assert tuple(cfg["net"]["rel_stats"]) == XS_STATS + ("ret", "downside")
    base = load_config(overrides=small_overrides() + POOLED + REL + FEATURE_ON)
    assert tuple(base["net"]["rel_stats"]) == XS_STATS


def test_optional_market_shocks_reach_rel_scale_head_without_changing_self(world, items):
    """New opt-in columns traverse sampler -> Net; empty peers and zero loading degrade exactly."""
    p = world.prepared
    settings = cfg_of(*POOLED, *REL, "net.context_pool=none", "net.mode=relational",
                      'net.rel_stats=["z2","gk","f9","har1","ret","downside"]')
    dcfg = DataConfig.from_config(settings)
    net_rel = Net(ncfg_of(settings, p), lookback=16).eval()
    base = cfg_of(*POOLED, "net.mode=self")
    net_self = Net(ncfg_of(base, p), lookback=16).eval()
    assert load_parent_tensors(net_rel, net_self.state_dict()) == ["xs.B"]
    assert net_rel.xs.B.shape[1] == len(XS_STATS) + 2
    sub = items[:128]
    batch = batch_of(world, sub, dcfg, need=XS_NEED)
    assert batch["xs_stat"].shape == (len(sub), 6)
    assert_bits((batch["xs_stat"], batch["xs_n"]),
                xs_batch(p, sub, stats=XS_STATS + ("ret", "downside"),
                         rel_min_peers=MIN_PEERS, context_sids=world.panel.context_streams))
    batch = dict(batch)
    batch["xs_n"] = batch["xs_n"].copy()
    batch["xs_n"][0] = 0  # explicitly exercise the no-peer fallback
    self_out = run(net_self, batch)
    assert same_bits(run(net_rel, batch), self_out)   # zero readout, even with nonzero new stats
    with torch.no_grad():
        net_rel.xs.B[1:, len(XS_STATS), :].fill_(0.05)
        net_rel.xs.B[1:, len(XS_STATS) + 1, :].fill_(0.1)
    rel_out = run(net_rel, batch)
    has = batch["xs_n"] >= MIN_PEERS
    assert has.any() and (~has).any()
    assert same_bits(rel_out, self_out, np.flatnonzero(~has))
    assert (rel_out["scale_mult"][has] != self_out["scale_mult"][has]).any()
    for k in ("logits", "mu", "sigma"):
        assert torch.equal(rel_out[k], self_out[k])
    no_peers = batch_of(world, sub, dcfg, panel=dataclasses.replace(world.panel, context_streams=[]), need=XS_NEED)
    assert same_bits(run(net_rel, no_peers), self_out)


def test_optional_peer_regime_stats_have_a_schema_but_no_default_change():
    cfg = cfg_of(*POOLED, *REL, 'net.rel_stats=["z2","ret","breadth","har_mid","har_slow"]')
    assert cfg["net"]["rel_stats"] == ["z2", "ret", "breadth", "har_mid", "har_slow"]
    assert cfg_of(*POOLED, *REL)["net"]["rel_stats"] == list(XS_STATS)


def test_optional_signed_relational_location_has_separate_directional_effect(world, items, dcfg):
    """With scale B=0, opt-in REL changes sign probability but not mixture shape or scale.

    The source is the SAME causal XS table as the relational scale path. Unsupported/UNKNOWN rows stay at SELF.
    """
    p = world.prepared
    base = randomise(Net(ncfg_of(cfg_of(*POOLED, "net.mode=self"), p), lookback=16), 43)
    conf = cfg_of(*POOLED, *REL, "net.context_pool=none", "net.mode=relational", "net.rel_loc=true")
    rel = Net(ncfg_of(conf, p), lookback=16)
    assert load_parent_tensors(rel, base.state_dict()) == ["xs.B", "xs.loc_B"]
    batch = dict(batch_of(world, items[::9][:180], dcfg))
    batch["xs_n"] = batch["xs_n"].copy()
    batch["xs_n"][0] = 0  # force a known closed-gate row independent of the synthetic universe
    initial = run(rel.eval(), batch)
    own = run(base.eval(), batch)
    assert same_bits(initial, own)
    assert rel.xs.loc_B is not None and not bool(rel.xs.loc_B.any())
    with torch.no_grad():
        # z2 is always nonnegative on observed peer bars; set the intercept-basis column for every group.
        rel.xs.loc_B[:, 0, 0].fill_(0.9)
    moved = run(rel, batch)
    on = ((batch["xs_n"] >= MIN_PEERS) & (batch["tgt_cat"][:, CAL] != 0))
    assert on.any() and (~on).any()
    assert not torch.equal(moved["mu"][on], own["mu"][on])
    for name in ("logits", "sigma", "scale_mult"):
        assert torch.equal(moved[name], own[name])
    for name in OUT:
        np.testing.assert_array_equal(moved[name][~on].numpy(), own[name][~on].numpy())
    from rmf.dist import gmm_prob_above
    prior = gmm_prob_above(own["logits"], own["mu"], own["sigma"],
                           torch.zeros_like(own["mu"][..., 0]))
    post = gmm_prob_above(moved["logits"], moved["mu"], moved["sigma"],
                          torch.zeros_like(moved["mu"][..., 0]))
    assert torch.max(torch.abs(prior[on] - post[on])) > 1e-4
    assert torch.equal(prior[~on], post[~on])
    # Self mode of the REL network still reads no cross-market information.
    rel.set_mode("self")
    assert same_bits(run(rel, batch), own)


def test_optional_rel_location_config_is_off_and_hash_neutral():
    plain = cfg_of(*POOLED, *REL)
    explicit_off = cfg_of(*POOLED, *REL, "net.rel_loc=false", "net.rel_loc_bound=0.5")
    assert config_hash(plain) == config_hash(explicit_off)
    assert plain["net"].get("rel_loc", False) is False
    assert cfg_of(*POOLED, *REL, "net.rel_loc=true")["net"]["rel_loc"] is True
    with pytest.raises(ConfigError, match="net.rel_loc=true"):
        cfg_of(*POOLED, "net.rel_loc=true")
    with pytest.raises(ConfigError, match="net.loc_mode=structured"):
        cfg_of(*POOLED, *REL, "net.loc_mode=free", "net.rel_loc=true")


def test_har_peer_rung_preflight_rejects_invalid_configuration():
    base = list(POOLED) + list(REL)
    with pytest.raises(ConfigError, match="har_mid.*calendar_har"):
        cfg_of(*base, "feature.calendar_har=false", 'net.rel_stats=["har_mid"]')
    with pytest.raises(ConfigError, match="at least 3 HAR rungs"):
        cfg_of(*base, "feature.har_halflife_days=[1.0,7.0]", 'net.rel_stats=["har_slow"]')


def test_peer_lags_default_off_and_usable_with_existing_rel_layer():
    baseline = cfg_of(*POOLED, *REL)
    experiment = cfg_of(*POOLED, *REL, 'net.rel_stats=["ret","ret_lag1","lag1_coverage"]')
    assert "ret_lag1" not in baseline["net"]["rel_stats"]
    assert experiment["net"]["rel_stats"] == ["ret", "ret_lag1", "lag1_coverage"]
    assert tuple(C.REL_STATS_OPTIONAL) == tuple(XS_OPTIONAL_STATS)


def test_conditional_rel_location_has_exact_self_start_and_is_target_specific(world, items, dcfg):
    from rmf.models.net import xs_own_state
    p = world.prepared
    base = randomise(Net(ncfg_of(cfg_of(*POOLED, "net.mode=self"), p), lookback=16), 29)
    cfg = cfg_of(*POOLED, *REL, "net.context_pool=none", "net.mode=relational",
                 "net.rel_loc=true", "net.rel_loc_own=true")
    rel = Net(ncfg_of(cfg, p), lookback=16).eval()
    assert load_parent_tensors(rel, base.state_dict()) == ["xs.B", "xs.loc_B", "xs.loc_C"]
    batch = dict(batch_of(world, items[::9][:160], dcfg))
    batch["xs_n"] = batch["xs_n"].copy()
    batch["xs_n"][0] = 0
    base_out = run(base.eval(), batch)
    assert same_bits(run(rel, batch), base_out)
    assert cfg["net"]["rel_loc_own"] is True
    with torch.no_grad():
        rel.xs.loc_C[:, 0, :].fill_(0.08)
    got = run(rel, batch)
    on = (batch["xs_n"] >= MIN_PEERS) & (batch["tgt_cat"][:, CAL] != 0)
    assert on.any() and (~on).any()
    t = tb(batch)
    own_ret = xs_own_state(t["tgt_x"], t["tgt_mask"], t["tgt_q"])[:, 0]
    expected = rel.xs.location(t["queries"], t["xs_stat"], t["tgt_cat"][:, CAL],
                               t["xs_n"] >= MIN_PEERS, own_ret=own_ret)
    torch.testing.assert_close(got["mu"] - base_out["mu"], expected.unsqueeze(-1).expand_as(got["mu"]),
                               rtol=2e-4, atol=2e-6)
    for name in ("logits", "sigma", "scale_mult"):
        assert torch.equal(got[name], base_out[name])
    for name in OUT:
        np.testing.assert_array_equal(got[name][~on].numpy(), base_out[name][~on].numpy())
    rel.set_mode("self")
    assert same_bits(run(rel, batch), base_out)


def test_conditional_rel_config_checks():
    with pytest.raises(ConfigError, match="requires net.rel_loc=true"):
        cfg_of(*POOLED, *REL, "net.rel_loc_own=true")
    candidate = cfg_of(*POOLED, *REL, "net.rel_loc=true", "net.rel_loc_own=true")
    assert candidate["net"]["rel_loc_own"] is True
    assert cfg_of(*POOLED, *REL)["net"].get("rel_loc_own", False) is False


def test_direction_gate_default_remains_hash_neutral():
    plain = cfg_of(*POOLED, *REL)
    off = cfg_of(*POOLED, *REL, "train.rel_gate_direction=off")
    assert config_hash(plain) == config_hash(off)
    assert off["train"]["rel_gate_direction"] == "off"


def test_conditional_rel_head_can_be_added_by_safe_growth_without_changing_predictions(world, items, dcfg):
    """A trained/preexisting scale-only REL can grow zeroed location blocks and stay bit-identical."""
    from rmf import update
    p = world.prepared
    base = cfg_of(*POOLED, *REL, "net.mode=relational", "net.context_pool=none")
    more = cfg_of(*POOLED, *REL, "net.mode=relational", "net.context_pool=none",
                  "net.rel_loc=true", "net.rel_loc_own=true")
    old = randomise(Net(ncfg_of(base, p), lookback=16), 81)
    new = Net(ncfg_of(more, p), lookback=16)
    tensors, growth = update.grown_tensors(new, old.state_dict())
    assert growth["new_tensors"] == ["xs.loc_B", "xs.loc_C"]
    assert not tensors["xs.loc_B"].any() and not tensors["xs.loc_C"].any()
    new.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in tensors.items()})
    batch = batch_of(world, items[::11][:96], dcfg)
    assert same_bits(run(old.eval(), batch), run(new.eval(), batch))
