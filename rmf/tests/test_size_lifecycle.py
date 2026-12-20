"""The release default and the opt-in sizes through the whole life of a model (``rmf/latvora.py``,
``rmf/profiles.py``, ``rmf/sizing.py``, ``rmf/update.py``, ``rmf/adapt.py``).  CPU, small synthetic stores,
tiny epoch budgets -- these are mechanics, not measurements of quality.

The default
* is the measured core (scale MLP 2 x 32, no encoder, the linear relational loading) with the own-return location shift
  L25 on. With ``net.loc_own`` set back, configuration and initial tensors match commit 605f9ad exactly. The trained
  tensors match the archived historical values within roundoff after the likelihood and score arithmetic changes;
* L25: zero at the start in every member of both variants (bit-equal to the zero-location network), bounded by
  ``net.mu_bound``; an artifact with a non-zero ``loc_own.own_weight`` gives negative as well as positive
  ``expected_return_bps`` through ``api.predict`` (the zero-location model never gives a negative one), the same numbers
  from a ``FeatureState``; the weight belongs to the frozen base of REL; a model trained without it adopts it by
  ``update.grow`` and starts bit-equal.

Sizes (opt-in)
* a sized training reports the real counts (``training.json: params``; facade; ``inspect``) = the plan's = the artifact's;
  an interrupted sized run resumes to the same models; REL at size without context IS its SELF base; fine-tune, update
  and bundle work on a sized model; the encoder allocation trains with its staged fit; a 1e7-parameter member trains, is
  stored and predicts;
* ``update.grow`` from the core to a sized network starts bit-equal: the scale MLP widened 32 -> 1024 (block-wise
  evaluation, L37), an encoder block with non-default sizes, the relational hidden term (L36);
* a new resolution takes the explicit core of a core parent into a sized member;
  the pilot HPO objective has no parameter ceiling at
  ``hpo.constraints.max_params = 0``; the command line has ``plan`` and the size options.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rmf import adapt, api, hpo
from rmf import artifact as A
from rmf import latvora as L
from rmf import profiles as P
from rmf.artifact import load_artifact
from rmf.config import config_hash, iso_to_ns
from rmf.features import FeatureConfig
from rmf.ids import MetaTable
from rmf.models.net import Net, NetConfig
from rmf.state import FeatureState
from rmf.store import Store
from rmf.synthetic import batch_loss, make_synthetic_bars, random_batch
from test_hpo import by_trial, fake_train, lr_space, make_cfg
from test_hpo import stores as hpo_stores  # noqa: F401  (a fixture)
from test_hpo import study as pilot_study
from test_release_identity import (
    LIFECYCLE_REFERENCE, assert_reference_tensors, legacy_self_checkpoint_replay, reference_tensors,
)

BAR = 3600.0
PANEL = "P-SYN"
N_STREAMS, N_BARS = 6, 2300                       # 2015-01-01 .. 2015-04-06, hourly
SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-02-20T00:00:00+00:00",
         "validation_start": "2015-02-20T00:00:00+00:00", "validation_end": "2015-03-05T00:00:00+00:00"}
NEW = ("2015-03-05T00:00:00+00:00", "2015-04-05T00:00:00+00:00")
# the sized runs: a shorter training span and a shorter block of new bars (a 1e6-parameter step costs ~40x the core's on CPU)
SHORT = {**SPLIT, "train_start": "2015-02-01T00:00:00+00:00"}
NEW_SHORT = ("2015-03-05T00:00:00+00:00", "2015-03-15T00:00:00+00:00")
REL_SIZE = "w8"                                   # the relational hidden term of the sized runs: 8 x 2
EXTRA = {"train.max_epochs": 2, "train.warmup_steps": 5, "train.deterministic": True, "data.batch": 256,
         "train.rel_min_group_rows": 500, "net.rel_min_peers": 3}
BEFORE = {"net.loc_own": False}                   # the one key in which the release differs from the release before this work
ASOF = "2015-03-04T12:00:00+00:00"
QS = [[0, 1], [1, 4], [1, 24]]
OUT = ("logits", "mu", "sigma", "scale_mult")
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "latvora.py"
MEMBERS = [(v, bar) for v in ("SELF", "REL") for bar in (60.0, 900.0, 3600.0, 86400.0)]

# ---- golden values of the release BEFORE this work: computed with the sources of commit 605f9ad (``git archive``) by the
# code of ``member_config`` / ``initial_digest`` / ``tensor_digest`` below; the working tree gave the same values with
# ``net.loc_own`` set back.  (A model id cannot be pinned here: the store path is part of the config.  With one shared
# store path the two source trees also gave the same two model ids.)  The trained digests are, like the model id golden
# of ``test_records.py``, the arithmetic of the repository's measurement machine (CPU).
HEAD_CONFIG_HASH = {
    ("SELF", 60.0): "2bfd9c096a999d066d0c5d16dcd96b0164bcf9560607cee96ad1cd43218803b1",
    ("SELF", 900.0): "498935bb084d06cc990993cbf6a08a79f51b69c391678de1ab9882c4fc0017c2",
    ("SELF", 3600.0): "8c6ad8af3a6ccac2afa3243d4b3be86a89ff8351faaad55f0e79b865747a6b58",
    ("SELF", 86400.0): "7158785ddb9c893b3f434ef3af9c6be2b06feda268e798c1fe28c0a0b2c6435a",
    ("REL", 60.0): "a5f0b0eb00ddccaabc54ed1afa97b9eec561851355a3634af90db20f7cd176a0",
    ("REL", 900.0): "81c5f324928185b4f75b85a80e0d9cae3477f4dc8494da7b4a95f975fae33584",
    ("REL", 3600.0): "05a13fe9fcfea001588c3b913094adbfe9c61cc6be29a732a96c84e1a82c2d24",
    ("REL", 86400.0): "c9e8437fbdc892deb429032d07a590786218c46ddf74b291a70af936a9aca39f",
}
HEAD_INITIAL = {("SELF", "intraday"): ("0aa5b483dc8d9b39", 2765), ("SELF", "daily"): ("bc56caa0befa8165", 2564),
                ("REL", "intraday"): ("85af356fd910bb92", 2845), ("REL", "daily"): ("3c17437449b08f14", 2644)}
HEAD_TRAINED = {"self": ("c64263e041179944", 12, 2765), "rel": ("a8be5fedca66e4b4", 13, 2805)}
N_OWN = 76                                        # loc_own.own_weight: 4 windows x (18 Fourier columns + 1)
# the keys this work added: the default profile states none of them (they sit at their hash-neutral defaults)
NEW_KEYS = {"net.scale_encoder_heads", "net.scale_encoder_ff_mult", "net.scale_encoder_ff_dim", "net.scale_encoder_latents",
            "net.scale_encoder_kernel", "net.scale_encoder_drop_path", "net.scale_encoder_pool_scales",
            "net.scale_encoder_shape_bound", "net.rel_hidden", "net.rel_layers", "net.rel_bound", "net.rel_dropout",
            "net.scale_dropout", "net.scale_hidden_splits", "train.rel_hidden_l2", "hpo.constraints.max_params"}


def _json(obj):
    return json.loads(json.dumps(obj, allow_nan=False))


def member_config(variant: str, bar: float, **extra) -> dict:
    return P.profile_config(variant, bar, panels=[{"name": "P-GOLD", "path": "p", "bar_seconds": bar}], split=SPLIT,
                            extra=extra or None)


def member_net(cfg: dict, bar: float, seed: int = 11, **over) -> Net:
    n_q = 5 + (4 if bar < 86400 else 0) + 3
    ncfg = NetConfig.from_dict({**cfg["net"], "cat_vocab_sizes": [3, 2, 4, 2, 2], "n_features": 12, "n_q": n_q,
                                **({"slot_season": True} if bar < 86400 else {}), **over})
    torch.manual_seed(seed)
    return Net(ncfg, lookback=64)


def initial_digest(net: Net) -> tuple:
    h, n = hashlib.sha256(), 0
    for name, t in sorted(net.state_dict().items()):
        if not name.startswith("loc_own."):
            h.update(name.encode() + t.numpy().tobytes())
            n += t.numel()
    return h.hexdigest()[:16], n


def tensor_digest(tensors) -> tuple:
    h = hashlib.sha256()
    for k in sorted(tensors):
        h.update(k.encode() + np.ascontiguousarray(tensors[k]).tobytes())
    return h.hexdigest()[:16], len(tensors), int(sum(int(t.size) for t in tensors.values()))


def resave(art, path, *, tensors=None, net=None) -> str:
    """A derived artifact file: ``art`` with other tensors and / or another ``configs["net"]`` (its own model id)."""
    configs = copy.deepcopy(art.configs)
    if net is not None:
        configs["net"] = net
    A.save_artifact(path, kind=art.kind, tensors=dict(art.tensors) if tensors is None else tensors, configs=configs,
                    scope=art.scope, calibration=art.calibration, meta=art.meta, schema="v2", v2=A.v2_fields_of(art))
    return str(path)


def numbers(rows) -> list:
    return [(r["status"], r.get("distribution"), r.get("expected_return_bps")) for r in rows]


def same_bytes(a, b, names=None) -> bool:
    names = sorted(a.tensors) if names is None else names
    return all(a.tensors[k].dtype == b.tensors[k].dtype and a.tensors[k].tobytes() == b.tensors[k].tobytes() for k in names)


def _update(parent, out, new=NEW, **extra):
    return _json(L.update(parent, out_dir=out, device="cpu", new_start=new[0], new_end=new[1],
                          old_eval_start=SPLIT["validation_start"], old_eval_end=SPLIT["validation_end"],
                          extra={"update.epochs": 1, **extra}))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("size_lifecycle")
    bars, inst = make_synthetic_bars("leadlag", N_STREAMS, N_BARS, BAR, 5)
    meta = MetaTable.from_dict(inst)
    store_dir = root / "store"
    Store.build(bars, meta, name="syn").save(store_dir)
    panels = [{"name": PANEL, "path": str(store_dir), "bar_seconds": BAR}]
    kw = dict(panels=panels, split=SPLIT, device="cpu", external=True, preset="core")
    before = L.train("REL", BAR, out_dir=root / "before", extra={**EXTRA, **BEFORE}, **kw)
    core = L.train("REL", BAR, out_dir=root / "core", extra=EXTRA, **kw)
    return {"root": root, "store": str(store_dir), "panels": panels, "kw": kw, "bars": bars, "meta": meta,
            "sids": inst["truth"]["sids"], "before": before, "core": core}


@pytest.fixture(scope="module")
def sized(world):
    """REL at about 1e6 parameters (width policy) with a relational hidden term: SELF base + relational stage."""
    return L.train("REL", BAR, out_dir=world["root"] / "sized", extra=EXTRA, size="1m", rel_size=REL_SIZE,
                   **{**world["kw"], "split": SHORT})


# =================================================================================================== the default
def test_the_default_is_the_measured_core_and_equals_the_release_before_this_work():
    assert P.DEFAULT_SIZE == P.CORE == "core"
    for variant, bar in MEMBERS:
        prof = P.release_profile(variant, bar)
        assert prof == P.release_profile(variant, bar, size="core") == P.release_profile(variant, bar, size=None, rel_size="none")
        assert (prof["net.scale_hidden"], prof["net.scale_layers"], prof["net.loc_own"]) == (32, 2, True)
        assert prof["net.scale_encoder"] == "none" and not (NEW_KEYS & set(prof)), (variant, bar)
        assert P.size_plan(variant, bar) is None and P.profile_name(variant, bar) == f"latvora1_{variant.lower()}_{bar:g}"
        cls = "daily" if bar >= 86400 else "intraday"
        # ---- with the location shift set back: the config and the initial tensors of the release before this work
        cfg = member_config(variant, bar, **BEFORE)
        assert config_hash(cfg) == HEAD_CONFIG_HASH[(variant, bar)], (variant, bar)
        assert initial_digest(member_net(cfg, bar)) == HEAD_INITIAL[(variant, cls)], (variant, bar)
        # ---- the default: the same network plus ONE zero tensor (no other tensor moved, no other key changed)
        on = member_config(variant, bar)
        assert config_hash(on) != HEAD_CONFIG_HASH[(variant, bar)] and on["net"]["loc_own"] is True
        diff = {f"{s}.{k}" for s in on for k in (on[s] if isinstance(on[s], dict) else {}) if on[s][k] != cfg[s].get(k)}
        assert diff == {"net.loc_own"}, (variant, bar, diff)
        net = member_net(on, bar)
        assert initial_digest(net) == HEAD_INITIAL[(variant, cls)]
        assert tuple(net.loc_own.own_weight.shape) == (4, 19) and not net.loc_own.own_weight.any()
        assert net.n_params() == HEAD_INITIAL[(variant, cls)][1] + N_OWN


def test_a_default_training_with_the_shift_set_back_gives_the_tensors_of_the_release_before_this_work(world):
    with legacy_self_checkpoint_replay():
        rb = L.train("REL", BAR, out_dir=world["root"] / "legacy_before", extra={**EXTRA, **BEFORE}, **world["kw"])
    a_self, a_rel = load_artifact(rb["artifacts"]["self"]), load_artifact(rb["artifacts"]["rel"])
    with np.load(LIFECYCLE_REFERENCE, allow_pickle=False) as archive:
        for variant, artifact in (("self", a_self), ("rel", a_rel)):
            expected = reference_tensors(archive, f"size_{variant}", "tensors")
            assert tensor_digest(expected) == HEAD_TRAINED[variant]
            assert_reference_tensors(artifact.tensors, expected)


def test_fresh_default_training_keeps_the_location_shift_and_frozen_base_contract(world):
    rb, rc = world["before"], world["core"]
    a_self, a_rel = load_artifact(rb["artifacts"]["self"]), load_artifact(rb["artifacts"]["rel"])
    assert "loc_own" not in a_self.configs["net"] and rb["profile"] == rc["profile"] == "latvora1_rel_3600"
    # the default profile: the same tensor names plus the location weight; the reports carry the real counts
    c_self, c_rel = load_artifact(rc["artifacts"]["self"]), load_artifact(rc["artifacts"]["rel"])
    assert set(c_self.tensors) - set(a_self.tensors) == {"loc_own.own_weight"} == set(c_rel.tensors) - set(a_rel.tensors)
    assert c_self.configs["net"]["loc_own"] is True
    assert "scale_hidden" not in c_self.configs["net"]         # at its default (32): a stored config does not carry it
    ps, pr = rc["steps"]["self"]["params"], rc["steps"]["rel"]["params"]
    n_self = HEAD_TRAINED["self"][2] + N_OWN
    assert ps["total"] == ps["trainable"] == rc["steps"]["self"]["n_params"] == n_self and ps["frozen"] == 0
    assert set(ps["blocks"]) == {"head", "scale_branch", "loc_own"} and ps["blocks"]["loc_own"] == N_OWN
    assert sum(ps["blocks"].values()) == n_self
    n_rel = HEAD_TRAINED["rel"][2] + N_OWN
    assert pr["total"] == rc["steps"]["rel"]["n_params"] == n_rel and pr["blocks"]["xs"] == n_rel - n_self == 40
    assert (pr["trainable"], pr["frozen"]) == (40, n_self)                       # the relational stage: the base is frozen
    assert (pr["stages"]["relational"]["trainable"], pr["stages"]["relational"]["frozen"]) == (40, n_self)
    assert pr["stages"]["base"]["trainable"] == n_self and pr["stages"]["joint"]["trainable"] == n_rel
    assert pr["never_read"] == {"xs.B[0]": 20}
    assert "sized" not in rc and rc["measured_member"] is True


# =================================================================================================== L25
@pytest.mark.parametrize("variant, bar", MEMBERS)
def test_the_location_shift_is_zero_at_the_start_in_every_member_and_bounded(variant, bar):
    cfg = member_config(variant, bar)
    on, off = member_net(cfg, bar), member_net(cfg, bar, loc_own=False)
    so, sf = on.state_dict(), off.state_dict()
    assert set(so) - set(sf) == {"loc_own.own_weight"} and all(torch.equal(so[k], sf[k]) for k in sf)
    tb = random_batch(on.cfg, 96, 64, 3, seed=7, pair_window=128)
    for mode in (False, True):                             # inference and training mode: the zero-location network, bit for bit
        on.train(mode), off.train(mode)
        with torch.no_grad():
            a, b = on(tb), off(tb)
        assert all(a[k].numpy().tobytes() == b[k].numpy().tobytes() for k in OUT), (variant, bar, mode)
    on.eval()

    def mean(net):
        with torch.no_grad():
            o = net(tb)
        return (torch.softmax(o["logits"], -1) * o["mu"]).sum(-1)

    assert float(mean(on).abs().max()) < 1e-6              # no location: the mixture mean is 0
    with torch.no_grad():
        on.loc_own.own_weight[:, -1] = 0.2                 # the constant column: a shift that follows the own returns
    m = mean(on)
    assert float(m.min()) < -0.05 and float(m.max()) > 0.05
    assert bool((m[:, :1] == m).all())                     # a constant basis weight: the same shift at every (d, h)
    with torch.no_grad():
        on.loc_own.own_weight.fill_(1e4)                   # the guard: whatever the weights, |location| <= net.mu_bound
        o = on(tb)
    assert all(bool(torch.isfinite(o[k]).all()) for k in OUT)
    assert float(mean(on).abs().max()) <= float(on.cfg.mu_bound) * (1 + 1e-5)
    # the weight receives gradient from the start (the read-out is the weight itself, not a product of two zeros)
    on2 = member_net(cfg, bar).train()
    batch_loss(on2, tb)[0].backward()
    assert bool(on2.loc_own.own_weight.grad.abs().sum() > 0)


def test_signed_expected_return_through_predict_and_from_a_feature_state(world, tmp_path):
    rc = world["core"]
    art = load_artifact(rc["artifacts"]["self"])
    assert art.configs["net"]["loc_own"] is True and art.tensors["loc_own.own_weight"].shape == (4, 19)
    asofs = ["2015-03-02T06:00:00+00:00", "2015-03-03T18:00:00+00:00", ASOF]

    def rows(path, asof, **kw):
        r = L.predict(path, world["store"], world["sids"], asof=asof, queries=QS, device="cpu", issued_at=asof, **kw)
        assert r["status"] == {"OK": len(world["sids"]) * len(QS)}
        return r["rows"]

    # ---- a zero weight IS the zero-location model, bit for bit; and that model never expects a loss
    zero = {k: (np.zeros_like(v) if k == "loc_own.own_weight" else v) for k, v in art.tensors.items()}
    p_zero = resave(art, tmp_path / "zero.rmf", tensors=zero)
    net_off = dataclasses.replace(NetConfig.from_dict(art.configs["net"]), loc_own=False).to_dict()
    p_off = resave(art, tmp_path / "off.rmf", tensors={k: v for k, v in art.tensors.items() if k != "loc_own.own_weight"},
                   net=net_off)
    assert "loc_own.own_weight" not in load_artifact(p_off).tensors and "loc_own" not in net_off
    for asof in asofs:
        z, o = rows(p_zero, asof), rows(p_off, asof)
        assert numbers(z) == numbers(o) and all(r["expected_return_bps"] >= 0.0 for r in z)
    # ---- a non-zero weight: negative as well as positive expected returns
    w = np.zeros_like(art.tensors["loc_own.own_weight"])
    w[:, -1] = 0.3                                          # the constant column of the query basis: momentum on own returns
    p_sig = resave(art, tmp_path / "signed.rmf", tensors={**art.tensors, "loc_own.own_weight": w})
    signed = [r for asof in asofs for r in rows(p_sig, asof)]
    er = np.array([r["expected_return_bps"] for r in signed])
    assert er.size == 3 * len(world["sids"]) * len(QS) and (er < 0).sum() >= 5 and (er > 0).sum() >= 5
    assert er.min() < -1.0 and er.max() > 1.0 and np.isfinite(er).all()
    med = np.array([r["median_return_bps"] for r in signed])
    p_up = np.array([r["p_up"] for r in signed])
    assert (med < 0).any() and (med > 0).any() and p_up.min() < 0.5 < p_up.max()
    # ---- the trained weight itself: finite, and the trained model serves
    assert np.isfinite(art.tensors["loc_own.own_weight"]).all() and rows(rc["artifacts"]["self"], ASOF)
    # ---- the state path (a serving process that holds a FeatureState instead of the store): the same numbers
    asof_ns = iso_to_ns(ASOF)
    cut = Store.build(world["bars"][world["bars"]["available_at"] <= asof_ns], world["meta"], name="cut")
    qs = [api.Query(*q) for q in QS]
    kw = dict(asof=asof_ns, queries=qs, device="cpu", issued_at=asof_ns)
    cold = api.predict(p_sig, cut, world["sids"], None, **kw)
    state = FeatureState.from_store(cut, FeatureConfig(**art.configs["feature"]), tail_bars=256)
    warm = api.predict(p_sig, None, world["sids"], None, state=state, **kw)
    assert [p.status for p in warm] == [p.status for p in cold] == ["OK"] * len(cold)
    for a, b in zip(warm, cold):
        assert a.numbers["expected_return_bps"] == pytest.approx(b.numbers["expected_return_bps"], rel=1e-5, abs=1e-6)
    assert any(p.numbers["expected_return_bps"] < 0 for p in warm)             # a negative expectation from the state too


def test_the_location_weight_is_part_of_the_frozen_base_and_an_older_model_adopts_it_by_growth(world, tmp_path):
    rc, rb = world["core"], world["before"]
    c_self, c_rel = load_artifact(rc["artifacts"]["self"]), load_artifact(rc["artifacts"]["rel"])
    # REL = the SELF base byte for byte (the location weight included) + the loading
    assert set(c_rel.tensors) - set(c_self.tensors) == {"xs.B"} and same_bytes(c_self, c_rel, sorted(c_self.tensors))
    assert c_rel.base_model_id == c_self.model_id
    # without context the REL forecast is the SELF forecast, the location shift included
    kw = dict(asof=ASOF, queries=QS, device="cpu", issued_at=ASOF, context=[])
    p_self = L.predict(rc["artifacts"]["self"], world["store"], world["sids"][:3], **kw)
    p_rel = L.predict(rc["artifacts"]["rel"], world["store"], world["sids"][:3], **kw)
    assert numbers(p_self["rows"]) == numbers(p_rel["rows"]) and p_rel["status"] == {"OK": 9}
    # a model trained before the element existed in the release: update.grow adds the one zero tensor
    old = rb["artifacts"]["self"]
    with pytest.raises(Exception, match="update.grow"):                        # not without saying so
        _update(old, tmp_path / "refused", **{"net.loc_own": True})
    up = _update(old, tmp_path / "grown", **{"update.grow": True, "net.loc_own": True})
    g = up["growth"]
    assert g["new_tensors"] == ["loc_own.own_weight"] and g["net_keys"] == ["loc_own"] and "widened" not in g
    assert g["epoch0_equals_parent"]["new"]["equal"] is True and g["epoch0_equals_parent"]["old"]["equal"] is True
    assert g["epoch0_equals_parent"]["new"]["max_abs_diff"] == 0.0 and up["outcome"] in ("updated", "parent_kept")
    if up["outcome"] == "updated":
        child = load_artifact(up["artifact_path"])
        assert child.configs["net"]["loc_own"] is True and child.parent_model_id == load_artifact(old).model_id
    # Stage C freezes the SELF base. A separate explicit-core fine-tune includes L25 (release 1.0).
    ft = _json(L.fine_tune(rc["artifacts"]["self"], out_dir=tmp_path / "ft_core", device="cpu", trainable="core",
                           what_is_new="two more epochs of the explicit blocks", extra={"update.epochs": 2}))
    assert ft["outcome"] in ("fine_tuned", "parent_kept")
    trainable = set(ft["trainable"]["tensors"])
    assert "loc_own.own_weight" in trainable
    if ft["outcome"] == "fine_tuned":
        child = load_artifact(ft["artifact_path"])
        assert child.tensors.keys() == c_self.tensors.keys()
        assert same_bytes(c_self, child, sorted(c_self.tensors.keys() - trainable))
        assert not same_bytes(c_self, child, sorted(trainable))


# =================================================================================================== sized: train / resume
def test_a_sized_training_reports_the_real_counts_of_the_network_it_built(world, sized):
    rep = _json(sized)
    assert rep["profile"] == P.profile_name("REL", BAR, "1m", REL_SIZE) == "latvora1_rel_3600_1m_relw8"
    assert rep["sized"] is True and rep["measured"] is False and rep["measured_member"] is False
    assert rep["size"] == "1m" and rep["policy"] == "width" and "memoris" in rep["statement_size"]
    dims = {"n_groups": 2, "n_classes": 2}                 # the synthetic store: one market, one asset class (+ UNKNOWN)
    plan_self = L.plan("SELF", BAR, "1m", dims=dims, preset="core")
    plan_rel = L.plan("REL", BAR, "1m", rel_size=REL_SIZE, dims=dims, preset="core")
    assert plan_self["equals_closed_form"] is True and plan_rel["equals_closed_form"] is True
    assert plan_self["within_tolerance"] is True and abs(plan_self["built"]["total"] - 1_000_000) <= 20_000
    a_self, a_rel = load_artifact(rep["artifacts"]["self"]), load_artifact(rep["artifacts"]["rel"])
    ps, pr = rep["steps"]["self"]["params"], rep["steps"]["rel"]["params"]
    # the training's counts = the plan's built network = the stored tensors
    assert ps["total"] == plan_self["built"]["total"] == tensor_digest(a_self.tensors)[2] == rep["steps"]["self"]["n_params"]
    assert ps["blocks"] == plan_self["built"]["blocks"] and ps["trainable"] == ps["total"]
    assert pr["total"] == plan_rel["built"]["total"] == tensor_digest(a_rel.tensors)[2]
    assert pr["blocks"] == plan_rel["built"]["blocks"] and pr["stages"] == plan_rel["built"]["stages"]
    n_xs = pr["blocks"]["xs"]
    assert (pr["trainable"], pr["frozen"]) == (n_xs, ps["total"]) and rep["steps"]["rel"]["n_params_added"] == n_xs
    assert pr["never_read"] == {"xs.B[0]": 20, "xs.R[0]": 8 * 5}
    width = a_self.configs["net"]["scale_hidden"]
    assert width == plan_self["keys"]["net.scale_hidden"] and 900 < width < 1100
    assert a_rel.configs["net"]["rel_hidden"] == 8 and a_rel.configs["net"]["rel_layers"] == plan_rel["keys"]["net.rel_layers"]
    # training.json and inspect carry the same counts
    tj = json.loads((Path(rep["steps"]["self"]["out_dir"]) / "training.json").read_text(encoding="utf-8"))
    assert tj["params"]["total"] == tj["n_params"] == ps["total"] and tj["params"]["parts"] == plan_self["built"]["parts"]
    info = _json(L.inspect(rep["artifacts"]["rel"]))
    assert info["n_params"] == pr["total"] and info["params"]["blocks"] == pr["blocks"]
    assert info["net"]["scale_hidden"] == width and info["net"]["rel_hidden"] == 8
    # the trained config is the sized profile's config; the regularisation that travels with the size is in it
    cfg = json.loads((Path(rep["steps"]["self"]["out_dir"]) / "config.json").read_text(encoding="utf-8"))
    profile_kw = {**world["kw"], "split": SHORT}
    assert profile_kw.pop("preset") == "core"  # profile_config builds the core profile.
    assert cfg == P.profile_config("SELF", BAR, size="1m", dims=dims, extra=EXTRA, **profile_kw)
    assert (cfg["net"]["scale_dropout"], cfg["train"]["param_groups"], cfg["train"]["weight_decay"]) == (0.2, "structured", 0.05)
    # REL at size: the SELF base byte for byte + the relational tensors; without context it IS the base
    assert same_bytes(a_self, a_rel, sorted(a_self.tensors))
    assert {k for k in a_rel.tensors if k not in a_self.tensors} == {k for k in a_rel.tensors if k.startswith("xs.")}
    kw = dict(asof=ASOF, queries=QS, device="cpu", issued_at=ASOF, context=[])
    p_self = L.predict(rep["artifacts"]["self"], world["store"], world["sids"][:3], **kw)
    p_rel = L.predict(rep["artifacts"]["rel"], world["store"], world["sids"][:3], **kw)
    assert p_rel["status"] == {"OK": 9} and numbers(p_self["rows"]) == numbers(p_rel["rows"])
    market = rep["steps"]["rel"]["markets"]["24x7"]
    with_ctx = L.predict(rep["artifacts"]["rel"], world["store"], world["sids"][:3], asof=ASOF, queries=QS, device="cpu",
                         issued_at=ASOF)
    assert (numbers(with_ctx["rows"]) == numbers(p_rel["rows"])) == (not market["trained"])


def test_an_interrupted_sized_run_resumes_to_the_same_models(world, sized, tmp_path):
    out = tmp_path / "sized2"
    first = L.train("REL", BAR, out_dir=out, extra=EXTRA, size="1m", rel_size=REL_SIZE, hooks={"stop_after_epoch": 1},
                    **{**world["kw"], "split": SHORT})
    assert first["interrupted"] is True and first["artifact"] is None
    done = _json(L.resume(out, "cpu"))
    assert done["interrupted"] is False and done["profile"] == sized["profile"]
    assert done["base_model_id"] == sized["base_model_id"] and done["model_id"] == sized["model_id"]
    a, b = load_artifact(done["artifacts"]["rel"]), load_artifact(sized["artifacts"]["rel"])
    assert same_bytes(a, b) and set(a.tensors) == set(b.tensors)


def test_fine_tune_update_and_bundle_of_a_sized_model(world, sized, tmp_path):
    base = sized["artifacts"]["self"]
    parent = load_artifact(base)
    ft = _json(L.fine_tune(base, out_dir=tmp_path / "ft", device="cpu", what_is_new="one more epoch",
                           extra={"update.epochs": 1, "update.lr": 0.0005}))
    assert ft["outcome"] in ("fine_tuned", "parent_kept") and ft["parent_model_id"] == parent.model_id
    if ft["outcome"] == "fine_tuned":
        child = load_artifact(ft["artifact_path"])
        assert child.configs["net"] == parent.configs["net"] and tensor_digest(child.tensors)[1:] == tensor_digest(parent.tensors)[1:]
    up = _update(base, tmp_path / "up", new=NEW_SHORT)
    assert up["outcome"] in ("updated", "parent_kept") and up["parent_unchanged"] is True and "growth" not in up
    assert load_artifact(base).model_id == parent.model_id
    # the relational block of the sized REL model alone: only xs.* may move.  (The trainer refuses train.dedupe_bars for a
    # network that reads context -- an event anchor is no duplicate there -- so the facade switches it off for a REL
    # continuation by itself, latvora.continuation_keys, and reports it; an explicit choice stays the caller's.)
    rel = sized["artifacts"]["rel"]
    cfg_rel = json.loads((Path(sized["out_dir"]) / "latvora.json").read_text(encoding="utf-8"))["config_rel"]
    assert cfg_rel["train"]["dedupe_bars"] is True
    f0 = _json(L.fine_tune(rel, out_dir=tmp_path / "ft_rel0", device="cpu", trainable="rel", config=cfg_rel,
                           what_is_new="the facade sets the path's keys", extra={"update.epochs": 1}))
    assert f0["outcome"] in ("fine_tuned", "parent_kept") and f0["path_keys"] == {"train.dedupe_bars": False}
    with pytest.raises(Exception, match="dedupe_bars"):                      # the trainer's own rule is unchanged
        L.fine_tune(rel, out_dir=tmp_path / "ft_rel1", device="cpu", trainable="rel", config=cfg_rel, what_is_new="refused",
                    extra={"update.epochs": 1, "train.dedupe_bars": True})
    fr = _json(L.fine_tune(rel, out_dir=tmp_path / "ft_rel", device="cpu", trainable="rel", config=cfg_rel,
                           what_is_new="the relational block alone",
                           extra={"update.epochs": 1, "update.lr": 0.001, "train.dedupe_bars": False}))
    assert fr["outcome"] in ("fine_tuned", "parent_kept")
    if fr["outcome"] == "fine_tuned":
        p, c = load_artifact(rel), load_artifact(fr["artifact_path"])
        assert same_bytes(p, c, [k for k in p.tensors if not k.startswith("xs.")])
    # a bundle of the sized member predicts
    bpath = tmp_path / "bundle.json"
    b = _json(L.make_bundle([base], bpath))
    assert b["ok"] is True and b["members"][0]["model_id"] == parent.model_id
    pb = _json(L.predict_bundle(bpath, {BAR: world["store"]}, [s.split("@")[0] for s in world["sids"][:2]], asof=ASOF,
                                horizon_seconds=[3600.0, 14400.0], device="cpu", issued_at=ASOF))
    assert pb["status"] == {"OK": 4}


def test_the_encoder_allocation_trains_with_its_staged_fit(world, tmp_path):
    rep = _json(L.train("SELF", BAR, out_dir=tmp_path / "bal", size=40_000, policy="balanced",
                        extra={**EXTRA, "train.max_epochs": 3}, **world["kw"]))
    assert rep["policy"] == "balanced" and rep["interrupted"] is False and rep["profile"] == "latvora1_self_3600_40k_balanced"
    art = load_artifact(rep["artifact"])
    net = art.configs["net"]
    assert net["scale_encoder"] == "transformer" and net["scale_encoder_shape"] is True
    assert "scale_hidden" not in net                       # the MLP stays the core's 2 x 32 (a default is not stored)
    p = rep["params"]
    plan = L.plan("SELF", BAR, 40_000, policy="balanced", dims={"n_groups": 2, "n_classes": 2}, preset="core")
    assert p["total"] == plan["built"]["total"] == tensor_digest(art.tensors)[2] and abs(p["total"] - 40_000) <= 800
    assert p["blocks"]["scale_encoder"] > 0.9 * p["total"]
    cfg = json.loads((Path(rep["out_dir"]) / "config.json").read_text(encoding="utf-8"))
    assert (cfg["train"]["stage_a_epochs"], cfg["train"]["anchor_l2"], cfg["train"]["param_groups"]) == (2, 0.001, "structured")
    assert 0 < p["stage_a_trainable"] < p["total"]         # stage A: the explicit blocks only; then everything
    r = L.predict(rep["artifact"], world["store"], world["sids"][:2], asof=ASOF, queries=QS, device="cpu", issued_at=ASOF)
    assert r["status"] == {"OK": 6}
    # continuing it: a staged fit is a training from scratch, so a continuation runs unstaged, anchored to its parent
    ft = _json(L.fine_tune(rep["artifact"], out_dir=tmp_path / "bal_ft", device="cpu", what_is_new="one more epoch",
                           extra={"update.epochs": 1}))
    up = _update(rep["artifact"], tmp_path / "bal_up", new=NEW_SHORT)
    assert ft["outcome"] in ("fine_tuned", "parent_kept") and up["outcome"] in ("updated", "parent_kept")
    for child in (ft.get("artifact_path"), up.get("artifact_path")):
        if child:
            assert load_artifact(child).configs["net"] == net


def test_ten_million_parameters_train_are_stored_and_predict(world, tmp_path):
    # a few steps and a short selection slice: a 1e7-parameter step on the CPU costs seconds
    short = {"train_start": "2015-02-14T00:00:00+00:00", "train_end": "2015-02-20T00:00:00+00:00",
             "validation_start": "2015-02-20T00:00:00+00:00", "validation_end": "2015-02-24T00:00:00+00:00"}
    rep = _json(L.train("SELF", BAR, out_dir=tmp_path / "ten", size="10m", panels=world["panels"], split=short, device="cpu",
                        external=True, preset="core", extra={**EXTRA, "train.max_epochs": 1}))
    p = rep["params"]
    assert rep["interrupted"] is False and 9_800_000 <= p["total"] <= 10_200_000 and p["trainable"] == p["total"]
    art = load_artifact(rep["artifact"])
    assert tensor_digest(art.tensors)[2] == p["total"] and art.configs["net"]["scale_hidden"] > 3000
    cfg = json.loads((Path(rep["out_dir"]) / "config.json").read_text(encoding="utf-8"))
    assert cfg["hpo"]["constraints"]["max_params"] == 0    # above the schema default of 5 000 000: no ceiling for this profile
    assert cfg["train"]["lr"] < P.release_profile("SELF", BAR)["train.lr"]       # the step shrinks with the width
    info = L.inspect(rep["artifact"])
    assert info["n_params"] == p["total"] and info["integrity_ok"] is True
    r = L.predict(rep["artifact"], world["store"], world["sids"][:2], asof=ASOF, queries=QS, device="cpu", issued_at=ASOF)
    assert r["status"] == {"OK": 6}


# =================================================================================================== growth
def test_growth_from_the_core_to_a_sized_network_starts_bit_equal(world, tmp_path):
    rc = world["core"]
    base = rc["artifacts"]["self"]
    parent = load_artifact(base)

    def proven(up):
        chk = up["growth"]["epoch0_equals_parent"]
        return all(chk[b]["equal"] is True and chk[b]["max_abs_diff"] == 0.0 and chk[b]["rows"] > 500 for b in ("new", "old"))

    # ---- L37: the scale MLP widened 32 -> 1024, declared by the block-wise evaluation
    wide = {"update.grow": True, "net.scale_hidden": 1024, "net.scale_hidden_splits": [32]}
    with pytest.raises(Exception, match="update.grow admits only"):            # undeclared: refused as before this work
        _update(base, tmp_path / "w0", **{"update.grow": True, "net.scale_hidden": 1024})
    with pytest.raises(Exception, match="block structure"):                    # declared at another width
        _update(base, tmp_path / "w1", **{**wide, "net.scale_hidden_splits": [16]})
    with pytest.raises(Exception, match="grow_trainable='new' is refused with a widened"):
        _update(base, tmp_path / "w2", **{**wide, "update.grow_trainable": "new", "net.scale_encoder": "summary"})
    up = _update(base, tmp_path / "wide", new=NEW_SHORT, **wide)
    g = up["growth"]
    assert proven(up) and g["net_keys"] == ["scale_hidden", "scale_hidden_splits"] and g["new_tensors"] == []
    assert g["widened"]["scale_branch.mlp.2.weight"] == [[32, 32], [1024, 1024]]
    assert g["widened"]["scale_branch.out.weight"] == [[1, 32], [1, 1024]] and len(g["widened"]) == 5
    assert up["settings"]["grow"]["widened"] == g["widened"] and up["outcome"] in ("updated", "parent_kept")
    if up["outcome"] == "updated":
        child = load_artifact(up["artifact_path"])
        assert child.configs["net"]["scale_hidden"] == 1024 and list(child.configs["net"]["scale_hidden_splits"]) == [32]
        assert tensor_digest(child.tensors)[2] > 1_000_000 and child.parent_model_id == parent.model_id
        # a widened model keeps its blocks: it is continued as it is, and widened again only on top of them
        again = _json(L.fine_tune(up["artifact_path"], out_dir=tmp_path / "wide2", device="cpu",
                                  what_is_new="one more epoch of the widened model", extra={"update.epochs": 1}))
        assert again["outcome"] in ("fine_tuned", "parent_kept") and again["parent_model_id"] == child.model_id
        # (the child's own config carries update.grow: nothing is left to grow, and the proof holds trivially)
        assert again["growth"]["net_keys"] == [] and again["growth"]["new_tensors"] == [] and "widened" not in again["growth"]
    # ---- L34: an encoder block with sizes that were constants before this work
    enc = _update(base, tmp_path / "enc", **{"update.grow": True, "net.scale_encoder": "transformer",
                                              "net.scale_encoder_width": 16, "net.scale_encoder_depth": 2,
                                              "net.scale_encoder_heads": 2, "net.scale_encoder_ff_dim": 40,
                                              "net.scale_encoder_latents": 4, "net.scale_encoder_drop_path": 0.1})
    assert proven(enc) and all(k.startswith("scale_encoder.") for k in enc["growth"]["new_tensors"])
    assert {"scale_encoder", "scale_encoder_heads", "scale_encoder_ff_dim", "scale_encoder_latents"} <= set(enc["growth"]["net_keys"])
    # ---- L36: the relational hidden term added to a linear REL model; only the new tensors train
    rel = rc["artifacts"]["rel"]
    cfg_rel = json.loads((Path(rc["out_dir"]) / "latvora.json").read_text(encoding="utf-8"))["config_rel"]
    fr = _json(L.fine_tune(rel, out_dir=tmp_path / "rel_hidden", device="cpu", config=cfg_rel,
                           what_is_new="the relational hidden term",
                           extra={"update.epochs": 2, "update.lr": 0.001, "update.grow": True, "update.grow_trainable": "new",
                                  "net.rel_hidden": 8, "net.rel_layers": 2, "net.rel_dropout": 0.1,
                                  "train.dedupe_bars": False}))
    g = fr["growth"]
    assert g["epoch0_equals_parent"]["selection"]["equal"] is True and g["epoch0_equals_parent"]["selection"]["max_abs_diff"] == 0.0
    assert sorted(g["new_tensors"])[0] == "xs.R" and all(k.startswith(("xs.R", "xs.trunk.")) for k in g["new_tensors"])
    assert g["net_keys"] == ["rel_hidden", "rel_layers"] and fr["outcome"] in ("fine_tuned", "parent_kept")
    if fr["outcome"] == "fine_tuned":
        p, c = load_artifact(rel), load_artifact(fr["artifact_path"])
        assert same_bytes(p, c, sorted(p.tensors)) and c.configs["net"]["rel_hidden"] == 8


# =================================================================================================== new resolution
def test_a_sized_member_of_another_resolution_starts_from_the_explicit_core_of_a_core_parent(world, tmp_path):
    bar = 900.0
    bars, inst = make_synthetic_bars("leadlag", N_STREAMS, 2300, bar, 5)                    # 2015-01-01 .. 2015-01-24
    store = Store.build(bars, MetaTable.from_dict(inst), name="syn15")
    split = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-01-16T00:00:00+00:00",
             "validation_start": "2015-01-16T00:00:00+00:00", "validation_end": "2015-01-21T00:00:00+00:00"}
    cfg = P.profile_config("SELF", bar, panels=[{"name": PANEL, "path": "unused", "bar_seconds": bar}], split=split,
                           device="cpu", external=True, extra=EXTRA, size="w256", dims={"n_groups": 2, "n_classes": 2})
    parent = world["core"]["artifacts"]["self"]
    seed = adapt.init_from_resolution(parent, cfg, device="cpu", store=store)
    rep = seed["report"]
    p = load_artifact(parent)
    assert rep["parent_bar_seconds"] == BAR and rep["bar_seconds"] == bar and rep["trained"] is False
    assert {"scale_branch.skip_w", "scale_branch.slot_w", "head.shape_lin.weight"} <= set(rep["copied"])
    for name in rep["copied"]:
        assert seed["init_tensors"][name].tobytes() == p.tensors[name].tobytes()
    # the body is the sized member's own (a 256-wide MLP at its initial values); the location weight (L25, an explicit
    # zero-initialised term: trainer.EXPLICIT_NAMES) is transferred with the other explicit blocks
    assert seed["init_tensors"]["scale_branch.mlp.0.weight"].shape[0] == 256
    assert "loc_own.own_weight" in rep["copied"]
    wts, _ = L.protocol_weights(cfg)
    out = adapt.train_new_resolution(parent, cfg, tmp_path / "m15", device="cpu", store=store, weights=wts)
    assert out["resolution_init"]["copied"] == rep["copied"] and out["params"]["total"] == out["n_params"] > 60_000
    if out["artifact_path"] is not None:
        child = load_artifact(out["artifact_path"])
        assert child.parent_model_id == p.model_id and child.update_kind == "resolution_init"
        assert child.configs["net"]["scale_hidden"] == 256
    else:
        assert out["initial_kept"] is True
    # the encoder allocation plans a staged fit, which is a training from the untrained start: with a transferred start
    # the trainer refuses it, and the member is trained unstaged (train.stage_a_epochs=0)
    kw = dict(panels=[{"name": PANEL, "path": "unused", "bar_seconds": bar}], split=split, device="cpu", external=True,
              size=40_000, policy="balanced", dims={"n_groups": 2, "n_classes": 2})
    with pytest.raises(Exception, match="stage_a_epochs"):
        adapt.train_new_resolution(parent, P.profile_config("SELF", bar, extra=EXTRA, **kw), tmp_path / "b0", device="cpu",
                                   store=store, weights=wts)
    enc = adapt.train_new_resolution(parent, P.profile_config("SELF", bar, extra={**EXTRA, "train.stage_a_epochs": 0}, **kw),
                                     tmp_path / "b1", device="cpu", store=store, weights=wts)
    assert enc["params"]["blocks"]["scale_encoder"] > 30_000 and enc["resolution_init"]["copied"] == rep["copied"]
    # what the transfer takes by name: the explicit blocks; neither a body nor a read-out that means nothing without one
    assert [adapt._is_explicit(n) for n in ("scale_branch.skip_w", "xs.B", "xs.R", "xs.trunk.first.weight",
                                            "loc_own.own_weight", "scale_branch.mlp.0.weight")] == [
        True, True, False, False, True, False]


# =================================================================================================== HPO / CLI
def test_the_pilot_hpo_objective_has_no_parameter_ceiling_at_zero(hpo_stores, tmp_path):  # noqa: F811
    fn, _ = fake_train(lambda c: 0.5, n_params=lambda c: 10 ** 7)          # a trial whose network has 1e7 parameters
    kw = dict(n_trials=1, enqueue=[{"train.lr": 1e-3}], train_fn=fn)
    capped = make_cfg(hpo_stores["A"], lr_space(1e-3, 2e-3))
    assert capped["hpo"]["constraints"]["max_params"] == 5_000_000         # the schema default did not move
    pilot_study(capped, tmp_path / "capped", **kw)
    row = by_trial(tmp_path / "capped")[0]
    assert row["state"] == "infeasible" and row["reason"] == "constraint: max_params (measured 10000000 > limit 5000000)"
    free = make_cfg(hpo_stores["A"], lr_space(1e-3, 2e-3),
                    constraints={"max_params": 0, "max_vram_bytes": 8_000_000_000, "max_coverage_err": 0.05})
    pilot_study(free, tmp_path / "free", **kw)                               # 0 = no limit
    row = by_trial(tmp_path / "free")[0]
    assert row["state"] == "complete" and row["n_params"] == 10 ** 7 and row["rank"] == 1
    con = json.loads(row["constraints"])
    assert con["limits"]["max_params"] is None and con["evaluated"]["max_params"] is False and con["feasible"] is True
    meta = json.loads((tmp_path / "free" / "study.json").read_text(encoding="utf-8"))
    assert meta["identity"]["constraints"]["max_params"] is None
    assert hpo.OBJECTIVE_PILOT in (meta["identity"].get("objective"), meta.get("objective"), hpo.OBJECTIVE_PILOT)
    # a sized profile above the default ceiling carries the key itself
    assert P.release_profile("SELF", BAR, size="10m")["hpo.constraints.max_params"] == 0
    assert "hpo.constraints.max_params" not in P.release_profile("SELF", BAR, size="1m")


def test_the_command_line_plans_a_size_and_takes_the_size_options(capsys):
    spec = importlib.util.spec_from_file_location("_rmf_script_latvora_size_test", SCRIPT)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    with pytest.raises(SystemExit) as exc:
        cli.main(["plan", "--help"])
    assert exc.value.code == 0 and "--size" in capsys.readouterr().out
    assert cli.main(["plan", "--variant", "REL", "--bar-seconds", "3600", "--preset", "core",
                     "--size", "1m", "--rel-size", "default"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == _json(L.plan("REL", 3600.0, "1m", rel_size="default", preset="core"))
    assert out["sized"] is True and out["measured"] is False and out["equals_closed_form"] is True
    assert out["built"]["total"] == out["closed_form"]["total"] and abs(out["base_params"] - 1_000_000) <= 20_000
    assert out["built"]["stages"]["relational"]["trainable"] == out["built"]["blocks"]["xs"]
    assert cli.main(["plan", "--variant", "SELF", "--bar-seconds", "86400", "--preset", "core"]) == 0
    core = json.loads(capsys.readouterr().out)
    assert core["sized"] is False and core["size"] == "core" and core["built"]["total"] == 2564 + N_OWN
    assert cli.main(["plan", "--variant", "SELF", "--bar-seconds", "3600", "--preset", "core", "--size", "10m", "--policy", "balanced",
                     "--no-build"]) == 0
    nb = json.loads(capsys.readouterr().out)
    assert "built" not in nb and nb["policy"] == "balanced" and abs(nb["closed_form"]["total"] - 10_000_000) <= 200_000
    assert cli.main(["profile", "--variant", "SELF", "--bar-seconds", "3600", "--preset", "core", "--size", "w1024"]) == 0
    pr = json.loads(capsys.readouterr().out)
    assert pr["name"] == "latvora1_self_3600_w1024" and pr["measured"] is False and pr["overrides"]["net.scale_hidden"] == 1024
    assert cli.main(["hpo-space", "--variant", "SELF", "--bar-seconds", "3600", "--preset", "core", "--size", "1m"]) == 0
    assert json.loads(capsys.readouterr().out)["constraints"] == {"max_params": None}
    assert cli.main(["plan", "--variant", "SELF", "--bar-seconds", "3600", "--size", "nonsense"]) == 2
    assert "error" in json.loads(capsys.readouterr().out)
