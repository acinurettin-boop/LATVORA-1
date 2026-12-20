"""the REL acceptance policy carried through every continuation (``rmf/rel_acceptance.py``)
and the honest-admission options of stage C (``train.rel_gate_holdout``, ``train.rel_min_group_days``;
``rmf/relational.py``).  CPU; the synthetic three-market daily panel of ``test_relational_gate`` (``GA`` a stable common
factor, ``GF`` a factor that flips sign, ``GN`` none) on a shorter split, so that newer bars remain for an update.

G2 under test: stage C writes a policy (``admitted`` / ``rejected`` / ``unsupported`` with the evidence) into the
artifact's meta, consistent with the stored loadings; a load restores it, an artifact written before the policy has it
inferred (from the stored admitted list, else from the non-zero loadings); every warm start -- fine-tune (all, rel, core),
update (all, core), growth by the hidden term, a new member from ``init_from_resolution``, a resumed fine-tune, the facade
-- keeps the rows of every market that is not admitted, and the relational contribution of such a market, EXACTLY at the
stored values (zero) while an admitted market's loading keeps training; without the policy (the code before) the same
fine-tune moves a rejected loading; a fine-tune that names a rejected market in ``rows=`` is refused; a REL artifact
without an admitted market keeps every relational tensor at zero through every continuation; a new stage-C run (the
re-admission path) changes the decision.

G4 under test: the keys are hash-neutral at their defaults; with ``train.rel_gate_holdout`` the SELF stage trains and
selects on anchors outside the held-out tail (labels purged at its start), stage C fits on the prefix and decides on the
tail only, and the stored loadings are the scored ones; a SELF parent that saw the tail is refused; the day rule counts
distinct days.
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch

from rmf import adapt, latvora as L, rel_acceptance as RA, relational as R, trainer, update
from rmf.artifact import load_artifact, save_artifact, v2_fields_of
from rmf.config import HASH_NEUTRAL_DEFAULTS, config_hash, iso_to_ns, load_config
from rmf.models.net import Net, NetConfig
from rmf.models.xs import group_day_counts, trainable_groups
from test_relational_gate import build_store, gate_parts
from test_relational_training import REL_KEYS, WEIGHTS, self_cfg

SPLIT_A = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2016-01-01T00:00:00+00:00",
           "validation_start": "2016-01-01T00:00:00+00:00", "validation_end": "2016-05-01T00:00:00+00:00"}
OVER = {f"split.{k}": v for k, v in SPLIT_A.items()}
NEW = dict(new_start="2016-05-01T00:00:00+00:00", new_end="2017-03-01T00:00:00+00:00",
           old_eval_start=SPLIT_A["validation_start"], old_eval_end=SPLIT_A["validation_end"])
CONT = {"update.epochs": 2, "update.lr": 0.003}
FT = {"update.epochs": 4, "update.lr": 0.01}           # a fine-tune on the same spans that beats its parent here
MARKETS = ("GA", "GF", "GN")
G_CODE = {m: i + 1 for i, m in enumerate(MARKETS)}


def scfg(spath, **o):
    return self_cfg(spath, **OVER, **o)


def rcfg(spath, **o):
    return self_cfg(spath, **OVER, **{**REL_KEYS, "train.rel_min_group_rows": 300, "net.rel_stats": ["z2"],
                                      "train.rel_forward_gate": True, **CONT, **o})


def xs_rows(path, market) -> dict:
    """The rows of ``market`` in every code-indexed relational tensor of the artifact, as bytes."""
    t = load_artifact(path).tensors
    g = G_CODE[market]
    return {k: t[k][g].tobytes() for k in RA.XS_ROWS if k in t}


def contribution(path, market) -> torch.Tensor:
    """The relational term of the artifact's network for rows of ``market`` that have peers (random statistics)."""
    a = load_artifact(path)
    net = Net(NetConfig.from_dict(a.configs["net"]), lookback=int(a.configs["data"]["lookback"]))
    net.load_state_dict(a.state_dict())
    xs = net.xs
    g = torch.Generator().manual_seed(5)
    n = 16
    q = torch.tensor([[[0.0, 1.0], [1.0, 1.0], [0.0, 3.0]]]).expand(n, 3, 2)
    kw = {}
    if xs.trunk is not None:
        kw = {"xs_n": torch.full((n,), 7), "own": torch.randn(n, xs.n_own, generator=g)}
    with torch.no_grad():
        return xs(q, torch.randn(n, xs.n_stats, generator=g), torch.full((n,), G_CODE[market]), torch.ones(n, dtype=torch.bool),
                  **kw)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("rel_acceptance")
    store = build_store(*gate_parts())
    spath = str(store.save(root / "store"))
    trainer.train(scfg(spath), root / "self", device="cpu", weights=WEIGHTS)
    rep = R.train_relational(root / "self" / "model.rmf", rcfg(spath), root / "rel", device="cpu", weights=WEIGHTS)
    none = R.train_relational(root / "self" / "model.rmf", rcfg(spath, **{"train.rel_min_group_rows": 10 ** 9}),
                              root / "rel_none", device="cpu", weights=WEIGHTS)
    return {"root": root, "store": store, "spath": spath, "rep": rep, "none": none, "self": root / "self" / "model.rmf",
            "rel": root / "rel" / "model.rmf", "rel_none": root / "rel_none" / "model.rmf"}


def _fine_tune(world, parent, out, trainable="all", **kw):
    return adapt.fine_tune(parent, rcfg(world["spath"], **FT), out, device="cpu", what_is_new="four more epochs",
                           trainable=trainable, weights=WEIGHTS, **kw)


# ================================================================================================ the policy
def test_stage_c_writes_a_policy_consistent_with_its_loadings_and_a_load_restores_it(world):
    a = load_artifact(world["rel"])
    pol = RA.policy_of(a)
    assert pol["version"] == RA.POLICY_VERSION and pol["source"] == "stage_c" and pol["inferred"] is False
    assert pol["decided_in"] == a.model_id and pol["base_model_id"] == a.parent_model_id and pol["carried_from"] is None
    status = {m: r["status"] for m, r in pol["markets"].items()}
    assert status == {"GA": "admitted", "GF": "admitted", "GN": "rejected"}            # the panel's planted structure
    groups = world["rep"]["relational"]["groups"]
    for m, rec in pol["markets"].items():
        nz = bool(a.tensors["xs.B"][G_CODE[m]].any())
        assert nz == (rec["status"] == "admitted") == groups[m]["trained"]
        ev = rec["evidence"]
        assert ev["rows_counted"] == groups[m]["train_rows_counted"] and ev["min_group_rows"] == 300
        assert ev["gate"]["decision"] == world["rep"]["relational"]["gate"]["markets"][m]["decision"]
    assert world["rep"]["rel_acceptance"] == a.meta[RA.META_KEY]
    # the meta is outside the model id: an artifact written without it keeps the id and gets the policy inferred
    meta = {k: v for k, v in a.meta.items() if k != RA.META_KEY}
    old = world["root"] / "old.rmf"
    mid = save_artifact(old, kind=a.kind, tensors=a.tensors, configs=a.configs, scope=a.scope, calibration=a.calibration,
                        meta=meta, parent_model_id=a.parent_model_id, update_kind=a.update_kind, schema="v2",
                        v2=v2_fields_of(a))
    assert mid == a.model_id
    inf = RA.policy_of(load_artifact(old))
    assert inf["inferred"] is True and inf["source"] == "admitted_list"
    assert RA.admitted_markets(inf) == RA.admitted_markets(pol) == ["GA", "GF"]
    assert inf["markets"]["GN"]["status"] == "not_admitted"
    # without the stored admitted list (a gate-off artifact of before): the non-zero loadings decide
    cfgs = copy.deepcopy(a.configs)
    cfgs["relational"].pop("forward_gate")
    nz = RA.infer_policy(type(a)(**{**a.__dict__, "configs": cfgs, "meta": meta}))
    assert nz["source"] == "nonzero_loading" and RA.admitted_markets(nz) == ["GA", "GF"]
    assert RA.policy_of(load_artifact(world["self"])) is None                     # a SELF artifact has none
    with pytest.raises(RA.AcceptanceError):
        RA.validate({**pol, "version": "rel-acceptance/0"})


# ================================================================================================ continuations
@pytest.mark.parametrize("trainable", ["all", "rel", "core"])
def test_fine_tune_keeps_the_rejected_rows_and_trains_the_admitted_ones(world, tmp_path, trainable):
    rep = _fine_tune(world, world["rel"], tmp_path / "ft", trainable=trainable)
    assert rep["outcome"] == "fine_tuned", rep["outcome"]
    child = tmp_path / "ft" / "model.rmf"
    assert xs_rows(child, "GN") == xs_rows(world["rel"], "GN")                            # bit for bit (zero)
    assert torch.equal(contribution(child, "GN"), torch.zeros(16, 3))
    assert xs_rows(child, "GA") != xs_rows(world["rel"], "GA")                            # an admitted market trains
    pol = RA.policy_of(load_artifact(child))
    assert pol["source"] == "stage_c" and pol["carried_from"] == load_artifact(world["rel"]).model_id
    assert RA.admitted_markets(pol) == ["GA", "GF"] and pol["decided_in"] == load_artifact(world["rel"]).model_id
    assert rep["rel_acceptance"]["pinned"] == ["GN"]
    tj = json.loads((tmp_path / "ft" / "training.json").read_text(encoding="utf-8"))
    assert tj["rel_acceptance"]["pinned"] == ["GN"]


def test_without_the_policy_the_same_fine_tune_reopens_the_rejected_market(world, tmp_path, monkeypatch):
    """The defect the policy closes (the code before): a zero loading is not a frozen one."""
    monkeypatch.setattr(RA, "attach", lambda lineage, art: None)
    rep = _fine_tune(world, world["rel"], tmp_path / "ft", trainable="rel")
    assert rep["outcome"] == "fine_tuned"
    assert load_artifact(tmp_path / "ft" / "model.rmf").tensors["xs.B"][G_CODE["GN"]].any()


def test_a_fine_tune_cannot_open_a_rejected_market_by_rows(world, tmp_path):
    with pytest.raises(adapt.AdaptError, match="not admitted"):
        _fine_tune(world, world["rel"], tmp_path / "x", trainable="rel", rows={"calendar_id": ["GN"]})
    rep = _fine_tune(world, world["rel"], tmp_path / "ok", trainable="rel", rows={"calendar_id": ["GA"]})
    assert rep["outcome"] == "fine_tuned" and xs_rows(tmp_path / "ok" / "model.rmf", "GF") == xs_rows(world["rel"], "GF")


def test_an_interrupted_fine_tune_resumes_with_the_policy(world, tmp_path):
    out = tmp_path / "ft"
    first = _fine_tune(world, world["rel"], out, hooks={"stop_after_epoch": 1})
    assert first["outcome"] == "interrupted"
    rep = _fine_tune(world, world["rel"], out, resume=True)
    assert rep["outcome"] == "fine_tuned" and xs_rows(out / "model.rmf", "GN") == xs_rows(world["rel"], "GN")
    _fine_tune(world, world["rel"], tmp_path / "ref")
    assert load_artifact(out / "model.rmf").model_id == load_artifact(tmp_path / "ref" / "model.rmf").model_id


@pytest.mark.parametrize("trainable", ["all", "core"])
def test_update_keeps_the_rejected_rows(world, tmp_path, trainable):
    rep = update.incremental_update(world["rel"], rcfg(world["spath"], **{"update.trainable": trainable}), tmp_path / "u",
                                    device="cpu", weights=WEIGHTS, **NEW)
    assert rep.outcome == "updated"
    child = tmp_path / "u" / "model.rmf"
    assert xs_rows(child, "GN") == xs_rows(world["rel"], "GN") and xs_rows(child, "GA") != xs_rows(world["rel"], "GA")
    assert torch.equal(contribution(child, "GN"), torch.zeros(16, 3))
    assert RA.policy_of(load_artifact(child))["carried_from"] == load_artifact(world["rel"]).model_id


def test_growth_by_the_hidden_term_keeps_the_rejected_read_out_at_zero(world, tmp_path):
    rep = update.incremental_update(world["rel"], rcfg(world["spath"], **{"update.grow": True, "net.rel_hidden": 4}),
                                    tmp_path / "g", device="cpu", weights=WEIGHTS, **NEW)
    assert rep.outcome == "updated" and "xs.R" in rep.growth["new_tensors"]
    child = load_artifact(tmp_path / "g" / "model.rmf")
    assert not child.tensors["xs.R"][G_CODE["GN"]].any() and not child.tensors["xs.B"][G_CODE["GN"]].any()
    assert child.tensors["xs.R"][G_CODE["GA"]].any()                                     # the admitted read-out trains
    assert torch.equal(contribution(tmp_path / "g" / "model.rmf", "GN"), torch.zeros(16, 3))


def test_a_new_member_from_init_from_resolution_keeps_the_decision(world, tmp_path):
    cfg = rcfg(world["spath"], **{"train.max_epochs": 6})            # (an epoch beats the transferred start here)
    seed = adapt.init_from_resolution([world["rel"]], cfg, device="cpu")
    assert "xs.B" in seed["report"]["copied"] and seed["report"]["rel_acceptance"]["pinned"] == ["GN"]
    rep = adapt.train_new_resolution([world["rel"]], cfg, tmp_path / "nr", device="cpu", weights=WEIGHTS)
    assert rep["artifact_path"] is not None
    child = load_artifact(rep["artifact_path"])
    assert not child.tensors["xs.B"][G_CODE["GN"]].any() and child.tensors["xs.B"][G_CODE["GA"]].any()
    assert RA.policy_of(child)["carried_from"] == load_artifact(world["rel"]).model_id


def test_the_facade_continuation_keeps_the_rejected_rows(world, tmp_path):
    ft = L.fine_tune(world["rel"], out_dir=tmp_path / "ft", device="cpu", what_is_new="facade", extra=FT,
                     weights=WEIGHTS)
    assert ft["outcome"] == "fine_tuned" and xs_rows(ft["artifact_path"], "GN") == xs_rows(world["rel"], "GN")
    up = L.update(world["rel"], out_dir=tmp_path / "up", device="cpu", extra=CONT, weights=WEIGHTS, **NEW)
    assert up["outcome"] == "updated" and xs_rows(up["artifact_path"], "GN") == xs_rows(world["rel"], "GN")


def test_a_rel_model_without_an_admitted_market_stays_its_self_parent_through_continuations(world, tmp_path):
    base = load_artifact(world["rel_none"])
    assert RA.admitted_markets(RA.policy_of(base)) == [] and not base.tensors["xs.B"].any()
    ft = _fine_tune(world, world["rel_none"], tmp_path / "ft")
    up = update.incremental_update(world["rel_none"], rcfg(world["spath"]), tmp_path / "u", device="cpu", weights=WEIGHTS,
                                   **NEW)
    gr = update.incremental_update(world["rel_none"], rcfg(world["spath"], **{"update.grow": True, "net.rel_hidden": 4}),
                                   tmp_path / "g", device="cpu", weights=WEIGHTS, **NEW)
    ft_rel = _fine_tune(world, world["rel_none"], tmp_path / "ftr", trainable="rel")
    assert ft_rel["outcome"] == "parent_kept"                     # nothing it may train: no epoch can beat the parent
    paths = [p for p in (ft.get("artifact_path"), up.artifact_path, gr.artifact_path) if p is not None]
    assert len(paths) == 3
    for p in paths:
        c = load_artifact(p)
        for k, v in c.tensors.items():
            if k.startswith("xs.") and not k.startswith(RA.TRUNK_PREFIX):
                assert not np.asarray(v).any(), (p, k)
        for m in MARKETS:
            assert torch.equal(contribution(p, m), torch.zeros(16, 3))
    g = load_artifact(gr.artifact_path)
    torch.manual_seed(int(g.meta["seed"]))           # the trunk's private generator is seeded by the run seed
    fresh = Net(NetConfig.from_dict(g.configs["net"]), lookback=int(g.configs["data"]["lookback"])).state_dict()
    # nobody reads the trunk while every read-out row is zero: it keeps its initial bytes (it is pinned)
    trunk = [k for k in g.tensors if k.startswith(RA.TRUNK_PREFIX)]
    assert trunk and all(g.tensors[k].tobytes() == fresh[k].numpy().tobytes() for k in trunk)


def test_re_admission_is_a_new_stage_c_run(world, tmp_path):
    rep = R.train_relational(world["self"], rcfg(world["spath"], **{"train.rel_forward_gate": False}), tmp_path / "re",
                             device="cpu", weights=WEIGHTS)
    pol = RA.policy_of(load_artifact(tmp_path / "re" / "model.rmf"))
    assert pol["markets"]["GN"]["status"] == "admitted" and rep["relational"]["groups"]["GN"]["trained"]
    assert xs_rows(tmp_path / "re" / "model.rmf", "GN") != xs_rows(world["rel"], "GN")
    assert pol["decided_in"] != RA.policy_of(load_artifact(world["rel"]))["decided_in"]


# ================================================================================================ G4
def test_g4_keys_are_hash_neutral_at_their_defaults():
    cfg = load_config()
    for k, v in {"rel_gate_holdout": 0.0, "rel_min_group_days": 0}.items():
        assert cfg["train"][k] == v == HASH_NEUTRAL_DEFAULTS[f"train.{k}"] == trainer.OPTIONAL_TRAIN_ARTIFACT_DEFAULTS[k]
        assert k not in trainer.artifact_train_section(cfg["train"])
    old = copy.deepcopy(cfg)
    del old["train"]["rel_gate_holdout"], old["train"]["rel_min_group_days"]
    assert config_hash(old) == config_hash(cfg)
    assert R.holdout_fraction(cfg["train"]) == 0.0 and R.holdout_self_config(cfg, cfg) is cfg
    with pytest.raises(R.RelationalError, match="rel_forward_gate"):
        R.holdout_fraction({"rel_gate_holdout": 0.2})


def test_the_day_rule_counts_distinct_days():
    day = 86_400 * 10 ** 9
    g = torch.tensor([1, 1, 1, 2, 2, 2, 0])
    t = torch.tensor([0, 5, 10, 0, day, 2 * day + 3, 0])
    days = group_day_counts(g, torch.ones(7, dtype=torch.bool), t, 3)
    assert days.tolist() == [1, 1, 3]                                 # 3 rows on one day = 1 day
    rows = torch.tensor([7, 3, 3])
    assert trainable_groups(rows, 2, days, 2).tolist() == [False, False, True]
    assert trainable_groups(rows, 2).tolist() == trainable_groups(rows, 2, days, 0).tolist() == [False, True, True]


def test_the_day_rule_in_stage_c(world, tmp_path):
    rep = R.train_relational(world["self"], rcfg(world["spath"], **{"train.rel_min_group_days": 10 ** 6}), tmp_path / "d",
                             device="cpu", weights=WEIGHTS)
    pol = RA.policy_of(load_artifact(tmp_path / "d" / "model.rmf"))
    assert {r["status"] for r in pol["markets"].values()} == {"unsupported"}
    assert all(g["train_days_counted"] > 0 for g in rep["relational"]["groups"].values())
    assert pol["markets"]["GA"]["evidence"]["min_group_days"] == 10 ** 6
    # 0 = off: the artifact of before (the same model id as a config without the key)
    zero = R.train_relational(world["self"], rcfg(world["spath"], **{"train.rel_min_group_days": 0}), tmp_path / "z",
                              device="cpu", weights=WEIGHTS)
    assert zero["model_id"] == world["rep"]["model_id"]


@pytest.fixture(scope="module")
def held(world, tmp_path_factory):
    root = tmp_path_factory.mktemp("holdout")
    frac = 0.25
    rc = rcfg(world["spath"], **{"train.rel_gate_holdout": frac})
    sc = R.holdout_self_config(scfg(world["spath"]), rc)
    seen: dict = {}
    trainer.train(sc, root / "self", device="cpu", weights=WEIGHTS,
                  hooks={"anchors": lambda kind, items: seen.setdefault(kind, list(items))})
    rep = R.train_relational(root / "self" / "model.rmf", rc, root / "rel", device="cpu", weights=WEIGHTS)
    ts, te = iso_to_ns(SPLIT_A["train_start"]), iso_to_ns(SPLIT_A["train_end"])
    return {"root": root, "rc": rc, "sc": sc, "seen": seen, "rep": rep, "frac": frac,
            "h": R.holdout_start_ns(ts, te, frac), "te": te}


def test_holdout_self_stage_never_trains_or_selects_on_the_tail(held):
    h, te, seen = held["h"], held["te"], held["seen"]
    inner = iso_to_ns(held["sc"]["split"]["train_end"])
    assert inner < h < te
    assert max(t for _, _, t in seen["train"]) < inner
    assert inner <= min(t for _, _, t in seen["selection"]) <= max(t for _, _, t in seen["selection"]) < h
    self_art = load_artifact(held["root"] / "self" / "model.rmf")
    assert self_art.scope["train_span"][1] == inner and self_art.scope["selection_span"][1] == h
    assert self_art.scope["available_from"] < h


def test_holdout_gate_fits_on_the_prefix_and_decides_on_the_tail_only(held):
    h, te = held["h"], held["te"]
    gate = held["rep"]["relational"]["gate"]
    assert gate["mode"] == "holdout" and gate["holdout"] == held["frac"] and gate["holdout_start"] == h
    assert gate["fit"]["rows"][1] == h == gate["fit"]["label_purge"] and gate["fit"]["max_asof"] < h
    assert gate["score"]["rows"] == [h, te] and gate["score"]["label_purge"] == te and gate["score"]["min_asof"] >= h
    for m, rec in gate["markets"].items():
        p = rec["pooled"]
        want = rec["fitted"] and p["diff"] is not None and p["se"] is not None and p["diff"] < -1.0 * p["se"]
        assert rec["admitted"] == want
    a = load_artifact(held["root"] / "rel" / "model.rmf")
    pol = RA.policy_of(a)
    assert RA.admitted_markets(pol) == sorted(gate["admitted"])
    for m in MARKETS:
        row = a.tensors["xs.B"][G_CODE[m]]
        assert bool(row.any()) == (m in gate["admitted"])
        if m in gate["admitted"]:                                       # the stored loading is the one scored on the tail
            assert row[0].tolist() == gate["fit"]["loadings"][m]["z2"]
    assert a.configs["relational"]["forward_gate"]["mode"] == "holdout"
    assert held["rep"]["relational"]["train"]["fit_rows"] == gate["fit"]["fit_rows"]


def test_holdout_refuses_a_self_parent_that_saw_the_tail(world, held, tmp_path):
    with pytest.raises(R.RelationalError, match="holdout"):
        R.train_relational(world["self"], held["rc"], tmp_path / "x", device="cpu", weights=WEIGHTS)


def test_shifted_peer_gate_needs_a_holdout():
    with pytest.raises(ValueError, match="rel_gate_placebo_days"):
        load_config(overrides=["train.rel_gate_placebo_days=28"])
    legacy = load_config()
    old = copy.deepcopy(legacy)
    old["train"].pop("rel_gate_placebo_days")
    assert config_hash(legacy) == config_hash(old)


@pytest.mark.parametrize("control", ["shifted", "same", "missing"])
def test_holdout_peer_gate_checks_same_rows_and_persists_the_decision(world, held, tmp_path, monkeypatch, control):
    parent = held["root"] / "self" / "model.rmf"
    cfg = rcfg(world["spath"], **{"train.rel_gate_holdout": held["frac"], "train.rel_gate_placebo_days": 28})
    real = R._lagged_peer_rows
    if control != "shifted":
        def placebo(prep, panel, data_cfg, items, days):
            if control == "same":
                x, n, _ = R.xs_rows(prep, panel, data_cfg, items)
                return x, n
            return real(prep, panel, data_cfg, items, 100_000)
        monkeypatch.setattr(R, "_lagged_peer_rows", placebo)
    rep = R.train_relational(parent, cfg, tmp_path / control, device="cpu", weights=WEIGHTS)
    gate = rep["relational"]["gate"]
    art = load_artifact(tmp_path / control / "model.rmf")
    assert gate["placebo_days"] == art.configs["relational"]["forward_gate"]["placebo_days"] == 28
    policy = RA.policy_of(art)
    assert RA.admitted_markets(policy) == sorted(gate["admitted"])
    if control == "shifted":
        assert "GA" in gate["admitted"]
    else:
        assert gate["admitted"] == []
        train = rep["relational"]["train"]
        assert train["loss_after"] == train["loss_before"]
    for market, evidence in gate["markets"].items():
        assert policy["markets"][market]["evidence"]["placebo_days"] == 28
        lag = evidence["live_minus_lag"]
        assert lag["rows"] == evidence["matched_live_minus_self"]["rows"] <= evidence["pooled"]["rows"]
        assert evidence["admitted"] == bool(evidence["score_accepted"] and evidence["placebo_accepted"])
        assert bool(art.tensors["xs.B"][G_CODE[market]].any()) == evidence["admitted"]
        if control == "same":
            assert lag["diff"] == 0.0
        if control == "missing":
            assert lag["diff"] is None and lag["rows"] == 0


def test_a_policy_inferred_without_a_vocabulary_matches_by_code():
    """A schema-v1 artifact records no vocabulary: the inferred policy names markets by code and pins by code."""
    pol = {"version": RA.POLICY_VERSION, "source": "nonzero_loading", "inferred": True,
           "markets": {"code:1": {"status": "admitted", "evidence": {}}, "code:2": {"status": "not_admitted", "evidence": {}}}}
    assert RA.frozen_rows(RA.validate(pol), ["XA", "XB", "XC"]).tolist() == [True, False, True, True]
