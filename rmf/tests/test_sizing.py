"""Sizing (``rmf/sizing.py``; network sizing).  CPU, no data, no training.

Under test:

* sizes as text: ``parse_size`` / ``size_tag`` (``core``, widths ``w<N>``, counts with ``k`` / ``m`` / ``b``), round trip,
  refusals; no list of sizes and no upper bound;
* the data-derived dimensions: ``feature_dims`` equals ``FeatureConfig.n_features`` / ``n_q`` for every feature option;
* the closed-form counts equal the BUILT network part by part: every encoder kind and several sizes, the scale MLP at
  several widths / depths, every optional term of the scale branch, the relational block with and without its hidden
  term -- and ``Net.param_report`` (total, trainable / frozen, per block, per stage, the never-read UNKNOWN rows);
* the planner: any integer target at or above the core is admitted, the achieved count is within the stated tolerance
  (2 %; the reached values are asserted), it is deterministic, has no upper bound, names only config keys, and a REL
  plan is the SELF plan of the same size plus the relational keys;
* the two policies are explicit data with a reason per entry, overridable, an unknown entry is refused;
* the regularisation keys that travel with a size.
"""
from __future__ import annotations

import json
import math
import random

import pytest
import torch

from rmf import profiles as P
from rmf import sizing as Z
from rmf.config import load_config, load_defaults
from rmf.features import FeatureConfig
from rmf.ids import CATEGORY_FIELDS
from rmf.models.loc_signals import REL_WINDOWS
from rmf.models.net import Net, NetConfig
from rmf.models.scale_encoder import KINDS, N_AUGMENT, ScaleEncoder
from rmf.models.xs import N_COUNT_INPUTS, XsTerm

BAR = 3600.0
TOL = 0.02


def core_net(variant="SELF", bar=BAR, sources=None, **over) -> tuple[dict, dict]:
    """``(net section, dims)`` of the unsized profile of a member (the planner's input)."""
    net, feat = P._sections(P.release_profile(variant, bar, sources=sources))
    net.update(over)
    return net, Z.make_dims(feat)


def build(net: dict, dims: dict, seed: int = 3) -> Net:
    sizes = [2] * len(CATEGORY_FIELDS)
    sizes[0], sizes[CATEGORY_FIELDS.index("calendar_id")] = dims["n_classes"], dims["n_groups"]
    ncfg = NetConfig.from_dict({**net, "cat_vocab_sizes": sizes, "n_features": dims["n_features"], "n_q": dims["n_q"],
                                **({"slot_season": True} if dims["slot_season"] else {})})
    torch.manual_seed(seed)
    return Net(ncfg, seed=seed)


def keys_of(plan: dict) -> dict:
    return {k[len("net."):]: v for k, v in plan["keys"].items()}


# =================================================================================================== sizes as text
def test_sizes_parse_tag_round_trip_and_refusals():
    assert Z.parse_size("core") == "core" == Z.parse_size(" CORE ") and Z.size_tag("core") == "core"
    for text, n in (("1m", 10 ** 6), ("2.5M", 2_500_000), ("10m", 10 ** 7), ("750k", 750_000), ("1e7", 10 ** 7),
                    ("1_000_000", 10 ** 6), ("1,000,000", 10 ** 6), ("3b", 3 * 10 ** 9), (12345, 12345), (2.0e6, 2_000_000),
                    ("1.2345678m", 1_234_568), ("0.5k", 500)):
        assert Z.parse_size(text) == n, text
    assert Z.parse_size("w1024") == "w1024" == Z.parse_size("W 1024") and Z.size_width("w1024") == 1024
    assert Z.size_width("core") is None and Z.size_width("1m") is None and Z.size_width(5000) is None
    assert [Z.size_tag(s) for s in (10 ** 6, 2_500_000, 750_000, 10 ** 7, 10 ** 9, 1_234_567, 999, "w3200")] == [
        "1m", "2.5m", "750k", "10m", "1b", "1234.567k", "999", "w3200"]
    rng = random.Random(7)
    for n in [1, 9, 1000, 1001, 999_999, 10 ** 12 + 1] + [rng.randrange(1, 10 ** rng.randrange(1, 13)) for _ in range(300)]:
        assert Z.parse_size(Z.size_tag(n)) == n                    # every positive integer; no upper bound
    for bad in (0, -5, True, None, "x", "", "1.5", 1.5, float("nan"), float("inf"), "w0", "w", "w1.5", "wide", "-1m", [1]):
        with pytest.raises(Z.SizingError):
            Z.parse_size(bad)


# =================================================================================================== dimensions
@pytest.mark.parametrize("sets", [
    [], ["feature.extra_scale_features=true"], ["feature.seasonality=true"], ["feature.calendar_har=true"],
    ["feature.calendar_har=true", "feature.har_halflife_days=[1, 3, 9, 27, 81]"],
    ["feature.rv_store=some/store"], ["feature.rv_store=s", "feature.rv_halflife_bars=[1, 22]"],
    ["feature.ladder=true"], ["feature.ladder=true", "feature.ladder_halflife_seconds=[60, 3600]"],
    ["feature.funding_table=t.parquet"], ["feature.slot_season=true", "net.family=D"],
    ["feature.extra_scale_features=true", "feature.seasonality=true", "feature.calendar_har=true", "feature.rv_store=s",
     "feature.ladder=true", "feature.funding_table=t", "feature.slot_season=true", "net.family=D"]])
def test_feature_dims_are_the_feature_config_widths(sets):
    cfg = load_config(overrides=["label.span_slack_seconds=0"] + sets)
    fc = FeatureConfig.from_config(cfg)
    assert Z.feature_dims(cfg["feature"]) == {"n_features": fc.n_features, "n_q": fc.n_q, "slot_season": bool(fc.slot_season)}
    assert (Z.N_AUGMENT, Z.N_XS_COUNT) == (N_AUGMENT, N_COUNT_INPUTS)
    d = Z.make_dims(cfg["feature"], n_groups=12)
    assert d["n_groups"] == 12 and d["n_classes"] == Z.NOMINAL_DIMS["n_classes"] and d["n_q"] == fc.n_q
    with pytest.raises(Z.SizingError):
        Z.make_dims(cfg["feature"], n_markets=3)
    with pytest.raises(Z.SizingError):
        Z.make_dims(None)                                          # no feature section and no widths


# =================================================================================================== closed form == built
ENC_SIZES = {
    "summary": [dict(width=8, depth=1), dict(width=33, depth=3), dict(width=64, depth=2, pool_scales=[1, 8])],
    "tcn": [dict(width=8, depth=1), dict(width=31, depth=2, kernel=5), dict(width=64, depth=1)],
    "gru": [dict(width=8, depth=1), dict(width=33, depth=3)],
    "moderntcn": [dict(width=8, depth=1), dict(width=31, depth=2, kernel=5), dict(width=64, depth=1)],
    "transformer": [dict(width=8, depth=1, heads=2, latents=3), dict(width=32, depth=1), dict(width=48, depth=2, heads=8,
                    ff_mult=4, latents=16), dict(width=40, depth=3, heads=4, ff_dim=77, latents=5)],
}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", [False, True])
def test_encoder_closed_form_equals_the_built_network(kind, shape):
    for bar, src in ((3600.0, {900.0: "s"}), (86400.0, None)):
        net, dims = core_net("SELF", bar, src)
        for size in ENC_SIZES[kind]:
            enc = {"scale_encoder": kind, "scale_encoder_shape": shape,
                   **{f"scale_encoder_{k}": v for k, v in size.items()}}
            cfg = {**net, **enc}
            built = build(cfg, dims)
            rep = built.param_report()
            parts = Z.net_parts(cfg, dims)
            assert rep["parts"] == parts, (kind, size)
            assert rep["total"] == Z.net_count(cfg, dims) == built.n_params() == sum(rep["blocks"].values())
            assert rep["blocks"] == Z.blocks_of(parts) == built.block_param_counts()
            # ... and the module's own closed form
            enc_parts = Z.encoder_parts(cfg, dims)
            assert sum(enc_parts.values()) == rep["blocks"]["scale_encoder"] == ScaleEncoder.param_count(
                dims["n_features"], dims["n_q"], kind=kind, shape_dim=12 if shape else 0, dilations=net["tcn_dilations"], **size)
            assert ("scale_encoder.shape_w" in parts) == shape
            assert rep["trainable"] == rep["total"] and rep["frozen"] == 0 and "stages" not in rep and rep["never_read"] == {}


@pytest.mark.parametrize("over", [
    dict(scale_hidden=1024), dict(scale_hidden=3200), dict(scale_hidden=7, scale_layers=1), dict(scale_hidden=48, scale_layers=4),
    dict(shape_state=False), dict(scale_skip="termstruct"), dict(scale_skip="none"), dict(scale_har_skip=True),
    dict(scale_class=True), dict(drift_mode="free"), dict(query_basis="termstruct"), dict(mixture_k=6),
    dict(termstruct_halflives=[2.0, 8.0, 32.0, 128.0, 512.0]), dict(query_fourier=6),
    dict(scale_mlp=False, scale_skip="termstruct_q"), dict(scale_pool_stats=["mean", "p90", "max"]),
    dict(scale_hidden=64, scale_dropout=0.3), dict(scale_hidden=64, scale_hidden_splits=[16, 32])])
def test_core_closed_form_equals_the_built_network_for_every_option(over):
    for variant in ("SELF", "REL"):
        for bar, src in ((3600.0, {900.0: "s"}), (900.0, None), (86400.0, None)):
            net, dims = core_net(variant, bar, src, **over)
            rep = build(net, dims).param_report()
            assert rep["parts"] == Z.net_parts(net, dims), (variant, bar, over)
            assert rep["total"] == Z.net_count(net, dims)


def test_the_measured_core_counts_and_the_width_of_the_owner():
    # the measured members (2 961 / 2 765 / 2 564; REL daily = + xs.B 80) and 2x1024 on the hourly member with its
    # 15-minute realised variance (1 092 177) are the networks WITHOUT the own-return location shift; the release profile
    # carries it (L25, zero-initialised: 4 windows x 19 basis columns = 76 parameters more): closed form == built
    assert Z.N_OWN_WINDOWS == len(REL_WINDOWS)
    for bar, src, n in ((3600.0, {900.0: "s"}, 2961), (900.0, None, 2765), (86400.0, None, 2564)):
        net, dims = core_net("SELF", bar, src, loc_own=False)
        assert Z.net_count(net, dims) == n == build(net, dims).n_params()
        net, dims = core_net("SELF", bar, src)
        assert net["loc_own"] is True and Z.net_parts(net, dims)["loc_own.own_weight"] == 76
        assert Z.net_count(net, dims) == n + 76 == build(net, dims).n_params()
    net, dims = core_net("REL", 86400.0, loc_own=False)
    assert Z.net_count(net, dims) == 2644 and Z.xs_parts(net, dims) == {"xs.B": 80}
    net, dims = core_net("REL", 86400.0)
    assert Z.net_count(net, dims) == 2720 == build(net, dims).n_params()
    net, dims = core_net("SELF", 3600.0, {900.0: "s"}, scale_hidden=1024, loc_own=False)
    assert Z.net_count(net, dims) == 1_092_177 == build(net, dims).n_params()
    net, dims = core_net("SELF", 3600.0, {900.0: "s"}, scale_hidden=1024)
    assert Z.net_count(net, dims) == 1_092_253 == build(net, dims).n_params()
    # the term-structure query basis has its own constant column: 4 x 5
    net, dims = core_net("SELF", 86400.0, None, query_basis="termstruct")
    assert Z.net_parts(net, dims)["loc_own.own_weight"] == 20 and Z.net_count(net, dims) == build(net, dims).n_params()


@pytest.mark.parametrize("hidden,layers", [(0, 1), (1, 1), (16, 1), (64, 2), (33, 4)])
def test_relational_block_closed_form_stages_and_never_read_rows(hidden, layers):
    for groups in (2, 4, 9):
        net, dims = core_net("REL", 86400.0, rel_hidden=hidden, rel_layers=layers)
        dims = Z.make_dims(None, **{**dims, "n_groups": groups})
        built = build(net, dims)
        rep = built.param_report()
        parts = Z.net_parts(net, dims)
        assert rep["parts"] == parts and rep["total"] == Z.net_count(net, dims)
        s, m, own = len(net["rel_stats"]), 5, Z.xs_own_dim(dims)
        assert parts["xs.B"] == groups * s * m
        assert sum(Z.xs_parts(net, dims).values()) == XsTerm.param_count(groups, s, hidden=hidden, layers=layers, n_own=own)
        if hidden:
            assert parts["xs.R"] == groups * hidden * m
            assert parts["xs.trunk"] == (s + 1 + own + 1) * hidden + (layers - 1) * (hidden ** 2 + 3 * hidden) + 2 * hidden
            assert rep["never_read"] == {"xs.B[0]": s * m, "xs.R[0]": hidden * m}
        else:
            assert set(Z.xs_parts(net, dims)) == {"xs.B"} and rep["never_read"] == {"xs.B[0]": s * m}
        # stages: the base trains everything but xs.*, the relational stage xs.* on the frozen base, joint everything
        rel, base = rep["blocks"]["xs"], rep["total"] - rep["blocks"]["xs"]
        st = rep["stages"]
        assert (st["base"]["trainable"], st["base"]["frozen"]) == (base, 0)
        assert (st["relational"]["trainable"], st["relational"]["frozen"]) == (rel, base)
        assert (st["joint"]["trainable"], st["joint"]["frozen"]) == (rep["total"], 0)
        # trainable / frozen follow the requires_grad flags of the built network
        for n, p in built.named_parameters():
            p.requires_grad_(n.startswith("xs."))
        assert built.param_report()["trainable"] == rel and built.param_report()["frozen"] == base


def test_networks_without_a_closed_form_are_refused_not_guessed():
    net, dims = core_net()
    for bad in (dict(head_shape="conditional"), dict(family="B"), dict(cross_channel=True),
                dict(loc_signals="relative"), dict(loc_funding=True)):
        with pytest.raises(Z.SizingError):
            Z.net_parts({**net, **bad}, dims)
    with pytest.raises(Z.SizingError):
        Z.encoder_parts({**net, "scale_encoder": "lstm"}, dims)


def test_count_report_of_plain_shapes():
    shapes = {"head.shape_lin.weight": (12, 18), "head.shape_lin.bias": (12,), "scale_branch.mlp.0.weight": (4, 3),
              "xs.B": (3, 4, 5), "xs.R": (3, 8, 5), "xs.trunk.first.weight": (8, 6), "solo": ()}
    rep = Z.count_report(shapes, trainable={"xs.B": True, "xs.R": True, "xs.trunk.first.weight": True,
                                            "head.shape_lin.weight": False, "head.shape_lin.bias": False,
                                            "scale_branch.mlp.0.weight": False, "solo": False})
    assert rep["total"] == 216 + 12 + 12 + 60 + 120 + 48 + 1 and rep["n_tensors"] == 7
    assert rep["blocks"] == {"head": 228, "scale_branch": 12, "xs": 228, "solo": 1}
    assert rep["parts"]["head.shape_lin"] == 228 and rep["parts"]["xs.trunk"] == 48 and rep["parts"]["solo"] == 1
    assert rep["trainable"] == 228 and rep["frozen"] == rep["total"] - 228
    assert rep["never_read"] == {"xs.B[0]": 20, "xs.R[0]": 40} and rep["stages"]["relational"]["trainable"] == 228
    json.dumps(rep)
    assert Z.count_report({"a.b": (2, 3)})["trainable"] == 6 and "stages" not in Z.count_report({"a.b": (2, 3)})


# =================================================================================================== the planner
def _targets(lo: int) -> list:
    rng = random.Random(11)
    grid = sorted({int(round(lo * 10 ** (i / 6.0))) for i in range(0, 40)} | {10 ** 6, 2_500_000, 3 * 10 ** 6,
                  5 * 10 ** 6, 10 ** 7, 10 ** 8, 10 ** 9, 10 ** 10})
    return [t for t in grid if t >= lo] + [rng.randrange(lo, 5 * 10 ** 7) for _ in range(40)]


@pytest.mark.parametrize("bar,src", [(3600.0, {900.0: "s"}), (900.0, None), (86400.0, None), (60.0, None)])
def test_width_policy_meets_any_target_at_or_above_the_core(bar, src):
    net, dims = core_net("SELF", bar, src)
    core = Z.net_count(net, dims)
    worst = 0.0
    for t in _targets(core):
        p = Z.plan("SELF", t, net=net, dims=dims)
        assert p["allocation"] == "width" and p["target"] == t and p["core_params"] == core == p["min_target"]
        assert set(p["keys"]) == {"net.scale_hidden", "net.scale_dropout"} and p["keys"]["net.scale_dropout"] == 0.2
        assert p["achieved"] == p["base_params"] == Z.net_count({**net, **keys_of(p)}, dims) == sum(p["parts"].values())
        assert p["deviation"] == (p["achieved"] - t) / t and p["within_tolerance"] is (abs(p["deviation"]) <= TOL)
        worst = max(worst, abs(p["deviation"]))
        assert p == Z.plan("SELF", t, net=net, dims=dims)                       # deterministic
        json.dumps(p)
    assert worst <= TOL, worst                                                 # within 2 % everywhere ...
    big = [abs(Z.plan("SELF", t, net=net, dims=dims)["deviation"]) for t in _targets(core) if t >= 10 ** 5]
    assert max(big) <= 0.003                                                   # ... and within 0.3 % from 1e5 on
    with pytest.raises(Z.SizingError, match="below the unsized core"):
        Z.plan("SELF", core - 1, net=net, dims=dims)
    assert Z.plan("SELF", core, net=net, dims=dims)["keys"]["net.scale_hidden"] == 32      # the core itself is admitted
    # about 1e6 <-> about 1 000 units, about 1e7 <-> about 3 150 at two layers; a width size is taken as it is
    h1, h10 = (Z.plan("SELF", t, net=net, dims=dims)["keys"]["net.scale_hidden"] for t in ("1m", "10m"))
    assert 950 <= h1 <= 1000 and 3100 <= h10 <= 3200
    w = Z.plan("SELF", "w1024", net=net, dims=dims)
    assert w["keys"]["net.scale_hidden"] == 1024 and w["target"] is None and w["deviation"] is None
    assert w["within_tolerance"] is None and w["size"] == "w1024"
    # no upper bound: 1e12 parameters is a plan like any other
    huge = Z.plan("SELF", 10 ** 12, net=net, dims=dims)
    assert abs(huge["deviation"]) < 1e-5 and huge["keys"]["net.scale_hidden"] > 900_000
    # more layers are the caller's choice; the width then follows
    deep = Z.plan("SELF", "1m", net=net, dims=dims, policy={"mlp_layers": 4})
    assert deep["keys"]["net.scale_layers"] == 4 and abs(deep["deviation"]) <= TOL
    assert deep["keys"]["net.scale_hidden"] < h1 and deep["achieved"] == build({**net, **keys_of(deep)}, dims).n_params()


@pytest.mark.parametrize("kind", Z.ENCODER_KINDS)          # the planned kinds (moderntcn: counted, not planned)
def test_balanced_policy_meets_the_target_for_every_encoder_kind(kind):
    net, dims = core_net("SELF", BAR, {900.0: "s"})
    core = Z.net_count(net, dims)
    pol = {"allocation": "balanced", "encoder_kind": kind}
    worst = 0.0
    for t in [20_000, 50_000, 123_457, 10 ** 6, 2_500_000, 3 * 10 ** 6, 5 * 10 ** 6, 10 ** 7, 10 ** 8, 10 ** 9]:
        p = Z.plan("SELF", t, net=net, dims=dims, policy=pol)
        k = keys_of(p)
        assert p["allocation"] == "balanced" and k["scale_encoder"] == kind and k["scale_encoder_shape"] is True
        assert "scale_hidden" not in k and sum(n for b, n in p["blocks"].items() if b != "scale_encoder") == core
        assert p["achieved"] == Z.net_count({**net, **k}, dims)
        worst = max(worst, abs(p["deviation"]))
        assert p == Z.plan("SELF", t, net=net, dims=dims, policy=pol)
        if kind == "transformer":
            w, h = k["scale_encoder_width"], k["scale_encoder_heads"]
            assert w % h == 0 and h >= 2 and h & (h - 1) == 0                          # a power of two that divides the width
            assert 0.5 <= k["scale_encoder_ff_dim"] / (4.0 * w) <= 2.0                 # the FFN near four times the width
            assert 8 <= k["scale_encoder_latents"] <= 64 and k["scale_encoder_ff_mult"] == 4
        if kind == "tcn":                                                              # the window is covered
            assert 1 + k["scale_encoder_depth"] * 2 * sum(net["tcn_dilations"]) >= 64
        assert k["scale_encoder_drop_path"] == (0.1 if k["scale_encoder_depth"] >= 2 else 0.0)
        assert (k["scale_encoder_dropout"], k["scale_encoder_bound"], k["scale_encoder_shape_bound"]) == (0.1, 0.5, 1.0)
    assert worst <= (0.001 if kind == "transformer" else TOL), (kind, worst)
    # depth and width grow together with the budget
    small, large = (keys_of(Z.plan("SELF", t, net=net, dims=dims, policy=pol)) for t in ("1m", "100m"))
    assert large["scale_encoder_depth"] > small["scale_encoder_depth"] and large["scale_encoder_width"] > small["scale_encoder_width"]
    # a target just above the core: the nearest of "no encoder" and the smallest encoder, never a refusal
    near = Z.plan("SELF", core + 3, net=net, dims=dims, policy=pol)
    assert near["achieved"] == core and near["keys"] == {}
    with pytest.raises(Z.SizingError, match="width policy"):
        Z.plan("SELF", "w64", net=net, dims=dims, policy=pol)
    # the scale MLP may take a share of the budget (then the model is not a growth of the core by an added block)
    shared = keys_of(Z.plan("SELF", "1m", net=net, dims=dims, policy={**pol, "mlp_share": 0.25}))
    assert shared["scale_hidden"] > 32 and shared["scale_encoder"] == kind


def test_the_one_megaparameter_and_ten_megaparameter_plans_build_to_their_closed_form():
    for bar, src in ((3600.0, {900.0: "s"}), (86400.0, None)):
        net, dims = core_net("SELF", bar, src)
        for size, pol in (("w1024", None), ("1m", None), ("10m", None), ("2.5m", None), ("1m", "balanced"),
                          ("10m", "balanced"), ("2.5m", "balanced"), (40_000, "balanced")):
            p = Z.plan("SELF", size, net=net, dims=dims, policy=pol)
            rep = build({**net, **keys_of(p)}, dims).param_report()
            assert rep["total"] == p["achieved"] and rep["parts"] == p["parts"], (bar, size, pol)
            if p["target"] is not None:
                assert abs(rep["total"] - p["target"]) / p["target"] <= TOL


def test_rel_plan_is_the_self_plan_plus_the_relational_keys_with_its_own_dial():
    net_s, dims = core_net("SELF", BAR, {900.0: "s"})
    net_r, _ = core_net("REL", BAR, {900.0: "s"})
    for size, pol in (("w1024", None), ("10m", None), ("1m", "balanced")):
        s = Z.plan("SELF", size, net=net_s, dims=dims, policy=pol)
        for rel, hidden, layers in ((None, 0, None), ("none", 0, None), (0, 0, None), ("default", 64, 2), ("w128", 128, 2),
                                    ("w7", 7, 2), ("100k", None, 2), ("1m", None, 4), (5000, None, 1)):
            r = Z.plan("REL", size, net=net_r, dims=dims, policy=pol, rel_size=rel)
            base = {k: v for k, v in r["keys"].items() if not k.startswith("net.rel_")}
            assert base == s["keys"] and r["base_params"] == s["achieved"] and r["target"] == s["target"]
            assert r["loading_params"] == dims["n_groups"] * 4 * 5
            assert r["achieved"] == r["base_params"] + r["loading_params"] + r["rel_params"]
            rk = {k: v for k, v in r["keys"].items() if k.startswith("net.rel_")}
            if hidden == 0:
                assert rk == {} and r["rel_params"] == 0
                continue
            assert set(rk) == {"net.rel_hidden", "net.rel_layers", "net.rel_bound", "net.rel_dropout"}
            assert (rk["net.rel_bound"], rk["net.rel_dropout"], rk["net.rel_layers"]) == (0.5, 0.1, layers)
            if hidden is not None:
                assert rk["net.rel_hidden"] == hidden
            else:                                                 # a count: the block's own tolerance
                assert abs(r["rel_params"] - Z.parse_size(rel)) / Z.parse_size(rel) <= TOL
            assert r["achieved"] == build({**net_r, **keys_of(r)}, dims).n_params()
        with pytest.raises(Z.SizingError, match="variant REL"):
            Z.plan("SELF", size, net=net_s, dims=dims, policy=pol, rel_size="w8")
    # the market vocabulary is a dimension of the plan: more markets, more read-out rows
    few, many = (Z.plan("REL", "w1024", net=net_r, dims={**dims, "n_groups": g}, rel_size="w64")["rel_params"] for g in (2, 40))
    assert many - few == 38 * 64 * 5
    for bad in (dict(variant="XL"), dict(size="core"), dict(net=net_s)):
        with pytest.raises(Z.SizingError):
            Z.plan(**{"variant": "REL", "size": "1m", "net": net_r, "dims": dims, **bad})
    with pytest.raises(Z.SizingError):
        Z.plan("SELF", "1m", net=net_r, dims=dims)


# =================================================================================================== the policies
def test_policies_are_explicit_data_with_reasons_and_can_be_overridden():
    assert Z.ALLOCATIONS == ("width", "balanced") == tuple(Z.POLICIES) and Z.DEFAULT_POLICY == "width"
    for name, table in Z.POLICIES.items():
        for key, entry in table.items():
            assert set(entry) == {"value", "why", "measured"} and isinstance(entry["measured"], bool), (name, key)
            assert isinstance(entry["why"], str) and len(entry["why"]) > 40, (name, key)
        assert table["allocation"]["value"] == name
        d = Z.describe_policy(name)
        assert d["allocation"] == name and d["good_for"] == table["allocation"]["why"] and "Good for" in d["good_for"]
        assert [e["name"] for e in d["entries"]] == list(table) and not any(e["overridden"] for e in d["entries"])
        json.dumps(d)
        # every entry says whether it rests on a measurement of this repository; the only ones that do are the plan's
        # tolerance (asserted in this file) and the balanced policy's "the MLP keeps its size" (a sweep that found no
        # change) -- no entry claims a measured gain
        assert {k for k, e in table.items() if e["measured"]} == ({"tolerance"} | ({"mlp_share"} if name == "balanced" else set()))
        assert all(e["measured"] == table[e["name"]]["measured"] for e in d["entries"])
    assert "no resolvable change" in Z.POLICIES["balanced"]["mlp_share"]["why"]
    assert "no gain is claimed" in Z.GOOD_FOR["width"] and "no gain is claimed" in Z.GOOD_FOR["balanced"]
    for name, table in Z.POLICIES.items():
        for key in ("allocation", "tolerance"):
            assert key in table
    assert Z.policy_name(None) == "width" == Z.policy_name({}) and Z.policy_name("Balanced ") == "balanced"
    assert Z.policy_name({"allocation": "balanced", "ff_ratio": 2.0}) == "balanced"
    v = Z.policy_values({"allocation": "balanced", "ff_ratio": 2.0, "depth_base": {"transformer": 5}})
    assert v["ff_ratio"] == 2.0 and v["depth_base"] == {"transformer": 5, "tcn": 1, "gru": 2, "summary": 2}
    assert Z.POLICIES["balanced"]["depth_base"]["value"]["transformer"] == 3            # the table itself is not changed
    over = Z.describe_policy({"scale_dropout": 0.5})
    assert [e["name"] for e in over["entries"] if e["overridden"]] == ["scale_dropout"]
    for bad in ("fat", {"allocation": "fat"}, {"no_such_entry": 1}, {"scale_dropout": 1.0}, {"scale_dropout": -0.1},
                {"allocation": "balanced", "encoder_kind": "lstm"}, {"allocation": "balanced", "scale_dropout": 0.1},
                {"ff_ratio": 4.0}, {"allocation": "balanced", "depth_base": {"lstm": 2}}, {"tolerance": 0},
                {"allocation": "balanced", "latents_min": 100}, {"patience": 0}, {"rel_hidden_default": 0}, 7):
        with pytest.raises(Z.SizingError):
            Z.policy_values(bad)
    # an override changes the plan, not the table
    net, dims = core_net()
    a = Z.plan("SELF", "1m", net=net, dims=dims, policy={"allocation": "balanced", "ff_ratio": 2.0})
    b = Z.plan("SELF", "1m", net=net, dims=dims, policy="balanced")
    assert keys_of(a)["scale_encoder_ff_mult"] == 2 and keys_of(a)["scale_encoder_width"] > keys_of(b)["scale_encoder_width"]
    assert Z.plan("SELF", "w64", net=net, dims=dims, policy={"scale_dropout": 0.0})["keys"]["net.scale_dropout"] == 0.0


def test_regularisation_keys_travel_with_the_size():
    w = Z.regularisation_keys(None, lr=0.003, keys={"net.scale_hidden": 1024})
    assert w == {"train.param_groups": "structured", "train.weight_decay": 0.05, "train.patience": 3, "train.lr": 0.003}
    # beyond the width that was run the learning rate falls in proportion; below it the member's rate stays
    assert Z.regularisation_keys(None, lr=0.003, keys={"net.scale_hidden": 3072})["train.lr"] == pytest.approx(0.001)
    assert Z.regularisation_keys(None, lr=0.0003, keys={"net.scale_hidden": 64})["train.lr"] == 0.0003
    assert Z.regularisation_keys({"lr_width_ref": 0}, lr=0.003, keys={"net.scale_hidden": 9000})["train.lr"] == 0.003
    b = Z.regularisation_keys("balanced", lr=0.003)
    assert b == {"train.param_groups": "structured", "train.weight_decay": 0.05, "train.patience": 3,
                 "train.stage_a_epochs": 2, "train.lr": 0.001, "train.stage_a_lr": 0.003, "train.anchor_l2": 0.001}
    assert Z.regularisation_keys("balanced", lr=0.0003)["train.lr"] == 0.0003
    off = Z.regularisation_keys({"allocation": "balanced", "stage_a_epochs": 0}, lr=0.003)
    assert (off["train.stage_a_epochs"], off["train.stage_a_lr"], off["train.anchor_l2"]) == (0, 0.0, 0.0)
    # every key is a config key of the schema with a valid value
    for keys in (w, b, off):
        load_config(overrides=["label.span_slack_seconds=0", "net.family=D", "net.head_shape=pooled",
                               "net.loc_mode=structured", "net.head_scale=unit", "net.scale_skip=termstruct"]
                    + [f"{k}={json.dumps(v)}" for k, v in keys.items()])
    assert math.isclose(load_defaults()["train"]["weight_decay"], 0.01)        # the core's value is not touched


def test_opt_in_conditional_location_parameter_accounting():
    from rmf import sizing as Z
    net = {"rel": "xs", "rel_stats": ["ret", "ret_lag1"],
           "termstruct_halflives": [2.0, 8.0, 32.0], "rel_hidden": 0,
           "rel_loc": True, "rel_loc_own": True}
    parts = Z.xs_parts(net, {"n_groups": 5})
    assert parts == {"xs.B": 50, "xs.loc_B": 50, "xs.loc_C": 50}
    shapes = {name: (5, 2, 5) for name in parts}
    report = Z.count_report(shapes)
    assert report["total"] == 150
    assert report["never_read"] == {"xs.B[0]": 10, "xs.loc_B[0]": 10, "xs.loc_C[0]": 10}


@pytest.mark.parametrize("dir_feats", [False, True])
def test_scale_encoder_directional_loc_and_dir_feats_closed_form(dir_feats):
    net, dims = core_net(
        "REL", 86400.0,
        scale_encoder="summary", scale_encoder_width=48, scale_encoder_depth=2,
        scale_encoder_shape=True, scale_encoder_loc=True, scale_encoder_dir_feats=dir_feats,
        rel_hidden=16, rel_layers=2, rel_loc=True, rel_loc_own=True,
    )
    built = build(net, dims)
    rep = built.param_report()
    parts = Z.net_parts(net, dims)
    assert rep["parts"] == parts and rep["total"] == Z.net_count(net, dims) == built.n_params()
