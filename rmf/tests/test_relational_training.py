"""Stage C end to end: the relational head on a frozen SELF base (``rmf/relational.py``).  CPU, a synthetic store written to disk, tiny networks.

Synthetic multi-market daily panel with a PLANTED common variance factor per market: a market with the factor has a common
daily shock ``s_t`` (today's returns of all its streams are scaled by ``exp(s_t / 2)``), and the NEXT bar's variance of
every stream is ``exp(b_m * s_t)`` times its own -- so the peers' squared returns of today (the statistic ``z2``) predict
the target's next-bar variance with a loading of the sign of ``b_m``: XA ``+1.2``, XB ``-1.2`` (opposite sign: a loading
pooled over the markets cannot serve both), XT ``+1.2`` but thin (four streams that start late: fewer training rows than
``train.rel_min_group_rows``).  XC has NO common factor: every stream has its own shock of the same total size (the same
marginal law of the returns), so its peers carry nothing about the target.

Under test: tiny SELF training -> ``train_relational`` -> REL artifact (the parent's tensors byte-equal + ``xs.B``, parent
id, update kind, v2 ``variant`` / ``base_model_id``, the parent's calibration) -> the planted factor is recovered (negative
paired difference, loadings of the right sign per market, the factor-free market near zero, the thin market exactly zero);
determinism (two runs: the same loadings, tensors and model id); ``api.predict`` degrades EXACTLY to the SELF artifact
(``context=[]``, fewer than ``rel_min_peers`` peers, a zero loading, an UNKNOWN market) and reports ``n_context_pooled =
xs_n``; ``evaluate.write_records`` and ``scripts/dense_diagnostic.py`` score the REL artifact / run and reproduce the
report's paired difference; loadings follow the category VALUES when the store's vocabulary is reordered (v2); a v1 parent;
the support rule; the fit's loss is the trainer's loss; the refusals; the command line; a joint training through the
ordinary trainer.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch

from rmf import dist as D
from rmf import latvora as L
from rmf import profiles as P
from rmf import relational as R
from rmf import trainer
from rmf.api import Query, predict, train_relational
from rmf.artifact import load_artifact
from rmf.bars import validate_bars
from rmf.calibration import ProtocolWeights
from rmf.config import config_hash, iso_to_ns, joint_rel_config_diagnostics, load_config, validate_config
from rmf.evaluate import write_records
from rmf.features import FeatureConfig, prepare
from rmf.ids import MetaTable
from rmf.models.fourier import termstruct_basis
from rmf.models.xs import XsTerm
from rmf.sampler import anchors
from rmf.store import Store

_cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dense_diagnostic as dd  # noqa: E402  (the script hides the GPU from its own process when it is imported ...)

if _cuda_env is None:          # ... which must not leak into the other tests of this session
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _cuda_env

DAY_NS = 86_400 * 10 ** 9
H_NS = 3_600 * 10 ** 9
PANEL = "P-REL"
T0 = iso_to_ns("2014-11-01T00:00:00+00:00")
N_DAYS = 860
SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2016-09-01T00:00:00+00:00",
         "validation_start": "2016-09-01T00:00:00+00:00", "validation_end": "2017-03-01T00:00:00+00:00"}
CELLS = [(0, 1), (1, 1), (0, 3)]
WEIGHTS = ProtocolWeights({(PANEL, d, h): 1.0 for d, h in CELLS})
# market: streams, close hour (UTC), loading b of the next bar's log variance on today's common shock (None = no common
# factor: one shock per stream), first bar (day)
B_PLANT = 1.2
MARKETS = {"XA": dict(n=8, close_h=21, b=B_PLANT, first=0), "XB": dict(n=8, close_h=15, b=-B_PLANT, first=0),
           "XC": dict(n=8, close_h=9, b=None, first=0), "XT": dict(n=4, close_h=3, b=B_PLANT, first=560)}
MIN_PEERS = 3
MIN_ROWS = 1500
ASOF = T0 + 721 * DAY_NS + 22 * H_NS             # inside the selection span; every market has closed that day
QS = [Query(0, 1), Query(1, 1), Query(0, 3)]


def sid(iid: str) -> str:
    return f"{iid}@86400.0"


def _stream(iid, cal, close_h, sd, rng, first=0):
    r = sd * rng.standard_normal(N_DAYS)
    c = 100.0 * np.exp(np.cumsum(r))
    o = np.concatenate([[100.0], c[:-1]])
    wig = np.abs(rng.standard_normal((2, N_DAYS))) * 0.3 * sd
    close_t = T0 + (np.arange(N_DAYS, dtype=np.int64) + 1) * DAY_NS + close_h * H_NS
    keep = np.arange(N_DAYS) >= first
    n = int(keep.sum())
    frame = pd.DataFrame({
        "instrument_id": np.full(n, iid, dtype=object), "bar_seconds": np.full(n, 86400.0),
        "bar_open": (close_t - DAY_NS)[keep], "bar_close": close_t[keep], "available_at": close_t[keep],
        "received_at": close_t[keep], "revision_id": np.zeros(n, dtype=np.int32), "open": o[keep],
        "high": (np.maximum(o, c) * np.exp(wig[0]))[keep], "low": (np.minimum(o, c) * np.exp(-wig[1]))[keep],
        "close": c[keep], "volume": np.full(n, np.nan)})
    rec = {"instrument_id": iid, "economic_id": iid, "asset_class": "equity", "quote_currency": "USD", "venue": "SYN",
           "calendar_id": cal, "volume_kind": "base", "price_adjustment": "none", "roll_policy": None,
           "effective_from_ns": int(T0 - DAY_NS), "effective_to_ns": None, "available_at_ns": int(T0 - DAY_NS),
           "revision_id": 0}
    return frame, rec


def planted_parts(seed: int = 7) -> tuple[list, list]:
    """Frames and metadata records of the planted panel (module docstring)."""
    rng = np.random.default_rng(seed)
    frames, recs = [], []
    for cal, m in MARKETS.items():
        s = rng.standard_normal(N_DAYS)                                     # the market's common shock of each day
        for j in range(m["n"]):
            if m["b"] is None:                                              # no common factor: the stream's own shock
                logvar = np.sqrt(1.0 + B_PLANT ** 2) * rng.standard_normal(N_DAYS)
            else:
                logvar = s + m["b"] * np.concatenate([[0.0], s[:-1]])       # today's shock + b * yesterday's shock
            vol = 0.01 * np.exp(0.3 * rng.standard_normal())
            f, r = _stream(f"{cal}{j}", cal, m["close_h"], vol * np.exp(0.5 * logvar), rng, m["first"])
            frames.append(f)
            recs.append(r)
    return frames, recs


def build_store(frames, recs, name="planted") -> Store:
    bars, _ = validate_bars(pd.concat(frames, ignore_index=True), ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    return Store.build(bars, MetaTable.from_dict({"instruments": recs}), name=name)


def self_cfg(store_path: str, **over):
    exp = {
        "schema_version": "rmf-config/v1",
        "data": {"lookback": 16, "context_lookback": 16, "pair_window": 32, "min_observed": 8, "horizon_max": 5,
                 "eval_dh": [list(c) for c in CELLS], "batch": 256, "horizons_per_step": 2, "delays": [0, 1],
                 "placebo": {"shift_min_bars": 5, "shift_max_bars": 40}},
        "feature": {"extra_scale_features": True, "calendar_har": True},
        "net": {"family": "D", "mode": "self", "head_shape": "pooled", "loc_mode": "structured", "head_scale": "unit",
                "drift_mode": "zero", "scale_skip": "termstruct_q", "shape_state": True, "mixture_k": 4},
        "train": {"max_epochs": 3, "patience": 5, "warmup_steps": 5, "seed": 11, "deterministic": True, "lr": 0.003},
        "calibration": {"method": "sigma_scale"},
        "artifact": {"schema": "v2"},
        "label": {"span_slack_seconds": 0.0},
        "device": {"name": "cpu"},
        "panels": [{"name": PANEL, "path": store_path, "bar_seconds": 86400.0}],
        "split": dict(SPLIT),
    }
    for k, v in over.items():
        sec, key = k.split(".")
        exp.setdefault(sec, {})[key] = v
    return load_config(exp, command="train")


REL_KEYS = {"net.mode": "relational", "net.rel": "xs", "net.context_pool": "none", "data.xs_stats": True,
            "net.rel_min_peers": MIN_PEERS, "train.rel_min_group_rows": MIN_ROWS}


def rel_cfg(store_path: str, **over):
    return self_cfg(store_path, **{**REL_KEYS, **over})


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    """The store on disk, the SELF run (schema v2, a fitted ``sigma_scale`` calibration) and two REL runs on it: ``z2``
    (the single planted statistic) and ``all`` (the four default statistics)."""
    root = tmp_path_factory.mktemp("planted")
    frames, recs = planted_parts()
    store = build_store(frames, recs)
    spath = str(store.save(root / "store"))
    wfile = root / "weights.json"
    wfile.write_text(json.dumps({"version": "protocol_weights_v1",
                                 "cells": {PANEL: {f"{d},{h}": 1.0 for d, h in CELLS}}}), encoding="utf-8")
    rep_self = trainer.train(self_cfg(spath), root / "self", device="cpu", weights=WEIGHTS)
    reps = {"self": rep_self}
    for name, over in (("z2", {"net.rel_stats": ["z2"]}), ("all", {})):
        reps[name] = train_relational(root / "self" / "model.rmf", rel_cfg(spath, **over), root / f"rel_{name}",
                                      device="cpu", weights=WEIGHTS)
    return {"root": root, "store": store, "spath": spath, "wfile": wfile, "frames": frames, "recs": recs, "reps": reps,
            "art": {k: root / ("self" if k == "self" else f"rel_{k}") / "model.rmf" for k in reps}}


def effective(rep, market: str, stat: str = "z2") -> np.ndarray:
    """The loading of ``stat`` in ``market`` at every evaluation cell: ``B[g, s, :] . psi(d, h)``."""
    psi = termstruct_basis(torch.tensor([[list(map(float, c)) for c in CELLS]]))[0].double()
    return (psi @ torch.tensor(rep["relational"]["loadings"][market][stat], dtype=torch.float64)).numpy()


def numbers(preds) -> list:
    return [(p.status, p.forecast.weights, p.forecast.loc, p.forecast.scale, p.numbers) for p in preds]


# =================================================================================================== the planted factor
def test_planted_factor_is_recovered_with_the_right_sign_per_market(planted):
    rep = planted["reps"]["z2"]
    r, s = rep["relational"], rep["selection"]
    g = r["groups"]
    # support rule: three markets with enough rows are trained, the thin market keeps a zero loading
    assert r["trained_groups"] == ["XA", "XB", "XC"] and [g[m]["trained"] for m in MARKETS] == [True, True, True, False]
    assert all(g[m]["train_rows_counted"] >= MIN_ROWS for m in ("XA", "XB", "XC"))
    assert 0 < g["XT"]["train_rows_counted"] < MIN_ROWS and g["XT"]["train_rows_with_term"] >= g["XT"]["train_rows_counted"]
    assert g["XT"]["loading_norm"] == 0.0 and "XT" not in r["loadings"]
    # the fit lowers the trainer's loss on the training rows
    assert r["train"]["loss_after"] < r["train"]["loss_before"] - 1e-3 and r["train"]["lbfgs_iterations"] > 3
    assert r["train"]["queries"] == [list(c) for c in CELLS]
    # loadings: the sign of the planted factor at the cell it acts on (d = 0, h = 1: the next bar)
    ea, eb, ec = (effective(rep, m)[0] for m in ("XA", "XB", "XC"))
    assert ea > 0.05 and eb < -0.05
    # the market without the factor: near zero at every cell (its peers carry nothing about the target)
    assert np.abs(effective(rep, "XC")).max() < 0.25 * min(abs(ea), abs(eb))
    # dense selection slice: REL beats its SELF parent, resolved with day clusters and with 21-day blocks
    d = s["rel_minus_self"]
    assert d["day"]["diff"] < 0 and d["day"]["t"] < -3 and d["block21"]["t"] < -2
    assert d["day"]["diff"] == pytest.approx(s["rel"]["score"] - s["self"]["score"], abs=1e-12)
    # REL Stage C changes only the positive scale multiplier, never the mixture's sign probability:
    # an improved sCRPS is NOT evidence of a directional edge.
    direction = s["direction_brier"]
    assert 0.0 <= direction["self"] <= 1.0 and direction["rel"] == direction["self"]
    assert direction["rel_minus_self"]["day"]["diff"] == 0.0
    assert direction["rel_minus_self"]["block21"]["diff"] == 0.0
    for group in s["by_group"].values():
        assert group["direction_brier"]["diff"] == 0.0
    for cell in s["per_cell"].values():
        assert cell["direction_brier_diff"] == 0.0
    bg = s["by_group"]
    assert bg["XA"]["day"]["diff"] < 0 and bg["XA"]["day"]["t"] < -3 and bg["XB"]["day"]["diff"] < 0
    assert abs(bg["XC"]["day"]["diff"]) < 0.2 * abs(bg["XA"]["day"]["diff"])
    assert bg["XT"]["day"]["diff"] == 0.0 and bg["XT"]["trained"] is False and bg["XT"]["anchors_with_term"] > 0
    assert s["anchors"] == sum(v["anchors"] for v in bg.values()) and s["anchors_with_term"] == s["anchors"]
    # the gain sits where the factor acts: the next-bar cell
    assert s["per_cell"]["0,1"]["diff"] < 3 * s["per_cell"]["1,1"]["diff"] and s["per_cell"]["0,1"]["diff"] < 0
    # the four default statistics: the same reading (a negative, resolved paired difference; XT untouched)
    full = planted["reps"]["all"]
    assert full["selection"]["rel_minus_self"]["day"]["diff"] < 0 and full["selection"]["rel_minus_self"]["day"]["t"] < -2
    assert full["relational"]["trained_groups"] == ["XA", "XB", "XC"]
    assert full["relational"]["stats"] == ["z2", "gk", "f9", "har1"] and full["n_params_added"] == 5 * 4 * 5
    assert full["selection"]["by_group"]["XT"]["day"]["diff"] == 0.0


def test_the_dense_training_rows_and_the_report(planted):
    rep = planted["reps"]["z2"]
    cfg = rel_cfg(planted["spath"], **{"net.rel_stats": ["z2"]})
    tr_s, tr_e, se_s, se_e = (iso_to_ns(SPLIT[k]) for k in R.SPLIT_KEYS)
    prep = trainer.truncate_prepared(prepare(planted["store"], FeatureConfig.from_config(cfg)), se_e)
    panel = trainer.panel_from_config(cfg["panels"][0], prep)
    assert rep["relational"]["train"]["anchors"] == len(dd.dense_anchors(prep, panel, tr_s, tr_e))
    assert rep["selection"]["anchors"] == len(dd.dense_anchors(prep, panel, se_s, se_e)) == len(
        anchors(prep, panel, se_s, se_e, stride=1, mode="target_close"))
    assert rep["kind"] == "relational_head" and rep["stage"] == "frozen_base" and rep["variant"] == "REL"
    assert rep["parent_model_id"] == planted["reps"]["self"]["model_id"] and rep["data_version_equals_parent"] is True
    assert rep["config_hash"] == config_hash(cfg) and rep["sealed_data_used"] is False
    assert json.loads((planted["root"] / "rel_z2" / "training.json").read_text(encoding="utf-8"))["model_id"] == rep["model_id"]
    assert json.loads((planted["root"] / "rel_z2" / "config.json").read_text(encoding="utf-8")) == cfg


# =================================================================================================== the artifact
def test_rel_artifact_is_the_parent_plus_the_loadings(planted):
    par = load_artifact(planted["art"]["self"])
    for name, n_stats in (("z2", 1), ("all", 4)):
        art = load_artifact(planted["art"][name])
        assert set(art.tensors) == set(par.tensors) | {"xs.B"}
        for k, v in par.tensors.items():                                             # byte-equal, dtype and shape included
            assert art.tensors[k].dtype == v.dtype and art.tensors[k].shape == v.shape
            assert art.tensors[k].tobytes() == v.tobytes(), k
        B = art.tensors["xs.B"]
        assert B.dtype == np.float32 and B.shape == (5, n_stats, 5)                  # UNKNOWN + four calendars
        assert not B[0].any() and not B[4].any() and B[1].any() and B[2].any()        # UNKNOWN and the thin market: zero
        assert art.parent_model_id == par.model_id and art.update_kind == "relational_head"
        assert art.is_v2 and art.variant == "REL" and art.base_model_id == par.model_id and par.variant == "SELF"
        assert art.cat_vocab == par.cat_vocab and art.feature_schema == par.feature_schema
        assert art.predict_limits == par.predict_limits and art.scope["supported"] == par.scope["supported"]
        assert art.calibration == par.calibration and par.calibration["method"] == "sigma_scale"   # not refitted
        assert art.model_id == planted["reps"][name]["model_id"] != par.model_id
        net = art.configs["net"]
        assert net["mode"] == "relational" and net["rel"] == "xs" and net["context_pool"] == "none"
        assert net["rel_min_peers"] == MIN_PEERS and net.get("rel_stats", ["z2", "gk", "f9", "har1"]) == (
            ["z2"] if name == "z2" else ["z2", "gk", "f9", "har1"])
        assert {k: v for k, v in net.items() if k not in R.REL_NET_KEYS} == {
            k: v for k, v in par.configs["net"].items() if k not in R.REL_NET_KEYS}
        data = art.configs["data"]
        assert data["xs_stats"] is True and data["xs_min_peers"] == MIN_PEERS and data["xs_stat_names"] == net.get(
            "rel_stats", ["z2", "gk", "f9", "har1"])
        assert {k: v for k, v in data.items() if not k.startswith("xs_")} == par.configs["data"]
        for sec in ("feature", "label", "train", "split", "calibration"):
            assert art.configs[sec] == par.configs[sec]
        assert art.configs["relational"]["stage"] == "frozen_base" and art.configs["relational"]["min_group_rows"] == MIN_ROWS
        assert art.configs["relational"]["base_config_hash"] == par.configs["config_hash"]
        assert art.meta["base_model_id"] == par.model_id
    # nothing is ever overwritten
    with pytest.raises(FileExistsError):
        train_relational(planted["art"]["self"], rel_cfg(planted["spath"]), planted["root"] / "rel_all", device="cpu",
                         weights=WEIGHTS)
    assert load_artifact(planted["art"]["all"]).model_id == planted["reps"]["all"]["model_id"]


def test_frozen_rel_ternary_uses_target_only_and_preserves_law(planted, tmp_path):
    cfg = rel_cfg(planted["spath"], **{"train.ternary_direction": "grid"})
    train_relational(planted["art"]["self"], cfg, tmp_path / "directed", device="cpu", weights=WEIGHTS)
    old = load_artifact(planted["art"]["all"])
    new = load_artifact(tmp_path / "directed" / "model.rmf")
    assert not new.configs["ternary"]["peers"]
    assert new.configs["ternary"]["law_order"] == old.model_id != new.model_id
    assert old.calibration == new.calibration
    assert old.tensors.keys() == new.tensors.keys()
    for key in old.tensors:
        np.testing.assert_array_equal(old.tensors[key], new.tensors[key])


def test_two_runs_give_the_same_loadings_tensors_and_model_id(planted, tmp_path):
    first = planted["reps"]["all"]
    again = train_relational(planted["art"]["self"], rel_cfg(planted["spath"]), tmp_path / "again", device="cpu",
                             weights=WEIGHTS)
    assert again["model_id"] == first["model_id"]
    a, b = load_artifact(planted["art"]["all"]), load_artifact(tmp_path / "again" / "model.rmf")
    assert set(a.tensors) == set(b.tensors) and all(a.tensors[k].tobytes() == b.tensors[k].tobytes() for k in a.tensors)
    assert again["relational"]["loadings"] == first["relational"]["loadings"]
    assert again["relational"]["train"] == first["relational"]["train"]
    for k in ("self", "rel", "rel_minus_self", "by_group", "per_cell", "raw_score"):
        assert again["selection"][k] == first["selection"][k], k
    # the file differs in its timestamp only: the same header apart from created_at, the same tensor bytes
    assert a.configs == b.configs and a.scope == b.scope and a.calibration == b.calibration


# =================================================================================================== API / degradation
def test_api_degrades_exactly_to_the_self_artifact(planted):
    store, a_self, a_rel = planted["store"], planted["art"]["self"], planted["art"]["all"]
    targets = [sid("XA0"), sid("XB3"), sid("XC5"), sid("XT1")]
    kw = dict(asof=ASOF, queries=QS, device="cpu")
    p_self = predict(a_self, store, targets, None, **kw)
    assert all(p.status == "OK" for p in p_self)
    # (1) context = []: bit-equal to the SELF artifact, calibration included; NO_CONTEXT; no pooled peer
    p_none = predict(a_rel, store, targets, [], **kw)
    assert numbers(p_none) == numbers(p_self)
    assert all("NO_CONTEXT" in p.warnings and p.forecast.n_context_pooled == 0 for p in p_none)
    assert all(p.forecast.model_id == planted["reps"]["all"]["model_id"] for p in p_none)
    # (2) the full context: n_context_pooled = xs_n = the same-market peers; the trained markets move, the thin one
    # (a zero loading) is the parent's forecast bit for bit although it has its peers
    p_full = predict(a_rel, store, targets, None, **kw)
    by_t = {t: [p for p in p_full if p.forecast.target_stream == t] for t in targets}
    ref = {t: [p for p in p_self if p.forecast.target_stream == t] for t in targets}
    for t, n in ((sid("XA0"), 7), (sid("XB3"), 7), (sid("XC5"), 7), (sid("XT1"), 3)):
        assert all(p.forecast.n_context_pooled == n and p.forecast.selection_method == "xs_market" for p in by_t[t])
        assert all("NO_CONTEXT" not in p.warnings for p in by_t[t])
    assert numbers(by_t[sid("XT1")]) == numbers(ref[sid("XT1")])
    for t in (sid("XA0"), sid("XB3")):
        assert numbers(by_t[t]) != numbers(ref[t])
        for p, q in zip(by_t[t], ref[t]):                                            # the term acts on the scale only
            assert p.forecast.weights == q.forecast.weights and p.forecast.scale != q.forecast.scale
    # (3) fewer than rel_min_peers same-market peers (peers of other markets do not count): the parent's forecast
    few = [sid("XA1"), sid("XA2"), sid("XB0"), sid("XB1"), sid("XB2"), sid("XB4"), sid("XC0")]
    p_few = predict(a_rel, store, [sid("XA0"), sid("XB3")], few, **kw)
    a0, b3 = p_few[:len(QS)], p_few[len(QS):]
    assert numbers(a0) == numbers(ref[sid("XA0")])
    assert all(p.forecast.n_context_pooled == 2 and "NO_CONTEXT" in p.warnings for p in a0)
    assert all(p.forecast.n_context_pooled == 4 and "NO_CONTEXT" not in p.warnings for p in b3)
    assert numbers(b3) != numbers(ref[sid("XB3")])
    # exactly rel_min_peers peers: the term is on; the context is a set (order, duplicates, the target itself)
    three = [sid("XA3"), sid("XA1"), sid("XA2")]
    p3 = predict(a_rel, store, [sid("XA0")], three, **kw)
    assert all(p.forecast.n_context_pooled == 3 and "NO_CONTEXT" not in p.warnings for p in p3)
    assert numbers(p3) != numbers(ref[sid("XA0")])
    assert numbers(predict(a_rel, store, [sid("XA0")], three[::-1] + three + [sid("XA0")], **kw)) == numbers(p3)
    # the SELF artifact itself is untouched by the context
    assert numbers(predict(a_self, store, targets, few, **kw)) == numbers(p_self)
    # a future bar never changes a forecast: the store cut right after the as-of gives the same numbers
    cut = Store.build(validate_bars(pd.concat(planted["frames"], ignore_index=True).query("available_at <= @ASOF"),
                                    ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)[0],
                      MetaTable.from_dict({"instruments": planted["recs"]}), name="cut")
    assert numbers(predict(a_rel, cut, targets, None, **kw)) == numbers(p_full)
    # two REL artifacts with different statistics are not one ensemble (their batches differ): refused, as ever
    with pytest.raises(Exception, match="incompatible"):
        predict([a_rel, planted["art"]["z2"]], store, targets, None, **kw)


def test_loadings_follow_the_category_values_of_a_reordered_store_vocabulary(planted):
    """A store whose calendar list starts with a NEW value ("AAAA" sorts first, so every store code moves): the v2 REL
    artifact maps the VALUES through its own vocabulary -- the same forecasts for the old targets, and an UNKNOWN market
    (code 0) for the new one, which is therefore the SELF parent's forecast."""
    rng = np.random.default_rng(99)
    frames, recs = list(planted["frames"]), list(planted["recs"])
    for j in range(5):
        f, r = _stream(f"AAAA{j}", "AAAA", 12, 0.012 * np.exp(0.5 * rng.standard_normal(N_DAYS)), rng)
        frames.append(f)
        recs.append(r)
    store2 = build_store(frames, recs, "planted2")
    assert store2.meta.vocab["calendar_id"] == ["AAAA", "XA", "XB", "XC", "XT"]
    assert planted["store"].meta.vocab["calendar_id"] == ["XA", "XB", "XC", "XT"]
    a_self, a_rel = planted["art"]["self"], planted["art"]["all"]
    old = [sid("XA0"), sid("XB3"), sid("XT1")]
    kw = dict(asof=ASOF, queries=QS, device="cpu")
    base = predict(a_rel, planted["store"], old, None, **kw)
    moved = predict(a_rel, store2, old, None, **kw)                                  # the new streams are other-market
    assert numbers(moved) == numbers(base)
    assert [p.forecast.n_context_pooled for p in moved] == [p.forecast.n_context_pooled for p in base]
    new = predict(a_rel, store2, [sid("AAAA0")], None, **kw)
    ref = predict(a_self, store2, [sid("AAAA0")], None, **kw)
    assert all(p.status == "OK" for p in new) and numbers(new) == numbers(ref)
    assert all(p.forecast.n_context_pooled == 0 and "NO_CONTEXT" in p.warnings for p in new)


# =================================================================================================== records / diagnostic
def test_records_and_dense_diagnostic_score_the_rel_run(planted, tmp_path):
    root, rep = planted["root"], planted["reps"]["all"]
    # ---- evaluate.write_records on the REL artifact: the API's numbers, the peer count in n_context_pooled
    out = tmp_path / "rel.parquet"
    start, end = ASOF - 3 * DAY_NS, ASOF + 2 * DAY_NS
    r = write_records([planted["art"]["all"]], planted["spath"], None, start=start, end=end, dh=None, out_parquet=out,
                      system="D-rel", variant="REL", seed=11, fold="F", panel=PANEL, device="cpu")
    tbl = pq.read_table(out).to_pandas()
    assert r["n_rows"] == len(tbl) > 0 and r["model_id"] == rep["model_id"]
    assert set(tbl["selection_method"]) == {"xs_market"} and set(tbl["n_context_pooled"]) == {7, 3}
    row = tbl[(tbl["target_stream"] == sid("XA0")) & (tbl["d"] == 0) & (tbl["h"] == 1)].iloc[-1]
    api = predict(planted["art"]["all"], planted["spath"], [sid("XA0")], None, asof=int(pd.Timestamp(row["asof"]).value), queries=[Query(0, 1)],
                  device="cpu")[0]
    assert api.status == "OK" and api.forecast.n_context_pooled == int(row["n_context_pooled"]) == 7
    np.testing.assert_allclose(np.array(api.forecast.loc), np.array(row["loc"]), rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.array(api.forecast.scale), np.array(row["scale"]), rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.array(api.forecast.weights), np.array(row["weights"]), rtol=1e-12, atol=0)
    # ---- scripts/dense_diagnostic.py on the two run directories: the report's scores and paired difference
    js = tmp_path / "dense.json"
    code = dd.main(["--runs", str(root / "self"), str(root / "rel_all"), "--labels", "self", "rel", "--checkpoint", "best",
                    "--pairs", "rel:self", "--out", str(js), "--weights", str(planted["wfile"]), "--threads", "1",
                    "--check-trainer"])
    assert code == 0                                                                 # incl. the recorded selection scores
    res = json.loads(js.read_text(encoding="utf-8"))
    runs = {x["label"]: x["checkpoints"]["best"] for x in res["runs"]}
    sel = rep["selection"]
    assert runs["self"]["scores"]["as_is"]["primary"] == pytest.approx(sel["self"]["score"], abs=1e-12)
    assert runs["rel"]["scores"]["as_is"]["primary"] == pytest.approx(sel["rel"]["score"], abs=1e-12)
    assert runs["rel"]["scores"]["as_is"]["se"] == pytest.approx(sel["rel"]["se"], rel=1e-9)
    assert runs["rel"]["trainer_check"]["ok"] and runs["rel"]["trainer_check"]["recorded"] == pytest.approx(sel["raw_score"])
    pair = res["pairs"][0]["as_is"]
    assert pair["diff"] == pytest.approx(sel["rel_minus_self"]["day"]["diff"], abs=1e-12)
    assert pair["se"] == pytest.approx(sel["rel_minus_self"]["day"]["se"], rel=1e-9)
    assert res["slice"]["anchors"] == sel["anchors"]


def test_clustered_se_helpers_equal_the_diagnostic_script():
    rng = np.random.default_rng(4)
    L = rng.normal(size=(500, 3))
    V = rng.random((500, 3)) < 0.8
    w = np.array([1.0, 0.0, 2.0])
    asof = rng.integers(0, 40, size=500) * DAY_NS + rng.integers(0, DAY_NS, size=500)
    for bd in (1, 7):
        assert np.array_equal(R.cluster_ids(asof, bd), dd.cluster_ids(asof, bd))
        a, b = R.cells_score_se(L, V, w, R.cluster_ids(asof, bd)), dd.cells_score_se(L, V, w, dd.cluster_ids(asof, bd))
        assert a["score"] == b["score"] and a["se"] == b["se"] and a["clusters"] == b["clusters"] and a["rows"] == b["rows"]
    p = R.paired(L, L * 0.5, V, w, asof, 1)
    s = dd.cells_score_se(np.where(V, 0.5 * L, 0.0), V, w, dd.cluster_ids(asof, 1))
    assert p["diff"] == pytest.approx(s["score"], abs=1e-15) and p["se"] == pytest.approx(s["se"], rel=1e-12)
    assert p["t"] == pytest.approx(s["score"] / s["se"], rel=1e-12)


# =================================================================================================== the fit
def test_stage_c_reports_the_loss_of_the_normalized_hidden_network():
    n = 20
    queries = torch.ones(n, 1, 2, dtype=torch.float64)
    psi = termstruct_basis(queries[:1])[0]
    xs = torch.zeros(n, 1, dtype=torch.float64)
    group = torch.ones(n, dtype=torch.long)
    present = torch.ones(n, dtype=torch.bool)
    peers = torch.full((n,), 2.0, dtype=torch.float64)
    own = torch.zeros(n, 1, dtype=torch.float64)
    net = XsTerm(2, 1, hidden=16, n_own=1, bound=0.8, norm_readout=True).double().eval()
    block = R.RelBlock(net, torch.device("cpu"))
    block.x = net.block_inputs(xs, present, peers, own)
    shape = (n, 1, 1)
    cache = {"logits": torch.zeros(shape, dtype=torch.float64), "mu": torch.zeros(shape, dtype=torch.float64),
             "sigma": torch.ones(shape, dtype=torch.float64), "f": torch.zeros(n, 1, dtype=torch.float64),
             "scale": torch.ones(n, 1, dtype=torch.float64), "y": torch.full((n, 1), 1.5, dtype=torch.float64),
             "valid": present[:, None], "group": group}
    weights = {"clip": 1.0, "w_nll": 1.0, "w_crps": 0.0, "dev": torch.device("cpu"), "chunk": 7}
    fitted, info = R.fit_stage(cache, xs, 2, [1], [1], psi, tuple(net.B.shape), l2=0.001,
                               lbfgs=None, kw=weights, block=block)
    with torch.no_grad():
        net.B.copy_(fitted)
        net.R.copy_(block.result["R"])
        net.trunk.load_state_dict(block.result["trunk"])
        term = net(queries, xs, group, present, psi=psi[None].expand(n, -1, -1), xs_n=peers, own=own)
        mult = term.exp()
        actual = (D.gmm_nll(cache["logits"], cache["mu"], cache["sigma"], cache["y"] / mult) + term).mean()
    assert torch.count_nonzero(net.R) > 0
    assert info["loss_after"] == pytest.approx(float(actual), rel=1e-13)


def test_the_fit_loss_is_the_trainer_loss_and_the_fit_is_deterministic():
    g = torch.Generator().manual_seed(0)
    n, q, k, s_dim = 400, 3, 4, 2
    logits, mu = torch.randn(n, q, k, generator=g), 0.3 * torch.randn(n, q, k, generator=g)
    sigma = 0.5 + torch.rand(n, q, k, generator=g)
    f0 = 0.2 * torch.randn(n, q, generator=g)
    scale = 0.01 * (1.0 + torch.rand(n, q, generator=g))
    xs = torch.randn(n, s_dim, generator=g)
    grp = torch.randint(0, 2, (n,), generator=g)
    psi = termstruct_basis(torch.tensor([[list(map(float, c)) for c in CELLS]]))[0]
    true = 0.25 * torch.randn(2, s_dim, psi.shape[1], generator=g)
    f_true = f0 + torch.einsum("ns,nsm->nm", xs, true[grp]) @ psi.T
    y = scale * torch.exp(f_true) * torch.randn(n, q, generator=g)
    valid = torch.rand(n, q, generator=g) < 0.9
    cache = {"logits": logits, "mu": mu, "sigma": sigma, "f": f0, "scale": scale, "y": y, "valid": valid,
             "pair": R.crps_pair(logits, mu, sigma)}
    kw = dict(clip=1.0, w_nll=1.0, w_crps=0.5, dev=torch.device("cpu"))
    P = 0.1 * torch.randn(2, s_dim, psi.shape[1], generator=g, dtype=torch.float64)

    def trainer_loss(p):                                                             # trainer.train, written out
        mult = torch.exp(torch.clamp(f0.double() + torch.einsum("ns,nsm->nm", xs.double(), p[grp]) @ psi.double().T, -1, 1))
        z = y.double() / (scale.double() * mult)
        per = 1.0 * (D.gmm_nll(logits.double(), mu.double(), sigma.double(), z) + torch.log(mult)) \
            + 0.5 * D.gmm_crps(logits.double(), mu.double(), sigma.double(), z) * mult
        return (per * valid).sum() / valid.sum()

    for chunk in (37, 400, 10_000):                                                  # the chunking does not change the value
        assert R.data_loss(cache, xs, grp, psi, P, chunk=chunk, **kw) == pytest.approx(float(trainer_loss(P)), rel=1e-13)
    # the gradient that L-BFGS reads is the gradient of that loss
    Pg = P.clone().requires_grad_(True)
    R.data_loss(cache, xs, grp, psi, Pg, chunk=37, backward=True, **kw)
    Pa = P.clone().requires_grad_(True)
    trainer_loss(Pa).backward()
    assert torch.allclose(Pg.grad, Pa.grad, rtol=1e-10, atol=1e-13)
    # the fit: lowers the loss, recovers the planted loadings' effect, identical twice, ridge shrinks towards zero
    fit = dict(n_fit_groups=2, l2=1e-4, chunk=64, **kw)
    P1, i1 = R.fit_loadings(cache, xs, grp, psi, **fit)
    P2, i2 = R.fit_loadings(cache, xs, grp, psi, **fit)
    assert torch.equal(P1, P2) and i1 == i2 and i1["loss_after"] < i1["loss_before"] - 0.05 and i1["iterations"] > 3
    eff_fit, eff_true = torch.einsum("gsm,qm->gsq", P1, psi.double()), torch.einsum("gsm,qm->gsq", true.double(), psi.double())
    assert torch.corrcoef(torch.stack([eff_fit.flatten(), eff_true.flatten()]))[0, 1] > 0.9
    P3, _ = R.fit_loadings(cache, xs, grp, psi, **{**fit, "l2": 100.0})
    assert P3.abs().max() < 0.05 * P1.abs().max()
    # no row / no group: zero loadings, no loss
    empty = {k2: v[:0] for k2, v in cache.items()}
    P0, i0 = R.fit_loadings(empty, xs[:0], grp[:0], psi, **fit)
    assert not P0.any() and i0["loss_before"] is None and i0["n_rows"] == 0


# =================================================================================================== support rule / parents
def test_support_rule_no_market_reaches_the_minimum(planted, tmp_path):
    rep = train_relational(planted["art"]["self"], rel_cfg(planted["spath"], **{"train.rel_min_group_rows": 10 ** 6}),
                           tmp_path / "thin", device="cpu", weights=WEIGHTS)
    assert rep["relational"]["trained_groups"] == [] and rep["relational"]["loadings_norm"] == 0.0
    assert rep["relational"]["train"]["loss_before"] is None and rep["relational"]["train"]["fit_rows"] == 0
    s = rep["selection"]
    assert s["rel_minus_self"]["day"]["diff"] == 0.0 and s["rel"]["score"] == s["self"]["score"]
    art = load_artifact(tmp_path / "thin" / "model.rmf")
    assert not art.tensors["xs.B"].any() and art.parent_model_id == planted["reps"]["self"]["model_id"]
    kw = dict(asof=ASOF, queries=QS, device="cpu")
    targets = [sid("XA0"), sid("XT1")]
    assert numbers(predict(tmp_path / "thin" / "model.rmf", planted["store"], targets, None, **kw)) == numbers(
        predict(planted["art"]["self"], planted["store"], targets, None, **kw))


def test_a_schema_v1_parent_gives_a_v1_rel_artifact(planted, tmp_path):
    spath = planted["spath"]
    v1 = {"artifact.schema": "v1", "calibration.method": "none"}
    trainer.train(self_cfg(spath, **v1), tmp_path / "self1", device="cpu", weights=WEIGHTS)
    rep = train_relational(tmp_path / "self1" / "model.rmf", rel_cfg(spath, **v1, **{"net.rel_stats": ["z2"]}),
                           tmp_path / "rel1", device="cpu", weights=WEIGHTS)
    par, art = load_artifact(tmp_path / "self1" / "model.rmf"), load_artifact(tmp_path / "rel1" / "model.rmf")
    assert not par.is_v2 and not art.is_v2 and art.variant is None and art.cat_vocab is None
    assert art.parent_model_id == par.model_id and art.update_kind == "relational_head" and rep["variant"] is None
    assert rep["relational"]["trained_groups"] == ["XA", "XB", "XC"] and rep["selection"]["rel_minus_self"]["day"]["diff"] < 0
    assert all(art.tensors[k].tobytes() == v.tobytes() for k, v in par.tensors.items())
    kw = dict(asof=ASOF, queries=QS, device="cpu")
    t = [sid("XA0"), sid("XT1")]
    assert numbers(predict(tmp_path / "rel1" / "model.rmf", planted["store"], t, [], **kw)) == numbers(
        predict(tmp_path / "self1" / "model.rmf", planted["store"], t, None, **kw))
    full = predict(tmp_path / "rel1" / "model.rmf", planted["store"], t, None, **kw)
    assert [p.forecast.n_context_pooled for p in full] == [7] * 3 + [3] * 3
    # the schema follows the parent: a config that asks for the other one is refused
    with pytest.raises(R.RelationalError, match="schema"):
        train_relational(tmp_path / "self1" / "model.rmf", rel_cfg(spath, **{"calibration.method": "none"}),
                         tmp_path / "bad", device="cpu", weights=WEIGHTS)


def test_refusals(planted, tmp_path):
    spath, a_self = planted["spath"], planted["art"]["self"]
    n = [0]

    def refused(match, art=a_self, exc=R.RelationalError, **over):
        n[0] += 1
        with pytest.raises(exc, match=match):
            train_relational(art, rel_cfg(spath, **over), tmp_path / f"r{n[0]}", device="cpu", weights=WEIGHTS)
        assert not (tmp_path / f"r{n[0]}" / "model.rmf").exists()

    refused("SELF artifact", art=planted["art"]["all"])                              # the parent is a REL artifact
    refused("net.mode='relational'", **{"net.mode": "pooled"})
    refused("ONLY context path", **{"net.context_pool": "state"})
    refused("joint", **{"train.rel_stage": "joint"})
    refused("split.train_end", **{"split.train_end": "2016-08-01T00:00:00+00:00"})
    refused("feature configuration", **{"feature.clip_ret": 8.0})
    refused("data configuration", **{"data.lookback": 24, "data.pair_window": 32})
    refused("differs from the parent's in", **{"net.mixture_k": 6})
    with pytest.raises(R.RelationalError, match="rel='xs'"):                         # not a REL config at all
        cfg = self_cfg(spath)
        train_relational(a_self, cfg, tmp_path / "plain", device="cpu", weights=WEIGHTS)
    with pytest.raises(R.RelationalError, match="no cell with weight"):
        train_relational(a_self, rel_cfg(spath), tmp_path / "w", device="cpu", weights=ProtocolWeights({("OTHER", 0, 1): 1.0}))
    with pytest.raises(R.RelationalError, match="device argument"):
        train_relational(a_self, {**rel_cfg(spath), "device": {"name": "cuda"}}, tmp_path / "d", device="cpu", weights=WEIGHTS)


# =================================================================================================== command line / trainer
def test_command_line(planted, tmp_path, capsys):
    out = tmp_path / "cli"
    code = R.main(["--self-run", str(planted["root"] / "self"), "--out", str(out), "--device", "cpu",
                   "--set", f"net.rel_min_peers={MIN_PEERS}", "--set", f"train.rel_min_group_rows={MIN_ROWS}",
                   "--set", 'net.rel_stats=["z2"]', "--weights", str(planted["wfile"]), "--tag", "system=D-rel",
                   "--tag", "fold=F1"])
    assert code == 0
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    # the SELF run's config.json + the relational keys == the config of the module's z2 run: the same model
    assert line["model_id"] == planted["reps"]["z2"]["model_id"] and line["trained_groups"] == ["XA", "XB", "XC"]
    assert line["rel_minus_self"]["day"]["diff"] == planted["reps"]["z2"]["selection"]["rel_minus_self"]["day"]["diff"]
    art = load_artifact(out / "model.rmf")
    assert art.meta["system"] == "D-rel" and art.meta["fold"] == "F1"
    # a model.rmf path works as well; an existing output directory is refused with a non-zero code
    assert R.main(["--self-run", str(planted["art"]["self"]), "--out", str(out), "--device", "cpu"]) == 1


def test_joint_training_through_the_ordinary_trainer(planted, tmp_path):
    """``train.rel_stage="joint"`` is the ordinary trainer with ``net.rel="xs"``: the batches carry the xs keys, every
    tensor (``xs.B`` included) is trained, the artifact loads and predicts with the peer count."""
    cfg = rel_cfg(planted["spath"], **{"train.rel_stage": "joint", "train.max_epochs": 1, "data.row_stride": 4})
    rep = trainer.train(cfg, tmp_path / "joint", device="cpu", weights=WEIGHTS)
    art = load_artifact(tmp_path / "joint" / "model.rmf")
    assert "xs.B" in art.tensors and art.tensors["xs.B"][1:].any() and not art.tensors["xs.B"][0].any()
    assert art.parent_model_id is None and art.variant == "REL" and rep["mode"] == "relational"
    p = predict(tmp_path / "joint" / "model.rmf", planted["store"], [sid("XA0")], None, asof=ASOF, queries=QS, device="cpu")
    assert all(x.status == "OK" and x.forecast.n_context_pooled == 7 for x in p)
    # a SELF config never builds the keys (the earlier batches): its dedupe option is still admitted, REL's is refused
    with pytest.raises(trainer.TrainingError, match="dedupe_bars"):
        trainer.train(rel_cfg(planted["spath"], **{"train.dedupe_bars": True}), tmp_path / "dd", device="cpu", weights=WEIGHTS)


@pytest.mark.parametrize("options", [
    {"train.rel_forward_gate": True},
    {"train.rel_fit_direction_lbfgs": True},
    {"train.rel_forward_gate": True, "train.rel_selection_guard": "no_worse"},
    {"train.rel_forward_gate": True, "train.rel_gate_direction": "no_worse"},
    {"train.rel_gate_holdout": 0.25},
])
def test_new_full_hybrid_joint_fit_rejects_frozen_gates_before_writing(tmp_path, options):
    bar = 86400.0
    panels = [{"name": PANEL, "path": str(tmp_path / "missing-store"), "bar_seconds": bar}]
    extra = {**P.preset_overrides("full-hybrid", "REL", bar), **options}
    config = P.profile_config("REL", bar, panels=panels, split=SPLIT, device="cpu", extra=extra)

    for out, fit in ((tmp_path / "direct", lambda path: trainer.train(config, path, device="cpu")),
                     (tmp_path / "facade", lambda path: L.train("REL", bar, panels=panels, split=SPLIT,
                                                               out_dir=path, device="cpu", preset="full-hybrid",
                                                               extra=options))):
        with pytest.raises(trainer.TrainingError, match="require train.rel_stage='frozen_base'") as error:
            fit(out)
        assert all(key in str(error.value) for key in options)
        assert "train.rel_forward_gate=false" in str(error.value)
        assert "train.rel_gate_holdout=0" in str(error.value)
        assert not out.exists()


def test_new_joint_fit_with_implicit_network_mode_rejects_frozen_gates(tmp_path):
    cfg = rel_cfg(str(tmp_path / "missing-store"), **{
        "train.rel_stage": "joint", "train.rel_forward_gate": True,
    })
    del cfg["net"]["mode"]
    partial = validate_config(cfg, command="train")
    assert "mode" not in partial["net"]
    assert joint_rel_config_diagnostics(partial)["inactive_train_options"]["train.rel_l2"] == partial["train"]["rel_l2"]
    out = tmp_path / "fit"
    with pytest.raises(trainer.TrainingError, match="train.rel_forward_gate.*require train.rel_stage='frozen_base'"):
        trainer.train(partial, out, device="cpu")
    assert not out.exists()


@pytest.mark.parametrize("family, rel, mode, stage", [
    ("A", "none", "self", "joint"),
    ("D", "xs", "self", "joint"),
    ("D", "xs", "relational", "frozen_base"),
])
def test_joint_fit_guard_leaves_other_training_paths_available(tmp_path, monkeypatch, family, rel, mode, stage):
    class OutputCheckReached(Exception):
        pass

    def check_out_dir(out, resume):
        raise OutputCheckReached

    monkeypatch.setattr(trainer, "_check_out_dir", check_out_dir)
    cfg = {"net": {"family": family, "rel": rel, "mode": mode},
           "train": {"rel_stage": stage, "rel_forward_gate": True, "rel_l2": 0.35}}
    assert joint_rel_config_diagnostics(cfg) == {}
    with pytest.raises(OutputCheckReached):
        trainer.train(cfg, tmp_path / "fit", device="cpu")


def test_legacy_joint_checkpoint_with_frozen_gates_preserves_resume(planted, tmp_path):
    cfg = rel_cfg(planted["spath"], **{"train.rel_stage": "joint", "train.rel_forward_gate": True,
            "train.rel_selection_guard": "no_worse", "train.rel_gate_direction": "no_worse", "net.rel_loc": True,
            "train.max_epochs": 2, "train.row_stride": 128, "train.selection_max_rows": 24})
    out = tmp_path / "legacy"
    rel = out / "rel"
    out.mkdir()
    (out / L.MANIFEST_FILE).write_text(json.dumps({
        "schema": L.FACADE_SCHEMA, "variant": "REL", "bar_seconds": 86400.0,
        "external": False, "seed": cfg["train"]["seed"], "config_rel": cfg,
    }), encoding="utf-8")
    with pytest.raises(trainer.TrainingError, match="require train.rel_stage='frozen_base'"):
        L.resume(out, "cpu", weights=WEIGHTS)
    assert not rel.exists()

    # Use the low-level fit steps to write the checkpoint as the previous entry point did.
    rel.mkdir()
    run = trainer.prepare_run(cfg, rel, device="cpu", weights=WEIGHTS, hooks={"stop_after_epoch": 1})
    trainer.prepare_fit(run)
    assert trainer.fit_loop(run)["interrupted"]
    saved_config = (rel / "config.json").read_bytes()
    before = trainer.read_checkpoint(rel / "last.pt", map_location="cpu")
    assert before["config_hash"] == config_hash(cfg) and before["state"]["epoch"] == 1
    report = L.resume(out, "cpu", weights=WEIGHTS)
    assert not report["interrupted"] and report["epochs_run"] == 2
    after = trainer.read_checkpoint(rel / "last.pt", map_location="cpu")
    assert after["config_hash"] == before["config_hash"] and after["state"]["epoch"] == 2
    assert (rel / "config.json").read_bytes() == saved_config
    model = load_artifact(report["artifacts"]["rel"])
    assert model.model_id == report["model_id"] and model.configs["train"]["rel_forward_gate"] is True
    rows = predict(report["artifacts"]["rel"], planted["store"], [sid("XA0")], None, asof=ASOF, queries=QS, device="cpu")
    assert all(row.status == "OK" for row in rows)


def test_signed_rel_location_stage_c_toy_fits_direction_and_keeps_scale_distinct():
    """Pure synthetic, deterministic regression of the actual Stage-C loss and Brier gradient; NO market skill claim."""
    n, q, k = 256, 2, 2
    gen = torch.Generator().manual_seed(507)
    sign = torch.where(torch.arange(n) % 2 == 0, 1.0, -1.0)
    y = (0.75 * sign + 0.15 * torch.randn(n, generator=gen)).unsqueeze(-1).expand(n, q).clone()
    lg = torch.zeros(n, q, k)
    mu = torch.zeros(n, q, k)
    sg = torch.ones(n, q, k) * 0.45
    cache = {"logits": lg, "mu": mu, "sigma": sg,
             "pair": R.crps_pair(lg, mu, sg), "f": torch.zeros(n, q),
             "scale": torch.ones(n, q), "y": y, "valid": torch.ones(n, q, dtype=torch.bool)}
    x = sign[:, None].float()
    group = torch.zeros(n, dtype=torch.long)
    psi = torch.ones(q, 1)
    location = {"bound": 0.8}
    P, fit = R.fit_loadings(cache, x, group, psi, n_fit_groups=1,
                             clip=1.0, w_nll=1.0, w_crps=1.0, w_brier=0.2,
                             l2=1e-3, dev=torch.device("cpu"),
                             lbfgs={"lr": 1.0, "max_iter": 60, "max_eval": 85, "history_size": 10,
                                    "line_search_fn": "strong_wolfe", "tolerance_grad": 1e-9,
                                    "tolerance_change": 1e-12}, location=location)
    assert fit["loss_before"] is not None and fit["loss_after"] < fit["loss_before"]
    assert P.shape == (1, 1, 1) and location["P"].shape == P.shape
    assert float(location["P"][0, 0, 0]) > 0.1
    from rmf.models.xs import bounded
    shift = bounded(x.double() * location["P"][0, 0, 0], 0.8)
    mu_after = mu.double() + shift.unsqueeze(-1)
    y0 = torch.zeros(n, q, dtype=torch.float64)
    prob_before = D.gmm_prob_above(lg.double(), mu.double(), sg.double(), y0)
    prob_after = D.gmm_prob_above(lg.double(), mu_after, sg.double(), y0)
    target = (y > 0).double()
    assert ((prob_after - target) ** 2).mean() < ((prob_before - target) ** 2).mean()


def test_stage_c_records_effective_objective_and_uses_selected_label_support(planted, tmp_path):
    # Only (1, 1) carries positive protocol weight. Yesterday's last one-bar
    # return is known, but a delayed one-bar label at that origin is not.
    cfg = rel_cfg(planted["spath"], **{
        "net.rel_loc": True, "net.rel_stats": ["z2", "ret", "relative_strength"],
        "train.w_brier": .05, "train.rel_fit_direction_lbfgs": True,
    })
    weights = ProtocolWeights({(PANEL, d, h): float((d, h) == (1, 1)) for d, h in CELLS})
    report = R.train_relational(planted["art"]["self"], cfg, tmp_path / "signed", device="cpu",
                                weights=weights, lbfgs={"max_iter": 3})
    record = report["relational"]
    fit = record["train"]
    assert fit["fit_valid_cells"] > 0
    assert fit["fit_rows"] == fit["fit_valid_cells"]
    assert sum(record["groups"][g]["train_rows_counted"] for g in record["trained_groups"]) == fit["fit_rows"]
    saved = load_artifact(tmp_path / "signed" / "model.rmf").configs["relational"]
    assert saved["fit_query_subset"] == fit["fit_query_subset"] == [[1, 1]]
    assert saved["w_brier"] == fit["w_brier"] == .35
    assert saved["rel_fit_direction_lbfgs"] is fit["rel_fit_direction_lbfgs"] is True


def test_direction_option_reaches_stored_loadings_at_fixed_brier(planted, tmp_path):
    parent = load_artifact(planted["art"]["self"])
    loadings = []
    for active in (False, True):
        cfg = rel_cfg(planted["spath"], **{
            "net.rel_loc": True, "net.rel_stats": ["z2", "ret", "breadth"],
            "train.w_brier": .25, "train.rel_fit_direction_lbfgs": active,
        })
        dest = tmp_path / str(active)
        R.train_relational(planted["art"]["self"], cfg, dest, device="cpu", weights=WEIGHTS,
                           lbfgs={"max_iter": 8, "line_search_fn": "strong_wolfe"})
        path = dest / "model.rmf"
        art = load_artifact(path)
        for key, tensor in parent.tensors.items():
            np.testing.assert_array_equal(art.tensors[key], tensor)
        loadings.append(art.tensors["xs.loc_B"])
        preds = predict(path, planted["store"], [sid("XA0")], None, asof=ASOF, queries=QS, device="cpu")
        assert preds and all(p.status == "OK" for p in preds)
    assert np.isfinite(loadings).all()
    assert not np.allclose(*loadings)


def test_signed_rel_location_stage_c_artifact_roundtrip(planted, tmp_path):
    """The opt-in block must train on the SAME SELF parent and survive save/load with the frozen gate."""
    settings = {"net.rel_loc": True, "net.rel_loc_bound": 0.4,
                "net.rel_stats": ["z2", "ret", "breadth"],
                "train.rel_forward_gate": True, "train.rel_gate_blocks": 2}
    rep = R.train_relational(planted["art"]["self"], rel_cfg(planted["spath"], **settings),
                             tmp_path / "signed_rel", device="cpu", weights=WEIGHTS,
                             lbfgs={"lr": 1.0, "max_iter": 16, "max_eval": 25, "history_size": 8,
                                    "line_search_fn": "strong_wolfe"})
    art = load_artifact(tmp_path / "signed_rel" / "model.rmf")
    par = load_artifact(planted["art"]["self"])
    assert rep["model_id"] == art.model_id and art.parent_model_id == par.model_id
    assert art.configs["net"]["rel_loc"] is True
    assert art.tensors["xs.loc_B"].shape == art.tensors["xs.B"].shape
    assert rep["relational"]["signed_location"]["bound"] == 0.4
    assert rep["selection"]["direction_brier"]["self"] is not None
    assert rep["selection"]["direction_brier"]["rel"] is not None
    assert set(par.tensors) <= set(art.tensors)
    for name, arr in par.tensors.items():
        np.testing.assert_array_equal(arr, art.tensors[name])
    # A rejected market has zero scale AND signed location: no phantom direction or volatility contribution.
    for market, rec in rep["relational"]["groups"].items():
        if not rec["trained"]:
            g = rec["code"]
            assert not np.any(art.tensors["xs.B"][g])
            assert not np.any(art.tensors["xs.loc_B"][g])


def test_stage_c_never_fits_a_stat_the_scale_branch_masks(planted, tmp_path):
    out = tmp_path / "masked_rel"
    cfg = rel_cfg(planted["spath"], **{
        "net.rel_stats": ["relative_strength"], "net.rel_structured_mask": True,
        "net.rel_loc": False,
    })
    report = R.train_relational(planted["art"]["self"], cfg, out, device="cpu", weights=WEIGHTS,
                                lbfgs={"lr": 1.0, "max_iter": 8, "line_search_fn": "strong_wolfe"})
    art = load_artifact(out / "model.rmf")
    result = report["relational"]["train"]
    assert report["relational"]["trained_groups"]
    assert np.count_nonzero(art.tensors["xs.B"]) == 0
    assert result["loss_after"] == result["loss_before"]


def test_stage_c_conditional_location_learns_synthetic_peer_own_interaction():
    """An independent algebraic toy: peer state alone is constant, target state predicts the sign."""
    n, q, k = 128, 2, 2
    own = torch.where(torch.arange(n) % 2 == 0, 1.0, -1.0)
    y = (0.7 * own).unsqueeze(1).expand(n, q).clone()
    lg = torch.zeros(n, q, k)
    mu = torch.zeros(n, q, k)
    sg = torch.ones(n, q, k) * 0.5
    cache = {"logits": lg, "mu": mu, "sigma": sg, "pair": R.crps_pair(lg, mu, sg),
             "f": torch.zeros(n, q), "scale": torch.ones(n, q), "y": y,
             "valid": torch.ones(n, q, dtype=torch.bool)}
    x = torch.ones(n, 1)
    idx = torch.zeros(n, dtype=torch.long)
    psi = torch.ones(q, 1)
    loc = {"bound": 0.8, "conditional": True, "own": own}
    P, report = R.fit_loadings(cache, x, idx, psi, n_fit_groups=1, clip=1.0,
                                w_nll=1.0, w_crps=1.0, w_brier=0.2, l2=1e-3,
                                dev=torch.device("cpu"), location=loc,
                                lbfgs={"lr": 1.0, "max_iter": 50, "max_eval": 70,
                                       "history_size": 8, "line_search_fn": "strong_wolfe"})
    assert report["loss_after"] < report["loss_before"]
    assert P.shape == loc["P"].shape == loc["Q"].shape == (1, 1, 1)
    assert float(loc["Q"][0, 0, 0]) > 0.1
    assert abs(float(loc["P"][0, 0, 0])) < 0.2


def test_conditional_rel_artifact_includes_new_tensor_and_frozen_parent(planted, tmp_path):
    cfg = rel_cfg(planted["spath"], **{"net.rel_loc": True, "net.rel_loc_own": True,
                                      "net.rel_stats": ["z2", "ret_lag1", "lag1_coverage"]})
    rep = R.train_relational(planted["art"]["self"], cfg, tmp_path / "conditional_rel", device="cpu", weights=WEIGHTS,
                             lbfgs={"lr": 1.0, "max_iter": 15, "max_eval": 22, "history_size": 6,
                                    "line_search_fn": "strong_wolfe"})
    artifact = load_artifact(tmp_path / "conditional_rel" / "model.rmf")
    parent = load_artifact(planted["art"]["self"])
    assert artifact.parent_model_id == parent.model_id
    assert "xs.loc_B" in artifact.tensors and "xs.loc_C" in artifact.tensors
    assert artifact.tensors["xs.loc_C"].shape == artifact.tensors["xs.B"].shape
    assert rep["relational"]["signed_location"]["target_interaction"] is True
    assert rep["selection"]["direction_brier"]["rel"] is not None
    for name in parent.tensors:
        np.testing.assert_array_equal(parent.tensors[name], artifact.tensors[name])
    for rec in rep["relational"]["groups"].values():
        if not rec["trained"]:
            assert not artifact.tensors["xs.loc_C"][rec["code"]].any()


def test_conditional_rel_new_market_vocab_extension_has_zero_direction_rows(planted, tmp_path):
    """A live REL signed location must remain safely extendable to newly listed markets."""
    from rmf import adapt
    rel_dir = tmp_path / "rel_parent"
    cfg = rel_cfg(planted["spath"], **{"net.rel_loc": True, "net.rel_loc_own": True,
                                      "net.rel_stats": ["z2", "ret_lag1"]})
    R.train_relational(planted["art"]["self"], cfg, rel_dir, device="cpu", weights=WEIGHTS,
                        lbfgs={"lr": 1.0, "max_iter": 8, "max_eval": 12,
                               "history_size": 4, "line_search_fn": "strong_wolfe"})
    original_path = rel_dir / "model.rmf"
    old = load_artifact(original_path)
    new_path = tmp_path / "expanded.rmf"
    rep = adapt.extend_vocabulary(original_path, new_path, what_is_new="new calendar",
                                   add={"calendar_id": ["SYN-NEW"]})
    assert rep["outcome"] == "extended"
    art = load_artifact(new_path)
    assert set(rep["grown"]) == {"xs.B", "xs.loc_B", "xs.loc_C"}
    for name in ("xs.B", "xs.loc_B", "xs.loc_C"):
        a, b = old.tensors[name], art.tensors[name]
        np.testing.assert_array_equal(a, b[:-1])
        assert b.shape[0] == a.shape[0] + 1 and not np.any(b[-1])
    assert art.parent_model_id == old.model_id


def test_prior_peer_snapshot_is_same_target_market_time_causal_and_order_invariant():
    """Independent array test: prior anchor only, no future/other-market/other-target contamination."""
    base = 100 * DAY_NS
    items = [
        ("A@86400.0", 0, base + 1 * DAY_NS),  # no history
        ("B@86400.0", 0, base + 1 * DAY_NS),  # independent stream even in same market
        ("A@86400.0", 1, base + 2 * DAY_NS),
        ("A@86400.0", 2, base + 3 * DAY_NS),  # group changed: old A observations excluded
        ("A@86400.0", 3, base + 4 * DAY_NS),
        ("A@86400.0", 4, base + 5 * DAY_NS),
        ("B@86400.0", 1, base + 5 * DAY_NS),
        ("U@86400.0", 0, base + 5 * DAY_NS),  # UNKNOWN group excluded
    ]
    x = np.arange(8, dtype=np.float32)[:, None]
    cnt = np.array([4, 6, 4, 4, 4, 0, 4, 10], dtype=np.int32)
    grp = np.array([1, 1, 1, 2, 2, 2, 1, 0], dtype=np.int64)
    prev, count, match = R.lagged_xs_control(items, x, cnt, grp, DAY_NS)
    assert match.tolist() == [False, False, True, False, True, True, True, False]
    np.testing.assert_array_equal(prev[:, 0], [0, 0, 0, 0, 3, 4, 1, 0])
    np.testing.assert_array_equal(count, [0, 0, 4, 0, 4, 4, 6, 0])
    # The value at the source was frozen as-of in the past; changing future rows
    # cannot affect snapshots of the earlier targets.
    changed = x.copy()
    changed[5:] = -999
    earlier, earlier_n, earlier_match = R.lagged_xs_control(items, changed, cnt, grp, DAY_NS)
    np.testing.assert_array_equal(earlier[:5], prev[:5])
    np.testing.assert_array_equal(earlier_n[:5], count[:5])
    np.testing.assert_array_equal(earlier_match[:5], match[:5])
    perm = np.array([6, 3, 7, 0, 5, 1, 4, 2])
    inverse = np.argsort(perm)
    shuffled, cn, m = R.lagged_xs_control([items[i] for i in perm], x[perm], cnt[perm], grp[perm], DAY_NS)
    np.testing.assert_array_equal(shuffled[inverse], prev)
    np.testing.assert_array_equal(cn[inverse], count)
    np.testing.assert_array_equal(m[inverse], match)
    with pytest.raises(R.RelationalError, match="positive"):
        R.lagged_xs_control(items, x, cnt, grp, 0)


def test_opt_in_lagged_context_score_is_restricted_to_matching_matured_rows(planted):
    """A post-fit placebo compares both REL policies over the identical chronologically purged labels."""
    start = "2016-10-01T00:00:00+00:00"
    end = "2016-12-01T00:00:00+00:00"
    baseline = R.score_window(planted["root"] / "rel_all", planted["root"] / "self",
                              start, end, weights=WEIGHTS, device="cpu")
    stressed = R.score_window(planted["root"] / "rel_all", planted["root"] / "self",
                              start, end, weights=WEIGHTS, device="cpu", lag_placebo_days=7)
    assert "lag_placebo" not in baseline
    assert stressed["rel_model_id"] == baseline["rel_model_id"]
    assert stressed["rel_minus_self"] == baseline["rel_minus_self"]
    assert stressed["direction_brier"] == baseline["direction_brier"]
    ctrl = stressed["lag_placebo"]
    assert ctrl["kind"] == "prior_same_target_peer_state"
    assert ctrl["days_min_shift"] == 7
    assert ctrl["status"] == "compared" and 0 < ctrl["anchors_matched"] < ctrl["anchors_total"]
    assert ctrl["matched_valid_cells"] > 0
    assert ctrl["live_rel_minus_lag_rel"]["diff"] is not None
    assert ctrl["direction_live_rel_minus_lag_rel"]["diff"] is not None
    with pytest.raises(R.RelationalError, match="integer"):
        R.score_window(planted["root"] / "rel_all", planted["root"] / "self",
                       start, end, weights=WEIGHTS, device="cpu", lag_placebo_days=0)

def test_stage_c_caches_pair_term_for_required_target_relative_crps(planted, tmp_path):
    cfg = rel_cfg(planted["spath"], **{
        "net.rel_loc": True, "net.rel_stats": ["relative_strength"],
        "train.w_crps": 0.0, "train.w_nll": 1.0,
    })
    report = R.train_relational(planted["art"]["self"], cfg, tmp_path / "required_pair", device="cpu",
                                weights=WEIGHTS, lbfgs={"lr": 1.0, "max_iter": 4, "max_eval": 6})
    fit = report["relational"]["train"]
    assert fit["fit_valid_cells"] > 0
    assert np.isfinite([fit["loss_before"], fit["loss_after"]]).all()


def test_strict_grid_rel_training_and_window_bind_implicit_rule(planted, tmp_path):
    cfg = rel_cfg(planted["spath"], **{"calibration.weights_version": "equal_all_supported_dh"})
    dest = tmp_path / "strict"
    rep = train_relational(planted["art"]["self"], cfg, dest, device="cpu")
    measured = R.score_window(dest, planted["root"] / "self", "2016-10-01T00:00:00+00:00",
                              "2016-12-01T00:00:00+00:00", device="cpu")
    assert rep["weights_version"] == measured["weights_version"] == "equal_all_supported_dh"
    assert measured["primary_weights"] == {f"{d},{h}": 1.0 / len(CELLS) for d, h in CELLS}
    assert dd.main(["--runs", str(dest), "--checkpoint", "best", "--threads", "1",
                    "--out", str(tmp_path / "dense-strict.json"), "--check-trainer"]) == 0
    with pytest.raises(R.RelationalError, match="no valid selection rows"):
        R.score_window(dest, planted["root"] / "self", "2016-10-01T00:00:00+00:00",
                       "2016-10-03T00:00:00+00:00", device="cpu")
