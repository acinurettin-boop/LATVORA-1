"""REL v2: the per-market forward-validated admission gate of the frozen-base relational fit and the ``score``
sub-command (``rmf/relational.py``; ```` section 14.3).  CPU, a synthetic store written to disk,
tiny networks.

Synthetic daily panel, three markets of eight streams (the generator of ``test_relational_training``: a common daily shock
``s_t`` per market; the NEXT bar's log variance of every stream moves by ``b_t * s_t``, so the peers' squared returns of
today -- the statistic ``z2`` -- predict the target's next-bar variance with a loading of the sign of ``b``):

* ``GA``  a STABLE planted factor, ``b = +1.2`` on every day;
* ``GF``  the factor FLIPS SIGN: ``b = +1.2`` up to the end of the second third of the training span, ``-1.2`` in the last
  third and in the selection span -- a loading fitted on the first third helps on the second (fold 1) and one fitted on
  the first two thirds hurts on the last (fold 2);
* ``GN``  NO common factor (every stream has its own shock of the same total size).

Under test: the gate off leaves the artifact as it was (the same tensors and model id as a config written before the
keys); the gate admits ``GA`` (a loading of the planted sign), rejects ``GF`` and ``GN`` (loadings exactly zero, the
market's forecasts bit-equal to the SELF parent's) and the selection paired difference of ``GF`` is not above the ungated
one; an admitted market's objective is the ungated one; only training rows enter the gate (other bars at/after
``train_end`` change nothing in the gate statistics nor in the loadings); determinism; ``score`` reproduces the training
report's selection numbers on the selection window, never reads at/after ``--end`` and refuses a window beyond the
research seal.
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch

from rmf import config as C
from rmf import relational as R
from rmf import trainer
from rmf.api import predict
from rmf.artifact import load_artifact
from rmf.bars import validate_bars
from rmf.calibration import forward_block_edges
from rmf.config import ConfigError, config_hash, iso_to_ns, load_config
from rmf.ids import MetaTable
from rmf.models.fourier import termstruct_basis
from rmf.policy import SealViolation
from rmf.store import Store
from test_relational_training import (ASOF, B_PLANT, CELLS, DAY_NS, H_NS, N_DAYS, QS, REL_KEYS, SPLIT, T0, WEIGHTS, PANEL,
                                      effective, numbers, self_cfg, sid)

GATE_KEYS = ("rel_forward_gate", "rel_gate_blocks", "rel_gate_se_mult", "rel_gate_block_days")
TRAIN_START, TRAIN_END, SEL_START, SEL_END = (iso_to_ns(SPLIT[k]) for k in R.SPLIT_KEYS)
EDGES = forward_block_edges((TRAIN_START, TRAIN_END), 3)
MIN_ROWS = 1000                                  # every market reaches it on the first third of the training span
N_STREAMS = 8
# market: close hour (UTC), the planted loading: "stable" (+b), "flip" (+b before EDGES[2], -b from it on), None (no factor)
MARKETS = {"GA": dict(close_h=21, kind="stable"), "GF": dict(close_h=15, kind="flip"), "GN": dict(close_h=9, kind=None)}
SEED = 7


def gate_parts(late_seed: int | None = None) -> tuple[list, list]:
    """Frames and metadata records of the panel (module docstring).  ``late_seed``: every random draw of a bar that
    closes at/after ``train_end`` comes from this second generator instead -- the same bars before ``train_end``, other
    bars from it on."""
    rng = np.random.default_rng(SEED)
    alt = None if late_seed is None else np.random.default_rng(late_seed)
    frames, recs = [], []
    for cal, m in MARKETS.items():
        close_t = T0 + (np.arange(N_DAYS, dtype=np.int64) + 1) * DAY_NS + m["close_h"] * H_NS
        late = close_t >= TRAIN_END

        def draw(*lead, late=late):
            x = rng.standard_normal(lead + (N_DAYS,))
            if alt is not None:
                x[..., late] = alt.standard_normal(lead + (N_DAYS,))[..., late]
            return x

        s = draw()                                                              # the market's common shock of each day
        b = np.where(close_t < EDGES[2], B_PLANT, -B_PLANT) if m["kind"] == "flip" else np.full(N_DAYS, B_PLANT)
        for j in range(N_STREAMS):
            if m["kind"] is None:                                               # no common factor: the stream's own shock
                logvar = np.sqrt(1.0 + B_PLANT ** 2) * draw()
            else:
                logvar = s + b * np.concatenate([[0.0], s[:-1]])                # today's shock + b_t * yesterday's shock
            sd = 0.01 * np.exp(0.3 * rng.standard_normal()) * np.exp(0.5 * logvar)
            r = sd * draw()
            wig = np.abs(draw(2)) * 0.3 * sd
            c = 100.0 * np.exp(np.cumsum(r))
            o = np.concatenate([[100.0], c[:-1]])
            iid = f"{cal}{j}"
            frames.append(pd.DataFrame({
                "instrument_id": np.full(N_DAYS, iid, dtype=object), "bar_seconds": np.full(N_DAYS, 86400.0),
                "bar_open": close_t - DAY_NS, "bar_close": close_t, "available_at": close_t, "received_at": close_t,
                "revision_id": np.zeros(N_DAYS, dtype=np.int32), "open": o, "high": np.maximum(o, c) * np.exp(wig[0]),
                "low": np.minimum(o, c) * np.exp(-wig[1]), "close": c, "volume": np.full(N_DAYS, np.nan)}))
            recs.append({"instrument_id": iid, "economic_id": iid, "asset_class": "equity", "quote_currency": "USD",
                         "venue": "SYN", "calendar_id": cal, "volume_kind": "base", "price_adjustment": "none",
                         "roll_policy": None, "effective_from_ns": int(T0 - DAY_NS), "effective_to_ns": None,
                         "available_at_ns": int(T0 - DAY_NS), "revision_id": 0})
    return frames, recs


def build_store(frames, recs, name="gate", before_ns: int | None = None) -> Store:
    bars = pd.concat(frames, ignore_index=True)
    if before_ns is not None:
        bars = bars[bars["available_at"] < before_ns]
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    return Store.build(bars, MetaTable.from_dict({"instruments": recs}), name=name)


def rel_cfg(store_path: str, **over):
    return self_cfg(store_path, **{**REL_KEYS, "train.rel_min_group_rows": MIN_ROWS, "net.rel_stats": ["z2"], **over})


def gated_cfg(store_path: str, **over):
    return rel_cfg(store_path, **{"train.rel_forward_gate": True, **over})


def without_gate_keys(cfg: dict) -> dict:
    """The config as it was written before the gate keys existed."""
    out = copy.deepcopy(cfg)
    for k in GATE_KEYS:
        del out["train"][k]
    return out


def gate_of(rep) -> dict:
    """The gate record without its wall-clock entry."""
    return {k: v for k, v in rep["relational"]["gate"].items() if k != "seconds"}


def loading_bytes(path) -> bytes:
    return load_artifact(path).tensors["xs.B"].tobytes()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """The store on disk, the SELF run and two REL runs on it: ``off`` (no gate) and ``on`` (the gate)."""
    root = tmp_path_factory.mktemp("gate")
    frames, recs = gate_parts()
    store = build_store(frames, recs)
    spath = str(store.save(root / "store"))
    wfile = root / "weights.json"
    wfile.write_text(json.dumps({"version": "protocol_weights_v1",
                                 "cells": {PANEL: {f"{d},{h}": 1.0 for d, h in CELLS}}}), encoding="utf-8")
    reps = {"self": trainer.train(self_cfg(spath), root / "self", device="cpu", weights=WEIGHTS)}
    reps["off"] = R.train_relational(root / "self" / "model.rmf", rel_cfg(spath), root / "off", device="cpu", weights=WEIGHTS)
    reps["on"] = R.train_relational(root / "self" / "model.rmf", gated_cfg(spath), root / "on", device="cpu", weights=WEIGHTS)
    return {"root": root, "store": store, "spath": spath, "wfile": wfile, "frames": frames, "recs": recs, "reps": reps,
            "art": {k: root / k / "model.rmf" for k in reps}}


# =================================================================================================== keys
def test_gate_keys_default_off_and_hash_neutral():
    cfg = load_config()
    want = {"rel_forward_gate": False, "rel_gate_blocks": 3, "rel_gate_se_mult": 1.0, "rel_gate_block_days": 21}
    for key, default in want.items():
        assert cfg["train"][key] == default == C.HASH_NEUTRAL_DEFAULTS[f"train.{key}"]      # defaults.json holds the default
        assert trainer.OPTIONAL_TRAIN_ARTIFACT_DEFAULTS[key] == default
        assert type(cfg["train"][key]) is type(default)
    assert config_hash(cfg) == config_hash(without_gate_keys(cfg))                          # explicit defaults hash alike
    assert config_hash(load_config(overrides=["train.rel_forward_gate=true"])) != config_hash(cfg)
    assert all(k not in trainer.artifact_train_section(cfg["train"]) for k in want)
    assert R.gate_options(cfg["train"]) == {"on": False, "blocks": 3, "se_mult": 1.0, "block_days": 21}
    assert R.gate_options({}) == R.gate_options(cfg["train"])                               # a config written before the keys
    for bad in ("train.rel_gate_blocks=1", "train.rel_gate_block_days=0", "train.rel_gate_se_mult=-1.0"):
        with pytest.raises(ConfigError):
            load_config(overrides=[bad])
    with pytest.raises(R.RelationalError, match="rel_gate_blocks"):
        R.gate_options({"rel_forward_gate": True, "rel_gate_blocks": 1})


# =================================================================================================== gate off
def test_gate_off_is_the_earlier_artifact_bit_for_bit(world, tmp_path):
    spath, a_self = world["spath"], world["art"]["self"]
    off = world["reps"]["off"]
    cfg = rel_cfg(spath)
    assert cfg["train"]["rel_forward_gate"] is False
    # a config written before the keys existed: the same model id, tensors, report
    old = R.train_relational(a_self, without_gate_keys(cfg), tmp_path / "old", device="cpu", weights=WEIGHTS)
    assert old["model_id"] == off["model_id"] and old["config_hash"] == off["config_hash"]
    a, b = load_artifact(world["art"]["off"]), load_artifact(tmp_path / "old" / "model.rmf")
    assert set(a.tensors) == set(b.tensors) and all(a.tensors[k].tobytes() == b.tensors[k].tobytes() for k in a.tensors)
    assert a.configs == b.configs and a.scope == b.scope and a.calibration == b.calibration
    for rep in (off, old):
        assert "gate" not in rep["relational"] and "gate_s" not in rep["timings"]
        assert all(set(g) == {"code", "train_rows_with_term", "train_rows_counted", "trained", "loading_norm"}
                   for g in rep["relational"]["groups"].values())
    assert "forward_gate" not in a.configs["relational"]
    assert old["relational"] == off["relational"]
    for k in ("self", "rel", "rel_minus_self", "by_group", "per_cell", "raw_score"):
        assert old["selection"][k] == off["selection"][k], k
    # the gate's settings are not read while it is off: the same loadings
    other = R.train_relational(a_self, rel_cfg(spath, **{"train.rel_gate_blocks": 5, "train.rel_gate_se_mult": 3.0,
                                                         "train.rel_gate_block_days": 7}),
                               tmp_path / "other", device="cpu", weights=WEIGHTS)
    assert loading_bytes(tmp_path / "other" / "model.rmf") == a.tensors["xs.B"].tobytes()
    assert "gate" not in other["relational"] and other["relational"]["trained_groups"] == ["GA", "GF", "GN"]


# =================================================================================================== the gate
def test_gate_admits_the_stable_market_and_rejects_the_flipped_and_the_factor_free_one(world):
    off, on = world["reps"]["off"], world["reps"]["on"]
    g = on["relational"]["gate"]
    assert (g["blocks"], g["se_mult"], g["block_days"]) == (3, 1.0, 21)
    assert g["span"] == [TRAIN_START, TRAIN_END] and g["edges"] == EDGES and len(EDGES) == 4
    assert EDGES[1] - EDGES[0] == EDGES[2] - EDGES[1] and abs((EDGES[3] - EDGES[2]) - (EDGES[1] - EDGES[0])) <= 2
    # ---- the folds: fit on blocks <= j, score block j + 1
    assert [f["fold"] for f in g["folds"]] == [1, 2]
    for j, f in enumerate(g["folds"], start=1):
        assert (f["fit_end"], f["score_start"], f["score_end"]) == (EDGES[j], EDGES[j], EDGES[j + 1])
        assert f["trained_groups"] == ["GA", "GF", "GN"] and f["loss_after"] < f["loss_before"]
        assert 0 < f["fit_rows"] <= f["fit_anchors"] and f["score_anchors"] > 0
    f1, f2 = g["folds"]
    full = on["relational"]["train"]
    assert f1["fit_anchors"] < f2["fit_anchors"] < full["anchors"] and f1["fit_rows"] < f2["fit_rows"] < full["fit_rows"]
    assert f1["fit_anchors"] + f1["score_anchors"] == f2["fit_anchors"]                    # consecutive blocks
    assert f2["fit_anchors"] + f2["score_anchors"] == full["anchors"]                      # ... of the training rows only
    # ---- the decisions
    m = g["markets"]
    assert list(m) == ["GA", "GF", "GN"] and g["admitted"] == ["GA"]
    assert [m[k]["decision"] for k in m] == ["admitted", "rejected", "rejected"]
    assert all(m[k]["fitted_folds"] == 2 and m[k]["supported"] for k in m)
    for k, v in m.items():
        p = v["pooled"]
        assert p["block_days"] == 21 and p["rows"] == sum(f["rows"] for f in v["folds"]) > 0
        assert v["admitted"] == (p["diff"] < -1.0 * p["se"]) and p["t"] == pytest.approx(p["diff"] / p["se"])
        assert all(f["fitted"] and f["fit_rows_counted"] >= MIN_ROWS and f["loading_norm"] > 0 for f in v["folds"])
        assert sum(f["anchors"] for f in v["folds"]) == f1["score_anchors"] // 3 + f2["score_anchors"] // 3
    # the stable market: helps forward in both folds
    assert m["GA"]["pooled"]["t"] < -2 and all(f["diff"] < 0 for f in m["GA"]["folds"])
    # the flipped market: the loading of the first third helps on the second, the loading of two thirds hurts on the last
    assert m["GF"]["folds"][0]["diff"] < 0 < m["GF"]["folds"][1]["diff"] and m["GF"]["pooled"]["diff"] > 0
    psi01 = termstruct_basis(torch.tensor([[[0.0, 1.0]]]))[0, 0].double().numpy()
    for f in g["folds"]:                                                                  # both fold loadings: the old sign
        assert float(psi01 @ np.array(f["loadings"]["GF"]["z2"])) > 0.05
        assert float(psi01 @ np.array(f["loadings"]["GA"]["z2"])) > 0.05
    # the factor-free market: no resolved forward gain
    assert not m["GN"]["pooled"]["diff"] < -m["GN"]["pooled"]["se"]
    # ---- the final fit: only the admitted market is fitted, the others are exactly zero
    r = on["relational"]
    assert r["trained_groups"] == ["GA"] and list(r["loadings"]) == ["GA"]
    assert {k: (v["supported"], v["admitted"], v["trained"]) for k, v in r["groups"].items()} == {
        "GA": (True, True, True), "GF": (True, False, False), "GN": (True, False, False)}
    assert effective(on, "GA")[0] > 0.05                                                   # the planted sign
    art = load_artifact(world["art"]["on"])
    B = art.tensors["xs.B"]
    assert B[1].any() and not B[0].any() and not B[2].any() and not B[3].any()
    assert r["groups"]["GF"]["loading_norm"] == 0.0 == r["groups"]["GN"]["loading_norm"]
    assert art.configs["relational"]["forward_gate"] == {"blocks": 3, "se_mult": 1.0, "block_days": 21, "admitted": ["GA"]}
    assert art.model_id == on["model_id"] != off["model_id"] and art.parent_model_id == world["reps"]["self"]["model_id"]
    par = load_artifact(world["art"]["self"])
    assert all(art.tensors[k].tobytes() == v.tobytes() for k, v in par.tensors.items())
    # all training rows of the supported markets stay in the final objective (the ungated one): the same rows, the same
    # starting loss, and the admitted market's loading is the ungated fit's
    assert full["fit_rows"] == off["relational"]["train"]["fit_rows"]
    assert full["fit_valid_cells"] == off["relational"]["train"]["fit_valid_cells"]
    assert full["loss_before"] == off["relational"]["train"]["loss_before"]
    assert off["relational"]["train"]["loss_after"] < full["loss_after"] < full["loss_before"]
    B_off = load_artifact(world["art"]["off"]).tensors["xs.B"]
    assert B_off[2].any() and B_off[3].any()
    np.testing.assert_allclose(B[1], B_off[1], rtol=0, atol=2e-3 * float(np.abs(B_off[1]).max()))
    # ---- selection slice: the flipped market is the SELF parent bit for bit; ungated, its loading hurts there
    s_on, s_off = on["selection"]["by_group"], off["selection"]["by_group"]
    assert s_on["GF"]["day"]["diff"] == 0.0 == s_on["GN"]["day"]["diff"] and s_on["GF"]["trained"] is False
    assert s_off["GF"]["day"]["diff"] > 0 and s_on["GF"]["day"]["diff"] <= s_off["GF"]["day"]["diff"]
    assert s_on["GF"]["block21"]["diff"] <= s_off["GF"]["block21"]["diff"]
    assert s_on["GA"]["day"]["diff"] < 0 and s_on["GA"]["day"]["diff"] == pytest.approx(s_off["GA"]["day"]["diff"], rel=0.02)
    assert on["selection"]["rel_minus_self"]["day"]["diff"] < off["selection"]["rel_minus_self"]["day"]["diff"]


def test_a_rejected_market_is_served_as_the_self_parent(world):
    store, a_self, a_on = world["store"], world["art"]["self"], world["art"]["on"]
    targets = [sid("GA0"), sid("GF2"), sid("GN5")]
    kw = dict(asof=ASOF, queries=QS, device="cpu")
    p_self, p_on = predict(a_self, store, targets, None, **kw), predict(a_on, store, targets, None, **kw)
    assert all(p.status == "OK" for p in p_self + p_on)
    by = {t: ([p for p in p_on if p.forecast.target_stream == t], [p for p in p_self if p.forecast.target_stream == t])
          for t in targets}
    for t in (sid("GF2"), sid("GN5")):                                # rejected: bit-equal although the peers are there
        assert numbers(by[t][0]) == numbers(by[t][1])
        assert all(p.forecast.n_context_pooled == N_STREAMS - 1 for p in by[t][0])
    assert numbers(by[sid("GA0")][0]) != numbers(by[sid("GA0")][1])   # admitted: the term acts
    # the ungated artifact moves the flipped market
    p_off = predict(world["art"]["off"], store, [sid("GF2")], None, **kw)
    assert numbers(p_off) != numbers(by[sid("GF2")][1])


def test_gate_is_deterministic(world, tmp_path):
    first = world["reps"]["on"]
    again = R.train_relational(world["art"]["self"], gated_cfg(world["spath"]), tmp_path / "again", device="cpu",
                               weights=WEIGHTS)
    assert again["model_id"] == first["model_id"] and gate_of(again) == gate_of(first)
    assert loading_bytes(tmp_path / "again" / "model.rmf") == loading_bytes(world["art"]["on"])
    assert again["relational"]["loadings"] == first["relational"]["loadings"]
    assert again["relational"]["train"] == first["relational"]["train"]
    for k in ("self", "rel", "rel_minus_self", "by_group", "per_cell", "raw_score"):
        assert again["selection"][k] == first["selection"][k], k


def test_only_training_rows_enter_the_gate(world, tmp_path):
    """Another world from ``train_end`` on (every bar that closes at/after it is redrawn): the gate statistics, the
    decisions and the final loadings are the same bit for bit; the selection numbers are not."""
    first = world["reps"]["on"]
    frames2, recs2 = gate_parts(late_seed=991)
    a, b = pd.concat(world["frames"], ignore_index=True), pd.concat(frames2, ignore_index=True)
    early = (a["available_at"] < TRAIN_END).to_numpy()
    cols = ["open", "high", "low", "close"]
    assert np.array_equal(a.loc[early, cols].to_numpy(), b.loc[early, cols].to_numpy()) and early.sum() > 0
    assert (a.loc[~early, "close"].to_numpy() != b.loc[~early, "close"].to_numpy()).all() and (~early).sum() > 0
    spath2 = str(build_store(frames2, recs2, "gate2").save(tmp_path / "store2"))
    rep = R.train_relational(world["art"]["self"], gated_cfg(spath2), tmp_path / "late", device="cpu", weights=WEIGHTS)
    assert rep["data_version"] != first["data_version"] and rep["data_version_equals_parent"] is False
    assert gate_of(rep) == gate_of(first)
    assert loading_bytes(tmp_path / "late" / "model.rmf") == loading_bytes(world["art"]["on"])
    assert rep["relational"]["train"] == first["relational"]["train"]
    assert rep["relational"]["groups"] == first["relational"]["groups"]
    assert rep["selection"]["rel"]["score"] != first["selection"]["rel"]["score"]
    assert rep["selection"]["by_group"]["GA"]["day"]["diff"] != first["selection"]["by_group"]["GA"]["day"]["diff"]
    # a store that ends AT train_end cannot be trained on (no selection row), but its training rows are the same ones:
    # the gate reads nothing beyond them
    assert max(f["score_end"] for f in rep["relational"]["gate"]["folds"]) == TRAIN_END


def test_gate_settings_change_the_decision(world, tmp_path):
    """A stricter multiplier rejects the stable market too (zero loadings: the SELF parent); two blocks give one fold."""
    t = world["reps"]["on"]["relational"]["gate"]["markets"]["GA"]["pooled"]["t"]
    strict = R.train_relational(world["art"]["self"], gated_cfg(world["spath"], **{"train.rel_gate_se_mult": abs(t) + 1.0}),
                                tmp_path / "strict", device="cpu", weights=WEIGHTS)
    assert strict["relational"]["gate"]["admitted"] == [] and strict["relational"]["trained_groups"] == []
    assert strict["relational"]["gate"]["markets"]["GA"]["pooled"] == world["reps"]["on"]["relational"]["gate"]["markets"][
        "GA"]["pooled"]
    assert strict["relational"]["loadings_norm"] == 0.0 and strict["relational"]["train"]["loss_before"] is None
    assert strict["selection"]["rel_minus_self"]["day"]["diff"] == 0.0
    assert strict["selection"]["rel"]["score"] == strict["selection"]["self"]["score"]
    assert not load_artifact(tmp_path / "strict" / "model.rmf").tensors["xs.B"].any()
    two = R.train_relational(world["art"]["self"], gated_cfg(world["spath"], **{"train.rel_gate_blocks": 2}),
                             tmp_path / "two", device="cpu", weights=WEIGHTS)
    g = two["relational"]["gate"]
    assert len(g["folds"]) == 1 and g["edges"] == forward_block_edges((TRAIN_START, TRAIN_END), 2)
    assert g["folds"][0]["fit_end"] == g["edges"][1] and all(len(v["folds"]) == 1 for v in g["markets"].values())
    # a market that is never fitted in a fold (support rule on the fold's rows) has nothing to validate: not admitted
    thin = R.train_relational(world["art"]["self"], gated_cfg(world["spath"], **{"train.rel_min_group_rows": 4000}),
                              tmp_path / "thin", device="cpu", weights=WEIGHTS)
    g = thin["relational"]["gate"]
    assert all(c >= 4000 for c in (v["train_rows_counted"] for v in thin["relational"]["groups"].values()))
    assert all(v["supported"] and v["decision"] == "no_check" and v["fitted_folds"] == 0 and not v["admitted"]
               and v["pooled"]["diff"] == 0.0 and v["pooled"]["se"] == 0.0 for v in g["markets"].values())
    assert all(f["trained_groups"] == [] and f["loss_before"] is None for f in g["folds"])
    assert thin["relational"]["trained_groups"] == [] and thin["selection"]["rel_minus_self"]["day"]["diff"] == 0.0


def test_frozen_rows_stay_in_the_objective_of_the_fitted_groups():
    """``fit_stage``: a supported group that is not fitted keeps a zero loading and its rows stay in the mean, so the
    fitted group's loading is the one of the joint fit (the objective is separable in the groups)."""
    gen = torch.Generator().manual_seed(3)
    n, q, k = 600, 3, 4
    logits, mu = torch.randn(n, q, k, generator=gen), 0.3 * torch.randn(n, q, k, generator=gen)
    sigma = 0.5 + torch.rand(n, q, k, generator=gen)
    f0 = 0.2 * torch.randn(n, q, generator=gen)
    scale = 0.01 * (1.0 + torch.rand(n, q, generator=gen))
    xs = torch.randn(n, 1, generator=gen)
    grp = torch.randint(1, 3, (n,), generator=gen)
    psi = termstruct_basis(torch.tensor([[list(map(float, c)) for c in CELLS]]))[0]
    true = 0.3 * torch.randn(3, 1, psi.shape[1], generator=gen)
    y = scale * torch.exp(f0 + torch.einsum("ns,nsm->nm", xs, true[grp]) @ psi.T) * torch.randn(n, q, generator=gen)
    cache = {"logits": logits, "mu": mu, "sigma": sigma, "f": f0, "scale": scale, "y": y,
             "valid": torch.rand(n, q, generator=gen) < 0.9, "group": grp, "pair": R.crps_pair(logits, mu, sigma)}
    kw = dict(clip=1.0, w_nll=1.0, w_crps=0.5, dev=torch.device("cpu"), chunk=128)
    shape = (3, 1, psi.shape[1])
    lb = dict(R.LBFGS, tolerance_grad=1e-12, tolerance_change=1e-15)
    B_joint, i_joint = R.fit_stage(cache, xs, 3, [1, 2], [1, 2], psi, shape, l2=1e-3, lbfgs=lb, kw=kw)
    B_one, i_one = R.fit_stage(cache, xs, 3, [1, 2], [1], psi, shape, l2=1e-3, lbfgs=lb, kw=kw)
    assert B_joint[1].any() and B_joint[2].any() and not B_joint[0].any()
    assert B_one[1].any() and not B_one[2].any() and not B_one[0].any()
    assert torch.allclose(B_one[1], B_joint[1], rtol=0, atol=1e-5)
    assert i_one["n_rows"] == i_joint["n_rows"] and i_one["n_valid"] == i_joint["n_valid"]
    assert i_one["loss_before"] == i_joint["loss_before"] and i_joint["loss_after"] < i_one["loss_after"] < i_one["loss_before"]
    # dropping the other group's rows instead is a different objective (a larger share of the mean, hence a weaker ridge)
    B_drop, i_drop = R.fit_stage(cache, xs, 3, [1], [1], psi, shape, l2=1e-3, lbfgs=lb, kw=kw)
    assert i_drop["n_rows"] < i_one["n_rows"] and not torch.allclose(B_drop[1], B_one[1], rtol=0, atol=1e-5)
    # nothing to fit: zero loadings, no loss; a fitted group outside the loss rows is refused
    B_none, i_none = R.fit_stage(cache, xs, 3, [1, 2], [], psi, shape, l2=1e-3, lbfgs=lb, kw=kw)
    assert not B_none.any() and i_none == R.NO_FIT
    with pytest.raises(R.RelationalError, match="internal"):
        R.fit_stage(cache, xs, 3, [1], [2], psi, shape, l2=1e-3, lbfgs=lb, kw=kw)


# =================================================================================================== score
def test_score_reproduces_the_selection_numbers_without_refitting(world, tmp_path, capsys):
    for name in ("on", "off"):
        rep = world["reps"][name]
        res = R.score_window(world["root"] / name, world["root"] / "self", SPLIT["validation_start"],
                             SPLIT["validation_end"], weights=WEIGHTS)
        sel = rep["selection"]
        assert res["refit"] is False and res["rel_model_id"] == rep["model_id"] and res["self_model_id"] == rep["parent_model_id"]
        assert res["window"] == [SEL_START, SEL_END] and res["store_cut"] == SEL_END and res["block_days"] == 21
        assert res["anchors"] == sel["anchors"] and res["anchors_with_term"] == sel["anchors_with_term"]
        assert res["self"] == sel["self"] and res["rel"] == sel["rel"]
        assert res["rel_minus_self"] == {"day": sel["rel_minus_self"]["day"], "block": sel["rel_minus_self"]["block21"]}
        assert list(res["by_group"]) == list(sel["by_group"]) == ["GA", "GF", "GN"]
        for k, v in res["by_group"].items():
            assert v["day"] == sel["by_group"][k]["day"] and v["block"] == sel["by_group"][k]["block21"]
            assert v["anchors"] == sel["by_group"][k]["anchors"]
            assert v["loading_norm"] == pytest.approx(rep["relational"]["groups"][k]["loading_norm"])
        assert res["primary_weights"] == sel["primary_weights"] and res["data_version"] == rep["data_version"]
        assert res["window_starts_at_or_after_selection_end"] is False and res["sealed_data_used"] is False
    # other cluster sizes: the same difference, another block standard error
    res7 = R.score_window(world["art"]["on"], world["art"]["self"], SEL_START, SEL_END, weights=WEIGHTS, block_days=7)
    on = world["reps"]["on"]["selection"]["rel_minus_self"]
    assert res7["rel_minus_self"]["day"] == on["day"] and res7["rel_minus_self"]["block"]["diff"] == on["block21"]["diff"]
    assert res7["rel_minus_self"]["block"]["block_days"] == 7 and res7["rel_minus_self"]["block"]["clusters"] > on["block21"]["clusters"]
    # ---- the command line: the same numbers, a new json file, nothing overwritten, the artifacts untouched
    out = tmp_path / "score.json"
    before = (world["art"]["on"].read_bytes(), sorted(p.name for p in (world["root"] / "on").iterdir()))
    args = ["score", "--rel-run", str(world["root"] / "on"), "--self-run", str(world["root"] / "self"), "--start",
            SPLIT["validation_start"], "--end", SPLIT["validation_end"], "--weights", str(world["wfile"]), "--out", str(out)]
    assert R.main(args) == 0
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["rel_minus_self"] == {"day": on["day"], "block": on["block21"]} and line["kind"] == "relational_score"
    assert json.loads(out.read_text(encoding="utf-8"))["rel_minus_self"] == line["rel_minus_self"]
    assert R.main(args) == 1 and "exists" in capsys.readouterr().err                      # never overwritten
    assert before == (world["art"]["on"].read_bytes(), sorted(p.name for p in (world["root"] / "on").iterdir()))


def test_score_reads_nothing_at_or_after_the_window_end(world):
    """A window inside the history: the result from the full store on disk (cut at ``end`` when it is loaded) equals the
    result from a store that physically ends before ``end``; with the bars from ``end`` on redrawn, too."""
    start, end = "2016-10-01T00:00:00+00:00", "2016-12-15T00:00:00+00:00"
    drop = ("data_version", "seconds", "device_report")
    ref = R.score_window(world["root"] / "on", world["root"] / "self", start, end, weights=WEIGHTS)
    assert ref["store_cut"] == iso_to_ns(end) and 0 < ref["anchors"] < world["reps"]["on"]["selection"]["anchors"]
    assert ref["rel_minus_self"]["day"]["diff"] != world["reps"]["on"]["selection"]["rel_minus_self"]["day"]["diff"]
    cut = build_store(world["frames"], world["recs"], "cut", before_ns=iso_to_ns(end))
    res = R.score_window(world["root"] / "on", world["root"] / "self", start, end, weights=WEIGHTS, store=cut)
    assert {k: v for k, v in res.items() if k not in drop} == {k: v for k, v in ref.items() if k not in drop}
    frames2, recs2 = gate_parts(late_seed=5)                                     # other bars from train_end on ...
    other, base = pd.concat(frames2, ignore_index=True), pd.concat(world["frames"], ignore_index=True)
    keep = (base["available_at"] < iso_to_ns(end)).to_numpy()                    # ... used only from the window end on
    mixed = pd.concat([base[keep], other[~keep]], ignore_index=True)
    assert (~keep).sum() > 0 and not np.array_equal(other.loc[~keep, "close"].to_numpy(), base.loc[~keep, "close"].to_numpy())
    res2 = R.score_window(world["root"] / "on", world["root"] / "self", start, end, weights=WEIGHTS,
                          store=build_store([mixed], recs2, "mixed"))
    assert {k: v for k, v in res2.items() if k not in drop} == {k: v for k, v in ref.items() if k not in drop}


def test_score_refusals(world, tmp_path, capsys):
    rel, par = world["root"] / "on", world["root"] / "self"
    # a window that reaches beyond the research seal of daily bars: refused before anything is loaded
    for start, end in (("2024-06-01T00:00:00+00:00", "2025-01-02T00:00:00+00:00"),
                       ("2024-12-31T00:00:00+00:00", "2025-01-01T00:00:00.000001+00:00"),
                       ("2025-03-01T00:00:00+00:00", "2025-06-01T00:00:00+00:00"),
                       ("2016-09-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00")):
        with pytest.raises(SealViolation, match="research seal"):
            R.score_window(rel, par, start, end, weights=WEIGHTS)
        with pytest.raises(SealViolation, match="research seal"):               # the in-memory data path as well
            R.score_window(rel, par, start, end, weights=WEIGHTS, store=world["store"])
    # an "external" seal policy in the config does not open the window
    cfg = json.loads((rel / "config.json").read_text(encoding="utf-8"))
    cfg.setdefault("protocol", {})["seal_policy"] = "external"
    with pytest.raises(SealViolation, match="research seal"):
        R.score_window(rel, par, "2024-06-01T00:00:00+00:00", "2025-01-02T00:00:00+00:00", weights=WEIGHTS, config=cfg)
    out = tmp_path / "sealed.json"
    code = R.main(["score", "--rel-run", str(rel), "--self-run", str(par), "--start", "2024-06-01T00:00:00+00:00", "--end",
                   "2025-01-02T00:00:00+00:00", "--weights", str(world["wfile"]), "--out", str(out)])
    assert code == 1 and not out.exists() and "SealViolation" in capsys.readouterr().err
    # a window that ends AT the seal is not a seal refusal (this panel simply has no bar there)
    with pytest.raises(R.RelationalError, match="no dense row"):
        R.score_window(rel, par, "2024-06-01T00:00:00+00:00", "2025-01-01T00:00:00+00:00", weights=WEIGHTS)
    # the pair must be a REL artifact and ITS parent; the window must not be empty
    with pytest.raises(R.RelationalError, match="not a frozen-base REL artifact"):
        R.score_window(par, par, SEL_START, SEL_END, weights=WEIGHTS)
    other = tmp_path / "self2"
    trainer.train(self_cfg(world["spath"], **{"train.seed": 23}), other, device="cpu", weights=WEIGHTS)
    with pytest.raises(R.RelationalError, match="parent"):
        R.score_window(rel, other, SEL_START, SEL_END, weights=WEIGHTS)
    with pytest.raises(R.RelationalError, match="empty window"):
        R.score_window(rel, par, SEL_END, SEL_START, weights=WEIGHTS)
    with pytest.raises(R.RelationalError, match="feature / label / data"):
        bad = json.loads((rel / "config.json").read_text(encoding="utf-8"))
        bad["data"]["lookback"] = 24
        R.score_window(rel, par, SEL_START, SEL_END, weights=WEIGHTS, config=bad)


def test_optional_directional_admission_is_explicit_and_fail_closed():
    from rmf import relational as R
    d = {"diff": -0.02, "se": 0.005}
    assert R.direction_accepts(d, mode="off", se_mult=1.0)
    assert R.direction_accepts(d, mode="no_worse", se_mult=1.0)
    assert R.direction_accepts(d, mode="improve", se_mult=1.0)
    assert not R.direction_accepts({"diff": 0.02, "se": 0.005}, mode="no_worse", se_mult=1.0)
    assert not R.direction_accepts({"diff": -0.001, "se": 0.005}, mode="improve", se_mult=1.0)
    assert not R.direction_accepts({"diff": -0.02, "se": None}, mode="improve", se_mult=1.0)
    assert not R.direction_accepts(None, mode="no_worse", se_mult=1.0)
    assert not R.direction_accepts({"diff": float("nan"), "se": 0.01},
                                    mode="no_worse", se_mult=1.0)
    assert R.gate_options({"rel_forward_gate": True, "rel_gate_direction": "improve"})["direction"] == "improve"
    with pytest.raises(R.RelationalError, match="requires"):
        R.gate_options({"rel_gate_direction": "improve"})


def test_direction_gate_requires_a_fitted_direction_head_and_a_forward_gate():
    def check(*over):
        # Satisfy the unrelated default gk/HAR source dependencies first;
        # this test is about the independent direction-gate preflight.
        return load_config(overrides=["feature.extra_scale_features=true",
                                      "feature.calendar_har=true", *over])
    for over in (("train.rel_gate_direction=no_worse",),
                 ("train.rel_forward_gate=true", "train.rel_gate_direction=improve",
                  "net.family=D", "net.rel=xs", "data.xs_stats=true")):
        with pytest.raises(ConfigError, match="rel_gate_direction"):
            check(*over)
    cfg = check("net.family=D", "net.rel=xs", "data.xs_stats=true", "net.loc_mode=structured",
                "net.rel_loc=true", "train.rel_forward_gate=true",
                "train.rel_gate_direction=improve")
    assert cfg["train"]["rel_gate_direction"] == "improve"


def test_directional_admission_uses_held_out_brier_not_training_brier(world, tmp_path):
    """The optional Brier gate runs on the same chronologically purged forward folds as the sCRPS gate."""
    options = {"net.rel_loc": True, "net.rel_loc_own": True,
               "net.rel_stats": ["z2", "ret", "ret_lag1", "lag1_coverage"],
               "train.rel_gate_direction": "no_worse"}
    report = R.train_relational(world["art"]["self"], gated_cfg(world["spath"], **options),
                                tmp_path / "direction_gate", device="cpu", weights=WEIGHTS,
                                lbfgs={"lr": 1.0, "max_iter": 10, "max_eval": 15,
                                       "history_size": 6, "line_search_fn": "strong_wolfe"})
    gate = report["relational"]["gate"]
    assert gate["direction_mode"] == "no_worse"
    assert len(gate["folds"]) >= 1
    for market in gate["markets"].values():
        assert "direction_brier" in market and "direction_accepted" in market
        if market["admitted"]:
            assert market["score_accepted"] and market["direction_accepted"]
        for fold in market["folds"]:
            if fold["anchors"]:
                assert "direction_brier" in fold
    art = load_artifact(tmp_path / "direction_gate" / "model.rmf")
    assert art.configs["relational"]["forward_gate"]["direction_mode"] == "no_worse"
    for market, result in gate["markets"].items():
        if not result["admitted"]:
            g = result["code"]
            for name in ("xs.B", "xs.loc_B", "xs.loc_C"):
                assert not np.any(art.tensors[name][g])


def test_rel_selection_guard_rejects_weak_score_or_direction():
    assert R.selection_guard_accept({"diff": -0.02, "se": 0.01}, {"diff": -0.01}, mode="improve")
    assert not R.selection_guard_accept({"diff": -0.003, "se": 0.01}, {"diff": -0.01}, mode="improve")
    assert R.selection_guard_accept({"diff": -0.003, "se": 0.01}, {"diff": -0.01}, mode="no_worse")
    assert not R.selection_guard_accept({"diff": -0.003, "se": 0.01}, {"diff": 0.001}, mode="no_worse")
    assert not R.selection_guard_accept({"diff": 0.001, "se": 0.01}, {"diff": -0.001}, mode="no_worse")
    assert not R.selection_guard_accept({"diff": None, "se": 0.01}, {"diff": -0.001}, mode="no_worse")


def test_rel_selection_guard_needs_a_forward_fit():
    with pytest.raises(ConfigError, match="rel_selection_guard"):
        load_config(overrides=["train.rel_selection_guard=no_worse"])
    cfg = load_config(overrides=["feature.extra_scale_features=true", "feature.calendar_har=true",
                                 "net.family=D", "net.rel=xs", "data.xs_stats=true",
                                 "train.rel_forward_gate=true", "train.rel_selection_guard=improve"])
    assert cfg["train"]["rel_selection_guard"] == "improve"


def test_selection_guard_rejected_market_is_exactly_self_after_artifact_roundtrip(world, tmp_path, monkeypatch):
    """Force an independent selection veto and check stored REL, policy and forecasts.

    This is an integration test of the *veto*, not a claim of a statistical gain.
    """
    base = world["reps"]["on"]["relational"]["gate"]["admitted"]
    assert "GA" in base  # the planted stable market passes the normal forward gate
    monkeypatch.setattr(R, "selection_guard_accept", lambda *args, **kwargs: False)
    rep = R.train_relational(world["art"]["self"],
                             gated_cfg(world["spath"], **{"train.rel_selection_guard": "no_worse", "train.rel_gate_block_days": 7}),
                             tmp_path / "guard_reject", device="cpu", weights=WEIGHTS,
                             lbfgs={"lr": 1.0, "max_iter": 25, "max_eval": 30,
                                    "history_size": 8, "line_search_fn": "strong_wolfe"})
    decision = rep["relational"]["gate"]["selection_guard"]
    assert decision["mode"] == "no_worse" and decision["retained"] == []
    for evidence in decision["evidence"].values():
        assert evidence["sCRPS"]["block_days"] == evidence["direction_Brier"]["block_days"] == 7
    assert decision["pruned"] and not rep["relational"]["trained_groups"]
    assert rep["relational"]["gate"]["admitted"] == []
    assert rep["selection"]["rel_minus_self"]["block21"]["diff"] == 0.0
    assert rep["selection"]["rel_minus_self"]["block21"]["se"] == 0.0
    art = load_artifact(tmp_path / "guard_reject" / "model.rmf")
    assert not np.any(art.tensors["xs.B"])
    policy = art.meta["rel_acceptance"]["markets"]
    assert all(rec["status"] != "admitted" for rec in policy.values())
    assert art.configs["relational"]["forward_gate"]["admitted"] == []


def test_score_rows_xs_override_matches_default(world):
    """Passing precomputed xs_override matches score_rows without xs_override bit-for-bit."""
    from rmf.features import FeatureConfig, prepare
    from rmf.labels import LabelConfig
    from rmf.models.net import Net, NetConfig
    from rmf.sampler import DataConfig, anchors, xs_rows

    cfg = gated_cfg(world["spath"])
    dcfg, fcfg, lcfg = DataConfig.from_config(cfg), FeatureConfig.from_config(cfg), LabelConfig.from_config(cfg)
    prep = prepare(world["store"], fcfg)
    panel = trainer.panel_from_config(cfg["panels"][0], prep)
    items = anchors(prep, panel, TRAIN_START, TRAIN_END, stride=3, mode="target_close", visible_only=True)
    xs_stat, xs_n, _ = xs_rows(prep, panel, dcfg, items)

    ns = load_artifact(world["art"]["self"])
    nr = load_artifact(world["art"]["on"])
    dev = torch.device("cpu")
    net_s = Net(NetConfig.from_dict(ns.configs["net"]), lookback=int(dcfg.lookback)).eval()
    net_s.load_state_dict(ns.state_dict())
    net_r = Net(NetConfig.from_dict(nr.configs["net"]), lookback=int(dcfg.lookback)).eval()
    net_r.load_state_dict(nr.state_dict())

    ref = R.score_rows({"self": net_s, "rel": net_r}, prep, panel, items, dcfg, lcfg, TRAIN_END, dev, batch_size=64)
    got = R.score_rows({"self": net_s, "rel": net_r}, prep, panel, items, dcfg, lcfg, TRAIN_END, dev, batch_size=64,
                       xs_override=(xs_stat, xs_n))
    for k in ("V", "asof", "group", "xs_n"):
        np.testing.assert_array_equal(got[k], ref[k])
    for m in ("self", "rel"):
        np.testing.assert_array_equal(got["L"][m], ref["L"][m])
        np.testing.assert_array_equal(got["D"][m], ref["D"][m])

