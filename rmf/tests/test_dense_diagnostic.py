"""``rmf/scripts/dense_diagnostic.py``: dense, day-clustered selection-slice diagnostic (read-only script).  CPU, a tiny
synthetic store written to disk (the script loads the store of a run through ``trainer.load_store_cut``), tiny networks.

Under test: the cluster-robust standard error against hand-computed examples; the dense anchor set (stride 1, close anchors
only, inside the selection span, labels purged at the selection end); the constants-only reference against an independent
computation; the tool end to end on a conditional-head run (relational, cross channel, EMA) and a pooled-head run (self),
reproducing the trainer's own selection scores; a run paired with itself gives exactly 0; outputs are never overwritten
and runs with different splits are refused.  ``--group-by class_calendar``: the within rank IC is taken inside (asset
class, calendar_id, day) groups (a store with two calendars in one class); the default output is unchanged.  ``--refs``: the
zero-mean CRPS and the CRPS-optimal Gaussian sigma against ``dist`` / a grid; ``linear_har`` recovers an exactly linear log
scale and beats ``const_shape`` on new rows; the fitted references are bit-identical when a selection-period bar changes
(and move when a training bar changes); the flag only adds fields and its paired differences agree with the scores.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from rmf import trainer
from rmf.bars import validate_bars
from rmf.config import iso_to_ns
from rmf.ids import MetaTable
from rmf.sampler import anchors_for, eval_queries
from rmf.store import Store
from rmf.synthetic import make_async_bars
from test_latvora_v2 import PILOT_V2, DAY, PANEL, SPLIT, WEIGHTS, _train_cfg

_cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dense_diagnostic as dd  # noqa: E402  (the script hides the GPU from its own process when it is imported ...)

if _cuda_env is None:          # ... which must not leak into the other tests of this session
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _cuda_env

OTHER_SPLIT = dict(SPLIT, validation_end="2015-11-10T00:00:00+00:00")
T_SU = dict(net__loc_mode="structured", net__head_scale="unit")


# ----------------------------------------------------------------------------------------------------- statistics
def test_cluster_se_of_a_mean_matches_the_hand_computed_example():
    # six rows on three days; mean 4; residuals -3 -2 | -1 0 2 | 4; day sums -5, 1, 4; sum of squares 42
    x = np.array([1.0, 2.0, 3.0, 4.0, 6.0, 8.0])
    cl = np.array([10, 10, 11, 11, 11, 12])
    m, se, n, g = dd.cluster_se_mean(x, cl)
    assert (m, n, g) == (4.0, 6, 3)
    assert se == pytest.approx(math.sqrt(3 / 2 * 42 / 36), rel=1e-14)          # G/(G-1) * sum_g S_g^2 / N^2 = 1.75
    assert se == pytest.approx(1.3228756555322954, rel=1e-14)
    # the order of the rows and the cluster labels do not matter
    perm = np.array([5, 0, 3, 1, 4, 2])
    assert dd.cluster_se_mean(x[perm], cl[perm] * 7 - 3)[1] == pytest.approx(se, rel=1e-14)
    # one row per cluster: the classical standard error of a mean (sd with ddof 1 / sqrt N)
    m1, se1, _, g1 = dd.cluster_se_mean(x, np.arange(6))
    assert g1 == 6 and se1 == pytest.approx(x.std(ddof=1) / math.sqrt(6), rel=1e-14)
    # one cluster: no standard error; no row: nothing
    assert math.isnan(dd.cluster_se_mean(x, np.zeros(6, dtype=int))[1])
    assert dd.cluster_se_mean(np.array([]), np.array([]))[2:] == (0, 0)


def test_weighted_mean_of_cell_means_and_its_cluster_se_match_the_hand_computed_example():
    # two cells, equal weights, four rows on two days; the third row has no label in the second cell
    L = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 999.0], [5.0, 40.0]])
    V = np.array([[True, True], [True, True], [True, False], [True, True]])
    cl = np.array([0, 0, 1, 1])
    s = dd.cells_score_se(L, V, np.array([1.0, 1.0]), cl)
    m0, m1 = 11.0 / 4.0, 70.0 / 3.0
    assert s["cell_mean"] == pytest.approx([m0, m1]) and list(s["cell_n"]) == [4, 3]
    assert s["score"] == pytest.approx(0.5 * m0 + 0.5 * m1, rel=1e-14)
    # influence of a row: sum_c w_c (x_ic - mean_c) / N_c; day sums
    day0 = 0.5 * ((1 - m0) + (2 - m0)) / 4 + 0.5 * ((10 - m1) + (20 - m1)) / 3
    day1 = 0.5 * ((3 - m0) + (5 - m0)) / 4 + 0.5 * (40 - m1) / 3
    assert day0 == pytest.approx(-day1)
    assert s["se"] == pytest.approx(math.sqrt(2 / 1 * (day0 ** 2 + day1 ** 2)), rel=1e-13)
    assert s["se"] == pytest.approx(6.180555555555555, rel=1e-13) and s["clusters"] == 2 and s["rows"] == 4
    # weights are renormalised over the weighted cells; a zero-weight cell does not enter
    one = dd.cells_score_se(L, V, np.array([3.0, 0.0]), cl)
    m, se, _, _ = dd.cluster_se_mean(L[:, 0], cl)
    assert one["score"] == pytest.approx(m) and one["se"] == pytest.approx(se, rel=1e-14)
    # a paired difference of identical losses is exactly zero with a zero standard error
    z = dd.cells_score_se(L - L, V, np.array([1.0, 1.0]), cl)
    assert z["score"] == 0.0 and z["se"] == 0.0


def test_rank_ic_is_null_for_a_constant_forecast_and_signed_otherwise():
    rng = np.random.default_rng(0)
    z = rng.normal(size=400)
    cl = np.repeat(np.arange(40), 10)
    assert dd.pooled_rank_ic(np.full(400, 0.3), z, cl)["ic"] is None                    # undefined, not 0
    assert dd.within_rank_ic(np.full(400, 0.3), z, cl, cl)["ic"] is None
    up = dd.pooled_rank_ic(z + 0.1 * rng.normal(size=400), z, cl)
    assert up["ic"] > 0.9 and 0 < up["se"] < 0.05
    assert dd.pooled_rank_ic(-z, z, cl)["ic"] == pytest.approx(-1.0)
    w = dd.within_rank_ic(-z, z, cl, cl)
    assert w["ic"] == pytest.approx(-1.0) and w["groups"] == 40
    assert dd.within_rank_ic(z, z, np.arange(400), cl)["groups"] == 0                   # groups below the minimum size
    assert dd.spearman(np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 2.0])) == pytest.approx(0.5)


def test_pair_syntax():
    labs = ["a", "b", "c"]
    assert dd.parse_pairs(["b:a"], labs, ["best", "last"]) == [("b:a [best]", [("b", "best")], [("a", "best")]),
                                                               ("b:a [last]", [("b", "last")], [("a", "last")])]
    assert dd.parse_pairs(["a@last:a@best"], labs, ["best", "last"]) == [("a@last:a@best", [("a", "last")], [("a", "best")])]
    assert dd.parse_pairs(["b+c:a"], labs, ["best"]) == [("b+c:a [best]", [("b", "best"), ("c", "best")], [("a", "best")])]
    assert dd.parse_pairs(["seeds=b+c:a"], labs, ["best"]) == [("seeds [best]", [("b", "best"), ("c", "best")], [("a", "best")])]
    for bad in ("a", "a:zz", "a@first:b", "a@last:b", "x=a"):
        with pytest.raises(dd.Refusal):
            dd.parse_pairs([bad], labs, ["best"])


# ----------------------------------------------------------------------------------------------------- tiny runs
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("dense")
    bars, inst = make_async_bars(4, 340, DAY, 7)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    sdir = root / "store"
    Store.build(bars, MetaTable.from_dict(inst), name="v2").save(sdir)
    wfile = root / "weights.json"
    wfile.write_text(json.dumps({"weights_version": WEIGHTS.version,
                                 "effective_weights": {f"{p}|{d}|{h}": w for (p, d, h), w in WEIGHTS.table.items()}}),
                     encoding="utf-8")

    def run(name, split=None, **kw):
        cfg = _train_cfg(**kw)
        cfg["panels"][0]["path"] = str(sdir)          # the trainer loads (and cuts) the store from disk, as a real run does
        if split is not None:
            cfg["split"] = dict(split)
        rep = trainer.train(cfg, root / name, device="cpu", weights=WEIGHTS)
        return root / name, rep

    runs = {"cond": run("cond", shape=PILOT_V2, epochs=3, train__ema_decay=0.9),                                   # relational, cross channel
            # the pooled head WITHOUT the L25 own-return term (net.loc_own=false, a kept value): the location of the
            # model is then constant, which the location assertions below are about (the release default switches L25 on)
            "pooled": run("pooled", epochs=3, mode="self", net__head_shape="pooled", train__ema_decay=0.9, net__loc_own=False,
                          **T_SU),
            "other": run("other", split=OTHER_SPLIT, epochs=1, mode="self", net__head_shape="pooled", net__loc_own=False,
                         **T_SU)}
    return {"root": root, "weights": str(wfile), "runs": runs}


def _main(world, *args):
    return dd.main(list(args) + ["--weights", world["weights"], "--threads", "1"])


def test_online_replay_uses_observed_exits_not_a_calendar_estimate(world, tmp_path, monkeypatch):
    from rmf import online_calibration as oc
    end = iso_to_ns(SPLIT["validation_end"])
    seen = []
    replay = oc.replay_online_coverage
    def check(pit, asof, available, h, **kwargs):
        assert np.all(asof < available) and np.all(available < end)
        assert kwargs["targets"] == (.5, .8, .95)
        seen.append(int(kwargs["d"]))
        return replay(pit, asof, available, h, **kwargs)
    monkeypatch.setattr(oc, "replay_online_coverage", check)
    rc = _main(world, "--runs", str(world["runs"]["cond"][0]), "--labels", "cond",
               "--checkpoint", "best", "--out", str(tmp_path / "online.json"), "--online-method", "multiqt")
    assert rc == 0 and 1 in seen


def test_dense_anchor_set_is_stride_one_close_only_inside_the_selection_span_and_purged(world):
    spec = dd.load_run_spec(str(world["runs"]["cond"][0]), "cond")
    ctx = dd.Context(spec)
    se_s, se_e = iso_to_ns(SPLIT["validation_start"]), iso_to_ns(SPLIT["validation_end"])
    assert (ctx.se_s, ctx.se_e) == (se_s, se_e)
    assert trainer.max_available(ctx.prep) < se_e                                 # the store is physically cut
    expect = set()
    for sid in ctx.panel.target_streams:
        ps = ctx.prep.streams[sid]
        for k in np.flatnonzero(ps.obs & (ps.available >= se_s) & (ps.available < se_e)):
            expect.add((sid, int(k), int(ps.available[k])))                       # as-of = the bar's own availability
    assert len(ctx.dense) == len(set(ctx.dense)) and set(ctx.dense) == expect     # every bar once: stride 1, close only
    assert all(se_s <= t < se_e for _, _, t in ctx.dense)
    # the trainer's own selection set of this run is another one (event anchors: an as-of after the bar's availability)
    tr = anchors_for(ctx.prep, ctx.panel, se_s, se_e, spec.dcfg)
    assert any(t > ctx.prep.streams[s].available[k] for s, k, t in tr) and set(tr) != expect
    # labels: purged at the selection end (the exit bar is available before it), on the cut store
    rows = dd.label_rows(ctx, ctx.dense, spec.dcfg, spec.lcfg, se_e, 64)
    d_q, h_q = eval_queries(spec.dcfg)
    assert rows.V.shape == (len(ctx.dense), len(d_q)) and rows.V.any()
    n_checked = 0
    for (sid, k, _), v in zip(ctx.dense, rows.V):
        ps = ctx.prep.streams[sid]
        for q in range(len(d_q)):
            ke = k + int(d_q[q]) + int(h_q[q])
            if v[q]:
                assert ke < ps.available.shape[0] and ps.available[ke] < se_e
                n_checked += 1
            else:
                assert ke >= ps.available.shape[0] or not np.isfinite(ps.vol_ref[k])      # purged: no exit bar before the end
    assert n_checked > 0
    per_cell = rows.V.sum(0)
    assert per_cell[list(zip(d_q, h_q)).index((0, 3))] < per_cell[list(zip(d_q, h_q)).index((0, 1))]   # longer label, more purge


def test_constants_only_reference_is_the_training_mean_and_sd_of_the_protocol_standardised_label(world):
    spec = dd.load_run_spec(str(world["runs"]["pooled"][0]), "pooled")
    ctx = dd.Context(spec)
    ref = dd.fit_reference(ctx, spec, 256)
    tr_s, tr_e = iso_to_ns(SPLIT["train_start"]), iso_to_ns(SPLIT["train_end"])
    d_q, h_q = eval_queries(spec.dcfg)
    for q, (d, h) in enumerate(zip(d_q, h_q)):
        zs = []
        for sid in ctx.panel.target_streams:
            ps = ctx.prep.streams[sid]
            ks = np.flatnonzero(ps.obs & (ps.available >= tr_s) & (ps.available < tr_e))
            ke = ks + int(d) + int(h)
            ok = ke < ps.available.shape[0]
            ks, ke = ks[ok], ke[ok]
            ok = (ps.available[ke] < tr_e) & np.isfinite(ps.vol_ref[ks]) & (ps.vol_ref[ks] > 0) & (ps.vol[ks] > 0)   # purge at train_end
            ks, ke = ks[ok], ke[ok]
            zs.append((ps.logc[ke] - ps.logc[ks + int(d)]) / (ps.vol_ref[ks].astype(np.float64) * math.sqrt(int(h))))
        z = np.concatenate(zs)
        assert ref["n"][q] == z.size and z.size > 100
        assert ref["mean"][q] == pytest.approx(z.mean(), abs=1e-5)
        assert ref["sd"][q] == pytest.approx(z.std(), rel=1e-5)
        assert ref["p_up"][q] == pytest.approx((z > 0).mean(), abs=1e-12)


def test_tool_runs_end_to_end_reproduces_the_trainer_and_never_overwrites(world, tmp_path, capsys):
    (cond, cond_rep), (pooled, pooled_rep) = world["runs"]["cond"], world["runs"]["pooled"]
    out, md = tmp_path / "o.json", tmp_path / "o.md"
    rc = _main(world, "--runs", str(cond), str(pooled), "--labels", "cond", "pooled", "--checkpoint", "both",
               "--check-trainer", "--out", str(out), "--md", str(md), "--batch", "64")
    text = capsys.readouterr().out
    assert rc == 0, text
    res = json.loads(out.read_text(encoding="utf-8"))
    assert "paired differences" in text and md.read_text(encoding="utf-8").startswith("# Dense selection-slice diagnostic")
    sl = res["slice"]
    assert sl["stride"] == 1 and sl["anchor_mode"] == "target_close" and sl["max_asof_ns"] < sl["validation_end_ns"]
    assert sl["anchors"] >= cond_rep["anchors"]["selection"] / 2 and sl["days"] > 60 and sl["panel"] == PANEL
    assert sl["primary_weights"] == {"0,1": pytest.approx(1 / 3), "0,3": pytest.approx(1 / 3), "1,1": pytest.approx(1 / 3)}
    assert [r["label"] for r in res["runs"]] == ["cond", "pooled"]
    for run, rep in zip(res["runs"], (cond_rep, pooled_rep)):
        assert set(run["checkpoints"]) == {"best", "last"}
        best, last = run["checkpoints"]["best"], run["checkpoints"]["last"]
        # the weights the trainer used, and its own selection scores on its own anchors
        assert best["weights"]["weights"] == rep["selection_weights"] and best["weights"]["epoch"] == rep["best_epoch"]
        assert last["weights"]["weights"] == rep["history"][-1]["selection_weights"]
        assert best["trainer_check"]["recorded"] == rep["selection"]["raw_score"]
        assert last["trainer_check"]["recorded"] == rep["history"][-1]["selection_score"]
        for ck in (best, last):
            t = ck["trainer_check"]
            assert t["ok"] and t["abs_diff"] <= 1e-6 and t["anchors"] == rep["anchors"]["selection"]
            s = ck["scores"]
            assert all(math.isfinite(s[k]["primary"]) and s[k]["se"] > 0 for k in ("as_is", "zero_mean", "constants", "n01"))
            assert ck["skill_over_constants"] == pytest.approx(1 - s["as_is"]["primary"] / s["constants"]["primary"])
            assert s["n01"] == best["scores"]["n01"] and s["constants"] == best["scores"]["constants"]     # model-free rows
            prim = [ck["cells"][c]["as_is"] for c in ("0,1", "0,3", "1,1")]
            assert s["as_is"]["primary"] == pytest.approx(sum(prim) / 3, rel=1e-12)
            for c in ck["cells"].values():
                assert c["n"] > 0 and 0 <= c["coverage"]["50"] <= c["coverage"]["80"] <= c["coverage"]["95"] <= 1
                assert 0 < c["probability"]["brier"] < 1 and math.isfinite(c["scale"]["qlike_diff"])
                assert c["scale"]["clamp_bound"] == 1.0 and 0 <= c["scale"]["clamp_share"] <= 1
                assert c["location"]["r2_oos"] is not None
            d = ck["drift_split"]
            assert d["up"]["rows_primary"] + d["down"]["rows_primary"] == sum(ck["cells"][c]["n"] for c in ("0,1", "0,3", "1,1"))
            assert d["up"]["zero_mean_minus_as_is"]["diff"] is not None
    # location: the pooled (structured) head has no conditional location -> IC is null, not 0; the free head has one
    for c in res["runs"][1]["checkpoints"]["best"]["cells"].values():
        loc = c["location"]
        assert loc["model_space_location_constant"] is True
        assert loc["pooled_ic"]["ic"] is None and loc["within_ic"]["ic"] is None
    for c in res["runs"][0]["checkpoints"]["best"]["cells"].values():
        loc = c["location"]
        assert loc["model_space_location_constant"] is False and loc["pooled_ic"]["ic"] is not None
        assert loc["pooled_ic"]["se"] > 0 and loc["pooled_ic"] == loc["protocol_mean_pooled_ic"]
    # default pairs: every run against the first, per checkpoint; the numbers are the difference of the primary scores
    assert [p["name"] for p in res["pairs"]] == ["pooled - cond [best]", "pooled - cond [last]"]
    for p, ck in zip(res["pairs"], ("best", "last")):
        a, b = (r["checkpoints"][ck]["scores"] for r in (res["runs"][1], res["runs"][0]))
        assert p["as_is"]["diff"] == pytest.approx(a["as_is"]["primary"] - b["as_is"]["primary"], abs=1e-12)
        assert p["zero_mean"]["diff"] == pytest.approx(a["zero_mean"]["primary"] - b["zero_mean"]["primary"], abs=1e-12)
        assert p["as_is"]["se"] > 0 and p["as_is"]["resolved"] == (abs(p["as_is"]["diff"]) >= 2 * p["as_is"]["se"])
    # never overwritten: json, markdown, either one alone -- and the first files are untouched
    before = (out.read_bytes(), md.read_bytes())
    for extra in (["--out", str(out)], ["--md", str(md)], ["--out", str(tmp_path / "new.json"), "--md", str(md)]):
        assert _main(world, "--runs", str(pooled), "--checkpoint", "best", *extra) == 2
    assert (out.read_bytes(), md.read_bytes()) == before and not (tmp_path / "new.json").exists()
    assert "never overwritten" in capsys.readouterr().out
    # nothing was written into the run directories
    assert sorted(p.name for p in pooled.iterdir()) == ["best.pt", "config.json", "last.pt", "model.rmf", "training.json"]


def test_a_run_paired_with_itself_differs_by_exactly_zero(world, tmp_path, capsys):
    cond = world["runs"]["cond"][0]
    out = tmp_path / "same.json"
    rc = _main(world, "--runs", str(cond), str(cond), "--labels", "a", "b", "--checkpoint", "best",
               "--pairs", "b:a", "a+b:a", "--out", str(out))
    text = capsys.readouterr().out
    assert rc == 0, text
    res = json.loads(out.read_text(encoding="utf-8"))
    assert len(res["pairs"]) == 2
    for p in res["pairs"]:
        for key in ("as_is", "zero_mean"):
            assert p[key]["diff"] == 0.0 and p[key]["se"] == 0.0 and p[key]["resolved"] is False
            assert all(c[key]["diff"] == 0.0 for c in p["cells"].values())
    assert "NOT RESOLVED" in text
    assert res["runs"][0]["checkpoints"]["best"]["scores"] == res["runs"][1]["checkpoints"]["best"]["scores"]


def test_runs_with_different_splits_are_refused_and_nothing_is_written(world, tmp_path, capsys):
    out = tmp_path / "mixed.json"
    rc = _main(world, "--runs", str(world["runs"]["pooled"][0]), str(world["runs"]["other"][0]), "--labels", "p", "o",
               "--checkpoint", "best", "--out", str(out))
    text = capsys.readouterr().out
    assert rc == 3 and "REFUSED" in text and "split" in text and not out.exists()
    # a directory that is not a run, and labels that do not match the runs
    assert _main(world, "--runs", str(tmp_path), "--out", str(out)) == 3
    assert _main(world, "--runs", str(world["runs"]["pooled"][0]), "--labels", "x", "y", "--out", str(out)) == 3
    assert not out.exists()


# ----------------------------------------------------------------------------------------------------- --group-by
def test_class_calendar_groups_split_one_class_by_calendar():
    # one class, two calendars, two days; inside each calendar the forecast ranks the outcome perfectly, but calendar 1's
    # forecasts sit far above calendar 0's while its outcomes sit below: pooled per (class, day) the rank is mixed
    n = 6
    z0, z1 = np.arange(n, dtype=float), np.arange(n, dtype=float) - 100.0
    z = np.concatenate([z0, z1, z0 + 0.5, z1 + 0.5])
    pred = np.concatenate([z0, z1 + 1000.0, z0, z1 + 1000.0])
    asof = np.repeat(np.array([0, 1], dtype=np.int64) * dd.DAY_NS + 3600 * 10 ** 9, 2 * n)
    cal = np.tile(np.repeat([1, 2], n), 2)
    rows = dd.Rows(asof, [f"s{i}" for i in range(4 * n)], np.full(4 * n, 1), np.zeros((4 * n, 1)), np.ones((4 * n, 1), bool),
                   cal=cal)
    g_class, g_cal = dd.ic_groups(rows, "class"), dd.ic_groups(rows, "class_calendar")
    assert np.unique(g_class).size == 2 and np.unique(g_cal).size == 4
    cl = asof // dd.DAY_NS
    within_cal = dd.within_rank_ic(pred, z, g_cal, cl)
    within_cls = dd.within_rank_ic(pred, z, g_class, cl)
    assert within_cal["ic"] == pytest.approx(1.0) and within_cal["groups"] == 4
    assert within_cls["groups"] == 2 and within_cls["ic"] < 0.5
    with pytest.raises(dd.Refusal):
        dd.ic_groups(dd.Rows(asof, [], rows.cls, rows.Z, rows.V), "class_calendar")


@pytest.fixture(scope="module")
def two_calendars(tmp_path_factory):
    """Ten streams of ONE asset class on two calendars (venue A: CAL-A, venue B: CAL-B), one conditional-head run."""
    root = tmp_path_factory.mktemp("dense_cal")
    bars, inst = make_async_bars(10, 340, DAY, 11)
    for rec in inst["instruments"]:
        rec["calendar_id"] = "CAL-A" if rec["venue"] == "SYN-A" else "CAL-B"
        rec["asset_class"] = "equity"
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    sdir = root / "store"
    Store.build(bars, MetaTable.from_dict(inst), name="cal").save(sdir)
    wfile = root / "weights.json"
    wfile.write_text(json.dumps({"weights_version": WEIGHTS.version,
                                 "effective_weights": {f"{p}|{d}|{h}": w for (p, d, h), w in WEIGHTS.table.items()}}),
                     encoding="utf-8")
    cfg = _train_cfg(epochs=1)
    cfg["panels"][0]["path"] = str(sdir)
    trainer.train(cfg, root / "cond", device="cpu", weights=WEIGHTS)
    return {"root": root, "weights": str(wfile), "run": root / "cond"}


def test_group_by_class_calendar_on_a_store_with_two_calendars_in_one_class(two_calendars, tmp_path, capsys):
    run = str(two_calendars["run"])
    common = ["--runs", run, "--checkpoint", "best", "--weights", two_calendars["weights"], "--threads", "1", "--batch", "64"]
    a, b, c = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "c.json"
    assert dd.main(common + ["--out", str(a)]) == 0
    assert dd.main(common + ["--group-by", "class", "--out", str(b)]) == 0
    assert dd.main(common + ["--group-by", "class_calendar", "--out", str(c), "--md", str(tmp_path / "c.md")]) == 0
    capsys.readouterr()
    strip = lambda r: {k: v for k, v in r.items() if k != "timing"} | {
        "runs": [dict(x, checkpoints={k: {kk: vv for kk, vv in ck.items() if kk != "wall_s"} for k, ck in x["checkpoints"].items()})
                 for x in r["runs"]]}
    ra, rb, rc = (json.loads(p.read_text(encoding="utf-8")) for p in (a, b, c))
    assert strip(ra) == strip(rb)                                                 # default = explicit 'class'
    assert "group_by" not in ra["args"] and "ic_group_by" not in ra["slice"] and rc["args"]["group_by"] == "class_calendar"
    sl = rc["slice"]
    assert set(sl["rows_per_class_calendar"]) == {"equity/CAL-A", "equity/CAL-B"} and ra["slice"]["rows_per_class"].keys() == {"equity"}
    assert sum(sl["rows_per_class_calendar"].values()) == ra["slice"]["rows_with_a_valid_label"]
    assert sl["class_calendar_day_clusters"] > ra["slice"]["class_day_clusters"]
    ca, cc = ra["runs"][0]["checkpoints"]["best"], rc["runs"][0]["checkpoints"]["best"]
    assert ca["scores"] == cc["scores"] and ca["paired"] == cc["paired"] and ca["drift_split"] == cc["drift_split"]
    for key, cell in ca["cells"].items():
        la, lc = cell["location"], cc["cells"][key]["location"]
        assert lc["within_ic_class_day"] == la["within_ic"] and lc["pooled_ic"] == la["pooled_ic"]   # the class-day value kept
        assert la["within_ic"]["ic"] is not None and lc["within_ic"]["ic"] is not None
        assert lc["within_ic"]["groups"] > la["within_ic"]["groups"]               # one class-day = two calendar groups
        assert {k: v for k, v in cc["cells"][key].items() if k != "location"} == {k: v for k, v in cell.items() if k != "location"}
    # the within IC per (class, calendar, day), recomputed from the rows
    spec = dd.load_run_spec(run, "cond")
    ctx = dd.Context(spec)
    net, info = dd.load_network(spec, ctx, "best")
    rows = dd.model_rows(net, ctx, ctx.dense, spec.dcfg, spec.lcfg, ctx.se_e, 64)
    vocab = ctx.prep.meta.vocab["calendar_id"]
    assert set(np.unique(rows.cal).tolist()) == {vocab.index("CAL-A") + 1, vocab.index("CAL-B") + 1}
    q = 0
    v = rows.V[:, q]
    pm = (rows.W * rows.M).sum(-1)[v, q]
    day = rows.asof[v] // dd.DAY_NS
    vals, cls_ = [], []
    for key in sorted(set(zip(rows.cal[v].tolist(), day.tolist()))):
        m = (rows.cal[v] == key[0]) & (day == key[1])
        if m.sum() >= dd.IC_MIN_GROUP:
            r = dd.spearman(pm[m], rows.Z[v, q][m])
            if r is not None:
                vals.append(r)
                cls_.append(key[1])
    m_, se_, n_, _ = dd.cluster_se_mean(np.array(vals), np.array(cls_))
    d, h = (int(x) for x in rc["slice"]["eval_dh"][q])
    w = cc["cells"][f"{d},{h}"]["location"]["within_ic"]
    assert w["groups"] == n_ and w["ic"] == pytest.approx(m_, rel=1e-12) and w["se"] == pytest.approx(se_, rel=1e-12)


# ----------------------------------------------------------------------------------------------------- --refs
def test_zero_mean_crps_matches_dist_and_gauss0_is_the_crps_minimum():
    import torch
    from rmf import dist as D

    rng = np.random.default_rng(3)
    z = rng.standard_t(4, size=4000) * 0.9
    w, s = np.array([0.2, 0.5, 0.3]), np.array([0.4, 0.9, 2.1])
    one = np.ones((z.size, 1))
    ref = D.gmm_crps_np(np.log(w)[None] * one, 0 * one * w, s[None] * one, z)
    got = dd.crps0_t(torch.as_tensor(w), torch.as_tensor(s), torch.as_tensor(z)).numpy()
    assert np.allclose(got, ref, rtol=1e-12, atol=1e-14)
    # the closed first-order condition gives the minimum of the mean CRPS over sigma (checked on a fine grid)
    s0 = dd.fit_gauss0(z)
    grid = s0 * np.exp(np.linspace(-0.05, 0.05, 201))
    crps = np.array([D.gmm_crps_np(0 * one, 0 * one, g * one, z).mean() for g in grid])
    assert abs(grid[int(np.argmin(crps))] / s0 - 1) < 1e-3
    assert crps.min() >= D.gmm_crps_np(0 * one, 0 * one, s0 * one, z).mean() - 1e-15
    assert math.isnan(dd.fit_gauss0(np.zeros(10)))
    # a 3-component shape fitted by CRPS beats, on its own rows, the Gaussian it starts from
    cs = dd.fit_const_shape(z, s0)
    assert cs["train_crps"] < D.gmm_crps_np(0 * one, 0 * one, s0 * one, z).mean()
    assert cs["weights"].sum() == pytest.approx(1.0) and np.all(np.diff(cs["sigmas"]) >= 0)


def test_linear_har_recovers_a_linear_log_scale_and_beats_const_shape():
    """Rows whose scale is exactly exp(a + b x1) times a fixed fat-tailed shape: the fitted log-scale slope is b on x1 and ~0
    on pure-noise inputs, and on NEW rows of the same law linear_har beats const_shape and const_gauss0."""
    from rmf import dist as D

    rng = np.random.default_rng(5)
    n = 40000
    x = rng.standard_normal((2 * n, 3))
    scale = np.exp(0.1 + 0.5 * x[:, 0])
    pick = rng.random(2 * n) < 0.25                                       # a two-scale zero-mean shape
    z = scale * rng.standard_normal(2 * n) * np.where(pick, 1.8, 0.75)
    xtr, ztr, xte, zte = x[:n], z[:n], x[n:], z[n:]
    s0 = dd.fit_gauss0(ztr)
    cs = dd.fit_const_shape(ztr, s0)
    lh = dd.fit_linear_scale(xtr, ztr, cs["weights"], cs["sigmas"])
    assert lh["coef"][0] == pytest.approx(0.5, abs=0.03) and np.all(np.abs(lh["coef"][1:]) < 0.02)
    assert lh["start_crps"] == pytest.approx(cs["train_crps"], rel=1e-12) and lh["train_crps"] < lh["start_crps"]
    one = np.ones((n, 1))
    lw = np.log(cs["weights"])[None] * one
    sc_const = D.gmm_crps_np(lw, 0 * lw, cs["sigmas"][None] * one, zte).mean()
    sc_lin = D.gmm_crps_np(lw, 0 * lw, np.exp(lh["intercept"] + xte @ lh["coef"])[:, None] * cs["sigmas"][None], zte).mean()
    sc_g0 = D.gmm_crps_np(0 * one, 0 * one, s0 * one, zte).mean()
    assert sc_lin < sc_const - 0.02 and sc_lin < sc_g0 - 0.02
    # uninformative inputs only: slopes ~0
    lh0 = dd.fit_linear_scale(xtr[:, 1:], ztr, cs["weights"], cs["sigmas"])
    assert np.all(np.abs(lh0["coef"]) < 0.02)


def _perturbed_store(root, name, pick):
    """The ``world`` bars with one bar of the first stream scaled up 1.3x (close, high); ``pick(available_ns) -> mask`` chooses
    the span the bar is taken from (its fourth bar there)."""
    bars, inst = make_async_bars(4, 340, DAY, 7)
    first = (bars["instrument_id"] == bars["instrument_id"].iloc[0]).to_numpy()
    k = int(np.flatnonzero(first & pick(bars["available_at"].to_numpy()))[3])
    bars = bars.copy()
    bars.loc[k, "close"] = float(bars.loc[k, "close"]) * 1.3
    bars.loc[k, "high"] = max(float(bars.loc[k, "high"]) * 1.3, float(bars.loc[k, "close"]), float(bars.loc[k, "open"]))
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    sdir = root / name
    Store.build(bars, MetaTable.from_dict(inst), name="v2").save(sdir)
    return sdir


def _fitted_refs(spec):
    ctx = dd.Context(spec)
    d_q, h_q = eval_queries(spec.dcfg)
    cells = [(int(d), int(h)) for d, h in zip(d_q, h_q)]
    ref = dd.fit_reference(ctx, spec, 256, keep_rows=True)
    assert max(i[2] for i in ref["train_items"]) < iso_to_ns(SPLIT["train_end"])
    return dd._clean(dd.refs_summary(dd.fit_refs(ctx, spec, ref, cells), cells)), ctx


def test_refs_are_fitted_on_training_rows_only(world, tmp_path):
    from dataclasses import replace

    spec = dd.load_run_spec(str(world["runs"]["pooled"][0]), "pooled")
    base, ctx = _fitted_refs(spec)
    assert base["reused_run_preparation"] is False and base["feature_preparation"]["calendar_har"] is True
    assert base["season"] is False and base["features"] == list(dd.REF_FEATURES)          # daily panel: no season inputs
    assert {"har_1d", "f9_vr_fast_mid", "log_vol_over_vol_ref"} <= set(base["features_used"])
    for c in base["per_cell"].values():
        assert c["n_train"] >= dd.REF_MIN_ROWS
        assert c["linear_har"]["train_crps"] <= c["const_shape"]["train_crps"] + 1e-15
        assert c["const_shape"]["train_crps"] <= c["const_gauss0"]["train_crps"] + 1e-12
    se_s, se_e = iso_to_ns(SPLIT["validation_start"]), iso_to_ns(SPLIT["validation_end"])
    tr_s, tr_e = iso_to_ns(SPLIT["train_start"]), iso_to_ns(SPLIT["train_end"])
    # a bar of the selection span changed: every fitted number is bit-identical
    sel = _perturbed_store(tmp_path, "sel", lambda av: (av >= se_s) & (av < se_e))
    after, ctx2 = _fitted_refs(replace(spec, store=str(sel)))
    assert ctx2.prep.data_version != ctx.prep.data_version                               # the data really differs
    assert after["per_cell"] == base["per_cell"] and after["standardisation"] == base["standardisation"]
    # ... while a bar of the training span changes them (the check is sensitive)
    tr = _perturbed_store(tmp_path, "tr", lambda av: (av >= tr_s + 60 * dd.DAY_NS) & (av < tr_e))
    moved, _ = _fitted_refs(replace(spec, store=str(tr)))
    assert moved["per_cell"] != base["per_cell"]


def test_refs_flag_adds_fields_only_and_reports_paired_differences(world, tmp_path, capsys):
    (cond, _), (pooled, _) = world["runs"]["cond"], world["runs"]["pooled"]
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    common = ["--runs", str(cond), str(pooled), "--labels", "cond", "pooled", "--checkpoint", "both", "--batch", "64"]
    assert _main(world, *common, "--out", str(a), "--md", str(tmp_path / "a.md")) == 0
    assert _main(world, *common, "--refs", "--pairs", "pooled:cond", "cond+pooled:linear_har", "pooled:const_shape",
                 "--out", str(b), "--md", str(tmp_path / "b.md")) == 0
    text = capsys.readouterr().out
    assert "skill over const_shape" in text and "as-is - linear_har" in text
    ra, rb = (json.loads(p.read_text(encoding="utf-8")) for p in (a, b))
    assert "refs" not in ra and "const_shape" not in json.dumps(ra)                       # the default carries no new field
    assert "## Fitted references" not in (tmp_path / "a.md").read_text(encoding="utf-8")
    assert "## Fitted references" in (tmp_path / "b.md").read_text(encoding="utf-8")

    def strip(r):
        r = {k: v for k, v in r.items() if k not in ("timing", "refs", "pairs")}
        r["args"] = {k: v for k, v in r["args"].items() if k != "refs"}
        r["runs"] = [dict(x, checkpoints={k: {kk: vv for kk, vv in ck.items()
                                              if kk not in ("wall_s", "refs", "skill_over_const_shape")}
                                          for k, ck in x["checkpoints"].items()}) for x in r["runs"]]
        return r
    assert strip(ra) == strip(rb) and rb["args"]["refs"] is True
    pa = {p["name"]: p for p in ra["pairs"]}
    pairs = {p["name"]: p for p in rb["pairs"]}
    for ck in ("best", "last"):                                    # the default pair == the same pair under --refs
        assert pairs[f"pooled:cond [{ck}]"] == dict(pa[f"pooled - cond [{ck}]"], name=f"pooled:cond [{ck}]",
                                                    a=[["pooled", ck]], b=[["cond", ck]])
    # model - reference = difference of the two primary scores (same rows); skill; model-free reference scores
    for run in rb["runs"]:
        for ck, r in run["checkpoints"].items():
            rf = r["refs"]
            for name in dd.REF_NAMES:
                s = rf["scores"][name]
                assert math.isfinite(s["primary"]) and s["se"] > 0
                assert rf["as_is_minus"][name]["diff"] == pytest.approx(r["scores"]["as_is"]["primary"] - s["primary"], abs=1e-12)
                assert rf["skill_over"][name] == pytest.approx(1 - r["scores"]["as_is"]["primary"] / s["primary"], rel=1e-12)
            assert r["skill_over_const_shape"] == rf["skill_over"]["const_shape"]
            assert rf["scores"] == rb["runs"][0]["checkpoints"]["best"]["refs"]["scores"]
    # the references as --pairs members: same machinery, seeds averaged per row first
    for ck in ("best", "last"):
        p = pairs[f"pooled:const_shape [{ck}]"]
        own = rb["runs"][1]["checkpoints"][ck]["refs"]["as_is_minus"]["const_shape"]
        assert p["as_is"]["diff"] == pytest.approx(own["diff"], abs=1e-12) and p["as_is"]["se"] == pytest.approx(own["se"], rel=1e-9)
        avg = pairs[f"cond+pooled:linear_har [{ck}]"]["as_is"]["diff"]
        both = [rb["runs"][i]["checkpoints"][ck]["refs"]["as_is_minus"]["linear_har"]["diff"] for i in (0, 1)]
        assert avg == pytest.approx(sum(both) / 2, abs=1e-12)
    # a run may not carry a reference's name when --refs is on
    assert _main(world, "--runs", str(pooled), "--labels", "linear_har", "--checkpoint", "best", "--refs") == 3
