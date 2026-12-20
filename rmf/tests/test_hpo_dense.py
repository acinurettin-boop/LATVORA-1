"""HPO objective ``sel_dense_forward`` (``rmf/hpo.py``).

CPU only; tiny synthetic daily store; real trainings are one epoch.  Under test:

* the non-searchable keys are refused with their reason (as a function and through ``run_study``);
* the dense table (per-(day, cell) sCRPS sums of a selection pass) gives the balanced score and the block-clustered
  paired statistic of ``update.paired_block_stat`` exactly;
* the one-standard-error rule on a CONSTRUCTED example: four trials whose forecasts are N(m, 1) of antithetic
  standard-normal outcomes with a known bias ``m`` per trial -- the trial with the most parameters is best by a hair,
  two smaller ones are within one standard error, one is clearly worse; the winner is the simplest of the three, not
  the best and not the smallest; the clean re-rank re-trains exactly the top three with new seeds and freezes it;
* inactive-key rules, explicit constraints (none by default: capacity is not capped), the refusals;
* a tiny search with the real trainer on the release profile runs, records its dense tables, resumes without re-running
  a finished trial, and is re-ranked; the pilot objective is unchanged by all of this.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from rmf import hpo, trainer
from rmf import latvora as L
from rmf import profiles as P
from rmf import update as U
from rmf.calibration import ProtocolWeights
from rmf.config import config_hash, iso_to_ns
from rmf.hpo import FoldSplit
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars

PANEL = "P-TEST"
CELLS = [(1, 1), (1, 3)]
WEIGHTS = ProtocolWeights({(PANEL, 1, 1): 0.5, (PANEL, 1, 3): 0.5, (PANEL, 0, 1): 0.0})
T0 = "2015-01-01T00:00:00+00:00"
F1 = FoldSplit("F1", T0, "2015-05-01T00:00:00+00:00", "2015-05-01T00:00:00+00:00", "2015-07-01T00:00:00+00:00")
F2 = FoldSplit("F2", T0, "2015-06-01T00:00:00+00:00", "2015-06-01T00:00:00+00:00", "2015-08-01T00:00:00+00:00")
DENSE = hpo.OBJECTIVE_DENSE
DAY_NS = 86_400 * 10 ** 9
EXTRA = {"data.eval_dh": [[1, 1], [1, 3], [0, 1]], "data.horizon_max": 5, "train.max_epochs": 1, "train.warmup_steps": 5,
         "train.deterministic": True, "data.batch": 64}


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    d = tmp_path_factory.mktemp("hpo_dense_store") / "A"
    bars, inst = make_synthetic_bars("leadlag", 3, 300, 86400.0, 1)
    Store.build(bars, MetaTable.from_dict(inst), name="syn").save(d)
    return d


def base_cfg(store_dir, space, **extra) -> dict:
    """The daily SELF release profile (tiny budget) as the study's base config."""
    cfg = P.profile_config("SELF", 86400, panels=[{"name": PANEL, "path": str(store_dir), "bar_seconds": 86400.0}],
                           split=F1.split(), extra={**EXTRA, **extra})
    cfg.pop("split")
    cfg["hpo"]["space"] = space
    return cfg


def study(cfg, out, **kw):
    kw.setdefault("folds", [F1, F2])
    kw.setdefault("seeds", [11])
    kw.setdefault("weights", WEIGHTS)
    kw.setdefault("objective", DENSE)
    return hpo.run_study(cfg, device="cpu", out_dir=out, **kw)


def summary(d) -> dict:
    return json.loads((Path(d) / "leaderboard.json").read_text(encoding="utf-8"))


def trial(d, n) -> dict:
    return json.loads((Path(d) / f"trial_{n}" / "trial.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------- constructed rows
def test_paired_tables_require_the_same_scored_evidence():
    rows = antithetic_rows(F1.validation_start, 0., 12)
    rows["sid"] = np.full(len(rows["z"]), "AAA")
    first = hpo.dense_table(rows, WEIGHTS, PANEL)
    reordered = hpo.dense_table({k: v[::-1] for k, v in rows.items()}, WEIGHTS, PANEL)
    assert hpo.paired_tables(first, reordered, 7)["comparable"]
    for field, value in [("sid", "BBB"), ("asof", rows["asof"][0] + 1), ("z", rows["z"][0] + 1.)]:
        change = {k: v.copy() for k, v in rows.items()}
        change[field][0] = value
        other = hpo.dense_table(change, WEIGHTS, PANEL)
        assert first["n"] == other["n"] and first["days"] == other["days"]
        assert not hpo.paired_tables(first, other, 7)["comparable"]
        with pytest.raises(hpo.HPOIntegrityError):
            hpo.mean_tables([first, other])
    archived = {k: v for k, v in first.items() if k != "row_sha256"}
    assert hpo.table_score(archived) == hpo.table_score(first)
    assert not hpo.paired_tables(archived, first, 7)["comparable"]


def antithetic_rows(start_iso: str, m: float, n_days: int = 120) -> dict:
    """One selection pass of a single-component forecast N(m, 1): two cells, one row per day and cell; the outcome of day
    ``j + n_days / 2`` is minus the outcome of day ``j``, so the mean CRPS is symmetric and convex in ``m`` with its
    minimum exactly at ``m = 0`` whatever the draw."""
    half = n_days // 2
    z0 = np.random.default_rng([iso_to_ns(start_iso) % 2 ** 31, 5]).standard_normal((half, len(CELLS)))
    z = np.concatenate([z0, -z0])
    asof = iso_to_ns(start_iso) + np.repeat(np.arange(n_days, dtype=np.int64), len(CELLS)) * DAY_NS + 3600 * 10 ** 9
    d = np.tile(np.array([c[0] for c in CELLS], dtype=np.int64), n_days)
    h = np.tile(np.array([c[1] for c in CELLS], dtype=np.int64), n_days)
    n = n_days * len(CELLS)
    return {"w": np.ones((n, 1)), "mu": np.full((n, 1), float(m)), "sigma": np.ones((n, 1)), "z": z.reshape(-1), "d": d,
            "h": h, "asof": asof, "sid": np.array(["S"] * n, dtype=object)}


BIAS = {128: 0.0, 64: 0.005, 32: 0.01, 16: 0.8}        # net.scale_hidden -> bias of the constructed forecast


def constructed_train(calls: list):
    """Stand-in for ``trainer.train``: the forecast of a cell is N(BIAS[net.scale_hidden], 1) on the fold's antithetic
    rows (the same rows for every trial and seed); it reports the exact balanced sCRPS, feeds the ``selection_rows``
    hook as the trainer does and claims ``100 * scale_hidden`` parameters."""
    def fn(cfg, out_dir, *, device, resume=False, meta=None, weights=None, hooks=None):
        hid = int(cfg["net"]["scale_hidden"])
        calls.append({"kind": meta["kind"], "trial": meta["trial"], "fold": meta["fold"], "seed": cfg["train"]["seed"],
                      "hidden": hid})
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        rows = antithetic_rows(cfg["split"]["validation_start"], BIAS[hid])
        score = hpo.table_score(hpo.dense_table(rows, weights, PANEL))
        hooks["epoch_end"](1, {"epoch": 1, "selection_score": score})
        hooks["selection_rows"](rows)
        rep = {"config_hash": config_hash(cfg), "data_version": "constructed", "model_id": f"m{hid}", "n_params": 100 * hid,
               "peak_vram_bytes": None, "peak_ram_bytes": None, "best_epoch": 1, "epochs_run": 1,
               "history": [{"epoch": 1, "selection_score": score}], "timings": {"wall_s": 0.0},
               "selection": {"raw_score": score, "calibrated_score": score, "per_dh_calibrated": {}},
               "anchors": {"selection": 240, "max_available_loaded": iso_to_ns(cfg["split"]["validation_end"]) - 1}}
        (out / "training.json").write_text(json.dumps(rep), encoding="utf-8")
        return rep

    return fn


HIDDEN_SPACE = {"net.scale_hidden": {"choices": [32, 16, 64, 128]}}
ORDER = [16, 128, 32, 64]                               # the order the trials are run in (trial number -> hidden)


# ================================================================================================ non-searchable
NON_SEARCHABLE_CASES = [
    ("label.max_span_factor", {"type": "float", "low": 1.0, "high": 3.0}, "label definition"),
    ("label.span_slack_seconds", {"choices": [0.0, 60.0]}, "label definition"),
    ("data.eval_dh", {"choices": [[[1, 1]], [[1, 3]]]}, "scored"),
    ("data.delays", {"choices": [[0], [0, 1]]}, "delay set"),
    ("feature.vol_halflife_bars", {"type": "float", "low": 5.0, "high": 40.0}, "standardiser"),
    ("feature.vol_floor", {"type": "float", "low": 1e-7, "high": 1e-5}, "standardiser"),
    ("feature.vol_warmup_bars", {"type": "int", "low": 5, "high": 20}, "scored"),
    ("feature.vol_estimator", {"choices": ["close", "yang_zhang"]}, "standardiser"),
    ("net.loc_mode", {"choices": ["free", "structured"]}, "structural"),
    ("net.head_scale", {"choices": ["free", "unit"]}, "structural"),
    ("net.head_shape", {"choices": ["conditional", "pooled"]}, "structural"),
    ("net.drift_mode", {"choices": ["free", "zero"]}, "structural"),
    ("net.rel", {"choices": ["none", "xs"]}, "structural"),
    ("net.rel_stats", {"choices": [["z2"], ["z2", "gk"]]}, "structural"),
    ("net.rel_min_peers", {"type": "int", "low": 2, "high": 20}, "structural"),
    ("net.context_pool", {"choices": ["state", "none"]}, "structural"),
    ("net.mode", {"choices": ["self", "relational"]}, "structural"),
    ("calibration.method", {"choices": ["none", "sigma_scale"]}, "calibration"),
    ("calibration.fit_rows", {"choices": ["anchors", "dense"]}, "calibration"),
    ("calibration.weights_version", {"choices": ["a", "b"]}, "weight table"),
    ("train.selection_stride", {"type": "int", "low": 1, "high": 4}, "selection key"),
    ("train.selection_forward_blocks", {"choices": [2, 3]}, "forward window"),
    ("train.selection_max_rows", {"type": "int", "low": 0, "high": 100}, "selection key"),
    ("train.selection_weights", {"choices": ["best_of", "ema"]}, "selection key"),
    ("train.seed", {"choices": [1, 2]}, "replication axis"),
    ("protocol.seal_policy", {"choices": ["research", "external"]}, "seal policy"),
    ("artifact.schema", {"choices": ["v1", "v2"]}, "artifact schema"),
    ("forecast.scope_mode", {"choices": ["grid", "range"]}, "serving scope"),
    ("feature.ladder", {"choices": [True, False]}, "pre-registered"),
    ("feature.rv_store", {"choices": ["", "x"]}, "pre-registered"),
    ("feature.funding_table", {"choices": ["", "x"]}, "pre-registered"),
]


@pytest.mark.parametrize("key,spec,why", NON_SEARCHABLE_CASES, ids=[c[0] for c in NON_SEARCHABLE_CASES])
def test_design_3_12_keys_are_refused_with_their_reason(key, spec, why):
    reason = hpo.non_searchable_reason(key)
    assert reason is not None and why in reason
    with pytest.raises(hpo.HPOError, match="not searchable") as exc:
        hpo.check_space({"train.lr": {"choices": [1e-3, 2e-3]}, key: spec})
    assert key in str(exc.value) and reason in str(exc.value)


def test_a_study_with_a_non_searchable_key_is_refused_before_anything_exists(store, tmp_path):
    calls = []
    for key, spec, _ in (NON_SEARCHABLE_CASES[3], NON_SEARCHABLE_CASES[8], NON_SEARCHABLE_CASES[17], NON_SEARCHABLE_CASES[20]):
        for objective in (DENSE, hpo.OBJECTIVE_PILOT):                       # the same table for every objective
            with pytest.raises(hpo.HPOError, match="not searchable"):
                study(base_cfg(store, {key: spec}), tmp_path / "s", objective=objective, train_fn=constructed_train(calls))
    assert not calls and not (tmp_path / "s").exists()
    # what the release searches stays searchable, the capacity dial included
    for key in ("train.lr", "train.weight_decay", "train.ema_decay", "train.anchor_l2", "train.stage_a_epochs", "data.batch",
                "train.max_epochs", "feature.slot_halflife_days", "net.scale_hidden", "net.scale_layers", "net.mixture_k",
                "net.scale_encoder", "net.scale_encoder_width", "net.scale_encoder_depth", "net.shape_state"):
        assert hpo.non_searchable_reason(key) is None, key


# ================================================================================================ dense tables
def test_dense_table_reproduces_the_balanced_score_and_the_paired_block_statistic():
    a, b = antithetic_rows(F1.validation_start, 0.3), antithetic_rows(F1.validation_start, 0.0)
    ta, tb = hpo.dense_table(a, WEIGHTS, PANEL), hpo.dense_table(b, WEIGHTS, PANEL)
    json.dumps(ta)
    assert ta["cells"] == [[1, 1], [1, 3]] and ta["rows"] == 240 and len(ta["days"]) == 120 and ta["weights"] == [0.5, 0.5]
    from rmf import dist as D

    crps = {k: D.gmm_crps_np(np.zeros((240, 1)), r["mu"], r["sigma"], r["z"]) for k, r in (("a", a), ("b", b))}
    per_dh = {c: float(crps["a"][(a["d"] == c[0]) & (a["h"] == c[1])].mean()) for c in CELLS}
    assert hpo.table_score(ta) == pytest.approx(WEIGHTS.balanced_single_panel(PANEL, per_dh), rel=1e-13) == ta["score"]
    for block_days in (1, 7, 21):
        want = U.paired_block_stat(crps["a"] - crps["b"], a["d"], a["h"], a["asof"], WEIGHTS, PANEL, block_days)
        got = hpo.paired_tables(ta, tb, block_days)
        assert got["comparable"] and got["diff"] == pytest.approx(want["mean_delta"], rel=1e-12)
        assert got["se"] == pytest.approx(want["se"], rel=1e-12) and got["clusters"] == want["clusters"]
        assert got["rows"] == want["rows"] and got["t"] == pytest.approx(want["mean_delta"] / want["se"], rel=1e-12)
    assert hpo.paired_tables(ta, ta, 21)["diff"] == 0.0 and hpo.paired_tables(ta, ta, 21)["se"] == 0.0
    assert hpo.paired_tables(ta, tb, 10 ** 6)["se"] is None                  # one block: no standard error
    # other rows are not comparable (never a number from mismatched rows)
    other = hpo.dense_table(antithetic_rows(F2.validation_start, 0.0), WEIGHTS, PANEL)
    assert hpo.paired_tables(ta, other, 21) == {"diff": None, "se": None, "t": None, "clusters": 0, "rows": 0,
                                                "comparable": False, "block_days": 21}
    # Seeds average the same rows. Duplicated dates give no extra independent blocks.
    tc = hpo.dense_table(antithetic_rows(F1.validation_start, 0.1), WEIGHTS, PANEL)
    mean = hpo.mean_tables([ta, tc])
    assert mean["seeds"] == 2 and hpo.table_score(mean) == pytest.approx((ta["score"] + tc["score"]) / 2, rel=1e-13)
    with pytest.raises(hpo.HPOIntegrityError):
        hpo.mean_tables([ta, other])
    f1, f2 = hpo.paired_tables(ta, tb, 21), hpo.paired_tables(other, other, 21)
    repeated = hpo.paired_trials({"F1": ta, "F1_copy": ta}, {"F1": tb, "F1_copy": tb}, 21)
    assert f1["se"] > 0 and repeated["se"] == pytest.approx(f1["se"])
    assert repeated["clusters"] == f1["clusters"]
    far = {**ta, "days": [day + 420 for day in ta["days"]]}
    far_b = {**tb, "days": far["days"]}
    independent = hpo.paired_trials({"F1": ta, "F2": far}, {"F1": tb, "F2": far_b}, 21)
    assert independent["se"] == pytest.approx(f1["se"] / np.sqrt(2))
    assert independent["clusters"] == 2 * f1["clusters"]
    both = hpo.paired_trials({"F1": ta, "F2": other}, {"F1": tb, "F2": other}, 21)
    assert both["diff"] == pytest.approx((f1["diff"] + f2["diff"]) / 2) and both["se"] == pytest.approx(
        np.sqrt(f1["se"] ** 2 + f2["se"] ** 2) / 2)
    assert hpo.paired_trials({"F1": ta}, {"F2": tb}, 21)["comparable"] is False
    assert hpo.paired_trials(None, {"F1": tb}, 21)["comparable"] is False
    assert hpo.dense_table(None, WEIGHTS, PANEL) is None and hpo.dense_table(a, ProtocolWeights({("X", 1, 1): 1.0}), PANEL) is None
    assert hpo.default_block_days(3600.0) == 7 and hpo.default_block_days(86400.0) == 21


def test_complexity_order_and_inactive_rules():
    space = {"net.scale_hidden": {"choices": [32, 16, 64]}, "train.lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True}}
    base = {"net.scale_hidden": 32, "train.lr": 1e-3}
    rec = lambda n, hid, lr, params, h="x": {"trial": n, "overrides": {"net.scale_hidden": hid, "train.lr": lr},   # noqa: E731
                                              "n_params": params, "config_hash": h}
    key = lambda r: hpo.complexity_key(r, space, base)                                                             # noqa: E731
    assert key(rec(0, 16, 1e-3, 10)) < key(rec(1, 32, 1e-3, 20))             # fewer parameters first
    assert key(rec(0, 32, 1e-3, 20)) < key(rec(1, 64, 1e-3, 20)) < key(rec(2, 64, 2e-3, 20))    # then fewer changed keys
    assert key(rec(0, 16, 1e-3, 20)) < key(rec(1, 64, 1e-3, 20))             # then the position in the choices list
    assert key(rec(0, 32, 2e-3, 20)) < key(rec(1, 32, 1e-4, 20))             # a range: the distance on its (log) scale
    assert key(rec(0, 32, 1e-3, 20, "a")) < key(rec(1, 32, 1e-3, 20, "b")) and key(rec(0, 32, 1e-3, 20)) < key(rec(1, 32, 1e-3, 20))
    assert key(rec(0, 32, 1e-3, 20))[1] == 0 and key(rec(0, 32, 1e-3, None))[0] == float("inf")
    rules = [{"key": "train.anchor_l2", "when": {"train.stage_a_epochs": [0]}, "value": 0.0}]
    sp = {"train.anchor_l2": {"choices": [0.0, 0.1]}, "train.stage_a_epochs": {"choices": [0, 2]}}
    assert hpo.check_inactive(rules, sp) == rules
    assert hpo.apply_inactive({"train.anchor_l2": 0.1, "train.stage_a_epochs": 0}, rules) == {"train.anchor_l2": 0.0, "train.stage_a_epochs": 0}
    assert hpo.apply_inactive({"train.anchor_l2": 0.1, "train.stage_a_epochs": 2}, rules)["train.anchor_l2"] == 0.1
    assert hpo.apply_inactive({"train.anchor_l2": 0.1}, rules, {"train.stage_a_epochs": 0})["train.anchor_l2"] == 0.0   # base value
    for bad in ([{"key": "train.lr", "when": {"train.stage_a_epochs": [0]}, "value": 0.0}], [{"key": "train.anchor_l2"}],
                [{"key": "train.anchor_l2", "when": {}, "value": 0.0}]):
        with pytest.raises(hpo.HPOError):
            hpo.check_inactive(bad, sp)


# ================================================================================================ one-SE rule
@pytest.fixture(scope="module")
def constructed(store, tmp_path_factory):
    out = tmp_path_factory.mktemp("hpo_dense") / "constructed"
    calls: list = []
    cfg = base_cfg(store, HIDDEN_SPACE)
    kw = dict(seeds=[11, 23], n_trials=4, enqueue=[{"net.scale_hidden": h} for h in ORDER], train_fn=constructed_train(calls))
    study(cfg, out, **kw)
    return out, cfg, kw, calls


def test_the_winner_is_the_simplest_trial_within_one_standard_error_of_the_best(constructed):
    out, cfg, kw, calls = constructed
    by_hidden = {trial(out, n)["overrides"]["net.scale_hidden"]: n for n in range(4)}
    assert by_hidden == {h: n for n, h in enumerate(ORDER)}
    s = summary(out)
    values = {h: trial(out, n)["value"] for h, n in by_hidden.items()}
    assert values[128] < values[64] < values[32] < values[16]               # the bias orders the scores exactly
    assert s["best_feasible_trial"]["trial"] == by_hidden[128] and s["ranking"][0] == by_hidden[128]
    rule = s["one_se_rule"]
    assert rule["best_trial"] == by_hidden[128] and rule["block_days"] == 21 and rule["se_mult"] == 1.0
    assert sorted(rule["candidates"]) == sorted(by_hidden[h] for h in (128, 64, 32))
    # NOT the best (128: most parameters), NOT the smallest (16: outside one standard error): the simplest inside
    assert rule["winner_trial"] == by_hidden[32] and rule["winner"]["overrides"] == {"net.scale_hidden": 32}
    assert rule["winner"]["n_params"] == 3200 and rule["simplicity_order"] == hpo.SIMPLICITY_ORDER
    rows = {r["trial"]: r for r in rule["trials"]}
    # the paired numbers against an independent computation from the constructed rows (two folds, seeds identical)
    for hid in (64, 32, 16):
        per = []
        influences = []
        for f in (F1, F2):
            a, b = antithetic_rows(f.validation_start, BIAS[hid]), antithetic_rows(f.validation_start, BIAS[128])
            from rmf import dist as D

            delta = (D.gmm_crps_np(np.zeros((240, 1)), a["mu"], a["sigma"], a["z"])
                     - D.gmm_crps_np(np.zeros((240, 1)), b["mu"], b["sigma"], b["z"]))
            per.append(U.paired_block_stat(delta, a["d"], a["h"], a["asof"], WEIGHTS, PANEL, 21))
            # Here the two cells have identical counts and equal weights. Compute
            # the covariance directly from the raw row residuals on shared dates.
            block = a["asof"] // (21 * DAY_NS)
            residuals = {k: (delta[block == k] - delta.mean()).sum() / delta.size for k in np.unique(block)}
            correction = np.sqrt(len(residuals) / (len(residuals) - 1))
            influences.append({k: v * correction for k, v in residuals.items()})
        diff = np.mean([p["mean_delta"] for p in per])
        a, b = influences
        shared = a.keys() & b.keys()
        assert shared
        covariance = sum(a[k] * b[k] for k in shared)
        se = np.sqrt(sum(p["se"] ** 2 for p in per) + 2 * covariance) / 2
        got = rows[by_hidden[hid]]["paired_vs_best"]
        assert got["diff"] == pytest.approx(diff, rel=1e-9) and got["se"] == pytest.approx(se, rel=1e-9)
        assert got["diff"] == pytest.approx(values[hid] - values[128], rel=1e-9, abs=1e-15)
        assert rows[by_hidden[hid]]["within_one_se"] == (diff <= se) == (hid != 16)
    assert rows[by_hidden[16]]["paired_vs_best"]["t"] > 3 and rows[by_hidden[32]]["paired_vs_best"]["t"] < 1
    assert rows[by_hidden[128]]["paired_vs_best"]["diff"] == 0.0 and rows[by_hidden[128]]["within_one_se"] is True
    # every trial was compared with the incumbent at the time it finished (trial order: 16, 128, 32, 64)
    assert trial(out, 0)["paired_vs_incumbent"] is None
    assert trial(out, 1)["paired_vs_incumbent"]["incumbent_trial"] == 0 and trial(out, 1)["paired_vs_incumbent"]["diff"] < 0
    assert trial(out, 2)["paired_vs_incumbent"]["incumbent_trial"] == 1 and trial(out, 2)["paired_vs_incumbent"]["diff"] > 0
    assert trial(out, 3)["paired_vs_incumbent"]["incumbent_trial"] == 1
    # a stricter multiple keeps only the best; the rule is a pure function of the stored tables
    recs = hpo.load_records(out)
    strict = hpo.one_se_selection(recs, lambda r: hpo.trial_tables(out, r), space=HIDDEN_SPACE,
                                  base={"net.scale_hidden": 32}, block_days=21, se_mult=0.0)
    assert strict["candidates"] == [by_hidden[128]] and strict["winner_trial"] == by_hidden[128]
    meta = json.loads((out / "study.json").read_text(encoding="utf-8"))
    assert meta["objective"]["name"] == DENSE and meta["objective"]["is_sel_score_forward"] is False
    assert meta["objective"]["selection_anchor_policy"] == {
        "mode": "target_close", "stride": 1, "max_rows": cfg["train"]["selection_max_rows"]}
    assert meta["one_se_rule"]["block_days"] == 21
    assert meta["identity"]["constraints"] == {"max_params": None, "max_vram_bytes": None, "max_coverage_err": None}
    assert s["constraints"]["limits"]["max_params"] is None and hpo.one_se_rule(out) == rule
    assert all(c["kind"] == "hpo" for c in calls) and len(calls) == 4 * 2 * 2


def test_clean_rerank_retrains_the_top_three_with_new_seeds_and_freezes_the_winner(constructed, store, tmp_path):
    out, cfg, kw, calls = constructed
    with pytest.raises(hpo.FinalistRuleError):                              # not before the re-rank
        hpo.finalist(out)
    with pytest.raises(hpo.HPOError, match="NEW"):
        hpo.rerank_clean(cfg, device="cpu", out_dir=out, rerank_seeds=[23, 101], folds=[F1, F2], weights=WEIGHTS, **kw)
    n0 = len(calls)
    res = hpo.rerank_clean(cfg, device="cpu", out_dir=out, rerank_seeds=[101, 103], folds=[F1, F2], weights=WEIGHTS, **kw)
    new = calls[n0:]
    assert {c["kind"] for c in new} == {"rerank_clean"} and {c["seed"] for c in new} == {101, 103}
    assert sorted({c["hidden"] for c in new}) == [32, 64, 128] and len(new) == 3 * 2 * 2      # the worst trial is not re-run
    assert res["clean_reranked"] is True and res["top_k"] == 3 and res["study_seeds"] == [11, 23] and res["seeds"] == [101, 103]
    assert [t["overrides"]["net.scale_hidden"] for t in res["trials"]] == [128, 64, 32]
    fin = hpo.finalist(out)
    assert fin == res["finalist"] and fin["overrides"] == {"net.scale_hidden": 32} and fin["clean_reranked"] is True
    assert fin["trial"] == 2 and fin[DENSE] == pytest.approx(trial(out, 2)["value"])
    assert (out / "rerank" / "trial_2" / "F1" / "s101" / hpo.DENSE_FILE).is_file()
    again = hpo.rerank_clean(cfg, device="cpu", out_dir=out, rerank_seeds=[101, 103], folds=[F1, F2], weights=WEIGHTS, **kw)
    assert again == res and len(calls) == n0 + 12                           # read back, nothing re-trained
    with pytest.raises(FileExistsError):
        hpo.rerank_clean(cfg, device="cpu", out_dir=out, rerank_seeds=[201], folds=[F1, F2], weights=WEIGHTS, **kw)
    # an unfinished study is not re-ranked; another objective has no re-rank
    part = tmp_path / "part"
    study(cfg, part, **{**kw, "n_trials": 2})
    with pytest.raises(hpo.HPOError, match="not complete"):
        hpo.rerank_clean(cfg, device="cpu", out_dir=part, rerank_seeds=[101], folds=[F1, F2], weights=WEIGHTS, **kw)
    with pytest.raises(hpo.HPOError, match="no study"):
        hpo.rerank_clean(cfg, device="cpu", out_dir=tmp_path / "none", rerank_seeds=[101], folds=[F1, F2], weights=WEIGHTS, **kw)


def test_refusals_constraints_and_the_unchanged_pilot_objective(store, tmp_path):
    calls: list = []
    fn = constructed_train(calls)
    # the dense objective needs the dense selection slice in the base config
    with pytest.raises(hpo.HPOError, match="selection_stride=1"):
        study(base_cfg(store, HIDDEN_SPACE, **{"train.selection_stride": 0}), tmp_path / "a", train_fn=fn)
    with pytest.raises(hpo.HPOError, match="unknown constraints"):
        study(base_cfg(store, HIDDEN_SPACE), tmp_path / "a", train_fn=fn, constraints={"max_rows": 1})
    with pytest.raises(hpo.HPOError, match="block_days"):
        study(base_cfg(store, HIDDEN_SPACE), tmp_path / "a", train_fn=fn, block_days=0)
    with pytest.raises(hpo.HPOError, match="belong to the objective"):
        study(base_cfg(store, HIDDEN_SPACE), tmp_path / "a", train_fn=fn, objective=hpo.OBJECTIVE_PILOT, block_days=7)
    assert not calls and not (tmp_path / "a").exists()
    # no ceiling by default: the config's hpo.constraints.max_params (5 000 000) is not applied to this objective ...
    cfg = base_cfg(store, HIDDEN_SPACE)
    assert cfg["hpo"]["constraints"]["max_params"] == 5_000_000
    big = lambda inner: (lambda c, o, **k: {**inner(c, o, **k), "n_params": 10 ** 9})        # noqa: E731
    study(cfg, tmp_path / "free", n_trials=1, enqueue=[{"net.scale_hidden": 128}], train_fn=big(fn))
    assert trial(tmp_path / "free", 0)["state"] == "complete" and trial(tmp_path / "free", 0)["n_params"] == 10 ** 9
    # ... a limit applies only when the caller gives one
    study(cfg, tmp_path / "capped", n_trials=2, enqueue=[{"net.scale_hidden": 16}, {"net.scale_hidden": 128}], train_fn=fn,
          constraints={"max_params": 5000})
    assert [trial(tmp_path / "capped", n)["state"] for n in (0, 1)] == ["complete", "infeasible"]
    assert summary(tmp_path / "capped")["one_se_rule"]["winner_trial"] == 0
    # the pilot objective: its identity, summary and constraints are what they were (no dense entries anywhere)
    study(cfg, tmp_path / "pilot", n_trials=1, enqueue=[{"net.scale_hidden": 16}], train_fn=fn, objective=hpo.OBJECTIVE_PILOT)
    meta = json.loads((tmp_path / "pilot" / "study.json").read_text(encoding="utf-8"))
    assert "dense" not in meta["identity"] and "one_se_rule" not in meta and meta["identity"]["constraints"]["max_params"] == 5_000_000
    assert "one_se_rule" not in summary(tmp_path / "pilot") and summary(tmp_path / "pilot")["not_implemented"] == hpo.NOT_IMPLEMENTED
    rec = trial(tmp_path / "pilot", 0)
    assert "paired_vs_incumbent" not in rec and "sampled_overrides" not in rec and "dense" not in rec["cells"][0]
    assert not list((tmp_path / "pilot").rglob(hpo.DENSE_FILE))
    with pytest.raises(hpo.FinalistRuleError):
        hpo.finalist(tmp_path / "pilot")
    # a pilot study has no clean re-rank: the dense study identity does not match it
    with pytest.raises(hpo.HPOError, match="another study"):
        hpo.rerank_clean(cfg, device="cpu", out_dir=tmp_path / "pilot", rerank_seeds=[101], folds=[F1, F2], seeds=[11],
                         weights=WEIGHTS, n_trials=1, enqueue=[{"net.scale_hidden": 16}], train_fn=fn)


# ================================================================================================ real trainer
REAL_SPACE = {"train.lr": {"choices": [0.0003, 0.003]}, "net.scale_hidden": {"choices": [32, 16]},
              "net.scale_encoder": {"choices": ["none", "summary"]}, "net.scale_encoder_width": {"choices": [32, 16]},
              "net.scale_encoder_depth": {"choices": [1, 2]}}
ENQ = [{"train.lr": 0.0003, "net.scale_hidden": 32, "net.scale_encoder": "none", "net.scale_encoder_width": 16,
        "net.scale_encoder_depth": 2},
       {"train.lr": 0.003, "net.scale_hidden": 16, "net.scale_encoder": "summary", "net.scale_encoder_width": 16,
        "net.scale_encoder_depth": 1}]


def _counting():
    calls = []

    def fn(cfg, out_dir, **kw):
        calls.append((kw["meta"]["kind"], kw["meta"]["trial"], kw["meta"]["fold"], cfg["train"]["seed"]))
        return trainer.train(cfg, out_dir, **kw)

    return fn, calls


def test_a_tiny_search_with_the_real_trainer_runs_resumes_and_is_reranked(store, tmp_path):
    out = tmp_path / "real"
    cfg = base_cfg(store, REAL_SPACE, **{"calibration.fit_rows": "dense", "calibration.fit_stride": 4})
    inactive = [r for r in P.hpo_space("SELF", 86400)["inactive"] if r["key"] in REAL_SPACE]
    wts, winfo = L.protocol_weights({**cfg, "split": F1.split()})
    assert winfo["source"] == "equal_primary" and winfo["cells"] == [[1, 1], [1, 3]]       # no hand-written table needed
    fn, calls = _counting()
    kw = dict(folds=[F1], seeds=[11], weights=wts, enqueue=ENQ, inactive=inactive, train_fn=fn)
    study(cfg, out, n_trials=2, **kw)
    assert [c[:2] for c in calls] == [("hpo", 0), ("hpo", 1)]
    t0, t1 = trial(out, 0), trial(out, 1)
    assert t0["state"] == t1["state"] == "complete"
    # the inactive rule: no encoder => its width / depth are the neutral values (the trial IS the profile config)
    assert t0["sampled_overrides"] == ENQ[0] and t0["overrides"] == {**ENQ[0], "net.scale_encoder_width": 32, "net.scale_encoder_depth": 1}
    assert t1["overrides"] == ENQ[1] == t1["sampled_overrides"]
    assert t1["n_params"] > t0["n_params"] - 2000 and t0["n_params"] != t1["n_params"]
    for t in (t0, t1):
        cell = t["cells"][0]
        run = out / cell["run_dir"]
        rep = json.loads((run / "training.json").read_text(encoding="utf-8"))
        table = json.loads((run / hpo.DENSE_FILE).read_text(encoding="utf-8"))
        assert cell["dense"] == hpo.DENSE_FILE and rep["config"]["train"]["selection_stride"] == 1
        assert rep["anchors"]["selection_stride"] == 1 and rep["calibration"]["method"] == "none"
        # the objective is the dense selection score, and the stored table reproduces it
        assert t["value"] == cell["score"] == rep["selection"]["raw_score"]
        assert table["score"] == pytest.approx(rep["selection"]["raw_score"], rel=1e-10)
        assert table["rows"] == rep["selection"]["counts"]["1,1"] + rep["selection"]["counts"]["1,3"]
        assert t["constraints"]["limits"] == {"max_params": None, "max_vram_bytes": None, "max_coverage_err": None}
    inc = t1["paired_vs_incumbent"]
    assert inc["incumbent_trial"] == 0 and inc["comparable"] is True and inc["block_days"] == 21
    assert inc["diff"] == pytest.approx(t1["value"] - t0["value"], rel=1e-8, abs=1e-12) and inc["se"] > 0
    rule = summary(out)["one_se_rule"]
    assert set(rule["candidates"]) <= {0, 1} and rule["best_trial"] in rule["candidates"] and rule["winner_trial"] in rule["candidates"]
    # resume: finished trials are never re-run, one more trial is sampled and trained
    with pytest.raises(FileExistsError):
        study(cfg, out, n_trials=3, **kw)
    study(cfg, out, n_trials=3, resume=True, **kw)
    assert [c[:2] for c in calls] == [("hpo", 0), ("hpo", 1), ("hpo", 2)] or (
        [c[:2] for c in calls] == [("hpo", 0), ("hpo", 1)] and trial(out, 2)["duplicate_of"] is not None)
    assert summary(out)["counts"]["total"] == 3 and summary(out)["study_complete"] is True
    assert trial(out, 0) == t0 and trial(out, 1) == t1                       # finished records are never rewritten
    # the clean re-rank with a new seed freezes one of the re-ranked trials: the top two, the study's one-SE winner and
    # the release core control (trial 0 IS the profile config: ENQ[0] after the inactive rule) --
    n0 = len(calls)
    res = hpo.rerank_clean(cfg, device="cpu", out_dir=out, rerank_seeds=[23], top_k=2, n_trials=3, **kw)
    want = list(dict.fromkeys(summary(out)["ranking"][:2] + [summary(out)["one_se_rule"]["winner_trial"], 0]))
    assert res["rerank_set"]["trials"] == want and "core_control" in res["rerank_set"]["reasons"]["0"]
    assert [c[0] for c in calls[n0:]] == ["rerank_clean"] * len(want) and {c[3] for c in calls[n0:]} == {23}
    fin = hpo.finalist(out)
    assert fin["clean_reranked"] is True and fin["trial"] in want and res["finalist"] == fin
    assert all(c["dense"] == hpo.DENSE_FILE for t in res["trials"] for c in t["cells"])


def test_cli_release_search_from_the_profile(store, tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("_rmf_script_hpo_dense_test", Path(__file__).resolve().parents[1] / "scripts" / "hpo.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    folds = tmp_path / "folds.json"
    folds.write_text(json.dumps({"folds": [{"name": "F1", "train_start": T0, "selection_start": F1.validation_start,
                                            "selection_end": F1.validation_end, "eval_start": F1.validation_end,
                                            "eval_end": "2015-08-01T00:00:00+00:00"}]}), encoding="utf-8")
    space = tmp_path / "space.json"
    space.write_text(json.dumps({"train.lr": {"choices": [0.0003, 0.003]}}), encoding="utf-8")
    out = tmp_path / "cli"
    argv = ["--profile", "SELF", "--preset", "core", "--panel", PANEL, "--bar-seconds", "86400", "--store", str(store), "--folds", str(folds),
            "--fold", "F1", "--seeds", "11", "--space", str(space), "--study-dir", str(out), "--device", "cpu",
            "--n-trials", "2", "--trials", str(tmp_path / "trials.jsonl"), "--rerank-seeds", "23", "--rerank-top-k", "2"]
    for k, v in EXTRA.items():
        argv += ["--set", f"{k}={json.dumps(v)}"]
    try:
        code = cli.main(argv)
    except SystemExit as exc:                                               # trainer.finish may exit
        code = exc.code
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("{")]
    rep = json.loads(lines[-1])
    assert code == 0 and rep["objective"] == DENSE and rep["counts"]["complete"] == 2
    assert rep["one_se_rule"]["winner"]["trial"] in (0, 1) and rep["finalist"]["clean_reranked"] is True
    assert hpo.finalist(out) == rep["finalist"]
    meta = json.loads((out / "study.json").read_text(encoding="utf-8"))
    assert meta["meta"] == {"system": "LATVORA-1-SELF"} and meta["identity"]["constraints"]["max_params"] is None


@pytest.mark.parametrize("reuse", [False, True])
def test_dense_retry_reads_the_successful_training_directory(store, tmp_path, reuse):
    import weakref
    cfg = base_cfg(store, HIDDEN_SPACE)
    train = constructed_train([])
    out = tmp_path / "retry"
    allocations = []
    def fail_first(cfg, out_dir, **kw):
        if Path(out_dir).name == "s11":
            held = np.empty(4)
            allocations.append(weakref.ref(held))
            if reuse:
                # A previously completed retry already has its own table and report.
                retry = Path(out_dir).with_name("s11_oom1")
                c2 = hpo.oom_ladder_config(cfg, 1, "cpu")
                retry.mkdir(parents=True)
                rows = antithetic_rows(c2["split"]["validation_start"], 0.0)
                (retry / hpo.DENSE_FILE).write_text(json.dumps(hpo.dense_table(rows, WEIGHTS, PANEL)))
                train(c2, retry, **{**kw, "hooks": {"epoch_end": lambda *args: None,
                                                    "selection_rows": lambda rows: None}})
            raise MemoryError("simulated allocator failure")
        assert not reuse
        assert allocations[0]() is None, "the failed attempt still holds its training tensors"
        return train(cfg, out_dir, **kw)

    study(cfg, out, folds=[F1], n_trials=1, enqueue=[{"net.scale_hidden": 128}], train_fn=fail_first)
    rec = trial(out, 0)
    cell, = rec["cells"]
    path = out / cell["run_dir"]
    assert path.name == "s11_oom1"
    assert cell["reused"] == reuse
    assert cell["config_hash"] == json.loads((path / "training.json").read_text())["config_hash"]
    assert hpo.trial_tables(out, rec) is not None
    assert not (path.with_name("s11") / hpo.DENSE_FILE).exists()


def test_old_composite_study_cannot_resume_with_corrected_score_units(store, tmp_path):
    out = tmp_path / "composite"
    cfg = base_cfg(store, HIDDEN_SPACE, **{"train.selection_brier_weight": 0.2})
    opts = dict(n_trials=1, folds=[F1], enqueue=[{"net.scale_hidden": 128}], train_fn=constructed_train([]))
    study(cfg, out, **opts)
    path = out / "study.json"
    old = json.loads(path.read_text())
    assert old["identity"].pop("objective_units") == "balanced_scrps"
    old["fingerprint"] = hpo._sha(old["identity"])
    path.write_text(json.dumps(old))
    with pytest.raises(hpo.HPOError, match="objective_units"):
        study(cfg, out, resume=True, **opts)
