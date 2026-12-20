"""The clean re-rank set and the selection-hygiene options of ``rmf/hpo.py``.

CPU only; tiny synthetic daily store.  Under test:

* ``rerank_set``: the re-rank always holds the study's one-standard-error winner and the release core control besides
  the ``top_k`` best trials (before the fix it took the first ``top_k`` of the raw score order only, so the simpler
  winner and the unchanged control could be left out); a trial in several roles appears once; a control that no trial
  was is trained for the re-rank alone (``rerank/core``, trial -1); a control whose study trial failed is left out;
* on a CONSTRUCTED study (forecasts N(m, 1) of antithetic outcomes, a known bias per trial; the rows of
  ``test_hpo_dense.py``): with ``top_k=1`` the re-rank trains the best trial AND the simplest-within-one-SE winner, and
  freezes the winner; with no study trial at the base config the control is trained and can be the finalist;
* ``candidates_tried`` in ``leaderboard.json`` and ``rerank.json``;
* the inner / outer option: ``inner_outer_folds`` cuts a selection slice on a UTC midnight; ``outer_table`` of a finished
  run on its own selection slice reproduces the run's dense table; ``rerank_clean(outer=...)`` scores the clean re-runs on
  the outer windows (epochs still selected on the inner slices) and refuses windows that start inside the slice.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rmf import hpo, trainer
from rmf import profiles as P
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
BIAS = {128: 0.0, 64: 0.005, 32: 0.01, 16: 0.8}        # net.scale_hidden -> bias of the constructed forecast
HIDDEN_SPACE = {"net.scale_hidden": {"choices": [32, 16, 64, 128]}}


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    d = tmp_path_factory.mktemp("hpo_rerank_store") / "A"
    bars, inst = make_synthetic_bars("leadlag", 3, 300, 86400.0, 1)
    Store.build(bars, MetaTable.from_dict(inst), name="syn").save(d)
    return d


def base_cfg(store_dir, space, **extra) -> dict:
    cfg = P.profile_config("SELF", 86400, panels=[{"name": PANEL, "path": str(store_dir), "bar_seconds": 86400.0}],
                           split=F1.split(), extra={**EXTRA, **extra})
    cfg.pop("split")
    cfg["hpo"]["space"] = space
    return cfg


def antithetic_rows(start_iso: str, m: float, n_days: int = 120) -> dict:
    half = n_days // 2
    z0 = np.random.default_rng([iso_to_ns(start_iso) % 2 ** 31, 5]).standard_normal((half, len(CELLS)))
    z = np.concatenate([z0, -z0])
    asof = iso_to_ns(start_iso) + np.repeat(np.arange(n_days, dtype=np.int64), len(CELLS)) * DAY_NS + 3600 * 10 ** 9
    d = np.tile(np.array([c[0] for c in CELLS], dtype=np.int64), n_days)
    h = np.tile(np.array([c[1] for c in CELLS], dtype=np.int64), n_days)
    n = n_days * len(CELLS)
    return {"w": np.ones((n, 1)), "mu": np.full((n, 1), float(m)), "sigma": np.ones((n, 1)), "z": z.reshape(-1), "d": d,
            "h": h, "asof": asof, "sid": np.array(["S"] * n, dtype=object)}


def test_dense_rerank_keeps_structural_zero_mixture_weights():
    rows = antithetic_rows(T0, 0., n_days=4)
    reference = hpo.dense_table(rows, WEIGHTS, PANEL)
    masked = {**rows, "w": np.column_stack((rows["w"], np.zeros(len(rows["z"])))),
              "mu": np.column_stack((rows["mu"], np.full(len(rows["z"]), 1e307))),
              "sigma": np.column_stack((rows["sigma"], np.ones(len(rows["z"]))))}
    assert hpo.dense_table(masked, WEIGHTS, PANEL) == reference


def constructed_train(calls: list):
    """Stand-in for ``trainer.train`` (as in ``test_hpo_dense.py``): N(BIAS[net.scale_hidden], 1) on the fold's
    antithetic rows, ``100 * scale_hidden`` parameters."""
    def fn(cfg, out_dir, *, device, resume=False, meta=None, weights=None, hooks=None):
        hid = int(cfg["net"]["scale_hidden"])
        calls.append({"kind": meta["kind"], "trial": meta["trial"], "fold": meta["fold"], "seed": cfg["train"]["seed"],
                      "hidden": hid, "out": str(out_dir)})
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


def study(cfg, out, **kw):
    kw.setdefault("folds", [F1, F2])
    kw.setdefault("seeds", [11, 23])
    kw.setdefault("weights", WEIGHTS)
    return hpo.run_study(cfg, device="cpu", out_dir=out, objective=DENSE, **kw)


def summary(d) -> dict:
    return json.loads((Path(d) / "leaderboard.json").read_text(encoding="utf-8"))


# ================================================================================================ the re-rank set
def _rec(n, value, h, state="complete"):
    return {"trial": n, "state": state, "value": value, "n_params": 10, "config_hash": h, "overrides": {}}


def test_rerank_set_holds_the_one_se_winner_and_the_core_control_besides_the_top_k():
    recs = [_rec(0, 0.50, "a"), _rec(1, 0.40, "b"), _rec(2, 0.41, "c"), _rec(3, 0.45, "d"), _rec(4, None, "e", "failed")]
    trial = lambda rows: [None if r is None else r["trial"] for r, _ in rows]                     # noqa: E731
    why = lambda rows: {(None if r is None else r["trial"]): w for r, w in rows}                   # noqa: E731
    # the 1-SE winner (3) and the control (0) are outside the top two: both are added, in this order
    got = hpo.rerank_set(recs, top_k=2, one_se_winner=3, control_hash="a")
    assert trial(got) == [1, 2, 3, 0] and why(got) == {1: ["top_k"], 2: ["top_k"], 3: ["one_se_winner"], 0: ["core_control"]}
    # a trial in several roles appears once, with every reason
    got = hpo.rerank_set(recs, top_k=2, one_se_winner=2, control_hash="c")
    assert trial(got) == [1, 2] and why(got)[2] == ["top_k", "one_se_winner", "core_control"]
    # no trial has the control's config: a control is trained for the re-rank alone (None)
    got = hpo.rerank_set(recs, top_k=1, one_se_winner=1, control_hash="zzz")
    assert trial(got) == [1, None] and why(got) == {1: ["top_k", "one_se_winner"], None: ["core_control"]}
    # the control's study trial failed: it is left out (it would fail again), the rest is unchanged
    assert trial(hpo.rerank_set(recs, top_k=1, one_se_winner=1, control_hash="e")) == [1]
    # top_k larger than the study: every complete trial, nothing invented
    assert trial(hpo.rerank_set(recs, top_k=10, one_se_winner=None, control_hash=None)) == [1, 2, 3, 0]
    c = hpo.candidates_tried(recs)
    assert c["trials"] == 5 and c["distinct_configs"] == 5 and c["ranked"] == 4 and c["by_state"]["failed"] == 1
    assert "selection bias" in c["statement"]


def test_the_simplest_winner_is_re_ranked_although_it_is_not_in_the_raw_top_k(store, tmp_path):
    """Trial order 16, 128, 32, 64; the base config is scale_hidden=32 (the profile's).  Raw order: 128, 64, 32, 16; the
    one-SE winner is 32 (simplest of 128 / 64 / 32).  With top_k=1 the old re-rank re-trained 128 alone; now 32 (the
    winner and the core control) is re-trained too, and it is the finalist."""
    out = tmp_path / "s"
    calls: list = []
    cfg = base_cfg(store, HIDDEN_SPACE)
    kw = dict(n_trials=4, enqueue=[{"net.scale_hidden": h} for h in (16, 128, 32, 64)], train_fn=constructed_train(calls))
    study(cfg, out, **kw)
    s = summary(out)
    assert s["ranking"][0] == 1 and s["one_se_rule"]["winner_trial"] == 2
    assert s["candidates_tried"]["trials"] == 4 and s["candidates_tried"]["ranked"] == 4
    n0 = len(calls)
    res = hpo.rerank_clean(cfg, device="cpu", out_dir=out, rerank_seeds=[101], top_k=1, folds=[F1, F2], seeds=[11, 23],
                           weights=WEIGHTS, **kw)
    new = calls[n0:]
    assert sorted({c["hidden"] for c in new}) == [32, 128] and len(new) == 2 * 2 and {c["seed"] for c in new} == {101}
    assert res["rerank_set"]["trials"] == [1, 2] and res["study_ranking"] == [1]
    assert res["rerank_set"]["reasons"] == {"1": ["top_k"], "2": ["one_se_winner", "core_control"]}
    assert res["core_control"]["study_trial"] == 2 and res["core_control"]["included"] is True
    assert res["core_control"]["overrides"] == {"net.scale_hidden": 32}
    fin = hpo.finalist(out)
    assert fin["trial"] == 2 and fin["overrides"] == {"net.scale_hidden": 32} and fin["core_control"] is True
    assert res["confirmation"] == {"slice": "selection", "windows": None} and fin["confirmation"] == "selection"
    assert res["candidates_tried"]["trials"] == 4 and res["candidates_tried"]["re_ranked"] == 2


def test_a_core_control_no_trial_was_is_trained_for_the_rerank_and_can_be_the_finalist(store, tmp_path):
    out = tmp_path / "s"
    calls: list = []
    cfg = base_cfg(store, HIDDEN_SPACE)
    kw = dict(n_trials=3, enqueue=[{"net.scale_hidden": h} for h in (16, 128, 64)], train_fn=constructed_train(calls))
    study(cfg, out, **kw)
    assert all(json.loads(p.read_text())["overrides"] != {"net.scale_hidden": 32} for p in out.glob("trial_*/trial.json"))
    n0 = len(calls)
    res = hpo.rerank_clean(cfg, device="cpu", out_dir=out, rerank_seeds=[101], top_k=2, folds=[F1, F2], seeds=[11, 23],
                           weights=WEIGHTS, **kw)
    new = calls[n0:]
    assert sorted({c["hidden"] for c in new}) == [32, 64, 128]
    ctrl = [c for c in new if c["hidden"] == 32]
    assert {c["trial"] for c in ctrl} == {hpo.CONTROL_TRIAL} and all(
        Path(c["out"]).parts[-3:-2] == (hpo.CONTROL_DIR,) for c in ctrl)
    assert res["rerank_set"]["trials"] == [1, 2, hpo.CONTROL_TRIAL] and res["core_control"]["study_trial"] is None
    assert (out / hpo.RERANK_DIR / hpo.CONTROL_DIR / "F1" / "s101" / hpo.DENSE_FILE).is_file()
    control = next(t for t in res["trials"] if t["trial"] == hpo.CONTROL_TRIAL)
    assert control["study_value"] is None and control["core_control"] is True and control["n_params"] == 3200
    # 128 is best, 64 and 32 are within one standard error (the constructed rows), 32 is the simplest: the control wins
    fin = hpo.finalist(out)
    assert fin["trial"] == hpo.CONTROL_TRIAL and fin["overrides"] == {"net.scale_hidden": 32} and fin["core_control"] is True
    assert res["one_se_rule"]["best_trial"] == 1 and set(res["one_se_rule"]["candidates"]) == {1, 2, hpo.CONTROL_TRIAL}


# ================================================================================================ inner / outer
def test_inner_outer_folds_cut_the_selection_slice_on_a_utc_midnight():
    inner, windows = hpo.inner_outer_folds([F1, F2], 0.25)
    assert [f.name for f in inner] == ["F1", "F2"]
    for f, i in zip((F1, F2), inner):
        a, b, cut = iso_to_ns(f.validation_start), iso_to_ns(f.validation_end), iso_to_ns(i.validation_end)
        assert (i.train_start, i.train_end, i.validation_start) == (f.train_start, f.train_end, f.validation_start)
        assert a < cut < b and cut % DAY_NS == 0 and cut <= a + 0.75 * (b - a) < cut + DAY_NS
        assert windows[f.name] == [i.validation_end, f.validation_end]
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(hpo.HPOError, match="outer_fraction"):
            hpo.inner_outer_folds([F1], bad)
    short = FoldSplit("S", T0, "2015-05-01T00:00:00+00:00", "2015-05-01T00:00:00+00:00", "2015-05-01T12:00:00+00:00")
    with pytest.raises(hpo.HPOError, match="too short"):
        hpo.inner_outer_folds([short], 0.5)


def test_outer_confirmation_with_the_real_trainer(store, tmp_path):
    """A tiny real search on the inner slices; its finished run scored by ``outer_table`` on its OWN selection slice
    reproduces its dense table; the clean re-rank with ``outer=`` is scored on the outer windows."""
    inner, windows = hpo.inner_outer_folds([F1], 0.3)
    cfg = base_cfg(store, {"train.lr": {"choices": [0.0003, 0.003]}})
    calls = []

    def fn(c, o, **k):
        calls.append(k["meta"]["kind"])
        return trainer.train(c, o, **k)

    kw = dict(folds=inner, seeds=[11], weights=WEIGHTS, n_trials=2, enqueue=[{"train.lr": 0.0003}, {"train.lr": 0.003}],
              train_fn=fn)
    out = tmp_path / "s"
    study(cfg, out, **kw)
    run = out / "trial_0" / "F1" / "s11"
    rep = json.loads((run / "training.json").read_text(encoding="utf-8"))
    assert rep["anchors"]["max_available_loaded"] < iso_to_ns(inner[0].validation_end)
    own = json.loads((run / hpo.DENSE_FILE).read_text(encoding="utf-8"))
    again = hpo.outer_table(run, inner[0].validation_start, inner[0].validation_end, device="cpu", weights=WEIGHTS)
    assert again["days"] == own["days"] and again["cells"] == own["cells"] and again["n"] == own["n"]
    assert np.allclose(again["sum"], own["sum"], rtol=1e-9, atol=1e-12) and again["score"] == pytest.approx(own["score"], rel=1e-9)
    # refusals: a window inside the selection slice, a missing fold
    with pytest.raises(hpo.HPOError, match="at/after the selection end"):
        hpo.rerank_clean(cfg, device="cpu", out_dir=out, rerank_seeds=[23], top_k=1,
                         outer={"F1": [inner[0].validation_start, F1.validation_end]}, **kw)
    with pytest.raises(hpo.HPOError, match="exactly the study's folds"):
        hpo.rerank_clean(cfg, device="cpu", out_dir=out, rerank_seeds=[23], top_k=1, outer={}, **kw)
    assert not (out / hpo.RERANK_FILE).exists()
    n0 = len(calls)
    res = hpo.rerank_clean(cfg, device="cpu", out_dir=out, rerank_seeds=[23], top_k=1, outer=windows, **kw)
    assert set(calls[n0:]) == {"rerank_clean"}
    assert res["confirmation"] == {"slice": "outer", "windows": {"F1": windows["F1"]}}
    a, b = iso_to_ns(windows["F1"][0]), iso_to_ns(windows["F1"][1])
    for t in res["trials"]:
        cell = t["cells"][0]
        table = json.loads((out / cell["run_dir"] / hpo.OUTER_FILE).read_text(encoding="utf-8"))
        crep = json.loads((out / cell["run_dir"] / "training.json").read_text(encoding="utf-8"))
        assert table["window"] == [a, b] and a <= min(table["days"]) * DAY_NS and max(table["days"]) * DAY_NS < b
        assert table["max_available_loaded"] < b and crep["anchors"]["max_available_loaded"] < a   # epoch: inner slice
        assert cell["score"] == table["score"] == t["value"] and cell["outer"]["window"] == windows["F1"]
        assert cell["outer"]["selection_score"] == crep["selection"]["raw_score"] != table["score"]
    assert hpo.finalist(out)["confirmation"] == "outer"
    # read back with the same arguments; other windows are refused (never overwritten)
    assert hpo.rerank_clean(cfg, device="cpu", out_dir=out, rerank_seeds=[23], top_k=1, outer=windows, **kw) == res
    with pytest.raises(FileExistsError):
        hpo.rerank_clean(cfg, device="cpu", out_dir=out, rerank_seeds=[23], top_k=1, **kw)
