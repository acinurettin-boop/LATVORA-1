"""HPO.  CPU only; tiny synthetic store; real trainings are 1-2 epochs.

Tests that need an exact scenario (ties, constraint values, failures, scripted epoch scores) drive the study with a
stand-in for ``trainer.train`` (``train_fn``); everything about data, scores, checkpoints and resume uses the real trainer.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import optuna
import pyarrow.parquet as pq
import pytest

from rmf import hpo, trainer
from rmf.calibration import ProtocolWeights
from rmf.config import ConfigError, config_hash, iso_to_ns, load_config
from rmf.hpo import FoldSplit
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars

PANEL = "P-TEST"
WEIGHTS = ProtocolWeights({(PANEL, 1, 1): 1.0, (PANEL, 1, 3): 1.0, (PANEL, 0, 1): 0.0})
T0 = "2015-01-01T00:00:00+00:00"
F1 = FoldSplit("F1", T0, "2015-05-01T00:00:00+00:00", "2015-05-01T00:00:00+00:00", "2015-07-01T00:00:00+00:00")
F2 = FoldSplit("F2", T0, "2015-06-01T00:00:00+00:00", "2015-06-01T00:00:00+00:00", "2015-08-01T00:00:00+00:00")
SPACE = {"train.lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True}, "net.dropout": {"choices": [0.0, 0.1]}}
OBJ = hpo.OBJECTIVE_PILOT


# ------------------------------------------------------------------------------------------------ helpers
def _save_store(bars, inst, directory: Path) -> Path:
    Store.build(bars, MetaTable.from_dict(inst), name="syn").save(directory)
    return directory


def _tampered(bars, cut_iso: str):
    """Same bars before ``cut_iso``; every bar available at/after it gets other prices and volumes."""
    b = bars.copy()
    m = (b["available_at"] >= iso_to_ns(cut_iso)).to_numpy()
    assert m.any() and not m.all()
    f = np.exp(np.random.default_rng(7).normal(0.0, 0.5, int(m.sum())))
    for c in ("open", "high", "low", "close"):
        b.loc[m, c] = b.loc[m, c].to_numpy() * f
    b.loc[m, "volume"] = b.loc[m, "volume"].to_numpy() * 3.0
    return b


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    root = tmp_path_factory.mktemp("hpo_stores")
    bars, inst = make_synthetic_bars("leadlag", 3, 300, 86400.0, 1)
    return {"A": _save_store(bars, inst, root / "A"),
            "after_F2": _save_store(_tampered(bars, F2.validation_end), inst, root / "B"),
            "after_F1": _save_store(_tampered(bars, F1.validation_end), inst, root / "C")}


def make_cfg(store_dir, space=None, *, epochs=1, **hpo_keys) -> dict:
    exp = {
        "schema_version": "rmf-config/v1",
        "data": {"lookback": 16, "context_lookback": 16, "pair_window": 32, "min_observed": 8, "horizon_max": 5,
                 "eval_dh": [[1, 1], [1, 3], [0, 1]], "batch": 16, "horizons_per_step": 2, "delays": [0, 1]},
        "net": {"family": "B", "mode": "relational", "d_model": 16, "heads": 2, "layers": 1, "r_latent": 4, "k_attend": 3,
                "mixture_k": 3},
        "train": {"max_epochs": epochs, "patience": 5, "warmup_steps": 5, "deterministic": True},
        "label": {"span_slack_seconds": 0.0},
        "panels": [{"name": PANEL, "path": str(store_dir), "bar_seconds": 86400.0}],
        "hpo": {"space": SPACE if space is None else space, **hpo_keys},
    }
    return load_config(exp)


def study(cfg, out, **kw) -> Path:
    kw.setdefault("folds", [F1, F2])
    kw.setdefault("seeds", [11])
    kw.setdefault("weights", WEIGHTS)
    return hpo.run_study(cfg, device="cpu", out_dir=out, **kw)


def board(study_dir) -> list[dict]:
    return pq.read_table(Path(study_dir) / "leaderboard.parquet").to_pylist()


def by_trial(study_dir) -> dict[int, dict]:
    return {r["trial"]: r for r in board(study_dir)}


def summary(study_dir) -> dict:
    return json.loads((Path(study_dir) / "leaderboard.json").read_text(encoding="utf-8"))


def fake_train(score, *, n_params=lambda cfg: 1000, vram=lambda cfg: None, epoch_scores=None, anchors=None):
    """Stand-in for ``trainer.train``: ``score(cfg)`` -> selection score (may raise); writes ``training.json`` like the
    trainer and calls the ``epoch_end`` hook once per epoch (``epoch_scores(cfg)`` -> list, default: the score itself)."""
    calls = []

    def fn(cfg, out_dir, *, device, resume=False, meta=None, weights=None, hooks=None):
        calls.append({"fold": meta["fold"], "seed": cfg["train"]["seed"], "trial": meta["trial"], "resume": resume})
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        s = float(score(cfg))
        per_epoch = list(epoch_scores(cfg)) if epoch_scores else [s] * int(cfg["train"]["max_epochs"])
        hist = []
        for e, v in enumerate(per_epoch, start=1):
            hist.append({"epoch": e, "selection_score": float(v)})
            hooks["epoch_end"](e, hist[-1])
        sel_end = iso_to_ns(cfg["split"]["validation_end"])
        rep = {"config_hash": config_hash(cfg), "data_version": "fake", "model_id": "fake", "n_params": int(n_params(cfg)),
               "peak_vram_bytes": vram(cfg), "peak_ram_bytes": None, "best_epoch": int(np.argmin(per_epoch)) + 1,
               "epochs_run": len(per_epoch), "history": hist, "timings": {"wall_s": 0.01},
               "selection": {"raw_score": s + 0.01, "calibrated_score": s, "per_dh_calibrated": {"1,1": s}},
               "anchors": anchors(cfg) if anchors else {"selection": 50, "max_available_loaded": sel_end - 1}}
        (out / "training.json").write_text(json.dumps(rep), encoding="utf-8")
        return rep

    return fn, calls


def counting(fn=trainer.train):
    calls = []

    def wrapped(cfg, out_dir, **kw):
        calls.append({"fold": kw["meta"]["fold"], "trial": kw["meta"]["trial"], "resume": kw.get("resume", False)})
        return fn(cfg, out_dir, **kw)

    return wrapped, calls


def lr_space(*values):
    return {"train.lr": {"choices": list(values)}}


def stored_trials(study_dir):
    storage = optuna.storages.RDBStorage(url="sqlite:///" + (Path(study_dir) / "study.db").resolve().as_posix())
    try:
        return optuna.load_study(study_name=Path(study_dir).name, storage=storage).get_trials()
    finally:
        storage.remove_session()
        storage.engine.dispose()


@pytest.fixture(scope="module")
def real_study(stores, tmp_path_factory):
    """3 trials x (F1, F2) x seed 11, one epoch, real trainer, store A."""
    out = tmp_path_factory.mktemp("real") / "study_a"
    trials = out.parent / "trials.jsonl"
    path = study(make_cfg(stores["A"]), out, n_trials=3, trials_path=trials, meta={"system": "B-rel"})
    return out, path, trials


# ------------------------------------------------------------------------------------------------ the study itself
def test_study_runs_and_writes_leaderboard_summary_and_trial_log(real_study):
    out, path, trials = real_study
    assert path == out / "leaderboard.parquet" and path.exists()
    rows = board(out)
    assert sorted(r["trial"] for r in rows) == [0, 1, 2] and all(r["state"] == "complete" for r in rows)
    for r in rows:
        assert r["objective"] == OBJ and r["cell_keys"] == ["F1/s11", "F2/s11"] and r["n_cells_done"] == 2
        assert set(json.loads(r["overrides"])) == set(SPACE)
        cells = json.loads(r["cells"])
        for c, score, best in zip(cells, r["cell_scores"], r["best_epochs"]):
            tj = json.loads((out / c["run_dir"] / "training.json").read_text(encoding="utf-8"))
            assert score == c["score"] == tj["selection"]["calibrated_score"]       # the trainer's own number
            assert best == tj["best_epoch"] == 1 and c["config_hash"] == tj["config_hash"]
            assert tj["split"]["test_ignored"] == [None, None]                      # no evaluation window in the config
            assert tj["config"]["train"]["lr"] == json.loads(r["overrides"])["train.lr"]
            assert tj["meta"]["study"] == "study_a" and tj["meta"]["trial"] == r["trial"]
        assert r[OBJ] == pytest.approx(np.mean(r["cell_scores"]), rel=0, abs=0)
        assert r["n_params"] > 0 and r["peak_vram_bytes"] is None and r["wall_s"] > 0 and len(r["config_hash"]) == 64
        assert r["resource_regime"] == "uninterrupted" and r["clean_reranked"] is False
    s = summary(out)
    assert s["counts"] == {"total": 3, "complete": 3, "infeasible": 0, "failed": 0, "pruned": 0, "duplicates": 0}
    assert s["study_complete"] is True and s["finalist"] is None and s["clean_reranked"] is False
    assert s["selection_set_consistent"] is True and s["objective"] == {
        "name": OBJ, "direction": "minimize", "aggregation": "mean over the (fold, seed) cells", "is_sel_score_forward": False}
    # the evaluation log: one line per trained cell and one per trial
    lines = [json.loads(x) for x in trials.read_text(encoding="utf-8").splitlines()]
    assert sorted((x["kind"], x["trial"]) for x in lines) == sorted([("hpo", t) for t in (0, 1, 2)] * 2
                                                                   + [("hpo_trial", t) for t in (0, 1, 2)])
    for x in lines:
        for k in ("system", "family", "mode", "encoder", "panel", "fold", "seed", "config_hash", "data_version",
                  "selection_score", "components", "wall_s", "device", "peak_vram", "model_id", "kind"):
            assert k in x
        assert x["system"] == "B-rel" and x["study"] == "study_a" and x["objective"] == OBJ
    t0 = next(x for x in lines if x["kind"] == "hpo_trial" and x["trial"] == 0)
    assert t0["selection_score"] == by_trial(out)[0][OBJ] and t0["state"] == "complete"


def test_metadata_states_the_objective_and_what_is_missing_and_there_is_no_finalist(real_study):
    out, _, _ = real_study
    meta = json.loads((out / "study.json").read_text(encoding="utf-8"))
    assert meta["objective"]["name"] == OBJ and meta["objective"]["is_sel_score_forward"] is False
    assert "not sel_score_forward" in meta["objective"]["statement"]
    text = " ".join(meta["not_implemented"])
    for word in ("sel_score_forward", "max_coverage_err", "accum_steps", "clean-rerank", "journal", "top_k_register"):
        assert word in text
    assert meta["pruning"]["hook"].startswith("trainer.train(hooks={'epoch_end'") and meta["finalist"] is None
    best = summary(out)["best_feasible_trial"]
    assert "NOT clean-reranked" in best["label"] and best["clean_reranked"] is False
    with pytest.raises(hpo.FinalistRuleError):
        hpo.finalist(out)
    assert hpo.best_feasible_trial(out)["trial"] == best["trial"]


def test_best_trial_is_the_argmin_of_the_recorded_aggregate(real_study):
    out, _, _ = real_study
    rows = board(out)
    expect = sorted(rows, key=lambda r: (r[OBJ], r["n_params"], r["config_hash"], r["trial"]))
    assert [r["trial"] for r in rows] == [r["trial"] for r in expect]          # leaderboard order = §18 order
    assert [r["rank"] for r in rows] == [1, 2, 3]
    s = summary(out)
    assert s["ranking"] == [r["trial"] for r in expect]
    assert s["best_feasible_trial"]["trial"] == expect[0]["trial"] and s["best_feasible_trial"][OBJ] == min(r[OBJ] for r in rows)


def test_the_trainer_epoch_hook_feeds_the_pruner(real_study):
    out, _, _ = real_study
    bound = json.loads((out / "study.json").read_text(encoding="utf-8"))["identity"]["epoch_bound"]
    for t in stored_trials(out):
        cells = json.loads(by_trial(out)[t.number]["cells"])
        raw = [json.loads((out / c["run_dir"] / "training.json").read_text())["history"][0]["selection_score"] for c in cells]
        assert t.state == optuna.trial.TrialState.COMPLETE and t.value == by_trial(out)[t.number][OBJ]
        # step = cell_index * bound + epoch - 1; value = running mean of the best-so-far epoch selection score
        assert t.intermediate_values == {0: raw[0], bound: pytest.approx((raw[0] + raw[1]) / 2, rel=1e-15)}


def test_tie_break_lower_parameter_count_then_lower_config_hash(stores, tmp_path):
    space = {"net.d_model": {"choices": [16, 32, 64]}}
    cfg = make_cfg(stores["A"], space)
    enq = [{"net.d_model": 16}, {"net.d_model": 32}, {"net.d_model": 64}]
    score = lambda c: {16: 0.5, 32: 0.5, 64: 0.7}[c["net"]["d_model"]]           # noqa: E731
    fn, _ = fake_train(score, n_params=lambda c: {16: 2000, 32: 1000, 64: 10}[c["net"]["d_model"]])
    study(cfg, tmp_path / "params", n_trials=3, enqueue=enq, train_fn=fn)
    assert summary(tmp_path / "params")["ranking"] == [1, 0, 2]                   # equal score: fewer parameters first
    # equal score AND equal parameter count: the lower config hash wins, whatever the trial order
    fn, _ = fake_train(score)
    study(cfg, tmp_path / "hash", n_trials=3, enqueue=enq, train_fn=fn)
    hashes = {i: hpo.trial_config_hash(cfg, e) for i, e in enumerate(enq)}
    assert {t: by_trial(tmp_path / "hash")[t]["config_hash"] for t in (0, 1, 2)} == hashes
    assert summary(tmp_path / "hash")["ranking"] == [min((0, 1), key=hashes.get), max((0, 1), key=hashes.get), 2]
    study(cfg, tmp_path / "hash_rev", n_trials=3, enqueue=[enq[1], enq[0], enq[2]], train_fn=fn)
    best = summary(tmp_path / "hash_rev")["best_feasible_trial"]
    assert best["config_hash"] == min(hashes[0], hashes[1])


def test_same_study_seed_reproduces_the_search_and_another_seed_does_not(stores, tmp_path):
    cfg = make_cfg(stores["A"])
    score = lambda c: abs(np.log10(c["train"]["lr"]) + 3.0) + c["net"]["dropout"]   # noqa: E731

    def run(name, seed, sampler="tpe"):
        c = make_cfg(stores["A"], sampler=sampler)
        study(c, tmp_path / name, n_trials=12, study_seed=seed, train_fn=fake_train(score)[0])
        return [(r["overrides"], r[OBJ]) for r in sorted(board(tmp_path / name), key=lambda r: r["trial"])]

    assert cfg["hpo"]["sampler"] == "tpe"
    a, b, c = run("a", 0), run("b", 0), run("c", 1)
    assert a == b and a != c and len({o for o, _ in a}) > 6           # 12 trials: beyond the 10 random start-up trials of TPE
    assert run("r1", 0, "random") == run("r2", 0, "random")
    # stopping and continuing does not change what is sampled, also in the model-based phase of TPE (trial >= 10)
    for n, resume in ((5, False), (11, True), (12, True)):
        study(cfg, tmp_path / "d", n_trials=n, study_seed=0, train_fn=fake_train(score)[0], resume=resume)
    assert [(r["overrides"], r[OBJ]) for r in sorted(board(tmp_path / "d"), key=lambda r: r["trial"])] == a


# ------------------------------------------------------------------------------------------------ resume
def test_resume_continues_and_never_reruns_finished_trials(real_study, stores, tmp_path):
    ref, _, _ = real_study
    cfg, out = make_cfg(stores["A"]), tmp_path / "study_r"
    fn, calls = counting()
    study(cfg, out, n_trials=2, train_fn=fn)
    assert len(calls) == 4 and summary(out)["counts"]["total"] == 2 and summary(out)["study_complete"] is True
    before = {p: p.stat().st_mtime_ns for p in out.glob("trial_*/**/*") if p.is_file()}
    with pytest.raises(FileExistsError, match="resume"):               # an existing study is never silently continued
        study(cfg, out, n_trials=3, train_fn=fn)
    study(cfg, out, n_trials=3, train_fn=fn, resume=True)
    assert [c["trial"] for c in calls[4:]] == [2, 2]                    # only the missing trial was trained
    assert {p: p.stat().st_mtime_ns for p in before} == before          # nothing of the finished trials was touched
    # the continued study is the uninterrupted one: same parameters, same scores (CPU, deterministic)
    got, want = by_trial(out), by_trial(ref)
    for t in (0, 1, 2):
        assert got[t]["overrides"] == want[t]["overrides"] and got[t]["cell_scores"] == want[t]["cell_scores"]
        assert got[t][OBJ] == want[t][OBJ]
    assert summary(out)["ranking"] == summary(ref)["ranking"]
    # a finished study: nothing left to do
    n = len(calls)
    assert study(cfg, out, n_trials=3, train_fn=fn, resume=True) == out / "leaderboard.parquet" and len(calls) == n
    runs = json.loads((out / "study.json").read_text(encoding="utf-8"))["runs"]
    assert [(r["trials_before"], r["trials_after"]) for r in runs] == [(0, 2), (2, 3), (3, 3)]


def test_interrupted_trial_keeps_its_number_reuses_finished_cells_and_resumes_the_checkpoint(stores, tmp_path):
    cfg = make_cfg(stores["A"], epochs=2)
    ref = tmp_path / "ref"
    study(cfg, ref, n_trials=2)

    calls = []

    def dies_in_second_cell(c, out_dir, **kw):                          # the process "dies" after epoch 1 of trial 0 / F2
        calls.append((kw["meta"]["trial"], kw["meta"]["fold"]))
        if len(calls) == 2:
            rep = trainer.train(c, out_dir, **{**kw, "hooks": {**kw["hooks"], "stop_after_epoch": 1}})
            assert rep["interrupted"] and rep["epoch"] == 1
            raise KeyboardInterrupt
        return trainer.train(c, out_dir, **kw)

    out = tmp_path / "study_i"
    with pytest.raises(KeyboardInterrupt):
        study(cfg, out, n_trials=2, train_fn=dies_in_second_cell)
    assert calls == [(0, "F1"), (0, "F2")] and not (out / "study.lock").exists()
    assert not list(out.glob("trial_*/trial.json")) and summary(out)["counts"]["total"] == 0
    f2 = out / "trial_0" / "F2" / "s11"
    assert (f2 / "last.pt").exists() and not (f2 / "training.json").exists()
    assert [t.state.name for t in stored_trials(out)] == ["RUNNING"]

    fn, calls2 = counting()
    study(cfg, out, n_trials=2, train_fn=fn, resume=True)
    assert calls2 == [{"fold": "F2", "trial": 0, "resume": True},      # F1 of trial 0 is reused, F2 continues from last.pt
                      {"fold": "F1", "trial": 1, "resume": False}, {"fold": "F2", "trial": 1, "resume": False}]
    got, want = by_trial(out), by_trial(ref)
    assert got[0]["resumed_trial"] is True and got[0]["resource_regime"] == "checkpoint_resumed"
    assert got[1]["resumed_trial"] is False and got[1]["resource_regime"] == "uninterrupted"
    c0 = json.loads(got[0]["cells"])
    assert [(c["reused"], c["resumed"]) for c in c0] == [(True, False), (False, True)]
    for t in (0, 1):                                                    # bit-equal to the uninterrupted study
        assert got[t]["overrides"] == want[t]["overrides"] and got[t]["cell_scores"] == want[t]["cell_scores"]
        assert got[t]["best_epochs"] == want[t]["best_epochs"] and got[t]["epochs_run"] == [2, 2]
    assert [t.state.name for t in stored_trials(out)] == ["COMPLETE", "COMPLETE"]
    assert {t.number: t.intermediate_values for t in stored_trials(out)} == \
           {t.number: t.intermediate_values for t in stored_trials(ref)}


def test_stop_between_the_trial_record_and_the_storage_update_is_repaired(stores, tmp_path, monkeypatch):
    cfg, out, log = make_cfg(stores["A"]), tmp_path / "study", tmp_path / "trials.jsonl"
    fn, calls = fake_train(lambda c: c["train"]["lr"])
    real_tell = hpo._Runner._tell

    def dies(self, trial, rec):
        raise KeyboardInterrupt

    monkeypatch.setattr(hpo._Runner, "_tell", dies)
    with pytest.raises(KeyboardInterrupt):
        study(cfg, out, n_trials=2, train_fn=fn, trials_path=log)
    assert (out / "trial_0" / "trial.json").exists() and [t.state.name for t in stored_trials(out)] == ["RUNNING"]
    monkeypatch.setattr(hpo._Runner, "_tell", real_tell)
    study(cfg, out, n_trials=2, train_fn=fn, trials_path=log, resume=True)
    assert [c["trial"] for c in calls] == [0, 0, 1, 1]                    # trial 0 was not trained again
    st = stored_trials(out)
    assert [t.state.name for t in st] == ["COMPLETE", "COMPLETE"] and st[0].value == by_trial(out)[0][OBJ]
    lines = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    assert [x["trial"] for x in lines if x["kind"] == "hpo_trial"] == [0, 1]             # and not logged twice
    # records and storage must agree: a finished trial without its record stops the study
    (out / "trial_1" / "trial.json").unlink()
    with pytest.raises(hpo.HPOIntegrityError, match="no trial.json"):
        study(cfg, out, n_trials=3, train_fn=fn, resume=True)


def test_config_split_as_the_single_fold_and_folds_given_as_mappings(stores, tmp_path):
    fn, calls = fake_train(lambda c: c["train"]["lr"])
    cfg = load_config(make_cfg(stores["A"]), overrides=["device.name=cpu", "train.seed=5"])
    cfg["split"] = {**F1.split(), "test_start": "2015-07-01T00:00:00+00:00", "test_end": "2015-09-01T00:00:00+00:00"}
    hpo.run_study(cfg, device="cpu", out_dir=tmp_path / "one", weights=WEIGHTS, n_trials=1, train_fn=fn)
    assert by_trial(tmp_path / "one")[0]["cell_keys"] == ["split/s5"] and calls == [
        {"fold": "split", "seed": 5, "trial": 0, "resume": False}]
    with pytest.raises(hpo.HPOError, match="study config"):               # without folds the config must carry a split
        hpo.run_study(make_cfg(stores["A"]), device="cpu", out_dir=tmp_path / "none", weights=WEIGHTS, train_fn=fn)
    study(make_cfg(stores["A"]), tmp_path / "maps", n_trials=1, train_fn=fn, seeds=[3, 4],
          folds=[{"name": "A", **F1.split()}, {"name": "B", **F2.split(), "test_start": "2015-08-01T00:00:00+00:00"}])
    assert by_trial(tmp_path / "maps")[0]["cell_keys"] == ["A/s3", "A/s4", "B/s3", "B/s4"]
    for bad in ([{"name": "A", **F1.split()}, {"name": "A", **F2.split()}], [{"name": "a/b", **F1.split()}], []):
        with pytest.raises(hpo.HPOError):
            study(make_cfg(stores["A"]), tmp_path / "bad", n_trials=1, train_fn=fn, folds=bad)
    with pytest.raises(hpo.HPOError, match="distinct"):
        study(make_cfg(stores["A"]), tmp_path / "bad", n_trials=1, train_fn=fn, seeds=[1, 1])


# ------------------------------------------------------------------------------------------------ trials that cannot win
def test_invalid_sampled_config_is_infeasible_and_the_study_continues(stores, tmp_path):
    cfg = make_cfg(stores["A"], {"net.heads": {"choices": [2, 3]}})      # d_model 16 is not divisible by 3 heads
    out = tmp_path / "study"
    study(cfg, out, folds=[F1], n_trials=2, enqueue=[{"net.heads": 3}, {"net.heads": 2}])
    rows = by_trial(out)
    assert rows[0]["state"] == "infeasible" and rows[0]["reason"].startswith("invalid_config: net.d_model must be divisible")
    assert rows[0][OBJ] is None and rows[0]["rank"] is None and rows[0]["cell_keys"] == [] and rows[0]["feasible"] is False
    assert sorted(p.name for p in (out / "trial_0").iterdir()) == ["trial.json"]          # nothing was trained
    assert rows[1]["state"] == "complete" and rows[1]["rank"] == 1 and summary(out)["best_feasible_trial"]["trial"] == 1
    assert [t.state.name for t in stored_trials(out)] == ["FAIL", "COMPLETE"]


def test_constraint_violation_can_never_win(stores, tmp_path):
    space = {"net.d_model": {"choices": [16, 32, 64]}}
    cfg = make_cfg(stores["A"], space, constraints={"max_params": 1500, "max_vram_bytes": 10_000, "max_coverage_err": 0.05})
    enq = [{"net.d_model": 16}, {"net.d_model": 32}, {"net.d_model": 64}]
    fn, calls = fake_train(lambda c: {16: 0.1, 32: 0.2, 64: 0.9}[c["net"]["d_model"]],       # the violators score best
                           n_params=lambda c: {16: 2000, 32: 1000, 64: 1000}[c["net"]["d_model"]],
                           vram=lambda c: {16: 5_000, 32: 20_000, 64: 9_000}[c["net"]["d_model"]])
    out = tmp_path / "study"
    study(cfg, out, n_trials=3, enqueue=enq, train_fn=fn)
    rows = by_trial(out)
    assert rows[0]["state"] == "infeasible" and rows[0]["reason"] == "constraint: max_params (measured 2000 > limit 1500)"
    assert rows[1]["state"] == "infeasible" and rows[1]["reason"] == "constraint: max_vram_bytes (measured 20000 > limit 10000)"
    for t in (0, 1):
        assert rows[t]["rank"] is None and rows[t]["feasible"] is False and rows[t][OBJ] is None
        assert rows[t]["cell_states"] == ["complete", "not_run"]         # stopped as soon as it could not win any more
    assert rows[2]["state"] == "complete" and rows[2]["rank"] == 1 and rows[2][OBJ] == 0.9
    s = summary(out)
    assert s["ranking"] == [2] and s["best_feasible_trial"]["trial"] == 2 and s["counts"]["infeasible"] == 2
    con = json.loads(rows[2]["constraints"])
    assert con["evaluated"] == {"max_params": True, "max_vram_bytes": True, "max_coverage_err": False} and con["feasible"]
    assert s["constraints"]["not_evaluated_in_some_trial"] == ["max_coverage_err"]
    assert [c["trial"] for c in calls] == [0, 1, 2, 2]
    # the sampler is told the violation (TPE constraints), not a failure
    st = stored_trials(out)
    assert [t.state.name for t in st] == ["COMPLETE"] * 3
    assert [sorted(k for k, v in t.constraints.items() if v > 0) for t in st] == [["max_params"], ["max_vram_bytes"], []]
    assert all(sorted(t.constraints) == ["max_params", "max_vram_bytes"] for t in st)      # coverage: not evaluated, not told


def test_parameter_constraint_with_the_real_trainer(stores, tmp_path):
    space = {"net.d_model": {"choices": [16, 32]}}
    out = tmp_path / "study"
    probe = tmp_path / "probe"
    study(make_cfg(stores["A"], space), probe, folds=[F1], n_trials=2, enqueue=[{"net.d_model": 16}, {"net.d_model": 32}])
    small, large = (by_trial(probe)[t]["n_params"] for t in (0, 1))
    assert small < large
    cfg = make_cfg(stores["A"], space, constraints={"max_params": small, "max_vram_bytes": 1, "max_coverage_err": 1.0})
    study(cfg, out, folds=[F1], n_trials=2, enqueue=[{"net.d_model": 32}, {"net.d_model": 16}])
    rows = by_trial(out)
    assert rows[0]["state"] == "infeasible" and rows[0]["n_params"] == large and rows[0]["rank"] is None
    assert rows[1]["state"] == "complete" and rows[1]["n_params"] == small and rows[1]["rank"] == 1   # limit is inclusive
    # CPU reports no VRAM (not evaluated); since 1.36.0 every report carries the published law's coverage error
    assert json.loads(rows[1]["constraints"])["evaluated"] == {"max_params": True, "max_vram_bytes": False,
                                                                 "max_coverage_err": True}


def test_coverage_constraint_applies_when_the_report_carries_it(stores, tmp_path):
    cfg = make_cfg(stores["A"], lr_space(1e-3, 2e-3), constraints={"max_params": 10**6, "max_vram_bytes": 10**9,
                                                                    "max_coverage_err": 0.05})
    fn, _ = fake_train(lambda c: {1e-3: 0.1, 2e-3: 0.3}[c["train"]["lr"]])

    def with_coverage(c, out_dir, **kw):
        rep = fn(c, out_dir, **kw)
        rep["selection"]["coverage_err"] = {1e-3: 0.20, 2e-3: 0.01}[c["train"]["lr"]]
        return rep

    study(cfg, tmp_path / "s", n_trials=2, enqueue=[{"train.lr": 1e-3}, {"train.lr": 2e-3}], train_fn=with_coverage)
    rows = by_trial(tmp_path / "s")
    assert rows[0]["state"] == "infeasible" and rows[0]["coverage_err"] == 0.20 and "max_coverage_err" in rows[0]["reason"]
    assert rows[1]["state"] == "complete" and rows[1]["rank"] == 1 and rows[1]["coverage_err"] == 0.01


def test_failed_trials_are_recorded_with_their_reason_and_the_study_continues(stores, tmp_path):
    def score(c):
        lr = c["train"]["lr"]
        if lr == 1e-3:
            raise FloatingPointError("non-finite loss at epoch 0 step 3")
        if lr == 2e-3:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        if lr == 3e-3:
            raise ValueError("boom")
        return float("nan") if lr == 4e-3 else 0.4

    values = [1e-3, 2e-3, 3e-3, 4e-3, 5e-3]
    fn, calls = fake_train(score)
    out, log = tmp_path / "study", tmp_path / "trials.jsonl"
    study(make_cfg(stores["A"], lr_space(*values)), out, n_trials=5, enqueue=[{"train.lr": v} for v in values], train_fn=fn,
          trials_path=log)
    rows = by_trial(out)
    # 1.24.0: a cell that runs out of memory on every OOM-ladder rung is pruned (PRUNED_OOM), not failed
    assert [rows[t]["state"] for t in range(5)] == ["failed", "pruned", "failed", "failed", "complete"]
    assert [rows[t]["failure_kind"] for t in range(5)] == ["non_finite", None, "error", "non_finite", None]
    assert rows[0]["reason"] == "FloatingPointError: non-finite loss at epoch 0 step 3"
    assert rows[1]["reason"].startswith(hpo.PRUNED_OOM + ": CUDA out of memory") and rows[2]["reason"] == "ValueError: boom"
    assert "non-finite objective" in rows[3]["reason"]
    assert all(rows[t]["rank"] is None and rows[t][OBJ] is None for t in range(4)) and rows[4]["rank"] == 1
    assert rows[0]["cell_states"] == ["failed", "not_run"]
    assert "FloatingPointError" in json.loads((out / "trial_0" / "trial.json").read_text())["traceback"]
    assert summary(out)["counts"] == {"total": 5, "complete": 1, "infeasible": 0, "failed": 3, "pruned": 1, "duplicates": 0}
    lines = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if '"hpo_trial"' in x]
    assert [(x["trial"], x["state"], x["selection_score"]) for x in lines] == \
           [(0, "failed", None), (1, "pruned", None), (2, "failed", None), (3, "failed", None), (4, "complete", 0.4)]
    assert [t.state.name for t in stored_trials(out)] == ["FAIL", "PRUNED", "FAIL", "FAIL", "COMPLETE"]


def test_repeated_settings_are_not_trained_twice(stores, tmp_path):
    fn, calls = fake_train(lambda c: c["train"]["lr"])
    out = tmp_path / "study"
    study(make_cfg(stores["A"], lr_space(1e-3, 2e-3), sampler="random"), out, n_trials=6, train_fn=fn)
    rows = by_trial(out)
    originals = [t for t in rows if rows[t]["duplicate_of"] is None]
    assert len(originals) == 2 and len(calls) == 4                      # two settings x two cells
    for t, r in rows.items():
        if r["duplicate_of"] is not None:
            o = rows[r["duplicate_of"]]
            assert o["duplicate_of"] is None and (r["overrides"], r[OBJ], r["cell_scores"]) == (o["overrides"], o[OBJ], o["cell_scores"])
    assert summary(out)["counts"]["duplicates"] == 4 and len(summary(out)["ranking"]) == 6
    assert summary(out)["best_feasible_trial"]["trial"] == min(t for t in rows if json.loads(rows[t]["overrides"])["train.lr"] == 1e-3)


# ------------------------------------------------------------------------------------------------ pruning
def _scripted(curves):
    return fake_train(lambda c: min(curves[c["train"]["lr"]]), epoch_scores=lambda c: curves[c["train"]["lr"]])


def test_stage_a_and_b_get_distinct_pruning_steps_in_each_fold(stores, tmp_path):
    cfg = make_cfg(stores["A"], epochs=2, pruner="none")
    cfg["train"]["stage_a_epochs"] = 1
    fn, _ = fake_train(lambda c: .4, epoch_scores=lambda c: [.8, .6, .4])
    out = tmp_path / "stages"
    study(cfg, out, n_trials=1, train_fn=fn)
    t, = stored_trials(out)
    assert list(t.intermediate_values) == list(range(6))
    assert list(t.intermediate_values.values()) == pytest.approx([.8, .6, .4, .6, .5, .4])


def test_oom_after_reporting_does_not_prune_a_retry_or_another_trial(stores, tmp_path):
    cfg = make_cfg(stores["A"], lr_space(.001, .002), epochs=3, pruner="median")
    fn, _ = fake_train(lambda c: 1.2 if c["train"]["lr"] == .001 else .9)

    def train(cfg, out_dir, **kw):
        if kw["meta"]["trial"] == 0 and Path(out_dir).name == "s11":
            kw["hooks"]["epoch_end"](1, {"selection_score": .8})
            kw["hooks"]["epoch_end"](2, {"selection_score": .6})
            raise MemoryError("oom after a validation")
        return fn(cfg, out_dir, **kw)

    out = tmp_path / "retry"
    study(cfg, out, folds=[F1], n_trials=2, train_fn=train, pruner_startup_trials=1,
          enqueue=[{"train.lr": .001}, {"train.lr": .002}])
    first, second = stored_trials(out)
    assert first.value == pytest.approx(1.2)
    assert second.state.name == "COMPLETE"
    assert second.value == pytest.approx(.9)  # .8 from a failed fit must not be the median
    assert set(first.user_attrs["rmf_epoch_scores"]["F1/s11"].values()) == {1.2}
    assert first.intermediate_values == {0: .8, 1: .6}  # original reports stay immutable
    assert first.user_attrs["rmf_pruning_invalidated"]


def test_no_oom_rung_left_never_exposes_invalid_intermediates_to_tpe(stores, tmp_path):
    cfg = make_cfg(stores["A"], epochs=3, pruner="asha", sampler="tpe")
    cfg["data"]["batch"] = 1
    def train(cfg, out_dir, **kw):
        kw["hooks"]["epoch_end"](1, {"selection_score": .8})
        kw["hooks"]["epoch_end"](2, {"selection_score": .6})
        raise MemoryError("no smaller batch")

    out = tmp_path / "exhausted"
    study(cfg, out, folds=[F1], n_trials=1, train_fn=train)
    trial, = stored_trials(out)
    assert trial.state.name == "FAIL" and trial.user_attrs["rmf_pruning_invalidated"]
    assert trial.user_attrs["rmf_epoch_scores"] == {}
    assert by_trial(out)[0]["state"] == "pruned"


def test_epoch_pruning_stops_a_trial_and_a_pruned_trial_never_wins(stores, tmp_path):
    curves = {1e-3: [0.5, 0.4, 0.3], 2e-3: [0.9, 0.2, 0.1], 3e-3: [0.45, 0.35, 0.25]}
    cfg = make_cfg(stores["A"], lr_space(*curves), epochs=3)
    enq = [{"train.lr": v} for v in curves]
    fn, calls = _scripted(curves)
    out = tmp_path / "median"
    study(cfg, out, n_trials=3, enqueue=enq, train_fn=fn, pruner_startup_trials=1)
    rows = by_trial(out)
    assert [rows[t]["state"] for t in range(3)] == ["complete", "pruned", "complete"]
    assert json.loads(rows[1]["pruned_at"]) == {"cell": "F1/s11", "epoch": 1, "step": 0, "value": 0.9}
    assert rows[1]["rank"] is None and rows[1][OBJ] is None and rows[1]["cell_states"] == ["pruned", "not_run"]
    assert [c["trial"] for c in calls] == [0, 0, 1, 2, 2]                 # the pruned trial stopped in its first cell
    assert summary(out)["ranking"] == [2, 0] and summary(out)["counts"]["pruned"] == 1
    st = stored_trials(out)
    assert [t.state.name for t in st] == ["COMPLETE", "PRUNED", "COMPLETE"]
    # steps: cell_index * epoch_bound + epoch - 1; values: running mean of the best-so-far score of each cell
    assert st[0].intermediate_values == {0: 0.5, 1: 0.4, 2: 0.3, 3: 0.4, 4: 0.35, 5: 0.3}
    assert st[1].intermediate_values == {0: 0.9}
    # without a pruner the same trial runs to the end and wins (its later epochs are the best of the study)
    fn, _ = _scripted(curves)
    study(make_cfg(stores["A"], lr_space(*curves), epochs=3, pruner="none"), tmp_path / "none", n_trials=3, enqueue=enq, train_fn=fn)
    assert [r["state"] for r in board(tmp_path / "none")] == ["complete"] * 3
    assert summary(tmp_path / "none")["ranking"] == [1, 2, 0]


def test_pruning_with_the_real_trainer_leaves_a_checkpoint_and_no_model(stores, tmp_path):
    cfg = make_cfg(stores["A"], lr_space(1e-3, 3e-2), epochs=2)
    out = tmp_path / "study"
    study(cfg, out, folds=[F1], n_trials=2, enqueue=[{"train.lr": 1e-3}, {"train.lr": 3e-2}], pruner_startup_trials=1)
    rows = by_trial(out)
    first = json.loads((out / "trial_0" / "F1" / "s11" / "training.json").read_text())["history"][0]["selection_score"]
    at = json.loads(rows[1]["pruned_at"])
    assert rows[0]["state"] == "complete" and rows[1]["state"] == "pruned"
    assert at["epoch"] == 1 and at["value"] > first                       # worse than the only earlier trial at that step
    run = out / "trial_1" / "F1" / "s11"
    assert (run / "last.pt").exists() and not (run / "training.json").exists() and not (run / "model.rmf").exists()
    assert summary(out)["ranking"] == [0]


# ------------------------------------------------------------------------------------------------ data boundary
def test_data_after_the_selection_end_does_not_change_any_trial(real_study, stores, tmp_path):
    ref, _, _ = real_study
    want = by_trial(ref)
    # (1) both folds; every bar available at/after the LAST selection end is different
    out = tmp_path / "after_f2"
    study(make_cfg(stores["after_F2"]), out, n_trials=3)
    got = by_trial(out)
    for t in (0, 1, 2):
        assert got[t]["overrides"] == want[t]["overrides"]
        assert got[t]["cell_scores"] == want[t]["cell_scores"] and got[t][OBJ] == want[t][OBJ]      # bit-equal on CPU
        assert got[t]["best_epochs"] == want[t]["best_epochs"]
    assert summary(out)["ranking"] == summary(ref)["ranking"]
    # (2) fold F1 alone; every bar at/after F1's own selection end is different (that includes F2's selection slice)
    out1 = tmp_path / "after_f1"
    study(make_cfg(stores["after_F1"]), out1, folds=[F1], n_trials=3)
    got1 = by_trial(out1)
    for t in (0, 1, 2):
        assert got1[t]["overrides"] == want[t]["overrides"] and got1[t]["cell_scores"] == want[t]["cell_scores"][:1]
    # sensitivity control: the same tampering INSIDE a fold's selection slice (F2 on the store changed from F1's end) does
    # change the score, so the equalities above are not vacuous
    out2 = tmp_path / "inside_f2"
    study(make_cfg(stores["after_F1"]), out2, folds=[F2], n_trials=1)
    assert by_trial(out2)[0]["overrides"] == want[0]["overrides"]
    assert by_trial(out2)[0]["cell_scores"] != want[0]["cell_scores"][1:]
    # the cut is physical and recorded: nothing at/after a fold's selection end was loaded, and the cut data are the same
    for d in (ref, out, out1):
        for r in board(d):
            for c in json.loads(r["cells"]):
                assert c["max_available_loaded"] < c["validation_end_ns"] == iso_to_ns({"F1": F1, "F2": F2}[c["fold"]].validation_end)
    ver = lambda d, t: [c["data_version"] for c in json.loads(by_trial(d)[t]["cells"])]   # noqa: E731
    assert ver(out, 0) == ver(ref, 0) and ver(out1, 0) == ver(ref, 0)[:1]
    # ... while the stores themselves differ
    full = lambda k: json.loads((stores[k] / "manifest.json").read_text())["data_version"]   # noqa: E731
    assert len({full("A"), full("after_F2"), full("after_F1")}) == 3


def test_a_training_that_read_past_the_selection_end_stops_the_study(stores, tmp_path):
    leak = lambda c: {"selection": 50, "max_available_loaded": iso_to_ns(c["split"]["validation_end"])}   # noqa: E731
    fn, _ = fake_train(lambda c: 0.5, anchors=leak)
    with pytest.raises(hpo.HPOIntegrityError, match="at/after the selection end"):
        study(make_cfg(stores["A"]), tmp_path / "s", n_trials=2, train_fn=fn)
    assert not list((tmp_path / "s").glob("trial_*/trial.json"))          # no score was recorded


def test_evaluation_windows_sealed_folds_and_the_seal_are_closed(stores, tmp_path):
    cfg = make_cfg(stores["A"])
    fn, calls = fake_train(lambda c: 0.5)
    # a fold mapping with an evaluation window: the window is dropped before anything is built
    f = FoldSplit.from_mapping("F1", {**F1.split(), "test_start": "2015-07-01T00:00:00+00:00",
                                      "test_end": "2015-09-01T00:00:00+00:00"})
    assert f == F1 and set(f.split()) == {"train_start", "train_end", "validation_start", "validation_end"}
    assert "test_start" not in hpo.cell_config(cfg, {}, fold=f, seed=1, device="cpu")["split"]
    with pytest.raises(hpo.HPOError, match="sealed"):
        study(cfg, tmp_path / "a", folds=[FoldSplit("FS", *list(F1.split().values()), sealed=True)], train_fn=fn)
    beyond = FoldSplit("X", T0, "2024-06-01T00:00:00+00:00", "2024-06-01T00:00:00+00:00", "2025-06-01T00:00:00+00:00")
    with pytest.raises(trainer.SealViolation):
        study(cfg, tmp_path / "b", folds=[beyond], train_fn=fn)
    assert not calls and not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


# ------------------------------------------------------------------------------------------------ directory / settings
def test_existing_directories_are_never_overwritten(stores, tmp_path):
    cfg = make_cfg(stores["A"])
    fn, calls = fake_train(lambda c: c["train"]["lr"])
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "notes.txt").write_text("mine")
    with pytest.raises(FileExistsError, match="not an HPO study"):
        study(cfg, foreign, n_trials=1, train_fn=fn)
    assert sorted(p.name for p in foreign.iterdir()) == ["notes.txt"]
    empty = tmp_path / "empty"
    empty.mkdir()
    study(cfg, empty, n_trials=2, train_fn=fn)                           # an empty directory is fine
    with pytest.raises(FileExistsError, match="resume"):
        study(cfg, empty, n_trials=2, train_fn=fn)
    # another identity (space / folds / seeds / study seed / base config) is another study: refused even with resume
    for kw, c in (({"study_seed": 5}, cfg), ({"seeds": [11, 23]}, cfg), ({"folds": [F1]}, cfg),
                  ({}, make_cfg(stores["A"], lr_space(1e-3, 2e-3))), ({}, make_cfg(stores["A"], epochs=2))):
        with pytest.raises(hpo.HPOError, match="holds another study"):
            study(c, empty, n_trials=3, train_fn=fn, resume=True, **kw)
    assert len(calls) == 4 and summary(empty)["counts"]["total"] == 2
    # a leftover run directory without a checkpoint is moved aside, not deleted and not written into
    cell = empty / "trial_2" / "F1" / "s11"
    cell.mkdir(parents=True)
    (cell / "junk.txt").write_text("x")
    study(cfg, empty, n_trials=3, train_fn=fn, resume=True)
    aside = [p for p in (empty / "trial_2" / "F1").iterdir() if p.name.startswith("s11.incomplete-")]
    assert len(aside) == 1 and (aside[0] / "junk.txt").read_text() == "x" and not (cell / "junk.txt").exists()
    assert by_trial(empty)[2]["state"] == "complete"


def test_one_process_per_study(stores, tmp_path):
    cfg = make_cfg(stores["A"])
    fn, _ = fake_train(lambda c: c["train"]["lr"])
    out = tmp_path / "study"
    study(cfg, out, n_trials=1, train_fn=fn)
    lock = out / "study.lock"
    assert not lock.exists()
    import socket

    lock.write_text(json.dumps({"pid": os.getpid(), "host": socket.gethostname()}))        # a live owner
    with pytest.raises(hpo.HPOError, match="in use"):
        study(cfg, out, n_trials=2, train_fn=fn, resume=True)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    lock.write_text(json.dumps({"pid": dead.pid, "host": socket.gethostname()}))           # the owner is gone
    study(cfg, out, n_trials=2, train_fn=fn, resume=True)
    runs = json.loads((out / "study.json").read_text(encoding="utf-8"))["runs"]
    assert runs[-1]["stale_lock_taken_over"]["pid"] == dead.pid and not lock.exists()
    assert summary(out)["counts"]["total"] == 2


def test_unsupported_settings_and_unsearchable_keys_are_refused(stores, tmp_path):
    fn, calls = fake_train(lambda c: 0.5)
    run = lambda cfg, **kw: study(cfg, tmp_path / "s", n_trials=1, train_fn=fn, **kw)       # noqa: E731
    # 1.21.0: sel_score_forward exists (train.selection_forward_blocks; tests/test_package_b_research_20261205.py)
    assert hpo.OBJECTIVES["sel_score_forward"] is hpo.selection_forward_score
    with pytest.raises(hpo.HPOError, match="unknown objective"):
        run(make_cfg(stores["A"]), objective="evaluation.score")
    # 1.24.0: hpo.workers > 1 runs on hpo.storage='journal' (test_audit6_20261206); sqlite stays one worker
    with pytest.raises(ConfigError, match="requires hpo.workers=1"):
        run(make_cfg(stores["A"], storage="sqlite", workers=2))
    study(make_cfg(stores["A"], storage="journal"), tmp_path / "j", n_trials=1, train_fn=fake_train(lambda c: 0.5)[0])
    assert (tmp_path / "j" / "study.journal").exists()
    with pytest.raises(hpo.HPOError, match="hpo.sampler"):
        run(make_cfg(stores["A"], sampler="cmaes"))
    with pytest.raises(hpo.HPOError, match="hpo.pruner"):
        run(make_cfg(stores["A"], pruner="hyperband"))
    with pytest.raises(hpo.HPOError, match="objective_weights"):
        run(make_cfg(stores["A"], objective_weights="other_table"))
    with pytest.raises(hpo.HPOError, match="device argument"):
        hpo.run_study(load_config(make_cfg(stores["A"]), overrides=["device.name=cuda"]), device="cpu", out_dir=tmp_path / "s",
                      folds=[F1], weights=WEIGHTS, train_fn=fn)
    for key, spec in (("train.seed", {"choices": [1, 2]}), ("data.eval_dh", {"choices": [[[1, 1]], [[1, 3]]]}),
                      ("label.max_span_factor", {"type": "float", "low": 1.0, "high": 3.0}),
                      ("data.row_stride", {"type": "int", "low": 1, "high": 4}),
                      ("feature.vol_halflife_bars", {"type": "float", "low": 5.0, "high": 40.0})):
        with pytest.raises(hpo.HPOError, match="not searchable"):
            run(make_cfg(stores["A"], {key: spec}))
    with pytest.raises(hpo.HPOError, match="log scale needs low > 0"):
        run(make_cfg(stores["A"], {"net.dropout": {"type": "float", "low": 0.0, "high": 0.5, "log": True}}))
    with pytest.raises(hpo.HPOError, match="outside hpo.space"):
        run(make_cfg(stores["A"]), enqueue=[{"train.lr": 1.0}])
    with pytest.raises(hpo.HPOError, match="nothing to search"):
        run(make_cfg(stores["A"], {}))
    with pytest.raises(hpo.HPOError, match="base config is invalid for fold F1"):
        run(make_cfg(stores["A"]), folds=[FoldSplit("F1", T0, "2015-08-01T00:00:00+00:00", "2015-05-01T00:00:00+00:00",
                                                    "2015-07-01T00:00:00+00:00")])
    assert not calls and not (tmp_path / "s").exists()                   # refused before anything was created


def test_list_valued_choices_and_integer_ranges_reach_the_config(stores, tmp_path):
    space = {"net.summary_scales": {"choices": [[1, 4], [1, 4, 16]]}, "net.k_attend": {"type": "int", "low": 2, "high": 4},
             "train.weight_decay": {"type": "float", "low": 0.0, "high": 0.1}}
    seen = []
    fn, _ = fake_train(lambda c: seen.append((c["net"]["summary_scales"], c["net"]["k_attend"], c["train"]["weight_decay"])) or 0.5)
    out = tmp_path / "study"
    study(make_cfg(stores["A"], space), out, folds=[F1], n_trials=4, train_fn=fn,
          enqueue=[{"net.summary_scales": [1, 4, 16], "net.k_attend": 3}])
    assert seen[0][:2] == ([1, 4, 16], 3)
    for scales, k, wd in seen:
        assert scales in ([1, 4], [1, 4, 16]) and isinstance(k, int) and 2 <= k <= 4 and 0.0 <= wd <= 0.1
    assert json.loads(by_trial(out)[0]["overrides"])["net.summary_scales"] == [1, 4, 16]


# ------------------------------------------------------------------------------------------------ command line
def _load_cli():
    spec = importlib.util.spec_from_file_location("_rmf_script_hpo_test", Path(__file__).resolve().parents[1] / "scripts" / "hpo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_runs_a_study_and_continues_it(stores, tmp_path):
    cli = _load_cli()
    folds = tmp_path / "folds.json"
    folds.write_text(json.dumps({"folds": {
        "F1": {"train_start": T0, "selection_start": F1.validation_start, "selection_end": F1.validation_end,
               "evaluation_start": F1.validation_end, "evaluation_end": "2015-09-01T00:00:00+00:00"},
        "FS": {"train_start": T0, "selection_start": F2.validation_start, "selection_end": F2.validation_end,
               "evaluation_start": F2.validation_end, "evaluation_end": "2015-10-01T00:00:00+00:00"}}}))
    weights = tmp_path / "weights.json"
    weights.write_text(json.dumps({"version": "protocol_weights_v1", "weights": [
        {"panel": PANEL, "d": 1, "h": 1, "w": 1.0}, {"panel": PANEL, "d": 1, "h": 3, "w": 1.0}]}))
    space = tmp_path / "space.json"
    space.write_text(json.dumps(SPACE))
    out, log = tmp_path / "study", tmp_path / "trials.jsonl"
    base = cli.fold_split(cli.load_folds([str(folds)])["F1"])
    assert base == F1
    sets = ["data.lookback=16", "data.context_lookback=16", "data.pair_window=32", "data.min_observed=8", "data.horizon_max=5",
            "data.eval_dh=[[1,1],[1,3],[0,1]]", "data.batch=16", "data.horizons_per_step=2", "net.d_model=16", "net.heads=2",
            "net.layers=1", "net.r_latent=4", "net.k_attend=3", "net.mixture_k=3", "train.max_epochs=1", "train.warmup_steps=5",
            "train.deterministic=true", "label.span_slack_seconds=0"]
    args = ["--store", str(stores["A"]), "--panel", PANEL, "--bar-seconds", "86400", "--folds", str(folds), "--fold", "F1",
            "--seeds", "11", "--space", str(space), "--study-dir", str(out), "--device", "cpu", "--weights", str(weights),
            "--trials", str(log)] + [x for s in sets for x in ("--set", s)]
    assert cli.main(args + ["--n-trials", "1"]) == 0
    assert cli.main(args + ["--n-trials", "2", "--skip-existing"]) == 0
    rows = by_trial(out)
    assert sorted(rows) == [0, 1] and all(r["state"] == "complete" and r["cell_keys"] == ["F1/s11"] for r in rows.values())
    # same settings through the library give the same first trial
    study(make_cfg(stores["A"]), tmp_path / "lib", folds=[F1], n_trials=1)
    want = by_trial(tmp_path / "lib")
    assert rows[0]["overrides"] == want[0]["overrides"] and rows[0]["cell_scores"] == want[0]["cell_scores"]
    with pytest.raises(SystemExit):                                     # --device is required: no default, no fallback
        cli.main([a for a in args if a not in ("--device", "cpu")])
    with pytest.raises(SystemExit):                                     # panel: either explicit or a grid preset, not both
        cli.main(args + ["--panel-set", "pilot_daily", "--system", "B-rel"])
    with pytest.raises(hpo.HPOError, match="sealed"):                   # a sealed fold of the manifest is refused
        cli.main([("FS" if a == "F1" else a) for a in args] + ["--study-dir", str(tmp_path / "sealed")])
    assert not (tmp_path / "sealed").exists()


def test_cli_grid_preset_builds_the_same_cell_config_as_the_grid(stores, tmp_path):
    cli = _load_cli()
    grid = cli._load_grid()
    preset = grid.PILOTS["pilot_daily"]
    folds = tmp_path / "folds.json"
    folds.write_text(json.dumps({"folds": {"F1": {
        "train_start": T0, "selection_start": F1.validation_start, "selection_end": F1.validation_end,
        "evaluation_start": F1.validation_end, "evaluation_end": "2015-09-01T00:00:00+00:00"}}}))
    weights = tmp_path / "weights.json"
    weights.write_text(json.dumps({"version": "protocol_weights_v1", "weights": [
        {"panel": preset["panel"], "d": 1, "h": 1, "w": 1.0}, {"panel": preset["panel"], "d": 1, "h": 5, "w": 1.0}]}))
    space = tmp_path / "space.json"
    space.write_text(json.dumps({"net.dropout": {"choices": [0.2]}}))
    streams = sorted(Store.load(stores["A"]).streams)[:2]
    universe = tmp_path / "universe.json"
    universe.write_text(json.dumps({"streams": streams}))
    sets = ["data.lookback=16", "data.context_lookback=16", "data.pair_window=32", "data.min_observed=8", "data.batch=16",
            "net.d_model=16", "net.heads=2", "net.layers=1", "net.r_latent=4", "net.k_attend=3", "net.mixture_k=3",
            "train.max_epochs=1", "train.warmup_steps=5", "train.deterministic=true", "data.horizon_max=5",
            "data.eval_dh=[[1,1],[1,5],[0,1]]"]
    out = tmp_path / "study"
    args = ["--store", str(stores["A"]), "--panel-set", "pilot_daily", "--system", "B-rel", "--universe", str(universe),
            "--folds", str(folds), "--fold", "F1", "--seeds", "23", "--space", str(space), "--study-dir", str(out),
            "--device", "cpu", "--weights", str(weights), "--trials", str(tmp_path / "trials.jsonl"), "--n-trials", "1"]
    assert cli.main(args + [x for s in sets for x in ("--set", s)]) == 0
    row = by_trial(out)[0]
    assert row["state"] == "complete" and row["cell_keys"] == ["F1/s23"]
    tj = json.loads((out / "trial_0" / "F1" / "s23" / "training.json").read_text(encoding="utf-8"))
    want = grid.build_config(store_dir=stores["A"], panel_name=preset["panel"], bar_seconds=preset["bar_seconds"],
                             universe=grid.load_universe(str(universe), preset["panel"]), f=cli.load_folds([str(folds)])["F1"],
                             overrides=preset["overrides"], extra_sets=sets + ["net.dropout=0.2"], device="cpu", seed=23,
                             family="B", mode="relational", system="B-rel")
    assert tj["config"] == want and tj["config_hash"] == config_hash(want)       # a study cell IS the grid's cell config
    assert tj["config"]["panels"][0]["target_streams"] == streams and tj["meta"]["system"] == "B-rel"


def test_pruner_counts_selected_intra_epoch_checkpoint_in_live_and_reused_cells(stores, tmp_path):
    cfg = make_cfg(stores["A"], epochs=1)
    baseline, _ = fake_train(lambda cfg: 0.8)
    def train(cfg, out_dir, **kw):
        hook = kw["hooks"]["epoch_end"]
        def epoch_end(epoch, entry):
            entry.update(best_from_probe=True, best_probe_score=0.4)
            hook(epoch, entry)
        return baseline(cfg, out_dir, **{**kw, "hooks": {"epoch_end": epoch_end}})

    out = tmp_path / "probe"
    study(cfg, out, n_trials=1, train_fn=train)
    t, = stored_trials(out)
    # The second fold combines its live score with the first fold's restored history.
    assert list(t.intermediate_values.values()) == pytest.approx([0.4, 0.4])


def test_searching_brier_weight_removes_the_trial_specific_penalty_from_pruning(stores, tmp_path):
    cfg = make_cfg(stores["A"], space={"train.selection_brier_weight": {"choices": [0.0, 0.2]}})
    baseline, _ = fake_train(lambda cfg: 0.8)
    def train(cfg, out_dir, **kw):
        hook = kw["hooks"]["epoch_end"]
        def epoch_end(epoch, entry):
            if cfg["train"]["selection_brier_weight"]:
                entry.update(selection_score=0.85, best_probe_score=0.84, selection_scrps=0.8, best_probe_scrps=0.79)
            else:
                entry.update(selection_score=0.8, best_probe_score=0.79)
            hook(epoch, entry)
        return baseline(cfg, out_dir, **{**kw, "hooks": {"epoch_end": epoch_end}})
    out = tmp_path / "directions"
    study(cfg, out, n_trials=2, train_fn=train, enqueue=[{"train.selection_brier_weight": w} for w in (0.0, 0.2)])
    for trial in stored_trials(out):
        assert list(trial.intermediate_values.values()) == pytest.approx([0.79, 0.79])


def test_strict_grid_hpo_binds_before_study_identity_and_resumes(stores, tmp_path):
    cfg = make_cfg(stores["A"])
    cfg["hpo"]["objective_weights"] = cfg["calibration"]["weights_version"] = "equal_all_supported_dh"
    dest = tmp_path / "strict"
    study(cfg, dest, weights=None, folds=[F1], n_trials=1)
    first = board(dest)
    assert len(first) == 1 and first[0]["state"] == "complete"
    study(cfg, dest, weights=None, folds=[F1], n_trials=1, resume=True)
    assert board(dest) == first


def test_strict_grid_dense_hpo_cannot_drop_a_missing_horizon():
    from rmf.calibration import EqualAllWeights

    w = EqualAllWeights().bind(PANEL, [(0, 1), (1, 3)])
    rows = dict(w=np.ones((2, 1)), mu=np.zeros((2, 1)), sigma=np.ones((2, 1)),
                z=np.array([.1, -.2]), d=np.array([0, 0]), h=np.array([1, 1]), asof=np.array([1, 2]))
    assert hpo.dense_table(rows, w, PANEL) is None
    rows.update(d=np.array([0, 1]), h=np.array([1, 3]))
    assert hpo.dense_table(rows, w, PANEL)["rows"] == 2


def test_named_weights_reuse_same_rule_object_on_hpo_resume(stores, tmp_path):
    cfg = make_cfg(stores["A"])
    version = "equal_eval_dh_d0h1"
    cfg["hpo"]["objective_weights"] = cfg["calibration"]["weights_version"] = version
    dest = tmp_path / "reused"
    weights = ProtocolWeights.load(version)
    study(cfg, dest, weights=weights, folds=[F1], n_trials=1)
    study(cfg, dest, weights=weights, folds=[F1], n_trials=1, resume=True)
    assert not weights.table
    assert len(board(dest)) == 1 and board(dest)[0]["state"] == "complete"
