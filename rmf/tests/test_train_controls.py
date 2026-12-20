"""Training controls (``rmf/controls.py``): progress events, step checkpoints and
exact resume, cooperative cancel, deterministic CPU artifacts, typed device refusals -- on every fit path.

CPU; a small synthetic hourly store (six streams of one market); the LATVORA-1-SELF / -REL release profiles
(``profiles.profile_config``, ``external=True``) with a two-epoch budget.  The reference of every equality is the SAME
training run once without controls; "equal" means: model id, every artifact tensor byte for byte, the per-epoch history
(wall time aside), the selection block and the calibration record.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch

from rmf import adapt, hpo
from rmf import controls as CTL
from rmf import latvora as L
from rmf import profiles as P
from rmf import relational, trainer
from rmf import update as U
from rmf.artifact import load_artifact
from rmf.device import DeviceError
from rmf.hpo import FoldSplit
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars

BAR = 3600.0
PANEL = "P-CTL"
N_STREAMS, N_BARS = 6, 1300                       # 2015-01-01 .. 2015-02-24, hourly
SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-02-01T00:00:00+00:00",
         "validation_start": "2015-02-01T00:00:00+00:00", "validation_end": "2015-02-12T00:00:00+00:00"}
NEW = ("2015-02-12T00:00:00+00:00", "2015-02-24T00:00:00+00:00")
EXTRA = {"train.max_epochs": 2, "train.warmup_steps": 5, "train.deterministic": True, "data.batch": 256,
         "train.rel_min_group_rows": 300, "net.rel_min_peers": 3}
PINNED = "2026-11-13T00:00:00+00:00"
SRC = str(Path(trainer.__file__).resolve().parents[1])


def _store() -> Store:
    bars, inst = make_synthetic_bars("leadlag", N_STREAMS, N_BARS, BAR, 5)
    return Store.build(bars, MetaTable.from_dict(inst), name="ctl")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("train_controls")
    store = _store()
    store.save(root / "store")
    panels = [{"name": PANEL, "path": str(root / "store"), "bar_seconds": BAR}]
    cfg = P.profile_config("SELF", BAR, panels=panels, split=SPLIT, device="cpu", external=True, extra=EXTRA)
    wts, _ = L.protocol_weights(cfg)
    ref = trainer.train(copy.deepcopy(cfg), root / "ref", device="cpu", weights=wts, store=store)
    return {"root": root, "store": store, "panels": panels, "cfg": cfg, "wts": wts, "ref": ref, "ref_dir": root / "ref"}


def _run(world, out, **kw):
    return trainer.train(copy.deepcopy(world["cfg"]), out, device="cpu", weights=world["wts"], store=world["store"], **kw)


def _strip(hist):
    return [{k: v for k, v in e.items() if k != "wall_s"} for e in hist]


def _same_as_ref(world, rep, out) -> None:
    a, b = load_artifact(world["ref_dir"] / "model.rmf"), load_artifact(Path(out) / "model.rmf")
    assert a.model_id == b.model_id == rep["model_id"] == world["ref"]["model_id"]
    assert set(a.tensors) == set(b.tensors) and all(a.tensors[k].tobytes() == b.tensors[k].tobytes() for k in a.tensors)
    assert _strip(rep["history"]) == _strip(world["ref"]["history"])
    assert rep["selection"] == world["ref"]["selection"] and a.calibration == b.calibration
    assert rep["config_hash"] == world["ref"]["config_hash"] and rep["best_epoch"] == world["ref"]["best_epoch"]


def _nothing_final(out: Path) -> None:
    assert not (out / "model.rmf").exists() and not (out / "training.json").exists()
    assert not list(out.glob("*.tmp")) and not list(out.glob("model.rmf.*"))


class Stopper:
    """``should_stop`` that answers True at the ``n``-th poll after the event phase ``after`` was emitted (``after=None``:
    the ``n``-th poll of the call); records every event."""

    def __init__(self, n: int = 1, after: str | None = None, raise_in: str | None = None):
        self.n, self.after, self.raise_in = n, after, raise_in
        self.armed, self.polls, self.events = after is None, 0, []

    def progress(self, ev):
        self.events.append(ev)
        if self.raise_in is not None and ev["phase"] == self.raise_in and ev.get("step") == self.n:
            raise ZeroDivisionError("the caller's callback failed")
        if self.after is not None and ev["phase"] == self.after:
            self.armed = True

    def stop(self):
        if not self.armed:
            return False
        self.polls += 1
        return self.polls >= self.n

    def controls(self, **kw) -> CTL.TrainControls:
        return CTL.TrainControls(on_progress=self.progress, should_stop=None if self.raise_in else self.stop, **kw)


# ================================================================================================ the object
def test_the_controls_object_is_typed_and_a_call_without_it_is_unchanged():
    with pytest.raises(TypeError):
        CTL.TrainControls(on_progress=1)
    for bad in (dict(checkpoint_every_steps=-1), dict(checkpoint_every_steps=True), dict(progress_every_steps=0),
                dict(created_at="2026-11-13"), dict(created_at="not a time")):
        with pytest.raises(ValueError):
            CTL.TrainControls(**bad)
    with pytest.raises(TypeError):
        with CTL.session({"on_progress": print}):
            pass
    assert CTL.active() is None and CTL.checkpoint_every(5) == 5 and CTL.created_at() is None
    CTL.poll("prepare")                                          # no controls: no-ops
    CTL.emit("prepare")
    c = CTL.TrainControls(checkpoint_every_steps=3, created_at=PINNED)
    with CTL.session(c) as s1:
        with CTL.session(None) as s2, CTL.session(c) as s3:      # a nested call shares the outer session
            assert s1 is s2 is s3 and CTL.checkpoint_every(0) == 3 and CTL.created_at() == PINNED
        with CTL.session(CTL.TrainControls()) as s4:
            assert s4 is not s1 and CTL.checkpoint_every(7) == 7
    assert CTL.active() is None
    for cls, code in ((CTL.TrainingCancelled, "LATVORA_CANCELLED"), (CTL.ControlCallbackError, "LATVORA_CONTROL_CALLBACK_FAILED")):
        assert issubclass(cls, CTL.TrainingStopped) and not issubclass(cls, trainer.TrainingError) and cls.code == code


def test_events_are_versioned_and_the_checkpoint_cadence_does_not_move_the_model(world, tmp_path):
    st = Stopper(n=10 ** 9)
    rep = _run(world, tmp_path / "ev", controls=st.controls(checkpoint_every_steps=7))
    _same_as_ref(world, rep, tmp_path / "ev")                    # cadence and callbacks: the same training, the same id
    ev = st.events
    assert all(set(e) == set(CTL.EVENT_KEYS) and e["schema"] == CTL.PROGRESS_SCHEMA and e["phase"] in CTL.PHASES
               for e in ev)
    phases = [e["phase"] for e in ev if e["phase"] != "train_step"]
    assert phases == ["prepare", "fit_start", "selection", "epoch_end", "selection", "epoch_end", "calibration", "finalize"]
    steps = [e for e in ev if e["phase"] == "train_step"]
    per = rep["history"][0]["steps"]
    for event in steps[:min(per, trainer.LOSS_WINDOW_STEPS)]:
        assert event["train_loss_recent"] == pytest.approx(event["train_loss"], abs=1e-12)
    assert [e["step"] for e in steps] == list(range(1, 2 * per + 1)) and all(e["steps_per_epoch"] == per for e in steps)
    assert [e["step"] for e in steps if e["checkpoint_written"]] == [s for s in range(7, 2 * per + 1, 7)
                                                                     if s % per != 0]
    ends = [e for e in ev if e["phase"] == "epoch_end"]
    assert [e["selection_score"] for e in ends] == [h["selection_score"] for h in rep["history"]]
    assert all(e["checkpoint_written"] and Path(e["checkpoint"]).name == "last.pt" for e in ends)
    assert all(e["elapsed_s"] >= 0 for e in ev) and ev[-1]["best_score"] == min(h["selection_score"] for h in rep["history"])
    assert (tmp_path / "ev" / trainer.LAST_PREV_FILE).exists()  # step checkpoints keep two generations
    # progress_every_steps thins the step events only
    st2 = Stopper(n=10 ** 9)
    _run(world, tmp_path / "ev5", controls=st2.controls(progress_every_steps=5))
    assert [e["step"] for e in st2.events if e["phase"] == "train_step"] == list(range(5, 2 * per + 1, 5))


# ================================================================================================ cancel + resume
CANCEL_POINTS = [
    ("inside_epoch_1", dict(n=11, after="fit_start"), 7),            # between two step checkpoints
    ("on_a_step_checkpoint", dict(n=15, after="fit_start"), 7),       # the position IS the last step checkpoint
    ("selection_raw_pass", dict(n=1, after="selection"), 0),          # epoch 1's selection pass, raw weights
    ("selection_ema_pass", dict(n=3, after="selection"), 0),          # ... the averaged-weights pass (weights swapped in)
    ("inside_epoch_2", dict(n=3, after="epoch_end"), 0),
    ("calibration", dict(n=1, after="calibration"), 0),               # after the fit, before anything final
]


@pytest.mark.parametrize("name,stop,cadence", CANCEL_POINTS, ids=[c[0] for c in CANCEL_POINTS])
def test_a_cancel_leaves_a_resumable_checkpoint_and_no_artifact_and_resume_is_bit_equal(world, tmp_path, name, stop,
                                                                                        cadence):
    out = tmp_path / name
    st = Stopper(**stop)
    with pytest.raises(CTL.TrainingCancelled) as e:
        _run(world, out, controls=st.controls(checkpoint_every_steps=cadence))
    exc = e.value
    _nothing_final(out)
    assert exc.resumable and Path(exc.checkpoint) == out / "last.pt" and exc.out_dir == str(out)
    assert exc.last_event == st.events[-1] and exc.code == "LATVORA_CANCELLED" and json.dumps(exc.to_dict())
    ck = torch.load(out / "last.pt", weights_only=True)
    assert trainer.checkpoint_problem(ck) is None
    if name == "calibration":
        assert ck["state"]["finished"] is True and "mid" not in ck["state"]
    else:
        assert ck["state"]["mid"]["step_in_epoch"] >= 0
    res = _run(world, out, resume=True)                          # no controls: the plain resume
    _same_as_ref(world, res, out)


def test_a_cancel_before_the_first_checkpoint_leaves_the_directory_empty(world, tmp_path):
    out = tmp_path / "early"
    st = Stopper(n=1)                                            # the very first poll (data preparation)
    with pytest.raises(CTL.TrainingCancelled) as e:
        _run(world, out, controls=st.controls())
    assert e.value.resumable is False and e.value.checkpoint is None and e.value.phase == "prepare"
    assert out.is_dir() and not any(out.iterdir())
    _same_as_ref(world, _run(world, out), out)                   # the same call from scratch is the uninterrupted run


def test_a_failing_callback_stops_through_the_same_path_and_carries_its_cause(world, tmp_path):
    out = tmp_path / "cb"
    st = Stopper(n=5, raise_in="train_step")
    with pytest.raises(CTL.ControlCallbackError) as e:
        _run(world, out, controls=st.controls())
    exc = e.value
    assert exc.callback == "on_progress" and isinstance(exc.cause, ZeroDivisionError) and exc.__cause__ is exc.cause
    assert exc.resumable and exc.last_event["step"] == 5 and exc.code == "LATVORA_CONTROL_CALLBACK_FAILED"
    _nothing_final(out)
    assert torch.load(out / "last.pt", weights_only=True)["state"]["step"] == 5
    _same_as_ref(world, _run(world, out, resume=True), out)
    # should_stop raising: the same error type, the other callback named
    out2 = tmp_path / "cb2"

    def boom():
        raise KeyError("x")
    with pytest.raises(CTL.ControlCallbackError) as e2:
        _run(world, out2, controls=CTL.TrainControls(should_stop=boom))
    assert e2.value.callback == "should_stop" and isinstance(e2.value.cause, KeyError) and not e2.value.resumable


def test_truncated_and_foreign_checkpoints_are_refused_before_anything_is_loaded(world, tmp_path):
    out = tmp_path / "torn"
    with pytest.raises(CTL.TrainingCancelled):
        _run(world, out, controls=Stopper(n=4, after="fit_start").controls())
    assert not (out / trainer.LAST_PREV_FILE).exists()
    good = (out / "last.pt").read_bytes()
    (out / "last.pt").write_bytes(good[: len(good) // 2])                # truncated, no previous generation
    with pytest.raises(trainer.CheckpointError, match="no readable checkpoint"):
        _run(world, out, resume=True)
    _nothing_final(out)
    torch.save({"weights": torch.zeros(3)}, out / "last.pt")             # a torch file that is no trainer checkpoint
    with pytest.raises(trainer.CheckpointError, match="not a trainer checkpoint"):
        _run(world, out, resume=True)
    # a checkpoint of another run (another seed: another config hash)
    other = tmp_path / "other"
    cfg2 = copy.deepcopy(world["cfg"])
    cfg2["train"]["seed"] = 12
    with pytest.raises(CTL.TrainingCancelled):
        trainer.train(cfg2, other, device="cpu", weights=world["wts"], store=world["store"],
                      controls=Stopper(n=4, after="fit_start").controls())
    (out / "last.pt").write_bytes((other / "last.pt").read_bytes())
    with pytest.raises(trainer.CheckpointError, match="config hash mismatch"):
        _run(world, out, resume=True)
    _nothing_final(out)
    (out / "last.pt").write_bytes(good)                                  # the run's own checkpoint resumes exactly
    _same_as_ref(world, _run(world, out, resume=True), out)


# ================================================================================================ determinism
SCRIPT = textwrap.dedent("""
    import copy, json, sys
    import torch
    torch.set_num_threads(int(sys.argv[3]))
    sys.path.insert(0, sys.argv[1])
    sys.path.insert(0, sys.argv[2])
    from rmf import trainer, controls as CTL, latvora as L, profiles as P
    import test_train_controls as T
    trainer._CODE_IDENTITY = json.loads(sys.argv[5])
    st = T._store()
    panels = [{"name": T.PANEL, "path": "unused", "bar_seconds": T.BAR}]
    cfg = P.profile_config("SELF", T.BAR, panels=panels, split=T.SPLIT, device="cpu", external=True, extra=T.EXTRA)
    wts, _ = L.protocol_weights(cfg)
    trainer.train(cfg, sys.argv[4], device="cpu", weights=wts, store=st, controls=CTL.TrainControls(created_at=T.PINNED))
""")


def test_deterministic_cpu_gives_the_same_artifact_bytes_in_one_process_and_across_processes(world, tmp_path, monkeypatch):
    ident = {"git_commit": "pinned-for-the-test", "git_dirty": False, "git_diff_sha256": "0" * 16}
    monkeypatch.setattr(trainer, "_CODE_IDENTITY", dict(ident))
    pin = CTL.TrainControls(created_at=PINNED)
    panels = [{"name": PANEL, "path": "unused", "bar_seconds": BAR}]
    cfg = P.profile_config("SELF", BAR, panels=panels, split=SPLIT, device="cpu", external=True, extra=EXTRA)
    wts, _ = L.protocol_weights(cfg)
    a = trainer.train(copy.deepcopy(cfg), tmp_path / "a", device="cpu", weights=wts, store=world["store"], controls=pin)
    b = trainer.train(copy.deepcopy(cfg), tmp_path / "b", device="cpu", weights=wts, store=_store(), controls=pin)
    c = trainer.train(copy.deepcopy(cfg), tmp_path / "c", device="cpu", weights=wts, store=world["store"])
    bytes_a = (tmp_path / "a" / "model.rmf").read_bytes()
    assert bytes_a == (tmp_path / "b" / "model.rmf").read_bytes() and a["model_id"] == b["model_id"] == c["model_id"]
    # without the pinned time the files differ in the header's created_at only (the model id is the same)
    assert bytes_a != (tmp_path / "c" / "model.rmf").read_bytes()
    assert load_artifact(tmp_path / "a" / "model.rmf").created_at == PINNED
    # two other processes, with 7 and 3 intra-op threads requested before the training (train.deterministic sets one)
    tests = str(Path(__file__).resolve().parent)
    script = tmp_path / "proc.py"
    script.write_text(SCRIPT, encoding="utf-8")
    for threads in (7, 3):
        out = tmp_path / f"proc{threads}"
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        r = subprocess.run([sys.executable, str(script), SRC, tests, str(threads), str(out), json.dumps(ident)],
                           capture_output=True, text=True, timeout=600, env=env)
        assert r.returncode == 0, r.stderr[-3000:]
        assert (out / "model.rmf").read_bytes() == bytes_a, threads


# ================================================================================================ other fit paths
def test_stage_c_cancel_leaves_nothing_and_the_facade_resumes_rel_to_the_uninterrupted_result(world, tmp_path):
    kw = dict(panels=world["panels"], split=SPLIT, device="cpu", extra=EXTRA, external=True, store=world["store"],
              preset="core")
    full = L.train("REL", BAR, out_dir=tmp_path / "full", **kw)
    for phase in ("relational_cache", "relational_fit", "relational_gate", "relational_selection"):
        out = tmp_path / phase
        st = Stopper(n=1, after=phase)
        with pytest.raises(CTL.TrainingCancelled) as e:
            L.train("REL", BAR, out_dir=out, controls=st.controls(), **kw)
        assert e.value.resumable and e.value.out_dir == str(out) and e.value.phase == phase
        assert (out / "self" / "model.rmf").is_file() and not any((out / "rel").iterdir())
        done = L.resume(out, "cpu", store=world["store"])
        assert done["model_id"] == full["model_id"] and done["base_model_id"] == full["base_model_id"]
        a, b = load_artifact(full["artifact"]), load_artifact(done["artifact"])
        assert all(a.tensors[k].tobytes() == b.tensors[k].tobytes() for k in a.tensors)
    # the stage alone: a stopped call leaves its directory empty and is not resumable (it is deterministic: call again)
    out = tmp_path / "alone"
    with pytest.raises(CTL.TrainingCancelled) as e:
        relational.train_relational(full["artifacts"]["self"], json.loads((tmp_path / "full" / "rel" / "config.json")
                                    .read_text(encoding="utf-8")), out, device="cpu", store=world["store"],
                                    weights=L.protocol_weights(world["cfg"])[0],
                                    controls=Stopper(n=2, after="relational_fit").controls())
    assert e.value.resumable is False and e.value.checkpoint is None and not any(out.iterdir())


def test_update_and_fine_tune_cancel_and_resume_to_the_uninterrupted_child(world, tmp_path):
    parent = world["ref_dir"] / "model.rmf"
    ukw = dict(device="cpu", new_start=NEW[0], new_end=NEW[1], old_eval_start=SPLIT["validation_start"],
               old_eval_end=SPLIT["validation_end"], extra={"update.epochs": 2}, store=world["store"])
    u_full = L.update(parent, out_dir=tmp_path / "u_full", **ukw)
    for name, stop in (("u_steps", dict(n=4, after="fit_start")), ("u_scoring", dict(n=1, after="update_scoring"))):
        out = tmp_path / name
        with pytest.raises(CTL.TrainingCancelled) as e:
            L.update(parent, out_dir=out, controls=Stopper(**stop).controls(), **ukw)
        assert not (out / U.REPORT_FILE).exists() and not (out / "model.rmf").exists()
        if e.value.resumable:
            done = L.update(parent, out_dir=out, resume=True, **ukw)
        else:                                                    # the update had not begun its training: from scratch
            assert not out.exists() or not any(out.iterdir())
            done = L.update(parent, out_dir=out, **ukw)
        assert done["outcome"] == u_full["outcome"] and done["child_model_id"] == u_full["child_model_id"]
    fkw = dict(device="cpu", what_is_new="controls test", extra={"update.epochs": 2}, store=world["store"])
    f_full = L.fine_tune(parent, out_dir=tmp_path / "f_full", **fkw)
    out = tmp_path / "f_steps"
    with pytest.raises(CTL.TrainingCancelled) as e:
        L.fine_tune(parent, out_dir=out, controls=Stopper(n=6, after="fit_start").controls(), **fkw)
    assert e.value.resumable and not (out / adapt.REPORT_FILE).exists()
    done = L.fine_tune(parent, out_dir=out, resume=True, **fkw)
    assert done["outcome"] == f_full["outcome"] and done["child_model_id"] == f_full["child_model_id"]


def test_an_hpo_trial_cancel_is_no_failure_and_the_study_resumes_to_the_same_value(world, tmp_path):
    cfg = copy.deepcopy(world["cfg"])
    cfg.pop("split")
    cfg["hpo"]["space"] = {"train.lr": {"choices": [0.003]}}
    fold = FoldSplit("F1", *(SPLIT[k] for k in ("train_start", "train_end", "validation_start", "validation_end")))
    kw = dict(device="cpu", folds=[fold], seeds=[11], weights=world["wts"], objective=hpo.OBJECTIVE_DENSE, n_trials=1)
    hpo.run_study(cfg, out_dir=tmp_path / "full", **kw)
    want = json.loads((tmp_path / "full" / "trial_0" / "trial.json").read_text(encoding="utf-8"))
    out = tmp_path / "cut"
    st = Stopper(n=7, after="fit_start")
    with pytest.raises(CTL.TrainingCancelled):
        hpo.run_study(cfg, out_dir=out, controls=st.controls(), **kw)
    assert [e["trial"] for e in st.events if e["phase"] == "hpo_trial"] == [0]
    assert not (out / "trial_0" / "trial.json").exists()          # not recorded as a failed trial
    hpo.run_study(cfg, out_dir=out, resume=True, **kw)
    got = json.loads((out / "trial_0" / "trial.json").read_text(encoding="utf-8"))
    assert got["state"] == want["state"] == "complete" and got["value"] == want["value"]
    assert got["resource_regime"] == "checkpoint_resumed" and got["cells"][0]["model_id"] == want["cells"][0]["model_id"]




# ================================================================================================ code identity
def test_the_git_identity_is_recorded_only_for_this_packages_own_repository(tmp_path):
    import re
    import shutil

    own = trainer.code_identity(refresh=True)
    assert own["git_commit"] is not None and re.fullmatch(r"[0-9a-f]{40}", own["git_commit"])
    # the package installed inside ANOTHER git repository (a consumer's checkout with a site directory in it)
    repo = tmp_path / "consumer"
    site = repo / "venv" / "site"
    shutil.copytree(Path(trainer.__file__).resolve().parent, site / "rmf", ignore=shutil.ignore_patterns("__pycache__"))
    (repo / "README").write_text("consumer", encoding="utf-8")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    for cmd in (["init", "-q"], ["add", "README"], ["commit", "-q", "-m", "c"]):
        subprocess.run(git + cmd, cwd=repo, check=True, capture_output=True)
    code = ("import json, rmf, rmf.trainer as t; i = t.code_identity(); "
            "print(json.dumps({'file': rmf.__file__, **i}))")
    env = {**os.environ, "PYTHONPATH": str(site), "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "-c", code], cwd=repo, capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert Path(got["file"]).resolve().is_relative_to(site.resolve())          # the installed copy was imported ...
    assert got["git_commit"] is None and got["git_dirty"] is None               # ... and records no foreign commit


def test_installed_and_checkout_paths_and_the_checked_checkpoint_reader(tmp_path):
    import shutil

    from rmf import config as C

    repo = Path(trainer.__file__).resolve().parents[3]
    # a source checkout: the repository's own files, and its git identity
    assert trainer._REPO == repo and C.SOURCE_CHECKOUT_ROOT == repo
    assert C.DEFAULTS_PATH == repo / "rmf" / "configs" / "defaults.json"
    assert trainer.DEFAULT_WEIGHTS_PATH == repo / "configs" / "protocol_weights.json"
    # an installed copy (site/rmf, no pyproject next to it) inside a git repository that holds DECOY configs/ files at
    # exactly the places the earlier parents[2] / parents[3] lookups read: the package data and no git identity
    root = tmp_path / "consumer"
    site = root / "site"
    shutil.copytree(Path(trainer.__file__).resolve().parent, site / "rmf", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "configs").mkdir()
    (root / "configs" / "defaults.json").write_text("{}", encoding="utf-8")
    (root / "configs" / "protocol_weights.json").write_text("{}", encoding="utf-8")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    for cmd in (["init", "-q"], ["add", "configs"], ["commit", "-q", "-m", "c"]):
        subprocess.run(git + cmd, cwd=root, check=True, capture_output=True)
    code = ("import json, rmf.config as C, rmf.trainer as t; c = C.load_config(); "
            "print(json.dumps({'defaults': str(C.DEFAULTS_PATH), 'weights': str(t.DEFAULT_WEIGHTS_PATH), "
            "'repo': t._REPO is None and C.SOURCE_CHECKOUT_ROOT is None, 'ident': t.code_identity(), "
            "'lookback': c['data']['lookback']}))")
    env = {**os.environ, "PYTHONPATH": str(site), "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert Path(got["defaults"]) == site / "rmf" / "_data" / "defaults.json" and got["lookback"] == 64
    assert Path(got["weights"]) == site / "rmf" / "_data" / "protocol_weights.json" and got["repo"] is True
    assert got["ident"] == {"git_commit": None, "git_dirty": None, "git_diff_sha256": None}
    # every checkpoint read goes through security.load_checkpoint; a refused file is the typed error
    bad = tmp_path / "best.pt"
    bad.write_bytes(b"not a zip archive")
    with pytest.raises(trainer.CheckpointError, match="refused") as e:
        trainer.read_checkpoint(bad)
    assert e.value.code == "LATVORA_CHECKPOINT_INVALID"
    good = tmp_path / "ok.pt"
    torch.save({"model": {"w": torch.ones(2)}}, good)
    assert torch.equal(trainer.read_checkpoint(good)["model"]["w"], torch.ones(2))


def test_a_child_records_the_running_code_version_and_keeps_the_parents(world, tmp_path):
    import rmf
    from rmf.artifact import save_artifact, v2_fields_of, schema_key_of

    p = load_artifact(world["ref_dir"] / "model.rmf")
    scope = copy.deepcopy(p.scope)
    scope["versions"] = {**scope["versions"], "code": "0.0.1-old", "code_commit": "f" * 40}
    old = tmp_path / "old_parent.rmf"
    mid = save_artifact(old, kind=p.kind, tensors=p.tensors, configs=p.configs, scope=scope, calibration=p.calibration,
                        meta=p.meta, parent_model_id=p.parent_model_id, update_kind=p.update_kind,
                        schema=schema_key_of(p), v2=v2_fields_of(p))
    assert mid == p.model_id                                     # scope.versions is outside the model id
    rel_cfg = P.profile_config("REL", BAR, panels=world["panels"], split=SPLIT, device="cpu", external=True, extra=EXTRA)
    wts = world["wts"]
    a = relational.train_relational(old, rel_cfg, tmp_path / "rel_old", device="cpu", store=world["store"], weights=wts)
    b = relational.train_relational(world["ref_dir"] / "model.rmf", rel_cfg, tmp_path / "rel_new", device="cpu",
                                    store=world["store"], weights=wts)
    ra = load_artifact(tmp_path / "rel_old" / "model.rmf")
    assert a["model_id"] == b["model_id"]                        # the parent's code version never moves the child's id
    v = ra.scope["versions"]
    assert v["code"] == rmf.__version__ and v["parent_code"] == "0.0.1-old" and v["parent_code_commit"] == "f" * 40
    assert v["code_commit"] == trainer.code_identity()["git_commit"] and v["feature"] == p.scope["versions"]["feature"]
    # a fine-tuned / updated child: the running version in scope.versions, the parent's in the lineage record
    ft = L.fine_tune(old, out_dir=tmp_path / "ft", device="cpu", what_is_new="versions", store=world["store"],
                     config=json.loads((world["ref_dir"] / "config.json").read_text(encoding="utf-8")),
                     extra={"update.epochs": 1, "update.lr": 0.01})
    if ft["artifact_path"] is not None:
        c = load_artifact(ft["artifact_path"])
        assert c.scope["versions"]["code"] == rmf.__version__
        assert c.scope["fine_tune"]["parent_versions"]["code"] == "0.0.1-old"


# ================================================================================================ device
def test_an_unavailable_device_is_a_typed_refusal_on_every_fit_path(world, tmp_path, monkeypatch):
    """``directml`` is not installed in this environment and ``cuda`` is made unavailable: every fit path refuses with
    ``DeviceError`` before anything is written; nothing falls back to the CPU."""
    parent = world["ref_dir"] / "model.rmf"
    cfg = world["cfg"]

    def dev_cfg(dev, command=None):
        c = copy.deepcopy(cfg)
        c["device"]["name"] = dev
        return c
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for dev in ("directml", "cuda"):
        out = tmp_path / dev
        calls = {
            "train": lambda: trainer.train(dev_cfg(dev), out / "t", device=dev, store=world["store"], weights=world["wts"]),
            "relational": lambda: relational.train_relational(
                parent, P.profile_config("REL", BAR, panels=world["panels"], split=SPLIT, device=dev, external=True,
                                         extra=EXTRA), out / "r", device=dev, store=world["store"]),
            "update": lambda: U.incremental_update(parent, dev_cfg(dev), out / "u", device=dev, new_start=NEW[0],
                                                   new_end=NEW[1], old_eval_start=SPLIT["validation_start"],
                                                   old_eval_end=SPLIT["validation_end"], store=world["store"]),
            "fine_tune": lambda: adapt.fine_tune(parent, dev_cfg(dev), out / "f", device=dev, what_is_new="x",
                                                 store=world["store"]),
            "init_from_resolution": lambda: adapt.init_from_resolution(parent, dev_cfg(dev), device=dev,
                                                                       store=world["store"]),
            "facade": lambda: L.train("SELF", BAR, panels=world["panels"], split=SPLIT, out_dir=out / "l", device=dev,
                                      extra=EXTRA, external=True, store=world["store"]),
        }
        for name, fn in calls.items():
            with pytest.raises(DeviceError):
                fn()
            assert not list(out.rglob("model.rmf")) and not list(out.rglob("training.json")), name
        hcfg = dev_cfg(dev)
        hcfg.pop("split")
        hcfg["hpo"]["space"] = {"train.lr": {"choices": [0.003]}}
        fold = FoldSplit("F1", *(SPLIT[k] for k in ("train_start", "train_end", "validation_start", "validation_end")))
        with pytest.raises(DeviceError):
            hpo.run_study(hcfg, device=dev, out_dir=out / "h", folds=[fold], seeds=[11], weights=world["wts"],
                          objective=hpo.OBJECTIVE_DENSE, n_trials=1)
        assert not (out / "h").exists()
