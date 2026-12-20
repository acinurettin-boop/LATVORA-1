"""A neural fit needs at least one scored training label per epoch."""
from datetime import datetime, timezone

import numpy as np
import pytest
import torch

from rmf import trainer
from rmf.calibration import ProtocolWeights
from rmf.config import load_config
from rmf.controls import TrainControls, TrainingCancelled
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars


DAY = 86400
DAY_NS = DAY * 10**9
PINNED = "2020-01-01T00:00:00+00:00"
WEIGHTS = ProtocolWeights({("fixture", 0, 1): 1.0})
ERROR = "training epoch 1 has no valid, mature labels scored"


def _iso(ns):
    return datetime.fromtimestamp(ns / 1e9, timezone.utc).isoformat()


@pytest.fixture
def panel(tmp_path):
    bars, metadata = make_synthetic_bars("null", 4, 100, DAY, 7)
    store = Store.build(bars, MetaTable.from_dict(metadata), name="unscored-epoch")
    t0 = metadata["truth"]["t0_ns"]
    cut = t0 + 60 * DAY_NS
    cfg = load_config({
        "schema_version": "rmf-config/v1",
        "data": {"lookback": 16, "context_lookback": 16, "pair_window": 16, "min_observed": 8,
                 "horizon_max": 1, "horizons_per_step": 1, "delays": [0], "eval_dh": [[0, 1]], "batch": 1},
        "net": {"family": "D", "mode": "self", "head_shape": "pooled", "loc_mode": "structured",
                "head_scale": "unit", "mixture_k": 2},
        "train": {"max_epochs": 1, "patience": 2, "warmup_steps": 0, "seed": 11,
                  "deterministic": True, "selection_stride": 2, "w_rank": 0.0},
        "device": {"name": "cpu"}, "label": {"span_slack_seconds": 0.0}, "calibration": {"method": "none"},
        "panels": [{"name": "fixture", "path": str(tmp_path / "unused-store-path"), "bar_seconds": DAY}],
        "split": {"train_start": _iso(t0 + 30 * DAY_NS), "train_end": _iso(cut),
                  "validation_start": _iso(cut), "validation_end": _iso(t0 + 90 * DAY_NS)},
    }, command="train")
    # Four attempted batches trigger prefetch. Every h=1 label exits exactly
    # at the training cut and so is purged, although each anchor is in range.
    items = [(sid, 58, cut - DAY_NS) for sid in sorted(store.streams)]
    return store, cfg, items


def _train(panel, out, *, resume=False, controls=None):
    store, cfg, items = panel
    return trainer.train(cfg, out, device="cpu", weights=WEIGHTS, store=store,
                         train_items=None if resume else items, resume=resume, controls=controls)


def _assert_no_final_files(out, events):
    assert not (out / "model.rmf").exists()
    assert not (out / "training.json").exists()
    assert not any(e["phase"] in {"selection", "epoch_end", "calibration", "finalize"} for e in events)


@pytest.mark.parametrize("stage_a_epochs", [0, 1])
@pytest.mark.filterwarnings("ignore:Detected call of .lr_scheduler.step\\(\\). before .optimizer.step")
def test_epoch_without_mature_labels_refuses_before_selection(panel, tmp_path, stage_a_epochs):
    panel[1]["train"]["stage_a_epochs"] = stage_a_epochs
    out = tmp_path / "no-labels"
    events = []
    with pytest.raises(trainer.TrainingError, match=ERROR) as error:
        _train(panel, out, controls=TrainControls(on_progress=events.append))
    assert error.value.code == "LATVORA_TRAINING_EMPTY_FOLD"
    assert sum(e["phase"] == "train_step" for e in events) == 4
    _assert_no_final_files(out, events)


@pytest.mark.parametrize("accum,sam", [(1, 0.0), (4, 0.0), (4, 0.05)])
@pytest.mark.parametrize("first_batch_valid", [False, True])
@pytest.mark.filterwarnings("ignore:Detected call of .lr_scheduler.step\\(\\). before .optimizer.step")
def test_resumed_epoch_counts_labels_scored_before_checkpoint(panel, tmp_path, first_batch_valid, accum, sam):
    _, cfg, items = panel
    cfg["train"].update(accum_steps=accum, sam_rho=sam)
    if first_batch_valid:
        seed = cfg["train"]["seed"]
        first = np.random.default_rng(seed).permutation(len(items))[0]
        sid, k, asof = items[first]
        items[first] = (sid, k - 1, asof - DAY_NS)  # one h=1 label strictly before the cut
    out = tmp_path / "resumed"
    interrupted_events = []
    stop_at_one = TrainControls(
        on_progress=interrupted_events.append,
        should_stop=lambda: bool(interrupted_events and interrupted_events[-1]["phase"] == "train_step"),
        created_at=PINNED,
    )
    with pytest.raises(TrainingCancelled) as cancelled:
        _train(panel, out, controls=stop_at_one)
    assert cancelled.value.resumable
    checkpoint = trainer.read_checkpoint(out / "last.pt", map_location="cpu")
    mid = checkpoint["state"]["mid"]
    assert mid["step_in_epoch"] == 1 and mid["n_rows"] == int(first_batch_valid)
    rest_events = []
    controls = TrainControls(on_progress=rest_events.append, created_at=PINNED)
    if not first_batch_valid:
        with pytest.raises(trainer.TrainingError, match=ERROR):
            _train(panel, out, resume=True, controls=controls)
        _assert_no_final_files(out, rest_events)
        return

    resumed = _train(panel, out, resume=True, controls=controls)
    full = tmp_path / "uninterrupted"
    uninterrupted = _train(panel, full, controls=TrainControls(created_at=PINNED))
    continued_epoch, full_epoch = resumed["history"][0], uninterrupted["history"][0]
    assert continued_epoch["train_rows"] == 1 and continued_epoch["skipped_steps"] == 3
    assert {k: v for k, v in continued_epoch.items() if k != "wall_s"} == {
        k: v for k, v in full_epoch.items() if k != "wall_s"
    }
    assert resumed["model_id"] == uninterrupted["model_id"]
    assert (out / "model.rmf").read_bytes() == (full / "model.rmf").read_bytes()

def test_step_telemetry_distinguishes_empty_batch_from_accumulated_update(panel, tmp_path):
    _, cfg, items = panel
    cfg["train"].update(accum_steps=4, loss_diagnostics=True)
    i = np.random.default_rng(cfg["train"]["seed"]).permutation(len(items))[0]
    sid, k, ts = items[i]
    items[i] = (sid, k - 1, ts - DAY_NS)
    events = []
    _train(panel, tmp_path / "accum", controls=TrainControls(on_progress=events.append))
    step = [e["loss_diagnostics"]["step"] for e in events if e["phase"] == "train_step"]
    assert [s["valid_labels"] for s in step] == [1, 0, 0, 0]
    assert [bool(s["applied_lrs"]) for s in step] == [False, False, False, True]
    assert "total" in step[0] and all("total" not in s for s in step[1:])


@pytest.mark.parametrize("warmup,plateau", [(0, 0), (6, 0), (0, 1), (6, 1)])
def test_purged_batches_do_not_use_the_first_optimizer_learning_rate(panel, tmp_path, warmup, plateau):
    store, cfg, items = panel
    cfg["train"].update(warmup_steps=warmup, plateau_lr_patience=plateau)
    # The only mature target is in the last of the four attempted batches.
    i = np.random.default_rng(cfg["train"]["seed"]).permutation(len(items))[-1]
    sid, k, ts = items[i]
    items[i] = (sid, k - 1, ts - DAY_NS)
    observed = []

    def capture_lr(run):
        def capture(opt, args, kwargs):
            group = opt.param_groups[0]
            observed.append(group["lr"] / group["initial_lr"])
        run.opt.register_step_pre_hook(capture)

    out = tmp_path / "actual-update"
    result = trainer.train(cfg, out, device="cpu", weights=WEIGHTS, store=store,
                           train_items=items, hooks={"fit_start": capture_lr})
    assert observed == pytest.approx([1.0 / max(1, warmup)])
    ck = trainer.read_checkpoint(out / "last.pt", map_location="cpu")
    assert ck["scheduler"]["last_epoch"] == 1
    assert ck["state"]["step"] == len(items)
    assert result["history"][0]["skipped_steps"] == len(items) - 1


def test_resume_legacy_schedule_after_the_first_valid_update(panel, tmp_path):
    _, cfg, items = panel
    i = np.random.default_rng(cfg["train"]["seed"]).permutation(len(items))[0]
    sid, k, ts = items[i]
    items[i] = (sid, k - 1, ts - DAY_NS)
    out = tmp_path / "legacy"
    progress = []
    controls = TrainControls(on_progress=progress.append,
                             should_stop=lambda: bool(progress and progress[-1]["phase"] == "train_step"))
    with pytest.raises(TrainingCancelled):
        _train(panel, out, controls=controls)
    ck = trainer.read_checkpoint(out / "last.pt", map_location="cpu")
    assert ck["scheduler"]["last_epoch"] == 1
    assert ck.pop("scheduler_counts_updates") is True
    torch.save(ck, out / "last.pt")
    _train(panel, out, resume=True)
    resumed = trainer.read_checkpoint(out / "last.pt", map_location="cpu")
    assert resumed["scheduler"]["last_epoch"] == 4
    assert not resumed.get("scheduler_counts_updates", False)


def test_resume_after_a_purged_prefix_preserves_the_first_update(panel, tmp_path):
    _, cfg, items = panel
    i = np.random.default_rng(cfg["train"]["seed"]).permutation(len(items))[-1]
    sid, k, ts = items[i]
    items[i] = (sid, k - 1, ts - DAY_NS)
    out = tmp_path / "resume-skipped-prefix"
    events = []
    controls = TrainControls(on_progress=events.append, created_at=PINNED,
                             should_stop=lambda: bool(events and events[-1]["phase"] == "train_step"))
    with pytest.raises(TrainingCancelled):
        _train(panel, out, controls=controls)
    ck = trainer.read_checkpoint(out / "last.pt", map_location="cpu")
    assert ck["scheduler"]["last_epoch"] == 0 and ck["state"]["mid"]["n_skipped"] == 1
    torch.save(dict(ck, scheduler_counts_updates="yes"), out / "last.pt")
    with pytest.raises(trainer.CheckpointError, match="scheduler_counts_updates"):
        _train(panel, out, resume=True)
    torch.save(ck, out / "last.pt")
    resumed = _train(panel, out, resume=True, controls=TrainControls(created_at=PINNED))
    full = _train(panel, tmp_path / "full-prefix", controls=TrainControls(created_at=PINNED))
    assert resumed["model_id"] == full["model_id"]
    assert trainer.read_checkpoint(out / "last.pt", map_location="cpu")["scheduler"]["last_epoch"] == 1
