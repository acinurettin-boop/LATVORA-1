"""Fast feedback-cycle safety regressions; no training or network access."""
from types import SimpleNamespace

import pytest

from rmf import artifact, feedback, latvora, monitor


@pytest.fixture
def world(tmp_path, monkeypatch):
    parent = tmp_path / "parent.rmf"
    parent.write_bytes(b"immutable-parent-model")
    candidate = tmp_path / "candidate.rmf"
    led = SimpleNamespace(now=lambda: 2_000_000_000_000)
    monkeypatch.setattr(artifact, "load_artifact", lambda _p: SimpleNamespace(model_id="m1", configs={}))
    monkeypatch.setattr(latvora, "_ledger", lambda _p: (led, False))
    return parent, candidate, led


def test_no_alarm_does_not_retrain_or_write(world, monkeypatch):
    parent, candidate, led = world
    calls = []
    monkeypatch.setattr(monitor, "monitor_ledger", lambda *a, **kw: (
        calls.append((a, kw)) or {"recommendation": monitor.REC_NONE}))
    monkeypatch.setattr(feedback, "recalibrate_from_ledger",
                        lambda *a, **kw: pytest.fail("no drift must not refit"))
    result = latvora.feedback_cycle(parent, led, candidate)
    assert result["decision"] == "no_action"
    assert result["candidate_path"] is None and not candidate.exists()
    assert not result["promoted"] and not result["parent_weights_changed"]
    assert calls[0][1]["evidence"] == "live"
    assert calls[0][1]["independent_only"] is True
    assert result["parent_sha256"] == artifact.file_sha256(parent)


@pytest.mark.parametrize("calibration_decision,expected", [
    (feedback.PARENT_KEPT, "parent_kept"),
    (feedback.RECALIBRATED, "candidate_created"),
])
def test_scale_alarm_only_creates_forward_accepted_candidate(
        world, monkeypatch, calibration_decision, expected):
    parent, candidate, led = world
    original = parent.read_bytes()
    monkeypatch.setattr(monitor, "monitor_ledger",
                        lambda *a, **kw: {"recommendation": monitor.REC_REFIT})
    calls = []

    def calibrate(*a, **kw):
        calls.append((a, kw))
        if calibration_decision == feedback.RECALIBRATED:
            candidate.write_bytes(b"candidate; not promoted")
        return {"decision": calibration_decision}

    monkeypatch.setattr(feedback, "recalibrate_from_ledger", calibrate)
    out = latvora.feedback_cycle(parent, led, candidate, asof=1_999_999_999_999,
                                monitor_thresholds={"min_rows": 5},
                                calibration_thresholds={"min_gain": 0.01})
    assert out["decision"] == expected
    assert out["candidate_path"] == (str(candidate) if expected == "candidate_created" else None)
    assert calls[0][1]["evidence"] == "live"
    assert calls[0][1]["min_gain"] == 0.01
    assert parent.read_bytes() == original
    assert not out["promoted"] and not out["parent_weights_changed"]


def test_only_independence_alarm_is_investigation_not_recalibration(world, monkeypatch):
    parent, candidate, led = world
    monkeypatch.setattr(monitor, "monitor_ledger",
                        lambda *a, **kw: {"recommendation": monitor.REC_INVESTIGATE})
    monkeypatch.setattr(feedback, "recalibrate_from_ledger",
                        lambda *a, **kw: pytest.fail("investigation is not a scale recalibration"))
    out = latvora.feedback_cycle(parent, led, candidate)
    assert out["decision"] == "no_action"
    assert not candidate.exists()


def test_future_cut_and_invalid_thresholds_refused(world):
    parent, candidate, led = world
    with pytest.raises(latvora.LatvoraError, match="after the ledger clock"):
        latvora.feedback_cycle(parent, led, candidate, asof=led.now() + 1)
    with pytest.raises(latvora.LatvoraError, match="monitor_thresholds"):
        latvora.feedback_cycle(parent, led, candidate, monitor_thresholds=[])
    with pytest.raises(latvora.LatvoraError, match="calibration_thresholds"):
        latvora.feedback_cycle(parent, led, candidate, calibration_thresholds=[])


def test_parent_mutation_detected(world, monkeypatch):
    parent, candidate, led = world
    monkeypatch.setattr(monitor, "monitor_ledger",
                        lambda *a, **kw: {"recommendation": monitor.REC_REFIT})

    def corrupt(*a, **kw):
        parent.write_bytes(b"different contents")
        return {"decision": feedback.PARENT_KEPT}

    monkeypatch.setattr(feedback, "recalibrate_from_ledger", corrupt)
    with pytest.raises(latvora.LatvoraError, match="changed during"):
        latvora.feedback_cycle(parent, led, candidate)


def test_drift_triggers_protected_incremental_update_without_promotion(world, monkeypatch):
    parent, candidate, led = world
    monkeypatch.setattr(monitor, "monitor_ledger",
                        lambda *a, **kw: {"recommendation": monitor.REC_REFIT})
    seen = []

    def run_update(model, **kw):
        seen.append((model, kw))
        return {"outcome": "updated", "artifact_path": str(candidate), "child_model_id": "child"}

    monkeypatch.setattr(latvora, "update", run_update)
    request = dict(out_dir=candidate.parent / "update", device="cpu", new_start="2025-01-01T00:00:00+00:00",
                   new_end="2025-06-01T00:00:00+00:00", old_eval_start="2024-01-01T00:00:00+00:00",
                   old_eval_end="2024-06-01T00:00:00+00:00")
    before = parent.read_bytes()
    out = latvora.feedback_cycle(parent, led, update_request=request)
    assert out["decision"] == "weight_candidate_created"
    assert out["weight_update"]["child_model_id"] == "child"
    assert out["candidate_path"] == str(candidate)
    assert not out["promoted"] and not out["parent_weights_changed"]
    assert parent.read_bytes() == before
    assert seen[0][0] == parent
    controls = seen[0][1]["extra"]
    assert controls["update.gate"] == "se_bound"
    assert controls["update.forget_max"] == 0.0
    assert 0 < controls["update.replay_fraction"] < 1
    assert 0 < controls["update.accept_fraction"] < 1


@pytest.mark.parametrize("state,expected", [
    ("parent_kept", "parent_kept"),
    ("interrupted", "update_interrupted"),
])
def test_update_rejection_or_interruption_keeps_parent(world, monkeypatch, state, expected):
    parent, candidate, led = world
    monkeypatch.setattr(monitor, "monitor_ledger",
                        lambda *a, **kw: {"recommendation": monitor.REC_REFIT})
    monkeypatch.setattr(latvora, "update", lambda *a, **kw: {"outcome": state, "artifact_path": None})
    request = dict(out_dir=candidate.parent / "update", device="cpu",
                   new_start="2025-01-01T00:00:00+00:00", new_end="2025-06-01T00:00:00+00:00",
                   old_eval_start="2024-01-01T00:00:00+00:00", old_eval_end="2024-06-01T00:00:00+00:00")
    out = latvora.feedback_cycle(parent, led, update_request=request)
    assert out["decision"] == expected
    assert out["candidate_path"] is None
    assert not out["promoted"]


def test_unsafe_feedback_update_request_refused(world):
    parent, candidate, led = world
    base = dict(out_dir=candidate.parent / "update", device="cpu",
                new_start="2025-01-01T00:00:00+00:00", new_end="2025-06-01T00:00:00+00:00",
                old_eval_start="2024-01-01T00:00:00+00:00", old_eval_end="2024-06-01T00:00:00+00:00")
    for extra, label in [
        ({"update.gate": "strict"}, "gate=se_bound"),
        ({"update.replay_fraction": 0}, "replay_fraction"),
        ({"update.accept_fraction": 0}, "accept_fraction"),
    ]:
        with pytest.raises(latvora.LatvoraError, match=label):
            latvora.feedback_cycle(parent, led, update_request={**base, "extra": extra})
    with pytest.raises(latvora.LatvoraError, match="missing="):
        latvora.feedback_cycle(parent, led, update_request={"device": "cpu"})
