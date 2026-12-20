import copy
import shutil

import pytest
import torch

from rmf import trainer as T
from rmf.calibration import EQUAL_EVAL_DH, ProtocolWeights
from test_weights_equal import _plain_cfg, world


@pytest.mark.parametrize("change", ["seed", "metric"])
def test_resume_finalization_refuses_another_selected_checkpoint(world, tmp_path, change):
    cfg = _plain_cfg(world, calibration__weights_version=EQUAL_EVAL_DH)
    cfg["data"]["eval_dh"] = [[0, 1], [1, 1]]
    orig = tmp_path / "origin"
    other = tmp_path / "other"
    interrupted = tmp_path / "interrupted"
    interrupted.mkdir()
    T.train(copy.deepcopy(cfg), orig, device="cpu", store=world["hourly"])
    altered = copy.deepcopy(cfg)
    weights = None
    if change == "seed":
        altered["train"]["seed"] += 1
    else:
        panel = cfg["panels"][0]["name"]
        weights = ProtocolWeights({(panel, 0, 1): 1., (panel, 1, 1): 1.}, version=EQUAL_EVAL_DH)
    T.train(altered, other, device="cpu", store=world["hourly"], weights=weights)
    shutil.copyfile(orig / "last.pt", interrupted / "last.pt")
    shutil.copyfile(other / "best.pt", interrupted / "best.pt")
    with pytest.raises(T.CheckpointError, match="best checkpoint"):
        T.train(cfg, interrupted, device="cpu", store=world["hourly"], resume=True)
    assert not (interrupted / "model.rmf").exists()


@pytest.mark.parametrize("altered_field", [None, "best_epoch", "best", "stage"])
def test_selected_checkpoint_state_and_legacy_weight_digest(world, tmp_path, altered_field):
    cfg = _plain_cfg(world, calibration__weights_version=EQUAL_EVAL_DH)
    orig = tmp_path / "origin"
    rep = T.train(cfg, orig, device="cpu", store=world["hourly"])
    crash = tmp_path / "crash"
    crash.mkdir()
    shutil.copyfile(orig / "last.pt", crash / "last.pt")
    old = T.read_checkpoint(orig / "best.pt")
    old.pop("selection_weights_sha256", None)
    if altered_field == "stage":
        old["state"]["stage"] = "A"
    elif altered_field is not None:
        old["state"][altered_field] += 1
    torch.save(old, crash / "best.pt")
    if altered_field is None:
        resumed = T.train(cfg, crash, device="cpu", store=world["hourly"], resume=True)
        assert resumed["model_id"] == rep["model_id"]
    else:
        with pytest.raises(T.CheckpointError, match="best checkpoint"):
            T.train(cfg, crash, device="cpu", store=world["hourly"], resume=True)


@pytest.mark.parametrize("field", ["metric", "score", "stage"])
def test_plateau_restarts_verify_the_selected_checkpoint_before_loading_weights(tmp_path, monkeypatch, field):
    from test_trainer_options import WEIGHTS, daily_store, release_cfg

    config = release_cfg(epochs=4, train__plateau_lr_patience=1,
                         train__plateau_restart_best=True, train__patience=3, train__ema_decay=0.)
    score = T._selection_score

    def stalled(run, *args, **kwargs):
        selection, _ = score(run, *args, **kwargs)
        return selection, float(1 + run.state["epoch"])

    monkeypatch.setattr(T, "_selection_score", stalled)
    def replace_winner(epoch, entry):
        if epoch == 1:
            path = tmp_path / "best.pt"
            wrong = T.read_checkpoint(path, map_location="cpu")
            if field == "metric":
                wrong["selection_weights_sha256"] = "0" * 64
            elif field == "score":
                wrong["state"]["best"] += 1.
            else:
                wrong["state"]["stage"] = "A"
            torch.save(wrong, path)
        else:
            pytest.fail("a plateau restart consumed a different selection's weights")

    with pytest.raises(T.CheckpointError, match="best checkpoint"):
        T.train(config, tmp_path, device="cpu", weights=WEIGHTS, store=daily_store(),
                hooks={"epoch_end": replace_winner})
