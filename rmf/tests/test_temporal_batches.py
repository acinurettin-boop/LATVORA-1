import numpy as np
import pytest

from rmf.trainer import temporal_batch_order


def test_temporal_batches_are_default_only_for_daily_full_hybrid_rel():
    from rmf.config import config_hash, load_config
    from rmf.profiles import preset_overrides

    base = load_config()
    assert base["train"]["temporal_batches"] is False
    assert config_hash(base) == config_hash(load_config(overrides=["train.temporal_batches=false"]))
    for preset in ("core", "v2", "full-hybrid"):
        for variant in ("SELF", "REL"):
            for seconds in (60, 300, 900, 3600, 14400, 86400, 604800):
                config = preset_overrides(preset, variant, float(seconds))
                assert bool(config.get("train.temporal_batches")) == (
                    preset == "full-hybrid" and variant == "REL" and seconds in (14400, 86400))   # 4h: package


@pytest.mark.parametrize("size,batch", [(259, 16), (200, 25), (18, 2), (7, 1), (1, 5)])
def test_temporal_batches_preserve_training_exposure_and_the_partial_shuffle(size, batch):
    rng = np.random.default_rng(23)
    times = np.arange(size)
    original = rng.permutation(size)
    result = temporal_batch_order(times, original, batch)
    np.testing.assert_array_equal(np.sort(result), np.arange(size))
    np.testing.assert_array_equal(result, temporal_batch_order(times, original.copy(), batch))
    batches = size // batch
    full = batches * batch
    np.testing.assert_array_equal(result[full:], original[full:])
    if batches < 2 or batch == 1:
        np.testing.assert_array_equal(result, original)
        return
    ordered = np.sort(original[:full])
    cuts = np.linspace(0, batch, min(4, batch) + 1, dtype=int)
    for left, right in zip(cuts[:-1], cuts[1:]):
        members = ordered[left*batches:right*batches]
        inside = np.isin(result[:full].reshape(-1, batch), members)
        np.testing.assert_array_equal(inside.sum(axis=1), np.full(batches, right - left))
    tied = np.zeros(size, dtype=np.int64)
    assert temporal_batch_order(tied, original, batch) is original


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_tied_issue_dates_do_not_drift_across_the_epoch(seed):
    times = np.repeat(np.arange(5), 390)
    perm = np.random.default_rng(seed).permutation(len(times))
    full = len(times) // 16 * 16

    def imbalance(order):
        issued = times[order[:full]]
        return np.abs(np.bincount(issued[:480]) - np.bincount(issued[-480:])).max() / 480

    current = temporal_batch_order(times, perm, 16)
    legacy = temporal_batch_order(times, perm, 16, independent_ties=False)
    assert imbalance(current) <= .055
    assert imbalance(legacy) > .1
    np.testing.assert_array_equal(np.sort(current), np.arange(len(times)))
    np.testing.assert_array_equal(current[full:], perm[full:])


@pytest.mark.parametrize("legacy", [True, False])
def test_checkpoint_keeps_temporal_order_version(tmp_path, monkeypatch, legacy):
    import torch
    from rmf import controls, trainer
    from rmf.artifact import load_artifact
    from test_relational_training import WEIGHTS, build_store, planted_parts, self_cfg

    frames, records = planted_parts(seed=19)
    store = build_store(frames, records, "temporal-resume")
    cfg = self_cfg(str(tmp_path / "store"), **{
        "train.max_epochs": 2, "train.temporal_batches": True,
        "train.anchor_max_rows": 35, "data.batch": 8,
    })
    opts = dict(device="cpu", weights=WEIGHTS, store=store)
    restored = tmp_path / "restored"
    with monkeypatch.context() as m:
        if legacy:
            m.setattr(trainer, "temporal_batch_order",
                      lambda a, p, b, **kw: temporal_batch_order(a, p, b, independent_ties=False))
        trainer.train(cfg, tmp_path / "full", **opts)
        seen = []

        def progress(event):
            if event["phase"] == "train_step":
                seen.append(event["step"])

        ctl = controls.TrainControls(on_progress=progress, should_stop=lambda: len(seen) >= 2)
        with pytest.raises(controls.TrainingCancelled):
            trainer.train(cfg, restored, controls=ctl, **opts)
    checkpoint = restored / "last.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state["state"]["mid"]["step_in_epoch"] == 2
    assert state["temporal_order_version"] == 1
    if legacy:
        del state["temporal_order_version"]
        torch.save(state, checkpoint)
    trainer.train(cfg, restored, resume=True, **opts)
    expected = load_artifact(tmp_path / "full" / "model.rmf").tensors
    actual = load_artifact(restored / "model.rmf").tensors
    assert expected.keys() == actual.keys()
    for name in expected:
        np.testing.assert_array_equal(expected[name], actual[name])
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state.get("temporal_order_version", 0) == int(not legacy)
