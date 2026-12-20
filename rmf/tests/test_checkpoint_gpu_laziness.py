"""CPU jobs must not create a GPU context only to save RNG or exit."""
import numpy as np
import torch

from rmf import trainer


def _forbidden(*args, **kwargs):
    raise AssertionError("CPU checkpoint/shutdown must not probe or initialize CUDA/ROCm")


def test_capture_and_shutdown_leave_unused_gpu_lazy(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    for name in ("is_available", "get_rng_state_all", "synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, _forbidden)
    rng = np.random.default_rng(11)
    state = trainer._capture_rng(rng)
    assert state["cuda"] == []
    restored = trainer._restore_rng(state)
    assert np.array_equal(rng.integers(0, 100, 20), restored.integers(0, 100, 20))
    assert trainer.finish(0) == 0


def test_initialized_gpu_rng_and_old_checkpoints_are_still_restored(monkeypatch):
    gpu_rng = [torch.arange(8, dtype=torch.uint8)]
    calls = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: gpu_rng)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda states: calls.append(states))
    state = trainer._capture_rng(np.random.default_rng(23))
    assert torch.equal(state["cuda"][0], gpu_rng[0])
    # A historical CPU checkpoint can contain GPU states, even on a fresh process.
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    trainer._restore_rng(state)
    assert len(calls) == 1 and torch.equal(calls[0][0], gpu_rng[0])


def test_shutdown_releases_an_already_initialized_gpu(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("cache"))
    assert trainer.finish(7) == 7
    assert calls == ["sync", "cache"]
