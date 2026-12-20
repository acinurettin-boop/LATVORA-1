"""Multi-seed sequential and parallel CLI dispatch for ``rmf/scripts/latvora.py``."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def cli():
    path = Path(__file__).resolve().parents[1] / "scripts" / "latvora.py"
    spec = importlib.util.spec_from_file_location("latvora_multi_seed_cli", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_seeds_and_validation(cli):
    assert cli._parse_seeds("all") == [11, 23, 47]
    assert cli._parse_seeds("11, 47, 23") == [11, 47, 23]
    for bad in ("", " , ", "11,11", "abc"):
        with pytest.raises(ValueError):
            cli._parse_seeds(bad)

    assert cli._validate_multi_seed(SimpleNamespace(seeds=None, parallel=1)) is None
    with pytest.raises(ValueError, match="requires --seeds"):
        cli._validate_multi_seed(SimpleNamespace(seeds=None, parallel=2))
    with pytest.raises(ValueError, match=">= 1"):
        cli._validate_multi_seed(SimpleNamespace(seeds="11", parallel=0))


def test_child_thread_budget_separates_cpu_and_cuda(cli, monkeypatch):
    monkeypatch.setattr(cli.os, "cpu_count", lambda: 24)
    per_seq, env_seq = cli._child_thread_budget(SimpleNamespace(device="cpu", cpu_threads=12), workers=1)
    assert per_seq == 12 and env_seq["MKL_NUM_THREADS"] == "12"

    per_par, env_par = cli._child_thread_budget(SimpleNamespace(device="cpu", cpu_threads=None), workers=3)
    assert per_par == 8
    assert env_par["OMP_NUM_THREADS"] == "8" and env_par["LATROVA_XS_THREADS"] == "8"

    per_req, env_req = cli._child_thread_budget(SimpleNamespace(device="cpu", cpu_threads=12), workers=3)
    assert per_req == 4 and env_req["OPENBLAS_NUM_THREADS"] == "4"

    per_cuda, env_cuda = cli._child_thread_budget(SimpleNamespace(device="cuda", cpu_threads=None), workers=3)
    assert per_cuda is None
    assert env_cuda["MKL_NUM_THREADS"] == "8" and env_cuda["LATROVA_XS_THREADS"] == "8"


def test_train_and_relational_multi_seed_dispatch(cli, tmp_path, monkeypatch):
    # The mock dispatch below requests eight threads even on small CI runners.
    monkeypatch.setattr(cli.os, "cpu_count", lambda: 8)
    calls = []

    def fake_run(argv, env=None, capture_output=False, text=False):
        calls.append((argv, dict(env or {})))
        seed = argv[argv.index("--seed") + 1] if "--seed" in argv else Path(argv[argv.index("--out") + 1]).name[1:]
        return SimpleNamespace(returncode=0, stdout=json.dumps({"status": "ok", "seed": seed}) + "\n", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    out_dir = tmp_path / "self_runs"
    rc = cli.main([
        "train", "--variant", "SELF", "--bar-seconds", "86400", "--store", "unused_store",
        "--train-start", "2024-01-01T00:00:00+00:00", "--train-end", "2025-01-01T00:00:00+00:00",
        "--validation-end", "2025-06-01T00:00:00+00:00", "--out", str(out_dir),
        "--device", "cuda", "--seeds", "all", "--parallel", "3", "--external",
    ])
    assert rc == 0
    assert len(calls) == 3
    seen_out = {argv[argv.index("--out") + 1] for argv, _ in calls}
    assert seen_out == {str(out_dir / f"s{s}") for s in (11, 23, 47)}
    for argv, _ in calls:
        assert "--cpu-threads" not in argv
        assert "--external" in argv
        assert "--device" in argv and argv[argv.index("--device") + 1] == "cuda"

    # Prepare s11/s23 dirs for relational --self resolution.
    for s in (11, 23):
        (out_dir / f"s{s}").mkdir(parents=True, exist_ok=True)
    calls.clear()
    rel_out = tmp_path / "rel_runs"
    rc = cli.main([
        "relational", "--self", str(out_dir), "--out", str(rel_out),
        "--device", "cpu", "--cpu-threads", "8", "--seeds", "11,23", "--parallel", "2",
    ])
    assert rc == 0
    assert len(calls) == 2
    by_out = {argv[argv.index("--out") + 1]: argv for argv, _ in calls}
    for s in (11, 23):
        argv = by_out[str(rel_out / f"s{s}")]
        assert argv[argv.index("--self") + 1] == str(out_dir / f"s{s}")
        assert argv[argv.index("--cpu-threads") + 1] == "4"


def test_multi_seed_propagates_worker_failure(cli, tmp_path, monkeypatch, capsys):
    def fake_fail(argv, env=None, capture_output=False, text=False):
        return SimpleNamespace(returncode=2, stdout=json.dumps({"error": "oom", "type": "RuntimeError"}) + "\n", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", fake_fail)
    rc = cli.main([
        "train", "--variant", "SELF", "--bar-seconds", "86400", "--store", "unused_store",
        "--train-start", "2024-01-01T00:00:00+00:00", "--train-end", "2025-01-01T00:00:00+00:00",
        "--validation-end", "2025-06-01T00:00:00+00:00", "--out", str(tmp_path / "fail_out"),
        "--device", "cuda", "--seeds", "11,23", "--parallel", "1",
    ])
    assert rc == 2
    err = json.loads(capsys.readouterr().out)
    assert err["type"] == "RuntimeError" and "seed 11 failed" in err["error"]


def test_successful_seed_preserves_device_warning(cli, monkeypatch, capsys):
    warning = "UserWarning: The operator will fall back to run on the CPU."
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        returncode=0, stdout='{"status":"ok"}\n', stderr=warning + "\n",
    ))

    assert cli._run_seed_subprocess(["train"], {}, 23) == {"status": "ok"}
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == f"[seed 23] {warning}\n"
