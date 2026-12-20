"""Opt-in CPU speed control at the existing LATVORA CLI boundary.

The flag affects only the current process's PyTorch intra-op threads. It must
never be a model-training hyperparameter or silently change the device.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def cli():
    path = Path(__file__).resolve().parents[1] / "scripts" / "latvora.py"
    spec = importlib.util.spec_from_file_location("latvora_cpu_speed_cli", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_opt_in_is_off_for_all_device_commands(cli):
    parser = cli.build_parser()
    for name, extra in (
        ("resume", ["--out", "unused"]),
        ("relational", ["--self", "unused", "--out", "unused"]),
        ("fine-tune", ["--parent", "unused", "--out", "unused", "--what-is-new", "more observations"]),
        ("update", ["--parent", "unused", "--out", "unused",
                    "--new-start", "2024-01-01", "--new-end", "2024-02-01",
                    "--old-eval-start", "2023-11-01", "--old-eval-end", "2023-12-01"]),
    ):
        a = parser.parse_args([name, "--device", "cpu", *extra])
        assert a.cpu_threads is None
        assert cli._configure_cpu_threads(a) is None


def test_cpu_thread_setting_is_explicit_and_calls_only_intraop(cli, monkeypatch):
    import torch
    seen = []
    monkeypatch.setattr(torch, "set_num_threads", seen.append)
    assert cli._configure_cpu_threads(argparse.Namespace(device="cpu", cpu_threads=1)) == 1
    assert seen == [1]
    assert cli._configure_cpu_threads(argparse.Namespace(device="cpu", cpu_threads=None)) is None
    assert seen == [1]


@pytest.mark.parametrize("device,threads", [
    ("cuda",1), ("directml",1), ("cpu",0), ("cpu",-1), ("cpu",os.cpu_count()+1)
])
def test_invalid_requests_fail_closed(cli, monkeypatch, device, threads):
    import torch
    seen = []
    monkeypatch.setattr(torch, "set_num_threads", seen.append)
    with pytest.raises(ValueError):
        cli._configure_cpu_threads(argparse.Namespace(device=device, cpu_threads=threads))
    assert seen == []


def test_report_provenance_only_on_opt_in(cli, monkeypatch, capsys):
    import torch
    seen=[]
    monkeypatch.setattr(torch, "set_num_threads", seen.append)
    monkeypatch.setattr(cli, "run", lambda a: {"status":"ok"})
    assert cli.main(["resume","--out","unused","--device","cpu"]) == 0
    assert json.loads(capsys.readouterr().out) == {"status":"ok"}
    assert not seen
    assert cli.main(["resume","--out","unused","--device","cpu","--cpu-threads","1"]) == 0
    assert json.loads(capsys.readouterr().out) == {"status":"ok","runtime_cpu_threads":1}
    assert seen==[1]


def test_cli_rejects_gpu_not_silently_falling_back(cli, monkeypatch, capsys):
    monkeypatch.setattr(cli,"run",lambda a: pytest.fail("GPU fallback not permitted"))
    assert cli.main(["resume","--out","unused","--device","cuda","--cpu-threads","1"]) == 2
    result=json.loads(capsys.readouterr().out)
    assert result["type"]=="ValueError"
    assert "requires --device cpu" in result["error"]
