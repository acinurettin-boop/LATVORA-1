"""Runtime eligibility for the recorded pilot B CPU numeric reference."""
from __future__ import annotations

import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

import pytest
import torch


PROFILE = Path(__file__).parent / "fixtures" / "reference_golden_profile.json"
REFERENCE_REQUIRED = "RMF_REFERENCE_GOLDEN"


def require_reference_runtime() -> None:
    """Select exact historic numerics by runtime alone, before accessing the training fixture."""
    expected = json.loads(PROFILE.read_text(encoding="utf-8"))["runtime"]
    actual = {
        "system": platform.system(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "packages": {name: version(name) for name in expected["packages"]},
        "math_threads": {name: os.environ.get(name) for name in expected["math_threads"]},
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "torch_default_dtype": str(torch.get_default_dtype()),
        "torch_matmul_precision": torch.get_float32_matmul_precision(),
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "mkldnn_deterministic": torch.backends.mkldnn.deterministic,
    }
    mismatch = [f"{key}: got {value!r}, expected {expected[key]!r}"
                for key, value in actual.items() if value != expected[key]]
    if not mismatch:
        lib = Path(torch.__file__).parent / "lib" / "torch_cpu.dll"
        try:
            with lib.open("rb") as f:
                cpu_build = hashlib.file_digest(f, "sha256").hexdigest()
        except OSError as exc:
            mismatch.append(f"cannot fingerprint torch_cpu.dll: {exc}")
        else:
            if cpu_build != expected["torch_cpu_dll_sha256"]:
                mismatch.append(f"torch_cpu.dll SHA-256: got {cpu_build}, expected {expected['torch_cpu_dll_sha256']}")
    if mismatch:
        reason = "pilot B reference runtime mismatch: " + ", ".join(mismatch)
        if os.environ.get(REFERENCE_REQUIRED) == "1":
            pytest.fail(reason, pytrace=False)
        pytest.skip(reason)
