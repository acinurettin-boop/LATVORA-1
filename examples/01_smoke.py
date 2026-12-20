"""Installed-package smoke test: fit -> save -> load -> predict for SELF and REL on bundled synthetic bars (CPU).

    python examples/01_smoke.py
"""
import tempfile

from rmf.smoke import run_smoke

with tempfile.TemporaryDirectory() as tmp:
    report = run_smoke(tmp + "/work", device="cpu", bars=(3600.0,), full=False)
print("passed:", report["passed"], "checks:", len(report["checks"]))
