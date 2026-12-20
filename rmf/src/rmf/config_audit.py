"""Dead-key audit of the config schema (CI gate helper): every schema key must have at least one reader in the
package source outside config.py and its own defaults, else it is reported as dead.  Unread keys kept only for the config
hash and old configs (``config.RESERVED_UNREAD_KEYS``) are reported as ``reserved``; ``_INERT`` keys (unread by the
core release profile, read by Full Hybrid) separately.  ``dead`` must stay empty. Run: ``python -m rmf.config_audit``."""
from __future__ import annotations

import re
from pathlib import Path

from . import config as C

ROOT = Path(__file__).resolve().parent


def _sources() -> str:
    skip = {"config.py", "config_audit.py"}
    return "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in ROOT.rglob("*.py") if p.name not in skip)


def audit() -> dict:
    src = _sources()
    dead, live, reserved = [], [], []
    for key in sorted(C.SCHEMA):
        leaf = key.split(".")[-1]
        pat = re.compile(r"[\"']" + re.escape(leaf) + r"[\"']|\." + re.escape(leaf) + r"\b")
        if pat.search(src):
            live.append(key)
        else:
            (reserved if key in C.RESERVED_UNREAD_KEYS else dead).append(key)
    inert = []
    try:
        from .profiles import _INERT
        inert = sorted(_INERT)
    except Exception:          # noqa: BLE001 - optional table
        pass
    return {"n_keys": len(C.SCHEMA), "dead": dead, "reserved": reserved, "inert": inert, "n_live": len(live)}


if __name__ == "__main__":
    import json
    print(json.dumps(audit(), indent=1))
