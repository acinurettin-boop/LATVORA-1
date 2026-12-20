#!/usr/bin/env python
"""public_api.py - check or regenerate the committed snapshot of the frozen public surface (``PUBLIC_API.md``).

    python rmf/scripts/public_api.py --check     # exit 0: the snapshot is the code; 1: the differences are printed
    python rmf/scripts/public_api.py --write     # regenerate rmf/src/rmf/_data/public_api.json (after a reviewed change)

Before ``--write``: a removal or an incompatible change is allowed only in a MAJOR release and only for a name that was
marked deprecated (``rmf.deprecation``) in an earlier release; an addition is a MINOR release (``PUBLIC_API.md``).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rmf import public_api as PA  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.write:
        print(f"written: {PA.write()}")
        return 0
    d = PA.diff(PA.load_committed(), PA.snapshot())
    for line in d:
        print(line)
    print("snapshot matches the code" if not d else f"{len(d)} difference(s)")
    return 1 if d else 0


if __name__ == "__main__":
    sys.exit(main())
