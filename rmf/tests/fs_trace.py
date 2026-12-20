"""File-system and network tracer for one Python process (used by ``test_security.py``; a test helper, not part of the
package).

    python fs_trace.py <events.json> -m <module> [args...]

Installs a ``sys.addaudithook`` hook, runs the module as ``python -m`` would, and writes every audited event of interest
to ``<events.json>`` at exit: file opens for writing (``open`` with a write mode or write flags), directory creation /
removal, renames / replaces, deletions, truncation, temporary files, SQLite connections, subprocess starts and every
socket / urllib / http event.  Writes made by native code (torch's checkpoint writer, pyarrow's parquet writer) are not
audited by Python; the test covers them by comparing directory snapshots.
"""
from __future__ import annotations

import json
import os
import runpy
import sys

WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
FS_EVENTS = ("os.mkdir", "os.rmdir", "os.remove", "os.rename", "os.truncate", "os.symlink", "os.link", "os.chmod",
             "os.utime", "shutil.rmtree", "shutil.copyfile", "shutil.copytree", "shutil.move", "tempfile.mkstemp",
             "tempfile.mkdtemp", "sqlite3.connect")
NET_PREFIXES = ("socket.", "urllib.", "http.", "ftplib.", "smtplib.", "poplib.", "imaplib.", "nntplib.", "telnetlib.",
                "webbrowser.")
_events: list = []
_on = [True]


def _s(x):
    return x.decode("utf-8", "replace") if isinstance(x, bytes) else (x if isinstance(x, (str, int, float, type(None)))
                                                                       else str(x))


def hook(event, args):
    if not _on[0]:
        return
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        if path is None or isinstance(path, int):
            return
        w = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (mode is None and isinstance(flags, int)
                                                                           and bool(flags & WRITE_FLAGS))
        if w:
            _events.append({"event": "open-write", "args": [_s(path), _s(mode)]})
    elif event in FS_EVENTS or event.startswith(NET_PREFIXES):
        _events.append({"event": event, "args": [_s(a) for a in args][:3]})
    elif event == "subprocess.Popen":
        exe, argv = args[0], args[1]
        cmd = _s(argv) if isinstance(argv, (str, bytes)) else " ".join(_s(a) for a in (argv or []))
        _events.append({"event": event, "args": [_s(exe), cmd[:200]]})


def main() -> int:
    out = sys.argv[1]
    if sys.argv[2] != "-m":
        raise SystemExit("usage: fs_trace.py <events.json> -m <module> [args...]")
    mod = sys.argv[3]
    sys.argv = [mod] + sys.argv[4:]
    sys.addaudithook(hook)
    code = 0
    try:
        runpy.run_module(mod, run_name="__main__", alter_sys=True)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        _on[0] = False
        with open(out, "w", encoding="utf-8") as fh:
            json.dump({"exit": code, "events": _events}, fh)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
