"""Model registry: register -> candidate, promote, rollback.

A registry is a directory the caller names (there is no default location) with two data files and an advisory writer lock:

* ``registry_log.jsonl``  the registry itself: one JSON record per line, appended and never rewritten.  Every record
  carries ``seq`` (0, 1, ...) and ``prev`` = the sha256 of the previous line (``""`` for the first), so a removed,
  reordered or edited line is detected when the registry is read (``RegistryError``).  The state (entries, champion
  pointers) is ALWAYS rebuilt by replaying this log.
* ``registry.json``       a snapshot of that state for people and tools, rewritten atomically after every action.  It is
  derived and never read back by this module.

Rules (each tested in ``tests/test_registry.py``)
--------------------------------------------------
register(path)
    ``path`` is a ``model.rmf`` artifact (loaded with integrity verification) or a bundle manifest (``rmf.bundle``; its
    member files are verified against the manifest digests).  The entry records the id (``model_id`` / ``bundle_id``),
    kind, variant, slot, core version, the file's sha256 (for a bundle also every member artifact's id, path and sha256),
    the path, lineage (``parent_model_id``, ``update_kind``) and the registration time.  Its status is ``candidate``.
    Registering NEVER moves a champion pointer.  Registering the same id with the same digest again returns the existing
    entry and writes nothing; the same id with another digest is refused (an id names one immutable file).
slot
    A champion pointer exists per ``(variant, slot)``; ``slot`` is the bar size in seconds (``"3600"``) for an artifact
    and ``"bundle"`` for a bundle.  ``variant``: the artifact's / manifest's own value (``rmf.bundle.artifact_variant``),
    or the ``variant`` argument of ``register`` when the file states none; a contradiction is refused.
promote(model_id, actor, reason)
    Moves the pointer of the entry's ``(variant, slot)`` to ``model_id``.  Refused: an unknown id, an empty actor or
    reason, a file that is missing or whose digest changed since registration (for a bundle: any member file), and the
    id that already is the champion.  Nothing in this package calls ``promote``: promotion is a separate, explicit act.
rollback(model_id, actor, reason)
    Moves the pointer back to an entry of the same ``(variant, slot)`` that was registered BEFORE the current champion
    (the log records whether it had been champion before).  Refused: no champion to roll back from, an unknown id, another
    slot, the champion itself, an entry registered after the champion (that is a promotion), an empty actor / reason, a
    changed or missing file.
current(variant, slot)
    The champion entry (``status == "champion"``) or None.  ``verify=True`` re-checks the file digest first.

Status of an entry: ``candidate`` (never champion), ``champion`` (the pointer of its slot), ``retired`` (was champion).
Writers serialize read/check/append/snapshot using a persistent OS-locked file.
A crashed process releases the OS lock; the lock file itself is never deleted.
Readers continue to replay the log and fail closed on a genuinely torn record.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .artifact import MAGIC, ArtifactIntegrityError, file_sha256, load_artifact

REGISTRY_SCHEMA = "rmf-registry/v1"
LOG_NAME = "registry_log.jsonl"
STATE_NAME = "registry.json"
LOCK_NAME = ".registry.lock"
LOCK_TIMEOUT_SECONDS = 30.0
SLOT_BUNDLE = "bundle"
KIND_ARTIFACT, KIND_BUNDLE = "artifact", "bundle"
STATUS_CANDIDATE, STATUS_CHAMPION, STATUS_RETIRED = "candidate", "champion", "retired"
ACTIONS = ("register", "promote", "rollback")


class RegistryError(RuntimeError):
    """A refused registry action or a damaged registry log."""


def slot_key(slot) -> str:
    """Canonical slot name: ``"bundle"`` or the bar size in seconds as ``%g`` text (``3600.0`` -> ``"3600"``)."""
    if isinstance(slot, str) and slot == SLOT_BUNDLE:
        return SLOT_BUNDLE
    try:
        bar = float(slot)
    except (TypeError, ValueError) as exc:
        raise RegistryError(f"a slot is a bar size in seconds or {SLOT_BUNDLE!r}, got {slot!r}") from exc
    if not (bar > 0 and bar < float("inf")):
        raise RegistryError(f"a slot is a positive bar size in seconds or {SLOT_BUNDLE!r}, got {slot!r}")
    return f"{bar:g}"


def _iso(ns: int) -> str:
    return datetime.fromtimestamp(int(ns) // 1_000_000_000, tz=timezone.utc).isoformat()


def _line_hash(line: bytes) -> str:
    return hashlib.sha256(line).hexdigest()


def _text(x, what: str) -> str:
    if not isinstance(x, str) or not x.strip():
        raise RegistryError(f"{what} must be a non-empty string")
    return x.strip()


class Registry:
    """File-based registry in the directory ``root`` (module docstring).  ``clock``: int64 UTC ns (default
    ``time.time_ns``).  Opening reads nothing and writes nothing; the directory and the log appear with the first
    ``register``."""

    def __init__(self, root: str | os.PathLike, *, clock: Callable[[], int] | None = None, require_gate: bool = False):
        if root is None or (isinstance(root, str) and not root):
            raise RegistryError("the registry directory must be given explicitly (there is no default location)")
        self.root = Path(root)
        self.log_path = self.root / LOG_NAME
        self.state_path = self.root / STATE_NAME
        self._clock = clock if clock is not None else time.time_ns
        self.require_gate = bool(require_gate)      # True: promote() refuses without a benchmark gate result

    @contextmanager
    def _writer_lock(self):
        """Bounded process-wide writer serialization on the local filesystem."""
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / LOCK_NAME
        # Do not unlink: a waiting writer might hold an open handle to the
        # previous inode. Windows byte-range locks may extend past EOF.
        with open(path, "a+b") as lock:
            deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
            if os.name == "nt":
                import msvcrt
                def acquire():
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                def release():
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                def acquire():
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                def release():
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            while True:
                try:
                    acquire()
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise RegistryError(f"{path}: writer lock unavailable") from exc
                    time.sleep(.025)
            try:
                yield
            finally:
                release()

    # ------------------------------------------------------------------ log
    def _read(self) -> tuple[list[dict], str]:
        """Every log record (verified chain) and the hash of the last line."""
        if not self.log_path.exists():
            return [], ""
        from . import security as SEC

        try:                               # bounded read (rmf.security.MAX_REGISTRY_LOG_BYTES)
            raw = SEC.read_bytes_bounded(self.log_path, SEC.MAX_REGISTRY_LOG_BYTES, "registry log")
        except SEC.UnsafeFile as exc:
            raise RegistryError(str(exc)) from None
        if raw and not raw.endswith(b"\n"):
            raise RegistryError(f"{self.log_path}: the last record is incomplete (torn write)")
        recs, prev = [], ""
        for i, line in enumerate(raw.split(b"\n")[:-1]):
            try:
                r = json.loads(line.decode("utf-8"))
            except ValueError as exc:
                raise RegistryError(f"{self.log_path}: record {i} is not JSON ({exc})") from exc
            if not isinstance(r, dict) or r.get("seq") != i or r.get("prev") != prev or r.get("action") not in ACTIONS:
                raise RegistryError(f"{self.log_path}: record {i} breaks the append-only chain (the log was edited)")
            recs.append(r)
            prev = _line_hash(line)
        return recs, prev

    @staticmethod
    def _replay(recs: list[dict]) -> dict:
        entries: dict[str, dict] = {}
        champions: dict[str, dict[str, str]] = {}
        was_champion: set[str] = set()
        for r in recs:
            if r["action"] == "register":
                e = dict(r["entry"])
                entries[e["id"]] = e
            else:
                e = entries[r["id"]]
                champions.setdefault(e["variant"], {})[e["slot"]] = e["id"]
                was_champion.add(e["id"])
        for e in entries.values():
            cur = champions.get(e["variant"], {}).get(e["slot"])
            e["status"] = (STATUS_CHAMPION if cur == e["id"] else STATUS_RETIRED if e["id"] in was_champion
                           else STATUS_CANDIDATE)
        return {"entries": entries, "champions": champions}

    def _state(self) -> tuple[dict, list[dict], str]:
        recs, head = self._read()
        try:
            return self._replay(recs), recs, head
        except (KeyError, TypeError) as exc:
            raise RegistryError(f"{self.log_path}: a record refers to an unknown entry or lacks a field ({exc!r})") from exc

    def _append(self, recs: list[dict], head: str, record: dict) -> dict:
        now = int(self._clock())
        rec = {"seq": len(recs), "prev": head, "at_ns": now, "at": _iso(now), **record}
        line = json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8") + b"\n"
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "ab") as f:              # append only; an earlier byte is never touched
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        self._write_snapshot()
        return rec

    def _write_snapshot(self) -> None:
        state, recs, head = self._state()
        snap = {"schema": REGISTRY_SCHEMA, "derived_from": LOG_NAME, "log_records": len(recs), "log_head": head,
                "champions": state["champions"], "entries": state["entries"]}
        fd, tmp = tempfile.mkstemp(dir=str(self.root), prefix=STATE_NAME + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                json.dump(snap, f, indent=1, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.state_path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    # ------------------------------------------------------------------ reading
    def entries(self) -> list[dict]:
        """Every registered entry with its current status, in registration order."""
        return sorted(self._state()[0]["entries"].values(), key=lambda e: e["registered_seq"])

    def entry(self, model_id: str) -> dict | None:
        return self._state()[0]["entries"].get(str(model_id))

    def log(self) -> list[dict]:
        """The log records, oldest first (chain verified)."""
        return self._read()[0]

    def champions(self) -> dict:
        """``{variant: {slot: id}}``."""
        return self._state()[0]["champions"]

    def current(self, variant: str, slot, *, verify: bool = False) -> dict | None:
        """The champion entry of ``(variant, slot)`` or None.  ``verify``: refuse (``RegistryError``) if its file changed."""
        state = self._state()[0]
        cid = state["champions"].get(str(variant), {}).get(slot_key(slot))
        if cid is None:
            return None
        e = state["entries"][cid]
        if verify:
            self._verify_files(e)
        return e

    def history(self, variant: str, slot) -> list[dict]:
        """The pointer moves of ``(variant, slot)``, oldest first (the promote / rollback log records)."""
        state, recs, _ = self._state()
        key = (str(variant), slot_key(slot))
        return [r for r in recs if r["action"] != "register"
                and (state["entries"][r["id"]]["variant"], state["entries"][r["id"]]["slot"]) == key]

    # ------------------------------------------------------------------ files
    @staticmethod
    def _describe(path: Path, variant: str | None) -> dict:
        """Identity of the file at ``path`` (an artifact or a bundle manifest), with integrity verification."""
        from . import bundle as B          # lazy: the bundle module imports the API (torch)

        if not path.is_file():
            raise RegistryError(f"{path}: no such file")
        with open(path, "rb") as f:
            head = f.read(len(MAGIC))
        if head == MAGIC:
            try:
                art = load_artifact(path)
            except ArtifactIntegrityError as exc:
                raise RegistryError(f"{path}: {exc}") from exc
            own = getattr(art, "variant", None) or (art.meta or {}).get("variant")
            out = {"id": art.model_id, "kind": KIND_ARTIFACT, "artifact_kind": art.kind,
                   "slot": slot_key(art.scope["supported"][0]["target_bar_seconds"]),
                   "bar_seconds": float(art.scope["supported"][0]["target_bar_seconds"]),
                   "core_version": getattr(art, "core_version", None) or (art.meta or {}).get("core_version"),
                   "code_version": (art.scope.get("versions") or {}).get("code"),
                   "parent_model_id": art.parent_model_id, "update_kind": art.update_kind, "members": None}
            derived = B.artifact_variant(art)
        else:
            try:
                b = B.load_bundle(path, verify=True)
            except B.BundleError as exc:
                raise RegistryError(f"{path}: neither an artifact nor a valid bundle manifest ({exc})") from exc
            own = b.variant
            out = {"id": b.bundle_id, "kind": KIND_BUNDLE, "artifact_kind": None, "slot": SLOT_BUNDLE, "bar_seconds": None,
                   "core_version": b.core_version or None, "code_version": b.manifest.get("package_version"),
                   "parent_model_id": None, "update_kind": None,
                   "members": [{"bar_seconds": m.bar_seconds, "model_id": mid, "path": p, "sha256": dg}
                               for m in b.members for mid, p, dg in zip(m.model_ids, m.paths, m.sha256)]}
            derived = None
        if variant is not None:
            variant = _text(variant, "variant")
            if own is not None and str(own) != variant:
                raise RegistryError(f"{path}: the file states variant {own!r}, the request {variant!r}")
        out["variant"] = variant if variant is not None else str(own) if own is not None else derived
        if out["variant"] is None:
            raise RegistryError(f"{path}: the file states no variant; pass variant=...")
        out["path"] = str(path.resolve())
        out["sha256"] = file_sha256(path)
        return out

    @staticmethod
    def _verify_files(entry: dict) -> None:
        """The registered file (and a bundle's member files) still exist with the registered digests."""
        files = [(entry["path"], entry["sha256"])] + [(m["path"], m["sha256"]) for m in entry.get("members") or []]
        for p, dg in files:
            if not os.path.isfile(p):
                raise RegistryError(f"{entry['id']}: registered file {p} is missing")
            if file_sha256(p) != dg:
                raise RegistryError(f"{entry['id']}: {p} changed since registration (digest mismatch); a registered "
                                    f"artifact is immutable")

    def verify(self, model_id: str) -> dict:
        """Re-check the files of a registered id; returns the entry or raises ``RegistryError``."""
        e = self.entry(model_id)
        if e is None:
            raise RegistryError(f"{model_id} is not registered")
        self._verify_files(e)
        return e

    # ------------------------------------------------------------------ actions
    def register(self, path: str | os.PathLike, *, variant: str | None = None, actor: str | None = None,
                 note: str | None = None) -> dict:
        """Record the artifact / bundle at ``path`` as a candidate and return its entry (module docstring)."""
        d = self._describe(Path(path), variant)
        with self._writer_lock():
            # File integrity is checked again after waiting for the lock.
            self._verify_files(d)
            return self._register_locked(d, actor=actor, note=note)

    def _register_locked(self, d: dict, *, actor, note) -> dict:
        state, recs, head = self._state()
        old = state["entries"].get(d["id"])
        if old is not None:
            if old["sha256"] != d["sha256"] or old["variant"] != d["variant"]:
                raise RegistryError(f"{d['id']} is already registered with another digest / variant; an id names one "
                                    f"immutable file")
            return old
        now = int(self._clock())
        entry = {**d, "registered_seq": len(recs), "registered_at_ns": now, "registered_at": _iso(now),
                 "registered_by": None if actor is None else _text(actor, "actor"), "note": note}
        self._append(recs, head, {"action": "register", "id": entry["id"], "actor": entry["registered_by"],
                                  "reason": note, "entry": entry})
        return {**entry, "status": STATUS_CANDIDATE}

    def _move(self, action: str, model_id: str, actor: str, reason: str) -> dict:
        actor, reason = _text(actor, "actor"), _text(reason, "reason")
        if not self.log_path.is_file():
            raise RegistryError(f"{model_id} is not registered")
        with self._writer_lock():
            return self._move_locked(action, model_id, actor, reason)

    def _move_locked(self, action: str, model_id: str, actor: str, reason: str) -> dict:
        state, recs, head = self._state()
        e = state["entries"].get(str(model_id))
        if e is None:
            raise RegistryError(f"{model_id} is not registered")
        cur = state["champions"].get(e["variant"], {}).get(e["slot"])
        if cur == e["id"]:
            raise RegistryError(f"{model_id} already is the champion of ({e['variant']}, {e['slot']})")
        if action == "rollback":
            if cur is None:
                raise RegistryError(f"({e['variant']}, {e['slot']}) has no champion to roll back from")
            if e["registered_seq"] > state["entries"][cur]["registered_seq"]:
                raise RegistryError(f"{model_id} was registered after the champion {cur}; moving forward is a promotion")
        self._verify_files(e)
        self._append(recs, head, {"action": action, "id": e["id"], "actor": actor, "reason": reason,
                                  "variant": e["variant"], "slot": e["slot"], "previous": cur,
                                  "was_champion": e["status"] == STATUS_RETIRED})
        return {**e, "status": STATUS_CHAMPION}

    def promote(self, model_id: str, actor: str, reason: str, *, gate: dict | None = None) -> dict:
        """Make ``model_id`` the champion of its ``(variant, slot)``; returns its entry (module docstring).

        ``gate`` (opt-in): a ``benchmark_ledger.promotion_gate`` result (optionally with ``mcs_included: bool`` from
        ``stat_tests.model_confidence_set``); a gate that does not promote, or a candidate outside the MCS, refuses."""
        if gate is None and self.require_gate:
            raise ValueError(f"promotion of {model_id} refused: this registry requires a benchmark gate (require_gate=True)")
        if gate is not None and (not isinstance(gate, dict) or gate.get("promote") is not True
                                 or gate.get("mcs_included", True) is not True):
            raise ValueError(f"promotion of {model_id} refused by the benchmark gate: {gate}")
        return self._move("promote", model_id, actor, reason)

    def rollback(self, model_id: str, actor: str, reason: str) -> dict:
        """Move the pointer of ``model_id``'s ``(variant, slot)`` back to this earlier registered entry."""
        return self._move("rollback", model_id, actor, reason)


STATUS_UNREGISTERED = "unregistered"


def candidate_entry(path: str | os.PathLike, *, variant: str | None = None) -> dict:
    """The entry ``Registry.register(path, variant=...)`` WOULD record for the artifact / bundle at ``path`` (id, kind,
    variant, slot, core / code version, file sha256, path, lineage, a bundle's members) with ``status = "unregistered"``.
    The file is loaded with integrity verification; no registry is opened and nothing is written.  ``rmf.update`` and
    ``rmf.adapt`` put it into their reports ("ready to register"); registering stays a separate act
    (:func:`register_candidate`, ``--register <registry dir>`` of their scripts)."""
    return {**Registry._describe(Path(path), variant), "status": STATUS_UNREGISTERED}


def register_candidate(registry_dir: str | os.PathLike, path: str | os.PathLike, *, variant: str | None = None,
                       actor: str | None = None, note: str | None = None) -> dict:
    """``Registry(registry_dir).register(path, ...)``: the file becomes a CANDIDATE.  Nothing here (or anywhere in the
    package) promotes; the champion pointers are not touched."""
    return Registry(registry_dir).register(path, variant=variant, actor=actor, note=note)


__all__ = ["Registry", "RegistryError", "slot_key", "REGISTRY_SCHEMA", "LOG_NAME", "STATE_NAME", "SLOT_BUNDLE",
           "STATUS_CANDIDATE", "STATUS_CHAMPION", "STATUS_RETIRED", "STATUS_UNREGISTERED", "candidate_entry",
           "register_candidate"]
