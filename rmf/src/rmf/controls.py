"""Training controls: progress callbacks, step checkpoints, cooperative cancellation and pinned artifact time.
Standard library only.

    from rmf.controls import TrainControls, TrainingCancelled
    c = TrainControls(on_progress=print, should_stop=lambda: flag.is_set(), checkpoint_every_steps=200)
    rep = rmf.latvora.train("SELF", 3600.0, ..., controls=c)       # or trainer.train(..., controls=c)

One object, honoured by every fit path: ``trainer.train`` (and resume), ``relational.train_relational`` (stage C),
``update.incremental_update``, ``adapt.fine_tune``, ``adapt.init_from_resolution`` / ``train_new_resolution``,
``hpo.run_study`` / ``rerank_clean`` (every trial), the facade ``rmf.latvora`` and ``LatvoraFamily.fit_payload``.  A
call without controls (``controls=None``) runs exactly as before: no event, no poll, the same tensors, ids and bytes.
Nested calls (the facade's REL steps, an update's training, an HPO trial) share the controls of the outermost call that
gave them; a call that gives none inherits the active ones.

Progress events (``on_progress(event)``; a plain dict, schema :data:`PROGRESS_SCHEMA`)
----------------------------------------------------------------------------------------
Every event carries every key of :data:`EVENT_KEYS` (``None`` where it does not apply):

    schema              "latvora-progress/v1"
    phase               one of PHASES (below)
    epoch               the epoch the event belongs to, 1-based (None outside the epoch loop)
    step                optimizer steps of the run so far (resume continues the count)
    step_in_epoch       steps of the current epoch done
    steps_per_epoch     steps of the current epoch
    stage               "A" | "B" (train.stage_a_epochs > 0) | None
    train_loss          mean training loss of the current epoch so far (the epoch's at "epoch_end")
    train_loss_recent   "train_step" only: mean training loss of about the last 50 steps, across epoch boundaries
    selection_score     the selection score of the last finished epoch (stage C: REL on its selection rows)
    best_score          the best selection score so far
    elapsed_s           seconds since the outermost controlled call started (wall clock; never enters a result)
    checkpoint_written  True iff this event follows a checkpoint written by this step / epoch end
    checkpoint          path of that checkpoint, else None
    out_dir             the run directory of the fit that emitted the event (None: no directory)

Phases: "prepare" (data and anchors ready), "fit_start", "train_step" (every ``progress_every_steps`` steps),
"selection" (a selection pass starts), "epoch_end", "stage_boundary", "calibration", "finalize" (the final files are
about to be written; nothing can stop the run after it), "relational_cache", "relational_gate", "relational_fit",
"relational_selection", "update_scoring", "hpo_trial" (extra key ``trial``).  A finished call returns its report; there
is no "done" event.

Errors (all are :class:`TrainingStopped`, NOT ``trainer.TrainingError``: a cancel is not a failure)
--------------------------------------------------------------------------------------------------
* :class:`TrainingCancelled` (``code = "LATVORA_CANCELLED"``): ``should_stop()`` returned True.
* :class:`ControlCallbackError` (``code = "LATVORA_CONTROL_CALLBACK_FAILED"``): ``on_progress`` or ``should_stop`` raised;
  ``.callback`` names it, ``.cause`` (and ``__cause__``) is the exception.

Both stop the run through the same path and carry ``phase``, ``checkpoint`` (the newest resumable checkpoint file, or
None), ``out_dir``, ``resumable`` (True: the same call with ``resume=True`` -- facade: ``rmf.latvora.resume`` --
continues and gives the uninterrupted result bit for bit on deterministic CPU; False: nothing was kept, the directory is
empty or absent, and the same call from scratch gives that result) and ``last_event`` (the last event emitted, or None).
No artifact, ``training.json``, report or registry entry of a stopped call exists, partial or whole, and no temporary
file is left behind.

Deterministic CPU (``train.deterministic=true``)
-----------------------------------------------
The trainer switches on ``torch.use_deterministic_algorithms`` and sets ONE intra-op thread on CPU (process-wide, as
before), so the result does not depend on the machine's core count.  Same seed + same inputs + same code then give the
same tensors and model id, in one process and across processes; the artifact FILE differs only in its header's
``created_at`` (wall clock, outside the model id) -- pinned by ``created_at`` above, the bytes are identical (tested
across two processes that asked for 7 and 3 threads).  ``scope.versions`` also records the code's git identity, so the
bytes are identical for the same commit and working-tree diff.  Without ``train.deterministic`` nothing is promised
across thread counts (measured on the release core, CPU, this machine: the same model id with 1, 4 and 16
threads -- a measurement, not a guarantee); the two settings have different config hashes, hence different ids.

``should_stop`` is polled before every optimizer step and inside every long non-step phase (each batch of a selection
pass, the placebo audit, the calibration fit, every batch of stage C's base cache and scoring, every L-BFGS evaluation,
every fold of the forward gate, the scoring passes of update / fine-tune, every HPO trial).
"""
from __future__ import annotations

import contextlib
import contextvars
import math
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Iterator, Mapping

PROGRESS_SCHEMA = "latvora-progress/v1"
PHASES = ("prepare", "fit_start", "train_step", "selection", "epoch_end", "stage_boundary", "calibration", "finalize",
          "relational_cache", "relational_gate", "relational_fit", "relational_selection", "update_scoring", "hpo_trial")
EVENT_KEYS = ("schema", "phase", "epoch", "step", "step_in_epoch", "steps_per_epoch", "stage", "train_loss",
              "train_loss_recent", "selection_score", "best_score", "elapsed_s", "checkpoint_written", "checkpoint", "out_dir")
CODE_CANCELLED = "LATVORA_CANCELLED"
CODE_CALLBACK = "LATVORA_CONTROL_CALLBACK_FAILED"


class TrainingStopped(Exception):
    """A controlled fit stopped before it finished (module docstring).  Not a ``TrainingError``."""
    code = "LATVORA_STOPPED"

    def __init__(self, message: str, *, phase: str | None = None, checkpoint: str | None = None,
                 out_dir: str | None = None, resumable: bool = False, last_event: Mapping | None = None):
        super().__init__(message)
        self.phase = phase
        self.checkpoint = checkpoint
        self.out_dir = out_dir
        self.resumable = bool(resumable)
        self.last_event = None if last_event is None else dict(last_event)

    def to_dict(self) -> dict:
        return {"code": self.code, "message": str(self), "phase": self.phase, "checkpoint": self.checkpoint,
                "out_dir": self.out_dir, "resumable": self.resumable, "last_event": self.last_event}


class TrainingCancelled(TrainingStopped):
    """``should_stop()`` returned True."""
    code = CODE_CANCELLED


class ControlCallbackError(TrainingStopped):
    """``on_progress`` or ``should_stop`` raised; ``callback`` names it, ``cause`` is the exception."""
    code = CODE_CALLBACK

    def __init__(self, message: str, *, callback: str, cause: BaseException, **kw):
        super().__init__(message, **kw)
        self.callback = callback
        self.cause = cause

    def to_dict(self) -> dict:
        return {**super().to_dict(), "callback": self.callback, "cause": f"{type(self.cause).__name__}: {self.cause}"}


def _check_iso(value: str) -> str:
    try:
        dt = datetime.fromisoformat(str(value))
    except ValueError as exc:
        raise ValueError(f"TrainControls.created_at must be an ISO-8601 time, got {value!r}") from exc
    if dt.tzinfo is None:
        raise ValueError(f"TrainControls.created_at must carry a time zone, got {value!r}")
    return str(value)


@dataclass(frozen=True)
class TrainControls:
    """The run-time controls of a fit (module docstring).  None of them enters a config hash or a model id.

    ``on_progress``: called with every event dict.  ``should_stop``: polled; True stops the run (:class:`TrainingCancelled`).
    ``checkpoint_every_steps``: step checkpoints (``last.pt`` in two generations) every N optimizer steps; ``None`` =
    ``train.ckpt_every_steps`` of the config (default 0 = only at epoch ends).  Unlike that config key this one is not
    part of the run's identity: the same training with and without it has the same model id (tested).
    ``progress_every_steps``: a ``train_step`` event every N steps (other phases always emit).  ``created_at``: a
    tz-aware ISO-8601 time written as the artifact's ``created_at`` instead of the wall clock -- the only field of an
    artifact file that differs between two identical trainings, so with it the artifact BYTES are identical too."""
    on_progress: Callable[[dict], Any] | None = None
    should_stop: Callable[[], Any] | None = None
    checkpoint_every_steps: int | None = None
    progress_every_steps: int = 1
    created_at: str | None = None

    def __post_init__(self):
        for name in ("on_progress", "should_stop"):
            v = getattr(self, name)
            if v is not None and not callable(v):
                raise TypeError(f"TrainControls.{name} must be callable or None")
        c = self.checkpoint_every_steps
        if c is not None and (isinstance(c, bool) or not isinstance(c, int) or c < 0):
            raise ValueError(f"TrainControls.checkpoint_every_steps must be an integer >= 0 or None, got {c!r}")
        p = self.progress_every_steps
        if isinstance(p, bool) or not isinstance(p, int) or p < 1:
            raise ValueError(f"TrainControls.progress_every_steps must be an integer >= 1, got {p!r}")
        if self.created_at is not None:
            _check_iso(self.created_at)


class _Session:
    """The live state of one controlled call (shared by its nested calls)."""

    def __init__(self, controls: TrainControls):
        self.controls = controls
        self.t0 = time.monotonic()
        self.last_event: dict | None = None
        self.stopped = False
        self.selection_score: float | None = None
        self.best_score: float | None = None

    # -- events --------------------------------------------------------------------------------------------------------
    def emit(self, phase: str, **fields) -> None:
        if phase not in PHASES:
            raise ValueError(f"unknown progress phase {phase!r}")
        if "selection_score" in fields and fields["selection_score"] is not None:
            self.selection_score = _num(fields["selection_score"])
        if "best_score" in fields and fields["best_score"] is not None:
            self.best_score = _num(fields["best_score"])
        ev = {k: None for k in EVENT_KEYS}
        ev.update(schema=PROGRESS_SCHEMA, phase=phase, checkpoint_written=False,
                  selection_score=self.selection_score, best_score=self.best_score)
        for k, v in fields.items():
            ev[k] = _num(v) if k in ("train_loss", "train_loss_recent", "selection_score", "best_score") else v
        ev["checkpoint_written"] = bool(ev["checkpoint_written"])
        ev["elapsed_s"] = time.monotonic() - self.t0
        self.last_event = ev
        cb = self.controls.on_progress
        if cb is None or self.stopped:
            return
        try:
            cb(dict(ev))
        except Exception as exc:  # noqa: BLE001 - any exception of the caller's callback stops the run safely
            self.stopped = True
            raise ControlCallbackError(f"on_progress raised {type(exc).__name__}: {exc} (phase {phase})",
                                       callback="on_progress", cause=exc, phase=phase,
                                       last_event=ev) from exc

    def wants_step(self, step: int) -> bool:
        return self.controls.on_progress is not None and int(step) % int(self.controls.progress_every_steps) == 0

    # -- cancel --------------------------------------------------------------------------------------------------------
    def poll(self, phase: str) -> None:
        fn = self.controls.should_stop
        if fn is None or self.stopped:
            return
        try:
            stop = bool(fn())
        except Exception as exc:  # noqa: BLE001
            self.stopped = True
            raise ControlCallbackError(f"should_stop raised {type(exc).__name__}: {exc} (phase {phase})",
                                       callback="should_stop", cause=exc, phase=phase,
                                       last_event=self.last_event) from exc
        if stop:
            self.stopped = True
            raise TrainingCancelled(f"cancelled by should_stop() (phase {phase})", phase=phase,
                                    last_event=self.last_event)


def _num(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return f if math.isfinite(f) else None


_ACTIVE: contextvars.ContextVar[_Session | None] = contextvars.ContextVar("rmf_train_controls", default=None)


def active() -> _Session | None:
    """The session of the controlled call running in this context (None: no controls)."""
    return _ACTIVE.get()


@contextlib.contextmanager
def session(controls: TrainControls | None) -> Iterator[_Session | None]:
    """Make ``controls`` the active controls for the body.  ``None``: the outer session stays (or none); the same object
    as the outer session's: that session is reused (one clock, one last event)."""
    if controls is not None and not isinstance(controls, TrainControls):
        raise TypeError(f"controls must be a rmf.controls.TrainControls or None, got {type(controls).__name__}")
    outer = _ACTIVE.get()
    if controls is None or (outer is not None and outer.controls is controls):
        yield outer
        return
    token = _ACTIVE.set(_Session(controls))
    try:
        yield _ACTIVE.get()
    finally:
        _ACTIVE.reset(token)


def poll(phase: str) -> None:
    """Raise :class:`TrainingCancelled` when the active controls ask to stop (no-op without controls)."""
    s = _ACTIVE.get()
    if s is not None:
        s.poll(phase)


def emit(phase: str, **fields) -> None:
    """Emit a progress event through the active controls (no-op without controls)."""
    s = _ACTIVE.get()
    if s is not None:
        s.emit(phase, **fields)


def wants_step(step: int) -> bool:
    """True iff a ``train_step`` event is due at this step (no controls: False -- nothing is built)."""
    s = _ACTIVE.get()
    return s is not None and s.wants_step(step)


def checkpoint_every(config_value: int) -> int:
    """The step-checkpoint cadence of a run: the active ``checkpoint_every_steps`` when it is set, else the config's."""
    s = _ACTIVE.get()
    if s is not None and s.controls.checkpoint_every_steps is not None:
        return int(s.controls.checkpoint_every_steps)
    return int(config_value)


def created_at() -> str | None:
    """The pinned artifact time of the active controls (None: the wall clock)."""
    s = _ACTIVE.get()
    return None if s is None else s.controls.created_at


def last_event() -> dict | None:
    s = _ACTIVE.get()
    return None if s is None or s.last_event is None else dict(s.last_event)


__all__ = ["CODE_CALLBACK", "CODE_CANCELLED", "ControlCallbackError", "EVENT_KEYS", "PHASES", "PROGRESS_SCHEMA",
           "TrainControls", "TrainingCancelled", "TrainingStopped", "active", "checkpoint_every", "created_at", "emit",
           "last_event", "poll", "session", "wants_step"]
