"""The frozen public surface of the LATVORA-1 release (``PUBLIC_API.md``) as a machine-readable snapshot.

    snapshot() -> dict                 the surface as the code defines it now
    load_committed() -> dict           the committed snapshot (``rmf/_data/public_api.json``, shipped with the package)
    diff(a, b) -> list[str]            what differs (empty = identical)
    write(path=None)                   regenerate the committed file (``python rmf/scripts/public_api.py --write``)

What is frozen: for every public module (:data:`MODULES`) the names of its ``__all__``; for each function its signature
(parameter names, kinds and default values); for each class its constructor signature, its public methods and their
signatures (dataclasses: their fields); for each constant its value (dictionaries: their keys).  Plus the schema names
with their versions (:func:`schemas`), every refusal / reason code (:func:`codes`) and the deprecation registry
(``rmf.deprecation.REGISTRY``).  ``tests/test_public_api.py`` fails when any of it changes and the committed file was not
regenerated with it; the release rule (``PUBLIC_API.md`` "Compatibility") says which changes are allowed in which kind
of release.

Standard library only at import; :func:`snapshot` imports the public modules (no torch).
"""
from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
from pathlib import Path
from typing import Any

PUBLIC_API_SCHEMA = "latvora-public-api/v1"
SNAPSHOT_FILE = Path(__file__).resolve().parent / "_data" / "public_api.json"
# the modules whose __all__ is the public surface (the facade and the contracts it names)
MODULES = ("rmf.latvora", "rmf.bars_contract", "rmf.quantile_calibration",
           "rmf.deprecation", "rmf.controls", "rmf.decision", "rmf.relative_head")
# constants whose VALUE is not frozen (prose that may be corrected in a PATCH release): only their type and keys are
TEXT_CONSTANTS = {"rmf.latvora.EVIDENCE", "rmf.bars_contract.REASONS"}


def _default(v) -> Any:
    if v is inspect.Parameter.empty:
        return "<required>"
    if isinstance(v, (str, int, float, bool, type(None))):
        return v
    return repr(v)


def _signature(obj) -> list[dict] | str:
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return "<no signature>"
    return [{"name": p.name, "kind": p.kind.name, "default": _default(p.default)} for p in sig.parameters.values()]


def _constant(qual: str, v) -> dict:
    if qual in TEXT_CONSTANTS:
        return {"type": type(v).__name__, **({"keys": sorted(str(k) for k in v)} if isinstance(v, dict) else {})}
    if isinstance(v, dict):
        return {"type": "dict", "keys": sorted(str(k) for k in v)}
    if isinstance(v, (str, int, float, bool, type(None))):
        return {"type": type(v).__name__, "value": v}
    if isinstance(v, bytes):
        return {"type": "bytes", "value": v.decode("latin-1")}
    if isinstance(v, (tuple, list, frozenset, set)):
        vals = sorted(v, key=repr) if isinstance(v, (set, frozenset)) else list(v)
        return {"type": type(v).__name__, "value": [x if isinstance(x, (str, int, float, bool)) else repr(x) for x in vals]}
    return {"type": type(v).__name__}


def _class(cls) -> dict:
    out: dict = {"kind": "class", "init": _signature(cls), "methods": {}}
    if dataclasses.is_dataclass(cls):
        out["fields"] = [f.name for f in dataclasses.fields(cls)]
    for name, member in sorted(vars(cls).items()):
        if name.startswith("_"):
            continue
        if isinstance(member, (staticmethod, classmethod)):
            out["methods"][name] = {"binding": type(member).__name__, "signature": _signature(member.__func__)}
        elif inspect.isfunction(member):
            out["methods"][name] = {"binding": "instance", "signature": _signature(member)}
        elif isinstance(member, property):
            out["methods"][name] = {"binding": "property"}
    if issubclass(cls, BaseException):
        out["bases"] = [b.__name__ for b in cls.__mro__[1:] if b is not object]
    return out


def _module(name: str) -> dict:
    mod = importlib.import_module(name)
    names = getattr(mod, "__all__", None)
    if names is None:
        raise AssertionError(f"{name} has no __all__ (every public module lists its public names)")
    out = {}
    for n in sorted(names):
        obj = getattr(mod, n)
        if inspect.isclass(obj):
            out[n] = _class(obj)
        elif inspect.isfunction(obj) or inspect.isbuiltin(obj):
            out[n] = {"kind": "function", "signature": _signature(obj)}
        else:
            out[n] = {"kind": "constant", **_constant(f"{name}.{n}", obj)}
    return out


def schemas() -> dict:
    """Every schema / format name of the contract with its version (a name never changes: a new version is a new name)."""
    from . import (bars_contract, controls, decision, deprecation, feedback, forecast_key, latvora,  # noqa: F401
                   profiles, quantile_calibration, relative_head)

    return {
        "evidence": latvora.EVIDENCE_SCHEMA, "bars_contract": bars_contract.BARS_SCHEMA,
        "facade_report": latvora.FACADE_SCHEMA, "profile": profiles.PROFILE_SCHEMA, "hpo_space": profiles.HPO_SPACE_SCHEMA,
        "fine_tune_space": profiles.FINE_TUNE_SPACE_SCHEMA,
        "quantile_calibration": quantile_calibration.QUANTILE_CALIBRATION_SCHEMA,
        "quantile_calibration_method": quantile_calibration.CALIBRATION_METHOD,
        "recalibration_method": quantile_calibration.RECALIBRATION_METHOD, "feedback": feedback.FEEDBACK_SCHEMA,
        "progress": controls.PROGRESS_SCHEMA, "public_api": PUBLIC_API_SCHEMA,
        "artifact_schema_external": profiles.EXTERNAL_KEYS["artifact.schema"],
        "forecast_key": forecast_key.KEY_SCHEMA,                       # 1.1: latvora-forecast/v1 field forecast_key
        "quantile_guard_method": quantile_calibration.GUARD_METHOD,    # 1.9: coverage-conditional offsets
        "decision": decision.DECISION_SCHEMA, "net_probability_calibration": decision.PROBABILITY_SCHEMA,
        "decision_calibration": decision.DECISION_CALIBRATION_SCHEMA,
        "net_expected_calibration": decision.EXPECTED_SCHEMA,          # 1.9: cost-aware decision surface
        "relative_head": relative_head.RELATIVE_HEAD_SCHEMA,           # cohort-relative location head
    }


def codes() -> dict:
    """Every stable refusal / reason code: the adapter's, the model statuses it turns into ``LATVORA_<status>``, the
    input-contract reasons, the calibrator's and the training controls'."""
    from . import bars_contract, controls
    from .forecast import DISTRIBUTION_ERROR_CODES, STATUS_CODES

    return {
        "status": sorted(f"LATVORA_{s}" for s in STATUS_CODES if s != "OK"),
        "bars_contract": sorted(bars_contract.REASONS),
        "forecast_distribution": sorted(DISTRIBUTION_ERROR_CODES),
        "model_core": sorted({"LATVORA_TRAINING_INVALID", "LATVORA_TRAINING_EMPTY_FOLD",
                              "LATVORA_PREDICTION_INVALID", "LATVORA_FORECAST_SCHEMA_INVALID", "LATVORA_CALIBRATION_INVALID",
                              "LATVORA_CALIBRATION_EMPTY_FOLD", "LATVORA_CALIBRATION_NONFINITE",
                              "LATVORA_READOUT_NONFINITE", "LATVORA_READOUT_SINGULAR", "LATVORA_READOUT_CLOCK_INVALID",
                              "LATVORA_TRAINING_GRADIENT_NONFINITE", "LATVORA_TRAINING_LOSS_NONFINITE",
                              "LATVORA_TRAINING_PREDICTION_INVALID", "LATVORA_TRAINING_SCORE_NONFINITE",
                              "LATVORA_TRAINING_SCALE_INVALID", "LATVORA_READOUT_SCALE_INVALID"}),
        "decision": sorted({"DECISION_CALIBRATION_HASH_MISMATCH", "DECISION_CALIBRATION_INVALID",
                            "DECISION_CALIBRATION_NONFINITE", "DECISION_CALIBRATION_SINGULAR",
                            "DECISION_COST_INVALID", "DECISION_COST_MISMATCH", "DECISION_HOLDOUT_INVALID",
                            "DECISION_METHOD_UNSUPPORTED", "DECISION_SCALE_INVALID", "DECISION_SHAPE_INVALID",
                            "DECISION_SIDES_INVALID", "DECISION_THRESHOLD_INVALID", "DECISION_VALUE_INVALID"}),
        "quantile_calibration": sorted({"CALIBRATION_EVIDENCE_INVALID", "CALIBRATION_EVIDENCE_INSUFFICIENT",
                                        "CALIBRATION_METHOD_UNSUPPORTED", "CALIBRATION_HASH_MISMATCH",
                                        "CALIBRATION_LEVELS_MISMATCH", "RECALIBRATE_ROWS_INSUFFICIENT"}),
        "controls": sorted({controls.CODE_CANCELLED, controls.CODE_CALLBACK, _checkpoint_code()}),
    }


def _checkpoint_code() -> str:
    """``trainer.CheckpointError.code`` (a resume from an unusable checkpoint; imports the trainer)."""
    from .trainer import CheckpointError

    return str(CheckpointError.code)


def snapshot() -> dict:
    from . import __version__
    from .deprecation import registry_snapshot

    return {"schema": PUBLIC_API_SCHEMA, "release_line": __version__.split(".")[0],
            "modules": {m: _module(m) for m in MODULES}, "schemas": schemas(), "codes": codes(),
            "deprecations": registry_snapshot()}


def load_committed(path=None) -> dict:
    return json.loads(Path(path or SNAPSHOT_FILE).read_text(encoding="utf-8"))


def _walk(a, b, path: str, out: list) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append(f"+ {path}/{k}")
            elif k not in b:
                out.append(f"- {path}/{k}")
            else:
                _walk(a[k], b[k], f"{path}/{k}", out)
    elif a != b:
        out.append(f"~ {path}: {json.dumps(a)[:160]} -> {json.dumps(b)[:160]}")


def diff(committed: dict, current: dict) -> list[str]:
    """Differences committed -> current: ``+`` added, ``-`` removed, ``~`` changed."""
    out: list[str] = []
    _walk(json.loads(json.dumps(committed)), json.loads(json.dumps(current)), "", out)
    return out


def write(path=None) -> Path:
    p = Path(path or SNAPSHOT_FILE)
    p.write_text(json.dumps(snapshot(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return p


__all__ = ["PUBLIC_API_SCHEMA", "SNAPSHOT_FILE", "MODULES", "snapshot", "schemas", "codes", "load_committed", "diff",
           "write"]
