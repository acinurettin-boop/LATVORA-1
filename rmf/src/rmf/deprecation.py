"""Deprecation of public names (the release rule of ``PUBLIC_API.md``: a public name is removed only in a MAJOR release,
and only after it was marked deprecated in at least one earlier release).

    @deprecated(since="1.1.0", remove_in="2.0.0", replacement="rmf.latvora.new_name")
    def old_name(...): ...

    deprecate_name(module, "OLD_CONSTANT", since=..., remove_in=..., replacement=...)   # a module attribute

What the marker does
--------------------
* every CALL of a decorated function (or instantiation of a decorated class) emits ``DeprecationWarning`` naming the
  release it was deprecated in, the release it will be removed in and the replacement; the wrapped object keeps its
  signature (``functools.wraps``; ``inspect.signature`` follows ``__wrapped__``), so the public-API snapshot still records
  the real parameters;
* the name is entered in :data:`REGISTRY` (``qualified name -> record``), which ``rmf.public_api.snapshot`` writes into
  the machine-readable snapshot.  A deprecated name therefore cannot appear or disappear without the snapshot test
  noticing;
* ``remove_in`` must be a later MAJOR version than ``since`` (``2.0.0`` after ``1.x``): removal in a MINOR or PATCH
  release is refused when the marker is applied.

A module attribute (a constant) cannot warn on access without changing the module's type; :func:`deprecate_name` installs
a module ``__getattr__`` hook only if the module has none, and only for names that are then REMOVED from the module's
namespace (the value lives in the hook), so ``from module import OLD`` warns too.

Standard library only (no numpy / torch).
"""
from __future__ import annotations

import functools
import re
import sys
import types
import warnings
from dataclasses import asdict, dataclass
from typing import Any, Callable

_SEMVER = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Deprecation:
    """One deprecated public name."""
    name: str                       # qualified name: "<module>.<qualname>"
    kind: str                       # "function" | "class" | "attribute"
    since: str                      # the release that first marks it deprecated
    remove_in: str                  # the MAJOR release that may remove it (not earlier)
    replacement: str | None         # what to use instead (a qualified name or a sentence); None = no replacement
    reason: str

    def message(self) -> str:
        repl = f"; use {self.replacement}" if self.replacement else "; it has no replacement"
        why = f" ({self.reason})" if self.reason else ""
        return (f"{self.name} is deprecated since {self.since} and will be removed in {self.remove_in}{repl}{why}")

    def to_dict(self) -> dict:
        return asdict(self)


REGISTRY: dict[str, Deprecation] = {}


class DeprecationRuleError(ValueError):
    """A deprecation marker that breaks the release rule (bad version text, removal before the next MAJOR)."""


def _version(text: str, what: str) -> tuple[int, int, int]:
    m = _SEMVER.match(str(text))
    if not m:
        raise DeprecationRuleError(f"{what} must be a MAJOR.MINOR.PATCH version, got {text!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _check_rule(since: str, remove_in: str) -> None:
    s, r = _version(since, "since"), _version(remove_in, "remove_in")
    if r[0] <= s[0] or r[1:] != (0, 0):
        raise DeprecationRuleError(f"remove_in={remove_in!r} must be a later MAJOR release X.0.0 than since={since!r} "
                                   "(a public name is removed only in a MAJOR release, one release after it was deprecated)")


def _record(name: str, kind: str, since: str, remove_in: str, replacement: str | None, reason: str) -> Deprecation:
    _check_rule(since, remove_in)
    rec = Deprecation(name=name, kind=kind, since=str(since), remove_in=str(remove_in),
                      replacement=None if replacement is None else str(replacement), reason=str(reason or ""))
    old = REGISTRY.get(name)
    if old is not None and old != rec:
        raise DeprecationRuleError(f"{name} is already marked deprecated with other terms: {old}")
    REGISTRY[name] = rec
    return rec


def deprecated(*, since: str, remove_in: str, replacement: str | None = None, reason: str = "") -> Callable:
    """Decorator marking a public function or class deprecated (module docstring)."""

    def mark(obj):
        name = f"{obj.__module__}.{obj.__qualname__}"
        if isinstance(obj, type):
            rec = _record(name, "class", since, remove_in, replacement, reason)
            init = obj.__init__

            @functools.wraps(init)
            def __init__(self, *a, **kw):
                warnings.warn(rec.message(), DeprecationWarning, stacklevel=2)
                init(self, *a, **kw)

            obj.__init__ = __init__
            obj.__deprecated__ = rec
            return obj
        if not callable(obj):
            raise TypeError("@deprecated applies to functions and classes; use deprecate_name for an attribute")
        rec = _record(name, "function", since, remove_in, replacement, reason)

        @functools.wraps(obj)
        def wrapper(*a, **kw):
            warnings.warn(rec.message(), DeprecationWarning, stacklevel=2)
            return obj(*a, **kw)

        wrapper.__deprecated__ = rec
        return wrapper

    return mark


def deprecate_name(module: str | types.ModuleType, attribute: str, *, since: str, remove_in: str,
                   replacement: str | None = None, reason: str = "") -> Deprecation:
    """Mark the module attribute ``attribute`` deprecated: it is moved into a module ``__getattr__`` hook that warns on
    every access (module docstring)."""
    mod = sys.modules[module] if isinstance(module, str) else module
    store = mod.__dict__.setdefault("__deprecated_values__", {})
    if attribute not in mod.__dict__ and attribute not in store:
        raise AttributeError(f"{mod.__name__} has no attribute {attribute!r}")
    rec = _record(f"{mod.__name__}.{attribute}", "attribute", since, remove_in, replacement, reason)
    if attribute in mod.__dict__:
        store[attribute] = mod.__dict__.pop(attribute)
    hook = mod.__dict__.get("__getattr__")
    if hook is not None and not getattr(hook, "_rmf_deprecation_hook", False):
        raise DeprecationRuleError(f"{mod.__name__} defines its own __getattr__; mark the attribute by hand")
    if hook is None:
        def __getattr__(name: str, _mod=mod) -> Any:
            vals = _mod.__dict__.get("__deprecated_values__", {})
            if name in vals:
                warnings.warn(REGISTRY[f"{_mod.__name__}.{name}"].message(), DeprecationWarning, stacklevel=2)
                return vals[name]
            raise AttributeError(f"module {_mod.__name__!r} has no attribute {name!r}")

        __getattr__._rmf_deprecation_hook = True
        mod.__getattr__ = __getattr__
    return rec


def registry_snapshot() -> list[dict]:
    """The registered deprecations, sorted by name (the ``deprecations`` section of the public-API snapshot)."""
    return [REGISTRY[k].to_dict() for k in sorted(REGISTRY)]


__all__ = ["Deprecation", "DeprecationRuleError", "REGISTRY", "deprecated", "deprecate_name", "registry_snapshot"]
