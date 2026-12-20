"""The network shape of the two release models (LATVORA-1-SELF and LATVORA-1-REL) for test fixtures (purge plan phase 2).

Shape = the structural keys that decide WHICH blocks the network builds and which head / mode it runs: family D, the
pooled head (L19) with structured location (L15), unit head scale (L16), zero drift (L21), the term-structure skip on the
query scalars (L17 ``termstruct_q``), the state-dependent shape (L32) and the own-return location path (L25); REL adds the
per-market relational term (L33: ``mode=relational``, ``rel=xs``, no context scale pool, ``data.xs_stats`` and the
extra scale features and the HAR state its ``gk`` / ``har1`` statistics read).  Sizes
(``mixture_k``, ``scale_hidden``, ...) and data / train keys are NOT part of the shape: a fixture keeps its own small
values.  ``tests/test_release_shape.py`` checks these values against ``rmf.profiles.release_profile`` for every release
bar size, so a fixture built from here is the release network at the fixture's sizes.

A test that still needs a shape removed by a later purge phase names it explicitly at the call site (the helpers'
``shape=`` / ``family=`` keywords, or a module constant such as ``PILOT_V2_NET``) -- never through a default.
"""
from __future__ import annotations

SELF_NET = {"family": "D", "mode": "self", "head_shape": "pooled", "loc_mode": "structured", "head_scale": "unit",
            "drift_mode": "zero", "scale_skip": "termstruct_q", "shape_state": True, "loc_own": True}
REL_NET = {**SELF_NET, "mode": "relational", "rel": "xs", "context_pool": "none"}
SELF_DATA = {"xs_stats": False}
REL_DATA = {"xs_stats": True}
# the relational statistics read the extra scale features (``gk``) and the HAR state (``har1``) -- feature keys every
# release profile carries
SELF_FEATURE: dict = {}
REL_FEATURE = {"vol_estimator": "yang_zhang", "extra_scale_features": True, "calendar_har": True}
VARIANTS = ("self", "rel")


def _variant(mode: str) -> str:
    v = {"self": "self", "rel": "rel", "relational": "rel", "xs": "rel"}.get(str(mode))
    if v is None:
        raise ValueError(f"release shape: unknown variant {mode!r} (self | rel)")
    return v


def net_section(mode: str = "self") -> dict:
    """The structural ``net`` keys of the release variant (``self`` / ``rel``; ``relational`` is accepted for ``rel``)."""
    return dict(REL_NET if _variant(mode) == "rel" else SELF_NET)


def data_section(mode: str = "self") -> dict:
    """The structural ``data`` keys of the release variant (the relational statistics of the batch)."""
    return dict(REL_DATA if _variant(mode) == "rel" else SELF_DATA)


def feature_section(mode: str = "self") -> dict:
    """The ``feature`` keys the release variant needs (REL: the inputs of the ``gk`` / ``har1`` statistics)."""
    return dict(REL_FEATURE if _variant(mode) == "rel" else SELF_FEATURE)


def overrides(mode: str = "self") -> list[str]:
    """The shape as ``load_config(overrides=...)`` items (JSON values)."""
    import json

    out = [f"net.{k}={json.dumps(v)}" for k, v in net_section(mode).items()]
    out += [f"data.{k}={json.dumps(v)}" for k, v in data_section(mode).items()]
    return out + [f"feature.{k}={json.dumps(v)}" for k, v in feature_section(mode).items()]


def net_kwargs(mode: str = "self") -> dict:
    """The shape as ``NetConfig(**...)`` keyword arguments."""
    return net_section(mode)
