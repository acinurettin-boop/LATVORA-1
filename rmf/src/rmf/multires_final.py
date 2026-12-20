"""Conservative routed multi-resolution final ensemble candidate.

The single-final training runner historically exported only its last native
resolution although all earlier stages had completed. This module packages the
existing *immutable* per-resolution seed artifacts into one logical serving
candidate, routing each admissible delay/horizon to one trained native resolution.

A stage's REL seeds are either Stage-C children of its SELF seeds or jointly
trained XS REL models (the Full Hybrid default, ``train.rel_stage = "joint"``).
A Stage-C stage is REL only when every seed's original Stage-C market policy
admits all its nonempty markets; a rejected or unsupported REL market keeps SELF
for the entire stage. A joint stage is REL: the joint fit has no SELF parent and
no Stage-C gate, so its SELF seeds are optional and unused, and every seed must
be a native joint XS REL with an active relational loading and the stage's
native scope. Joint and Stage-C seeds are never mixed in one stage. No new model
is trained, no performance gain is assumed, and neither a registry pointer nor
the pre-existing single-final is overwritten.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

from . import bundle as B
from .artifact import KIND_NET, load_artifact


class MultiResolutionFinalError(ValueError):
    pass


def _range(art) -> tuple[float, float]:
    e = art.scope["supported"][0]
    bar = float(e["target_bar_seconds"])
    if not (math.isfinite(bar) and bar > 0):
        raise MultiResolutionFinalError("invalid trained bar size")
    rng = art.scope.get("dh_range")
    if art.scope.get("scope_mode") != "range" or not isinstance(rng, Mapping):
        raise MultiResolutionFinalError("native routing requires a trained range-scope artifact")
    lo, hi = int(rng["h_min"]), int(rng["h_max"])
    if not 1 <= lo <= hi:
        raise MultiResolutionFinalError("invalid native trained horizon range")
    return bar * lo, bar * hi


def _rel_admitted(rel, parent) -> bool:
    if rel.kind != KIND_NET or B.artifact_variant(rel) != "REL" or rel.parent_model_id != parent.model_id:
        raise MultiResolutionFinalError("REL/SELF artifact lineage or variant is not valid")
    if rel.configs.get("net", {}).get("rel") != "xs":
        raise MultiResolutionFinalError("REL has no trained XS relation branch")
    if (rel.scope.get("supported") != parent.scope.get("supported") or
            rel.scope.get("dh_range") != parent.scope.get("dh_range") or
            rel.scope.get("scope_mode") != parent.scope.get("scope_mode")):
        raise MultiResolutionFinalError("REL/SELF native forecast scope does not match")
    pol = (rel.meta or {}).get("rel_acceptance") or {}
    groups = pol.get("markets") or {}
    if groups and all(isinstance(m, Mapping) and m.get("status") == "admitted" for m in groups.values()):
        import numpy as np

        active = any(bool(np.any(rel.tensors[key])) for key in ("xs.B", "xs.R", "xs.loc_B", "xs.loc_C")
                     if key in rel.tensors)
        if not active:
            raise MultiResolutionFinalError("admitted REL has no active relational loading")
    return bool(pol.get("version") == "rel-acceptance/1" and
                pol.get("source") == "stage_c" and not pol.get("inferred") and
                groups and all(isinstance(m, Mapping) and m.get("status") == "admitted"
                               for m in groups.values()))


def _is_joint_rel(art) -> bool:
    """A jointly trained REL: trained from scratch with its XS branch (no SELF parent, no Stage-C step)."""
    return (art.kind == KIND_NET and B.artifact_variant(art) == "REL" and art.parent_model_id is None
            and art.configs.get("train", {}).get("rel_stage") == "joint")


def _joint_rel_checked(rel_arts, expected_seeds: int) -> tuple[float, float, float]:
    """``(bar, lo, hi)`` of a stage of jointly trained REL seeds, after its checks."""
    import numpy as np

    if len({a.model_id for a in rel_arts}) != expected_seeds:
        raise MultiResolutionFinalError("REL seeds must be independent model IDs")
    for a in rel_arts:
        if a.configs.get("net", {}).get("rel") != "xs":
            raise MultiResolutionFinalError("REL has no trained XS relation branch")
        if not any(bool(np.any(a.tensors[key])) for key in ("xs.B", "xs.R", "xs.loc_B", "xs.loc_C") if key in a.tensors):
            raise MultiResolutionFinalError("jointly trained REL has no active relational loading")
    first = rel_arts[0]
    lo, hi = _range(first)
    bar = float(first.scope["supported"][0]["target_bar_seconds"])
    if any(_range(a) != (lo, hi) or a.scope.get("supported") != first.scope.get("supported") for a in rel_arts[1:]):
        raise MultiResolutionFinalError("REL seed horizon contracts disagree")
    return bar, lo, hi


def make_multires_final(stages: Sequence[Mapping], out_path, *, expected_seeds: int = 3) -> dict:
    """Create a verified native-resolution bundle without changing any parent.

    Stage: {"id": "1d", "self": [three paths], "rel": [three paths]}.
    The final bar sizes are read from native artifacts; no asserted label or
    user-provided routing size can substitute for their scope. Every stage
    must carry the same number of seeds and have a native range-scope.
    """
    if (isinstance(expected_seeds, bool) or not isinstance(expected_seeds, int)
            or expected_seeds < 1):
        raise MultiResolutionFinalError("expected_seeds must be a positive integer")
    if not isinstance(stages, (list, tuple)) or len(stages) < 2:
        raise MultiResolutionFinalError("at least two completed native resolutions are required")
    out = Path(out_path)
    if out.exists():
        raise FileExistsError("final candidate manifest already exists; no overwrite")
    selections = []
    all_paths = set()
    seen_bars = set()
    seen_names = set()
    for stage in stages:
        if not isinstance(stage, Mapping):
            raise MultiResolutionFinalError("each stage must be a mapping")
        name = stage.get("id")
        if not isinstance(name, str) or not name or name in seen_names:
            raise MultiResolutionFinalError("duplicate or missing stage id")
        seen_names.add(name)
        self_paths = stage.get("self")
        rel_paths = stage.get("rel")
        if not isinstance(rel_paths, (list, tuple)) or len(rel_paths) != expected_seeds:
            raise MultiResolutionFinalError("each stage needs exactly the expected number of SELF and REL seeds")
        rel_paths = [Path(p).resolve() for p in rel_paths]
        rel_arts = [load_artifact(p) for p in rel_paths]
        joint = [_is_joint_rel(a) for a in rel_arts]
        if any(joint) and not all(joint):
            raise MultiResolutionFinalError("a stage mixes jointly trained and Stage-C REL seeds")
        joint = all(joint)
        if joint and not self_paths:
            self_paths = []                     # a joint stage has no SELF parent; its SELF seeds are optional
        elif not isinstance(self_paths, (list, tuple)) or len(self_paths) != expected_seeds:
            raise MultiResolutionFinalError("each stage needs exactly the expected number of SELF and REL seeds")
        self_paths = [Path(p).resolve() for p in self_paths]
        for p in (*self_paths, *rel_paths):
            if p in all_paths:
                raise MultiResolutionFinalError("duplicate model artifact path across stages")
            all_paths.add(p)
        self_arts = [load_artifact(p) for p in self_paths]
        if any(a.kind != KIND_NET or B.artifact_variant(a) != "SELF" for a in self_arts):
            raise MultiResolutionFinalError("SELF seeds must be native neural SELF artifacts")
        if self_arts and len({a.model_id for a in self_arts}) != expected_seeds:
            raise MultiResolutionFinalError("SELF seeds must be independent model IDs")
        if joint:
            bar, lo, hi = _joint_rel_checked(rel_arts, expected_seeds)
        else:
            lo, hi = _range(self_arts[0])
            bar = float(self_arts[0].scope["supported"][0]["target_bar_seconds"])
        if bar in seen_bars:
            raise MultiResolutionFinalError("two stages claim the same native resolution")
        seen_bars.add(bar)
        if any(_range(a) != (lo, hi) or
               float(a.scope["supported"][0]["target_bar_seconds"]) != bar for a in self_arts):
            raise MultiResolutionFinalError("SELF seed horizon contracts disagree")
        if any(float(a.scope["supported"][0]["target_bar_seconds"]) != bar for a in rel_arts):
            raise MultiResolutionFinalError("REL resolution differs from its SELF parent")
        if joint:
            admitted = True                     # the joint fit is the REL model itself: no Stage-C gate to read
        else:
            try:
                admitted = all([_rel_admitted(rel, base) for rel, base in zip(rel_arts, self_arts)])
            except (KeyError, TypeError) as exc:
                raise MultiResolutionFinalError("invalid Stage-C REL acceptance policy") from exc
        choice = "REL" if admitted else "SELF"
        selected = rel_paths if admitted else self_paths
        selections.append({"stage": name, "bar_seconds": bar,
                           "native_min": lo, "native_max": hi,
                           "variant": choice,
                           "artifact_paths": [str(p) for p in selected],
                           "rel_admitted": admitted,
                           "rel_route": "joint" if joint else "stage_c"})
    selections.sort(key=lambda a: a["bar_seconds"])
    routes = []
    for i, entry in enumerate(selections):
        next_bar = selections[i + 1]["bar_seconds"] if i + 1 < len(selections) else None
        if next_bar is not None:
            if entry["native_max"] < next_bar or selections[i + 1]["native_min"] != next_bar:
                raise MultiResolutionFinalError("trained horizons leave a gap between resolutions")
        # Keep the finer member's native range for queries the coarser member cannot express exactly.
        routes.append({"bar_seconds": entry["bar_seconds"],
                       "h_min_seconds": entry["native_min"], "h_max_seconds": entry["native_max"]})
    paths = [entry["artifact_paths"] for entry in selections]
    bid = B.make_bundle(paths, out, rule=B.COARSEST_NATIVE_RULE, routing=routes)
    loaded = B.load_bundle(out, verify=True)
    if loaded.bundle_id != bid or len(loaded.members) != len(selections):
        raise MultiResolutionFinalError("new candidate bundle integrity verification failed")
    return {"schema": "latrova/multires-final-candidate/v1",
            "bundle": str(out), "bundle_id": bid,
            "model_kind": "routed_multi_resolution_seed_ensemble",
            "resolutions": [entry["stage"] for entry in selections],
            "stages": selections, "routing": routes,
            "quality_validated": False, "promoted": False,
            "explanation": "coarsest exact native delay and horizon; REL for jointly trained XS seeds, or when all "
                           "seed Stage-C policies admit"}
