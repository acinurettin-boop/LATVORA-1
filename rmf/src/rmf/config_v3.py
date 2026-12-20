"""Read-only v3 view of a v1 config: the same keys grouped by role (no key renamed, no value changed).

``migrate_v1_to_v3(cfg)`` -> ``{"schema": "latvora-config/v3", "<Spec>": {"section.key": value, ...}, ...}`` with the
groups DataContract, EncoderSpec, CrossSectionSpec, DistributionHeadSpec, ObjectiveTrainSpec, CalibrationDecisionSpec
(+ ``Meta`` for schema / artifact / device keys). ``drop_inert=True`` leaves out the keys ``profiles._INERT`` lists as
having no effect (``to_v1`` restores them from the package defaults). ``to_v1(v3)`` rebuilds the nested v1 dict exactly.
Loading, hashing and training still read v1 only; this is a presentation / review layer.
"""
from __future__ import annotations

import copy
from typing import Mapping

SCHEMA = "latvora-config/v3"
GROUPS = ("DataContract", "EncoderSpec", "CrossSectionSpec", "DistributionHeadSpec", "ObjectiveTrainSpec",
          "CalibrationDecisionSpec", "Meta")
_SECTION = {"bars": "DataContract", "data": "DataContract", "label": "DataContract", "protocol": "DataContract",
            "feature": "EncoderSpec", "train": "ObjectiveTrainSpec", "hpo": "ObjectiveTrainSpec",
            "budget": "ObjectiveTrainSpec", "calibration": "CalibrationDecisionSpec",
            "update": "CalibrationDecisionSpec", "forecast": "CalibrationDecisionSpec"}
_XS = ("rel", "cross", "context", "cohort", "pair", "a_", "lead_lags", "k_attend", "xs_", "external", "loc_funding",
       "loc_signals", "query_", "r_target", "r_latent")
_HEAD = ("head_", "gmm", "mixture", "tail", "sqf", "regime", "sigma", "mu_bound", "shape_", "hybrid_shape",
         "variance_persistence", "drift_mode", "loc_mode", "termstruct", "slot_season")


def group_of(path: str) -> str:
    sec, _, key = path.partition(".")
    if sec == "net":
        if key.startswith(_XS):
            return "CrossSectionSpec"
        if key.startswith(_HEAD):
            return "DistributionHeadSpec"
        return "EncoderSpec"
    return _SECTION.get(sec, "Meta")


def _flat(cfg: Mapping, pre: str = "") -> dict:
    out = {}
    for k, v in cfg.items():
        p = f"{pre}{k}"
        if isinstance(v, Mapping) and not pre:
            out.update(_flat(v, p + "."))
        else:
            out[p] = copy.deepcopy(v)
    return out


def migrate_v1_to_v3(cfg: Mapping, *, drop_inert: bool = False) -> dict:
    inert = set()
    if drop_inert:
        from .profiles import _INERT
        inert = set(_INERT)
    out: dict = {"schema": SCHEMA, **{g: {} for g in GROUPS}}
    for p, v in _flat(cfg).items():
        if p not in inert:
            out[group_of(p)][p] = v
    return out


def to_v1(v3: Mapping) -> dict:
    if v3.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} document")
    flat = {p: copy.deepcopy(v) for g in GROUPS for p, v in v3.get(g, {}).items()}
    if not all(group_of(p) == g for g in GROUPS for p in v3.get(g, {})):
        raise ValueError("a key sits in the wrong group")
    from .config import load_defaults
    from .profiles import _INERT
    d = _flat(load_defaults())
    for p in _INERT:
        if p not in flat and p in d:
            flat[p] = d[p]
    out: dict = {}
    for p, v in flat.items():
        sec, dot, key = p.partition(".")
        if dot:
            out.setdefault(sec, {})[key] = v
        else:
            out[sec] = v
    return out
