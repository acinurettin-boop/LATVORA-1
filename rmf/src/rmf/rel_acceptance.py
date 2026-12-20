"""The REL acceptance policy: which market's relational loading a model may use, carried through every continuation
(independent).

Stage C (``rmf.relational.train_relational``) decides per market whether its loading ``xs.B[g]`` (and, with the hidden
term, its read-out ``xs.R[g]``) is fitted: the support rule (``train.rel_min_group_rows``, ``train.rel_min_group_days``)
and, with ``train.rel_forward_gate=true``, the forward-validated admission.  A market that is not fitted keeps a loading
of exactly 0, so its REL forecast is the SELF parent's.  A ZERO loading is not a FROZEN one: in a later warm start
(``adapt.fine_tune`` all / rel / core, ``update.incremental_update`` all / core, ``update.grow``,
``adapt.init_from_resolution``, their resumes, the facade ``rmf.latvora`` that calls them) the row receives the gradient
``xs_s * psi_m`` of every row with peers, so before this module a rejected market's loading could become non-zero again
without any new admission (``XsTerm._trainable`` is a non-persistent buffer that a freshly built network resets to "every
known market trainable", and nothing set it).

The policy
----------
``{"version": "rel-acceptance/1", "group_field": "calendar_id", "source": ..., "inferred": bool, "decided_in": model id |
None, "carried_from": model id | None, "rule": text, "markets": {value: {"status": ..., "evidence": {...}}}}``

* ``status``: ``"admitted"`` (fitted in the final stage-C fit), ``"rejected"`` (supported, refused by the forward gate),
  ``"unsupported"`` (below the support rule) and, only in an inferred policy, ``"not_admitted"`` (the artifact does not say
  which of the two).  A market of the vocabulary that the policy does not name (``adapt.extend_vocabulary`` appended it)
  is not admitted either.
* ``source``: ``"stage_c"`` (written by stage C with the evidence that decided it: rows / days counted, the thresholds,
  the gate's pooled difference, SE and decision); ``"admitted_list"`` (inferred from the stored
  ``configs["relational"]["forward_gate"]["admitted"]`` of an artifact written before this module); ``"nonzero_loading"``
  (inferred: every market with a non-zero loading or read-out is admitted, every zero one is not).
* Where: the artifact header's ``meta["rel_acceptance"]`` (:data:`META_KEY`).  ``meta`` is outside the model id, so the
  release artifacts keep their ids; the policy is nevertheless a function of what the id covers -- stage C's decision is a
  deterministic function of its parent and data (with the gate on, the admitted list is also in ``configs``), and a child
  carries its parent's policy unchanged, its ``parent_model_id`` being part of its id.

What it does (:func:`pin_hooks`; ``trainer.prepare_fit`` installs it when the warm start's lineage carries a policy --
:func:`attach` puts it there): every row of ``xs.B`` / ``xs.R`` of a market that is not admitted, and row 0 (UNKNOWN), is
PINNED at its stored value -- the module's trainable mask freezes it (``XsTerm.set_trainable_groups``: no gradient, so it
does not enter the gradient-norm clip either) and after every optimiser step, at the start and after a resume the rows of
the network AND of the EMA shadow are restored from the stored tensors, so neither AdamW's decoupled weight decay nor its
moment state nor the averaging can move them.  When no market is admitted the shared trunk of the hidden term
(``xs.trunk.*``, read by nobody while every read-out row is 0) is pinned as well.  The child artifact carries the same
policy (``carried_from`` = the parent's id).  Re-admission -- the only way to change a decision -- is a new stage-C run
(``relational.train_relational`` with ``train.rel_forward_gate=true``) on a SELF base, which writes a new policy.
"""
from __future__ import annotations

import copy
from typing import Callable, Mapping, Sequence

import numpy as np
import torch

POLICY_VERSION = "rel-acceptance/1"
META_KEY = "rel_acceptance"             # artifact header meta (outside the model id)
LINEAGE_KEY = "rel_acceptance"          # trainer.train(lineage=...): the policy the warm start enforces
ADMITTED, REJECTED, UNSUPPORTED, NOT_ADMITTED = "admitted", "rejected", "unsupported", "not_admitted"
STATUSES = (ADMITTED, REJECTED, UNSUPPORTED, NOT_ADMITTED)
SOURCES = ("stage_c", "admitted_list", "nonzero_loading")
XS_ROWS = ("xs.B", "xs.R", "xs.loc_B", "xs.loc_C")              # the code-indexed tensors of the relational block
TRUNK_PREFIX = "xs.trunk."
NO_VOCAB_NOTE = "the artifact records no vocabulary: markets are named by code"
CODE_PREFIX = "code:"                # market key of a policy inferred without a vocabulary (schema v1)
RULE = ("rows of xs.B / xs.R / xs.loc_B of every market that is not 'admitted' (and row 0, UNKNOWN) are pinned at their stored "
        "values in every warm start (no gradient; restored after every optimiser step in the network and the EMA "
        "shadow); a market of the vocabulary that the policy does not name is not admitted; with no admitted market the "
        "hidden term's trunk is pinned too; only a new stage-C run (train_relational, forward gate) changes a decision")


class AcceptanceError(ValueError):
    """A policy that cannot be read (unknown version or status, wrong field)."""


def _group_field(net_cfg: Mapping) -> str:
    from .xs import group_field

    return group_field(str(net_cfg.get("rel_group", "calendar")))


def has_relational(art) -> bool:
    """The artifact holds the relational loading ``xs.B``."""
    return "xs.B" in getattr(art, "tensors", {})


def validate(policy: Mapping) -> dict:
    """A checked copy of ``policy`` (:class:`AcceptanceError` otherwise)."""
    if not isinstance(policy, Mapping) or policy.get("version") != POLICY_VERSION:
        raise AcceptanceError(f"REL acceptance policy: version must be {POLICY_VERSION!r}, got "
                              f"{policy.get('version') if isinstance(policy, Mapping) else policy!r}")
    if policy.get("source") not in SOURCES:
        raise AcceptanceError(f"REL acceptance policy: source must be one of {SOURCES}, got {policy.get('source')!r}")
    markets = policy.get("markets")
    if not isinstance(markets, Mapping):
        raise AcceptanceError("REL acceptance policy: 'markets' must map market values to {status, evidence}")
    for m, rec in markets.items():
        if not isinstance(rec, Mapping) or rec.get("status") not in STATUSES:
            raise AcceptanceError(f"REL acceptance policy: market {m!r} has status "
                                  f"{rec.get('status') if isinstance(rec, Mapping) else rec!r}; one of {STATUSES}")
    return copy.deepcopy(dict(policy))


def _base(field: str, source: str, inferred: bool, decided_in, markets: dict) -> dict:
    return {"version": POLICY_VERSION, "group_field": field, "source": source, "inferred": bool(inferred),
            "decided_in": decided_in, "carried_from": None, "rule": RULE, "markets": markets}


def stage_c_policy(*, names: Mapping[int, str], field: str, trained: Sequence[bool], supported: Sequence[bool],
                   counts: Sequence[int], min_rows: int, day_counts: Sequence[int] | None = None, min_days: int = 0,
                   gate: Mapping | None = None, base_model_id: str | None = None) -> dict:
    """The policy stage C writes: per market code ``g >= 1`` of ``names`` -- ``admitted`` iff fitted in the final fit
    (``trained[g]``), ``rejected`` iff supported but not fitted (the gate refused it), else ``unsupported``; the evidence
    is the support counts with their thresholds and, with the gate, the market's pooled held-out statistic and decision."""
    markets = {}
    for g in sorted(int(k) for k in names if int(k) >= 1):
        status = ADMITTED if bool(trained[g]) else (REJECTED if bool(supported[g]) else UNSUPPORTED)
        ev = {"rows_counted": int(counts[g]), "min_group_rows": int(min_rows), "supported": bool(supported[g])}
        if day_counts is not None:
            ev.update(days_counted=int(day_counts[g]), min_group_days=int(min_days))
        if gate is not None:
            m = (gate.get("markets") or {}).get(names[g])
            keys = ("pooled", "fitted_folds", "decision", "admitted",
                    "matched_live_minus_self", "live_minus_lag", "placebo_accepted")
            ev["gate"] = None if m is None else {k: m[k] for k in keys if k in m}
            ev["gate_mode"] = gate.get("mode", "rolling")
            if "placebo_days" in gate:
                ev["placebo_days"] = gate["placebo_days"]
        markets[str(names[g])] = {"status": status, "evidence": ev}
    pol = _base(field, "stage_c", False, None, markets)
    pol["base_model_id"] = base_model_id
    return pol


def infer_policy(art) -> dict | None:
    """The policy of an artifact that does not store one (None without ``xs.B``): from the stored admitted list of the
    forward gate when the artifact has one (``source="admitted_list"``: those markets admitted, every other one
    ``not_admitted``), else from the tensors (``source="nonzero_loading"``: a market whose loading row or read-out row
    holds a non-zero value is admitted).  ``inferred=True`` either way."""
    if not has_relational(art):
        return None
    field = _group_field(art.configs["net"])
    vocab = (art.cat_vocab or art.configs.get("cat_vocab") or {}).get(field)
    B = np.asarray(art.tensors["xs.B"])
    R = np.asarray(art.tensors["xs.R"]) if "xs.R" in art.tensors else None
    L = np.asarray(art.tensors["xs.loc_B"]) if "xs.loc_B" in art.tensors else None
    C = np.asarray(art.tensors["xs.loc_C"]) if "xs.loc_C" in art.tensors else None
    values = list(vocab) if vocab is not None else [f"{CODE_PREFIX}{g}" for g in range(1, B.shape[0])]
    stored = ((art.configs.get("relational") or {}).get("forward_gate") or {}).get("admitted")
    markets = {}
    for g, v in enumerate(values, start=1):
        if g >= B.shape[0]:
            break
        nz = (bool(np.any(B[g] != 0)) or (R is not None and bool(np.any(R[g] != 0)))
              or (L is not None and bool(np.any(L[g] != 0)))
              or (C is not None and bool(np.any(C[g] != 0))))
        if stored is not None:
            st = ADMITTED if v in set(stored) else NOT_ADMITTED
            ev = {"inferred_from": "configs.relational.forward_gate.admitted", "loading_nonzero": nz}
        else:
            st = ADMITTED if nz else NOT_ADMITTED
            ev = {"inferred_from": "loading rows (non-zero = admitted)", "loading_nonzero": nz}
        markets[str(v)] = {"status": st, "evidence": ev}
    if vocab is None:                       # schema v1 without a recorded vocabulary: codes, not values
        for rec in markets.values():
            rec["evidence"]["note"] = NO_VOCAB_NOTE
    return _base(field, "admitted_list" if stored is not None else "nonzero_loading", True, art.model_id, markets)


def policy_of(art) -> dict | None:
    """The artifact's policy: the stored one (``meta[META_KEY]``, validated; ``decided_in`` filled with the artifact's own id
    when stage C wrote it), else :func:`infer_policy`.  None for an artifact without the relational loading."""
    if not has_relational(art):
        return None
    stored = (getattr(art, "meta", None) or {}).get(META_KEY)
    if stored is None:
        return infer_policy(art)
    pol = validate(stored)
    if pol.get("decided_in") is None:
        pol["decided_in"] = art.model_id
    return pol


def carried(policy: Mapping, parent_model_id: str) -> dict:
    """The parent's policy as a child carries it (decisions unchanged; ``carried_from`` = the parent's id)."""
    pol = validate(policy)
    pol["carried_from"] = parent_model_id
    return pol


def attach(lineage: dict, art) -> dict | None:
    """Put the parent artifact's policy into a warm start's ``lineage`` (``trainer.train``): ``lineage[LINEAGE_KEY]`` (the
    trainer pins by it) and ``lineage["meta"][META_KEY]`` (the child carries it).  No-op (None) for a parent without the
    relational loading.  Returns the carried policy."""
    pol = policy_of(art)
    if pol is None:
        return None
    pol = carried(pol, art.model_id)
    lineage[LINEAGE_KEY] = pol
    lineage.setdefault("meta", {})[META_KEY] = pol
    return pol


def admitted_markets(policy: Mapping) -> list[str]:
    return sorted(m for m, rec in policy["markets"].items() if rec["status"] == ADMITTED)


def frozen_rows(policy: Mapping, values: Sequence[str]) -> np.ndarray:
    """``bool[len(values) + 1]``: True = the row is pinned (row 0 = UNKNOWN always; a value the policy does not admit).  A
    policy inferred from a schema-v1 artifact that records no vocabulary names its markets by code (``"code:<g>"``): those
    entries match by code (a v1 artifact's codes are the store's own)."""
    adm = set(admitted_markets(policy))
    # Older inferred v1 policies may omit the note. Only a wholly coded
    # vocabulary with no named-market evidence can use that legacy fallback.
    entries = policy["markets"]
    by_code = policy.get("inferred") and (
        all(rec.get("evidence", {}).get("note") == NO_VOCAB_NOTE for rec in entries.values())
        or (set(entries) == {f"{CODE_PREFIX}{g}" for g in range(1, len(entries) + 1)}
            and all(not rec.get("evidence") for rec in entries.values())))
    out = np.ones(len(values) + 1, dtype=bool)
    for g, v in enumerate(values, start=1):
        out[g] = (f"{CODE_PREFIX}{g}" if by_code else str(v)) not in adm
    return out


def check_rows_request(policy: Mapping, values: Sequence[str], rows_masks: Mapping[str, np.ndarray]) -> list[str]:
    """The markets a fine-tune's ``rows=`` asks to train in ``xs.B`` / ``xs.R`` although the policy pins them."""
    frozen = frozen_rows(policy, values)
    bad = set()
    for name, m in rows_masks.items():
        if name in XS_ROWS:
            for g in np.flatnonzero(np.asarray(m) & frozen[:len(m)]):
                bad.add("UNKNOWN" if g == 0 else str(values[g - 1]))
    return sorted(bad)


def pins_for(net: torch.nn.Module, policy: Mapping, values: Sequence[str]) -> tuple[dict, np.ndarray]:
    """``({tensor name: (param, frozen bool tensor over the first axis | None for the whole tensor, stored copy)},
    frozen rows)`` of a warm-started network ``net`` at its initial (= stored) values."""
    xs = getattr(net, "xs", None)
    if xs is None:
        return {}, np.zeros(0, dtype=bool)
    frozen = frozen_rows(policy, values)
    if frozen.shape[0] != int(xs.n_groups):
        raise AcceptanceError(f"the vocabulary of {policy.get('group_field')} has {frozen.shape[0] - 1} values, the "
                              f"network's relational block {int(xs.n_groups) - 1}")
    params = dict(net.named_parameters())
    pins = {}
    for name in XS_ROWS:
        if name in params:
            p = params[name]
            pins[name] = (p, torch.from_numpy(frozen).to(p.device), p.detach().clone())
    if not bool((~frozen[1:]).any()):        # nobody reads the trunk: its bytes stay too
        for name, p in params.items():
            if name.startswith(TRUNK_PREFIX):
                pins[name] = (p, None, p.detach().clone())
    return pins, frozen


def pin_hooks(hooks: Mapping[str, Callable], policy: Mapping, values: Sequence[str]) -> dict:
    """Trainer hooks (``fit_start`` / ``step_end``, the caller's own still run) that enforce ``policy`` on the run's
    network (module docstring).  ``values``: the run's vocabulary of the policy's field (code = position + 1)."""
    user_start, user_step = hooks.get("fit_start"), hooks.get("step_end")
    box: dict = {}

    def restore() -> None:
        run = box["run"]
        with torch.no_grad():
            for name, (param, frozen, ref) in box["pins"].items():
                if frozen is None:
                    param.copy_(ref)
                else:
                    param[frozen] = ref[frozen]
                if run.ema is not None:
                    sh = run.ema.shadow[name]
                    if frozen is None:
                        sh.copy_(ref.to(sh.device))
                    else:
                        sh[frozen.to(sh.device)] = ref[frozen].to(sh.device)

    def fit_start(run) -> None:
        # the stored values are the warm start's (init_tensors): read from the run's record, not from the network,
        # which a resume has already loaded from its checkpoint
        box["run"] = run
        pins, frozen = pins_for(run.net, policy, values)
        for name, (param, fr, _ref) in list(pins.items()):
            ref = torch.from_numpy(np.array(run.init_tensors[name], copy=True)).to(device=param.device, dtype=param.dtype)
            pins[name] = (param, fr, ref)
        box["pins"] = pins
        run.net.xs.set_trainable_groups(torch.from_numpy(~frozen))
        restore()
        if user_start is not None:
            user_start(run)

    def step_end(step) -> None:
        restore()
        if user_step is not None:
            user_step(step)

    return {**hooks, "fit_start": fit_start, "step_end": step_end}


def report(policy: Mapping | None, values: Sequence[str] | None = None) -> dict | None:
    """A short record for a report: source, inferred, admitted markets, pinned markets of the run's vocabulary."""
    if policy is None:
        return None
    out = {"version": policy["version"], "source": policy["source"], "inferred": bool(policy["inferred"]),
           "decided_in": policy.get("decided_in"), "carried_from": policy.get("carried_from"),
           "admitted": admitted_markets(policy)}
    if values is not None:
        fr = frozen_rows(policy, values)
        out["pinned"] = [str(v) for g, v in enumerate(values, start=1) if fr[g]]
    return out
