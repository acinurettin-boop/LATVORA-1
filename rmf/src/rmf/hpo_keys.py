"""Keys that may not be searched, with the reason.

A searched key must leave the scored record set, the scored quantity and the metric equal for every trial; otherwise the
trials are not comparable.  One table for ``rmf.hpo`` (which refuses a search space holding such a key) and
``rmf.profiles.hpo_space`` (which publishes the table next to the release search space).  A name ending in ``.`` is a
prefix (every key of that section).  Standard library only: importing this module pulls neither torch nor optuna.
"""
from __future__ import annotations

NON_SEARCHABLE: dict[str, str] = {
    "schema_version": "not a hyper-parameter",
    "train.seed": "seeds are the replication axis of the study (argument `seeds`)",
    "device.": "not a hyper-parameter",
    "hpo.": "not a hyper-parameter",
    "bars.": "changes the data, not the model",
    "label.": "changes the label definition, i.e. the scored quantity",
    "data.eval_dh": "changes the scored (d, h) grid",
    "data.row_stride": "changes the selection anchor set (use train.row_stride to thin the training anchors only)",
    "data.anchor_mode": "changes the selection anchor set",
    "data.event_anchor_max": "changes the selection anchor set",
    "feature.vol_halflife_bars": "changes the PROTOCOL §8 standardiser of the score",
    "feature.vol_floor": "changes the PROTOCOL §8 standardiser of the score",
    "feature.vol_warmup_bars": "changes which rows are scored",
    "calibration.weights_version": "the weight table of the objective is fixed (hpo.objective_weights)",
    # ---- Cross-option validation -------------------------------------------------------------------------
    "data.delays": "changes the trained and scored delay set (the queries a trial is asked)",
    "feature.vol_estimator": "changes the volatility the model's scale is expressed in and which estimator the PROTOCOL "
                             "§8 standardiser is separated from (a contract of the member, not a knob)",
    "net.loc_mode": "structural key: the location contract of the release (L15)",
    "net.head_scale": "structural key: the unit-variance shape of the release (L16)",
    "net.head_shape": "structural key: the pooled head of the release (L19)",
    "net.drift_mode": "structural key: no constant directional bet (L21)",
    "net.family": "structural key: the model family",
    "net.mode": "structural key: the variant (SELF / REL) is not a hyper-parameter",
    "net.rel": "structural key: the definition of the relational term (L33); REL is admitted by its forward gate",
    "net.rel_stats": "structural key: the definition of the relational statistics (pre-registered)",
    "net.rel_group": "structural key: the definition of the relational group",
    "net.rel_min_peers": "structural key: the definition of the relational support",
    "net.rel_fresh_bars": "structural key: the definition of a fresh peer bar",
    "net.context_pool": "structural key: the context path of the variant",
    "calibration.": "the release is uncalibrated and calibration is fitted on the scored slice: searching it would tune "
                    "the metric on its own rows",
    "train.selection_stride": "selection key: changes the rows the objective is computed on",
    "train.selection_forward_blocks": "selection key: changes the forward window and the rows available for selection",
    "train.selection_max_rows": "selection key: changes the rows the objective is computed on",
    "train.selection_weights": "selection key: changes which weights the objective scores",
    "protocol.": "the seal policy is a contract of the deployment, not a hyper-parameter",
    "artifact.": "the artifact schema is a serving contract, not a hyper-parameter",
    "forecast.": "the serving scope is a contract, not a hyper-parameter",
    "feature.ladder": "input block: admitted by a pre-registered check, not searched",
    "feature.rv_store": "input block: admitted by a pre-registered check, not searched",
    "feature.funding_table": "input block: admitted by a pre-registered check, not searched",
}

# the simplicity order of the one-standard-error rule of the objective sel_dense_forward (rmf.hpo.complexity_key)
SIMPLICITY_ORDER = [
    "n_params (fewer first)",
    "number of searched keys whose value differs from the base config (fewer first)",
    "key by key in sorted key order: 0 for the base value, else 1 + the value's position in its choices list; for a range "
    "the distance from the base value (|log ratio| on a log scale, else the absolute difference)",
    "config_hash (lower)", "trial number (lower)",
]


def non_searchable_reason(key: str) -> str | None:
    """The reason ``key`` may not be searched, or ``None`` when it may."""
    for bad, why in NON_SEARCHABLE.items():
        if key == bad or (bad.endswith(".") and key.startswith(bad)):
            return why
    return None
