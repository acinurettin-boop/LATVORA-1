"""Selection sCRPS with a spread estimated from previously matured outcomes."""
import math

import numpy as np

from . import calibration

MIN_MATURE_ROWS = 8
SPREAD_BOUNDS = (math.exp(-0.6), math.exp(0.6))


def forward_spread_per_dh(rows, per_dh, prepared, fit_span):
    """Keep the raw score on unsupported folds. Replace only rows with a prior scale fit."""
    result = dict(per_dh)
    if not rows or not len(rows["asof"]):
        return result
    asof = np.asarray(rows["asof"], dtype=np.int64)
    delay, horizon = np.asarray(rows["d"]), np.asarray(rows["h"])
    available = rows.get("label_avail")
    if available is None:
        available = calibration.stack_label_available(prepared, rows["sid"], asof, delay, horizon)
    available = np.asarray(available, dtype=np.int64)
    weights, means, scales, targets = (np.asarray(rows[key], dtype=np.float64)
                                       for key in ("w", "mu", "sigma", "z"))
    edges = calibration.forward_block_edges(fit_span)
    for query, raw in per_dh.items():
        if not math.isfinite(raw):
            continue
        cell = (delay == query[0]) & (horizon == query[1])
        count = int(cell.sum())
        if count <= MIN_MATURE_ROWS:
            continue
        gate = calibration._forward_gate_cell(weights[cell], means[cell], scales[cell], targets[cell], asof[cell],
                                              available[cell], edges, *SPREAD_BOUNDS, "crps", MIN_MATURE_ROWS)
        if gate["n_check"]:
            change = gate["holdout_crps_after"] - gate["holdout_crps_before"]
            result[query] = raw + change * gate["n_check"] / count
    return result
