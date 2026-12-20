"""Update gate, trainable set and parent anchor.

Synthetic panels only; CPU; tiny family D networks.  Under test:

* ``update.gate="strict"`` (default) preserves the decisions and numerical results of the original update,
  the parent file keeps its bytes, and no artifact is written when the parent is kept;
* the paired, time-clustered statistic of the ``"se"`` gate against ``scripts/dense_diagnostic.cells_score_se`` and a
  hand-computed example; the decision rule;
* ``gate="se"`` on panels with a known generator: a stationary panel keeps the parent, a panel with a level shift promotes
  the child, the forgetting tolerance refuses a child that damages the old block;
* ``update.trainable="core"`` changes only the explicit tensors; ``update.anchor_l2`` very large keeps the child at the
  parent.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from rmf import artifact as art
from rmf import trainer, update
from rmf.bars import validate_bars
from rmf.calibration import ProtocolWeights
from rmf.config import iso_to_ns, load_config
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import T0_NS, make_async_bars
from rmf.update import UpdateError, incremental_update
from test_release_identity import LIFECYCLE_REFERENCE, _assert_numbers, assert_reference_tensors, reference_tensors
from test_update import SPANS as U_SPANS
from test_update import WEIGHTS as U_WEIGHTS
from test_update import PILOT_V2 as U_PILOT
from test_update import _cfg as u_cfg
from test_update import _store as u_store

DAY = 86400.0
DAY_NS = int(DAY * 1e9)
PANEL = "P-GATE"
WEIGHTS = ProtocolWeights({(PANEL, 0, 1): 1.0, (PANEL, 0, 3): 1.0, (PANEL, 1, 1): 1.0})
SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-07-01T00:00:00+00:00",
         "validation_start": "2015-07-01T00:00:00+00:00", "validation_end": "2015-09-01T00:00:00+00:00"}
SHIFT = "2015-07-01T00:00:00+00:00"                                   # the level shift: the end of the parent's training
SPANS = dict(new_start="2015-09-01T00:00:00+00:00", new_end="2016-05-01T00:00:00+00:00",
             old_eval_start=SPLIT["validation_start"], old_eval_end=SPLIT["validation_end"])
OLD_REGIME = dict(old_eval_start="2015-03-01T00:00:00+00:00", old_eval_end="2015-06-01T00:00:00+00:00")
N_SEEDS = 20
BLOCK_DAYS = 5                                                      # time blocks no shorter than the longest label (4 bars)

# Golden values of the reference update of ``test_update`` (in-memory store, config path "<memory>") computed on the code
# Reference run (CPU, deterministic; Windows 11, torch of the repository root.venv): ``_fingerprint`` below.
GOLDEN_STRICT = {
    "parent_model_id": "bf6d72922250fca571dd55fd06f286aa49c472ace9beb162db69b6888677a777",
    "child_model_id": "b1854c833782f99e2ead1ae7f1f1dd678776ed8e7a3221f33f5d78f0a148851a",
    "outcome": "updated",
    "history": [0.5861734319094359, 0.5786592259036047, 0.5741790430932497, 0.5731229717750429],
    "old": [0.5625185255459538, 0.565179891785756],
    "new": [0.5861734319094359, 0.5731229717750429],
    "child_configs": "a4f745b89fcc98e783fc2758e0d4f045f4b90b51ccd8105ebf02a0e685c165e4",
    "report": "6a2496e9b219841c48c52d0ddfcb7ce42b7918c8712ff62eff46ef795cb8c74f",
    "kept_outcome": "parent_kept",
    "kept_artifact": False,
    "kept_report": "59a2988c21426fd6d858dd2e200124519e04beae06c3f9ec7ecedf4303ea50ce",
    "parent_unchanged": True,
}


# ----------------------------------------------------------------------------------------------------- helpers
def _stable(d):
    """An update report without what legitimately differs between two runs (paths, wall times, the device's memory, the
    digest of the parent FILE: its header holds the creation time and the code identity)."""
    drop = {"duration_s", "timings", "out_dir", "parent_path", "artifact_path", "device_report", "wall_s", "parent_sha256"}
    if isinstance(d, dict):
        return {k: _stable(v) for k, v in sorted(d.items()) if k not in drop}
    if isinstance(d, list):
        return [_stable(v) for v in d]
    return d


def _digest(d) -> str:
    return hashlib.sha256(json.dumps(_stable(d), sort_keys=True).encode("utf-8")).hexdigest()


def _fingerprint(root: Path) -> dict:
    """Parent, admitted update and refused update on the same synthetic store."""
    bars, inst = make_async_bars(4, 420, DAY, 7)
    store = u_store(bars, inst)
    # the golden pins the PILOT network of test_update (its ids and digests are of that model): asked for explicitly
    prep = trainer.train(u_cfg(command="train", shape=U_PILOT), root / "parent", device="cpu", weights=U_WEIGHTS, store=store)
    parent = root / "parent" / "model.rmf"
    sha = art.file_sha256(parent)
    kw = dict(device="cpu", weights=U_WEIGHTS, store=store, **U_SPANS)
    rep = incremental_update(parent, u_cfg(shape=U_PILOT), root / "u", **kw)
    kept = incremental_update(parent, u_cfg(shape=U_PILOT, update__lr=1e-30, update__epochs=2), root / "k", **kw)
    parent_artifact = art.load_artifact(parent)
    child = art.load_artifact(root / "u" / "model.rmf")
    assert parent_artifact.model_id == prep["model_id"] and child.model_id == rep.child_model_id
    return {"parent_model_id": prep["model_id"], "child_model_id": rep.child_model_id, "outcome": rep.outcome,
            "history": [e["selection_score"] for e in rep.history],
            "old": [rep.old_block_regression_check["before"]["score"], rep.old_block_regression_check["after"]["score"]],
            "new": [rep.new_validation_block["before"]["score"], rep.new_validation_block["after"]["score"]],
            "child_configs": child.configs, "child": child.tensors, "parent": parent_artifact.tensors,
            "report": _stable(json.loads((root / "u" / "update.json").read_text(encoding="utf-8"))),
            "kept_outcome": kept.outcome, "kept_artifact": (root / "k" / "model.rmf").exists(),
            "kept_report": _stable(json.loads((root / "k" / "update.json").read_text(encoding="utf-8"))),
            "parent_unchanged": art.file_sha256(parent) == sha}


def gate_cfg(command="update", **extra) -> dict:
    """The release shape at test size (self mode, pooled head, explicit scale skip) with the update keys."""
    exp = {
        "schema_version": "rmf-config/v1",
        "data": {"lookback": 16, "context_lookback": 16, "pair_window": 32, "min_observed": 8, "horizon_max": 3,
                 "eval_dh": [[0, 1], [0, 3], [1, 1]], "batch": 64, "horizons_per_step": 2, "delays": [0, 1], "row_stride": 1},
        "net": {"family": "D", "mode": "self", "d_model": 16, "heads": 2, "layers": 2, "r_latent": 4, "mixture_k": 4,
                "head_shape": "pooled", "loc_mode": "structured", "head_scale": "unit", "drift_mode": "zero",
                "scale_skip": "termstruct", "dropout": 0.0},
        "train": {"max_epochs": 6, "patience": 6, "warmup_steps": 5, "seed": 11, "deterministic": True, "lr": 3e-3,
                  "dedupe_bars": True},
        "update": {"lr": 3e-3, "epochs": 4, "replay_fraction": 0.5, "validation_fraction": 0.25},
        "label": {"span_slack_seconds": 0.0},
        "device": {"name": "cpu"},
        "panels": [{"name": PANEL, "path": "<memory>", "bar_seconds": DAY}],
        "split": SPLIT,
    }
    for k, v in extra.items():
        sec, key = k.split("__")
        exp.setdefault(sec, {})[key] = v
    return load_config(exp, command=command)


def panel_store(seed: int, *, phi_after: float = 0.0, n_streams: int = 6, n_days: int = 500) -> Store:
    """Daily close-to-close returns with a constant unconditional volatility.  ``phi_after = 0``: independent Gaussian
    returns for the whole history (stationary).  Otherwise the returns follow an AR(1) with that coefficient from ``SHIFT``
    on (innovations rescaled, so the one-bar variance does not move): the variance of an h-bar return then departs from
    the h * sigma^2 of the earlier regime -- a level shift of the scale at h > 1 that the volatility estimate cannot see."""
    rng = np.random.default_rng([seed, 0x67617465])
    shift = iso_to_ns(SHIFT)
    close_t = T0_NS + (np.arange(n_days, dtype=np.int64) + 1) * DAY_NS
    frames, recs = [], []
    for i in range(n_streams):
        eps = 0.01 * rng.standard_normal(n_days)
        r = eps.copy()
        if phi_after:
            s = math.sqrt(1.0 - phi_after ** 2)
            for t in np.flatnonzero(close_t >= shift):
                r[t] = phi_after * r[t - 1] + s * eps[t]
        c = 100.0 * (i + 1) * np.exp(np.cumsum(r))
        o = np.concatenate([[c[0]], c[:-1]])
        name = f"G{i:02d}"
        frames.append(pd.DataFrame({
            "instrument_id": name, "bar_seconds": DAY, "bar_open": close_t - DAY_NS, "bar_close": close_t,
            "available_at": close_t, "received_at": close_t, "revision_id": 0, "open": o,
            "high": np.maximum(o, c) * 1.0002, "low": np.minimum(o, c) * 0.9998, "close": c, "volume": 1.0e3}))
        recs.append({"instrument_id": name, "economic_id": name, "asset_class": "crypto", "quote_currency": "USD",
                     "venue": "SYN", "calendar_id": "24x7", "volume_kind": "base", "price_adjustment": "none",
                     "roll_policy": None, "effective_from_ns": int(T0_NS), "effective_to_ns": None,
                     "available_at_ns": int(T0_NS), "revision_id": 0})
    bars, _ = validate_bars(pd.concat(frames, ignore_index=True), ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    return Store.build(bars, MetaTable.from_dict({"instruments": recs}), name=f"gate{seed}")


def _parent(root: Path, store: Store, name="parent", **extra) -> Path:
    trainer.train(gate_cfg(command="train", **extra), root / name, device="cpu", weights=WEIGHTS, store=store)
    return root / name / "model.rmf"


def _update(parent, out, store, spans=None, **extra):
    return incremental_update(parent, gate_cfg(**extra), out, device="cpu", weights=WEIGHTS, store=store,
                              **{**SPANS, **(spans or {})})


def _tensors(path) -> dict:
    return art.load_artifact(path).tensors


# ================================================================================================ strict = today
def test_strict_gate_matches_the_update_reference(tmp_path):
    fp = _fingerprint(tmp_path)
    for key in ("outcome", "kept_outcome", "kept_artifact", "parent_unchanged"):
        assert fp[key] == GOLDEN_STRICT[key]
    for key in ("old", "new", "history"):
        np.testing.assert_allclose(fp[key], GOLDEN_STRICT[key], atol=1e-6, rtol=0.)
    ids = {GOLDEN_STRICT[key]: fp[key] for key in ("parent_model_id", "child_model_id")}

    def replace_retrained_ids(value):
        if isinstance(value, dict):
            return {k: replace_retrained_ids(v) for k, v in value.items()}
        if isinstance(value, list):
            return [replace_retrained_ids(v) for v in value]
        return ids.get(value, value) if isinstance(value, str) else value

    with np.load(LIFECYCLE_REFERENCE, allow_pickle=False) as archive:
        expected = json.loads(str(archive["update_docs"]))
        for key in ("report", "kept_report"):
            assert _digest(expected[key]) == GOLDEN_STRICT[key]
            # The archived single-group run predates optimizer telemetry.
            # Derive both added fields solely from the frozen reference.
            reference = replace_retrained_ids(expected[key])
            updates = 0
            for entry in reference["history"]:
                if entry["epoch"] > 0:
                    updates += entry["steps"] - entry["skipped_steps"]
                    entry.update(optimizer_updates=updates, group_lr=[entry["lr"]])
            _assert_numbers(fp[key], reference, lambda _: 1e-6)
        old_configs = json.dumps(expected["child_configs"], sort_keys=True).encode("utf-8")
        assert hashlib.sha256(old_configs).hexdigest() == GOLDEN_STRICT["child_configs"]
        assert fp["child_configs"] == replace_retrained_ids(expected["child_configs"])
        for key in ("parent", "child"):
            assert_reference_tensors(fp[key], reference_tensors(archive, f"update_{key}", "tensors"))
    # the default update report holds no gate entry, the child's update settings are the earlier five
    rep = json.loads((tmp_path / "u" / "update.json").read_text(encoding="utf-8"))
    assert "gate" not in rep and set(rep["settings"]) == {"lr", "epochs", "replay_fraction", "validation_fraction", "seed"}
    child = art.load_artifact(tmp_path / "u" / "model.rmf")
    assert child.configs["update"]["settings"] == rep["settings"]
    assert not (set(trainer.TRAIN_OPTION_DEFAULTS) & set(child.configs["train"]))
    tj = json.loads((tmp_path / "u" / "training.json").read_text(encoding="utf-8"))
    assert update.GATE_REPORT_KEY not in tj and "trainable" not in tj and "anchor" not in tj


# ================================================================================================ the statistic
def _diagnostic():
    cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import dense_diagnostic as dd                # the script hides the GPU from its own process when it is imported ...

    if cuda_env is None:                         # ... which must not leak into the other tests of this session
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_env
    return dd


def test_paired_statistic_is_the_diagnostics_clustered_estimator():
    dd = _diagnostic()
    rng = np.random.default_rng(5)
    n, cells = 400, [(0, 1), (0, 3), (1, 1), (1, 5)]
    w = ProtocolWeights({("P", 0, 1): 1.0, ("P", 0, 3): 2.0, ("P", 1, 1): 0.5, ("P", 1, 5): 0.0})
    asof = np.sort(rng.integers(0, 40 * DAY_NS, size=n)) + T0_NS
    L = rng.standard_normal((n, len(cells))) * 0.05 + 0.01 * rng.standard_normal(40)[(asof - T0_NS) // DAY_NS][:, None]
    V = rng.random((n, len(cells))) > 0.2
    bi, qi = np.nonzero(V)                                           # the flattened valid rows, as selection_pass collects
    d = np.array([cells[q][0] for q in qi])
    h = np.array([cells[q][1] for q in qi])
    wq = np.array([w.weight("P", a, b) for a, b in cells])
    for block_days in (0, 1, 5):
        got = update.paired_block_stat(L[bi, qi], d, h, asof[bi], w, "P", block_days)
        ref = dd.cells_score_se(L, V, wq, dd.cluster_ids(asof, max(block_days, 1)))
        assert got["mean_delta"] == pytest.approx(ref["score"], rel=1e-12, abs=1e-15)
        assert got["se"] == pytest.approx(ref["se"], rel=1e-12)
        assert got["clusters"] == ref["clusters"] and got["rows"] == int(V[:, wq > 0].sum())
    # hand-computed: one cell, six rows on three days; mean 4; day sums of the residuals -5, 1, 4; SE^2 = 3/2 * 42 / 36
    one = ProtocolWeights({("P", 0, 1): 1.0})
    st = update.paired_block_stat(np.array([1.0, 2.0, 3.0, 4.0, 6.0, 8.0]), np.zeros(6), np.ones(6),
                                  np.array([10, 10, 11, 11, 11, 12]) * DAY_NS, one, "P")
    assert st["mean_delta"] == 4.0 and st["clusters"] == 3 and st["rows"] == 6
    assert st["se"] == pytest.approx(math.sqrt(3 / 2 * 42 / 36), rel=1e-14)
    # blocks of two days merge the clusters {10, 11} and {12}
    st2 = update.paired_block_stat(np.array([1.0, 2.0, 3.0, 4.0, 6.0, 8.0]), np.zeros(6), np.ones(6),
                                   np.array([10, 10, 11, 11, 11, 12]) * DAY_NS, one, "P", 2)
    assert st2["clusters"] == 2 and st2["se"] == pytest.approx(math.sqrt(2 / 1 * (16 + 16) / 36), rel=1e-14)
    # one block only: no standard error; no weighted cell: nothing
    assert math.isnan(update.paired_block_stat(np.ones(3), np.zeros(3), np.ones(3), np.full(3, 5 * DAY_NS), one, "P")["se"])
    assert update.paired_block_stat(np.ones(3), np.zeros(3), np.full(3, 9), np.arange(3) * DAY_NS, one, "P")["rows"] == 0


def test_se_gate_decision_rule():
    new = {"mean_delta": -0.010, "se": 0.004, "clusters": 30, "rows": 300}
    old = {"mean_delta": +0.003, "se": 0.002, "clusters": 30, "rows": 300}
    g = update.se_gate(new, old, se_mult=2.0, forget_tol_se=2.0)
    assert g["promoted"] is True and g["new"]["pass"] and g["old"]["pass"]
    assert g["new"]["threshold"] == pytest.approx(-0.008) and g["old"]["threshold"] == pytest.approx(0.004)
    assert update.se_gate(new, old, se_mult=3.0, forget_tol_se=2.0)["promoted"] is False        # -0.010 is not < -0.012
    assert update.se_gate(new, old, se_mult=2.5, forget_tol_se=2.0)["new"]["pass"] is False     # strict: -0.010 < -0.010 fails
    assert update.se_gate(new, old, se_mult=2.0, forget_tol_se=1.0)["promoted"] is False        # +0.003 > +0.002
    assert update.se_gate(new, old, se_mult=2.0, forget_tol_se=1.5)["old"]["pass"] is True      # +0.003 <= +0.003
    # an improvement that is real on the new block is still refused when it is noise ...
    assert update.se_gate({**new, "mean_delta": -1e-9}, old, se_mult=2.0, forget_tol_se=2.0)["promoted"] is False
    # ... and a statistic without a standard error (fewer than two time blocks) cannot pass
    nan = float("nan")
    assert update.se_gate({**new, "se": nan}, old, se_mult=2.0, forget_tol_se=2.0)["promoted"] is False
    assert update.se_gate(new, {**old, "se": nan}, se_mult=2.0, forget_tol_se=2.0)["promoted"] is False
    with pytest.raises(UpdateError):
        update.update_options({"gate": "loose"})
    assert update.update_options({}) == update.UPDATE_DEFAULTS


# ================================================================================================ gate = "se"
def test_se_gate_keeps_the_parent_on_a_stationary_panel(tmp_path):
    """Independent Gaussian returns throughout: the new period holds nothing the parent has not seen.  The strict rule
    replaces the parent whenever an epoch scores lower by any amount; the SE gate keeps it in at least 90 % of the seeds."""
    kept, candidates, stats = 0, 0, []
    for seed in range(N_SEEDS):
        store = panel_store(seed)
        root = tmp_path / f"s{seed}"
        parent = _parent(root, store, train__max_epochs=30)      # trained out: the update has nothing systematic to add
        sha = art.file_sha256(parent)
        rep = _update(parent, root / "u", store, update__gate="se", update__gate_block_days=BLOCK_DAYS)
        g = rep.gate
        assert g["mode"] == "se" and g["se_mult"] == 2.0 and g["forget_tol_se"] == 2.0 and g["block_days"] == BLOCK_DAYS
        candidates += g["candidate_epoch"] > 0
        if g["candidate_epoch"] > 0:
            stats.append(g["new"]["mean_delta"] / g["new"]["se"])
            assert g["new"]["mean_delta"] < 0                        # the candidate did score below the parent
        if rep.outcome == "parent_kept":
            kept += 1
            assert g["promoted"] is False and not (root / "u" / "model.rmf").exists() and rep.child_model_id is None
            assert rep.new_validation_block["after"] == rep.new_validation_block["before"] and rep.best_epoch == 0
        else:
            assert g["promoted"] is True and (root / "u" / "model.rmf").exists()
        assert art.file_sha256(parent) == sha and rep.parent_unchanged is True
        assert json.loads((root / "u" / "update.json").read_text(encoding="utf-8"))["gate"] == rep.to_dict()["gate"]
    print(f"stationary panel: parent kept in {kept}/{N_SEEDS} seeds; an epoch scored below the parent (the strict rule "
          f"would have replaced it) in {candidates}/{N_SEEDS}; t of the candidates: "
          f"{', '.join(f'{t:.2f}' for t in sorted(stats))}")
    assert kept >= math.ceil(0.9 * N_SEEDS)
    assert candidates > N_SEEDS - kept                               # the strict rule would have replaced more parents


@pytest.fixture(scope="module")
def shifted(tmp_path_factory):
    """The level-shift panel: the parent was trained before the shift; its selection span and the new period lie after."""
    root = tmp_path_factory.mktemp("gate_shift")
    store = panel_store(3, phi_after=0.8)
    parent = _parent(root, store)
    return {"root": root, "store": store, "parent": parent, "sha": art.file_sha256(parent)}


def test_se_gate_promotes_the_child_on_a_level_shift_panel(shifted, tmp_path):
    rep = _update(shifted["parent"], tmp_path / "u", shifted["store"], update__gate="se", update__replay_fraction=0.0)
    g = rep.gate
    print(f"level shift: new {g['new']['mean_delta']:+.5f} +- {g['new']['se']:.5f} ({g['new']['clusters']} blocks), "
          f"old {g['old']['mean_delta']:+.5f} +- {g['old']['se']:.5f}")
    assert rep.outcome == "updated" and g["promoted"] is True and g["candidate_epoch"] == rep.best_epoch >= 1
    assert g["new"]["mean_delta"] < -2.0 * g["new"]["se"] < 0 and g["new"]["pass"] and g["old"]["pass"]
    # the statistic is the difference of the two selection scores of the report, on the same rows
    nb, ob = rep.new_validation_block, rep.old_block_regression_check
    assert g["new"]["mean_delta"] == pytest.approx(nb["after"]["score"] - nb["before"]["score"], abs=1e-9)
    assert g["old"]["mean_delta"] == pytest.approx(ob["after"]["score"] - ob["before"]["score"], abs=1e-9)
    assert g["new"]["rows"] == sum(nb["before"]["rows"].values()) and g["new"]["clusters"] > 30
    child = art.load_artifact(tmp_path / "u" / "model.rmf")
    assert child.parent_model_id == rep.parent_model_id and child.model_id == rep.child_model_id
    assert child.configs["update"]["settings"]["gate"] == {"mode": "se", "se_mult": 2.0, "forget_tol_se": 2.0,
                                                           "block_days": 0}
    on_disk = json.loads((tmp_path / "u" / "update.json").read_text(encoding="utf-8"))
    assert on_disk["gate"] == rep.to_dict()["gate"] and on_disk["gate"]["promoted"] is True
    tj = json.loads((tmp_path / "u" / "training.json").read_text(encoding="utf-8"))
    assert tj[update.GATE_REPORT_KEY]["promoted"] is True
    assert art.file_sha256(shifted["parent"]) == shifted["sha"]
    # longer time blocks: fewer clusters, the same mean
    rep5 = _update(shifted["parent"], tmp_path / "u5", shifted["store"], update__gate="se", update__replay_fraction=0.0,
                   update__gate_block_days=5)
    assert rep5.gate["new"]["clusters"] < g["new"]["clusters"] and rep5.gate["block_days"] == 5
    assert rep5.gate["new"]["mean_delta"] == g["new"]["mean_delta"]
    # a gate that asks for more standard errors than the data can give keeps the parent
    rep_hi = _update(shifted["parent"], tmp_path / "hi", shifted["store"], update__gate="se", update__replay_fraction=0.0,
                     update__gate_se_mult=1e6)
    assert rep_hi.outcome == "parent_kept" and not (tmp_path / "hi" / "model.rmf").exists()
    assert rep_hi.gate["promoted"] is False and rep_hi.gate["new"]["pass"] is False and "validation block" in rep_hi.gate["reason"]


def test_forgetting_tolerance_refuses_a_child_that_damages_the_old_block(shifted, tmp_path):
    """Old block = the regime before the shift (inside the parent's training span): the child, trained on the new regime
    only, is worse there by many standard errors -> refused; with the tolerance switched off the same child is promoted."""
    kw = dict(update__gate="se", update__replay_fraction=0.0)
    rep = _update(shifted["parent"], tmp_path / "strict_tol", shifted["store"], spans=OLD_REGIME, **kw)
    g = rep.gate
    print(f"forgetting: new {g['new']['mean_delta']:+.5f} +- {g['new']['se']:.5f}, "
          f"old {g['old']['mean_delta']:+.5f} +- {g['old']['se']:.5f}")
    assert rep.outcome == "parent_kept" and g["promoted"] is False
    assert g["new"]["pass"] is True and g["old"]["pass"] is False and "old block" in g["reason"]
    assert g["old"]["mean_delta"] > 2.0 * g["old"]["se"] > 0
    assert not (tmp_path / "strict_tol" / "model.rmf").exists() and rep.child_model_id is None
    assert rep.old_block_regression_check["after"] == rep.old_block_regression_check["before"]      # the parent is what is kept
    tj = json.loads((tmp_path / "strict_tol" / "training.json").read_text(encoding="utf-8"))
    assert tj["initial_kept"] is True and tj["model_id"] is None and tj["candidate_epoch"] == g["candidate_epoch"] >= 1
    assert "old block" in tj["rejected"]
    assert art.file_sha256(shifted["parent"]) == shifted["sha"]
    loose = _update(shifted["parent"], tmp_path / "loose", shifted["store"], spans=OLD_REGIME, update__forget_tol_se=1e6, **kw)
    assert loose.outcome == "updated" and loose.gate["promoted"] is True
    assert loose.gate["old"]["mean_delta"] == g["old"]["mean_delta"] and loose.old_block_regression_check["regressed"] is True
    # the default gate has no such guard: the same damaging child replaces the parent
    strict = _update(shifted["parent"], tmp_path / "default", shifted["store"], spans=OLD_REGIME, update__replay_fraction=0.0)
    assert strict.outcome == "updated" and strict.gate is None and strict.old_block_regression_check["regressed"] is True


def test_an_interrupted_gated_update_resumes_to_the_same_decision(shifted, tmp_path):
    kw = dict(update__gate="se", update__replay_fraction=0.0)
    ref = _update(shifted["parent"], tmp_path / "ref", shifted["store"], spans=OLD_REGIME, **kw)
    part = incremental_update(shifted["parent"], gate_cfg(**kw), tmp_path / "r", device="cpu", weights=WEIGHTS,
                              store=shifted["store"], hooks={"stop_after_epoch": 2}, **{**SPANS, **OLD_REGIME})
    assert part.outcome == "interrupted"
    done = incremental_update(shifted["parent"], gate_cfg(**kw), tmp_path / "r", device="cpu", weights=WEIGHTS,
                              store=shifted["store"], resume=True, **{**SPANS, **OLD_REGIME})
    assert done.outcome == ref.outcome == "parent_kept" and done.gate == ref.gate
    # a crash between the trainer's report and the update report: the gate statistics are read back
    (tmp_path / "r" / "update.json").unlink()
    again = incremental_update(shifted["parent"], gate_cfg(**kw), tmp_path / "r", device="cpu", weights=WEIGHTS,
                               store=shifted["store"], resume=True, **{**SPANS, **OLD_REGIME})
    assert again.outcome == "parent_kept" and again.gate == ref.gate


# ================================================================================================ core / anchor
def test_core_update_changes_only_the_explicit_tensors(shifted, tmp_path):
    for name, extra in (("core", {}), ("core_ema", {"train__ema_decay": 0.9})):
        rep = _update(shifted["parent"], tmp_path / name, shifted["store"], update__trainable="core",
                      update__replay_fraction=0.0, **extra)
        assert rep.outcome == "updated"
        p, c = _tensors(shifted["parent"]), _tensors(tmp_path / name / "model.rmf")
        run = trainer.prepare_fit(trainer.prepare_run(gate_cfg(command="train"), "unused", device="cpu", weights=WEIGHTS,
                                                      store=shifted["store"]))
        explicit = set(trainer.explicit_param_names(run.net))
        assert explicit == {"head.shape_lin.weight", "head.shape_lin.bias", "scale_branch.skip_w"} and set(p) == set(c)
        for k in p:
            if k in explicit:
                assert not np.array_equal(p[k], c[k]), k                 # trained
            else:
                assert p[k].tobytes() == c[k].tobytes(), k               # byte-equal to the parent
        child = art.load_artifact(tmp_path / name / "model.rmf")
        assert child.configs["update"]["settings"]["trainable"] == "core"
        tj = json.loads((tmp_path / name / "training.json").read_text(encoding="utf-8"))
        assert tj["trainable"] == {"mode": "core", "tensors": trainer.explicit_param_names(run.net)}
    # the full update of the same parent moves the MLP as well
    full = _update(shifted["parent"], tmp_path / "all", shifted["store"], update__replay_fraction=0.0)
    f = _tensors(tmp_path / "all" / "model.rmf")
    assert full.outcome == "updated" and not np.array_equal(f["scale_branch.mlp.0.weight"], p["scale_branch.mlp.0.weight"])


def test_a_very_large_parent_anchor_keeps_the_child_at_the_parent(shifted, tmp_path):
    """update.anchor_l2 -> very large (core update: every trainable tensor is anchored): the candidate never leaves the
    parent by more than about one optimizer step, where the same update without the anchor moves far away."""
    p = _tensors(shifted["parent"])
    dev = {}
    for name, lam in (("free", 0.0), ("tight", 1e8)):
        rep = _update(shifted["parent"], tmp_path / name, shifted["store"], update__trainable="core",
                      update__replay_fraction=0.0, update__anchor_l2=lam)
        ck = torch.load(tmp_path / name / "last.pt", weights_only=True)
        dev[name] = max(float(np.abs(ck["model"][k].numpy() - p[k]).max()) for k in p)
        assert ("anchor" in ck) == (lam > 0)
        if lam > 0:
            assert all(np.array_equal(v.numpy(), p[k]) for k, v in ck["anchor"].items())      # the anchor IS the parent
            assert sorted(ck["anchor"]) == sorted(json.loads((tmp_path / name / "training.json").read_text())["anchor"]["tensors"])
            if rep.outcome == "updated":
                c = _tensors(tmp_path / name / "model.rmf")
                assert max(float(np.abs(c[k] - p[k]).max()) for k in p) <= 2.0 * 3e-3
                assert art.load_artifact(tmp_path / name / "model.rmf").configs["update"]["settings"]["anchor_l2"] == lam
            nb = rep.new_validation_block
            assert abs(nb["after"]["score"] - nb["before"]["score"]) < 1e-3                    # child == parent in score too
        else:
            assert rep.outcome == "updated"
    print(f"parent anchor: max |theta - theta_parent| free {dev['free']:.3e}, anchored {dev['tight']:.3e}")
    assert dev["tight"] <= 2.0 * 3e-3 and dev["free"] > 10.0 * dev["tight"]
    # an anchor needs an explicit block; a staged fit is not part of an update
    rep = _update(shifted["parent"], tmp_path / "staged", shifted["store"], train__stage_a_epochs=3, update__epochs=1)
    assert rep.epochs_run == 1 and all("stage" not in e for e in rep.history)
