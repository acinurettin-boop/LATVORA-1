"""Coverage-aware REL forward gates: burn-in, real-calendar evidence and seals."""
from __future__ import annotations

import numpy as np
import pytest

from rmf import config as C
from rmf import relational as R
from rmf.rel_gate_schedule import DAY_NS, ScheduleError, coverage_forward_edges
from test_relational_gate import world as gate_world


def _late_market(days=110, first=77, rows_per_day=1000):
    start = 1780272000000000000   # 2026-06-01 UTC
    ts = np.repeat(start + np.arange(days, dtype=np.int64) * DAY_NS, rows_per_day)
    live = ts >= start + first * DAY_NS
    groups = np.ones(len(ts), dtype=np.int64)
    return (start, start + days * DAY_NS), ts, live, groups


def test_fixed_calendar_split_misses_the_only_peer_training_period():
    span, t, live, groups = _late_market()
    equal_fit = span[0] + (span[1] - span[0]) // 3
    assert not (live & (t < equal_fit)).any()
    edges, diag = coverage_forward_edges(span, asof=t, eligible=live, group=groups,
                                         min_rows=5_000, blocks=3, block_days=7)
    assert edges[0] == span[0] and edges[-1] == span[1]
    assert edges[1] > span[0] + 77 * DAY_NS
    assert (live & (t < edges[1])).sum() >= 6_250
    assert edges[2] - edges[1] >= 7 * DAY_NS
    assert edges[3] - edges[2] >= 7 * DAY_NS
    assert diag["first_supported_market"] == 1
    assert diag["buffered_min_rows"] == 6_250
    other, info = coverage_forward_edges(span, asof=t, eligible=live, group=groups,
                                         min_rows=5_000, blocks=3, block_days=7)
    assert edges == other and diag == info


def test_21_day_blocks_fail_closed_on_short_market_history():
    span, t, live, groups = _late_market()
    with pytest.raises(ScheduleError, match="insufficient post-support"):
        coverage_forward_edges(span, asof=t, eligible=live, group=groups,
                               min_rows=5_000, blocks=3, block_days=21)


def test_no_eligible_support_and_invalid_inputs_cannot_be_admitted():
    span, t, live, group = _late_market()
    with pytest.raises(ScheduleError, match="no live peer"):
        coverage_forward_edges(span, asof=t, eligible=np.zeros(len(t), dtype=bool),
                               group=group, min_rows=5_000, blocks=3, block_days=7)
    with pytest.raises(ScheduleError, match="reaches buffered"):
        coverage_forward_edges(span, asof=t, eligible=live, group=group,
                               min_rows=100_000, blocks=3, block_days=7)
    with pytest.raises(ScheduleError, match="out-of-train-span"):
        coverage_forward_edges(span, asof=np.r_[t, span[1]], eligible=np.r_[live, True],
                               group=np.r_[group, 1], min_rows=5_000,
                               blocks=3, block_days=7)
    with pytest.raises(ScheduleError, match="aligned"):
        coverage_forward_edges(span, asof=t, eligible=live[1:],
                               group=group, min_rows=5_000, blocks=3, block_days=7)
    with pytest.raises(ScheduleError, match=">=3"):
        coverage_forward_edges(span, asof=t, eligible=live, group=group,
                               min_rows=5_000, blocks=2, block_days=7)


def test_group_min_days_works_without_target_labels():
    span, t, live, group = _late_market()
    edges, diag = coverage_forward_edges(span, asof=t, eligible=live, group=group,
                                         min_rows=500, min_days=12, blocks=3, block_days=7)
    assert diag["min_days"] == 12 and edges[1] >= span[0] + (77 + 12) * DAY_NS
    with pytest.raises(ScheduleError, match="buffered peer-row/day support"):
        coverage_forward_edges(span, asof=t, eligible=live, group=group,
                               min_rows=500, min_days=40, blocks=3, block_days=7)


def test_new_schedule_default_is_hash_neutral_and_requires_frozen_rel_gate():
    from rmf.trainer import artifact_train_section

    cfg = C.load_config()
    assert cfg["train"]["rel_gate_schedule"] == "equal"
    assert C.HASH_NEUTRAL_DEFAULTS["train.rel_gate_schedule"] == "equal"
    absent = {**cfg, "train": {k: v for k, v in cfg["train"].items()
                               if k != "rel_gate_schedule"}}
    assert C.config_hash(cfg) == C.config_hash(absent)
    assert artifact_train_section(cfg["train"]) == artifact_train_section(absent["train"])
    assert "rel_gate_schedule" not in artifact_train_section(cfg["train"])
    assert artifact_train_section({**cfg["train"], "rel_gate_schedule": "coverage"})["rel_gate_schedule"] == "coverage"
    assert R.gate_options(cfg["train"]) == {"on": False, "blocks": 3,
                                           "se_mult": 1.0, "block_days": 21}
    for value in ("unknown", "true", "7"):
        with pytest.raises(C.ConfigError):
            C.load_config(overrides=[f"train.rel_gate_schedule={value}"])
    with pytest.raises(C.ConfigError, match="coverage requires"):
        C.load_config(overrides=['train.rel_gate_schedule="coverage"'])
    with pytest.raises(R.RelationalError, match="coverage gate needs"):
        R.gate_options({"rel_gate_schedule": "coverage", "rel_forward_gate": False})
    with pytest.raises(R.RelationalError, match="selection guard"):
        R.gate_options({"rel_gate_schedule": "coverage", "rel_forward_gate": True,
                        "rel_gate_blocks": 3})
    assert R.gate_options({"rel_gate_schedule": "coverage", "rel_forward_gate": True,
                           "rel_gate_blocks": 3, "rel_selection_guard": "no_worse"})["schedule"] == "coverage"


def test_coverage_schedule_real_frozen_rel_training_with_planted_market(gate_world, tmp_path):
    """Native Stage C on a small planted 1d panel: real fit, gate, artifact lineage."""
    from rmf.artifact import load_artifact
    from test_relational_gate import gated_cfg, WEIGHTS, TRAIN_START, TRAIN_END

    root = gate_world["root"]
    parent = gate_world["art"]["self"]
    config = gated_cfg(gate_world["spath"], **{
        "train.rel_gate_schedule": "coverage",
        "train.rel_gate_blocks": 3,
        "train.rel_gate_block_days": 21,
        "train.rel_selection_guard": "no_worse",
    })
    report = R.train_relational(parent, config, tmp_path / "coverage",
                                device="cpu", weights=WEIGHTS)
    gate = report["relational"]["gate"]
    assert gate["schedule"]["mode"] == "coverage"
    assert gate["edges"][0] == TRAIN_START and gate["edges"][-1] == TRAIN_END
    assert len(gate["edges"]) == 4
    assert gate["edges"][1] != gate_world["reps"]["on"]["relational"]["gate"]["edges"][1]
    assert gate["folds"][0]["fit_rows"] > 0
    assert gate["markets"]["GA"]["fitted_folds"] >= 1
    assert gate["markets"]["GA"]["pooled"]["clusters"] >= 3
    assert gate["markets"]["GA"]["admitted"]  # stable planted peer variance really helps
    assert not gate["markets"]["GN"]["admitted"]
    art = load_artifact(tmp_path / "coverage" / "model.rmf")
    assert art.parent_model_id == load_artifact(parent).model_id
    assert art.configs["relational"]["forward_gate"]["schedule"] == "coverage"
    assert art.meta["rel_acceptance"]["markets"]["GA"]["status"] == "admitted"


def test_role_separated_rel_loadings_and_v2_preset_defaults():
    import torch
    from rmf import profiles as P, relational as R

    rel_1d = P.preset_overrides("v2", "REL", 86400.0)
    assert "relative_strength" in rel_1d["net.rel_stats"]
    assert "pv_relative" in rel_1d["net.rel_stats"]
    assert rel_1d["train.rel_gate_schedule"] == "coverage"
    assert rel_1d["train.rel_selection_guard"] == "no_worse"
    assert rel_1d["train.rel_gate_direction"] == "no_worse"
    assert rel_1d["train.rel_min_group_rows"] == 10000
    assert rel_1d["net.scale_encoder_loc_bound"] == 0.01

    rel_5m = P.preset_overrides("v2", "REL", 300.0)
    assert rel_5m["train.rel_gate_block_days"] == 7

    torch.manual_seed(42)
    n, q, k, s, m = 48, 4, 3, 6, 5
    lg = torch.randn(n, q, k, dtype=torch.float32) * 0.1
    mu = torch.randn(n, q, k, dtype=torch.float32) * 0.05
    sg = torch.rand(n, q, k, dtype=torch.float32) + 0.5
    cache = {
        "logits": lg, "mu": mu, "sigma": sg,
        "pair": R.crps_pair(lg, mu, sg),
        "f": torch.randn(n, q, dtype=torch.float32) * 0.05,
        "scale": torch.rand(n, q, dtype=torch.float32) + 0.5,
        "y": torch.randn(n, q, dtype=torch.float32) * 0.4,
        "valid": torch.ones(n, q, dtype=torch.bool),
        "ref": torch.ones(n, q, dtype=torch.float64),
        "group": torch.ones(n, dtype=torch.long),
    }
    xs = torch.randn(n, s, dtype=torch.float32)
    gidx = torch.zeros(n, dtype=torch.long)
    psi = torch.randn(q, m, dtype=torch.float32) * 0.2
    scale_mask = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    loc_mask = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0], dtype=torch.float64)
    loc = {
        "bound": 0.15, "l2": 0.35,
        "scale_mask": scale_mask, "loc_mask": loc_mask,
        "scale_l2": 10.0, "scale_mean_l2": 50.0, "loc_feat_mean_l2": 10.0,
    }
    q_mask = torch.tensor([True, True, False, False], dtype=torch.bool)
    B_fit, info = R.fit_loadings(
        cache, xs, gidx, psi, n_fit_groups=1, clip=1.0, w_nll=0.0, w_crps=1.0,
        l2=0.35, dev=torch.device("cpu"), location=loc, w_brier=0.35, fit_query_mask=q_mask,
    )
    assert info["loss_after"] <= info["loss_before"] + 1e-12
    assert torch.all(B_fit[:, 4:, :] == 0.0)
    assert torch.all(loc["P"][:, :4, :] == 0.0)
    assert bool(B_fit[:, :4, :].any()) and bool(loc["P"][:, 4:, :].any())
