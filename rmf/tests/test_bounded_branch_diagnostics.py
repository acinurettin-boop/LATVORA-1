"""Bounded-branch diagnostics observe the selected forward without changing it."""
import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rmf import trainer
from rmf.models.net import Net
from test_full_hybrid import OUT, inputs  # noqa: F401 - shared real sampler fixture


def test_branch_reports_use_finite_supported_scored_cells():
    d_q, h_q = np.array([0, 1]), np.array([1, 5])
    batch = {
        "y_valid": np.array([[1, 1], [1, 1], [1, 1], [0, 1], [1, 1]], dtype=bool),
        "tgt_mask": np.array([[0, 1], [0, 0], [0, 0], [0, 0], [0, 0]], dtype=bool),
    }
    model_scale = np.ones((5, 2))
    protocol_scale = np.ones_like(model_scale)
    model_scale[2, 0] = 0
    protocol_scale[3, 1] = 0
    r = torch.tensor([[0.45, 0.451], [0.5, 0.5], [0.47, math.nan], [0.49, 0.49], [0.5, 0.5]],
                     dtype=torch.float64)
    loc = torch.tensor([[-0.009, 0.0091], [math.nan, math.inf], [0.01, 0.01], [0.01, 0.01], [0.01, 0.01]],
                       dtype=torch.float64)
    active = torch.tensor([True, False, True, True, False])
    stats = {}
    for span in (slice(0, 3), slice(3, None)):
        trainer._accum_bounded_branches(
            stats, {"xs_R": (r[span], active[span], 0.5), "loc_enc": (loc[span], None, 0.01)},
            {name: array[span] for name, array in batch.items()}, model_scale[span], protocol_scale[span],
        )
    xs = stats["xs_R"].report(d_q, h_q, np.array([3, 4]))
    enc = stats["loc_enc"].report(d_q, h_q, np.array([3, 4]))
    assert xs["per_dh"]["0,1"] == {
        "eligible_cells": 3, "supported_cells": 1, "finite_cells": 1, "nonfinite_cells": 0,
        "near_bound_cells": 0, "near_bound_fraction": 0.0, "mean": 0.45, "max_abs": 0.45,
    }
    assert xs["per_dh"]["1,5"] == {
        "eligible_cells": 4, "supported_cells": 2, "finite_cells": 1, "nonfinite_cells": 1,
        "near_bound_cells": 1, "near_bound_fraction": 1.0, "mean": 0.451, "max_abs": 0.451,
    }
    assert xs["near_bound_fraction"] == enc["near_bound_fraction"] == 0.5
    assert xs["nonfinite_cells"] == 1 and enc["nonfinite_cells"] == 0
    assert enc["supported_cells"] == enc["finite_cells"] == 2
    assert enc["mean"] == pytest.approx(0.00005)
    empty = trainer._BoundedBranchStats(0.5, 2).report(d_q, h_q, np.array([3, 4]))
    assert empty["eligible_cells"] == 7 and empty["supported_cells"] == 0
    assert empty["near_bound_fraction"] is empty["mean"] is empty["max_abs"] is None


@pytest.mark.parametrize("head", ["hybrid", "conditional"])
def test_native_sink_preserves_outputs_gradients_and_rng(inputs, head):
    cfg, raw = inputs
    if head == "conditional":
        cfg = cfg.replace(head_shape=head, shape_state=False, scale_encoder_shape=False)
    torch.manual_seed(113)
    base = Net(cfg, lookback=64).train()
    with torch.no_grad():
        base.xs.B.fill_(0.1)
        base.xs.R.normal_(0, 0.02)
        base.scale_encoder.loc_w.normal_(0, 0.02)
    observed = copy.deepcopy(base)
    batch = trainer.batch_to_torch(raw, "cpu")
    batch["xs_n"] = torch.full_like(batch["xs_n"], cfg.rel_min_peers)
    group = batch["tgt_cat"][:, base.xs_col]
    assert group.max() > 0 and len(group) >= 3
    group[0] = group.max()
    group[1] = 0                         # Same peer count, UNKNOWN group.
    group[2] = group.max()
    batch["xs_n"][2] -= 1                # Known group, too few peers.
    torch.manual_seed(311)
    expected = base(batch)
    sum(expected[key].square().mean() for key in OUT).backward()
    rng = torch.get_rng_state()
    torch.manual_seed(311)
    capture = {}
    actual = observed(batch, branch_terms=capture)
    sum(actual[key].square().mean() for key in OUT).backward()
    assert torch.equal(torch.get_rng_state(), rng)
    assert set(actual) == set(expected)
    assert set(actual["diag"]) == set(expected["diag"])
    for key in OUT:
        assert torch.equal(actual[key], expected[key]), key
    for (name, current), (_, before) in zip(observed.named_parameters(), base.named_parameters(), strict=True):
        if before.grad is None:
            assert current.grad is None, name
        else:
            assert torch.equal(current.grad, before.grad), name
    assert set(capture) == {"xs_R", "loc_enc"}
    hidden, support, bound = capture["xs_R"]
    assert support[:3].tolist() == [True, False, False]
    assert not hidden.requires_grad and bound == cfg.rel_bound
    assert torch.count_nonzero(hidden[support]) > 0
    assert torch.all(hidden.abs() <= bound)
    assert not capture["loc_enc"][0].requires_grad


def test_selection_capture_preserves_legacy_rows_and_tail(inputs, monkeypatch):
    cfg, raw = inputs
    raw = dict(raw)
    n = raw["tgt_x"].shape[0]
    assert n == 4
    raw["xs_n"] = np.zeros_like(raw["xs_n"])
    raw["tgt_mask"] = raw["tgt_mask"].copy()
    raw["tgt_mask"][1] = False
    raw["y_valid"] = np.ones_like(raw["y_valid"], dtype=bool)
    raw["y_valid"][3, 1] = False
    raw["scale"] = np.ones_like(raw["scale"])
    raw["scale"][2, 0] = 0
    calls = []

    def chunk(_prep, indexes, *_args, **_kwargs):
        calls.append(tuple(indexes))
        batch = {k: v[indexes] if isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == n else v
                 for k, v in raw.items()}
        batch["target_sid"] = [raw["target_sid"][i] for i in indexes]
        return batch

    monkeypatch.setattr(trainer, "build_batch", chunk)
    monkeypatch.setattr(trainer, "eval_queries", lambda _: (np.array([0, 1, 1]), np.array([1, 5, 21])))
    monkeypatch.setattr(trainer, "protocol_scale", lambda _prep, _batch, _h, scale: scale)
    model = Net(cfg, lookback=64).eval()

    def score(net, capture):
        dcfg = SimpleNamespace(xs_stats=())  # This fixture supplies all sampler outputs itself.
        return trainer.selection_pass(net, None, None, list(range(n)), dcfg, None, exit_before_ns=0, split_start_ns=0,
                                      device="cpu", placebo=False, eval_seed=11, batch_size=3,
                                      capture_bounded_branches=capture)

    # Mature invalid scales must fail closed, not silently lose scored rows.
    with pytest.raises(FloatingPointError, match="invalid prediction or scale"):
        score(model, True)
    raw["y_valid"][2, 0] = False
    calls.clear()
    reference = score(model, False)
    result = score(model, True)
    assert calls == [(0, 1, 2), (3,), (0, 1, 2), (3,)]
    diagnostic = result.pop("bounded_branch_diagnostics")
    for name, expected in reference["rows"].items():
        np.testing.assert_array_equal(result["rows"][name], expected)
    assert {k: v for k, v in result.items() if k != "rows"} == {k: v for k, v in reference.items() if k != "rows"}
    assert diagnostic["near_bound_rule"] == "abs(value) > near_bound_ratio * bound"
    assert diagnostic["near_bound_denominator"] == "finite_supported_cells"
    branches = diagnostic["branches"]
    assert branches["xs_R"]["eligible_cells"] == 10
    assert branches["xs_R"]["supported_cells"] == 0
    assert branches["xs_R"]["near_bound_fraction"] is None
    assert branches["loc_enc"]["eligible_cells"] == 10
    assert branches["loc_enc"]["supported_cells"] == 7
    self_net = Net(cfg.replace(mode="self"), lookback=64).eval()
    assert set(score(self_net, True)["bounded_branch_diagnostics"]["branches"]) == {"loc_enc"}
    unbounded = Net(cfg.replace(rel_bound=0.0, scale_encoder_loc_bound=0.0), lookback=64).eval()
    assert "bounded_branch_diagnostics" not in score(unbounded, True)
