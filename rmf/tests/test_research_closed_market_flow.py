"""Short native smoke tests for isolated closed-market directed-flow research.

No dataset fitting, external access, production artifact or registry writes.
"""
from __future__ import annotations

import copy
import json

import pytest
import torch

from rmf.research.causal_flow import FlowDataError, _utc, load_flow_panel
from rmf.research.signed_flow_gmm import SignedFlowGMM, proper_losses


def _batch():
    torch.manual_seed(707)
    own = torch.randn(2, 4, 4) * 0.02
    graph = torch.zeros(2, 4, 4)
    graph[:, 0, 1] = 0.1
    graph[:, 3, 2] = 0.3
    investor = torch.randn(2, 4, 3) * 0.01
    labels = torch.randn(2, 4) * 0.05
    valid = torch.ones(2, 4, dtype=torch.bool)
    return own, graph, investor, labels, valid


def test_initial_relational_distribution_is_exact_self_baseline():
    model = SignedFlowGMM()
    own, graph, investor, _, _ = _batch()
    base = model(own, graph, investor, relational=False)
    rel = model(own, graph, investor, relational=True)
    assert len(base) == len(rel) == 3
    for a, b in zip(base, rel):
        assert torch.equal(a, b), "new relationship starts at exact zero residual"
        assert bool(torch.isfinite(b).all())
    assert all(z.shape == (2, 4, 4) for z in rel)


def test_stage_two_training_freezes_self_weights_and_has_valid_loss():
    own, graph, investor, labels, valid = _batch()
    net = SignedFlowGMM()
    net.freeze_self()
    frozen = {name: p.detach().clone() for name, p in net.named_parameters()
              if not p.requires_grad}
    before = net(own, graph, investor, relational=False)
    optim = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=0.01)
    result = proper_losses(net, own, graph, investor, labels, valid,
                           relational=True)
    assert all(bool(torch.isfinite(result[k])) for k in ("objective", "scrps", "brier", "nll"))
    optim.zero_grad()
    result["objective"].backward()
    optim.step()
    after = net(own, graph, investor, relational=False)
    for a, b in zip(before, after):
        assert torch.equal(a, b)
    for name, param in net.named_parameters():
        if name in frozen:
            assert torch.equal(param.detach(), frozen[name])
    with pytest.raises(ValueError, match="No mature targets"):
        proper_losses(net, own, graph, investor, labels, valid & False,
                      relational=True)


def test_invalid_or_backwards_graph_is_refused():
    net = SignedFlowGMM()
    own, graph, investor, _, _ = _batch()
    reversed_bad = graph.clone()
    reversed_bad[:, 1, 0] = -0.1
    with pytest.raises(ValueError, match="must be >= 0"):
        net(own, reversed_bad, investor)
    with pytest.raises(ValueError, match="graph/investor"):
        net(own, graph[:, :2, :2], investor)
    with pytest.raises(ValueError, match="Network dimensions"):
        SignedFlowGMM(hidden=0)


def test_protocol_rejects_investor_as_target_without_loading_csv(tmp_path):
    protocol = {
        "target_symbols": ["ENS01", "YTRMC"],
        "context_only_symbols": ["YTRMC"],
        "resolution_seconds": 86400,
        "split": {"train_start": "2026-08-17T00:00:00+00:00",
                  "train_end": "2026-10-01T00:00:00+00:00",
                  "validation_start": "2026-10-01T00:00:00+00:00",
                  "validation_end": "2026-11-01T00:00:00+00:00"}
    }
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol), encoding="utf8")
    with pytest.raises(FlowDataError, match="YTRMC must not be a target"):
        load_flow_panel(tmp_path, path)
    with pytest.raises(FlowDataError, match="UTC timezone"):
        _utc("2026-08-17T00:00:00")
