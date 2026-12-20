"""The CPU training default preserves dropout, optimizer and resume semantics."""
import copy

import pytest
import torch

from rmf.config import load_config
from rmf.models.net import Net
from rmf.sampler import DataConfig
from rmf.trainer import build_net, batch_to_torch
from test_full_hybrid import inputs, V2
from test_trainer_options import daily_store, release_cfg, _run, _same_run, _crash_at, _Crash


def test_cpu_trainer_enables_reuse_without_changing_model_config(inputs):
    ncfg, _ = inputs
    cfg = load_config(V2, overrides=["net.head_shape=hybrid"])
    dcfg = DataConfig.from_config(cfg)
    net = build_net(ncfg, dcfg, cfg, torch.device("cpu"))
    assert net._research_deduplicate_eval_peers
    direct = Net(ncfg, lookback=dcfg.lookback)
    assert not direct._research_deduplicate_eval_peers
    direct.load_state_dict(net.state_dict(), strict=True)
    assert direct.cfg == net.cfg
    if torch.cuda.is_available():
        gpu = build_net(ncfg, dcfg, cfg, torch.device("cuda"))
        assert not gpu._research_deduplicate_eval_peers


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_reuse_never_changes_training_dropout_outputs_or_gradients(inputs, seed):
    cfg, raw = inputs
    torch.manual_seed(seed)
    base = Net(cfg, lookback=64, compact_hybrid_context=True).train()
    with torch.no_grad():
        base.hybrid_shape.weight.normal_(0, 0.03)
        base.fusion.mlp2.weight.normal_(0, 0.03)
    candidate = copy.deepcopy(base)
    candidate._research_deduplicate_eval_peers = True
    batch = batch_to_torch(raw, "cpu")
    rng = torch.get_rng_state().clone()
    expected = base(batch)
    after = torch.get_rng_state().clone()
    torch.set_rng_state(rng)
    actual = candidate(batch)
    assert torch.equal(after, torch.get_rng_state())
    keys = ("logits", "mu", "sigma", "scale_mult")
    for key in keys:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    sum(expected[k].square().mean() for k in keys).backward()
    sum(actual[k].square().mean() for k in keys).backward()
    for (name, a), (_, b) in zip(base.named_parameters(), candidate.named_parameters()):
        if a.grad is None:assert b.grad is None, name
        else:torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0, msg=name)


def test_cpu_hybrid_step_checkpoint_resume_remains_bit_equal(tmp_path):
    cfg = release_cfg(epochs=2, net__head_shape="hybrid", net__context_fusion=True,
                      net__mode="relational", net__d_model=8, net__dropout=0.2,
                      train__dedupe_bars=False, train__row_stride=4,
                      train__selection_max_rows=32, train__selection_stride=16,
                      train__ckpt_every_steps=2)
    store = daily_store()
    full = _run(cfg, tmp_path / "full", store)
    assert full["history"][0]["steps"] > 3
    with pytest.raises(_Crash):
        _run(cfg, tmp_path / "part", store, hooks={"step_end": _crash_at(3)})
    resumed = _run(cfg, tmp_path / "part", store, resume=True)
    _same_run(full, tmp_path / "full", resumed, tmp_path / "part")
