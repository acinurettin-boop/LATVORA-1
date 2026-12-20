"""Auxiliary parameters and effective weights at a training rollback."""
import copy
from types import SimpleNamespace

import pytest
import torch

from rmf import adapt_layers as A, trainer as T


@pytest.mark.parametrize("dora", [False, True])
@pytest.mark.parametrize("kind", ["raw", "ema"])
def test_restart_has_no_adapter_state_from_the_rejected_epoch(dora, kind):
    net = torch.nn.Sequential(torch.nn.Linear(4, 5), torch.nn.Linear(5, 3))
    lo = A.LoRAHooks(net, rank=2, dora=dora)
    lo.freeze_base()
    opt = torch.optim.AdamW(lo.params())
    r = SimpleNamespace(net=net, opt=opt, ema=T.WeightEMA(net, .9), lora=lo, dir_uw=None)
    try:
        with torch.no_grad():
            for _, _, _, b in lo.mods:
                b.fill_(.12)
        merged = copy.deepcopy(net.state_dict())
        if kind == "ema":
            for k in merged:
                merged[k].mul_(.85)
        ck = dict(model=merged, lora_state=lo.state(), state={"best_weights":kind})
        for _ in range(2):
            opt.zero_grad()
            net(torch.ones((3, 4))).square().mean().backward()
            opt.step()
            assert opt.state
            T._restart_selected(r, ck)
            assert not opt.state and r.ema.n == 0
            for k, value in net.state_dict().items():
                assert torch.equal(r.ema.shadow[k], merged[k])
                assert torch.equal(value, merged[k])
            for n, _, a, b in lo.mods:
                assert torch.equal(a, ck["lora_state"]["A"][n])
                expected_b = ck["lora_state"]["B"][n] if kind == "raw" else torch.zeros_like(b)
                assert torch.equal(b, expected_b)
    finally:
        lo.merge()


@pytest.mark.parametrize("bad", [None, torch.zeros(3), torch.tensor([0., 0., 0., float("nan")]), torch.ones(4).long()])
def test_restart_rejects_missing_or_invalid_auxiliary_state(bad):
    r = SimpleNamespace(dir_uw=torch.nn.Parameter(torch.ones(4)))
    with pytest.raises(T.CheckpointError, match="dir_uw"):
        T._restore_dir_uw(r, {"dir_uw":bad}, "best")
    assert torch.equal(r.dir_uw, torch.ones(4))
