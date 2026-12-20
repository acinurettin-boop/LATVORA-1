"""Direction training and inference must remain independent across issues and requests."""
import numpy as np
import torch

from rmf import trainer
from rmf.models.dir_core import DirectionCore
from rmf.models.net import NetConfig
from test_regression_gradient_paths import loss_probe, synthetic_store  # noqa: F401
from test_multires_extras import DC_ON, SU, _perturb, _toy


def test_sharpe_retains_direction_gradient_when_all_issue_times_differ(loss_probe, monkeypatch):
    group = trainer._cs_groups
    def disjoint(asof, *args):
        return group(np.arange(len(asof)), *args)
    monkeypatch.setattr(trainer, "_cs_groups", disjoint)
    before = loss_probe()
    after = loss_probe("w_diff_sharpe")
    assert not torch.equal(before[2], after[2])
    assert torch.equal(before[0], after[0]) and torch.equal(before[1], after[1])


def test_nested_prediction_does_not_overwrite_request_physical_band(monkeypatch):
    core = DirectionCore(NetConfig(**{**SU, **DC_ON, "mode":"self", "physical_time_basis":True}), "self").eval()
    _perturb(core)
    outer = _toy(b=2)
    inner = _toy(b=5)
    def predict(batch):
        shape = (*batch["queries"].shape[:2], 4)
        return core(batch,None,torch.zeros(shape),torch.zeros(shape),torch.ones(shape))[0]
    with torch.no_grad():
        reference = predict(outer)
        features = core.features
        def interleaved(batch,*args,**kwargs):
            if batch is outer:
                predict(inner)
            return features(batch,*args,**kwargs)
        monkeypatch.setattr(core, "features", interleaved)
        assert torch.equal(predict(outer), reference)
