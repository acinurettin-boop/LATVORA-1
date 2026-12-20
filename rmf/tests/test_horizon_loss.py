"""Horizon weighting must be causal, normalized and default-bit-identical."""
import numpy as np
import pytest
import torch

from rmf.horizon_loss import horizon_loss_mean
from rmf.config import load_config, config_hash
from rmf.trainer import artifact_train_section


def _tensors():
    per = torch.tensor([[2.0, 4.0, 6.0], [1.0, 3.0, 9.0]],
                       dtype=torch.float64, requires_grad=True)
    valid = torch.tensor([[True, True, False], [True, False, True]])
    q = torch.tensor([[[1., 1.], [1., 5.], [1., 21.]],
                      [[1., 1.], [1., 5.], [1., 21.]]])
    return per, valid, q


def test_exact_default_mean_and_gradient():
    p,v,q=_tensors()
    old=(p*v).sum()/v.sum().clamp_min(1)
    new=horizon_loss_mean(p,v,q,0.0)
    assert torch.equal(old,new)
    new.backward()
    torch.testing.assert_close(p.grad,v.to(p.dtype)/v.sum(),rtol=0,atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("power", [0.0, 0.45])
def test_finite_horizon_reduction_preserves_legacy_value_and_gradient(dtype, power):
    original, valid, queries = _tensors()
    per = original.detach().to(dtype).requires_grad_()
    weights = queries[..., 1].to(dtype).pow(-power) * valid.to(dtype)
    legacy = (per * weights).sum() / weights.sum()
    actual = horizon_loss_mean(per, valid, queries, power)
    assert torch.equal(actual, legacy)
    actual_grad = torch.autograd.grad(actual, per, retain_graph=True)[0]
    assert torch.equal(actual_grad, torch.autograd.grad(legacy, per)[0])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("power", [0.0, 0.45])
def test_invalid_nonfinite_losses_are_excluded_but_valid_ones_are_visible(dtype, power):
    per = torch.tensor([[2.0, float("nan"), float("inf"), -float("inf")]], dtype=dtype, requires_grad=True)
    valid = torch.tensor([[True, False, False, False]])
    queries = torch.tensor([[[1., 1.], [1., 3.], [0., 5.], [0., 9.]]])
    masked = horizon_loss_mean(per, valid, queries, power)
    assert masked.item() == 2.0
    assert torch.equal(torch.autograd.grad(masked, per)[0], torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=dtype))

    all_masked = horizon_loss_mean(per, torch.zeros_like(valid), queries, power)
    assert all_masked.item() == 0.0
    assert torch.equal(torch.autograd.grad(all_masked, per)[0], torch.zeros_like(per))

    for index in (1, 2, 3):
        unmasked = valid.clone()
        unmasked[0, index] = True
        assert not torch.isfinite(horizon_loss_mean(per, unmasked, queries, power))


def test_shorter_horizon_gets_higher_weight_without_changing_global_scale():
    p,v,q=_tensors()
    got=horizon_loss_mean(p,v,q,0.45)
    w=q[...,1].to(p.dtype).pow(-0.45)*v
    torch.testing.assert_close(got,(p*w).sum()/w.sum(),rtol=0,atol=1e-14)
    assert w[0,0]>w[0,1]>w[1,2]
    got.backward()
    assert torch.isfinite(p.grad).all()
    assert p.grad[0,2]==0 and p.grad[1,1]==0


def test_all_invalid_query_has_zero_loss():
    p,v,q=_tensors();v[:]=False
    loss=horizon_loss_mean(p,v,q,0.45)
    assert loss.item()==0
    loss.backward()
    assert torch.count_nonzero(p.grad)==0


def test_single_valid_query_does_not_change_loss():
    p,v,q=_tensors();v[:]=False;v[0,2]=True
    loss=horizon_loss_mean(p,v,q,1.)
    assert loss.item()==pytest.approx(p[0,2].item())


def test_bad_options_and_shapes_fail():
    p,v,q=_tensors()
    for power in (-0.1,2.1,float('nan'),float('inf')):
        with pytest.raises(ValueError,match="power"):
            horizon_loss_mean(p,v,q,power)
    with pytest.raises(ValueError,match="queries"):
        horizon_loss_mean(p,v,q[:,:2],0.45)
    with pytest.raises(ValueError,match="horizons"):
        bad=q.clone();bad[:,1,1]=0
        horizon_loss_mean(p,v,bad,0.45)


def test_explicit_default_identity_matches_old_configuration():
    base=load_config()
    explicit=load_config(overrides=["train.horizon_loss_power=0"])
    alt=load_config(overrides=["train.horizon_loss_power=0.45"])
    assert base["train"]["horizon_loss_power"]==0
    assert config_hash(base)==config_hash(explicit)
    assert config_hash(base)!=config_hash(alt)
    assert "horizon_loss_power" not in artifact_train_section(base["train"])
    assert artifact_train_section(alt["train"])["horizon_loss_power"]==0.45


def test_real_trainer_accepts_opt_in_and_persists_training_weight(tmp_path):
    from test_relational_training import WEIGHTS,build_store,planted_parts,self_cfg
    from rmf import trainer
    from rmf.artifact import load_artifact
    frames,recs=planted_parts(seed=31)
    store=build_store(frames,recs,"horizon-weighted")
    cfg=self_cfg(str(tmp_path/"store"),**{
        "train.max_epochs":1,
        "train.horizon_loss_power":0.45,
        "data.batch":256,
        "data.row_stride":2,
    })
    rep=trainer.train(cfg,tmp_path/"model",device="cpu",weights=WEIGHTS,store=store)
    art=load_artifact(tmp_path/"model"/"model.rmf")
    assert art.configs["train"]["horizon_loss_power"]==0.45
    assert rep["history"][0]["train_loss"]>0
