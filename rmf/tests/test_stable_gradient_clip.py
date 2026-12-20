"""Overflow-safe native L2 gradient clipping, preserving the ordinary path."""
import math
import pytest
import torch
from rmf import trainer as T

DEVICES=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype,value",[(torch.float32,1e20),(torch.float32,2e38),(torch.float64,1e200)])
def test_finite_large_gradients_are_clipped_not_erased(device,dtype,value):
    p=torch.nn.Parameter(torch.zeros(2,device=device,dtype=dtype))
    q=torch.nn.Parameter(torch.zeros(1,device=device,dtype=dtype))
    p.grad=torch.tensor([value,-value],device=device,dtype=dtype)
    q.grad=torch.tensor([value*.5],device=device,dtype=dtype)
    p0=p.grad.detach().cpu().double().clone();q0=q.grad.detach().cpu().double().clone()
    expected=math.hypot(*p0.tolist(),*q0.tolist())
    norm=T.clip_grad_norm_stable_([p,q],.7,foreach=True)
    assert math.isfinite(float(norm))
    assert float(norm)==pytest.approx(expected,rel=2e-7)
    torch.testing.assert_close(p.grad.cpu().double(),p0/expected*.7,rtol=2e-7,atol=1e-12)
    torch.testing.assert_close(q.grad.cpu().double(),q0/expected*.7,rtol=2e-7,atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_finite_gradient_is_clipped_when_its_norm_exceeds_float64(device):
    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64, device=device))
    p.grad = torch.tensor([1.7e308, -1.7e308], dtype=p.dtype, device=device)
    norm = T.clip_grad_norm_stable_([p], 1.)
    assert torch.isposinf(norm)
    torch.testing.assert_close(p.grad, p.new_tensor([1., -1.]) / math.sqrt(2.))

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
@pytest.mark.parametrize("max_norm",[.1,1.,100.])
def test_ordinary_gradients_remain_bit_equal_to_torch(device,dtype,max_norm):
    rng=torch.Generator().manual_seed(11)
    a,b=[torch.nn.Parameter(torch.zeros(n,device=device,dtype=dtype)) for n in (31,17)]
    a.grad=torch.randn(31,generator=rng,dtype=dtype).to(device);b.grad=torch.randn(17,generator=rng,dtype=dtype).to(device)
    p,q=[torch.nn.Parameter(x.detach().clone()) for x in (a,b)]
    p.grad=a.grad.clone();q.grad=b.grad.clone()
    ref=torch.nn.utils.clip_grad_norm_([a,b],max_norm,foreach=True)
    got=T.clip_grad_norm_stable_([p,q],max_norm,foreach=True)
    assert torch.equal(ref,got)
    assert torch.equal(a.grad,p.grad) and torch.equal(b.grad,q.grad)

@pytest.mark.parametrize("bad",[float("nan"),float("inf"),float("-inf")])
def test_genuine_nonfinite_gradient_raises_before_mutation(bad):
    p=torch.nn.Parameter(torch.zeros(2));p.grad=torch.tensor([bad,2.])
    original=p.grad.clone()
    with pytest.raises(FloatingPointError,match="non-finite gradient") as err:
        T.clip_grad_norm_stable_([p],1.)
    assert err.value.code == "LATVORA_TRAINING_GRADIENT_NONFINITE"
    torch.testing.assert_close(p.grad,original,rtol=0,atol=0,equal_nan=True)

def test_nonfinite_loss_rejected_before_gradient_change():
    p=torch.nn.Parameter(torch.zeros(2));p.grad=torch.tensor([3.,4.])
    original=p.grad.clone()
    with pytest.raises(FloatingPointError,match="non-finite loss") as err:
        T.clip_grad_norm_stable_([p],1.,loss=torch.tensor(float("inf")))
    assert err.value.code == "LATVORA_TRAINING_LOSS_NONFINITE"
    assert torch.equal(p.grad,original)

@pytest.mark.parametrize(("field", "invalid", "base", "code"), [
    ("effective_scale", float("nan"), ValueError, "LATVORA_TRAINING_SCALE_INVALID"),
    ("prediction_valid", False, FloatingPointError, "LATVORA_TRAINING_PREDICTION_INVALID"),
])
def test_invalid_training_domain_has_a_code_before_clipping(field, invalid, base, code):
    p = torch.nn.Parameter(torch.zeros(2))
    p.grad = torch.tensor([3., 4.])
    with pytest.raises(base) as err:
        T.clip_grad_norm_stable_([p], 1., **{field: torch.tensor(invalid)})
    assert err.value.code == code
    torch.testing.assert_close(p.grad, torch.tensor([3., 4.]), rtol=0., atol=0.)
