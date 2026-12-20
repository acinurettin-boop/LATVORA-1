import numpy as np
import pytest
import torch

from rmf.models.net import Net
from rmf.models.path_signatures import path_signatures, signature_scale_term
from rmf.trainer import batch_to_torch
from test_full_hybrid import inputs


def test_trailing_path_matches_scalar_oracle_with_missing_bars():
    rng = np.random.default_rng(123)
    raw = rng.normal(size=(5, 90))
    visible = rng.random(raw.shape) > .25
    raw[~visible] = np.nan
    for end in (1, 5, 21, 22, 60, 90):
        out = path_signatures(torch.tensor(raw[:, :end]), torch.tensor(visible[:, :end]))
        for i in range(len(raw)):
            x = raw[i, :end]
            def valid(n):
                v = x[-n:]
                return v[np.isfinite(v)]
            a, b, c, e = (valid(n) for n in (5, 21, 8, 60))
            pairs = np.asarray([(x[k-1], x[k]) for k in range(max(1,end-21),end)
                                if np.isfinite(x[k-1]+x[k])]).reshape(-1,2)
            expected = [a.sum()/np.sqrt(len(a)) if len(a)>=3 else 0.,
                        ((b[b<0]**2).sum()+2)/((b**2).sum()+4),
                        np.log(((c**2).sum()+4)/(len(c)+4)/(((e**2).sum()+8)/(len(e)+8))),
                        2*np.prod(pairs,axis=1).sum() / ((pairs**2).sum()+8)]
            np.testing.assert_allclose(out[i].numpy(), expected, atol=1e-7, rtol=1e-7)


def test_all_masked_is_neutral_and_all_readouts_differentiate():
    rng = torch.Generator().manual_seed(47)
    x = torch.randn((8,64),generator=rng)
    h = torch.tensor([[1.,5.,21.]]).expand(8,3)
    w = torch.zeros((4,2),requires_grad=True)
    mask = torch.ones_like(x,dtype=torch.bool)
    assert torch.equal(signature_scale_term(x,~mask,h,torch.rand_like(w)), torch.zeros_like(h))
    prediction = signature_scale_term(x,mask,h,w)
    (prediction * torch.randn(h.shape,generator=rng)).sum().backward()
    assert (w.grad.abs()>0).all()
    assert torch.equal(prediction,torch.zeros_like(h))
    padded = torch.tensor([[0., 1.]]).expand(x.shape[0], -1)
    term = signature_scale_term(x, mask, padded, torch.ones_like(w))
    torch.testing.assert_close(term[:, 0], term[:, 1], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_path_statistics_preserve_precision_and_support_mixed_readout(dtype):
    x = torch.linspace(-512., 512., 64).reshape(1, -1).to(dtype)
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[:, ::7] = False
    x[~mask] = torch.nan
    h = torch.tensor([[1., 5., 21.]])
    weight = torch.ones(4, 2, dtype=torch.float32, requires_grad=True)
    result = path_signatures(x, mask)
    reference = path_signatures(x.double(), mask)
    torch.testing.assert_close(result.double(), reference, rtol=2e-6, atol=1e-7)
    readout = signature_scale_term(x, mask, h, weight)
    assert torch.isfinite(readout).all()
    readout.sum().backward()
    assert torch.isfinite(weight.grad).all()


def test_full_hybrid_same_start_and_parameters_in_normal_forward(inputs):
    cfg, raw = inputs
    torch.manual_seed(23)
    base = Net(cfg,lookback=64).eval()
    torch.manual_seed(23)
    new = Net(cfg.replace(path_signature_scale=True),lookback=64).eval()
    assert "path_signature_scale" not in base.cfg.to_dict()
    assert new.cfg.to_dict()["path_signature_scale"] is True
    assert sum(p.numel() for p in new.parameters()) == 8 + sum(p.numel() for p in base.parameters())
    b = batch_to_torch(raw,"cpu")
    initial, out = base(b), new(b)
    for key in ("scale_mult","logits","mu","sigma"):
        torch.testing.assert_close(out[key],initial[key],rtol=0,atol=0)
    out["scale_mult"].sum().backward()
    assert (new.scale_branch.path_signature_weight.grad.abs().sum(1)>0).all()
    with pytest.raises(ValueError, match="60"):
        Net(cfg.replace(path_signature_scale=True),lookback=32)
