"""Learned Student-t tail + stick-breaking regime gate (models/tailguard.py) and isotonic helpers (isotonic.py)."""
import numpy as np
import pytest
import torch

from rmf import config as C
from rmf.isotonic import IsotonicProbability, corp_brier, pava, venn_abers
from rmf.models.tailguard import LearnedTail


def test_learned_tail_keeps_variance_symmetry_and_starts_equal_regimes():
    torch.manual_seed(0)
    lt = LearnedTail(4, regimes=3)
    b, q = 5, 3
    half = torch.randn(b, q, 2)
    l = torch.cat((half, half), -1)
    m = torch.cat((torch.ones(b, q, 2), -torch.ones(b, q, 2)), -1) * 0.1
    s = torch.rand(b, q, 4) + 0.5
    h = torch.tensor([[1.0, 3.0, 12.0]] * b)
    with torch.no_grad():
        lt.reg_logit.normal_()
    ol, om, os_, nu, pi = lt(l, m, s, h)
    w = torch.softmax(ol, -1)
    w0 = torch.softmax(l + torch.cat(((pi @ lt.reg_logit),) * 2, -1).unsqueeze(1), -1)
    assert torch.allclose((w * (os_ ** 2 + om ** 2)).sum(-1), (w0 * (s ** 2 + m ** 2)).sum(-1), rtol=1e-5)
    assert torch.allclose((w * om).sum(-1), torch.zeros(b, q), atol=1e-6)          # mirror symmetry kept
    assert torch.allclose(nu, torch.full_like(nu, 30.0), rtol=1e-5)
    assert torch.allclose(LearnedTail(4, regimes=3).regime_probs(l, s), torch.full((b, 3), 1 / 3), atol=1e-6)
    (ol.logsumexp(-1).sum() + os_.sum()).backward()
    assert lt.raw_nu.grad is not None and lt.gate.weight.grad is not None


def test_learned_tail_keys_are_default_off_and_validated():
    d = C.load_defaults()
    assert d["net"]["tailguard_mode"] == "" and d["net"]["tail_regimes"] == 0
    from rmf.models.net import NetConfig
    with pytest.raises(Exception, match="tailguard"):
        NetConfig.from_dict({**d["net"], "tailguard_mode": "learned_t"})


def test_pava_isotonic_venn_abers_and_corp():
    assert np.allclose(pava([1, 3, 2, 4]), [1, 2.5, 2.5, 4])
    rng = np.random.default_rng(1)
    p = rng.uniform(size=400)
    y = (rng.uniform(size=400) < p ** 2).astype(float)
    iso = IsotonicProbability.fit(p, y)
    assert np.all(np.diff(iso.apply(np.linspace(0, 1, 50))) >= 0)
    p0, p1, pm = venn_abers(p[:300], y[:300], p[300:310])
    assert np.all(p0 <= p1 + 1e-12) and np.all((pm >= 0) & (pm <= 1))
    d = corp_brier(p, y)
    assert d["score"] == pytest.approx(d["mcb"] - d["dsc"] + d["unc"])
    assert d["mcb"] >= -1e-12 and d["dsc"] >= -1e-12
