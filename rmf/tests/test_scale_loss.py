"""The loss in the volatility standardisation and the effective scale (``models/net.py effective_scale``):
``z = y / (scale * scale_mult)``, NLL + log(scale_mult), CRPS * scale_mult -- the loss-space contract of the scale branch of
both release models.  Moved here unchanged from ``test_family_d.py`` (purge plan phase 2; the family B / C identity half of
the effective-scale test stays there until the network phase).  CPU."""
from __future__ import annotations

import math

import numpy as np
import torch

from rmf import dist as D
from rmf.models.net import effective_scale


def test_effective_scale_torch_and_numpy():
    sc = np.array([[0.01, 0.02], [0.0, 0.5]], dtype=np.float32)
    m = np.array([[1.0, 2.0], [3.0, 0.5]])
    out_np = effective_scale({"scale": sc}, {"scale_mult": m})
    assert out_np.dtype == np.float64 and np.array_equal(out_np, sc.astype(np.float64) * m)
    out_t = effective_scale({"scale": torch.as_tensor(sc)}, {"scale_mult": torch.as_tensor(m)})
    assert out_t.dtype == torch.float32
    np.testing.assert_allclose(out_t.numpy(), sc * m.astype(np.float32), rtol=1e-6)
    out_mix = effective_scale({"scale": sc}, {"scale_mult": torch.as_tensor(m)})        # numpy scale, tensor multiplier
    assert np.array_equal(out_mix, out_np)
    assert (effective_scale({"scale": sc}, {"scale_mult": np.ones_like(m)}) == sc).all()


def test_loss_in_the_protocol_standardisation_equals_the_loss_of_the_rescaled_mixture():
    rng = np.random.default_rng(0)
    B, Q, K = 5, 3, 4
    lg = torch.as_tensor(rng.normal(size=(B, Q, K)))
    mu = torch.as_tensor(rng.normal(size=(B, Q, K)) * 0.5)
    sg = torch.as_tensor(rng.uniform(0.3, 1.5, size=(B, Q, K)))
    y = torch.as_tensor(rng.normal(size=(B, Q)) * 0.02)
    scale = torch.as_tensor(rng.uniform(0.01, 0.03, size=(B, Q)))
    m = torch.as_tensor(np.exp(rng.uniform(-1, 1, size=(B, Q))))
    z = y / (scale * m)
    nll_t = D.gmm_nll(lg, mu, sg, z) + torch.log(m)
    crps_t = D.gmm_crps(lg, mu, sg, z) * m
    z0 = y / scale
    torch.testing.assert_close(nll_t, D.gmm_nll(lg, mu * m[..., None], sg * m[..., None], z0), rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(crps_t, D.gmm_crps(lg, mu * m[..., None], sg * m[..., None], z0), rtol=1e-10, atol=1e-10)


def test_uncorrected_z_space_loss_would_reward_inflating_the_scale_term_and_the_corrected_one_does_not():
    """Why trainer.train adds log(scale_mult) to the NLL and multiplies the CRPS by scale_mult: a model whose z-space
    mixture is fixed at N(0,1) and whose only freedom is the multiplier m is only well specified at m = 1 (true z0 ~ N(0,1))."""
    rng = np.random.default_rng(1)
    z0 = torch.as_tensor(rng.standard_normal(40_000))
    lg, mu, sg = torch.zeros(40_000, 1), torch.zeros(40_000, 1), torch.ones(40_000, 1)
    ms = np.exp(np.linspace(-1, 1, 41))
    corrected, naive = [], []
    for m in ms:
        zp = z0 / m
        nll, crps = D.gmm_nll(lg, mu, sg, zp), D.gmm_crps(lg, mu, sg, zp)
        corrected.append(float((nll + math.log(m) + crps * m).mean()))
        naive.append(float((nll + crps).mean()))
    assert abs(ms[int(np.argmin(corrected))] - 1.0) < 0.1                       # minimum at the true scale
    assert int(np.argmin(naive)) == len(ms) - 1                                 # naive loss: saturates at the clip
