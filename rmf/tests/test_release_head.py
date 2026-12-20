"""The head of the release network (pooled shape L19, structured location L15, unit head scale L16, zero drift L21, the
state-dependent shape L32, the term-structure skip L17 ``termstruct_q``; SELF and REL) -- the kept halves of two tests of
files that a later purge phase removes whole (purge plan phase 2, section 2.7), re-stated on the release network:

* ``test_models::test_init_distribution_moments_and_distinct_components`` (the initial mixture; there on families B / C):
  at initialisation the mixture is the standardised initial mixture -- zero mean, unit variance, equal weights, components
  evenly spaced over [-0.5, 0.5], one common sigma, the same for every row and query;
* ``test_loc_signals::test_zero_drift_pooled_shape_mean_is_zero_whatever_the_weights`` (L21; there on the pooled head
  without the skip / L32): with zero drift and no explicit location term the mixture mean is exactly 0 and the variance
  exactly 1 WHATEVER the head's weights; the components still carry the shape.  The release profiles switch the L25
  own-return location term on (``net.loc_own``): it is the only thing that moves the mean, so the property is checked
  with ``loc_own=false`` (a valid kept value) and, with it on, the mean moves.

Synthetic data, CPU."""
from __future__ import annotations

import numpy as np
import pytest
import torch

import release_shape as RS
from conftest import build_world, small_overrides
from rmf import dist
from rmf.config import load_config
from rmf.models.net import Net
from rmf.sampler import anchors, build_batch
from rmf.synthetic import make_async_bars
from rmf.trainer import batch_to_torch, net_config_from

DAY = 86400.0
DAY_NS = int(DAY * 1e9)
D_Q = np.array([0, 0, 1, 1, 1], dtype=np.int64)
H_Q = np.array([1, 3, 1, 5, 21], dtype=np.int64)


@pytest.fixture(scope="module", params=RS.VARIANTS)
def release_world(request):
    v = request.param
    cfg = load_config(overrides=small_overrides() + RS.overrides(v))
    bars, inst = make_async_bars(10, 420, DAY, 3)
    w = build_world(bars, inst, cfg, bar_seconds=DAY)
    lo = w.truth["t0_ns"] + 200 * DAY_NS
    items = anchors(w.prepared, w.panel, lo, lo + 40 * DAY_NS, mode="event", event_max=1)[:24]
    b = build_batch(w.prepared, items, w.panel, D_Q, H_Q, w.dcfg, exit_before_ns=None, with_labels=False)
    return v, w, b


def _net(w, b, seed=0, **kw) -> Net:
    n = dict(RS.net_section(w.cfg["net"]["mode"]), mixture_k=kw.pop("mixture_k", 4), scale_hidden=8, **kw)
    ncfg = net_config_from({**w.cfg["net"], **n}, w.meta, n_features=w.prepared.n_features, n_q=int(b["tgt_q"].shape[-1]))
    torch.manual_seed(seed)
    return Net(ncfg.validate(), lookback=w.dcfg.lookback).eval()


def _moments(o):
    wgt = torch.softmax(o["logits"], -1)
    mean = (wgt * o["mu"]).sum(-1)
    var = (wgt * (o["sigma"] ** 2 + (o["mu"] - mean.unsqueeze(-1)) ** 2)).sum(-1)
    return wgt, mean, var


@pytest.mark.parametrize("k", [1, 2, 4])
def test_initial_mixture_of_the_release_head_is_the_standardised_initial_mixture(release_world, k):
    v, w, b = release_world
    net = _net(w, b, mixture_k=k)
    assert net.encoder is None and net.fusion is None and net.cross is None            # the release blocks only
    assert (net.xs is not None) is (v == "rel")
    with torch.no_grad():
        out = net(batch_to_torch(b, torch.device("cpu")))
    lg, mu, sg = out["logits"], out["mu"], out["sigma"]
    B, Q = len(b["tgt_cat"]), len(D_Q)
    assert lg.shape == mu.shape == sg.shape == (B, Q, k)
    mean, var = dist.gmm_mean(lg, mu, sg), dist.gmm_var(lg, mu, sg)
    assert float(mean.abs().max()) < 1e-6 and float((var - 1).abs().max()) < 1e-5
    wgt = torch.softmax(lg, -1)
    assert torch.allclose(wgt, torch.full_like(wgt, 1.0 / k), atol=1e-7)
    m0 = mu[0, 0]
    if k > 1:
        gaps = m0[1:] - m0[:-1]
        assert float(gaps.min()) > 0.9 / (k - 1)                          # distinct, evenly spaced over [-0.5, 0.5]
        assert m0[0].item() == pytest.approx(-0.5, abs=1e-5) and m0[-1].item() == pytest.approx(0.5, abs=1e-5)
    else:
        assert m0.item() == pytest.approx(0.0, abs=1e-6) and sg.min().item() == pytest.approx(1.0, abs=1e-5)
    assert torch.allclose(sg, sg[0, 0].expand_as(sg), atol=1e-6)         # common sigma
    assert torch.allclose(mu, mu[:1, :1].expand_as(mu), atol=1e-7)       # the same mixture for every row and query


def _perturb_head(net: Net, seed=1) -> Net:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.head.named_parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=g))
        if net.loc_own is not None:
            for p in net.loc_own.parameters():
                p.add_(0.3 * torch.randn(p.shape, generator=g))
    return net


def test_zero_drift_release_head_has_mean_zero_and_unit_variance_whatever_the_weights(release_world):
    v, w, b = release_world
    tb = batch_to_torch(b, torch.device("cpu"))
    net = _perturb_head(_net(w, b, loc_own=False))
    assert not any(k.endswith("head.drift") for k in net.state_dict())                 # zero drift: no drift tensor
    assert {"head.shape_lin.weight", "head.shape_lin.bias", "head.shape_state_w", "head.shape_state_b"} <= set(net.state_dict())
    with torch.no_grad():
        o = net(tb)
    _, mean, var = _moments(o)
    assert float(mean.abs().max()) < 1e-6 and torch.allclose(var, torch.ones_like(var), atol=1e-5), v
    assert float(o["mu"].abs().max()) > 0.05                                           # the components still carry the shape
    # the release head with the L25 term: the same perturbation moves the mean (the only location term)
    on = _perturb_head(_net(w, b, loc_own=True))
    with torch.no_grad():
        o2 = on(tb)
    _, mean2, var2 = _moments(o2)
    assert float(mean2.abs().max()) > 1e-4 and torch.allclose(var2, torch.ones_like(var2), atol=1e-5)
