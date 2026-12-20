"""Section B gaps: xs.loc_R and the pooled UNKNOWN prior, the scale-encoder stage, pool alignment, fitted ternary slope."""
import numpy as np
import pytest
import torch

from rmf import ternary, trainer
from rmf.models.xs import XsTerm


def _batch(b=6, q=3, s=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    queries = torch.stack([torch.zeros(b, q), torch.arange(1, q + 1).float().expand(b, q)], -1)
    return queries, torch.randn(b, s, generator=g), torch.randn(b, 5 + 4, generator=g)


def test_conditional_and_hidden_location_use_distinct_target_inputs():
    queries, xs, own = _batch()
    group = torch.tensor([0, 1, 2, 1, 2, 0])
    has = torch.ones(6, dtype=torch.bool)
    kw = dict(hidden=4, n_own=own.shape[1], seed=3, loc=True, hidden_loc=True)
    hidden = XsTerm(3, 4, **kw)
    both = XsTerm(3, 4, **kw, loc_own=True)
    with torch.no_grad():
        hidden.loc_R.fill_(.1)
        both.load_state_dict(hidden.state_dict(), strict=False)
    n = torch.full((6,), 8.)
    own.requires_grad_()
    expected = hidden.location(queries, xs, group, has, xs_n=n, own=own)
    actual = both.location(queries, xs, group, has, xs_n=n, own=own, own_ret=own[:, 0])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward()
    for p in (both.loc_R, both.loc_C):
        assert p.grad.isfinite().all() and p.grad[1:].abs().sum() > 0
        assert p.grad[0].abs().sum() == 0


def test_loc_r_zero_start_then_learns_and_pooled_prior_serves_unknown():
    queries, xs, own = _batch()
    group = torch.tensor([0, 1, 2, 1, 2, 0])
    has = torch.ones(6, dtype=torch.bool)
    n = torch.full((6,), 8.)
    kw = dict(hidden=4, n_own=own.shape[1], seed=3, loc=True)
    base, new = XsTerm(3, 4, **kw), XsTerm(3, 4, **kw, hidden_loc=True)
    new.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        for name in ("loc_B",):
            getattr(new, name).normal_()
            getattr(base, name).copy_(getattr(new, name))
    a = base.location(queries, xs, group, has)
    b = new.location(queries, xs, group, has, xs_n=n, own=own)
    assert torch.equal(a, b)                                          # zero start: the network without loc_R
    b.sum().backward()
    assert new.loc_R.grad is not None and new.loc_R.grad[1:].abs().sum() > 0 and new.loc_R.grad[0].abs().sum() == 0
    with pytest.raises(ValueError):
        XsTerm(3, 4, loc=True, hidden_loc=True)                      # needs the block
    pooled = XsTerm(3, 4, **kw, unknown_fallback="pooled_prior")
    with torch.no_grad():
        pooled.loc_B.normal_()
    out = pooled.location(queries, xs, group, has)
    assert out[0].abs().sum() > 0 and out[5].abs().sum() > 0          # UNKNOWN rows read the known-market mean
    tab = pooled._prior(pooled.location_loadings())
    assert torch.allclose(tab[0], pooled.location_loadings()[1:].mean(0))  # the prior row is the known-row mean
    assert XsTerm(3, 4, **kw).location(queries, xs, group, has)[0].abs().sum() == 0      # default: exactly zero


def test_scale_encoder_stage_is_a_warm_trainable_mode():
    assert "scale_encoder" in trainer.TRAINABLE_WARM
    assert "scale_encoder" not in trainer.TRAINABLE                   # update.trainable keeps its enum


def test_fitted_horizon_slope_recovers_a_stronger_carry_and_validates():
    rng = np.random.default_rng(0)
    n, bar = 4000, 3600 * 10**9
    times = (np.arange(n) // 2) * bar
    z = rng.normal(size=n) * .6
    y = np.where(rng.random(n) < 1 / (1 + np.exp(-(2. * z))), 1., -1.)
    k = ternary.fit_horizon_slope(z, y, times, bar_ns=bar, base=0.)
    assert 1.5 < k <= ternary._SLOPE_MAX
    assert ternary.fit_horizon_slope(z[:10], y[:10], times[:10], bar_ns=bar, base=0.) == 1.
    flat = [0.] * ternary._FLAT
    spec = {"version": 1, "peers": False, "cells": {"0,1": {}},
            "horizons": {"cells": {"0,4": {"base": 0., "flat": flat, "flat_alpha": 0., "prior": .1, "slope": 9.}}}}
    with pytest.raises(ValueError):
        ternary._validate_horizons(spec, lambda v: isinstance(v, float) and np.isfinite(v))
    spec["horizons"]["cells"]["0,4"]["slope"] = 1.5
    ternary._validate_horizons(spec, lambda v: isinstance(v, float) and np.isfinite(v))
