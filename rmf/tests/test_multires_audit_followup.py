"""Regressions for optional learning paths and chronological evaluation."""
from pathlib import Path

import numpy as np
import pytest
import torch

from rmf.models.dir_extras import OddSequence, ScaleExtras
from rmf.online_calibration import replay_online_coverage
from rmf.tail_splice import apply_tail_splice, fit_tail_splice


def test_opt_in_gru_uses_only_supplied_generator():
    state = torch.get_rng_state()
    OddSequence(torch.Generator().manual_seed(3), "gru", 8)
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("mixed", [True, False])
def test_nrm_partial_window_has_finite_kl_and_gradient(mixed):
    mod = ScaleExtras(True,False)
    mod.kl_on = True
    if not mixed:
        mod.half()
    x = torch.ones(2,8,dtype=mod.weight.dtype)
    live = torch.tensor([[False]*8,[True,False]*4])
    with torch.autocast("cpu", dtype=torch.float16, enabled=mixed):
        y = mod.nrm_log_rv(x,live)
    assert torch.isfinite(mod.last_kl) and mod.last_kl.abs() < 1e-6
    (y.sum()+mod.last_kl).backward()
    assert torch.isfinite(mod.score.grad).all()


def test_gpd_one_sided_fit_is_monotone_with_exact_endpoints():
    u = np.linspace(0,1,401)
    fit = fit_tail_splice(np.linspace(.0001,.04,200))
    out = apply_tail_splice(u,fit)
    assert out[0] == 0 and out[-1] == 1 and np.all(np.diff(out)>=0)
    heavy = {"lo":.05, "lower":{"xi":.5,"beta":1.,"mass":.05},"upper":None}
    assert apply_tail_splice([0.],heavy)[0] == 0.


def test_phase_does_not_see_future_horizons():
    u = np.full(31,.99)
    a = np.arange(len(u))
    h = np.ones_like(a)
    h[-1] = 10
    changed = replay_online_coverage(u,a,a+h,h,method="multiqt_phase")
    prefix = replay_online_coverage(u[:-1],a[:-1],a[:-1]+1,h[:-1],method="multiqt_phase")
    assert changed["mean_level"][.8] == pytest.approx((30*prefix["mean_level"][.8]+.8)/31)




@pytest.mark.parametrize("clock", [60, 300, 900, 3600, 14400, 86400])
def test_intraday_half_variance_matches_direct_geometric_average(clock):
    from rmf.models.persistent_scale import persistent_scale
    h = torch.arange(1., 97, dtype=torch.float16)
    q = torch.stack([torch.zeros_like(h), h], dim=-1)[None]
    r = torch.tensor([-8., 0., 8.], dtype=h.dtype, requires_grad=True)
    actual, _ = persistent_scale(torch.zeros(3,96,dtype=h.dtype),r,torch.ones(3,dtype=torch.bool),q,2.,clock)
    p = np.cumsum(2.**(-np.arange(1,97)*clock/864000.))/np.arange(1,97)
    ref = .325*np.maximum(0,1-5/np.arange(1,97))*np.log(p+(1-p)*np.exp(-r.detach().double().numpy()[:,None]))
    np.testing.assert_allclose(actual.detach().numpy(),ref,atol=.003,rtol=.002)
    actual.sum().backward()
    assert torch.isfinite(r.grad).all()


def test_nearly_constant_variance_clock_preserves_extreme_long_run_component():
    from rmf.models.persistent_scale import persistent_scale
    q = torch.tensor([[[0.,21.]]],dtype=torch.float64)
    r = torch.tensor([-900.],dtype=q.dtype,requires_grad=True)
    v,_ = persistent_scale(torch.zeros(1,1,dtype=q.dtype),r,torch.tensor([True]),q,2.,1e-300,1e14)
    log_weight = np.log(np.log(2.)/86400.)+np.log(1e-300)-np.log(1e14)+np.log(11.)
    assert v.item() == pytest.approx(.325*(1.-5./21)*np.logaddexp(0.,log_weight+900.))
    v.sum().backward()
    assert torch.isfinite(r.grad).all()










def test_forecast_comparison_checks_sample_before_allocating_lagged_instruments():
    from rmf.stat_tests import giacomini_white
    with pytest.raises(ValueError, match="at least h"):
        giacomini_white(np.ones(2), np.zeros(2), h=21)
