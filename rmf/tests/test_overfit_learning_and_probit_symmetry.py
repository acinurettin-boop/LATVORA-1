"""Regression tests for coarse-REL overfitting regularization, balanced daily directional defaults,
and Sterbenz-symmetric probit PIT recalibration moments."""
from __future__ import annotations

from fractions import Fraction
import math

import numpy as np
import pytest
import torch

from rmf.calibration import (
    CalibratedMixture,
    _sterbenz_unit_knots,
    fit_conformal_quantile,
    fit_sigma_scale,
    pit_probit_map,
)
from rmf.forecast_distribution import PITPool
from rmf.models.xs import XsTerm
from rmf.profiles import full_hybrid_hpo_space, preset_overrides


@pytest.mark.parametrize("n_knots", [11, 20, 41, 64])
def test_sterbenz_unit_knots_and_symmetric_probit_exact_complement(n_knots: int):
    rng = np.random.default_rng(20261126 + n_knots)
    u_obs = rng.beta(1.6, 1.6, size=512)

    uk = _sterbenz_unit_knots(n_knots)
    assert uk.shape == (n_knots,)
    assert uk[0] == 0.0 and uk[-1] == 1.0
    assert np.all(np.diff(uk) > 0.0)
    for j in range(n_knots):
        assert Fraction(float(uk[j])) + Fraction(float(uk[-1 - j])) == 1

    uk_p, g_p = pit_probit_map(u_obs, n_knots, 50.0, symmetric=True)
    assert np.array_equal(uk_p, uk)
    assert g_p[0] == 0.0 and g_p[-1] == 1.0
    assert np.all(np.diff(g_p) > 0.0)
    for j in range(n_knots):
        assert Fraction(float(g_p[j])) + Fraction(float(g_p[-1 - j])) == 1


def test_symmetric_probit_calibrated_mixture_resolves_zero_origin_pitpool_moments():
    """Symmetric zero-mean GMM + symmetric probit PIT map must resolve exact log-moments without crashing."""
    rng = np.random.default_rng(47)
    u_obs = rng.beta(1.8, 1.8, size=600)
    uk, g = pit_probit_map(u_obs, 41, 50.0, symmetric=True)

    weights = np.array([[0.25, 0.25, 0.25, 0.25]], dtype=np.float64)
    loc = np.array([[-0.8, -0.2, 0.2, 0.8]], dtype=np.float64)
    scale = np.array([[1.2, 0.7, 0.7, 1.2]], dtype=np.float64)

    cm = CalibratedMixture(weights, loc, scale, uk, g[None, :])
    pool = PITPool([cm])
    metrics = pool.metrics(np.array([0.0], dtype=np.float64))
    assert math.isfinite(float(metrics["mean"][0]))
    assert float(metrics["mean"][0]) == 0.0
    assert math.isfinite(float(metrics["std"][0])) and float(metrics["std"][0]) > 0.0
    assert float(metrics["p_up"][0]) == pytest.approx(0.5)
    arith_mean, log_arith_var = pool._arithmetic_summary()
    assert math.isfinite(float(arith_mean[0])) and math.isfinite(float(log_arith_var[0]))


def test_conformal_ecdf_preserves_legacy_knots_while_auto_uses_sterbenz_knots():
    rng = np.random.default_rng(23)
    n = 600
    weights = np.full((n, 2), 0.5, dtype=np.float64)
    mu = np.zeros((n, 2), dtype=np.float64)
    sigma = np.full((n, 2), 1.35, dtype=np.float64)
    z = rng.normal(0.0, 1.0, size=n)
    d = np.zeros(n, dtype=np.int64)
    h = np.ones(n, dtype=np.int64)
    asof = np.arange(n, dtype=np.int64) * 3_600_000_000_000

    base = fit_sigma_scale(weights, mu, sigma, z, d, h, [(0, 1)])
    ecdf_cal = fit_conformal_quantile(
        weights, mu, sigma, z, d, h, asof, [(0, 1)],
        base_cal=base, base="raw", n_knots=41, min_rows=50, conformal_shape="ecdf",
    )
    auto_cal = fit_conformal_quantile(
        weights, mu, sigma, z, d, h, asof, [(0, 1)],
        base_cal=base, base="raw", n_knots=41, min_rows=50, conformal_shape="auto",
    )

    assert np.array_equal(np.asarray(ecdf_cal["knots"][0]["pit_u"]), np.linspace(0.0, 1.0, 41))
    uk_auto = np.asarray(auto_cal["knots"][0]["pit_u"], dtype=np.float64)
    for j in range(41):
        assert Fraction(float(uk_auto[j])) + Fraction(float(uk_auto[40 - j])) == 1


def test_full_hybrid_coarse_rel_scoping_preserves_1m_and_5m():
    # Coarse REL (15m, 1h, 1d) gets normalized 256-unit readout, trunk dropout, joint ridge,
    # and intraday plateau backoff. The daily preset retains ECDF but pruned
    # its unused plateau trio.
    for bar in (900, 3600, 86400):
        ov = preset_overrides("full-hybrid", "REL", bar)
        assert ov["net.rel_hidden"] == 256
        assert ov["net.rel_norm_readout"] is True
        assert ov["net.rel_dropout"] == pytest.approx(0.4)
        assert ov["train.joint_rel_l2"] == pytest.approx(0.20)
        if bar == 86400:
            assert not {"train.plateau_lr_patience", "train.plateau_lr_factor", "train.plateau_restart_best"} & ov.keys()
        else:
            assert ov["train.plateau_lr_patience"] == (1 if bar < 3600 else 6)
            assert ov["train.plateau_lr_factor"] == pytest.approx(0.25)
        assert ov["calibration.conformal_shape"] == ("ecdf" if bar == 86400 else "auto")
        assert ov["calibration.method"] == "conformal_quantile"

    # Daily REL keeps balanced proper-score directional weights by default while preserving HPO options.
    ov_1d = preset_overrides("full-hybrid", "REL", 86400)
    assert ov_1d["train.w_brier"] == pytest.approx(0.05)
    assert ov_1d["train.loc_lr_mult"] == pytest.approx(0.12)
    hpo_1d = full_hybrid_hpo_space("REL", 86400)
    brier_choices = hpo_1d["space"]["train.w_brier"]["choices"]
    loc_choices = hpo_1d["space"]["train.loc_lr_mult"]["choices"]
    assert 0.05 in brier_choices and 0.25 in brier_choices
    assert 0.12 in loc_choices and 0.5 in loc_choices

    # 5m REL takes the 1m / 15m+ readout regularisation; its conformal shape stays default.
    ov_5m = preset_overrides("full-hybrid", "REL", 300)
    assert ov_5m["net.rel_norm_readout"] is True and ov_5m["net.rel_dropout"] == 0.4
    assert ov_5m["train.joint_rel_l2"] == 0.20 and "calibration.conformal_shape" not in ov_5m
    assert ov_5m["train.plateau_lr_patience"] == 1

    # 1m REL preserves settings; the 1-stall LR backoff joined it.
    ov_1m = preset_overrides("full-hybrid", "REL", 60)
    assert ov_1m["net.rel_norm_readout"] is True
    assert ov_1m["net.rel_dropout"] == pytest.approx(0.4)
    assert ov_1m["train.joint_rel_l2"] == pytest.approx(0.20)
    assert ov_1m["net.tailguard"] is True
    assert ov_1m["train.plateau_lr_patience"] == 1
    assert "calibration.conformal_shape" not in ov_1m

    # SELF and non-full-hybrid presets never inherit coarse REL keys.
    for bar in (60, 300, 900, 3600, 86400):
        ov_self = preset_overrides("full-hybrid", "SELF", bar)
        assert "train.joint_rel_l2" not in ov_self
        assert "train.plateau_lr_patience" not in ov_self
        ov_v2 = preset_overrides("v2", "REL", bar)
        assert "train.joint_rel_l2" not in ov_v2
        assert "train.plateau_lr_patience" not in ov_v2
    assert preset_overrides("core", "REL", 86400) == {}


def test_xs_term_norm_readout_eliminates_sqrt_width_amplification():
    torch.manual_seed(11)
    b_sz, q_sz, n_groups, n_stats, n_own, width = 8, 3, 4, 8, 6, 256
    queries = torch.tensor([[[0.0, 1.0], [0.0, 5.0], [1.0, 21.0]]] * b_sz, dtype=torch.float32)
    xs_stat = torch.randn(b_sz, n_stats, dtype=torch.float32)
    group = torch.tensor([1, 2, 3, 1, 2, 3, 1, 2], dtype=torch.long)
    has = torch.ones(b_sz, dtype=torch.bool)
    xs_n = torch.full((b_sz,), 25.0, dtype=torch.float32)
    own = torch.randn(b_sz, n_own, dtype=torch.float32)

    xs_unnorm = XsTerm(n_groups, n_stats, hidden=width, bound=math.inf, dropout=0.0,
                       n_own=n_own, seed=7, norm_readout=False).eval()
    xs_norm = XsTerm(n_groups, n_stats, hidden=width, bound=math.inf, dropout=0.0,
                     n_own=n_own, seed=7, norm_readout=True).eval()

    delta_r = torch.randn_like(xs_unnorm.R) * 0.01
    with torch.no_grad():
        xs_unnorm.R.copy_(delta_r)
        xs_norm.R.copy_(delta_r)
        out_unnorm = xs_unnorm(queries, xs_stat, group, has, xs_n=xs_n, own=own)
        out_norm = xs_norm(queries, xs_stat, group, has, xs_n=xs_n, own=own)

    assert out_unnorm.shape == (b_sz, q_sz)
    assert torch.allclose(out_norm * math.sqrt(width), out_unnorm, rtol=1e-5, atol=1e-6)
