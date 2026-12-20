"""Unit and hardware verification tests for Full Hybrid mathematical, architectural, and calibration upgrades."""
from __future__ import annotations

import math
import os

import numpy as np
import pytest
import torch

from conftest import small_overrides
from rmf import calibration as cal_mod
from rmf import config as C
from rmf import dist as D
from rmf import sizing, trainer
from rmf._pit_crps import _density_derivative_logs
from rmf.config import ConfigError, config_hash, load_config
from rmf.device import device_report, resolve_device
from rmf.ids import CATEGORY_FIELDS
from rmf.models import fourier as FM
from rmf.models.cross_channel import CrossChannel
from rmf.models.loc_signals import relative_signals
from rmf.models.net import Head, Net, NetConfig, init_geom_sigma, init_mu
from rmf.models.scale_encoder import ScaleEncoder
from rmf.synthetic import batch_loss, random_batch


def _make_full_relational_batch(ncfg: NetConfig, b: int = 4, l: int = 16, c: int = 3, q: int = 3,
                                w: int = 64, *, seed: int = 19, as_numpy: bool = False) -> dict:
    g = torch.Generator().manual_seed(seed)
    tb = random_batch(ncfg, b, l, q, seed=seed, pair_window=w)
    f, nq = int(ncfg.n_features), int(ncfg.n_q)
    tb["ctx_x"] = torch.randn(b, c, l, f, generator=g).clamp_(-4.0, 4.0)
    tb["ctx_mask"] = torch.ones(b, c, l, dtype=torch.bool)
    tb["ctx_valid"] = torch.ones(b, c, dtype=torch.bool)
    tb["ctx_any"] = tb["ctx_mask"].any(dim=-1)
    tb["ctx_q"] = 0.5 * torch.randn(b, c, nq, generator=g)
    tb["ctx_cat"] = torch.stack([torch.randint(1, max(int(v), 2), (b, c), generator=g) for v in ncfg.cat_vocab_sizes], dim=-1)
    tb["ctx_dt"] = torch.zeros(b, c, dtype=torch.float32)
    tb["ctx_bar"] = torch.full((b, c), 3600.0, dtype=torch.float32)
    tb["ctx_scale_state"] = 0.3 * torch.randn(b, c, generator=g)
    tb["pair_z"] = 0.5 * torch.randn(b, c, w, generator=g)
    tb["pair_obs"] = torch.ones(b, c, w, dtype=torch.bool)
    tb["econ_excl"] = torch.zeros(b, c, dtype=torch.bool)
    if as_numpy:
        return {k: v.detach().cpu().numpy() for k, v in tb.items()}
    return tb


def test_termstruct_ortho_basis_conditioning_and_invariance():
    grid = torch.tensor(
        [[d, h] for d in FM._ORTHO_REF_DELAYS for h in FM._ORTHO_REF_HORIZONS],
        dtype=torch.float64,
    )
    raw = FM.termstruct_basis(grid)
    ortho = FM.termstruct_ortho_basis(grid)
    s_raw = torch.linalg.svdvals(raw)
    s_ortho = torch.linalg.svdvals(ortho)
    cond_gram_raw = float((s_raw[0] / s_raw[-1]) ** 2)
    cond_ortho = float(s_ortho[0] / s_ortho[-1])
    assert cond_gram_raw > 2500.0
    assert abs(cond_ortho - 1.0) < 1e-6
    # Column 0 is identically 1.0 everywhere
    q_any = torch.tensor([[[0.0, 1.0], [1.0, 5.0], [3.0, 250.0], [10.0, 10000.0]]], dtype=torch.float64)
    o_any = FM.termstruct_ortho_basis(q_any)
    assert torch.allclose(o_any[..., 0], torch.ones_like(o_any[..., 0]), atol=1e-12)
    # Exact linear span equivalence via upper-triangular transform matrix
    t_mat = FM.termstruct_ortho_matrix()
    assert torch.allclose(FM.termstruct_basis(q_any) @ t_mat, o_any, atol=1e-12)
    assert FM.basis_version("termstruct_ortho") == "termstruct-ortho-v1"
    assert FM.basis_version("termstruct_ortho", [2, 8, 32, 128]) == "termstruct-ortho-v1+hl2-8-32-128"


def test_gmm_init_geom_ladder_unit_variance_and_tail_gradient():
    for k in (2, 4, 6, 8):
        for sym in (False, True):
            mu0 = torch.tensor(init_mu(k), dtype=torch.float64)
            sig = init_geom_sigma(k, mu0, 0.05, symmetric=sym)
            assert sig.shape == (k,)
            assert bool((sig > 0.05).all())
            total_var = float((mu0 ** 2 + sig ** 2).mean())
            assert abs(total_var - 1.0) < 1e-6
            if sym:
                hk = k // 2
                assert torch.allclose(sig[:hk], sig[hk:], atol=1e-12)
                if hk > 1:
                    assert bool((sig[1:hk] > sig[:hk - 1]).all())
            else:
                assert bool((sig[1:] > sig[:-1]).all())

    # Compare initial tail NLL and CRPS at |z| = 4.0
    base_kw = dict(
        family="D", head_shape="hybrid", loc_mode="structured", head_scale="unit",
        head_symmetric=True, mixture_k=4, cat_vocab_sizes=(2, 2, 2, 2, 2),
    )
    h_eq = Head(NetConfig(**base_kw, gmm_init="equal").validate())
    h_gm = Head(NetConfig(**base_kw, gmm_init="geom_ladder").validate())
    q = torch.tensor([[[1.0, 4.0], [1.0, 24.0]]], dtype=torch.float32)
    z_tail = torch.tensor([[4.0, -4.0]], dtype=torch.float32)

    lg_eq, mu_eq, sig_eq = h_eq(None, q, None)
    nll_eq = D.gmm_nll(lg_eq, mu_eq, sig_eq, z_tail).mean()
    crps_eq = D.gmm_crps(lg_eq, mu_eq, sig_eq, z_tail).mean()

    lg_gm, mu_gm, sig_gm = h_gm(None, q, None)
    nll_gm = D.gmm_nll(lg_gm, mu_gm, sig_gm, z_tail).mean()
    crps_gm = D.gmm_crps(lg_gm, mu_gm, sig_gm, z_tail).mean()

    # Mixture variance at initialization is 1.0 for both, and geom_ladder has lower tail NLL and diverse initial widths
    var_gm = (torch.softmax(lg_gm, dim=-1) * (mu_gm ** 2 + sig_gm ** 2)).sum(dim=-1)
    assert torch.allclose(var_gm, torch.ones_like(var_gm), atol=1e-5)
    assert float(nll_gm.detach()) < float(nll_eq.detach())
    assert float(sig_gm[0, 0, 1].detach()) > float(sig_gm[0, 0, 0].detach())
    assert bool(torch.isfinite(crps_gm.detach())) and bool(torch.isfinite(crps_eq.detach()))


def test_joint_rel_l2_penalizes_xs_parameters_and_is_hash_neutral_at_zero():
    cfg0 = load_config(overrides=small_overrides())
    h0 = config_hash(cfg0)
    cfg_explicit0 = load_config(overrides=small_overrides() + ["train.joint_rel_l2=0.0"])
    assert config_hash(cfg_explicit0) == h0
    assert "joint_rel_l2" not in trainer.artifact_train_section(cfg_explicit0["train"])

    with pytest.raises(ConfigError, match="joint_rel_l2"):
        load_config(overrides=small_overrides() + ["train.joint_rel_l2=0.05"])

    rel_overrides = small_overrides() + [
        "net.family=D", "net.head_shape=hybrid", "net.loc_mode=structured", "net.head_scale=unit",
        "net.mode=relational", "net.rel=xs", "data.xs_stats=true", 'net.rel_stats=["z2"]',
        "net.rel_hidden=16", "net.rel_loc=true",
        "train.rel_stage=joint", "train.joint_rel_l2=0.05",
    ]
    cfg_rel = load_config(overrides=rel_overrides)
    assert config_hash(cfg_rel) != h0
    assert trainer.artifact_train_section(cfg_rel["train"])["joint_rel_l2"] == 0.05

    ncfg = NetConfig.from_dict({**cfg_rel["net"], "cat_vocab_sizes": [3, 2, 4, 2, 2], "n_features": 9, "n_q": 5})
    net = Net(ncfg, seed=11)
    with torch.no_grad():
        net.xs.B.fill_(0.2)
        net.xs.B[0].zero_()
        net.xs.R.fill_(-0.3)
        net.xs.R[0].zero_()
        net.xs.loc_B.fill_(0.1)
        net.xs.loc_B[0].zero_()
    pen = 0.05 * net.xs.l2_penalty()
    pen.backward()
    # Non-zero gradients on all known markets (1..G-1), exact zero on UNKNOWN market 0
    assert float(net.xs.B.grad[1:].abs().min()) > 0.0 and float(net.xs.B.grad[0].abs().max()) == 0.0
    assert float(net.xs.R.grad[1:].abs().min()) > 0.0 and float(net.xs.R.grad[0].abs().max()) == 0.0
    assert float(net.xs.loc_B.grad[1:].abs().min()) > 0.0 and float(net.xs.loc_B.grad[0].abs().max()) == 0.0


def test_hybrid_loc_bound_and_native_uniform_first_order_fusion_gradients():
    with pytest.raises(ConfigError, match="hybrid_loc_bound"):
        load_config(overrides=small_overrides() + ["net.hybrid_loc_bound=0.08"])

    ncfg = NetConfig(
        family="D", head_shape="hybrid", loc_mode="structured", head_scale="unit",
        head_symmetric=True, mode="relational", hybrid_loc=True, hybrid_loc_bound=0.08,
        cat_vocab_sizes=(3, 2, 4, 2, 2), n_features=9, n_q=5, d_model=16, heads=2, r_latent=4,
    ).validate()
    assert ncfg.to_dict()["hybrid_loc_bound"] == 0.08
    net = Net(ncfg, lookback=16, retain_fusion_output_draw=True, seed=17)
    assert float(net.hybrid_loc.bound) == pytest.approx(0.08)
    # Because retain_fusion_output_draw=True, fusion.mlp2.weight is non-zero while hybrid_shape and hybrid_loc are zero
    assert float(net.fusion.mlp2.weight.detach().abs().max()) > 0.0
    assert float(net.hybrid_shape.weight.detach().abs().max()) == 0.0
    assert float(net.hybrid_loc.weight.detach().abs().max()) == 0.0

    tb = _make_full_relational_batch(ncfg, 4, 16, 3, 3, 32, seed=5)
    # Step 1: readout layers receive gradient immediately from NLL loss
    out1 = net(tb)
    loss1 = D.gmm_nll(out1["logits"], out1["mu"], out1["sigma"], tb["y"]).mean()
    loss1.backward()
    assert float(net.hybrid_shape.weight.grad.abs().max()) > 0.0
    assert float(net.hybrid_loc.weight.grad.abs().max()) > 0.0
    with torch.no_grad():
        net.hybrid_shape.weight.sub_(0.5 * net.hybrid_shape.weight.grad)
        net.hybrid_loc.weight.sub_(0.5 * net.hybrid_loc.weight.grad)
    net.zero_grad(set_to_none=True)
    # Step 2: fusion.pool, fusion.read, and fusion.Z receive non-zero gradients right away
    out2 = net(tb)
    loss2 = D.gmm_nll(out2["logits"], out2["mu"], out2["sigma"], tb["y"]).mean()
    loss2.backward()
    assert float(net.fusion.Z.grad.abs().max()) > 0.0
    assert float(net.fusion.pool.wq.weight.grad.abs().max()) > 0.0


def test_cross_loc_mass_floor_and_cross_loc_bound():
    base_kw = dict(
        family="D", head_shape="hybrid", loc_mode="structured", head_scale="unit",
        mode="relational", cross_channel=True, pair_min_obs=4,
        cat_vocab_sizes=(3, 2, 4, 2, 2), n_features=9, n_q=5, d_model=16, heads=2, r_latent=4,
    )
    cfg_unfloored = NetConfig(**base_kw, cross_loc_mass_floor=False, cross_loc_bound=0.0).validate()
    cfg_floored = NetConfig(**base_kw, cross_loc_mass_floor=True, cross_loc_bound=0.05).validate()
    c_unfloored = CrossChannel(cfg_unfloored)
    c_floored = CrossChannel(cfg_floored)
    with torch.no_grad():
        c_unfloored.loc.weight.fill_(2.0)
        c_floored.loc.weight.fill_(2.0)
    tb = _make_full_relational_batch(cfg_floored, 4, 16, 3, 2, 32, seed=9)
    # Make peer correlations tiny (mass << 1) while keeping recent lead-lag shocks O(1)
    tb["pair_z"][:, :, :-4] = tb["pair_z"][:, :, :-4] * 1e-4
    tb["pair_obs"] = torch.ones_like(tb["pair_obs"], dtype=torch.bool)
    valid = tb["ctx_valid"] & tb["ctx_mask"].any(dim=-1)
    _, loc_u, _, _ = c_unfloored(None, tb, valid, tb["tgt_q"])
    _, loc_f, _, _ = c_floored(None, tb, valid, tb["tgt_q"])
    assert float(loc_f.detach().abs().max()) <= 0.05 + 1e-6
    assert float(loc_f.detach().abs().max()) < float(loc_u.detach().abs().max())


def test_scale_encoder_alibi_and_rough_vol_invariance_and_sizing():
    enc = ScaleEncoder(
        12, 9, kind="transformer", width=16, depth=2, heads=4, latents=4,
        alibi=True, rough_vol=True, shape_dim=12, loc=True, dir_feats=True, seed=13,
    ).eval()
    # Exact parameter count match across ScaleEncoder.param_count and sizing.encoder_parts
    want_params = ScaleEncoder.param_count(
        12, 9, kind="transformer", width=16, depth=2, heads=4, latents=4,
        alibi=True, rough_vol=True, shape_dim=12, loc=True, dir_feats=True,
    )
    net_dict = {
        "scale_encoder": "transformer", "scale_encoder_width": 16, "scale_encoder_depth": 2,
        "scale_encoder_heads": 4, "scale_encoder_latents": 4, "scale_encoder_ff_mult": 2, "scale_encoder_ff_dim": 0,
        "scale_encoder_alibi": True, "scale_encoder_rough_vol": True, "scale_encoder_shape": True,
        "scale_encoder_loc": True, "scale_encoder_dir_feats": True, "mixture_k": 4,
        "termstruct_halflives": [2.0, 8.0, 32.0],
    }
    parts = sizing.encoder_parts(net_dict, {"n_features": 12, "n_q": 9})
    assert enc.n_params() == want_params == sum(parts.values())
    assert parts["scale_encoder.scale_rough_w"] == 16 * 5

    b, l = 3, 20
    g = torch.Generator().manual_seed(31)
    x = torch.randn(b, l, 12, generator=g)
    mask = torch.ones(b, l, dtype=torch.bool)
    mask[0, :5] = False
    queries = torch.tensor([[[1.0, 1.0], [1.0, 4.0], [1.0, 16.0], [1.0, 64.0]]] * b)
    tgt_q = torch.randn(b, 9, generator=g)

    # Zero-initialized at start
    s0, sh0, l0 = enc.forward_all(x, mask, queries, tgt_q)
    assert float(s0.detach().abs().max()) == 0.0 and float(sh0.detach().abs().max()) == 0.0 and float(l0.detach().abs().max()) == 0.0

    # Perturb readouts so all branches are active, then verify left-padding invariance
    with torch.no_grad():
        enc.scale_w.add_(0.05 * torch.randn(enc.scale_w.shape, generator=g))
        enc.scale_rough_w.add_(0.05 * torch.randn(enc.scale_rough_w.shape, generator=g))
        enc.shape_w.add_(0.05 * torch.randn(enc.shape_w.shape, generator=g))
        enc.loc_w.add_(0.05 * torch.randn(enc.loc_w.shape, generator=g))
        enc.loc_dir_w.add_(0.05 * torch.randn(enc.loc_dir_w.shape, generator=g))

    s1, sh1, l1 = enc.forward_all(x, mask, queries, tgt_q)
    pad_x = torch.cat([99.0 * torch.randn(b, 7, 12, generator=g), x], dim=1)
    pad_mask = torch.cat([torch.zeros(b, 7, dtype=torch.bool), mask], dim=1)
    s2, sh2, l2 = enc.forward_all(pad_x, pad_mask, queries, tgt_q)
    assert torch.allclose(s1, s2, atol=1e-5)
    assert torch.allclose(sh1, sh2, atol=1e-5)
    assert torch.allclose(l1, l2, atol=1e-5)

    # Gradient flow to ALiBi slopes and rough-vol skip
    loss = (s1 ** 2).mean() + (sh1 ** 2).mean() + (l1 ** 2).mean()
    loss.backward()
    assert float(enc.trunk.blocks[0].alibi_log_slope.grad.abs().max()) > 0.0
    assert float(enc.scale_rough_w.grad.abs().max()) > 0.0


def test_loc_signals_relative_v3_beta_neutrality_and_invariance():
    # Target has beta = 1.75 to its 4 same-class peers: target_ret = 1.75 * peer_ret
    b, c, w = 2, 4, 64
    g = torch.Generator().manual_seed(41)
    mkt = 0.8 * torch.randn(b, 1, w, generator=g)
    peer_z = mkt.expand(b, c, w).clone()
    tgt_z = 1.75 * mkt[:, 0, :]
    batch = {
        "tgt_pair_z": tgt_z,
        "tgt_pair_obs": torch.ones(b, w, dtype=torch.bool),
        "pair_z": peer_z,
        "pair_obs": torch.ones(b, c, w, dtype=torch.bool),
        "tgt_cat": torch.ones(b, 5, dtype=torch.long),
        "ctx_cat": torch.ones(b, c, 5, dtype=torch.long),
    }
    ctx_valid = torch.ones(b, c, dtype=torch.bool)

    rel_v2, ok2, _ = relative_signals(batch, ctx_valid, by_calendar=True, beta_neutral=False)
    rel_v3, ok3, _ = relative_signals(batch, ctx_valid, by_calendar=True, beta_neutral=True)
    assert torch.equal(ok2, ok3) and bool(ok3.all())

    # Pure market move with beta=1.75 creates large spurious signal in v2, shrunk strongly in v3_beta
    assert float(rel_v3.abs().mean()) < 0.25 * float(rel_v2.abs().mean())

    # Permutation invariance over peers
    perm = torch.tensor([3, 1, 0, 2])
    batch_perm = {
        **batch,
        "pair_z": batch["pair_z"][:, perm],
        "pair_obs": batch["pair_obs"][:, perm],
        "ctx_cat": batch["ctx_cat"][:, perm],
    }
    rel_v3_perm, _, _ = relative_signals(batch_perm, ctx_valid[:, perm], by_calendar=True, beta_neutral=True)
    assert torch.allclose(rel_v3, rel_v3_perm, atol=1e-6)


def test_conformal_shape_smooth_probit_and_auto_pass_nll_gate():
    rng = np.random.default_rng(123)
    n = 520
    w = np.ones((n, 1), dtype=np.float64)
    mu = np.zeros((n, 1), dtype=np.float64)
    sigma = np.ones((n, 1), dtype=np.float64)
    z = rng.normal(0.0, 0.78, size=n).astype(np.float64)
    d = np.ones(n, dtype=np.int64)
    h = np.ones(n, dtype=np.int64)
    asof = np.arange(n, dtype=np.int64) * 3600_000_000_000
    label_avail = asof + 3600_000_000_000

    cal_probit = cal_mod.fit_conformal_quantile(
        w, mu, sigma, z, d, h, asof, [(1, 1)],
        base="raw", n_knots=41, n_blocks=10, fit_fraction=0.8, prior_count=20.0, min_rows=100,
        label_avail=label_avail, conformal_shape="smooth_probit",
    )
    kn_p = cal_probit["knots"][0]
    assert kn_p["accepted"] is True
    assert kn_p["pit_shape"] in ("smooth_probit", "smooth_probit_sym")
    assert kn_p["holdout_nll_after"] <= kn_p["holdout_nll_before"]
    assert kn_p["holdout_crps_after"] <= kn_p["holdout_crps_before"]
    assert kn_p["coverage_err_after"] < kn_p["coverage_err_before"]

    cal_auto = cal_mod.fit_conformal_quantile(
        w, mu, sigma, z, d, h, asof, [(1, 1)],
        base="raw", n_knots=41, n_blocks=10, fit_fraction=0.8, prior_count=20.0, min_rows=100,
        label_avail=label_avail, conformal_shape="auto",
    )
    assert cal_auto["knots"][0]["accepted"] is True
    assert cal_auto["knots"][0]["pit_shape"] in ("smooth_probit", "smooth_probit_sym", "full")


def test_mapped_moments_endpoint_cache_and_pit_crps_tail_bounds():
    w = np.array([[0.35, 0.65], [0.5, 0.5]], dtype=np.float64)
    loc = np.array([[-0.02, 0.015], [-0.01, 0.01]], dtype=np.float64)
    scale = np.array([[0.03, 0.06], [0.02, 0.04]], dtype=np.float64)
    u, g1 = cal_mod.pit_probit_map(np.linspace(0.05, 0.95, 200), 41, 20.0)
    _, g2 = cal_mod.pit_probit_map(np.linspace(0.15, 0.85, 200), 41, 20.0)
    g_map = np.vstack([g1, g2])
    cm = cal_mod.CalibratedMixture(w, loc, scale, u, g_map)
    m_log, v_log = cm.log_moments()
    m_ar, v_ar = cm.arithmetic_moments()
    assert np.all(np.isfinite(m_log)) and np.all(v_log > 0.0)
    assert np.all(np.isfinite(m_ar)) and np.all(v_ar > 0.0)

    # Verify _density_derivative_logs on interior + tail array
    z = np.array([[0.0, 1.0, 2.236, 2.5, 6.0], [0.5, 2.237, 4.0, 10.0, 25.0]], dtype=np.float64)
    derivs = tuple(_density_derivative_logs(z))
    assert len(derivs) == 6
    for dj in derivs:
        assert dj.shape == z.shape and np.all(np.isfinite(dj))
    d1, d2, d3, d4, d5, d6 = derivs
    tail = z >= 6.0
    assert np.all(d6[tail] > d4[tail]) and np.all(d4[tail] > d2[tail])


@pytest.mark.filterwarnings(r"error:(?i).*fall(ing)?\s+back.*cpu.*")
@pytest.mark.parametrize("device_name", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        os.environ.get("RMF_ROCM_CUDA_TESTS") != "1",
        reason="set RMF_ROCM_CUDA_TESTS=1 in an isolated CUDA/ROCm process")),
    pytest.param("directml", marks=pytest.mark.skipif(
        os.environ.get("RMF_DML_GPU_TESTS") != "1",
        reason="set RMF_DML_GPU_TESTS=1 in an isolated DirectML process")),
])
def test_multi_device_full_hybrid_upgraded_forward_backward(device_name, record_property):
    ncfg = NetConfig(
        family="D", head_shape="hybrid", loc_mode="structured", head_scale="unit",
        head_symmetric=True, mode="relational", query_basis="termstruct_ortho",
        scale_skip="termstruct_q", gmm_init="geom_ladder",
        cross_channel=True, cross_loc_mass_floor=True, cross_loc_bound=0.10, pair_min_obs=4,
        context_fusion=True, context_pool="state",
        scale_class=True, scale_har_skip=True, scale_pool_stats=("mean", "median", "p90", "max"),
        loc_own=True, loc_own_obs=True, loc_signals="relative_v3_beta",
        shape_state=True, shape_horizon_mode="contrast",
        hybrid_loc=True, hybrid_loc_bound=0.08,
        scale_encoder="transformer", scale_encoder_width=16, scale_encoder_depth=2,
        scale_encoder_heads=4, scale_encoder_latents=4, scale_encoder_shape=True,
        scale_encoder_loc=True, scale_encoder_dir_feats=True,
        scale_encoder_alibi=True, scale_encoder_rough_vol=True,
        rel="xs", rel_hidden=256, rel_layers=2, rel_loc=True, rel_min_peers=2,
        dropout=0.0, context_dropout=0.0,
        cat_vocab_sizes=(3, 2, 4, 2, 2), n_features=12, n_q=9, d_model=16, heads=2, r_latent=4,
    ).validate()

    batch = _make_full_relational_batch(ncfg, seed=19)
    calendar = CATEGORY_FIELDS.index("calendar_id")
    batch["tgt_cat"][:, calendar] = 1
    batch["ctx_cat"][:, :, calendar] = 1
    batch["xs_n"].fill_(3)
    batch["xs_stat"].copy_(torch.randn(batch["xs_stat"].shape, generator=torch.Generator().manual_seed(43)))
    batch = {key: value.numpy() for key, value in batch.items()}

    def measure(device_name):
        device = resolve_device(device_name)
        assert device.type == {"cpu": "cpu", "cuda": "cuda", "directml": "privateuseone"}[device_name]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(29)
            net = Net(ncfg, lookback=16, compact_hybrid_context=True, retain_fusion_output_draw=True, seed=29)
        encoder = net.scale_encoder
        scale = net.scale_branch
        # The production initialization is neutral. Perturb readouts to exercise gradients inside the branches.
        readouts = (
            net.hybrid_shape.weight, net.hybrid_loc.weight, net.cross.loc.weight, net.loc_signals.weight,
            scale.out.weight, scale.har.weight, scale.class_w, encoder.scale_w, encoder.scale_rough_w,
            encoder.shape_w, encoder.loc_w, encoder.loc_dir_w, net.xs.B, net.xs.R, net.xs.loc_B,
        )
        generator = torch.Generator().manual_seed(37)
        with torch.no_grad():
            for param in readouts:
                param.copy_(0.02 * torch.randn(param.shape, generator=generator))
            for param in (net.xs.B, net.xs.R, net.xs.loc_B):
                param[0].zero_()
        net.to(device)
        tensors = trainer.batch_to_torch(batch, device)
        assert {param.device for param in net.parameters()} == {device}
        assert {tensor.device for tensor in tensors.values()} == {device}
        loss, out = batch_loss(net, tensors)
        loss = loss + 0.05 * net.xs.l2_penalty()
        loss.backward()
        assert bool(torch.isfinite(loss.detach().cpu()))
        outputs = ("logits", "mu", "sigma", "scale_mult")
        for key in outputs:
            assert out[key].device == device and out[key].dtype == torch.float32
            assert bool(torch.isfinite(out[key].detach().cpu()).all()), key
        assert torch.equal(out["diag"]["n_pooled"].cpu(), torch.full((4,), 3, dtype=torch.int32))

        branches = {
            "main_tcn": net.encoder.inp.weight,
            "latent_fusion": net.fusion.mlp2.weight,
            "hybrid_shape": net.hybrid_shape.weight,
            "hybrid_location": net.hybrid_loc.weight,
            "cross_channel": net.cross.loc.weight,
            "context_pool": scale.out.weight,
            "har_skip": scale.har.weight,
            "scale_class": scale.class_w,
            "scale_transformer": encoder.trunk.embed.weight,
            "alibi": encoder.trunk.blocks[0].alibi_log_slope,
            "rough_volatility": encoder.scale_rough_w,
            "beta_neutral_location": net.loc_signals.weight,
            "hidden_rel": net.xs.trunk.first.weight,
        }
        grads = {}
        for name, param in branches.items():
            assert param.grad is not None and param.grad.device == device, name
            grad = param.grad.detach().cpu()
            assert bool(torch.isfinite(grad).all()) and bool((grad != 0).any()), name
            grads[name] = grad
        return ({key: out[key].detach().cpu() for key in outputs}, grads,
                device_report(device), net.n_params())

    reference_out, reference_grads, report, n_params = measure("cpu")
    if device_name != "cpu":
        outputs, grads, report, n_params = measure(device_name)
        torch.testing.assert_close(outputs, reference_out, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(grads, reference_grads, rtol=2e-3, atol=2e-5)
    record_property("device", report["device"])
    record_property("adapter", report["name"])
    record_property("torch", report["torch_version"])
    record_property("hip", report["hip_version"])
    record_property("parameters", n_params)
    record_property("verified_gradients", ",".join(reference_grads))
