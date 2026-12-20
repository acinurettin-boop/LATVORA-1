"""Core mathematical, masking, relational, and optimizer regression tests across all 5 resolutions."""
from __future__ import annotations

from decimal import Decimal, getcontext
import json
import math

import numpy as np
import pytest
import torch

from rmf import calibration as C
from rmf import dist as D
from rmf import profiles as P
from rmf import relational as REL
from rmf import trainer as T
from rmf import xs as XS
from rmf.features import FeatureConfig, Prepared, PreparedStream
from rmf.horizon_loss_diagnostics import HorizonLossDiagnostics
from rmf.ids import MetaTable
from rmf.models.encoder_tcn import last_n_valid_mean, last_n_valid_means
from rmf.models.fourier import termstruct_basis
from rmf.models.net import Net, NetConfig
from rmf.models.scale_branch import last_bar_features
from rmf.models.scale_encoder import ScaleEncoder, causal_dir_features

GRIDS = [
    (60, (1, 5, 15, 60)),
    (300, (1, 3, 12, 72)),
    (900, (1, 4, 24, 96)),
    (3600, (1, 6, 24)),
    (86400, (1, 5, 21)),
]
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_directional_path_range_fp16_with_padding_and_long_paths(device):
    # Both signed paths exceed the representable fp16 cumulative sum. Empty
    # rows and interior holes must also have finite, zero masked gradients.
    x = torch.zeros(3, 3072, 10, device=device, dtype=torch.float16)
    x[0, :, 0] = 32
    x[1, :, 0] = -32
    x[:, -384:, 0].neg_()  # the endpoint is strictly inside the observed range
    mask = torch.ones(3, 3072, device=device, dtype=torch.bool)
    mask[:, ::8] = False
    mask[2] = False
    x[~mask] = torch.nan
    x.requires_grad_()
    actual = causal_dir_features(x, mask)
    expected = causal_dir_features(x.detach().double().cpu(), mask.cpu()).float()
    assert actual.dtype == x.dtype and torch.isfinite(actual).all()
    torch.testing.assert_close(actual.detach().cpu().float(), expected, rtol=0.002, atol=0.002)
    for row in (0, 1):
        path = x[row, mask[row], 0].detach().double().cpu().cumsum(0)
        pos = (2 * path[-1] - path.max() - path.min()) / (path.max() - path.min() + 1)
        assert float(actual[row, -1].detach()) == pytest.approx(float(3 * torch.tanh(pos / 3)), abs=0.002)
    assert actual[2].count_nonzero() == 0
    actual[:, -1].float().sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad[~mask].count_nonzero() == 0
    assert x.grad[0, :, 0].count_nonzero() > 0


@pytest.mark.parametrize("bar_sec,horizons", GRIDS)
@pytest.mark.parametrize("device", DEVICES)
def test_scale_encoder_and_causal_dir_ignore_masked_nan_across_all_resolutions(bar_sec, horizons, device):
    rough_vol = bar_sec == 60
    enc = ScaleEncoder(
        12, 12, kind="transformer", width=32, depth=2, heads=4,
        shape_dim=12, loc=True, dir_feats=True, rough_vol=rough_vol, seed=11,
    ).to(device)
    with torch.no_grad():
        for p in enc.zero_init_params():
            p.normal_(0.0, 0.05)
    enc.eval()

    q_cells = [[float(d), float(h)] for d in (0, 1) for h in horizons]
    queries = torch.tensor(q_cells, dtype=torch.float32, device=device).unsqueeze(0).expand(2, -1, -1)
    mask = torch.ones((2, 16), dtype=torch.bool, device=device)
    mask[:, :5] = False
    mask[1, :] = False  # completely empty row

    x_clean = torch.randn((2, 16, 12), dtype=torch.float32, device=device)
    x_clean = torch.where(mask.unsqueeze(-1), x_clean, 0.0)
    x_dirty = x_clean.clone()
    x_dirty[~mask] = torch.nan
    x_dirty[0, 0, 0] = torch.inf
    x_dirty[0, 1, 2] = -torch.inf
    tq = torch.randn((2, 12), dtype=torch.float32, device=device)

    df_clean = causal_dir_features(x_clean, mask)
    df_dirty = causal_dir_features(x_dirty, mask)
    torch.testing.assert_close(df_dirty, df_clean, rtol=0.0, atol=0.0)
    assert torch.equal(df_dirty[1], torch.zeros_like(df_dirty[1]))

    xc = x_clean.clone().requires_grad_(True)
    xd = x_dirty.clone().requires_grad_(True)
    tc, sc, lc = enc.forward_all(xc, mask, queries, tq)
    td, sd, ld = enc.forward_all(xd, mask, queries, tq)
    for got, ref in ((td, tc), (sd, sc), (ld, lc)):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, ref, rtol=0.0, atol=0.0)
    gc = torch.autograd.grad((tc.sum() + sc.sum() + lc.sum()), xc)[0]
    gd = torch.autograd.grad((td.sum() + sd.sum() + ld.sum()), xd)[0]
    assert torch.isfinite(gd).all()
    assert torch.equal(gd[~mask], torch.zeros_like(gd[~mask]))
    torch.testing.assert_close(gd, gc, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("device", DEVICES)
def test_last_n_valid_means_masks_nan_and_inf_in_padded_positions(device):
    mask = torch.tensor([[False, False, True, True, True], [False, False, False, False, False]], device=device)
    clean = torch.randn((2, 5, 6), dtype=torch.float32, device=device)
    clean = torch.where(mask.unsqueeze(-1), clean, 0.0)
    dirty = clean.clone()
    dirty[~mask] = torch.nan
    dirty[0, 0, 0] = torch.inf

    for n in (1, 2, 4):
        got = last_n_valid_mean(dirty, mask, n)
        ref = last_n_valid_mean(clean, mask, n)
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, ref, rtol=0.0, atol=0.0)

    got_m = last_n_valid_means(dirty, mask, (1, 2, 4))
    ref_m = last_n_valid_means(clean, mask, (1, 2, 4))
    assert torch.isfinite(got_m).all()
    torch.testing.assert_close(got_m, ref_m, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("bar_sec,horizons", GRIDS)
def test_net_scale_mult_and_last_bar_features_mask_unobserved_last_bar(bar_sec, horizons):
    ncfg = NetConfig(
        family="D", mode="self", head_shape="hybrid", loc_mode="structured", head_scale="unit",
        drift_mode="zero", head_symmetric=True, n_features=12, n_q=11,
        cat_vocab_sizes=(4, 4, 4, 4, 4), scale_skip="termstruct_q", scale_har_skip=True,
        scale_encoder="transformer", scale_encoder_width=32, scale_encoder_depth=1,
        scale_encoder_heads=4, scale_encoder_shape=True, scale_encoder_loc=True,
        scale_encoder_dir_feats=True, scale_encoder_rough_vol=(bar_sec == 60),
    )
    torch.manual_seed(11)
    net = Net(ncfg, lookback=16, seed=11).eval()
    with torch.no_grad():
        net.scale_branch.out.weight.normal_(0.0, 0.1)
        net.scale_branch.har.weight.normal_(0.0, 0.1)

    q_cells = [[float(d), float(h)] for d in (0, 1) for h in horizons]
    batch_clean = {
        "tgt_x": torch.zeros(2, 16, 12),
        "tgt_mask": torch.zeros(2, 16, dtype=torch.bool),
        "tgt_q": torch.zeros(2, 11),
        "tgt_cat": torch.zeros(2, 5, dtype=torch.long),
        "tgt_scale_state": torch.zeros(2),
        "tgt_pair_z": torch.zeros(2, 16),
        "tgt_pair_obs": torch.zeros(2, 16, dtype=torch.bool),
        "queries": torch.tensor(q_cells).unsqueeze(0).expand(2, -1, -1),
        "scale": torch.ones(2, len(q_cells)),
    }
    batch_dirty = {**batch_clean, "tgt_x": batch_clean["tgt_x"].clone()}
    batch_dirty["tgt_x"][:, -1, :] = float("nan")

    out_c = net(batch_clean)
    out_d = net(batch_dirty)
    for k in ("logits", "mu", "sigma", "scale_mult"):
        assert torch.isfinite(out_d[k]).all()
        torch.testing.assert_close(out_d[k], out_c[k], rtol=0.0, atol=0.0)

    tx = batch_dirty["tgt_x"].clone().requires_grad_(True)
    lbf = last_bar_features(tx, batch_dirty["tgt_mask"])
    lbf.sum().backward()
    assert torch.isfinite(lbf).all()
    assert torch.isfinite(tx.grad).all()
    assert torch.equal(tx.grad, torch.zeros_like(tx.grad))


def test_relational_fit_stage_frozen_groups_do_not_dilute_first_fitted_group():
    torch.manual_seed(23)
    n_per, q, k, s = 24, 3, 4, 8
    psi = termstruct_basis(torch.tensor([[0.0, 1.0], [1.0, 4.0], [1.0, 16.0]]))
    xs_unit = torch.randn(n_per, s, dtype=torch.float32) + 1.25
    xs3 = torch.cat([xs_unit, xs_unit, xs_unit], dim=0)
    base_cache = {
        "logits": torch.zeros(n_per, q, k, dtype=torch.float32),
        "mu": torch.linspace(-0.4, 0.4, k).view(1, 1, k).expand(n_per, q, k).clone(),
        "sigma": torch.full((n_per, q, k), 0.85, dtype=torch.float32),
        "f": torch.zeros(n_per, q, dtype=torch.float32),
        "scale": torch.ones(n_per, q, dtype=torch.float32),
        "y": torch.randn(n_per, q, dtype=torch.float32) * 0.5 + 0.15,
        "valid": torch.ones(n_per, q, dtype=torch.bool),
    }
    base_cache["pair"] = REL.crps_pair(base_cache["logits"], base_cache["mu"], base_cache["sigma"])
    cache3 = {key: torch.cat([val, val, val], dim=0) for key, val in base_cache.items()}
    cache3["group"] = torch.tensor([1] * n_per + [2] * n_per + [3] * n_per, dtype=torch.int64)

    kw = dict(clip=1.0, w_nll=0.5, w_crps=1.5, w_brier=0.05, dev=torch.device("cpu"))
    loc = {"bound": 0.15, "l2": 0.1, "scale_mean_l2": 2.0, "loc_feat_mean_l2": 2.0,
           "shape": (4, s, psi.shape[1])}
    B, _ = REL.fit_stage(cache3, xs3, 4, [1, 2, 3], [1, 2], psi, (4, s, psi.shape[1]),
                         l2=0.1, lbfgs=None, kw=kw, location=loc)
    torch.testing.assert_close(B[1], B[2], rtol=0.0, atol=0.0)
    torch.testing.assert_close(loc["result"][1], loc["result"][2], rtol=0.0, atol=0.0)
    assert torch.equal(B[3], torch.zeros_like(B[3]))

    # Also verify fit_query_mask excludes rows with no valid fitted query from xs_g_mean.
    xs_qm = xs_unit.clone()
    xs_qm[0] = float("nan")
    sub_qm = {key: val.clone() for key, val in base_cache.items()}
    sub_qm["valid"][0] = torch.tensor([False, True, True])
    loc_qm = {"bound": 0.15, "l2": 0.1, "scale_mean_l2": 1.5, "loc_feat_mean_l2": 1.5}
    P_qm, info_qm = REL.fit_loadings(
        sub_qm, xs_qm, torch.zeros(n_per, dtype=torch.int64), psi,
        n_fit_groups=1, l2=0.1, location=loc_qm,
        fit_query_mask=torch.tensor([True, False, False]), **kw,
    )
    assert torch.isfinite(P_qm).all()
    assert torch.isfinite(loc_qm["P"]).all()
    assert info_qm["n_valid"] == n_per - 1


def test_optimizer_param_groups_single_loc_lr_mult_and_decay_loc_false_consistency():
    ncfg = NetConfig(
        family="D", mode="relational", head_shape="hybrid", loc_mode="structured", head_scale="unit",
        drift_mode="zero", head_symmetric=True, n_features=12, n_q=15,
        cat_vocab_sizes=(4, 4, 4, 4, 4), scale_skip="termstruct_q",
        loc_own=True, loc_signals="relative_v2", loc_funding=True, hybrid_loc=True, cross_channel=True,
    )
    net = Net(ncfg, lookback=16, seed=11)
    params = dict(net.named_parameters())

    # Default loc_lr_mult == 1.0, decay_loc == True keeps the exact single-group generator.
    g_default = T.optimizer_param_groups(net, "single", weight_decay=0.02, lr=1e-3, loc_lr_mult=1.0, decay_loc=True)
    assert not isinstance(g_default, list)

    # Non-unit loc_lr_mult in single mode honors both loc_lr_mult and decay_loc.
    for decay_loc in (True, False):
        groups = T.optimizer_param_groups(net, "single", weight_decay=0.02, lr=1e-3, loc_lr_mult=0.2, decay_loc=decay_loc)
        assert isinstance(groups, list) and len(groups) == 2

        def opt_of(name):
            return next((g["lr"], g["weight_decay"]) for g in groups if any(p is params[name] for p in g["params"]))

        expected_wd = 0.02 if decay_loc else 0.0
        for loc_name in ("loc_own.own_weight", "loc_signals.weight", "loc_funding.fund_weight", "hybrid_loc.weight"):
            assert opt_of(loc_name) == (pytest.approx(2e-4), expected_wd)
        assert opt_of("cross.loc.weight") == (pytest.approx(1e-3), 0.02)

    # Structured mode with decay_loc=False exempts all _is_loc_param matrices too.
    nd_false = set(T.no_decay_param_names(net, decay_loc=False))
    nd_true = set(T.no_decay_param_names(net, decay_loc=True))
    for loc_name in ("loc_own.own_weight", "loc_signals.weight", "loc_funding.fund_weight", "hybrid_loc.weight"):
        assert loc_name in nd_false
        assert loc_name not in nd_true


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gmm_arith_mean_retains_jensen_precision_on_small_and_mirrored_mixtures(device, dtype):
    getcontext().prec = 80

    def exact_decimal(w, m, s):
        total = Decimal(0)
        for wi, mi, si in zip(w, m, s):
            a = Decimal(str(mi)) + Decimal("0.5") * (Decimal(str(si)) ** 2)
            total += Decimal(str(wi)) * (a.exp() - Decimal(1))
        return float(total)

    cases = [
        ([0.5, 0.5], [-2e-6, 2e-6], [1e-7, 1e-7]),
        ([0.25, 0.25, 0.25, 0.25], [1e-6, 1e-6, 1e-6, 1e-6], [2e-5, 2e-5, 2e-5, 2e-5]),
        ([0.5, 0.5], [-1e-4, 1e-4], [3e-5, 3e-5]),
    ]
    if dtype == torch.float64:
        cases.extend([
            ([0.5, 0.5], [-2e-7, 2e-7], [1e-9, 1e-9]),
            ([0.25] * 4, [1e-10] * 4, [1e-8] * 4),
        ])

    for w, m, s in cases:
        ref = exact_decimal(w, m, s)
        lg_np = np.log(np.asarray(w, dtype=np.float64))
        got_np = float(D.gmm_arith_mean_np(lg_np, m, s))
        assert math.isclose(got_np, ref, rel_tol=1e-12, abs_tol=0.0)

        lg_t = torch.tensor([w], dtype=dtype, device=device).log().requires_grad_(True)
        m_t = torch.tensor([m], dtype=dtype, device=device, requires_grad=True)
        s_t = torch.tensor([s], dtype=dtype, device=device, requires_grad=True)
        got_t = D.gmm_arith_mean(lg_t, m_t, s_t)
        tol = 2e-6 if dtype == torch.float32 else 1e-12
        torch.testing.assert_close(got_t, torch.tensor([ref], dtype=dtype, device=device), rtol=tol, atol=0.0)
        grads = torch.autograd.grad(got_t.sum(), (lg_t, m_t, s_t))
        assert all(torch.isfinite(g).all() for g in grads)

    # Inactive -inf component with NaN/Inf parameters must not contaminate result or gradients.
    lg_m = torch.tensor([[0.0, 0.0, -torch.inf]], dtype=dtype, device=device, requires_grad=True)
    m_m = torch.tensor([[-1e-5, 1e-5, torch.nan]], dtype=dtype, device=device, requires_grad=True)
    s_m = torch.tensor([[1e-6, 1e-6, torch.inf]], dtype=dtype, device=device, requires_grad=True)
    val_m = D.gmm_arith_mean(lg_m, m_m, s_m)
    val_ref = D.gmm_arith_mean(lg_m[:, :2], m_m[:, :2], s_m[:, :2])
    torch.testing.assert_close(val_m, val_ref, rtol=0.0, atol=0.0)
    gm = torch.autograd.grad(val_m.sum(), (lg_m, m_m, s_m))
    assert all(torch.isfinite(g).all() and g[0, 2] == 0.0 for g in gm)


def test_horizon_loss_diagnostics_report_produces_strict_json_after_none_checkpoint():
    state = {"0,1": [4, 1.0, 2.0, 0.1, None, None], "_untempered": {"0,1": [4, 2.0, None, 0]}}
    hd = HorizonLossDiagnostics(state)
    rep = hd.report()
    assert rep["0,1"]["untempered"]["max_valid_nll"] is None
    encoded = json.dumps(rep, allow_nan=False)
    assert "null" in encoded


def test_xs_table_matches_reference_across_int64_span_boundary():
    t_old = -(2 ** 62)
    t_now = 2 ** 62
    records = [
        {"instrument_id": f"EQ:A{i}:USD", "effective_from": t_old - 1000,
         "asset_class": "equity", "venue": "X", "calendar_id": "XNYS",
         "currency": "USD", "sector": "tech", "economic_id": f"E{i}"}
        for i in range(4)
    ]
    meta = MetaTable.from_records(records)
    streams = {}
    for i in range(4):
        sid = f"EQ:A{i}:USD@86400.0"
        ct = np.array([t_old, t_now - (100 if i > 0 else 0)], dtype=np.int64)
        av = ct.copy()
        # Stream 1 only has bar at t_old (stale across int64 boundary!); streams 2,3 have fresh bars at t_now - 100.
        if i == 1:
            ct = np.array([t_old], dtype=np.int64)
            av = ct.copy()
        k_len = len(ct)
        streams[sid] = PreparedStream(
            sid=sid, bar_seconds=86400.0, close_time=ct, available=av,
            logc=np.zeros(k_len, dtype=np.float64),
            vol=np.ones(k_len, dtype=np.float32) * 0.01,
            X=np.ones((k_len, 12), dtype=np.float32) * (0.2 * (i + 1)),
            obs=np.ones(k_len, dtype=bool),
            ohlc_present=np.ones(k_len, dtype=bool),
            scale_state=np.zeros(k_len, dtype=np.float32),
            vol_fallback=np.zeros(k_len, dtype=bool),
            har_state=np.zeros((k_len, 3), dtype=np.float32),
        )
    prep = Prepared(data_version="v1", feature_hash="h1", meta=meta, streams=streams,
                    seasonality=False, calendar_har=True, rv_state=False)
    items = [("EQ:A0:USD@86400.0", 1, t_now)]
    ref_s, ref_n = XS.xs_reference(prep, items, rel_min_peers=2, rel_fresh_bars=1.5)
    tab_s, tab_n = XS.xs_batch(prep, items, rel_min_peers=2, rel_fresh_bars=1.5)
    np.testing.assert_array_equal(tab_n, ref_n)
    np.testing.assert_array_equal(tab_s, ref_s)
    assert int(tab_n[0]) == 2  # stream 1 at t_old was NOT wrapped into a false fresh peer!
