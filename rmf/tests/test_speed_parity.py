"""Exact numerical and contract parity tests for training speed optimizations."""
from __future__ import annotations

import gc
import numpy as np
import pytest
import torch

from rmf import dist as D
from rmf.config import load_config
from rmf.features import FeatureConfig, prepare
from rmf.ids import MetaTable
from rmf.models.cross_channel import CrossChannel, _cross_tokens
from rmf.models.encoder_tcn import CausalConv, TCNEncoder, grouped_matmul, last_n_valid_mean, last_n_valid_means
from rmf.models.fourier import fourier, termstruct_basis, termstruct_ortho_basis
from rmf.models.loc_signals import LocSignals, OwnSignals, own_missing, own_signals, relative_signals
from rmf.models.net import Net, NetConfig
from rmf.models.scale_encoder import ScaleEncoder
from rmf.rank_loss import cohort_rank_loss
from rmf.store import Store
from rmf.synthetic import make_async_bars
from rmf.trainer import WeightEMA, batch_to_torch
from rmf.xs import XsTable, xs_reference


@pytest.fixture(scope="module", autouse=True)
def _release_rocm_cache():
    yield
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def test_causal_conv_cpu_conv1d_matches_grouped_matmul_forward_and_backward():
    torch.manual_seed(7)
    for dilation in (1, 4, 16, 32):
        conv = CausalConv(16, kernel=3, dilation=dilation)
        x = torch.randn(11, 64, 16, requires_grad=True)
        y_fast = conv(x)
        y_fast.square().mean().backward()
        g_x_fast = x.grad.detach().clone()
        g_w_fast = conv.weight.grad.detach().clone()
        g_b_fast = conv.bias.grad.detach().clone()

        x2 = x.detach().clone().requires_grad_(True)
        conv.zero_grad()
        xp = torch.nn.functional.pad(x2, (0, 0, conv.pad, 0))
        taps = [xp[:, k * conv.dilation:k * conv.dilation + x2.shape[1]] for k in range(conv.kernel)]
        y_ref = grouped_matmul(torch.cat(taps, dim=-1), conv.weight, conv.bias)
        y_ref.square().mean().backward()

        torch.testing.assert_close(y_fast, y_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(g_x_fast, x2.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(g_w_fast, conv.weight.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(g_b_fast, conv.bias.grad, atol=1e-5, rtol=1e-5)


def test_grouped_matmul_handles_prime_and_empty_batches():
    torch.manual_seed(11)
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for dev in devices:
        for n in (0, 1, 7, 17, 53):
            x = torch.randn(n, 16, 24, device=dev, requires_grad=True)
            w = torch.randn(24, 8, device=dev, requires_grad=True)
            b = torch.randn(8, device=dev, requires_grad=True)
            y = grouped_matmul(x, w, b)
            ref = x.reshape(n * 16, 24) @ w
            ref = ref.reshape(n, 16, 8) + b
            torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)
            if n > 0:
                y.sum().backward()
                assert torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all() and torch.isfinite(b.grad).all()


def test_rank_loss_async_tensor_count_matches_sync_value_and_gradients():
    torch.manual_seed(19)
    for empty_usable in (False, True):
        logits = torch.randn(6, 4, 4, requires_grad=True)
        mu = torch.randn(6, 4, 4, requires_grad=True)
        log_sc = torch.nn.Parameter(torch.zeros(6, 4))
        eff = (0.02 * log_sc.exp())
        labels = torch.zeros(6, 4) if empty_usable else torch.randn(6, 4) * 0.02
        valid = torch.ones(6, 4, dtype=torch.bool)
        asof = np.array([100, 100, 100, 200, 200, 200], dtype=np.int64)
        cal = np.array([1, 1, 1, 1, 1, 1], dtype=np.int64)
        sids = ["A", "B", "C", "A", "B", "D"]

        loss_sync, n_sync = cohort_rank_loss(logits, mu, eff, labels, valid, asof, cal, sids)
        g_sync = torch.autograd.grad(loss_sync, (logits, mu, log_sc), retain_graph=True)

        probs = torch.softmax(logits, dim=-1)
        loss_async, n_async = cohort_rank_loss(
            logits, mu, eff, labels, valid, asof, cal, sids,
            return_tensor_count=True, _check_finite=False, _probs=probs,
        )
        g_async = torch.autograd.grad(loss_async, (logits, mu, log_sc))

        assert torch.is_tensor(n_async) and int(n_async.item()) == n_sync
        assert torch.equal(loss_async, loss_sync)
        for a, b in zip(g_async, g_sync, strict=True):
            assert torch.equal(a, b)


def test_xs_table_precomputed_values_and_dynamic_metadata_match_reference_bit_exact():
    day = 86400.0
    df, meta_dict = make_async_bars(10, 90, day, 31, factor_vol=True)
    # Add a mid-history metadata calendar change on one instrument to exercise the dynamic timeline branch.
    recs = list(meta_dict["instruments"])
    t_mid = int(meta_dict["truth"]["t0_ns"] + 50 * int(day * 1e9))
    r0 = dict(recs[0])
    r0_late = dict(r0, effective_from_ns=t_mid, available_at_ns=t_mid, calendar_id="ALT_CAL", revision_id=1)
    recs.append(r0_late)
    store = Store.build(df, MetaTable.from_dict({"instruments": recs}), name="xs-speed-test")
    fcfg = FeatureConfig.from_config(load_config(overrides=["feature.extra_scale_features=true", "feature.calendar_har=true"]))
    prep = prepare(store, fcfg)
    sids = sorted(prep.streams)
    items = []
    for s in sids[:6]:
        ps = prep.streams[s]
        for k in (35, 48, 55, 70):
            items.append((s, k, int(ps.available[k])))
    stats = ("z2", "gk", "f9", "har1", "ret", "pv_net", "shock_attention", "ret_lag1")
    rng = np.random.default_rng(7)
    peer_keep = rng.random((len(items), len(sids))) > 0.35

    ref_stat, ref_n = xs_reference(prep, items, stats=stats, rel_min_peers=2, peer_keep=peer_keep)
    tab = XsTable(prep, day, [it[2] for it in items[:10]], stats=stats)
    tab.extend([it[2] for it in items[10:]])
    got_stat, got_n = tab.lookup(items, rel_min_peers=2, peer_keep=peer_keep)

    assert np.array_equal(got_n, ref_n)
    assert np.array_equal(got_stat, ref_stat)


def test_weight_ema_cache_respects_requires_grad_changes():
    net = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
    ema = WeightEMA(net, 0.9)
    with torch.no_grad():
        net[0].weight.add_(1.0)
        net[1].weight.add_(1.0)
    net[0].weight.requires_grad_(False)
    before_frozen = ema.shadow["0.weight"].clone()
    ema.update(net)
    assert torch.equal(ema.shadow["0.weight"], before_frozen)
    assert not torch.equal(ema.shadow["1.weight"], net[1].weight.detach())
    # Re-enable grad and ensure cache invalidates and updates weight 0.
    net[0].weight.requires_grad_(True)
    ema.update(net)
    assert not torch.equal(ema.shadow["0.weight"], before_frozen)


def test_shared_softmax_dist_helpers_bit_exact():
    torch.manual_seed(3)
    logits = torch.randn(5, 4, 4)
    mu = torch.randn(5, 4, 4)
    sigma = torch.rand(5, 4, 4).add_(0.1)
    y = torch.randn(5, 4)
    w = torch.softmax(logits, dim=-1)
    lw = torch.log_softmax(logits, dim=-1)
    assert torch.equal(D.gmm_nll(logits, mu, sigma, y, _lw=lw), D.gmm_nll(logits, mu, sigma, y))
    assert torch.equal(D.gmm_crps(logits, mu, sigma, y, _w=w), D.gmm_crps(logits, mu, sigma, y))
    assert torch.equal(D.gmm_brier_up(logits, mu, sigma, y, _w=w), D.gmm_brier_up(logits, mu, sigma, y))


def test_cached_bases_and_inference_mode_safe():
    q = torch.tensor([[[0.0, 1.0], [1.0, 5.0], [1.0, 21.0]]])
    with torch.inference_mode():
        f1 = fourier(torch.log(q[..., 1]))
        o1 = termstruct_ortho_basis(q)
        m1 = own_missing({"tgt_pair_z": torch.zeros(1, 64)}, torch.ones(1, 4, dtype=torch.bool))
    # Subsequent autograd call must not fail with inference-tensor errors.
    q_grad = q.clone().requires_grad_(True)
    f2 = fourier(torch.log(q_grad[..., 1]))
    o2 = termstruct_ortho_basis(q_grad)
    (f2.sum() + o2.sum()).backward()
    assert torch.isfinite(q_grad.grad).all()
    assert torch.equal(f1, f2.detach())
    assert torch.equal(o1, o2.detach())
    assert m1.shape == (1, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_gpu_fused_paths_and_packed_h2d_match_cpu_reference():
    torch.manual_seed(23)
    ncfg = NetConfig(
        family="D", head_shape="hybrid", mode="relational", d_model=16, layers=1, heads=2,
        tcn_kernel=3, tcn_dilations=(1, 2, 4, 8, 16, 32), r_latent=4, mixture_k=4,
        loc_mode="structured", head_scale="unit", drift_mode="zero", head_symmetric=True,
        scale_skip="termstruct_q", query_basis="termstruct_ortho", scale_mlp=True, scale_hidden=16, scale_layers=2,
        scale_class=True, slot_season=True, shape_state=True,
        cross_channel=True, cross_dim=16, context_fusion=True, context_pool="state",
        loc_signals="relative_v3_beta", loc_own=True, cross_loc_mass_floor=True, cross_loc_bound=0.5,
        scale_encoder="transformer", scale_encoder_width=16, scale_encoder_depth=1,
        scale_encoder_heads=2, scale_encoder_latents=4, scale_encoder_shape=True,
        scale_encoder_loc=True, scale_encoder_dir_feats=True, scale_encoder_alibi=True, scale_encoder_rough_vol=True,
        rel="xs", rel_hidden=16, rel_layers=1, rel_loc=True, rel_loc_own=True,
        hybrid_loc=True, hybrid_loc_bound=0.5, gmm_init="geom_ladder",
        cat_vocab_sizes=(4, 4, 4, 4, 4), n_features=12, n_q=12, dropout=0.0,
    )
    net_cpu = Net(ncfg, lookback=64).eval()
    with torch.no_grad():
        for p in net_cpu.parameters():
            p.normal_(0.0, 0.05)
    net_gpu = Net(ncfg, lookback=64).to("cuda").eval()
    net_gpu.load_state_dict(net_cpu.state_dict(), strict=True)

    B, Nc, L, Q = 4, 6, 64, 3
    rng = np.random.default_rng(11)
    raw = {
        "tgt_x": rng.standard_normal((B, L, 12)).astype(np.float32),
        "tgt_mask": np.ones((B, L), dtype=bool),
        "tgt_q": rng.standard_normal((B, 12)).astype(np.float32),
        "tgt_cat": np.ones((B, 5), dtype=np.int64),
        "ctx_x": rng.standard_normal((B, Nc, L, 12)).astype(np.float32),
        "ctx_mask": np.ones((B, Nc, L), dtype=bool),
        "ctx_valid": np.ones((B, Nc), dtype=bool),
        "ctx_q": rng.standard_normal((B, Nc, 12)).astype(np.float32),
        "ctx_cat": np.ones((B, Nc, 5), dtype=np.int64),
        "ctx_dt": np.zeros((B, Nc), dtype=np.float32),
        "ctx_bar": np.zeros((B, Nc), dtype=np.float32),
        "pair_z": rng.standard_normal((B, Nc, L)).astype(np.float32),
        "pair_obs": np.ones((B, Nc, L), dtype=bool),
        "tgt_pair_z": rng.standard_normal((B, L)).astype(np.float32),
        "tgt_pair_obs": np.ones((B, L), dtype=bool),
        "queries": np.tile(np.array([[0.0, 1.0], [1.0, 5.0], [1.0, 21.0]], dtype=np.float32), (B, 1, 1)),
        "y": rng.standard_normal((B, Q)).astype(np.float32) * 0.01,
        "y_valid": np.ones((B, Q), dtype=bool),
        "scale": np.full((B, Q), 0.01, dtype=np.float32),
        "econ_excl": np.zeros((B, Nc), dtype=bool),
        "ctx_scale_state": rng.standard_normal((B, Nc)).astype(np.float32),
        "tgt_scale_state": rng.standard_normal((B,)).astype(np.float32),
        "fresh_z": rng.standard_normal((B, Nc)).astype(np.float32),
        "fresh_n": np.ones((B, Nc), dtype=np.float32),
        "fresh_sq": np.abs(rng.standard_normal((B, Nc))).astype(np.float32),
        "tgt_slot_g": np.zeros((B, Q), dtype=np.float32),
        "xs_stat": rng.standard_normal((B, 4)).astype(np.float32),
        "xs_n": np.full((B,), 12, dtype=np.int32),
    }
    raw["ctx_valid"][0, -2:] = False
    tb_cpu = batch_to_torch(raw, "cpu")
    tb_gpu = batch_to_torch(raw, "cuda")
    for k in tb_cpu:
        assert torch.equal(tb_cpu[k], tb_gpu[k].cpu()), k

    with torch.no_grad():
        out_cpu = net_cpu(tb_cpu)
        out_gpu = net_gpu(tb_gpu, _check_xs_group=False)
    for k in ("logits", "mu", "sigma", "scale_mult"):
        torch.testing.assert_close(out_gpu[k].cpu(), out_cpu[k], atol=1e-4, rtol=1e-4)

    # Also verify last_n_valid_means GPU bmm path matches CPU exact loop
    seq = torch.randn(4, 64, 8, device="cuda")
    mask = torch.ones(4, 64, dtype=torch.bool, device="cuda")
    mask[:, :7] = False
    got = last_n_valid_means(seq, mask, (1, 4, 16, 64))
    ref = torch.stack([last_n_valid_mean(seq, mask, s) for s in (1, 4, 16, 64)], dim=1)
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)
