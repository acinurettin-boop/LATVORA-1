"""Family D: the scale branch on the pilot (conditional-head) network, ``effective_scale``
against families B / C, the ``conformal_quantile`` calibration (monotone PIT map ``F' = g o F``), the records/scorer path
for such rows, and the grid cells.  Synthetic data, CPU (one short cuda smoke).  The Yang-Zhang feature tests are in
``test_yang_zhang.py``, the loss-space tests of the scale term in ``test_scale_loss.py`` (purge plan phase 2)."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from scipy.special import ndtri

from conftest import small_overrides
from rmf import artifact as art
from rmf import calibration as cal
from rmf import config as C
from rmf import dist as D
from rmf import evaluate as ev
from rmf import trainer
from rmf.device import resolve_device
from rmf.features import F, FeatureConfig
from rmf import forecast as fc
from rmf.models.net import Net, effective_scale
from rmf.models.scale_branch import SCALE_HIDDEN, SCALE_LAYERS, ScaleBranch
from rmf.sampler import anchors, build_batch

from test_models import S_DIM, make_batch, make_live, small_cfg, to_torch
from test_sampler import daily_world, pick
from test_score import _tiny_overrides, load_script
from test_trainer import PANEL, SPLIT, WEIGHTS, build_store, make_cfg

score = load_script("score")
grid = load_script("grid")


def test_config_schema_accepts_family_d_and_conformal_and_rejects_bad_values():
    cfg = C.load_config(overrides=['net.family="D"', 'calibration.method="conformal_quantile"',
                                   'calibration.candidates=["sigma_scale","conformal_quantile"]', "net.sigma_term_clip=0.5"])
    assert cfg["net"]["family"] == "D" and cfg["calibration"]["method"] == "conformal_quantile"
    for bad in ('feature.vol_estimator="garch"', "feature.k_yz=-0.1", "net.sigma_term_clip=0", 'calibration.method="isotonic"',
                'calibration.candidates=["foo"]', "calibration.conformal_knots=2", "calibration.conformal_fit_fraction=1.0",
                "calibration.conformal_blocks=2", "calibration.coverage_levels=[1.2]", "calibration.integration_points=4"):
        with pytest.raises(C.ConfigError):
            C.load_config(overrides=[bad])


# =====================================================================================================
# sampler: ctx_scale_state / tgt_scale_state
# =====================================================================================================
@pytest.fixture(scope="module")
def d_world():
    cfg = C.load_config(overrides=small_overrides() + ['feature.vol_estimator="yang_zhang"', "feature.extra_scale_features=true"])
    return daily_world(cfg, 6, 300, kind="leadlag")


def test_scale_state_keys_carry_the_latest_log_variance_ratio_of_each_last_visible_bar(d_world):
    w = d_world
    items = pick(anchors(w.prepared, w.panel, 0, 2**62), 12, seed=3)
    b = build_batch(w.prepared, items, w.panel, [1, 0], [1, 5], w.dcfg, exit_before_ns=None, label_cfg=w.lcfg)
    B, Nc = len(items), len(w.panel.context_streams)
    assert b["tgt_scale_state"].shape == (B,) and b["ctx_scale_state"].shape == (B, Nc)
    assert b["tgt_scale_state"].dtype == np.float32 and b["ctx_scale_state"].dtype == np.float32
    assert b["tgt_x"].shape[-1] == 12 and b["ctx_x"].shape[-1] == 12
    ctx_sids = sorted(w.panel.context_streams)
    n_valid = 0
    for i, (sid, k, asof) in enumerate(items):
        assert b["tgt_scale_state"][i] == w.prepared.streams[sid].scale_state[k]
        assert b["tgt_scale_state"][i] == b["tgt_x"][i, -1, 9]                    # f9 of the last bar
        for j, cs in enumerate(ctx_sids):
            ps = w.prepared.streams[cs]
            if not b["ctx_valid"][i, j]:
                assert b["ctx_scale_state"][i, j] == 0.0
                continue
            n_valid += 1
            kk = int(np.searchsorted(ps.available, asof, side="right") - 1)       # last bar visible at asof
            assert b["ctx_scale_state"][i, j] == ps.scale_state[kk]
            assert b["ctx_scale_state"][i, j] == b["ctx_x"][i, j, -1, 9]
    assert n_valid > 0 and np.abs(b["ctx_scale_state"]).max() > 0
    assert np.isfinite(b["ctx_scale_state"]).all() and np.isfinite(b["tgt_scale_state"]).all()


def test_scale_state_follows_the_donor_time_under_placebo_and_is_blank_when_augmentation_drops_a_context(d_world):
    w = d_world
    items = pick(anchors(w.prepared, w.panel, 0, 2**62), 10, seed=4, lo=0.5)
    rng = np.random.default_rng(0)
    b = build_batch(w.prepared, items, w.panel, [1], [1], w.dcfg, exit_before_ns=None, label_cfg=w.lcfg, rng=rng, placebo=True,
                    split_start_ns=0)
    ctx_sids = sorted(w.panel.context_streams)
    kept = [it for n, it in enumerate(items) if n not in set(b["meta"]["placebo_dropped"])]
    assert len(kept) == b["tgt_x"].shape[0] > 0
    for i in range(len(kept)):
        pa = int(b["placebo_asof"][i])
        assert pa > 0 and pa < kept[i][2]
        for j, cs in enumerate(ctx_sids):
            if b["ctx_valid"][i, j]:
                ps = w.prepared.streams[cs]
                kk = int(np.searchsorted(ps.available, pa, side="right") - 1)
                assert b["ctx_scale_state"][i, j] == ps.scale_state[kk]
        assert b["tgt_scale_state"][i] == w.prepared.streams[kept[i][0]].scale_state[kept[i][1]]        # target stays real-time
    ba = build_batch(w.prepared, items, w.panel, [1], [1], w.dcfg, exit_before_ns=None, label_cfg=w.lcfg,
                     rng=np.random.default_rng(1), augment=True)
    assert (ba["ctx_scale_state"][~ba["ctx_valid"]] == 0).all()


# =====================================================================================================
# network: scale branch, modes, isolation
# =====================================================================================================
def d_batch(seed=0, n_feat=9, **kw):
    b = make_batch(seed, **kw)
    rng = np.random.default_rng(seed + 100)
    B, L = b["tgt_x"].shape[:2]
    Nc, Lc = b["ctx_x"].shape[1:3]
    if n_feat != 9:
        b["tgt_x"] = (rng.normal(size=(B, L, n_feat)) * b["tgt_mask"][..., None]).astype(np.float32)
        b["ctx_x"] = (rng.normal(size=(B, Nc, Lc, n_feat)) * b["ctx_mask"][..., None]).astype(np.float32)
    b["tgt_scale_state"] = rng.normal(size=B).astype(np.float32)
    b["ctx_scale_state"] = (rng.normal(size=(B, Nc)) * b["ctx_valid"]).astype(np.float32)
    return b


def live(net: Net, seed=0, scale=0.1) -> Net:
    make_live(net, seed)
    g = torch.Generator().manual_seed(seed + 7)
    if net.scale_branch is not None:
        with torch.no_grad():
            for p in (net.scale_branch.out.weight, net.scale_branch.out.bias):
                p.copy_(torch.randn(p.shape, generator=g) * scale)
    return net


def run(net: Net, batch):
    with torch.no_grad():
        out = net(to_torch(batch, torch.device("cpu")))
    return out


def test_d_equals_b_at_initialisation_and_scale_mult_is_exactly_one():
    batch = d_batch(1)
    outs = {}
    for fam in ("B", "C", "D"):
        torch.manual_seed(0)
        net = make_live(Net(small_cfg(family=fam)).eval())
        outs[fam] = run(net, batch)
        Bq = batch["queries"].shape[:2]
        assert outs[fam]["scale_mult"].shape == Bq
        K = small_cfg().mixture_k
        assert all(outs[fam][k].shape == Bq + (K,) for k in ("logits", "mu", "sigma"))
        assert torch.equal(outs[fam]["scale_mult"], torch.ones_like(outs[fam]["scale_mult"]))     # B, C, and D at init
    for k in ("logits", "mu", "sigma"):
        assert torch.equal(outs["B"][k], outs["D"][k])               # D = B + a zero-initialised branch (same shared weights)
    torch.manual_seed(0)
    nb = Net(small_cfg(family="B"))
    torch.manual_seed(0)
    nd = Net(small_cfg(family="D"))
    sdb, sdd = nb.state_dict(), nd.state_dict()
    assert set(sdb) < set(sdd) and not any(k.startswith("scale_branch") for k in sdb)
    assert all(k.startswith("scale_branch") for k in set(sdd) - set(sdb))
    assert all(torch.equal(v, sdd[k]) for k, v in sdb.items())            # the shared modules are the very same B weights
    # zero-initialised last layer: f_sigma == 0 on every input
    assert float(nd.scale_branch.out.weight.detach().abs().sum()) == 0.0 and float(nd.scale_branch.out.bias.detach().abs().sum()) == 0.0


CAT_V_TXT = "5,4,3,6,4"


def test_scale_mult_is_bounded_by_sigma_term_clip_and_reacts_to_inputs():
    batch = d_batch(2, n_feat=12)
    torch.manual_seed(0)
    net = live(Net(small_cfg(family="D", n_features=12)).eval(), scale=0.3)
    out0 = run(net, batch)
    m = out0["scale_mult"]
    assert not torch.equal(m, torch.ones_like(m))
    assert float(m.min()) >= math.exp(-1.0) - 1e-6 and float(m.max()) <= math.exp(1.0) + 1e-6
    # inputs matter: the target's last-bar multi-scale ratios (f9..f11), the context scale state, the query (d, h)
    b2 = copy.deepcopy(batch)
    b2["tgt_x"][:, -1, 9:12] += 1.0
    assert not torch.equal(run(net, b2)["scale_mult"], m)
    b2 = copy.deepcopy(batch)
    b2["tgt_x"][:, -2, 9:12] += 1.0                                      # an earlier bar's f9..f11 do not enter the branch
    o_b2 = run(net, b2)
    assert torch.equal(o_b2["scale_mult"], m) and not torch.equal(o_b2["mu"], out0["mu"])   # encoder sees it, branch does not
    b3 = copy.deepcopy(batch)
    b3["ctx_scale_state"] = b3["ctx_scale_state"] + 0.8
    out3 = run(net, b3)
    assert not torch.equal(out3["scale_mult"], m)                        # relational: the context scale state counts ...
    for k in ("logits", "mu", "sigma"):
        assert torch.equal(out0[k], out3[k])                             # ... and only the scale term sees it
    assert float((m - m.mean(dim=1, keepdim=True)).abs().max()) > 0      # depends on the query (d, h)
    # huge weights saturate exactly at exp(+-clip)
    with torch.no_grad():
        net.scale_branch.out.weight.mul_(1e4)
    m2 = run(net, batch)["scale_mult"]
    assert float(m2.max()) == pytest.approx(math.exp(1.0), rel=1e-6) and float(m2.min()) == pytest.approx(math.exp(-1.0), rel=1e-6)
    net_c = live(Net(small_cfg(family="D", n_features=12, sigma_term_clip=0.25)).eval(), scale=5.0)
    m3 = run(net_c, batch)["scale_mult"]
    assert float(m3.max()) <= math.exp(0.25) + 1e-6 and float(m3.min()) >= math.exp(-0.25) - 1e-6
    assert float(m3.max()) == pytest.approx(math.exp(0.25), rel=1e-6)


@pytest.mark.parametrize("n_feat", [9, 12])
def test_self_mode_never_reads_any_context_tensor_bit_identically(n_feat):
    from test_models import perturb_ctx

    batch = d_batch(3, n_feat=n_feat)
    torch.manual_seed(0)
    net = live(Net(small_cfg(family="D", n_features=n_feat, mode="self")).eval())
    o1 = run(net, batch)
    o2 = run(net, perturb_ctx(batch, seed=5))                # ctx_*, pair_*, econ_excl, n_pooled (incl. ctx_scale_state) replaced
    for k in ("logits", "mu", "sigma", "scale_mult"):
        assert torch.equal(o1[k], o2[k]), k
    assert not torch.equal(o1["scale_mult"], torch.ones_like(o1["scale_mult"]))
    # the target's own state does count (self is not a constant)
    b3 = copy.deepcopy(batch)
    b3["tgt_scale_state"] = b3["tgt_scale_state"] + 1.0
    if n_feat == 9:
        assert not torch.equal(run(net, b3)["scale_mult"], o1["scale_mult"])
    # relational with the same weights does read the context scale state
    net.set_mode("relational")
    r1, r2 = run(net, batch), run(net, perturb_ctx(batch, seed=5))
    assert not torch.equal(r1["scale_mult"], r2["scale_mult"])


def test_parameter_counts_are_equal_across_modes_and_d_adds_exactly_the_branch():
    counts = {m: Net(small_cfg(family="D", mode=m)).n_params() for m in ("relational", "pooled", "self", "placebo")}
    assert len(set(counts.values())) == 1
    nb = Net(small_cfg(family="B")).n_params()
    n_in = 1 + S_DIM + 18 + 2                                   # tgt_scale_state, tgt_q, phi(log h) + phi(log(1+d)), m_sigma, diff
    expect = (n_in * SCALE_HIDDEN + SCALE_HIDDEN) + (SCALE_HIDDEN * SCALE_HIDDEN + SCALE_HIDDEN) * (SCALE_LAYERS - 1) + SCALE_HIDDEN + 1
    assert counts["relational"] - nb == expect == sum(p.numel() for p in ScaleBranch(small_cfg(family="D")).parameters())
    # with the extra scale features: +3 input rows of the encoder embedding, +2 branch inputs
    d12 = {m: Net(small_cfg(family="D", n_features=12, mode=m)).n_params() for m in ("relational", "self", "placebo")}
    assert len(set(d12.values())) == 1
    assert d12["relational"] - counts["relational"] == 3 * small_cfg().d_model + 2 * SCALE_HIDDEN
    # campaign dimensions (d=64, 2 layers, r=16, K=4): reported in the development log
    big = dict(d_model=64, heads=4, layers=2, r_latent=16, k_attend=32, cat_dim=8, mixture_k=4)
    pb = Net(small_cfg(family="B", **big)).n_params()
    pd9, pd12 = Net(small_cfg(family="D", **big)).n_params(), Net(small_cfg(family="D", n_features=12, **big)).n_params()
    print("\n[param counts, campaign dims, cat vocab %s] B=%d D(9 features)=%d D(12 features)=%d" % (CAT_V_TXT, pb, pd9, pd12))
    assert pb < pd9 < pd12


def test_context_order_invariance_and_zero_context_of_the_scale_branch():
    batch = d_batch(4, n_feat=12, Nc=6)
    torch.manual_seed(0)
    net = live(Net(small_cfg(family="D", n_features=12)).eval())
    perm = np.random.default_rng(0).permutation(batch["ctx_x"].shape[1])
    pb = dict(batch)
    for k in ("ctx_x", "ctx_mask", "ctx_valid", "ctx_q", "ctx_cat", "ctx_dt", "ctx_bar", "pair_z", "pair_obs", "econ_excl",
              "ctx_scale_state"):
        pb[k] = batch[k][:, perm]
    a, b = run(net, batch), run(net, pb)
    torch.testing.assert_close(a["scale_mult"], b["scale_mult"], rtol=1e-6, atol=1e-7)
    for k in ("logits", "mu", "sigma"):
        torch.testing.assert_close(a[k], b[k], rtol=1e-5, atol=1e-6)
    # no valid context at all: finite everywhere, m_sigma = diff = 0
    nb = dict(batch)
    nb["ctx_valid"] = np.zeros_like(batch["ctx_valid"])
    z = run(net, nb)
    assert all(torch.isfinite(z[k]).all() for k in ("logits", "mu", "sigma", "scale_mult"))
    m, diff = ScaleBranch.context_terms(torch.as_tensor(batch["ctx_scale_state"]), torch.zeros(3, 6, dtype=torch.bool),
                                        torch.as_tensor(batch["tgt_scale_state"]))
    assert (m == 0).all() and (diff == 0).all()
    cs = torch.tensor([[1.0, 2.0, 100.0]])
    m, diff = ScaleBranch.context_terms(cs, torch.tensor([[True, True, False]]), torch.tensor([0.25]))
    assert m.item() == pytest.approx(1.5) and diff.item() == pytest.approx(0.25 - 1.5)
    # pooled mode reads the context scale state too (same code path as relational for the branch)
    net.set_mode("pooled")
    p1, p2 = run(net, batch), run(net, {**batch, "ctx_scale_state": batch["ctx_scale_state"] + 1.0})
    assert not torch.equal(p1["scale_mult"], p2["scale_mult"])


def test_family_d_gradients_reach_the_scale_branch_after_the_first_step():
    batch = d_batch(5, n_feat=12)
    batch["y"] = (batch["scale"] * np.random.default_rng(0).standard_normal(batch["scale"].shape)).astype(np.float32)   # z ~ N(0,1)
    torch.manual_seed(0)
    net = Net(small_cfg(family="D", n_features=12, dropout=0.0))
    tb = to_torch(batch, torch.device("cpu"))
    opt = torch.optim.SGD(net.parameters(), lr=0.01)

    def loss():
        out = net(tb)
        eff = effective_scale(tb, out)
        z = tb["y"] / eff
        return (D.gmm_nll(out["logits"], out["mu"], out["sigma"], z) + torch.log(out["scale_mult"])).mean()

    l0 = loss()
    l0.backward()
    assert net.scale_branch.out.weight.grad.abs().sum() > 0           # last layer: gradient even at the zero initialisation
    opt.step()
    opt.zero_grad()
    loss().backward()
    assert net.scale_branch.mlp[0].weight.grad.abs().sum() > 0         # and now the hidden layers
    assert not torch.equal(net(tb)["scale_mult"], torch.ones(3, 3))


def test_d_cuda_smoke_matches_cpu():
    dev = resolve_device("cuda")                       # raises (fails, never skips) if the device is missing
    batch = d_batch(6, n_feat=12)
    torch.manual_seed(0)
    cpu = live(Net(small_cfg(family="D", n_features=12)).eval())
    gpu = Net(small_cfg(family="D", n_features=12)).eval()
    gpu.load_state_dict(cpu.state_dict())
    gpu.to(dev)
    a = run(cpu, batch)
    with torch.no_grad():
        b = gpu(to_torch(batch, dev))
    for k in ("logits", "mu", "sigma", "scale_mult"):
        torch.testing.assert_close(a[k], b[k].cpu(), rtol=1e-4, atol=1e-5)


# =====================================================================================================
# effective scale and the loss in the volatility standardisation
# =====================================================================================================
def test_effective_scale_is_the_identity_for_b_and_c():
    batch = d_batch(1)
    for fam in ("B", "C"):
        net = Net(small_cfg(family=fam)).eval()
        tb = to_torch(batch, torch.device("cpu"))
        out = net(tb)
        assert torch.equal(effective_scale(tb, out), tb["scale"])                       # multiplication by exactly 1




# =====================================================================================================
# conformal_quantile: the PIT map, F' = g o F
# =====================================================================================================
def miscalibrated(n=6000, seed=0, over=1.8, k=3, drift=False):
    """Mixtures N(mu_i, s_i) whose realisations come from N(mu_i, (s_i / over)^2) -> overdispersed (PIT piled in the middle)."""
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(k) * 3, n)
    mu = rng.normal(size=(n, k)) * 0.3
    sg = rng.uniform(0.7, 1.3, size=(n, k))
    comp = (rng.random((n, 1)) > np.cumsum(w, 1)).sum(1).clip(0, k - 1)
    s_true = sg[np.arange(n), comp] / over
    z = mu[np.arange(n), comp] + s_true * rng.standard_normal(n)
    asof = np.arange(n, dtype=np.int64) // 3                                # three rows share a time stamp
    return w, mu, sg, z, asof


def test_pit_map_is_monotone_strict_and_bounded():
    rng = np.random.default_rng(0)
    for u in (rng.random(5000), np.clip(0.5 + 0.1 * rng.standard_normal(5000), 0, 1), np.zeros(300), np.ones(300),
              np.concatenate([np.zeros(100), np.ones(100)])):
        uk, g = cal.pit_ecdf_map(u, 41, 50.0)
        assert g[0] == 0.0 and g[-1] == 1.0 and (np.diff(g) > 0).all() and len(uk) == len(g) == 41
        assert (np.diff(uk) > 0).all() and uk[0] == 0 and uk[-1] == 1
    with pytest.raises(cal.CalibrationError):
        cal.pit_ecdf_map(rng.random(10), 11, 0.0)
    blk, nb = cal.time_blocks(np.array([5, 5, 6, 7, 7, 8, 9, 10]), 3)
    assert nb == 3 and (np.diff(blk) >= 0).all() and blk[0] == blk[1] and blk[3] == blk[4]       # equal timestamps share a block
    assert cal.time_blocks(np.array([4, 4, 4]), 5)[1] == 1


def test_time_blocks_balance_rows_and_a_too_small_check_slice_keeps_the_identity_map():
    asof = np.concatenate([np.full(100, 1), np.full(100, 2), np.full(100, 3), [4, 5, 6]])       # clustered time stamps
    blk, nb = cal.time_blocks(asof, 10)
    assert (np.diff(blk) >= 0).all() and nb < 10 and len(set(blk[:100])) == len(set(blk[100:200])) == 1    # stamps never split
    blk2, nb2 = cal.time_blocks(np.arange(3000) // 3, 10)
    assert nb2 == 10 and set(np.bincount(blk2)) == {300}                                          # equal ROW counts per block
    w, mu, sg, z, a = miscalibrated(1200, 5)
    d = np.ones(1200, int); h = np.ones(1200, int)
    ok = cal.fit_conformal_quantile(w, mu, sg, z, d, h, a, [(1, 1)], base="raw", min_rows=100)["knots"][0]
    assert ok["n_check"] >= 100 and ok["fallback"] != "too_few_rows"
    small = cal.fit_conformal_quantile(w, mu, sg, z, d, h, a, [(1, 1)], base="raw", min_rows=300)["knots"][0]
    assert small["n"] == 1200 and small["n_check"] < 300 and small["fallback"] == "too_few_rows" and small["accepted"] is False
    assert small["pit_g"] == small["pit_u"]


def test_conformal_fit_improves_coverage_and_pit_uniformity_out_of_sample():
    w, mu, sg, z, asof = miscalibrated(8000, 0)
    dh = [(1, 1)]
    d = np.ones(len(z), int); h = np.ones(len(z), int)
    c = cal.fit_conformal_quantile(w, mu, sg, z, d, h, asof, dh, base="raw", min_rows=100, n_blocks=10)
    assert c["method"] == "conformal_quantile" and len(c["knots"]) == 1
    k = c["knots"][0]
    assert k["accepted"] and k["fallback"] is None and k["n_fit"] > 0 and k["n_check"] > 0
    assert k["coverage_err_after"] < k["coverage_err_before"] and k["ks_after"] < k["ks_before"]
    assert k["holdout_crps_after"] < k["holdout_crps_before"]                  # the check blocks agree in CRPS terms too
    g = np.array(k["pit_g"])
    assert g[0] == 0 and g[-1] == 1 and (np.diff(g) > 0).all()
    # a fresh sample of the same miscalibrated generator: coverage error and PIT-KS drop, the 95 % band is no longer too wide
    w2, mu2, sg2, z2, _ = miscalibrated(8000, 123)
    d2 = np.ones(len(z2), int); h2 = np.ones(len(z2), int)
    before = cal.apply_calibration({"weights": w2, "loc": mu2, "scale": sg2, "d": d2, "h": h2}, "none", c)
    after = cal.apply_calibration({"weights": w2, "loc": mu2, "scale": sg2, "d": d2, "h": h2}, "conformal_quantile", c)
    levels = np.array([0.5, 0.8, 0.95])
    u_b, u_a = before.pit(z2), after.pit(z2)
    err_b = np.abs(cal.coverage_of_pit(u_b, levels) - levels).sum()
    err_a = np.abs(cal.coverage_of_pit(u_a, levels) - levels).sum()
    assert err_a < 0.35 * err_b and cal.ks_uniform(u_a) < 0.35 * cal.ks_uniform(u_b)
    assert cal.coverage_of_pit(u_b, [0.95])[0] > 0.99 and abs(cal.coverage_of_pit(u_a, [0.95])[0] - 0.95) < 0.015
    # PIT of the recalibrated distribution is exactly g(F(y))
    np.testing.assert_allclose(u_a, np.interp(before.pit(z2), np.array(k["pit_u"]), g), rtol=1e-12)
    # better sCRPS-style score too (the predictive was too wide)
    assert after.crps(z2).mean() < before.crps(z2).mean()


def test_recalibrated_cdf_is_monotone_and_quantiles_invert_it():
    w, mu, sg, z, asof = miscalibrated(3000, 1)
    d = np.ones(len(z), int); h = np.ones(len(z), int)
    c = cal.fit_conformal_quantile(w, mu, sg, z, d, h, asof, [(1, 1)], base="raw", min_rows=100)
    cm = cal.apply_calibration({"weights": w[:50], "loc": mu[:50], "scale": sg[:50], "d": d[:50], "h": h[:50]},
                               "conformal_quantile", c)
    xs = np.linspace(-6, 6, 400)
    F = np.stack([cm.cdf(np.full(50, x)) for x in xs])                # [400, 50]
    assert (np.diff(F, axis=0) >= -1e-14).all() and (F >= 0).all() and (F <= 1).all()
    ps = np.array([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    q = cm.quantile(ps)
    assert (np.diff(q, axis=1) > 0).all()
    np.testing.assert_allclose(np.stack([cm.cdf(q[:, j]) for j in range(len(ps))], 1), np.tile(ps, (50, 1)), atol=1e-9)
    with pytest.raises(ValueError):
        cm.quantile([0.0])
    # P(up) comes from F' too
    np.testing.assert_allclose(cm.prob_above(np.zeros(50)), 1.0 - cm.cdf(np.zeros(50)), rtol=1e-12)
    plain = cal.CalibratedMixture(w[:50], mu[:50], sg[:50])
    assert not np.allclose(cm.prob_above(np.zeros(50)), plain.prob_above(np.zeros(50)), atol=1e-4)    # it is not the raw P(up)


def test_conformal_quantile_keeps_plain_identity_and_inverts_the_upper_tail():
    knots = [0.0, 0.25, 0.75, 1.0]
    mix = cal.CalibratedMixture([[1], [1]], [[0], [0]], [[1], [1]], knots,
                                [knots, [0.0, 0.05, 0.10, 1.0]])
    p = np.array([1e-30, 0.1, 0.5, 0.9])
    q = mix.quantile(p)
    raw = cal.CalibratedMixture([[1]], [[0]], [[1]])
    np.testing.assert_array_equal(q[0], raw.quantile(p)[0])
    extreme = np.nextafter(1.0, 0.0)
    np.testing.assert_array_equal(mix.take([0]).quantile([p[0], extreme]), raw.quantile([p[0], extreme]))
    active = mix.take([1])
    np.testing.assert_allclose(active.cdf(q[1:2]), p[None, :], rtol=1e-12, atol=0)
    # The final PIT segment has slope 0.9 / 0.25. Its inverse CDF level
    # rounds to 1, but the survival mass and Gaussian quantile are finite.
    tail = 1. - extreme
    expected = -ndtri(tail * .25 / .9)
    upper = active.quantile(extreme)
    np.testing.assert_allclose(upper, [[expected]], rtol=0., atol=2e-13)
    np.testing.assert_allclose(active.prob_above(upper[0]), [tail], rtol=1e-12, atol=0.)
    with pytest.raises(ValueError, match="strictly inside"):
        mix.quantile(np.nan)


def test_conformal_keeps_sigma_base_if_float64_refit_map_is_not_strict():
    # A displaced narrow law passes every coverage-level guard. The former
    # uniform interval failed the 80% guard before reaching map validation.
    z = -1.0 + 0.25 * ndtri(np.tile((np.arange(200) + 0.5) / 200, 5))
    w = np.ones((z.size, 1))
    asof = np.arange(z.size, dtype=np.int64) * 10
    d, h = asof * 0, asof * 0 + 1
    base = {"method": "sigma_scale", "bounds": [0.5, 2.0], "knots": [{"d": 0, "h": 1, "scale": 0.8}]}

    def fit(prior_count):
        return cal.fit_conformal_quantile(w, w * 0, w, z, d, h, asof, [(0, 1)], base_cal=base,
                                           label_avail=asof + 1, fit_span=[0, z.size * 10], prior_count=prior_count)

    ordinary = fit(50)["knots"][0]
    assert ordinary["accepted"] and (np.diff(ordinary["pit_g"]) > 0).all()
    rec = fit(1e-18)
    knot = rec["knots"][0]
    assert knot["n_fit"] == 800 and knot["n_check"] == 200
    assert knot["coverage_err_after"] < knot["coverage_err_before"]
    assert knot["holdout_crps_after"] < knot["holdout_crps_before"]
    assert knot["holdout_brier_after"] <= knot["holdout_brier_before"]
    assert not knot["accepted"] and knot["fallback"] == "pit_map_not_strict"
    assert knot["pit_g"] == knot["pit_u"] and knot["pit_shape"] == "identity"
    assert knot["scale"] == 0.8 and rec["conformal"]["prior_count"] == 1e-18


def test_expected_return_quantities_agree_with_monte_carlo_from_the_recalibrated_cdf():
    w, mu, sg, z, asof = miscalibrated(4000, 2, over=2.5)
    d = np.ones(len(z), int); h = np.ones(len(z), int)
    c = cal.fit_conformal_quantile(w, mu, sg, z, d, h, asof, [(1, 1)], base="raw", min_rows=100)
    scale = 0.02                                                      # log-return space: loc/scale carry the volatility scale
    rows = [3, 17, 101]
    cm = cal.apply_calibration({"weights": w[rows], "loc": mu[rows] * scale, "scale": sg[rows] * scale, "d": d[rows], "h": h[rows]},
                               "conformal_quantile", c)
    assert cm.has_recal
    rng = np.random.default_rng(0)
    n = 400_000
    pr = rng.random(n)
    for i in range(len(rows)):
        xs = cm.take([i]).quantile(pr)[0]                              # exact draws from F': X = F^-1(g^-1(U))
        se = xs.std() / math.sqrt(n)
        assert cm.mean()[i] == pytest.approx(xs.mean(), abs=5 * se)
        sd = np.expm1(xs).std() / math.sqrt(n)
        assert cm.arith_mean()[i] == pytest.approx(np.expm1(xs).mean(), abs=5 * sd)
        assert cm.prob_above(np.zeros(len(rows)))[i] == pytest.approx((xs > 0).mean(), abs=5 * math.sqrt(0.25 / n))
        # CRPS = E|X - y| - 0.5 E|X - X'|
        y = float(z[rows[i]] * scale)
        mc = np.abs(xs - y).mean() - 0.5 * np.abs(xs[: n // 2] - xs[n // 2:]).mean()
        assert cm.crps(np.full(len(rows), y))[i] == pytest.approx(mc, abs=6 * se)


def test_identity_rows_use_closed_forms_and_near_identity_crps_is_adaptive():
    rng = np.random.default_rng(3)
    n, k = 300, 4
    w = rng.dirichlet(np.ones(k), n); mu = rng.normal(size=(n, k)); sg = rng.uniform(0.3, 1.5, size=(n, k))
    y = rng.normal(size=n) * 1.3
    uk = np.linspace(0, 1, 41)
    ref = cal.CalibratedMixture(w, mu, sg)
    # an exact identity map IS the plain mixture: closed forms, bit-equal, no integration error
    exact = cal.CalibratedMixture(w, mu, sg, uk, np.tile(uk, (n, 1)))
    assert exact.has_recal and exact._ident.all()
    for name in ("crps", "nll", "pit"):
        assert np.array_equal(getattr(exact, name)(y), getattr(ref, name)(y)), name
    assert np.array_equal(exact.mean(), ref.mean()) and np.array_equal(exact.arith_mean(), ref.arith_mean())
    assert np.array_equal(exact.metrics(y)["crps"], ref.crps(y)) and np.array_equal(exact.metrics(y)["mean"], ref.mean())
    # a map that differs from the identity by 1e-6 gives nearly identical scores
    g_near = uk + 1e-6 * uk * (1 - uk)
    cm = cal.CalibratedMixture(w, mu, sg, uk, np.tile(g_near, (n, 1)))
    assert not cm._ident.any()
    np.testing.assert_allclose(cm.crps(y), ref.crps(y), rtol=1.5e-3)
    assert abs(float(np.mean(cm.crps(y) / ref.crps(y) - 1.0))) < 1e-4                    # ... and unbiased on average
    np.testing.assert_allclose(cm.nll(y), ref.nll(y), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cm.pit(y), ref.pit(y), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cm.mean(), ref.mean(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(cm.arith_mean(), ref.arith_mean(), rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(cm.quantile([0.1, 0.9]), ref.quantile([0.1, 0.9]), rtol=1e-5, atol=1e-5)
    m = cm.metrics(y)
    assert set(m) == {"crps", "nll", "pit", "p_up", "mean"}
    # Legacy grid metadata changes neither checked moments nor adaptive CRPS.
    coarse = cal.CalibratedMixture(w, mu, sg, uk, np.tile(g_near, (n, 1)), n_grid=256)
    fine = cal.CalibratedMixture(w, mu, sg, uk, np.tile(g_near, (n, 1)), n_grid=512)
    np.testing.assert_array_equal(coarse.crps(y), fine.crps(y))
    np.testing.assert_array_equal(coarse.mean(), fine.mean())
    # Mixed rows retain the original order and use the appropriate score for each law.
    G = np.tile(uk, (n, 1))
    G[::2] = g_near
    mix = cal.CalibratedMixture(w, mu, sg, uk, G)
    c_mix, c_ref = mix.crps(y), ref.crps(y)
    assert np.array_equal(c_mix[1::2], c_ref[1::2]) and not np.array_equal(c_mix[::2], c_ref[::2])
    np.testing.assert_allclose(c_mix, c_ref, rtol=1.5e-3)


def test_conformal_falls_back_to_identity_when_the_check_slice_shows_no_gain_and_for_small_cells():
    n = 3000
    rng = np.random.default_rng(0)
    w = np.ones((n, 1)); mu = np.zeros((n, 1)); sg = np.ones((n, 1))
    z = rng.standard_normal(n)                                         # calibrated first part
    z[: n // 2] *= 0.4                                                  # early rows: over-dispersed forecasts; the later ones,
                                                                        # including the whole check slice, are calibrated
    asof = np.arange(n)
    d = np.ones(n, int); h = np.ones(n, int)
    c = cal.fit_conformal_quantile(w, mu, sg, z, d, h, asof, [(1, 1), (1, 5)], base="raw", min_rows=100)
    k1, k5 = c["knots"]
    assert k5["fallback"] == "too_few_rows" and k5["accepted"] is False and k5["pit_g"] == k5["pit_u"]
    assert k1["fallback"] == "check_slice_no_gain" and k1["accepted"] is False and k1["pit_g"] == k1["pit_u"]
    assert k1["coverage_err_after"] >= k1["coverage_err_before"]
    one = cal.fit_conformal_quantile(w, mu, sg, z, d, h, np.zeros(n, dtype=np.int64), [(1, 1)], base="raw", min_rows=100)
    assert one["knots"][0]["fallback"] == "single_block"
    with pytest.raises(cal.CalibrationError):
        cal.fit_conformal_quantile(w, mu, sg, z, d, h, asof, [(1, 1)], base="sigma_scale")        # needs the base calibration
    with pytest.raises(cal.CalibrationError):
        cal.fit_conformal_quantile(w, mu, sg, z, d, h, asof, [(1, 1)], base="other")


@pytest.mark.parametrize("center,spread,crps_worsens", [(0.35, 0.55, True), (0.10, 0.58, False)])
def test_conformal_rejects_better_coverage_when_proper_scores_regress(center, spread, crps_worsens):
    n = 1500
    z = np.random.default_rng(407).standard_normal(n)
    z[:1000] = center + spread * z[:1000]
    z[1000:] *= 0.53
    w = np.ones((n, 1))
    d, h, asof = np.zeros(n, int), np.ones(n, int), np.arange(n)
    result = cal.fit_conformal_quantile(w, np.zeros_like(w), w, z, d, h, asof, [(0, 1)],
        base="raw", n_blocks=3, fit_fraction=2 / 3, min_rows=100, integration_points=256)
    knot = result["knots"][0]
    assert knot["coverage_err_after"] < knot["coverage_err_before"]
    # Both candidates fail Brier. Their differing CRPS tradeoff is established
    # separately; the fitter should not integrate either refused candidate.
    assert knot["holdout_crps_after"] is None
    assert knot["holdout_brier_after"] > knot["holdout_brier_before"]
    assert knot["fallback"] == knot["holdout_crps_skipped"] == "check_slice_brier_regression"
    base_fit = cal.CalibratedMixture(w[:1000], w[:1000]*0, w[:1000])
    uk_fit, g_fit = cal.pit_ecdf_map(base_fit.pit(z[:1000]), 41, 50.)
    checked = cal.CalibratedMixture(w[1000:], w[1000:]*0, w[1000:], uk_fit, np.tile(g_fit, (500, 1)))
    assert (checked.crps(z[1000:]).mean() >= knot["holdout_crps_before"]) == crps_worsens
    assert not knot["accepted"] and knot["pit_shape"] == "identity"
    assert knot["pit_g"] == knot["pit_u"]

    # Independent outcomes after the series returns to the base regime.
    future = np.random.default_rng(711).standard_normal(2000)
    fw = np.ones((len(future), 1))
    params = {"weights": fw, "loc": np.zeros_like(fw), "scale": fw,
              "d": np.zeros(len(future), int), "h": np.ones(len(future), int)}
    revised = cal.apply_calibration(params, cal.CONFORMAL, result)
    uk, g = cal.pit_ecdf_map(cal.CalibratedMixture(w, np.zeros_like(w), w).pit(z), 41, 50.0)
    coverage_only = cal.CalibratedMixture(fw, params["loc"], fw, uk, np.tile(g, (len(future), 1)), n_grid=256)
    assert revised.crps(future).mean() < coverage_only.crps(future).mean()
    expected = future > 0
    assert np.mean((revised.prob_above(np.zeros_like(future)) - expected) ** 2) < np.mean(
        (coverage_only.prob_above(np.zeros_like(future)) - expected) ** 2)


def test_conformal_check_scale_never_uses_unavailable_labels():
    w, mu, sg, z, asof = miscalibrated(1200, 5)
    d, h = np.zeros(len(z), int), np.ones(len(z), int)
    availability = asof + 20
    cells = [(0, 1)]
    check_start = 200
    fit = (asof < check_start) & (availability < check_start)
    expected = cal.fit_sigma_scale(w[fit], mu[fit], sg[fit], z[fit], d[fit], h[fit], cells)

    for shift in (0.0, 5.0):
        y = np.where(fit, z, z + shift)
        base = cal.fit_sigma_scale(w, mu, sg, y, d, h, cells)
        result = cal.fit_conformal_quantile(w, mu, sg, y, d, h, asof, cells, base_cal=base,
            label_avail=availability, n_blocks=2, fit_fraction=0.5, min_rows=100, integration_points=256)
        knot = result["knots"][0]
        assert knot["n_fit"] == int(fit.sum())
        assert knot["check_start"] == check_start
        assert knot["check_scale"] == pytest.approx(expected["knots"][0]["scale"])
        assert knot["scale"] == base["knots"][0]["scale"]


def test_apply_calibration_dispatch_alternatives_and_h_interpolation():
    w, mu, sg, z, asof = miscalibrated(6000, 4)
    h = np.where(np.arange(len(z)) % 2 == 0, 1, 5)
    d = np.ones(len(z), int)
    dh = [(1, 1), (1, 5)]
    sig = cal.fit_sigma_scale(w, mu, sg, z, d, h, dh)
    con = cal.fit_conformal_quantile(w, mu, sg, z, d, h, asof, dh, base_cal=sig, base="sigma_scale", min_rows=100)
    primary = dict(sig)
    primary["alternatives"] = {"conformal_quantile": con}
    rows = {"weights": w[:20], "loc": mu[:20], "scale": sg[:20], "d": d[:20], "h": h[:20]}
    # sigma_scale: exactly the earlier multiplier arithmetic
    a = cal.apply_calibration(rows, "sigma_scale", primary)
    np.testing.assert_array_equal(a.scale, sg[:20] * cal.sigma_multiplier_array(sig, d[:20], h[:20])[:, None])
    assert not a.has_recal
    n = cal.apply_calibration(rows, "none", primary)
    np.testing.assert_array_equal(n.scale, sg[:20])
    c = cal.apply_calibration(rows, "conformal_quantile", primary)                         # from the alternatives
    assert c.has_recal and c.recal_g.shape == (20, 41)
    np.testing.assert_array_equal(c.scale, a.scale)                                        # conformal base multiplier = sigma_scale's
    assert cal.select_calibration(primary, "sigma_scale") is primary and cal.select_calibration(primary, "conformal_quantile") is con
    with pytest.raises(cal.CalibrationError):
        cal.select_calibration(sig, "conformal_quantile")
    with pytest.raises(cal.CalibrationError):
        cal.apply_calibration(rows, "isotonic", primary)
    # between the h knots the map is the log-h convex combination of the two knot maps (so it stays strictly monotone)
    u1, g1 = cal.conformal_map(con, 1, 1)
    u5, g5 = cal.conformal_map(con, 1, 5)
    _, g2 = cal.conformal_map(con, 1, 2)
    a2 = math.log(2) / math.log(5)
    np.testing.assert_allclose(g2, (1 - a2) * g1 + a2 * g5, rtol=1e-12)
    assert (np.diff(g2) > 0).all()
    np.testing.assert_array_equal(cal.conformal_map(con, 1, 50)[1], g5)
    np.testing.assert_array_equal(cal.conformal_map(con, 7, 1)[1], g1)                      # nearest d
    # the version hash follows the maps; alternatives do not change the primary's version
    assert cal.calibration_version(con) != cal.calibration_version(sig)
    assert cal.calibration_version(primary) == cal.calibration_version(sig)


# =====================================================================================================
# trainer / evaluate / scorer on a D model
# =====================================================================================================
def d_cfg(d, mode="relational", epochs=2, **extra):
    kw = dict(feature__vol_estimator="yang_zhang", feature__extra_scale_features=True,
              calibration__candidates=["sigma_scale", "conformal_quantile"], calibration__conformal_min_rows=20,
              calibration__conformal_blocks=4)
    kw.update(extra)
    return make_cfg(d, family="D", mode=mode, epochs=epochs, **kw)


@pytest.fixture(scope="module")
def dworld(tmp_path_factory):
    d, store = build_store(tmp_path_factory, name="dsyn", n_streams=4, n_bars=360, seed=7)
    return d, store


@pytest.fixture(scope="module")
def d_trained(dworld, tmp_path_factory):
    d, _ = dworld
    root = tmp_path_factory.mktemp("drun")
    cfg = d_cfg(d)
    rep = trainer.train(copy.deepcopy(cfg), root / "rel", device="cpu", weights=WEIGHTS, meta={"system": "D-rel", "fold": "T1"})
    return cfg, root / "rel", rep, root


def test_d_trains_two_epochs_with_the_yang_zhang_features_and_reports_both_calibrations(d_trained):
    cfg, out, rep, _ = d_trained
    assert rep["family"] == "D" and rep["epochs_run"] == 2 and len(rep["history"]) == 2
    assert all(np.isfinite(h["selection_score"]) and np.isfinite(h["train_loss"]) for h in rep["history"])
    a = art.load_artifact(out / "model.rmf")
    assert a.configs["net"]["family"] == "D" and a.configs["net"]["n_features"] == 12
    assert a.configs["feature"]["vol_estimator"] == "yang_zhang" and a.configs["feature"]["extra_scale_features"] is True
    assert any(k.startswith("scale_branch") for k in a.tensors) and a.tensors["encoder.inp.weight"].shape[0] == 12
    # calibration: primary is the configured sigma_scale, conformal travels as an alternative; comparison + selection recorded
    assert a.calibration["method"] == "sigma_scale" and set(a.calibration["alternatives"]) == {"conformal_quantile"}
    comp = rep["calibration_comparison"]
    assert set(comp["methods"]) == {"sigma_scale", "conformal_quantile"} and comp["primary"] == "sigma_scale"
    assert comp["selected"] in comp["methods"] and "PROTOCOL" in comp["rule"]
    for m, e in comp["methods"].items():
        assert np.isfinite(e["raw_score"]) and np.isfinite(e["calibrated_score"])
        assert e["raw_score"] == pytest.approx(rep["selection"]["raw_score"], rel=1e-12)
        assert e["change"] == pytest.approx(e["calibrated_score"] - e["raw_score"], abs=1e-12)
        assert set(e["per_dh_calibrated"]) == set(rep["selection"]["per_dh_raw"])
    assert comp["methods"]["sigma_scale"]["calibrated_score"] == pytest.approx(rep["selection"]["calibrated_score"], rel=1e-12)
    best = min(comp["methods"], key=lambda m: comp["methods"][m]["calibrated_score"])
    assert comp["selected"] == best == a.calibration["selection"]["selected"]
    cells = comp["methods"]["conformal_quantile"]["conformal_cells"]
    assert len(cells) == 3 and all({"accepted", "fallback", "coverage_err_before", "n_fit", "n_check",
                                    "holdout_crps_before", "holdout_crps_after"} <= set(c) for c in cells)
    ho = comp["methods"]["conformal_quantile"]["heldout_check"]
    assert ho["balanced_before"] is not None and ho["balanced_after_with_rule"] is not None
    if ho["crps_candidate_scored_cells"] < ho["crps_check_cells"]:
        assert ho["balanced_after"] is None
    else:
        assert ho["balanced_after"] is not None
    assert "heldout_check" not in comp["methods"]["sigma_scale"]
    conf = a.calibration["alternatives"]["conformal_quantile"]
    assert conf["conformal"]["base"] == "sigma_scale"
    for kn, sk in zip(conf["knots"], a.calibration["knots"]):
        assert kn["scale"] == pytest.approx(sk["scale"])             # the conformal base multipliers are the sigma_scale ones
        g = np.array(kn["pit_g"])
        assert g[0] == 0 and g[-1] == 1 and (np.diff(g) > 0).all()
    # round trip through JSON (training.json / artifact header)
    assert json.loads(json.dumps(rep["calibration"])) == a.calibration
    assert rep["sealed_data_used"] is False


def test_d_without_candidates_keeps_the_earlier_single_calibration(dworld, tmp_path):
    d, _ = dworld
    cfg = make_cfg(d, family="D", mode="self", epochs=1, feature__vol_estimator="yang_zhang")       # 9 features, no candidates
    rep = trainer.train(cfg, tmp_path / "s", device="cpu", weights=WEIGHTS)
    a = art.load_artifact(tmp_path / "s" / "model.rmf")
    assert "alternatives" not in a.calibration and "selection" not in a.calibration and a.configs["net"]["n_features"] == 9
    assert list(rep["calibration_comparison"]["methods"]) == ["sigma_scale"]
    assert rep["calibration_comparison"]["selected"] == "sigma_scale"
    # family A refuses what it does not implement
    with pytest.raises(trainer.TrainingError):
        trainer.train(make_cfg(d, family="A", mode="self", epochs=1, calibration__candidates=["conformal_quantile"]),
                      tmp_path / "a", device="cpu", weights=WEIGHTS)


def test_parameter_count_is_equal_across_modes_in_trained_artifacts(dworld, d_trained, tmp_path):
    d, _ = dworld
    cfg, out, rep, _ = d_trained
    for mode in ("self", "placebo"):
        r = trainer.train(d_cfg(d, mode=mode, epochs=1), tmp_path / mode, device="cpu", weights=WEIGHTS)
        assert r["n_params"] == rep["n_params"] and r["mode"] == mode
    assert rep["n_params"] > 0


def _write(artifact, d, tmp_path, name, *, start=SPLIT["test_start"], end=SPLIT["test_end"], **kw):
    args = dict(start=start, end=end, dh=None, out_parquet=tmp_path / f"{name}.parquet", system="D-rel", variant="s11",
                seed=11, fold="T1", panel=PANEL, device="cpu")
    args.update(kw)
    return ev.write_records([artifact], d, None, **args)


def _with_calibration(src: Path, dst: Path, calibration: dict, mutate=None) -> Path:
    a = art.load_artifact(src)
    tensors = {k: v.copy() for k, v in a.tensors.items()}
    if mutate:
        mutate(tensors)
    art.save_artifact(dst, kind=a.kind, tensors=tensors, configs=a.configs, scope=a.scope, calibration=calibration)
    return dst


def test_evaluate_matches_an_api_style_recomputation_with_a_live_scale_branch(dworld, d_trained, tmp_path):
    d, _ = dworld
    cfg, out, rep, _ = d_trained
    rng = np.random.default_rng(0)

    def live_branch(t):
        t["scale_branch.out.weight"] = (rng.standard_normal(t["scale_branch.out.weight"].shape) * 0.6).astype(np.float32)
        t["scale_branch.out.bias"] = (rng.standard_normal(t["scale_branch.out.bias"].shape) * 0.3).astype(np.float32)

    a0 = art.load_artifact(out / "model.rmf")
    p2 = _with_calibration(out / "model.rmf", tmp_path / "live.rmf", a0.calibration, live_branch)
    _write(p2, d, tmp_path, "live")
    t = pq.read_table(tmp_path / "live.parquet")
    assert t.schema.names == ev.RECORD_SCHEMA.names and t.num_rows > 0

    # api-style: artifact -> Net -> one batch -> effective_scale -> apply_calibration (nothing shared with write_records)
    from rmf.features import FeatureConfig, prepare
    from rmf.models.net import NetConfig
    from rmf.sampler import DataConfig
    from rmf.config import iso_to_ns
    a = art.load_artifact(p2)
    cf = a.configs
    dcfg = DataConfig(**{**cf["data"], "eval_dh": tuple(tuple(x) for x in cf["data"]["eval_dh"]), "delays": tuple(cf["data"]["delays"]),
                         "placebo_match_keys": tuple(cf["data"]["placebo_match_keys"])})
    net = Net(NetConfig.from_dict(cf["net"]), lookback=16)
    net.load_state_dict(a.state_dict())
    net.eval()
    prep = prepare(trainer.load_store_cut(d, iso_to_ns(SPLIT["test_end"])), FeatureConfig(**cf["feature"]))
    panel = trainer.panel_from_dict(cf["panel"])
    worst_mult = 0.0
    for r0 in (2, 40, t.num_rows - 4):
        sid, asof = t.column("target_stream")[r0].as_py(), int(fc.ns_column(t, "asof")[r0])
        ps = prep.streams[sid]
        k = int(np.searchsorted(ps.available, asof, side="right") - 1)
        d_q, h_q = np.array([1, 1, 0]), np.array([1, 3, 1])
        b = build_batch(prep, [(sid, k, asof)], panel, d_q, h_q, dcfg, exit_before_ns=None, with_labels=False)
        with torch.no_grad():
            o = net({kk: torch.from_numpy(np.ascontiguousarray(b[kk])) for kk in trainer.TORCH_BATCH_KEYS})
        mult = o["scale_mult"].double().numpy()[0]
        worst_mult = max(worst_mult, float(np.abs(mult - 1).max()))
        eff = effective_scale(b, o)[0]
        w_ = torch.softmax(o["logits"].double(), -1)[0].numpy()
        mu_, sg_ = o["mu"].double()[0].numpy(), o["sigma"].double()[0].numpy()
        cm = cal.apply_calibration({"weights": w_, "loc": mu_, "scale": sg_, "d": d_q, "h": h_q}, a.calibration["method"], a.calibration)
        rows = [i for i in range(t.num_rows) if t.column("target_stream")[i].as_py() == sid
                and int(fc.ns_column(t, "asof")[i]) == asof]
        assert len(rows) == 3
        for i in rows:
            q = [(1, 1), (1, 3), (0, 1)].index((t.column("d")[i].as_py(), t.column("h")[i].as_py()))
            np.testing.assert_allclose(t.column("weights")[i].as_py(), cm.weights[q], rtol=1e-5)
            np.testing.assert_allclose(t.column("loc")[i].as_py(), cm.loc[q] * eff[q], rtol=1e-5,
                                       atol=1e-5 * float(np.max(cm.scale[q] * eff[q])))
            np.testing.assert_allclose(t.column("scale")[i].as_py(), cm.scale[q] * eff[q], rtol=1e-5)
    assert worst_mult > 0.05                              # the multiplier really moved the scale (not a vacuous test)


def test_scorer_reproduces_the_trainer_selection_metric_for_yang_zhang_models_and_conformal_rows(dworld, d_trained, tmp_path):
    """Independent code paths: the trainer's selection pass (the volatility standardiser vol_ref, scale_mult folded into the
    mixture) against records + score.py (own vol, labels), for the sigma_scale rows and the numerically integrated conformal rows."""
    from rmf.config import iso_to_ns

    d, _ = dworld
    cfg, out, rep, _ = d_trained
    sel_s, sel_e = SPLIT["validation_start"], SPLIT["validation_end"]
    fold = score.FoldSpec("SEL", PANEL, None, None, None, iso_to_ns(sel_s), iso_to_ns(sel_e))
    truth = score.build_truth(d, cfg, max_available_ns=iso_to_ns(sel_e))
    for method, tol in (("sigma_scale", 2e-4), ("conformal_quantile", 2e-3)):
        _write(out / "model.rmf", d, tmp_path, method, start=sel_s, end=sel_e, calibration_method=method, fold="SEL")
        rs = score.read_record_file(tmp_path / f"{method}.parquet")
        assert (rs.recal_g is not None) == (method == "conformal_quantile")
        codec = score.KeyCodec().fit([rs])
        sc = score.score_recordset(rs, truth, codec, {"SEL": fold})
        for key, v in rep["calibration_comparison"]["methods"][method]["per_dh_calibrated"].items():
            dd, hh = (int(x) for x in key.split(","))
            m = (sc.d == dd) & (sc.h == hh)
            assert float(np.mean(sc.m["scrps"][m])) == pytest.approx(v, rel=tol), (method, key)
            assert int(m.sum()) == rep["selection"]["counts"][key]


def test_conformal_records_carry_the_map_and_the_scorer_derives_every_metric_from_g_of_f(dworld, d_trained, tmp_path):
    d, _ = dworld
    cfg, out, rep, _ = d_trained
    a = art.load_artifact(out / "model.rmf")
    conf = copy.deepcopy(a.calibration["alternatives"]["conformal_quantile"])
    u = np.linspace(0, 1, conf["conformal"]["n_knots"])
    g_test = 0.7 * u ** 2 + 0.3 * u                                             # a known strictly increasing map
    for kn in conf["knots"]:
        kn["pit_g"] = g_test.tolist()
    prim = copy.deepcopy(a.calibration)
    prim["alternatives"]["conformal_quantile"] = conf
    p3 = _with_calibration(out / "model.rmf", tmp_path / "conf.rmf", prim)
    _write(p3, d, tmp_path, "sig", calibration_method="sigma_scale")
    _write(p3, d, tmp_path, "con", calibration_method="conformal_quantile", system="D-rel-conf")
    ts, tc = pq.read_table(tmp_path / "sig.parquet"), pq.read_table(tmp_path / "con.parquet")
    assert tc.schema.names == ev.RECORD_SCHEMA_RECAL.names and ts.schema.names == ev.RECORD_SCHEMA.names
    assert json.loads(tc.schema.metadata[b"rmf_recal"]) == {"n_grid": conf["conformal"]["integration_points"],
                                                              "n_sigmas": conf["conformal"]["integration_sigmas"]}
    # same weights, same mixture; only the PIT map is added
    for c in ("weights", "loc", "scale", "asof", "target_stream", "d", "h"):
        assert ts.column(c).to_pylist() == tc.column(c).to_pylist(), c
    assert tc.column("calibration_version")[0].as_py() != ts.column("calibration_version")[0].as_py()
    np.testing.assert_allclose(np.array(tc.column("recal_g").to_pylist()), np.tile(g_test, (tc.num_rows, 1)), rtol=1e-12)
    np.testing.assert_allclose(np.array(tc.column("recal_u").to_pylist()), np.tile(u, (tc.num_rows, 1)), rtol=1e-12)
    # scorer: reads the map, metrics = those of the recalibrated distribution
    rs = score.read_record_file(tmp_path / "con.parquet")
    rs0 = score.read_record_file(tmp_path / "sig.parquet")
    assert rs0.recal_g is None and rs.recal_u is not None and rs.recal_g.shape == (rs.n, 41)
    rng = np.random.default_rng(0)
    y = rng.standard_normal(rs.n) * 0.02
    m = score.mixture_metrics(rs.weights, rs.loc, rs.scale, y, recal=(rs.recal_u, rs.recal_g, rs.recal_grid))
    m0 = score.mixture_metrics(rs.weights, rs.loc, rs.scale, y)
    F0 = m0["pit"]
    np.testing.assert_allclose(m["pit"], np.interp(F0, u, g_test), rtol=1e-12)
    np.testing.assert_allclose(m["p_up"], 1.0 - np.interp(D.gmm_cdf_np(np.log(np.maximum(rs.weights, 1e-300)), rs.loc, rs.scale,
                                                                       np.zeros(rs.n)), u, g_test), rtol=1e-9, atol=1e-12)
    assert np.isfinite(m["crps"]).all() and np.isfinite(m["nll"]).all() and np.isfinite(m["mean"]).all()
    assert not np.allclose(m["crps"], m0["crps"], rtol=1e-3) and not np.allclose(m["mean"], m0["mean"], rtol=1e-3)
    # identity map == the plain mixture (exactly); a map within 1e-6 of it (grid path) agrees to the integration error
    ident = np.tile(u, (rs.n, 1))
    mi = score.mixture_metrics(rs.weights, rs.loc, rs.scale, y, recal=(rs.recal_u, ident, rs.recal_grid))
    for key in ("crps", "nll", "pit", "p_up", "mean"):
        assert np.array_equal(mi[key], m0[key]), key
    near = np.tile(u + 1e-6 * u * (1 - u), (rs.n, 1))
    mn = score.mixture_metrics(rs.weights, rs.loc, rs.scale, y, recal=(rs.recal_u, near, rs.recal_grid))
    np.testing.assert_allclose(mn["crps"], m0["crps"], rtol=1.5e-3)
    np.testing.assert_allclose(mn["nll"], m0["nll"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(mn["mean"], m0["mean"], rtol=1e-5, atol=1e-9)
    # a broken record file is refused, not scored as a plain mixture
    t_bad = tc.replace_schema_metadata(None)
    pq.write_table(t_bad, tmp_path / "nometa.parquet")
    with pytest.raises(score.RecordError):
        score.read_record_file(tmp_path / "nometa.parquet")


def test_conformal_records_are_refused_for_ensembles_missing_calibrations_and_family_a(dworld, d_trained, tmp_path):
    d, _ = dworld
    cfg, out, rep, root = d_trained
    trainer.train(d_cfg(d, epochs=1, train__seed=23), tmp_path / "rel23", device="cpu", weights=WEIGHTS)
    with pytest.raises(ev.EvaluationError):
        ev.write_records([out / "model.rmf", tmp_path / "rel23" / "model.rmf"], d, None, start=SPLIT["test_start"], end=SPLIT["test_end"],
                         dh=None, out_parquet=tmp_path / "ens.parquet", system="D-rel-conf", variant="ens", seed=-1, fold="T1",
                         panel=PANEL, device="cpu", calibration_method="conformal_quantile")
    # an ensemble of ordinary (sigma_scale) members still works and is the union of the calibrated members
    ev.write_records([out / "model.rmf", tmp_path / "rel23" / "model.rmf"], d, None, start=SPLIT["test_start"], end=SPLIT["test_end"],
                     dh=None, out_parquet=tmp_path / "ens_ok.parquet", system="D-rel", variant="ens", seed=-1, fold="T1",
                     panel=PANEL, device="cpu")
    assert len(pq.read_table(tmp_path / "ens_ok.parquet").column("weights")[0].as_py()) == 6
    # a B artifact carries no conformal calibration: refused, never silently scored as sigma_scale
    bcfg = make_cfg(d, family="B", mode="self", epochs=1)
    trainer.train(bcfg, tmp_path / "b", device="cpu", weights=WEIGHTS)
    with pytest.raises(cal.CalibrationError):
        _write(tmp_path / "b" / "model.rmf", d, tmp_path, "b_conf", calibration_method="conformal_quantile")
    # a B artifact trained by the earlier code (no sigma_term_clip / feature fields) still loads and gives scale_mult 1
    a = art.load_artifact(tmp_path / "b" / "model.rmf")
    old_net = {k: v for k, v in a.configs["net"].items() if k != "sigma_term_clip"}
    old_feat = {k: v for k, v in a.configs["feature"].items() if k not in ("vol_estimator", "k_yz", "extra_scale_features")}
    cfgs = {**a.configs, "net": old_net, "feature": old_feat}
    art.save_artifact(tmp_path / "old.rmf", kind=a.kind, tensors=a.tensors, configs=cfgs, scope=a.scope, calibration=a.calibration)
    _write(tmp_path / "old.rmf", d, tmp_path, "old", system="B-self")
    new = pq.read_table(tmp_path / "old.parquet")
    _write(tmp_path / "b" / "model.rmf", d, tmp_path, "new", system="B-self")
    assert new.column("loc").to_pylist() == pq.read_table(tmp_path / "new.parquet").column("loc").to_pylist()


def test_d_resume_is_bit_equal_on_cpu(dworld, tmp_path):
    d, _ = dworld
    cfg = d_cfg(d, epochs=2)
    full = trainer.train(copy.deepcopy(cfg), tmp_path / "full", device="cpu", weights=WEIGHTS)
    part = trainer.train(copy.deepcopy(cfg), tmp_path / "part", device="cpu", weights=WEIGHTS, hooks={"stop_after_epoch": 1})
    assert part["interrupted"]
    trainer.train(copy.deepcopy(cfg), tmp_path / "part", device="cpu", weights=WEIGHTS, resume=True)
    a, b = art.load_artifact(tmp_path / "full" / "model.rmf"), art.load_artifact(tmp_path / "part" / "model.rmf")
    assert a.model_id == b.model_id and set(a.tensors) == set(b.tensors)
    assert all(np.array_equal(a.tensors[k], b.tensors[k]) for k in a.tensors)
    assert a.calibration == b.calibration


# =====================================================================================================
# grid.py: D cells and the conformal comparison
# =====================================================================================================
@pytest.fixture(scope="module")
def d_grid(tmp_path_factory):
    d, store = build_store(tmp_path_factory, name="dgrid", n_streams=4, n_bars=360, seed=3)
    root = Path(tmp_path_factory.mktemp("dgridroot"))
    folds = root / "folds.json"
    folds.write_text(json.dumps({"panel": "P-TEST", "folds": {
        "F1": {"train_start": "2015-01-01T00:00:00+00:00", "selection_start": "2015-08-01T00:00:00+00:00",
               "selection_end": "2015-10-01T00:00:00+00:00", "evaluation_start": "2015-10-01T00:00:00+00:00",
               "evaluation_end": "2015-12-10T00:00:00+00:00"}}}))
    weights = root / "protocol_weights.json"
    weights.write_text(json.dumps({"version": "protocol_weights_v1", "cells": {"P-TEST": {"1,1": 1.0, "1,3": 1.0}}}))
    fo = score.load_folds(folds)
    summary = grid.run_grid(store_dir=d, panel_name="P-TEST", bar_seconds=86400.0, universe=None, folds=fo, fold_names=["F1"],
                            seeds=(11, 23), systems=("D-self", "D-rel", "D-placebo"), out_dir=root / "runs",
                            results_dir=root / "results", device="cpu", overrides=_tiny_overrides(),
                            extra_sets=["calibration.conformal_min_rows=20", "calibration.conformal_blocks=4"],
                            skip_existing=False, trials_path=root / "trials.jsonl", weights=str(weights),
                            seal="2015-12-10T00:00:00+00:00", panel_tag="tiny", baselines=False, d_conformal_compare=True)
    return d, folds, weights, root, summary


def test_grid_defaults_keep_the_bc_matrix_and_family_d_is_requested_explicitly():
    assert grid.DEFAULT_SYSTEMS == ("B-self", "B-rel", "B-placebo", "C-self", "C-rel", "C-placebo")
    assert {"D-self": ("D", "self"), "D-rel": ("D", "relational"), "D-placebo": ("D", "placebo")}.items() <= grid.SYSTEMS.items()
    assert grid.FAMILY_OVERRIDES["D"] == {"feature.vol_estimator": "yang_zhang", "feature.extra_scale_features": True}
    with pytest.raises(grid.GridRefusal):
        grid.run_grid(store_dir="x", panel_name="P", bar_seconds=86400.0, universe=None, folds={}, fold_names=[], systems=("D-self",),
                      out_dir="o", results_dir="r", device="cpu", d_conformal_compare=True)


def test_grid_d_cells_write_records_and_the_conformal_comparison(d_grid):
    d, folds_path, weights_path, root, summary = d_grid
    assert summary["failures"] == [], summary["failures"]
    cells = {(c["system"], c["seed"]): c for c in summary["cells"]}
    assert set(cells) == {(s, sd) for s in ("D-self", "D-rel", "D-placebo", "D-rel-conf") for sd in (11, 23)}
    rec = {p.name for p in (root / "results" / "records").glob("*.parquet")}
    for s in ("D-self", "D-rel", "D-placebo"):
        for v in ("s11", "s23", "ens"):
            assert f"tiny__F1__{s}__{v}.parquet" in rec
    assert "tiny__F1__D-rel-conf__s11.parquet" in rec and "tiny__F1__D-rel-conf__s23.parquet" in rec
    assert "tiny__F1__D-rel-conf__ens.parquet" not in rec                      # a conformal ensemble is not a single g o F
    # D cells: the family overrides reached the training config; the comparison only for D-rel
    cj = json.loads((root / "runs" / "tiny" / "F1" / "D-rel" / "s11" / "config.json").read_text())
    assert cj["feature"]["vol_estimator"] == "yang_zhang" and cj["feature"]["extra_scale_features"] is True
    assert cj["net"]["family"] == "D" and cj["calibration"]["candidates"] == ["sigma_scale", "conformal_quantile"]
    cs = json.loads((root / "runs" / "tiny" / "F1" / "D-self" / "s11" / "config.json").read_text())
    assert cs["calibration"]["candidates"] == [] and cs["feature"]["vol_estimator"] == "yang_zhang"
    tj = json.loads((root / "runs" / "tiny" / "F1" / "D-rel" / "s11" / "training.json").read_text())
    assert set(tj["calibration_comparison"]["methods"]) == {"sigma_scale", "conformal_quantile"}
    cc = cells[("D-rel-conf", 11)]
    assert cc["sel_cal"] == pytest.approx(tj["calibration_comparison"]["methods"]["conformal_quantile"]["calibrated_score"])
    assert cc["sel_cal_sigma_scale"] == pytest.approx(tj["calibration_comparison"]["methods"]["sigma_scale"]["calibrated_score"])
    assert cc["model_id"] == cells[("D-rel", 11)]["model_id"]                  # the same weights
    assert cells[("D-self", 11)]["n_params"] == cells[("D-rel", 11)]["n_params"] == cells[("D-placebo", 11)]["n_params"]
    # D-rel records use sigma_scale (the comparison arm), D-rel-conf the conformal calibration of the same artifact
    s_t = pq.read_table(root / "results" / "records" / "tiny__F1__D-rel__s11.parquet")
    c_t = pq.read_table(root / "results" / "records" / "tiny__F1__D-rel-conf__s11.parquet")
    assert "recal_g" not in s_t.schema.names and "recal_g" in c_t.schema.names
    assert s_t.column("loc").to_pylist() == c_t.column("loc").to_pylist()
    for p in (root / "results" / "records").glob("*.parquet"):
        score.check_windows(score.read_record_file(p), score.load_folds(folds_path))
    # the whole chain is scoreable: family D appears in the decision table, D-rel vs D-rel-conf as an extra pair
    out = root / "score_out"
    score.main(["score", "--store", str(d), "--records", str(root / "results" / "records"), "--folds", str(folds_path),
                "--weights", str(weights_path), "--out", str(out), "--label-slack", "0", "--resamples", "100",
                "--block-seconds", str(10 * 86400), "--pair", "D-rel:D-rel-conf"])
    import pandas as pd

    dec = pd.read_csv(out / "decision.csv")
    row = dec[(dec["family"] == "D") & (dec["variant"] == "ens")].iloc[0]
    for c in ("L_self", "L_rel", "L_placebo", "delta_self", "delta_placebo", "S"):
        assert np.isfinite(row[c]), c
    pr = pd.read_csv(out / "paired.csv")
    assert {"D:self-rel", "D:placebo-rel"} <= set(pr["pair"]) and "X:D-rel-D-rel-conf" in set(pr["pair"])
    ml = pd.read_csv(out / "metrics_long.csv")
    assert {"D-rel", "D-rel-conf", "D-self", "D-placebo"} <= set(ml["system"])
