"""LATVORA L17 / L18: the term-structure basis, the scale branch's explicit horizon-aware skip
(``net.scale_skip``), the query basis (``net.query_basis``) and the training-horizon sampling (``data.horizon_sampling``).
Synthetic panels only; CPU; tiny nets.

Contract under test: the three keys are off by default and then nothing changes (config hash, serialised configs, state-dict
names and shapes, the random stream of ``sample_queries``, training); switched on, ``scale_skip`` starts exactly at the model
without it, reads nothing but the target's last visible bar and has a horizon profile given by the basis; ``query_basis``
keeps the initial mixture and removes every read of the Fourier features; ``grid_mix`` gives the stated share of the training
queries to the evaluation grid and never leaves the training range.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from rmf import artifact as art
from rmf import config as C
from rmf import trainer
from rmf.api import Query, predict
from rmf.config import ConfigError, load_config
from rmf.features import FEATURE_NAMES_ALL
from rmf.models import fourier as FM
from rmf.models.cross_channel import N_SCALE_FEATS
from rmf.models.fourier import (QUERY_FEATURE_DIM, TERMSTRUCT_DIM, TERMSTRUCT_HALFLIVES, TERMSTRUCT_NAMES, query_basis,
                                query_basis_dim, query_features, termstruct_basis)
from rmf.models.net import Net, NetConfig, batch_need
from rmf.models.scale_branch import ScaleBranch, last_bar_features, skip_feature_names
from rmf.sampler import BATCH_KEYS, FRESH_KEYS, DataConfig, eval_queries, sample_queries
from rmf.synthetic import make_async_bars
from rmf.trainer import batch_to_torch
from rmf.update import UpdateError, incremental_update
from test_latvora_v2 import PILOT_V2, DAY, WEIGHTS, _batch, _items, _net_cfg, _train_cfg, async_world, v2_store  # noqa: F401  (fixtures)
from test_update import SPANS as UPD_SPANS
from test_update import WEIGHTS as UPD_WEIGHTS
from test_update import PILOT_V2 as UPD_PILOT
from test_update import _cfg as _upd_cfg
from test_update import _store as _upd_store

OUT_KEYS = ("logits", "mu", "sigma", "scale_mult")
ASOF = "2015-11-20T00:00:00+00:00"
GRID = [(0.0, 1.0), (0.0, 2.0), (0.0, 5.0), (0.0, 21.0), (1.0, 1.0), (1.0, 2.0), (1.0, 5.0), (1.0, 21.0)]


def _tb(world, queries=None, n=24):
    """Torch batch of the async fixture; ``queries`` (a list of (d, h)) replaces the batch's three queries for every row."""
    tb = batch_to_torch(_batch(world, _items(world, n=n)), torch.device("cpu"))
    if queries is not None:
        q = torch.tensor(queries, dtype=tb["queries"].dtype)
        tb["queries"] = q.unsqueeze(0).expand(tb["tgt_x"].shape[0], *q.shape).clone()
    return tb


def _net(world, seed=0, **kw) -> Net:
    torch.manual_seed(seed)
    return Net(_net_cfg(world, **kw), lookback=world.dcfg.lookback).eval()


def _g(b: float, d: float, h: float) -> float:
    """Independent float64 reference of one decaying member (plain python)."""
    rho = 2.0 ** (-1.0 / b)
    return rho ** d * (1.0 - rho ** h) / (h * (1.0 - rho))


# ===================================================================================================== the basis
def test_termstruct_basis_has_the_documented_members_and_exact_values():
    assert TERMSTRUCT_HALFLIVES == (2.0, 8.0, 32.0) and TERMSTRUCT_DIM == len(TERMSTRUCT_NAMES) == 5
    assert TERMSTRUCT_NAMES == ("one", "decay_avg_hl2", "decay_avg_hl8", "decay_avg_hl32", "inv_sqrt_h")
    pts = [(0, 1), (1, 1), (0, 2), (0, 5), (1, 5), (0, 21), (1, 21), (3, 64), (0.5, 2.5)]
    q64 = torch.tensor(pts, dtype=torch.float64).reshape(3, 3, 2)
    got = termstruct_basis(q64)
    assert got.shape == (3, 3, 5) and got.dtype == torch.float64
    want = np.array([[1.0] + [_g(b, d, h) for b in TERMSTRUCT_HALFLIVES] + [h ** -0.5] for d, h in pts]).reshape(3, 3, 5)
    np.testing.assert_allclose(got.numpy(), want, rtol=0, atol=1e-13)                    # the closed form, float64
    got32 = termstruct_basis(q64.float())
    assert got32.dtype == torch.float32
    np.testing.assert_allclose(got32.numpy(), want, rtol=0, atol=2e-6)                   # and in the model's dtype
    # every member is exactly 1 at (d, h) = (0, 1)
    assert torch.equal(termstruct_basis(torch.tensor([[[0.0, 1.0]]], dtype=torch.float64)), torch.ones(1, 1, 5, dtype=torch.float64))
    assert torch.allclose(termstruct_basis(torch.tensor([[[0.0, 1.0]]])), torch.ones(1, 1, 5), atol=1e-6, rtol=0)
    # hand values of the half-life-2 member: one bar later it is rho = 2 ** -0.5; over two bars it is the mean of (1, rho)
    hl2 = termstruct_basis(torch.tensor([[[1.0, 1.0], [0.0, 2.0]]], dtype=torch.float64))[0, :, 1]
    assert float(hl2[0]) == pytest.approx(2.0 ** -0.5, abs=1e-14) and float(hl2[1]) == pytest.approx((1 + 2.0 ** -0.5) / 2, abs=1e-14)
    # the meaning: the mean over the label's bars k+d+1 .. k+d+h of a deviation that is 1 at bar k+1 and halves every b bars
    for b in TERMSTRUCT_HALFLIVES:
        rho = 2.0 ** (-1.0 / b)
        for d, h in ((0, 1), (0, 7), (2, 5), (1, 21)):
            brute = float(np.mean([rho ** (j - 1) for j in range(d + 1, d + h + 1)]))
            assert _g(b, d, h) == pytest.approx(brute, abs=1e-14)


def test_termstruct_basis_is_bounded_monotone_and_smooth():
    d = torch.arange(0, 6, dtype=torch.float64)
    h = torch.arange(1, 257, dtype=torch.float64)
    q = torch.stack(torch.meshgrid(d, h, indexing="ij"), dim=-1)                          # [6, 256, 2] = (d, h)
    psi = termstruct_basis(q)
    assert bool(torch.isfinite(psi).all()) and float(psi.min()) > 0.0 and float(psi.max()) <= 1.0
    assert torch.equal(psi[..., 0], torch.ones_like(psi[..., 0]))                         # the constant
    for m in (1, 2, 3):                                                                   # decaying members
        assert bool((psi[:, 1:, m] < psi[:, :-1, m]).all())                               # strictly decreasing in h
        assert bool((psi[1:, :, m] < psi[:-1, :, m]).all())                               # strictly decreasing in d
    assert bool((psi[:, 1:, 4] < psi[:, :-1, 4]).all())                                   # h ** -0.5 decreases in h ...
    assert torch.equal(psi[0, :, 4], psi[5, :, 4])                                        # ... and does not depend on d
    # a longer half-life decays more slowly, in the horizon and in the delay
    assert bool((psi[:, 1:, 1] < psi[:, 1:, 2]).all()) and bool((psi[:, 1:, 2] < psi[:, 1:, 3]).all())
    # smooth: non-integer queries interpolate, tiny / negative inputs are clamped (h at 1e-3, d at 0) and stay finite
    mid = termstruct_basis(torch.tensor([[[0.0, 1.0], [0.0, 1.5], [0.0, 2.0]]], dtype=torch.float64))[0]
    assert bool((mid[1, 1:] < mid[0, 1:]).all()) and bool((mid[2, 1:] < mid[1, 1:]).all())
    edge = termstruct_basis(torch.tensor([[[-3.0, 0.0], [0.0, 1e-3]]], dtype=torch.float32))[0]
    assert bool(torch.isfinite(edge).all()) and torch.equal(edge[0], edge[1])
    # the selector
    q3 = torch.tensor([[[0.0, 1.0], [1.0, 5.0]]])
    assert torch.equal(query_basis(q3, "termstruct"), termstruct_basis(q3)) and query_basis_dim("termstruct") == 5
    assert torch.equal(query_basis(q3, "fourier"), query_features(q3)) and query_basis_dim("fourier") == QUERY_FEATURE_DIM == 18
    with pytest.raises(ValueError):
        query_basis(q3, "spline")
    with pytest.raises(ValueError):
        query_basis_dim("spline")


def test_the_delay_independent_member_earns_its_place():
    """The measurement quoted in ``termstruct_basis``: on the pilot grid (d in {0, 1},
    h = 1..21) smooth horizon profiles that do not depend on the delay are badly spanned by (1, g_2, g_8, g_32) alone
    (every g_b shrinks with the delay) and well with ``h ** -0.5`` added."""
    dd, hh = np.meshgrid([0.0, 1.0], np.arange(1.0, 22.0), indexing="ij")
    q = torch.tensor(np.stack([dd.ravel(), hh.ravel()], axis=-1), dtype=torch.float64)
    psi = termstruct_basis(q).numpy()
    h = hh.ravel()

    def rel_resid(a, t):
        coef, *_ = np.linalg.lstsq(a, t, rcond=None)
        return float(np.sqrt(np.mean((a @ coef - t) ** 2)) / np.std(t))

    for t in (np.log(h), h ** 0.1, h ** -0.1, 1.0 / h):
        assert rel_resid(psi[:, :4], t) > 0.25
        assert rel_resid(psi, t) < 0.085
    # profiles of the family itself (other half-lives, with their delay decay) are spanned either way
    for b in (4.0, 16.0):
        t = np.array([_g(b, d_, h_) for d_, h_ in zip(dd.ravel(), h)])
        assert rel_resid(psi[:, :4], t) < 0.01 and rel_resid(psi, t) < 0.01


# ===================================================================================================== config / neutrality
def test_new_keys_are_default_off_hash_neutral_and_not_serialised():
    cfg = load_config(overrides=["label.span_slack_seconds=0"])
    assert cfg["net"]["scale_skip"] == "none" and cfg["net"]["query_basis"] == "fourier"
    assert cfg["data"]["horizon_sampling"] == "loguniform"
    stripped = copy.deepcopy(cfg)
    for path in ("net.scale_skip", "net.query_basis", "data.horizon_sampling"):
        C._del_path(stripped, path)
    assert C.config_hash(cfg) == C.config_hash(stripped)
    base = ["label.span_slack_seconds=0", "net.family=D"]
    h0 = C.config_hash(load_config(overrides=base))
    for on in ("net.scale_skip=termstruct", "net.query_basis=termstruct", "data.horizon_sampling=grid_mix"):
        assert C.config_hash(load_config(overrides=base + [on])) != h0
    ncfg = NetConfig(family="D", cat_vocab_sizes=(2,) * 5)
    assert ncfg.scale_skip == "none" and ncfg.query_basis == "fourier"
    assert not ({"scale_skip", "query_basis"} & set(ncfg.to_dict()))
    d2 = ncfg.replace(scale_skip="termstruct", query_basis="termstruct").to_dict()
    assert d2["scale_skip"] == "termstruct" and d2["query_basis"] == "termstruct"
    back = NetConfig.from_dict(d2)
    assert back.scale_skip == "termstruct" and back.query_basis == "termstruct"
    # DataConfig: the default keeps earlier artifacts loadable (their data config has no such key)
    dc = DataConfig.from_config(cfg)
    old = {k: v for k, v in asdict(dc).items() if k != "horizon_sampling"}
    assert DataConfig(**old).horizon_sampling == "loguniform" and DataConfig(**old) == dc
    exp = copy.deepcopy(cfg)
    del exp["data"]["horizon_sampling"]
    assert DataConfig.from_config(exp) == dc


@pytest.mark.parametrize("bad", ["net.scale_skip=har", "net.scale_skip=true", "net.query_basis=spline",
                                 "net.query_basis=termstructure", "data.horizon_sampling=grid", "data.horizon_sampling=uniform"])
def test_unknown_enum_values_are_rejected(bad):
    with pytest.raises(ConfigError):
        load_config(overrides=["label.span_slack_seconds=0", "net.family=D", bad])


def test_invalid_combinations_are_rejected():
    with pytest.raises(ConfigError):                                   # the skip is a path of the family-D scale branch
        load_config(overrides=["label.span_slack_seconds=0", "net.family=B", "net.scale_skip=termstruct"])
    with pytest.raises(ValueError):
        NetConfig(family="B", scale_skip="termstruct", cat_vocab_sizes=(2,) * 5).validate()
    for kw in ({"scale_skip": "har"}, {"query_basis": "spline"}):
        with pytest.raises(ValueError):
            NetConfig(family="D", cat_vocab_sizes=(2,) * 5, **kw).validate()
    # grid_mix needs every evaluation cell inside the training range (delays x [horizon_min, horizon_max])
    for extra in ("data.horizon_max=5", "data.delays=[1]", "data.horizon_min=2"):
        with pytest.raises(ConfigError):
            load_config(overrides=["label.span_slack_seconds=0", "data.horizon_sampling=grid_mix", extra])
        load_config(overrides=["label.span_slack_seconds=0", extra])                 # fine with the default sampling
    dc = DataConfig.from_config(load_config(overrides=["label.span_slack_seconds=0"]))
    with pytest.raises(ValueError):
        replace(dc, horizon_sampling="grid")
    with pytest.raises(ValueError):
        replace(dc, horizon_sampling="grid_mix", horizon_max=5)
    with pytest.raises(ValueError):
        replace(dc, horizon_sampling="grid_mix", delays=(0,))


def test_default_networks_keep_their_state_dict_and_the_elements_change_only_what_they_say(async_world):
    w = async_world
    kw = dict(cross_channel=True, scale_pool_stats=("mean", "p90"), scale_har_skip=True)
    base = _net(w, **kw)
    sd = {k: tuple(v.shape) for k, v in base.state_dict().items()}
    d, nq, f = 16, 5, w.prepared.n_features
    assert f == 12 and not any("skip_w" in k for k in sd)
    assert sd["head.fc1.weight"] == (d, d + 18 + nq)
    assert sd["scale_branch.mlp.0.weight"] == (32, 3 + nq + 18 + 2 + 1 + N_SCALE_FEATS)
    assert sd["cross.loc.weight"][1] == 18 + nq
    # explicit defaults are the same network
    same = _net(w, scale_skip="none", query_basis="fourier", **kw)
    assert {k: tuple(v.shape) for k, v in same.state_dict().items()} == sd
    assert all(torch.equal(v, same.state_dict()[k]) for k, v in base.state_dict().items())
    # L17: one new tensor, nothing else moves (no random number is consumed by a zero block)
    sk = _net(w, scale_skip="termstruct", **kw)
    sd_sk = {k: tuple(v.shape) for k, v in sk.state_dict().items()}
    assert set(sd_sk) == set(sd) | {"scale_branch.skip_w"} and sd_sk["scale_branch.skip_w"] == (f + 3, TERMSTRUCT_DIM)
    assert all(sd_sk[k] == v for k, v in sd.items())
    assert all(torch.equal(v, sk.state_dict()[k]) for k, v in base.state_dict().items())
    assert not bool(sk.state_dict()["scale_branch.skip_w"].any())
    assert sk.n_params() == base.n_params() + (f + 3) * TERMSTRUCT_DIM == base.n_params() + 75
    # L18: the same names, three input widths shrink by 18 - 5 columns
    tsn = _net(w, query_basis="termstruct", **kw)
    sd_ts = {k: tuple(v.shape) for k, v in tsn.state_dict().items()}
    assert set(sd_ts) == set(sd)
    changed = {k for k in sd if sd[k] != sd_ts[k]}
    assert changed == {"head.fc1.weight", "scale_branch.mlp.0.weight", "cross.loc.weight"}
    for k in changed:
        assert sd_ts[k] == (sd[k][0], sd[k][1] - 13)
    assert tsn.n_params() == base.n_params() - 13 * (d + 32 + sd["cross.loc.weight"][0])
    # no batch key is added and the reduced-batch rule is the same
    for mode in ("relational", "self", "pooled", "placebo"):
        on = _net_cfg(w, mode=mode, scale_skip="termstruct", query_basis="termstruct", **kw)
        assert batch_need(on) == batch_need(_net_cfg(w, mode=mode, **kw))
    assert set(_batch(w, _items(w))) == set(BATCH_KEYS) | set(FRESH_KEYS)


# ===================================================================================================== L17 scale skip
def test_last_bar_features_columns_by_name_and_masking():
    g = torch.Generator().manual_seed(0)
    for f in (9, 12):
        names = skip_feature_names(f)
        assert names == ("one",) + tuple(FEATURE_NAMES_ALL[:f]) + ("abs_ret", "neg_ret") and len(names) == f + 3
        assert names[1] == "ret" and names[2] == "range"
        x = torch.randn(6, 7, f, generator=g)
        mask = torch.ones(6, 7, dtype=torch.bool)
        mask[4, -1] = False
        mask[1, :-1] = False
        got = last_bar_features(x, mask)
        assert got.shape == (6, f + 3) and got.dtype == x.dtype
        assert torch.equal(got[:, 0], torch.ones(6))                                      # intercept, also for a masked bar
        keep = [0, 1, 2, 3, 5]
        assert torch.equal(got[keep, 1:f + 1], x[keep, -1, :])                            # the last bar's features as they are
        assert torch.equal(got[keep, f + 1], x[keep, -1, 0].abs())                        # |ret|
        assert torch.equal(got[keep, f + 2], torch.clamp(-x[keep, -1, 0], min=0.0))       # negative part of ret
        assert bool((x[4, -1].abs() > 0).all()) and torch.equal(got[4, 1:], torch.zeros(f + 2))   # masked last bar
        # nothing but the last bar is read
        x2, m2 = x.clone(), mask.clone()
        x2[:, :-1] = torch.randn(6, 6, f, generator=g) * 5
        m2[:, :-1] = ~mask[:, :-1]
        assert torch.equal(last_bar_features(x2, m2), got)


def test_scale_skip_starts_exactly_at_the_network_without_it(async_world):
    w = async_world
    tb = _tb(w, GRID)
    for kw in (dict(mode="self"), dict(mode="relational", cross_channel=True, scale_pool_stats=("mean", "p90", "max"),
                                       scale_har_skip=True, loc_mode="structured", head_scale="unit"),
               dict(mode="relational", cross_channel=True, context_fusion=False, query_basis="termstruct")):
        base, sk = _net(w, **kw), _net(w, scale_skip="termstruct", **kw)
        assert "scale_skip" not in _net_cfg(w, **kw).to_dict() and sk.cfg.to_dict()["scale_skip"] == "termstruct"
        with torch.no_grad():
            a, b = base(tb), sk(tb)
        for key in OUT_KEYS:                                 # W == 0: the same seed gives the same network, bit for bit
            assert torch.equal(a[key], b[key]), (kw, key)
        assert torch.equal(b["scale_mult"], torch.ones_like(b["scale_mult"]))               # still the sqrt(h) law


def test_scale_skip_has_the_horizon_profile_of_the_basis_and_respects_the_clamp(async_world):
    w = async_world
    tb = _tb(w, GRID)
    net = _net(w, mode="self", scale_skip="termstruct")
    sb = net.scale_branch
    names = sb.skip_names
    assert names == skip_feature_names(12) and sb.skip_w.shape == (15, 5)
    x = last_bar_features(tb["tgt_x"], tb["tgt_mask"])
    psi = termstruct_basis(tb["queries"])
    j = names.index("abs_ret")
    assert float(x[:, j].min()) >= 0.0 and float(x[:, j].max()) > 0.1
    for m in range(TERMSTRUCT_DIM):                          # one coefficient at a time: f = x_j * c * psi_m(d, h)
        with torch.no_grad():
            sb.skip_w.zero_()
            sb.skip_w[j, m] = 0.05
            f = torch.log(net(tb)["scale_mult"])
        assert torch.allclose(f, 0.05 * x[:, j:j + 1] * psi[:, :, m], atol=1e-6, rtol=0), TERMSTRUCT_NAMES[m]
    # the half-life-2 member: the last absolute return moves the 1-bar scale ~6x more than the 21-bar scale, and a delay
    # of one bar costs the factor 2 ** -0.5
    with torch.no_grad():
        sb.skip_w.zero_()
        sb.skip_w[j, 1] = 0.05
        f = torch.log(net(tb)["scale_mult"])
    row = int(torch.argmax(x[:, j]))
    assert float(f[row, 0] / f[row, 3]) == pytest.approx(1.0 / _g(2.0, 0, 21), rel=1e-4) and float(f[row, 0] / f[row, 3]) > 6.0
    assert float(f[row, 4] / f[row, 0]) == pytest.approx(2.0 ** -0.5, rel=1e-4)
    # the intercept row is an unconditional (d, h) profile: the same for every sample
    g = torch.Generator().manual_seed(4)
    w0 = 0.1 * torch.randn(TERMSTRUCT_DIM, generator=g)
    with torch.no_grad():
        sb.skip_w.zero_()
        sb.skip_w[0] = w0
        f = torch.log(net(tb)["scale_mult"])
    assert torch.allclose(f, (psi * w0).sum(-1), atol=1e-6, rtol=0) and torch.allclose(f, f[:1].expand_as(f), atol=1e-7, rtol=0)
    # a full random block is the einsum of the definition; the skip sits before the clamp
    wr = 0.01 * torch.randn(sb.skip_w.shape, generator=g)
    with torch.no_grad():
        sb.skip_w.copy_(wr)
        o = net(tb)
        want = torch.einsum("bj,jm,bqm->bq", x, wr, psi)
        assert float(want.abs().max()) < net.cfg.sigma_term_clip
        assert torch.allclose(torch.log(o["scale_mult"]), want, atol=1e-6, rtol=0)
        assert torch.allclose(sb.skip_term(tb["queries"], x), want, atol=1e-6, rtol=0)
        assert float(o["scale_mult"].std(dim=1).min()) > 0                              # it differs between the queries of a row
        sb.skip_w.mul_(500.0)
        big = torch.log(net(tb)["scale_mult"])
    clip = net.cfg.sigma_term_clip
    assert float(big.abs().max()) <= clip + 1e-6 and bool((big.abs() > clip - 1e-6).any())
    # with the L2 skip on as well: the two are independent additive paths
    both = _net(w, mode="self", scale_skip="termstruct", scale_har_skip=True)
    with torch.no_grad():
        both.scale_branch.skip_w.copy_(wr)
        both.scale_branch.har.weight.fill_(0.03)
        f2 = torch.log(both(tb)["scale_mult"])
    har = 0.03 * tb["tgt_x"][:, -1, 9:12].sum(-1, keepdim=True)
    assert torch.allclose(f2, want + har, atol=1e-6, rtol=0)
    # the branch refuses to run without its input rather than silently dropping the path
    with pytest.raises(ValueError):
        ScaleBranch(net.cfg)(tb["queries"], torch.zeros(len(x), 3), tb["tgt_q"], torch.zeros(len(x)), torch.zeros(len(x)))


def test_scale_skip_reads_only_the_targets_last_bar_in_every_mode(async_world):
    w = async_world
    tb = _tb(w, GRID)
    kw = dict(cross_channel=True, scale_pool_stats=("mean", "p90", "max"), scale_har_skip=True, scale_skip="termstruct")
    net = _net(w, mode="relational", **kw)
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():                    # every other scale path is still at its zero initialisation: scale_mult = exp(skip)
        net.scale_branch.skip_w.copy_(0.01 * torch.randn(net.scale_branch.skip_w.shape, generator=g))
        ref = net(tb)["scale_mult"]
    x = last_bar_features(tb["tgt_x"], tb["tgt_mask"])
    psi = termstruct_basis(tb["queries"])
    want = torch.einsum("bj,jm,bqm->bq", x, net.scale_branch.skip_w.detach(), psi)
    assert torch.allclose(torch.log(ref), want, atol=1e-6, rtol=0) and float(ref.std()) > 1e-3
    # (1) earlier target bars, the target's query scalars / scale state and EVERY context array changed
    tb2 = dict(tb)
    tb2["tgt_x"] = tb["tgt_x"].clone()
    tb2["tgt_x"][:, :-1] = torch.randn(tb["tgt_x"][:, :-1].shape, generator=g) * 3
    tb2["tgt_mask"] = tb["tgt_mask"].clone()
    tb2["tgt_mask"][:, :-1] = ~tb["tgt_mask"][:, :-1]
    for key in ("tgt_q", "tgt_scale_state", "tgt_pair_z", "ctx_x", "ctx_q", "ctx_dt", "ctx_bar", "pair_z",
                "ctx_scale_state") + FRESH_KEYS:
        tb2[key] = torch.randn(tb[key].shape, generator=g) * 3
    for key in ("ctx_mask", "ctx_valid", "pair_obs", "econ_excl", "tgt_pair_obs"):
        tb2[key] = ~tb[key]
    with torch.no_grad():
        assert torch.equal(net(tb2)["scale_mult"], ref)
        # (2) the same contribution in every mode, and with the context reaching the model through the cross channel only
        for mode in ("self", "pooled", "placebo"):
            assert torch.equal(net.set_mode(mode)(tb)["scale_mult"], ref), mode
            assert torch.equal(net(tb2)["scale_mult"], ref), mode
        net.set_mode("relational")
        cross_only = _net(w, mode="relational", context_fusion=False, **kw)
        cross_only.load_state_dict(net.state_dict())
        assert torch.equal(cross_only(tb)["scale_mult"], ref) and torch.equal(cross_only(tb2)["scale_mult"], ref)
        # (3) the last bar does matter ...
        tb3 = dict(tb)
        tb3["tgt_x"] = tb["tgt_x"].clone()
        tb3["tgt_x"][:, -1, 0] = -tb["tgt_x"][:, -1, 0] + 0.5
        assert float((net(tb3)["scale_mult"] - ref).abs().max()) > 1e-4
        # (4) ... and when it is masked only the intercept row is left, whatever tgt_x holds there
        tb4 = dict(tb)
        tb4["tgt_mask"] = tb["tgt_mask"].clone()
        tb4["tgt_mask"][:, -1] = False
        masked = torch.log(net(tb4)["scale_mult"])
    assert bool((tb4["tgt_x"][:, -1].abs().sum(-1) > 0).all())
    assert torch.allclose(masked, (psi * net.scale_branch.skip_w.detach()[0]).sum(-1), atol=1e-6, rtol=0)


def test_parameter_count_is_equal_across_modes_with_the_termstruct_elements(async_world):
    w = async_world
    base = dict(cross_channel=True, scale_pool_stats=("mean", "p90"), scale_har_skip=True)
    for extra, delta in ((dict(scale_skip="termstruct"), 75), (dict(query_basis="termstruct"), None),
                         (dict(scale_skip="termstruct", query_basis="termstruct", loc_mode="structured", head_scale="unit"), None)):
        counts = {m: Net(_net_cfg(w, mode=m, **base, **extra), lookback=w.dcfg.lookback).n_params()
                  for m in ("relational", "pooled", "self", "placebo")}
        assert len(set(counts.values())) == 1, extra
        cross_only = Net(_net_cfg(w, mode="relational", context_fusion=False, **base, **extra), lookback=w.dcfg.lookback)
        assert cross_only.n_params() == counts["self"]
        if delta is not None:
            assert counts["self"] == Net(_net_cfg(w, mode="self", **base), lookback=w.dcfg.lookback).n_params() + delta


# ===================================================================================================== L18 query basis
def test_query_basis_termstruct_keeps_the_initial_mixture_and_the_zero_initialisations(async_world):
    w = async_world
    tb = _tb(w, GRID)
    for kw in (dict(mode="self"), dict(mode="relational", cross_channel=True, scale_har_skip=True),
               dict(mode="relational", cross_channel=True, loc_mode="structured", head_scale="unit", scale_skip="termstruct")):
        fo, ts = _net(w, **kw), _net(w, query_basis="termstruct", **kw)
        assert "query_basis" not in fo.cfg.to_dict() and ts.cfg.to_dict()["query_basis"] == "termstruct"
        with torch.no_grad():
            a, b = fo(tb), ts(tb)
        # the last head layer is zero in both, so the mixture is the bias alone: identical, not merely close
        for key in OUT_KEYS:
            assert torch.equal(a[key], b[key]), (kw, key)
        wgt = torch.softmax(b["logits"], -1)
        mean = (wgt * b["mu"]).sum(-1)
        var = (wgt * (b["sigma"] ** 2 + (b["mu"] - mean.unsqueeze(-1)) ** 2)).sum(-1)
        assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-6) and torch.allclose(var, torch.ones_like(var), atol=1e-5)
        assert torch.allclose(wgt, torch.full_like(wgt, 1.0 / wgt.shape[-1]))               # equal weights, symmetric means
        assert torch.allclose(b["mu"], -b["mu"].flip(-1), atol=1e-6)
        assert torch.equal(b["scale_mult"], torch.ones_like(b["scale_mult"]))
        assert not bool(ts.head.fc2.weight.any()) and not bool(ts.scale_branch.out.weight.any())
        assert not bool(ts.scale_branch.out.bias.any())
        if ts.cross is not None:
            assert not bool(ts.cross.loc.weight.any()) and not bool(ts.cross.loc.bias.any()) and not bool(ts.cross.out2.weight.any())
            assert ts.cross.loc.in_features == TERMSTRUCT_DIM + 5
        assert ts.head.fc1.in_features == 16 + TERMSTRUCT_DIM + 5 and fo.head.fc1.in_features == 16 + 18 + 5
        assert ts.scale_branch.mlp[0].in_features == fo.scale_branch.mlp[0].in_features - 13


def test_query_basis_termstruct_never_reads_the_fourier_features(async_world, monkeypatch):
    w = async_world
    tb = _tb(w, GRID)
    kw = dict(mode="relational", cross_channel=True, scale_pool_stats=("mean", "max"), scale_har_skip=True, pair_min_obs=8)
    fo, ts = _net(w, **kw), _net(w, query_basis="termstruct", scale_skip="termstruct", **kw)
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():                                    # make every query-dependent path observable
        for net in (fo, ts):
            for lin in (net.head.fc2, net.scale_branch.out, net.cross.loc, net.cross.out2):
                lin.weight.copy_(0.2 * torch.randn(lin.weight.shape, generator=g))
        ts.scale_branch.skip_w.copy_(0.02 * torch.randn(ts.scale_branch.skip_w.shape, generator=g))
        before = ts(tb)

    def boom(*a, **k):
        raise AssertionError("the Fourier query features were read")

    monkeypatch.setattr(FM, "query_features", boom)
    monkeypatch.setattr(FM, "fourier", boom)
    with torch.no_grad():
        after = ts(tb)
        for mode in ("self", "pooled"):
            out = ts.set_mode(mode)(tb)
            assert all(bool(torch.isfinite(out[k]).all()) for k in OUT_KEYS)
        with pytest.raises(AssertionError, match="Fourier"):
            fo(tb)                                           # the default network does read them (the hook is effective)
    for key in OUT_KEYS:
        assert torch.equal(before[key], after[key]) and bool(torch.isfinite(after[key]).all())
    # the outputs are a function of the queries through the basis: different (d, h) give different mixtures and scales
    assert float(after["scale_mult"].std(dim=1).min()) > 0 and float(after["logits"].std(dim=1).max()) > 1e-4


# ===================================================================================================== L18 horizon sampling
def _sample_queries_v1(cfg, rng):
    """The function as it was before ``data.horizon_sampling`` existed (commit 24f2127), verbatim."""
    ds, hs = [], []
    lo, hi = np.log(cfg.horizon_min), np.log(cfg.horizon_max + 1)
    for dly in cfg.delays:
        u = rng.uniform(lo, hi, size=cfg.horizons_per_step)
        hh = np.clip(np.floor(np.exp(u)).astype(np.int64), cfg.horizon_min, cfg.horizon_max)
        ds.append(np.full(cfg.horizons_per_step, dly, dtype=np.int64))
        hs.append(hh)
    return np.concatenate(ds), np.concatenate(hs)


def _dcfg(*overrides) -> DataConfig:
    return DataConfig.from_config(load_config(overrides=["label.span_slack_seconds=0", *overrides]))


@pytest.mark.parametrize("overrides", [(), ("data.horizons_per_step=1",), ("data.horizons_per_step=5", "data.delays=[0,1,3]"),
                                       ("data.horizon_min=2", "data.horizon_max=40", "data.delays=[2]"),
                                       ("data.horizon_sampling=loguniform",)])
def test_default_horizon_sampling_is_bit_identical_to_the_earlier_function(overrides):
    dc = _dcfg(*overrides)
    assert dc.horizon_sampling == "loguniform"
    for seed in (0, 7, 11):
        r_new, r_old = np.random.default_rng(seed), np.random.default_rng(seed)
        for _ in range(25):
            (d1, h1), (d0, h0) = sample_queries(dc, r_new), _sample_queries_v1(dc, r_old)
            assert d1.dtype == d0.dtype == np.int64 and h1.dtype == h0.dtype == np.int64
            assert d1.tobytes() == d0.tobytes() and h1.tobytes() == h0.tobytes()
            assert r_new.bit_generator.state == r_old.bit_generator.state                  # the same draws were consumed
        assert r_new.random() == r_old.random()


def test_grid_mix_gives_half_of_the_slots_to_the_evaluation_grid_and_stays_in_range():
    dc = _dcfg("data.horizon_sampling=grid_mix")                    # defaults: 2 delays x 6 slots, 6 evaluation cells
    cells = sorted(set(dc.eval_dh))
    assert len(cells) == 6 and dc.horizons_per_step == 6
    rng = np.random.default_rng(0)
    n_steps, h21, free_h = 400, 0, []
    for _ in range(n_steps):
        d, h = sample_queries(dc, rng)
        assert d.dtype == h.dtype == np.int64 and len(d) == len(h) == 12        # the number of queries does not change
        assert d[:6].tolist() == [0, 0, 0, 1, 1, 1]                             # the log-uniform half, delay by delay
        assert sorted(zip(d[6:].tolist(), h[6:].tolist())) == cells             # the grid half: every cell exactly once
        assert set(d.tolist()) <= set(dc.delays) and h.min() >= dc.horizon_min and h.max() <= dc.horizon_max
        h21 += int((h == 21).sum())
        free_h.append(h[:6])
    free_h = np.concatenate(free_h)
    assert (free_h <= 4).mean() > (free_h >= 17).mean() * 2                     # the rest is drawn log-uniformly as before
    share_21 = h21 / (12 * n_steps)
    assert share_21 >= 2 / 12                                                   # h = 21: two of the twelve queries of every step
    base = _dcfg()
    r0 = np.random.default_rng(0)
    base_21 = np.mean([(sample_queries(base, r0)[1] == 21).mean() for _ in range(n_steps)])
    assert base_21 < 0.03 < share_21                                            # (log-uniform alone: about 1.5 %)
    # deterministic given the generator
    a = [sample_queries(dc, np.random.default_rng(5)) for _ in range(2)]
    assert a[0][0].tobytes() == a[1][0].tobytes() and a[0][1].tobytes() == a[1][1].tobytes()


@pytest.mark.parametrize("hps, n_grid_total", [(1, 2), (2, 2), (3, 4), (5, 6), (8, 8)])
def test_grid_mix_share_and_uniformity_for_other_slot_counts(hps, n_grid_total):
    dc = _dcfg("data.horizon_sampling=grid_mix", f"data.horizons_per_step={hps}")
    cells = sorted(set(dc.eval_dh))
    n_free = hps - (hps + 1) // 2
    assert n_grid_total == 2 * ((hps + 1) // 2)                                 # ceil(hps / 2) slots of each of the 2 delays
    rng = np.random.default_rng(3)
    count = {c: 0 for c in cells}
    n_steps = 3000
    for _ in range(n_steps):
        d, h = sample_queries(dc, rng)
        assert len(d) == 2 * hps
        assert d[:2 * n_free].tolist() == [0] * n_free + [1] * n_free
        grid = list(zip(d[2 * n_free:].tolist(), h[2 * n_free:].tolist()))
        assert len(grid) == n_grid_total and set(grid) <= set(cells)
        reps, rem = divmod(n_grid_total, len(cells))
        per_cell = np.array([grid.count(c) for c in cells])
        assert per_cell.min() >= reps and per_cell.max() <= reps + 1 and per_cell.sum() == n_grid_total   # no cell twice early
        for c in grid:
            count[c] += 1
        assert set(d.tolist()) <= set(dc.delays) and h.min() >= dc.horizon_min and h.max() <= dc.horizon_max
    freq = np.array([count[c] for c in cells]) / n_steps
    assert freq.sum() == pytest.approx(n_grid_total)                            # the stated share, exactly, in every step
    assert np.allclose(freq, n_grid_total / len(cells), atol=0.05)              # uniform over the cells
    assert n_grid_total / (2 * hps) >= 0.5


def test_grid_mix_counts_a_repeated_evaluation_cell_once():
    dc = _dcfg("data.horizon_sampling=grid_mix", "data.eval_dh=[[0,1],[0,1],[1,5]]", "data.horizons_per_step=2")
    rng = np.random.default_rng(0)
    for _ in range(50):
        d, h = sample_queries(dc, rng)
        assert sorted(zip(d[2:].tolist(), h[2:].tolist())) == [(0, 1), (1, 5)]
    assert [tuple(x) for x in np.stack(eval_queries(dc), 1).tolist()] == [(0, 1), (0, 1), (1, 5)]   # evaluation is untouched


# ===================================================================================================== training / artifacts
ELEMENTS = {
    "scale_skip": dict(net__scale_skip="termstruct"),
    "query_basis+grid_mix": dict(net__query_basis="termstruct", data__horizon_sampling="grid_mix"),
    "all+structured+unit+ema": dict(net__scale_skip="termstruct", net__query_basis="termstruct",
                                    data__horizon_sampling="grid_mix", net__loc_mode="structured", net__head_scale="unit",
                                    train__ema_decay=0.9),
    "all+cross_only": dict(net__scale_skip="termstruct", net__query_basis="termstruct", data__horizon_sampling="grid_mix",
                           net__context_fusion=False),
    "all+self": dict(mode="self", net__scale_skip="termstruct", net__query_basis="termstruct",
                     data__horizon_sampling="grid_mix"),
}


@pytest.mark.parametrize("name", sorted(ELEMENTS))
def test_each_element_trains_saves_reloads_and_predicts(v2_store, tmp_path, name):
    store, truth = v2_store
    kw = ELEMENTS[name]
    cfg = _train_cfg(epochs=1, shape=PILOT_V2, **kw)
    rep = trainer.train(cfg, tmp_path / "run", device="cpu", weights=WEIGHTS, store=store)
    assert rep["epochs_run"] == 1 and all(np.isfinite(h["train_loss"]) and np.isfinite(h["selection_score"]) for h in rep["history"])
    a = art.load_artifact(tmp_path / "run" / "model.rmf")
    net_cfg, data_cfg = a.configs["net"], a.configs["data"]
    assert net_cfg.get("scale_skip", "none") == kw.get("net__scale_skip", "none")
    assert net_cfg.get("query_basis", "fourier") == kw.get("net__query_basis", "fourier")
    assert data_cfg.get("horizon_sampling", "loguniform") == kw.get("data__horizon_sampling", "loguniform")
    skip = [k for k in a.tensors if k.endswith("scale_branch.skip_w")]
    if "net__scale_skip" in kw:
        assert len(skip) == 1 and np.asarray(a.tensors[skip[0]]).shape == (15, TERMSTRUCT_DIM)
        assert float(np.abs(np.asarray(a.tensors[skip[0]])).max()) > 0                  # the block received gradient
    else:
        assert not skip
    fc1 = [k for k in a.tensors if k.endswith("head.fc1.weight")]
    width = TERMSTRUCT_DIM if "net__query_basis" in kw else QUERY_FEATURE_DIM
    assert np.asarray(a.tensors[fc1[0]]).shape[1] == 16 + width + 5
    # save -> load -> the product API (the network is rebuilt from the artifact's own config)
    sids = truth["sids"][:2]
    qs = [Query(0, 1), Query(1, 1, threshold_bps=50.0), Query(0, 3)]
    preds = predict(tmp_path / "run" / "model.rmf", store, sids, None, asof=ASOF, queries=qs, device="cpu")
    assert len(preds) == len(sids) * len(qs)
    for p in preds:
        assert p.status == "OK", (name, p.status)
        f = p.forecast
        assert f.model_id == rep["model_id"] and np.isfinite(f.loc).all() and np.isfinite(f.scale).all() and min(f.scale) > 0
        assert np.isfinite(p.numbers["expected_return_bps"]) and 0.0 < p.numbers["p_up"] < 1.0
    again = predict(tmp_path / "run" / "model.rmf", store, sids, None, asof=ASOF, queries=qs, device="cpu")
    assert [p.forecast.loc for p in again] == [p.forecast.loc for p in preds]


def test_explicit_defaults_train_bit_identically_to_a_config_without_the_keys(v2_store, tmp_path):
    store, _ = v2_store
    plain = _train_cfg(epochs=1, shape=PILOT_V2)
    explicit = _train_cfg(epochs=1, shape=PILOT_V2, net__scale_skip="none", net__query_basis="fourier", data__horizon_sampling="loguniform")
    assert C.config_hash(plain) == C.config_hash(explicit)
    r0 = trainer.train(plain, tmp_path / "a", device="cpu", weights=WEIGHTS, store=store)
    r1 = trainer.train(explicit, tmp_path / "b", device="cpu", weights=WEIGHTS, store=store)
    a0, a1 = art.load_artifact(tmp_path / "a" / "model.rmf"), art.load_artifact(tmp_path / "b" / "model.rmf")
    assert r0["model_id"] == r1["model_id"] and set(a0.tensors) == set(a1.tensors)
    for k in a0.tensors:
        np.testing.assert_array_equal(np.asarray(a0.tensors[k]), np.asarray(a1.tensors[k]), err_msg=k)
    assert [h["train_loss"] for h in r0["history"]] == [h["train_loss"] for h in r1["history"]]
    assert not ({"scale_skip", "query_basis"} & set(a0.configs["net"])) and not any("skip_w" in k for k in a0.tensors)
    on = trainer.train(_train_cfg(epochs=1, shape=PILOT_V2, data__horizon_sampling="grid_mix"), tmp_path / "c", device="cpu", weights=WEIGHTS,
                       store=store)
    assert on["model_id"] != r0["model_id"]                                     # grid_mix really is another training


# ===================================================================================================== incremental update
UPD_ON = dict(net__scale_skip="termstruct", net__query_basis="termstruct", net__loc_mode="structured", net__head_scale="unit")


@pytest.fixture(scope="module")
def upd_world(tmp_path_factory):
    root = tmp_path_factory.mktemp("ts_upd")
    bars, inst = make_async_bars(4, 420, DAY, 7)
    store = _upd_store(bars, inst)
    parents = {}
    for name, kw in (("plain", {}), ("on", dict(data__horizon_sampling="grid_mix", **UPD_ON))):
        trainer.train(_upd_cfg(shape=UPD_PILOT, command="train", **kw), root / name, device="cpu", weights=UPD_WEIGHTS, store=store)
        parents[name] = root / name / "model.rmf"
    return store, parents


def test_update_requires_the_parents_net_keys_and_lets_the_horizon_sampling_differ(upd_world, tmp_path):
    store, parents = upd_world
    kw = dict(device="cpu", weights=UPD_WEIGHTS, store=store, **UPD_SPANS)
    # a child that switches an element on (or off) is another architecture: refused before anything is written
    for extra in (dict(net__scale_skip="termstruct"), dict(net__query_basis="termstruct")):
        with pytest.raises(UpdateError, match="net"):
            incremental_update(parents["plain"], _upd_cfg(shape=UPD_PILOT, **extra), tmp_path / "bad", **kw)
    for drop in ("net__scale_skip", "net__query_basis"):
        child = {k: v for k, v in UPD_ON.items() if k != drop}
        with pytest.raises(UpdateError, match="net"):
            incremental_update(parents["on"], _upd_cfg(shape=UPD_PILOT, **child), tmp_path / "bad", **kw)
    assert not (tmp_path / "bad").exists()
    # the same network continues; data.horizon_sampling only steers the optimisation (parent grid_mix, child log-uniform)
    rep = incremental_update(parents["on"], _upd_cfg(shape=UPD_PILOT, **UPD_ON), tmp_path / "ok", **kw)
    assert rep.outcome in ("updated", "parent_kept") and rep.epochs_run >= 1
    parent = art.load_artifact(parents["on"])
    assert parent.configs["data"]["horizon_sampling"] == "grid_mix" and parent.configs["net"]["scale_skip"] == "termstruct"
    if rep.outcome == "updated":
        child = art.load_artifact(tmp_path / "ok" / "model.rmf")
        assert child.configs["net"] == parent.configs["net"] and set(child.tensors) == set(parent.tensors)
        assert child.configs["data"].get("horizon_sampling", "loguniform") == "loguniform"   # default: not written
        assert any(k.endswith("scale_branch.skip_w") for k in child.tensors)
    # and the plain parent still updates with a grid_mix child (the element is usable for fine-tuning an existing model)
    rep2 = incremental_update(parents["plain"], _upd_cfg(shape=UPD_PILOT, data__horizon_sampling="grid_mix"), tmp_path / "ok2", **kw)
    assert rep2.outcome in ("updated", "parent_kept") and rep2.epochs_run >= 1


def test_default_horizon_sampling_is_not_written_into_the_artifact_and_a_set_value_is():
    """An unchanged configuration keeps its artifact data config (hence its model id); DataConfig(**d) restores the default."""
    from rmf.config import load_config
    from rmf.sampler import DataConfig, data_config_dict

    base = DataConfig.from_config(load_config(overrides=["label.span_slack_seconds=0"]))
    d = data_config_dict(base)
    assert "horizon_sampling" not in d and DataConfig(**d) == base
    mixed = DataConfig.from_config(load_config(overrides=[
        "label.span_slack_seconds=0", "data.horizon_sampling=grid_mix", "data.eval_dh=[[0,1],[1,1]]", "data.delays=[0,1]"]))
    assert data_config_dict(mixed)["horizon_sampling"] == "grid_mix"
