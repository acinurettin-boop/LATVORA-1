"""LATVORA L21 / L22: the drift mode (``net.drift_mode="zero"``) and the relative location signals
(``net.loc_signals="relative"``).  Synthetic panels only; CPU; tiny nets.

The model must be able to give SIGNED expected returns -- a negative expected
return and P(up) < 0.5 for one target, a positive one for another, at the same time.

Contract under test: both keys are off by default and then nothing changes (config hashes, serialised configs, state-dict
names / shapes / initial values, batch keys, reduced-batch sets, training).  ``drift_mode="zero"``: no ``head.drift`` tensor;
the mixture mean is the bounded sum of the explicit shifts, exactly the shape's zero mean without any.
``loc_signals="relative"``: a zero-initialised ``len(REL_WINDOWS) x M`` matrix; the mixture mean is
``bounded(drift * sqrt(h) + cross shift + sum_w beta_w(d, h) * rel_w)`` with ``rel_w`` = the target's recent standardised
return sum minus the mean of its same-class peers', computed here independently (numpy, from the batch arrays and from the
prepared streams).  The signals read nothing that is not visible at the as-of, are order invariant, exactly 0 without
enough same-class peers, never use the UNKNOWN class, are not run in ``self`` / ``pooled`` mode (no context array read) and
follow the placebo context.  Both elements compose with the pooled and the conditional structured heads, the query bases,
the cross channel, EMA, artifacts, ``rmf.api.predict`` (signed ``expected_return_bps`` / ``p_up``), ``evaluate.write_records``
and the incremental update (which requires the parent's keys).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from conftest import build_world, small_overrides
from rmf import artifact as art
from rmf import config as C
from rmf import dist as D
from rmf import trainer
from rmf.api import Query, predict
from rmf.bars import validate_bars
from rmf.config import ConfigError, load_config
from rmf.evaluate import Member, load_member, members_batch_need, write_records
from rmf.features import FeatureConfig, prepare
from rmf.ids import MetaTable, split_stream_id
from rmf.models.loc_signals import (CLASS_COL, LOC_SIGNALS, LOC_SIGNALS_NEED, REL_CLIP, REL_MIN_PEERS, REL_WINDOWS, LocSignals,
                                    n_psi, rel_min_obs, relative_signals)
from rmf.models.net import CROSS_ONLY_NEED, DRIFT_MODES, MODES, POOLED_HEAD_NEED, SELF_NEED, Net, NetConfig, batch_need
from rmf.sampler import BATCH_KEYS, CTX_NEED_KEYS, FRESH_KEYS, DataConfig, PanelSpec, anchors, build_batch
from rmf.store import Store
from rmf.synthetic import make_async_bars, make_synthetic_bars
from rmf.trainer import batch_to_torch
from rmf.update import UpdateError, incremental_update
from test_batch_need import _assert_same_outputs, _assert_same_run, _train_twice
from test_latvora_v2 import PILOT_V2, DAY, DAY_NS, PANEL, V2_DATA, WEIGHTS, _net_cfg, _train_cfg, async_world  # noqa: F401  (fixture)
from test_update import SPANS as UPD_SPANS
from test_update import WEIGHTS as UPD_WEIGHTS
from test_update import PILOT_V2 as UPD_PILOT
from test_update import _cfg as _upd_cfg
from test_update import _store as _upd_store
from test_update import _tamper

OUT_KEYS = ("logits", "mu", "sigma", "scale_mult")
BASE = ["label.span_slack_seconds=0"]
SU_SETS = ["net.family=D", "net.loc_mode=structured", "net.head_scale=unit"]
SU = dict(loc_mode="structured", head_scale="unit")
POOLED = dict(head_shape="pooled", **SU)
REL = dict(loc_signals="relative")
ZERO = dict(drift_mode="zero")
CROSS = dict(cross_channel=True, pair_min_obs=8)
NOMLP = dict(scale_skip="termstruct", scale_mlp=False)
NEW_KEYS = {"drift_mode", "loc_signals"}
D_Q = np.array([0, 0, 1, 1], dtype=np.int64)
H_Q = np.array([1, 5, 1, 21], dtype=np.int64)
ASOF = "2015-11-20T00:00:00+00:00"
NUMBER_KEYS = {"expected_return_pct", "expected_return_bps", "median_return_bps", "p_up", "p_down", "p_above_threshold",
               "threshold_bps", "interval", "return_std_bps"}
# config hashes of the code BEFORE the two keys existed (pure functions of the merged JSON): the first three were measured
# on commit a05e1ba (test_pooled.py), the others on commit 4c8af6e, the last commit without the keys
HASH_DEFAULTS = "5c2e19fc04d9410ddf32494748763395fed8faa77367abe6feaeb26608254f8c"
HASH_FAMILY_D = "d184f8f880e6cf1dc8f16534e6bb2524e0e358a789695c6403da7da981ef15f8"
HASH_V3 = "5ec22e4ba6931f22f8efa669319a00b46a906eea59ef501e7ba09fd81233a4a3"
HASH_SU = "0a7c0d84e3dedd6802675fbf8358c3b3695e3a4ffc5378de0222393ce12e2a5c"
HASH_POOLED = "5e9e4c281bf8c008766dc0a62c19023fe849965b4c7950e9874838aa88b80d4a"
HASH_POOLED_CROSS = "795b6e5520438a774f6e045107ab4bde9d7fbdec4946608959c367104e8a38fa"
HASH_BOTH = "e98ab4b43acd1cfe2243a7f753ba4a2dfd744d1497470632783988672eddf280"


# ===================================================================================================== fixtures / helpers
def _world_cfg():
    return load_config(overrides=small_overrides() + V2_DATA + ["feature.vol_estimator=yang_zhang",
                                                               "feature.extra_scale_features=true"])


@pytest.fixture(scope="module")
def rel_world():
    """Two venues half a bar apart = two asset classes of five streams each (four same-class peers per target)."""
    bars, inst = make_async_bars(10, 420, DAY, 3)
    return build_world(bars, inst, _world_cfg(), bar_seconds=DAY)


@pytest.fixture(scope="module")
def gap_world():
    """One venue, 20 % of the bars missing (absent rows), classes alternating: three same-class peers per target, target
    bars of unequal length, contexts with none or several bars inside a target bar."""
    bars, inst = make_synthetic_bars("leadlag", 8, 600, DAY, 5, missing_fraction=0.2)
    return build_world(bars, inst, load_config(overrides=small_overrides()), bar_seconds=DAY)


@pytest.fixture(scope="module")
def rel_store():
    bars, inst = make_async_bars(8, 340, DAY, 7)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    return Store.build(bars, MetaTable.from_dict(inst), name="rel"), inst["truth"]


def _its(w, lo_day=200, n_days=40, n=48, mode="event"):
    lo = w.truth["t0_ns"] + lo_day * DAY_NS
    return anchors(w.prepared, w.panel, lo, lo + n_days * DAY_NS, mode=mode, event_max=1)[:n]


def _nb(w, items, **kw):
    return build_batch(w.prepared, items, w.panel, D_Q, H_Q, w.dcfg, exit_before_ns=None, with_labels=False, **kw)


def _valid(b) -> np.ndarray:
    """The single context mask of a forward pass in evaluation mode."""
    return b["ctx_valid"] & ~b["econ_excl"] & b["ctx_mask"].any(-1)


def _net(w, seed=0, **kw) -> Net:
    torch.manual_seed(seed)
    return Net(_net_cfg(w, **kw), lookback=w.dcfg.lookback).eval()


def _shapes(net) -> dict:
    return {k: tuple(v.shape) for k, v in net.state_dict().items()}


def _digest(net) -> str:
    names = sorted([k, list(v.shape)] for k, v in net.state_dict().items())
    return hashlib.sha256(json.dumps(names, separators=(",", ":")).encode()).hexdigest()[:16]


def _moments(o):
    wgt = torch.softmax(o["logits"], -1)
    mean = (wgt * o["mu"]).sum(-1)
    var = (wgt * (o["sigma"] ** 2 + (o["mu"] - mean.unsqueeze(-1)) ** 2)).sum(-1)
    return wgt, mean, var


def _perturb(net: Net, seed=1, drift=0.05) -> Net:
    """Move the head (shape), the scale path's zero-initialised layers and the cross channel's layers; set the drift."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.head.named_parameters():
            if name != "drift":
                p.add_(0.3 * torch.randn(p.shape, generator=g))
        if hasattr(net.head, "drift"):
            net.head.drift.fill_(drift)
        sb = net.scale_branch
        for lin in sb.zero_init_layers():
            lin.weight.copy_(0.3 * torch.randn(lin.weight.shape, generator=g))
        if sb.skip_names:
            sb.skip_w.copy_(0.02 * torch.randn(sb.skip_w.shape, generator=g))
        if net.cross is not None:
            for lin in net.cross.zero_init_layers():
                lin.weight.copy_(0.3 * torch.randn(lin.weight.shape, generator=g))
    return net


def _set_weight(net: Net, seed=2, scale=0.3) -> np.ndarray:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        net.loc_signals.weight.copy_(scale * torch.randn(net.loc_signals.weight.shape, generator=g))
    return net.loc_signals.weight.detach().double().numpy().copy()


def _np_rel(b, valid) -> np.ndarray:
    """Independent numpy reference of the relative signals ``[B, W]`` from the batch arrays (row by row, float64)."""
    B, Nc, Lp = b["pair_z"].shape
    rel = np.zeros((B, len(REL_WINDOWS)))
    for i in range(B):
        ct = int(b["tgt_cat"][i, 0])
        peers = [j for j in range(Nc) if valid[i, j] and ct > 0 and int(b["ctx_cat"][i, j, 0]) == ct]
        for wi, w in enumerate(REL_WINDOWS):
            if w > Lp:
                continue
            need = math.ceil(w / 2)
            m = b["tgt_pair_obs"][i, Lp - w:]
            if int(m.sum()) < need:
                continue
            own = float(b["tgt_pair_z"][i, Lp - w:][m].astype(np.float64).sum()) / math.sqrt(int(m.sum()))
            vals = []
            for j in peers:
                mj = b["pair_obs"][i, j, Lp - w:]
                if int(mj.sum()) >= need:
                    vals.append(float(b["pair_z"][i, j, Lp - w:][mj].astype(np.float64).sum()) / math.sqrt(int(mj.sum())))
            if len(vals) < 2:
                continue
            rel[i, wi] = min(max(own - float(np.mean(vals)), -5.0), 5.0)
    return rel


def _np_psi(d, h, basis) -> np.ndarray:
    """Independent numpy version of ``psi(d, h)`` ``[Q, M]``: the query basis (+ a trailing 1 for the Fourier basis)."""
    d, h = np.asarray(d, dtype=np.float64), np.asarray(h, dtype=np.float64)
    if basis == "termstruct":
        cols = [np.ones_like(h)]
        for hl in (2.0, 8.0, 32.0):
            rho = 2.0 ** (-1.0 / hl)
            cols.append(rho ** d * (1.0 - rho ** h) / (h * (1.0 - rho)))
        cols.append(h ** -0.5)
        return np.stack(cols, axis=-1)
    freq = [math.pi * 2.0 ** (i - 1) for i in range(4)]

    def phi(u):
        return [u] + [np.sin(f * u) for f in freq] + [np.cos(f * u) for f in freq]

    return np.stack(phi(np.log(h)) + phi(np.log1p(d)) + [np.ones_like(h)], axis=-1)


def _want_mean(net: Net, b, tb, valid, weight: np.ndarray, basis: str, drift: float) -> tuple:
    """``bounded(drift * sqrt(h) + cross shift + sum_w beta_w(d, h) * rel_w)`` ``[B, Q]`` from numpy, and ``loc_rel``."""
    loc_rel = _np_rel(b, valid) @ weight @ _np_psi(D_Q, H_Q, basis).T
    loc = drift * np.sqrt(H_Q.astype(np.float64))[None, :] + loc_rel
    if net.cross is not None:
        s_t = None if net.encoder is None else torch.zeros(len(valid), net.cfg.d_model)
        with torch.no_grad():
            loc = loc + net.cross(s_t, tb, torch.from_numpy(valid), tb["tgt_q"])[1].double().numpy()
    mb = net.cfg.mu_bound
    return mb * np.tanh(loc / mb), loc_rel


# ===================================================================================================== config / neutrality
def test_new_keys_are_default_off_hash_neutral_and_not_serialised():
    cfg = load_config(overrides=BASE)
    assert cfg["net"]["drift_mode"] == "free" and cfg["net"]["loc_signals"] == "none"
    assert DRIFT_MODES == ("free", "zero") and LOC_SIGNALS == ("none", "relative", "relative_v2", "relative_v3_beta")
    assert C.SCHEMA["net.drift_mode"].enum == list(DRIFT_MODES) and C.SCHEMA["net.loc_signals"].enum == list(LOC_SIGNALS)
    assert C.HASH_NEUTRAL_DEFAULTS["net.drift_mode"] == "free" and C.HASH_NEUTRAL_DEFAULTS["net.loc_signals"] == "none"
    stripped = copy.deepcopy(cfg)
    for path in ("net.drift_mode", "net.loc_signals"):
        C._del_path(stripped, path)
    assert C.config_hash(cfg) == C.config_hash(stripped)
    # before / after: configurations without the keys keep the hashes the earlier code gave them
    pooled = BASE + SU_SETS + ["net.head_shape=pooled"]
    before = {HASH_DEFAULTS: BASE, HASH_FAMILY_D: BASE + ["net.family=D"], HASH_SU: BASE + SU_SETS,
              HASH_V3: BASE + SU_SETS + ["net.scale_skip=termstruct", "net.query_basis=termstruct"],
              HASH_POOLED: pooled, HASH_POOLED_CROSS: pooled + ["net.cross_channel=true"],
              HASH_BOTH: pooled + ["net.scale_skip=termstruct", "net.scale_mlp=false", "net.mode=self"]}
    for want, sets in before.items():
        assert C.config_hash(load_config(overrides=sets)) == want, sets
        assert C.config_hash(load_config(overrides=sets + ["net.drift_mode=free", "net.loc_signals=none"])) == want, sets
    for on in ("net.drift_mode=zero", "net.loc_signals=relative"):
        assert C.config_hash(load_config(overrides=pooled + [on])) != HASH_POOLED
    assert C.config_hash(load_config(overrides=pooled + ["net.drift_mode=zero"])) != C.config_hash(
        load_config(overrides=pooled + ["net.loc_signals=relative"]))
    ncfg = NetConfig(family="D", cat_vocab_sizes=(2,) * 5)
    assert ncfg.drift_mode == "free" and ncfg.loc_signals == "none"
    assert not (NEW_KEYS & set(ncfg.to_dict())) and NEW_KEYS <= set(NetConfig._V2_DEFAULTS)
    assert not (NEW_KEYS & set(ncfg.replace(**POOLED, drift_mode="free", loc_signals="none").validate().to_dict()))
    d2 = ncfg.replace(**POOLED, **ZERO, **REL).validate().to_dict()
    assert d2["drift_mode"] == "zero" and d2["loc_signals"] == "relative"
    back = NetConfig.from_dict(d2)
    assert back.drift_mode == "zero" and back.loc_signals == "relative" and back.to_dict() == d2
    # an artifact config written before the keys existed loads as the free drift without the signals
    old = NetConfig.from_dict(ncfg.replace(**POOLED).to_dict())
    assert old.drift_mode == "free" and old.loc_signals == "none"
    assert REL_WINDOWS[2] == C.LOC_SIGNALS_MIN_PAIR_WINDOW == 21 and REL_WINDOWS == (1, 5, 21, 63)


@pytest.mark.parametrize("bad", [
    ["net.drift_mode=shrunk"], ["net.drift_mode=true"], ["net.loc_signals=own"], ["net.loc_signals=true"],
    ["net.drift_mode=zero"],                                                          # free location: no drift term
    ["net.loc_signals=relative"],                                                     # free location
    ["net.loc_mode=free", "net.drift_mode=zero", "net.loc_signals=relative"],
    ["net.loc_mode=structured", "net.loc_signals=relative", "data.lookback=16", "data.pair_window=20"],
    # pooled head without the scale MLP: the signals are a context path of the relational / placebo modes only
    SU_SETS[1:] + ["net.head_shape=pooled", "net.scale_skip=termstruct", "net.scale_mlp=false", "net.loc_signals=relative",
                   "net.mode=pooled"],
    SU_SETS[1:] + ["net.head_shape=pooled", "net.scale_skip=termstruct", "net.scale_mlp=false", "net.drift_mode=zero",
                   "net.mode=relational"],
    ["net.loc_mode=structured", "net.loc_signals=relative", "train.loc_l2=0.5"],     # (an earlier rule; still holds)
])
def test_invalid_values_and_combinations_are_refused_by_the_config(bad):
    with pytest.raises(ConfigError):
        load_config(overrides=BASE + ["net.family=D"] + bad)


def test_valid_combinations_load_and_the_network_config_refuses_the_same_combinations():
    nomlp = ["net.head_shape=pooled", "net.scale_skip=termstruct", "net.scale_mlp=false", "net.loc_signals=relative"]
    for ok in (["net.loc_mode=structured", "net.drift_mode=zero"],
               ["net.loc_mode=structured", "net.loc_signals=relative"],
               ["net.loc_mode=structured", "net.loc_signals=relative", "net.family=B"],
               ["net.loc_mode=structured", "net.loc_signals=relative", "net.family=C"],
               ["net.loc_mode=structured", "net.loc_signals=relative", "data.lookback=16", "data.pair_window=21"],
               SU_SETS + ["net.head_shape=pooled", "net.drift_mode=zero", "net.loc_signals=relative"],
               SU_SETS + ["net.drift_mode=zero", "net.loc_signals=relative", "net.cross_channel=true",
                          "net.context_fusion=false", "net.query_basis=termstruct"],
               SU_SETS + ["net.drift_mode=zero", "net.loc_signals=relative", "net.mode=self"],
               SU_SETS + nomlp, SU_SETS + nomlp + ["net.mode=placebo"], SU_SETS + nomlp + ["net.mode=self"]):
        cfg = load_config(overrides=BASE + ([] if any(s.startswith("net.family=") for s in ok) else ["net.family=D"]) + ok)
        NetConfig.from_dict({**cfg["net"], "cat_vocab_sizes": [2] * 5, "n_features": 12 if cfg["net"]["family"] == "D" else 9,
                             "n_q": 5})
    base = dict(family="D", cat_vocab_sizes=(2,) * 5)
    for kw in (dict(drift_mode="shrunk", loc_mode="structured"), dict(drift_mode="zero"), dict(loc_signals="relative"),
               dict(loc_signals="own", loc_mode="structured"), dict(loc_signals=True, loc_mode="structured"),
               dict(mode="pooled", **POOLED, **NOMLP, **REL), dict(mode="relational", **POOLED, **NOMLP, **ZERO)):
        with pytest.raises(ValueError, match="NetConfig"):
            NetConfig(**{**base, **kw}).validate()
    for mode in ("relational", "placebo", "self"):
        NetConfig(mode=mode, **base, **POOLED, **NOMLP, **REL).validate()


def test_default_networks_keep_their_state_dict_batch_keys_and_reduced_sets(async_world):
    w = async_world
    # parameter count, number of tensors and name / shape digest measured on commit 4c8af6e (before the keys; this fixture)
    before = {"D": (dict(), 19010, 96, "dd8ffba63c6b44f5", None),
              "su": (dict(**SU), 19011, 97, "b9566c4e6fb3b758", None),
              "su+cross": (dict(**SU, **CROSS), 23715, 109, "e14191ea2f4ead13", None),
              "cross-only": (dict(context_fusion=False, **SU, **CROSS), 23715, 109, "e14191ea2f4ead13", CROSS_ONLY_NEED),
              "pooled": (dict(**POOLED), 2189, 9, "5da6caacc1eea905", POOLED_HEAD_NEED | {"ctx_scale_state"}),
              "pooled+ts": (dict(query_basis="termstruct", **POOLED), 1656, 9, "06d5353279132dc2",
                            POOLED_HEAD_NEED | {"ctx_scale_state"}),
              "pooled+cross": (dict(**POOLED, **CROSS), 2557, 11, "a25684441c9371b9", CROSS_ONLY_NEED | {"ctx_scale_state"})}
    for name, (kw, n_params, n_tensors, digest, need) in before.items():
        net = _net(w, **kw)
        assert (net.n_params(), len(net.state_dict()), _digest(net)) == (n_params, n_tensors, digest), name
        assert not (NEW_KEYS & set(net.cfg.to_dict())) and net.loc_signals is None
        assert not any(k.startswith("loc_signals") for k in net.state_dict())
        if net.cfg.loc_mode == "structured":
            assert "head.drift" in net.state_dict()
        # explicit defaults are the same network, value for value (same seed)
        same = _net(w, drift_mode="free", loc_signals="none", **kw)
        assert _shapes(same) == _shapes(net) and same.cfg.to_dict() == net.cfg.to_dict()
        assert all(torch.equal(v, same.state_dict()[k]) for k, v in net.state_dict().items())
        assert batch_need(net.cfg) == need, name
        assert batch_need(net.cfg, "self") == SELF_NEED and batch_need(net.cfg, "placebo") is None
    b = build_batch(w.prepared, _its(w, n=24), w.panel, D_Q, H_Q, w.dcfg, exit_before_ns=None, with_labels=False)
    assert list(b) == list(BATCH_KEYS) + list(FRESH_KEYS)                             # no batch key is added
    with torch.no_grad():
        diag = _net(w, **POOLED)(batch_to_torch(b, "cpu"))["diag"]
    assert set(diag) == {"n_params", "n_pooled", "n_attended", "selection_method", "scale_f_mean"}
    assert LOC_SIGNALS_NEED == frozenset({"pair_z", "pair_obs", "ctx_cat"}) and LOC_SIGNALS_NEED <= set(CTX_NEED_KEYS)


# ===================================================================================================== L21 drift mode
@pytest.mark.parametrize("head", ["pooled", "conditional", "conditional-free-scale"])
def test_zero_drift_has_no_drift_tensor_and_starts_at_the_free_drift_network(rel_world, head):
    w = rel_world
    b = _nb(w, _its(w))
    tb = batch_to_torch(b, "cpu")
    hk = {"pooled": POOLED, "conditional": SU, "conditional-free-scale": dict(loc_mode="structured")}[head]
    for kw in (dict(mode="self"), dict(mode="relational"), dict(mode="relational", **CROSS),
               dict(mode="relational", query_basis="termstruct", **CROSS)):
        free, zero = _net(w, **hk, **kw), _net(w, **hk, **ZERO, **kw)
        sd_f, sd_z = free.state_dict(), zero.state_dict()
        assert "drift_mode" not in free.cfg.to_dict() and zero.cfg.to_dict()["drift_mode"] == "zero"
        assert set(sd_z) == set(sd_f) - {"head.drift"} and not hasattr(zero.head, "drift")       # no drift parameter at all
        assert zero.n_params() == free.n_params() - 1
        assert all(torch.equal(v, sd_f[k]) for k, v in sd_z.items())                             # the same start values
        with torch.no_grad():
            a, z = free(tb), zero(tb)
        for key in OUT_KEYS:                                 # a zero drift is the free network's start, bit for bit
            assert torch.equal(a[key], z[key]), (kw, key)
        # moved weights (the same ones in both networks), the free drift held at 0: still the same function ...
        _perturb(free, drift=0.0)
        zero.load_state_dict({k: v for k, v in free.state_dict().items() if k != "head.drift"})
        with torch.no_grad():
            a, z = free(tb), zero(tb)
            free.head.drift.fill_(0.07)
            a7 = free(tb)
        for key in OUT_KEYS:
            assert torch.allclose(a[key], z[key], atol=1e-6, rtol=0), (kw, key)
        # ... and the mixture mean is exactly the sum of the explicit shifts: 0 without any, bounded(cross shift) with it
        _, mean, _ = _moments(z)
        if zero.cross is None or kw["mode"] == "self":
            assert float(mean.abs().max()) < 1e-6, kw
        else:
            s_t = None if zero.encoder is None else torch.zeros(len(b["asof"]), zero.cfg.d_model)
            with torch.no_grad():
                shift = zero.cross(s_t, tb, torch.from_numpy(_valid(b)), tb["tgt_q"])[1]
            mb = zero.cfg.mu_bound
            assert float(shift.abs().max()) > 1e-2 and torch.allclose(mean, mb * torch.tanh(shift / mb), atol=1e-5)
        _, mean7, _ = _moments(a7)                           # the free drift does move the mean of every row
        assert float((mean7 - mean).abs().max()) > 0.03
    with pytest.raises(ValueError, match="drift_mode"):
        _net_cfg(w, **ZERO)                                  # the free head has no drift term


def test_zero_drift_pooled_shape_mean_is_zero_whatever_the_weights(rel_world):
    w = rel_world
    tb = batch_to_torch(_nb(w, _its(w)), "cpu")
    for mode in MODES:
        net = _perturb(_net(w, mode=mode, **POOLED, **ZERO))
        assert set(net.state_dict()) == {"head.shape_lin.weight", "head.shape_lin.bias", "scale_branch.mlp.0.weight",
                                         "scale_branch.mlp.0.bias", "scale_branch.mlp.2.weight", "scale_branch.mlp.2.bias",
                                         "scale_branch.out.weight", "scale_branch.out.bias"}
        with torch.no_grad():
            o = net(tb)
        _, mean, var = _moments(o)
        assert float(mean.abs().max()) < 1e-6 and torch.allclose(var, torch.ones_like(var), atol=1e-5), mode
        assert float(o["mu"].abs().max()) > 0.05              # the components still carry the shape


# ===================================================================================================== L22 signals
@pytest.mark.parametrize("world", ["async", "gap"])
def test_signals_equal_a_reference_computed_from_the_streams_visible_at_the_asof(world, rel_world, gap_world):
    """The pair arrays the signals read, re-derived from the prepared streams: the target's own bars ``k-w+1 .. k`` and,
    per same-class context, its bars with close inside each of those target bars AND ``available <= asof``."""
    w = rel_world if world == "async" else gap_world
    items = _its(w, lo_day=260, n_days=30, n=60, mode="event" if world == "async" else "target_close")
    b = _nb(w, items)
    valid = _valid(b)
    tb = batch_to_torch(b, "cpu")
    rel_t, ok_t, n_peers = relative_signals(tb, torch.from_numpy(valid))
    lp = w.dcfg.pair_window
    cls = {r["instrument_id"]: r["asset_class"] for r in w.instruments["instruments"]}
    ctx = sorted(set(w.panel.context_streams))
    ref = np.zeros((len(items), len(REL_WINDOWS)))
    ok_ref = np.zeros((len(items), len(REL_WINDOWS)), dtype=bool)
    peers_ref = np.zeros(len(items), dtype=np.int64)
    for i, (sid, k, asof) in enumerate(items):
        ps = w.prepared.streams[sid]
        assert int(np.searchsorted(ps.available, asof, side="right")) - 1 == k and k > lp + 1
        mine = cls[split_stream_id(sid)[0]]
        peers = [(j, w.prepared.streams[c]) for j, c in enumerate(ctx) if valid[i, j] and cls[split_stream_id(c)[0]] == mine]
        peers_ref[i] = len(peers)
        for wi, win in enumerate(REL_WINDOWS):
            if win > lp:
                continue
            need = (win + 1) // 2
            bars = np.arange(k - win + 1, k + 1)
            n_own = int(ps.obs[bars].sum())
            own = float(ps.X[bars, 0][ps.obs[bars]].astype(np.float64).sum()) / math.sqrt(max(n_own, 1))
            vals = []
            for _, pc in peers:
                tot, n = 0.0, 0
                for t in bars:                   # the peer's bars inside target bar t that are visible at the as-of
                    sel = (pc.close_time > ps.close_time[t - 1]) & (pc.close_time <= ps.close_time[t]) \
                        & (pc.available <= asof) & pc.obs
                    if sel.any():
                        tot += float(pc.X[sel, 0].astype(np.float64).sum())
                        n += 1
                if n >= need:
                    vals.append(tot / math.sqrt(n))
            if n_own >= need and len(vals) >= REL_MIN_PEERS:
                ref[i, wi] = float(np.clip(own - np.mean(vals), -REL_CLIP, REL_CLIP))
                ok_ref[i, wi] = True
    assert np.array_equal(ok_t.numpy(), ok_ref) and np.array_equal(n_peers.numpy(), peers_ref)
    np.testing.assert_allclose(rel_t.numpy(), ref, atol=2e-5, rtol=0)
    np.testing.assert_allclose(rel_t.numpy(), _np_rel(b, valid), atol=2e-5, rtol=0)       # ... and the batch-array reference
    assert rel_t.shape == (len(items), 4) and not ok_ref[:, 3].any() and (rel_t[:, 3] == 0).all()      # 63 > Lp = 32: inactive
    assert ok_ref[:, :3].any(0).all() and float(np.abs(ref[:, :3]).max()) > 0.5 and (rel_t[~ok_t] == 0).all()
    assert (ref[:, 0] > 0.05).any() and (ref[:, 0] < -0.05).any()                         # signed: both directions exist
    assert [rel_min_obs(x) for x in REL_WINDOWS] == [1, 3, 11, 32] and CLASS_COL == 0
    if world == "gap":                                       # missing bars: some signals are masked
        assert not ok_ref[:, :3].all() and (peers_ref == 3).all()


def test_the_63_bar_window_is_active_when_the_pair_window_holds_it():
    """``data.pair_window=64`` (the default is 128): all four windows are computed, and the matrix row of the 63-bar window
    receives gradient like the others."""
    cfg = load_config(overrides=small_overrides() + V2_DATA + ["data.pair_window=64", "feature.vol_estimator=yang_zhang",
                                                               "feature.extra_scale_features=true"])
    bars, inst = make_async_bars(10, 420, DAY, 3)
    w = build_world(bars, inst, cfg, bar_seconds=DAY)
    assert w.dcfg.pair_window == 64
    b = _nb(w, _its(w, lo_day=300))
    valid = _valid(b)
    tb = batch_to_torch(b, "cpu")
    rel, ok, _ = relative_signals(tb, torch.from_numpy(valid))
    np.testing.assert_allclose(rel.numpy(), _np_rel(b, valid), atol=2e-5, rtol=0)
    assert bool(ok.all()) and float(rel[:, 3].abs().min()) > 0 and float(rel[:, 3].std()) > 0.1
    net = _perturb(_net(w, mode="relational", **POOLED, **ZERO, **REL))
    weight = _set_weight(net)
    with torch.no_grad():
        o = net(tb)
    want, _ = _want_mean(net, b, tb, valid, weight, "fourier", 0.0)
    np.testing.assert_allclose(_moments(o)[1].double().numpy(), want, atol=2e-5, rtol=0)
    net.train()
    _moments(net(tb))[1].square().sum().backward()
    assert float(net.loc_signals.weight.grad.abs().sum(dim=1).min()) > 0          # every window's row, the 63-bar one too


@pytest.mark.parametrize("basis", ["fourier", "termstruct"])
def test_relative_signals_start_exactly_at_the_network_without_them(rel_world, basis):
    w = rel_world
    tb = batch_to_torch(_nb(w, _its(w)), "cpu")
    m = n_psi(basis)
    assert m == {"fourier": 19, "termstruct": 5}[basis]
    for kw in (dict(mode="relational", **POOLED), dict(mode="relational", **POOLED, **ZERO),
               dict(mode="relational", **POOLED, **CROSS), dict(mode="relational", **POOLED, **NOMLP),
               dict(mode="relational", context_dropout=0.3, **POOLED, **CROSS),
               dict(mode="relational", context_fusion=False, **POOLED, **CROSS),
               dict(mode="relational", **SU), dict(mode="relational", loc_mode="structured", **CROSS),
               dict(mode="relational", context_fusion=False, **SU, **ZERO, **CROSS),
               dict(mode="placebo", **POOLED), dict(mode="pooled", **POOLED, **CROSS), dict(mode="self", **POOLED),
               dict(mode="self", **SU, **CROSS), dict(mode="relational", family="B", loc_mode="structured"),
               dict(mode="relational", family="C", loc_mode="structured")):
        if "scale_mlp" in kw:                                # without the element this combination has no context path
            base = _net(w, query_basis=basis, **{**kw, "mode": "self"}).set_mode("relational")
        else:
            base = _net(w, query_basis=basis, **kw)
        net = _net(w, query_basis=basis, **REL, **kw)
        sd_b, sd_n = base.state_dict(), net.state_dict()
        assert set(sd_n) == set(sd_b) | {"loc_signals.weight"} and list(sd_n)[-1] == "loc_signals.weight"
        assert sd_n["loc_signals.weight"].shape == (len(REL_WINDOWS), m) and not bool(sd_n["loc_signals.weight"].any())
        assert all(torch.equal(v, sd_n[k]) for k, v in sd_b.items())                     # nothing else moved (same seed)
        assert net.n_params() == base.n_params() + len(REL_WINDOWS) * m
        assert net.block_param_counts()["loc_signals"] == len(REL_WINDOWS) * m and isinstance(net.loc_signals, LocSignals)
        assert [n for n, _ in net.loc_signals.named_parameters()] == ["weight"] and base.loc_signals is None
        assert net.cfg.to_dict()["loc_signals"] == "relative" and "loc_signals" not in base.cfg.to_dict()
        for training in (False, True):                       # training: the context-dropout mask is the same draw
            base.train(training), net.train(training)
            outs = []
            for n_ in (base, net):
                torch.manual_seed(7)
                with torch.no_grad():
                    outs.append(n_(tb))
            for key in OUT_KEYS:
                assert torch.equal(outs[0][key], outs[1][key]), (kw, training, key)
        assert ("loc_rel_peers" in outs[1]["diag"]) == (kw["mode"] in ("relational", "placebo"))
        assert "loc_rel_peers" not in outs[0]["diag"]


@pytest.mark.parametrize("basis", ["fourier", "termstruct"])
@pytest.mark.parametrize("head", ["pooled", "conditional"])
@pytest.mark.parametrize("cross", [False, True])
def test_mixture_mean_is_the_bounded_sum_of_drift_cross_shift_and_relative_shift(rel_world, basis, head, cross):
    w = rel_world
    b = _nb(w, _its(w))
    tb = batch_to_torch(b, "cpu")
    valid = _valid(b)
    kw = dict(mode="relational", query_basis=basis, **(POOLED if head == "pooled" else SU), **(CROSS if cross else {}))
    net = _perturb(_net(w, **REL, **kw), drift=0.05)
    weight = _set_weight(net)
    assert weight.shape == (4, n_psi(basis))
    with torch.no_grad():
        o = net(tb)
        loc_t, diag = net.loc_signals(tb, torch.from_numpy(valid))
    want, loc_rel = _want_mean(net, b, tb, valid, weight, basis, 0.05)
    _, mean, var = _moments(o)
    np.testing.assert_allclose(mean.double().numpy(), want, atol=2e-5, rtol=0)
    np.testing.assert_allclose(loc_t.double().numpy(), loc_rel, atol=2e-5, rtol=0)
    assert float(np.abs(loc_rel).max()) > 0.1 and float(np.abs(loc_rel).min(axis=1).max()) > 0     # active, per query
    assert torch.allclose(var, torch.ones_like(var), atol=1e-5)                       # the head still is shape only
    assert torch.equal(o["diag"]["loc_rel_peers"], diag["loc_rel_peers"]) and int(diag["loc_rel_peers"].min()) == 4
    # the element moves the location and nothing else: logits / sigma / scale are those of the network with a zero matrix
    off = copy.deepcopy(net)
    with torch.no_grad():
        off.loc_signals.weight.zero_()
        o0 = off(tb)
    for key in ("logits", "sigma", "scale_mult"):
        assert torch.equal(o0[key], o[key]), key
    assert float((o0["mu"] - o["mu"]).abs().max()) > 0.05
    # zero drift: the same formula without the drift term
    zero = _perturb(_net(w, **REL, **ZERO, **kw))
    wz = _set_weight(zero, seed=3)
    with torch.no_grad():
        oz = zero(tb)
    want_z, _ = _want_mean(zero, b, tb, valid, wz, basis, 0.0)
    np.testing.assert_allclose(_moments(oz)[1].double().numpy(), want_z, atol=2e-5, rtol=0)
    # the soft bound is applied to the sum: a huge matrix cannot push the mean beyond mu_bound
    with torch.no_grad():
        zero.loc_signals.weight.mul_(1e4)
        big = _moments(zero(tb))[1]
    assert float(big.abs().max()) <= zero.cfg.mu_bound + 1e-4 and float(big.abs().max()) > 0.9 * zero.cfg.mu_bound


@pytest.mark.parametrize("basis", ["fourier", "termstruct"])
def test_sign_of_the_mean_follows_the_sign_of_the_relative_return(rel_world, basis):
    """Reversal (negative coefficient): a target that outran its peers gets a NEGATIVE mean and P(up) < 0.5, a target
    that lagged them a positive mean -- both in the same batch; the opposite coefficient gives the opposite signs."""
    w = rel_world
    b = _nb(w, _its(w))
    tb = batch_to_torch(b, "cpu")
    rel5 = _np_rel(b, _valid(b))[:, 1]
    up, dn = rel5 > 0.05, rel5 < -0.05
    assert up.sum() >= 5 and dn.sum() >= 5
    const = 0 if basis == "termstruct" else n_psi(basis) - 1               # the constant column of psi
    net = _net(w, mode="relational", query_basis=basis, **POOLED, **ZERO, **REL)
    for coef in (-1.0, 1.0):
        with torch.no_grad():
            net.loc_signals.weight.zero_()
            net.loc_signals.weight[1, const] = coef                         # beta_5(d, h) = coef for every query
            o = net(tb)
        _, mean, _ = _moments(o)
        mean = mean.numpy()
        p_up = D.gmm_prob_above_np(o["logits"].double().numpy(), o["mu"].double().numpy(), o["sigma"].double().numpy(),
                                   np.zeros(mean.shape))
        np.testing.assert_allclose(mean, 3.0 * np.tanh(coef * rel5[:, None] / 3.0) * np.ones((1, len(D_Q))), atol=1e-5)
        neg, pos = (up, dn) if coef < 0 else (dn, up)
        assert (mean[neg] < -0.04).all() and (p_up[neg] < 0.5).all()
        assert (mean[pos] > 0.04).all() and (p_up[pos] > 0.5).all()
        clear = np.abs(mean) > 1e-3
        assert (np.sign(mean[clear]) == np.sign(p_up[clear] - 0.5)).all()    # symmetric start shape: one sign for both


def test_signals_never_read_data_that_is_not_visible_at_the_asof():
    """One peer publishes 0.75 bar late.  At the targets' close T its bar that closed at T is NOT visible: changing it (and
    every bar of every stream that becomes available after T) leaves every output bit-identical.  Its bar that closed one
    bar earlier IS visible: changing it changes the 5 / 21 bar signals by exactly the recomputed amount, and not the 1-bar
    signal (whose only bar of that peer is the invisible one)."""
    bars, inst = make_async_bars(10, 420, DAY, 3)
    ids = [r["instrument_id"] for r in inst["instruments"]]
    sids, group = inst["truth"]["sids"], inst["truth"]["group"]
    lag = 2                                                  # a venue-A (class "equity") stream
    assert group[lag] == 0
    m = (bars["instrument_id"] == ids[lag]).to_numpy()
    for c in ("available_at", "received_at"):
        bars.loc[m, c] = bars.loc[m, c] + 3 * DAY_NS // 4
    t_asof = inst["truth"]["t0_ns"] + 300 * DAY_NS          # a close of venue A

    def scale_bar(frame, close_ns, factor):
        f = frame.copy()
        hit = ((f["instrument_id"] == ids[lag]) & (f["bar_close"] == close_ns)).to_numpy()
        assert hit.sum() == 1
        for c in ("open", "high", "low", "close"):
            f.loc[hit, c] = f.loc[hit, c] * factor
        return f

    def world_of(frame):
        return build_world(frame, inst, _world_cfg(), bar_seconds=DAY)

    w = world_of(bars)
    targets = [s for i, s in enumerate(sids) if group[i] == 0 and i != lag]
    items = []
    for s in sorted(targets):
        ps = w.prepared.streams[s]
        k = int(np.searchsorted(ps.available, t_asof, side="right")) - 1
        assert int(ps.close_time[k]) == t_asof
        items.append((s, k, t_asof))
    j_lag = sorted(w.panel.context_streams).index(sids[lag])
    lp = w.dcfg.pair_window
    b = _nb(w, items)
    valid = _valid(b)
    assert valid[:, j_lag].all() and not b["pair_obs"][:, j_lag, lp - 1].any() and b["pair_obs"][:, j_lag, lp - 2].all()
    for i in range(len(items)):                              # the three punctual peers' last bar is there
        others = [j for j in range(valid.shape[1]) if j != j_lag and valid[i, j] and b["ctx_cat"][i, j, 0] == b["tgt_cat"][i, 0]]
        assert len(others) == 3 and b["pair_obs"][i, others, lp - 1].all()
    tb = batch_to_torch(b, "cpu")
    nets = [_net(w, mode="relational", **POOLED, **ZERO, **REL),
            _net(w, mode="relational", query_basis="termstruct", **POOLED, **REL, **CROSS),
            _net(w, mode="relational", context_fusion=False, **SU, **REL, **CROSS)]
    for n_ in nets:
        _perturb(n_)
        _set_weight(n_)
    with torch.no_grad():
        outs = [n_(tb) for n_ in nets]
    rel = _np_rel(b, valid)
    assert float(np.abs(rel[:, :3]).min()) > 0

    # (1) not visible at T: the late peer's bar that closed at T, and everything that becomes available after T
    hidden = _tamper(scale_bar(bars, t_asof, 1.08), t_asof + 1, drop=False)
    changed = (hidden[["open", "high", "low", "close"]].to_numpy() != bars[["open", "high", "low", "close"]].to_numpy()).any(1)
    assert changed.sum() > 1000 and (bars["available_at"].to_numpy()[changed] > t_asof).all()
    assert ((bars["bar_close"] == t_asof) & (bars["instrument_id"] == ids[lag])).to_numpy()[changed].any()
    w_h = world_of(hidden)
    b_h = _nb(w_h, items)
    for key in ("pair_z", "pair_obs", "tgt_pair_z", "tgt_pair_obs", "ctx_cat", "tgt_cat", "ctx_valid", "ctx_mask", "tgt_x",
                "ctx_x", "ctx_scale_state", "ctx_dt") + FRESH_KEYS:
        np.testing.assert_array_equal(b_h[key], b[key], err_msg=key)
    tb_h = batch_to_torch(b_h, "cpu")
    with torch.no_grad():
        for n_, o in zip(nets, outs):
            o_h = n_(tb_h)
            for key in OUT_KEYS:
                assert torch.equal(o_h[key], o[key]), key
    # ... and the physically truncated data (nothing available after T exists) gives the same signals
    cut = trainer.truncate_prepared(w.prepared, t_asof + 1)
    b_c = build_batch(cut, items, w.panel, D_Q, H_Q, w.dcfg, exit_before_ns=None, with_labels=False)
    np.testing.assert_array_equal(_np_rel(b_c, _valid(b_c)), rel)

    # (2) visible at T: the late peer's bar that closed one bar before T (available at T - 0.25 bar)
    w_v = world_of(scale_bar(bars, t_asof - DAY_NS, math.exp(0.03)))
    b_v = _nb(w_v, items)
    valid_v = _valid(b_v)
    diff = np.argwhere(b_v["pair_z"] != b["pair_z"])
    assert len(diff) == len(items) and (diff[:, 1] == j_lag).all() and (diff[:, 2] == lp - 2).all()
    np.testing.assert_array_equal(b_v["pair_obs"], b["pair_obs"])
    np.testing.assert_array_equal(b_v["tgt_pair_z"], b["tgt_pair_z"])
    rel_v = _np_rel(b_v, valid_v)
    dz = (b_v["pair_z"][:, j_lag, lp - 2] - b["pair_z"][:, j_lag, lp - 2]).astype(np.float64)
    assert (dz > 1.0).all()                                  # a +3 % bar is a move of a few standard deviations
    np.testing.assert_array_equal(rel_v[:, 0], rel[:, 0])                     # the 1-bar signal never saw that peer bar
    # 5 bars: the late peer has 4 visible bars -> its value moves by dz / sqrt(4); it is one of 4 peers
    np.testing.assert_allclose(rel_v[:, 1] - rel[:, 1], -dz / math.sqrt(4) / 4, atol=1e-6)
    np.testing.assert_allclose(rel_v[:, 2] - rel[:, 2], -dz / math.sqrt(20) / 4, atol=1e-6)
    tb_v = batch_to_torch(b_v, "cpu")
    rel_t, _, _ = relative_signals(tb_v, torch.from_numpy(valid_v))
    np.testing.assert_allclose(rel_t.numpy(), rel_v, atol=2e-5, rtol=0)
    net = nets[0]                                            # pooled head, zero drift: mean = bounded(loc_rel)
    with torch.no_grad():
        o_v = net(tb_v)
    want, _ = _want_mean(net, b_v, tb_v, valid_v, net.loc_signals.weight.detach().double().numpy(), "fourier", 0.0)
    np.testing.assert_allclose(_moments(o_v)[1].double().numpy(), want, atol=2e-5, rtol=0)
    assert float((_moments(o_v)[1] - _moments(outs[0])[1]).abs().max()) > 1e-2


def test_self_and_pooled_modes_are_the_network_without_the_element_and_read_no_context_array(rel_world):
    w = rel_world
    items = _its(w)
    b = _nb(w, items)
    tb = batch_to_torch(b, "cpu")
    g = torch.Generator().manual_seed(5)
    scr = dict(tb)                                           # every context array changed (also the class codes)
    for key in ("ctx_x", "ctx_q", "ctx_dt", "ctx_bar", "pair_z", "ctx_scale_state") + FRESH_KEYS:
        scr[key] = torch.randn(tb[key].shape, generator=g) * 3
    for key in ("ctx_mask", "ctx_valid", "pair_obs", "econ_excl"):
        scr[key] = ~tb[key]
    scr["ctx_cat"] = tb["ctx_cat"].flip(1)
    bare = {k: v for k, v in tb.items() if not k.startswith(("ctx_", "pair_", "fresh_", "econ_"))}      # no context key at all
    assert {"tgt_pair_z", "tgt_pair_obs", "tgt_cat"} <= set(bare) and not (set(bare) & set(CTX_NEED_KEYS))
    reduced = batch_to_torch(_nb(w, items, need=SELF_NEED), "cpu")
    for kw in (dict(**POOLED), dict(**POOLED, **ZERO), dict(**POOLED, **CROSS), dict(**SU, **CROSS)):
        base = _perturb(_net(w, mode="self", **kw))
        net = _net(w, mode="self", **REL, **kw)
        net.load_state_dict({**base.state_dict(), "loc_signals.weight": net.loc_signals.weight})
        _set_weight(net, scale=2.0)                          # a matrix that would move every mean
        assert net.batch_need() == SELF_NEED == frozenset()
        with torch.no_grad():
            want = base(tb)
            for name, other in (("same", tb), ("scrambled", scr), ("no context keys", bare), ("reduced", reduced)):
                got = net(other)
                for key in OUT_KEYS:
                    assert torch.equal(got[key], want[key]), (kw, name, key)
                assert "loc_rel_peers" not in got["diag"] and got["diag"]["selection_method"] == "self"
            # 'pooled' mode = masked means only: the element is off like the cross channel (pair statistics)
            expected_pooled, gp = base.set_mode("pooled")(tb), net.set_mode("pooled")(tb)
            for key in OUT_KEYS:
                assert torch.equal(gp[key], expected_pooled[key]), (kw, "pooled", key)
            tbp = dict(tb)                                   # other pair series / class codes: still the twin network
            tbp["pair_z"] = torch.roll(tb["pair_z"], 1, dims=-1)
            tbp["ctx_cat"] = tb["ctx_cat"].flip(1)
            assert torch.equal(net(tbp)["mu"], base(tbp)["mu"]) and "loc_rel_peers" not in gp["diag"]
            # relational: now the element is run and does move the mean
            rel_out = net.set_mode("relational")(tb)
            assert float((rel_out["mu"] - base.set_mode("relational")(tb)["mu"]).abs().max()) > 0.1
        with pytest.raises(KeyError):                        # ... and a batch without the context arrays cannot serve it
            net(bare)


def test_order_invariance_variable_n_and_rows_without_peers(rel_world):
    w = rel_world
    b = _nb(w, _its(w))
    tb = batch_to_torch(b, "cpu")
    valid = torch.from_numpy(_valid(b))
    net = _perturb(_net(w, mode="relational", **POOLED, **REL, **CROSS))
    _set_weight(net)
    ctx_keys = ("ctx_x", "ctx_mask", "ctx_valid", "ctx_q", "ctx_cat", "ctx_dt", "ctx_bar", "pair_z", "pair_obs", "econ_excl",
                "ctx_scale_state") + FRESH_KEYS
    perm = torch.randperm(valid.shape[1], generator=torch.Generator().manual_seed(1))
    tb_p = dict(tb)
    for key in ctx_keys:
        tb_p[key] = tb[key][:, perm]
    with torch.no_grad():
        o, o_p = net(tb), net(tb_p)
        rel, ok, n_peers = relative_signals(tb, valid)
        rel_p, ok_p, n_p = relative_signals(tb_p, valid[:, perm])
    assert torch.allclose(rel, rel_p, atol=1e-5, rtol=0) and torch.equal(ok, ok_p) and torch.equal(n_peers, n_p)
    for key in OUT_KEYS:
        assert torch.allclose(o[key], o_p[key], atol=2e-5, rtol=1e-5), key
    # variable N: the invalid slots removed altogether, or blank slots appended -- the same signals
    keep = valid.any(0)
    tb_s = dict(tb)
    for key in ctx_keys:
        tb_s[key] = tb[key][:, keep]
    tb_x = dict(tb)
    for key in ctx_keys:
        pad = torch.zeros((tb[key].shape[0], 3) + tuple(tb[key].shape[2:]), dtype=tb[key].dtype)
        tb_x[key] = torch.cat([tb[key], pad], dim=1)
    with torch.no_grad():
        for other, v in ((tb_s, valid[:, keep]), (tb_x, torch.cat([valid, torch.zeros(len(valid), 3, dtype=torch.bool)], 1))):
            r2, ok2, n2 = relative_signals(other, v)
            assert torch.allclose(r2, rel, atol=1e-5, rtol=0) and torch.equal(ok2, ok) and torch.equal(n2, n_peers)
            assert torch.allclose(net(other)["mu"], o["mu"], atol=2e-5, rtol=1e-5)
    # no valid context at all (also N = 0): the contribution is exactly 0 and garbage in the pair arrays is never read
    none = dict(tb)
    none["ctx_valid"] = torch.zeros_like(tb["ctx_valid"])
    junk = dict(none)
    junk["pair_z"] = torch.randn(tb["pair_z"].shape, generator=torch.Generator().manual_seed(2)) * 5
    junk["pair_obs"] = torch.ones_like(tb["pair_obs"])
    empty = dict(tb)
    for key in ctx_keys:
        empty[key] = tb[key][:, :0]
    twin = _net(w, mode="relational", **POOLED, **CROSS)     # the same network without the element
    twin.load_state_dict({k: v for k, v in net.state_dict().items() if k != "loc_signals.weight"})
    with torch.no_grad():
        for other in (none, junk, empty):
            v0 = torch.zeros(other["ctx_valid"].shape, dtype=torch.bool)
            loc, diag = net.loc_signals(other, v0)
            assert loc.shape == tb["queries"].shape[:2] and not bool(loc.any()) and int(diag["loc_rel_peers"].max()) == 0
            got, want = net(other), twin(other)
            for key in OUT_KEYS:
                assert torch.equal(got[key], want[key]), key
            assert int(got["diag"]["n_pooled"].max()) == 0
    # fewer than REL_MIN_PEERS same-class peers: exactly 0 for that row, whatever the others hold
    one = valid.clone()
    cls_t, cls_c = tb["tgt_cat"][:, 0], tb["ctx_cat"][..., 0]
    same = one & (cls_c == cls_t.unsqueeze(1))
    first = same.float().argmax(1)
    one[same] = False
    one[torch.arange(len(one)), first] = True                # every row keeps exactly one same-class peer
    with torch.no_grad():
        r1, ok1, n1 = relative_signals(tb, one)
        loc1, _ = net.loc_signals(tb, one)
    assert REL_MIN_PEERS == 2 and (n1 == 1).all() and not bool(ok1.any()) and not bool(r1.any()) and not bool(loc1.any())


def test_only_valid_peers_of_the_targets_own_known_class_enter_the_peer_mean(rel_world):
    w = rel_world
    b = _nb(w, _its(w))
    tb = batch_to_torch(b, "cpu")
    valid = torch.from_numpy(_valid(b))
    cls_t, cls_c = tb["tgt_cat"][:, 0], tb["ctx_cat"][..., 0]
    assert set(cls_t.tolist()) == {1, 2} and set(cls_c[valid].tolist()) == {1, 2} and (cls_c[~valid] == 0).all()
    same = valid & (cls_c == cls_t.unsqueeze(1))
    other = valid & ~same
    assert (same.sum(1) == 4).all() and (other.sum(1) == 5).all()
    rel, ok, n_peers = relative_signals(tb, valid)
    assert (n_peers == 4).all() and bool(ok[:, :3].all())
    # contexts of the other class, invalid slots and unobserved entries may hold anything
    g = torch.Generator().manual_seed(3)
    junk = dict(tb)
    noise = torch.randn(tb["pair_z"].shape, generator=g) * 4
    junk["pair_z"] = torch.where(same.unsqueeze(-1) & tb["pair_obs"], tb["pair_z"], noise)
    junk["pair_obs"] = torch.where(same.unsqueeze(-1), tb["pair_obs"], torch.ones_like(tb["pair_obs"]))
    r_j, ok_j, n_j = relative_signals(junk, valid)
    assert torch.equal(r_j, rel) and torch.equal(ok_j, ok) and torch.equal(n_j, n_peers)
    # a peer that moves to the other class leaves the mean; one that joins enters it (numpy reference on the new codes)
    moved = dict(tb)
    cat = tb["ctx_cat"].clone()
    j_out, j_in = same.float().argmax(1), other.float().argmax(1)
    rows = torch.arange(len(cat))
    cat[rows, j_out, 0] = 3 - cls_t
    cat[rows, j_in, 0] = cls_t
    moved["ctx_cat"] = cat
    r_m, _, n_m = relative_signals(moved, valid)
    b_m = dict(b)
    b_m["ctx_cat"] = cat.numpy()
    np.testing.assert_allclose(r_m.numpy(), _np_rel(b_m, valid.numpy()), atol=2e-5, rtol=0)
    assert (n_m == 4).all() and float((r_m - rel).abs()[:, :3].mean()) > 0.05
    # the same peer made invalid by the forward mask leaves the mean as well
    dropped = valid.clone()
    dropped[rows, j_out] = False
    r_d, _, n_d = relative_signals(tb, dropped)
    np.testing.assert_allclose(r_d.numpy(), _np_rel(b, dropped.numpy()), atol=2e-5, rtol=0)
    assert (n_d == 3).all() and float((r_d - rel).abs()[:, :3].mean()) > 0.05
    # UNKNOWN (code 0) never matches -- not even UNKNOWN: a target of unknown class, or peers of unknown class, give 0
    unk_t = dict(tb)
    unk_t["tgt_cat"] = tb["tgt_cat"].clone()
    unk_t["tgt_cat"][:, 0] = 0
    unk_all = dict(unk_t)
    unk_all["ctx_cat"] = torch.zeros_like(tb["ctx_cat"])
    unk_c = dict(tb)
    unk_c["ctx_cat"] = torch.zeros_like(tb["ctx_cat"])
    for other_tb in (unk_t, unk_all, unk_c):
        r_u, ok_u, n_u = relative_signals(other_tb, valid)
        assert not bool(r_u.any()) and not bool(ok_u.any()) and int(n_u.max()) == 0
    # the other categorical columns are never read, and no instrument identity exists in the inputs of the function
    cols = dict(tb)
    cols["ctx_cat"] = tb["ctx_cat"].clone()
    cols["ctx_cat"][..., 1:] += 5
    cols["tgt_cat"] = tb["tgt_cat"].clone()
    cols["tgt_cat"][:, 1:] += 7
    assert torch.equal(relative_signals(cols, valid)[0], rel)
    minimal = {k: tb[k] for k in ("pair_z", "pair_obs", "tgt_pair_z", "tgt_pair_obs", "tgt_cat", "ctx_cat")}
    assert torch.equal(relative_signals(minimal, valid)[0], rel)
    # the clip bound
    huge = dict(tb)
    huge["tgt_pair_z"] = tb["tgt_pair_z"] + 100.0
    r_h, _, _ = relative_signals(huge, valid)
    assert float(r_h[:, :3].max()) == REL_CLIP and float(r_h.abs().max()) == REL_CLIP


def test_parameter_counts_are_equal_across_modes_and_the_matrix_receives_gradient(rel_world):
    w = rel_world
    tb = batch_to_torch(_nb(w, _its(w)), "cpu")
    for kw in (dict(**POOLED, **ZERO, **REL), dict(**POOLED, **REL, **CROSS), dict(query_basis="termstruct", **POOLED, **REL),
               dict(**SU, **REL, **CROSS), dict(**SU, **ZERO)):
        counts = {m: Net(_net_cfg(w, mode=m, **kw), lookback=w.dcfg.lookback).n_params() for m in MODES}
        assert len(set(counts.values())) == 1, (kw, counts)
        if kw.get("cross_channel"):
            assert Net(_net_cfg(w, context_fusion=False, **kw), lookback=w.dcfg.lookback).n_params() == counts["self"]
    assert Net(_net_cfg(w, mode="self", **POOLED, **ZERO, **REL)).n_params() == 2189 - 1 + 4 * 19
    assert Net(_net_cfg(w, mode="self", query_basis="termstruct", **POOLED, **REL)).n_params() == 1656 + 4 * 5
    assert Net(_net_cfg(w, **POOLED, **NOMLP, **ZERO, **REL, query_basis="termstruct")).n_params() == 9 * 6 + 75 + 20 == 149
    z = torch.linspace(-2.0, 2.0, tb["tgt_x"].shape[0]).unsqueeze(-1).expand(tb["queries"].shape[:2])

    def grads(mode, **kw):
        net = Net(_net_cfg(w, mode=mode, **kw), lookback=w.dcfg.lookback).train()
        out = net(tb)
        wgt = torch.softmax(out["logits"], -1)
        nll = -torch.logsumexp(torch.log(wgt) - 0.5 * ((z.unsqueeze(-1) - out["mu"]) / out["sigma"]) ** 2
                               - torch.log(out["sigma"]), dim=-1) + torch.log(out["scale_mult"])
        nll.mean().backward()
        return {k: p.grad for k, p in net.named_parameters()}

    for kw in (dict(**POOLED, **ZERO, **REL), dict(**SU, **REL, **CROSS)):
        g = grads("relational", **kw)
        assert all(bool(torch.isfinite(v).all()) for v in g.values() if v is not None)
        gw = g["loc_signals.weight"]                         # zero-initialised, but its gradient is not zero
        assert float(gw[:3].abs().sum(dim=1).min()) > 0 and not bool(gw[3].any())             # 63 > Lp: an inert row
        assert grads("self", **kw)["loc_signals.weight"] is None                              # never touched in self mode


def test_placebo_batches_feed_the_element_with_the_donor_context(rel_world):
    w = rel_world
    lo = w.truth["t0_ns"] + 330 * DAY_NS
    items = anchors(w.prepared, w.panel, lo, lo + 30 * DAY_NS, mode="event", event_max=1)[:40]
    pb = _nb(w, items, placebo=True, rng=np.random.default_rng(1), split_start_ns=w.truth["t0_ns"] + 50 * DAY_NS)
    kept = [it for i, it in enumerate(items) if i not in set(pb["meta"]["placebo_dropped"])]
    real = _nb(w, kept)
    assert len(kept) > 10 and (pb["placebo_asof"] > 0).all() and (pb["placebo_asof"] < pb["asof"]).all()
    np.testing.assert_array_equal(pb["tgt_pair_z"], real["tgt_pair_z"])       # the target side stays at the real as-of
    assert not np.array_equal(pb["pair_z"], real["pair_z"])                   # the peers come from the donor time
    assert batch_need(_net_cfg(w, mode="placebo", **POOLED, **REL)) is None
    assert batch_need(_net_cfg(w, **POOLED, **REL), placebo=True) is None     # placebo batches are always full
    net = _perturb(_net(w, mode="placebo", **POOLED, **ZERO, **REL))
    weight = _set_weight(net)
    tp, tr = batch_to_torch(pb, "cpu"), batch_to_torch(real, "cpu")
    with torch.no_grad():
        o_p, o_r = net(tp), net(tr)
    for o, bb, tb in ((o_p, pb, tp), (o_r, real, tr)):       # the same formula on whichever context the batch carries
        want, _ = _want_mean(net, bb, tb, _valid(bb), weight, "fourier", 0.0)
        np.testing.assert_allclose(_moments(o)[1].double().numpy(), want, atol=2e-5, rtol=0)
    rel_p, rel_r = _np_rel(pb, _valid(pb)), _np_rel(real, _valid(real))
    assert float(np.abs(rel_p - rel_r)[:, :3].mean()) > 0.05                  # own return (real) minus donor-time peers
    assert float((o_p["mu"] - o_r["mu"]).abs().max()) > 0.05 and bool(torch.isfinite(o_p["mu"]).all())


# ===================================================================================================== reduced batches
LOC_NEED = {
    "pooled": (dict(**POOLED, **ZERO, **REL, context_dropout=0.3), POOLED_HEAD_NEED | {"ctx_scale_state"} | LOC_SIGNALS_NEED,
               "pool_all"),
    "pooled+cross": (dict(**POOLED, **REL, **CROSS, context_dropout=0.3), CROSS_ONLY_NEED | {"ctx_scale_state"} | {"ctx_cat"},
                     "pool_all"),
    "pooled+cross-only": (dict(context_fusion=False, query_basis="termstruct", **POOLED, **REL, **CROSS),
                          CROSS_ONLY_NEED | {"ctx_cat"}, "cross_only"),
    "pooled+no-mlp": (dict(**POOLED, **NOMLP, **ZERO, **REL), POOLED_HEAD_NEED | LOC_SIGNALS_NEED, "pool_all"),
    "conditional+cross-only": (dict(context_fusion=False, **SU, **ZERO, **REL, **CROSS, context_dropout=0.3),
                               CROSS_ONLY_NEED | {"ctx_cat"}, "cross_only"),
}


def test_batch_need_names_the_pair_series_and_class_codes_only_where_the_element_runs(rel_world):
    w = rel_world
    for name, (kw, need, _) in LOC_NEED.items():
        cfg = _net_cfg(w, **kw)
        assert batch_need(cfg) == frozenset(need) and LOC_SIGNALS_NEED <= batch_need(cfg), name
        assert not ({"ctx_x", "ctx_mask", "ctx_q"} & batch_need(cfg)) and batch_need(cfg) <= set(CTX_NEED_KEYS), name
        assert batch_need(cfg, "self") == SELF_NEED and batch_need(cfg, "placebo") is None
        assert batch_need(cfg, placebo=True) is None
        off = _net_cfg(w, **{k: v for k, v in kw.items() if k != "loc_signals"}, **(
            {"mode": "self"} if "scale_mlp" in kw else {}))
        assert "ctx_cat" not in (batch_need(off, "relational") or {"ctx_x"}), name            # nothing unneeded is built
    # 'pooled' mode: the element is off, so its arrays are not asked for; the conditional fusion network reads everything
    assert batch_need(_net_cfg(w, mode="pooled", **POOLED, **REL)) == POOLED_HEAD_NEED | {"ctx_scale_state"}
    assert batch_need(_net_cfg(w, mode="pooled", **POOLED, **REL, **CROSS)) == POOLED_HEAD_NEED | {"ctx_scale_state"}
    assert batch_need(_net_cfg(w, **SU, **REL)) is None and batch_need(_net_cfg(w, **SU, **REL, **CROSS)) is None
    net = Net(_net_cfg(w, **POOLED, **ZERO, **REL), lookback=w.dcfg.lookback)
    assert net.batch_need() == POOLED_HEAD_NEED | {"ctx_scale_state"} | LOC_SIGNALS_NEED
    assert net.set_mode("self").batch_need() == SELF_NEED and net.set_mode("pooled").batch_need() == POOLED_HEAD_NEED | {
        "ctx_scale_state"}
    rel_m = Member(None, art.KIND_NET, net=net.set_mode("relational"))
    plain = Member(None, art.KIND_NET, net=Net(_net_cfg(w, **POOLED), lookback=w.dcfg.lookback))
    assert members_batch_need([plain]) == POOLED_HEAD_NEED | {"ctx_scale_state"}
    assert members_batch_need([plain, rel_m]) == POOLED_HEAD_NEED | {"ctx_scale_state"} | LOC_SIGNALS_NEED
    assert members_batch_need([rel_m], placebo=True) is None


@pytest.mark.parametrize("variant", sorted(LOC_NEED))
@pytest.mark.parametrize("world", ["async", "gap"])
def test_outputs_and_diagnostics_are_identical_from_the_reduced_batch(variant, world, rel_world, gap_world):
    w = rel_world if world == "async" else gap_world
    kw, expect, method = LOC_NEED[variant]
    net = _perturb(_net(w, seed=1, **kw))
    _set_weight(net)
    need = net.batch_need()
    assert need == frozenset(expect)
    items = _its(w, lo_day=240, n_days=40, n=60, mode="event" if world == "async" else "target_close")
    kws = dict(exit_before_ns=None, with_labels=False, augment=True)
    full = build_batch(w.prepared, items, w.panel, D_Q, H_Q, w.dcfg, rng=np.random.default_rng(4), **kws)
    red = build_batch(w.prepared, items, w.panel, D_Q, H_Q, w.dcfg, rng=np.random.default_rng(4), need=need, **kws)
    assert "ctx_x" not in red and "ctx_mask" not in red and "ctx_q" not in red and "ctx_cat" in red
    np.testing.assert_array_equal(red["ctx_cat"], full["ctx_cat"])
    tf, tr = batch_to_torch(full, "cpu"), batch_to_torch(red, "cpu")
    for training in (True, False):           # training: the context-dropout mask draws from the torch RNG
        net.train(training)
        outs, states = [], []
        for tb in (tf, tr):
            torch.manual_seed(5)
            with torch.no_grad():
                outs.append(net(tb))
            states.append(torch.get_rng_state())
        for key in OUT_KEYS:
            assert torch.equal(outs[0][key], outs[1][key]), (variant, training, key)
        assert sorted(outs[0]["diag"]) == sorted(outs[1]["diag"]) and torch.equal(states[0], states[1])
        for key in ("n_pooled", "n_attended", "loc_rel_peers"):
            assert torch.equal(outs[0]["diag"][key], outs[1]["diag"][key]), key
        assert outs[0]["diag"]["selection_method"] == method
    ref = outs[1]                            # eval mode, reduced batch
    assert int(ref["diag"]["loc_rel_peers"].max()) >= REL_MIN_PEERS
    with torch.no_grad():                    # ... and the reduced batch carries what the element reads
        for key, change in (("pair_z", lambda t: torch.roll(t, 1, dims=-1)), ("pair_obs", lambda t: torch.zeros_like(t)),
                            ("ctx_cat", lambda t: torch.zeros_like(t))):
            other = dict(tr)
            other[key] = change(tr[key])
            assert not torch.equal(net(other)["mu"], ref["mu"]), key
        if net.cross is None:                # without the channel nothing else reads the pair series: no peers, no shift
            other = dict(tr)
            other["ctx_cat"] = torch.zeros_like(tr["ctx_cat"])
            twin = copy.deepcopy(net)
            twin.loc_signals.weight.zero_()
            assert torch.equal(net(other)["mu"], twin(tr)["mu"])


E2E_T = dict(net__loc_mode="structured", net__head_scale="unit", net__head_shape="pooled", net__loc_signals="relative")
E2E = {
    # the measurement configuration: pooled head, zero drift, relative signals, no cross channel; context dropout on
    "pooled_zero_rel": (dict(net__drift_mode="zero", net__cross_channel=False, net__scale_pool_stats=["mean"],
                             net__context_dropout=0.1, train__ema_decay=0.9, **E2E_T),
                        frozenset(POOLED_HEAD_NEED | {"ctx_scale_state"} | LOC_SIGNALS_NEED)),
    # with the cross channel, cross-only (the scale pool sees the target alone)
    "pooled_cross_only_rel": (dict(net__context_fusion=False, net__context_dropout=0.1, **E2E_T),
                              frozenset(CROSS_ONLY_NEED | {"ctx_cat"})),
    # self: the element is configured and never run
    "self_rel": (dict(mode="self", net__drift_mode="zero", **E2E_T), frozenset({"ctx_valid"})),
}


@pytest.mark.parametrize("case", sorted(E2E))
def test_training_evaluation_and_api_are_bit_identical_with_and_without_the_reduced_path(case, rel_store, tmp_path, monkeypatch):
    store, _ = rel_store
    kw, expect_ctx = E2E[case]
    cfg = _train_cfg(epochs=2, shape=PILOT_V2, **kw)
    runs, calls = _train_twice(cfg, tmp_path, store, monkeypatch)
    calls_f, calls_a = runs["full"][1], runs["auto"][1]
    assert len(calls_f) == len(calls_a) > 10 and all(c[1] is None and "ctx_x" in c[2] for c in calls_f)
    assert all(c[1] is not None and c[2] == expect_ctx for c in calls_a), calls_a[0]      # every batch was a reduced one
    assert not any("ctx_x" in c[2] or "ctx_mask" in c[2] for c in calls_a)
    _assert_same_run(tmp_path, runs)
    tab, _ = _assert_same_outputs(cfg, tmp_path, store, monkeypatch, calls, expect_ctx)
    a = art.load_artifact(tmp_path / "auto" / "model.rmf")
    weight = np.asarray(a.tensors[[k for k in a.tensors if k.endswith("loc_signals.weight")][0]])
    if case == "self_rel":                   # self isolation, end to end: no context array was built, the matrix never moved
        assert set(tab.column("selection_method").to_pylist()) == {"self"} and not weight.any()
        assert all(c[1] == SELF_NEED for c in calls_a)
    else:
        assert max(tab.column("n_context_pooled").to_pylist()) > 0 and np.abs(weight[:3]).max(axis=1).min() > 0
        assert not weight[3].any()           # Lp = 32: the 63-bar window is inactive and its row never receives gradient


# ===================================================================================================== training / artifacts / API
T_SU = dict(net__loc_mode="structured", net__head_scale="unit")
T_POOLED = dict(net__head_shape="pooled", **T_SU)
T_NOX = dict(net__cross_channel=False, net__scale_pool_stats=["mean"])
T_REL = dict(net__loc_signals="relative")
T_ZERO = dict(net__drift_mode="zero")
ELEMENTS = {
    "pooled+zero+rel": dict(**T_POOLED, **T_ZERO, **T_REL, **T_NOX),
    "pooled+free+rel+cross+ema+termstruct": dict(net__query_basis="termstruct", train__ema_decay=0.9, net__context_dropout=0.1,
                                                 **T_POOLED, **T_REL),
    "cond+zero+rel+cross_only": dict(net__context_fusion=False, **T_SU, **T_ZERO, **T_REL),
    "cond+rel+fusion+ema": dict(net__loc_mode="structured", train__ema_decay=0.9, **T_REL),
    "cond+zero": dict(net__loc_mode="structured", **T_ZERO),
    "pooled+zero+self": dict(mode="self", **T_POOLED, **T_ZERO),
    "pooled+nomlp+zero+rel+termstruct": dict(net__scale_skip="termstruct", net__scale_mlp=False, net__query_basis="termstruct",
                                             **T_POOLED, **T_ZERO, **T_REL, **T_NOX),
    "pooled+rel+placebo": dict(mode="placebo", **T_POOLED, **T_REL, **T_NOX),
}


@pytest.mark.parametrize("name", sorted(ELEMENTS))
def test_each_combination_trains_saves_reloads_predicts_and_writes_records(rel_store, tmp_path, name):
    store, truth = rel_store
    kw = ELEMENTS[name]
    cfg = _train_cfg(epochs=1, shape=PILOT_V2, **kw)
    rep = trainer.train(cfg, tmp_path / "run", device="cpu", weights=WEIGHTS, store=store)
    assert rep["epochs_run"] == 1 and all(np.isfinite(h["train_loss"]) and np.isfinite(h["selection_score"]) for h in rep["history"])
    a = art.load_artifact(tmp_path / "run" / "model.rmf")
    net_cfg = a.configs["net"]
    zero, rel = "net__drift_mode" in kw, "net__loc_signals" in kw
    basis = kw.get("net__query_basis", "fourier")
    assert net_cfg.get("drift_mode", "free") == ("zero" if zero else "free")
    assert net_cfg.get("loc_signals", "none") == ("relative" if rel else "none")
    names = set(a.tensors)
    assert rep["n_params"] == int(sum(np.asarray(t).size for t in a.tensors.values()))
    assert any(k.endswith("head.drift") for k in names) is (not zero)
    hits = [k for k in names if k.endswith("loc_signals.weight")]
    assert len(hits) == (1 if rel else 0)
    if rel:
        weight = np.asarray(a.tensors[hits[0]])
        assert weight.shape == (len(REL_WINDOWS), n_psi(basis)) and np.isfinite(weight).all()
        assert float(np.abs(weight).max()) > 0               # the explicit location path received gradient
    # save -> load -> the product API (the network is rebuilt from the artifact's own config)
    member = load_member(tmp_path / "run" / "model.rmf", torch.device("cpu"))
    assert (member.net.loc_signals is not None) is rel and hasattr(member.net.head, "drift") is (not zero)
    sids = truth["sids"]
    qs = [Query(0, 1), Query(1, 1, threshold_bps=50.0), Query(0, 3)]
    preds = predict(tmp_path / "run" / "model.rmf", store, sids, None, asof=ASOF, queries=qs, device="cpu")
    assert len(preds) == len(sids) * len(qs)
    for p in preds:
        assert p.status == "OK", (name, p.status)
        assert p.forecast.model_id == rep["model_id"] and np.isfinite(p.forecast.loc).all() and min(p.forecast.scale) > 0
        assert set(p.numbers) == NUMBER_KEYS                 # no output field is added (and no BUY / SELL / HOLD label)
        assert np.isfinite(p.numbers["expected_return_bps"]) and 0.0 < p.numbers["p_up"] < 1.0
    again = predict(tmp_path / "run" / "model.rmf", store, sids, None, asof=ASOF, queries=qs, device="cpu")
    assert [p.forecast.loc for p in again] == [p.forecast.loc for p in preds]
    if rel and cfg["net"]["mode"] != "self":                 # the location differs between targets: an explicit signal
        means = {s: float(np.dot(p.forecast.weights, p.forecast.loc) / np.dot(p.forecast.weights, p.forecast.scale))
                 for s, p in zip(sids, preds[::len(qs)])}
        assert len({round(v, 9) for v in means.values()}) > 1
    # ... and the evaluation records
    out = tmp_path / "rec.parquet"
    placebo = cfg["net"]["mode"] == "placebo"
    info = write_records([tmp_path / "run" / "model.rmf"], None, None, start="2015-11-15T00:00:00+00:00",
                         end="2015-12-05T00:00:00+00:00", dh=None, out_parquet=out, system="S", variant="v", seed=11,
                         fold="T", panel=PANEL, device="cpu", prepared=prepare(store, FeatureConfig.from_config(cfg)),
                         placebo=placebo, placebo_split_start="2015-03-01T00:00:00+00:00" if placebo else None)
    tab = pq.read_table(out).to_pandas()
    ok = tab[tab["status"] == "OK"]
    assert info is not None and len(ok) > 0 and np.isfinite(ok["loc"].map(lambda v: np.asarray(v).sum())).all()
    method = "self" if cfg["net"]["mode"] == "self" else ("pool_all" if cfg["net"]["context_fusion"] else "cross_only")
    assert set(ok["selection_method"]) == {method}


def test_explicit_defaults_train_bit_identically_to_a_config_without_the_keys(rel_store, tmp_path):
    store, _ = rel_store
    plain = _train_cfg(epochs=1, shape=PILOT_V2, **T_POOLED)
    explicit = _train_cfg(epochs=1, shape=PILOT_V2, net__drift_mode="free", net__loc_signals="none", **T_POOLED)
    assert C.config_hash(plain) == C.config_hash(explicit)
    r0 = trainer.train(plain, tmp_path / "a", device="cpu", weights=WEIGHTS, store=store)
    r1 = trainer.train(explicit, tmp_path / "b", device="cpu", weights=WEIGHTS, store=store)
    a0, a1 = art.load_artifact(tmp_path / "a" / "model.rmf"), art.load_artifact(tmp_path / "b" / "model.rmf")
    assert r0["model_id"] == r1["model_id"] and r0["n_params"] == r1["n_params"] and set(a0.tensors) == set(a1.tensors)
    for k in a0.tensors:
        np.testing.assert_array_equal(np.asarray(a0.tensors[k]), np.asarray(a1.tensors[k]), err_msg=k)
    assert [h["train_loss"] for h in r0["history"]] == [h["train_loss"] for h in r1["history"]]
    assert [h["selection_score"] for h in r0["history"]] == [h["selection_score"] for h in r1["history"]]
    assert not (NEW_KEYS & set(a0.configs["net"])) and not any("loc_signals" in k for k in a0.tensors)
    assert a0.configs == a1.configs and any(k.endswith("head.drift") for k in a0.tensors)
    for on in (T_ZERO, T_REL):
        r2 = trainer.train(_train_cfg(epochs=1, shape=PILOT_V2, **T_POOLED, **on), tmp_path / f"c{len(on)}{list(on)[0]}", device="cpu",
                           weights=WEIGHTS, store=store)
        assert r2["model_id"] != r0["model_id"] and r2["config_hash"] != r0["config_hash"]


@pytest.fixture(scope="module")
def trained_rel(rel_store, tmp_path_factory):
    """One tiny training of the measurement configuration (pooled head, zero drift, relative signals, relational)."""
    store, truth = rel_store
    root = tmp_path_factory.mktemp("rel_api")
    cfg = _train_cfg(epochs=1, shape=PILOT_V2, **ELEMENTS["pooled+zero+rel"])
    trainer.train(cfg, root / "run", device="cpu", weights=WEIGHTS, store=store)
    return store, truth, cfg, root / "run" / "model.rmf"


def test_api_gives_both_signs_in_one_call_and_negative_means_come_out_negative(trained_rel):
    """One ``predict`` call returns a negative expected return with
    P(up) < 0.5 for some targets and a positive one with P(up) > 0.5 for others, in the fields that already exist."""
    store, truth, cfg, path = trained_rel
    sids = sorted(truth["sids"])
    qs = [Query(0, 1), Query(1, 1), Query(0, 3, confidence=0.5)]
    asof_ns = C.iso_to_ns(ASOF)
    # the relative signals of this request, from the batch the API builds (same items, same panel, same data config)
    prep = prepare(store, FeatureConfig.from_config(cfg))
    items = [(s, int(np.searchsorted(prep.streams[s].available, asof_ns, side="right")) - 1, asof_ns) for s in sids]
    b = build_batch(prep, items, PanelSpec("api", sids, sids, DAY), [0, 0, 1], [1, 3, 1], DataConfig.from_config(cfg),
                    exit_before_ns=None, with_labels=False)
    assert b["target_sid"] == sids
    rel1 = _np_rel(b, _valid(b))[:, 0]
    strong_up, strong_dn = rel1 > 0.3, rel1 < -0.3
    assert strong_up.sum() >= 2 and strong_dn.sum() >= 2
    member = load_member(path, torch.device("cpu"))
    assert not hasattr(member.net.head, "drift") and member.net.loc_signals.weight.shape == (4, 19)
    for coef in (-3.0, 3.0):                                 # reversal, then momentum: beta_1(d, h) = coef for every query
        with torch.no_grad():
            member.net.loc_signals.weight.zero_()
            member.net.loc_signals.weight[0, -1] = coef
        preds = predict(member, store, sids, None, asof=ASOF, queries=qs, device="cpu")
        assert len(preds) == len(sids) * len(qs) and all(p.status == "OK" for p in preds)
        signs = {-1: 0, 1: 0}
        for i, s in enumerate(sids):
            for p in preds[i * len(qs):(i + 1) * len(qs)]:
                n, f = p.numbers, p.forecast
                assert f.target_stream == s and set(n) == NUMBER_KEYS
                assert n["p_up"] + n["p_down"] == pytest.approx(1.0) and (n["median_return_bps"] > 0) == (n["p_up"] > 0.5)
                assert n["interval"]["lower_bps"] < n["median_return_bps"] < n["interval"]["upper_bps"]
                assert n["expected_return_bps"] == pytest.approx(100.0 * n["expected_return_pct"])
                log_mean = float(np.dot(f.weights, f.loc))   # mean log return of the predictive mixture
                if not (strong_up[i] or strong_dn[i]):
                    continue
                want = int(np.sign(coef) * (1 if strong_up[i] else -1))
                signs[want] += 1
                assert np.sign(log_mean) == want, (s, coef, log_mean)
                assert np.sign(n["expected_return_bps"]) == want and np.sign(n["median_return_bps"]) == want
                assert (n["p_up"] < 0.5) == (want < 0) and (n["p_down"] > 0.5) == (want < 0)
                assert abs(n["expected_return_bps"]) > 5.0   # a clear move (the daily sigma of the panel is ~100 bps)
        assert signs[-1] >= 2 * len(qs) and signs[1] >= 2 * len(qs)       # both signs in ONE predict call
    d = preds[0].to_dict(include_distribution=True)
    assert not any(word in json.dumps(d).upper() for word in ("\"BUY\"", "\"SELL\"", "\"HOLD\""))
    # a context without any stream of the targets' class: no peers, so every target keeps the zero-mean location
    group = dict(zip(truth["sids"], truth["group"]))
    venue_a, venue_b = [s for s in sids if group[s] == 0], [s for s in sids if group[s] == 1]
    alone = predict(member, store, venue_a, venue_b, asof=ASOF, queries=qs, device="cpu")
    assert len(alone) == len(venue_a) * len(qs) and all(p.status == "OK" for p in alone)
    for p in alone:
        assert p.forecast.n_context_pooled == len(venue_b)
        assert abs(float(np.dot(p.forecast.weights, p.forecast.loc))) < 1e-6 * max(p.forecast.scale)


# ===================================================================================================== incremental update
U_POOLED = dict(net__loc_mode="structured", net__head_scale="unit", net__head_shape="pooled", net__cross_channel=False,
                net__scale_pool_stats=["mean"])
UPD = {
    "plain": dict(**U_POOLED),
    "zero": dict(net__drift_mode="zero", **U_POOLED),
    "rel": dict(net__loc_signals="relative", **U_POOLED),
    "zero+rel": dict(net__drift_mode="zero", net__loc_signals="relative", **U_POOLED),
}


@pytest.fixture(scope="module")
def upd_world(tmp_path_factory):
    root = tmp_path_factory.mktemp("loc_upd")
    bars, inst = make_async_bars(8, 420, DAY, 7)
    store = _upd_store(bars, inst)
    parents = {}
    for name, kw in UPD.items():
        trainer.train(_upd_cfg(shape=UPD_PILOT, command="train", **kw), root / name, device="cpu", weights=UPD_WEIGHTS, store=store)
        parents[name] = root / name / "model.rmf"
    return store, parents, inst["truth"]["sids"]


@pytest.mark.parametrize("name", ["zero", "zero+rel"])
def test_update_continues_a_network_with_identical_keys(upd_world, tmp_path, name):
    store, parents, sids = upd_world
    rep = incremental_update(parents[name], _upd_cfg(shape=UPD_PILOT, **UPD[name]), tmp_path / "ok", device="cpu", weights=UPD_WEIGHTS,
                             store=store, **UPD_SPANS)
    assert rep.outcome in ("updated", "parent_kept") and rep.epochs_run >= 1 and rep.parent_unchanged
    parent = art.load_artifact(parents[name])
    assert parent.configs["net"]["drift_mode"] == "zero" and not any(k.endswith("head.drift") for k in parent.tensors)
    assert parent.configs["net"].get("loc_signals", "none") == ("relative" if "rel" in name else "none")
    if rep.outcome == "updated":
        child = art.load_artifact(tmp_path / "ok" / "model.rmf")
        assert child.configs["net"] == parent.configs["net"] and set(child.tensors) == set(parent.tensors)
        preds = predict(tmp_path / "ok" / "model.rmf", store, sids[:3], None, asof="2015-12-20T00:00:00+00:00",
                        queries=[Query(0, 1), Query(1, 1)], device="cpu")
        assert preds and all(p.status == "OK" for p in preds)


@pytest.mark.parametrize("parent, child, key", [("plain", "zero", "drift_mode"), ("zero", "plain", "drift_mode"),
                                                 ("plain", "rel", "loc_signals"), ("rel", "plain", "loc_signals"),
                                                 ("zero+rel", "zero", "loc_signals"), ("zero+rel", "rel", "drift_mode")])
def test_update_refuses_a_parent_with_another_drift_mode_or_other_location_signals(upd_world, tmp_path, parent, child, key):
    store, parents, _ = upd_world
    with pytest.raises(UpdateError, match=rf"net config differs from the parent's in \['{key}'\]"):
        incremental_update(parents[parent], _upd_cfg(shape=UPD_PILOT, **UPD[child]), tmp_path / "bad", device="cpu", weights=UPD_WEIGHTS,
                           store=store, **UPD_SPANS)
    assert not (tmp_path / "bad").exists()                   # refused before anything is written
