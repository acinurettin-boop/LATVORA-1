"""Training loss, sampling and observability options (``rmf/loss_options.py``,
``sampler.sample_queries``, ``models/loc_signals.OwnSignals``).  Synthetic data only, CPU, tiny networks.

Under test, per option: the default is the release behaviour (hash-neutral, artifact-neutral, the trainer's golden values
of ``test_trainer_options`` untouched -- that test pins the default training bit for bit); the option's mathematics; a training
with it on.  None of the options is MEASURED here: these are contract tests, not experiments.

* G3 ``train.loss_scale="reference"``: the analytic rescaling (CRPS of ``y / b_ref`` = ``a * CRPS(z)``, NLL ``+ log a``),
  the gradient differs only through the CRPS factor, the ratio is the point-in-time ``b_model / b_ref`` and its clamp,
  the close estimator trains bit for bit like ``"model"``, Yang-Zhang trains differently; REL stage C shares the
  formulas (``relational.data_loss`` / ``base_cache``) and the option reaches its fit and the forward gate.
* E1 ``train.w_brier``: the Brier score of ``p_up`` of the mixture (torch = numpy = the closed form), its gradient, a
  training.
* E2 ``data.horizon_sampling="stratified"``: the marginal law of the queries equals the log-uniform one within sampling
  error, every step holds one horizon of every stratum, the default generator stream is the earlier one.
* G13 ``net.loc_own_obs``: the missing-window indicator, the zero-initialised term is bit-equal at initialisation and
  moves only rows with a missing window, the key rules, a training.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch

from rmf import artifact as art
from rmf import config as C
from rmf import dist as D
from rmf import relational as R
from rmf import trainer
from rmf.config import ConfigError, load_config
from rmf.loss_options import (LOSS_DEFAULTS, LossOptionError, clamp_ratio, loss_options, ratio_summary, reference_ratio,
                              reference_ratio_raw)
from rmf.models.loc_signals import REL_WINDOWS, own_missing, own_signals
from rmf.models.net import NetConfig
from rmf.sampler import DataConfig, build_batch, eval_queries, sample_queries
from rmf.sizing import count_report, make_dims, net_parts
from rmf.trainer import batch_to_torch
from test_latvora_v2 import WEIGHTS as V2_WEIGHTS, _train_cfg, v2_store  # noqa: F401  (fixture)
from test_loc_own import _net
from test_loc_signals import OUT_KEYS, _its, _nb, rel_world  # noqa: F401  (fixture)
from test_trainer_options import _net_of, _run, _tensors_equal, daily_store, release_cfg

BASE = ["label.span_slack_seconds=0"]
SU = dict(loc_mode="structured", head_scale="unit")


@pytest.fixture(scope="module")
def store():
    return daily_store()


@pytest.fixture(scope="module")
def yz_run(store):
    """The release-shape network (Yang-Zhang features) of ``test_trainer_options``, untrained, with its prepared data."""
    return _net_of(release_cfg(), store)


def _mixture(n=64, k=4, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    lg = torch.randn(n, k, generator=g, dtype=dtype)
    mu = 0.5 * torch.randn(n, k, generator=g, dtype=dtype)
    sg = 0.3 + torch.rand(n, k, generator=g, dtype=dtype)
    z = 1.5 * torch.randn(n, generator=g, dtype=dtype)
    return lg, mu, sg, z


# ================================================================================================ defaults
def test_keys_default_to_the_release_loss_and_are_hash_and_artifact_neutral():
    cfg = load_config(overrides=BASE)
    for key, default in LOSS_DEFAULTS.items():
        assert cfg["train"][key] == default == C.HASH_NEUTRAL_DEFAULTS[f"train.{key}"]
        assert trainer.OPTIONAL_TRAIN_ARTIFACT_DEFAULTS[key] == default
    assert cfg["net"]["loc_own_obs"] is False and C.HASH_NEUTRAL_DEFAULTS["net.loc_own_obs"] is False
    assert cfg["data"]["horizon_sampling"] == "loguniform" == C.HASH_NEUTRAL_DEFAULTS["data.horizon_sampling"]
    assert cfg["train"]["w_nll"] == 1.0 and cfg["train"]["w_crps"] == 1.0       # E1: the release mixture is 1 / 1
    stripped = copy.deepcopy(cfg)
    for key in LOSS_DEFAULTS:
        del stripped["train"][key]
    del stripped["net"]["loc_own_obs"]
    assert C.config_hash(cfg) == C.config_hash(stripped)
    assert not (set(LOSS_DEFAULTS) & set(trainer.artifact_train_section(cfg["train"])))
    assert NetConfig().to_dict().get("loc_own_obs") is None                        # absent from a default net section
    on_keys = ("train.loss_scale=reference", "train.loss_ref_ratio_max=2.0", "train.w_brier=0.1",
               "data.horizon_sampling=stratified")
    for on in on_keys:
        assert C.config_hash(load_config(overrides=BASE + [on])) != C.config_hash(cfg), on
    on = load_config(overrides=BASE + ["train.loss_scale=reference", "train.w_brier=0.1"])
    sec = trainer.artifact_train_section(on["train"])
    assert sec["loss_scale"] == "reference" and sec["w_brier"] == 0.1 and "loss_ref_ratio_max" not in sec
    for bad in ("train.loss_scale=selection", "train.loss_ref_ratio_max=0.5", "train.w_brier=-1",
                "data.horizon_sampling=sobol"):
        with pytest.raises(ConfigError):
            load_config(overrides=BASE + [bad])
    assert loss_options({}) == {"loss_scale": "model", "ref_max": None, "w_brier": 0.0}
    assert loss_options({"loss_scale": "reference"})["ref_max"] == 4.0
    for bad in ({"loss_scale": "x"}, {"loss_ref_ratio_max": 0.9}, {"loss_ref_ratio_max": float("inf")},
                {"w_brier": float("nan")}):
        with pytest.raises(LossOptionError):
            loss_options(bad)


def test_family_a_refuses_the_options(store, tmp_path):
    cfg = release_cfg(epochs=1, train__loss_scale="reference")
    cfg["net"]["family"] = "A"
    cfg["train"]["dedupe_bars"] = False                  # (refused for family A on its own)
    with pytest.raises(trainer.TrainingError, match="loss_scale"):
        _run(cfg, tmp_path / "a", store)


# ================================================================================================ G3: analytic form
def test_reference_rescaling_of_the_mixture_is_exact():
    """``y / b_ref = a * z`` with ``a = b_model * scale_mult / b_ref``: the mixture of ``a * z`` is the mixture of ``z``
    rescaled by ``a``, so its CRPS is ``a * CRPS(z)`` and its NLL ``NLL(z) + log a`` (torch and numpy twins)."""
    lg, mu, sg, z = _mixture()
    a = torch.exp(0.8 * torch.randn(z.shape[0], generator=torch.Generator().manual_seed(1), dtype=torch.float64))
    crps_ref = D.gmm_crps(lg, mu * a[:, None], sg * a[:, None], a * z)
    assert torch.allclose(crps_ref, a * D.gmm_crps(lg, mu, sg, z), rtol=1e-12, atol=1e-14)
    nll_ref = D.gmm_nll(lg, mu * a[:, None], sg * a[:, None], a * z)
    assert torch.allclose(nll_ref, D.gmm_nll(lg, mu, sg, z) + torch.log(a), rtol=1e-12, atol=1e-12)
    l_, m_, s_, z_, a_ = (t.numpy() for t in (lg, mu, sg, z, a))
    assert np.allclose(D.gmm_crps_np(l_, m_ * a_[:, None], s_ * a_[:, None], a_ * z_), a_ * D.gmm_crps_np(l_, m_, s_, z_),
                       rtol=1e-12, atol=1e-14)
    # the trainer's split a = scale_mult * r: NLL_model + log r and r * CRPS_model are the same numbers
    mult = torch.exp(0.3 * torch.randn(z.shape[0], generator=torch.Generator().manual_seed(2), dtype=torch.float64))
    r = a / mult
    nll_model = D.gmm_nll(lg, mu, sg, z) + torch.log(mult)
    crps_model = D.gmm_crps(lg, mu, sg, z) * mult
    assert torch.allclose(nll_model + torch.log(r), nll_ref, rtol=1e-12, atol=1e-12)
    assert torch.allclose(crps_model * r, crps_ref, rtol=1e-12, atol=1e-14)


def test_the_gradient_differs_only_through_the_crps_factor():
    """``r`` is a constant of the objective: the NLL part has exactly the model-scale gradient; the CRPS part's gradient
    of every (row, query) is ``r`` times the model-scale one."""
    lg0, mu0, sg0, z = _mixture(n=32, seed=3)
    r = torch.exp(0.5 * torch.randn(32, generator=torch.Generator().manual_seed(4), dtype=torch.float64))
    mult0 = torch.exp(0.2 * torch.randn(32, generator=torch.Generator().manual_seed(5), dtype=torch.float64))

    def grads(part: str, use_r: bool):
        lg, mu, sg = (t.clone().requires_grad_(True) for t in (lg0, mu0, sg0))
        f = torch.log(mult0).clone().requires_grad_(True)        # the scale term (scale_mult = exp f)
        mult = torch.exp(f)
        zz = z * mult0 / mult                                     # z depends on the learned scale
        if part == "nll":
            v = D.gmm_nll(lg, mu, sg, zz) + torch.log(mult) + (torch.log(r) if use_r else 0.0)
        else:
            v = D.gmm_crps(lg, mu, sg, zz) * mult * (r if use_r else 1.0)
        v.sum().backward()
        return [t.grad for t in (lg, mu, sg)] + [f.grad]

    for gm, gr in zip(grads("nll", False), grads("nll", True)):
        assert torch.equal(gm, gr)
    for gm, gr in zip(grads("crps", False), grads("crps", True)):
        rr = r.reshape(-1, *([1] * (gm.dim() - 1)))
        assert torch.allclose(gr, gm * rr, rtol=1e-12, atol=1e-15)


# ================================================================================================ G3: the ratio
def test_the_ratio_is_the_point_in_time_feature_ratio_and_the_clamp(yz_run):
    run = yz_run
    d_q, h_q = eval_queries(run.dcfg)
    items = run.train_items.tolist()[:200]
    b = build_batch(run.prep, items, run.panel, d_q, h_q, run.dcfg, exit_before_ns=run.train_end, augment=False,
                    placebo=False, with_labels=True, label_cfg=run.lcfg)
    r, ok = reference_ratio_raw(run.prep, b, h_q)
    assert ok.all()
    # written out: the batch scale over vol_ref of the stream's last bar available at the as-of times sqrt(h)
    for i, (s, t) in enumerate(zip(b["target_sid"], b["asof"])):
        ps = run.prep.streams[s]
        k = int(np.searchsorted(ps.available, int(t), side="right") - 1)
        want = np.asarray(b["scale"][i], dtype=np.float64) / (float(ps.vol_ref[k]) * np.sqrt(h_q.astype(np.float64)))
        assert np.allclose(r[i], want, rtol=1e-12)
    # no label is read: the same ratio without labels; h cancels: one value per row
    b0 = build_batch(run.prep, items, run.panel, d_q, h_q, run.dcfg, exit_before_ns=None, augment=False, placebo=False,
                     with_labels=False)
    assert np.array_equal(reference_ratio_raw(run.prep, b0, h_q)[0], r)
    assert np.allclose(r, r[:, :1], rtol=1e-6)
    assert not np.allclose(r, 1.0)                          # Yang-Zhang base != the close reference on this panel
    # the clamp: identity inside the bounds, binding with a bound inside the range of r
    assert np.array_equal(reference_ratio(run.prep, b, h_q, 4.0), clamp_ratio(r, 4.0))
    assert np.array_equal(clamp_ratio(r, 4.0), r)          # the default bound does not bind on this fixture
    rmax = 1.0 / float(np.median(r)) if np.median(r) < 1 else float(np.median(r))      # a bound inside the range of r
    c = clamp_ratio(r, rmax)
    assert (c != r).any() and c.min() >= 1.0 / rmax - 1e-15 and c.max() <= rmax + 1e-15
    inside = (r >= 1.0 / rmax) & (r <= rmax)
    assert np.array_equal(c[inside], r[inside])
    s = ratio_summary(r, ok, b["y_valid"], 4.0)
    assert s["clamped"] == 0 and s["no_reference"] == 0 and s["min"] <= s["median"] <= s["max"]
    # no reference (b_ref not positive): r = 1, the row keeps its model-scale loss
    bad = dict(b, scale=np.where(np.arange(len(items))[:, None] == 0, 0.0, b["scale"]))
    r2, ok2 = reference_ratio_raw(run.prep, bad, h_q)
    assert not ok2[0].any() and (r2[0] == 1.0).all() and np.array_equal(r2[1:], r[1:])


def test_close_estimator_reference_trains_bit_for_bit_like_model(store, tmp_path):
    """With the close estimator ``b_ref = b_model``: ``r = 1`` exactly, ``log 1 = 0`` and ``* 1`` are exact -- the same
    tensors and history, a different config hash (and hence model id)."""
    kw = dict(epochs=1, feature__vol_estimator="close")
    rep_m = _run(release_cfg(**kw), tmp_path / "m", store)
    rep_r = _run(release_cfg(train__loss_scale="reference", **kw), tmp_path / "r", store)
    a, b = art.load_artifact(tmp_path / "m" / "model.rmf"), art.load_artifact(tmp_path / "r" / "model.rmf")
    assert _tensors_equal(a, b)
    strip = lambda h: [{k: v for k, v in e.items() if k != "wall_s"} for e in h]      # noqa: E731
    assert strip(rep_m["history"]) == strip(rep_r["history"])
    assert rep_m["config_hash"] != rep_r["config_hash"]
    assert b.configs["train"]["loss_scale"] == "reference" and "loss_scale" not in a.configs["train"]


def test_reference_and_brier_train_on_yang_zhang(store, tmp_path):
    """One epoch with each option on (Yang-Zhang features: ``r != 1``): finite, a different training, a different id."""
    rep0 = _run(release_cfg(epochs=1), tmp_path / "m", store)
    a0 = art.load_artifact(tmp_path / "m" / "model.rmf")
    for name, extra in (("ref", {"train__loss_scale": "reference"}), ("brier", {"train__w_brier": 0.5}),
                        ("strat", {"data__horizon_sampling": "stratified"})):
        rep = _run(release_cfg(epochs=1, **extra), tmp_path / name, store)
        a = art.load_artifact(tmp_path / name / "model.rmf")
        assert math.isfinite(rep["selection"]["raw_score"]) and math.isfinite(rep["history"][0]["train_loss"]), name
        assert not _tensors_equal(a, a0), name                       # the option changes the training
        assert rep["config_hash"] != rep0["config_hash"] and a.model_id != a0.model_id, name
        assert rep["history"][0]["train_loss"] != rep0["history"][0]["train_loss"], name


# ================================================================================================ G3: REL stage C
def _cache(n=300, q=3, k=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    lg, mu = torch.randn(n, q, k, generator=g), 0.3 * torch.randn(n, q, k, generator=g)
    sg = 0.5 + torch.rand(n, q, k, generator=g)
    f0 = 0.2 * torch.randn(n, q, generator=g)
    scale = 0.01 * (1.0 + torch.rand(n, q, generator=g))
    y = scale * torch.randn(n, q, generator=g)
    valid = torch.rand(n, q, generator=g) < 0.9
    ref = torch.exp(0.3 * torch.randn(n, 1, generator=g, dtype=torch.float64)).expand(n, q).contiguous()
    return {"logits": lg, "mu": mu, "sigma": sg, "f": f0, "scale": scale, "y": y, "valid": valid,
            "pair": R.crps_pair(lg, mu, sg), "ref": ref}, g


def test_stage_c_data_loss_uses_the_trainer_formulas():
    from rmf.models.fourier import termstruct_basis

    cache, g = _cache()
    n, s_dim = cache["y"].shape[0], 2
    xs = torch.randn(n, s_dim, generator=g)
    grp = torch.randint(0, 2, (n,), generator=g)
    psi = termstruct_basis(torch.tensor([[[0.0, 1.0], [0.0, 3.0], [1.0, 1.0]]]))[0]
    P = 0.1 * torch.randn(2, s_dim, psi.shape[1], generator=g, dtype=torch.float64)
    kw = dict(clip=1.0, w_nll=1.0, w_crps=0.5, dev=torch.device("cpu"))
    lg, mu, sg, f0, sc, y, v, rr = (cache[k].double() if k != "valid" else cache[k]
                                    for k in ("logits", "mu", "sigma", "f", "scale", "y", "valid", "ref"))

    def written_out(p, use_r):
        mult = torch.exp(torch.clamp(f0 + torch.einsum("ns,nsm->nm", xs.double(), p[grp]) @ psi.double().T, -1, 1))
        z = y / (sc * mult)
        r_ = rr if use_r else torch.ones_like(rr)
        per = 1.0 * (D.gmm_nll(lg, mu, sg, z) + torch.log(mult * r_)) + 0.5 * D.gmm_crps(lg, mu, sg, z) * mult * r_
        return (per * v).sum() / v.sum()

    assert R.data_loss(cache, xs, grp, psi, P, ref_max=4.0, **kw) == pytest.approx(float(written_out(P, True)), rel=1e-12)
    assert R.data_loss(cache, xs, grp, psi, P, **kw) == pytest.approx(float(written_out(P, False)), rel=1e-12)
    Pg = P.clone().requires_grad_(True)
    R.data_loss(cache, xs, grp, psi, Pg, ref_max=4.0, chunk=41, backward=True, **kw)
    Pa = P.clone().requires_grad_(True)
    written_out(Pa, True).backward()
    assert torch.allclose(Pg.grad, Pa.grad, rtol=1e-10, atol=1e-13)
    # r == 1 everywhere: the default loss bit for bit
    ones = dict(cache, ref=torch.ones_like(cache["ref"]))
    assert R.data_loss(ones, xs, grp, psi, P, ref_max=4.0, **kw) == R.data_loss(cache, xs, grp, psi, P, **kw)
    # the fit reads the option through kw; the cache must carry the column
    P1, i1 = R.fit_loadings(cache, xs, grp, psi, n_fit_groups=2, l2=1e-4, ref_max=4.0, **kw)
    P0, i0 = R.fit_loadings(cache, xs, grp, psi, n_fit_groups=2, l2=1e-4, **kw)
    assert i1["loss_after"] < i1["loss_before"] and not torch.equal(P0, P1)
    no_ref = {k: v_ for k, v_ in cache.items() if k != "ref"}
    with pytest.raises(R.RelationalError, match="ratio column"):
        R.data_loss(no_ref, xs, grp, psi, P, ref_max=4.0, **kw)
    with pytest.raises(R.RelationalError):
        R.loss_ref_max({"loss_scale": "bad"})
    assert R.loss_ref_max({}) is None and R.loss_ref_max({"loss_scale": "reference", "loss_ref_ratio_max": 2.5}) == 2.5


@pytest.mark.parametrize("disabled_term", ["nll", "crps"])
def test_reference_training_does_not_evaluate_a_zero_weight_loss(store, tmp_path, monkeypatch, disabled_term):
    def disabled(*args, **kwargs):
        pytest.fail(f"zero-weight {disabled_term} was evaluated")

    weights = {"w_nll": float(disabled_term != "nll"), "w_crps": float(disabled_term != "crps")}
    cfg = release_cfg(epochs=1, train__loss_scale="reference",
                      **{f"train__{key}": value for key, value in weights.items()})
    with monkeypatch.context() as patch:
        # Selection always scores CRPS. Training is identified by the active gradient.
        loss_fn = getattr(D, f"gmm_{disabled_term}")

        def selection_only(*args, **kwargs):
            return disabled() if torch.is_grad_enabled() else loss_fn(*args, **kwargs)

        patch.setattr(D, f"gmm_{disabled_term}", selection_only)
        _run(cfg, tmp_path / "run", store)

    cache, gen = _cache()
    xs = torch.randn(len(cache["y"]), 1, generator=gen)
    group = torch.zeros(len(xs), dtype=torch.int64)
    psi = torch.ones(cache["y"].shape[1], 1)
    loadings = torch.zeros((1, 1, 1), dtype=torch.float64, requires_grad=True)
    if disabled_term == "nll":
        monkeypatch.setattr(D, "gmm_nll", disabled)
    else:
        del cache["pair"]
    loss = R.data_loss(cache, xs, group, psi, loadings, clip=1.0, **weights, dev=torch.device("cpu"),
                       ref_max=4.0, backward=True)
    assert math.isfinite(loss) and torch.isfinite(loadings.grad).all()


def test_nll_only_stage_c_cache_skips_unused_crps_pair(yz_run, monkeypatch):
    """Optional cache optimization must not change other frozen-SELF values."""
    run = yz_run
    items = run.train_items.tolist()[:90]
    original = R.base_cache(run.net, run.prep, run.panel, items, run.dcfg, run.lcfg,
                            run.train_end, "cpu", batch_size=45)
    assert "pair" in original
    with monkeypatch.context() as patch:
        def forbidden(*_args, **_kwargs):
            pytest.fail("NLL-only REL attempted to calculate a CRPS pair")
        patch.setattr(R, "crps_pair", forbidden)
        nll_only = R.base_cache(run.net, run.prep, run.panel, items, run.dcfg, run.lcfg,
                                run.train_end, "cpu", batch_size=45, with_pair=False)
    assert set(original) == set(nll_only) | {"pair"}
    for key, value in nll_only.items():
        if torch.is_tensor(value):
            torch.testing.assert_close(value, original[key], atol=0, rtol=0)
        else:
            np.testing.assert_array_equal(value, original[key])


def test_stage_c_cache_carries_the_trainer_ratio(yz_run):
    run = yz_run
    items = run.train_items.tolist()[:150]
    plain = R.base_cache(run.net, run.prep, run.panel, items, run.dcfg, run.lcfg, run.train_end, "cpu", batch_size=64)
    cache = R.base_cache(run.net, run.prep, run.panel, items, run.dcfg, run.lcfg, run.train_end, "cpu", batch_size=64,
                         ref_max=4.0)
    assert "ref" not in plain and set(cache) == set(plain) | {"ref"}
    for k in plain:
        if torch.is_tensor(plain[k]):
            assert torch.equal(plain[k], cache[k]), k
    d_q, h_q = eval_queries(run.dcfg)
    b = build_batch(run.prep, items, run.panel, d_q, h_q, run.dcfg, exit_before_ns=run.train_end, augment=False,
                    placebo=False, with_labels=True, label_cfg=run.lcfg, need=run.net.batch_need())
    assert cache["ref"].dtype == torch.float64
    assert np.array_equal(cache["ref"].numpy(), reference_ratio(run.prep, b, h_q, 4.0))


def test_train_relational_passes_the_option_to_the_fit_and_the_gate(monkeypatch, tmp_path):
    """End to end through ``train_relational`` (the planted panel of ``test_relational_training``; close estimator, so
    the true ratio is 1): with ``r = 1`` the loadings are those of the default fit, the record names the option; a
    patched constant ratio reaches the cache of the final fit and of every forward-gate fold."""
    from test_relational_training import WEIGHTS as RW, build_store, planted_parts, rel_cfg, self_cfg
    from rmf.relational import train_relational

    frames, recs = planted_parts()
    spath = str(build_store(frames, recs).save(tmp_path / "store"))
    trainer.train(self_cfg(spath, **{"train.max_epochs": 1}), tmp_path / "self", device="cpu", weights=RW)
    parent = tmp_path / "self" / "model.rmf"
    rep0 = train_relational(parent, rel_cfg(spath), tmp_path / "rel0", device="cpu", weights=RW)
    rep1 = train_relational(parent, rel_cfg(spath, **{"train.loss_scale": "reference"}), tmp_path / "rel1", device="cpu",
                            weights=RW)
    a0, a1 = art.load_artifact(tmp_path / "rel0" / "model.rmf"), art.load_artifact(tmp_path / "rel1" / "model.rmf")
    assert set(a0.tensors) == set(a1.tensors)
    assert all(a0.tensors[k].tobytes() == a1.tensors[k].tobytes() for k in a0.tensors)
    assert rep0["relational"]["train"]["loss_after"] == rep1["relational"]["train"]["loss_after"]
    assert "loss_scale" not in a0.configs["relational"]
    assert a1.configs["relational"]["loss_scale"] == {"mode": "reference", "ratio_max": 4.0}
    # a constant ratio c: the loss gains log c (w_nll = 1) and the CRPS factor c; it reaches the fit and the gate folds
    seen = []
    real = R.base_cache

    def spy(*a, **kw):
        seen.append(kw.get("ref_max"))
        return real(*a, **kw)

    monkeypatch.setattr(R, "base_cache", spy)
    monkeypatch.setattr(R, "reference_ratio", lambda prep, b, h_q, rmax: np.full(np.shape(b["scale"]), 2.0))
    rep2 = train_relational(parent, rel_cfg(spath, **{"train.loss_scale": "reference", "train.rel_forward_gate": True}),
                            tmp_path / "rel2", device="cpu", weights=RW)
    assert len(seen) >= 2 and all(v == 4.0 for v in seen)            # the gate folds and the final fit
    assert rep2["relational"]["train"]["loss_before"] != rep0["relational"]["train"]["loss_before"]


# ================================================================================================ E1: Brier on p_up
def test_brier_of_p_up_is_the_closed_form_and_has_a_gradient():
    lg, mu, sg, z = _mixture(n=200, seed=7)
    w = torch.softmax(lg, -1)
    p_up = (w * 0.5 * torch.erfc(-mu / (sg * math.sqrt(2.0)))).sum(-1)            # sum_k w_k Phi(mu_k / sigma_k)
    want = (p_up - (z > 0).double()) ** 2
    assert torch.allclose(D.gmm_brier_up(lg, mu, sg, z), want, rtol=1e-12, atol=1e-15)
    assert np.allclose(D.gmm_brier_up_np(lg.numpy(), mu.numpy(), sg.numpy(), z.numpy()), want.numpy(), rtol=1e-12,
                       atol=1e-15)
    # scale-free: a positive rescaling of the space does not change it
    assert torch.allclose(D.gmm_brier_up(lg, 3 * mu, 3 * sg, 3 * z), want, rtol=1e-12, atol=1e-15)
    # proper: the expected score over the outcome law Bernoulli(q) is minimised at p = q
    q = 0.37
    ps = np.linspace(0.0, 1.0, 101)
    exp_score = q * (ps - 1) ** 2 + (1 - q) * ps ** 2
    assert abs(ps[int(np.argmin(exp_score))] - q) <= 0.005
    m = mu.clone().requires_grad_(True)
    D.gmm_brier_up(lg, m, sg, z).sum().backward()
    assert m.grad is not None and m.grad.abs().sum() > 0


# ================================================================================================ E2: stratified queries
def _dcfg(sampling: str, n=6, hmax=21) -> DataConfig:
    cfg = load_config(overrides=BASE + [f"data.horizon_sampling={sampling}", f"data.horizons_per_step={n}",
                                        f"data.horizon_max={hmax}"])
    return DataConfig.from_config(cfg)


def test_default_loguniform_stream_is_the_earlier_function():
    cfg = _dcfg("loguniform")
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    for _ in range(50):
        d, h = sample_queries(cfg, a)
        lo, hi = np.log(cfg.horizon_min), np.log(cfg.horizon_max + 1)
        ds, hs = [], []
        for dly in cfg.delays:                                     # the function before the option, written out
            u = b.uniform(lo, hi, size=cfg.horizons_per_step)
            hs.append(np.clip(np.floor(np.exp(u)).astype(np.int64), cfg.horizon_min, cfg.horizon_max))
            ds.append(np.full(cfg.horizons_per_step, dly, dtype=np.int64))
        assert np.array_equal(d, np.concatenate(ds)) and np.array_equal(h, np.concatenate(hs))
    assert a.bit_generator.state == b.bit_generator.state


@pytest.mark.parametrize("n", [2, 6])
def test_stratified_queries_keep_the_loguniform_law_and_cover_every_stratum(n):
    steps = 20000
    hmin, hmax = 1, 21
    lo, hi = math.log(hmin), math.log(hmax + 1)
    p = np.array([(math.log(h + 1) - math.log(h)) / (hi - lo) for h in range(hmin, hmax + 1)])   # exact log-uniform law
    width = (hi - lo) / n
    long_h = math.floor(math.exp(hi - width))              # every horizon of the top stratum is >= this
    for sampling in ("loguniform", "stratified"):
        cfg = _dcfg(sampling, n=n, hmax=hmax)
        rng = np.random.default_rng(11)
        cnt = {d: np.zeros(hmax - hmin + 1) for d in cfg.delays}
        slot_cnt = np.zeros((n, hmax - hmin + 1))
        top = 0
        for _ in range(steps):
            d, h = sample_queries(cfg, rng)
            assert d.shape == h.shape == (len(cfg.delays) * n,)
            assert ((h >= hmin) & (h <= hmax)).all()
            for dly in cfg.delays:
                hh = h[d == dly]
                np.add.at(cnt[dly], hh - hmin, 1)
                top += int((hh >= long_h).any())
            np.add.at(slot_cnt, (np.arange(n), h[:n] - hmin), 1)
        for dly in cfg.delays:                               # the pooled marginal law: the exact one within 5 SE
            tot = steps * n
            se = np.sqrt(p * (1 - p) / tot)
            assert (np.abs(cnt[dly] / tot - p) < 5 * se + 1e-12).all(), (sampling, dly)
        for j in range(n):                                   # every slot's own law (the rotation) within 5 SE too
            se = np.sqrt(p * (1 - p) / steps)
            assert (np.abs(slot_cnt[j] / steps - p) < 5 * se + 1e-12).all(), (sampling, j)
        if sampling == "stratified":                         # one horizon of the top stratum in every step and delay
            assert top == steps * len(cfg.delays)
        else:
            assert top < steps * len(cfg.delays)


# ================================================================================================ G13: L25 observability
def _masked_batch(w):
    tb = batch_to_torch(_nb(w, _its(w)), torch.device("cpu"))
    obs = tb["tgt_pair_obs"].clone()
    obs[:6, -40:] = False                    # rows 0-5: the 21- and 63-bar windows lose their observations
    obs[6:9, :] = False                      # rows 6-8: nothing observed
    return {**tb, "tgt_pair_obs": obs}


def test_missing_indicator_marks_the_active_unobserved_windows(rel_world):
    tb = _masked_batch(rel_world)
    own, ok = own_signals(tb)
    miss = own_missing(tb, ok)
    lp = tb["tgt_pair_z"].shape[1]
    for j, w in enumerate(REL_WINDOWS):
        if w <= lp:
            assert torch.equal(miss[:, j], (~ok[:, j]).to(miss.dtype))
        else:
            assert not miss[:, j].any()
    assert miss[6:9].sum() == sum(w <= lp for w in REL_WINDOWS) * 3
    assert (own[~ok] == 0).all()                         # a missing window and a zero-sum window give the same signal
    short = {**tb, "tgt_pair_z": tb["tgt_pair_z"][:, -8:], "tgt_pair_obs": tb["tgt_pair_obs"][:, -8:]}
    _, ok_s = own_signals(short)
    assert not own_missing(short, ok_s)[:, 2:].any()     # windows 21 / 63 are inactive with 8 positions: never "missing"


@pytest.mark.parametrize("mode,shape", [("self", "pooled"), ("self", "conditional"), ("relational", "pooled")])
def test_observability_term_starts_bit_equal_and_moves_only_rows_with_a_missing_window(rel_world, mode, shape):
    w = rel_world
    tb = _masked_batch(w)
    kw = dict(mode=mode, head_shape=shape, loc_own=True, **SU)
    a, b_ = _net(w, **kw), _net(w, loc_own_obs=True, **kw)
    res = b_.load_state_dict(a.state_dict(), strict=False)
    assert set(res.missing_keys) == {"loc_own.miss_weight"} and not res.unexpected_keys
    assert b_.n_params() == a.n_params() + b_.loc_own.miss_weight.numel()
    assert torch.equal(b_.loc_own.miss_weight, torch.zeros_like(b_.loc_own.miss_weight))
    with torch.no_grad():
        oa, ob = a(tb), b_(tb)
    for key in OUT_KEYS:
        assert torch.equal(oa[key], ob[key]), key
    _, ok = own_signals(tb)
    some_missing = own_missing(tb, ok).any(-1)            # an ACTIVE window missing (inactive ones never count)
    assert some_missing.any() and (~some_missing).any()
    with torch.no_grad():
        b_.loc_own.miss_weight[2, -1] = 0.05
        b_.loc_own.miss_weight[3, -1] = 0.05
        oc = b_(tb)
    mean = lambda o: (torch.softmax(o["logits"], -1) * o["mu"]).sum(-1)      # noqa: E731
    d = (mean(oc) - mean(oa)).abs().amax(-1)
    assert (d[~some_missing] == 0).all() and (d[some_missing] > 0).all()
    b_.train()
    out = b_(tb)
    (out["mu"].sum() + out["logits"].sum()).backward()
    assert b_.loc_own.miss_weight.grad is not None and b_.loc_own.miss_weight.grad.abs().sum() > 0


def test_observability_key_rules_sizing_and_training(v2_store, tmp_path):
    su = BASE + ["net.family=D", "net.loc_mode=structured"]
    with pytest.raises(ConfigError, match="loc_own_obs"):
        load_config(overrides=su + ["net.loc_own_obs=true"])
    on = load_config(overrides=su + ["net.loc_own=true", "net.loc_own_obs=true"])
    off = load_config(overrides=su + ["net.loc_own=true"])
    assert C.config_hash(on) != C.config_hash(off)
    with pytest.raises(ValueError, match="loc_own_obs"):
        NetConfig(loc_own_obs=True).validate()
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, net__loc_mode="structured", net__head_scale="unit", net__head_shape="pooled",
                     net__drift_mode="zero", net__loc_own=True, net__loc_own_obs=True, net__cross_channel=False,
                     net__scale_pool_stats=["mean"])
    rep = trainer.train(cfg, tmp_path / "r", device="cpu", weights=V2_WEIGHTS, store=store)
    a = art.load_artifact(tmp_path / "r" / "model.rmf")
    assert a.configs["net"]["loc_own_obs"] is True
    assert a.tensors["loc_own.miss_weight"].shape == a.tensors["loc_own.own_weight"].shape
    assert np.isfinite(rep["selection"]["raw_score"])
    # the closed-form count of sizing knows the tensor (the same shape as own_weight)
    parts = net_parts(cfg["net"], make_dims(cfg["feature"]))
    assert parts["loc_own.miss_weight"] == parts["loc_own.own_weight"] == a.tensors["loc_own.miss_weight"].size
    shapes = {k: v.shape for k, v in a.tensors.items()}
    assert count_report(shapes)["parts"]["loc_own.miss_weight"] == parts["loc_own.miss_weight"]
    assert "loc_own.miss_weight" in trainer.EXPLICIT_NAMES and "loc_own.miss_weight" in trainer.EXPLICIT_DECAYED


def test_loc_mean_l2_is_hash_neutral_and_trains_with_structured_loc_lr(v2_store, tmp_path):
    cfg0 = load_config(overrides=BASE)
    stripped = copy.deepcopy(cfg0)
    del stripped["train"]["loc_mean_l2"]
    assert cfg0["train"]["loc_mean_l2"] == 0.0 == C.HASH_NEUTRAL_DEFAULTS["train.loc_mean_l2"]
    assert C.config_hash(cfg0) == C.config_hash(stripped)
    assert C.config_hash(load_config(overrides=BASE + ["train.loc_mean_l2=1.0"])) != C.config_hash(cfg0)

    store, _ = v2_store
    cfg = _train_cfg(
        mode="self", epochs=1, net__loc_mode="structured", net__head_scale="unit", net__head_shape="pooled",
        net__drift_mode="zero", net__mixture_k=4, net__scale_encoder="summary", net__scale_encoder_width=8,
        net__scale_encoder_depth=1, net__scale_encoder_loc=True, net__scale_encoder_dir_feats=True,
        net__head_symmetric=True, net__cross_channel=False, net__scale_pool_stats=["mean"],
        train__param_groups="structured", train__loc_lr_mult=2.0, train__loc_mean_l2=1.0, train__w_brier=0.15,
    )
    rep = trainer.train(cfg, tmp_path / "ml2", device="cpu", weights=V2_WEIGHTS, store=store)
    assert np.isfinite(rep["selection"]["raw_score"])
    from rmf.models.net import Net
    ncfg = NetConfig.from_dict({**cfg["net"], "cat_vocab_sizes": [2, 2, 2, 2, 2]})
    net = Net(ncfg)
    groups = trainer.optimizer_param_groups(net, "structured", 0.01, lr=0.001, loc_lr_mult=2.0)
    lrs = sorted({g["lr"] for g in groups})
    assert lrs == [0.001, 0.002]
