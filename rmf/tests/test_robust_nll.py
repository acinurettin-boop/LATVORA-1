"""robust z-space GMM NLL tempering contract and integration tests.

Verifies:
* ``temper_nll_z`` exact identity for ``soft_cap <= 0`` and ``u <= soft_cap``;
* C^1 smoothness at the knot ``u = soft_cap`` and strict monotonicity everywhere;
* Exact Student-t(nu = 2*tau - 1) asymptotic scale score ``d/d(log mult) -> -(2*tau - 1)``
  and redescending bounded location gradient ``d/dmu -> 0`` under extreme outliers;
* Numerical finiteness in FP32/FP64 even at extreme ``|z| = 5000`` and CPU/GPU parity;
* Config validation, hash neutrality, artifact neutrality, legacy ``LOSS_DEFAULTS``
  preservation, and Family A refusal of non-default ``train.nll_soft_cap``;
* Full Hybrid wiring across all 5 resolutions (1m/5m/15m/1h/1d) x (REL/SELF) while
  keeping all Full Hybrid architectural components ON and ``core``/``v2``/``release_profile``
  untouched;
* End-to-end synthetic CPU training with ``loss_diagnostics`` additive sum verification,
  extreme flash-spike loss bounding, checkpoint stop/resume bit-equality, and Stage C
  ``relational.data_loss`` parity.
"""
from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest
import torch

from rmf import config as C
from rmf import dist as D
from rmf import profiles as P
from rmf import relational as R
from rmf import trainer
from rmf.bars import validate_bars
from rmf.bars_contract import recommended_training_context_bars
from rmf.config import ConfigError, load_config
from rmf.ids import MetaTable
from rmf.loss_options import (
    LOSS_DEFAULTS,
    ROBUST_NLL_DEFAULTS,
    LossOptionError,
    loss_options,
    robust_nll_options,
    temper_nll_z,
)
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars
from test_trainer_options import _run, _tensors_equal, daily_store, release_cfg

BASE = ["label.span_slack_seconds=0"]
SPLIT = {
    "train_start": "2021-01-01T00:00:00+00:00",
    "train_end": "2023-07-01T00:00:00+00:00",
    "validation_start": "2023-07-01T00:00:00+00:00",
    "validation_end": "2024-01-01T00:00:00+00:00",
}
ALL_RES_BARS = (60, 300, 900, 3600, 86400)


def _cfg(variant: str, bar: float, *, preset: str = P.FULL_HYBRID_PRESET, extra: dict | None = None) -> dict:
    panel = [{"name": "P-TEST", "path": "store", "bar_seconds": float(bar)}]
    overrides = P.preset_overrides(preset, variant, bar)
    if extra:
        overrides = {**overrides, **extra}
    return P.profile_config(variant, bar, panels=panel, split=SPLIT, extra=overrides)


# ============================================================================== 1. temper_nll_z mathematics
def test_temper_nll_z_identity_and_c1_monotonicity():
    u = torch.tensor([-5.0, 0.0, 1.5, 10.0, 39.999, 40.0, 40.001, 100.0, 1e4, 1e7], dtype=torch.float64)

    # Disabled (soft_cap == 0) returns the exact same tensor untouched.
    out0 = temper_nll_z(u, 0.0, 5.0)
    assert out0 is u

    # Exact identity for u <= soft_cap.
    out = temper_nll_z(u, 40.0, 5.0)
    mask_lo = u <= 40.0
    assert torch.equal(out[mask_lo], u[mask_lo])

    # Strictly increasing everywhere on u.
    diffs = out[1:] - out[:-1]
    assert bool((diffs > 0).all())

    # Exact formula above cap: c + tau * log1p((u - c) / tau).
    mask_hi = u > 40.0
    expected_hi = 40.0 + 5.0 * torch.log1p((u[mask_hi] - 40.0) / 5.0)
    assert torch.allclose(out[mask_hi], expected_hi, rtol=1e-14, atol=1e-14)

    # C^1 smoothness at u = soft_cap: phi'(c-) == phi'(c+) == 1.0.
    eps = 1e-6
    u_left = torch.tensor(40.0 - eps, dtype=torch.float64, requires_grad=True)
    u_right = torch.tensor(40.0 + eps, dtype=torch.float64, requires_grad=True)
    temper_nll_z(u_left, 40.0, 5.0).backward()
    temper_nll_z(u_right, 40.0, 5.0).backward()
    assert math.isclose(float(u_left.grad), 1.0, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(u_right.grad), 1.0 / (1.0 + eps / 5.0), rel_tol=1e-12, abs_tol=1e-12)
    assert abs(float(u_left.grad) - float(u_right.grad)) < 1e-6


@pytest.mark.parametrize("tau", (2.0, 5.0, 8.0))
def test_temper_nll_z_student_t_scale_equilibrium_and_redescending_location(tau):
    """Applied BEFORE linear +log(mult), temper_nll_z yields Student-t(nu=2*tau-1) asymptotic scale score
    ``dL/d(log mult) -> -(2*tau - 1)`` (strictly negative, preventing scale collapse) and redescending
    location gradient ``dL/dmu -> 0`` as ``|z0| -> inf``."""
    logits = torch.zeros(1, 1, dtype=torch.float64)
    sigma = torch.ones(1, 1, dtype=torch.float64)

    # Scale score at extreme outlier z0 = 500.0 (untempered derivative would be ~ -250,000!).
    log_mult = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    mu = torch.zeros(1, 1, dtype=torch.float64, requires_grad=True)
    mult = torch.exp(log_mult)
    z0 = torch.tensor([500.0], dtype=torch.float64)
    nll_z = D.gmm_nll(logits, mu, sigma, z0 / mult)
    loss = temper_nll_z(nll_z, 40.0, tau) + log_mult
    loss.backward()

    expected_scale_grad = -(2.0 * tau - 1.0)
    assert math.isclose(float(log_mult.grad.item()), expected_scale_grad, rel_tol=1e-3)
    # Redescending location gradient: 2*tau / z0 = O(1/z0), tiny compared to untempered -z0 = -500!
    assert abs(float(mu.grad.item())) < (2.5 * tau / 500.0)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_temper_nll_z_finite_under_extreme_z_and_gpu_parity(dtype):
    logits = torch.zeros(4, 4, dtype=dtype)
    mu = torch.zeros(4, 4, dtype=dtype, requires_grad=True)
    sigma = torch.tensor([[0.5, 1.0, 1.5, 2.0]] * 4, dtype=dtype, requires_grad=True)
    z = torch.tensor([0.0, 10.0, 500.0, 5000.0], dtype=dtype)
    nll_z = D.gmm_nll(logits, mu, sigma, z)
    out = temper_nll_z(nll_z, 40.0, 5.0)
    assert bool(torch.isfinite(out).all())
    assert float(out[-1].detach()) < 150.0  # bounded even at |z|=5000 (raw NLL ~ 3.12e6)
    out.sum().backward()
    assert bool(torch.isfinite(mu.grad).all())
    assert bool(torch.isfinite(sigma.grad).all())

    if torch.cuda.is_available():
        u_cpu = torch.tensor([-2.0, 0.5, 39.5, 40.0, 40.5, 250.0, 5e5], dtype=dtype)
        y_cpu = temper_nll_z(u_cpu, 40.0, 5.0)
        y_gpu = temper_nll_z(u_cpu.cuda(), 40.0, 5.0).cpu()
        tol = 1e-5 if dtype == torch.float32 else 1e-12
        assert torch.allclose(y_cpu, y_gpu, rtol=tol, atol=tol)


# ============================================================================== 2. Config, neutrality & Family A
def test_robust_nll_defaults_validation_and_hash_artifact_neutrality():
    # Legacy 3-key contract of LOSS_DEFAULTS & loss_options() stays completely intact.
    assert set(LOSS_DEFAULTS) == {"loss_scale", "loss_ref_ratio_max", "w_brier"}
    assert loss_options({}) == {"loss_scale": "model", "ref_max": None, "w_brier": 0.0}

    cfg = load_config(overrides=BASE)
    for key, default in ROBUST_NLL_DEFAULTS.items():
        assert cfg["train"][key] == default == C.HASH_NEUTRAL_DEFAULTS[f"train.{key}"]
        assert trainer.OPTIONAL_TRAIN_ARTIFACT_DEFAULTS[key] == default

    # Removing the default keys keeps config_hash identical and artifact_train_section clean.
    stripped = copy.deepcopy(cfg)
    for key in ROBUST_NLL_DEFAULTS:
        del stripped["train"][key]
    assert C.config_hash(cfg) == C.config_hash(stripped)
    assert not (set(ROBUST_NLL_DEFAULTS) & set(trainer.artifact_train_section(cfg["train"])))

    # Non-default values change config_hash and are recorded in artifact_train_section.
    on = load_config(overrides=BASE + ["train.nll_soft_cap=40.0", "train.nll_tail_tau=5.0"])
    assert C.config_hash(on) != C.config_hash(cfg)
    sec = trainer.artifact_train_section(on["train"])
    assert sec["nll_soft_cap"] == 40.0 and sec["nll_tail_tau"] == 5.0

    # Schema & option validation reject invalid bounds.
    for bad in ("train.nll_soft_cap=-1.0", "train.nll_tail_tau=0.0", "train.nll_tail_tau=-2.0"):
        with pytest.raises(ConfigError):
            load_config(overrides=BASE + [bad])
    assert robust_nll_options({}) == {"nll_soft_cap": 0.0, "nll_tail_tau": 2.0}
    for bad in ({"nll_soft_cap": -0.1}, {"nll_soft_cap": float("inf")}, {"nll_soft_cap": float("nan")},
                {"nll_tail_tau": 0.0}, {"nll_tail_tau": -1.0}, {"nll_tail_tau": float("nan")}):
        with pytest.raises(LossOptionError):
            robust_nll_options(bad)


def test_family_a_refuses_robust_nll(tmp_path):
    store = daily_store()
    cfg = release_cfg(epochs=1, train__nll_soft_cap=40.0)
    cfg["net"]["family"] = "A"
    cfg["train"]["dedupe_bars"] = False
    with pytest.raises(trainer.TrainingError, match="nll_soft_cap"):
        _run(cfg, tmp_path / "fam_a", store)


# ============================================================================== 3. Full Hybrid multi-res wiring
@pytest.mark.parametrize("bar", ALL_RES_BARS)
@pytest.mark.parametrize("variant", ("REL", "SELF"))
def test_full_hybrid_all_resolutions_enable_robust_nll_and_keep_all_components(bar, variant):
    cfg = _cfg(variant, bar)
    assert cfg["train"]["nll_soft_cap"] == pytest.approx(40.0)
    assert cfg["train"]["nll_tail_tau"] == pytest.approx(5.0)
    assert cfg["train"]["w_nll"] == pytest.approx(0.5)
    assert cfg["train"]["w_crps"] == pytest.approx(1.5)

    # All Full Hybrid modules remain ON.
    net = cfg["net"]
    assert (net["head_shape"], net["encoder"], net["scale_encoder"]) == ("hybrid", "tcn", "transformer")
    assert net["context_fusion"] is True and net["context_pool"] == "state"
    assert net["scale_har_skip"] is True and net["scale_class"] is True and net["scale_mlp"] is True
    assert net["shape_state"] is True and net["head_symmetric"] is True
    assert cfg["feature"]["calendar_har"] is True and cfg["feature"]["extra_scale_features"] is True
    assert cfg["calibration"]["method"] == "conformal_quantile"
    if variant == "REL":
        assert net["cross_channel"] is True and net["rel"] == "xs" and net["rel_hidden"] == 256
        assert net["loc_signals"] == "relative_v2" and net["rel_loc"] is True

    # self_base_config preserves train.nll_soft_cap & train.nll_tail_tau.
    if variant == "REL":
        self_cfg = P.self_base_config(cfg)
        assert self_cfg["train"]["nll_soft_cap"] == pytest.approx(40.0)
        assert self_cfg["train"]["nll_tail_tau"] == pytest.approx(5.0)

    # Causal prefix recommendation remains valid for all 5 resolutions.
    assert recommended_training_context_bars(cfg, bar) >= 1


@pytest.mark.parametrize("bar", ALL_RES_BARS)
@pytest.mark.parametrize("variant", ("REL", "SELF"))
def test_core_v2_and_release_profile_keep_nll_soft_cap_disabled(bar, variant):
    rel_prof = P.release_profile(variant, bar)
    assert "train.nll_soft_cap" not in rel_prof
    assert "train.nll_tail_tau" not in rel_prof
    for preset in ("core", "v2"):
        cfg = _cfg(variant, bar, preset=preset)
        assert cfg["train"]["nll_soft_cap"] == 0.0
        assert cfg["train"]["nll_tail_tau"] == 2.0


# ============================================================================== 4. End-to-end training & Stage C
def _make_flash_spike_store(path, seed: int = 17) -> tuple[Store, dict]:
    """Synthetic 4-stream daily store with one quiet stream that suffers a sharp flash shock,
    producing extreme raw |z| > 80 and raw per-cell NLL > 500 on training batches."""
    bar_s = 86400.0
    n_bars = 260
    bars, instruments = make_synthetic_bars("leadlag", 4, n_bars, bar_s, seed=seed)
    bars = bars.copy()
    mask0 = bars["instrument_id"] == "SYN00"
    n0 = int(mask0.sum())
    # Turn SYN00 into a very quiet series with a sharp +35% flash shock at bar 110.
    rng = np.random.default_rng(seed + 101)
    lr = rng.normal(0.0, 0.0004, size=n0)
    lr[110] = 0.30
    close = 100.0 * np.exp(np.cumsum(lr))
    open_ = np.concatenate(([100.0], close[:-1]))
    hi = np.maximum(open_, close) * (1.0 + 0.0002)
    lo = np.minimum(open_, close) * (1.0 - 0.0002)
    bars.loc[mask0, "open"] = open_
    bars.loc[mask0, "high"] = hi
    bars.loc[mask0, "low"] = lo
    bars.loc[mask0, "close"] = close

    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    store = Store.build(bars, MetaTable.from_dict(instruments), name="syn_spike")
    store.save(path)
    sids = sorted(store.streams)
    times = store.data(sids[0]).close_time
    iso = lambda ns: str(np.datetime64(int(ns), "ns")) + "Z"
    split = {
        "train_start": iso(times[0]),
        "train_end": iso(times[185]),
        "validation_start": iso(times[185]),
        "validation_end": iso(times[235]),
    }
    return store, split


def test_e2e_flash_spike_training_bounds_nll_and_preserves_diagnostics_and_resume(tmp_path):
    store, split = _make_flash_spike_store(tmp_path / "spike_store")
    panel = [{"name": "P-SPIKE", "path": str(tmp_path / "spike_store"), "bar_seconds": 86400.0}]
    base_extra = P.preset_overrides(P.FULL_HYBRID_PRESET, "SELF", 86400.0)
    base_extra.update({
        "net.d_model": 16,
        "data.eval_dh": [[1, 1], [1, 3]],
        "data.horizon_max": 3,
        "data.row_stride": 1,
        "train.row_stride": 1,
        "train.anchor_phase": "fixed",      # tiny fixture: every bar an anchor (no rotation)
        "train.cold_start_bars": 0,
        "train.max_epochs": 2,
        "train.patience": 5,
        "train.deterministic": True,
        "train.w_nll": 1.0,
        "train.w_crps": 1.0,
        "train.w_brier": 0.05,
        "train.loss_diagnostics": True,
        "train.loss_horizon_diagnostics": True,
        "train.selection_stride": 1,
        "train.selection_max_rows": 32,
        "calibration.method": "none",
        "label.span_slack_seconds": 0,
    })
    cfg_raw = P.profile_config("SELF", 86400, panels=panel, split=split, device="cpu", seed=11,
                               extra={**base_extra, "train.nll_soft_cap": 0.0, "train.nll_tail_tau": 2.0})
    cfg_cap = P.profile_config("SELF", 86400, panels=panel, split=split, device="cpu", seed=11,
                               extra={**base_extra, "train.nll_soft_cap": 40.0, "train.nll_tail_tau": 5.0})

    out_raw = tmp_path / "run_raw"
    out_cap = tmp_path / "run_cap"
    trainer.train(cfg_raw, out_raw, device="cpu", store=store)
    trainer.train(cfg_cap, out_cap, device="cpu", store=store)

    rep_raw = json.loads((out_raw / "training.json").read_text())
    rep_cap = json.loads((out_cap / "training.json").read_text())
    h_raw = rep_raw["history"][0]
    h_cap = rep_cap["history"][0]
    d_raw = h_raw["loss_diagnostics"]
    d_cap = h_cap["loss_diagnostics"]

    # Exact additive loss decomposition holds with temper_nll_z enabled.
    comp_sum = sum(d_cap[k] for k in ("weighted_nll", "weighted_crps", "weighted_brier", "weighted_rank", "regularization"))
    assert math.isclose(comp_sum, d_cap["total"], rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(d_cap["total"], h_cap["train_loss"], rel_tol=1e-6, abs_tol=1e-6)
    assert "horizon_loss_diagnostics" in h_cap

    # Extreme spike NLL is massively bounded compared to untempered NLL.
    assert d_raw["max_valid_nll"] > 500.0
    assert d_cap["max_valid_nll"] < 120.0
    assert d_cap["max_batch_loss"] < d_raw["max_batch_loss"] * 0.25
    assert d_cap["total"] < d_raw["total"] * 0.5
    # The surrogate alone cannot establish better density fitting. Preserve the
    # original density score on these same cap-trained predictions and labels.
    assert d_cap["untempered"]["max_valid_nll"] > 500.0
    assert d_cap["untempered"]["coverage_fraction"] == 1.0
    assert d_cap["untempered"]["tempered_valid_labels"] > 0
    assert max(c["untempered"]["max_valid_nll"] for c in h_cap["horizon_loss_diagnostics"].values()) == d_cap["untempered"]["max_valid_nll"]

    # Checkpoint stop + resume bit-equality with robust NLL enabled.
    from rmf.artifact import load_artifact
    from rmf.controls import TrainControls, TrainingStopped
    stop = {"yes": False}
    def _on_prog(e):
        if e["phase"] == "epoch_end" and e["epoch"] >= 1:
            stop["yes"] = True
    out_res = tmp_path / "run_res"
    with pytest.raises(TrainingStopped):
        trainer.train(cfg_cap, out_res, device="cpu", store=store,
                      controls=TrainControls(on_progress=_on_prog, should_stop=lambda: stop["yes"],
                                             checkpoint_every_steps=2, progress_every_steps=2))
    resumed = trainer.train(cfg_cap, out_res, device="cpu", store=store, resume=True)
    a_full = load_artifact(out_cap / "model.rmf")
    a_res = load_artifact(out_res / "model.rmf")
    assert set(a_full.tensors) == set(a_res.tensors)
    assert all(a_full.tensors[k].tobytes() == a_res.tensors[k].tobytes() for k in a_full.tensors)
    assert [h["loss_diagnostics"] for h in rep_cap["history"]] == [h["loss_diagnostics"] for h in resumed["history"]]


def test_relational_stage_c_data_loss_honors_robust_nll():
    """Stage C relational.data_loss is bit-identical at nll_soft_cap=0 and tempers extreme outliers when > 0."""
    n, q, k, s_dim, m_dim = 8, 2, 2, 3, 2
    g = torch.Generator().manual_seed(7)
    y = torch.randn(n, q, generator=g, dtype=torch.float64) * 0.01
    y[0, 0] = 2.0  # extreme flash outlier -> |z| = 200 -> raw NLL ~ 20,000!
    cache = {
        "logits": torch.zeros(n, q, k, dtype=torch.float64),
        "mu": torch.zeros(n, q, k, dtype=torch.float64),
        "sigma": torch.ones(n, q, k, dtype=torch.float64),
        "f": torch.zeros(n, q, dtype=torch.float64),
        "scale": torch.full((n, q), 0.01, dtype=torch.float64),
        "y": y,
        "valid": torch.ones(n, q, dtype=torch.bool),
        "pair": torch.zeros(n, q, dtype=torch.float64),
    }
    xs_stat = torch.randn(n, s_dim, generator=g, dtype=torch.float64)
    gidx = torch.zeros(n, dtype=torch.long)
    psi = torch.ones(q, m_dim, dtype=torch.float64)
    P_load = torch.zeros(1, s_dim, m_dim, dtype=torch.float64)
    dev = torch.device("cpu")

    raw_default = R.data_loss(cache, xs_stat, gidx, psi, P_load, clip=1.0, w_nll=1.0, w_crps=0.0, dev=dev)
    raw_zero = R.data_loss(cache, xs_stat, gidx, psi, P_load, clip=1.0, w_nll=1.0, w_crps=0.0, dev=dev,
                           nll_soft_cap=0.0, nll_tail_tau=2.0)
    capped = R.data_loss(cache, xs_stat, gidx, psi, P_load, clip=1.0, w_nll=1.0, w_crps=0.0, dev=dev,
                         nll_soft_cap=40.0, nll_tail_tau=5.0)
    assert raw_default == raw_zero
    assert raw_default > 1000.0
    assert capped < 20.0

    # When all returns are normal (|z| <= 2 -> nll_z < 40), capped and raw are bit-identical!
    cache_clean = dict(cache, y=torch.clamp(y, -0.02, 0.02))
    c_raw = R.data_loss(cache_clean, xs_stat, gidx, psi, P_load, clip=1.0, w_nll=1.0, w_crps=0.0, dev=dev)
    c_cap = R.data_loss(cache_clean, xs_stat, gidx, psi, P_load, clip=1.0, w_nll=1.0, w_crps=0.0, dev=dev,
                        nll_soft_cap=40.0, nll_tail_tau=5.0)
    assert c_raw == c_cap
