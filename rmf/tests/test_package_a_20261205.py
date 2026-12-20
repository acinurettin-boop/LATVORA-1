"""package A: relative rough-volatility floor (feature + live state parity) and the unbiased drift penalty."""
from __future__ import annotations

import dataclasses

import numpy as np
import torch

from test_latvora_v2 import v2_store  # noqa: F401  (fixture)

from rmf import config as C
from rmf import features as FT


def test_relative_rough_floor_removes_the_flat_close_cliff_and_stays_hash_neutral_when_off():
    base = dataclasses.replace(FT.FeatureConfig.from_config(C.load_defaults()), rough_vol_features=True)
    rel = dataclasses.replace(base, rough_vol_floor="relative")
    assert base.hash() == dataclasses.replace(base, rough_vol_floor="absolute").hash() != rel.hash()
    rng = np.random.default_rng(3)
    r = rng.normal(0., 5e-4, 400)
    r[::7] = 0.0                                          # repeated closes
    vol = np.full(400, 5e-4)
    obs = np.ones(400, bool)
    old = FT.rough_vol_state_series(r, None, vol, obs, base)
    new = FT.rough_vol_state_series(r, None, vol, obs, rel)
    # the VoV column no longer jumps on every flat bar, and the level columns sit nearer 0
    assert new[100:, 4].mean() < old[100:, 4].mean() - 0.5
    assert abs(new[100:, 0].mean()) < abs(old[100:, 0].mean())


def test_unbiased_drift_penalty_is_zero_for_a_centred_signal_on_average():
    # (S^2 - sum z^2) / (n (n - 1)) is an unbiased estimate of mu^2: averaged over draws ~0 for mu = 0, ~mu^2 otherwise
    g = torch.Generator().manual_seed(0)
    for mu in (0.0, 0.5):
        z = mu + torch.randn(20000, 5, generator=g, dtype=torch.float64)
        s, q, n = z.sum(1), (z * z).sum(1), 5.0
        est = (s * s - q) / (n * (n - 1.0))
        assert abs(float(est.mean()) - mu * mu) < 0.02


def test_unbiased_drift_and_epoch_ema_train_and_stay_hash_neutral(v2_store, tmp_path):
    from test_loss_options import BASE, V2_WEIGHTS, _train_cfg
    from rmf import trainer
    cfg0 = C.load_config(overrides=BASE)
    for key, on in (("train.loc_mean_unbiased", "true"), ("train.ema_half_life_epochs", "0.35")):
        assert C.config_hash(C.load_config(overrides=BASE + [f"{key}={on}"])) != C.config_hash(cfg0)
    store, _ = v2_store
    cfg = _train_cfg(
        mode="self", epochs=1, net__loc_mode="structured", net__head_scale="unit", net__head_shape="pooled",
        net__drift_mode="zero", net__mixture_k=4, net__scale_encoder="summary", net__scale_encoder_width=8,
        net__scale_encoder_depth=1, net__scale_encoder_loc=True, net__head_symmetric=True, net__cross_channel=False,
        net__scale_pool_stats=["mean"], train__loc_mean_l2=1.0, train__loc_mean_unbiased=True,
        train__ema_half_life_epochs=0.35,
    )
    rep = trainer.train(cfg, tmp_path / "pa", device="cpu", weights=V2_WEIGHTS, store=store)
    assert np.isfinite(rep["selection"]["raw_score"])
