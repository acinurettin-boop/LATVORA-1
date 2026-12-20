"""Time order, uncertainty shrinkage and the checkpoint selection report."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtr

from rmf import calibration, profiles, trainer
from test_weights_equal import _plain_cfg, world


def gaussian_crps(outcome, scale):
    u = np.asarray(outcome) / scale
    return scale * (u * (2 * ndtr(u) - 1) + math.sqrt(2 / math.pi) * np.exp(-u*u/2) - 1/math.sqrt(math.pi))


def test_daily_rel_cannot_refit_spread_before_any_long_label_matures(monkeypatch):
    day = 86_400_000_000_000
    asof = np.arange(36, dtype=np.int64) * day
    n = len(asof)
    key = (1, 21)
    z = np.where(np.arange(n) % 2, -.15, .15)
    rows = dict(asof=asof, d=np.ones(n,int), h=np.full(n,21), label_avail=asof+22*day,
                w=np.ones((n,1)), mu=np.zeros((n,1)), sigma=np.ones((n,1)), z=z)
    raw = float(gaussian_crps(z, 1.).mean())
    # All labels mature before the end. The second block starts on day 20, before
    # the first 22-bar label matures. There are no forecasts in the third block.
    assert rows["label_avail"].max() < 60*day
    monkeypatch.setattr(trainer, "selection_pass", lambda *a, **kw: {"rows": rows, "per_dh": {key: raw}})
    overrides = profiles.preset_overrides(profiles.FULL_HYBRID_PRESET, "REL", 86400.)
    run = SimpleNamespace(net=None, prep=None, panel=SimpleNamespace(name="P"), sel_items=[], dcfg=None, lcfg=None,
                          sel_start=0, sel_end=60*day, train_start=-100*day, dev="cpu", placebo=False, eval_seed=11,
                          bsz=16, wts=calibration.ProtocolWeights({("P",1,21):1.}),
                          sel_spread=overrides["train.selection_spread"], cfg={"calibration":{"support_shrink":8.}})
    _, score = trainer._selection_score(run, cv=True)
    assert score == pytest.approx(raw, abs=1e-14)
    # Explicit historic settings still reproduce the older artifact's selection.
    run.sel_spread = "cv"
    _, historical = trainer._selection_score(run, cv=True)
    assert historical < raw - .08


def test_forward_gate_compares_the_support_adjusted_distribution():
    asof = np.repeat(np.r_[0:40, 60:90], 2)
    available = asof + 21
    shape = (len(asof),1)
    outcomes = np.where(asof < 60, 2., .91)
    args = (np.ones(shape), np.zeros(shape), np.ones(shape), outcomes, np.ones(len(asof)), np.full(len(asof),21), [(1,21)])
    opts = dict(min_rows=8, asof=asof, label_avail=available, fit_span=(0,120), gate_blocks=2, forward_gate=True)
    record = calibration.fit_sigma_scale(*args, **opts, support_shrink=8.)["knots"][0]
    fold, = record["gate"]["folds"]
    # The fit contains two disjoint 21-bar windows regardless of duplicate dates.
    # For a standard Gaussian, fitting a common width by NLL gives RMS(outcomes).
    expected = 2. ** (2. / 10.)
    assert fold["n_fit"] == 78
    assert fold["scale"] == pytest.approx(expected, rel=1e-8)
    assert fold["crps_after"] == pytest.approx(gaussian_crps(.91, expected), abs=1e-9)
    assert fold["crps_before"] == pytest.approx(gaussian_crps(.91, 1.), abs=1e-12)
    assert record["gate"]["kept"] and record["scale"] != 1.
    unshrunk = calibration.fit_sigma_scale(*args, **opts)["knots"][0]
    assert not unshrunk["gate"]["kept"] and unshrunk["scale"] == 1.


def test_epoch_unadjusted_score_belongs_to_the_selected_weights(world, tmp_path):
    cfg = _plain_cfg(world, calibration__weights_version=calibration.EQUAL_EVAL_DH)
    cfg["train"].update(selection_spread="forward", selection_weights="ema", ema_decay=.95, max_epochs=2)
    folder = tmp_path / "trained"
    report = trainer.train(cfg, folder, device="cpu", store=world["hourly"])
    row = next(v for v in report["history"] if v["epoch"]==report["best_epoch"])
    assert row["selection_weights"] == "ema"
    assert row["selection_unadjusted_score"] == pytest.approx(report["selection"]["raw_score"], abs=1e-10)
