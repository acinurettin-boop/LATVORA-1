"""Cost-aware decision surface (``rmf.decision``), coverage-conditional offsets (``fit_offsets_guarded``) and the
closed-form location read-out (``train.loc_readout``)."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest
from scipy.stats import norm

from rmf import config as C
from rmf import decision as DEC
from rmf import loc_readout as LR
from rmf import trainer
from rmf.config import load_config
from rmf.quantile_calibration import QuantileOffsets, fit_offsets_guarded, mean_pinball_loss
from test_latvora_v2 import WEIGHTS, _train_cfg, v2_store  # noqa: F401  (fixture)

DAY = 86_400_000_000_000
LEVELS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)


def test_surface_of_a_gaussian_matches_the_closed_forms_and_drops_the_convexity_term():
    mu, sd, c = np.array([0.0, 0.004, -0.004]), np.array([0.10, 0.02, 0.02]), 27.0
    s = DEC.surface_from_mixture(np.zeros((3, 1)), mu[:, None], sd[:, None], c)
    np.testing.assert_allclose(s["p_long"], norm.sf((math.log1p(c / 1e4) - mu) / sd), rtol=1e-9)
    np.testing.assert_allclose(s["p_short"], norm.cdf((math.log1p(-c / 1e4) - mu) / sd), rtol=1e-9)
    np.testing.assert_allclose(s["mean_bps"], 1e4 * np.expm1(mu + sd ** 2 / 2), rtol=1e-9)
    np.testing.assert_allclose(s["baseline_mean_bps"], 1e4 * np.expm1(sd ** 2 / 2), rtol=1e-9)
    np.testing.assert_allclose(s["excess_bps"], 1e4 * (np.exp(mu + sd ** 2 / 2) - np.exp(sd ** 2 / 2)), rtol=1e-9)
    # a 10 % volatility, zero-location row has E[R] = +50 bps > cost, but no location: it never trades
    assert s["mean_bps"][0] > c and abs(s["excess_bps"][0]) < 1e-9
    assert DEC.decide(s, p_min=0.5).tolist() == [0, 0, 0]


def test_pool_surface_uses_public_moments_of_the_same_log_return_law():
    from types import SimpleNamespace
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    mu = np.array([[.02], [-.03]])
    sigma = np.array([[.1], [.2]])
    pool = PITPool([CalibratedMixture(np.ones_like(mu), mu, sigma)])
    mean, variance = pool.log_moments()
    np.testing.assert_allclose(mean, mu[:, 0])
    np.testing.assert_allclose(variance, sigma[:, 0] ** 2)
    public = SimpleNamespace(n=pool.n, cdf=pool.cdf, prob_above=pool.prob_above,
                             arithmetic_moments=pool.arithmetic_moments, log_moments=pool.log_moments)
    expected = DEC.surface_from_mixture(np.zeros_like(mu), mu, sigma, 27.)
    actual = DEC.surface_from_pool(public, 27.)
    assert actual.pop("schema_version") == expected.pop("schema_version")
    for key, values in actual.items():
        np.testing.assert_allclose(values, expected[key])


def test_decision_retains_signed_log_location_of_a_rare_negative_component():
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = 96
        odds = Decimal(-750).exp()
        location = odds * Decimal(-1e300) / (1 + odds)
        gross_centered = (Decimal(.01)**2 / 2 - location).exp() / (1 + odds)
        expected = float((location.exp() - 1) * gross_centered * 10_000)
    with np.errstate(all="raise"):
        surface = DEC.surface_from_mixture([[0., -750.]], [[0., -1e300]], [[.01, .01]], 0.)
    assert surface["excess_bps"][0] == pytest.approx(expected, rel=1e-12, abs=0.)


def test_raw_surface_does_not_authorize_actions():
    base = dict(p_long=[0.6, 0.6, 0.4, 0.2], p_short=[0.3, 0.3, 0.55, 0.7], mean_bps=[40.0, 10.0, -40.0, -60.0])
    s = DEC.surface(base["p_long"], base["p_short"], base["mean_bps"], 27.0)
    assert DEC.decide(s).tolist() == [0, 0, 0, 0]
    with pytest.raises(DEC.DecisionError):
        DEC.surface([0.7], [0.4], [0.0], 27.0)                # p_long + p_short > 1
    with pytest.raises(DEC.DecisionError):
        DEC.surface([0.5], [0.4], [0.0], -1.0)
    with pytest.raises(DEC.DecisionError):
        DEC.decide(s, p_min=1.0)


def test_platt_keeps_tail_curvature_on_separable_symmetric_outcomes():
    p = np.tile([.2, .8], 32)
    y = np.tile([0., 1.], 32)
    a, b = DEC._fit_platt(p, y, 1e-17)
    assert abs(a) < 1e-10
    # Separable mirrored rows push the slope to its box instead of overflowing the tails.
    assert b == DEC.PLATT_SLOPE_MAX
    x = np.log(4.)
    ridge = 1.
    a, b = DEC._fit_platt(p, y, ridge)
    # Below the box, the slope gradient of the 64 rows balances the logit-variance prior.
    assert b < DEC.PLATT_SLOPE_MAX
    assert 64. * x / (1. + np.exp(x*b)) == pytest.approx(2.*ridge*x*x*(b-1.), rel=1e-9, abs=0.)


def test_excess_preserves_small_direction_and_large_negative_log_shift():
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    mu = np.array([1e-20, -1e-20, -50., -25.])
    sigma = np.full((len(mu), 1), .1)
    pool = PITPool([CalibratedMixture(np.ones_like(sigma), mu[:, None], sigma)])
    expected_base = 1e4 * np.expm1(.005)
    expected_excess = 1e4 * np.exp(.005) * np.expm1(mu)
    for surface in (DEC.surface_from_mixture(np.zeros_like(sigma), mu[:, None], sigma, 0.),
                    DEC.surface_from_pool(pool, 0.)):
        np.testing.assert_allclose(surface["baseline_mean_bps"], expected_base, rtol=1e-11)
        np.testing.assert_allclose(surface["excess_bps"], expected_excess, atol=0., rtol=1e-12)


def test_pit_centering_preserves_unequal_member_weights_and_shape_under_translation():
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    def make_pool(shift):
        weights = np.array([[.4, .6]])
        scales = np.array([[.12, .06]])
        u, g = np.array([0., .3, 1.]), np.array([[0., .6, 1.]])
        return PITPool([CalibratedMixture(weights, np.array([[.01, -.03]])+shift, scales, u, g),
                        CalibratedMixture(weights, np.array([[-.02, .04]])+shift, scales)], [.2, .8])

    reference = make_pool(0.)
    base = np.expm1(np.log1p(reference.arithmetic_moments()[0])-reference.log_moments()[0])
    shifted = DEC.surface_from_pool(make_pool(-45.), 27.)
    np.testing.assert_allclose(shifted["baseline_mean_bps"], base*1e4, rtol=3e-12)
    np.testing.assert_allclose(shifted["excess_bps"], (1+base)*1e4*np.expm1(reference.log_moments()[0]-45),
                               rtol=3e-12)


def test_pool_decision_does_not_require_representable_arithmetic_variance():
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    pool = PITPool([CalibratedMixture([[1.]], [[.01]], [[20.]])])
    got = DEC.surface_from_pool(pool, 27.)
    np.testing.assert_allclose(got["excess_bps"], [1e4*np.exp(200)*np.expm1(.01)], rtol=1e-13)


@pytest.mark.parametrize("p_low", [.05, .01, 1e-6])
def test_overconfident_platt_fit_reaches_the_convex_optimum(p_low):
    from scipy.optimize import brentq

    p = np.repeat([p_low, 1. - p_low], 100)
    y = np.tile(np.arange(100) % 2, 2)
    x = np.log(p / (1. - p))
    prior = 2. * DEC.PLATT_RIDGE * max(np.var(x), 1e-4)
    slope = brentq(lambda b: np.sum(x * (1. / (1. + np.exp(-b*x)) - y)) + prior * (b - 1.), 0., 1.)
    intercept, observed = DEC._fit_platt(p, y, DEC.PLATT_RIDGE)
    assert intercept == pytest.approx(0., abs=1e-7)
    assert observed == pytest.approx(slope, abs=1e-8)


def test_decision_location_is_invariant_to_logits_offset_and_inactive_components():
    base = DEC.surface_from_mixture([[0., 0.]], [[.03, .01]], [[.02, .01]], 27.)
    for lw in ([1e20, 1e20, -np.inf], [0., 0., -np.inf]):
        actual = DEC.surface_from_mixture([lw], [[.03, .01, np.nan]], [[.02, .01, np.nan]], 27.)
        for key in ("excess_bps", "p_long", "p_short", "mean_bps"):
            np.testing.assert_allclose(actual[key], base[key], atol=1e-12, rtol=1e-14)
    with pytest.raises(DEC.DecisionError) as err:
        DEC.surface_from_mixture([[0.]], [[.03]], [[-.02]], 0.)
    assert err.value.code == "DECISION_SCALE_INVALID"


def _cal_rows(n, informative, seed=0):
    rng = np.random.default_rng(seed)
    asof = np.sort(rng.integers(0, 200, n)) * DAY
    true = rng.uniform(0.3, 0.6, n)
    y = (rng.uniform(size=n) < true).astype(float)
    p = true if informative else rng.uniform(0.3, 0.6, n)
    return p, y, asof


def test_probability_calibration_keeps_an_informative_probability_and_drops_noise():
    p, y, asof = _cal_rows(6000, informative=True)
    cal = DEC.NetProbabilityCalibration.fit("long", p, y, asof, cost_bps=27.0)
    assert cal.method in ("identity", "platt") and cal.held_out_brier[cal.method] < cal.held_out_brier["climatology"]
    p, y, asof = _cal_rows(6000, informative=False)
    cal = DEC.NetProbabilityCalibration.fit("long", p, y, asof, cost_bps=27.0)
    assert cal.method == "climatology"
    out = cal.apply(np.array([0.1, 0.9]))
    assert out[0] == out[1] == pytest.approx(y.mean())
    doc = cal.as_document()
    assert DEC.NetProbabilityCalibration.from_document(doc).revision == cal.revision
    doc["params"] = {"rate": 0.9}
    with pytest.raises(DEC.DecisionError):
        DEC.NetProbabilityCalibration.from_document(doc)
    few = DEC.NetProbabilityCalibration.fit("short", p[:50], y[:50], asof[:50], cost_bps=27.0)
    assert few.method == "identity" and few.held_out_brier == {}


def test_expected_calibration_preserves_the_finite_mse_and_linear_fit_after_scaling():
    # All three MSEs fit in binary64. Only the unreduced sums overflow.
    unit = np.tile([-1., 1.], 300)
    ref = DEC.ExpectedReturnCalibration.fit(unit, .25*unit, np.arange(len(unit)), cost_bps=27., methods=DEC.EXPECTED_METHODS)
    big = 4e153
    reg = DEC.ExpectedReturnCalibration.fit(big*unit, .25*big*unit, np.arange(len(unit)), cost_bps=27., methods=DEC.EXPECTED_METHODS)
    assert reg.method == ref.method == "linear"
    # Slope .25 shrunk only by the row ridge (formerly halved to .125), the same after power-of-two scaling.
    assert .25 * .9 < ref.params["b"] < .25 and reg.params["b"] == pytest.approx(ref.params["b"])
    for method, mse in reg.held_out_mse.items():
        assert mse/big/big == pytest.approx(ref.held_out_mse[method])
    np.testing.assert_allclose(reg.apply(big*unit)/big, ref.apply(unit))


def test_decision_calibration_without_direction_information_never_trades():
    rng = np.random.default_rng(3)
    n = 3000
    asof = np.sort(rng.integers(0, 120, n)) * DAY
    sd = rng.uniform(0.02, 0.10, n)
    loc = rng.normal(0, 0.002, n)                            # a location that carries no information
    y_log = rng.normal(0, sd)
    s = DEC.surface_from_mixture(np.zeros((n, 1)), loc[:, None], sd[:, None], 27.0)
    cal = DEC.DecisionCalibration.fit(s, 1e4 * np.expm1(y_log), asof)
    adj = cal.apply(s)
    assert adj["calibrated"]
    for mapping in (cal.long, cal.short):
        assert mapping.held_out_brier[mapping.method] == min(mapping.held_out_brier.values())
    assert all(report["reason"] == "MATURITY_UNAVAILABLE" for report in cal.profitability.values())
    assert (DEC.decide(adj) == 0).all()
    with pytest.raises(DEC.DecisionError):
        cal.apply(DEC.surface_from_mixture(np.zeros((n, 1)), loc[:, None], sd[:, None], 10.0))


def test_calibrated_exclusive_tail_probabilities_stay_on_the_simplex():
    up = np.arange(240) % 2 == 0
    surf = DEC.surface(np.where(up, .45, .1), np.where(up, .1, .45), np.zeros(240), 20.)
    cal = DEC.DecisionCalibration.fit(surf, np.where(up, 50., -50.), np.arange(240) * DAY)
    probe = DEC.surface([.45, .45], [.45, .1], [0., 0.], 20.)
    result = cal.apply(probe)
    independent = np.column_stack((cal.long.apply(probe["p_long"]), cal.short.apply(probe["p_short"])))
    actual = np.column_stack((result["p_long"], result["p_short"]))
    assert independent[0].sum() > 1.7 and independent[1].sum() <= 1.
    np.testing.assert_allclose(actual[0], [.5, .5], atol=1e-14)
    np.testing.assert_array_equal(actual[1], independent[1])
    for event in ([0, 0], [1, 0], [0, 1]):
        assert np.sum((actual[0] - event)**2) < np.sum((independent[0] - event)**2)


def test_calibration_needs_a_later_issue_and_mature_fit_labels():
    p = np.full(180, .45)
    surf = DEC.surface(p, p, p * 0., 20.)
    at = np.repeat([0, 1, 2], 60)
    for cal in (DEC.DecisionCalibration.fit(surf, p * 0., at * 0),
                DEC.DecisionCalibration._fit_with_maturity(surf, p * 0., at, np.maximum(at, 2))):
        assert cal.long.held_out_brier == cal.short.held_out_brier == cal.expected.held_out_mse == {}
        assert cal.long.method == cal.short.method == cal.expected.method == "identity"
    # A cohort of simultaneous decisions straddles both nominal row cuts.
    at = np.repeat([0, 1, 2, 3], [90, 60, 10, 20])
    y = np.where(at == 1, 50., 0.)
    cal = DEC.DecisionCalibration.fit(surf, y, at, holdout=0.2, min_rows=80)
    assert cal.long.held_out_brier["climatology"] == 1.0
    assert cal.long.rows == 150


def test_ridge_trains_only_on_explicit_anchors(v2_store, tmp_path, monkeypatch):
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, net__loc_mode="structured", net__head_scale="unit",
                     net__head_shape="pooled", net__drift_mode="zero", net__loc_own=True,
                     net__cross_channel=False, train__loc_readout="ridge", train__dedupe_bars=True)
    sid = sorted(store.streams)[0]
    times = store.data(sid).available
    items = [(sid, k, int(times[k])) for k in range(55, 96, 2)]
    examined = []
    original = LR.collect

    def collect(net, batches, **kwargs):
        def inspect():
            for batch, tensors, scale in batches:
                examined.extend(zip(batch["target_sid"], map(int, batch["asof"])))
                yield batch, tensors, scale
        return original(net, inspect(), **kwargs)

    monkeypatch.setattr(LR, "collect", collect)
    repeated = items + [(sid, items[0][1], items[0][2] + 1)]
    rep = trainer.train(cfg, tmp_path / "limited", device="cpu", weights=WEIGHTS, store=store, train_items=repeated)
    assert rep["loc_readout"]["train_anchors"] == len(items)
    assert examined == [(s, t) for s, _, t in items]


def test_ridge_placebo_uses_placebo_batches(v2_store, tmp_path, monkeypatch):
    from test_latvora_v2 import PILOT_V2
    store, _ = v2_store
    cfg = _train_cfg(shape=PILOT_V2, mode="placebo", epochs=1, net__loc_mode="structured",
                     net__drift_mode="zero", net__loc_own=True, net__head_scale="unit",
                     net__head_shape="pooled", train__loc_readout="ridge")
    build = trainer.build_batch
    stage = trainer._loc_readout_stage
    flags = []

    def capture(run, cfg):
        def build_for_readout(*args, **kwargs):
            flags.append(kwargs["placebo"])
            return build(*args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(trainer, "build_batch", build_for_readout)
            return stage(run, cfg)

    monkeypatch.setattr(trainer, "_loc_readout_stage", capture)
    trainer.train(cfg, tmp_path / "placebo", device="cpu", weights=WEIGHTS, store=store)
    assert flags and all(flags)


def test_candidate_checked_by_gate_is_exactly_exported(v2_store, tmp_path, monkeypatch):
    from rmf.artifact import load_artifact
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, net__loc_mode="structured", net__loc_own=True,
                     net__head_scale="unit", net__head_shape="pooled", train__loc_readout="ridge")
    seen, calls = {}, []

    def learned_increment(run, cfg):
        calls.append(True)
        weight = run.net.loc_own.own_weight.detach()
        weight.add_(.125)
        return {"status": "ADMITTED"}

    def check(run):
        weights, _ = trainer.selected_candidate(run)
        seen.update({k:v.cpu().numpy().copy() for k,v in weights.items()})
        run.net.loc_own.own_weight.detach().zero_()

    monkeypatch.setattr(trainer, "_loc_readout_stage", learned_increment)
    out = tmp_path / "checked"
    trainer.train(cfg, out, device="cpu", weights=WEIGHTS, store=store, hooks={"before_finalize": check})
    exported = load_artifact(out / "model.rmf").tensors
    assert len(calls) == 1 and seen.keys() == exported.keys()
    for k, v in seen.items():
        np.testing.assert_array_equal(v, exported[k])


@pytest.mark.parametrize("failure", ["selection_exception", "infinite_baseline", "nan_candidate"])
def test_ridge_restores_weights_if_selection_cannot_validate_candidate(v2_store, tmp_path, monkeypatch, failure):
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, net__loc_mode="structured", net__loc_own=True,
                     net__head_scale="unit", net__head_shape="pooled", train__loc_readout="ridge")
    stage = trainer._loc_readout_stage
    observed = {}

    def check_stage(run, config):
        p = run.net.loc_own.own_weight
        observed["parameter"], observed["before"] = p, p.detach().clone()
        count = 0

        def selection(run):
            nonlocal count
            count += 1
            if failure == "infinite_baseline":
                return {}, float("inf")
            if count == 1:
                return {}, .6
            assert not p.equal(observed["before"])
            if failure == "selection_exception":
                raise trainer.TrainingError("selection failed after candidate installation")
            return {}, float("nan")

        def fit(rows):
            return {"loc_own": {"delta": np.full(p.numel(), .125), "cv_gain": True}}

        with monkeypatch.context() as local:
            local.setattr(trainer, "_selection_score", selection)
            local.setattr(LR, "fit", fit)
            return stage(run, config)

    monkeypatch.setattr(trainer, "_loc_readout_stage", check_stage)
    with pytest.raises((trainer.TrainingError, LR.LocationReadoutError)) as err:
        trainer.train(cfg, tmp_path / failure, device="cpu", weights=WEIGHTS, store=store)
    assert err.value.code == ("LATVORA_TRAINING_INVALID" if failure == "selection_exception" else
                              "LATVORA_READOUT_NONFINITE")
    assert observed["parameter"].equal(observed["before"])


def test_ridge_cannot_write_a_frozen_location_parameter():
    from types import SimpleNamespace
    from rmf.models.loc_signals import OwnSignals
    from rmf.models.net import NetConfig
    own = OwnSignals(NetConfig(cat_vocab_sizes=(2,) * 5))
    net = SimpleNamespace(loc_own=own)
    assert LR.readout_targets(net)
    saved = own.own_weight.detach().clone()
    own.requires_grad_(False)
    fake = {"loc_own": {"delta": np.ones(saved.numel())}}
    assert not LR.readout_targets(net) and not LR.apply(net, fake)
    assert own.own_weight.equal(saved)


def _quantile_rows(n, width, seed=0, days=180):
    rng = np.random.default_rng(seed)
    asof = np.sort(rng.integers(0, days, n)) * DAY
    y = rng.normal(0, 100.0, n)
    z = norm.ppf(LEVELS)
    q = np.broadcast_to(width * 100.0 * z, (n, len(LEVELS))).copy()
    return q, y, asof


def test_guarded_offsets_correct_a_persistent_miscalibration():
    q, y, asof = _quantile_rows(4000, width=0.6)              # every interval 40 % too narrow, all the time
    cal, rep = fit_offsets_guarded(LEVELS, q, y, asof)
    assert rep["admitted"] and rep["check_pinball_offsets_bps"] < rep["check_pinball_none_bps"]
    off = np.asarray(cal.offsets_bps)
    assert off[0] < 0 < off[-1] and off[3] == 0.0             # tails widened; the unbiased median is not significant
    assert QuantileOffsets.from_document(cal.as_document()).revision == cal.revision
    q2, y2, _ = _quantile_rows(4000, width=0.6, seed=1)
    assert mean_pinball_loss(LEVELS, cal.apply(LEVELS, q2), y2) < mean_pinball_loss(LEVELS, q2, y2)


def test_guarded_offsets_refuse_a_miscalibration_that_reverses_out_of_time():
    qa, ya, aa = _quantile_rows(2700, width=0.5, seed=2, days=120)        # narrow in the first two thirds
    qb, yb, ab = _quantile_rows(1300, width=2.0, seed=3, days=60)         # wide afterwards
    q, y, asof = np.vstack([qa, qb]), np.concatenate([ya, yb]), np.concatenate([aa, ab + 120 * DAY])
    cal, rep = fit_offsets_guarded(LEVELS, q, y, asof)
    assert not rep["admitted"] and all(v == 0.0 for v in cal.offsets_bps)


def test_guarded_offsets_leave_a_calibrated_forecast_alone():
    q, y, asof = _quantile_rows(3000, width=1.0, seed=4)
    cal, rep = fit_offsets_guarded(LEVELS, q, y, asof)
    assert all(v == 0.0 for v in cal.offsets_bps) and not rep["admitted"]


def _rows(n_times, n_targets, coef, seed=0):
    rng = np.random.default_rng(seed)
    t = np.repeat(np.arange(n_times), n_targets)
    sig = rng.normal(size=(n_times * n_targets, 2))
    sig -= np.bincount(t, weights=sig[:, 0])[t, None] / n_targets * np.array([[1, 0]])
    market = rng.normal(0, 1.0, n_times)[t]
    r = coef * sig[:, 0] + market + rng.normal(0, 1.0, len(t))
    return {"X": {"loc_signals": sig}, "r": r, "asof": t * DAY, "q": np.zeros(len(t), np.int64),
            "targets": [("loc_signals", None, "weight", True)]}


def test_readout_fit_recovers_a_relative_coefficient_through_market_noise_and_refuses_noise():
    fit = LR.fit(_rows(600, 20, coef=-0.15))["loc_signals"]
    assert fit["cv_gain"] and fit["relative"]
    assert fit["delta"][0] == pytest.approx(-0.15, abs=0.03) and abs(fit["delta"][1]) < 0.03
    fit = LR.fit(_rows(600, 20, coef=0.0, seed=5))["loc_signals"]
    assert not fit["cv_gain"] and not np.any(fit["delta"])


@pytest.mark.parametrize("mode", ["ridge", "recursive"])
def test_loc_readout_key_is_hash_neutral_and_a_training_reports_the_stage(v2_store, tmp_path, mode):
    base = load_config(overrides=["label.span_slack_seconds=0"])
    stripped = copy.deepcopy(base)
    C._del_path(stripped, "train.loc_readout")
    assert C.config_hash(base) == C.config_hash(stripped)
    with pytest.raises(C.ConfigError):
        load_config(overrides=["train.loc_readout=lasso"])
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, net__loc_mode="structured", net__head_scale="unit", net__head_shape="pooled",
                     net__drift_mode="zero", net__loc_own=True, net__cross_channel=False, net__scale_pool_stats=["mean"],
                     train__loc_readout=mode)
    rep = trainer.train(cfg, tmp_path / "r", device="cpu", weights=WEIGHTS, store=store)
    lr = rep["loc_readout"]
    assert lr["mode"] == mode and lr["status"] in ("ADMITTED", "REFUSED_SELECTION_WORSE", "NO_SIGNIFICANT_GAIN")
    assert lr["rows"] > 0 and "loc_own" in lr["fit"] and np.isfinite(lr["fit"]["loc_own"]["cv_z"])
    off = _train_cfg(mode="self", epochs=1, net__loc_mode="structured", net__head_scale="unit", net__head_shape="pooled",
                     net__drift_mode="zero", net__loc_own=True, net__cross_channel=False, net__scale_pool_stats=["mean"])
    rep0 = trainer.train(off, tmp_path / "o", device="cpu", weights=WEIGHTS, store=store)
    assert "loc_readout" not in rep0
    if lr["status"] != "ADMITTED":                          # refused: the served network is the trained one
        assert rep0["selection"]["raw_score"] == pytest.approx(rep["selection"]["raw_score"], rel=1e-12)


# --- 1.28.1: first moments near zero (an integrating application 4h REL: UNRESOLVED_LOG_MEAN_KNOT_BOUNDS / _CANCELLATION) ---------
_SIN_U = np.linspace(0., 1., 21)
_SIN_G = _SIN_U + .01 * np.sin(2 * np.pi * _SIN_U) / (2 * np.pi)


def _sin_oracle(loc, scale):
    """Closed-form E[R] and E[expm1 R] of one Gaussian under the piecewise-linear PIT map (_SIN_U, _SIN_G)."""
    from scipy.special import ndtr, ndtri

    z = ndtri(_SIN_U)
    slope = np.diff(_SIN_G) / np.diff(_SIN_U)
    pdf = np.where(np.isfinite(z), np.exp(-.5 * np.where(np.isfinite(z), z, 0.) ** 2) / np.sqrt(2 * np.pi), 0.)
    log_mean = math.fsum((slope * (loc * np.diff(ndtr(z)) - scale * np.diff(pdf))).tolist())
    gross = math.fsum((slope * np.exp(loc + scale * scale / 2) * np.diff(ndtr(z - scale))).tolist())
    return log_mean, gross - 1.


def _sin_pool(locs, scales):
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    n = len(locs)
    return PITPool([CalibratedMixture(np.ones((n, 1)), np.asarray(locs)[:, None], np.asarray(scales)[:, None],
                                      _SIN_U, np.tile(_SIN_G, (n, 1)))])


def test_decision_surface_resolves_a_smooth_calibration_map_on_every_row():
    from rmf._mapped_moments import UnresolvedMoment

    scales, locs = np.linspace(.01, .08, 8), np.linspace(-40e-4, 40e-4, 8)
    pool = _sin_pool(locs, scales)
    with pytest.raises(UnresolvedMoment, match="UNRESOLVED_LOG_MEAN_CANCELLATION"):
        pool.log_moments()                    # the variance's centered mean cancels by construction; contract kept
    surface = DEC.surface_from_pool(pool, 27.)
    arith, log_mean = pool.decision_means()
    for i, (loc, scale) in enumerate(zip(locs, scales)):
        want_log, want_arith = _sin_oracle(loc, scale)
        assert log_mean[i] == pytest.approx(want_log, rel=0., abs=1e-15)
        assert arith[i] == pytest.approx(want_arith, rel=0., abs=1e-15)
    np.testing.assert_allclose(surface["mean_bps"], 1e4 * arith, rtol=1e-13)
    base = np.expm1(np.log1p(arith) - log_mean)
    np.testing.assert_allclose(surface["excess_bps"], 1e4 * (1 + base) * np.expm1(log_mean), rtol=1e-9, atol=1e-12)


def test_decision_surface_reads_zero_mean_calibrated_rows():
    scales = np.linspace(.01, .08, 8)
    locs = np.array([-_sin_oracle(0., s)[0] for s in scales])     # calibrated log mean zero
    pool = _sin_pool(locs, scales)
    surface = DEC.surface_from_pool(pool, 27.)
    assert np.all(np.abs(pool.decision_means()[1]) <= 1e-8 * 1e-8 * scales + 1e-16)
    assert np.all(np.abs(surface["excess_bps"]) <= 1e-9)
    np.testing.assert_allclose(surface["e_long_bps"], -27., atol=1e-9)
    want_arith = np.array([_sin_oracle(l, s)[1] for l, s in zip(locs, scales)])
    np.testing.assert_allclose(surface["mean_bps"], 1e4 * want_arith, rtol=0., atol=1e-10)


@pytest.mark.parametrize("k", [1e-6, 1e-8, 0.])
def test_near_zero_real_mean_uses_an_absolute_knot_floor(k):
    """A real fitted row shifted to mean k sigma: the relative knot bound (1e-8 |mean|) is not attainable."""
    import json
    from pathlib import Path
    from rmf import _mapped_moments as M
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    data = json.loads((Path(__file__).parent / "fixtures/pit_mean_local_bound.json").read_bytes())
    weights, scale = np.asarray(data["weights"]), np.asarray(data["scale"])
    sigma = float((weights * scale).sum())
    mix = CalibratedMixture(weights, np.asarray(data["loc"]) - float(data["oracle_mean"]) + k * sigma, scale,
                            data["recal_u"], data["recal_g"])
    with pytest.raises(M.UnresolvedMoment, match="UNRESOLVED_LOG_MEAN_(KNOT_BOUNDS|CANCELLATION)"):
        M.moment_arrays((mix._moment_member(),), ("log_mean",))
    mean, = M.moment_arrays((mix._moment_member(),), ("log_mean",), absolute_mean=True)
    # the oracle is accurate to ~1e-17 relative of its value, far inside the 1e-8 sigma floor
    assert mean[0] == pytest.approx(k * sigma, rel=0., abs=1e-8 * sigma)
    assert np.isfinite(DEC.surface_from_pool(PITPool([mix]), 27.)["excess_bps"]).all()


def test_one_unresolved_row_does_not_change_the_other_rows():
    scales = np.array([.02, .05])
    locs = np.array([-_sin_oracle(0., .02)[0], 25e-4])
    together = DEC.surface_from_pool(_sin_pool(locs, scales), 27.)
    alone = DEC.surface_from_pool(_sin_pool(locs[1:], scales[1:]), 27.)
    for key in ("p_long", "p_short", "mean_bps", "baseline_mean_bps", "excess_bps", "e_long_bps", "e_short_bps"):
        np.testing.assert_allclose(together[key][1:], alone[key], rtol=1e-13, atol=0.)
