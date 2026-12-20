"""Synthetic contract tests for log-return probabilistic benchmark laws."""
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm, t

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from probabilistic_references.garch import (  # noqa: E402
    GARCHParameters, PathPlan, ReturnHistory, fit_garch_t, forecast,
)
from probabilistic_references.har import fit_har, native_daily_laws  # noqa: E402
from probabilistic_references.inputs import FeatureRows, TrainingRows  # noqa: E402
from probabilistic_references.laws import (  # noqa: E402
    CRPSBudget, GaussianMixture, NumericalRefusal, StudentTMixture,
)
from probabilistic_references.xgb import XGBPlan, fit_xgb_gaussian  # noqa: E402
from rmf.har_reference import FEATURES, SCHEMA, record_digest  # noqa: E402


def test_normal_seed_union_uses_one_forecast_law():
    a = GaussianMixture([1.], [-0.2], [0.7])
    b = GaussianMixture([1.], [0.3], [1.1])
    pooled = GaussianMixture.union([a, b])
    y = np.array([-2., 0., 3.])
    np.testing.assert_allclose(pooled.cdf(y), 0.5 * (a.cdf(y) + b.cdf(y)))
    np.testing.assert_allclose(pooled.logpdf(y), np.logaddexp(a.logpdf(y), b.logpdf(y)) - np.log(2.))
    assert pooled.sf(0.) == pytest.approx(1. - pooled.cdf(0.))
    assert pooled.crps(0.) < (a.crps(0.) + b.crps(0.)) / 2.
    assert a.logpdf(0.1) == pytest.approx(norm.logpdf(0.1, -0.2, 0.7))


def test_single_t_analytic_crps_and_density_match_independent_oracle():
    law = StudentTMixture([1.], [0.03], [0.08], 3.25)
    ref = t(3.25, loc=0.03, scale=0.08)
    for y in [-0.9, 0.03, 0.120, 1.3]:
        oracle = quad(lambda x: ref.cdf(x) ** 2, -np.inf, y, epsabs=1e-11)[0]
        oracle += quad(lambda x: ref.sf(x) ** 2, y, np.inf, epsabs=1e-11)[0]
        assert law.crps(y) == pytest.approx(oracle, abs=3e-11)
        assert law.logpdf(y) == pytest.approx(ref.logpdf(y), abs=2e-13)
        assert law.cdf(y) == pytest.approx(ref.cdf(y))
        assert law.crps_result(y).cdf_evaluations == 0
        assert law.crps_result(y).method == "analytic_student_t"
    near_normal = StudentTMixture([1.], [0.03], [0.08], 1e6)
    near_gauss = GaussianMixture([1.], [0.03], [0.08])
    assert near_normal.crps(0.1) == pytest.approx(near_gauss.crps(0.1), abs=5e-7)


def test_t_pool_numerical_budget_and_tail_accounting():
    a = StudentTMixture([1.], [-0.012], [0.008], 2.2)
    b = StudentTMixture([1.], [0.020], [0.026], 9.)
    law = StudentTMixture.union([a, b])
    y = 0.09
    refs = [t(2.2, loc=-0.012, scale=0.008), t(9., loc=0.02, scale=0.026)]
    cdf = lambda x: sum(ref.cdf(x) for ref in refs) / len(refs)
    sf = lambda x: sum(ref.sf(x) for ref in refs) / len(refs)
    oracle = quad(lambda x: cdf(x) ** 2, -np.inf, y, epsabs=1e-11)[0]
    oracle += quad(lambda x: sf(x) ** 2, y, np.inf, epsabs=1e-11)[0]
    result = law.crps_result(y)
    assert result.value == pytest.approx(oracle, abs=1e-9)
    assert 0. < result.omitted_tail_bound <= law.budget.abs_tol / 4.
    assert result.cdf_evaluations > 0
    assert law.logpdf(y) == pytest.approx(np.log(sum(ref.pdf(y) for ref in refs) / 2.))
    with pytest.raises(NumericalRefusal, match="component-evaluation budget"):
        law.crps_result(y, budget=CRPSBudget(max_component_evaluations=10))


def test_garch_delay_updates_variance_without_counting_pre_entry_return():
    p = GARCHParameters(mean=0.003, omega=0.00001, alpha=0.12, beta=0.82, df=7.)
    v = 0.0004
    one = forecast(p, v, delay=0, horizon=1)
    np.testing.assert_allclose(one.loc, [p.mean])
    np.testing.assert_allclose(one.scale ** 2 * p.df / (p.df - 2.), v)
    plan = PathPlan(power=8, scramble_seed=11)
    delayed = forecast(p, v, delay=2, horizon=1, paths=plan)
    longer = forecast(p, v, delay=0, horizon=3, paths=plan)
    assert not one.path_approximations
    assert delayed.path_approximations[0].paths == 256
    assert delayed.path_approximations[0].prefix_steps == 2
    assert delayed.path_approximations[0].delay == 2
    nested = forecast(p, v, delay=2, horizon=1, paths=PathPlan(9, 11))
    fresh = forecast(p, v, delay=2, horizon=1, paths=PathPlan(8, 23))
    np.testing.assert_array_equal(delayed.scale, nested.scale[:256])
    assert not np.array_equal(delayed.scale, fresh.scale)
    assert StudentTMixture.union([delayed, fresh]).path_approximations == (
        delayed.path_approximations + fresh.path_approximations)
    np.testing.assert_allclose(delayed.loc, p.mean)
    np.testing.assert_array_equal(delayed.scale, longer.scale)  # same volatility tape
    assert np.ptp(delayed.scale) > 0.
    assert np.ptp(longer.loc) > 0.
    for law, h in [(delayed, 1), (longer, 3)]:
        assert law.cdf(p.mean * h) == pytest.approx(0.5, abs=0.012)
        assert np.isfinite(law.crps(0.01))
    with pytest.raises(NumericalRefusal, match="path draw budget"):
        forecast(p, v, delay=2, horizon=1, paths=PathPlan(8, 11, max_path_draws=1))


def test_two_step_static_variance_t_matches_convolution_not_single_t():
    p = GARCHParameters(mean=0.003, omega=0.0004, alpha=0., beta=0., df=4.)
    plan = PathPlan(power=10, scramble_seed=23)
    law = forecast(p, p.omega, delay=0, horizon=2, paths=plan)
    y = 0.032
    single = t(p.df, loc=p.mean, scale=0.02 * np.sqrt((p.df - 2.) / p.df))
    expected = quad(lambda x: single.pdf(x) * single.cdf(y - x), -np.inf, np.inf, epsabs=1e-10)[0]
    naive = t.cdf(y, p.df, loc=2. * p.mean, scale=np.sqrt(2.) * single.kwds["scale"])
    assert law.cdf(y) == pytest.approx(expected, abs=3e-4)
    assert abs(law.cdf(y) - naive) > 0.004


def test_garch_fits_synthetic_and_uses_only_visible_closes():
    rng = np.random.default_rng(37)
    p = GARCHParameters(0.001, 0.00002, 0.1, 0.8, 6.)
    returns, v = [], p.unconditional_variance
    for z in rng.standard_t(p.df, 512) * np.sqrt((p.df - 2.) / p.df):
        residual = np.sqrt(v) * z
        returns.append(p.mean + residual)
        v = p.update(v, residual)
    close = np.r_[0., np.cumsum(returns), 200.]
    times = np.arange(len(close), dtype=np.int64) * 10
    cutoff = int(times[-2])
    older = ReturnHistory(close[:-1], times[:-1], times[:-1])
    fit = fit_garch_t(older, fit_end_ns=cutoff)
    assert fit.n_train == 511
    state = fit.state_at(older, asof_ns=cutoff, last_event_ns=cutoff)
    for unreleased in (200., np.nan, np.inf):
        history = ReturnHistory(np.r_[close[:-1], unreleased], times, times)
        assert fit == fit_garch_t(history, fit_end_ns=cutoff)
        assert state == fit.state_at(history, asof_ns=cutoff, last_event_ns=cutoff)
    assert np.isfinite(fit.forecast(state, delay=1, horizon=5, paths=PathPlan(7, 47)).logpdf(0.02))
    with pytest.raises(ValueError, match="latest visible event"):
        fit.state_at(older, asof_ns=cutoff, last_event_ns=cutoff - 10)

    at_cutoff = ReturnHistory(np.r_[close[:-2], np.nan], times[:-1], times[:-1])
    assert fit == fit_garch_t(at_cutoff, fit_end_ns=cutoff)
    with pytest.raises(ValueError, match="finite.*log closes"):
        fit.state_at(at_cutoff, asof_ns=cutoff, last_event_ns=cutoff)
    before_cutoff = ReturnHistory(np.r_[close[:-3], np.nan], times[:-2], times[:-2])
    with pytest.raises(ValueError, match="finite.*log closes"):
        fit_garch_t(before_cutoff, fit_end_ns=cutoff)


def _synthetic_matrix(n, k):
    rng = np.random.default_rng(23)
    x = rng.normal(size=(n, k))
    b = np.linspace(0.005, 0.02, n)
    y = b * (0.3 * np.sign(x[:, 0]) + np.exp(0.2 * x[:, 1]) * rng.normal(size=n))
    asof = np.arange(n, dtype=np.int64) * 5 + 5
    maturity = asof + 20
    cutoff = int(asof[-1] + 5)
    # The withheld tail includes one label exactly at the cutoff.
    y[maturity >= cutoff] = np.nan
    inputs = FeatureRows(x, asof, asof - 1, b)
    after = FeatureRows(x[:2], np.repeat(cutoff, 2), np.repeat(cutoff, 2), b[:2])
    return TrainingRows(inputs, y, maturity), after, cutoff


def test_daily_har_fits_original_kernels_and_adapts_native_record():
    rows, after, cutoff = _synthetic_matrix(140, len(FEATURES))
    fitted = fit_har(rows, fit_end_ns=cutoff, delay=1, horizon=5, bar_seconds=86400)
    assert fitted.n_train == 136
    for info in (fitted.shape_optimizer, fitted.scale_optimizer):
        assert info["function_evaluations"] >= info["iterations"] > 0
        assert np.isfinite(info["final_gradient_inf"])
        assert "budget_reached" in info
    ref = dict(schema=SCHEMA, parent_model_id="synthetic", train_end_ns=cutoff,
               bar_seconds=86400, feature_names=list(FEATURES), feature_mean=fitted.mean.tolist(),
               feature_std=fitted.std.tolist(), feature_keep=fitted.keep.tolist(),
               cells={"5": dict(weights=fitted.weights.tolist(), sigmas=fitted.shape.tolist(),
                                coef=fitted.coef.tolist(), intercept=fitted.intercept)})
    ref["digest"] = record_digest(ref)
    actual = fitted.predict(after, delay=1, horizon=5)
    expected = native_daily_laws(ref, after, delay=1, horizon=5)
    for a, e in zip(actual, expected):
        np.testing.assert_allclose(a.scale, e.scale, rtol=1e-13)
        assert a.sf(0.) == pytest.approx(0.5)
        assert a.crps(0.003) == pytest.approx(e.crps(0.003), abs=1e-13)
    with pytest.raises(ValueError, match="delay=1"):
        native_daily_laws(ref, after, delay=0, horizon=5)


def test_xgb_real_training_no_fallback_and_strict_purge():
    xgb = pytest.importorskip("xgboost")
    rows, after, cutoff = _synthetic_matrix(560, 4)
    stop_start = 2205
    plan = XGBPlan(stop_start, seed=47, max_trees=24, early_stopping_rounds=6)
    fit = fit_xgb_gaussian(rows, fit_end_ns=cutoff, delay=1, horizon=5, plan=plan)
    assert isinstance(fit.regressor, xgb.XGBRegressor)
    assert fit.n_inner_fit == 436 and fit.n_inner_stop == 116 and fit.n_final_fit == 556
    assert 1 <= fit.best_trees <= 24
    law = fit.predict(after, delay=1, horizon=5)[0]
    mu = float(fit.regressor.predict(after.x[:1])[0]) * after.protocol_scale[0]
    scale = fit.sigma_train_z * after.protocol_scale[0]
    assert law.logpdf(0.001) == pytest.approx(norm.logpdf(0.001, mu, scale))
    assert law.sf(0.) == pytest.approx(norm.sf(0., mu, scale))
    with pytest.raises(ValueError, match="fitted target-bar cell"):
        fit.predict(after, delay=0, horizon=5)
    with pytest.raises(ValueError, match="precedes"):
        fit.predict(rows.inputs, delay=1, horizon=5)


def test_t_mixture_crps_handles_a_distant_narrow_component():
    weights = [0.986, 0.014]
    law = StudentTMixture(weights, [-0.015, 1.7], [0.04, 0.000003], [3.1, 19.])
    refs = [t(3.1, loc=-0.015, scale=0.04), t(19., loc=1.7, scale=0.000003)]
    points = [-np.inf, -0.2, 0.13, 1.69997, 1.7, 1.70003, np.inf]
    y = points[2]
    oracle = 0.
    for left, right in zip(points, points[1:]):
        if right <= y:
            fn = lambda x: sum(w * ref.cdf(x) for w, ref in zip(weights, refs)) ** 2
        else:
            fn = lambda x: sum(w * ref.sf(x) for w, ref in zip(weights, refs)) ** 2
        oracle += quad(fn, left, right, epsabs=1e-11)[0]
    result = law.crps_result(y, budget=CRPSBudget(abs_tol=1e-10, rel_tol=1e-8))
    assert result.method == "quadrature_estimate"
    assert result.value == pytest.approx(oracle, abs=2e-9)


def test_future_labels_at_or_after_cut_cannot_change_training_arrays():
    rows, _, cutoff = _synthetic_matrix(120, 2)
    initial = rows.arrays(cutoff)
    late = rows.label_available_ns >= cutoff
    changed = rows.y_log.copy()
    changed[late] = 1e100
    other = TrainingRows(rows.inputs, changed, rows.label_available_ns).arrays(cutoff)
    for a, b in zip(initial, other):
        np.testing.assert_array_equal(a, b)
    delayed = rows.inputs.feature_available_ns.copy()
    delayed[0] = rows.inputs.asof_ns[0] + 1
    wrong = FeatureRows(rows.inputs.x, rows.inputs.asof_ns, delayed, rows.inputs.protocol_scale)
    with pytest.raises(ValueError, match="features must be known"):
        wrong.arrays()
