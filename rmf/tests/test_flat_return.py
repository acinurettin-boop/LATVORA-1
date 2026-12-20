from types import SimpleNamespace

import numpy as np
import pytest

from rmf import trainer
from rmf.calibration import CalibratedMixture
from rmf.flat_return import adjusted_map, flat_rates, local_map
from rmf.profiles import FULL_HYBRID_PRESET, preset_overrides
from test_latvora_v2 import v2_store  # noqa: F401

DAY = 86_400_000_000_000


def test_delayed_density_reloads_and_preserves_sign_and_other_queries(tmp_path, v2_store):
    from copy import deepcopy
    from rmf.artifact import load_artifact
    from rmf.calibration import apply_calibration
    from test_latvora_v2 import _train_cfg, WEIGHTS, PILOT_V2

    cfg = _train_cfg(epochs=1, mode="relational", shape=PILOT_V2,
                     calibration__method="conformal_quantile", calibration__conformal_min_rows=5,
                     calibration__issued_flat_pit=True, calibration__flat_local=True,
                     calibration__direction_confidence=True, calibration__flat_delayed=True)
    trainer.train(cfg, tmp_path/"fit", device="cpu", weights=WEIGHTS, store=v2_store[0])
    params = load_artifact(tmp_path/"fit/model.rmf").calibration
    old = deepcopy(params)
    assert old["conformal"]["flat_return_span"].pop("delayed") is True
    # Vary location and interleave immediate, delayed, multi-bar and cold histories.
    n = 80
    zeros = np.zeros(n)
    inputs = dict(weights=np.ones((n,1)), loc=np.linspace(-.3,.3,n)[:,None], scale=np.ones((n,1)),
                  d=np.tile([0,1,1,1], n//4), h=np.tile([1,1,3,1], n//4),
                  flat_rates=np.tile([.1,.15,.0,.0], n//4))
    before, after = [apply_calibration(inputs, p["method"], p) for p in (old,params)]
    active = np.arange(n) % 4 == 1
    np.testing.assert_array_equal(after.recal_g[~active], before.recal_g[~active])
    np.testing.assert_allclose(after.prob_above(zeros), before.prob_above(zeros), atol=1e-14, rtol=0)
    assert np.all(np.diff(after.recal_g, axis=1) > 0.)
    assert np.mean(after.nll(zeros)[active]) < np.mean(before.nll(zeros)[active])
    assert trainer.artifact_calibration_config({"flat_delayed": False}) == {}


def test_delayed_neutral_hash_and_explicit_immediate_only_override(tmp_path, v2_store):
    from rmf.artifact import load_artifact
    from rmf.config import config_hash, load_config
    from test_latvora_v2 import _train_cfg, WEIGHTS, PILOT_V2

    defaults = load_config()
    neutral = config_hash(defaults)
    assert defaults["calibration"].pop("flat_delayed") is False
    assert config_hash(defaults) == neutral
    defaults["calibration"]["flat_delayed"] = True
    assert config_hash(defaults) != neutral
    cfg = _train_cfg(epochs=1, mode="relational", shape=PILOT_V2,
                     calibration__method="conformal_quantile", calibration__conformal_min_rows=5,
                     calibration__issued_flat_pit=True, calibration__flat_immediate_only=True,
                     calibration__flat_delayed=True)
    trainer.train(cfg, tmp_path/"fit", device="cpu", weights=WEIGHTS, store=v2_store[0])
    span = load_artifact(tmp_path/"fit/model.rmf").calibration["conformal"]["flat_return_span"]
    assert span["immediate_only"] is True and "delayed" not in span


def test_one_bar_flat_rate_counts_only_completed_and_span_valid_returns():
    days = (np.arange(170, dtype=np.int64) + 20000) * DAY
    days[80:] += 10 * DAY
    logc = np.cumsum(np.where(np.arange(170) % 3, .01, 0.))
    obs = np.arange(170) > 10
    stream = SimpleNamespace(available=days.copy(), close_time=days.copy(), obs=obs,
                             logc=logc, bar_seconds=86400.)
    prep = SimpleNamespace(streams={"s": stream})
    t = days[160]
    span = dict(max_span_factor=3., span_slack_seconds=0.)
    def estimate():
        return flat_rates(prep, ["s"] * 5, [t, t, t, days[0], days[12]], [1, 1, 21, 1, 1], span)
    ends = np.arange(32, 160)
    valid = obs[ends-1] & ((days[ends] - days[ends-1]) <= 3 * DAY)
    expected = np.sum((logc[ends] == logc[ends-1]) & valid) / (valid.sum()+32)
    np.testing.assert_allclose(estimate(), [expected, expected, 0., 0., 0.])
    before = estimate()
    stream.logc[160:] -= 123.
    np.testing.assert_array_equal(estimate(), before)


def test_direction_adjustment_preserves_nominal_tails_and_other_horizons():
    p = np.linspace(0., 1., 41)
    grid = np.tile(p, (3, 1))
    rate = np.array([.2, .4, 0.])
    moved = adjusted_map(grid, rate, np.array([1, 5, 1]))
    assert (np.diff(moved, axis=1) > 0.).all()
    np.testing.assert_array_equal(moved[1:], grid[1:])
    np.testing.assert_allclose(moved[:, (p <= .1) | (p >= .9)], grid[:, (p <= .1) | (p >= .9)], atol=1e-15)
    w = np.ones((3, 1))
    law = CalibratedMixture(w, w*0., w, p, moved)
    assert law.prob_above(np.zeros(3))[0] == pytest.approx(.45)
    assert np.isfinite(law.nll(np.zeros(3))).all() and np.isfinite(law.crps(np.zeros(3))).all()
    assert adjusted_map(grid, np.zeros(3), [1, 5, 21]) is grid
    with pytest.raises(ValueError, match="finite probabilities"):
        adjusted_map(grid, [np.nan, 0., 0.], [1, 5, 21])


def test_verified_flat_corrections_and_old_headers_stay_neutral():
    for variant in ("SELF", "REL"):
        for seconds in (60, 300, 900, 3600, 14400, 86400):
            enabled = preset_overrides(FULL_HYBRID_PRESET, variant, seconds).get("calibration.issued_flat_pit", False)
            assert enabled is (seconds in (60, 300, 86400) or (variant == "REL" and seconds == 900))
            local = preset_overrides(FULL_HYBRID_PRESET, variant, seconds).get("calibration.flat_local", False)
            assert local is (seconds == 60 or (variant == "REL" and seconds in (300, 900)))   # 1m SELF: tf30d round
            delayed = preset_overrides(FULL_HYBRID_PRESET, variant, seconds).get("calibration.flat_delayed", False)
            assert delayed is (seconds == 60 or (variant == "REL" and seconds == 300))
    assert trainer.artifact_calibration_config({"issued_flat_pit": False}) == {}


@pytest.mark.parametrize("anchored", [False, True])
def test_local_map_preserves_mass_and_sign_across_irregular_cells(anchored):
    from rmf.calibration import _direction_tilt
    rng = np.random.default_rng(42)
    u = np.r_[0., np.sort(rng.uniform(size=40)), 1.]
    zero = np.r_[u, rng.uniform(size=1000)]
    raw = u[None, :] ** rng.uniform(.4, 2., size=(len(zero), 1))
    rates = rng.uniform(size=len(raw))
    previous = _direction_tilt(u, adjusted_map(raw, rates, np.ones(len(raw))), zero, "confidence")
    result = local_map(u, raw, zero, rates, directional=previous if anchored else None)
    np.testing.assert_array_equal(result[:, [0, -1]], raw[:, [0, -1]])
    assert (np.diff(result, axis=1) > 0).all()
    def cdf(g):
        return np.array([np.interp(x, u, y) for x, y in zip(zero, g)])
    if anchored:
        np.testing.assert_allclose(cdf(result), cdf(previous), rtol=0., atol=3e-16)
    else:
        assert np.all(cdf(result) >= cdf(raw))
        np.testing.assert_array_equal(local_map(u, raw, zero, np.zeros(len(raw))), raw)
        grid = np.linspace(0., 1., 41)
        for p in (.48, .50, .507):
            shifted = local_map(grid, grid[None, :], np.array([p]), np.array([.12]))
            assert np.interp(p, grid, shifted[0]) == pytest.approx(p + .06)


@pytest.mark.parametrize("anchored", [False, True])
def test_local_map_fit_and_reload_preserves_non_target_queries(tmp_path, anchored, v2_store):
    from copy import deepcopy
    from rmf.artifact import load_artifact
    from rmf.calibration import apply_calibration
    from test_latvora_v2 import _train_cfg, WEIGHTS, PILOT_V2
    store, _ = v2_store
    cfg = _train_cfg(epochs=1, mode="self", shape=PILOT_V2, calibration__method="conformal_quantile",
                     calibration__conformal_min_rows=5, calibration__issued_flat_pit=True,
                     calibration__flat_local=True, calibration__direction_confidence=anchored)
    trainer.train(cfg, tmp_path / "fit", device="cpu", weights=WEIGHTS, store=store)
    cal = load_artifact(tmp_path / "fit/model.rmf").calibration
    old = deepcopy(cal)
    assert old["conformal"]["flat_return_span"].pop("local") is True
    x = np.ones((4, 1))
    inp = dict(weights=x, loc=x*.015, scale=x, d=np.array([0,1,0,1]), h=np.array([1,1,3,3]),
               flat_rates=np.full(4,.1))
    before, after = [apply_calibration(inp, law["method"], law) for law in (old,cal)]
    np.testing.assert_array_equal(before.recal_g[1:], after.recal_g[1:])
    assert not np.array_equal(before.recal_g[0], after.recal_g[0])
    if anchored:
        np.testing.assert_allclose(before.prob_above(np.zeros(4)), after.prob_above(np.zeros(4)), atol=1.e-15, rtol=0)


@pytest.mark.parametrize("immediate_only", [False, True])
@pytest.mark.parametrize("history_free", [False, True])
@pytest.mark.parametrize("local", [False, True])
def test_one_bar_calibration_uses_the_same_prior_history_on_cold_and_warm_paths(tmp_path, history_free, immediate_only, local):
    from copy import deepcopy
    from dataclasses import replace

    import torch

    from rmf import api
    from rmf.bars import validate_bars
    from rmf.features import FeatureConfig
    from rmf.ids import MetaTable
    from rmf.state import FeatureState
    from rmf.store import Store
    from rmf.synthetic import make_async_bars
    from test_latvora_v2 import PILOT_V2, WEIGHTS, _train_cfg

    bars, inst = make_async_bars(4, 340, 86400., 7)
    for instrument in bars["instrument_id"].unique():
        indices = bars.index[bars["instrument_id"] == instrument]
        flats = indices[195:226]
        bars.loc[flats, ["open", "high", "low", "close"]] = float(bars.loc[flats[0], "close"])
        # A batch of two closes is published at the issue instant. Neither
        # close belongs to the strictly earlier flat-return calculation.
        published = bars.loc[indices[324], "available_at"]
        bars.loc[indices[323:325], ["available_at", "received_at"]] = published
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    store = Store.build(bars, MetaTable.from_dict(inst), name="flat-tail")
    sid = inst["truth"]["sids"][0]
    asof = int(store.data(sid).available[324])
    pooled = {"net__head_shape": "pooled", "net__loc_mode": "structured", "net__head_scale": "unit"} if history_free else {}
    cfg = _train_cfg(epochs=1, mode="self", shape=PILOT_V2, data__pair_window=96,
                     calibration__method="conformal_quantile", calibration__conformal_min_rows=5,
                     calibration__issued_flat_pit=True, calibration__flat_immediate_only=immediate_only,
                     calibration__flat_local=local, **pooled)
    trainer.train(cfg, tmp_path / "fit", device="cpu", weights=WEIGHTS, store=store)
    member = api.load_members(tmp_path / "fit" / "model.rmf", torch.device("cpu"))[0]
    assert bool(member.art.scope.get("history_free")) is history_free
    prefix = store.view(asof)._forecast_snapshot()
    fcfg = FeatureConfig.from_config(cfg)
    state = FeatureState.from_store(prefix, fcfg, tail_bars=200)
    short = FeatureState.from_store(prefix, fcfg, tail_bars=129)
    request = {"asof": asof, "issued_at": asof, "queries": [api.Query(0, 1)], "device": "cpu"}
    cold = api.predict(member, prefix, [sid], None, **request)[0]
    warm = api.predict(member, None, [sid], None, state=state, **request)[0]
    assert cold.status == warm.status == "OK"
    assert cold.forecast.forecast_key == warm.forecast.forecast_key
    assert cold.numbers == warm.numbers
    assert "direction_probabilities" not in cold.to_dict()
    direction = cold.direction_probabilities
    assert cold.to_dict(include_direction=True)["direction_probabilities"] == direction == warm.direction_probabilities
    if local:
        assert direction["p_flat"] == pytest.approx(30 / (128 + 32))
        assert direction["p_up"] == cold.numbers["p_up"]
        assert direction["p_strict_down"] + direction["p_flat"] == pytest.approx(cold.numbers["p_down"])
        assert sum(direction.values()) == pytest.approx(1.)
        assert min(direction.values()) >= 0.
        tiny = replace(cold, numbers={"p_up": .99, "p_down": .01})
        assert tiny.direction_probabilities == {"p_up": .99, "p_flat": .01, "p_strict_down": 0.}
    else:
        assert direction is None

    unadjusted = deepcopy(member.art.calibration)
    del unadjusted["conformal"]["flat_return_span"]
    baseline = replace(member, art=replace(member.art, calibration=unadjusted))
    before = api.predict(baseline, prefix, [sid], None, **request)[0]
    assert abs(cold.numbers["p_up"] - before.numbers["p_up"]) > .01
    with pytest.raises(api.ApiError, match="older bars are no longer held"):
        api.predict(member, None, [sid], None, state=short, **request)
    if immediate_only:
        request["queries"] = [api.Query(1, 1)]
        delayed = api.predict(member, None, [sid], None, state=short, **request)[0]
        ref = api.predict(baseline, prefix, [sid], None, **request)[0]
        assert delayed.status == ref.status == "OK" and delayed.numbers == ref.numbers
        request["queries"] = [api.Query(0, 1), api.Query(1, 1)]
        both = api.predict(member, prefix, [sid], None, **request)
        assert both[0].numbers == cold.numbers and both[1].numbers == ref.numbers
        assert both[0].direction_probabilities == direction and both[1].direction_probabilities is None
    request["queries"] = [api.Query(0, 3)]
    assert api.predict(member, None, [sid], None, state=short, **request)[0].status == "OK"
