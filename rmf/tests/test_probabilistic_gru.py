"""Synthetic-only tests of the reference GRU causal inputs and probability laws."""
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
import json
import math
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from probabilistic_references.gru import (  # noqa: E402
    FEATURES, SEEDS, SIGMA_FLOOR_Z, GRUPlan, GRURow,
    _GRUGMM, _batch, _split, fit_gru, predict_gru_ensemble, row_from_prepared,
)
from rmf.config import load_config  # noqa: E402
from rmf.dist import gmm_nll  # noqa: E402
from rmf.features import FeatureConfig, prepare_stream, season_scalars  # noqa: E402


BAR = 3600
NS = BAR * 10 ** 9
CELLS = ((1, 1), (1, 5))
VOLUME = FEATURES.index("vol_present")
OHLC = FEATURES.index("ohlc_present")
GAP = FEATURES.index("log_observed_gap_bars")
LAG = FEATURES.index("log_publication_lag_bars")


def test_native_window_ignores_unreleased_values_and_preserves_masks():
    j = np.arange(88, dtype=np.int64)
    close_time = (j + 100 + 2 * (j >= 81)) * NS
    available = close_time + NS // 10
    close = 100 * np.exp(0.001 * j + 0.01 * np.sin(j))
    ohlc = np.column_stack((close * .999, close * 1.002, close * .998, close)).astype(np.float64)
    has_ohlc = np.ones(len(j), dtype=bool)
    has_ohlc[80] = False
    ohlc[80, :3] = np.nan
    volume = 350. + j
    volume[80] = np.nan
    stream = SimpleNamespace(n_rows=len(j), close_time=close_time, available=available,
                             bar_seconds=BAR, ohlcv=np.column_stack((ohlc, volume)), ohlc_present=has_ohlc)
    config = replace(FeatureConfig.from_config(load_config()), vol_warmup_bars=2)
    prepared = prepare_stream("synthetic", stream, config)
    anchor = 81
    request = dict(asof_ns=available[anchor], snapshot_asof_ns=available[anchor],
                   reference_ns=close_time[anchor], delay=1, horizon=5, protocol_scale=.012)
    row = row_from_prepared(prepared, **request)
    poison = prepared.X.copy()
    poison[anchor + 1:] = np.nan
    same = row_from_prepared(replace(prepared, X=poison), **request)
    np.testing.assert_array_equal(same.x, row.x)
    np.testing.assert_array_equal(same.event_ns, row.event_ns)
    assert len(row.x) == 64 and not row.x.flags.writeable
    assert row.x[-2, VOLUME] == row.x[-2, OHLC] == 0.
    assert row.x[-2, FEATURES.index("relvol")] == 0.
    np.testing.assert_array_equal(row.x[-2, [FEATURES.index(k) for k in ("range", "body", "gap")]], 0.)
    assert row.x[-1, GAP] == pytest.approx(math.log1p(3))
    assert row.x[-1, LAG] == pytest.approx(math.log1p(.1))
    with pytest.raises(ValueError, match="latest visible"):
        row_from_prepared(prepared, **{**request, "reference_ns": close_time[anchor - 1]})
    with pytest.raises(ValueError, match="prepared vintage"):
        row_from_prepared(prepared, **{**request, "snapshot_asof_ns": available[anchor] - 1})


def _row(rng, t, cell, length):
    asof = (t + 100) * NS
    event = asof - NS // 7 - NS * np.arange(length - 1, -1, -1, dtype=np.int64)
    x = rng.normal(size=(length, len(FEATURES)))
    x[:, [VOLUME, OHLC]] = 1.0
    x[:, GAP] = np.r_[0., np.repeat(math.log(2), length - 1)]
    x[:, LAG] = math.log1p(1 / 7)
    return GRURow(x, event, event + NS // 7, asof, int(event[-1]), asof,
                  BAR, *cell, .01 + .0001 * (t % 13))


@pytest.fixture(scope="module")
def study():
    rng = np.random.default_rng(937)
    rows, labels, maturity = [], [], []
    for t in range(36):
        for j, cell in enumerate(CELLS):
            if t % 7 == 0 and j == 1:
                continue  # Different cell supports must get equal objective weight.
            row = _row(rng, t, cell, 1 + (t + j) % 8)
            label = row.protocol_scale * (0.45 * row.x[-1, 0] + rng.normal(.02, .4))
            rows.append(row)
            labels.append(label)
            maturity.append(row.asof_ns + (2 + j) * NS)
    plan = GRUPlan(BAR, CELLS, 122 * NS, 135 * NS, batch_size=8,
                   max_epochs=4, max_updates=11, patience=3, min_rows_per_cell=4)
    # Associate only in-bound forecast anchors with the fit request.
    rows, labels, maturity = rows[:-2], np.array(labels[:-2]), np.array(maturity[:-2], dtype=np.int64)
    fore = [_row(rng, 40, CELLS[0], 1), _row(rng, 42, CELLS[1], 8)]
    # Latest in-bound test as-of can begin exactly at fit_end.
    fore[0] = replace(fore[0], asof_ns=plan.fit_end_ns, feature_available_ns=plan.fit_end_ns,
                      event_ns=fore[0].event_ns - 5 * NS, available_ns=fore[0].available_ns - 5 * NS,
                      reference_ns=fore[0].reference_ns - 5 * NS)
    return rows, labels, maturity, plan, fore


@pytest.fixture(scope="module")
def models(study):
    rows, labels, maturity, plan, _ = study
    return tuple(fit_gru(rows, labels, maturity, plan=plan, seed=seed) for seed in SEEDS)


def test_gru_three_trained_seeds_pool_physical_laws_before_scoring(study, models, record_property):
    rows, labels, maturity, plan, forecasts = study
    outputs = [fit.predict(forecasts) for fit in models]
    ensemble = predict_gru_ensemble(models, forecasts)
    for row, law, members in zip(forecasts, ensemble, zip(*outputs)):
        assert len(law.weights) == 12 and law.weights.sum() == pytest.approx(1.)
        assert law.cdf(.004) == pytest.approx(np.mean([m.cdf(.004) for m in members]))
        assert np.exp(law.logpdf(.004)) == pytest.approx(np.mean([np.exp(m.logpdf(.004)) for m in members]))
        assert law.sf(0.) == pytest.approx(1. - law.cdf(0.))
        assert law.crps(.004) <= np.mean([m.crps(.004) for m in members])
        larger = models[0].predict([replace(row, protocol_scale=row.protocol_scale * 2.)])[0]
        original = members[0]
        np.testing.assert_allclose(larger.loc, 2. * original.loc, atol=1e-9, rtol=1e-6)
        np.testing.assert_allclose(larger.scale, 2. * original.scale, rtol=1e-6)
        assert np.all(original.scale / row.protocol_scale > SIGMA_FLOOR_Z)
        assert np.ptp(original.loc) > 1e-5 and np.ptp(original.scale) > 1e-5
    assert [fit.seed for fit in models] == list(SEEDS)
    assert not torch.equal(next(models[0].network.parameters()), next(models[1].network.parameters()))
    _, stop, z, weights, support = _split(rows, labels, maturity, plan)
    for fit in models:
        assert fit.trainable_parameters == 45_068 and fit.device == "cpu"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(fit.seed)
            untrained = _GRUGMM()
        assert not torch.equal(fit.network.head[-1].weight, untrained.head[-1].weight)
        assert not torch.equal(fit.network.encoder.weight_ih_l0, untrained.encoder.weight_ih_l0)
        assert not fit.network.training and not any(p.requires_grad for p in fit.network.parameters())
        assert fit.best == min(fit.trace, key=lambda step: step.stop_nll_z)
        assert fit.trace[-1].updates == plan.max_updates
        assert fit.stop_reason == "MAX_UPDATES" and fit.cell_support == support
        observed = []
        with torch.no_grad():
            for i in range(0, len(stop), plan.batch_size):
                idx = stop[i:i + plan.batch_size]
                tensors = _batch([rows[k] for k in idx], fit.feature_mean, fit.feature_std)
                logits, loc, scale = fit.network(*tensors)
                observed.extend((gmm_nll(logits.double(), loc.double(), scale.double(), torch.tensor(z[idx]))
                                 * torch.tensor(weights[idx])).tolist())
        assert float(np.mean(observed)) == pytest.approx(fit.best.stop_nll_z, abs=2e-13)
    record_property("frozen_synthetic_training", json.dumps([
        dict(seed=fit.seed, device=fit.device, torch_version=fit.torch_version, threads=fit.intraop_threads,
             parameters=fit.trainable_parameters, fit_tokens=fit.fit_tokens, stop_reason=fit.stop_reason,
             cells=[asdict(cell) for cell in fit.cell_support], best=asdict(fit.best),
             trace=[asdict(step) for step in fit.trace]) for fit in models]))
    with pytest.raises(ValueError, match="one fitted model"):
        predict_gru_ensemble(models[:2], forecasts)


def test_gru_seed_repeat_ignores_purged_labels_and_preserves_global_rng(study, models):
    rows, labels, maturity, plan, forecasts = study
    fit, stop, _, _, _ = _split(rows, labels, maturity, plan)
    purged = np.ones(len(rows), dtype=bool)
    purged[np.r_[fit, stop]] = False
    asof = np.array([row.asof_ns for row in rows])
    assert (purged & (asof < plan.stop_start_ns) & (maturity == plan.stop_start_ns)).any()
    assert (purged & (asof >= plan.stop_start_ns) & (maturity == plan.fit_end_ns)).any()
    changed = labels.copy()
    changed[purged] = 1e200
    changed[np.flatnonzero(purged)[0]] = np.nan
    rng_before = torch.random.get_rng_state().clone()
    repeat = fit_gru(rows, changed, maturity, plan=plan, seed=11)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    original = models[0]
    assert repeat.trace == original.trace and repeat.best == original.best
    np.testing.assert_array_equal(repeat.feature_mean, original.feature_mean)
    for a, b in zip(repeat.network.state_dict().values(), original.network.state_dict().values()):
        assert torch.equal(a, b)
    same_fit_tokens = np.concatenate([rows[i].x for i in fit])
    expected = same_fit_tokens.mean(0)
    expected[[VOLUME, OHLC]] = 0.
    np.testing.assert_allclose(original.feature_mean, expected, atol=1e-14)
    assert original.fit_tokens == len(same_fit_tokens)
    for a, b in zip(repeat.predict(forecasts), original.predict(forecasts)):
        np.testing.assert_array_equal(a.weights, b.weights)
        np.testing.assert_array_equal(a.loc, b.loc)
        np.testing.assert_array_equal(a.scale, b.scale)


def test_gru_padding_and_resolution_query_asof_refusals(study, models):
    _, _, _, plan, forecasts = study
    fitted = models[0]
    padded, lengths, cells = _batch(forecasts, fitted.feature_mean, fitted.feature_std)
    np.testing.assert_array_equal(cells[:, 2:].numpy(), season_scalars([row.asof_ns for row in forecasts]))
    corrupted = padded.clone()
    corrupted[0, lengths[0]:] = 1e30
    with torch.no_grad():
        plain = fitted.network(padded, lengths, cells)
        masked = fitted.network(corrupted, lengths, cells)
    for a, b in zip(plain, masked):
        assert torch.equal(a, b)
    row = forecasts[0]
    for bad, message in (
        (replace(row, bar_seconds=300), "resolution"),
        (replace(row, horizon=21), "target-bar query"),
        (replace(row, feature_available_ns=row.asof_ns + 1), "visible by as-of"),
        (replace(row, reference_ns=row.reference_ns - NS), "end at the reference"),
        (replace(row, asof_ns=plan.fit_end_ns - 1, feature_available_ns=plan.fit_end_ns - 1,
                 available_ns=row.available_ns - 1), "precedes"),
    ):
        with pytest.raises(ValueError, match=message):
            fitted.predict([bad])


def test_gru_early_stop_restores_earlier_weights(study):
    rows, labels, maturity, plan, forecasts = study
    fit, stop, _, _, _ = _split(rows, labels, maturity, plan)
    stress = np.full(len(rows), np.nan)
    stress[fit] = np.array([rows[i].protocol_scale for i in fit]) * .2
    stress[stop] = np.array([rows[i].protocol_scale for i in stop]) * -10.
    plan = replace(plan, max_updates=35, max_epochs=5, patience=1)
    selected = fit_gru(rows, stress, maturity, plan=plan, seed=11)
    assert selected.stop_reason == "EARLY_STOP"
    assert selected.best.updates < selected.trace[-1].updates
    first_only = fit_gru(rows, stress, maturity, plan=replace(plan, max_epochs=selected.best.epoch), seed=11)
    for a, b in zip(selected.predict(forecasts), first_only.predict(forecasts)):
        np.testing.assert_array_equal(a.loc, b.loc)
        np.testing.assert_array_equal(a.scale, b.scale)
        np.testing.assert_array_equal(a.weights, b.weights)