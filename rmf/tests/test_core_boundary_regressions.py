"""Counterexamples for otherwise valid time and probability boundaries."""
from types import SimpleNamespace

import numpy as np
import torch
from scipy.special import ndtri, ndtri_exp

from rmf import api
from rmf import dist
from rmf.calibration import CalibratedMixture
from rmf.directed_rel import directed_columns, lead_edges
from rmf.forecast_distribution import PITPool
from rmf.models.context_attention import ContextAttention, pair_features
from rmf.models.cross_channel import cross_tokens
from rmf.sampler import PanelSpec, _choose_donors, anchors, build_batch
from test_directed_rel import _planted
from test_xs_stats import item_at, sid


def test_maximal_confidence_retains_the_requested_upper_tail():
    confidence = np.nextafter(1., 0.)
    query = api.Query(0, 1, confidence=confidence)
    lw, loc, scale = np.array([0.]), np.array([.003]), np.array([.01])
    tail = (1. - confidence) / 2.
    expected = loc[0] - scale[0] * ndtri(tail)

    rows = api.numbers_rows(lw[None], loc[None], scale[None], confidence)
    np.testing.assert_allclose(rows["q_hi"], expected, rtol=0., atol=5e-15)
    assert api._numbers(lw, loc, scale, query) == api.numbers_row_dict(rows, 0, query)

    # The final PIT segment doubles the survival probability.
    member = CalibratedMixture([[1.]], loc[None], scale[None], [0., .75, 1.], [[0., .5, 1.]])
    pit = api._pit_pool_numbers(PITPool([member]), [query])[0]["interval"]
    expected_pit = 1e4 * np.expm1(loc[0] - scale[0] * ndtri(tail / 2.))
    np.testing.assert_allclose(pit["upper_bps"], expected_pit, rtol=0., atol=6e-11)


def test_downside_probability_comes_from_the_tail_when_up_rounds_to_one():
    query = api.Query(0, 1)
    lw, loc, scale = np.array([0.]), np.array([.10]), np.array([.01])
    expected = float(dist.gmm_cdf_np(lw, loc, scale, 0.))
    assert expected > 0.
    rows = api.numbers_rows(lw[None], loc[None], scale[None], query.confidence)
    assert api.numbers_row_dict(rows, 0, query)["p_down"] == expected
    assert api.numbers_dicts(rows, [query])[0]["p_down"] == expected
    assert api._numbers(lw, loc, scale, query)["p_down"] == expected
    member = CalibratedMixture([[1.]], loc[None], scale[None], [0., .5, 1.], [[0., .75, 1.]])
    pit = api._pit_pool_numbers(PITPool([member]), [query])[0]
    np.testing.assert_allclose(pit["p_down"], 1.5 * expected, atol=0., rtol=2e-15)


def test_subnormal_normal_quantiles_are_inverted_in_log_probability():
    l, m, s = np.array([[0.]]), np.array([[0.]]), np.array([[1.]])
    p = np.nextafter(0., 1.)
    expected = ndtri(p)
    torch_value = dist.gmm_quantile(*map(torch.from_numpy, (l, m, s)), p).item()
    np.testing.assert_allclose(torch_value, expected, rtol=0., atol=2e-13)
    np.testing.assert_allclose(dist.gmm_quantile_np(l, m, s, p), expected, rtol=0., atol=2e-13)
    np.testing.assert_allclose(api.quantile_rows(l, m, s, [[p]]), expected, rtol=0., atol=2e-13)
    # The true inverse base mass is p / 2, below the float64 range.
    member = CalibratedMixture([[1.]], m, s, [0., .25, 1.], [[0., .5, 1.]])
    expected_mapped = ndtri_exp(np.log(p) - np.log(2.))
    np.testing.assert_allclose(PITPool([member]).quantiles_rows([[p]]), expected_mapped, rtol=0., atol=2e-13)
    np.testing.assert_allclose(member.quantile([p]), expected_mapped, rtol=0., atol=2e-13)


def test_upper_quantile_uses_survival_instead_of_rounded_cdf():
    l, m, s = np.array([[0.]]), np.array([[0.]]), np.array([[1.]])
    p = np.nextafter(1., 0.)
    expected = ndtri(p)
    member = CalibratedMixture([[1.]], m, s)
    values = [dist.gmm_quantile(*map(torch.from_numpy, (l, m, s)), p).item(),
              dist.gmm_quantile_np(l, m, s, p), api.quantile_rows(l, m, s, [[p]]),
              PITPool([member]).quantiles_rows([[p]])]
    for value in values:
        np.testing.assert_allclose(value, expected, rtol=0., atol=2e-13)
    mapped = CalibratedMixture([[1.]], m, s, [0., .75, 1.], [[0., .5, 1.]])
    np.testing.assert_allclose(mapped.quantile([p]), -ndtri((1. - p) / 2.), rtol=0., atol=2e-13)


def test_last_event_anchor_near_int64_end_is_retained():
    high = np.iinfo(np.int64).max
    t, c = "T@60.0", "C@60.0"
    prepared = SimpleNamespace(streams={
        t: SimpleNamespace(bar_seconds=60., available=np.array([high - 2]), obs=np.ones(1, bool)),
        c: SimpleNamespace(bar_seconds=60., available=np.array([high - 1]), obs=np.ones(1, bool)),
    })
    panel = PanelSpec("edge", [t], [c], 60.)
    assert anchors(prepared, panel, high - 3, high, mode="event") == [(t, 0, high - 2), (t, 0, high - 1)]


def test_placebo_rejects_wrapped_shift_instead_of_selecting_future_donor():
    low, high = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    fl = SimpleNamespace(avail_s=[np.array([low + 2, high - 10])], off=np.array([0]),
                         vr_bucket=lambda _: np.zeros(2, dtype=np.int64),
                         vr_bucket_stream=lambda _s, _w: np.zeros(2, dtype=np.int8))
    cfg = SimpleNamespace(placebo_match_keys=(), context_lookback=1, pair_window=1,
                          placebo_shift_min_bars=2, placebo_shift_max_bars=2)
    args = (fl, None, np.array([0]), np.array([0]), np.array([low + 2]),
            np.zeros((1, 0), bool), cfg, 10, low + 1, np.random.default_rng(11), 1e-8)
    assert not _choose_donors(*args)[0][0]


def test_directed_batch_excludes_peer_with_close_age_above_int64():
    world = _planted()
    target, peer = sid("N1"), sid("N0")
    anchor = item_at(world, "N1", 55)
    world.prepared.streams[peer].close_time[:] = np.iinfo(np.int64).min + 1 + np.arange(70)
    peers = [target, peer]
    assert lead_edges(world.prepared, target, anchor[2], peer_sids=peers) == []
    result = directed_columns(world.prepared, [anchor], peer_sids=peers, counts=[1],
                              stats=("lead1", "lead1_strength", "lead1_coverage"), min_peers=1)
    np.testing.assert_array_equal(result, np.zeros((1, 3), dtype=np.float32))


def test_context_attention_age_is_finite_across_int64_span():
    world = _planted()
    target, peer = sid("N1"), sid("N0")
    anchor = item_at(world, "N1", 55)
    ps = world.prepared.streams[peer]
    ps.close_time[:] = np.iinfo(np.int64).min + 1 + np.arange(70) * 86_400_000_000_000
    panel = PanelSpec("wide-clock", [target], [peer], 86400.)
    batch = build_batch(world.prepared, [anchor], panel, [0], [1], world.dcfg,
                        with_labels=False, exit_before_ns=None, need={"ctx_dt"})
    k = np.searchsorted(ps.available, anchor[2], side="right") - 1
    age = int(anchor[2]) - int(ps.close_time[k])
    expected = np.float32(np.log1p(age * 1e-9 / ps.bar_seconds))
    assert batch["ctx_valid"][0, 0]
    assert batch["ctx_dt"][0, 0] == expected


def test_half_precision_context_selection_excludes_masked_slots():
    cfg = SimpleNamespace(d_model=8, heads=2, k_attend=2, lead_lags=(1,), summary_scales=(1,), dropout=0.)
    attention = ContextAttention(cfg)
    features = torch.zeros((1, 4, attention.n_pair), dtype=torch.float16)
    features[0, 2, 0] = .5
    features[0, 1, 0] = 1.
    valid = torch.tensor([[False, True, True, False]])
    assert attention.select(features, valid).tolist() == [[1, 2]]


def _half_precision_pairs():
    moving = torch.tensor([10., -10.], dtype=torch.float16).repeat(64)
    peer = torch.stack((torch.zeros_like(moving), moving))[None]
    return dict(pair_z=peer, pair_obs=torch.ones_like(peer, dtype=torch.bool),
                tgt_pair_z=moving[None], tgt_pair_obs=torch.ones_like(moving[None], dtype=torch.bool),
                ctx_dt=torch.zeros((1, 2), dtype=peer.dtype), ctx_bar=torch.zeros((1, 2), dtype=peer.dtype))


def test_half_precision_pair_features_match_float32_on_constant_and_variable_returns():
    batch = _half_precision_pairs()
    expected = pair_features(**{k: v.float() if v.dtype == torch.float16 else v for k, v in batch.items()},
                             lead_lags=(1,), pair_shrinkage=0.)
    actual = pair_features(**batch, lead_lags=(1,), pair_shrinkage=0.)
    torch.testing.assert_close(actual.float(), expected)


def test_half_precision_cross_tokens_match_float32_on_constant_and_variable_returns():
    batch = _half_precision_pairs()
    valid = torch.tensor([[True, True]])
    expected = cross_tokens({k: v.float() if v.dtype == torch.float16 else v for k, v in batch.items()},
                            valid, (1,), 0., 2)
    actual = cross_tokens(batch, valid, (1,), 0., 2)
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a.float(), e)
