"""Online feedback must be aligned and fail atomically on invalid input."""
import numpy as np
import pytest

from rmf import online_calibration as oc


def test_short_maturity_clock_cannot_silently_drop_feedback():
    tr = oc.OnlinePITTransport()
    with pytest.raises(ValueError):
        tr.update_matured([.1, .8], [0], [2], 5, forecast_ids=["a", "b"])
    assert tr.n == 0 and not tr._seen and not tr.counts.any()


@pytest.mark.parametrize("cls", [oc.OnlinePITTransport, oc.ConformalPIDCalibrator])
@pytest.mark.parametrize("invalid", ["timestamp", "nested", "ids", "boolean"])
def test_delay_rows_are_validated_before_any_update(cls, invalid):
    model = cls()
    kw = dict(u=[.2, .8], asof=[0, 1], label_available=[3, 4], now=5, forecast_ids=["a", "b"])
    if cls is oc.ConformalPIDCalibrator:
        kw["issued"] = [.8, .8]
    if invalid == "timestamp":
        kw["label_available"] = [True, 3]
    elif invalid == "nested":
        kw["u"] = np.array([[.2, .8]])
    elif invalid == "ids":
        kw["forecast_ids"] = "ab"
    else:
        kw["asof"] = [False, 1]
    with pytest.raises(ValueError):
        model.update_matured(**kw)
    assert model.n == 0 and not model._seen


@pytest.mark.parametrize("cls", [oc.OnlinePITTransport, oc.ConformalPIDCalibrator])
def test_repeated_delayed_batch_matches_time_ordered_single_delivery(cls):
    tr, ref = cls(), cls()
    kw = dict(issued=[.8, .6, .95]) if cls is oc.ConformalPIDCalibrator else {}
    for now in (4, 4, 8, 8):
        tr.update_matured([.95, .5, .2], [0, 1, 2], [6, 3, 4], now, forecast_ids=["a", "b", "c"], **kw)
    if kw:
        for u, level in [(.5, .6), (.2, .95), (.95, .8)]:
            ref.update_weighted(u, 1., issued=level)
        assert tr.level() == ref.level()
    else:
        ref.update([.5, .2, .95])
        np.testing.assert_array_equal(tr.counts, ref.counts)
    assert tr.n == 3


def test_horizon_vectors_do_not_promote_boolean_to_one_bar():
    with pytest.raises(ValueError):
        oc.validate_horizons([True, 21])
    with pytest.raises(ValueError):
        oc.validate_replay_input([.5, .5], [1, 2], [2, 3], [1, 1], [.8], d=[0, True])


@pytest.mark.parametrize("args", [([.1, .3], [1.]), ([.2], [-1.]), ([np.nan], [1.])])
def test_weighted_pava_cannot_drop_rows_or_accept_invalid_weights(args):
    from rmf.isotonic import pava
    with pytest.raises(ValueError):
        pava(*args)


@pytest.mark.parametrize("grid,y,t", [
    ([[.5]], [1.], []), ([[.3, .6, 1.]], [1.], [0., 1.]),
    ([[.2, .8]], [np.nan], [0., 1.]), ([[.2, .8]], [1.], [0., np.nan]),
    ([[.2, 1.1]], [1.], [0., 1.]),
])
def test_corp_crps_rejects_unscorable_distributions(grid, y, t):
    from rmf.isotonic import corp_crps
    with pytest.raises(ValueError):
        corp_crps(grid, y, t)


def test_feedback_entry_point_rejects_mixed_boolean_times():
    from rmf.feedback import FeedbackError, online_coverage_feedback
    with pytest.raises(FeedbackError):
        online_coverage_feedback([.5, .6], [0, 1], [True, 3], now=5)
