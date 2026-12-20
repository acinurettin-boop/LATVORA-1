"""Rare-component arithmetic returns in the native NumPy serving path."""
from decimal import Decimal, localcontext
import math

import numpy as np
import pytest

from rmf import api, dist, trainer
from rmf.bars import validate_bars
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import make_async_bars
from test_api_scale import ASOF, N_INST
from test_latvora_v2 import DAY, WEIGHTS, _train_cfg


CASES = [
    pytest.param([0., 0., -744.], [-1e-10, 1e-10, .01], [1e-12] * 3, id="mirrored-locations"),
    pytest.param([0., 0., -744.], [-1e-10, 1e-10, .51], [1e-12] * 3, id="rare-outside-small-band"),
    pytest.param([0., 0., -744.], [1e-8 - 9e-17, -1e-8 - 9e-17, 0.], [1e-12] * 3, id="sign"),
    pytest.param([0., -744., -744.], [0., .4, .4], [1e-170] * 3, id="subnormal-payoff"),
    pytest.param([0., -744.], [0., -.49], [1e-170] * 2, id="negative-subnormal"),
    pytest.param([0., -744.], [-math.ulp(0.), .7], [1e-170] * 2, id="opposing-subnormal-payoffs"),
    pytest.param([0., -750.], [0., 730.], [1e-170] * 2, id="overflowing-unweighted-payoff"),
]


def exact_mean(logits, locations, scales):
    with localcontext() as ctx:
        ctx.prec = 450
        masses = [Decimal(v).exp() for v in logits]
        sigma = [Decimal(v) for v in scales]
        gross = [(Decimal(m) + s * s / 2).exp() for m, s in zip(locations, sigma)]
        return float(sum(w * (g - 1) for w, g in zip(masses, gross)) / sum(masses))


@pytest.mark.parametrize("logits,loc,scale", CASES)
def test_numpy_rare_arithmetic_mean(logits, loc, scale):
    expected = exact_mean(logits, loc, scale)
    np.testing.assert_allclose(dist.gmm_arith_mean_np(logits, loc, scale), expected, rtol=2e-13, atol=0.)


@pytest.mark.parametrize("legacy", [False, True])
def test_ordinary_numpy_rows_keep_the_producer_operation_order(legacy):
    logits = np.array([[0., -.6, -.9], [0., 0., 0.]])
    loc = np.array([[.03, -.02, .05], [-1e-5, 1e-5, 0.]])
    scale = np.array([[.006, .005, .02], [1e-6, 1e-6, 1e-6]])
    with dist._payload_math(legacy):
        fn = dist._return_math.get()
        lw = dist._np_log_softmax(logits)
        w, s2 = fn.exp(lw), scale ** 2
        a = loc + 0.5 * s2
        lm = fn.logsumexp(lw + loc + 0.5 * s2, axis=-1)
        jensen = (w * loc).sum(-1) + 0.5 * (w * s2).sum(-1) + (w * dist._expm1_minus_x_np(a)).sum(-1)
        old = np.where(np.abs(lm) <= 1e-4, jensen, fn.expm1(lm))
        mixed = dist.gmm_arith_mean_np(np.vstack([logits, [0., 0., -744.]]),
                                      np.vstack([loc, [-1e-10, 1e-10, .51]]),
                                      np.vstack([scale, [1e-12] * 3]))
        rare_lw = dist._np_log_softmax(np.array([0., 0., -744.]))
        archived = fn.expm1(fn.logsumexp(rare_lw + [-1e-10, 1e-10, .51] + 0.5 * (1e-12)**2, axis=-1))
    np.testing.assert_array_equal(mixed[:2].view(np.uint64), old.view(np.uint64))
    if legacy:
        assert mixed[2].tobytes() == np.asarray(archived).tobytes()
    else:
        assert mixed[2] == pytest.approx(5.0005e-21, rel=1e-14, abs=0.)


def test_normal_size_payoffs_keep_their_precision_on_a_rare_row():
    values = ([0., math.log(3.), -744.], [.7, math.log1p(-math.expm1(.7) / 3.), .51], [1e-12] * 3)
    expected = exact_mean(*values)
    assert abs(dist.gmm_arith_mean_np(*values) - expected) < 2e-16


@pytest.mark.parametrize("rare_location", [np.nextafter(750., -np.inf), 750., np.nextafter(750., np.inf)])
def test_material_cancellation_keeps_the_log_gross_residual(rare_location):
    logits, locations, scales = [0., -750.], [-50., float(rare_location)], [1e-12] * 2
    expected = exact_mean(logits, locations, scales)
    scalar = dist.gmm_arith_mean_np(logits, locations, scales)
    mixed = dist.gmm_arith_mean_np([logits, logits], [locations, [0., 730.]], [scales, [1e-170] * 2])
    np.testing.assert_allclose(scalar, expected, rtol=2e-13, atol=0.)
    assert scalar == mixed[0]
    np.testing.assert_allclose(mixed[1], exact_mean(logits, [0., 730.], [1e-170] * 2), rtol=2e-13, atol=0.)


def test_predict_serves_the_rare_mixture_mean_in_bps(tmp_path, monkeypatch):
    bars, inst = make_async_bars(N_INST, 340, DAY, 7)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    store = Store.build(bars, MetaTable.from_dict(inst), name="rare_arithmetic_mean")
    run = tmp_path / "self"
    trainer.train(_train_cfg(mode="self", epochs=1), run, device="cpu", weights=WEIGHTS, store=store)
    predict_member = api._member_predict

    def with_rare_component(member, batch, *args, **kwargs):
        _, _, _, mult, diag = predict_member(member, batch, *args, **kwargs)
        eff = np.asarray(batch["scale"], dtype=np.float64) * mult
        eff = np.where(eff > 0., eff, 1.)[..., None]
        logits = np.broadcast_to([-math.log(2.), -math.log(2.), -744.], (*mult.shape, 3))
        return logits, np.array([-1e-10, 1e-10, .51]) / eff, np.full(3, 1e-12) / eff, mult, diag

    # Keep the real public forecast path, fixing only its network's raw
    # mixture so the otherwise rare cancellation is deterministic.
    monkeypatch.setattr(api, "_member_predict", with_rare_component)
    query = api.Query(0, 3, threshold_bps=27.)
    prediction, = api.predict(run / "model.rmf", store, inst["truth"]["sids"][:1], None,
                              asof=ASOF, queries=[query], device="cpu")
    assert prediction.status == "OK"
    issued = prediction.forecast
    assert min(issued.weights) > 0.
    expected = exact_mean([math.log(w) for w in issued.weights], issued.loc, issued.scale)
    assert 5e-21 < expected < 5.01e-21
    assert prediction.numbers["expected_return_bps"] == pytest.approx(1e4 * expected, rel=1e-12, abs=0.)
