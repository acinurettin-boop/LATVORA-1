"""Immediate one-bar interval adjustment. Protect as-of, sign, tails and hash identity."""
from types import SimpleNamespace

import numpy as np
import pytest
from rmf.calibration import CalibrationError, CalibratedMixture
from rmf.config import config_hash, load_config
from rmf.forecast_distribution import PITPool
from rmf.profiles import preset_overrides
from rmf.recent_interval import recent_map, shoulder_map
from test_latvora_v2 import WEIGHTS, _train_cfg, v2_store  # noqa: F401


def test_short_network_still_reads_all_interval_history(tmp_path, v2_store):
    from rmf import api, trainer
    from rmf.state import FeatureState
    from rmf.features import FeatureConfig, prepare
    store, truth = v2_store
    cfg = _train_cfg(epochs=1, calibration__method="conformal_quantile", calibration__recent_interval=True,
                     data__lookback=16, data__context_lookback=16, data__pair_window=32)
    trainer.train(cfg, tmp_path/"run", device="cpu", weights=WEIGHTS, store=store)
    path = tmp_path/"run/model.rmf"
    member = api.load_members(path, api.resolve_device("cpu"))[0]
    fc = FeatureConfig(**member.art.configs["feature"])
    sid = truth["sids"][0]
    prep = prepare(store,fc)
    t = int(prep.streams[sid].available[-1])
    short = FeatureState.from_store(store, fc, tail_bars=48)
    args = dict(asof=t, issued_at=t, device="cpu")
    with pytest.raises(api.ApiError,match="64"):
        api.predict(member,None,[sid],None,state=short,queries=[api.Query(0,1)],**args)
    assert api.predict(member,None,[sid],None,state=short,queries=[api.Query(1,1)],**args)[0].status=="OK"
    kw=dict(**args, queries=[api.Query(0,1)])
    got=api.predict(member,store,[sid],None,**kw)[0]
    warm=FeatureState.from_store(store,fc,tail_bars=64)
    assert got.status=="OK"
    assert got.numbers==api.predict(member,None,[sid],None,state=warm,**kw)[0].numbers
    assert got.numbers==api.predict(member,None,[sid],None,prepared=prep,**kw)[0].numbers


def test_history_conversion_uses_double_precision_before_thresholding():
    stream = SimpleNamespace(available=np.arange(64), obs=np.ones(64,dtype=bool),
                             X=np.ones((64,12)), vol=np.full(64,3.,np.float32),vol_ref=np.full(64,2.,np.float32))
    stream.X[:,7]=0.
    prep = SimpleNamespace(streams={"a":stream})
    u=np.linspace(0.,1.,101)
    law=SimpleNamespace(recal_u=u,recal_g=u[None,:],quantile=lambda _:np.array([[-1.,1.499999985]]),
                        _base_cdf=lambda _:np.array([.5]))
    got=recent_map(law,np.array([0]),1,(prep,["a"],[63],None))
    assert got[0,10]>.1


def test_interval_scope_and_hash():
    base = config_hash(load_config())
    assert config_hash(load_config(overrides=["calibration.recent_interval=false"])) == base
    assert config_hash(load_config(overrides=["calibration.recent_interval=true"])) != base
    for b in (60, 300, 900, 3600, 86400):
        for variant in ("SELF", "REL"):
            opts = preset_overrides("full-hybrid", variant, b)
            assert bool(opts.get("calibration.recent_interval")) == (b == 300 and variant == "REL")


def test_asof_cut_short_history_gap_and_protocol_to_network_units():
    u = np.linspace(0., 1., 101)
    g = np.tile(u, (4, 1))
    w = np.ones((4, 1))
    law = CalibratedMixture(w, w*0, w, u, g)
    stream = SimpleNamespace(available=np.arange(132), obs=np.ones(132, dtype=bool),
                             X=np.zeros((132, 12)), vol=np.ones(132), vol_ref=np.ones(132)*2)
    stream.X[:, 0] = 2.
    stream.X[64:128, 7] = 1.
    prep = SimpleNamespace(streams={"a":stream})
    context = (prep, ["a"]*4, [30, 31, 63, 127])
    i = np.arange(4)
    new = recent_map(law, i, 4, (*context, None))
    np.testing.assert_array_equal(new[[0, 3]], g[[0, 3]])
    # The old 10th percentile now has smaller cumulative probability:
    # the lower endpoint moves inward when the recent hit rate is 100%.
    assert (new[1:3, 10] < .1).all()
    np.testing.assert_array_equal(new, recent_map(law, i, 4, (*context, np.full(4, 2.))))
    # A regular 1m grid can leave a one-ulp gap in the elapsed seconds ratio.
    stream.X[:64, 7] = np.float32(np.log1p(60_000_000_000 * 1e-9 / 60 - 1.))
    np.testing.assert_array_equal(new, recent_map(law, i, 4, (*context, None)))
    stream.X[128:, 0] = -1e6
    np.testing.assert_array_equal(new, recent_map(law, i, 4, (*context, None)))
    smaller = recent_map(law, i, 4, (*context, np.ones(4)))
    assert (smaller[1:3, 10] > .1).all()
    with pytest.raises(CalibrationError):
        recent_map(law, i, 4, None)
    with pytest.raises(CalibrationError):
        recent_map(law, i, 4, (*context, [1.]))


def test_sign_and_outer_tails_of_equal_pool_are_invariant():
    u = np.linspace(0., 1., 101)
    w = np.ones((40, 1))
    before, after = [], []
    for j in (1, 2, 3):
        g = np.tile(u**(.7 + .25*j), (40, 1))
        loc = (np.linspace(-3., 3., 40) + j-2)[:, None]
        law = CalibratedMixture(w, loc, w, u, g)
        x = np.zeros(40)
        mapped = shoulder_map(u, g, law._base_cdf(x), np.linspace(-.3, .3, 40))
        assert np.all(np.diff(mapped, axis=1) > 0.) and np.any(mapped != g)
        other = CalibratedMixture(w, loc, w, u, mapped)
        np.testing.assert_array_equal(law.prob_above(x), other.prob_above(x))
        before.append(law)
        after.append(other)
    q = np.tile([.025, .975], (40, 1))
    np.testing.assert_allclose(PITPool(before).quantiles_rows(q), PITPool(after).quantiles_rows(q),
                               atol=1e-12, rtol=1e-12)
