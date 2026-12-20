"""Fourth audit batch: api.predict serving hook, bf16 AMP + OOM rung, regime PIT maps."""
from types import SimpleNamespace

import numpy as np

from test_latvora_v2 import v2_store  # noqa: F401  (fixture)


def test_apply_serving_and_predict_kwarg():
    import inspect
    from rmf import api
    from rmf.forecast_extras import apply_serving
    from rmf.online_sidecar import OnlineCalibrationSidecar
    assert inspect.signature(api.predict).parameters["serving"].default is None
    t = dict(asof=10**18, last_target_event_time=10**18 - 3600 * 10**9, d=0, h=1)
    f = SimpleNamespace(weights=[0.5, 0.5], loc=[0.0, 0.001], scale=[0.01, 0.02], **t)
    bad = SimpleNamespace(weights=[1.0], loc=[0.0], scale=[0.0], **t)

    def nb():
        return {"interval": {"lower_bps": -150.0, "upper_bps": 160.0}, "median_return_bps": 5.0, "return_std_bps": 120.0}
    ps = [SimpleNamespace(forecast=f, numbers=nb()), SimpleNamespace(forecast=bad, numbers=nb()),
          SimpleNamespace(forecast=f, numbers=None)]
    apply_serving(ps, sidecar=OnlineCalibrationSidecar(), bar_seconds=3600, latency_ms=10.0, cost=0.0005)
    s = ps[0].numbers["serving"]
    assert s["healthy"] and s["drift_status"] == "none" and s["risk"]["es_lo"] < 0
    assert not ps[1].numbers["serving"]["healthy"] and ps[2].numbers is None
    apply_serving([ps[0]], bar_seconds=60, latency_ms=500.0)
    assert "latency_budget" in ps[0].numbers["serving"]["failed"]


def test_regime_pit_maps():
    from rmf.regime import apply_regime_pit_maps, fit_regime_pit_maps
    rng = np.random.default_rng(0)
    u = np.r_[rng.uniform(size=2000), rng.beta(0.3, 0.3, 2000)]
    p = np.r_[np.tile([1.0, 0.0], (2000, 1)), np.tile([0.0, 1.0], (2000, 1))]
    lay = fit_regime_pit_maps(u, p)
    g = np.linspace(0, 1, 101)
    for w in ([1.0, 0.0], [0.0, 1.0], [0.5, 0.5]):
        m = apply_regime_pit_maps(lay, g, np.tile(w, (101, 1)))
        assert np.all(np.diff(m) > 0) and abs(m[0]) < 1e-12 and abs(m[-1] - 1) < 1e-12
    calm = apply_regime_pit_maps(lay, np.array([0.1]), np.array([[1.0, 0.0]]))
    crisis = apply_regime_pit_maps(lay, np.array([0.1]), np.array([[0.0, 1.0]]))
    assert crisis[0] > calm[0]


def test_oom_amp_rung_and_amp_train(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import trainer
    from rmf.hpo import oom_ladder_config
    c3 = oom_ladder_config({"data": {"batch": 64}, "train": {"accum_steps": 1}}, 3)
    assert c3["data"]["batch"] == 16 and c3["train"]["accum_steps"] == 4 and c3["train"]["amp"] == "bf16"
    store, _ = v2_store
    rep = trainer.train(_train_cfg(mode="self", epochs=1, train__amp="bf16"), tmp_path / "amp", device="cpu",
                        weights=V2_WEIGHTS, store=store)
    assert np.isfinite(rep["selection"]["raw_score"])
