"""Observable counterexamples for time, calibration and member identity boundaries."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from rmf import api, bundle, calibration as cal, trainer
from rmf.config import iso_to_ns
from rmf.external_signals import ExternalFeed
from rmf.models.dir_core import DirectionCore
from rmf.models.net import NetConfig
from rmf.online_sidecar import LevelScaleDrift, OnlineCalibrationSidecar
from test_api import ASOF, world  # noqa: F401
from test_api_pool import ASOF as POOL_ASOF, DAY, HALF, w  # noqa: F401
from test_bundle import WIDE
from test_regression_multiscale import _cross_sectional_batch
from test_latvora_v2 import WEIGHTS, _train_cfg, v2_store  # noqa: F401


def test_weighted_manifest_order(w, tmp_path):
    path = tmp_path / "weighted.json"
    ident = bundle.make_bundle([w.d_arts, w.h_art], path, routing=WIDE, rule=bundle.WEIGHTED_RULE,
                               member_weights=[.75, .25])
    def issue():
        loaded = bundle.load_bundle(path)
        assert loaded.bundle_id == ident
        return bundle.predict_bundle(loaded, {DAY: w.day, HALF: w.half}, ["ASY00"], asof=POOL_ASOF,
                                     horizon_seconds=[DAY], device="cpu")[0]
    before = issue()
    body = json.loads(path.read_text())
    body["members"].reverse()
    path.write_text(json.dumps(body))
    after = issue()
    assert before.status == after.status == "OK"
    assert before.numbers == after.numbers
    assert before.weights == after.weights
    assert before.to_forecast().forecast_key == after.to_forecast().forecast_key
    body["members"][0]["weight"] = -1
    path.write_text(json.dumps(body))
    with pytest.raises(bundle.BundleError):
        bundle.load_bundle(path)


def test_external_information_key(world, tmp_path, monkeypatch):
    _, store, truth, _ = world
    sid = truth["sids"][0]
    t = iso_to_ns(ASOF)
    root = tmp_path / "feed"
    (root / "perp").mkdir(parents=True)
    path = root / "perp" / (sid.replace("/", "_").replace(":", "_") + ".parquet")
    def supply(a, b):
        pd.DataFrame(dict(available_ts=[t-1, t, t+1], funding=[.1, a, b])).to_parquet(path)
    supply(.2, .3)
    cfg = _train_cfg(mode="self", epochs=1, net__external_families=["perp"], train__external_dir=str(root))
    trainer.train(cfg, tmp_path / "out", device="cpu", weights=WEIGHTS, store=store)
    original = ExternalFeed._table
    def check(feed, family, target):
        tab = original(feed, family, target)
        if tab is not None:
            assert tab.available_ts.max() <= t
        return tab
    monkeypatch.setattr(ExternalFeed, "_table", check)
    def issue():
        p = api.predict(tmp_path / "out/model.rmf", store, [sid], None, asof=ASOF,
                        queries=[api.Query(0, 1)], device="cpu")[0]
        assert p.status == "OK" and p.forecast.forecast_key
        return p
    a = issue()
    supply(.2, 999.)
    b = issue()
    assert a.numbers == b.numbers and a.forecast.forecast_key == b.forecast.forecast_key
    supply(.4, 999.)
    c = issue()
    assert a.forecast.forecast_key != c.forecast.forecast_key
    root.rename(tmp_path / "hidden")
    with pytest.warns(RuntimeWarning, match="EXTERNAL_SIGNAL_MISSING"):
        missing = issue()
    assert "EXTERNAL_SIGNAL_MISSING" in missing.warnings
    assert missing.forecast.forecast_key != c.forecast.forecast_key


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_feed_prefix_confirmation_and_digest(tmp_path, fmt):
    (tmp_path / "perp").mkdir()
    p = tmp_path / "perp" / ("x." + fmt)
    def sample(first, late):
        df = pd.DataFrame(dict(available_ts=[1, 2, 3], funding=[first, .2, late]))
        getattr(df, "to_" + fmt)(p, index=False)
        f = ExternalFeed(tmp_path, ["perp"], confirm_delay_s={"perp": 1.}, split_end_ns=1000000003)
        assert list(f._table("perp", "x").available_ts) == [1, 2]
        return f.digest_at("x", 1000000002)
    assert sample(.1, 1.) == sample(.1, 5.) != sample(.5, 5.)


def test_compound_missing_group_and_guarded_sparse_scale():
    labels = ["UNKNOWN|calm", "|calm", "X| ", "X| Unknown", "|"]
    assert cal._calendar_groups(labels).tolist() == ["UNKNOWN"] * len(labels)
    n = 1200
    w = np.ones((n, 1))
    d = np.zeros(n, int)
    h = d + 1
    args = w, w*0, w*.5, np.random.default_rng(12).normal(size=n), d, h
    groups = ["calm"] * 1140 + ["crisis"] * 60
    ref = cal.fit_sigma_scale(*args, [(0, 1)], min_rows=200, bounds=(.5, 3.))
    fit = cal.fit_conformal_quantile(*args, np.arange(n), [(0, 1)], min_rows=200, base_cal=ref,
                                    group_by="regime", groups=groups, guard_raw=True)
    law = cal.apply_calibration(dict(weights=w[:2], loc=w[:2]*0, scale=w[:2]*.5, d=d[:2], h=h[:2],
                                     groups=["crisis", "UNKNOWN"]), cal.CONFORMAL, fit)
    assert law.scale[0, 0] == pytest.approx(law.scale[1, 0]) and law.scale[0, 0] > .9
    np.testing.assert_array_equal(law.recal_g[0], law.recal_g[1])


def test_overlap_weight_and_callback_restart():
    live = OnlineCalibrationSidecar()
    live.record(0, 7, .91, 10)
    live.advance(10)
    drift = LevelScaleDrift()
    drift.update(.91)
    current = live.cells["0,7"].drift
    for field in ("log_scl", "log_lvl"):
        np.testing.assert_allclose(getattr(current, field), getattr(drift, field) / 7.)
    fired = []
    side = OnlineCalibrationSidecar(on_red_callback=lambda *a: fired.append(a))
    for t in range(100):
        side.record(0, 1, 0., t)
        side.advance(t)
        if fired:
            break
    assert len(fired) == 1
    for obj in (side, OnlineCalibrationSidecar.from_json(side.to_json())):
        c = obj.cells["0,1"]
        assert obj.status["0,1"] == c.drift_kind == "none"
        assert c.eproc.n == c.cusum.n == c.drift.n == 0
        assert c.transport.decay == obj.decay
        assert obj.last_label_at["0,1"] == t


@pytest.mark.parametrize("explicit", [True, False])
def test_factor_shift_respects_disabled_peer(explicit):
    batch = _cross_sectional_batch()
    core = DirectionCore(NetConfig(dir_core_xs="market_gated"), "relational")
    mask = batch["ctx_valid"].clone()
    mask[:, -1] = False
    if not explicit:
        batch["ctx_valid"] = mask
    def run():
        core.zero_grad(set_to_none=True)
        loss = core.factor_contrastive(batch, mask if explicit else None, shift=4)
        loss.backward()
        return loss.detach(), [p.grad.clone() for p in core.parameters() if p.grad is not None]
    a, ga = run()
    batch["pair_z"][:, -1] = torch.nan
    b, gb = run()
    assert a == b and a > 0
    assert len(ga) == len(gb) > 0
    for x, y in zip(ga, gb):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_drift_uses_one_alarm_budget_and_invalid_updates_do_not_poison_state():
    drift = LevelScaleDrift(delta=.01)
    drift.log_lvl.fill(np.log(150.))
    assert drift.update(.5) == "none"
    before = drift.log_lvl.copy()
    for u, w in ((np.nan, 1.), (0., np.inf), (1., -1.)):
        with pytest.raises(ValueError):
            drift.update(u, weight=w)
    np.testing.assert_array_equal(before, drift.log_lvl)
    drift.log_scl.fill(np.log(1000.))
    assert drift.update(.99) == "scale"
    assert drift.n == 0


def test_pooled_map_is_not_widened_twice_and_local_rejections_are_final():
    parent = dict(d=0, h=21, scale=1.9, loc_scale=.8, accepted=True, pit_u=[0., .5, 1.], pit_g=[0., .6, 1.])
    child = dict(d=0, h=21, scale=1., loc_scale=1., accepted=False, fallback="too_few_rows",
                 raw_base_guard={"decision": "no_check"})
    rejected = dict(child, raw_base_guard={"decision": "rejected"})
    group = {"knots": [child, rejected]}
    cal._pool_sparse_guarded_fit({"knots": [parent]}, group)
    assert child["accepted"] and child["pit_g"] == parent["pit_g"]
    assert child["pit_g"] is not parent["pit_g"]
    assert (child["scale"], child["loc_scale"]) == (1.9, .8)
    assert not rejected["accepted"] and rejected["scale"] == 1.
    base = dict(fit={"support_shrink": 2.}, knots=[{"d": 0, "h": 21, "support_blocks": 4}])
    assert cal.sparse_interval_scales({"knots": [child]}, base, [21]) == []


def test_delayed_group_query_cannot_backdate_more_recent_pooled_labels():
    from rmf.online_calibration import OnlineTailTransport
    t = OnlineTailTransport()
    t.update(.1, 50, "A")
    t.update(.9, 90, "B")
    np.testing.assert_array_equal(t.rates("A"), t.rates("A", asof=90))
    with pytest.raises(ValueError, match="nondecreasing"):
        t.rates("A", asof=80)


def test_lambdarank_activity_uses_actual_pairs_and_survives_resume(v2_store, tmp_path, monkeypatch):
    from rmf.controls import TrainingStopped
    cfg = _train_cfg(epochs=1, train__temporal_batches=True, train__w_lambdarank_ic=.1,
                     train__rank_require_cohorts=True, train__ckpt_every_steps=1)
    counts = []
    real = trainer.cohort_lambdarank_ic_loss

    def count(*args, **kw):
        loss, n = real(*args, **kw)
        counts.append(n)
        return loss, n

    def stop(step):
        if step == 3:
            raise TrainingStopped("test", resumable=True)

    monkeypatch.setattr(trainer, "cohort_lambdarank_ic_loss", count)
    params = dict(device="cpu", weights=WEIGHTS, store=v2_store[0])
    with pytest.raises(TrainingStopped):
        trainer.train(cfg, tmp_path / "lric", hooks={"step_end": stop}, **params)
    res = trainer.train(cfg, tmp_path / "lric", resume=True, **params)
    epoch = res["history"][0]
    assert len(counts) > 3
    assert epoch["lambdarank_pairs"] == sum(counts)
    assert epoch["lambdarank_active_batch_frac"] == pytest.approx(np.mean(np.array(counts) > 0))


def test_nanosecond_cutoff_and_unknown_csv_time(tmp_path):
    folder = tmp_path / "onchain"
    folder.mkdir()
    t = 1700000000000000000
    (folder / "x.csv").write_text(f"available_ts,sopr\n{t},1\n{t+1},20\n,2\n")
    feed = ExternalFeed(tmp_path, ["onchain"], confirm_delay_s={"onchain": 0.}, split_end_ns=t+1)
    assert feed.features(["x"], [t])[0, 3] == 1.
    assert feed._table("onchain", "x").available_ts.tolist() == [t]


def test_ambiguous_external_time_or_duplicate_family_rejected(tmp_path):
    from rmf.config import load_config
    with pytest.raises(ValueError):
        load_config({"net": {"external_families": ["book", "book"]}})
    with pytest.raises(ValueError):
        ExternalFeed(tmp_path, ["perp", "perp"])
    (tmp_path / "onchain").mkdir()
    pd.DataFrame({"available_ts": [1.5], "sopr": [1.]}).to_parquet(tmp_path / "onchain" / "x.parquet")
    with pytest.raises(ValueError, match="available_ts"):
        ExternalFeed(tmp_path, ["onchain"]).features(["x"], [5])


def test_same_time_label_or_fractional_clock_is_not_an_outcome():
    from rmf.forecast_extras import LiveServing
    live = LiveServing([], bar_seconds=60.)
    with pytest.raises(ValueError):
        live.observe(0, 1, dict(asof=100, mean=0., std=1.), .5, 100)
    with pytest.raises(ValueError):
        live.sidecar.record(0, 1, .5, 100.9)
    assert live.sidecar.queue == []


def test_excluded_resolution_neither_contributes_nor_blocks_other_horizons(w):
    from test_api_pool import _pool
    day, half = _pool(w, horizon_seconds=[DAY, HALF], member_weights=[1., 0.])
    assert day.status == "OK" and [r.contributed for r in day.groups] == [True, False]
    assert half.status == "UNSUPPORTED_SCOPE" and half.numbers is None
    assert not any(r.contributed for r in half.groups)


def test_bundle_time_grid_is_bound_to_the_loaded_member(w, tmp_path):
    path = tmp_path / "m.json"
    bundle.make_bundle([w.d_arts, w.h_art], path, routing=WIDE)
    body = json.loads(path.read_text())
    a, b = body["members"]
    a["bar_seconds"], b["bar_seconds"] = b["bar_seconds"], a["bar_seconds"]
    path.write_text(json.dumps(body))
    with pytest.raises(bundle.BundleError):
        bundle.load_bundle(path, device="cpu")


def test_null_signs_do_not_factorize_across_the_panel():
    from zlib import crc32
    ids = np.repeat([f"A{i}" for i in range(9)], 200)
    ts = np.tile(1700000000000000000 + np.arange(200)*3600000000000, 9)
    signs = trainer.direction_flip_signs(ids, ts)
    assert np.linalg.matrix_rank(signs.numpy().reshape(9, -1)) == 9
    legacy = [2 * (crc32(f"{s}:{int(a)}".encode()) & 1) - 1 for s, a in zip(ids, ts)]
    np.testing.assert_array_equal(trainer.direction_flip_signs(ids, ts, version=0), legacy)


@pytest.mark.parametrize("null", [dict(train__null_direction_flip=True), dict(train__null_label_shuffle="within_day")])
def test_real_label_priors_do_not_leak_into_null_training(null, v2_store, tmp_path, monkeypatch):
    from rmf.models import dir_extras
    def trap(*args, **kw):
        raise AssertionError("null fitted a true-label prior")
    monkeypatch.setattr(dir_extras, "fit_lag_prior", trap)
    monkeypatch.setattr(dir_extras, "fit_xs_reversal", trap)
    from rmf.xs import XS_STATS
    cfg = _train_cfg(epochs=1, mode="relational", net__rel_stats=list(XS_STATS) + ["ret"],
                     net__dir_lag_prior=True, net__dir_xs_reversal=True, **null)
    trainer.train(cfg, tmp_path / "run", device="cpu", weights=WEIGHTS, store=v2_store[0])
    state = torch.load(tmp_path / "run" / "last.pt", weights_only=True)
    assert state["direction_null_version"] == 1
    for key in ("lag_prior.coef", "xs_reversal.coef"):
        assert state["model"][key].count_nonzero() == 0
