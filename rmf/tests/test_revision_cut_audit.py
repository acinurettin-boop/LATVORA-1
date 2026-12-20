"""Future revisions may not veto a causal request or a training prefix."""
import numpy as np
import pandas as pd
import pytest
from rmf import api, trainer
from rmf.config import iso_to_ns
from rmf.store import Store
from test_ladder_wiring import world, trained, AAA, ASOF, QS, H, WEIGHTS  # noqa: F401


def revised(world, which, release):
    original = world[which + "_df"]
    change = original.iloc[:1].copy()
    change["revision_id"] = 1
    change["received_at"] = release
    change["available_at"] = release
    change["close"] *= .9
    change["low"] *= .9
    return Store.build(pd.concat([original, change], ignore_index=True), world[which].meta, name="revision")


def test_finer_store_future_revision_is_not_an_input(world, trained):
    def predict(source):
        return api.predict(trained["path"], world["daily"], [AAA], None, asof=ASOF, queries=QS,
                           device="cpu", sources={H: source})
    t = iso_to_ns(ASOF)
    baseline = predict(world["intra"])
    candidate = predict(revised(world, "intra", t+1))
    assert all(a.status == b.status == "OK" and a.numbers == b.numbers and
               a.forecast.forecast_key == b.forecast.forecast_key for a, b in zip(baseline, candidate, strict=True))
    # The first-release protocol ignores later corrections even once visible.
    visible = predict(revised(world, "intra", t))
    assert all(a.status == b.status == "OK" and a.numbers == b.numbers and
               a.forecast.forecast_key == b.forecast.forecast_key for a, b in zip(baseline, visible, strict=True))


def test_training_uses_first_release_on_both_sides_of_exclusive_end(world, trained, tmp_path):
    cfg = trained["cfg"]
    cut = iso_to_ns(cfg["split"]["validation_end"])
    def prep(store):
        return trainer.prepare_run(cfg, tmp_path / "unused", device="cpu", weights=WEIGHTS, store=store)
    a = prep(world["daily"])
    b = prep(revised(world, "daily", cut))
    assert b.loaded_max == a.loaded_max >= cut
    assert trainer.max_available(b.prep) == trainer.max_available(a.prep) < cut
    for name, ps in a.prep.streams.items():
        assert (ps.X == b.prep.streams[name].X).all()
    c = prep(revised(world, "daily", cut-1))
    assert trainer.max_available(c.prep) == trainer.max_available(a.prep)
    for name, ps in a.prep.streams.items():
        np.testing.assert_array_equal(ps.X, c.prep.streams[name].X)
        np.testing.assert_array_equal(ps.logc, c.prep.streams[name].logc)



def test_empty_declared_stream_has_no_synthetic_observation(world, trained, tmp_path):
    from rmf import features
    store = world["daily"]
    cut = min(store.data(s).available[0] for s in store.streams)
    empty = store._raw_prefix(cut, keep_empty=True)
    cfg = features.FeatureConfig(**trained["art"].configs["feature"])
    prep = features.prepare(empty, cfg)
    assert set(prep.streams) == set(store.streams)
    assert all(p.X.shape == (0, cfg.n_features) and p.ladder_state.shape[0] == 0 for p in prep.streams.values())
    assert store._raw_prefix(2**63).data_version == store.data_version


def test_source_tags_separate_submillisecond_ladder_and_rv_periods():
    from rmf import forecast_key as fk
    assert fk.ladder_tag(30.) == fk.TAG_LADDER ^ 30000
    assert len({fk.ladder_tag(30.), fk.ladder_tag(30.0001), fk.rv_tag(15.), fk.rv_tag(30.)}) == 4


def test_fine_duration_matching_is_identical_across_preparation_paths(world, trained, tmp_path):
    from rmf import bartable, features
    from rmf.state import FeatureState, StateError
    cfg = features.FeatureConfig(**trained["art"].configs["feature"])
    raw = world["intra_df"].copy()
    almost = np.nextafter(H, np.inf)
    raw["bar_seconds"] = almost
    src = Store.build(raw, world["intra"].meta, name="ulp")
    day = world["daily"]
    ref = features.prepare(day, cfg, sources={H: src}).streams[AAA].ladder_state
    assert (ref[:, -1] > 0).any()
    for size in (None, 64):
        table = bartable.prepare_streaming(day, cfg, sources={H: src}, block_rows=size)
        np.testing.assert_array_equal(table.streams[AAA].ladder_state, ref)
    state = FeatureState.from_store(day, cfg, sources={H: src}, block_rows=64, tail_bars=1024)
    np.testing.assert_array_equal(state.snapshot().streams[AAA].ladder_state, ref)
    mixed = Store.build(pd.concat([world["intra_df"], raw], ignore_index=True), src.meta, name="ambiguous")
    with pytest.raises(ValueError, match="ambiguous"):
        features.prepare(day, cfg, sources={H: mixed})
    with pytest.raises(ValueError, match="ambiguous"):
        features.prepare(day, cfg, sources={H: src, almost: src})
    with pytest.raises(StateError, match="changed ladder stream"):
        state.append({}, sources={H: world["intra"]})
    exact = FeatureState.from_store(day, cfg, sources={H: world["intra"]})
    with pytest.raises(StateError, match="ambiguous"):
        exact.append({}, sources={H: mixed})
    assert state.n_appends == exact.n_appends == 0
    path = tmp_path / "state"
    state.save(path)
    assert FeatureState.load(path).stream_identity(AAA)[0] == state.stream_identity(AAA)[0]


@pytest.mark.parametrize("rv", [False, True])
def test_legacy_fine_tag_withholds_incompatible_identity_but_preserves_features(world, trained, tmp_path, rv):
    import json
    from dataclasses import replace
    from rmf import features
    from rmf.state import FeatureState
    cfg = features.FeatureConfig(**trained["art"].configs["feature"])
    if rv:
        cfg = replace(cfg, rv_store=world["intra_dir"])
    state = FeatureState.from_store(world["daily"], cfg, sources={H: world["intra"]})
    path = state.save(tmp_path / "modern")
    now = FeatureState.load(path)
    assert now.stream_identity(AAA) is not None
    with np.load(path, allow_pickle=False) as data:
        items = dict(data)
    header = json.loads(items["__header__"].tobytes())
    for stream in header["streams"]:
        for source in stream["ladder"]:
            source.pop("tag")
        if stream["rv"] is not None:
            stream["rv"].pop("tag")
    items["__header__"] = np.frombuffer(json.dumps(header).encode(), dtype=np.uint8)
    old = tmp_path / "legacy.npz"
    np.savez(old, **items)
    loaded = FeatureState.load(old)
    assert (loaded.stream_identity(AAA) is None) == rv
    np.testing.assert_array_equal(loaded.snapshot().streams[AAA].X, now.snapshot().streams[AAA].X)


@pytest.mark.parametrize("pilot", [False, True])
def test_rv_forecast_reads_one_vintage_for_both_features_and_key(world, tmp_path, monkeypatch, pilot):
    from rmf import features
    from test_latvora_v2 import _train_cfg, PILOT_V2
    cfg = _train_cfg(epochs=1, mode="self", shape=PILOT_V2 if pilot else "release",
                     feature__rv_store=world["intra_dir"])
    out = tmp_path / "run"
    trainer.train(cfg, out, device="cpu", weights=WEIGHTS, store=world["daily"])
    def predict():
        return api.predict(out / "model.rmf", world["daily"], [AAA], None, asof=ASOF, queries=QS, device="cpu")
    expected = predict()
    calls = []
    future = revised(world, "intra", iso_to_ns(ASOF)+1)
    def load(path):
        calls.append(path)
        return future
    monkeypatch.setattr(features, "_rv_archive", load)
    got = predict()
    assert len(calls) == 1
    assert all(a.status == b.status == "OK" and a.numbers == b.numbers and
               a.forecast.forecast_key == b.forecast.forecast_key for a, b in zip(got, expected, strict=True))
    future = revised(world, "intra", iso_to_ns(ASOF))
    visible = predict()
    assert len(calls) == 2
    assert all(a.status == b.status == "OK" and a.numbers == b.numbers and
               a.forecast.forecast_key == b.forecast.forecast_key for a, b in zip(visible, expected, strict=True))


def test_rv_training_cut_matches_streamed_training(world, trained, tmp_path):
    from dataclasses import replace
    from rmf import bartable, features
    cut = iso_to_ns(trained["cfg"]["split"]["validation_end"])
    root = revised(world, "intra", cut).save(tmp_path / "rev-rv")
    cfg = replace(features.FeatureConfig(**trained["art"].configs["feature"]), rv_store=str(root))
    a = features.prepare(world["daily"]._raw_prefix(cut), cfg, _rv_end_ns=cut)
    b = bartable.prepare_streaming(world["daily_dir"], cfg, max_available_ns=cut, block_rows=64)
    assert a.feature_hash == b.feature_hash
    for sid in a.streams:
        np.testing.assert_array_equal(a.streams[sid].rv_state, b.streams[sid].rv_state)
    c = features.prepare(world["daily"]._raw_prefix(cut), cfg, _rv_end_ns=cut+1)
    for sid in a.streams:
        np.testing.assert_array_equal(a.streams[sid].rv_state, c.streams[sid].rv_state)


def test_streamed_rv_refuses_an_archive_swap(world, trained, tmp_path, monkeypatch):
    from dataclasses import replace
    from rmf import bartable, features
    root = tmp_path / "rv"
    world["intra"].save(root)
    cfg = replace(features.FeatureConfig(**trained["art"].configs["feature"]), rv_store=str(root))
    cut = iso_to_ns(trained["cfg"]["split"]["validation_end"])
    original = bartable.StoreDir.data
    swapped = []
    def read(self, sid):
        data = original(self, sid)
        if self.dir == root and self.cut is not None and not swapped:
            other = tmp_path / "archive-before"
            root.rename(other)
            revised(world, "intra", cut+1).save(root)
            swapped.append(True)
        return data
    monkeypatch.setattr(bartable.StoreDir, "data", read)
    with pytest.raises(ValueError, match="archive changed"):
        bartable.prepare_streaming(world["daily_dir"], cfg, max_available_ns=cut)
    assert swapped
