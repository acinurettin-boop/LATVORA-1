import numpy as np

from rmf.rank_loss import preserve_rank_pair


def test_disabled_repair_keeps_the_configuration_identity():
    from rmf.config import config_hash, load_config

    normal = load_config()
    explicit = load_config(overrides=["train.rank_batch_repair=false"])
    assert config_hash(normal) == config_hash(explicit)


def test_repair_defaults_to_on_for_validated_full_hybrid_scopes():
    from rmf.profiles import preset_overrides

    for variant in ("SELF", "REL"):
        for bar in (60, 300, 900, 3600, 14400, 86400, 7 * 86400):
            cfg = preset_overrides("full-hybrid", variant, float(bar))
            expected = bar in (60, 300, 900, 3600, 86400) or (variant == "REL" and bar == 14400)
            assert bool(cfg.get("train.rank_batch_repair")) == expected


def test_pair_repair_changes_two_slots_and_preserves_the_epoch():
    perm = np.array([0, 1, 2, 3, 4, 5])
    times = np.array([10, 11, 12, 10, 13, 14])
    cal = np.ones(6, dtype=int)
    economic = np.array(["A", "B", "C", "D", "E", "F"])
    mature = np.ones(6, dtype=bool)
    got = preserve_rank_pair(perm, times, cal, economic, mature, 2)
    np.testing.assert_array_equal(got, [0, 3, 2, 1, 4, 5])
    np.testing.assert_array_equal(np.sort(got), perm)
    assert preserve_rank_pair(got, times, cal, economic, mature, 2) is got


def test_pair_repair_requires_same_calendar_distinct_assets_and_maturity():
    perm = np.arange(4)
    times = np.array([10, 11, 10, 10])
    cal = np.array([1, 1, 1, 2])
    economic = np.array(["A", "B", "A", "C"])
    mature = np.ones(4, dtype=bool)
    assert preserve_rank_pair(perm, times, cal, economic, mature, 2) is perm
    economic[2] = "D"
    mature[2] = False
    assert preserve_rank_pair(perm, times, cal, economic, mature, 2) is perm


def test_native_rank_repair_keeps_working_batches_and_resumes(tmp_path):
    from test_relational_training import WEIGHTS, build_store, planted_parts, self_cfg
    from rmf import trainer
    from rmf.artifact import load_artifact

    frames, records = planted_parts(seed=19)
    store = build_store(frames, records, "rank-repair")
    def config(enabled):
        return self_cfg(str(tmp_path / "store"), **{
            "train.max_epochs": 2, "train.patience": 2, "train.w_rank": 0.05,
            "train.rank_batch_repair": enabled, "data.batch": 512, "data.row_stride": 2,
        })

    opts = {"device": "cpu", "weights": WEIGHTS, "store": store}
    base = trainer.train(config(False), tmp_path / "base", **opts)
    full = trainer.train(config(True), tmp_path / "full", **opts)
    stopped = trainer.train(config(True), tmp_path / "resume", hooks={"stop_after_epoch": 1}, **opts)
    assert stopped["interrupted"]
    resumed = trainer.train(config(True), tmp_path / "resume", resume=True, **opts)
    assert not any(e["rank_batch_repaired"] for e in full["history"])
    assert all(e["rank_pairs_scored"] > 0 for e in full["history"])
    assert resumed["model_id"] == full["model_id"]
    assert base["selection"] == full["selection"]
    a, b = (load_artifact(tmp_path / name / "model.rmf") for name in ("base", "full"))
    assert all(np.array_equal(a.tensors[key], b.tensors[key]) for key in a.tensors)


def test_unissued_exits_cannot_hide_a_mature_rank_pair():
    from types import SimpleNamespace
    from rmf import trainer
    from rmf.ids import MetaTable
    from rmf.labels import LabelConfig

    # The first two bars share a publication, but even their shortest exit is
    # released exactly at the cutoff. The earlier mature pair is split across batches.
    a, b = "a@1.0", "b@1.0"
    items = trainer.AnchorArray.from_items([(a, 7, 8), (b, 7, 8), (a, 1, 2),
                                           (a, 3, 4), (b, 1, 2), (a, 4, 5)])
    bars = np.arange(1, 12, dtype=np.int64)
    ps = SimpleNamespace(available=bars, close_time=bars, bar_seconds=1., logc=bars.astype(float))
    class KnownCalendar(MetaTable):
        def category_codes_grid(self, instruments, times):
            return np.ones((len(times), len(instruments), 5), dtype=np.int64)

    prep = SimpleNamespace(streams={a:ps, b:ps}, meta=KnownCalendar([]))
    run = SimpleNamespace(prep=prep, train_end=9, bsz=2, lcfg=LabelConfig(2., 0.),
                          dcfg=SimpleNamespace(delays=(0,), horizon_min=1, horizon_max=3, eval_dh=((0, 1), (0, 3)),
                                               horizon_sampling="grid_mix", horizons_per_step=1),
                          rank_maturity_version=1)
    perm = np.arange(6)
    got = trainer._repair_rank_epoch(run, items, perm, 2)
    assert sorted(got.tolist()) == perm.tolist()
    assert any(set(batch) == {2, 4} for batch in got.reshape(-1, 2))
    capped = trainer._reserve_rank_anchor(run, items, np.array([0, 1, 2, 3]))
    assert len(capped) == 4 and {2, 4}.issubset(capped)
    # Short labels are still usable when long labels are not yet available.
    _, _, fully_mature = trainer._rank_anchor_metadata(run, items, np.array([0,1,2,4]), 2)
    assert fully_mature[[0,1,2,4]].tolist() == [False,False,True,True]
    run.train_end = 10
    assert trainer._repair_rank_epoch(run, items, perm, 2) is perm
    run.rank_maturity_version = 2
    assert trainer._repair_rank_epoch(run, items, perm, 2) is perm
    keep = np.array([0, 1, 2, 3])
    assert trainer._reserve_rank_anchor(run, items, keep) is keep
    run.train_end = 9
    # No member of the sole valid pair survived thinning. Only v2 can
    # exchange two rows. Old checkpoints must replay their original cap.
    missing = np.array([0, 1, 3, 5])
    run.rank_anchor_version = 1
    assert trainer._reserve_rank_anchor(run, items, missing) is missing
    run.rank_anchor_version = 2
    repaired = trainer._reserve_rank_anchor(run, items, missing)
    assert len(set(repaired)) == len(repaired) == len(missing)
    assert {2, 4}.issubset(repaired)
    run.rank_maturity_version = 0
    assert trainer._repair_rank_epoch(run, items, perm, 2) is perm


def test_published_gap_exits_cannot_hide_a_mature_rank_pair():
    from types import SimpleNamespace
    from rmf import trainer
    from rmf.ids import MetaTable
    from rmf.labels import LabelConfig, labels_batch

    ns = 10**9
    a, b = "a@1.0", "b@1.0"
    items = trainer.AnchorArray.from_items([(a, 4, 5*ns), (b, 4, 5*ns), (a, 0, ns),
                                            (a, 2, 3*ns), (b, 0, ns), (b, 3, 4*ns)])
    bars = np.array([1, 2, 3, 4, 5, 100, 101, 102], dtype=np.int64) * ns
    stream = SimpleNamespace(available=bars, close_time=bars, bar_seconds=1., logc=np.log(bars))

    class KnownCalendar(MetaTable):
        def category_codes_grid(self, instruments, times):
            return np.ones((len(times), len(instruments), 5), dtype=np.int64)

    prep = SimpleNamespace(streams={a: stream, b: stream}, meta=KnownCalendar([]))
    run = SimpleNamespace(prep=prep, train_end=103*ns, bsz=2, lcfg=LabelConfig(2., 0.),
                          dcfg=SimpleNamespace(delays=(0,), horizon_min=1, horizon_max=3, eval_dh=((0, 1), (0, 3)),
                                               horizon_sampling="grid_mix", horizons_per_step=2),
                          rank_maturity_version=2)
    _, valid = labels_batch(stream, [4, 0], [0, 0, 0], [1, 2, 3], run.lcfg, run.train_end)
    np.testing.assert_array_equal(valid, [[False, False, False], [True, True, True]])
    perm = np.arange(6)
    keep = np.arange(4)
    assert trainer._rank_pairs_possible(run, items, 2)
    got = trainer._repair_rank_epoch(run, items, perm, 2)
    np.testing.assert_array_equal(np.sort(got), perm)
    assert any(set(batch) == {2, 4} for batch in got.reshape(-1, 2))
    assert {2, 4}.issubset(trainer._reserve_rank_anchor(run, items, keep))

    for version in (0, 1):
        run.rank_maturity_version = version
        assert trainer._repair_rank_epoch(run, items, perm, 2) is perm
        assert trainer._reserve_rank_anchor(run, items, keep) is keep


def test_partial_pair_requires_common_support_in_the_sampled_queries():
    from types import SimpleNamespace
    from rmf import trainer
    from rmf.labels import LabelConfig

    ns = 10**9
    a, b = "a@1.0", "b@1.0"
    items = trainer.AnchorArray.from_items([(a, 0, ns), (b, 0, ns)])

    def stream(times):
        bars = np.array(times, dtype=np.int64) * ns
        return SimpleNamespace(available=bars, close_time=bars, bar_seconds=1.)

    h2_only = stream([1, 4, 5, 20])
    h1_only = stream([1, 2, 11, 12])
    run = SimpleNamespace(prep=SimpleNamespace(streams={a: h2_only, b: h2_only}), train_end=21*ns,
                          lcfg=LabelConfig(2., 0.),
                          dcfg=SimpleNamespace(delays=(0,), horizon_min=1, horizon_max=3, eval_dh=((0, 1), (0, 3)),
                                               horizon_sampling="grid_mix", horizons_per_step=1))
    assert not trainer._rank_partial_pair_usable(run, items, 0, 1)
    run.dcfg.horizons_per_step = 2
    assert trainer._rank_partial_pair_usable(run, items, 0, 1)
    run.prep.streams[b] = h1_only
    assert not trainer._rank_partial_pair_usable(run, items, 0, 1)
