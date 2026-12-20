"""Trainer, calibration, artifact.  Synthetic panels only; CPU; tiny nets."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import release_shape as RS
from rmf import artifact as art
from rmf import calibration as cal
from rmf import trainer
from rmf.calibration import ProtocolWeights
from rmf.config import iso_to_ns, load_config
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars

PANEL = "P-TEST"
WEIGHTS = ProtocolWeights({(PANEL, 1, 1): 1.0, (PANEL, 1, 3): 1.0, (PANEL, 0, 1): 0.0, (PANEL, 0, 3): 0.0})
SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-08-01T00:00:00+00:00",
         "validation_start": "2015-08-01T00:00:00+00:00", "validation_end": "2015-10-01T00:00:00+00:00",
         "test_start": "2015-10-01T00:00:00+00:00", "test_end": "2015-12-01T00:00:00+00:00"}


def build_store(tmp_path_factory, name="syn", kind="leadlag", n_streams=4, n_bars=360, seed=1, bar_seconds=86400.0):
    bars, inst = make_synthetic_bars(kind, n_streams, n_bars, bar_seconds, seed)
    meta = MetaTable.from_dict(inst)
    store = Store.build(bars, meta, name=name)
    d = Path(tmp_path_factory.mktemp(name)) / "store"
    store.save(d)
    return d, store


PILOT_NET = {"d_model": 16, "heads": 2, "layers": 1, "r_latent": 4, "k_attend": 3, "mixture_k": 3}


def make_cfg(store_dir, *, family=None, mode=None, seed=11, epochs=2, split=None, **extra):
    """Default: the release network (``release_shape.py``; ``mode`` "self" (default) or "relational") at this fixture's
    small sizes.  ``family=`` ("A" / "B" / "C" / "D") asks EXPLICITLY for the pilot network of that family (state encoder,
    conditional head; ``mode`` default "relational") -- a shape removed by a later purge phase."""
    if family is None:
        v = mode or "self"
        net = {**RS.net_section(v), "mixture_k": 3}
        data_extra, feat_extra = RS.data_section(v), RS.feature_section(v)
    else:
        net = {"family": family, "mode": mode or "relational", **PILOT_NET}
        data_extra, feat_extra = {"placebo": {"shift_min_bars": 5, "shift_max_bars": 40}}, {}
    exp = {
        "schema_version": "rmf-config/v1",
        "data": {"lookback": 16, "context_lookback": 16, "pair_window": 32, "min_observed": 8, "horizon_max": 5,
                 "eval_dh": [[1, 1], [1, 3], [0, 1]], "batch": 16, "horizons_per_step": 2, "delays": [0, 1], **data_extra},
        "net": net,
        **({"feature": feat_extra} if feat_extra else {}),
        "train": {"max_epochs": epochs, "patience": 5, "warmup_steps": 5, "seed": seed, "deterministic": True},
        "label": {"span_slack_seconds": 0.0},
        "device": {"name": "cpu"},
        "panels": [{"name": PANEL, "path": str(store_dir), "bar_seconds": 86400.0}],
        "split": split or SPLIT,
    }
    for k, v in extra.items():
        sec, key = k.split("__")
        exp.setdefault(sec, {})[key] = v
    return load_config(exp, command="train")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d, store = build_store(tmp_path_factory)
    return d, store


@pytest.fixture(scope="module")
def trained(world, tmp_path_factory):
    d, _ = world
    cfg = make_cfg(d)
    out = tmp_path_factory.mktemp("run") / "r1"
    recorded = {}

    def hook(kind, items):
        recorded[kind] = max(i[2] for i in items)

    trials = out.parent / "trials.jsonl"
    rep = trainer.train(cfg, out, device="cpu", weights=WEIGHTS, trials_path=trials, meta={"system": "B-rel", "fold": "T1"},
                        hooks={"anchors": hook})
    return cfg, out, rep, recorded, trials


# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [11, 23, 47])
def test_self_context_only_instrument_is_unseen_in_issued_forecast(world, tmp_path, seed):
    from rmf.api import Query, predict

    directory, store = world
    target, context = store.streams[:2]
    artifacts = []
    for name, peers in (("no_peers", []), ("listed_peer", [context])):
        cfg = make_cfg(directory, mode="self", epochs=1, seed=seed, data__anchor_mode="target_close")
        cfg["panels"][0].update(target_streams=[target], context_streams=peers)
        dest = tmp_path / name
        trainer.train(cfg, dest, device="cpu", weights=WEIGHTS, store=store)
        artifacts.append(art.load_artifact(dest / "model.rmf"))
    plain, listed = artifacts
    assert plain.tensors.keys() == listed.tensors.keys()
    for key in plain.tensors:
        np.testing.assert_array_equal(plain.tensors[key], listed.tensors[key])
    assert plain.calibration == listed.calibration
    assert listed.scope["seen_economic_ids"] == plain.scope["seen_economic_ids"]
    asof = int(store.data(context).available[-1])
    out = predict(tmp_path / "listed_peer" / "model.rmf", store, [context], [], asof=asof,
                  queries=[Query(0, 1)], device="cpu")
    assert "UNSEEN_TARGET" in out[0].forecast.warnings


@pytest.mark.parametrize("anchor_mode", ["event", "event_causal"])
def test_self_uses_peer_issue_times_without_resampling_queries_for_duplicate_schedules(tmp_path, anchor_mode):
    bars, inst = make_synthetic_bars("leadlag", 3, 340, 86400., 11)
    ids = sorted(bars.instrument_id.unique())
    peers = bars.instrument_id != ids[0]
    for column in ("available_at", "received_at"):
        bars.loc[peers, column] += 2 * 3600 * 10**9
    store = Store.build(bars, MetaTable.from_dict(inst), name="event")
    target, first, second = store.streams
    outcomes = []
    for name, contexts in (("one", [first]), ("two", [first, second])):
        cfg = make_cfg(tmp_path, mode="self", epochs=1, data__anchor_mode=anchor_mode)
        cfg["panels"][0].update(target_streams=[target], context_streams=contexts)
        anchors = {}
        trainer.train(cfg, tmp_path/name, device="cpu", weights=WEIGHTS, store=store,
                      hooks={"anchors": lambda kind, items: anchors.update({kind: list(items)})})
        outcomes.append((anchors["train"], art.load_artifact(tmp_path/name/"model.rmf")))
    (times_a, artifact_a), (times_b, artifact_b) = outcomes
    assert times_a == times_b and any(t != store.data(target).available[k] for _, k, t in times_a)
    for key in artifact_a.tensors:
        np.testing.assert_array_equal(artifact_a.tensors[key], artifact_b.tensors[key])
    assert artifact_a.calibration == artifact_b.calibration


@pytest.mark.parametrize("close_only_marker", [False, True])
def test_resume_self_checkpoint_replays_its_query_draws(world, tmp_path, monkeypatch, close_only_marker):
    directory, store = world
    cfg = make_cfg(directory, mode="self", epochs=2, data__anchor_mode="target_close")
    cfg["panels"][0].update(target_streams=store.streams[:1], context_streams=store.streams[1:])
    old_epochs = trainer._run_epochs

    def legacy(run):
        run.isolated_self_batches = close_only_marker
        return old_epochs(run)

    part, full = tmp_path / "part", tmp_path / "full"
    with monkeypatch.context() as ctx:
        ctx.setattr(trainer, "_run_epochs", legacy)
        trainer.train(cfg, full, device="cpu", weights=WEIGHTS, store=store)
        trainer.train(cfg, part, device="cpu", weights=WEIGHTS, store=store, hooks={"stop_after_epoch": 1})
    checkpoint = torch.load(part / "last.pt", weights_only=True)
    if close_only_marker:
        checkpoint["isolated_self_close"] = checkpoint.pop("isolated_self_batches")
        torch.save(checkpoint, part / "last.pt")
    else:
        assert "isolated_self_batches" not in checkpoint
    trainer.train(cfg, part, device="cpu", weights=WEIGHTS, store=store, resume=True)
    a, b = (art.load_artifact(p / "model.rmf") for p in (full, part))
    assert a.model_id == b.model_id
    assert a.scope["seen_economic_ids"] == b.scope["seen_economic_ids"]
    for key in a.tensors:
        np.testing.assert_array_equal(a.tensors[key], b.tensors[key])


def test_trainer_runs_two_epochs_on_cpu_and_writes_all_outputs(trained):
    cfg, out, rep, _, trials = trained
    assert rep["epochs_run"] == 2 and len(rep["history"]) == 2
    for f in ("model.rmf", "training.json", "last.pt", "best.pt", "config.json"):
        assert (out / f).exists(), f
    tj = json.loads((out / "training.json").read_text())
    assert tj["sealed_data_used"] is False and tj["device_report"]["type"] == "cpu"
    assert tj["n_params"] > 0 and tj["config_hash"] == rep["config_hash"] and tj["data_version"]
    assert all(np.isfinite(h["selection_score"]) and np.isfinite(h["train_loss"]) for h in tj["history"])
    assert tj["timings"]["wall_s"] > 0 and tj["peak_ram_bytes"] is None or tj["peak_ram_bytes"] > 0
    for phase in ("selection_collect_s", "calibration_input_s", "calibration_fit_s", "calibration_score_s"):
        assert 0.0 <= tj["timings"][phase] <= tj["timings"]["wall_s"]
    line = json.loads(trials.read_text().strip().splitlines()[-1])
    for k in ("system", "family", "mode", "encoder", "panel", "fold", "seed", "config_hash", "data_version",
              "selection_score", "components", "wall_s", "device", "peak_vram", "model_id", "kind"):
        assert k in line
    assert line["model_id"] == rep["model_id"] and line["kind"] == "train" and line["fold"] == "T1"


def test_no_anchor_at_or_after_selection_end_and_data_physically_cut(trained):
    cfg, out, rep, recorded, _ = trained
    sel_end = iso_to_ns(SPLIT["validation_end"])
    train_end = iso_to_ns(SPLIT["train_end"])
    assert recorded["selection"] < sel_end and recorded["train"] < train_end
    assert rep["anchors"]["max_selection_asof"] < sel_end
    assert rep["anchors"]["max_available_loaded"] < sel_end          # nothing at/after validation_end was loaded
    assert rep["split"]["test_ignored"] == [SPLIT["test_start"], SPLIT["test_end"]]


@pytest.mark.parametrize(
    ("availability", "expected"),
    [
        pytest.param([], -1, id="no-streams"),
        pytest.param([[], []], -1, id="empty-streams"),
        pytest.param([[-20, -9], [], [-12, -10]], -9, id="negative"),
        pytest.param([[-2**63]], -2**63, id="int64-min"),
        pytest.param([[-2, -1]], -1, id="minus-one"),
        pytest.param([[-5, 0], [-4]], 0, id="epoch-zero"),
        pytest.param([[-5, 9], [], [0, 7]], 9, id="mixed-sign"),
        pytest.param([[2, 4], [1, 6]], 6, id="positive"),
    ],
)
def test_max_available_across_streams(availability, expected):
    streams = {i: SimpleNamespace(available=np.array(times, dtype=np.int64)) for i, times in enumerate(availability)}
    assert trainer.max_available(SimpleNamespace(streams=streams)) == expected


@pytest.mark.parametrize("data_path", ["store", "prepared", "disk"])
def test_prepare_run_truncates_pre1970_availability(data_path, tmp_path):
    from rmf.features import FeatureConfig, prepare

    split = {"train_start": "1969-01-01T00:00:00Z", "train_end": "1969-02-01T00:00:00Z",
             "validation_start": "1969-02-01T00:00:00Z", "validation_end": "1969-03-01T00:00:00Z"}
    start, cut = iso_to_ns(split["train_start"]), iso_to_ns(split["validation_end"])
    day_ns = 86_400 * 10**9
    bars, inst = make_synthetic_bars("null", 2, 80, 86_400.0, 3, t0_ns=start)
    store = Store.build(bars, MetaTable.from_dict(inst), name="pre1970")
    full_times = start + np.arange(1, 81, dtype=np.int64) * day_ns
    expected_prefix = full_times[full_times < cut]
    assert cut in full_times and cut < full_times[-1] < 0
    for sid in store.streams:
        np.testing.assert_array_equal(store.data(sid).available, full_times)

    path = tmp_path / "store" if data_path == "disk" else "<memory>"
    cfg = make_cfg(path, split=split)
    inputs = {}
    if data_path == "disk":
        store.save(path)
    elif data_path == "prepared":
        inputs["prepared"] = prepare(store, FeatureConfig.from_config(cfg))
    else:
        inputs["store"] = store
    out = tmp_path / "run"
    run = trainer.prepare_run(cfg, out, device="cpu", weights=WEIGHTS, **inputs)

    assert run.sel_end == cut and run.seal_policy.enforced and run.sealed_used is False
    assert run.loaded_max == int(expected_prefix[-1] if data_path == "disk" else full_times[-1])
    assert tuple(run.prep.streams) == tuple(store.streams)
    for stream in run.prep.streams.values():
        np.testing.assert_array_equal(stream.available, expected_prefix)
    assert trainer.max_available(run.prep) == cut - day_ns
    assert not out.exists()


def test_trainer_cuts_the_store_before_reading_later_rows(world, tmp_path):
    d, store = world
    cut = iso_to_ns(SPLIT["validation_end"])
    s2 = trainer.load_store_cut(d, cut)
    assert all(int(s2.data(sid).available.max()) < cut for sid in s2.streams)
    assert s2.data_version != store.data_version
    full = trainer.load_store_cut(d, None)
    assert full.data_version == store.data_version


def test_selection_score_is_the_protocol_weighted_mean(trained):
    cfg, out, rep, _, _ = trained
    per = {tuple(int(x) for x in k.split(",")): v for k, v in rep["selection"]["per_dh_raw"].items()}
    expect = (per[(1, 1)] + per[(1, 3)]) / 2                      # d=0 cells carry weight 0
    assert rep["selection"]["raw_score"] == pytest.approx(expect, rel=1e-12)
    h_last = rep["history"][rep["best_epoch"] - 1]["selection_score"]
    assert h_last == pytest.approx(expect, rel=1e-6)              # best epoch score == recomputed raw score


def test_calibration_within_bounds_and_nll_not_increased(trained):
    cfg, out, rep, _, _ = trained
    c = rep["calibration"]
    assert c["method"] == "sigma_scale" and len(c["knots"]) == 3
    lo, hi = cfg["calibration"]["bounds"]
    for k in c["knots"]:
        assert lo <= k["scale"] <= hi
        if k["nll_before"] is not None:
            assert k["nll_after"] <= k["nll_before"] + 1e-12
    assert rep["selection"]["calibrated_score"] is not None


def test_artifact_round_trip_and_integrity(trained, tmp_path):
    cfg, out, rep, _, _ = trained
    a = art.load_artifact(out / "model.rmf")
    assert a.model_id == rep["model_id"] and a.kind == art.KIND_NET
    assert a.scope["supported"][0]["dh"] == [[1, 1], [1, 3], [0, 1]] and a.scope["validated"] == []
    assert a.scope["supported"][0]["history_bars"] == 16 and a.scope["supported"][0]["target_bar_seconds"] == 86400.0
    assert a.scope["supported"][0]["context_contract"].startswith("ctx-v1:")
    assert a.calibration == json.loads(json.dumps(rep["calibration"]))
    best = torch.load(out / "best.pt", weights_only=True)["model"]
    sd = a.state_dict()
    assert set(sd) == set(best)
    for k in sd:
        assert torch.equal(sd[k], best[k].cpu())
    # re-saving the same content gives the same model_id (created_at / meta do not enter the id)
    mid = art.save_artifact(tmp_path / "copy.rmf", kind=a.kind, tensors=a.tensors, configs=a.configs, scope=a.scope,
                            calibration=a.calibration, meta={"other": 1})
    assert mid == a.model_id
    # integrity: flip one byte anywhere -> error
    raw = bytearray((out / "model.rmf").read_bytes())
    for pos in (20, len(raw) // 2, len(raw) - 40):
        bad = bytearray(raw)
        bad[pos] ^= 0x01
        p = tmp_path / f"bad{pos}.rmf"
        p.write_bytes(bytes(bad))
        with pytest.raises(art.ArtifactIntegrityError):
            art.load_artifact(p)
    with pytest.raises(FileExistsError):
        art.save_artifact(tmp_path / "copy.rmf", kind=a.kind, tensors=a.tensors, configs=a.configs, scope=a.scope,
                          calibration=a.calibration)
    # weights-only: the file has no pickle: a pickle stream must not be loadable through load_artifact
    import pickle
    p = tmp_path / "pk.rmf"
    p.write_bytes(pickle.dumps({"x": 1}))
    with pytest.raises(art.ArtifactIntegrityError):
        art.load_artifact(p)


def test_existing_output_dir_is_never_overwritten(world, trained):
    cfg, out, rep, _, _ = trained
    with pytest.raises(FileExistsError):
        trainer.train(cfg, out, device="cpu", weights=WEIGHTS)


def test_resume_is_bit_equal_on_cpu(world, tmp_path):
    d, _ = world
    cfg = make_cfg(d, epochs=2)
    straight = tmp_path / "straight"
    r_full = trainer.train(copy.deepcopy(cfg), straight, device="cpu", weights=WEIGHTS)
    part = tmp_path / "part"
    r_half = trainer.train(copy.deepcopy(cfg), part, device="cpu", weights=WEIGHTS, hooks={"stop_after_epoch": 1})
    assert r_half["interrupted"] and r_half["epoch"] == 1 and not (part / "model.rmf").exists()
    ck = torch.load(part / "last.pt", weights_only=True)
    assert ck["state"]["epoch"] == 1 and ck["config_hash"] == r_full["config_hash"]
    for key in ("model", "optimizer", "scheduler", "rng", "state", "data_version"):
        assert key in ck
    r_res = trainer.train(copy.deepcopy(cfg), part, device="cpu", weights=WEIGHTS, resume=True)
    a, b = art.load_artifact(straight / "model.rmf"), art.load_artifact(part / "model.rmf")
    assert a.model_id == b.model_id
    assert set(a.tensors) == set(b.tensors)
    for k in a.tensors:
        assert np.array_equal(a.tensors[k], b.tensors[k]), k
    assert [h["selection_score"] for h in r_full["history"]] == [h["selection_score"] for h in r_res["history"]]
    # a finished run is never extended, a changed config cannot resume
    with pytest.raises(trainer.TrainingError):
        trainer.train(copy.deepcopy(cfg), part, device="cpu", weights=WEIGHTS, resume=True)
    cfg2 = make_cfg(d, epochs=2, train__lr=2e-3)
    p2 = tmp_path / "part2"
    trainer.train(copy.deepcopy(cfg), p2, device="cpu", weights=WEIGHTS, hooks={"stop_after_epoch": 1})
    with pytest.raises(trainer.TrainingError):
        trainer.train(cfg2, p2, device="cpu", weights=WEIGHTS, resume=True)


def test_two_identical_runs_are_bit_equal(world, tmp_path):
    d, _ = world
    cfg = make_cfg(d, epochs=1)
    a = trainer.train(copy.deepcopy(cfg), tmp_path / "a", device="cpu", weights=WEIGHTS)
    b = trainer.train(copy.deepcopy(cfg), tmp_path / "b", device="cpu", weights=WEIGHTS)
    assert a["model_id"] == b["model_id"]


def test_non_finite_loss_raises(world, tmp_path, monkeypatch):
    d, _ = world
    cfg = make_cfg(d, epochs=1)
    real = trainer.D.gmm_nll
    monkeypatch.setattr(trainer.D, "gmm_nll", lambda *a, **k: real(*a, **k) * float("nan"))
    with pytest.raises(FloatingPointError):
        trainer.train(cfg, tmp_path / "nan", device="cpu", weights=WEIGHTS)


def test_wrong_device_and_unknown_weights_are_refused(world, tmp_path):
    d, _ = world
    cfg = make_cfg(d, epochs=1)
    with pytest.raises(trainer.TrainingError):
        trainer.train(cfg, tmp_path / "w", device="cuda", weights=WEIGHTS)         # config says cpu
    with pytest.raises(trainer.TrainingError):
        trainer.train(cfg, tmp_path / "w2", device="cpu", weights=tmp_path / "missing.json")


def test_self_reference_records_only_target_exposures(world, tmp_path):
    directory, store = world
    target, peer = store.streams[:2]
    cfg = make_cfg(directory, family="A", mode="self")
    cfg["panels"][0].update(target_streams=[target], context_streams=[peer])
    trainer.train(cfg, tmp_path / "reference", device="cpu", weights=WEIGHTS, store=store)
    scope = art.load_artifact(tmp_path / "reference" / "model.rmf").scope
    assert scope["seen_economic_ids"] == [store.meta.economic_id(store.instrument_id(target))]


def test_family_a_path_fits_ridge_and_saves_its_own_artifact_kind(world, tmp_path):
    d, _ = world
    out = {}
    for mode in ("self", "relational"):
        cfg = make_cfg(d, family="A", mode=mode, epochs=1)
        rep = trainer.train(cfg, tmp_path / f"a_{mode}", device="cpu", weights=WEIGHTS, meta={"system": f"A-{mode}"})
        a = art.load_artifact(tmp_path / f"a_{mode}" / "model.rmf")
        assert a.kind == art.KIND_A and a.model_id == rep["model_id"]
        assert not {"rel_loc", "rel_loc_bound", "rel_loc_own"} & a.configs["net"].keys()
        assert a.configs["self_only"] == (mode == "self")
        assert rep["sealed_data_used"] is False and rep["anchors"]["max_available_loaded"] < iso_to_ns(SPLIT["validation_end"])
        assert np.isfinite(rep["selection"]["raw_score"]) and np.isfinite(rep["selection"]["calibrated_score"])
        out[mode] = rep
    assert out["self"]["n_params"] < out["relational"]["n_params"]       # A-self sees fewer columns


def test_family_a_respects_configured_calendar_calibration(world, tmp_path):
    d, store = world
    records = [{**record, "calendar_id": f"market_{i % 2}"} for i, record in enumerate(store.meta.to_records())]
    markets = Store("markets", MetaTable.from_records(records), {sid: store.data(sid) for sid in store.streams})
    cfg = make_cfg(d, family="A", mode="self", epochs=1, calibration__method="sigma_scale",
                   calibration__group_by="calendar", calibration__loc_shrink=True)
    report = trainer.train(cfg, tmp_path / "a", device="cpu", weights=WEIGHTS, store=markets)
    trained = art.load_artifact(tmp_path / "a" / "model.rmf")
    assert trained.calibration["group_by"] == "calendar"
    assert set(trained.calibration["groups"]) == {"market_0", "market_1"}
    assert trained.calibration["fit"]["loc_shrink"] is True
    assert np.isfinite(report["selection"]["calibrated_score"])


def test_family_a_uses_only_the_latest_bar_at_simultaneous_publication(world, tmp_path):
    d, store = world
    sid = store.streams[0]
    delayed = copy.copy(store.data(sid))
    delayed.available = delayed.available.copy()
    train_k = 30
    select_k = int(np.searchsorted(delayed.available, iso_to_ns(SPLIT["validation_start"]))) + 5
    for k in (train_k, select_k):
        delayed.available[k] = delayed.available[k + 1]
    delayed.first_avail = delayed.available.copy()
    data = {s: delayed if s == sid else store.data(s) for s in store.streams}
    tied = Store("tied", store.meta, data)
    cfg = make_cfg(d, family="A", mode="self", epochs=1, data__row_stride=1)
    selected = {}
    report = trainer.train(cfg, tmp_path / "tied", device="cpu", weights=WEIGHTS, store=tied,
                           hooks={"anchors": lambda kind, items: selected.update({kind: items})})
    assert np.isfinite(report["selection"]["raw_score"])
    for kind, k in (("train", train_k), ("selection", select_k)):
        asof = int(delayed.available[k])
        assert (sid, k, asof) not in selected[kind]
        assert (sid, k + 1, asof) in selected[kind]


def test_calibration_recovers_planted_scale_and_interpolates_log_linearly():
    rng = np.random.default_rng(0)
    n = 6000
    d = np.ones(n, dtype=int)
    h = np.where(np.arange(n) % 2 == 0, 1, 5)
    true = np.where(h == 1, 1.4, 0.7)
    z = rng.standard_normal(n) * true
    w = np.ones((n, 1))
    mu = np.zeros((n, 1))
    sg = np.ones((n, 1))
    c = cal.fit_sigma_scale(w, mu, sg, z, d, h, [(1, 1), (1, 5)], bounds=(0.5, 2.0))
    k = {(x["d"], x["h"]): x for x in c["knots"]}
    assert k[(1, 1)]["scale"] == pytest.approx(1.4, rel=0.04) and k[(1, 5)]["scale"] == pytest.approx(0.7, rel=0.04)
    for x in k.values():
        assert 0.5 <= x["scale"] <= 2.0 and x["nll_after"] < x["nll_before"]
    s1, s5 = k[(1, 1)]["scale"], k[(1, 5)]["scale"]
    assert cal.sigma_multiplier(c, 1, 1) == pytest.approx(s1)
    assert cal.sigma_multiplier(c, 1, 5) == pytest.approx(s5)
    mid = cal.sigma_multiplier(c, 1, 2)                              # between knots: log-linear in h
    expect = np.exp(np.log(s1) + (np.log(2) - np.log(1)) / (np.log(5) - np.log(1)) * (np.log(s5) - np.log(s1)))
    assert mid == pytest.approx(expect, rel=1e-12)
    assert cal.sigma_multiplier(c, 1, 50) == pytest.approx(s5) and cal.sigma_multiplier(c, 1, 1) == pytest.approx(s1)
    # bounds clip an out-of-range optimum
    z2 = rng.standard_normal(n) * 5.0
    c2 = cal.fit_sigma_scale(w, mu, sg, z2, d, h, [(1, 1)], bounds=(0.5, 2.0))
    assert c2["knots"][0]["scale"] == pytest.approx(2.0)
    # a calibrated mixture is never worse than identity
    assert c2["knots"][0]["nll_after"] <= c2["knots"][0]["nll_before"]


def test_calibration_fit_uses_only_given_rows_and_weights_table_is_shared():
    w = ProtocolWeights.load({"version": "protocol_weights_v1", "cells": {"P": {"1,1": 1.0, "1,5": 1.0}}})
    assert w.version == "protocol_weights_v1" and w.cells("P") == [(1, 1), (1, 5)]
    w2 = ProtocolWeights.load({"weights": [{"panel": "P", "d": 1, "h": 1, "w": 2.0}, {"panel": "P", "d": 1, "h": 5, "w": 1.0}]})
    assert w2.weight("P", 1, 1) == 2.0
    assert w2.balanced_single_panel("P", {(1, 1): 3.0, (1, 5): 0.0}) == pytest.approx(2.0)


# ------------------------------------------------------------------------------------------------
# CLI and orderly shutdown
# ------------------------------------------------------------------------------------------------
def _run_module(args, code=None, cwd=None):
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable] + (["-c", code] if code else ["-m", "rmf.trainer"] + args)
    return subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=cwd, timeout=600)


def test_cli_trains_and_returns_exit_codes(world, tmp_path):
    d, _ = world
    exp = {k: v for k, v in make_cfg(d, epochs=1).items() if k in ("schema_version", "data", "net", "train", "label", "panels", "split")}
    (tmp_path / "exp.json").write_text(json.dumps(exp))
    wj = tmp_path / "weights.json"
    wj.write_text(json.dumps({"version": "protocol_weights_v1", "cells": {PANEL: {"1,1": 1.0, "1,3": 1.0}}}))
    out = tmp_path / "cli_run"
    args = ["--config", str(tmp_path / "exp.json"), "--out", str(out), "--device", "cpu", "--weights", str(wj),
            "--trials", str(tmp_path / "t.jsonl"), "--tag", "system=B-rel", "--tag", "fold=T1"]
    r = _run_module(args)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (out / "model.rmf").exists() and (out / "training.json").exists()
    assert json.loads((tmp_path / "t.jsonl").read_text().splitlines()[-1])["system"] == "B-rel"
    r2 = _run_module(args)                                                  # existing output dir: refused, code kept
    assert r2.returncode == 1 and "FileExistsError" in r2.stderr
    r3 = _run_module(["--config", str(tmp_path / "exp.json"), "--out", str(tmp_path / "nodev"), "--device", "directml",
                      "--weights", str(wj)])                                # unavailable device: error, never a CPU fallback
    assert r3.returncode == 1 and "DeviceError" in r3.stderr and not (tmp_path / "nodev" / "model.rmf").exists()


def test_force_exit_flushes_keeps_the_code_and_leaves_nothing_open(tmp_path):
    marker = tmp_path / "m.txt"
    code = (
        "import sys\n"
        f"from rmf import trainer\n"
        f"f = open(r'{marker}', 'w')\n"
        "f.write('written'); f.flush()\n"
        "print('stdout-line')\n"
        "sys.exit(trainer.finish(3, force_exit=True))\n"
    )
    r = _run_module(None, code=code)
    assert r.returncode == 3 and "stdout-line" in r.stdout
    assert marker.read_text() == "written"
    r0 = _run_module(None, code="import sys\nfrom rmf import trainer\nsys.exit(trainer.finish(0, force_exit=False))\n")
    assert r0.returncode == 0
    r1 = _run_module(None, code="import sys\nfrom rmf import trainer\nsys.exit(trainer.finish(7, force_exit=False))\n")
    assert r1.returncode == 7


def test_seal_guard_refuses_sealed_periods_at_load_time(tmp_path_factory):
    # daily stream crossing 2025-01-01
    bars, inst = make_synthetic_bars("null", 2, 90, 86400.0, 3, t0_ns=iso_to_ns("2024-11-15T00:00:00+00:00"))
    d = Path(tmp_path_factory.mktemp("sealed_daily")) / "store"
    Store.build(bars, MetaTable.from_dict(inst), name="sd").save(d)
    seal = iso_to_ns("2025-01-01T00:00:00+00:00")
    ok = trainer.load_store_cut(d, seal)                                  # cut exactly at the seal: allowed
    assert all(int(ok.data(s).available.max()) < seal for s in ok.streams)
    with pytest.raises(trainer.SealViolation):
        trainer.load_store_cut(d, seal + 1)
    with pytest.raises(trainer.SealViolation):
        trainer.load_store_cut(d, None)                                   # full load of a store holding sealed rows
    full = trainer.load_store_cut(d, None, allow_sealed=True)             # sealed evaluation only
    assert int(max(full.data(s).available.max() for s in full.streams)) >= seal
    # hourly: the seal is 2025-07-01
    barsh, insth = make_synthetic_bars("null", 2, 24 * 20, 3600.0, 3, t0_ns=iso_to_ns("2025-06-20T00:00:00+00:00"))
    dh = Path(tmp_path_factory.mktemp("sealed_hourly")) / "store"
    Store.build(barsh, MetaTable.from_dict(insth), name="sh").save(dh)
    sealh = iso_to_ns("2025-07-01T00:00:00+00:00")
    assert trainer.load_store_cut(dh, sealh).streams
    with pytest.raises(trainer.SealViolation):
        trainer.load_store_cut(dh, sealh + 3600 * 10**9)
    # the trainer itself refuses a split whose selection end lies beyond the seal
    cfg = make_cfg(d, split={"train_start": "2024-11-15T00:00:00+00:00", "train_end": "2024-12-15T00:00:00+00:00",
                             "validation_start": "2024-12-15T00:00:00+00:00", "validation_end": "2025-01-10T00:00:00+00:00"})
    with pytest.raises(trainer.SealViolation):
        trainer.train(cfg, Path(tmp_path_factory.mktemp("o")) / "r", device="cpu", weights=WEIGHTS)


def test_seal_guard_on_the_in_memory_paths_and_measured_sealed_flag(tmp_path):
    """``store=`` / ``prepared=`` pass the same seal guard as the disk path; ``sealed_data_used`` is
    measured from the data the run can touch, not a constant."""
    from rmf.features import FeatureConfig, prepare

    bars, inst = make_synthetic_bars("null", 3, 90, 86400.0, 3, t0_ns=iso_to_ns("2024-11-01T00:00:00+00:00"))
    store = Store.build(bars, MetaTable.from_dict(inst), name="mem")
    seal = iso_to_ns("2025-01-01T00:00:00+00:00")
    assert max(int(store.data(s).available.max()) for s in store.streams) >= seal       # rows after the seal in memory
    beyond = {"train_start": "2024-11-01T00:00:00+00:00", "train_end": "2024-12-10T00:00:00+00:00",
              "validation_start": "2024-12-10T00:00:00+00:00", "validation_end": "2025-01-10T00:00:00+00:00"}
    before = dict(beyond, validation_end="2024-12-31T00:00:00+00:00")
    cfg_bad = make_cfg("<memory>", epochs=1, split=beyond)
    prep = prepare(store, FeatureConfig.from_config(cfg_bad))
    with pytest.raises(trainer.SealViolation):
        trainer.train(cfg_bad, tmp_path / "s", device="cpu", weights=WEIGHTS, store=store)
    with pytest.raises(trainer.SealViolation):
        trainer.train(cfg_bad, tmp_path / "p", device="cpu", weights=WEIGHTS, prepared=prep)
    with pytest.raises(trainer.SealViolation):                                         # family A uses the same guard
        trainer.train(make_cfg("<memory>", family="A", mode="self", epochs=1, split=beyond), tmp_path / "a", device="cpu",
                      weights=WEIGHTS, store=store)
    assert not (tmp_path / "s" / "model.rmf").exists() and not (tmp_path / "p" / "model.rmf").exists()
    # the measurement itself: the untruncated data holds sealed bars, the data cut at a pre-seal validation_end does not
    panel = trainer.panel_from_config(cfg_bad["panels"][0], prep)
    assert trainer.sealed_data_used(prep, panel) is True
    cut = trainer.truncate_prepared(prep, iso_to_ns(before["validation_end"]))
    assert trainer.sealed_data_used(cut, panel) is False and trainer.check_seal(cut, panel, iso_to_ns(before["validation_end"])) is False
    with pytest.raises(trainer.SealViolation):                                         # data at the seal, whatever the cut
        trainer.check_seal(trainer.truncate_prepared(prep, seal + 2 * 86_400 * 10**9), panel, seal)
    # a split ending before the seal trains from memory and records the measured flag
    cfg_ok = make_cfg("<memory>", epochs=1, split=before)
    for name, kw in (("ok_store", {"store": store}), ("ok_prep", {"prepared": prep})):
        rep = trainer.train(cfg_ok, tmp_path / name, device="cpu", weights=WEIGHTS, **kw)
        tj = json.loads((tmp_path / name / "training.json").read_text())
        assert rep["sealed_data_used"] is False and tj["sealed_data_used"] is False
        assert torch.load(tmp_path / name / "last.pt", weights_only=True)["sealed_data_used"] is False
        assert rep["anchors"]["max_available_loaded"] < seal


def test_resume_after_a_crash_in_the_final_stage_only_finalises(world, tmp_path):
    d, _ = world
    cfg = make_cfg(d, epochs=1)
    r1 = trainer.train(copy.deepcopy(cfg), tmp_path / "x", device="cpu", weights=WEIGHTS)
    (tmp_path / "x" / "training.json").unlink()                      # crash between the last checkpoint and the report
    (tmp_path / "x" / "model.rmf").unlink()
    r2 = trainer.train(copy.deepcopy(cfg), tmp_path / "x", device="cpu", weights=WEIGHTS, resume=True)
    assert r2["model_id"] == r1["model_id"] and r2["epochs_run"] == r1["epochs_run"] == 1
    assert (tmp_path / "x" / "model.rmf").exists()


@pytest.mark.parametrize("total, limit", [(0, 3), (3, 4), (31, 30), (59, 30), (61, 30), (7, 1)])
def test_placebo_audit_respects_budget_and_spans_split(monkeypatch, total, limit):
    seen = []

    def batch(prepared, chunk, *args, **kwargs):
        seen.append(chunk[0])
        return {"meta": {"placebo": True, "audit": {}, "n_items": 0, "placebo_no_donor": len(chunk)}}

    monkeypatch.setattr(trainer, "eval_queries", lambda _: (None, None))
    monkeypatch.setattr(trainer, "build_batch", batch)
    monkeypatch.setattr(trainer, "light_audit_batch", lambda b: b)
    audit = trainer.placebo_audit_split(None, None, list(range(total)), None, split_start_ns=0,
                                        seed=11, batch_size=1, max_batches=limit)
    assert audit["n_batches_total"] == total
    assert audit["n_no_donor"] == audit["n_batches_audited"] == len(seen) == min(total, limit)
    assert seen == sorted(set(seen))
    if len(seen) > 1:
        assert seen[0] == 0 and seen[-1] == total - 1
        assert np.ptp(np.diff(seen)) <= 1


def test_placebo_training_reports_the_protocol_audit_for_train_and_selection(world, tmp_path):
    d, _ = world
    cfg = make_cfg(d, family="B", mode="placebo", epochs=1)                  # placebo: removed later (pilot network)
    rep = trainer.train(cfg, tmp_path / "plc", device="cpu", weights=WEIGHTS, meta={"system": "B-placebo"})
    aud = rep["placebo_audit"]
    assert set(aud) == {"train", "selection"}
    for k in ("train", "selection"):
        a = aud[k]
        for key in ("ks_ret", "miss_diff", "weekday_tv", "hour_tv", "vr_bucket_tv", "coverage", "valid", "checks", "n_items",
                    "n_no_donor", "n_batches_audited"):
            assert key in a, (k, key)
        assert a["n_items"] > 0 and 0.0 <= a["coverage"] <= 1.0
    tj = json.loads((tmp_path / "plc" / "training.json").read_text())
    assert tj["placebo_audit"]["train"]["tolerances"]["ks_ret"] == 0.05
    # non-placebo modes carry no audit
    rep2 = trainer.train(make_cfg(d, family="B", mode="relational", epochs=1), tmp_path / "rel", device="cpu", weights=WEIGHTS)
    assert rep2["placebo_audit"] is None


@pytest.mark.parametrize("family", ["A", "D"])
def test_training_rejects_a_prepared_feature_recipe_mismatch(world, tmp_path, family):
    from rmf.features import FeatureConfig, prepare

    path, store = world
    cfg = make_cfg(path, family=family, epochs=1)
    expected = FeatureConfig.from_config(cfg)
    wrong = copy.deepcopy(cfg)
    wrong["feature"]["vol_estimator"] = "yang_zhang" if expected.vol_estimator == "close" else "close"
    prep = prepare(store, FeatureConfig.from_config(wrong))
    assert prep.n_features == expected.n_features
    assert prep.feature_hash != expected.hash()
    out = tmp_path / family
    with pytest.raises(trainer.TrainingError, match="prepared data.*different feature config"):
        trainer.train(cfg, out, device="cpu", prepared=prep, weights=WEIGHTS)
    assert not (out / "model.rmf").exists()
