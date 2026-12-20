"""The variance ladder wired into the feature pipeline, with role-based data binding (``feature.ladder``, ``feature.ladder_halflife_seconds``, ``panels[].sources``).

The ladder itself (definition, as-of rule, late bars, presence, units) is tested in ``test_ladder.py``; this file tests the
WIRING: config keys and hash neutrality, ``features.prepare(store, cfg, sources=...)``, the query-scalar placement in a
built batch (base, L1, L24, L26, LADDER, L31), the feature hash (role + bar size + data version, never a path),
``truncate_prepared``, the trainer (``panels[].sources`` -> artifact ``scope.requires`` / ``feature_schema``), ``rmf.api``
(``sources=``; a missing optional source -> ``SOURCE_MISSING``), the record writer, ``grid.py --source`` and
``dense_diagnostic.py``.

Synthetic stores (those of ``test_rv_store.py``): a DAILY target store aggregated from one hourly path per instrument and
the HOURLY store (random gaps, a low-coverage day, one bar that becomes available late) as the finer source.  CPU only.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from rmf import artifact as art
from rmf import config as C
from rmf import ladder as LD
from rmf import trainer
from rmf.api import SOURCE_MISSING, ApiError, Query, predict
from rmf.config import ConfigError, iso_to_ns, load_config
from rmf.evaluate import EvaluationError, missing_ladder_sources, write_records
from rmf.features import (S_FUND, S_HAR, S_QUERY, S_RV, FeatureConfig, prepare, prepared_feature_hash, resolve_source_store,
                          source_stores)
from rmf.forecast import WARNING_CODES, ns_column
from rmf.models.loc_signals import FUNDING_U_SCALE_BPS, funding_signals
from rmf.models.net import Net
from rmf.sampler import DataConfig, anchors_for, build_batch
from rmf.synthetic import T0_NS
from rmf.trainer import batch_to_torch
from test_funding_feature import _events_frame
from test_latvora_v2 import DAY, DAY_NS, PANEL, SPLIT, WEIGHTS, _train_cfg
from test_rv_store import DAILY, INTRA, LATE_DAY, _frames, _store
from test_score import load_script

_cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dense_diagnostic as dd  # noqa: E402  (the script hides the GPU from its own process when it is imported ...)

if _cuda_env is None:          # ... which must not leak into the other tests of this session
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _cuda_env

H = 3600.0                                # bar size of the finer source
DEFAULT = LD.LADDER_HALFLIFE_SECONDS      # 900 s, 1 h, 4 h, 1 d, 7 d, 30 d
R = len(DEFAULT)
W = R + 1                                 # ladder columns: rungs + presence
NAMES = list(LD.ladder_column_names(DEFAULT))
ASOF = "2015-11-20T00:00:00+00:00"        # a daily close after validation_end
QS = [Query(0, 1), Query(0, 3), Query(1, 1)]
AAA, BBB, CCC = (f"{n}@{DAY}" for n in ("AAA", "BBB", "CCC"))      # CCC has no hourly stream (unmatched)
D_Q = np.array([0, 0, 1], dtype=np.int64)
H_Q = np.array([1, 3, 1], dtype=np.int64)


# ----------------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("ladder_wiring")
    daily_df, intra_df = _frames()
    daily, intra = _store(daily_df, DAILY, "daily"), _store(intra_df, INTRA, "m60")
    daily.save(root / "daily")
    intra.save(root / "intra")
    intra.save(root / "elsewhere" / "the_same_bars")           # the same data at another path
    _events_frame().to_parquet(root / "funding.parquet", index=False)
    wfile = root / "weights.json"
    wfile.write_text(json.dumps({"weights_version": WEIGHTS.version,
                                 "effective_weights": {f"{p}|{d}|{h}": w for (p, d, h), w in WEIGHTS.table.items()}}),
                     encoding="utf-8")
    return {"root": root, "daily": daily, "intra": intra, "daily_df": daily_df, "intra_df": intra_df,
            "daily_dir": str(root / "daily"), "intra_dir": str(root / "intra"),
            "copy_dir": str(root / "elsewhere" / "the_same_bars"), "funding": str(root / "funding.parquet"),
            "weights": str(wfile)}


@pytest.fixture(scope="module")
def trained(world):
    """One tiny CPU training from disk: a v2 artifact with the ladder on and the hourly store bound by role."""
    cfg = _train_cfg(epochs=1, feature__ladder=True, feature__calendar_har=True, artifact__schema="v2")
    cfg["panels"][0]["path"] = world["daily_dir"]
    cfg["panels"][0]["sources"] = [{"bar_seconds": H, "path": world["intra_dir"]}]
    cfg = C.validate_config(cfg, command="train")
    run = world["root"] / "run"
    rep = trainer.train(cfg, run, device="cpu", weights=WEIGHTS)
    return {"cfg": cfg, "rep": rep, "run": run, "path": run / "model.rmf", "art": art.load_artifact(run / "model.rmf")}


def _fcfg(**kw) -> FeatureConfig:
    f = FeatureConfig.from_config(load_config(overrides=["label.span_slack_seconds=0"]))
    return replace(f, vol_estimator="close", ladder=True, **kw)


def _batch(store, cfg, sources=None, lo_day=150, n_days=20):
    prep = prepare(store, FeatureConfig.from_config(cfg), sources=sources)
    panel = trainer.panel_from_config(cfg["panels"][0], prep)
    dcfg = DataConfig.from_config(cfg)
    lo = T0_NS + lo_day * DAY_NS
    items = anchors_for(prep, panel, lo, lo + n_days * DAY_NS, dcfg)
    return prep, panel, build_batch(prep, items, panel, D_Q, H_Q, dcfg, exit_before_ns=None, with_labels=False)


def _k(ps, asof) -> int:
    return int(np.searchsorted(ps.available, int(asof), side="right")) - 1


def _check_columns(b, prep, panel, name: str, lo: int, hi: int) -> None:
    """Columns ``[lo, hi)`` of ``tgt_q`` / ``ctx_q`` are the stream's ``name`` state at its last visible bar (0 for an
    unobserved bar / an invalid context)."""
    ctx = sorted(panel.context_streams)
    zero = np.zeros(hi - lo, np.float32)
    for i, sid in enumerate(b["target_sid"]):
        ps = prep.streams[sid]
        k = _k(ps, b["asof"][i])
        np.testing.assert_array_equal(b["tgt_q"][i, lo:hi], getattr(ps, name)[k] if ps.obs[k] else zero)
        for j, cs in enumerate(ctx):
            pc = prep.streams[cs]
            kc = _k(pc, b["asof"][i])
            want = getattr(pc, name)[kc] if (b["ctx_valid"][i, j] and pc.obs[kc]) else zero
            np.testing.assert_array_equal(b["ctx_q"][i, j, lo:hi], want)


def _same_mixture(a, b, exact=True) -> None:
    for name in ("weights", "loc", "scale"):
        if exact:
            np.testing.assert_array_equal(getattr(a.forecast, name), getattr(b.forecast, name))
        else:
            np.testing.assert_allclose(getattr(a.forecast, name), getattr(b.forecast, name), rtol=1e-5, atol=1e-9)


# ----------------------------------------------------------------------------------------------------- keys / hashes
def test_off_by_default_and_hash_neutral(world):
    base = load_config(overrides=["label.span_slack_seconds=0"])
    assert base["feature"]["ladder"] is False and base["feature"]["ladder_halflife_seconds"] == list(DEFAULT)
    assert C.HASH_NEUTRAL_DEFAULTS["feature.ladder"] is False
    assert C.HASH_NEUTRAL_DEFAULTS["feature.ladder_halflife_seconds"] == list(DEFAULT)      # defaults.json holds the default
    f0 = FeatureConfig.from_config(base)
    assert f0.n_q == S_QUERY and f0.ladder_width == 0
    assert not ({"ladder", "ladder_halflife_seconds"} & set(f0.to_dict()))
    legacy = {k: v for k, v in base["feature"].items() if k not in ("ladder", "ladder_halflife_seconds")}
    assert FeatureConfig(**legacy).hash() == f0.hash()                       # neutral at the default ...
    assert FeatureConfig.from_config({"feature": legacy}) == f0               # ... and older artifacts still load
    assert FeatureConfig(**f0.to_dict()) == f0
    assert replace(f0, ladder_halflife_seconds=(60.0,)).hash() == f0.hash()   # unused while off
    stripped = copy.deepcopy(base)
    C._del_path(stripped, "feature.ladder")
    C._del_path(stripped, "feature.ladder_halflife_seconds")
    on = load_config({"feature": {"ladder": True}}, overrides=["label.span_slack_seconds=0"])
    assert C.config_hash(base) == C.config_hash(stripped) != C.config_hash(on)
    p0 = prepare(world["daily"], f0)
    assert p0.feature_hash == f0.hash() == prepared_feature_hash(f0) and not p0.ladder and p0.ladder_width == 0
    assert p0.ladder_data_versions == {} and p0.ladder_halflife_seconds == ()
    assert all(ps.ladder_state is None for ps in p0.streams.values())
    assert trainer.ladder_scope_entries(p0, DAY) == {}                        # the artifact scope gains nothing
    # a bound source is not read while the ladder is off: same features, same hash, nothing opened by the run binding
    p1 = prepare(world["daily"], f0, sources={H: world["intra"]})
    assert p1.feature_hash == p0.feature_hash and p1.ladder_data_versions == {} and p1.n_q == p0.n_q
    entry = {"sources": [{"bar_seconds": H, "path": str(world["root"] / "no-such-store")}]}
    assert trainer.panel_sources(entry, f0, None) == {}
    # on: R + 1 query scalars, the keys are serialised, the feature hash moves
    f1 = FeatureConfig.from_config(on)
    assert f1.n_q == S_QUERY + W and f1.to_dict()["ladder"] is True
    assert f1.to_dict()["ladder_halflife_seconds"] == list(DEFAULT) and f1.hash() != f0.hash()
    assert FeatureConfig(**f1.to_dict()) == f1


@pytest.mark.parametrize("bad", ["feature.ladder_halflife_seconds=[]", "feature.ladder_halflife_seconds=[900, 0]",
                                 "feature.ladder_halflife_seconds=[900, 900]", "feature.ladder_halflife_seconds=3600",
                                 "feature.ladder=1"])
def test_schema_rejects_bad_ladder_values(bad):
    with pytest.raises(ConfigError):
        load_config(overrides=[bad])


@pytest.mark.parametrize("bad", ["m15", [{"bar_seconds": 900.0}], [{"bar_seconds": 0, "path": "x"}],
                                 [{"bar_seconds": 900.0, "path": ""}], [{"bar_seconds": 900.0, "path": "x", "role": "y"}],
                                 [{"bar_seconds": 900.0, "path": "a"}, {"bar_seconds": 900, "path": "b"}]])
def test_schema_rejects_bad_panel_sources(bad):
    cfg = _train_cfg(epochs=1)
    cfg["panels"][0]["sources"] = bad
    with pytest.raises(ConfigError, match="sources"):
        C.validate_config(cfg, command="train")


def test_feature_config_and_source_binding_refusals(world):
    f = _fcfg()
    for bad in ((), (3600.0, 3600.0), (0.0,), (-1.0, 5.0)):
        with pytest.raises(ValueError):
            replace(f, ladder_halflife_seconds=bad)
    with pytest.raises(ValueError, match="bool"):
        replace(f, ladder="yes")
    with pytest.raises(ValueError, match="holds no stream of that bar size"):     # the hourly store bound as 15 minutes
        prepare(world["daily"], f, sources={900.0: world["intra"]})
    with pytest.raises(FileNotFoundError, match="source store"):
        source_stores([{"bar_seconds": H, "path": str(world["root"] / "no-such-store")}])
    with pytest.raises(ValueError, match="two sources"):
        source_stores([{"bar_seconds": H, "path": world["intra_dir"]}, {"bar_seconds": 3600, "path": world["copy_dir"]}])
    assert resolve_source_store(world["intra_dir"]) == Path(world["intra_dir"])
    assert source_stores(None) == {} and source_stores({H: None}) == {}
    got = source_stores({"3600": world["intra_dir"]})                             # a directory is opened; the key is a number
    assert list(got) == [H] and got[H].data_version == world["intra"].data_version


def test_feature_hash_ignores_the_source_path_and_follows_its_data_version(world):
    fc = _fcfg()
    e1 = {"sources": [{"bar_seconds": H, "path": world["intra_dir"]}]}
    e2 = {"sources": [{"bar_seconds": H, "path": world["copy_dir"]}]}
    p1 = prepare(world["daily"], fc, sources=trainer.panel_sources(e1, fc, None))
    p2 = prepare(world["daily"], fc, sources=trainer.panel_sources(e2, fc, None))
    v = world["intra"].data_version
    assert p1.ladder_data_versions == p2.ladder_data_versions == {H: v}
    assert p1.feature_hash == p2.feature_hash == prepared_feature_hash(fc, "", "", {H: v})      # same data, another path
    assert p1.feature_hash == prepared_feature_hash(fc, "", "", {"3600": world["intra"]})        # a Store / any numeric key
    for sid in p1.streams:
        np.testing.assert_array_equal(p1.streams[sid].ladder_state, p2.streams[sid].ladder_state)
    # the path is run-level binding: it is in neither the feature config nor its hash (the run's config hash holds it)
    c1, c2 = (_train_cfg(epochs=1, feature__ladder=True) for _ in range(2))
    c1["panels"][0]["sources"], c2["panels"][0]["sources"] = e1["sources"], e2["sources"]
    c1, c2 = C.validate_config(c1, command="train"), C.validate_config(c2, command="train")
    assert FeatureConfig.from_config(c1) == FeatureConfig.from_config(c2)
    assert FeatureConfig.from_config(c1).hash() == FeatureConfig.from_config(c2).hash()
    assert "intra" not in json.dumps(FeatureConfig.from_config(c1).to_dict())
    assert C.config_hash(c1) != C.config_hash(c2)
    # another data version of the source (one fine bar changed): another feature hash, the target's data_version unchanged
    df = world["intra_df"].copy()
    cols = ["open", "high", "low", "close"]
    df.loc[5, cols] = df.loc[5, cols].to_numpy() * 1.01
    i3 = _store(df, INTRA, "m60")
    p3 = prepare(world["daily"], fc, sources={H: i3})
    assert i3.data_version != v and p3.data_version == p1.data_version and p3.feature_hash != p1.feature_hash
    assert p3.feature_hash == prepared_feature_hash(fc, "", "", {H: i3.data_version})
    # no source: its own hash (the config part + "no source"), different from the config hash alone
    pn = prepare(world["daily"], fc)
    assert pn.feature_hash == prepared_feature_hash(fc) == prepared_feature_hash(fc, "", "", {})
    assert len({pn.feature_hash, p1.feature_hash, fc.hash()}) == 3
    assert trainer.ladder_scope_entries(pn, DAY) == {"requires": [], "source_data_versions": {"ladder": {}}}
    assert trainer.ladder_scope_entries(p1, DAY) == {
        "requires": [{"role": "ladder", "bar_seconds": H, "optional": True}],
        "source_data_versions": {"ladder": {"3600": v}}}


# ----------------------------------------------------------------------------------------------------- columns
def test_without_a_source_the_day_week_month_rungs_in_the_batch_equal_l24_bit_for_bit(world):
    cfg = _train_cfg(epochs=1, feature__calendar_har=True, feature__ladder=True)
    cfg0 = _train_cfg(epochs=1, feature__calendar_har=True)
    prep, panel, b = _batch(world["daily"], cfg)
    _, _, b0 = _batch(world["daily"], cfg0)
    lo = S_QUERY + S_HAR
    assert prep.n_q == lo + W == 15 and b["tgt_q"].shape[1] == 15 and b["ctx_q"].shape[2] == 15
    np.testing.assert_array_equal(b["tgt_q"][:, :lo], b0["tgt_q"])                       # earlier scalars untouched
    np.testing.assert_array_equal(b["ctx_q"][:, :, :lo], b0["ctx_q"])
    # default rungs 900 s, 1 h, 4 h, 1 d, 7 d, 30 d of a DAILY stream: the last three are L24's day / week / month
    har_t, lad_t = b["tgt_q"][:, S_QUERY:lo], b["tgt_q"][:, lo:]
    har_c, lad_c = b["ctx_q"][:, :, S_QUERY:lo], b["ctx_q"][:, :, lo:]
    np.testing.assert_array_equal(lad_t[:, 3:6], har_t)
    np.testing.assert_array_equal(lad_c[:, :, 3:6], har_c)
    assert np.abs(har_t).sum() > 0 and np.abs(har_c[b["ctx_valid"]]).sum() > 0
    assert (lad_t[:, :3] == 0).all() and (lad_c[:, :, :3] == 0).all()                    # no stream as fine as the rung
    assert (lad_t[:, R] == 0).all() and (lad_c[:, :, R] == 0).all()                      # presence 0
    for ps in prep.streams.values():
        np.testing.assert_array_equal(ps.ladder_state[:, 3:6], ps.har_state)
        assert ps.ladder_state.dtype == np.float32 and ps.ladder_state.shape == (ps.X.shape[0], W)
    _check_columns(b, prep, panel, "ladder_state", lo, lo + W)
    assert trainer.feature_schema(prep)["query_scalars"][S_QUERY:] == ["har_day", "har_week", "har_month"] + NAMES


def test_with_a_finer_source_columns_presence_flag_and_placement(world):
    cfg = _train_cfg(epochs=1, feature__calendar_har=True, feature__ladder=True)
    cfg0 = _train_cfg(epochs=1, feature__calendar_har=True)
    fc = FeatureConfig.from_config(cfg)
    prep, panel, b = _batch(world["daily"], cfg, sources={H: world["intra"]})
    prep_ns, _, b_ns = _batch(world["daily"], cfg)
    _, _, b0 = _batch(world["daily"], cfg0)
    # every stream's state is the module's ladder of the stream and its bound fine stream
    bound = LD.bind_sources(world["daily"], {H: world["intra"]})
    assert set(bound[AAA]) == {H} and bound[CCC] == {}
    for sid, ps in prep.streams.items():
        want = LD.ladder_state(LD.LadderTarget.from_stream(world["daily"].data(sid), fc), bound[sid], fc)
        np.testing.assert_array_equal(ps.ladder_state, want)
    a, a_ns, c = prep.streams[AAA].ladder_state, prep_ns.streams[AAA].ladder_state, prep.streams[CCC].ladder_state
    obs = prep.streams[AAA].obs
    present = a[:, R] == 1
    assert present[obs].mean() > 0.95 and not present[~obs].any()               # the flag: a finer source feeds bar k
    assert (a[:, 0] == 0).all()                                                  # 900 s: no stream that fine
    assert (np.abs(a[present][:, 1:3]) > 0).mean() > 0.9                         # 1 h / 4 h rungs exist with the source
    assert not np.array_equal(a[present][:, 3:6], a_ns[present][:, 3:6])         # 1 d / 7 d / 30 d now from the fine stream
    np.testing.assert_array_equal(a[~present], a_ns[~present])                   # no current source = the no-source row
    assert (c[:, R] == 0).all()                                                  # unmatched stream: presence 0 ...
    np.testing.assert_array_equal(c, prep_ns.streams[CCC].ladder_state)          # ... and exactly the no-source rows
    # batch: 5 base + 3 L24 + (R + 1) ladder columns of the target's / context's last visible bar
    lo = S_QUERY + S_HAR
    assert b["tgt_q"].shape[1] == lo + W and b["ctx_q"].shape[2] == lo + W
    np.testing.assert_array_equal(b["tgt_q"][:, :lo], b0["tgt_q"])
    np.testing.assert_array_equal(b["ctx_q"][:, :, :lo], b0["ctx_q"])
    _check_columns(b, prep, panel, "ladder_state", lo, lo + W)
    assert (b["ctx_q"][~b["ctx_valid"]] == 0).all()
    assert b["tgt_q"][:, lo + R].max() == 1 and not np.array_equal(b["tgt_q"], b_ns["tgt_q"])
    assert ("fresh_z" in b) is ("fresh_z" in b0)                                 # fresh pairs exist in the pilot network only
    for key in ("tgt_x", "ctx_x", "pair_z", "tgt_mask", "ctx_mask", "tgt_scale_state") + (("fresh_z",) if "fresh_z" in b0 else ()):
        np.testing.assert_array_equal(b[key], b0[key])                            # nothing else changes


def test_ladder_with_l26_and_funding_keeps_the_funding_columns_last(world):
    """base, L24, L26, LADDER, L31: ``feature.rv_store`` keeps working beside the ladder and ``net.loc_funding`` still
    reads the last four columns."""
    both = dict(feature__calendar_har=True, feature__rv_store=world["intra_dir"], feature__funding_table=world["funding"])
    cfg = _train_cfg(epochs=1, feature__ladder=True, net__loc_mode="structured", net__loc_funding=True, **both)
    cfg0 = _train_cfg(epochs=1, net__loc_mode="structured", net__loc_funding=True, **both)
    prep, panel, b = _batch(world["daily"], cfg, sources={H: world["intra"]}, lo_day=200, n_days=60)
    prep0, _, b0 = _batch(world["daily"], cfg0, lo_day=200, n_days=60)
    n0 = S_QUERY + S_HAR + S_RV
    assert prep0.n_q == n0 + S_FUND == 16 and prep.n_q == n0 + W + S_FUND == 23 == b["tgt_q"].shape[1] == b["ctx_q"].shape[2]
    np.testing.assert_array_equal(b["tgt_q"][:, :n0], b0["tgt_q"][:, :n0])                # base, L24, L26 untouched
    np.testing.assert_array_equal(b["tgt_q"][:, -S_FUND:], b0["tgt_q"][:, -S_FUND:])      # the funding columns moved right
    np.testing.assert_array_equal(b["ctx_q"][:, :, -S_FUND:], b0["ctx_q"][:, :, -S_FUND:])
    _check_columns(b, prep, panel, "rv_state", S_QUERY + S_HAR, n0)
    _check_columns(b, prep, panel, "ladder_state", n0, n0 + W)
    _check_columns(b, prep, panel, "funding_state", n0 + W, n0 + W + S_FUND)
    for sid, ps in prep.streams.items():                                                  # L26 itself is unchanged
        np.testing.assert_array_equal(ps.rv_state, prep0.streams[sid].rv_state)
    assert trainer.feature_schema(prep)["query_scalars"] == (
        list(trainer.QUERY_NAMES_BASE) + list(trainer.QUERY_NAMES_HAR) + list(trainer.QUERY_NAMES_RV) + NAMES
        + list(trainer.QUERY_NAMES_FUNDING))
    # both data versions are in the hash
    fc = FeatureConfig.from_config(cfg)
    assert prep.feature_hash == prepared_feature_hash(fc, prep.rv_data_version, prep.funding_data_version,
                                                      {H: world["intra"].data_version})
    assert prep.rv_data_version == world["intra"].data_version and prep.funding_data_version
    # net.loc_funding: the same signals as without the ladder, and the network of that width runs
    tb, tb0 = batch_to_torch(b, torch.device("cpu")), batch_to_torch(b0, torch.device("cpu"))
    u = funding_signals(tb)
    assert torch.equal(u, funding_signals(tb0)) and float(u.abs().sum()) > 0
    q = b["tgt_q"]
    np.testing.assert_allclose(u.numpy(), q[:, -4:-1] / FUNDING_U_SCALE_BPS * q[:, -1:], rtol=1e-6)
    ncfg = trainer.net_config_from(cfg["net"], prep.meta, n_features=prep.n_features, n_q=prep.n_q,
                                   funding_state=prep.funding_state)
    torch.manual_seed(0)
    net = Net(ncfg, lookback=int(cfg["data"]["lookback"])).eval()
    with torch.no_grad():
        net.loc_funding.fund_weight[0, -1] = 0.05
        out = net(tb)
        net.loc_funding.fund_weight.zero_()
        out_z = net(tb)
    assert all(bool(torch.isfinite(out[k]).all()) for k in ("logits", "mu", "sigma", "scale_mult"))
    shift = ((torch.softmax(out["logits"], -1) * out["mu"]).sum(-1) - (torch.softmax(out_z["logits"], -1) * out_z["mu"]).sum(-1))
    sel = u[:, 0].abs() > 0.05
    assert int(sel.sum()) >= 5 and (torch.sign(shift[sel, 0]) == torch.sign(u[sel, 0])).all()   # reads the funding rate


# ----------------------------------------------------------------------------------------------------- as-of / truncation
def test_fine_bars_after_the_asof_do_not_change_the_rows_or_the_batch(world):
    cfg = _train_cfg(epochs=1, feature__ladder=True)
    fc = FeatureConfig.from_config(cfg)
    k = LATE_DAY                # AAA's hourly bar closing AT this daily close becomes available 30 minutes later
    avail_k = int(world["daily"].data(AAA).available[k])
    rng = np.random.default_rng(3)

    def perturb(df):
        df = df.copy()
        later = df["available_at"].to_numpy() > avail_k
        f = np.exp(0.05 * rng.standard_normal(int(later.sum())))
        for col in ("open", "high", "low", "close"):
            df.loc[later, col] = df.loc[later, col].to_numpy() * f
        return df

    late = world["intra_df"]
    late = late[(late["instrument_id"] == "AAA") & (late["bar_close"] == int(world["daily"].data(AAA).close_time[k]))]
    assert len(late) == 1 and int(late["available_at"].iloc[0]) > avail_k        # closes inside bar k, known only later
    d2, i2 = _store(perturb(world["daily_df"]), DAILY, "daily"), _store(perturb(world["intra_df"]), INTRA, "m60")
    p = prepare(world["daily"], fc, sources={H: world["intra"]})
    p2 = prepare(d2, fc, sources={H: i2})
    assert i2.data_version != world["intra"].data_version and p2.feature_hash != p.feature_hash
    for sid, ps in p.streams.items():
        n = int(np.searchsorted(ps.available, avail_k, side="right"))
        np.testing.assert_array_equal(p2.streams[sid].ladder_state[:n], ps.ladder_state[:n])
        assert n < ps.ladder_state.shape[0]
    assert not np.array_equal(p2.streams[AAA].ladder_state, p.streams[AAA].ladder_state)      # later rows do move
    # every batch array of the anchors up to the as-of is bit-equal
    panel = trainer.panel_from_config(cfg["panels"][0], p)
    dcfg = DataConfig.from_config(cfg)
    items = anchors_for(p, panel, avail_k - 25 * DAY_NS, avail_k + 1, dcfg)
    assert items and max(i[2] for i in items) == avail_k
    b = build_batch(p, items, panel, D_Q, H_Q, dcfg, exit_before_ns=None, with_labels=False)
    b2 = build_batch(p2, items, panel, D_Q, H_Q, dcfg, exit_before_ns=None, with_labels=False)
    n_arr = 0
    for key, val in b.items():
        if isinstance(val, np.ndarray):
            np.testing.assert_array_equal(val, b2[key], err_msg=key)
            n_arr += 1
    assert n_arr >= 10 and b["tgt_q"][:, S_QUERY + R].max() == 1                # ladder rows with a current fine source
    # the source cut at the as-of (what a store DIRECTORY gives at inference) = the whole source read as-of
    cut = trainer.load_store_cut(world["intra_dir"], avail_k + 1)
    p3 = prepare(world["daily"], fc, sources={H: cut})
    assert cut.data_version != world["intra"].data_version
    for sid, ps in p.streams.items():
        n = int(np.searchsorted(ps.available, avail_k, side="right"))
        np.testing.assert_array_equal(p3.streams[sid].ladder_state[:n], ps.ladder_state[:n])


def test_truncate_prepared_copies_the_ladder_prefix(world):
    fc = _fcfg(calendar_har=True)
    p = prepare(world["daily"], fc, sources={H: world["intra"]})
    cut = int(world["daily"].data(AAA).available[LATE_DAY]) + 1
    tp = trainer.truncate_prepared(p, cut)
    assert tp.ladder and tp.ladder_halflife_seconds == p.ladder_halflife_seconds == DEFAULT
    assert tp.ladder_data_versions == p.ladder_data_versions == {H: world["intra"].data_version}
    assert tp.ladder_data_versions is not p.ladder_data_versions
    assert tp.n_q == p.n_q == S_QUERY + S_HAR + W and tp.feature_hash == p.feature_hash
    for sid, ps in tp.streams.items():
        n = ps.X.shape[0]
        assert n == LATE_DAY + 1 < p.streams[sid].X.shape[0]
        np.testing.assert_array_equal(ps.ladder_state, p.streams[sid].ladder_state[:n])
        assert not np.shares_memory(ps.ladder_state, p.streams[sid].ladder_state)
    assert trainer.feature_schema(tp) == trainer.feature_schema(p)
    off = trainer.truncate_prepared(prepare(world["daily"], replace(fc, ladder=False)), cut)
    assert not off.ladder and off.ladder_data_versions == {} and all(ps.ladder_state is None for ps in off.streams.values())


# ----------------------------------------------------------------------------------------------------- variable length
@pytest.mark.parametrize("hls", [[86400], [3600, 86400, 604800], [300, 900, 3600, 14400, 43200, 86400, 604800, 2592000]])
def test_any_number_of_rungs(world, hls):
    cfg = _train_cfg(epochs=1, mode="self", feature__ladder=True, feature__ladder_halflife_seconds=hls)
    fc = FeatureConfig.from_config(cfg)
    n = len(hls)
    assert fc.ladder_halflife_seconds == tuple(float(x) for x in hls) and fc.n_q == S_QUERY + n + 1
    assert fc.to_dict()["ladder_halflife_seconds"] == [float(x) for x in hls] and FeatureConfig(**fc.to_dict()) == fc
    prep, panel, b = _batch(world["daily"], cfg, sources={H: world["intra"]})
    assert prep.n_q == S_QUERY + n + 1 == b["tgt_q"].shape[1] and prep.ladder_halflife_seconds == fc.ladder_halflife_seconds
    names = list(LD.ladder_column_names(hls))
    assert len(names) == n + 1 and trainer.feature_schema(prep)["query_scalars"] == list(trainer.QUERY_NAMES_BASE) + names
    bound = LD.bind_sources(world["daily"], {H: world["intra"]})
    for sid, ps in prep.streams.items():
        assert ps.ladder_state.shape == (ps.X.shape[0], n + 1)
        np.testing.assert_array_equal(
            ps.ladder_state, LD.ladder_state(LD.LadderTarget.from_stream(world["daily"].data(sid), fc), bound[sid], fc, hls))
    _check_columns(b, prep, panel, "ladder_state", S_QUERY, S_QUERY + n + 1)
    a = prep.streams[AAA].ladder_state
    for j, t in enumerate(hls):                                  # a rung exists iff some stream is at least that fine
        assert bool(np.abs(a[:, j]).sum() > 0) == (t >= H)
    assert trainer.ladder_scope_entries(prep, DAY)["requires"] == LD.ladder_requirements(DAY, [H], hls)
    assert prep.feature_hash == prepared_feature_hash(fc, "", "", {H: world["intra"].data_version})
    ncfg = trainer.net_config_from(cfg["net"], prep.meta, n_features=prep.n_features, n_q=prep.n_q)
    torch.manual_seed(0)
    with torch.no_grad():
        out = Net(ncfg, lookback=int(cfg["data"]["lookback"])).eval()(batch_to_torch(b, torch.device("cpu")))
    assert out["mu"].shape[0] == b["tgt_q"].shape[0]
    assert all(bool(torch.isfinite(out[k]).all()) for k in ("logits", "mu", "sigma", "scale_mult"))


def test_one_rung_without_a_source_trains_and_predicts(world, tmp_path):
    """The own-stream ladder (no source bound) with a non-default rung list: nothing is required at inference."""
    cfg = _train_cfg(epochs=1, feature__ladder=True, feature__ladder_halflife_seconds=[604800])
    rep = trainer.train(cfg, tmp_path / "r", device="cpu", weights=WEIGHTS, store=world["daily"])
    assert np.isfinite(rep["selection"]["raw_score"])
    a = art.load_artifact(tmp_path / "r" / "model.rmf")
    assert not a.is_v2 and a.configs["net"]["n_q"] == S_QUERY + 2
    assert a.configs["feature"]["ladder_halflife_seconds"] == [604800.0]
    assert a.scope["requires"] == [] and a.scope["source_data_versions"] == {"ladder": {}}
    fcfg = FeatureConfig(**a.configs["feature"])
    assert a.scope["versions"]["feature"] == prepared_feature_hash(fcfg)
    preds = predict(tmp_path / "r" / "model.rmf", world["daily"], [AAA, CCC], None, asof=ASOF, queries=QS, device="cpu")
    assert all(p.status == "OK" and SOURCE_MISSING not in p.warnings for p in preds)
    # a source the artifact was not trained with is not opened (the numbers do not change) ...
    again = predict(tmp_path / "r" / "model.rmf", world["daily"], [AAA, CCC], None, asof=ASOF, queries=QS, device="cpu",
                    sources={H: world["intra"]})
    for p, q in zip(preds, again):
        _same_mixture(p, q)
    # ... and prepared data that binds one anyway is refused (its rows hold states the model never saw)
    with pytest.raises(ApiError, match="not trained with"):
        predict(tmp_path / "r" / "model.rmf", None, [AAA], None, asof=ASOF, queries=QS, device="cpu",
                prepared=prepare(world["daily"], fcfg, sources={H: world["intra"]}))
    with pytest.raises(EvaluationError, match="not trained with"):
        missing_ladder_sources(prepare(world["daily"], fcfg, sources={H: world["intra"]}), fcfg, {}, DAY)


# ----------------------------------------------------------------------------------------------------- end to end
def test_training_with_a_source_writes_requires_and_the_ladder_column_names(world, trained):
    a, rep = trained["art"], trained["rep"]
    assert np.isfinite(rep["selection"]["raw_score"]) and a.is_v2
    assert a.scope["requires"] == [{"role": "ladder", "bar_seconds": H, "optional": True}]
    qs = a.feature_schema["query_scalars"]
    assert qs == list(trainer.QUERY_NAMES_BASE) + list(trainer.QUERY_NAMES_HAR) + NAMES
    assert a.configs["net"]["n_q"] == len(qs) == S_QUERY + S_HAR + W
    assert a.configs["feature"]["ladder"] is True and a.configs["feature"]["ladder_halflife_seconds"] == list(DEFAULT)
    assert "intra" not in json.dumps(a.configs["feature"]) and "sources" not in a.configs["panel"]      # no path
    # the source was loaded cut at validation_end, like the panel's own store; its version is recorded and hashed
    src = trainer.load_store_cut(world["intra_dir"], iso_to_ns(SPLIT["validation_end"]))
    fcfg = FeatureConfig(**a.configs["feature"])
    assert a.scope["source_data_versions"] == {"ladder": {"3600": src.data_version}}
    assert a.scope["versions"]["feature"] == prepared_feature_hash(fcfg, "", "", {H: src.data_version})
    assert src.data_version != world["intra"].data_version
    assert rep["config"]["panels"][0]["sources"] == [{"bar_seconds": H, "path": world["intra_dir"]}]


def test_predict_with_the_source_equals_the_evaluation_records(world, trained, tmp_path):
    out = tmp_path / "rec.parquet"
    rep = write_records([trained["path"]], world["daily_dir"], None, start="2015-11-16T00:00:00+00:00",
                        end="2015-11-22T00:00:00+00:00", dh=None, out_parquet=out, system="D2-rel", variant="s11", seed=11,
                        fold="T", panel=PANEL, device="cpu", sources={H: world["intra_dir"]})
    cut = trainer.load_store_cut(world["intra_dir"], iso_to_ns("2015-11-22T00:00:00+00:00"))
    assert rep["ladder_sources"] == {"bound": {"3600": cut.data_version}, "missing": []}
    tab = pq.read_table(out)
    asof, tgt = ns_column(tab, "asof"), np.array(tab.column("target_stream").to_pylist(), dtype=object)
    d, h = tab.column("d").to_numpy(), tab.column("h").to_numpy()
    n = 0
    for t in np.unique(asof)[:5]:
        rows = np.flatnonzero(asof == t)
        sids = sorted(set(tgt[rows].tolist()))
        # a store directory (loaded cut at the as-of) and the in-memory store (read as-of) give the same forecast
        preds = predict(trained["path"], world["daily_dir"], sids, None, asof=int(t), queries=QS, device="cpu",
                        sources={H: world["intra_dir"]})
        mem = predict(trained["path"], world["daily"], sids, None, asof=int(t), queries=QS, device="cpu",
                      sources={H: world["intra"], 900.0: str(tmp_path / "not-required-never-opened")})
        for p, m in zip(preds, mem):
            f = p.forecast
            i = rows[(tgt[rows] == f.target_stream) & (d[rows] == f.d) & (h[rows] == f.h)]
            assert len(i) == 1 and p.status == tab.column("status")[int(i[0])].as_py() == "OK"
            assert SOURCE_MISSING not in p.warnings and SOURCE_MISSING not in m.warnings
            for name in ("weights", "loc", "scale"):
                np.testing.assert_allclose(getattr(f, name), tab.column(name)[int(i[0])].as_py(), rtol=1e-5, atol=1e-9)
            _same_mixture(p, m, exact=False)
            assert f.model_id == tab.column("model_id")[int(i[0])].as_py() == trained["art"].model_id
            assert f.forecast_id == tab.column("forecast_id")[int(i[0])].as_py()
            n += 1
    assert n >= 12


def test_a_missing_optional_source_is_ok_with_source_missing_and_gives_the_no_source_rows(world, trained, tmp_path):
    fcfg = FeatureConfig(**trained["art"].configs["feature"])
    sids = [AAA, BBB, CCC]
    with_src = predict(trained["path"], world["daily_dir"], sids, None, asof=ASOF, queries=QS, device="cpu",
                       sources={H: world["intra_dir"]})
    miss = predict(trained["path"], world["daily_dir"], sids, None, asof=ASOF, queries=QS, device="cpu")
    assert len(miss) == 9 and all(p.status == "OK" and p.numbers is not None for p in miss)
    assert all(SOURCE_MISSING in p.warnings and SOURCE_MISSING in p.to_dict()["warnings"] for p in miss)
    assert SOURCE_MISSING not in WARNING_CODES and all(SOURCE_MISSING not in p.forecast.warnings for p in miss)
    assert all(p.status == "OK" and SOURCE_MISSING not in p.warnings for p in with_src)
    # the numbers are those of the no-source state: features prepared without any source (own-stream rungs, presence 0)
    prep_ns = prepare(world["daily"], fcfg)
    assert all((ps.ladder_state[:, R] == 0).all() for ps in prep_ns.streams.values())
    ns = predict(trained["path"], None, sids, None, asof=ASOF, queries=QS, device="cpu", prepared=prep_ns)
    for a, b in zip(miss, ns):
        _same_mixture(a, b)
        assert a.numbers == b.numbers and SOURCE_MISSING in b.warnings
    assert not np.allclose(with_src[0].forecast.scale, miss[0].forecast.scale, rtol=1e-7)      # the source does matter
    # the record writer refuses a ladder artifact whose source is not bound ...
    kw = dict(start="2015-11-19T00:00:00+00:00", end="2015-11-21T00:00:00+00:00", dh=None, system="D2-rel", variant="s11",
              seed=11, fold="T", panel=PANEL, device="cpu")
    with pytest.raises(EvaluationError, match="not bound"):
        write_records([trained["path"]], world["daily_dir"], None, out_parquet=tmp_path / "refused.parquet", **kw)
    assert not (tmp_path / "refused.parquet").exists()
    # ... unless asked for the no-source rows, which are exactly what the API served above
    out = tmp_path / "nosrc.parquet"
    rep = write_records([trained["path"]], world["daily_dir"], None, out_parquet=out, allow_missing_sources=True, **kw)
    assert rep["ladder_sources"] == {"bound": {}, "missing": [H]}
    tab = pq.read_table(out)
    asof, tgt = ns_column(tab, "asof"), np.array(tab.column("target_stream").to_pylist(), dtype=object)
    d, h = tab.column("d").to_numpy(), tab.column("h").to_numpy()
    n = 0
    for p in miss:
        f = p.forecast
        i = np.flatnonzero((asof == iso_to_ns(ASOF)) & (tgt == f.target_stream) & (d == f.d) & (h == f.h))
        assert len(i) == 1
        for name in ("weights", "loc", "scale"):
            np.testing.assert_allclose(getattr(f, name), tab.column(name)[int(i[0])].as_py(), rtol=1e-5, atol=1e-9)
        n += 1
    assert n == 9
    # a prepared object of another feature config is still refused
    with pytest.raises(ApiError, match="feature config"):
        predict(trained["path"], None, sids, None, asof=ASOF, queries=QS, device="cpu",
                prepared=prepare(world["daily"], replace(fcfg, ladder=False)))
    assert iso_to_ns(SPLIT["validation_end"]) < iso_to_ns(ASOF)


# ----------------------------------------------------------------------------------------------------- scripts
def test_dense_diagnostic_binds_the_sources_recorded_in_the_runs_config(world, trained, tmp_path, capsys):
    out = tmp_path / "dense.json"
    rc = dd.main(["--runs", str(trained["run"]), "--labels", "ladder", "--checkpoint", "best", "--check-trainer",
                  "--out", str(out), "--batch", "64", "--weights", world["weights"], "--threads", "1"])
    text = capsys.readouterr().out
    assert rc == 0, text
    res = json.loads(out.read_text(encoding="utf-8"))
    chk = res["runs"][0]["checkpoints"]["best"]["trainer_check"]            # the trainer's own score on its own anchors
    assert chk["ok"] and chk["abs_diff"] <= 1e-6 and chk["recorded"] == trained["rep"]["selection"]["raw_score"]
    # the tool's preparation is the trainer's: the source cut at validation_end, same feature hash as the artifact
    ctx = dd.Context(dd.load_run_spec(str(trained["run"]), "ladder"))
    src = trainer.load_store_cut(world["intra_dir"], iso_to_ns(SPLIT["validation_end"]))
    assert ctx.prep.ladder_data_versions == {H: src.data_version}
    assert ctx.prep.feature_hash == trained["art"].scope["versions"]["feature"]
    assert max(float(ps.ladder_state[:, R].max()) for ps in ctx.prep.streams.values()) == 1.0


def test_grid_source_option_fills_panels_sources(world, tmp_path):
    grid = load_script("grid")
    src = grid.parse_sources([f"{H:g}={world['intra_dir']}"], DAY)
    assert src == {H: world["intra_dir"]} and grid.parse_sources([]) == {} and grid.parse_sources(None) == {}
    f = SimpleNamespace(train_start=iso_to_ns(SPLIT["train_start"]), selection_start=iso_to_ns(SPLIT["validation_start"]),
                        selection_end=iso_to_ns(SPLIT["validation_end"]))
    kw = dict(store_dir=world["daily_dir"], panel_name=PANEL, bar_seconds=DAY, universe=None, f=f,
              overrides={"label.span_slack_seconds": 0.0}, device="cpu", seed=11, family="D", mode="self")
    cfg = grid.build_config(**kw, extra_sets=["feature.ladder=true"], sources=src)
    assert cfg["panels"][0]["sources"] == [{"bar_seconds": H, "path": world["intra_dir"]}] and cfg["feature"]["ladder"]
    plain = grid.build_config(**kw, extra_sets=["feature.ladder=true"])
    assert "sources" not in plain["panels"][0]                                # no --source: the cell config is unchanged
    assert C.config_hash(plain) != C.config_hash(cfg)
    assert FeatureConfig.from_config(plain).hash() == FeatureConfig.from_config(cfg).hash()
    # what the trainer binds from that entry
    got = trainer.panel_sources(cfg["panels"][0], FeatureConfig.from_config(cfg), iso_to_ns(SPLIT["validation_end"]))
    assert list(got) == [H] and max(int(got[H].data(s).available[-1]) for s in got[H].streams) < iso_to_ns(
        SPLIT["validation_end"])
    for bad in (["3600"], ["=x"], [f"0={world['intra_dir']}"], [f"abc={world['intra_dir']}"],
                [f"3600={tmp_path / 'no-such-store'}"], [f"3600={world['intra_dir']}", f"3600.0={world['copy_dir']}"]):
        with pytest.raises(grid.GridRefusal):
            grid.parse_sources(bad, DAY)
    with pytest.raises(grid.GridRefusal, match="finer"):                      # a source must be finer than the panel
        grid.parse_sources([f"{DAY:g}={world['daily_dir']}"], DAY)
    with pytest.raises(grid.GridRefusal, match="feature.ladder"):             # --source without the ladder: refused early
        grid.run_grid(store_dir=world["daily_dir"], panel_name=PANEL, bar_seconds=DAY, universe=None, folds={},
                      fold_names=[], out_dir=tmp_path / "o", results_dir=tmp_path / "r", device="cpu", sources=src)
    assert not (tmp_path / "o").exists() and not (tmp_path / "r").exists()
