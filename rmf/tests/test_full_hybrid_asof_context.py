"""Public Full Hybrid forecasts ignore context streams with no bar at the cutoff."""
from __future__ import annotations

from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch

from rmf import api, artifact, evaluate, profiles, trainer
from rmf.config import iso_to_ns
from rmf.features import FeatureConfig, prepare
from rmf.ids import MetaTable, split_stream_id, stream_id
from rmf.sampler import DataConfig, PanelSpec, anchors, build_batch, data_config_dict
from rmf.state import FeatureState
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars


DAY, HOUR = 86400., 3600.
DAY_NS = 86400 * 10**9


@pytest.fixture(scope="module")
def context_forecast(tmp_path_factory):
    bars, metadata = make_synthetic_bars("null", 6, 115, DAY, 17)
    meta = MetaTable.from_dict(metadata)
    target, *peers, late_sid = metadata["truth"]["sids"]
    late_id, _ = split_stream_id(late_sid)
    other = bars["instrument_id"] != late_id
    asof = int(bars.loc[other, "available_at"].sort_values().unique()[99])
    late = bars.loc[~other & (bars["available_at"] > asof)]
    visible = bars.loc[~other & (bars["available_at"] <= asof)].tail(2)
    assert len(late) > 0 and int(late["available_at"].min()) > asof

    def store_of(extra):
        return Store.build(pd.concat([bars.loc[other], extra], ignore_index=True), meta, name="asof-context")

    stores = {
        "base": store_of(late.iloc[:0]),
        "same_future": store_of(late),
        "other_future": store_of(late.assign(bar_seconds=HOUR)),
        "other_visible": store_of(visible.assign(bar_seconds=HOUR)),
        "two_future": store_of(pd.concat([late, late.assign(instrument_id="ZZZ-LATE")])),
    }
    split = {"train_start": "2015-01-01T00:00:00Z", "train_end": "2015-02-01T00:00:00Z",
             "validation_start": "2015-02-01T00:00:00Z", "validation_end": "2015-03-01T00:00:00Z"}
    cfg = profiles.profile_config(
        "REL", DAY, panels=[{"name": "asof-context", "path": "in-memory", "bar_seconds": DAY}],
        split=split,
        extra={**profiles.preset_overrides("full-hybrid", "REL", DAY), "artifact.schema": "v2"},
    )
    fcfg, dcfg = FeatureConfig.from_config(cfg), DataConfig.from_config(cfg)
    prep = prepare(stores["base"], fcfg)
    ncfg = trainer.net_config_from(cfg["net"], prep.meta, prep.n_features, prep.n_q)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        net = trainer.build_net(ncfg, dcfg, cfg, "cpu")
        with torch.no_grad():
            net.hybrid_shape.weight.normal_(std=.04)
    scope = artifact.make_scope(target_bar_seconds=DAY, history_bars=dcfg.lookback, dh=dcfg.eval_dh,
                                context_contract=trainer.context_contract(PanelSpec("p", [target], peers, DAY), prep),
                                train_span=[iso_to_ns(split[key]) for key in ("train_start", "train_end")],
                                selection_span=[iso_to_ns(split[key]) for key in ("validation_start", "validation_end")],
                                available_from=None,
                                seen_economic_ids=meta.instruments, data_version=prep.data_version)
    v2, v2_scope = trainer.artifact_v2_fields(cfg, ncfg, dcfg, prep)
    path = tmp_path_factory.mktemp("asof-context") / "rel.rmf"
    artifact.save_artifact(path, kind=artifact.KIND_NET, tensors=net.state_dict(),
                           configs={"net": ncfg.to_dict(), "data": data_config_dict(dcfg), "feature": fcfg.to_dict(),
                                    "label": asdict(trainer.LabelConfig.from_config(cfg)),
                                    "panel": trainer.panel_to_dict(PanelSpec("p", [target], [*peers, late_sid], DAY))},
                           scope={**scope, **v2_scope}, calibration={"method": "none"}, schema="v2", v2=v2)
    member = api.load_members(path, "cpu")

    def forecast(store_name, context, path_name):
        store = stores[store_name]
        if path_name == "prepared":
            inputs = {"store": None, "prepared": prepare(store, fcfg)}
        elif path_name == "warm":
            inputs = {"store": None, "state": FeatureState.from_store(store, fcfg, tail_bars=160)}
        else:
            inputs = {"store": store}
        return api.predict(member, **inputs, targets=[target], context=context, asof=asof, issued_at=asof,
                           queries=[api.Query(1, h) for h in (1, 5, 21)], device="cpu", stable_cpu=True)

    return SimpleNamespace(forecast=forecast, peers=peers, target=target, asof=asof, artifact=path, stores=stores,
                           fcfg=fcfg, dcfg=dcfg, late={"same_future": late_sid, "other_future": stream_id(late_id, HOUR)})


def distributions(rows):
    assert [row.status for row in rows] == ["OK"] * 3
    return [(row.forecast.weights, row.forecast.loc, row.forecast.scale, row.forecast.n_context_pooled) for row in rows]


@pytest.mark.parametrize("store_name", ["same_future", "other_future"])
@pytest.mark.parametrize("with_visible_peers", [True, False])
def test_unavailable_explicit_context_leaves_prediction_unchanged(context_forecast, store_name, with_visible_peers):
    f = context_forecast
    present = f.peers if with_visible_peers else []
    reference = f.forecast("base", present, "cold")
    expected = distributions(reference)
    expected_keys = [row.forecast.forecast_key for row in reference]
    assert all(expected_keys)
    assert all((row[-1] > 0) == with_visible_peers for row in expected)
    for path in ("cold", "warm", "prepared"):
        actual = f.forecast(store_name, [*present, f.late[store_name]], path)
        assert distributions(actual) == expected
        assert [row.forecast.forecast_key for row in actual] == ([None] * 3 if path == "prepared" else expected_keys)


def test_unrequested_future_context_and_visible_resolution_refusal(context_forecast):
    f = context_forecast
    expected = distributions(f.forecast("base", f.peers, "cold"))
    for path in ("cold", "warm", "prepared"):
        assert distributions(f.forecast("other_future", f.peers, path)) == expected
        rows = f.forecast("other_visible", [*f.peers, f.late["other_future"]], path)
        assert [row.status for row in rows] == ["UNSUPPORTED_SCOPE"] * 3


def cutoff_batch(f, store_name, context, *, need=None, cap=0):
    end = f.asof + 1
    prep = trainer.truncate_prepared(prepare(f.stores[store_name], f.fcfg), end)
    panel = PanelSpec("p", [f.target], context, DAY)
    items = anchors(prep, panel, f.asof, end, mode="target_close")
    assert len(items) == 1
    return build_batch(prep, items, panel, [1], [1], replace(f.dcfg, context_max=cap),
                       exit_before_ns=end, with_labels=False, need=need)


@pytest.mark.parametrize("need", [None, frozenset({"ctx_q", "ctx_scale_state", "ctx_dt", "xs_stat", "xs_n"})])
def test_native_batch_preserves_a_zero_history_peer_column(context_forecast, need):
    f = context_forecast
    plain = cutoff_batch(f, "base", f.peers, need=need)
    expanded = cutoff_batch(f, "same_future", [*f.peers, f.late["same_future"]], need=need)
    for key in ("ctx_valid", "ctx_x", "ctx_mask", "ctx_q", "ctx_scale_state", "ctx_dt", "ctx_bar", "ctx_cat",
                "pair_z", "pair_obs", "fresh_z", "fresh_n", "fresh_sq"):
        expected = plain.get(key)
        if expected is not None:
            assert expanded[key].shape[1] == len(f.peers) + 1
            np.testing.assert_array_equal(expanded[key][:, :-1], expected)
            assert not np.any(expanded[key][:, -1])
    for key in ("xs_n", "xs_stat"):
        np.testing.assert_array_equal(expanded[key], plain[key])
    with pytest.raises(ValueError, match="not in the prepared data"):
        cutoff_batch(f, "base", ["UNKNOWN@86400.0"], need=need)


def test_native_context_cap_preserves_an_empty_slot(context_forecast):
    f = context_forecast
    got = cutoff_batch(f, "two_future", [f.late["same_future"], "ZZZ-LATE@86400.0"], cap=1)
    assert got["ctx_valid"].tolist() == [[False]] and got["ctx_cols"].tolist() == [[-1]]
    for key in ("ctx_x", "ctx_mask", "ctx_q", "ctx_scale_state", "ctx_dt", "pair_z", "pair_obs", "xs_n", "xs_stat"):
        assert not np.any(got[key])


def test_record_writer_prepared_matches_its_physical_cutoff(context_forecast, tmp_path):
    f = context_forecast
    reports = {}
    tables = {}
    store_dir = f.stores["base"].save(tmp_path / "store")
    for name, disk, prepared in (("base", store_dir, None), ("same_future", None, prepare(f.stores["same_future"], f.fcfg))):
        path = tmp_path / f"{name}.parquet"
        reports[name] = evaluate.write_records(
            [f.artifact], disk, None, start=f.asof - 8 * DAY_NS, end=f.asof + 1, dh=[(1, 1)], out_parquet=path,
            system="fixture", variant="rel", seed=11, fold="fixture", panel="p", device="cpu", stride=1, prepared=prepared,
        )
        tables[name] = pq.read_table(path)
    assert reports["same_future"]["n_rows"] == reports["base"]["n_rows"] > 0
    assert tables["same_future"].drop(["data_version"]).equals(tables["base"].drop(["data_version"]))
