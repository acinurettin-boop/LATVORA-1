"""DirectML GPU inference with explicit host-side float64 distribution calculations."""
from __future__ import annotations

import os
import warnings
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rmf import api, artifact, evaluate, profiles, trainer
from rmf.config import iso_to_ns
from rmf.features import FeatureConfig, prepare
from rmf.ids import MetaTable, split_stream_id
from rmf.sampler import DataConfig, PanelSpec, data_config_dict
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars


@pytest.mark.parametrize("stable_cpu", [False, True])
def test_cpu_member_prediction_preserves_original_float64_postprocessing(stable_cpu):
    out = {
        "logits": torch.tensor([[[-37., .2, .7], [7., .01, -23.]]]),
        "mu": torch.tensor([[[.41, -.1, .7], [.53, .2, -.17]]]),
        "sigma": torch.tensor([[[.2, .3, .4], [.6, .7, .8]]]),
        "scale_mult": torch.tensor([[.9, 1.1]]),
        "diag": {"n_pooled": torch.tensor([4]), "n_attended": torch.tensor([0]), "selection_method": "xs_market"},
    }

    class FixedNet(torch.nn.Module):
        def forward(self, _):
            return out

    member = SimpleNamespace(kind=artifact.KIND_NET, net=FixedNet())
    batch = {key: np.zeros(1, dtype=np.float32) for key in trainer.TORCH_BATCH_KEYS}
    wanted = np.array([1, 0])
    actual = evaluate._member_predict(member, batch, torch.device("cpu"), None, None, wanted,
                                      stable_cpu=stable_cpu)
    expected = [torch.log_softmax(out["logits"].double(), dim=-1), out["mu"].double(),
                out["sigma"].double(), out["scale_mult"].double()]
    if stable_cpu:
        expected = [value.float().double() for value in expected]
    for got, want in zip(actual[:4], expected):
        np.testing.assert_array_equal(got, want[:, wanted].numpy())
        assert got.dtype == np.float64
    assert actual[4]["n_pooled"].tolist() == [4]
    assert actual[4]["selection_method"] == "xs_market"


def _synthetic_rel_artifact(path):
    bar = 86_400.
    bars, metadata = make_synthetic_bars("null", 6, 115, bar, 17)
    target, *peers, future = metadata["truth"]["sids"]
    not_future = bars["instrument_id"] != split_stream_id(future)[0]
    asof = int(bars.loc[not_future, "available_at"].sort_values().unique()[99])
    meta = MetaTable.from_dict(metadata)
    base = Store.build(bars.loc[not_future], meta, name="directml-inference")
    visible_or_future = not_future | (bars["available_at"] > asof)
    extended = Store.build(bars.loc[visible_or_future], meta, name="directml-inference")
    assert future not in base.streams and extended.data(future).available.min() > asof
    split = {"train_start": "2015-01-01T00:00:00Z", "train_end": "2015-02-01T00:00:00Z",
             "validation_start": "2015-02-01T00:00:00Z", "validation_end": "2015-03-01T00:00:00Z"}
    cfg = profiles.profile_config(
        "REL", bar, panels=[{"name": "directml-inference", "path": "in-memory", "bar_seconds": bar}],
        split=split, extra={**profiles.preset_overrides("full-hybrid", "REL", bar), "artifact.schema": "v2"},
    )
    fcfg, dcfg = FeatureConfig.from_config(cfg), DataConfig.from_config(cfg)
    base_prepared = prepare(base, fcfg)
    panel = PanelSpec("directml-inference", [target], peers, bar)
    ncfg = trainer.net_config_from(cfg["net"], base_prepared.meta, base_prepared.n_features, base_prepared.n_q)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        net = trainer.build_net(ncfg, dcfg, cfg, "cpu")
        with torch.no_grad():
            net.hybrid_shape.weight.normal_(std=.04)
    scope = artifact.make_scope(
        target_bar_seconds=bar, history_bars=dcfg.lookback, dh=dcfg.eval_dh,
        context_contract=trainer.context_contract(panel, base_prepared),
        train_span=[iso_to_ns(split[k]) for k in ("train_start", "train_end")],
        selection_span=[iso_to_ns(split[k]) for k in ("validation_start", "validation_end")],
        available_from=None, seen_economic_ids=meta.instruments, data_version=base_prepared.data_version,
    )
    v2, v2_scope = trainer.artifact_v2_fields(cfg, ncfg, dcfg, base_prepared)
    artifact.save_artifact(
        path, kind=artifact.KIND_NET, tensors=net.state_dict(),
        configs={"net": ncfg.to_dict(), "data": data_config_dict(dcfg), "feature": fcfg.to_dict(),
                 "label": asdict(trainer.LabelConfig.from_config(cfg)), "panel": trainer.panel_to_dict(panel)},
        scope={**scope, **v2_scope}, calibration={"method": "none"}, schema="v2", v2=v2,
    )
    return base, base_prepared, prepare(extended, fcfg), target, peers, future, asof


@pytest.mark.skipif(os.environ.get("RMF_DML_GPU_TESTS") != "1",
                    reason="run opt-in GPU tests in an isolated DirectML process")
def test_public_full_hybrid_directml_keeps_forward_on_gpu(tmp_path, monkeypatch, record_property):
    path = tmp_path / "rel.rmf"
    base, base_prepared, future_prepared, target, peers, future, asof = _synthetic_rel_artifact(path)
    fields = ("logits", "mu", "sigma", "scale_mult")
    forwards, logit_inputs, head_inputs = [], [], []
    original_log_softmax = torch.log_softmax

    def capture_log_softmax(value, *args, **kwargs):
        # The tailguard and crash heads normalize their component logits
        # inside each forward, before the final host-side normalization.
        (head_inputs if value.device.type == "privateuseone" else logit_inputs).append(value)
        return original_log_softmax(value, *args, **kwargs)

    monkeypatch.setattr(torch, "log_softmax", capture_log_softmax)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings("error", message=r"(?i).*fall(?:ing)?\s+back.*cpu.*")
        dev = api.resolve_device("directml")
        assert dev.type == "privateuseone"
        member = api.load_members(path, dev)

        def capture_forward(model, args, out):
            assert {p.device for p in model.parameters()} == {dev}
            assert {t.device for t in args[0].values() if torch.is_tensor(t)} == {dev}
            assert all(out[k].device == dev and out[k].dtype == torch.float32 for k in fields)
            forwards.append({key: out[key] for key in fields})

        with member[0].net.register_forward_hook(capture_forward):
            req = {"targets": [target], "asof": asof, "issued_at": asof,
                   "queries": [api.Query(1, 1, threshold_bps=10)], "device": "directml"}
            cold, = api.predict(member, base, context=peers, **req)
            prepared, = api.predict(member, None, context=[*peers, future], prepared=future_prepared, **req)

        records = evaluate.write_records(
            [path], None, None, start=asof, end=asof + 1, dh=[(1, 1)],
            out_parquet=tmp_path / "records.parquet", system="REL", variant="full-hybrid", seed=17,
            fold="synthetic", panel="directml-inference", device="directml", prepared=base_prepared,
        )

    assert not caught, [str(w.message) for w in caught]
    assert len(forwards) == 2 and len(logit_inputs) == 3
    assert len(head_inputs) == 6
    assert all(value.device == dev and value.dtype == torch.float32 for value in head_inputs)
    assert all(value.device.type == "cpu" and value.dtype == torch.float64 for value in logit_inputs)
    for raw, host in zip(forwards, logit_inputs[:2], strict=True):
        torch.testing.assert_close(host, raw["logits"].cpu().double(), rtol=0, atol=0)
    # The same weights and requests must produce the same distribution as CPU.
    monkeypatch.setattr(torch, "log_softmax", original_log_softmax)
    reference = api.load_members(path, torch.device("cpu"))
    cpu = []
    with reference[0].net.register_forward_hook(lambda _net, _args, out: cpu.append(out)):
        api.predict(reference, base, context=peers, **{**req, "device": "cpu"})
    assert len(cpu) == 1
    for key in fields:
        torch.testing.assert_close(forwards[0][key].cpu(), cpu[0][key], rtol=1e-5, atol=2e-6)
    assert cold.status == prepared.status == "OK"
    assert cold.forecast.distribution_dict() == prepared.forecast.distribution_dict()
    assert cold.numbers == prepared.numbers
    assert cold.forecast.n_context_pooled == prepared.forecast.n_context_pooled == 4
    assert records["n_rows"] == 1
    assert records["device_report"]["device"] == str(dev)
    assert records["distribution_postprocess"] == {"device": "cpu", "dtype": "float64"}
    record_property("network_device", str(dev))
    record_property("adapter", records["device_report"]["name"])
    record_property("torch_version", str(torch.__version__))
    record_property("api_forwards", len(forwards))
    record_property("python_warnings", len(caught))
    record_property("distribution_postprocess", "cpu float64")
