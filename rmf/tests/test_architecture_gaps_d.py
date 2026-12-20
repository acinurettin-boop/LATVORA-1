"""Section D gaps: CLI commands, the promoted precondition, the forward manifest, signed bars, wired modules."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from conftest import meta_for, mk_bars
from rmf import api, cli
from rmf.config import iso_to_ns, load_config
from rmf.forecast import Forecast
from rmf.ledger import IssueRejected, Ledger, LedgerError, SettleRejected, SignedStore, sign_store
from rmf.store import Store

REF = iso_to_ns("2026-11-16T17:00:00Z")
H = 3_600_000_000_000


def _fc(fid, model="m-1"):
    return Forecast(forecast_id=fid, model_id=model, data_version="dv", label_version="lv", scope_version="sv",
                    calibration_version="cv", target_stream="SYNTH@3600.0", asof=REF, issued_at=REF,
                    last_target_event_time=REF, reference_price=100., reference_time=REF, currency="USD",
                    return_start="close of bar k", d=0, h=1, horizon_nominal_seconds=3600., clock="target_bars",
                    status="OK", weights=[1.], loc=[0.], scale=[0.01])


def test_forward_manifest_refuses_retrospective_and_unfrozen_models(tmp_path):
    man = {"id": "fwd-1", "start": REF - H, "end": REF + H, "model_ids": ["m-1"]}
    with Ledger(tmp_path / "l.sqlite", clock=lambda: REF, forward_manifest=man) as led:
        with pytest.raises(IssueRejected, match="retrospective_under_forward_manifest"):
            led.issue(_fc("a"), issued_mode="retrospective")
        with pytest.raises(IssueRejected, match="not frozen"):
            led.issue(_fc("b", model="m-2"), issued_mode="live")
        led.issue(_fc("c"), issued_mode="live")
    with Ledger(tmp_path / "l2.sqlite", clock=lambda: REF) as led:     # no manifest: unchanged
        led.issue(_fc("a"), issued_mode="retrospective")
    with pytest.raises(LedgerError):
        Ledger(tmp_path / "l3.sqlite", forward_manifest={"id": "x", "start": REF, "end": REF})


def test_signed_store_is_verified_with_the_ledgers_key(tmp_path):
    store = Store.build(mk_bars([100., 101., 102.], REF + H * np.arange(3), bar_seconds=3600, iid="SYNTH"),
                        meta_for("SYNTH"), name="s")
    key = b"provider-key"
    good, forged = SignedStore(store, sign_store(store, key)), SignedStore(store, sign_store(store, b"attacker"))
    with Ledger(tmp_path / "l.sqlite", clock=lambda: REF + 10 * H, bar_signing_key=key) as led:
        with pytest.raises(SettleRejected, match="bar_signature_invalid"):
            led._evidence(forged)                           # a self-chosen key no longer verifies
        assert led._evidence(good) is not None
    with Ledger(tmp_path / "l2.sqlite", clock=lambda: REF + 10 * H) as led:
        with pytest.raises(SettleRejected, match="bar_signing_key"):
            led._evidence(good)
    from rmf.ledger import sign_bars, verify_bars
    bars = [{"stream": "S@3600.0", "close_time": REF, "close": 100.}, {"stream": "S@3600.0", "close_time": REF + H, "close": 101.}]
    assert verify_bars(bars[::-1], sign_bars(bars, key), key) and not verify_bars(bars, sign_bars(bars, key), b"x")


def test_require_promoted_refuses_a_non_champion(tmp_path):
    from rmf.registry import Registry
    members = [SimpleNamespace(art=SimpleNamespace(model_id="abc"))]
    with pytest.raises(api.ApiError, match="needs registry"):
        api._require_promoted(None, members)
    with pytest.raises(api.ArtifactNotPromoted, match="ARTIFACT_NOT_PROMOTED"):
        api._require_promoted(Registry(tmp_path / "reg"), members)
    # a champion of ANOTHER slot is refused too (per-slot check, file re-hashed)
    class OtherSlot(Registry):
        def __init__(self):
            pass

        def entry(self, mid):
            return {"variant": "SELF", "slot": "3600"}

        def current(self, variant, slot, *, verify=False):
            return {"id": "other"}
    reg = OtherSlot()
    with pytest.raises(api.ArtifactNotPromoted):
        api._require_promoted(reg, members)


def test_cli_validate_config_and_registry_commands(tmp_path, capsys):
    assert cli.main(["validate-config", "--command", "register"]) == 0
    assert cli.main(["validate-config", "--command", "train"]) == 2            # train needs panels / split / device
    assert cli.main(["champions", "--registry", str(tmp_path / "reg")]) == 0
    assert json.loads(capsys.readouterr().out.split("valid\n")[-1]) == {}


def test_config_v3_document_reads_as_its_v1_config(tmp_path):
    from rmf import config_v3
    from rmf.config import config_hash
    base = load_config()
    doc = config_v3.migrate_v1_to_v3(base)
    p = tmp_path / "v3.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    assert config_hash(load_config(p)) == config_hash(base)


def test_daily_width_serving_numbers():
    from rmf.forecast_extras import _daily_width_numbers
    f = SimpleNamespace(d=1, h=5, asof=REF, target_stream="X@86400.0")
    p = SimpleNamespace(forecast=f, numbers={"interval": {"lower_bps": -100., "upper_bps": 120.}})
    n = 400
    day = 86_400_000_000_000
    issue = REF - day * (np.arange(n)[::-1] + 10)
    rng = np.random.default_rng(0)
    out = rng.normal(0, .02, n)
    hist = {"outcome": out, "lower80": np.full(n, -.0128), "upper80": np.full(n, .0128),
            "issue_ns": issue, "label_available_ns": issue + 6 * day}
    dw = _daily_width_numbers(p, hist)
    assert dw["scale"] >= 1. and dw["support_days"] > 0 and dw["upper_bps"] >= 120. and dw["lower_bps"] <= -100.
    for bad in (SimpleNamespace(d=0, h=5, asof=REF, target_stream="X@86400.0"),
                SimpleNamespace(d=1, h=5, asof=REF, target_stream="X@3600.0")):      # intraday: not validated
        assert _daily_width_numbers(SimpleNamespace(forecast=bad, numbers=p.numbers), hist) is None
    p90 = SimpleNamespace(forecast=f, numbers={"interval": {"confidence": .9, "lower_bps": -100., "upper_bps": 120.}})
    assert _daily_width_numbers(p90, hist) is None


