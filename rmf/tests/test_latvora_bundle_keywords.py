"""The facade ``latvora.predict_bundle`` accepts and forwards every keyword of ``bundle.predict_bundle``.

Earlier, the facade dropped ``sources`` and ``scope_mode``: a ladder member served through it could not bind
its finer stores (rows ``OK`` with ``SOURCE_MISSING``), and a range-scope request was impossible.  The command line
``rmf/scripts/latvora.py predict-bundle`` had no ``--source`` either.
"""
from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

from rmf import bundle as B
from rmf import latvora as L

FACADE_ONLY = {"include_distribution", "include_learned_direction", "ledger"}       # the facade's own output options


def test_the_facade_takes_every_keyword_of_the_core():
    core = {n for n, p in inspect.signature(B.predict_bundle).parameters.items() if p.kind == p.KEYWORD_ONLY}
    facade = {n for n, p in inspect.signature(L.predict_bundle).parameters.items() if p.kind == p.KEYWORD_ONLY}
    assert core <= facade, sorted(core - facade)
    assert facade - core <= FACADE_ONLY


def test_sources_and_scope_mode_reach_the_core(monkeypatch):
    seen = {}

    def fake(bundle, data, targets, **kw):
        seen.update(kw)
        return []

    monkeypatch.setattr(B, "predict_bundle", fake)
    fine = object()
    out = L.predict_bundle("b.json", {3600.0: object()}, ["X"], asof="2020-01-01T00:00:00Z", horizon_seconds=[3600.0],
                           device="cpu", sources={900.0: fine}, scope_mode="range", registry="models",
                           require_promoted=True)
    assert seen["registry"] == "models" and seen["require_promoted"] is True
    assert out["n"] == 0
    assert seen["sources"] == {900.0: fine} and seen["scope_mode"] == "range"
    L.predict_bundle("b.json", {3600.0: object()}, ["X"], asof="2020-01-01T00:00:00Z", horizon_seconds=[3600.0],
                     device="cpu")
    assert seen["sources"] is None and seen["scope_mode"] is None
    assert seen["registry"] is None and seen["require_promoted"] is False


def test_the_command_line_binds_bundle_sources(monkeypatch):
    spec = importlib.util.spec_from_file_location("latvora_cli", Path(__file__).resolve().parents[1] / "scripts" / "latvora.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    seen = {}

    def fake(bundle, data, targets, **kw):
        seen.update(kw, data=data)
        return {"n": 0}

    monkeypatch.setattr(cli.L, "predict_bundle", fake)
    a = cli.build_parser().parse_args(["predict-bundle", "--bundle", "b.json", "--data", "3600=h", "--targets", "X",
                                       "--asof", "2020-01-01T00:00:00+00:00", "--horizon-seconds", "3600",
                                       "--source", "900=m15", "--source", "300=m5", "--device", "cpu"])
    cli.run(a)
    assert seen["sources"] == {900.0: "m15", 300.0: "m5"} and seen["data"] == {3600.0: "h"}
    cli.run(cli.build_parser().parse_args(["predict-bundle", "--bundle", "b.json", "--data", "3600=h", "--targets", "X",
                                           "--asof", "2020-01-01T00:00:00+00:00", "--horizon-seconds", "3600",
                                           "--device", "cpu"]))
    assert seen["sources"] is None
