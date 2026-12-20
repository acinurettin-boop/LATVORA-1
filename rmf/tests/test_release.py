"""Release packaging of ``rmf`` (CHANGELOG.md 1.0.0): one version source, where the version is
recorded, dependency ranges = the tested versions, device extras, package data, the bundled smoke data and the smoke
test, the release check (slow: it builds and installs the wheel)."""
from __future__ import annotations

import ast
import fnmatch
import json
import os
import re
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest

import rmf
from rmf import smoke as S
from rmf import version as V

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent                                            # .../rmf (pyproject.toml)
SRC = PROJECT / "src"
REPO = PROJECT.parent
PKG = Path(rmf.__file__).resolve().parent
PP = tomllib.loads((PROJECT / "pyproject.toml").read_text(encoding="utf-8"))
TESTED = {"numpy": "2.5.4", "pandas": "3.1.0", "pyarrow": "26.0.0", "scipy": "1.18.1", "torch": "2.9.1",
          "optuna": "5.0.0", "pytest": "9.2.0"}


def _spec(req: str) -> tuple[str, str, str]:
    m = re.fullmatch(r"([A-Za-z0-9_.-]+)>=([0-9.]+),<([0-9.]+)", req.replace(" ", ""))
    assert m, f"{req!r} is not 'name>=lower,<upper'"
    return m.group(1), m.group(2), m.group(3)


# ---------------------------------------------------------------------------------------------------------------- version
def test_the_version_has_one_source_read_statically_by_the_build():
    tree = ast.parse((PKG / "_version.py").read_text(encoding="utf-8"))
    assigned = [n.value.value for n in tree.body if isinstance(n, ast.Assign)]
    assert assigned == [rmf.__version__] == ["1.42.2"]
    assert V.SEMVER.match(rmf.__version__) and V.version_info() == (1, 42, 2) and V.release_tag() == "latvora-v1.42.2"
    assert "version" not in PP["project"] and PP["project"]["dynamic"] == ["version"]
    assert PP["tool"]["setuptools"]["dynamic"]["version"] == {"attr": "rmf._version.__version__"}
    for bad in ("1.0", "01.0.0", "1.0.0rc1", "v1.0.0"):
        with pytest.raises(ValueError):
            V.version_info(bad)


def test_release_info_names_the_version_and_the_schema_identities():
    info = V.release_info()
    assert info["version"] == rmf.__version__ and info["tag"] == "latvora-v" + rmf.__version__
    assert info["artifact_schemas"] == ["rmf-artifact/v1", "rmf-artifact/v2"] and info["core_version"] == "latvora-core/1"
    assert "adapter" not in info
    assert info["variants"] == ["SELF", "REL"] and json.loads(json.dumps(info)) == info


# ---------------------------------------------------------------------------------------------------------- dependencies
def test_dependency_ranges_start_at_the_tested_versions_and_stop_before_the_next_major():
    core ={_spec(r)[0]: _spec(r)[1:] for r in PP["project"]["dependencies"]}
    assert set(core) == {"numpy", "pandas", "pyarrow", "scipy"}
    extras = PP["project"]["optional-dependencies"]
    flat = {**core, **{_spec(r)[0]: _spec(r)[1:] for v in extras.values() for r in v}}
    for name, (lo, hi) in flat.items():
        assert lo == TESTED[name], f"{name}: lower bound {lo} != tested {TESTED[name]}"
        assert hi == f"{int(lo.split('.')[0]) + 1}", f"{name}: upper bound {hi} is not the next major of {lo}"
        installed = metadata.version(name).split("+")[0]           # torch 2.9.1+rocm7.2.1 -> 2.9.1
        assert installed == TESTED[name], f"{name}: the environment has {installed}, the bound says {TESTED[name]}"
    assert PP["project"]["requires-python"] == ">=3.12" and sys.version_info[:2] == (3, 12)


def test_torch_is_an_extra_per_device_and_the_earlier_extras_still_exist():
    extras = PP["project"]["optional-dependencies"]
    torch_req = ["torch>=2.9.1,<3"]
    for name in ("cpu", "cuda", "rocm", "torch"):
        assert extras[name] == torch_req
    assert extras["hpo"] == extras["all"] == torch_req + ["optuna>=5.0.0,<6"] and extras["test"] == ["pytest>=9.2.0,<10"]
    assert not any(r.startswith(("torch", "optuna")) for r in PP["project"]["dependencies"])
    assert PP["build-system"]["requires"] == ["setuptools>=77.0.0"]          # PEP 639 license metadata
    assert PP["project"]["name"] == "latvora" and PP["project"]["license"] == "PolyForm-Noncommercial-1.0.0"
    assert PP["project"]["license-files"] == ["LICENSE"] and (PROJECT / "LICENSE").is_file()


def test_package_data_covers_every_data_file_and_no_py_typed_is_claimed():
    pats = PP["tool"]["setuptools"]["package-data"]["rmf"]
    files = sorted(p.relative_to(PKG).as_posix() for p in (PKG / "_data").iterdir())
    assert files and all(any(fnmatch.fnmatch(f, pat) for pat in pats) for f in files), (files, pats)
    assert {"_data/smoke_bars_3600.npz", "_data/smoke_bars_86400.npz"} <= set(files)
    # decision: not typed enough to claim PEP 561 (about 58 % of the public functions fully annotated, the facade not;
    # never checked by a type checker) -- a py.typed file would make a consumer's type checker trust that
    assert not list(PKG.rglob("py.typed")) and not any("py.typed" in p for p in pats)


# ------------------------------------------------------------------------------------------------------- bundled data
def test_the_bundled_smoke_data_is_the_documented_generator_output_and_tiny():
    total = 0
    for bar in S.BAR_SIZES:
        shipped, again = S.read_smoke_arrays(bar), S.smoke_arrays(bar)
        assert shipped.keys() == again.keys()
        for k in again:
            assert shipped[k].dtype == again[k].dtype and np.array_equal(shipped[k], again[k]), (bar, k)
        total += S.data_path(bar).stat().st_size
        bars, inst = S.load_smoke_bars(bar)
        assert len(bars) == 8 * S.N_BARS[bar] and len(inst["instruments"]) == 8
        assert sorted({r["calendar_id"] for r in inst["instruments"]}) == ["SYNA", "SYNB"]
        assert (bars["high"] >= bars[["open", "close"]].max(axis=1)).all()
        assert (bars["low"] <= bars[["open", "close"]].min(axis=1)).all() and (bars["volume"] > 0).all()
        assert (bars["available_at"] == bars["bar_close"]).all()
    assert total < 200 * 1024                                       # 129 kB at 1.0.0


def test_write_smoke_data_never_overwrites(tmp_path):
    (tmp_path / "x").write_text("", encoding="utf-8")
    with pytest.raises(FileExistsError):
        S.write_smoke_data(tmp_path)
    paths = S.write_smoke_data(tmp_path / "new")
    assert sorted(Path(p).name for p in paths) == sorted(S.DATA_FILES.values())


# ------------------------------------------------------------------------------------------------------ output contract
def _ok_row(**kw):
    row = {"status": "OK", "target_stream": "X", "d": 1, "h": 1, "expected_return_bps": 1.0, "median_return_bps": 0.5,
           "return_std_bps": 10.0, "p_up": 0.52, "p_down": 0.48, "interval": {"lower_bps": -10.0, "upper_bps": 11.0},
           "distribution": {"weights": [0.5, 0.5], "loc": [-0.001, 0.001], "scale": [0.001, 0.002]}}
    row.update(kw)
    return row


def test_check_rows_enforces_the_output_contract():
    assert S.check_rows([_ok_row()]) == {"OK": 1}
    q = S.row_quantiles_bps(_ok_row())
    assert len(q) == len(S.QUANTILE_LEVELS) and all(b >= a for a, b in zip(q, q[1:]))
    bad = [_ok_row(p_down=0.5), _ok_row(expected_return_bps=float("nan")), _ok_row(return_std_bps=0.0),
           _ok_row(interval={"lower_bps": 5.0, "upper_bps": 6.0}), {"status": "MAYBE"},
           {"status": "INSUFFICIENT_HISTORY", "p_up": 0.5}, {"status": "STALE_DATA", "distribution": {}}]
    for row in bad:
        with pytest.raises(S.SmokeFailure):
            S.check_rows([row])
    assert S.check_rows([{"status": "INSUFFICIENT_HISTORY", **{k: None for k in S.NUMBER_KEYS}}]) == {
        "INSUFFICIENT_HISTORY": 1}


# ---------------------------------------------------------------------------------------------------------- smoke test
@pytest.fixture(scope="module")
def daily_smoke(tmp_path_factory):
    work = tmp_path_factory.mktemp("smoke") / "w"
    lines: list[str] = []
    rep = S.run_smoke(work, bars=[86400.0], emit=lines.append)
    return {"work": work, "rep": rep, "lines": lines}


def test_run_smoke_passes_every_check_and_records_the_package_version(daily_smoke):
    import torch

    from rmf.artifact import load_artifact

    rep, work = daily_smoke["rep"], daily_smoke["work"]
    assert rep["passed"] and rep["rmf_version"] == rmf.__version__ and len(rep["checks"]) == 10
    assert all(c["passed"] for c in rep["checks"]) and sum(ln.startswith("PASS") for ln in daily_smoke["lines"]) == 10
    m = rep["members"][0]
    assert m["self"]["n_params"] == 2640 and m["rel"]["n_params"] == 2640 + 20 * 3          # 2 markets + UNKNOWN
    assert m["self"]["package_version"] == rmf.__version__
    run = work / "bar_86400"
    assert load_artifact(run / "self" / "model.rmf").scope["versions"]["code"] == rmf.__version__
    for ck in ("self/last.pt", "self/best.pt", "rel/rel/best.pt"):
        assert torch.load(run / ck, weights_only=True)["package_version"] == rmf.__version__, ck
    assert json.loads(json.dumps(rep)) == rep


def test_the_smoke_command_exit_codes(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"}

    def call(*a):
        return subprocess.run([sys.executable, "-m", "rmf.smoke", *a], capture_output=True, text=True, env=env,
                              cwd=str(tmp_path), timeout=900)

    assert call("--bars", "60").returncode == 2
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "f").write_text("", encoding="utf-8")
    assert call("--work-dir", str(tmp_path / "busy")).returncode == 2
    r = call("--bars", "86400", "--quick", "--work-dir", str(tmp_path / "w"), "--json", str(tmp_path / "r.json"))
    assert r.returncode == 0, r.stdout + r.stderr
    rep = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert rep["passed"] and len(rep["checks"]) == 7 and r.stdout.strip().splitlines()[-1].startswith("PASS  rmf.smoke")


# ------------------------------------------------------------------------------------------------------------ CHANGELOG
def test_the_changelog_has_the_entry_of_this_version():
    text = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    heads = re.findall(r"^## \[?(\d+\.\d+\.\d+)\]?", text, re.M)
    assert heads and heads[0] == rmf.__version__
    for word in ("Breaking changes", "Install"):
        assert word in text


# ------------------------------------------------------------------------------------------------------- resource table
def test_resource_table_cases_parse():
    sys.path.insert(0, str(PROJECT / "scripts"))
    try:
        import resource_table as RT
    finally:
        sys.path.pop(0)
    assert RT.parse_case("core") == ("core", None) and RT.parse_case("1m:width") == ("1m", "width")
    assert RT.parse_case("10m:balanced") == ("10m", "balanced") and RT.parse_case("1m") == ("1m", None)
    for bad in ("core:width", "1m:deep"):
        with pytest.raises(ValueError):
            RT.parse_case(bad)
    assert RT.parse_spec("REL/core+rel") == {"case": "REL/core+rel", "variant": "REL", "size": "core", "policy": None,
                                             "rel_size": "default"}
    assert RT.parse_spec("SELF/10m:balanced")["policy"] == "balanced" and RT.parse_spec("1m:width")["variant"] == "SELF"
    for bad in ("SELF/core+rel", "ALL/core", "REL/1m:deep"):
        with pytest.raises(ValueError):
            RT.parse_spec(bad)
    assert {RT.parse_spec(c)["variant"] for c in RT.DEFAULT_CASES} == {"SELF", "REL"}
    rows = RT.table_rows([{"case": "core", "bench_size": {"failed": True}, "infer": {}},
                          {"case": "REL/10m:width", "skipped": "free commit memory 9.0 GB < 15 GB"}], [1, 100])
    assert rows[0][:2] == ["core", "FAILED"] and rows[1][:3] == ["REL/10m:width", "NOT RUN",
                                                                 "free commit memory 9.0 GB < 15 GB"]


# ------------------------------------------------------------------------------------------------------- release check


