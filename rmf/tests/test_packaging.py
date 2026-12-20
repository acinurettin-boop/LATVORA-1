"""Packaging (contract F4): ``defaults.json`` and the evaluation weight tables resolve through package
resources when the source tree is not there; a source checkout keeps its paths; ``torch`` / ``optuna`` are declared extras.
Nothing is installed: the installed layout is simulated by copying the package directory (code + ``_data``) elsewhere."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import rmf
from rmf import config as C
from rmf import trainer
from rmf.artifact import file_sha256

RMF_DIR = Path(rmf.__file__).resolve().parent                   # .../rmf/src/rmf
PROJECT = RMF_DIR.parents[1]                                    # .../rmf   (pyproject.toml, configs/)
REPO = RMF_DIR.parents[2]                                       # .../the repository root (configs/protocol_weights*.json)
WEIGHT_TABLES = ("protocol_weights.json", "protocol_weights_m15.json")


def test_package_data_copies_equal_the_source_tree_files():
    pkg = C.package_data_path(C.DEFAULTS_FILE)
    assert pkg == RMF_DIR / "_data" / "defaults.json" and pkg.is_file()
    hint = "the package-data copy differs from the source-tree file: copy the source file over rmf/src/rmf/_data/"
    assert pkg.read_bytes() == (PROJECT / "configs" / "defaults.json").read_bytes(), hint + "defaults.json"
    for name in WEIGHT_TABLES:
        assert C.package_data_path(name).read_bytes() == (REPO / "configs" / name).read_bytes(), hint + name
    # plus the bundled synthetic smoke bars (rmf.smoke; generated, checked against their generator in test_release.py)
    # and the public-API snapshot (rmf.public_api; checked against the code in test_public_api_contract.py)
    from rmf.smoke import DATA_FILES

    assert sorted(p.name for p in (RMF_DIR / "_data").iterdir()) == sorted((C.DEFAULTS_FILE,) + WEIGHT_TABLES
                                                                          + tuple(DATA_FILES.values())
                                                                          + ("public_api.json",))


def test_source_checkout_keeps_its_paths():
    assert C.DEFAULTS_PATH == C.SOURCE_DEFAULTS_PATH == PROJECT / "configs" / "defaults.json"
    assert trainer.DEFAULT_WEIGHTS_PATH == REPO / "configs" / "protocol_weights.json"
    assert trainer.weights_table_path("protocol_weights_m15.json") == REPO / "configs" / "protocol_weights_m15.json"


def test_resolver_falls_back_to_the_package_data(tmp_path):
    missing = tmp_path / "configs" / "defaults.json"            # the source-tree path of an installed copy: not there
    assert C.resolve_data_file("defaults.json", (missing,)) == C.package_data_path("defaults.json")
    assert C.resolve_data_file("defaults.json") == C.package_data_path("defaults.json")
    present = tmp_path / "mine.json"
    present.write_text("{}", encoding="utf-8")
    assert C.resolve_data_file("defaults.json", (missing, present)) == present    # first EXISTING candidate wins
    # nothing anywhere: the first candidate is returned, so the caller's error names the path people expect
    assert C.resolve_data_file("no_such_table.json", (missing,)) == missing
    # the package copies are complete, valid inputs
    cfg = C.load_config(defaults_path=C.package_data_path("defaults.json"), overrides=["label.span_slack_seconds=0"])
    assert C.config_hash(cfg) == C.config_hash(C.load_config(overrides=["label.span_slack_seconds=0"]))
    w_pkg = trainer.load_weights(C.resolve_data_file("protocol_weights.json", (tmp_path / "configs" / "protocol_weights.json",)))
    w_src = trainer.load_weights(None)
    assert w_pkg.version == w_src.version == "protocol_weights_v1" and w_pkg.table == w_src.table
    assert trainer.weights_sha256(w_pkg) == trainer.weights_sha256(w_src) == file_sha256(REPO / "configs" / "protocol_weights.json")
    with pytest.raises(trainer.TrainingError, match="not found"):
        trainer.load_weights(C.resolve_data_file("no_such_table.json", (missing,)))


def test_an_installed_copy_finds_its_defaults_and_weight_tables(tmp_path):
    """The layout of an installed wheel: ``site/rmf/*.py`` + ``site/rmf/_data/*.json`` and no ``configs`` directory next to
    it.  A fresh interpreter (no torch import: config.py is standard library only) resolves everything inside the package."""
    site = tmp_path / "site"
    shutil.copytree(RMF_DIR, site / "rmf", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    assert not (tmp_path / "configs").exists() and not (site / "configs").exists()
    code = (
        "import json, sys\n"
        "from rmf import config as C\n"
        "cfg = C.load_config(overrides=['label.span_slack_seconds=0'])\n"
        "w = json.loads(C.resolve_data_file('protocol_weights.json', (C.SOURCE_DEFAULTS_PATH.parent / 'protocol_weights.json',))"
        ".read_text(encoding='utf-8'))\n"
        "print(json.dumps({'defaults': str(C.DEFAULTS_PATH), 'source_exists': C.SOURCE_DEFAULTS_PATH.exists(),\n"
        "                  'hash': C.config_hash(cfg), 'lookback': cfg['data']['lookback'],\n"
        "                  'weights_version': w['weights_version'], 'torch': 'torch' in sys.modules}))\n"
    )
    r = subprocess.run([sys.executable, "-S", "-c", "import sys; sys.path.insert(0, sys.argv[1]); exec(sys.argv[2])",
                        str(site), code], capture_output=True, text=True, cwd=str(tmp_path), timeout=120)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert Path(out["defaults"]) == site / "rmf" / "_data" / "defaults.json" and out["source_exists"] is False
    assert out["hash"] == C.config_hash(C.load_config(overrides=["label.span_slack_seconds=0"])) and out["lookback"] == 64
    assert out["weights_version"] == "protocol_weights_v1" and out["torch"] is False


def test_pyproject_declares_the_package_data_and_the_optional_dependencies():
    pp = tomllib.loads((PROJECT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pp["project"]["optional-dependencies"]

    def names(reqs):                                            # "torch>=2.9.1,<3" -> "torch" (ranges: test_release.py)
        return {re.split(r"[<>=!~;\[ ]", r, maxsplit=1)[0] for r in reqs}

    assert names(extras["torch"]) == {"torch"} and names(extras["hpo"]) == {"torch", "optuna"}
    assert names(extras["test"]) == {"pytest"}
    for device in ("cpu", "cuda", "rocm"):                      # torch selected by device (CHANGELOG.md "Install")
        assert names(extras[device]) == {"torch"}
    assert not any(d.startswith(("torch", "optuna")) for d in pp["project"]["dependencies"])   # extras, not hard requirements
    assert pp["tool"]["setuptools"]["package-data"]["rmf"] == ["_data/*.json", "_data/*.npz", "integration/*.md"]
    # one version source (rmf/_version.py), read by the build and exposed as rmf.__version__
    assert "version" not in pp["project"] and pp["tool"]["setuptools"]["dynamic"]["version"]["attr"] == \
        "rmf._version.__version__"
    from rmf._version import __version__ as source_version

    assert rmf.__version__ == source_version
