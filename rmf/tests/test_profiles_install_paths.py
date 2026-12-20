"""``rmf.profiles`` in a source checkout and as an installed package: the repository's ``configs/`` is used only when it
exists (``features.source_checkout_root``); installed, ``MODELS_DIR`` is None, the profile-file functions need an explicit
``directory`` (nothing is written into or beside site-packages) and the weight-table lookup has no source candidate.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from rmf import profiles as P
from rmf.features import source_checkout_root


def test_in_the_source_checkout_the_repository_paths_are_used():
    root = Path(__file__).resolve().parents[2]
    assert P._ROOT == root and P.MODELS_DIR == root / "configs" / "models"
    assert P.load_profile_file("SELF", 3600.0)["overrides"] == P.release_profile("SELF", 3600.0)
    assert P.weights_version_for("P-GLOBAL") == "protocol_weights_v1"


def test_installed_the_profile_files_need_a_directory_and_no_source_candidate_is_guessed(tmp_path, monkeypatch):
    fake = tmp_path / "venv" / "Lib" / "site-packages" / "rmf" / "features.py"
    fake.parent.mkdir(parents=True)
    fake.write_text("", encoding="utf-8")
    assert source_checkout_root(fake) is None                       # site-packages is never taken for a repository
    monkeypatch.setattr(P, "_ROOT", None)
    monkeypatch.setattr(P, "MODELS_DIR", None)
    with pytest.raises(P.ProfileError, match="directory="):
        P.write_profile_files()
    with pytest.raises(P.ProfileError, match="directory="):
        P.load_profile_file("SELF", 3600.0)
    out = P.write_profile_files(tmp_path / "models", bars=(3600.0,))
    assert len(out) == 2 and all(Path(x).is_file() and Path(x).parent == tmp_path / "models" for x in out)
    assert P.load_profile_file("REL", 3600.0, directory=tmp_path / "models")["overrides"] == P.release_profile("REL", 3600.0)
    seen = []
    real = P.resolve_data_file

    def spy(name, cands=()):
        seen.append(list(cands))
        return real(name, cands)

    monkeypatch.setattr(P, "resolve_data_file", spy)
    assert P.weights_version_for("P-GLOBAL") == "protocol_weights_v1"            # from the package data alone
    assert seen and all(c == [] for c in seen)
