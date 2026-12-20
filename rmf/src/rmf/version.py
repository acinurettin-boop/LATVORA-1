"""Version and release identity of the installed ``rmf`` package.

``rmf.__version__`` (from ``rmf._version``, the single source) is the semantic version of the distribution
(MAJOR.MINOR.PATCH; the release tag of a version is ``latvora-v<version>``).  Where the package version is recorded:

* every artifact: ``scope.versions.code`` (outside the model id).  A child written by the relational stage, a
  fine-tune, an update or a feedback recalibration records the version that wrote it and keeps its parent's as
  ``parent_code`` / ``parent_code_commit``; ``code_commit`` comes only from the package's own source checkout (an
  installed package records null);
* an integrating application payload header: ``package_version``;
* the trainer checkpoints ``last.pt`` / ``best.pt`` (training, fine-tune, update): ``package_version``;
* the relational stage's ``best.pt``: ``package_version``;
* a bundle manifest: ``package_version``;
* an HPO study record (``study.json``): ``package_version``;
* the model registry entry: ``code_version`` (read back from the artifact / bundle).

:func:`release_info` returns the version together with the schema identities a consumer checks (artifact schemas, core
version, facade schema, an integrating application adapter's input / output / payload names).  Standard library only at import time.
"""
from __future__ import annotations

import re

from ._version import __version__

SEMVER = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
TAG_PREFIX = "latvora-v"


def version_info(version: str = __version__) -> tuple[int, int, int]:
    """``(major, minor, patch)`` of a MAJOR.MINOR.PATCH string (no pre-release / build suffix is used by this package)."""
    m = SEMVER.match(str(version))
    if not m:
        raise ValueError(f"{version!r} is not a MAJOR.MINOR.PATCH version")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def release_tag(version: str = __version__) -> str:
    """The git tag of a release, in the form ``latvora-v<version>``."""
    version_info(version)
    return TAG_PREFIX + str(version)


def release_info() -> dict:
    """The version and the schema identities of this installed package (imports numpy via ``rmf.artifact``; no torch)."""
    from . import artifact as A
    from . import latvora as L
    from . import profiles as P

    return {
        "package": "rmf",
        "version": __version__,
        "version_info": list(version_info()),
        "tag": release_tag(),
        "release": P.RELEASE,
        "variants": list(P.VARIANTS),
        "core_version": A.CORE_VERSION,
        "artifact_schemas": [A.SCHEMA, A.SCHEMA_V2],
        "artifact_magic": A.MAGIC.decode("ascii").strip(),
        "facade_schema": L.FACADE_SCHEMA,
        "profile_schema": P.PROFILE_SCHEMA,
        "hpo_space_schema": P.HPO_SPACE_SCHEMA,
    }


__all__ = ["__version__", "SEMVER", "TAG_PREFIX", "version_info", "release_tag", "release_info"]
