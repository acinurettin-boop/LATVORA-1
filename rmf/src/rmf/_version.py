"""The single source of the ``rmf`` distribution version (semantic versioning, MAJOR.MINOR.PATCH).

``pyproject.toml`` reads it statically (``[tool.setuptools.dynamic] version = {attr = "rmf._version.__version__"}``), the
package exposes it as ``rmf.__version__`` and every record that carries the code identity copies it at write time (see
``rmf.version``).  Standard library only, no import: setuptools evaluates this file without importing the package."""

__version__ = "1.42.2"
