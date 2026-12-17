# tests/test_version.py
"""ohreduce.__version__ must match the version declared in pyproject.toml."""

import tomllib
from pathlib import Path

import pytest

import ohreduce


def test_version_matches_pyproject():
    """The two version literals agree (skips outside a source checkout)."""
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    # Tests copied out to check an installed wheel have no pyproject.toml.
    if not pyproject.is_file():
        pytest.skip("no pyproject.toml beside tests/ (not a source checkout)")
    # TOML is UTF-8 by definition: read bytes, never the locale encoding.
    with open(pyproject, "rb") as f:
        project = tomllib.load(f).get("project", {})
    # A dynamic version has no literal here to drift from __version__.
    if "version" not in project:
        pytest.skip("[project].version is dynamic in pyproject.toml")
    assert ohreduce.__version__ == project["version"]
