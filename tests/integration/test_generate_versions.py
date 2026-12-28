from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "dev" / "generate_versions.py"

############################################
#     Tests for fetch_package_versions     #
############################################


@pytest.mark.skipif(not SCRIPT.is_file(), reason="the source distribution has no dev/ directory")
def test_fetch_package_versions_reads_the_real_pyproject() -> None:
    # Only the requests to PyPI are replaced: the reading of pyproject.toml is real.
    spec = importlib.util.spec_from_file_location("generate_versions", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with patch("feu.version.package.fetch_pypi_versions") as fetch:
        fetch.return_value = ("2.0.0", "2.1.0", "2.2.0", "15.0.0")
        with patch.object(module, "fetch_latest_versions", return_value=["2.0", "2.1"]):
            versions = module.fetch_package_versions(SCRIPT.parents[1])
    assert versions["polars"] == ["2.0", "2.1"]
