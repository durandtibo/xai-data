from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version
from unittest.mock import patch

import xaidata

#################################
#     Tests for __version__     #
#################################


def test_version_matches_installed_metadata() -> None:
    assert xaidata.__version__ == version("xaidata")


def test_version_without_installed_metadata() -> None:
    with patch("importlib.metadata.version", side_effect=PackageNotFoundError("xaidata")):
        importlib.reload(xaidata)
        fallback = xaidata.__version__
    importlib.reload(xaidata)
    assert fallback == "0.0.0+unknown"
