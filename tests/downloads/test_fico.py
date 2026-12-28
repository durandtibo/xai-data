r"""Test the real downloads of FICO HELOC.

They need the network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from tests.conftest import downloads_enabled
from xaidata.datasets import fetch_fico_heloc, replace_missing_values
from xaidata.datasets.fico import COLUMNS

if TYPE_CHECKING:
    from pathlib import Path

######################################
#     Tests for fetch_fico_heloc     #
######################################


@downloads_enabled
def test_fetch_fico_heloc_shape(tmp_path: Path) -> None:
    frame = fetch_fico_heloc(data_dir=tmp_path).frame
    assert frame.shape == (10459, 24)
    assert frame.columns == list(COLUMNS)


@downloads_enabled
def test_fetch_fico_heloc_replace_missing_values(tmp_path: Path) -> None:
    frame = replace_missing_values(fetch_fico_heloc(data_dir=tmp_path))
    assert frame.shape == (10459, 24)
    assert min(frame.select(pl.exclude("RiskPerformance").min()).row(0)) == 0


@downloads_enabled
def test_fetch_fico_heloc_sources_are_equal(tmp_path: Path) -> None:
    openml = fetch_fico_heloc(data_dir=tmp_path, source="openml")
    github = fetch_fico_heloc(data_dir=tmp_path, source="github")
    assert openml.frame.equals(github.frame)
