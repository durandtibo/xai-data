r"""Test the real download of Wine Quality.

It needs the network.
"""

from __future__ import annotations

import polars as pl
import pytest

from tests.conftest import downloads_enabled
from xaidata.datasets import fetch_dataset


@pytest.fixture(scope="module")
def frame(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    return fetch_dataset("wine_quality", data_dir=tmp_path_factory.mktemp("data")).frame


###################################
#     Tests for fetch_dataset     #
###################################


@downloads_enabled
def test_fetch_wine_quality_shape(frame: pl.DataFrame) -> None:
    assert frame.shape == (6497, 13)


@downloads_enabled
def test_fetch_wine_quality_quality_by_color(frame: pl.DataFrame) -> None:
    sums = frame.group_by("color").agg(pl.col("quality").sum()).sort("color")
    assert sums.rows() == [("red", 9012), ("white", 28790)]
