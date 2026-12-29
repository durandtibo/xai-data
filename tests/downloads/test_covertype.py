r"""Test the real download of Covertype.

It needs the network.
"""

from __future__ import annotations

import polars as pl
import pytest

from tests.conftest import downloads_enabled
from xaidata.datasets import fetch_dataset


@pytest.fixture(scope="module")
def frame(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    return fetch_dataset("covertype", data_dir=tmp_path_factory.mktemp("data")).frame


###################################
#     Tests for fetch_dataset     #
###################################


@downloads_enabled
def test_fetch_covertype_shape(frame: pl.DataFrame) -> None:
    assert frame.shape == (581012, 55)


@downloads_enabled
def test_fetch_covertype_classes(frame: pl.DataFrame) -> None:
    assert dict(frame["Cover_Type"].value_counts().iter_rows()) == {
        1: 211840,
        2: 283301,
        3: 35754,
        4: 2747,
        5: 9493,
        6: 17367,
        7: 20510,
    }


@downloads_enabled
def test_fetch_covertype_sums(frame: pl.DataFrame) -> None:
    sums = frame.select(pl.col("Elevation", "Wilderness_Area1").sum()).row(0)
    assert sums == (1719426752, 260796)
