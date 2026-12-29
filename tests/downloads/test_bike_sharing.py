r"""Test the real download of Bike Sharing.

It needs the network.
"""

from __future__ import annotations

import polars as pl
import pytest

from tests.conftest import downloads_enabled
from xaidata.datasets import fetch_dataset


@pytest.fixture(scope="module")
def frame(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    return fetch_dataset("bike_sharing", data_dir=tmp_path_factory.mktemp("data")).frame


###################################
#     Tests for fetch_dataset     #
###################################


@downloads_enabled
def test_fetch_bike_sharing_shape(frame: pl.DataFrame) -> None:
    assert frame.shape == (17379, 17)


@downloads_enabled
def test_fetch_bike_sharing_sums(frame: pl.DataFrame) -> None:
    sums = frame.select(pl.col("cnt", "casual", "registered", "hr").sum()).row(0)
    assert sums == (3292679, 620017, 2672662, 200671)
