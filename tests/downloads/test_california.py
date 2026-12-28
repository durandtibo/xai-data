r"""Test the real download of California Housing.

It needs the network.
"""

from __future__ import annotations

import polars as pl
import pytest
from coola.equality import objects_are_allclose

from tests.conftest import downloads_enabled
from xaidata.datasets import fetch_dataset


# The dataset is downloaded once for the tests of the module.
@pytest.fixture(scope="module")
def frame(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    return fetch_dataset("california_housing", data_dir=tmp_path_factory.mktemp("data")).frame


###################################
#     Tests for fetch_dataset     #
###################################


@downloads_enabled
def test_fetch_california_housing_shape(frame: pl.DataFrame) -> None:
    assert frame.shape == (20640, 9)


@downloads_enabled
def test_fetch_california_housing_columns(frame: pl.DataFrame) -> None:
    assert frame.columns == [
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude",
        "MedHouseVal",
    ]


@downloads_enabled
def test_fetch_california_housing_first_row(frame: pl.DataFrame) -> None:
    assert frame.row(0) == (
        8.3252,
        41.0,
        6.984126984126984,
        1.0238095238095237,
        322.0,
        2.5555555555555554,
        37.88,
        -122.23,
        4.526,
    )


@downloads_enabled
def test_fetch_california_housing_last_row(frame: pl.DataFrame) -> None:
    assert frame.row(-1) == (
        2.3886,
        16.0,
        5.254716981132075,
        1.1622641509433962,
        1387.0,
        2.616981132075472,
        39.37,
        -121.24,
        0.894,
    )


@downloads_enabled
def test_fetch_california_housing_sums(frame: pl.DataFrame) -> None:
    sums = frame.select(pl.selectors.numeric().sum()).row(0, named=True)
    assert objects_are_allclose(
        sums,
        {
            "MedInc": 79890.6495,
            "HouseAge": 591119.0,
            "AveRooms": 112054.55467880936,
            "AveBedrms": 22635.37508787213,
            "Population": 29421840.0,
            "AveOccup": 63378.32249076677,
            "Latitude": 735441.62,
            "Longitude": -2467918.7,
            "MedHouseVal": 42695.040610000004,
        },
    )


@downloads_enabled
def test_fetch_california_housing_target_values(frame: pl.DataFrame) -> None:
    assert frame["MedHouseVal"].gather([0, 1, 2, 3, 10000]).to_list() == [
        4.526,
        3.585,
        3.521,
        3.413,
        2.096,
    ]
