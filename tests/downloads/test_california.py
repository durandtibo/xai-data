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
        "AveBedrms",
        "AveOccup",
        "AveRooms",
        "HouseAge",
        "Latitude",
        "Longitude",
        "MedHouseVal",
        "MedInc",
        "Population",
    ]


@downloads_enabled
def test_fetch_california_housing_first_row(frame: pl.DataFrame) -> None:
    assert frame.row(0) == (
        0.3333333333333333,
        3.2222222222222223,
        2.888888888888889,
        28.0,
        34.25,
        -119.23,
        2.75,
        8.0,
        29.0,
    )


@downloads_enabled
def test_fetch_california_housing_last_row(frame: pl.DataFrame) -> None:
    assert frame.row(-1) == (
        34.06666666666667,
        2.4,
        132.53333333333333,
        34.0,
        38.8,
        -120.08,
        1.625,
        4.625,
        36.0,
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
        2.75,
        2.5,
        0.8,
        2.75,
        2.208,
    ]
