r"""Compare the datasets with a second source of their data.

The second sources are test data: the package does not download them. A
digest mismatch says that a second source changed its file, and a failed
assertion says that the data differs.

They need the network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

from tests.conftest import downloads_enabled
from xaidata.core import RawData, RemoteFile
from xaidata.datasets import fetch_dataset, get_dataset_class
from xaidata.utils.download import download_file

if TYPE_CHECKING:
    from pathlib import Path


def read_openml_houses(path: Path) -> pl.DataFrame:
    r"""Read the census values of OpenML 537 and derive the features of
    California Housing with the expressions of the dataset.

    Args:
        path: The Parquet file.

    Returns:
        The frame, with the columns and types of ``california_housing``.
    """
    census = pl.read_parquet(path)
    households = pl.col("households")
    # A divisor of the length of the frame: a division by a scalar changes the last bit.
    divisor = pl.repeat(100_000.0, census.height, eager=True)
    return census.select(
        pl.col("median_income").alias("MedInc"),
        pl.col("housing_median_age").cast(pl.Float64).alias("HouseAge"),
        (pl.col("total_rooms") / households).alias("AveRooms"),
        (pl.col("total_bedrooms") / households).alias("AveBedrms"),
        pl.col("population").alias("Population"),
        (pl.col("population") / households).alias("AveOccup"),
        pl.col("latitude").alias("Latitude"),
        pl.col("longitude").alias("Longitude"),
        (census["median_house_value"] / divisor).alias("MedHouseVal"),
    )


def read_openml_creditcard(path: Path) -> pl.DataFrame:
    r"""Read OpenML 1597, where ``Class`` is a category of texts.

    Args:
        path: The Parquet file.

    Returns:
        The frame, with the columns and types of ``credit_card_fraud``.
    """
    return pl.read_parquet(path).with_columns(pl.col("Class").cast(pl.String).cast(pl.Int64))


def read_openml_heloc(path: Path) -> pl.DataFrame:
    r"""Read OpenML 46932, where the target is a category.

    Args:
        path: The Parquet file.

    Returns:
        The frame, with the columns and types of ``fico_heloc``.
    """
    schema = get_dataset_class("fico_heloc").info.schema
    return pl.read_parquet(path).with_columns(
        pl.col("RiskPerformance").cast(pl.String).cast(schema["RiskPerformance"])
    )


# Name of the dataset: the file of the second source and how to read it.
SECOND_SOURCES = {
    "california_housing": (
        RemoteFile(
            "dataset_537.pq",
            url="https://data.openml.org/datasets/0000/0537/dataset_537.pq",
            sha256="f00c21ea1819899b50b8aa79363f2df0bd1db237eeab341bb5a8d06b574989fb",
        ),
        read_openml_houses,
    ),
    "credit_card_fraud": (
        RemoteFile(
            "dataset_1597.pq",
            url="https://data.openml.org/datasets/0000/1597/dataset_1597.pq",
            sha256="b7efcb35a428bbe22347a05d2437d9177bab07ce61e51214a17bec584ad9496d",
        ),
        read_openml_creditcard,
    ),
    "fico_heloc": (
        RemoteFile(
            "dataset_46932.pq",
            url="https://data.openml.org/datasets/0004/46932/dataset_46932.pq",
            sha256="65cec2870c8bebfcd83c3923a3486155955faf5d64e3fc5b8e0ff6630eb85531",
        ),
        read_openml_heloc,
    ),
}


########################################
#     Tests for the second sources     #
########################################


@downloads_enabled
@pytest.mark.parametrize("name", SECOND_SOURCES)
def test_second_source_gives_the_same_data(name: str, tmp_path: Path) -> None:
    file, read = SECOND_SOURCES[name]
    raw = fetch_dataset(name, data_dir=tmp_path, progress=False)
    path = tmp_path / file.filename
    download_file(file.url, path, sha256=file.sha256)
    # The order of the rows of a source does not matter: ``RawData`` sorts them.
    assert RawData(read(path), get_dataset_class(name).info) == raw
