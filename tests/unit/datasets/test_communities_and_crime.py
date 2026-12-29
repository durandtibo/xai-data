from __future__ import annotations

import zipfile
from typing import TYPE_CHECKING

import polars as pl
import pytest

from xaidata.datasets import CommunitiesAndCrimeDataset
from xaidata.datasets.communities_and_crime import COLUMNS, FILENAME, _column

if TYPE_CHECKING:
    from pathlib import Path


def write_archive(path: Path, values: dict[str, str]) -> Path:
    row = ",".join(values.get(name, "?") for name in COLUMNS)
    with zipfile.ZipFile(path, mode="w") as archive:
        archive.writestr("communities.data", f"{row}\n")
    return path


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return write_archive(
        tmp_path / FILENAME, {"state": "8", "communityname": "Lakewood", "population": "0.19"}
    )


#############################
#     Tests for _column     #
#############################


def test_column_feature() -> None:
    column = _column("population")
    assert column.dtype == pl.Float64
    assert column.roles == ()


def test_column_sensitive() -> None:
    assert _column("racePctWhite").roles == ("sensitive",)


@pytest.mark.parametrize(
    ("name", "dtype"), [("state", pl.Int64), ("communityname", pl.String), ("fold", pl.Int64)]
)
def test_column_identifier(name: str, dtype: type[pl.DataType]) -> None:
    column = _column(name)
    assert column.dtype == dtype
    assert column.roles == ("identifier",)


def test_column_unknown() -> None:
    with pytest.raises(KeyError, match=r"unknown"):
        _column("unknown")


################################################
#     Tests for CommunitiesAndCrimeDataset     #
################################################


def test_communities_and_crime_dataset_path(tmp_path: Path) -> None:
    dataset = CommunitiesAndCrimeDataset(data_dir=tmp_path)
    assert dataset.path == tmp_path / "communities_and_crime"


def test_communities_and_crime_dataset_read(path: Path) -> None:
    frame = CommunitiesAndCrimeDataset().read({FILENAME: path})
    assert frame.columns == list(COLUMNS)
    assert frame.select("state", "county", "communityname", "population").rows() == [
        (8, None, "Lakewood", 0.19)
    ]


def test_communities_and_crime_dataset_read_not_a_number(tmp_path: Path) -> None:
    path = write_archive(tmp_path / FILENAME, {"population": "x"})
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"population"):
        CommunitiesAndCrimeDataset().read({FILENAME: path})


def test_communities_and_crime_dataset_number_of_features() -> None:
    assert len(CommunitiesAndCrimeDataset.info.feature_names()) == 122


def test_communities_and_crime_dataset_target() -> None:
    info = CommunitiesAndCrimeDataset.info
    assert info.targets == ("ViolentCrimesPerPop",)
    assert info.num_rows == 1994
