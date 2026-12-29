from __future__ import annotations

import tarfile
from io import BytesIO
from typing import TYPE_CHECKING

import polars as pl
import pytest
from coola.equality import objects_are_equal

from xaidata.datasets import CaliforniaHousingDataset
from xaidata.datasets.california import FILENAME, MEMBER

if TYPE_CHECKING:
    from pathlib import Path

CONTENT = (
    b"-122.000000,37.000000,41.000000,880.000000,129.000000,322.000000,100.000000,"
    b"8.500000,452600.000000\n"
    b"-121.000000,38.000000,21.000000,600.000000,150.000000,400.000000,200.000000,"
    b"2.500000,358500.000000\n"
    b"-120.000000,39.000000,52.000000,30.000000,6.000000,9.000000,3.000000,"
    b"1.000000,50000.000000\n"
)


def make_archive(path: Path, name: str, content: bytes) -> Path:
    info = tarfile.TarInfo(name)
    info.size = len(content)
    with tarfile.open(path, mode="w:gz") as archive:
        archive.addfile(info, BytesIO(content))
    return path


##############################################
#     Tests for CaliforniaHousingDataset     #
##############################################


def test_california_housing_dataset_path(tmp_path: Path) -> None:
    assert CaliforniaHousingDataset(data_dir=tmp_path).path == tmp_path / "california_housing"


def test_california_housing_dataset_read(tmp_path: Path) -> None:
    path = make_archive(tmp_path / FILENAME, MEMBER, CONTENT)
    frame = CaliforniaHousingDataset().read({FILENAME: path})
    assert objects_are_equal(
        frame,
        pl.DataFrame(
            {
                "MedInc": [8.5, 2.5, 1.0],
                "HouseAge": [41.0, 21.0, 52.0],
                "AveRooms": [8.8, 3.0, 10.0],
                "AveBedrms": [1.29, 0.75, 2.0],
                "Population": [322.0, 400.0, 9.0],
                "AveOccup": [3.22, 2.0, 3.0],
                "Latitude": [37.0, 38.0, 39.0],
                "Longitude": [-122.0, -121.0, -120.0],
                "MedHouseVal": [4.526, 3.585, 0.5],
            }
        ),
    )


def test_california_housing_dataset_read_extracts_nothing(tmp_path: Path) -> None:
    path = make_archive(tmp_path / FILENAME, MEMBER, CONTENT)
    CaliforniaHousingDataset().read({FILENAME: path})
    assert list(tmp_path.glob("CaliforniaHousing")) == []


def test_california_housing_dataset_read_missing_member(tmp_path: Path) -> None:
    path = make_archive(tmp_path / FILENAME, "other.data", CONTENT)
    with pytest.raises(KeyError, match=r"cal_housing\.data.* not found"):
        CaliforniaHousingDataset().read({FILENAME: path})


def test_california_housing_dataset_read_member_not_a_file(tmp_path: Path) -> None:
    path = tmp_path / FILENAME
    info = tarfile.TarInfo(MEMBER)
    info.type = tarfile.DIRTYPE
    with tarfile.open(path, mode="w:gz") as archive:
        archive.addfile(info)
    with pytest.raises(RuntimeError, match=r"is not a file"):
        CaliforniaHousingDataset().read({FILENAME: path})


def test_california_housing_dataset_read_not_a_number(tmp_path: Path) -> None:
    content = CONTENT.replace(b"8.500000", b"high")
    path = make_archive(tmp_path / FILENAME, MEMBER, content)
    with pytest.raises(pl.exceptions.ComputeError, match=r"could not parse"):
        CaliforniaHousingDataset().read({FILENAME: path})


def test_california_housing_dataset_cache_path(tmp_path: Path) -> None:
    name = CaliforniaHousingDataset(data_dir=tmp_path).cache_path.name
    assert name == "data-v1-2c3fd180.parquet"


def test_california_housing_dataset_number_of_rows() -> None:
    assert CaliforniaHousingDataset.info.num_rows == 20640


def test_california_housing_dataset_source() -> None:
    assert CaliforniaHousingDataset.info.source == "http://lib.stat.cmu.edu/datasets/"


def test_california_housing_dataset_targets() -> None:
    assert CaliforniaHousingDataset.info.targets == ("MedHouseVal",)


##################################################################
#     Tests for the descriptions of CaliforniaHousingDataset     #
##################################################################


def test_californiahousing_description() -> None:
    description = CaliforniaHousingDataset.info.columns["AveOccup"].description
    assert description == "Mean number of people in a household."


@pytest.mark.parametrize("name", list(CaliforniaHousingDataset.info.columns))
def test_californiahousing_every_column_has_a_description(name: str) -> None:
    assert CaliforniaHousingDataset.info.columns[name].description is not None
