from __future__ import annotations

import zipfile
from datetime import date
from typing import TYPE_CHECKING

import polars as pl
import pytest
from coola.equality import objects_are_equal

from xaidata.datasets import BikeSharingDataset
from xaidata.datasets.bike_sharing import FILENAME

if TYPE_CHECKING:
    from pathlib import Path

HEADER = (
    "instant,dteday,season,yr,mnth,hr,holiday,weekday,workingday,weathersit,temp,atemp,hum,"
    "windspeed,casual,registered,cnt"
)
ROW = "1,2011-01-01,1,0,1,0,0,6,0,1,0.24,0.2879,0.81,0,3,13,16"


def write_archive(path: Path, content: str) -> Path:
    with zipfile.ZipFile(path, mode="w") as archive:
        archive.writestr("hour.csv", content)
    return path


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return write_archive(tmp_path / FILENAME, f"{HEADER}\n{ROW}\n")


########################################
#     Tests for BikeSharingDataset     #
########################################


def test_bike_sharing_dataset_path(tmp_path: Path) -> None:
    assert BikeSharingDataset(data_dir=tmp_path).path == tmp_path / "bike_sharing"


def test_bike_sharing_dataset_read(path: Path) -> None:
    frame = BikeSharingDataset().read({FILENAME: path})
    assert frame.columns == HEADER.split(",")
    assert objects_are_equal(
        frame.rows(),
        [(1, date(2011, 1, 1), 1, 0, 1, 0, 0, 6, 0, 1, 0.24, 0.2879, 0.81, 0.0, 3, 13, 16)],
    )


def test_bike_sharing_dataset_read_bad_date(tmp_path: Path) -> None:
    path = write_archive(tmp_path / FILENAME, f"{HEADER}\n{ROW.replace('2011-01-01', 'x')}\n")
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"date"):
        BikeSharingDataset().read({FILENAME: path})


def test_bike_sharing_dataset_read_missing_column(tmp_path: Path) -> None:
    path = write_archive(tmp_path / FILENAME, "instant\n1\n")
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match=r"dteday"):
        BikeSharingDataset().read({FILENAME: path})


def test_bike_sharing_dataset_feature_names() -> None:
    assert BikeSharingDataset.info.feature_names() == (
        "atemp",
        "holiday",
        "hr",
        "hum",
        "mnth",
        "season",
        "temp",
        "weathersit",
        "weekday",
        "windspeed",
        "workingday",
        "yr",
    )


@pytest.mark.parametrize("name", ["casual", "registered"])
def test_bike_sharing_dataset_leakage(name: str) -> None:
    assert BikeSharingDataset.info.columns[name].roles == ("leakage",)


def test_bike_sharing_dataset_target() -> None:
    info = BikeSharingDataset.info
    assert info.targets == ("cnt",)
    assert info.num_rows == 17379


@pytest.mark.parametrize(
    ("name", "levels"),
    [
        ("yr", (0, 1)),
        ("mnth", (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)),
        (
            "hr",
            (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23),
        ),
        ("weekday", (0, 1, 2, 3, 4, 5, 6)),
        ("weathersit", (1, 2, 3, 4)),
    ],
)
def test_bike_sharing_dataset_levels(name: str, levels: tuple[int, ...]) -> None:
    assert BikeSharingDataset.info.columns[name].levels == levels
