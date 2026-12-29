from __future__ import annotations

import zipfile
from typing import TYPE_CHECKING

import polars as pl
import pytest
from coola.equality import objects_are_equal

from xaidata.datasets import AdultDataset
from xaidata.datasets.adult import COLUMNS, FILENAME

if TYPE_CHECKING:
    from pathlib import Path


ROW = (
    "39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family, White, "
    "Male, 2174, 0, 40, United-States"
)
OTHER_ROW = "50, ?, 83311, HS-grad, 9, Divorced, ?, Wife, Black, Female, 0, 5, 13, ?"


def write_archive(path: Path, data: str, test: str) -> Path:
    with zipfile.ZipFile(path, mode="w") as archive:
        archive.writestr("adult.data", data)
        archive.writestr("adult.test", test)
    return path


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return write_archive(
        tmp_path / FILENAME, f"{ROW}, <=50K\n\n", f"|1x3 Cross validator\n{OTHER_ROW}, >50K.\n\n"
    )


##################################
#     Tests for AdultDataset     #
##################################


def test_adult_dataset_path(tmp_path: Path) -> None:
    assert AdultDataset(data_dir=tmp_path).path == tmp_path / "adult"


def test_adult_dataset_read(path: Path) -> None:
    frame = AdultDataset().read({FILENAME: path})
    assert frame.columns == list(COLUMNS)
    first = (39, "State-gov", 77516, "Bachelors", 13, "Never-married", "Adm-clerical")
    second = (50, "?", 83311, "HS-grad", 9, "Divorced", "?")
    assert objects_are_equal(
        frame.rows(),
        [
            (*first, "Not-in-family", "White", "Male", 2174, 0, 40, "United-States", "<=50K"),
            (*second, "Wife", "Black", "Female", 0, 5, 13, "?", ">50K"),
        ],
    )


def test_adult_dataset_read_schema(path: Path) -> None:
    frame = AdultDataset().read({FILENAME: path})
    assert frame.schema == pl.Schema({name: AdultDataset.info.schema[name] for name in COLUMNS})


def test_adult_dataset_read_not_an_integer(tmp_path: Path) -> None:
    path = write_archive(
        tmp_path / FILENAME, f"{ROW.replace('39', 'x', 1)}, <=50K\n", f"{ROW}, >50K.\n"
    )
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"x"):
        AdultDataset().read({FILENAME: path})


def test_adult_dataset_read_unknown_class(tmp_path: Path) -> None:
    path = write_archive(tmp_path / FILENAME, f"{ROW}, 60K\n", f"{ROW}, >50K.\n")
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"60K"):
        AdultDataset().read({FILENAME: path})


def test_adult_dataset_read_missing_file(tmp_path: Path) -> None:
    path = tmp_path / FILENAME
    with zipfile.ZipFile(path, mode="w") as archive:
        archive.writestr("adult.data", f"{ROW}, <=50K\n")
    with pytest.raises(KeyError, match=r"adult.test"):
        AdultDataset().read({FILENAME: path})


def test_adult_dataset_feature_names() -> None:
    assert AdultDataset.info.feature_names() == (
        "age",
        "capital-gain",
        "capital-loss",
        "education-num",
        "fnlwgt",
        "hours-per-week",
        "marital-status",
        "native-country",
        "occupation",
        "race",
        "relationship",
        "sex",
        "workclass",
    )


@pytest.mark.parametrize("name", ["workclass", "occupation", "native-country"])
def test_adult_dataset_missing_codes(name: str) -> None:
    assert AdultDataset.info.columns[name].missing_codes == ("?",)


def test_adult_dataset_target() -> None:
    info = AdultDataset.info
    assert info.targets == ("income",)
    assert info.columns["income"].positive_class == ">50K"
    assert info.num_rows == 48842


@pytest.mark.parametrize(
    ("name", "levels"),
    [
        ("education-num", (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)),
    ],
)
def test_adult_dataset_levels(name: str, levels: tuple[int, ...]) -> None:
    assert AdultDataset.info.columns[name].levels == levels
