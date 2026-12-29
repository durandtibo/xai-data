from __future__ import annotations

import zipfile
from typing import TYPE_CHECKING

import polars as pl
import pytest
from coola.equality import objects_are_equal

from xaidata.datasets import WineQualityDataset
from xaidata.datasets.wine_quality import FILENAME, MEASURES

if TYPE_CHECKING:
    from pathlib import Path

HEADER = ";".join(f'"{name}"' for name in (*MEASURES, "quality"))


def write_archive(path: Path, red: str, white: str) -> Path:
    with zipfile.ZipFile(path, mode="w") as archive:
        archive.writestr("winequality-red.csv", f"{HEADER}\n{red}\n")
        archive.writestr("winequality-white.csv", f"{HEADER}\n{white}\n")
    return path


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return write_archive(
        tmp_path / FILENAME, "1;2;3;4;5;6;7;8;9;10;11;5", "11;10;9;8;7;6;5;4;3;2;1;6"
    )


########################################
#     Tests for WineQualityDataset     #
########################################


def test_wine_quality_dataset_path(tmp_path: Path) -> None:
    assert WineQualityDataset(data_dir=tmp_path).path == tmp_path / "wine_quality"


def test_wine_quality_dataset_read(path: Path) -> None:
    frame = WineQualityDataset().read({FILENAME: path})
    assert frame.columns == [*MEASURES, "quality", "color"]
    assert objects_are_equal(
        frame.rows(),
        [
            (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 5, "red"),
            (11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 6, "white"),
        ],
    )


def test_wine_quality_dataset_read_not_a_number(tmp_path: Path) -> None:
    path = write_archive(tmp_path / FILENAME, "x;2;3;4;5;6;7;8;9;10;11;5", "")
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"fixed acidity"):
        WineQualityDataset().read({FILENAME: path})


def test_wine_quality_dataset_feature_names() -> None:
    assert WineQualityDataset.info.feature_names() == (
        "alcohol",
        "chlorides",
        "citric acid",
        "color",
        "density",
        "fixed acidity",
        "free sulfur dioxide",
        "pH",
        "residual sugar",
        "sulphates",
        "total sulfur dioxide",
        "volatile acidity",
    )


def test_wine_quality_dataset_target() -> None:
    info = WineQualityDataset.info
    assert info.targets == ("quality",)
    assert str(info.columns["quality"].task) == "ordinal_regression"
    assert info.num_rows == 6497


@pytest.mark.parametrize(
    ("name", "levels"),
    [
        ("quality", (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)),
    ],
)
def test_wine_quality_dataset_levels(name: str, levels: tuple[int, ...]) -> None:
    assert WineQualityDataset.info.columns[name].levels == levels
