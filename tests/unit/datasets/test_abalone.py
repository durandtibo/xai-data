from __future__ import annotations

import zipfile
from typing import TYPE_CHECKING

import polars as pl
import pytest
from coola.equality import objects_are_equal

from xaidata.datasets import AbaloneDataset
from xaidata.datasets.abalone import COLUMNS, FILENAME

if TYPE_CHECKING:
    from pathlib import Path

ROW = "M,0.455,0.365,0.095,0.514,0.2245,0.101,0.15,15"


def write_archive(path: Path, content: str) -> Path:
    with zipfile.ZipFile(path, mode="w") as archive:
        archive.writestr("abalone.data", content)
    return path


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return write_archive(tmp_path / FILENAME, f"{ROW}\n")


####################################
#     Tests for AbaloneDataset     #
####################################


def test_abalone_dataset_path(tmp_path: Path) -> None:
    assert AbaloneDataset(data_dir=tmp_path).path == tmp_path / "abalone"


def test_abalone_dataset_read(path: Path) -> None:
    frame = AbaloneDataset().read({FILENAME: path})
    assert frame.columns == list(COLUMNS)
    assert objects_are_equal(
        frame.rows(), [("M", 0.455, 0.365, 0.095, 0.514, 0.2245, 0.101, 0.15, 15)]
    )


def test_abalone_dataset_read_unknown_sex(tmp_path: Path) -> None:
    path = write_archive(tmp_path / FILENAME, f"{ROW.replace('M', 'X')}\n")
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"X"):
        AbaloneDataset().read({FILENAME: path})


def test_abalone_dataset_number_of_features() -> None:
    assert len(AbaloneDataset.info.feature_names()) == 8


def test_abalone_dataset_target() -> None:
    info = AbaloneDataset.info
    assert info.targets == ("Rings",)
    assert info.num_rows == 4177
