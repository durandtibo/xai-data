from __future__ import annotations

import gzip
import zipfile
from typing import TYPE_CHECKING

import polars as pl
import pytest

from xaidata.datasets import CovertypeDataset
from xaidata.datasets.covertype import COLUMNS, FILENAME

if TYPE_CHECKING:
    from pathlib import Path


def write_archive(path: Path, content: str) -> Path:
    with zipfile.ZipFile(path, mode="w") as archive:
        archive.writestr("covtype.data.gz", gzip.compress(content.encode()))
    return path


@pytest.fixture
def path(tmp_path: Path) -> Path:
    row = ",".join(str(i) for i in range(55))
    return write_archive(tmp_path / FILENAME, f"{row}\n")


######################################
#     Tests for CovertypeDataset     #
######################################


def test_covertype_dataset_path(tmp_path: Path) -> None:
    assert CovertypeDataset(data_dir=tmp_path).path == tmp_path / "covertype"


def test_covertype_dataset_read(path: Path) -> None:
    frame = CovertypeDataset().read({FILENAME: path})
    assert frame.columns == list(COLUMNS)
    assert frame.row(0) == tuple(range(55))


def test_covertype_dataset_read_schema(path: Path) -> None:
    frame = CovertypeDataset().read({FILENAME: path})
    assert frame.schema == pl.Schema(dict.fromkeys(COLUMNS, pl.Int64))


def test_covertype_dataset_read_not_an_integer(tmp_path: Path) -> None:
    path = write_archive(tmp_path / FILENAME, f"{','.join(['x'] * 55)}\n")
    with pytest.raises(pl.exceptions.ComputeError, match=r"could not parse"):
        CovertypeDataset().read({FILENAME: path})


def test_covertype_dataset_number_of_features() -> None:
    assert len(CovertypeDataset.info.feature_names()) == 54


def test_covertype_dataset_indicator_levels() -> None:
    assert CovertypeDataset.info.columns["Soil_Type40"].levels == (0, 1)


def test_covertype_dataset_target() -> None:
    info = CovertypeDataset.info
    assert info.targets == ("Cover_Type",)
    assert str(info.columns["Cover_Type"].task) == "multiclass_classification"
    assert info.num_rows == 581012
