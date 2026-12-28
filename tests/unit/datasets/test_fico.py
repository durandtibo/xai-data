from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

from xaidata.datasets import FicoHelocDataset
from xaidata.datasets.fico import COLUMNS, FILENAME

if TYPE_CHECKING:
    from pathlib import Path


def make_rows() -> list[dict[str, object]]:
    # The three rows are not sorted.
    return [
        dict.fromkeys(COLUMNS, value) | {"RiskPerformance": label}
        for label, value in [("Bad", 2), ("Good", 5), ("Good", -9)]
    ]


@pytest.fixture
def path(tmp_path: Path) -> Path:
    path = tmp_path / FILENAME
    rows = [",".join(str(row[name]) for name in COLUMNS) for row in make_rows()]
    lines = [",".join(COLUMNS), *rows]
    path.write_text("\n".join(lines))
    return path


######################################
#     Tests for FicoHelocDataset     #
######################################


def test_fico_heloc_dataset_path(tmp_path: Path) -> None:
    assert FicoHelocDataset(data_dir=tmp_path).path == tmp_path / "fico_heloc"


def test_fico_heloc_dataset_read(path: Path) -> None:
    frame = FicoHelocDataset().read({FILENAME: path})
    assert frame.columns == list(COLUMNS)
    assert frame["RiskPerformance"].to_list() == ["Bad", "Good", "Good"]
    assert frame["ExternalRiskEstimate"].to_list() == [2, 5, -9]
    assert frame.schema["RiskPerformance"] == pl.Enum(["Good", "Bad"])
    assert frame.schema["ExternalRiskEstimate"] == pl.Int64


def test_fico_heloc_dataset_cache_path(tmp_path: Path) -> None:
    assert FicoHelocDataset(data_dir=tmp_path).cache_path.name == "data-v2-9608bb73.parquet"


def test_fico_heloc_dataset_read_not_an_integer(path: Path) -> None:
    path.write_text(path.read_text().replace("Good,5,", "Good,5.5,"))
    with pytest.raises(pl.exceptions.ComputeError, match=r"could not parse"):
        FicoHelocDataset().read({FILENAME: path})


def test_fico_heloc_dataset_read_unknown_class(path: Path) -> None:
    path.write_text(path.read_text().replace("Bad,", "Ugly,"))
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"Ugly"):
        FicoHelocDataset().read({FILENAME: path})
