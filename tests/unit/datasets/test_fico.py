from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import polars as pl
import pytest

from xaidata.datasets import FicoHelocDataset, fetch_fico_heloc
from xaidata.datasets.fico import COLUMNS, FILENAME, URL, _check_integers

if TYPE_CHECKING:
    from pathlib import Path


def make_rows() -> list[dict[str, object]]:
    # The three rows are in the reverse of the sorted order.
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


#####################################
#     Tests for _check_integers     #
#####################################


@pytest.mark.parametrize(
    "values",
    [[1.0, -9.0], [1.0, None], [], [1, 2], ["1.5"]],
)
def test_check_integers_valid(values: list[object]) -> None:
    frame = pl.DataFrame({"x": values})
    _check_integers(frame)
    assert frame["x"].to_list() == values


@pytest.mark.parametrize("value", [1.5, -7.9])
def test_check_integers_fraction(value: float) -> None:
    with pytest.raises(RuntimeError, match=r"'x' has values that are not integers"):
        _check_integers(pl.DataFrame({"y": [1.0, 2.0], "x": [1.0, value]}))


######################################
#     Tests for FicoHelocDataset     #
######################################


def test_fico_heloc_dataset_path(tmp_path: Path) -> None:
    assert FicoHelocDataset(data_dir=tmp_path).path == tmp_path / "fico_heloc"


def test_fico_heloc_dataset_incorrect_source() -> None:
    with pytest.raises(ValueError, match=r"source"):
        FicoHelocDataset(source="kaggle")


@pytest.mark.parametrize("source", ["openml", "github"])
def test_fico_heloc_dataset_cache_filename(source: str) -> None:
    assert FicoHelocDataset(source=source)._cache_filename() == f"data-{source}-v1.parquet"


def test_fico_heloc_dataset_remote_files_openml() -> None:
    assert FicoHelocDataset()._remote_files() == ()


def test_fico_heloc_dataset_remote_files_github() -> None:
    files = FicoHelocDataset(source="github")._remote_files()
    assert [file.filename for file in files] == [FILENAME]


def test_fico_heloc_dataset_data_source_openml() -> None:
    assert FicoHelocDataset()._data_source() == "https://www.openml.org/d/46932"


def test_fico_heloc_dataset_data_source_github() -> None:
    assert FicoHelocDataset(source="github")._data_source() == URL


def test_fico_heloc_dataset_read_github(path: Path) -> None:
    frame = FicoHelocDataset(source="github")._read({FILENAME: path})
    assert frame.columns == list(COLUMNS)
    assert frame["RiskPerformance"].to_list() == ["Good", "Good", "Bad"]
    assert frame["ExternalRiskEstimate"].to_list() == [-9, 5, 2]
    assert frame.schema["RiskPerformance"] == pl.Enum(["Good", "Bad"])
    assert frame.schema["ExternalRiskEstimate"] == pl.Int64


def test_fico_heloc_dataset_read_github_not_an_integer(path: Path) -> None:
    path.write_text(path.read_text().replace("Good,5,", "Good,5.5,"))
    with pytest.raises(pl.exceptions.ComputeError, match=r"could not parse"):
        FicoHelocDataset(source="github")._read({FILENAME: path})


def test_fico_heloc_dataset_read_openml_equals_github(path: Path, tmp_path: Path) -> None:
    # OpenML gives a categorical target, and here another order of rows and columns.
    source = pl.DataFrame(make_rows()[::-1]).select(COLUMNS[::-1])
    source = source.with_columns(pl.col("RiskPerformance").cast(pl.Categorical))
    with patch("xaidata.datasets.fico.load_openml_frame", return_value=source) as load:
        frame = FicoHelocDataset(data_dir=tmp_path)._read({})
    load.assert_called_once_with(46932, data_dir=tmp_path / "fico_heloc")
    assert frame.equals(FicoHelocDataset(source="github")._read({FILENAME: path}))


def test_fico_heloc_dataset_read_openml_fraction(tmp_path: Path) -> None:
    source = pl.DataFrame(make_rows()).with_columns(pl.col("ExternalRiskEstimate") + 0.5)
    with (
        patch("xaidata.datasets.fico.load_openml_frame", return_value=source),
        pytest.raises(RuntimeError, match=r"'ExternalRiskEstimate' has values"),
    ):
        FicoHelocDataset(data_dir=tmp_path)._read({})


######################################
#     Tests for fetch_fico_heloc     #
######################################


@pytest.mark.parametrize("download", [True, False])
def test_fetch_fico_heloc_arguments(tmp_path: Path, download: bool) -> None:
    with patch.object(FicoHelocDataset, "fetch", autospec=True) as fetch:
        fetch_fico_heloc(data_dir=tmp_path, download=download, source="github")
    assert fetch.call_args.args[0].path == tmp_path / "fico_heloc"
    assert fetch.call_args.args[0].source == "github"
    assert fetch.call_args.kwargs == {"download": download}


def test_fetch_fico_heloc_not_available(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match=r"call download first"):
        fetch_fico_heloc(data_dir=tmp_path, download=False)
