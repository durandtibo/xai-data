from __future__ import annotations

import runpy
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import polars as pl
from coola.equality import objects_are_equal
from examples.california_housing import (
    compute_baseline_rmse,
    compute_correlations,
    main,
    split_frame,
)
from rich.console import Console

from xaidata.core import Column, DatasetInfo, RawData

if TYPE_CHECKING:
    import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "examples" / "california_housing.py"
FRAME = pl.DataFrame({"x": list(range(10))})


#################################
#     Tests for split_frame     #
#################################


def test_split_frame_sizes() -> None:
    train, test = split_frame(FRAME, seed=1)
    assert train.shape == (8, 1)
    assert test.shape == (2, 1)


def test_split_frame_keeps_every_row() -> None:
    train, test = split_frame(FRAME, seed=1)
    assert objects_are_equal(pl.concat([train, test]).sort("x"), FRAME)


def test_split_frame_same_seed() -> None:
    assert objects_are_equal(split_frame(FRAME, seed=1), split_frame(FRAME, seed=1))


def test_split_frame_empty() -> None:
    train, test = split_frame(FRAME.clear(), seed=1)
    assert train.shape == (0, 1)
    assert test.shape == (0, 1)


##########################################
#     Tests for compute_correlations     #
##########################################


def test_compute_correlations_strongest_first() -> None:
    frame = pl.DataFrame({"a": [1.0, 3.0, 2.0], "b": [3.0, 2.0, 1.0], "y": [1.0, 2.0, 3.0]})
    assert compute_correlations(frame, ("a", "b"), "y") == [("b", -1.0), ("a", 0.5)]


###########################################
#     Tests for compute_baseline_rmse     #
###########################################


def test_compute_baseline_rmse() -> None:
    train = pl.DataFrame({"y": [1.0, 3.0]})
    test = pl.DataFrame({"y": [5.0, -1.0]})
    assert compute_baseline_rmse(train, test, "y") == 3.0


##########################
#     Tests for main     #
##########################


def test_main(capsys: pytest.CaptureFixture[str]) -> None:
    info = DatasetInfo(license="CC0 1.0", targets=("y",), columns={"x": Column(), "y": Column()})
    raw = RawData(
        pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [2.0, 4.0, 6.0, 8.0, 10.0]}), info
    )
    with patch("examples.california_housing.fetch_dataset", return_value=raw) as fetch:
        main(data_dir="data", download=False)
    fetch.assert_called_once_with("california_housing", data_dir="data", download=False)
    output = capsys.readouterr().out
    assert "1 features, 4 training rows, 1 test rows" in output
    assert "+1.000" in output
    assert "baseline RMSE" in output


def test_main_console() -> None:
    info = DatasetInfo(license="CC0 1.0", targets=("y",), columns={"x": Column(), "y": Column()})
    raw = RawData(pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 4.0]}), info)
    stream = StringIO()
    with patch("examples.california_housing.fetch_dataset", return_value=raw):
        main(console=Console(file=stream, width=200))
    assert "baseline RMSE" in stream.getvalue()


def test_main_shows_the_checks() -> None:
    info = DatasetInfo(license="CC0 1.0", targets=("y",), columns={"x": Column(), "y": Column()})
    raw = RawData(pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 4.0]}), info)
    stream = StringIO()
    with patch("examples.california_housing.fetch_dataset", return_value=raw):
        main(console=Console(file=stream, width=200))
    assert "column names and order" in stream.getvalue()


def test_run_as_a_script(capsys: pytest.CaptureFixture[str]) -> None:
    info = DatasetInfo(license="CC0 1.0", targets=("y",), columns={"x": Column(), "y": Column()})
    raw = RawData(pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 4.0]}), info)
    with patch("xaidata.datasets.fetch_dataset", return_value=raw):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert "baseline RMSE" in capsys.readouterr().out
