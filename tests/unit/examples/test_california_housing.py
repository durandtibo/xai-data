from __future__ import annotations

import logging
import runpy
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import polars as pl
from examples.california_housing import (
    compute_baseline_rmse,
    compute_correlations,
    main,
)

from xaidata.core import Column, DatasetInfo, RawData

if TYPE_CHECKING:
    import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "examples" / "california_housing.py"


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


def test_main(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    info = DatasetInfo(
        license="CC0 1.0",
        name="toy",
        targets=("y",),
        columns={"x": Column(pl.Float64, "numerical"), "y": Column(pl.Float64, "numerical")},
    )
    raw = RawData(
        pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [2.0, 4.0, 6.0, 8.0, 10.0]}), info
    )
    with patch("examples.california_housing.fetch_dataset", return_value=raw) as fetch:
        main(data_dir="data", download=False)
    fetch.assert_called_once_with("california_housing", data_dir="data", download=False)
    output = caplog.text
    assert "1 features, 4 training rows, 1 test rows" in output
    assert "+1.000" in output
    assert "Baseline RMSE" in output


def test_main_shows_the_checks(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    info = DatasetInfo(
        license="CC0 1.0",
        name="toy",
        targets=("y",),
        columns={"x": Column(pl.Float64, "numerical"), "y": Column(pl.Float64, "numerical")},
    )
    raw = RawData(pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 4.0]}), info)
    with patch("examples.california_housing.fetch_dataset", return_value=raw):
        main()
    assert "4 of 4 checks passed" in caplog.text


def test_run_as_a_script(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    info = DatasetInfo(
        license="CC0 1.0",
        name="toy",
        targets=("y",),
        columns={"x": Column(pl.Float64, "numerical"), "y": Column(pl.Float64, "numerical")},
    )
    raw = RawData(pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 4.0]}), info)
    with patch("xaidata.datasets.fetch_dataset", return_value=raw):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert "Baseline RMSE" in caplog.text
