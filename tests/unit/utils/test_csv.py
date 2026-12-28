from __future__ import annotations

from datetime import date, datetime, time
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest

from xaidata.utils.csv import read_csv

if TYPE_CHECKING:
    from pathlib import Path


def write(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "data.csv"
    path.write_text(content)
    return path


##############################
#     Tests for read_csv     #
##############################


@pytest.mark.parametrize(
    ("dtype", "text", "value"),
    [
        (pl.Int64, "3", 3),
        (pl.UInt8, "3", 3),
        (pl.Float64, "1.5", 1.5),
        (pl.Float64, "3", 3.0),
        (pl.String, "007", "007"),
        (pl.Enum(["a", "b"]), "b", "b"),
        (pl.Categorical, "b", "b"),
        (pl.Date, "2013-08-14", date(2013, 8, 14)),
        (pl.Boolean, "true", True),
        (pl.Boolean, "false", False),
        (pl.Time, "06:03:42", time(6, 3, 42)),
        (pl.Datetime("us"), "2013-08-13 06:03:42", datetime.fromisoformat("2013-08-13 06:03:42")),
        (pl.Datetime("ms"), "2013-08-13 06:03:42", datetime.fromisoformat("2013-08-13 06:03:42")),
    ],
)
def test_read_csv_dtype(tmp_path: Path, dtype: Any, text: str, value: object) -> None:
    frame = read_csv(write(tmp_path, f"x\n{text}\n"), {"x": dtype})
    assert frame.schema["x"] == dtype
    assert frame["x"].to_list() == [value]


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Int64,
        pl.Float64,
        pl.Boolean,
        pl.String,
        pl.Enum(["a"]),
        pl.Date,
        pl.Time,
        pl.Datetime("us"),
    ],
)
def test_read_csv_empty_field(tmp_path: Path, dtype: Any) -> None:
    frame = read_csv(write(tmp_path, "x,y\n,1\n"), {"x": dtype, "y": pl.Int64})
    assert frame["x"].to_list() == [None]


def test_read_csv_column_order_of_the_file(tmp_path: Path) -> None:
    frame = read_csv(write(tmp_path, "b,a\n1,2\n"), {"a": pl.Int64, "b": pl.Int64})
    assert frame.columns == ["b", "a"]


def test_read_csv_undeclared_column(tmp_path: Path) -> None:
    frame = read_csv(write(tmp_path, "x,y\n1,a\n"), {"x": pl.Int64})
    assert frame.rows() == [(1, "a")]


def test_read_csv_missing_column(tmp_path: Path) -> None:
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match=r"day"):
        read_csv(write(tmp_path, "x\n1\n"), {"day": pl.Date})


def test_read_csv_invalid_number(tmp_path: Path) -> None:
    with pytest.raises(pl.exceptions.ComputeError, match=r"could not parse"):
        read_csv(write(tmp_path, "x\n1.5\n"), {"x": pl.Int64})


def test_read_csv_invalid_boolean(tmp_path: Path) -> None:
    with pytest.raises(pl.exceptions.ComputeError, match=r"could not parse"):
        read_csv(write(tmp_path, "x\nyes\n"), {"x": pl.Boolean})


@pytest.mark.parametrize(
    ("dtype", "text"),
    [
        (pl.Enum(["a"]), "b"),
        (pl.Date, "14/08/2013"),
        (pl.Time, "6h03"),
        (pl.Datetime("us"), "2013-08-13T06:03"),
    ],
)
def test_read_csv_invalid_value(tmp_path: Path, dtype: Any, text: str) -> None:
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"conversion"):
        read_csv(write(tmp_path, f"x\n{text}\n"), {"x": dtype})
