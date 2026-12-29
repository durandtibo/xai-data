from __future__ import annotations

from datetime import date, datetime, time
from functools import partial
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from coola.equality import objects_are_equal

from xaidata.utils.csv import read_csv

if TYPE_CHECKING:
    from collections.abc import Callable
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


def test_read_csv_invalid_float(tmp_path: Path) -> None:
    with pytest.raises(pl.exceptions.ComputeError, match=r"could not parse"):
        read_csv(write(tmp_path, "x\nabc\n"), {"x": pl.Float64})


def test_read_csv_datetime_with_time_zone(tmp_path: Path) -> None:
    dtype = pl.Datetime("us", "Europe/Paris")
    frame = read_csv(write(tmp_path, "x\n2013-08-13 06:00:00\n"), {"x": dtype})
    # 06:00 UTC is 08:00 in Paris in summer.
    assert frame["x"].to_list() == [datetime(2013, 8, 13, 8, tzinfo=ZoneInfo("Europe/Paris"))]


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float64, pl.Boolean, pl.String])
def test_read_csv_column_not_in_the_file_is_ignored(tmp_path: Path, dtype: Any) -> None:
    frame = read_csv(write(tmp_path, "x\n1\n"), {"z": dtype})
    assert frame.columns == ["x"]


def test_read_csv_header_only(tmp_path: Path) -> None:
    schema = {"x": pl.Int64, "day": pl.Date}
    frame = read_csv(write(tmp_path, "x,day\n"), schema)
    assert objects_are_equal(frame, pl.DataFrame(schema=schema))


def test_read_csv_quoted_field_with_a_comma(tmp_path: Path) -> None:
    frame = read_csv(write(tmp_path, 'x,y\n"a,b",1\n'), {"x": pl.String, "y": pl.Int64})
    assert frame.rows() == [("a,b", 1)]


def test_read_csv_bytes() -> None:
    frame = read_csv(b"x,day\n007,2013-08-14\n", {"x": pl.String, "day": pl.Date})
    assert frame.rows() == [("007", date(2013, 8, 14))]


@pytest.fixture(params=["path", "bytes"])
def make_source(request: pytest.FixtureRequest, tmp_path: Path) -> Callable[[str], Path | bytes]:
    return str.encode if request.param == "bytes" else partial(write, tmp_path)


def test_read_csv_without_header(make_source: Callable[[str], Path | bytes]) -> None:
    schema = {"b": pl.String, "a": pl.Enum(["x"])}
    frame = read_csv(make_source("007,x\n"), schema, has_header=False)
    assert objects_are_equal(frame, pl.DataFrame({"b": ["007"], "a": ["x"]}, schema=schema))


@pytest.mark.parametrize("content", ["1,2,3\n", "1\n"])
def test_read_csv_without_header_wrong_first_line(
    make_source: Callable[[str], Path | bytes], content: str
) -> None:
    schema = {"x": pl.Int64, "y": pl.Int64}
    with pytest.raises(pl.exceptions.SchemaError, match=r"column names"):
        read_csv(make_source(content), schema, has_header=False)


def test_read_csv_without_header_too_many_values(
    make_source: Callable[[str], Path | bytes],
) -> None:
    with pytest.raises(pl.exceptions.ComputeError, match=r"found more fields than defined"):
        read_csv(make_source("1\n1,2\n"), {"x": pl.Int64}, has_header=False)


def test_read_csv_separator(make_source: Callable[[str], Path | bytes]) -> None:
    frame = read_csv(make_source("x;y\n1,5;2\n"), {"x": pl.String}, separator=";")
    assert frame.rows() == [("1,5", 2)]


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float64, pl.String, pl.Enum(["a"]), pl.Date])
def test_read_csv_null_values(make_source: Callable[[str], Path | bytes], dtype: Any) -> None:
    frame = read_csv(make_source("x\n?\n"), {"x": dtype}, null_values="?")
    assert frame["x"].to_list() == [None]


@pytest.mark.parametrize("value", ["no", 1, None])
def test_read_csv_has_header_not_a_bool(value: Any) -> None:
    with pytest.raises(TypeError, match=r"has_header must be an instance of bool"):
        read_csv(b"x\n1\n", {"x": pl.Int64}, has_header=value)
