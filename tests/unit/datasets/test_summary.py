from __future__ import annotations

from datetime import date
from io import StringIO

import polars as pl
import pytest
from rich.console import Console, Group

from xaidata.datasets.metadata import ColumnType, TaskType
from xaidata.datasets.summary import _format_range, _format_task, make_summary


def render(summary: Group) -> str:
    stream = StringIO()
    Console(file=stream, width=200).print(summary)
    return stream.getvalue()


def get_row(output: str, name: str) -> list[str]:
    line = next(line for line in output.splitlines() if f" {name} " in line)
    return [cell.strip() for cell in line.split("│")[1:-1]]


##################################
#     Tests for make_summary     #
##################################


def test_make_summary_header() -> None:
    frame = pl.DataFrame({"age": list(range(1000)), "label": [0] * 1000})
    output = render(make_summary(frame, target_names=("label",), license_info="CC0 [1.0]"))
    assert "1,000 rows, 2 columns" in output
    assert "targets: label" in output
    assert "license: CC0 [1.0]" in output
    assert "may be inaccurate or out of date" in output


def test_make_summary_column() -> None:
    frame = pl.DataFrame({"age": [30, None, 20, 30]})
    output = render(make_summary(frame, target_names=(), license_info="CC0"))
    assert get_row(output, "age") == ["age", "Int64", "", "1", "1", "2", "20", "30"]


def test_make_summary_string_values_are_not_shown() -> None:
    frame = pl.DataFrame({"name": ["alice", "bob"]})
    output = render(make_summary(frame, target_names=(), license_info="CC0"))
    assert get_row(output, "name") == ["name", "String", "", "0", "0", "2", "", ""]
    assert "alice" not in output


def test_make_summary_name_with_brackets() -> None:
    frame = pl.DataFrame({"[bold]x": [1]})
    output = render(make_summary(frame, target_names=(), license_info="CC0"))
    assert "[bold]x" in output


def test_make_summary_no_row() -> None:
    frame = pl.DataFrame(schema={"x": pl.Int64})
    output = render(make_summary(frame, target_names=(), license_info="CC0"))
    assert get_row(output, "x") == ["x", "Int64", "", "0", "0", "0", "", ""]


def test_make_summary_column_type() -> None:
    frame = pl.DataFrame({"age": [30]})
    output = render(
        make_summary(
            frame,
            target_names=(),
            license_info="CC0",
            column_types={"age": ColumnType.NUMERICAL},
        )
    )
    assert get_row(output, "age")[2] == "numerical"


def test_make_summary_missing_values() -> None:
    frame = pl.DataFrame({"age": [30, -9, None]})
    output = render(
        make_summary(frame, target_names=(), license_info="CC0", missing_values={"age": (-9,)})
    )
    assert get_row(output, "age")[3:5] == ["1", "2"]


def test_make_summary_task() -> None:
    frame = pl.DataFrame({"y": [1, 0, 1]})
    output = render(
        make_summary(
            frame,
            target_names=("y",),
            license_info="CC0",
            tasks={"y": TaskType.BINARY_CLASSIFICATION},
        )
    )
    assert "task of y: binary_classification (0: 1, 1: 2)" in output


##################################
#     Tests for _format_task     #
##################################


@pytest.mark.parametrize(
    ("values", "task", "expected"),
    [
        ([1.5, 2.0], TaskType.REGRESSION, "task of y: regression"),
        ([0, 1], TaskType.ORDINAL_REGRESSION, "task of y: ordinal_regression"),
        (
            ["b", "a", "b"],
            TaskType.MULTICLASS_CLASSIFICATION,
            "task of y: multiclass_classification (a: 1, b: 2)",
        ),
        (
            [0] * 1000,
            TaskType.BINARY_CLASSIFICATION,
            "task of y: binary_classification (0: 1,000)",
        ),
    ],
)
def test_format_task(values: list[object], task: TaskType, expected: str) -> None:
    assert _format_task(pl.Series("y", values), task).plain == expected


###################################
#     Tests for _format_range     #
###################################


@pytest.mark.parametrize(
    ("series", "expected"),
    [
        (pl.Series([3, None, -1]), ("-1", "3")),
        (pl.Series([0.123456789, 2.0]), ("0.123457", "2")),
        (pl.Series([date(2020, 2, 1), date(2019, 1, 1)]), ("2019-01-01", "2020-02-01")),
        (pl.Series(["a", "b"]), ("", "")),
        (pl.Series([None, None], dtype=pl.Int64), ("", "")),
        (pl.Series([], dtype=pl.Float64), ("", "")),
    ],
)
def test_format_range(series: pl.Series, expected: tuple[str, str]) -> None:
    assert _format_range(series) == expected


def test_format_task_target_named_count() -> None:
    line = _format_task(pl.Series("count", [1, 0, 1]), TaskType.BINARY_CLASSIFICATION)
    assert line.plain == "task of count: binary_classification (0: 1, 1: 2)"
