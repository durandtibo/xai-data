from __future__ import annotations

from dataclasses import replace
from datetime import date
from io import StringIO

import polars as pl
import pytest
from rich.console import Console, Group

from xaidata.core import CheckReport, CheckResult, Column, DatasetInfo, RawData
from xaidata.core.display import (
    _format_range,
    _format_task,
    _format_type,
    make_check_report,
    make_overview,
    make_summary,
)
from xaidata.core.info import TaskType
from xaidata.datasets import list_datasets
from xaidata.datasets.registry import get_dataset_class

INFO = DatasetInfo(
    name="toy",
    license="CC0 [1.0]",
    targets=("y",),
    columns={
        "id": Column(pl.Int64, roles=("identifier",)),
        "x": Column(pl.Float64, "numerical"),
        "leak": Column(pl.Int64, "numerical", roles=("leakage",)),
        "y": Column(pl.Int64, "numerical"),
    },
    num_rows=1000,
)


def render(group: Group) -> str:
    stream = StringIO()
    Console(file=stream, width=200).print(group)
    return stream.getvalue()


def get_row(output: str, name: str) -> list[str]:
    line = next(line for line in output.splitlines() if f" {name} " in line)
    return [cell.strip() for cell in line.split("│")[1:-1]]


def summarize(
    frame: pl.DataFrame,
    *,
    targets: tuple[str, ...] = (),
    license_info: str = "CC0",
    columns: dict[str, Column] | None = None,
) -> str:
    info = DatasetInfo(license=license_info, targets=targets, columns=columns or {})
    return render(make_summary(RawData(frame, info)))


##################################
#     Tests for make_summary     #
##################################


def test_make_summary_header() -> None:
    frame = pl.DataFrame({"age": list(range(1000)), "label": [0] * 1000})
    output = summarize(frame, targets=("label",), license_info="CC0 [1.0]")
    assert "1,000 rows, 2 columns" in output
    assert "targets: label" in output
    assert "license: CC0 [1.0]" in output
    assert "may be inaccurate or out of date" in output


def test_make_summary_column() -> None:
    output = summarize(pl.DataFrame({"age": [30, None, 20, 30]}))
    assert get_row(output, "age") == ["age", "Int64", "unknown", "1", "1", "2", "20", "30"]


def test_make_summary_string_values_are_not_shown() -> None:
    output = summarize(pl.DataFrame({"name": ["alice", "bob"]}))
    assert get_row(output, "name") == ["name", "String", "unknown", "0", "0", "2", "", ""]
    assert "alice" not in output


def test_make_summary_name_with_brackets() -> None:
    assert "[bold]x" in summarize(pl.DataFrame({"[bold]x": [1]}))


def test_make_summary_no_row() -> None:
    output = summarize(pl.DataFrame(schema={"x": pl.Int64}))
    assert get_row(output, "x") == ["x", "Int64", "unknown", "0", "0", "0", "", ""]


def test_make_summary_column_type() -> None:
    frame = pl.DataFrame({"age": [30]})
    output = summarize(frame, columns={"age": Column(type="numerical")})
    assert get_row(output, "age")[2] == "numerical"


def test_make_summary_missing_values() -> None:
    frame = pl.DataFrame({"age": [30, -9, None]})
    output = summarize(frame, columns={"age": Column(missing_codes=(-9,))})
    assert get_row(output, "age")[3:5] == ["1", "2"]


def test_make_summary_task() -> None:
    column = Column(type="categorical", levels=(0, 1))
    output = summarize(pl.DataFrame({"y": [1, 0, 1]}), targets=("y",), columns={"y": column})
    assert "task of y: binary_classification (0: 1, 1: 2)" in output


def test_make_summary_column_headers() -> None:
    output = summarize(pl.DataFrame({"age": [30]}))
    header = next(line for line in output.splitlines() if "nulls" in line)
    assert [cell.strip() for cell in header.split("┃")[1:-1]] == [
        "column",
        "type",
        "column type",
        "nulls",
        "missing",
        "distinct",
        "min",
        "max",
    ]


###################################
#     Tests for make_overview     #
###################################


def test_make_overview_row() -> None:
    output = render(make_overview([INFO]))
    assert get_row(output, "toy") == ["toy", "1,000", "2", "1", "y: regression"]


def test_make_overview_license() -> None:
    assert "license of toy: CC0 [1.0]" in render(make_overview([INFO]))


def test_make_overview_notice() -> None:
    assert "may be inaccurate or out of date" in render(make_overview([]))


def test_make_overview_unknown_number_of_rows() -> None:
    output = render(make_overview([replace(INFO, num_rows=None)]))
    assert get_row(output, "toy")[1] == ""


@pytest.mark.parametrize("name", list_datasets())
def test_make_overview_has_every_dataset(name: str) -> None:
    infos = (get_dataset_class(dataset).info for dataset in list_datasets())
    assert f" {name} " in render(make_overview(infos))


##################################
#     Tests for _format_type     #
##################################


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        (Column(), "unknown"),
        (Column(roles=("sensitive",)), "unknown"),
        (Column(roles=("identifier",)), ""),
        (Column(roles=("date", "sensitive")), ""),
        (Column(roles=("text",)), ""),
        (Column(type="numerical", roles=("date",)), "numerical"),
    ],
)
def test_format_type(column: Column, expected: str) -> None:
    assert _format_type(column) == expected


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


@pytest.mark.parametrize(("source", "expected"), [("https://example.com", True), (None, False)])
def test_make_summary_source(source: str | None, expected: bool) -> None:
    raw = RawData(pl.DataFrame({"x": [1]}), DatasetInfo(license="CC0 1.0", source=source))
    stream = StringIO()
    Console(file=stream, width=200).print(make_summary(raw))
    assert ("source: https://example.com" in stream.getvalue()) == expected


def test_make_overview_source() -> None:
    info = DatasetInfo(name="toy", license="CC0 1.0", source="https://example.com/[a]")
    stream = StringIO()
    Console(file=stream, width=200).print(make_overview([info]))
    assert "source of toy: https://example.com/[a]" in stream.getvalue()


def test_make_overview_without_source() -> None:
    stream = StringIO()
    Console(file=stream, width=200).print(
        make_overview([DatasetInfo(name="toy", license="CC0 1.0")])
    )
    assert "source of" not in stream.getvalue()


def test_make_overview_column_headers() -> None:
    header = next(line for line in render(make_overview([INFO])).splitlines() if "tasks" in line)
    assert [cell.strip() for cell in header.split("┃")[1:-1]] == [
        "dataset",
        "rows",
        "features",
        "leaking",
        "tasks",
    ]


def test_make_overview_without_name() -> None:
    output = render(make_overview([DatasetInfo(license="CC0 1.0")]))
    assert "license of None: CC0 1.0" in output


#######################################
#     Tests for make_check_report     #
#######################################


def render_check_report(*results: CheckResult, dataset: str | None = "toy") -> str:
    output = StringIO()
    Console(file=output, width=80).print(make_check_report(CheckReport(dataset, results)))
    return output.getvalue()


def test_make_check_report_passed_check() -> None:
    output = render_check_report(CheckResult("rows", passed=True, detail="1"))
    assert "│ ✓ │ rows  │ 1      │" in output


def test_make_check_report_failed_check() -> None:
    output = render_check_report(CheckResult("rows", passed=False, detail="1, expected 2"))
    assert "│ ✗ │ rows  │ 1, expected 2 │" in output


def test_make_check_report_title() -> None:
    output = render_check_report(
        CheckResult("rows", passed=True), CheckResult("levels", passed=False)
    )
    assert output.startswith("toy: 1 of 2 checks passed\n")


def test_make_check_report_without_dataset() -> None:
    output = render_check_report(CheckResult("rows", passed=True), dataset=None)
    assert output.startswith("1 of 1 checks passed\n")


def test_make_check_report_brackets() -> None:
    output = render_check_report(CheckResult("[bold]", passed=False, detail="[red]x[/red]"))
    assert "│ ✗ │ [bold] │ [red]x[/red] │" in output


def test_make_check_report_no_result() -> None:
    assert render_check_report().startswith("toy: 0 of 0 checks passed\n")
