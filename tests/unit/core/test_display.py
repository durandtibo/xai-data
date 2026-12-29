from __future__ import annotations

import re
from dataclasses import replace
from datetime import date

import polars as pl
import pytest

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


def get_row(output: str, name: str) -> list[str]:
    lines = output.splitlines()
    ruler = next(i for i, line in enumerate(lines) if line.startswith("-"))
    spans = [match.span() for match in re.finditer(r"-+", lines[ruler])]
    for line in lines[ruler + 1 :]:
        cells = [line[start:end].strip() for start, end in spans]
        if name in cells:
            return cells
    msg = f"No row {name!r}"
    raise ValueError(msg)


def summarize(
    frame: pl.DataFrame,
    *,
    targets: tuple[str, ...] = (),
    license_info: str = "CC0",
    columns: dict[str, Column] | None = None,
) -> str:
    declared = {name: Column(dtype, "numerical") for name, dtype in frame.schema.items()} | (
        columns or {}
    )
    info = DatasetInfo(license=license_info, name="toy", targets=targets, columns=declared)
    return make_summary(RawData(frame, info))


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


@pytest.mark.parametrize(
    ("values", "count"),
    [
        ([], "0"),
        ([1, 2, 3], "0"),
        ([1, 2, 1], "1"),
        ([1, 1, 1, 2, 2], "3"),
        ([1] * 1002, "1,001"),
    ],
)
def test_make_summary_duplicated_rows(values: list[int], count: str) -> None:
    output = summarize(pl.DataFrame({"x": values}, schema={"x": pl.Int64}))
    assert f"\nduplicated rows: {count}\n" in output


def test_make_summary_duplicated_rows_compares_every_column() -> None:
    output = summarize(pl.DataFrame({"x": [1, 1, 1], "y": [1, 2, 2]}))
    assert "\nduplicated rows: 1\n" in output


def test_make_summary_duplicated_rows_with_nulls_and_nans() -> None:
    frame = pl.DataFrame({"x": [None, None, float("nan"), float("nan")]})
    assert "\nduplicated rows: 2\n" in summarize(frame)


def test_make_summary_column() -> None:
    output = summarize(pl.DataFrame({"age": [30, None, 20, 30]}))
    assert get_row(output, "age") == ["age", "Int64", "numerical", "1", "1", "2", "20", "30"]


def test_make_summary_string_values_are_not_shown() -> None:
    output = summarize(pl.DataFrame({"name": ["alice", "bob"]}))
    assert get_row(output, "name") == ["name", "String", "numerical", "0", "0", "2", "", ""]
    assert "alice" not in output


def test_make_summary_name_with_brackets() -> None:
    assert "[bold]x" in summarize(pl.DataFrame({"[bold]x": [1]}))


def test_make_summary_no_row() -> None:
    output = summarize(pl.DataFrame(schema={"x": pl.Int64}))
    assert get_row(output, "x") == ["x", "Int64", "numerical", "0", "0", "0", "", ""]


def test_make_summary_column_type() -> None:
    frame = pl.DataFrame({"age": [30]})
    output = summarize(frame, columns={"age": Column(pl.Int64, type="numerical")})
    assert get_row(output, "age")[2] == "numerical"


def test_make_summary_missing_values() -> None:
    frame = pl.DataFrame({"age": [30, -9, None]})
    output = summarize(frame, columns={"age": Column(pl.Int64, "numerical", missing_codes=(-9,))})
    assert get_row(output, "age")[3:5] == ["1", "2"]


def test_make_summary_task() -> None:
    column = Column(pl.Int64, type="categorical", levels=(0, 1))
    output = summarize(pl.DataFrame({"y": [1, 0, 1]}), targets=("y",), columns={"y": column})
    assert "task of y: binary_classification (0: 1, 1: 2)" in output


def test_make_summary_column_headers() -> None:
    output = summarize(pl.DataFrame({"age": [30]}))
    header = next(line for line in output.splitlines() if "nulls" in line)
    assert re.split(r" {2,}", header.strip()) == [
        "column",
        "type",
        "column type",
        "nulls",
        "missing",
        "distinct",
        "min",
        "max",
    ]


def test_make_summary() -> None:
    frame = pl.DataFrame({"age": [30, None, 2000], "y": [1, 0, 1]})
    info = DatasetInfo(
        license="CC0",
        name="toy",
        source="https://example.com",
        targets=("y",),
        columns={
            "age": Column(pl.Int64, "numerical"),
            "y": Column(pl.Int64, type="categorical", levels=(0, 1)),
        },
    )
    assert make_summary(RawData(frame, info)) == (
        "3 rows, 2 columns\n"
        "duplicated rows: 0\n"
        "targets: y\n"
        "task of y: binary_classification (0: 1, 1: 2)\n"
        "license: CC0\n"
        "source: https://example.com\n"
        "The license may be inaccurate or out of date: check the original source.\n"
        "column  type   column type  nulls  missing  distinct  min   max\n"
        "------  -----  -----------  -----  -------  --------  ---  ----\n"
        "age     Int64  numerical        1        1         2   30  2000\n"
        "y       Int64  categorical      0        0         2    0     1"
    )


def test_make_summary_does_not_change_the_frame() -> None:
    info = DatasetInfo(license="CC0", name="toy", columns={"x": Column(pl.Int64, "numerical")})
    raw = RawData(pl.DataFrame({"x": [-9, 1]}), info)
    make_summary(raw)
    assert raw.frame["x"].to_list() == [-9, 1]


def test_make_summary_boolean_has_no_range() -> None:
    output = summarize(pl.DataFrame({"flag": [True, False]}))
    assert get_row(output, "flag") == ["flag", "Boolean", "numerical", "0", "0", "2", "", ""]


def test_make_summary_all_null_column() -> None:
    output = summarize(pl.DataFrame({"x": [None, None]}))
    assert get_row(output, "x") == ["x", "Null", "numerical", "2", "2", "0", "", ""]


def test_make_summary_list_column() -> None:
    output = summarize(pl.DataFrame({"x": [[1], [2], None]}))
    assert get_row(output, "x") == ["x", "List", "numerical", "1", "1", "2", "", ""]


###################################
#     Tests for make_overview     #
###################################


def test_make_overview_row() -> None:
    output = make_overview([INFO])
    assert get_row(output, "toy") == ["toy", "1,000", "1", "1", "y: regression"]


def test_make_overview_does_not_count_redundant_columns() -> None:
    columns = dict(INFO.columns) | {
        "copy": Column(pl.Int64, "numerical", roles=("redundant", "leakage"))
    }
    output = make_overview([replace(INFO, columns=columns)])
    assert get_row(output, "toy") == ["toy", "1,000", "1", "1", "y: regression"]


def test_make_overview_license() -> None:
    assert "license of toy: CC0 [1.0]" in make_overview([INFO])


def test_make_overview_notice() -> None:
    assert "may be inaccurate or out of date" in make_overview([])


def test_make_overview_unknown_number_of_rows() -> None:
    output = make_overview([replace(INFO, num_rows=None)])
    assert get_row(output, "toy")[1] == ""


@pytest.mark.parametrize("name", list_datasets())
def test_make_overview_has_every_dataset(name: str) -> None:
    infos = (get_dataset_class(dataset).info for dataset in list_datasets())
    assert get_row(make_overview(infos), name)[0] == name


def test_make_overview() -> None:
    first = DatasetInfo(
        name="toy",
        license="CC0",
        source="https://example.com",
        targets=("y",),
        num_rows=1000,
        columns={"x": Column(pl.Int64, "numerical"), "y": Column(pl.Int64, type="numerical")},
    )
    second = DatasetInfo(name="other", license="MIT", columns={"x": Column(pl.Int64, "numerical")})
    assert make_overview([first, second]) == (
        "The licenses may be inaccurate or out of date: check the original sources.\n"
        "dataset   rows  features  leaking  tasks\n"
        "-------  -----  --------  -------  -------------\n"
        "toy      1,000         1        0  y: regression\n"
        "other                  1        0\n"
        "license of toy: CC0\n"
        "source of toy: https://example.com\n"
        "license of other: MIT"
    )


##################################
#     Tests for _format_type     #
##################################


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        (Column(pl.Int64), ""),
        (Column(pl.Int64, type="mixed"), "mixed"),
        (Column(pl.Int64, roles=("identifier",)), ""),
        (Column(pl.Int64, roles=("identifier", "redundant")), ""),
        (Column(pl.Int64, type="ordinal", roles=("redundant",)), "ordinal"),
        (Column(pl.Int64, roles=("date", "sensitive")), ""),
        (Column(pl.Int64, roles=("text",)), ""),
        (Column(pl.Int64, type="numerical", roles=("date",)), "numerical"),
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
    assert _format_task(pl.Series("y", values), task) == expected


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
    assert line == "task of count: binary_classification (0: 1, 1: 2)"


@pytest.mark.parametrize(("source", "expected"), [("https://example.com", True), (None, False)])
def test_make_summary_source(source: str | None, expected: bool) -> None:
    info = DatasetInfo(
        license="CC0 1.0", name="toy", columns={"x": Column(pl.Int64, "numerical")}, source=source
    )
    raw = RawData(pl.DataFrame({"x": [1]}), info)
    assert ("source: https://example.com" in make_summary(raw)) == expected


def test_make_overview_source() -> None:
    info = replace(INFO, source="https://example.com/[a]")
    assert "source of toy: https://example.com/[a]" in make_overview([info])


def test_make_overview_without_source() -> None:
    output = make_overview([INFO])
    assert "source of" not in output


def test_make_overview_column_headers() -> None:
    header = next(line for line in make_overview([INFO]).splitlines() if "tasks" in line)
    assert header.split() == [
        "dataset",
        "rows",
        "features",
        "leaking",
        "tasks",
    ]


#######################################
#     Tests for make_check_report     #
#######################################


def render_check_report(*results: CheckResult) -> str:
    return make_check_report(CheckReport("toy", results))


def test_make_check_report_passed_check() -> None:
    output = render_check_report(CheckResult("rows", passed=True, detail="1"))
    assert "✓  rows   1" in output


def test_make_check_report_failed_check() -> None:
    output = render_check_report(CheckResult("rows", passed=False, detail="1, expected 2"))
    assert "✗  rows   1, expected 2" in output


def test_make_check_report_title() -> None:
    output = render_check_report(
        CheckResult("rows", passed=True), CheckResult("levels", passed=False)
    )
    assert output.startswith("toy: 1 of 2 checks passed\n")


def test_make_check_report_brackets() -> None:
    output = render_check_report(CheckResult("[bold]", passed=False, detail="[red]x[/red]"))
    assert "✗  [bold]  [red]x[/red]" in output


def test_make_check_report_no_result() -> None:
    assert render_check_report().startswith("toy: 0 of 0 checks passed\n")
