from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import date
from io import StringIO

import polars as pl
import pytest
from rich.console import Console

from xaidata.core import CheckReport, CheckResult, Column, DatasetInfo
from xaidata.core.check import (
    _check_column_names,
    _check_column_types,
    _check_levels,
    _check_number_of_columns,
    _check_rows,
    _check_targets,
    _describe_level_problem,
    _describe_type_problem,
    check_frame,
)

INFO = DatasetInfo(
    name="fake",
    license="CC0 1.0",
    targets=("y",),
    columns={"x": Column(pl.Int64), "y": Column(pl.Int64, levels=(0, 1))},
    num_rows=2,
)

PASSED = CheckResult("rows", passed=True, detail="1")
FAILED_ROWS = CheckResult("rows", passed=False, detail="1, expected 2")
FAILED_TARGETS = CheckResult("targets", passed=False, detail="y: missing")

#################################
#     Tests for CheckResult     #
#################################


def test_check_result_default_detail() -> None:
    assert CheckResult("rows", passed=True).detail == ""


def test_check_result_frozen() -> None:
    with pytest.raises(FrozenInstanceError, match=r"cannot assign to field 'passed'"):
        PASSED.__setattr__("passed", False)


#################################
#     Tests for CheckReport     #
#################################


@pytest.mark.parametrize(
    ("results", "passed"),
    [((), True), ((PASSED,), True), ((FAILED_ROWS,), False), ((PASSED, FAILED_ROWS), False)],
)
def test_check_report_passed(results: tuple[CheckResult, ...], passed: bool) -> None:
    assert CheckReport("fake", results).passed is passed


def test_check_report_frozen() -> None:
    report = CheckReport("fake", (PASSED,))
    with pytest.raises(FrozenInstanceError, match=r"cannot assign to field 'results'"):
        report.__setattr__("results", ())


def test_check_report_raise_if_failed_passed() -> None:
    report = CheckReport("fake", (PASSED,))
    report.raise_if_failed()
    assert report.passed


def test_check_report_raise_if_failed_every_failure() -> None:
    report = CheckReport("fake", (FAILED_ROWS, PASSED, FAILED_TARGETS))
    with pytest.raises(
        RuntimeError,
        match=r"^The data of 'fake' does not pass the checks "
        r"\(rows: 1, expected 2; targets: y: missing\)$",
    ):
        report.raise_if_failed()


def test_check_report_raise_if_failed_without_name() -> None:
    with pytest.raises(RuntimeError, match=r"^The data does not pass the checks"):
        CheckReport(None, (FAILED_ROWS,)).raise_if_failed()


def test_check_report_show() -> None:
    output = StringIO()
    CheckReport("fake", (PASSED, FAILED_TARGETS)).show(console=Console(file=output, width=80))
    assert "fake: 1 of 2 checks passed" in output.getvalue()


def test_check_report_show_default_console(capsys: pytest.CaptureFixture[str]) -> None:
    CheckReport("fake", (PASSED,)).show()
    assert "fake: 1 of 1 checks passed" in capsys.readouterr().out


#################################
#     Tests for check_frame     #
#################################


def test_check_frame_valid() -> None:
    frame = pl.DataFrame({"x": [1, None], "y": [0, 1]})
    assert check_frame(frame, INFO) == CheckReport(
        "fake",
        (
            CheckResult("rows", passed=True, detail="2"),
            CheckResult("number of columns", passed=True, detail="2"),
            CheckResult("column names and order", passed=True),
            CheckResult("column types", passed=True),
            CheckResult("targets", passed=True),
            CheckResult("levels", passed=True),
        ),
    )


def test_check_frame_every_failure() -> None:
    # Each check runs, even if a column that it needs is missing.
    assert check_frame(pl.DataFrame({"x": ["secret"]}), INFO) == CheckReport(
        "fake",
        (
            CheckResult("rows", passed=False, detail="1, expected 2"),
            CheckResult("number of columns", passed=False, detail="1, expected 2"),
            CheckResult(
                "column names and order", passed=False, detail="missing ['y'], unexpected []"
            ),
            CheckResult(
                "column types",
                passed=False,
                detail="x: String, expected Int64; y: None, expected Int64",
            ),
            CheckResult("targets", passed=False, detail="y: missing"),
            CheckResult("levels", passed=False, detail="y: missing"),
        ),
    )


def test_check_frame_shows_no_value() -> None:
    report = check_frame(pl.DataFrame({"x": [1, 2], "y": [987654, 0]}), INFO)
    with pytest.raises(RuntimeError, match=r"^(?!.*987654).*levels: y: 1 values outside"):
        report.raise_if_failed()


def test_check_frame_does_not_change_the_frame() -> None:
    frame = pl.DataFrame({"x": [1, 2], "y": [0, 2]})
    check_frame(frame, INFO)
    assert frame.to_dicts() == [{"x": 1, "y": 0}, {"x": 2, "y": 2}]


#################################
#     Tests for _check_rows     #
#################################


@pytest.mark.parametrize(
    ("height", "num_rows", "detail"), [(2, 2, "2"), (3, None, "3"), (1000, 1000, "1,000")]
)
def test_check_rows_passed(height: int, num_rows: int | None, detail: str) -> None:
    info = DatasetInfo(license="CC0 1.0", num_rows=num_rows)
    frame = pl.DataFrame({"x": range(height)})
    assert _check_rows(frame, info) == CheckResult("rows", passed=True, detail=detail)


@pytest.mark.parametrize(
    ("height", "num_rows", "detail"),
    [
        (0, None, "0, expected at least 1"),
        (0, 2, "0, expected 2"),
        (100, 10459, "100, expected 10,459"),
    ],
)
def test_check_rows_failed(height: int, num_rows: int | None, detail: str) -> None:
    info = DatasetInfo(license="CC0 1.0", num_rows=num_rows)
    frame = pl.DataFrame({"x": range(height)}, schema={"x": pl.Int64})
    assert _check_rows(frame, info) == CheckResult("rows", passed=False, detail=detail)


##############################################
#     Tests for _check_number_of_columns     #
##############################################


def test_check_number_of_columns_passed() -> None:
    frame = pl.DataFrame({"a": [1], "b": [1]})
    assert _check_number_of_columns(frame, INFO) == CheckResult(
        "number of columns", passed=True, detail="2"
    )


@pytest.mark.parametrize("columns", [["x"], ["x", "y", "z"]])
def test_check_number_of_columns_failed(columns: list[str]) -> None:
    frame = pl.DataFrame({name: [1] for name in columns})
    result = _check_number_of_columns(frame, INFO)
    assert not result.passed
    assert result.detail == f"{len(columns)}, expected 2"


#########################################
#     Tests for _check_column_names     #
#########################################


def test_check_column_names_passed() -> None:
    frame = pl.DataFrame({"x": [1], "y": [0]})
    assert _check_column_names(frame, INFO) == CheckResult("column names and order", passed=True)


@pytest.mark.parametrize(
    ("columns", "detail"),
    [
        (["x"], "missing ['y'], unexpected []"),
        (["x", "y", "z"], "missing [], unexpected ['z']"),
        (["y", "x"], "in another order"),
    ],
)
def test_check_column_names_failed(columns: list[str], detail: str) -> None:
    frame = pl.DataFrame({name: [1] for name in columns})
    assert _check_column_names(frame, INFO) == CheckResult(
        "column names and order", passed=False, detail=detail
    )


#########################################
#     Tests for _check_column_types     #
#########################################


def test_check_column_types_passed() -> None:
    frame = pl.DataFrame({"y": [0], "x": [1]})
    assert _check_column_types(frame, INFO) == CheckResult("column types", passed=True)


def test_check_column_types_failed() -> None:
    frame = pl.DataFrame({"x": ["1"], "y": [0.0]})
    assert _check_column_types(frame, INFO) == CheckResult(
        "column types",
        passed=False,
        detail="x: String, expected Int64; y: Float64, expected Int64",
    )


############################################
#     Tests for _describe_type_problem     #
############################################


@pytest.mark.parametrize("column", [Column(pl.Int64), Column()])
def test_describe_type_problem_none(column: Column) -> None:
    assert _describe_type_problem("x", pl.Int64(), column) == ""


@pytest.mark.parametrize(
    ("dtype", "column", "problem"),
    [
        (pl.String(), Column(pl.Int64), "x: String, expected Int64"),
        (None, Column(pl.Int64), "x: None, expected Int64"),
        (None, Column(), "x: None, expected a column"),
        (pl.Enum(["secret"]), Column(pl.Int64), "x: Enum of 1 categories, expected Int64"),
    ],
)
def test_describe_type_problem(dtype: pl.DataType | None, column: Column, problem: str) -> None:
    assert _describe_type_problem("x", dtype, column) == problem


####################################
#     Tests for _check_targets     #
####################################


def make_target_info(dtype: type[pl.DataType]) -> DatasetInfo:
    return DatasetInfo(license="CC0 1.0", name="fake", targets=("y",), columns={"y": Column(dtype)})


@pytest.mark.parametrize(
    ("dtype", "values"), [(pl.Float64, [1.0, float("inf")]), (pl.String, ["NaN"])]
)
def test_check_targets_passed(dtype: type[pl.DataType], values: list[object]) -> None:
    result = _check_targets(pl.DataFrame({"y": values}), make_target_info(dtype))
    assert result == CheckResult("targets", passed=True)


@pytest.mark.parametrize(
    ("values", "detail"),
    [
        ([1.0, None], "y: 1 null values"),
        ([1.0, float("nan")], "y: 1 NaN values"),
        ([None, float("nan")], "y: 1 null values; y: 1 NaN values"),
    ],
)
def test_check_targets_failed(values: list[object], detail: str) -> None:
    result = _check_targets(pl.DataFrame({"y": values}), make_target_info(pl.Float64))
    assert result == CheckResult("targets", passed=False, detail=detail)


def test_check_targets_missing() -> None:
    result = _check_targets(pl.DataFrame({"x": [1]}), make_target_info(pl.Int64))
    assert result == CheckResult("targets", passed=False, detail="y: missing")


def test_check_targets_nan_in_a_feature() -> None:
    info = DatasetInfo(license="CC0 1.0", columns={"x": Column(pl.Float64)})
    assert _check_targets(pl.DataFrame({"x": [float("nan")]}), info).passed


###################################
#     Tests for _check_levels     #
###################################


def test_check_levels_passed() -> None:
    frame = pl.DataFrame({"y": [0, 1]})
    assert _check_levels(frame, INFO) == CheckResult("levels", passed=True)


def test_check_levels_failed() -> None:
    info = DatasetInfo(
        license="CC0 1.0",
        columns={"a": Column(pl.Int64, levels=(0, 1)), "b": Column(pl.Int64, levels=(0, 1))},
    )
    assert _check_levels(pl.DataFrame({"a": [2]}), info) == CheckResult(
        "levels", passed=False, detail="a: 1 values outside the levels (0, 1); b: missing"
    )


#############################################
#     Tests for _describe_level_problem     #
#############################################


@pytest.mark.parametrize(
    ("column", "values"),
    [
        (Column(pl.Int64, levels=(0, 1)), [0, 1, None]),
        (Column(pl.Int64, levels=(0, 1), missing_codes=(-9,)), [0, -9]),
        (Column(pl.Int64, levels=(0, 1)), [None, None]),
        (Column(pl.Int64, levels=(0, 1)), []),
        (Column(pl.String, levels=("a", "b")), ["b", "a"]),
        (Column(pl.Enum(["a", "b"])), ["a"]),
    ],
)
def test_describe_level_problem_none(column: Column, values: list[object]) -> None:
    frame = pl.DataFrame({"x": values}, schema={"x": column.dtype})
    assert _describe_level_problem(frame, "x", column) == ""


@pytest.mark.parametrize(
    ("column", "values", "problem"),
    [
        (Column(pl.Int64, levels=(1, 2)), [0, 1], "x: 1 values outside the levels (1, 2)"),
        (
            Column(pl.Int64, levels=(0, 1), missing_codes=(-9,)),
            [-8, 1],
            "x: 1 values outside the levels (0, 1)",
        ),
        (Column(pl.String, levels=("a", "b")), ["c"], "x: 1 values outside the levels ('a', 'b')"),
        (
            Column(pl.Float64, levels=(0.0, 1.0)),
            [float("nan")],
            "x: 1 values outside the levels (0.0, 1.0)",
        ),
    ],
)
def test_describe_level_problem(column: Column, values: list[object], problem: str) -> None:
    frame = pl.DataFrame({"x": values}, schema={"x": column.dtype})
    assert _describe_level_problem(frame, "x", column) == problem


def test_describe_level_problem_missing_column() -> None:
    column = Column(pl.Int64, levels=(0, 1))
    assert _describe_level_problem(pl.DataFrame(), "x", column) == "x: missing"


@pytest.mark.parametrize("column", [Column(pl.Int64, levels=(0, 1)), Column(pl.Enum(["a", "b"]))])
def test_describe_level_problem_other_type(column: Column) -> None:
    frame = pl.DataFrame({"x": ["a"]})
    assert _describe_level_problem(frame, "x", column).startswith("x: String, expected ")


def test_describe_level_problem_cannot_compare() -> None:
    frame = pl.DataFrame({"x": ["secret"]})
    problem = _describe_level_problem(frame, "x", Column(levels=(0, 1)))
    assert problem == "x: cannot compare String with the levels"


def test_describe_level_problem_integer_levels_of_a_float_column() -> None:
    column = Column(levels=(0, 1), missing_codes=(-9.5,))
    frame = pl.DataFrame({"x": [0.0, 1.0, -9.5]})
    assert _describe_level_problem(frame, "x", column) == ""


@pytest.mark.parametrize(
    ("series", "problem"),
    [
        (pl.Series("x", [date(2000, 1, 1)]), "x: cannot compare Date with the levels"),
        (pl.Series("x", [1], dtype=pl.Int8), "x: cannot compare Int8 with the levels"),
    ],
)
def test_describe_level_problem_levels_of_another_type(series: pl.Series, problem: str) -> None:
    column = Column(levels=("a", "b"))
    assert _describe_level_problem(series.to_frame(), "x", column) == problem
