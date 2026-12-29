from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from typing import Any

import polars as pl
import pytest

from xaidata.core import CheckReport, CheckResult, Column, DatasetInfo
from xaidata.core.check import (
    _check_columns,
    _check_levels,
    _check_rows,
    _check_targets,
    _describe_level_problem,
    check_frame,
)

INFO = DatasetInfo(
    name="fake",
    license="CC0 1.0",
    targets=("y",),
    columns={
        "x": Column(pl.Int64, "numerical"),
        "y": Column(pl.Int64, "categorical", levels=(0, 1), positive_class=1),
    },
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


#####################################################
#     Tests for CheckReport.describe_failures     #
#####################################################


@pytest.mark.parametrize("results", [(), (PASSED,)])
def test_check_report_describe_failures_none(results: tuple[CheckResult, ...]) -> None:
    assert CheckReport("fake", results).describe_failures() == ""


def test_check_report_describe_failures() -> None:
    report = CheckReport("fake", (FAILED_ROWS, PASSED, FAILED_TARGETS))
    assert report.describe_failures() == (
        "The data of 'fake' does not pass the checks (rows: 1, expected 2; targets: y: missing)"
    )


#################################
#     Tests for check_frame     #
#################################


def test_check_frame_valid() -> None:
    frame = pl.DataFrame({"x": [1, None], "y": [0, 1]})
    assert check_frame(frame, INFO) == CheckReport(
        "fake",
        (
            CheckResult("rows", passed=True, detail="2"),
            CheckResult("columns", passed=True),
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
            CheckResult("columns", passed=False, detail="missing ['y']; x: String, expected Int64"),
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


@pytest.mark.parametrize("frame", [pl.LazyFrame({"x": [1], "y": [0]}), {"x": [1]}, None])
def test_check_frame_frame_not_a_dataframe(frame: Any) -> None:
    with pytest.raises(TypeError, match=r"frame must be an instance of DataFrame"):
        check_frame(frame, INFO)


@pytest.mark.parametrize("info", ["fake", {}, None])
def test_check_frame_info_not_a_dataset_info(info: Any) -> None:
    with pytest.raises(TypeError, match=r"info must be an instance of DatasetInfo"):
        check_frame(pl.DataFrame({"x": [1]}), info)


def test_check_frame_frame_without_column() -> None:
    report = check_frame(pl.DataFrame(), INFO)
    failed = [result.name for result in report.results if not result.passed]
    assert failed == ["rows", "columns", "targets", "levels"]


@pytest.mark.parametrize(
    ("data", "detail", "targets_detail", "levels_detail"),
    [
        ({"y": [0, 1]}, "missing ['x']", "", ""),
        ({"x": [1, 2], "y": [0, 1], "z": [1, 2]}, "unexpected ['z']", "", ""),
        ({"x": ["1", "2"], "y": [0, 1]}, "x: String, expected Int64", "", ""),
        ({"y": [0, 1], "x": [1, 2]}, "in another order", "", ""),
        (
            {"x": [1, 2], "y": [0.0, 1.0]},
            "y: Float64, expected Int64",
            "",
            "y: Float64, expected Int64",
        ),
    ],
)
def test_check_frame_other_schema(
    data: dict[str, list[Any]], detail: str, targets_detail: str, levels_detail: str
) -> None:
    assert check_frame(pl.DataFrame(data), INFO) == CheckReport(
        "fake",
        (
            CheckResult("rows", passed=True, detail="2"),
            CheckResult("columns", passed=False, detail=detail),
            CheckResult("targets", passed=not targets_detail, detail=targets_detail),
            CheckResult("levels", passed=not levels_detail, detail=levels_detail),
        ),
    )


def make_info(dtype: type[pl.DataType] = pl.Int64, **kwargs: Any) -> DatasetInfo:
    defaults: dict[str, Any] = {
        "license": "CC0 1.0",
        "name": "fake",
        "columns": {"x": Column(dtype, "numerical")},
    }
    return DatasetInfo(**(defaults | kwargs))


@pytest.mark.parametrize("dtype", [pl.Datetime("ms"), pl.Datetime("us", "UTC")])
def test_check_frame_another_datetime(dtype: pl.DataType) -> None:
    info = DatasetInfo(
        license="CC0 1.0", name="toy", columns={"x": Column(pl.Datetime, "numerical")}
    )
    frame = pl.DataFrame({"x": [datetime(2020, 1, 1, tzinfo=UTC)]}, schema={"x": dtype})
    assert not check_frame(frame, info).passed


#################################
#     Tests for _check_rows     #
#################################


@pytest.mark.parametrize(
    ("height", "num_rows", "detail"), [(2, 2, "2"), (3, None, "3"), (1000, 1000, "1,000")]
)
def test_check_rows_passed(height: int, num_rows: int | None, detail: str) -> None:
    info = make_info(num_rows=num_rows)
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
    info = make_info(num_rows=num_rows)
    frame = pl.DataFrame({"x": range(height)}, schema={"x": pl.Int64})
    assert _check_rows(frame, info) == CheckResult("rows", passed=False, detail=detail)


####################################
#     Tests for _check_columns     #
####################################


def test_check_columns_passed() -> None:
    frame = pl.DataFrame({"x": [1], "y": [0]})
    assert _check_columns(frame, INFO) == CheckResult("columns", passed=True)


def test_check_columns_failed() -> None:
    frame = pl.DataFrame({"x": ["1"], "y": [0.0]})
    assert _check_columns(frame, INFO) == CheckResult(
        "columns",
        passed=False,
        detail="x: String, expected Int64; y: Float64, expected Int64",
    )


####################################
#     Tests for _check_targets     #
####################################


def make_target_info(dtype: type[pl.DataType]) -> DatasetInfo:
    return make_info(targets=("y",), columns={"y": Column(dtype, "numerical")})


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
    info = make_info(pl.Float64)
    assert _check_targets(pl.DataFrame({"x": [float("nan")]}), info).passed


###################################
#     Tests for _check_levels     #
###################################


def test_check_levels_passed() -> None:
    frame = pl.DataFrame({"y": [0, 1]})
    assert _check_levels(frame, INFO) == CheckResult("levels", passed=True)


def test_check_levels_failed() -> None:
    info = make_info(
        columns={
            "a": Column(pl.Int64, "categorical", levels=(0, 1)),
            "b": Column(pl.Int64, "categorical", levels=(0, 1)),
        }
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
        (Column(pl.Int64, "categorical", levels=(0, 1)), [0, 1, None]),
        (Column(pl.Int64, "categorical", levels=(0, 1), missing_codes=(-9,)), [0, -9]),
        (Column(pl.Int64, "categorical", levels=(0, 1)), [None, None]),
        (Column(pl.Int64, "categorical", levels=(0, 1)), []),
        (Column(pl.String, "categorical", levels=("a", "b")), ["b", "a"]),
        (Column(pl.Enum(["a", "b"]), "categorical"), ["a"]),
    ],
)
def test_describe_level_problem_none(column: Column, values: list[object]) -> None:
    frame = pl.DataFrame({"x": values}, schema={"x": column.dtype})
    assert _describe_level_problem(frame, "x", column) == ""


@pytest.mark.parametrize(
    ("column", "values", "problem"),
    [
        (
            Column(pl.Int64, "categorical", levels=(1, 2)),
            [0, 1],
            "x: 1 values outside the levels (1, 2)",
        ),
        (
            Column(pl.Int64, "categorical", levels=(0, 1), missing_codes=(-9,)),
            [-8, 1],
            "x: 1 values outside the levels (0, 1)",
        ),
        (
            Column(pl.String, "categorical", levels=("a", "b")),
            ["c"],
            "x: 1 values outside the levels ('a', 'b')",
        ),
        (
            Column(pl.Float64, "categorical", levels=(0.0, 1.0)),
            [float("nan")],
            "x: 1 values outside the levels (0.0, 1.0)",
        ),
    ],
)
def test_describe_level_problem(column: Column, values: list[object], problem: str) -> None:
    frame = pl.DataFrame({"x": values}, schema={"x": column.dtype})
    assert _describe_level_problem(frame, "x", column) == problem


def test_describe_level_problem_missing_column() -> None:
    column = Column(pl.Int64, "categorical", levels=(0, 1))
    assert _describe_level_problem(pl.DataFrame(), "x", column) == "x: missing"


@pytest.mark.parametrize(
    "column",
    [Column(pl.Int64, "categorical", levels=(0, 1)), Column(pl.Enum(["a", "b"]), "categorical")],
)
def test_describe_level_problem_other_type(column: Column) -> None:
    frame = pl.DataFrame({"x": ["a"]})
    assert _describe_level_problem(frame, "x", column).startswith("x: String, expected ")


def test_describe_level_problem_cannot_compare() -> None:
    # ``polars`` cannot look for objects in a list.
    column = Column(pl.Object, "categorical", levels=(1, 2))
    frame = pl.Series("x", [1], dtype=pl.Object).to_frame()
    assert _describe_level_problem(frame, "x", column) == "x: cannot compare Object with the levels"


def test_describe_level_problem_integer_levels_of_a_float_column() -> None:
    column = Column(pl.Float64, "categorical", levels=(0, 1), missing_codes=(-9.5,))
    frame = pl.DataFrame({"x": [0.0, 1.0, -9.5]})
    assert _describe_level_problem(frame, "x", column) == ""
