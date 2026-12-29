r"""Contain the checks of the frame of a dataset.

The same checks are used to refuse the data of a dataset and to report
what was verified.
"""

from __future__ import annotations

__all__ = ["CheckReport", "CheckResult", "check_frame"]

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from xaidata.core.display import make_check_report
from xaidata.utils.dtype import describe_schema_differences

if TYPE_CHECKING:
    from xaidata.core.info import Column, DatasetInfo


logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CheckResult:
    r"""The result of one check.

    Args:
        name: The name of the check, such as ``"rows"``.
        passed: Indicate if the check passed.
        detail: What was found, and what was expected if the check
            failed. It gives names, types and counts, never a value of
            the data.

    Example:
        ```pycon
        >>> from xaidata.core import CheckResult
        >>> CheckResult("rows", passed=False, detail="1, expected 2").passed
        False

        ```
    """

    name: str
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class CheckReport:
    r"""The results of the checks of the data of a dataset.

    Args:
        dataset: The name of the dataset.
        results: The result of each check.

    Example:
        ```pycon
        >>> from xaidata.core import CheckReport, CheckResult
        >>> report = CheckReport("toy", (CheckResult("rows", passed=True, detail="1"),))
        >>> report.passed
        True

        ```
    """

    dataset: str
    results: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool:
        r"""Indicate if all the checks passed.

        Example:
            ```pycon
            >>> from xaidata.core import CheckReport, CheckResult
            >>> CheckReport("toy", (CheckResult("rows", passed=False),)).passed
            False

            ```
        """
        return all(result.passed for result in self.results)

    def describe_failures(self) -> str:
        r"""Describe the checks that failed.

        Returns:
            A message with the name of the dataset and the name and the
                detail of every failed check, or an empty string if all
                the checks passed.

        Example:
            ```pycon
            >>> from xaidata.core import CheckReport, CheckResult
            >>> report = CheckReport("toy", (CheckResult("rows", passed=False, detail="0"),))
            >>> report.describe_failures()
            "The data of 'toy' does not pass the checks (rows: 0)"

            ```
        """
        failures = "; ".join(
            f"{result.name}: {result.detail}" for result in self.results if not result.passed
        )
        if not failures:
            return ""
        return f"The data of {self.dataset!r} does not pass the checks ({failures})"

    def raise_if_failed(self) -> None:
        r"""Raise an error if a check failed.

        Raises:
            RuntimeError: if a check failed, with the message of
                ``describe_failures``.

        Example:
            ```pycon
            >>> from xaidata.core import CheckReport, CheckResult
            >>> CheckReport("toy", (CheckResult("rows", passed=True),)).raise_if_failed()

            ```
        """
        if not self.passed:
            raise RuntimeError(self.describe_failures())

    def show(self) -> None:
        r"""Log the report, see ``make_check_report``.

        The report is logged at the ``INFO`` level, as one record, so
        nothing is shown if ``logging`` is not configured.

        Example:
            ```pycon
            >>> from xaidata.core import CheckReport, CheckResult
            >>> report = CheckReport("toy", (CheckResult("rows", passed=True, detail="1"),))
            >>> report.show()

            ```
        """
        logger.info("\n%s", make_check_report(self))


def check_frame(frame: pl.DataFrame, info: DatasetInfo) -> CheckReport:
    r"""Check that a frame is the one that a dataset declares.

    A dataset runs these checks before a frame is saved and after it is
    loaded. Every check runs, whatever the others gave, and a check that
    cannot run fails. The report has these results, in this order:

    - ``rows``: there is at least one row, and ``info.num_rows`` rows
      if it is declared.
    - ``columns``: the names, types and order of the columns are the
      ones of ``info.schema``. The detail gives the missing columns, the
      unexpected ones, the wrong types or a wrong order.
    - ``targets``: each target is present, without null and without
      ``NaN``.
    - ``levels``: each column with ``levels`` is present, with its
      ``dtype`` and no value outside its levels. A null and a code of a
      missing value are accepted.

    Args:
        frame: The frame to check.
        info: The declaration of the dataset.

    Returns:
        The report. Nothing is raised for data that does not pass.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.core.check import check_frame
        >>> info = DatasetInfo(
        ...     name="toy", license="CC0 1.0", columns={"x": Column(pl.Int64, "numerical")}
        ... )
        >>> check_frame(pl.DataFrame({"x": [1]}), info).passed
        True

        ```
    """
    return CheckReport(
        dataset=info.name,
        results=(
            _check_rows(frame, info),
            _check_columns(frame, info),
            _check_targets(frame, info),
            _check_levels(frame, info),
        ),
    )


def _check_rows(frame: pl.DataFrame, info: DatasetInfo) -> CheckResult:
    r"""Check the number of rows.

    Args:
        frame: The frame to check.
        info: The declaration of the dataset.

    Returns:
        The result of the check.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.core.check import _check_rows
        >>> info = DatasetInfo(
        ...     license="CC0 1.0",
        ...     name="toy",
        ...     columns={"x": Column(pl.Int64, "numerical")},
        ...     num_rows=2,
        ... )
        >>> _check_rows(pl.DataFrame({"x": [1]}), info)
        CheckResult(name='rows', passed=False, detail='1, expected 2')

        ```
    """
    passed = frame.height > 0 and info.num_rows in (None, frame.height)
    detail = f"{frame.height:,}"
    if not passed:
        expected = "at least 1" if info.num_rows is None else f"{info.num_rows:,}"
        detail = f"{detail}, expected {expected}"
    return CheckResult("rows", passed=passed, detail=detail)


def _check_columns(frame: pl.DataFrame, info: DatasetInfo) -> CheckResult:
    r"""Check the names, the types and the order of the columns.

    Args:
        frame: The frame to check.
        info: The declaration of the dataset.

    Returns:
        The result of the check, with the detail of
            ``describe_schema_differences``.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.core.check import _check_columns
        >>> info = DatasetInfo(
        ...     license="CC0 1.0", name="toy", columns={"x": Column(pl.Int64, "numerical")}
        ... )
        >>> _check_columns(pl.DataFrame({"x": ["a"]}), info).detail
        'x: String, expected Int64'

        ```
    """
    detail = describe_schema_differences(frame.schema, info.schema)
    return CheckResult("columns", passed=not detail, detail=detail)


def _check_targets(frame: pl.DataFrame, info: DatasetInfo) -> CheckResult:
    r"""Check that the targets are present, without null and without
    ``NaN``.

    Args:
        frame: The frame to check.
        info: The declaration of the dataset.

    Returns:
        The result of the check.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.core.check import _check_targets
        >>> info = DatasetInfo(
        ...     license="CC0 1.0",
        ...     name="toy",
        ...     columns={"y": Column(pl.Float64, "numerical")},
        ...     targets=("y",),
        ... )
        >>> _check_targets(pl.DataFrame({"y": [1.0, None]}), info).detail
        'y: 1 null values'

        ```
    """
    problems = []
    for target in info.targets:
        if target not in frame.columns:
            problems.append(f"{target}: missing")
            continue
        series = frame[target]
        if series.null_count():
            problems.append(f"{target}: {series.null_count():,} null values")
        if series.dtype.is_float() and (count := series.is_nan().sum()):
            problems.append(f"{target}: {count:,} NaN values")
    detail = "; ".join(problems)
    return CheckResult("targets", passed=not detail, detail=detail)


def _check_levels(frame: pl.DataFrame, info: DatasetInfo) -> CheckResult:
    r"""Check that the columns with levels have no other value.

    Args:
        frame: The frame to check.
        info: The declaration of the dataset.

    Returns:
        The result of the check.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.core.check import _check_levels
        >>> info = DatasetInfo(
        ...     license="CC0 1.0",
        ...     name="toy",
        ...     columns={"y": Column(pl.Int64, "categorical", levels=(0, 1))},
        ... )
        >>> _check_levels(pl.DataFrame({"y": [1, 2]}), info).detail
        'y: 1 values outside the levels (0, 1)'

        ```
    """
    problems = [
        _describe_level_problem(frame, name, column)
        for name, column in info.columns.items()
        if column.levels is not None
    ]
    detail = "; ".join(problem for problem in problems if problem)
    return CheckResult("levels", passed=not detail, detail=detail)


def _describe_level_problem(frame: pl.DataFrame, name: str, column: Column) -> str:
    r"""Describe what is wrong with the values of a column with levels.

    A null and a code of a missing value are accepted. The type of a
    ``pl.Enum`` column already refuses the other values.

    Args:
        frame: The frame to check.
        name: The name of the column.
        column: The declaration of the column, which has ``levels``.

    Returns:
        The description, or an empty string if nothing is wrong. A
            column that is missing, or whose type does not allow the
            comparison with the levels, is a problem.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column
        >>> from xaidata.core.check import _describe_level_problem
        >>> _describe_level_problem(
        ...     pl.DataFrame(), "y", Column(pl.Int64, "categorical", levels=(0, 1))
        ... )
        'y: missing'

        ```
    """
    if name not in frame.columns:
        return f"{name}: missing"
    series = frame[name]
    if series.dtype != column.dtype:
        return describe_schema_differences({name: series.dtype}, {name: column.dtype})
    if isinstance(column.dtype, pl.Enum):
        return ""
    try:
        allowed = pl.Series((*(column.levels or ()), *column.missing_codes), dtype=series.dtype)
        count = (~series.drop_nulls().is_in(allowed.implode())).sum()
    except (TypeError, OverflowError, pl.exceptions.PolarsError):
        # The message of the error is not used: it can show a value of the data.
        return f"{name}: cannot compare {series.dtype.base_type()} with the levels"
    if not count:
        return ""
    return f"{name}: {count:,} values outside the levels {column.levels}"
