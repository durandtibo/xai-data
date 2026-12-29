r"""Contain the checks of the frame of a dataset.

The same checks are used to refuse the data of a dataset and to report
what was verified.
"""

from __future__ import annotations

__all__ = ["CheckReport", "CheckResult", "check_frame"]

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl
from rich.console import Console

from xaidata.core.display import make_check_report
from xaidata.utils.dtype import describe_dtype

if TYPE_CHECKING:
    from xaidata.core.info import Column, DatasetInfo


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
        dataset: The name of the dataset, ``None`` if it has none.
        results: The result of each check.

    Example:
        ```pycon
        >>> from xaidata.core import CheckReport, CheckResult
        >>> report = CheckReport("toy", (CheckResult("rows", passed=True, detail="1"),))
        >>> report.passed
        True

        ```
    """

    dataset: str | None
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

    def raise_if_failed(self) -> None:
        r"""Raise an error if a check failed.

        Raises:
            RuntimeError: if a check failed. The message gives the name
                and the detail of every failed check.

        Example:
            ```pycon
            >>> from xaidata.core import CheckReport, CheckResult
            >>> CheckReport("toy", (CheckResult("rows", passed=True),)).raise_if_failed()

            ```
        """
        failures = "; ".join(
            f"{result.name}: {result.detail}" for result in self.results if not result.passed
        )
        if not failures:
            return
        data = "The data" if self.dataset is None else f"The data of {self.dataset!r}"
        msg = f"{data} does not pass the checks ({failures})"
        raise RuntimeError(msg)

    def show(self, *, console: Console | None = None) -> None:
        r"""Print the report, see ``make_check_report``.

        Args:
            console: The ``rich`` console where the report is printed.
                ``None`` means a new console on the standard output.

        Example:
            ```pycon
            >>> from io import StringIO
            >>> from rich.console import Console
            >>> from xaidata.core import CheckReport, CheckResult
            >>> report = CheckReport("toy", (CheckResult("rows", passed=True, detail="1"),))
            >>> report.show(console=Console(file=StringIO()))

            ```
        """
        console = console or Console()
        console.print(make_check_report(self))


def check_frame(frame: pl.DataFrame, info: DatasetInfo) -> CheckReport:
    r"""Check that a frame is the one that a dataset declares.

    A dataset runs these checks before a frame is saved and after it is
    loaded. Every check runs, whatever the others gave, and a check that
    cannot run fails. The report has these results, in this order:

    - ``rows``: there is at least one row, and ``info.num_rows`` rows
      if it is declared.
    - ``number of columns``: the frame has as many columns as
      ``info.columns``.
    - ``column names and order``: the names are the ones of
      ``info.columns``, in their order.
    - ``column types``: each declared column is present with its
      ``dtype``.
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
        >>> info = DatasetInfo(name="toy", license="CC0 1.0", columns={"x": Column(pl.Int64)})
        >>> check_frame(pl.DataFrame({"x": [1]}), info).passed
        True

        ```
    """
    return CheckReport(
        dataset=info.name,
        results=(
            _check_rows(frame, info),
            _check_number_of_columns(frame, info),
            _check_column_names(frame, info),
            _check_column_types(frame, info),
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
        >>> from xaidata.core import DatasetInfo
        >>> from xaidata.core.check import _check_rows
        >>> _check_rows(pl.DataFrame({"x": [1]}), DatasetInfo(license="CC0 1.0", num_rows=2))
        CheckResult(name='rows', passed=False, detail='1, expected 2')

        ```
    """
    passed = frame.height > 0 and info.num_rows in (None, frame.height)
    detail = f"{frame.height:,}"
    if not passed:
        expected = "at least 1" if info.num_rows is None else f"{info.num_rows:,}"
        detail = f"{detail}, expected {expected}"
    return CheckResult("rows", passed=passed, detail=detail)


def _check_number_of_columns(frame: pl.DataFrame, info: DatasetInfo) -> CheckResult:
    r"""Check the number of columns.

    Args:
        frame: The frame to check.
        info: The declaration of the dataset.

    Returns:
        The result of the check.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.core.check import _check_number_of_columns
        >>> info = DatasetInfo(license="CC0 1.0", columns={"x": Column(pl.Int64)})
        >>> _check_number_of_columns(pl.DataFrame({"x": [1], "y": [1]}), info)
        CheckResult(name='number of columns', passed=False, detail='2, expected 1')

        ```
    """
    passed = frame.width == len(info.columns)
    detail = str(frame.width) if passed else f"{frame.width}, expected {len(info.columns)}"
    return CheckResult("number of columns", passed=passed, detail=detail)


def _check_column_names(frame: pl.DataFrame, info: DatasetInfo) -> CheckResult:
    r"""Check the names and the order of the columns.

    Args:
        frame: The frame to check.
        info: The declaration of the dataset.

    Returns:
        The result of the check.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.core.check import _check_column_names
        >>> info = DatasetInfo(license="CC0 1.0", columns={"x": Column(pl.Int64)})
        >>> _check_column_names(pl.DataFrame({"x": [1]}), info).passed
        True

        ```
    """
    name = "column names and order"
    if frame.columns == list(info.columns):
        return CheckResult(name, passed=True)
    missing = [column for column in info.columns if column not in frame.columns]
    unexpected = [column for column in frame.columns if column not in info.columns]
    detail = f"missing {missing}, unexpected {unexpected}"
    if not missing and not unexpected:
        detail = "in another order"
    return CheckResult(name, passed=False, detail=detail)


def _check_column_types(frame: pl.DataFrame, info: DatasetInfo) -> CheckResult:
    r"""Check that each declared column is present with its type.

    A column that declares no ``dtype`` only needs to be present.

    Args:
        frame: The frame to check.
        info: The declaration of the dataset.

    Returns:
        The result of the check.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.core.check import _check_column_types
        >>> info = DatasetInfo(license="CC0 1.0", columns={"x": Column(pl.Int64)})
        >>> _check_column_types(pl.DataFrame({"x": ["a"]}), info).detail
        'x: String, expected Int64'

        ```
    """
    problems = [
        _describe_type_problem(name, frame.schema.get(name), column)
        for name, column in info.columns.items()
    ]
    detail = "; ".join(problem for problem in problems if problem)
    return CheckResult("column types", passed=not detail, detail=detail)


def _describe_type_problem(name: str, dtype: pl.DataType | None, column: Column) -> str:
    r"""Describe what is wrong with the type of a column.

    Args:
        name: The name of the column.
        dtype: Its type in the frame, ``None`` if the frame does not
            have it.
        column: The declaration of the column.

    Returns:
        The description, or an empty string if nothing is wrong. The
            categories of an enum are counted, not shown, see
            ``describe_dtype``.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column
        >>> from xaidata.core.check import _describe_type_problem
        >>> _describe_type_problem("x", None, Column(pl.Int64))
        'x: None, expected Int64'

        ```
    """
    if dtype is not None and column.dtype in (None, dtype):
        return ""
    found = "None" if dtype is None else describe_dtype(dtype)
    expected = "a column" if column.dtype is None else describe_dtype(column.dtype)
    return f"{name}: {found}, expected {expected}"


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
        >>> from xaidata.core import DatasetInfo
        >>> from xaidata.core.check import _check_targets
        >>> info = DatasetInfo(license="CC0 1.0", targets=("y",))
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
        ...     license="CC0 1.0", columns={"y": Column(pl.Int64, levels=(0, 1))}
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
        >>> _describe_level_problem(pl.DataFrame(), "y", Column(levels=(0, 1)))
        'y: missing'

        ```
    """
    if name not in frame.columns:
        return f"{name}: missing"
    series = frame[name]
    if column.dtype is not None and series.dtype != column.dtype:
        return _describe_type_problem(name, series.dtype, column)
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
