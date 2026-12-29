r"""Contain the summary of a dataset, the overview of the datasets and
the report of the checks, in plain text.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = ["make_check_report", "make_overview", "make_summary"]

from typing import TYPE_CHECKING

from xaidata.core.info import (
    NON_FEATURE_ROLES,
    ColumnRole,
    ColumnType,
)
from xaidata.core.missing import find_missing_codes
from xaidata.utils.table import format_table

if TYPE_CHECKING:
    from collections.abc import Iterable

    import polars as pl

    from xaidata.core.check import CheckReport
    from xaidata.core.info import Column, DatasetInfo, TaskType
    from xaidata.core.raw import RawData


def make_summary(raw: RawData) -> str:
    r"""Make the summary of a dataset.

    It gives the number of rows and columns, the number of duplicated
    rows (the copies of a row beyond the first one, which a random split
    can put in both parts), the targets, the license, the source if it is
    declared and, for each column, its type in ``polars`` and its column type
    (``categorical``, ...), its numbers of nulls, of missing values
    (nulls and codes of ``missing_codes``) and of distinct values
    and, for numbers and dates, its minimum and maximum. For each target
    with a task, the task is shown and, for a classification, the number
    of rows of each level, and of nulls if the target has some. Apart
    from these minima and maxima and the levels of these targets, no
    value of the data is shown.

    Args:
        raw: The dataset.

    Returns:
        The summary, on several lines.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo, RawData
        >>> from xaidata.core.display import make_summary
        >>> info = DatasetInfo(license="CC0 1.0", name="toy", columns={"age": Column(pl.Int64)})
        >>> raw = RawData(pl.DataFrame({"age": [20]}), info)
        >>> summary = make_summary(raw)

        ```
    """
    columns = raw.info.columns
    rows = []
    for series in raw.frame.iter_columns():
        minimum, maximum = _format_range(series)
        codes = find_missing_codes(series, columns[series.name].missing_codes)
        rows.append(
            [
                series.name,
                series.dtype.base_type().__name__,
                _format_type(columns[series.name]),
                str(series.null_count()),
                str(series.null_count() + codes.sum()),
                str(series.drop_nulls().n_unique()),
                minimum,
                maximum,
            ]
        )
    numbers = ("nulls", "missing", "distinct", "min", "max")
    return "\n".join(
        [
            f"{raw.frame.height:,} rows, {raw.frame.width} columns",
            f"duplicated rows: {raw.frame.height - raw.frame.unique().height:,}",
            f"targets: {', '.join(raw.target_names)}",
            *(_format_task(raw.frame[name], task) for name, task in raw.info.tasks.items()),
            f"license: {raw.info.license}",
            *([] if raw.info.source is None else [f"source: {raw.info.source}"]),
            "The license may be inaccurate or out of date: check the original source.",
            format_table(["column", "type", "column type", *numbers], rows, right=numbers),
        ]
    )


def make_overview(infos: Iterable[DatasetInfo]) -> str:
    r"""Make the overview of datasets from what they declare.

    Nothing is downloaded or read. For each dataset, it gives its name,
    its numbers of rows, of features and of leaking columns and the
    task of each target, then, below the table, its license and the
    source if it is declared. The number of features is the one of
    ``feature_names``. The leaking columns are the ones that it leaves
    out only because of their ``leakage`` role.

    Args:
        infos: The declarations of the datasets.

    Returns:
        The overview, on several lines.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.core.display import make_overview
        >>> info = DatasetInfo(license="CC0 1.0", name="toy", columns={"x": Column(pl.Int64)})
        >>> overview = make_overview([info])

        ```
    """
    rows = []
    licenses = []
    for info in infos:
        features = info.feature_names()
        with_leakage = info.feature_names(include_leakage=True)
        rows.append(
            [
                info.name,
                "" if info.num_rows is None else f"{info.num_rows:,}",
                str(len(features)),
                str(len(with_leakage) - len(features)),
                ", ".join(f"{name}: {task}" for name, task in info.tasks.items()),
            ]
        )
        licenses.append(f"license of {info.name}: {info.license}")
        if info.source is not None:
            licenses.append(f"source of {info.name}: {info.source}")
    numbers = ("rows", "features", "leaking")
    return "\n".join(
        [
            "The licenses may be inaccurate or out of date: check the original sources.",
            format_table(["dataset", *numbers, "tasks"], rows, right=numbers),
            *licenses,
        ]
    )


def make_check_report(report: CheckReport) -> str:
    r"""Make the display of the report of the checks of a dataset.

    It gives the number of passed checks and, for each check, a ``✓`` if
    it passed and a ``✗`` otherwise, its name and its detail.

    Args:
        report: The report.

    Returns:
        The display, on several lines.

    Example:
        ```pycon
        >>> from xaidata.core import CheckReport, CheckResult
        >>> from xaidata.core.display import make_check_report
        >>> report = CheckReport("toy", (CheckResult("rows", passed=True, detail="1"),))
        >>> display = make_check_report(report)

        ```
    """
    rows = [
        ["✓" if result.passed else "✗", result.name, result.detail] for result in report.results
    ]
    passed = sum(result.passed for result in report.results)
    title = f"{report.dataset}: {passed} of {len(report.results)} checks passed"
    return f"{title}\n{format_table(['', 'check', 'detail'], rows)}"


def _format_type(column: Column) -> str:
    r"""Format the column type of a column of the summary.

    Args:
        column: The declaration of the column.

    Returns:
        The type, or an empty string for an identifier, a date or a text
            without a declared type.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column
        >>> from xaidata.core.display import _format_type
        >>> _format_type(Column(pl.Date, roles=("date",)))
        ''

        ```
    """
    # A redundant column has the values of a feature, so it has a column type.
    untyped = NON_FEATURE_ROLES - {ColumnRole.REDUNDANT}
    if column.type == ColumnType.UNKNOWN and untyped.intersection(column.roles):
        return ""
    return str(column.type)


def _format_task(series: pl.Series, task: TaskType) -> str:
    r"""Format the line of the task of a target.

    Args:
        series: The values of the target.
        task: The task of the target.

    Returns:
        The line, with the number of rows of each level for a
            classification.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core.info import TaskType
        >>> from xaidata.core.display import _format_task
        >>> _format_task(pl.Series("y", [1, 0, 1]), TaskType.BINARY_CLASSIFICATION)
        'task of y: binary_classification (0: 1, 1: 2)'

        ```
    """
    line = f"task of {series.name}: {task}"
    if task.endswith("classification"):
        # The default name of the counts, ``count``, can be the name of the target.
        counts = series.value_counts(name=f"{series.name}_count").sort(series.name)
        levels = ", ".join(f"{level}: {count:,}" for level, count in counts.iter_rows())
        line = f"{line} ({levels})"
    return line


def _format_range(series: pl.Series) -> tuple[str, str]:
    r"""Format the minimum and the maximum of a column.

    Args:
        series: The column.

    Returns:
        The minimum and the maximum, or two empty strings if the column
            is not numeric or temporal, or has no value.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core.display import _format_range
        >>> _format_range(pl.Series([3, None, 1]))
        ('1', '3')

        ```
    """
    if not (series.dtype.is_numeric() or series.dtype.is_temporal()):
        return "", ""
    minimum, maximum = series.min(), series.max()
    if minimum is None:
        return "", ""
    if series.dtype.is_float():
        return f"{minimum:.6g}", f"{maximum:.6g}"
    return str(minimum), str(maximum)
