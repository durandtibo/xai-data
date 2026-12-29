r"""Contain the summary of a dataset, the overview of the datasets and
the report of the checks, shown with ``rich``.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = ["make_check_report", "make_overview", "make_summary"]

from typing import TYPE_CHECKING

from rich.console import Group
from rich.table import Table
from rich.text import Text

from xaidata.core.info import (
    NON_FEATURE_ROLES,
    ColumnType,
)
from xaidata.core.missing import find_missing_codes

if TYPE_CHECKING:
    from collections.abc import Iterable

    import polars as pl

    from xaidata.core.check import CheckReport
    from xaidata.core.info import Column, DatasetInfo, TaskType
    from xaidata.core.raw import RawData


def make_summary(raw: RawData) -> Group:
    r"""Make the summary of a dataset.

    It gives the number of rows and columns, the targets, the license,
    the source if it is declared
    and, for each column, its type in ``polars`` and its column type
    (``categorical``, ...), its numbers of nulls, of missing values
    (nulls and codes of ``missing_codes``) and of distinct values
    and, for numbers and dates, its minimum and maximum. For each target
    with a task, the task is shown and, for a classification, the number
    of rows of each level. No value of the other columns is shown.

    Args:
        raw: The dataset.

    Returns:
        The summary, to print with a ``rich`` console.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import DatasetInfo, RawData
        >>> from xaidata.core.display import make_summary
        >>> raw = RawData(pl.DataFrame({"age": [20]}), DatasetInfo(license="CC0 1.0"))
        >>> summary = make_summary(raw)

        ```
    """
    columns = raw.columns
    table = Table()
    table.add_column("column", overflow="fold")
    table.add_column("type")
    table.add_column("column type")
    for header in ("nulls", "missing", "distinct", "min", "max"):
        table.add_column(header, justify="right")
    for series in raw.frame.iter_columns():
        minimum, maximum = _format_range(series)
        codes = find_missing_codes(series, columns[series.name].missing_codes)
        table.add_row(
            Text(series.name, style="bold green" if series.name in raw.target_names else ""),
            series.dtype.base_type().__name__,
            _format_type(columns[series.name]),
            str(series.null_count()),
            str(series.null_count() + codes.sum()),
            str(series.drop_nulls().n_unique()),
            minimum,
            maximum,
        )
    # ``Text`` is used so that brackets are not read as markup.
    return Group(
        Text(f"{raw.frame.height:,} rows, {raw.frame.width} columns"),
        Text(f"targets: {', '.join(raw.target_names)}"),
        *(_format_task(raw.frame[name], task) for name, task in raw.tasks.items()),
        Text(f"license: {raw.license}"),
        *([] if raw.info.source is None else [Text(f"source: {raw.info.source}")]),
        Text("The license may be inaccurate or out of date: check the original source."),
        table,
    )


def make_overview(infos: Iterable[DatasetInfo]) -> Group:
    r"""Make the overview of datasets from what they declare.

    Nothing is downloaded or read. For each dataset, it gives its name,
    its numbers of rows, of features and of features with the
    ``leakage`` role and the task of each target, then, below the
    table, its license and the source if it is declared. The features are the columns that are not
    targets, identifiers, dates or free text. The number of
    features includes the leaking ones, which ``feature_names`` leaves out
    by default.

    Args:
        infos: The declarations of the datasets.

    Returns:
        The overview, to print with a ``rich`` console.

    Example:
        ```pycon
        >>> from xaidata.core import DatasetInfo
        >>> from xaidata.core.display import make_overview
        >>> overview = make_overview([DatasetInfo(name="toy", license="CC0 1.0")])

        ```
    """
    table = Table()
    table.add_column("dataset", overflow="fold")
    for header in ("rows", "features", "leaking"):
        table.add_column(header, justify="right")
    table.add_column("tasks", overflow="fold")
    licenses = []
    for info in infos:
        features = info.feature_names(include_leakage=True)
        kept = info.feature_names()
        tasks = info.tasks
        # ``Text`` is used so that brackets are not read as markup.
        table.add_row(
            Text(info.name or ""),
            "" if info.num_rows is None else f"{info.num_rows:,}",
            str(len(features)),
            str(len(features) - len(kept)),
            Text(", ".join(f"{name}: {task}" for name, task in tasks.items())),
        )
        # ``Text`` keeps the whole license, wrapped on the width of the console.
        licenses.append(Text(f"license of {info.name}: {info.license}"))
        if info.source is not None:
            licenses.append(Text(f"source of {info.name}: {info.source}"))
    return Group(
        Text("The licenses may be inaccurate or out of date: check the original sources."),
        table,
        *licenses,
    )


def make_check_report(report: CheckReport) -> Group:
    r"""Make the display of the report of the checks of a dataset.

    It gives the number of passed checks and, for each check, a green
    ``✓`` if it passed and a red ``✗`` otherwise, its name and its
    detail.

    Args:
        report: The report.

    Returns:
        The display, to print with a ``rich`` console.

    Example:
        ```pycon
        >>> from xaidata.core import CheckReport, CheckResult
        >>> from xaidata.core.display import make_check_report
        >>> report = CheckReport("toy", (CheckResult("rows", passed=True, detail="1"),))
        >>> display = make_check_report(report)

        ```
    """
    table = Table()
    table.add_column("")
    table.add_column("check")
    table.add_column("detail", overflow="fold")
    for result in report.results:
        mark = Text("✓", style="green") if result.passed else Text("✗", style="red")
        # ``Text`` is used so that brackets are not read as markup.
        table.add_row(mark, Text(result.name), Text(result.detail))
    passed = sum(result.passed for result in report.results)
    title = f"{passed} of {len(report.results)} checks passed"
    if report.dataset is not None:
        title = f"{report.dataset}: {title}"
    return Group(Text(title), table)


def _format_type(column: Column) -> str:
    r"""Format the column type of a column of the summary.

    Args:
        column: The declaration of the column.

    Returns:
        The type, or an empty string for an identifier, a date or a text
            without a declared type.

    Example:
        ```pycon
        >>> from xaidata.core import Column
        >>> from xaidata.core.display import _format_type
        >>> _format_type(Column(roles=("date",)))
        ''

        ```
    """
    if column.type == ColumnType.UNKNOWN and NON_FEATURE_ROLES.intersection(column.roles):
        return ""
    return str(column.type)


def _format_task(series: pl.Series, task: TaskType) -> Text:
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
        >>> _format_task(pl.Series("y", [1, 0, 1]), TaskType.BINARY_CLASSIFICATION).plain
        'task of y: binary_classification (0: 1, 1: 2)'

        ```
    """
    line = f"task of {series.name}: {task}"
    if task.endswith("classification"):
        # The default name of the counts, ``count``, can be the name of the target.
        counts = series.value_counts(name=f"{series.name}_count").sort(series.name)
        levels = ", ".join(f"{level}: {count:,}" for level, count in counts.iter_rows())
        line = f"{line} ({levels})"
    return Text(line)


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
