r"""Contain the summary of a dataset, the overview of the datasets and
the report of the checks, built with ``rich``.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = [
    "build_check_report",
    "build_overview",
    "build_summary",
    "make_check_report",
    "make_overview",
    "make_summary",
]

from typing import TYPE_CHECKING

from rich.console import Group
from rich.text import Text

from xaidata.core.info import (
    NON_FEATURE_ROLES,
    ColumnType,
)
from xaidata.core.missing import find_missing_codes
from xaidata.utils.render import make_panel, make_table, render_text

if TYPE_CHECKING:
    from collections.abc import Iterable

    import polars as pl
    from rich.panel import Panel

    from xaidata.core.check import CheckReport
    from xaidata.core.info import Column, DatasetInfo, TaskType
    from xaidata.core.raw import RawData


def make_summary(raw: RawData) -> str:
    r"""Make the summary of a dataset, as text without colours.

    Args:
        raw: The dataset.

    Returns:
        The rendering of ``build_summary``, on several lines.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import DatasetInfo, RawData
        >>> from xaidata.core.display import make_summary
        >>> raw = RawData(pl.DataFrame({"age": [20]}), DatasetInfo(license="CC0 1.0"))
        >>> summary = make_summary(raw)

        ```
    """
    return render_text(build_summary(raw))


def build_summary(raw: RawData) -> Panel:
    r"""Build the summary of a dataset.

    It is a box with the name of the dataset.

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
        The summary.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import DatasetInfo, RawData
        >>> from xaidata.core.display import build_summary
        >>> raw = RawData(pl.DataFrame({"age": [20]}), DatasetInfo(license="CC0 1.0"))
        >>> summary = build_summary(raw)

        ```
    """
    columns = raw.columns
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
    content = Group(
        *[
            f"{raw.frame.height:,} rows, {raw.frame.width} columns",
            f"targets: {', '.join(raw.target_names)}",
            *(_format_task(raw.frame[name], task) for name, task in raw.tasks.items()),
            f"license: {raw.license}",
            *([] if raw.info.source is None else [f"source: {raw.info.source}"]),
            "The license may be inaccurate or out of date: check the original source.",
            make_table(["column", "type", "column type", *numbers], rows, right=numbers),
        ]
    )
    return make_panel(content, title=raw.info.name or "dataset")


def make_overview(infos: Iterable[DatasetInfo]) -> str:
    r"""Make the overview of datasets, as text without colours.

    Args:
        infos: The declarations of the datasets.

    Returns:
        The rendering of ``build_overview``, on several lines.

    Example:
        ```pycon
        >>> from xaidata.core import DatasetInfo
        >>> from xaidata.core.display import make_overview
        >>> overview = make_overview([DatasetInfo(name="toy", license="CC0 1.0")])

        ```
    """
    return render_text(build_overview(infos))


def build_overview(infos: Iterable[DatasetInfo]) -> Group:
    r"""Build the overview of datasets from what they declare.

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
        The overview.

    Example:
        ```pycon
        >>> from xaidata.core import DatasetInfo
        >>> from xaidata.core.display import build_overview
        >>> overview = build_overview([DatasetInfo(name="toy", license="CC0 1.0")])

        ```
    """
    rows = []
    licenses = []
    for info in infos:
        features = info.feature_names(include_leakage=True)
        kept = info.feature_names()
        rows.append(
            [
                info.name or "",
                "" if info.num_rows is None else f"{info.num_rows:,}",
                str(len(features)),
                str(len(features) - len(kept)),
                ", ".join(f"{name}: {task}" for name, task in info.tasks.items()),
            ]
        )
        licenses.append(f"license of {info.name}: {info.license}")
        if info.source is not None:
            licenses.append(f"source of {info.name}: {info.source}")
    numbers = ("rows", "features", "leaking")
    return Group(
        "The licenses may be inaccurate or out of date: check the original sources.",
        make_table(["dataset", *numbers, "tasks"], rows, right=numbers),
        *licenses,
    )


def make_check_report(report: CheckReport) -> str:
    r"""Make the display of a report of checks, as text without colours.

    Args:
        report: The report.

    Returns:
        The rendering of ``build_check_report``, on several lines.

    Example:
        ```pycon
        >>> from xaidata.core import CheckReport, CheckResult
        >>> from xaidata.core.display import make_check_report
        >>> report = CheckReport("toy", (CheckResult("rows", passed=True, detail="1"),))
        >>> display = make_check_report(report)

        ```
    """
    return render_text(build_check_report(report))


def build_check_report(report: CheckReport) -> Panel:
    r"""Build the display of the report of the checks of a dataset.

    It is a box. Its title gives the number of passed checks and, for
    each check, it has a ``✓`` if it passed and a ``✗`` otherwise, its
    name and its detail. In colour, the border is green if every check
    passed and red otherwise.

    Args:
        report: The report.

    Returns:
        The display.

    Example:
        ```pycon
        >>> from xaidata.core import CheckReport, CheckResult
        >>> from xaidata.core.display import build_check_report
        >>> report = CheckReport("toy", (CheckResult("rows", passed=True, detail="1"),))
        >>> display = build_check_report(report)

        ```
    """
    rows = [
        [
            Text("✓", style="green") if result.passed else Text("✗", style="red"),
            result.name,
            result.detail,
        ]
        for result in report.results
    ]
    passed = sum(result.passed for result in report.results)
    title = f"{passed} of {len(report.results)} checks passed"
    if report.dataset is not None:
        title = f"{report.dataset}: {title}"
    return make_panel(
        make_table(["", "check", "detail"], rows),
        title=title,
        border_style="green" if report.passed else "red",
    )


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
