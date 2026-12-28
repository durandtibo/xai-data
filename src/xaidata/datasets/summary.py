r"""Contain the summary of a dataset, shown with ``rich``."""

from __future__ import annotations

__all__ = ["make_summary"]

from typing import TYPE_CHECKING, Any

from rich.console import Group
from rich.table import Table
from rich.text import Text

from xaidata.datasets.missing import find_missing_codes

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    import polars as pl

    from xaidata.datasets.metadata import ColumnType, TaskType


def make_summary(
    frame: pl.DataFrame,
    *,
    target_names: tuple[str, ...],
    license_info: str,
    column_types: Mapping[str, ColumnType] | None = None,
    tasks: Mapping[str, TaskType] | None = None,
    missing_values: Mapping[str, Collection[Any]] | None = None,
) -> Group:
    r"""Make the summary of a dataset.

    It gives the number of rows and columns, the targets, the license
    and, for each column, its type in ``polars`` and its column type
    (``categorical``, ...), its numbers of nulls, of missing values
    (nulls and codes of ``missing_values``) and of distinct values
    and, for numbers and dates, its minimum and maximum. For each target
    with a task, the task is shown and, for a classification, the number
    of rows of each level. No value of the other columns is shown.

    Args:
        frame: The frame of the dataset.
        target_names: The names of the target columns.
        license_info: The license of the dataset.
        column_types: The column type of the columns that have one.
        tasks: The task of the targets that have one.
        missing_values: The codes of the missing values of the columns.

    Returns:
        The summary, to print with a ``rich`` console.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.datasets.summary import make_summary
        >>> summary = make_summary(
        ...     pl.DataFrame({"age": [20], "label": [1]}),
        ...     target_names=("label",),
        ...     license_info="CC0 1.0",
        ... )

        ```
    """
    column_types = column_types or {}
    missing_values = missing_values or {}
    table = Table()
    table.add_column("column", overflow="fold")
    table.add_column("type")
    table.add_column("column type")
    for header in ("nulls", "missing", "distinct", "min", "max"):
        table.add_column(header, justify="right")
    for series in frame.iter_columns():
        minimum, maximum = _format_range(series)
        codes = find_missing_codes(series, missing_values.get(series.name, ()))
        table.add_row(
            Text(series.name, style="bold green" if series.name in target_names else ""),
            series.dtype.base_type().__name__,
            column_types.get(series.name, ""),
            str(series.null_count()),
            str(series.null_count() + codes.sum()),
            str(series.drop_nulls().n_unique()),
            minimum,
            maximum,
        )
    # ``Text`` is used so that brackets are not read as markup.
    return Group(
        Text(f"{frame.height:,} rows, {frame.width} columns"),
        Text(f"targets: {', '.join(target_names)}"),
        *(_format_task(frame[name], task) for name, task in (tasks or {}).items()),
        Text(f"license: {license_info}"),
        Text("The license may be inaccurate or out of date: check the original source."),
        table,
    )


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
        >>> from xaidata.datasets.metadata import TaskType
        >>> from xaidata.datasets.summary import _format_task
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
        >>> from xaidata.datasets.summary import _format_range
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
