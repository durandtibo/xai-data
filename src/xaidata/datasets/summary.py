r"""Contain the summary of a dataset, shown with ``rich``."""

from __future__ import annotations

__all__ = ["make_summary"]

from typing import TYPE_CHECKING

from rich.console import Group
from rich.table import Table
from rich.text import Text

if TYPE_CHECKING:
    import polars as pl


def make_summary(frame: pl.DataFrame, *, target_names: tuple[str, ...], license_info: str) -> Group:
    r"""Make the summary of a dataset.

    It gives the number of rows and columns, the targets, the license
    and, for each column, its type, its numbers of nulls and of distinct
    values and, for numbers and dates, its minimum and maximum. No value
    of the other columns is shown.

    Args:
        frame: The frame of the dataset.
        target_names: The names of the target columns.
        license_info: The license of the dataset.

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
    table = Table()
    table.add_column("column", overflow="fold")
    table.add_column("type")
    for header in ("nulls", "distinct", "min", "max"):
        table.add_column(header, justify="right")
    for series in frame.iter_columns():
        minimum, maximum = _format_range(series)
        table.add_row(
            Text(series.name, style="bold green" if series.name in target_names else ""),
            series.dtype.base_type().__name__,
            str(series.null_count()),
            str(series.drop_nulls().n_unique()),
            minimum,
            maximum,
        )
    # ``Text`` is used so that brackets are not read as markup.
    return Group(
        Text(f"{frame.height:,} rows, {frame.width} columns"),
        Text(f"targets: {', '.join(target_names)}"),
        Text(f"license: {license_info}"),
        Text("The license may be inaccurate or out of date: check the original source."),
        table,
    )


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
