r"""Contain the display of the summary of a dataset, of the catalog of
the datasets and of the report of the checks, with ``rich``.

``rich`` is an optional dependency: the functions of this module raise a
``MissingPackageError`` if it is not installed.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = ["print_catalog", "print_check_report", "print_summary"]

from typing import TYPE_CHECKING

from coola.utils.imports import check_rich, is_rich_available

from xaidata.display.stats import compute_catalog, compute_summary, resolve_infos

if TYPE_CHECKING:
    from collections.abc import Iterable

    from rich.console import Console

    from xaidata.core.check import CheckReport
    from xaidata.core.info import DatasetInfo
    from xaidata.core.raw import RawData

if TYPE_CHECKING or is_rich_available():  # pragma: no cover
    from rich import get_console
    from rich.box import SIMPLE_HEAD
    from rich.console import Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text


def print_summary(raw: RawData, *, console: Console | None = None) -> None:
    r"""Display the summary of a dataset with ``rich``.

    It shows what ``format_summary`` gives, in a panel. The numbers of
    nulls and of missing values that are not zero are highlighted.

    Args:
        raw: The dataset.
        console: The console to write to. ``None`` means the current
            console of ``rich``.

    Raises:
        MissingPackageError: if ``rich`` is not installed.

    Example:
        ```pycon
        >>> from io import StringIO
        >>> import polars as pl
        >>> from rich.console import Console
        >>> from xaidata.core import Column, DatasetInfo, RawData
        >>> from xaidata.display import print_summary
        >>> info = DatasetInfo(
        ...     license="CC0 1.0", name="toy", columns={"age": Column(pl.Int64, "numerical")}
        ... )
        >>> raw = RawData(pl.DataFrame({"age": [20]}), info)
        >>> print_summary(raw, console=Console(file=StringIO()))

        ```
    """
    check_rich()
    stats = compute_summary(raw)
    lines = [
        f"{stats.num_rows:,} rows, {stats.num_columns} columns",
        f"duplicated rows: {stats.num_duplicated_rows:,}",
        f"targets: {', '.join(raw.target_names)}",
        *stats.tasks,
        f"license: {raw.info.license}",
        *([] if raw.info.source is None else [f"source: {raw.info.source}"]),
        "The license may be inaccurate or out of date: check the original source.",
    ]
    table = Table(box=SIMPLE_HEAD, pad_edge=False, collapse_padding=True)
    table.add_column("column", overflow="fold")
    # The types and the counts are short, so they are not wrapped: the other columns give the space.
    for name in ("type", "column type"):
        table.add_column(name, overflow="fold", no_wrap=True)
    for name in ("nulls", "missing", "distinct"):
        table.add_column(name, justify="right", overflow="fold", no_wrap=True)
    for name in ("min", "max"):
        table.add_column(name, justify="right", overflow="fold")
    for column in stats.columns:
        table.add_row(
            Text(column.name),
            Text(column.dtype),
            Text(column.column_type),
            _make_count(column.nulls),
            _make_count(column.missing),
            Text(str(column.distinct)),
            Text(column.minimum),
            Text(column.maximum),
        )
    (console or get_console()).print(
        Panel(
            Group(*(Text(line) for line in lines), table),
            title=Text(raw.info.name),
            title_align="left",
            expand=False,
        )
    )


def print_catalog(
    infos: Iterable[DatasetInfo] | None = None, *, console: Console | None = None
) -> None:
    r"""Display the catalog of datasets with ``rich``.

    It shows what ``format_catalog`` gives, in a panel. Nothing is
    downloaded or read.

    Args:
        infos: The declarations of the datasets. ``None`` means the
            ones of the registered datasets.
        console: The console to write to. ``None`` means the current
            console of ``rich``.

    Raises:
        MissingPackageError: if ``rich`` is not installed.

    Example:
        ```pycon
        >>> from io import StringIO
        >>> from rich.console import Console
        >>> from xaidata.display import print_catalog
        >>> print_catalog(console=Console(file=StringIO()))

        ```
    """
    check_rich()
    infos = resolve_infos(infos)
    table = Table(box=SIMPLE_HEAD, pad_edge=False, collapse_padding=True)
    table.add_column("dataset", overflow="fold")
    for name in ("rows", "features", "leaking"):
        table.add_column(name, justify="right", overflow="fold")
    table.add_column("tasks", overflow="fold")
    for row in compute_catalog(infos):
        table.add_row(
            Text(row.name),
            Text("" if row.num_rows is None else f"{row.num_rows:,}"),
            Text(str(row.num_features)),
            Text(str(row.num_leaking)),
            Text(", ".join(row.tasks)),
        )
    lines = []
    for info in infos:
        lines.append(f"license of {info.name}: {info.license}")
        if info.source is not None:
            lines.append(f"source of {info.name}: {info.source}")
    lines.append("The licenses may be inaccurate or out of date: check the original sources.")
    (console or get_console()).print(
        Panel(
            Group(table, *(Text(line) for line in lines)),
            title=Text("datasets"),
            title_align="left",
            expand=False,
        )
    )


def print_check_report(report: CheckReport, *, console: Console | None = None) -> None:
    r"""Display the report of the checks of a dataset with ``rich``.

    It shows what ``format_check_report`` gives, in a panel that is green
    if all the checks passed and red otherwise.

    Args:
        report: The report.
        console: The console to write to. ``None`` means the current
            console of ``rich``.

    Raises:
        MissingPackageError: if ``rich`` is not installed.

    Example:
        ```pycon
        >>> from io import StringIO
        >>> from rich.console import Console
        >>> from xaidata.core import CheckReport, CheckResult
        >>> from xaidata.display import print_check_report
        >>> report = CheckReport("toy", (CheckResult("rows", passed=True, detail="1"),))
        >>> print_check_report(report, console=Console(file=StringIO()))

        ```
    """
    check_rich()
    table = Table(box=SIMPLE_HEAD)
    table.add_column("")
    table.add_column("check", overflow="fold")
    table.add_column("detail", overflow="fold")
    for result in report.results:
        mark = Text("✓", style="green") if result.passed else Text("✗", style="red")
        table.add_row(mark, Text(result.name), Text(result.detail))
    passed = sum(result.passed for result in report.results)
    title = Text(f"{report.dataset}: {passed} of {len(report.results)} checks passed")
    (console or get_console()).print(
        Panel(
            table,
            title=title,
            title_align="left",
            border_style="green" if report.passed else "red",
            expand=False,
        )
    )


def _make_count(count: int) -> Text:
    r"""Make the cell of a number of nulls or of missing values.

    Args:
        count: The number.

    Returns:
        The number, highlighted if it is not zero.

    Example:
        ```pycon
        >>> from xaidata.display.rich import _make_count
        >>> _make_count(2).style
        'bold yellow'

        ```
    """
    return Text(str(count), style="bold yellow" if count else "")
