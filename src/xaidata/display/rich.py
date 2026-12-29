r"""Contain the display of the overview and of the summary of a dataset,
of the catalog of the datasets and of the report of the checks, with
``rich``.

Each display is a panel with a bold title, and its parts are in panels
of their own. The labels, the headers and the values are colored.

``rich`` is an optional dependency: the functions of this module raise a
``MissingPackageError`` if it is not installed.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = [
    "print_catalog",
    "print_check_report",
    "print_overview",
    "print_status",
    "print_summary",
    "write_report",
]

from typing import TYPE_CHECKING

from coola.utils.imports import check_rich, is_rich_available

from xaidata.display.stats import (
    compute_catalog,
    compute_summary,
    make_check_report,
    make_status_report,
    resolve_infos,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from rich.console import Console, RenderableType

    from xaidata.core.check import CheckReport
    from xaidata.core.info import DatasetInfo
    from xaidata.core.raw import RawData
    from xaidata.display import report as model

if TYPE_CHECKING or is_rich_available():  # pragma: no cover
    from rich import get_console
    from rich.box import SIMPLE_HEAD
    from rich.console import Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

# The color of each tone of a ``Report``.
_COLORS = {"": "cyan", "good": "green", "bad": "red", "notice": "yellow"}


def write_report(report: model.Report, *, console: Console | None = None) -> None:
    r"""Write the description of a display with ``rich``.

    It is a panel with the title, then one ``label: value`` line per
    field, the notes and the tables. The tone of the report colors the
    title and the border, and the tone of a cell colors it.

    Args:
        report: The description.
        console: The console to write to. ``None`` means the current
            console of ``rich``.

    Raises:
        MissingPackageError: if ``rich`` is not installed.

    Example:
        ```pycon
        >>> from io import StringIO
        >>> from rich.console import Console
        >>> from xaidata.display.report import Report
        >>> from xaidata.display.rich import write_report
        >>> write_report(Report("toy"), console=Console(file=StringIO()))

        ```
    """
    check_rich()
    color = _COLORS[report.tone]
    _print_panel(
        Text(report.title, style=f"bold {color}"),
        *(_make_field(label, value) for label, value in report.fields),
        *(_make_warning(note) for note in report.notes),
        *(_make_report_table(table) for table in report.tables),
        border_style=color,
        console=console,
    )


def print_summary(raw: RawData, *, console: Console | None = None) -> None:
    r"""Display the summary of a dataset with ``rich``.

    It shows what ``format_summary`` gives, in a panel with the
    information about the dataset, the table of its columns and, if some
    have a range, the table of their statistics. The
    numbers of nulls and of missing values that are not zero are
    highlighted.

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
        Text(f"{stats.num_rows:,} rows, {stats.num_columns} columns", style="bold"),
        _make_field("duplicated rows", f"{stats.num_duplicated_rows:,}"),
        _make_field("targets", ", ".join(raw.target_names)),
        *(_make_field(*task.split(": ", maxsplit=1)) for task in stats.tasks),
        _make_field("license", raw.info.license),
        *([] if raw.info.source is None else [_make_field("source", raw.info.source)]),
        _make_warning(
            "The license and metadata may be inaccurate or out of date: check the original source."
        ),
    ]
    table = _make_table()
    table.add_column("column", style="bold", overflow="fold")
    # The types and the counts are short, so they are not wrapped: the other columns give the space.
    for name, style in (("type", "green"), ("column type", "magenta")):
        table.add_column(name, style=style, overflow="fold", no_wrap=True)
    for name in ("nulls", "missing", "distinct"):
        table.add_column(name, justify="right", overflow="fold", no_wrap=True)
    ranges = _make_table()
    ranges.add_column("column", style="bold", overflow="fold")
    for name in ("min", "max", "mean", "std"):
        ranges.add_column(name, justify="right", overflow="fold")
    for column in stats.columns:
        table.add_row(
            Text(column.name),
            Text(column.dtype),
            Text(column.column_type),
            _make_count(column.nulls),
            _make_count(column.missing),
            Text(str(column.distinct)),
        )
        # Only numbers and dates have a range, and only some of them a mean.
        if column.minimum:
            ranges.add_row(
                Text(column.name),
                Text(column.minimum),
                Text(column.maximum),
                Text(column.mean),
                Text(column.std),
            )
    _print_panel(
        _make_title("dataset", raw.info.name),
        _make_box("info", Group(*lines)),
        _make_box("columns", table),
        *([_make_box("statistics", ranges)] if ranges.row_count else []),
        console=console,
    )


def print_overview(info: DatasetInfo, *, console: Console | None = None) -> None:
    r"""Display the overview of a dataset from what it declares, with
    ``rich``.

    It shows the number of rows if it is declared, the targets and their
    tasks, the license, the source if it is declared and a table of the
    columns with their types and roles, in the order of the
    declaration. Nothing is downloaded or read.

    Args:
        info: The declaration of the dataset.
        console: The console to write to. ``None`` means the current
            console of ``rich``.

    Raises:
        MissingPackageError: if ``rich`` is not installed.

    Example:
        ```pycon
        >>> from io import StringIO
        >>> import polars as pl
        >>> from rich.console import Console
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.display import print_overview
        >>> info = DatasetInfo(
        ...     license="CC0 1.0", name="toy", columns={"x": Column(pl.Int64, "numerical")}
        ... )
        >>> print_overview(info, console=Console(file=StringIO()))

        ```
    """
    check_rich()
    tasks = info.tasks
    targets = ", ".join(f"{name} ({tasks[name]})" for name in info.targets)
    lines = [
        *([] if info.num_rows is None else [_make_field("rows", f"{info.num_rows:,}")]),
        _make_field("targets", targets or "none"),
        _make_field("license", info.license),
        *([] if info.source is None else [_make_field("source", info.source)]),
        _make_warning(
            "The license and metadata may be inaccurate or out of date: check the original source."
        ),
    ]
    table = _make_table()
    table.add_column("column", style="bold", overflow="fold")
    table.add_column("type", style="green", overflow="fold", no_wrap=True)
    table.add_column("column type", style="magenta", overflow="fold", no_wrap=True)
    table.add_column("roles", style="yellow", overflow="fold")
    for name, column in info.columns.items():
        table.add_row(
            Text(name),
            Text(info.schema[name].base_type().__name__),
            Text(str(column.type or "")),
            Text(", ".join(column.roles)),
        )
    _print_panel(
        _make_title("dataset", info.name),
        _make_box("info", Group(*lines)),
        _make_box("columns", table),
        console=console,
    )


def print_catalog(
    infos: Iterable[DatasetInfo] | None = None, *, console: Console | None = None
) -> None:
    r"""Display the catalog of datasets with ``rich``.

    It shows what ``format_catalog`` gives, without the numbers of
    leaking columns and the sources, in a panel with the table of the
    datasets, where the license of each one is a column.
    The title of the panel gives the number of datasets.
    ``print_overview`` gives the source of a dataset. Nothing is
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
    table = _make_table()
    # The licenses take several lines, so a blank line separates the datasets.
    table.show_lines = True
    # The names and the counts are short, so they are not wrapped: the other columns give the space.
    table.add_column("name", style="bold", overflow="fold", no_wrap=True)
    for name in ("rows", "features"):
        table.add_column(name, justify="right", overflow="fold", no_wrap=True)
    table.add_column("tasks", style="magenta", overflow="fold")
    table.add_column("license", overflow="fold")
    for info, row in zip(infos, compute_catalog(infos), strict=True):
        table.add_row(
            Text(row.name),
            Text("" if row.num_rows is None else f"{row.num_rows:,}"),
            Text(str(row.num_features)),
            Text(", ".join(row.tasks)),
            Text(info.license),
        )
    title = _make_title("dataset catalog")
    noun = "dataset" if len(infos) == 1 else "datasets"
    title.append(f": {len(infos)} {noun}", style="bold cyan")
    _print_panel(
        title,
        table,
        _make_warning(
            "The licenses and metadata may be inaccurate or out of date: check the original sources."
        ),
        console=console,
    )


def print_status(
    names: Iterable[str] | None = None,
    *,
    data_dir: Path | str | None = None,
    console: Console | None = None,
) -> None:
    r"""Display the status of datasets on the disk with ``rich``.

    It shows what ``format_status`` gives, in a panel. Nothing is
    downloaded, and the files are not read.

    Args:
        names: The names of the datasets. ``None`` means the ones of
            the registered datasets. A name given twice is listed once.
        data_dir: The directory of the datasets, see ``get_data_dir``.
        console: The console to write to. ``None`` means the current
            console of ``rich``.

    Raises:
        MissingPackageError: if ``rich`` is not installed.
        TypeError: if ``names`` is a ``str`` instead of several names.
        ValueError: if a name is unknown, if ``data_dir`` is ``None``
            and ``XAI_DATA_DIR`` is not defined, or if ``data_dir`` is
            not a valid directory, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from io import StringIO
        >>> from tempfile import TemporaryDirectory
        >>> from rich.console import Console
        >>> from xaidata.display import print_status
        >>> with TemporaryDirectory() as directory:
        ...     print_status(data_dir=directory, console=Console(file=StringIO()))
        ...

        ```
    """
    check_rich()
    write_report(make_status_report(names, data_dir=data_dir), console=console)


def print_check_report(report: CheckReport, *, console: Console | None = None) -> None:
    r"""Display the report of the checks of a dataset with ``rich``.

    It shows what ``format_check_report`` gives, in a panel that is green
    if all the checks passed and red otherwise. The details of the failed
    checks are red.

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
    write_report(make_check_report(report), console=console)


def _make_title(label: str, name: str = "") -> Text:
    r"""Make the title of the panel of a display.

    Args:
        label: The first part of the title, in bold.
        name: The name shown after it, in bold cyan. It is left out if it
            is empty.

    Returns:
        The title.

    Example:
        ```pycon
        >>> from xaidata.display.rich import _make_title
        >>> _make_title("dataset", "toy").plain
        'dataset toy'

        ```
    """
    title = Text(label, style="bold")
    if name:
        title.append(" ")
        title.append(name, style="bold cyan")
    return title


def _make_field(label: str, value: str) -> Text:
    r"""Make a line that gives the value of a label.

    Args:
        label: The label, in bold cyan.
        value: The value, shown as it is: it is not read as markup.

    Returns:
        The line ``label: value``.

    Example:
        ```pycon
        >>> from xaidata.display.rich import _make_field
        >>> _make_field("rows", "3").plain
        'rows: 3'

        ```
    """
    return Text.assemble((f"{label}:", "bold cyan"), " ", value)


def _make_warning(message: str) -> Text:
    r"""Make the line of a warning.

    Args:
        message: The warning.

    Returns:
        The line, in italic yellow.

    Example:
        ```pycon
        >>> from xaidata.display.rich import _make_warning
        >>> _make_warning("check the source").style
        'italic yellow'

        ```
    """
    return Text(message, style="italic yellow")


def _make_table() -> Table:
    r"""Make an empty table with the style of the displays.

    Returns:
        The table, without column.

    Example:
        ```pycon
        >>> from xaidata.display.rich import _make_table
        >>> len(_make_table().columns)
        0

        ```
    """
    return Table(
        box=SIMPLE_HEAD,
        header_style="bold cyan",
        show_edge=False,
        pad_edge=False,
        collapse_padding=True,
    )


def _make_report_table(table: model.Table) -> Table:
    r"""Make the ``rich`` table of a table of a display.

    Args:
        table: The table of the display.

    Returns:
        The table. The text of a cell is shown as it is: it is not read
            as markup. The columns aligned on the right hold short values,
            so they are not wrapped.

    Example:
        ```pycon
        >>> from xaidata.display.report import Cell, Table
        >>> from xaidata.display.rich import _make_report_table
        >>> _make_report_table(Table(("name",), ((Cell("toy"),),))).row_count
        1

        ```
    """
    result = _make_table()
    for header in table.headers:
        right = header in table.right
        result.add_column(
            header, justify="right" if right else "left", overflow="fold", no_wrap=right
        )
    for row in table.rows:
        result.add_row(
            *(
                Text(cell.text, style=f"bold {_COLORS[cell.tone]}" if cell.tone else "")
                for cell in row
            )
        )
    return result


def _make_box(title: str, content: RenderableType) -> Panel:
    r"""Make the panel of a part of a display.

    Args:
        title: The name of the part.
        content: What the part shows.

    Returns:
        The panel, with a dim border.

    Example:
        ```pycon
        >>> from xaidata.display.rich import _make_box
        >>> _make_box("info", "text").border_style
        'dim'

        ```
    """
    return Panel(content, title=Text(title), title_align="left", border_style="dim")


def _print_panel(
    title: Text,
    *parts: RenderableType,
    border_style: str = "cyan",
    console: Console | None = None,
) -> None:
    r"""Write the panel of a display.

    Args:
        title: The title of the panel.
        *parts: What the panel shows, from top to bottom.
        border_style: The style of the border.
        console: The console to write to. ``None`` means the current
            console of ``rich``.

    Example:
        ```pycon
        >>> from io import StringIO
        >>> from rich.console import Console
        >>> from rich.text import Text
        >>> from xaidata.display.rich import _print_panel
        >>> _print_panel(Text("title"), "text", console=Console(file=StringIO()))

        ```
    """
    (console or get_console()).print(
        Panel(
            Group(*parts),
            title=title,
            title_align="left",
            border_style=border_style,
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
