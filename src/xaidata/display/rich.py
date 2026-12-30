r"""Contain the display of the overview and of the summary of a dataset,
of the catalog of the datasets and of the report of the checks, with
``rich``.

Each display is a panel with a bold title, its fields, its tables and
its notes, written from the same description as the plain text. The
labels, the headers and the tones are colored.

``rich`` is an optional dependency: the functions of this module raise a
``MissingPackageError`` if it is not installed.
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
    make_catalog_report,
    make_check_report,
    make_overview_report,
    make_status_report,
    make_summary_report,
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
    from rich.rule import Rule
    from rich.table import Table
    from rich.text import Text

# The color of each tone of a ``Report``.
_COLORS = {"": "cyan", "good": "green", "bad": "red", "notice": "yellow"}


def write_report(report: model.Report, *, console: Console | None = None) -> None:
    r"""Write the description of a display with ``rich``.

    It is a panel with the title, then one ``label: value`` line per
    field, the tables and the notes of the report. The notes of a table
    follow it. A separator comes before the notes of a table and before
    the ones of the report. A table with ``below`` columns, which
    wrap, has a line between its rows. The tone of the report colors the title and the border, and
    the tone of a cell colors it.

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
        *(part for table in report.tables for part in _make_table_parts(table)),
        *((Rule(style=color),) if report.notes else ()),
        *(_make_warning(note) for note in report.notes),
        border_style=color,
        console=console,
    )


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
        TypeError: if ``raw`` is not a ``RawData``.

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
    write_report(make_summary_report(raw), console=console)


def print_overview(info: DatasetInfo, *, console: Console | None = None) -> None:
    r"""Display the overview of a dataset from what it declares, with
    ``rich``.

    It shows what ``format_overview`` gives, in a panel, with the levels
    and the descriptions in the table. Nothing is downloaded or read.

    Args:
        info: The declaration of the dataset.
        console: The console to write to. ``None`` means the current
            console of ``rich``.

    Raises:
        MissingPackageError: if ``rich`` is not installed.
        TypeError: if ``info`` is not a ``DatasetInfo``.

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
    write_report(make_overview_report(info), console=console)


def print_catalog(names: Iterable[str] | None = None, *, console: Console | None = None) -> None:
    r"""Display the catalog of datasets with ``rich``.

    It shows what ``format_catalog`` gives, in a panel, with the license
    of each dataset in the table. Nothing is downloaded or read.

    Args:
        names: The names of the datasets, see ``list_datasets``.
            ``None`` means the ones of the registered datasets. A name
            given twice is listed once.
        console: The console to write to. ``None`` means the current
            console of ``rich``.

    Raises:
        MissingPackageError: if ``rich`` is not installed.
        TypeError: if ``names`` is a ``str`` or is not an iterable, or
            if a name is not a ``str``.
        ValueError: if a name is unknown.

    Example:
        ```pycon
        >>> from io import StringIO
        >>> from rich.console import Console
        >>> from xaidata.display import print_catalog
        >>> print_catalog(console=Console(file=StringIO()))

        ```
    """
    check_rich()
    write_report(make_catalog_report(names), console=console)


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
        TypeError: if ``names`` is a ``str`` or is not an iterable, or
            if a name is not a ``str``.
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
        TypeError: if ``report`` is not a ``CheckReport``.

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
            as markup. A cell that is wider than its column is folded, so
            nothing is cut.

    Example:
        ```pycon
        >>> from xaidata.display.report import Cell, Table
        >>> from xaidata.display.rich import _make_report_table
        >>> _make_report_table(Table(("name",), ((Cell("toy"),),))).row_count
        1

        ```
    """
    result = _make_table()
    # The long texts take several lines, so a line separates the rows.
    result.show_lines = bool(table.below)
    for header in table.headers:
        justify = "right" if header in table.right else "left"
        result.add_column(header, justify=justify, overflow="fold")
    for row in table.rows:
        result.add_row(
            *(
                Text(cell.text, style=f"bold {_COLORS[cell.tone]}" if cell.tone else "")
                for cell in row
            )
        )
    return result


def _make_table_parts(table: model.Table) -> tuple[RenderableType, ...]:
    r"""Make what a panel shows for a table of a display.

    Args:
        table: The table of the display.

    Returns:
        The ``rich`` table and, if the table has notes, a separator and
            one line per note, shown as it is.

    Example:
        ```pycon
        >>> from xaidata.display.report import Table
        >>> from xaidata.display.rich import _make_table_parts
        >>> len(_make_table_parts(Table(("name",), (), notes=("a note",))))
        3

        ```
    """
    result = _make_report_table(table)
    if not table.notes:
        return (result,)
    return (result, Rule(style="cyan"), *(Text(note) for note in table.notes))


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
