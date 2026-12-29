r"""Contain the description of a display, which the renderers of plain
text and of ``rich`` write.

A display is described once, as a ``Report``, so both forms show the
same values and notes.
"""

from __future__ import annotations

__all__ = ["Cell", "Report", "Table"]

from dataclasses import dataclass


@dataclass(frozen=True)
class Cell:
    r"""One cell of a table.

    Args:
        text: What the cell shows.
        tone: ``""``, ``"good"``, ``"bad"`` or ``"notice"``: a color for
            ``rich``, which plain text ignores.

    Example:
        ```pycon
        >>> from xaidata.display.report import Cell
        >>> Cell("yes", tone="good").text
        'yes'

        ```
    """

    text: str
    tone: str = ""


@dataclass(frozen=True)
class Table:
    r"""One table of a display.

    Args:
        headers: The name of each column, each one once.
        rows: The cells of each row, one per column.
        right: The headers of the columns aligned on the right. The other
            ones are aligned on the left.
        below: The headers of the columns with long texts. Plain text
            lists them under the table, as ``header of name: text``,
            where ``name`` is the first cell of the row, so they do not
            widen it. An empty cell is not listed. ``rich`` keeps them
            in the table, where they wrap.
        notes: The lines under the table, such as the sources.

    Example:
        ```pycon
        >>> from xaidata.display.report import Cell, Table
        >>> Table(("name",), ((Cell("toy"),),)).headers
        ('name',)

        ```
    """

    headers: tuple[str, ...]
    rows: tuple[tuple[Cell, ...], ...]
    right: tuple[str, ...] = ()
    below: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Report:
    r"""The description of a display.

    Args:
        title: The title.
        fields: The label and the value of each line under the title,
            such as the license.
        tables: The tables, from top to bottom.
        notes: The warnings, shown after the fields.
        tone: The tone of the whole display, as for a ``Cell``.

    Example:
        ```pycon
        >>> from xaidata.display.report import Report
        >>> Report("toy", fields=(("license", "CC0"),)).title
        'toy'

        ```
    """

    title: str
    fields: tuple[tuple[str, str], ...] = ()
    tables: tuple[Table, ...] = ()
    notes: tuple[str, ...] = ()
    tone: str = ""
