r"""Contain the formatting of a table in plain text."""

from __future__ import annotations

__all__ = ["format_table"]

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence


def format_table(
    headers: Sequence[str], rows: Sequence[Sequence[str]], *, right: Collection[str] = ()
) -> str:
    r"""Format a table in plain text.

    Each column is as wide as its longest cell. Nothing is truncated or
    wrapped. The line breaks of a cell are escaped, so a row is always
    on one line.

    Args:
        headers: The name of each column.
        rows: The cells of each row, one per column.
        right: The headers of the columns aligned on the right. The other
            ones are aligned on the left.

    Returns:
        The table: the headers, a line of dashes and one line per row.

    Raises:
        ValueError: if a row does not have one cell per column.

    Example:
        ```pycon
        >>> from xaidata.utils.table import format_table
        >>> print(format_table(["name", "rows"], [["a", "5"], ["bb", "10"]], right=["rows"]))
        name  rows
        ----  ----
        a        5
        bb      10

        ```
    """
    lines = [list(headers)]
    lines.extend([cell.replace("\r", "\\r").replace("\n", "\\n") for cell in row] for row in rows)
    widths = [max(map(len, column)) for column in zip(*lines, strict=True)]
    lines.insert(1, ["-" * width for width in widths])
    return "\n".join(
        "  ".join(
            cell.rjust(width) if header in right else cell.ljust(width)
            for header, cell, width in zip(headers, line, widths, strict=True)
        ).rstrip()
        for line in lines
    )
