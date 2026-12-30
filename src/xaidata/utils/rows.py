r"""Contain the function that sorts the rows of a ``polars``
DataFrame."""

from __future__ import annotations

__all__ = ["sort_rows"]

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import polars as pl


def sort_rows(frame: pl.DataFrame) -> pl.DataFrame:
    r"""Sort the rows of a frame in their canonical order.

    The rows are sorted by all the columns, the first column first, in
    ascending order and with the nulls first. ``NaN`` comes after the
    other numbers. An enum sorts in the order
    of its categories. Rows that tie on every column are identical, so
    the result does not depend on the order of the rows of ``frame``.

    Args:
        frame: The frame to sort, which is not changed.

    Returns:
        A new frame with the sorted rows.

    Raises:
        polars.exceptions.InvalidOperationError: if a column has a type
            that cannot be sorted, such as ``pl.Object``.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.utils.rows import sort_rows
        >>> sort_rows(pl.DataFrame({"x": [2, 1, None], "y": ["a", "b", "c"]})).rows()
        [(None, 'c'), (1, 'b'), (2, 'a')]

        ```
    """
    return frame.sort(frame.columns)
