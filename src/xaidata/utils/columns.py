r"""Contain functions to order the columns of a ``polars`` DataFrame."""

from __future__ import annotations

__all__ = ["sort_columns"]

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import polars as pl


def sort_columns(frame: pl.DataFrame) -> pl.DataFrame:
    r"""Sort the columns of a frame by their name.

    The names are compared by their code points, as ``sorted`` does, so
    the order does not depend on the locale: the uppercase letters come
    before the lowercase ones, and ``V10`` comes before ``V2``.

    Args:
        frame: The frame to sort, which is not changed.

    Returns:
        A new frame with the sorted columns.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.utils.columns import sort_columns
        >>> sort_columns(pl.DataFrame({"b": [1], "a": [2], "C": [3]})).columns
        ['C', 'a', 'b']

        ```
    """
    return frame.select(sorted(frame.columns))
