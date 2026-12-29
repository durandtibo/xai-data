r"""Contain functions to order the rows of a ``polars`` DataFrame."""

from __future__ import annotations

__all__ = ["shuffle_rows", "sort_rows"]

import random

import polars as pl


def sort_rows(frame: pl.DataFrame) -> pl.DataFrame:
    r"""Sort the rows of a frame in their canonical order.

    The rows are sorted by all the columns, the first column first, in
    ascending order and with the nulls first. An enum sorts in the order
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


def shuffle_rows(frame: pl.DataFrame, *, seed: int) -> pl.DataFrame:
    r"""Shuffle the rows of a frame with a seed.

    The same frame and seed give the same order. The order comes from
    ``random.Random(seed).random()``, whose sequence Python guarantees
    to keep, not from ``polars``, whose generator can change. A seed and
    its opposite give the same order. The result depends on the order of
    the rows of ``frame``, which is the canonical one for the frame of a
    ``RawData``.

    Args:
        frame: The frame to shuffle, which is not changed.
        seed: The seed of the order.

    Returns:
        A new frame with the shuffled rows. It is a frame, not a
            ``RawData``, which would sort it again.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.utils.rows import shuffle_rows
        >>> shuffle_rows(pl.DataFrame({"x": [1, 2, 3, 4, 5]}), seed=42)["x"].to_list()
        [2, 4, 3, 1, 5]

        ```
    """
    # S311 is silenced: the generator must be reproducible, nothing here needs to be secret.
    rng = random.Random(seed)  # noqa: S311
    keys = pl.Series([rng.random() for _ in range(frame.height)], dtype=pl.Float64)
    return frame[keys.arg_sort()]
