r"""Contain functions to order the rows of a ``polars`` DataFrame."""

from __future__ import annotations

__all__ = ["shuffle_rows", "sort_rows", "split_frame"]

import random
from typing import TYPE_CHECKING

import polars as pl
from coola.validation import validate_ge, validate_int, validate_range

if TYPE_CHECKING:
    from collections.abc import Iterable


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


def shuffle_rows(frame: pl.DataFrame, *, seed: int | None = None) -> pl.DataFrame:
    r"""Shuffle the rows of a frame, with an optional seed.

    The same frame and seed give the same order. Without a seed, the
    order is random and not reproducible. With a seed, the order comes from
    ``random.Random(seed).random()``, whose sequence Python guarantees
    to keep, not from ``polars``, whose generator can change. A seed and
    its opposite give the same order. The result depends on the order of
    the rows of ``frame``, which is the canonical one for the frame of a
    ``RawData``.

    Args:
        frame: The frame to shuffle, which is not changed.
        seed: The seed of the order. ``None`` gives a random order, so
            give a seed for a result that must be reproduced.

    Returns:
        A new frame with the shuffled rows. It is a frame, not a
            ``RawData``, which would sort it again.

    Raises:
        TypeError: if ``seed`` is neither an ``int`` nor ``None``. A
            ``bool`` is refused.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.utils.rows import shuffle_rows
        >>> shuffle_rows(pl.DataFrame({"x": [1, 2, 3, 4, 5]}), seed=42)["x"].to_list()
        [2, 4, 3, 1, 5]

        ```
    """
    if seed is not None:
        validate_int(seed, name="seed")
    # S311 is silenced: the generator must be reproducible, nothing here needs to be secret.
    rng = random.Random(seed)  # noqa: S311
    keys = pl.Series([rng.random() for _ in range(frame.height)], dtype=pl.Float64)
    return frame[keys.arg_sort()]


def split_frame(
    frame: pl.DataFrame, sizes: Iterable[int], *, seed: int | None = None
) -> list[pl.DataFrame]:
    r"""Split a frame at random in parts of given sizes.

    The rows of a ``RawData`` are sorted, so they are shuffled with
    ``shuffle_rows`` before they are sliced.

    Args:
        frame: The frame to split, which is not changed.
        sizes: The number of rows of each part, in any iterable, which
            is read once. They must sum to the number of rows of
            ``frame``.
        seed: The seed of the shuffle, see ``shuffle_rows``. ``None``
            gives a random split.

    Returns:
        The parts, in the order of ``sizes``.

    Raises:
        TypeError: if a size is not an ``int``, or if ``seed`` is
            neither an ``int`` nor ``None``. A ``bool`` is refused.
        ValueError: if a size is negative or the sizes do not sum to
            the number of rows.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.utils.rows import split_frame
        >>> train, val, test = split_frame(
        ...     pl.DataFrame({"x": [1, 2, 3, 4, 5]}), [3, 1, 1], seed=42
        ... )
        >>> (train.height, val.height, test.height)
        (3, 1, 1)

        ```
    """
    # A generator can be read only once.
    sizes = tuple(sizes)
    for size in sizes:
        validate_int(size, name="size")
        validate_ge(size, 0, name="size")
    validate_range(sum(sizes), frame.height, frame.height, name="sum of sizes")
    shuffled = shuffle_rows(frame, seed=seed)
    return [shuffled.slice(sum(sizes[:i]), size) for i, size in enumerate(sizes)]
