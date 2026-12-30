r"""Contain the functions to shuffle and split the rows of a dataset."""

from __future__ import annotations

__all__ = ["shuffle_rows", "split_frame"]

import random
from collections.abc import Iterable

import polars as pl
from coola.validation import validate_ge, validate_int, validate_isinstance, validate_range


def shuffle_rows(frame: pl.DataFrame, *, seed: int | None = None) -> pl.DataFrame:
    r"""Shuffle the rows of a frame, with an optional seed.

    The same frame and seed give the same order. Without a seed, the
    order is random and not reproducible. With a seed, the order comes from
    ``random.Random(seed).random()``, whose sequence Python guarantees
    to keep, not from ``polars``, whose generator can change. A negative
    seed is refused, because ``random.Random`` gives the same order for
    a seed and its opposite. The result depends on the order of the rows
    of ``frame``, which is the canonical one for the frame of a
    ``RawData``.

    Args:
        frame: The frame to shuffle, which is not changed.
        seed: The seed of the order, 0 or more. ``None`` gives a random
            order, so give a seed for a result that must be reproduced.

    Returns:
        A new frame with the shuffled rows. It is a frame, not a
            ``RawData``, which would sort it again.

    Raises:
        TypeError: if ``frame`` is not a ``pl.DataFrame``, such as a
            ``RawData`` (give its ``frame``) or a ``pl.LazyFrame``
            (collect it), or if ``seed`` is neither an ``int`` nor
            ``None``. A ``bool`` is refused.
        ValueError: if ``seed`` is negative.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import shuffle_rows
        >>> shuffle_rows(pl.DataFrame({"x": [1, 2, 3, 4, 5]}), seed=42)["x"].to_list()
        [2, 4, 3, 1, 5]

        ```
    """
    validate_isinstance(frame, pl.DataFrame, name="frame")
    if seed is not None:
        validate_int(seed, name="seed")
        validate_ge(seed, 0, name="seed")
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
        TypeError: if ``frame`` is not a ``pl.DataFrame``, such as a
            ``RawData`` (give its ``frame``) or a ``pl.LazyFrame``
            (collect it), if ``sizes`` is not an iterable, if a size is
            not an ``int``, or if ``seed`` is neither an ``int`` nor
            ``None``. A ``bool`` is refused.
        ValueError: if a size or ``seed`` is negative, or if the sizes
            do not sum to the number of rows.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import split_frame
        >>> train, val, test = split_frame(
        ...     pl.DataFrame({"x": [1, 2, 3, 4, 5]}), [3, 1, 1], seed=42
        ... )
        >>> (train.height, val.height, test.height)
        (3, 1, 1)

        ```
    """
    validate_isinstance(frame, pl.DataFrame, name="frame")
    validate_isinstance(sizes, Iterable, name="sizes")
    # A generator can be read only once.
    sizes = tuple(sizes)
    for size in sizes:
        validate_int(size, name="size")
        validate_ge(size, 0, name="size")
    validate_range(sum(sizes), frame.height, frame.height, name="sum of sizes")
    shuffled = shuffle_rows(frame, seed=seed)
    return [shuffled.slice(sum(sizes[:i]), size) for i, size in enumerate(sizes)]
