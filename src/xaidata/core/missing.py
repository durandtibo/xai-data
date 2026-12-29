r"""Contain the codes of the sources for the missing values."""

from __future__ import annotations

__all__ = ["find_missing_codes", "replace_missing_values"]

from typing import TYPE_CHECKING, Any

import polars as pl
from coola.validation import validate_isinstance

from xaidata.core.raw import RawData

if TYPE_CHECKING:
    from collections.abc import Collection


def find_missing_codes(series: pl.Series, codes: Collection[Any]) -> pl.Series:
    r"""Find the values of a column that are codes of missing values.

    Args:
        series: The column.
        codes: The codes. A code that the column does not have, even
            because of its type, is ignored.

    Returns:
        A boolean column, ``True`` where the value is one of the codes.
            It is ``False`` for the nulls.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core.missing import find_missing_codes
        >>> find_missing_codes(pl.Series([3, -9, None]), (-9, -8)).to_list()
        [False, True, False]

        ```
    """
    # The codes are compared in Python: polars raises for a code of another type.
    found = [value for value in series.unique().drop_nulls().to_list() if value in codes]
    if not found:
        return pl.repeat(value=False, n=len(series), dtype=pl.Boolean, eager=True).alias(
            series.name
        )
    return series.is_in(found).fill_null(value=False)


def replace_missing_values(raw: RawData, *, include_targets: bool = False) -> pl.DataFrame:
    r"""Replace the codes of missing values by nulls.

    The codes are the ``missing_codes`` of the columns of ``raw``. The
    columns without codes are left alone, so a negative value that is not a
    code is kept. No row or column is dropped, the types do not change
    and ``NaN`` is not replaced. The reason of a missing value, which
    some codes give, is lost.

    Args:
        raw: The dataset. It is not changed.
        include_targets: If ``True``, the codes of the targets are also
            replaced.

    Returns:
        A new frame, where the codes are nulls. Its rows are in the order
            of ``raw.frame``, so they stay aligned with it.

    Raises:
        TypeError: if ``raw`` is not a ``RawData`` or
            ``include_targets`` is not a ``bool``.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo, RawData, replace_missing_values
        >>> info = DatasetInfo(
        ...     license="CC0 1.0",
        ...     name="toy",
        ...     columns={"age": Column(pl.Int64, "numerical", missing_codes=(-9,))},
        ... )
        >>> raw = RawData(pl.DataFrame({"age": [30, -9]}), info)
        >>> replace_missing_values(raw)["age"].to_list()
        [None, 30]

        ```
    """
    validate_isinstance(raw, RawData, name="raw")
    validate_isinstance(include_targets, bool, name="include_targets")
    expressions = [
        pl.when(pl.lit(find_missing_codes(raw.frame[name], column.missing_codes)))
        .then(None)
        .otherwise(pl.col(name))
        .alias(name)
        for name, column in raw.info.columns.items()
        if column.missing_codes and (include_targets or name not in raw.target_names)
    ]
    return raw.frame.with_columns(expressions)
