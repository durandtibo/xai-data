r"""Contain the checks of the frame of a dataset."""

from __future__ import annotations

__all__ = ["check_frame"]

from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from xaidata.core.info import DatasetInfo


def check_frame(frame: pl.DataFrame, info: DatasetInfo) -> None:
    r"""Check that a frame is the one that a dataset declares.

    A dataset runs this check before a frame is saved and after it is
    loaded.

    Args:
        frame: The frame to check.
        info: The declaration of the dataset.

    Raises:
        RuntimeError: if the frame has no row, does not have
            ``info.num_rows`` rows, does not have the columns and types
            of ``info.columns`` in their order, has a null or a ``NaN``
            in a target, or has a value that is not one of the levels of
            its column. A null and a code of a missing value are
            accepted in a column with levels.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.core.check import check_frame
        >>> info = DatasetInfo(name="toy", license="CC0 1.0", columns={"x": Column(pl.Int64)})
        >>> check_frame(pl.DataFrame({"x": [1]}), info)

        ```
    """
    name, num_rows = info.name, info.num_rows
    if frame.height == 0:
        msg = f"The data of {name!r} has no row"
        raise RuntimeError(msg)
    if num_rows is not None and frame.height != num_rows:
        msg = f"The data of {name!r} has {frame.height} rows, expected {num_rows}"
        raise RuntimeError(msg)
    _check_schema(frame, info)
    _check_targets(frame, info)
    _check_levels(frame, info)


def _check_targets(frame: pl.DataFrame, info: DatasetInfo) -> None:
    r"""Check that the targets have no null and no ``NaN``.

    Args:
        frame: The frame to check, which has the columns of ``info``.
        info: The declaration of the dataset.

    Raises:
        RuntimeError: if a target has a null or a ``NaN``.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.core.check import _check_targets
        >>> info = DatasetInfo(
        ...     license="CC0 1.0", targets=("y",), columns={"y": Column(pl.Float64)}
        ... )
        >>> _check_targets(pl.DataFrame({"y": [1.0]}), info)

        ```
    """
    for target in info.targets:
        series = frame[target]
        if series.null_count():
            msg = f"The target {target!r} of {info.name!r} has null values"
            raise RuntimeError(msg)
        if series.dtype.is_float() and series.is_nan().any():
            msg = f"The target {target!r} of {info.name!r} has NaN values"
            raise RuntimeError(msg)


def _check_levels(frame: pl.DataFrame, info: DatasetInfo) -> None:
    r"""Check that the columns with levels have no other value.

    A null and a code of a missing value are accepted. The type of a
    ``pl.Enum`` column already refuses the other values.

    Args:
        frame: The frame to check, which has the columns and types of
            ``info``.
        info: The declaration of the dataset.

    Raises:
        RuntimeError: if a column has a value that is not one of its
            levels or of its codes.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.core.check import _check_levels
        >>> info = DatasetInfo(
        ...     license="CC0 1.0", columns={"y": Column(pl.Int64, levels=(0, 1))}
        ... )
        >>> _check_levels(pl.DataFrame({"y": [1, None]}), info)

        ```
    """
    for name, column in info.columns.items():
        if column.levels is None or isinstance(column.dtype, pl.Enum):
            continue
        series = frame[name]
        allowed = pl.Series((*column.levels, *column.missing_codes), dtype=series.dtype)
        count = (~series.drop_nulls().is_in(allowed.implode())).sum()
        if count:
            msg = (
                f"The column {name!r} of {info.name!r} has {count} values that are not among "
                f"its levels {column.levels}: the source may have changed"
            )
            raise RuntimeError(msg)


def _check_schema(frame: pl.DataFrame, info: DatasetInfo) -> None:
    r"""Check the names, the order and the types of the columns.

    Args:
        frame: The frame to check.
        info: The declaration of the dataset.

    Raises:
        RuntimeError: if the frame does not match ``info.columns``.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.core.check import _check_schema
        >>> info = DatasetInfo(license="CC0 1.0", columns={"x": Column(pl.Int64)})
        >>> _check_schema(pl.DataFrame({"x": [1]}), info)

        ```
    """
    expected = info.columns
    if frame.columns != list(expected):
        missing = [column for column in expected if column not in frame.columns]
        unexpected = [column for column in frame.columns if column not in expected]
        msg = (
            f"The columns of {info.name!r} are not the expected ones (missing: "
            f"{missing}, unexpected: {unexpected}, or in another order)"
        )
        raise RuntimeError(msg)
    for column, declared in expected.items():
        if frame.schema[column] != declared.dtype:
            msg = (
                f"The column {column!r} has the type {frame.schema[column]}, "
                f"expected {declared.dtype}"
            )
            raise RuntimeError(msg)
