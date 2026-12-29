r"""Contain the descriptions of ``polars`` types and schemas."""

from __future__ import annotations

__all__ = ["describe_dtype", "describe_schema_differences"]

from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Mapping


def describe_dtype(dtype: pl.DataType | type[pl.DataType] | pl.datatypes.DataTypeClass) -> str:
    r"""Describe a type without showing a value of the data.

    The categories of a ``pl.Enum`` can be values of the data, so they
    are counted, not shown, also in a ``pl.List``, a ``pl.Array`` or a
    ``pl.Struct``.

    Args:
        dtype: The type.

    Returns:
        The description, which is ``str(dtype)`` for a type without
            categories.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.utils.dtype import describe_dtype
        >>> describe_dtype(pl.Enum(["a", "b"]))
        'Enum of 2 categories'
        >>> describe_dtype(pl.Int64)
        'Int64'

        ```
    """
    if isinstance(dtype, pl.Enum):
        return f"Enum of {len(dtype.categories)} categories"
    if isinstance(dtype, pl.List):
        return f"List({describe_dtype(dtype.inner)})"
    if isinstance(dtype, pl.Array):
        return f"Array({describe_dtype(dtype.inner)}, size={dtype.size})"
    if isinstance(dtype, pl.Struct):
        fields = ", ".join(
            f"{field.name!r}: {describe_dtype(field.dtype)}" for field in dtype.fields
        )
        return f"Struct({{{fields}}})"
    return str(dtype)


def describe_schema_differences(
    schema: Mapping[str, pl.DataType | type[pl.DataType] | pl.datatypes.DataTypeClass],
    expected: Mapping[str, pl.DataType | type[pl.DataType] | pl.datatypes.DataTypeClass],
) -> str:
    r"""Describe how a schema differs from the expected one.

    No value of the data is shown, see ``describe_dtype``.

    Args:
        schema: The type of each column, by name.
        expected: The expected type of each column, by name.

    Returns:
        The missing columns, the unexpected ones and the wrong types,
            separated by semicolons, or ``in another order`` if only
            the order differs. An empty string if the names, types and
            order are the expected ones.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.utils.dtype import describe_schema_differences
        >>> describe_schema_differences({"x": pl.String}, {"x": pl.Int64, "y": pl.Int64})
        "missing ['y']; x: String, expected Int64"
        >>> describe_schema_differences({"x": pl.Int64}, {"x": pl.Int64})
        ''

        ```
    """
    missing = [name for name in expected if name not in schema]
    unexpected = [name for name in schema if name not in expected]
    problems = []
    if missing:
        problems.append(f"missing {missing}")
    if unexpected:
        problems.append(f"unexpected {unexpected}")
    problems.extend(
        f"{name}: {describe_dtype(schema[name])}, expected {describe_dtype(dtype)}"
        for name, dtype in expected.items()
        if name in schema and schema[name] != dtype
    )
    if not problems and list(schema) != list(expected):
        return "in another order"
    return "; ".join(problems)
