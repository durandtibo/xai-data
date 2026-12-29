r"""Contain the description of a ``polars`` type."""

from __future__ import annotations

__all__ = ["describe_dtype"]

import polars as pl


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
