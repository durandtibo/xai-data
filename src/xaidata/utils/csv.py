r"""Contain the reading of CSV files."""

from __future__ import annotations

__all__ = ["read_csv"]

from typing import TYPE_CHECKING

import polars as pl
from coola.validation import validate_isinstance

if TYPE_CHECKING:
    import builtins
    from collections.abc import Mapping
    from pathlib import Path


def read_csv(
    source: Path | bytes,
    schema: Mapping[str, pl.DataType | builtins.type[pl.DataType]],
    *,
    has_header: bool = True,
    separator: str = ",",
    null_values: str | None = None,
) -> pl.DataFrame:
    r"""Read a delimited file with the types of its columns.

    The types are given, not guessed. The integer, float and boolean
    columns are parsed by the reader. The other ones are read as
    strings, then cast, so identifiers keep their leading zeros. A
    boolean is written as ``true`` or ``false``, a date as
    ``YYYY-MM-DD``, a time as ``HH:MM:SS`` and a datetime as
    ``YYYY-MM-DD HH:MM:SS``. An empty field is a null, and so is
    ``null_values``. A datetime of a type with a time zone is read as
    UTC, then converted to the time zone.

    Args:
        source: The path of the file, or its content, for example a
            member of an archive.
        schema: The type of each column. With a header, a column of the
            file that it does not have is read with the type that
            ``polars`` guesses, and an integer, float, boolean or string
            column of the schema that is not in the file is ignored.
            Without a header, it gives all the columns of the file, in
            their order.
        has_header: If ``True``, the first line gives the names of the
            columns.
        separator: The character that separates the values.
        null_values: A text that is read as a null, in every column.
            ``None`` means that only an empty field is one.

    Returns:
        The frame, with the columns of the file.

    Raises:
        TypeError: if ``has_header`` is not a ``bool``.
        OSError: if the file cannot be read, for example if it does not
            exist.
        polars.exceptions.NoDataError: if the file is empty.
        polars.exceptions.ColumnNotFoundError: if a column of the schema
            that is cast is not in the file.
        polars.exceptions.ComputeError: if a number or a boolean cannot
            be parsed, or a line has too many values.
        polars.exceptions.SchemaError: without a header, if the first
            line does not have one value per column of the schema.
        polars.exceptions.InvalidOperationError: if a value cannot be
            cast, for example an unknown category or a date or a time in
            another format.

    Example:
        ```pycon
        >>> from pathlib import Path
        >>> from tempfile import TemporaryDirectory
        >>> import polars as pl
        >>> from xaidata.utils.csv import read_csv
        >>> with TemporaryDirectory() as directory:
        ...     path = Path(directory) / "data.csv"
        ...     _ = path.write_text("id,day\n007,2013-08-14\n")
        ...     frame = read_csv(path, {"id": pl.String, "day": pl.Date})
        ...
        >>> frame.rows()
        [('007', datetime.date(2013, 8, 14))]

        ```
    """
    validate_isinstance(has_header, bool, name="has_header")
    parsed = {
        name
        for name, dtype in schema.items()
        if dtype.is_integer() or dtype.is_float() or dtype == pl.Boolean
    }
    overrides = {name: dtype if name in parsed else pl.String for name, dtype in schema.items()}
    expressions = []
    for name, dtype in schema.items():
        if name in parsed or dtype == pl.String:
            continue
        if dtype == pl.Date:
            expression = pl.col(name).str.to_date("%Y-%m-%d")
        elif dtype == pl.Time:
            expression = pl.col(name).str.to_time("%H:%M:%S")
        elif dtype == pl.Datetime:
            expression = pl.col(name).str.to_datetime("%Y-%m-%d %H:%M:%S").cast(dtype)
        else:
            expression = pl.col(name).cast(dtype)
        expressions.append(expression)
    # Without a header, the schema names the columns, in their order.
    return pl.read_csv(
        source,
        has_header=has_header,
        separator=separator,
        null_values=null_values,
        schema=None if has_header else overrides,
        schema_overrides=overrides if has_header else None,
    ).with_columns(expressions)
