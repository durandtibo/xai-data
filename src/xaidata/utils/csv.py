r"""Contain the reading of CSV files."""

from __future__ import annotations

__all__ = ["read_csv"]

from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    import builtins
    from collections.abc import Mapping
    from pathlib import Path


def read_csv(
    path: Path, schema: Mapping[str, pl.DataType | builtins.type[pl.DataType]]
) -> pl.DataFrame:
    r"""Read a CSV file with the types of its columns.

    The types are given, not guessed. The integer, float and boolean
    columns are parsed by the reader. The other ones are read as
    strings, then cast, so identifiers keep their leading zeros. A
    boolean is written as ``true`` or ``false``, a date as
    ``YYYY-MM-DD``, a time as ``HH:MM:SS`` and a datetime as
    ``YYYY-MM-DD HH:MM:SS``. An empty field is a null. A datetime of a
    type with a time zone is read as UTC, then converted to the time
    zone.

    Args:
        path: The path of the file, which has a header.
        schema: The type of each column. A column of the file that it
            does not have is read with the type that ``polars`` guesses.
            An integer, float, boolean or string column of the schema
            that is not in the file is ignored.

    Returns:
        The frame, with the columns of the file.

    Raises:
        OSError: if the file cannot be read, for example if it does not
            exist.
        polars.exceptions.NoDataError: if the file is empty.
        polars.exceptions.ColumnNotFoundError: if a column of the schema
            that is cast is not in the file.
        polars.exceptions.ComputeError: if a number or a boolean cannot
            be parsed.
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
    return pl.read_csv(path, schema_overrides=overrides).with_columns(expressions)
