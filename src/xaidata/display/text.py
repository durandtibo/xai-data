r"""Contain the summary of a dataset, the catalog of the datasets and the
report of the checks, in plain text.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = [
    "format_catalog",
    "format_check_report",
    "format_status",
    "format_summary",
    "to_text",
]

from typing import TYPE_CHECKING

from xaidata.display.stats import (
    compute_catalog,
    compute_summary,
    make_check_report,
    make_status_report,
    resolve_infos,
)
from xaidata.utils.table import format_table

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from xaidata.core.check import CheckReport
    from xaidata.core.info import DatasetInfo
    from xaidata.core.raw import RawData
    from xaidata.display.report import Report


def to_text(report: Report) -> str:
    r"""Write the description of a display in plain text.

    The title comes first, then one ``label: value`` line per field, the
    notes and the tables. The tones are ignored.

    Args:
        report: The description.

    Returns:
        The display, on several lines.

    Example:
        ```pycon
        >>> from xaidata.display.report import Cell, Report, Table
        >>> from xaidata.display.text import to_text
        >>> print(to_text(Report("toy", tables=(Table(("name",), ((Cell("a"),),)),))))
        toy
        name
        ----
        a

        ```
    """
    lines = [report.title, *(f"{label}: {value}" for label, value in report.fields), *report.notes]
    for table in report.tables:
        rows = [[cell.text for cell in row] for row in table.rows]
        lines.append(format_table(table.headers, rows, right=table.right))
    return "\n".join(lines)


def format_summary(raw: RawData) -> str:
    r"""Format the summary of a dataset.

    It gives the number of rows and columns, the number of duplicated
    rows (the copies of a row beyond the first one, which a random split
    can put in both parts), the targets, the license, the source if it is
    declared and, for each column, its type in ``polars`` and its column type
    (``categorical``, ...), its numbers of nulls, of missing values
    (nulls and codes of ``missing_codes``) and of distinct values
    for numbers and dates, its minimum and maximum and, for a
    numerical column, its mean and sample standard deviation, without
    the missing values. For each target
    with a task, the task is shown and, for a classification, the number
    of rows of each level, and of nulls if the target has some. Apart
    from these statistics and the levels of these targets, no
    value of the data is shown.

    Args:
        raw: The dataset.

    Returns:
        The summary, on several lines.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo, RawData
        >>> from xaidata.display import format_summary
        >>> info = DatasetInfo(
        ...     license="CC0 1.0", name="toy", columns={"age": Column(pl.Int64, "numerical")}
        ... )
        >>> raw = RawData(pl.DataFrame({"age": [20]}), info)
        >>> summary = format_summary(raw)

        ```
    """
    stats = compute_summary(raw)
    rows = [
        [
            column.name,
            column.dtype,
            column.column_type,
            str(column.nulls),
            str(column.missing),
            str(column.distinct),
            column.minimum,
            column.maximum,
            column.mean,
            column.std,
        ]
        for column in stats.columns
    ]
    numbers = ("nulls", "missing", "distinct", "min", "max", "mean", "std")
    return "\n".join(
        [
            f"{stats.num_rows:,} rows, {stats.num_columns} columns",
            f"duplicated rows: {stats.num_duplicated_rows:,}",
            f"targets: {', '.join(raw.target_names)}",
            *stats.tasks,
            f"license: {raw.info.license}",
            *([] if raw.info.source is None else [f"source: {raw.info.source}"]),
            "The license and metadata may be inaccurate or out of date: check the original source.",
            format_table(["column", "type", "column type", *numbers], rows, right=numbers),
        ]
    )


def format_catalog(infos: Iterable[DatasetInfo] | None = None) -> str:
    r"""Format the catalog of datasets from what they declare.

    Nothing is downloaded or read. For each dataset, it gives its name,
    its numbers of rows, of features and of leaking columns and the
    task of each target, then, below the table, its license and the
    source if it is declared. The number of features is the one of
    ``feature_names``. The leaking columns are the ones that it leaves
    out only because of their ``leakage`` role.

    Args:
        infos: The declarations of the datasets. ``None`` means the
            ones of the registered datasets.

    Returns:
        The catalog, on several lines.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.display import format_catalog
        >>> info = DatasetInfo(
        ...     license="CC0 1.0", name="toy", columns={"x": Column(pl.Int64, "numerical")}
        ... )
        >>> catalog = format_catalog([info])

        ```
    """
    infos = resolve_infos(infos)
    rows = [
        [
            row.name,
            "" if row.num_rows is None else f"{row.num_rows:,}",
            str(row.num_features),
            str(row.num_leaking),
            ", ".join(row.tasks),
        ]
        for row in compute_catalog(infos)
    ]
    licenses = []
    for info in infos:
        licenses.append(f"license of {info.name}: {info.license}")
        if info.source is not None:
            licenses.append(f"source of {info.name}: {info.source}")
    numbers = ("rows", "features", "leaking")
    return "\n".join(
        [
            "The licenses and metadata may be inaccurate or out of date: check the original sources.",
            format_table(["dataset", *numbers, "tasks"], rows, right=numbers),
            *licenses,
        ]
    )


def format_status(names: Iterable[str] | None = None, *, data_dir: Path | str | None = None) -> str:
    r"""Format the status of datasets on the disk.

    For each dataset, it gives its name, if it is downloaded, when the
    download was completed (in UTC), the version of its frame, the size
    of its Parquet file and the path of this file, where it is or will
    be. Nothing is downloaded, and the files are not read: a downloaded
    file can be damaged, see ``BaseDataset.check``.

    Args:
        names: The names of the datasets. ``None`` means the ones of
            the registered datasets. A name given twice is listed once.
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Returns:
        The status, on several lines.

    Raises:
        TypeError: if ``names`` is a ``str`` instead of several names.
        ValueError: if a name is unknown, if ``data_dir`` is ``None``
            and ``XAI_DATA_DIR`` is not defined, or if ``data_dir`` is
            not a valid directory, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from tempfile import TemporaryDirectory
        >>> from xaidata.display import format_status
        >>> with TemporaryDirectory() as directory:
        ...     text = format_status(data_dir=directory)
        ...

        ```
    """
    return to_text(make_status_report(names, data_dir=data_dir))


def format_check_report(report: CheckReport) -> str:
    r"""Format the report of the checks of a dataset.

    It gives the number of passed checks and, for each check, a ``✓`` if
    it passed and a ``✗`` otherwise, its name and its detail.

    Args:
        report: The report.

    Returns:
        The display, on several lines.

    Example:
        ```pycon
        >>> from xaidata.core import CheckReport, CheckResult
        >>> from xaidata.display import format_check_report
        >>> report = CheckReport("toy", (CheckResult("rows", passed=True, detail="1"),))
        >>> text = format_check_report(report)

        ```
    """
    return to_text(make_check_report(report))
