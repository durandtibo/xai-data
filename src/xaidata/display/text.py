r"""Contain the renderer of a display in plain text and the
``format_*`` functions of the displays.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = [
    "format_catalog",
    "format_check_report",
    "format_overview",
    "format_status",
    "format_summary",
    "to_text",
]

from typing import TYPE_CHECKING

from xaidata.display.stats import (
    make_catalog_report,
    make_check_report,
    make_overview_report,
    make_status_report,
    make_summary_report,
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
    notes and the tables. The columns of ``Table.below`` are listed
    under their table, then come its notes. The tones are ignored.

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
        kept = [i for i, header in enumerate(table.headers) if header not in table.below]
        headers = [table.headers[i] for i in kept]
        rows = [[row[i].text for i in kept] for row in table.rows]
        lines.append(format_table(headers, rows, right=table.right))
        lines.extend(
            f"{header} of {row[0].text}: {cell.text}"
            for row in table.rows
            for header, cell in zip(table.headers, row, strict=True)
            if header in table.below
        )
        lines.extend(table.notes)
    return "\n".join(lines)


def format_summary(raw: RawData) -> str:
    r"""Format the summary of a dataset.

    It gives the name of the dataset, the number of rows and columns, the number of duplicated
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

    Raises:
        TypeError: if ``raw`` is not a ``RawData``.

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
    return to_text(make_summary_report(raw))


def format_overview(info: DatasetInfo) -> str:
    r"""Format what a dataset declares.

    It gives the number of rows if it is declared, the targets with their
    tasks and positive classes, the license, the source if it is declared
    and a table of the columns with their types and roles, in the order of
    the declaration. The levels, the codes of missing values and the
    descriptions are shown if at least one column has one. Nothing is
    downloaded or read.

    Args:
        info: The declaration of the dataset.

    Returns:
        The overview, on several lines.

    Raises:
        TypeError: if ``info`` is not a ``DatasetInfo``.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.display import format_overview
        >>> info = DatasetInfo(
        ...     license="CC0 1.0", name="toy", columns={"x": Column(pl.Int64, "numerical")}
        ... )
        >>> overview = format_overview(info)

        ```
    """
    return to_text(make_overview_report(info))


def format_catalog(infos: Iterable[DatasetInfo] | None = None) -> str:
    r"""Format the catalog of datasets from what they declare.

    Nothing is downloaded or read. It gives the number of datasets and,
    for each one, its name, its numbers of rows and of features and the
    task of each target, then, below the table, its license, and the
    sources that are declared. The number of features is the one of
    ``feature_names``.

    Args:
        infos: The declarations of the datasets. ``None`` means the
            ones of the registered datasets.

    Returns:
        The catalog, on several lines.

    Raises:
        TypeError: if ``infos`` is not an iterable of ``DatasetInfo``.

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
    return to_text(make_catalog_report(infos))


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
        TypeError: if ``names`` is a ``str`` or is not an iterable.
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

    Raises:
        TypeError: if ``report`` is not a ``CheckReport``.

    Example:
        ```pycon
        >>> from xaidata.core import CheckReport, CheckResult
        >>> from xaidata.display import format_check_report
        >>> report = CheckReport("toy", (CheckResult("rows", passed=True, detail="1"),))
        >>> text = format_check_report(report)

        ```
    """
    return to_text(make_check_report(report))
