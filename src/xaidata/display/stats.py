r"""Contain the values that the displays of the datasets show.

They are computed here, once, so every display shows the same ones. A
``make_*_report`` function describes a whole display.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = [
    "CatalogRow",
    "ColumnStats",
    "SummaryStats",
    "compute_catalog",
    "compute_summary",
    "make_check_report",
    "make_status_report",
    "resolve_infos",
]

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from xaidata.core.missing import find_missing_codes
from xaidata.datasets import get_dataset_class, list_datasets
from xaidata.datasets.registry import resolve_names
from xaidata.display.report import Cell, Report, Table

if TYPE_CHECKING:
    from collections.abc import Iterable
    from datetime import datetime
    from pathlib import Path

    from xaidata.core.check import CheckReport
    from xaidata.core.info import Column, DatasetInfo, TaskType
    from xaidata.core.raw import RawData


@dataclass(frozen=True)
class ColumnStats:
    r"""The values shown for one column of a dataset.

    Args:
        name: The name of the column.
        dtype: The name of its type in ``polars``.
        column_type: Its column type, such as ``"categorical"``, or an
            empty string for a column without type.
        nulls: The number of nulls.
        missing: The number of missing values: the nulls and the codes
            of ``missing_codes``.
        distinct: The number of distinct values, without the nulls.
        minimum: The minimum of numbers and dates, else an empty string.
        maximum: The maximum of numbers and dates, else an empty string.
        mean: The mean of a numerical column of numbers, without the
            missing values and ``NaN``, else an empty string.
        std: The sample standard deviation of the same values, or an
            empty string if there are fewer than two.

    Example:
        ```pycon
        >>> from xaidata.display.stats import ColumnStats
        >>> ColumnStats("age", "Int64", "numerical", 0, 0, 1, "20", "20", "20", "").name
        'age'

        ```
    """

    name: str
    dtype: str
    column_type: str
    nulls: int
    missing: int
    distinct: int
    minimum: str
    maximum: str
    mean: str
    std: str


@dataclass(frozen=True)
class SummaryStats:
    r"""The values shown for the summary of a dataset.

    Args:
        num_rows: The number of rows.
        num_columns: The number of columns.
        num_duplicated_rows: The number of copies of a row beyond the
            first one.
        tasks: One line per target with a task.
        columns: The values of each column, in the order of the frame.

    Example:
        ```pycon
        >>> from xaidata.display.stats import SummaryStats
        >>> SummaryStats(1, 0, 0, (), ()).num_rows
        1

        ```
    """

    num_rows: int
    num_columns: int
    num_duplicated_rows: int
    tasks: tuple[str, ...]
    columns: tuple[ColumnStats, ...]


@dataclass(frozen=True)
class CatalogRow:
    r"""The values shown for one dataset of the catalog.

    Args:
        name: The name of the dataset.
        num_rows: The declared number of rows, or ``None``.
        num_features: The number of names of ``feature_names``.
        num_leaking: The number of columns that ``feature_names`` leaves
            out only because of their ``leakage`` role.
        tasks: The target and task of each target with a task.

    Example:
        ```pycon
        >>> from xaidata.display.stats import CatalogRow
        >>> CatalogRow("toy", None, 1, 0, ()).num_features
        1

        ```
    """

    name: str
    num_rows: int | None
    num_features: int
    num_leaking: int
    tasks: tuple[str, ...]


def make_check_report(report: CheckReport) -> Report:
    r"""Describe the display of the report of the checks of a dataset.

    Args:
        report: The report of the checks.

    Returns:
        The description, with one row per check. Its tone is ``good`` if
            every check passed and ``bad`` otherwise.

    Example:
        ```pycon
        >>> from xaidata.core import CheckReport, CheckResult
        >>> from xaidata.display.stats import make_check_report
        >>> report = CheckReport("toy", (CheckResult("rows", passed=True, detail="1"),))
        >>> make_check_report(report).title
        'toy: 1 of 1 checks passed'

        ```
    """
    rows = tuple(
        (
            Cell("✓", "good") if result.passed else Cell("✗", "bad"),
            Cell(result.name),
            Cell(result.detail, "" if result.passed else "bad"),
        )
        for result in report.results
    )
    passed = sum(result.passed for result in report.results)
    return Report(
        title=f"{report.dataset}: {passed} of {len(report.results)} checks passed",
        tables=(Table(("", "check", "detail"), rows),),
        tone="good" if report.passed else "bad",
    )


def make_status_report(
    names: Iterable[str] | None = None, *, data_dir: Path | str | None = None
) -> Report:
    r"""Describe the display of the status of datasets on the disk.

    Nothing is downloaded, and the Parquet files are not read.

    Args:
        names: The names of the datasets. ``None`` means the ones of
            the registered datasets. A name given twice is listed once.
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Returns:
        The description, with one row per name, in the order of
            ``names``.

    Raises:
        TypeError: if ``names`` is a ``str`` instead of several names.
        ValueError: if a name is unknown, if ``data_dir`` is ``None``
            and ``XAI_DATA_DIR`` is not defined, or if ``data_dir`` is
            not a valid directory, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from tempfile import TemporaryDirectory
        >>> from xaidata.display.stats import make_status_report
        >>> with TemporaryDirectory() as directory:
        ...     make_status_report(["compas"], data_dir=directory).title
        ...
        '0 of 1 datasets downloaded'

        ```
    """
    rows = []
    downloaded_count = 0
    for name in resolve_names(names):
        dataset = get_dataset_class(name)(data_dir=data_dir)
        downloaded = dataset.is_downloaded()
        downloaded_count += downloaded
        rows.append(
            (
                Cell(name),
                Cell("yes", "good") if downloaded else Cell("no", "bad"),
                Cell(_format_time(dataset.download_time()) if downloaded else ""),
                Cell(str(dataset.info.version)),
                Cell(_format_size(dataset.cache_path.stat().st_size) if downloaded else ""),
                Cell(str(dataset.cache_path)),
            )
        )
    headers = ("name", "downloaded", "downloaded at (UTC)", "version", "size", "path")
    return Report(
        title=f"{downloaded_count} of {len(rows)} datasets downloaded",
        tables=(Table(headers, tuple(rows), right=("version", "size")),),
    )


def compute_summary(raw: RawData) -> SummaryStats:
    r"""Compute the values of the summary of a dataset.

    For each target with a task, the line gives the task and, for a
    classification, the number of rows of each level, and of nulls if
    the target has some.

    Args:
        raw: The dataset.

    Returns:
        The values.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo, RawData
        >>> from xaidata.display.stats import compute_summary
        >>> info = DatasetInfo(
        ...     license="CC0 1.0", name="toy", columns={"age": Column(pl.Int64, "numerical")}
        ... )
        >>> compute_summary(RawData(pl.DataFrame({"age": [20]}), info)).num_rows
        1

        ```
    """
    declared = raw.info.columns
    columns = []
    for series in raw.frame.iter_columns():
        minimum, maximum = _format_range(series)
        column = declared[series.name]
        codes = find_missing_codes(series, column.missing_codes)
        # Numbers can encode categories, which have no mean.
        mean, std = _format_moments(series.filter(~codes) if column.type == "numerical" else None)
        columns.append(
            ColumnStats(
                name=series.name,
                dtype=series.dtype.base_type().__name__,
                column_type=_format_type(column),
                nulls=series.null_count(),
                missing=series.null_count() + int(codes.sum()),
                distinct=series.drop_nulls().n_unique(),
                minimum=minimum,
                maximum=maximum,
                mean=mean,
                std=std,
            )
        )
    return SummaryStats(
        num_rows=raw.frame.height,
        num_columns=raw.frame.width,
        num_duplicated_rows=raw.frame.height - raw.frame.unique().height,
        tasks=tuple(_format_task(raw.frame[name], task) for name, task in raw.info.tasks.items()),
        columns=tuple(columns),
    )


def compute_catalog(infos: Iterable[DatasetInfo]) -> tuple[CatalogRow, ...]:
    r"""Compute the values of the catalog from what datasets declare.

    Nothing is downloaded or read.

    Args:
        infos: The declarations of the datasets.

    Returns:
        One row per declaration, in the order of ``infos``.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.display.stats import compute_catalog
        >>> info = DatasetInfo(
        ...     license="CC0 1.0", name="toy", columns={"x": Column(pl.Int64, "numerical")}
        ... )
        >>> compute_catalog([info])
        (CatalogRow(name='toy', num_rows=None, num_features=1, num_leaking=0, tasks=()),)

        ```
    """
    rows = []
    for info in infos:
        features = info.feature_names()
        with_leakage = info.feature_names(include_leakage=True)
        rows.append(
            CatalogRow(
                name=info.name,
                num_rows=info.num_rows,
                num_features=len(features),
                num_leaking=len(with_leakage) - len(features),
                tasks=tuple(f"{name}: {task}" for name, task in info.tasks.items()),
            )
        )
    return tuple(rows)


def resolve_infos(infos: Iterable[DatasetInfo] | None) -> tuple[DatasetInfo, ...]:
    r"""Return the declarations that a catalog shows.

    Args:
        infos: The declarations of the datasets. ``None`` means the
            ones of the registered datasets.

    Returns:
        The declarations, in a tuple, so they can be read several times.
            The registered ones are sorted by name.

    Example:
        ```pycon
        >>> from xaidata.display.stats import resolve_infos
        >>> "compas" in [info.name for info in resolve_infos(None)]
        True

        ```
    """
    if infos is None:
        return tuple(get_dataset_class(name).info for name in list_datasets())
    return tuple(infos)


def _format_type(column: Column) -> str:
    r"""Format the column type of a column of the summary.

    Args:
        column: The declaration of the column.

    Returns:
        The type, or an empty string for a column without type, which is
            an identifier, a date or a text.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column
        >>> from xaidata.display.stats import _format_type
        >>> _format_type(Column(pl.Date, roles=("date",)))
        ''

        ```
    """
    return str(column.type or "")


def _format_task(series: pl.Series, task: TaskType) -> str:
    r"""Format the line of the task of a target.

    Args:
        series: The values of the target.
        task: The task of the target.

    Returns:
        The line, with the number of rows of each level for a
            classification.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core.info import TaskType
        >>> from xaidata.display.stats import _format_task
        >>> _format_task(pl.Series("y", [1, 0, 1]), TaskType.BINARY_CLASSIFICATION)
        'task of y: binary_classification (0: 1, 1: 2)'

        ```
    """
    line = f"task of {series.name}: {task}"
    if task.endswith("classification"):
        # The default name of the counts, ``count``, can be the name of the target.
        counts = series.value_counts(name=f"{series.name}_count").sort(series.name)
        levels = ", ".join(f"{level}: {count:,}" for level, count in counts.iter_rows())
        line = f"{line} ({levels})"
    return line


def _format_range(series: pl.Series) -> tuple[str, str]:
    r"""Format the minimum and the maximum of a column.

    Args:
        series: The column.

    Returns:
        The minimum and the maximum, or two empty strings if the column
            is not numeric or temporal, or has no value.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.display.stats import _format_range
        >>> _format_range(pl.Series([3, None, 1]))
        ('1', '3')

        ```
    """
    if not (series.dtype.is_numeric() or series.dtype.is_temporal()):
        return "", ""
    minimum, maximum = series.min(), series.max()
    if minimum is None:
        return "", ""
    if series.dtype.is_float():
        return f"{minimum:.6g}", f"{maximum:.6g}"
    return str(minimum), str(maximum)


def _format_moments(series: pl.Series | None) -> tuple[str, str]:
    r"""Format the mean and the standard deviation of a column.

    Args:
        series: The values of the column, without the codes of missing
            values, or ``None`` for a column that has no mean.

    Returns:
        The mean and the sample standard deviation of the values that
            are not null nor ``NaN``. Each one is an empty string if it
            cannot be computed or is not finite, and both are if the
            column is not numeric.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.display.stats import _format_moments
        >>> _format_moments(pl.Series([3, None, 1]))
        ('2', '1.41421')

        ```
    """
    if series is None or not series.dtype.is_numeric():
        return "", ""
    values = series.cast(pl.Float64).drop_nulls().drop_nans()
    mean, std = (
        f"{value:.6g}" if isinstance(value, float) and math.isfinite(value) else ""
        for value in (values.mean(), values.std())
    )
    return mean, std


def _format_time(time: datetime | None) -> str:
    r"""Format the time of a download.

    Args:
        time: The time, in UTC, or ``None`` if it is not known.

    Returns:
        The date and the time to the second, or ``"unknown"``.

    Example:
        ```pycon
        >>> from datetime import datetime, timezone
        >>> from xaidata.display.stats import _format_time
        >>> _format_time(datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc))
        '2026-01-02 03:04:05'

        ```
    """
    return "unknown" if time is None else f"{time:%Y-%m-%d %H:%M:%S}"


def _format_size(size: int) -> str:
    r"""Format the size of a file, with decimal units.

    Args:
        size: The number of bytes.

    Returns:
        The size in bytes below 1,000, else in kB, MB or GB with one
            decimal.

    Example:
        ```pycon
        >>> from xaidata.display.stats import _format_size
        >>> _format_size(1_500_000)
        '1.5 MB'

        ```
    """
    if size < 1000:
        return f"{size} B"
    value = size / 1000
    for unit in ("kB", "MB"):
        # The rounded value, so that 999,999 bytes is not shown as 1000.0 kB.
        if round(value, 1) < 1000:
            return f"{value:.1f} {unit}"
        value /= 1000
    return f"{value:.1f} GB"
