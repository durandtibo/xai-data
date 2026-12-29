r"""Contain the values that the displays of the datasets show.

They are computed here, once, so every display shows the same ones. A
``make_*_report`` function describes a whole display.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = [
    "make_catalog_report",
    "make_check_report",
    "make_overview_report",
    "make_status_report",
    "make_summary_report",
    "resolve_infos",
]

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import polars as pl
from coola.validation import validate_isinstance

from xaidata.core.check import CheckReport
from xaidata.core.info import DatasetInfo
from xaidata.core.missing import find_missing_codes
from xaidata.core.raw import RawData
from xaidata.datasets import get_dataset_class, list_datasets
from xaidata.datasets.registry import resolve_names
from xaidata.display.report import Cell, Report, Table

if TYPE_CHECKING:
    from datetime import datetime
    from pathlib import Path

    from xaidata.core.info import Column, TaskType


# The warnings about what the datasets declare.
_WARNING = "The license and metadata may be inaccurate or out of date: check the original source."
_CATALOG_WARNING = (
    "The licenses and metadata may be inaccurate or out of date: check the original sources."
)


def make_check_report(report: CheckReport) -> Report:
    r"""Describe the display of the report of the checks of a dataset.

    Args:
        report: The report of the checks.

    Returns:
        The description, with one row per check. Its tone is ``good`` if
            every check passed and ``bad`` otherwise.

    Raises:
        TypeError: if ``report`` is not a ``CheckReport``.

    Example:
        ```pycon
        >>> from xaidata.core import CheckReport, CheckResult
        >>> from xaidata.display.stats import make_check_report
        >>> report = CheckReport("toy", (CheckResult("rows", passed=True, detail="1"),))
        >>> make_check_report(report).title
        'toy: 1 of 1 checks passed'

        ```
    """
    validate_isinstance(report, CheckReport, name="report")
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
        TypeError: if ``names`` is a ``str`` or is not an iterable.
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


def make_summary_report(raw: RawData) -> Report:
    r"""Describe the display of the summary of a dataset.

    For each target with a task, a field gives the task and, for a
    classification, the number of rows of each level, and of nulls if
    the target has some.

    Args:
        raw: The dataset.

    Returns:
        The description, with one row per column, in the order of the
            frame. The numbers of nulls and of missing values that are
            not zero have the tone ``notice``.

    Raises:
        TypeError: if ``raw`` is not a ``RawData``.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo, RawData
        >>> from xaidata.display.stats import make_summary_report
        >>> info = DatasetInfo(
        ...     license="CC0 1.0", name="toy", columns={"age": Column(pl.Int64, "numerical")}
        ... )
        >>> make_summary_report(RawData(pl.DataFrame({"age": [20]}), info)).title
        'toy: 1 rows, 1 columns'

        ```
    """
    validate_isinstance(raw, RawData, name="raw")
    declared = raw.info.columns
    rows = []
    for series in raw.frame.iter_columns():
        minimum, maximum = _format_range(series)
        column = declared[series.name]
        codes = find_missing_codes(series, column.missing_codes)
        # Numbers can encode categories, which have no mean.
        mean, std = _format_moments(series.filter(~codes) if column.type == "numerical" else None)
        nulls = series.null_count()
        missing = nulls + int(codes.sum())
        rows.append(
            (
                Cell(series.name),
                Cell(series.dtype.base_type().__name__),
                Cell(_format_type(column)),
                Cell(str(nulls), "notice" if nulls else ""),
                Cell(str(missing), "notice" if missing else ""),
                Cell(str(series.drop_nulls().n_unique())),
                Cell(minimum),
                Cell(maximum),
                Cell(mean),
                Cell(std),
            )
        )
    numbers = ("nulls", "missing", "distinct", "min", "max", "mean", "std")
    duplicated = raw.frame.height - raw.frame.unique().height
    return Report(
        title=f"{raw.info.name}: {raw.frame.height:,} rows, {raw.frame.width} columns",
        fields=(
            ("duplicated rows", f"{duplicated:,}"),
            ("targets", ", ".join(raw.target_names)),
            *(_format_task(raw.frame[name], task) for name, task in raw.info.tasks.items()),
            ("license", raw.info.license),
            *(() if raw.info.source is None else (("source", raw.info.source),)),
        ),
        tables=(Table(("column", "type", "column type", *numbers), tuple(rows), right=numbers),),
        notes=(_WARNING,),
    )


def make_overview_report(info: DatasetInfo) -> Report:
    r"""Describe the display of what a dataset declares.

    Nothing is downloaded or read.

    Args:
        info: The declaration of the dataset.

    Returns:
        The description, with one row per column, in the order of the
            declaration. The table has a ``levels``, a ``missing codes``
            and a ``description`` column if at least one column has one.
            The field of the targets gives their positive class.

    Raises:
        TypeError: if ``info`` is not a ``DatasetInfo``.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from xaidata.display.stats import make_overview_report
        >>> info = DatasetInfo(
        ...     license="CC0 1.0", name="toy", columns={"x": Column(pl.Int64, "numerical")}
        ... )
        >>> make_overview_report(info).title
        'dataset toy'

        ```
    """
    validate_isinstance(info, DatasetInfo, name="info")
    tasks = info.tasks
    targets = ", ".join(
        _format_target(name, tasks[name], info.columns[name].positive_class)
        for name in info.targets
    )
    columns = info.columns.values()
    # A column of the table is shown only if at least one column of the data fills it.
    optional = tuple(
        (header, texts)
        for header, texts in (
            ("levels", tuple(_format_values(column.levels or ()) for column in columns)),
            ("missing codes", tuple(_format_values(column.missing_codes) for column in columns)),
            ("description", tuple(column.description or "" for column in columns)),
        )
        if any(texts)
    )
    rows = tuple(
        (
            Cell(name),
            Cell(info.schema[name].base_type().__name__),
            Cell(_format_type(column)),
            Cell(", ".join(column.roles)),
            *(Cell(texts[index]) for _, texts in optional),
        )
        for index, (name, column) in enumerate(info.columns.items())
    )
    headers = ("column", "type", "column type", "roles", *(header for header, _ in optional))
    return Report(
        title=f"dataset {info.name}",
        fields=(
            *(() if info.num_rows is None else (("rows", f"{info.num_rows:,}"),)),
            ("targets", targets or "none"),
            ("license", info.license),
            *(() if info.source is None else (("source", info.source),)),
        ),
        tables=(Table(headers, rows),),
        notes=(_WARNING,),
    )


def make_catalog_report(infos: Iterable[DatasetInfo] | None = None) -> Report:
    r"""Describe the display of the catalog of datasets.

    Nothing is downloaded or read.

    Args:
        infos: The declarations of the datasets. ``None`` means the
            ones of the registered datasets.

    Returns:
        The description, with one row per declaration, in the order of
            ``infos``. The sources are notes of the table.

    Raises:
        TypeError: if ``infos`` is not an iterable of ``DatasetInfo``.

    Example:
        ```pycon
        >>> from xaidata.display.stats import make_catalog_report
        >>> make_catalog_report([]).title
        'dataset catalog: 0 datasets'

        ```
    """
    infos = resolve_infos(infos)
    rows = tuple(
        (
            Cell(info.name),
            Cell("" if info.num_rows is None else f"{info.num_rows:,}"),
            Cell(str(len(info.feature_names()))),
            Cell(", ".join(f"{name}: {task}" for name, task in info.tasks.items())),
            Cell(info.license),
        )
        for info in infos
    )
    table = Table(
        ("name", "rows", "features", "tasks", "license"),
        rows,
        right=("rows", "features"),
        below=("license",),
        notes=tuple(
            f"source of {info.name}: {info.source}" for info in infos if info.source is not None
        ),
    )
    noun = "dataset" if len(infos) == 1 else "datasets"
    return Report(
        title=f"dataset catalog: {len(infos)} {noun}", tables=(table,), notes=(_CATALOG_WARNING,)
    )


def resolve_infos(infos: Iterable[DatasetInfo] | None) -> tuple[DatasetInfo, ...]:
    r"""Return the declarations that a catalog shows.

    Args:
        infos: The declarations of the datasets. ``None`` means the
            ones of the registered datasets.

    Returns:
        The declarations, in a tuple, so they can be read several times.
            The registered ones are sorted by name.

    Raises:
        TypeError: if ``infos`` is not an iterable of ``DatasetInfo``.

    Example:
        ```pycon
        >>> from xaidata.display.stats import resolve_infos
        >>> "compas" in [info.name for info in resolve_infos(None)]
        True

        ```
    """
    if infos is None:
        return tuple(get_dataset_class(name).info for name in list_datasets())
    validate_isinstance(infos, Iterable, name="infos")
    infos = tuple(infos)
    for info in infos:
        validate_isinstance(info, DatasetInfo, name="each of infos")
    return infos


def _format_type(column: Column) -> str:
    r"""Format the column type of a column.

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


def _format_values(values: tuple[Any, ...]) -> str:
    r"""Format declared values, such as levels or codes of missing values.

    Args:
        values: The values.

    Returns:
        The values separated by commas, in their order, or an empty string
            if there is none.

    Example:
        ```pycon
        >>> from xaidata.display.stats import _format_values
        >>> _format_values((-9, -8))
        '-9, -8'

        ```
    """
    return ", ".join(map(str, values))


def _format_target(name: str, task: TaskType, positive_class: Any) -> str:
    r"""Format a target of an overview.

    Args:
        name: The name of the target.
        task: The task of the target.
        positive_class: The positive class of the target, or ``None``.

    Returns:
        The name, with the task and, if there is one, the positive class.

    Example:
        ```pycon
        >>> from xaidata.core.info import TaskType
        >>> from xaidata.display.stats import _format_target
        >>> _format_target("y", TaskType.BINARY_CLASSIFICATION, 1)
        'y (binary_classification, positive class: 1)'

        ```
    """
    positive = "" if positive_class is None else f", positive class: {positive_class}"
    return f"{name} ({task}{positive})"


def _format_task(series: pl.Series, task: TaskType) -> tuple[str, str]:
    r"""Format the field of the task of a target.

    Args:
        series: The values of the target.
        task: The task of the target.

    Returns:
        The label and the value of the field. The value has the number of
            rows of each level for a classification.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core.info import TaskType
        >>> from xaidata.display.stats import _format_task
        >>> _format_task(pl.Series("y", [1, 0, 1]), TaskType.BINARY_CLASSIFICATION)
        ('task of y', 'binary_classification (0: 1, 1: 2)')

        ```
    """
    value = str(task)
    if task.endswith("classification"):
        # The default name of the counts, ``count``, can be the name of the target.
        counts = series.value_counts(name=f"{series.name}_count").sort(series.name)
        levels = ", ".join(f"{level}: {count:,}" for level, count in counts.iter_rows())
        value = f"{value} ({levels})"
    return f"task of {series.name}", value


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
