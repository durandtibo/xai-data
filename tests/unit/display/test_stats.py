from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING
from unittest.mock import patch

import polars as pl
import pytest
from coola.registry import Registry

from xaidata.core import BaseDataset, Column, DatasetInfo, RawData, RemoteFile
from xaidata.core.info import TaskType
from xaidata.datasets import (
    CompasDataset,
    get_dataset_class,
    list_datasets,
    register_dataset,
)
from xaidata.display.stats import (
    CatalogRow,
    ColumnStats,
    DatasetStatus,
    SummaryStats,
    _format_moments,
    _format_range,
    _format_size,
    _format_task,
    _format_time,
    _format_type,
    compute_catalog,
    compute_status,
    compute_summary,
    resolve_infos,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

INFO = DatasetInfo(
    name="toy",
    license="CC0 1.0",
    targets=("y",),
    columns={
        "x": Column(pl.Int64, "numerical", missing_codes=(-9,)),
        "leak": Column(pl.Int64, "numerical", roles=("leakage",)),
        "y": Column(pl.Int64, type="categorical", levels=(0, 1)),
    },
    num_rows=1000,
)


def make_raw() -> RawData:
    frame = pl.DataFrame({"x": [-9, None, 3, 3], "leak": [1, 1, 2, 2], "y": [0, 1, 1, 1]})
    return RawData(frame, INFO)


class ToyDataset(BaseDataset):
    info = INFO
    files = (RemoteFile("data.csv", url="https://example.com/data.csv", sha256="0" * 64),)

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        raise NotImplementedError


@pytest.fixture
def registry() -> Iterator[None]:
    with patch("xaidata.datasets.registry._REGISTRY", Registry()):
        yield


#################################
#     Tests for ColumnStats     #
#################################


def test_column_stats_frozen() -> None:
    stats = ColumnStats("x", "Int64", "numerical", 0, 0, 1, "1", "1", "1", "")
    with pytest.raises(FrozenInstanceError, match=r"name"):
        stats.name = "y"  # ty: ignore[invalid-assignment]


##################################
#     Tests for SummaryStats     #
##################################


def test_summary_stats_frozen() -> None:
    stats = SummaryStats(1, 0, 0, (), ())
    with pytest.raises(FrozenInstanceError, match=r"num_rows"):
        stats.num_rows = 2  # ty: ignore[invalid-assignment]


################################
#     Tests for CatalogRow     #
################################


def test_catalog_row_frozen() -> None:
    row = CatalogRow("toy", None, 1, 0, ())
    with pytest.raises(FrozenInstanceError, match=r"name"):
        row.name = "other"  # ty: ignore[invalid-assignment]


#####################################
#     Tests for compute_summary     #
#####################################


def test_compute_summary() -> None:
    assert compute_summary(make_raw()) == SummaryStats(
        num_rows=4,
        num_columns=3,
        num_duplicated_rows=1,
        tasks=("task of y: binary_classification (0: 1, 1: 3)",),
        columns=(
            ColumnStats("leak", "Int64", "numerical", 0, 0, 2, "1", "2", "1.5", "0.57735"),
            ColumnStats("x", "Int64", "numerical", 1, 2, 2, "-9", "3", "3", "0"),
            ColumnStats("y", "Int64", "categorical", 0, 0, 2, "0", "1", "", ""),
        ),
    )


def test_compute_summary_no_row() -> None:
    info = DatasetInfo(license="CC0", name="toy", columns={"x": Column(pl.Int64, "numerical")})
    stats = compute_summary(RawData(pl.DataFrame(schema={"x": pl.Int64}), info))
    assert stats == SummaryStats(
        0, 1, 0, (), (ColumnStats("x", "Int64", "numerical", 0, 0, 0, "", "", "", ""),)
    )


def test_compute_summary_does_not_change_the_frame() -> None:
    raw = make_raw()
    frame = raw.frame.clone()
    compute_summary(raw)
    assert raw.frame.equals(frame)


#####################################
#     Tests for compute_catalog     #
#####################################


def test_compute_catalog() -> None:
    other = DatasetInfo(name="other", license="MIT", columns={"x": Column(pl.Int64, "numerical")})
    assert compute_catalog([INFO, other]) == (
        CatalogRow("toy", 1000, 1, 1, ("y: binary_classification",)),
        CatalogRow("other", None, 1, 0, ()),
    )


def test_compute_catalog_empty() -> None:
    assert compute_catalog([]) == ()


###################################
#     Tests for resolve_infos     #
###################################


def test_resolve_infos_given() -> None:
    assert resolve_infos(info for info in [INFO, INFO]) == (INFO, INFO)


def test_resolve_infos_empty() -> None:
    assert resolve_infos([]) == ()


def test_resolve_infos_default() -> None:
    expected = tuple(get_dataset_class(name).info for name in list_datasets())
    assert resolve_infos(None) == expected


@pytest.mark.usefixtures("registry")
def test_resolve_infos_registered_dataset() -> None:
    register_dataset(ToyDataset)
    assert resolve_infos(None) == (INFO,)


#####################################
#     Tests for _format_moments     #
#####################################


@pytest.mark.parametrize(
    ("series", "expected"),
    [
        (pl.Series([1, 2, 3]), ("2", "1")),
        (pl.Series([1.0, None, float("nan"), 3.0]), ("2", "1.41421")),
        (pl.Series([5]), ("5", "")),
        (pl.Series([], dtype=pl.Int64), ("", "")),
        (pl.Series([None], dtype=pl.Int64), ("", "")),
        (pl.Series([1.0, float("inf")]), ("", "")),
        (pl.Series(["a"]), ("", "")),
        (pl.Series([True, False]), ("", "")),
        (None, ("", "")),
    ],
)
def test_format_moments(series: pl.Series | None, expected: tuple[str, str]) -> None:
    assert _format_moments(series) == expected


##################################
#     Tests for _format_type     #
##################################


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        (Column(pl.Int64), ""),
        (Column(pl.Int64, type="mixed"), "mixed"),
        (Column(pl.Int64, roles=("identifier",)), ""),
        (Column(pl.Int64, roles=("identifier", "redundant")), ""),
        (Column(pl.Int64, type="ordinal", roles=("redundant",)), "ordinal"),
        (Column(pl.Int64, roles=("date", "sensitive")), ""),
        (Column(pl.Int64, roles=("text",)), ""),
        (Column(pl.Int64, type="numerical", roles=("date",)), "numerical"),
    ],
)
def test_format_type(column: Column, expected: str) -> None:
    assert _format_type(column) == expected


##################################
#     Tests for _format_task     #
##################################


@pytest.mark.parametrize(
    ("values", "task", "expected"),
    [
        ([1.5, 2.0], TaskType.REGRESSION, "task of y: regression"),
        ([0, 1], TaskType.ORDINAL_REGRESSION, "task of y: ordinal_regression"),
        (
            ["b", "a", "b"],
            TaskType.MULTICLASS_CLASSIFICATION,
            "task of y: multiclass_classification (a: 1, b: 2)",
        ),
        (
            [0] * 1000,
            TaskType.BINARY_CLASSIFICATION,
            "task of y: binary_classification (0: 1,000)",
        ),
    ],
)
def test_format_task(values: list[object], task: TaskType, expected: str) -> None:
    assert _format_task(pl.Series("y", values), task) == expected


def test_format_task_target_named_count() -> None:
    line = _format_task(pl.Series("count", [1, 0, 1]), TaskType.BINARY_CLASSIFICATION)
    assert line == "task of count: binary_classification (0: 1, 1: 2)"


###################################
#     Tests for _format_range     #
###################################


@pytest.mark.parametrize(
    ("series", "expected"),
    [
        (pl.Series([3, None, -1]), ("-1", "3")),
        (pl.Series([0.123456789, 2.0]), ("0.123457", "2")),
        (pl.Series([date(2020, 2, 1), date(2019, 1, 1)]), ("2019-01-01", "2020-02-01")),
        (pl.Series(["a", "b"]), ("", "")),
        (pl.Series([None, None], dtype=pl.Int64), ("", "")),
        (pl.Series([], dtype=pl.Float64), ("", "")),
    ],
)
def test_format_range(series: pl.Series, expected: tuple[str, str]) -> None:
    assert _format_range(series) == expected


####################################
#     Tests for compute_status     #
####################################


def make_downloaded(data_dir: Path) -> CompasDataset:
    dataset = CompasDataset(data_dir=data_dir)
    dataset.path.mkdir()
    dataset.cache_path.write_bytes(b"x" * 1500)
    return dataset


def test_compute_status_downloaded(tmp_path: Path) -> None:
    dataset = make_downloaded(tmp_path)
    dataset.metadata_path.write_text('{"downloaded_at": "2026-01-02T03:04:05+00:00"}')
    assert compute_status(["compas"], data_dir=tmp_path) == (
        DatasetStatus(
            name="compas",
            downloaded=True,
            downloaded_at="2026-01-02 03:04:05",
            version=1,
            size="1.5 kB",
            path=str(dataset.cache_path),
        ),
    )


def test_compute_status_unknown_time(tmp_path: Path) -> None:
    make_downloaded(tmp_path)
    assert compute_status(["compas"], data_dir=tmp_path)[0].downloaded_at == "unknown"


def test_compute_status_repeated_name(tmp_path: Path) -> None:
    rows = compute_status(["compas", "compas"], data_dir=tmp_path)
    assert [row.name for row in rows] == ["compas"]


def test_compute_status_str(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match=r"use \['compas'\]"):
        compute_status("compas", data_dir=tmp_path)


def test_compute_status_not_downloaded(tmp_path: Path) -> None:
    assert compute_status(["compas"], data_dir=tmp_path) == (
        DatasetStatus(
            name="compas",
            downloaded=False,
            downloaded_at="",
            version=1,
            size="",
            path=str(CompasDataset(data_dir=tmp_path).cache_path),
        ),
    )


def test_compute_status_default_has_every_dataset(tmp_path: Path) -> None:
    names = tuple(status.name for status in compute_status(data_dir=tmp_path))
    assert names == list_datasets()


def test_compute_status_keeps_the_order(tmp_path: Path) -> None:
    statuses = compute_status(iter(["fico_heloc", "compas"]), data_dir=tmp_path)
    assert [status.name for status in statuses] == ["fico_heloc", "compas"]


def test_compute_status_empty(tmp_path: Path) -> None:
    assert compute_status([], data_dir=tmp_path) == ()


def test_compute_status_unknown_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"name"):
        compute_status(["missing"], data_dir=tmp_path)


def test_compute_status_without_data_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XAI_DATA_DIR")
    with pytest.raises(ValueError, match=r"No data directory"):
        compute_status()


##################################
#     Tests for _format_time     #
##################################


def test_format_time() -> None:
    assert _format_time(datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)) == "2026-01-02 03:04:05"


def test_format_time_unknown() -> None:
    assert _format_time(None) == "unknown"


##################################
#     Tests for _format_size     #
##################################


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (0, "0 B"),
        (999, "999 B"),
        (1000, "1.0 kB"),
        (999_999, "1.0 MB"),
        (1_500_000, "1.5 MB"),
        (2_300_000_000, "2.3 GB"),
    ],
)
def test_format_size(size: int, expected: str) -> None:
    assert _format_size(size) == expected
