from __future__ import annotations

import os
from dataclasses import replace
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import polars as pl
import pytest
from coola.registry import Registry

from xaidata.core import (
    BaseDataset,
    CheckReport,
    CheckResult,
    Column,
    DatasetInfo,
    RawData,
    RemoteFile,
)
from xaidata.core.info import TaskType
from xaidata.datasets import (
    CompasDataset,
    list_datasets,
)
from xaidata.display.report import Cell, Report, Table
from xaidata.display.stats import (
    _format_moments,
    _format_range,
    _format_size,
    _format_target,
    _format_task,
    _format_time,
    _format_type,
    _format_values,
    make_catalog_report,
    make_check_report,
    make_overview_report,
    make_status_report,
    make_summary_report,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from pathlib import Path

    from tests.conftest import RegisterInfos

INFO = DatasetInfo(
    name="toy",
    license="CC0 1.0",
    targets=("y",),
    columns={
        "x": Column(pl.Int64, "numerical", missing_codes=(-9,)),
        "leak": Column(pl.Int64, "numerical", roles=("leakage",)),
        "y": Column(pl.Int64, type="categorical", levels=(0, 1), positive_class=1),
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


#########################################
#     Tests for make_summary_report     #
#########################################

WARNING = "The license and metadata may be inaccurate or out of date: check the original source."
SUMMARY_NUMBERS = ("nulls", "missing", "distinct", "min", "max", "mean", "std")
SUMMARY_HEADERS = ("column", "type", "column type", *SUMMARY_NUMBERS)


def make_cells(*texts: str) -> tuple[Cell, ...]:
    return tuple(Cell(text) for text in texts)


def test_make_summary_report() -> None:
    rows = (
        make_cells("leak", "Int64", "numerical", "0", "0", "2", "1", "2", "1.5", "0.57735"),
        (
            *make_cells("x", "Int64", "numerical"),
            Cell("1", "notice"),
            Cell("2", "notice"),
            *make_cells("1", "3", "3", "3", "0"),
        ),
        make_cells("y", "Int64", "categorical", "0", "0", "2", "0", "1", "", ""),
    )
    assert make_summary_report(make_raw()) == Report(
        title="toy: 4 rows, 3 columns",
        fields=(
            ("duplicated rows", "1"),
            ("targets", "y"),
            ("task of y", "binary_classification (0: 1, 1: 3)"),
            ("license", "CC0 1.0"),
        ),
        tables=(Table(SUMMARY_HEADERS, rows, right=SUMMARY_NUMBERS),),
        notes=(WARNING,),
    )


def test_make_summary_report_column_with_a_code() -> None:
    info = DatasetInfo(
        license="CC0",
        name="toy",
        columns={"x": Column(pl.Int64, "numerical", missing_codes=(-9,))},
    )
    report = make_summary_report(RawData(pl.DataFrame({"x": [-9, -9, 2, 4, None]}), info))
    assert report.tables[0].rows == (
        (
            *make_cells("x", "Int64", "numerical"),
            Cell("1", "notice"),
            Cell("3", "notice"),
            *make_cells("2", "2", "4", "3", "1.41421"),
        ),
    )


def test_make_summary_report_column_with_only_codes() -> None:
    info = DatasetInfo(
        license="CC0",
        name="toy",
        columns={"x": Column(pl.Int64, "numerical", missing_codes=(-9, -8))},
    )
    report = make_summary_report(RawData(pl.DataFrame({"x": [-9, -8]}), info))
    assert report.tables[0].rows == (
        (
            *make_cells("x", "Int64", "numerical", "0"),
            Cell("2", "notice"),
            *make_cells("0", "", "", "", ""),
        ),
    )


def test_make_summary_report_source() -> None:
    raw = make_raw()
    info = replace(raw.info, source="https://example.com")
    report = make_summary_report(RawData(raw.frame, info))
    assert report.fields[-1] == ("source", "https://example.com")


def test_make_summary_report_no_row() -> None:
    info = DatasetInfo(license="CC0", name="toy", columns={"x": Column(pl.Int64, "numerical")})
    report = make_summary_report(RawData(pl.DataFrame(schema={"x": pl.Int64}), info))
    assert report.title == "toy: 0 rows, 1 columns"
    assert report.tables[0].rows == (
        make_cells("x", "Int64", "numerical", "0", "0", "0", "", "", "", ""),
    )


def test_make_summary_report_does_not_change_the_frame() -> None:
    raw = make_raw()
    frame = raw.frame.clone()
    make_summary_report(raw)
    assert raw.frame.equals(frame)


##########################################
#     Tests for make_overview_report     #
##########################################


def test_make_overview_report() -> None:
    info = DatasetInfo(
        name="toy",
        license="CC0",
        source="https://example.com",
        targets=("y",),
        num_rows=1000,
        columns={
            "id": Column(pl.Int64, roles=("identifier",)),
            "sex": Column(pl.String, "mixed", roles=("sensitive", "leakage")),
            "y": Column(pl.Int64, "numerical"),
        },
    )
    assert make_overview_report(info) == Report(
        title="dataset toy",
        fields=(
            ("rows", "1,000"),
            ("targets", "y (regression)"),
            ("license", "CC0"),
            ("source", "https://example.com"),
        ),
        tables=(
            Table(
                ("column", "type", "column type", "roles"),
                (
                    make_cells("id", "Int64", "", "identifier"),
                    make_cells("sex", "String", "mixed", "sensitive, leakage"),
                    make_cells("y", "Int64", "numerical", ""),
                ),
            ),
        ),
        notes=(WARNING,),
    )


def test_make_overview_report_with_descriptions() -> None:
    info = DatasetInfo(
        name="toy",
        license="CC0",
        columns={
            "age": Column(pl.Int64, "numerical", description="Age."),
            "x": Column(pl.Int64, "numerical"),
        },
    )
    assert make_overview_report(info).tables == (
        Table(
            ("column", "type", "column type", "roles", "description"),
            (
                make_cells("age", "Int64", "numerical", "", "Age."),
                make_cells("x", "Int64", "numerical", "", ""),
            ),
            below=("description",),
        ),
    )


def test_make_overview_report_with_levels_codes_and_positive_class() -> None:
    info = DatasetInfo(
        name="toy",
        license="CC0",
        targets=("y",),
        columns={
            "age": Column(pl.Int64, "numerical", missing_codes=(-7, -9)),
            "sex": Column(pl.Enum(["F", "M"]), "categorical"),
            "y": Column(pl.Int64, "categorical", levels=(0, 1), positive_class=0),
        },
    )
    assert make_overview_report(info) == Report(
        title="dataset toy",
        fields=(
            ("targets", "y (binary_classification, positive class: 0)"),
            ("license", "CC0"),
        ),
        tables=(
            Table(
                ("column", "type", "column type", "roles", "levels", "missing codes"),
                (
                    make_cells("age", "Int64", "numerical", "", "", "-7, -9"),
                    make_cells("sex", "Enum", "categorical", "", "F, M", ""),
                    make_cells("y", "Int64", "categorical", "", "0, 1", ""),
                ),
                below=("levels",),
            ),
        ),
        notes=(WARNING,),
    )


def test_make_overview_report_without_rows_target_and_source() -> None:
    info = DatasetInfo(name="toy", license="CC0", columns={"x": Column(pl.Int64, "numerical")})
    assert make_overview_report(info).fields == (("targets", "none"), ("license", "CC0"))


#########################################
#     Tests for make_catalog_report     #
#########################################

CATALOG_WARNING = (
    "The licenses and metadata may be inaccurate or out of date: check the original sources."
)
CATALOG_HEADERS = ("name", "rows", "features", "tasks", "license")


def test_make_catalog_report(register_infos: RegisterInfos) -> None:
    other = DatasetInfo(
        name="other",
        license="MIT",
        source="https://example.com",
        columns={"x": Column(pl.Int64, "numerical")},
    )
    table = Table(
        CATALOG_HEADERS,
        (
            make_cells("toy", "1,000", "1", "y: binary_classification", "CC0 1.0"),
            make_cells("other", "", "1", "", "MIT"),
        ),
        right=("rows", "features"),
        below=("license",),
        notes=("source of other: https://example.com",),
    )
    assert make_catalog_report(register_infos(INFO, other)) == Report(
        title="dataset catalog: 2 datasets", tables=(table,), notes=(CATALOG_WARNING,)
    )


def test_make_catalog_report_one_dataset(register_infos: RegisterInfos) -> None:
    assert make_catalog_report(register_infos(INFO)).title == "dataset catalog: 1 dataset"


def test_make_catalog_report_empty() -> None:
    report = make_catalog_report([])
    assert report.title == "dataset catalog: 0 datasets"
    assert report.tables[0].rows == ()


def test_make_catalog_report_default_is_the_registered_datasets() -> None:
    assert make_catalog_report() == make_catalog_report(list_datasets())


@pytest.mark.parametrize(
    ("function", "name", "cls"),
    [
        (make_check_report, "report", "CheckReport"),
        (make_summary_report, "raw", "RawData"),
        (make_overview_report, "info", "DatasetInfo"),
    ],
)
@pytest.mark.parametrize("value", ["compas", None, pl.DataFrame({"x": [1]}), CompasDataset])
def test_make_report_wrong_object(
    function: Callable[[Any], Report], name: str, cls: str, value: Any
) -> None:
    with pytest.raises(TypeError, match=rf"{name} must be an instance of .*{cls}"):
        function(value)


REVERSED_TARGETS = DatasetInfo(
    license="CC0 1.0",
    name="toy",
    targets=("b", "a"),
    columns={"a": Column(pl.Int64, "numerical"), "b": Column(pl.Int64, "numerical")},
)


def test_make_summary_report_order_of_the_targets() -> None:
    report = make_summary_report(RawData(pl.DataFrame({"a": [1], "b": [2]}), REVERSED_TARGETS))
    assert [label for label, _ in report.fields[1:4]] == ["targets", "task of b", "task of a"]


def test_make_overview_report_order_of_the_targets() -> None:
    fields = dict(make_overview_report(REVERSED_TARGETS).fields)
    assert fields["targets"] == "b (regression), a (regression)"


def test_make_catalog_report_order_of_the_targets(register_infos: RegisterInfos) -> None:
    rows = make_catalog_report(register_infos(REVERSED_TARGETS)).tables[0].rows
    assert rows[0][3].text == "b: regression, a: regression"


def test_make_catalog_report_order_of_the_names() -> None:
    rows = make_catalog_report(["fico_heloc", "compas"]).tables[0].rows
    assert [row[0].text for row in rows] == ["fico_heloc", "compas"]


def test_make_catalog_report_repeated_name() -> None:
    assert make_catalog_report(["compas", "compas"]).title == "dataset catalog: 1 dataset"


def test_make_catalog_report_generator() -> None:
    assert make_catalog_report(name for name in ["compas"]) == make_catalog_report(["compas"])


@pytest.mark.parametrize("names", ["compas", 1])
def test_make_catalog_report_names_not_an_iterable_of_names(names: Any) -> None:
    with pytest.raises(TypeError, match=r"names must be"):
        make_catalog_report(names)


def test_make_catalog_report_unknown_name() -> None:
    with pytest.raises(ValueError, match=r"'unknown'"):
        make_catalog_report(["compas", "unknown"])


@pytest.mark.parametrize("names", [1, CompasDataset])
def test_make_status_report_names_not_an_iterable(tmp_path: Path, names: Any) -> None:
    with pytest.raises(TypeError, match=r"names must be an instance of .*Iterable"):
        make_status_report(names, data_dir=tmp_path)


####################################
#     Tests for _format_values     #
####################################


@pytest.mark.parametrize(
    ("values", "expected"), [((), ""), ((1,), "1"), (("b", "a"), "b, a"), ((-9, 0), "-9, 0")]
)
def test_format_values(values: tuple[Any, ...], expected: str) -> None:
    assert _format_values(values) == expected


####################################
#     Tests for _format_target     #
####################################


def test_format_target_without_positive_class() -> None:
    assert _format_target("y", TaskType.REGRESSION, None) == "y (regression)"


@pytest.mark.parametrize("positive_class", [1, 0, False, "Bad"])
def test_format_target_with_positive_class(positive_class: Any) -> None:
    assert _format_target("y", TaskType.BINARY_CLASSIFICATION, positive_class) == (
        f"y (binary_classification, positive class: {positive_class})"
    )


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
        ([1.5, 2.0], TaskType.REGRESSION, ("task of y", "regression")),
        ([0, 1], TaskType.ORDINAL_REGRESSION, ("task of y", "ordinal_regression")),
        (
            ["b", "a", "b"],
            TaskType.MULTICLASS_CLASSIFICATION,
            ("task of y", "multiclass_classification (a: 1, b: 2)"),
        ),
        (
            [0] * 1000,
            TaskType.BINARY_CLASSIFICATION,
            ("task of y", "binary_classification (0: 1,000)"),
        ),
    ],
)
def test_format_task(values: list[object], task: TaskType, expected: tuple[str, str]) -> None:
    assert _format_task(pl.Series("y", values), task) == expected


def test_format_task_target_named_count() -> None:
    field = _format_task(pl.Series("count", [1, 0, 1]), TaskType.BINARY_CLASSIFICATION)
    assert field == ("task of count", "binary_classification (0: 1, 1: 2)")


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


#######################################
#     Tests for make_check_report     #
#######################################


def test_make_check_report() -> None:
    results = (
        CheckResult("rows", passed=True, detail="1"),
        CheckResult("levels", passed=False, detail="bad"),
    )
    assert make_check_report(CheckReport("toy", results)) == Report(
        title="toy: 1 of 2 checks passed",
        tables=(
            Table(
                ("", "check", "detail"),
                (
                    (Cell("✓", "good"), Cell("rows"), Cell("1")),
                    (Cell("✗", "bad"), Cell("levels"), Cell("bad", "bad")),
                ),
            ),
        ),
        tone="bad",
    )


def test_make_check_report_passed_tone() -> None:
    report = CheckReport("toy", (CheckResult("rows", passed=True),))
    assert make_check_report(report).tone == "good"


########################################
#     Tests for make_status_report     #
########################################

STATUS_HEADERS = ("name", "downloaded", "downloaded at (UTC)", "version", "size", "path")


def make_downloaded(data_dir: Path) -> CompasDataset:
    dataset = CompasDataset(data_dir=data_dir)
    dataset.path.mkdir()
    dataset.cache_path.write_bytes(b"x" * 1500)
    return dataset


def get_names(report: Report) -> list[str]:
    return [row[0].text for row in report.tables[0].rows]


def test_make_status_report_downloaded(tmp_path: Path) -> None:
    dataset = make_downloaded(tmp_path)
    # 2026-01-02 03:04:05 UTC.
    os.utime(dataset.cache_path, (1767323045, 1767323045))
    row = (
        Cell("compas"),
        Cell("yes", "good"),
        Cell("2026-01-02 03:04:05"),
        Cell("1"),
        Cell("1.5 kB"),
        Cell(str(dataset.cache_path)),
    )
    assert make_status_report(["compas"], data_dir=tmp_path) == Report(
        title="1 of 1 datasets downloaded",
        tables=(Table(STATUS_HEADERS, (row,), right=("version", "size")),),
    )


def test_make_status_report_not_downloaded(tmp_path: Path) -> None:
    row = (
        Cell("compas"),
        Cell("no", "bad"),
        Cell(""),
        Cell("1"),
        Cell(""),
        Cell(str(CompasDataset(data_dir=tmp_path).cache_path)),
    )
    assert make_status_report(["compas"], data_dir=tmp_path) == Report(
        title="0 of 1 datasets downloaded",
        tables=(Table(STATUS_HEADERS, (row,), right=("version", "size")),),
    )


def test_make_status_report_default_has_every_dataset(tmp_path: Path) -> None:
    assert get_names(make_status_report(data_dir=tmp_path)) == list(list_datasets())


def test_make_status_report_keeps_the_order(tmp_path: Path) -> None:
    report = make_status_report(iter(["fico_heloc", "compas"]), data_dir=tmp_path)
    assert get_names(report) == ["fico_heloc", "compas"]


def test_make_status_report_repeated_name(tmp_path: Path) -> None:
    report = make_status_report(["compas", "compas"], data_dir=tmp_path)
    assert get_names(report) == ["compas"]


def test_make_status_report_empty(tmp_path: Path) -> None:
    report = make_status_report([], data_dir=tmp_path)
    assert report.title == "0 of 0 datasets downloaded"
    assert report.tables[0].rows == ()


def test_make_status_report_str(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match=r"use \['compas'\]"):
        make_status_report("compas", data_dir=tmp_path)


def test_make_status_report_unknown_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"name"):
        make_status_report(["missing"], data_dir=tmp_path)


def test_make_status_report_without_data_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XAI_DATA_DIR")
    with pytest.raises(ValueError, match=r"No data directory"):
        make_status_report()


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
