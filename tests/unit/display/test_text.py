from __future__ import annotations

import os
import re
from dataclasses import replace
from typing import TYPE_CHECKING

import polars as pl
import pytest

from xaidata.core import CheckReport, CheckResult, Column, DatasetInfo, RawData
from xaidata.datasets import CompasDataset, list_datasets
from xaidata.display.report import Cell, Report, Table
from xaidata.display.text import (
    format_catalog,
    format_check_report,
    format_overview,
    format_status,
    format_summary,
    to_text,
)

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import RegisterInfos

INFO = DatasetInfo(
    name="toy",
    license="CC0 [1.0]",
    targets=("y",),
    columns={
        "id": Column(pl.Int64, roles=("identifier",)),
        "x": Column(pl.Float64, "numerical"),
        "leak": Column(pl.Int64, "numerical", roles=("leakage",)),
        "y": Column(pl.Int64, "numerical"),
    },
    num_rows=1000,
)


def get_row(output: str, name: str) -> list[str]:
    lines = output.splitlines()
    ruler = next(i for i, line in enumerate(lines) if line.startswith("-"))
    spans = [match.span() for match in re.finditer(r"-+", lines[ruler])]
    for line in lines[ruler + 1 :]:
        cells = [line[start:end].strip() for start, end in spans]
        if name in cells:
            return cells
    msg = f"No row {name!r}"
    raise ValueError(msg)


def summarize(
    frame: pl.DataFrame,
    *,
    targets: tuple[str, ...] = (),
    license_info: str = "CC0",
    columns: dict[str, Column] | None = None,
) -> str:
    declared = {name: Column(dtype, "numerical") for name, dtype in frame.schema.items()} | (
        columns or {}
    )
    info = DatasetInfo(license=license_info, name="toy", targets=targets, columns=declared)
    return format_summary(RawData(frame, info))


#############################
#     Tests for to_text     #
#############################

TOY = Report(
    title="toy",
    fields=(("license", "CC0 [1]"), ("rows", "3")),
    notes=("careful",),
    tables=(
        Table(("name", "rows"), ((Cell("a"), Cell("5")),), right=("rows",)),
        Table(("x",), ()),
    ),
)


def test_to_text() -> None:
    assert to_text(TOY) == (
        "toy\nlicense: CC0 [1]\nrows: 3\ncareful\nname  rows\n----  ----\na        5\nx\n-"
    )


def test_to_text_lists_the_columns_below_the_table_then_the_notes() -> None:
    table = Table(
        ("name", "license", "rows"),
        ((Cell("a"), Cell("CC0"), Cell("1")), (Cell("b"), Cell("MIT"), Cell("2"))),
        right=("rows",),
        below=("license",),
        notes=("source of a: x",),
    )
    assert to_text(Report("toy", tables=(table,))) == (
        "toy\n"
        "name  rows\n"
        "----  ----\n"
        "a        1\n"
        "b        2\n"
        "license of a: CC0\n"
        "license of b: MIT\n"
        "source of a: x"
    )


def test_to_text_skips_the_empty_cells_below_the_table() -> None:
    table = Table(
        ("name", "levels"), ((Cell("a"), Cell("")), (Cell("b"), Cell("0, 1"))), below=("levels",)
    )
    assert to_text(Report("toy", tables=(table,))) == ("toy\nname\n----\na\nb\nlevels of b: 0, 1")


def test_to_text_title_only() -> None:
    assert to_text(Report("toy")) == "toy"


@pytest.mark.parametrize("tone", ["", "good", "bad", "notice"])
def test_to_text_ignores_the_tones(tone: str) -> None:
    report = Report("toy", tables=(Table(("x",), ((Cell("a", tone),),)),), tone=tone)
    assert to_text(report) == "toy\nx\n-\na"


####################################
#     Tests for format_summary     #
####################################


def test_format_summary_header() -> None:
    frame = pl.DataFrame({"age": list(range(1000)), "label": [0] * 1000})
    output = summarize(frame, targets=("label",), license_info="CC0 [1.0]")
    assert output.startswith("toy: 1,000 rows, 2 columns\n")
    assert "targets: label" in output
    assert "license: CC0 [1.0]" in output
    assert "may be inaccurate or out of date" in output


@pytest.mark.parametrize(
    ("values", "count"),
    [
        ([], "0"),
        ([1, 2, 3], "0"),
        ([1, 2, 1], "1"),
        ([1, 1, 1, 2, 2], "3"),
        ([1] * 1002, "1,001"),
    ],
)
def test_format_summary_duplicated_rows(values: list[int], count: str) -> None:
    output = summarize(pl.DataFrame({"x": values}, schema={"x": pl.Int64}))
    assert f"\nduplicated rows: {count}\n" in output


def test_format_summary_duplicated_rows_compares_every_column() -> None:
    output = summarize(pl.DataFrame({"x": [1, 1, 1], "y": [1, 2, 2]}))
    assert "\nduplicated rows: 1\n" in output


def test_format_summary_duplicated_rows_with_nulls_and_nans() -> None:
    frame = pl.DataFrame({"x": [None, None, float("nan"), float("nan")]})
    assert "\nduplicated rows: 2\n" in summarize(frame)


def test_format_summary_column() -> None:
    output = summarize(pl.DataFrame({"age": [30, None, 20, 30]}))
    assert get_row(output, "age") == [
        "age",
        "Int64",
        "numerical",
        "1",
        "1",
        "2",
        "20",
        "30",
        "26.6667",
        "5.7735",
    ]


def test_format_summary_string_values_are_not_shown() -> None:
    output = summarize(pl.DataFrame({"name": ["alice", "bob"]}))
    assert get_row(output, "name") == ["name", "String", "numerical", "0", "0", "2", "", "", "", ""]
    assert "alice" not in output


def test_format_summary_name_with_brackets() -> None:
    assert "[bold]x" in summarize(pl.DataFrame({"[bold]x": [1]}))


def test_format_summary_no_row() -> None:
    output = summarize(pl.DataFrame(schema={"x": pl.Int64}))
    assert get_row(output, "x") == ["x", "Int64", "numerical", "0", "0", "0", "", "", "", ""]


def test_format_summary_column_type() -> None:
    frame = pl.DataFrame({"age": [30]})
    output = summarize(frame, columns={"age": Column(pl.Int64, type="numerical")})
    assert get_row(output, "age")[2] == "numerical"


def test_format_summary_missing_values() -> None:
    frame = pl.DataFrame({"age": [30, -9, None]})
    output = summarize(frame, columns={"age": Column(pl.Int64, "numerical", missing_codes=(-9,))})
    assert get_row(output, "age")[3:5] == ["1", "2"]


def test_format_summary_task() -> None:
    column = Column(pl.Int64, type="categorical", levels=(0, 1), positive_class=1)
    output = summarize(pl.DataFrame({"y": [1, 0, 1]}), targets=("y",), columns={"y": column})
    assert "task of y: binary_classification (0: 1, 1: 2)" in output


def test_format_summary_column_headers() -> None:
    output = summarize(pl.DataFrame({"age": [30]}))
    header = next(line for line in output.splitlines() if "nulls" in line)
    assert re.split(r" {2,}", header.strip()) == [
        "column",
        "type",
        "column type",
        "nulls",
        "missing",
        "distinct",
        "min",
        "max",
        "mean",
        "std",
    ]


def test_format_summary() -> None:
    frame = pl.DataFrame({"age": [30, None, 2000], "y": [1, 0, 1]})
    info = DatasetInfo(
        license="CC0",
        name="toy",
        source="https://example.com",
        targets=("y",),
        columns={
            "age": Column(pl.Int64, "numerical"),
            "y": Column(pl.Int64, type="categorical", levels=(0, 1), positive_class=1),
        },
    )
    assert format_summary(RawData(frame, info)) == (
        "toy: 3 rows, 2 columns\n"
        "duplicated rows: 0\n"
        "targets: y\n"
        "task of y: binary_classification (0: 1, 1: 2)\n"
        "license: CC0\n"
        "source: https://example.com\n"
        "The license and metadata may be inaccurate or out of date: check the original source.\n"
        "column  type   column type  nulls  missing  distinct  min   max  mean   std\n"
        "------  -----  -----------  -----  -------  --------  ---  ----  ----  ----\n"
        "age     Int64  numerical        1        1         2   30  2000  1015  1393\n"
        "y       Int64  categorical      0        0         2    0     1"
    )


def test_format_summary_does_not_change_the_frame() -> None:
    info = DatasetInfo(license="CC0", name="toy", columns={"x": Column(pl.Int64, "numerical")})
    raw = RawData(pl.DataFrame({"x": [-9, 1]}), info)
    format_summary(raw)
    assert raw.frame["x"].to_list() == [-9, 1]


def test_format_summary_boolean_has_no_range() -> None:
    output = summarize(pl.DataFrame({"flag": [True, False]}))
    assert get_row(output, "flag") == [
        "flag",
        "Boolean",
        "numerical",
        "0",
        "0",
        "2",
        "",
        "",
        "",
        "",
    ]


def test_format_summary_all_null_column() -> None:
    output = summarize(pl.DataFrame({"x": [None, None]}))
    assert get_row(output, "x") == ["x", "Null", "numerical", "2", "2", "0", "", "", "", ""]


def test_format_summary_list_column() -> None:
    output = summarize(pl.DataFrame({"x": [[1], [2], None]}))
    assert get_row(output, "x") == ["x", "List", "numerical", "1", "1", "2", "", "", "", ""]


@pytest.mark.parametrize(("source", "expected"), [("https://example.com", True), (None, False)])
def test_format_summary_source(source: str | None, expected: bool) -> None:
    info = DatasetInfo(
        license="CC0 1.0", name="toy", columns={"x": Column(pl.Int64, "numerical")}, source=source
    )
    raw = RawData(pl.DataFrame({"x": [1]}), info)
    assert ("source: https://example.com" in format_summary(raw)) == expected


####################################
#     Tests for format_catalog     #
####################################


def test_format_catalog_row(register_infos: RegisterInfos) -> None:
    output = format_catalog(register_infos(INFO))
    assert get_row(output, "toy") == ["toy", "1,000", "1", "y: regression"]


def test_format_catalog_does_not_count_redundant_columns(register_infos: RegisterInfos) -> None:
    columns = dict(INFO.columns) | {
        "copy": Column(pl.Int64, "numerical", roles=("redundant", "leakage"))
    }
    output = format_catalog(register_infos(replace(INFO, columns=columns)))
    assert get_row(output, "toy") == ["toy", "1,000", "1", "y: regression"]


def test_format_catalog_license(register_infos: RegisterInfos) -> None:
    assert "license of toy: CC0 [1.0]" in format_catalog(register_infos(INFO))


def test_format_catalog_notice() -> None:
    assert "may be inaccurate or out of date" in format_catalog([])


def test_format_catalog_unknown_number_of_rows(register_infos: RegisterInfos) -> None:
    output = format_catalog(register_infos(replace(INFO, num_rows=None)))
    assert get_row(output, "toy")[1] == ""


def test_format_catalog_default_is_the_registered_datasets() -> None:
    assert format_catalog() == format_catalog(list_datasets())


def test_format_catalog_accepts_a_generator() -> None:
    assert "license of compas" in format_catalog(name for name in ["compas"])


def test_format_catalog_unknown_name() -> None:
    with pytest.raises(ValueError, match=r"'unknown'"):
        format_catalog(["unknown"])


@pytest.mark.parametrize("name", list_datasets())
def test_format_catalog_has_every_dataset(name: str) -> None:
    assert get_row(format_catalog(list_datasets()), name)[0] == name


def test_format_catalog(register_infos: RegisterInfos) -> None:
    first = DatasetInfo(
        name="toy",
        license="CC0",
        source="https://example.com",
        targets=("y",),
        num_rows=1000,
        columns={"x": Column(pl.Int64, "numerical"), "y": Column(pl.Int64, type="numerical")},
    )
    second = DatasetInfo(name="other", license="MIT", columns={"x": Column(pl.Int64, "numerical")})
    assert format_catalog(register_infos(first, second)) == (
        "dataset catalog: 2 datasets\n"
        "The licenses and metadata may be inaccurate or out of date: check the original sources.\n"
        "name    rows  features  tasks\n"
        "-----  -----  --------  -------------\n"
        "toy    1,000         1  y: regression\n"
        "other                1\n"
        "license of toy: CC0\n"
        "license of other: MIT\n"
        "source of toy: https://example.com"
    )


def test_format_catalog_source(register_infos: RegisterInfos) -> None:
    info = replace(INFO, source="https://example.com/[a]")
    assert "source of toy: https://example.com/[a]" in format_catalog(register_infos(info))


def test_format_catalog_without_source(register_infos: RegisterInfos) -> None:
    output = format_catalog(register_infos(INFO))
    assert "source of" not in output


def test_format_catalog_column_headers(register_infos: RegisterInfos) -> None:
    header = next(
        line for line in format_catalog(register_infos(INFO)).splitlines() if "tasks" in line
    )
    assert header.split() == ["name", "rows", "features", "tasks"]


#####################################
#     Tests for format_overview     #
#####################################


def test_format_overview() -> None:
    assert format_overview(INFO) == (
        "dataset toy\n"
        "rows: 1,000\n"
        "targets: y (regression)\n"
        "license: CC0 [1.0]\n"
        "The license and metadata may be inaccurate or out of date: check the original source.\n"
        "column  type     column type  roles\n"
        "------  -------  -----------  ----------\n"
        "id      Int64                 identifier\n"
        "leak    Int64    numerical    leakage\n"
        "x       Float64  numerical\n"
        "y       Int64    numerical"
    )


def test_format_overview_lists_the_long_texts_below_the_table() -> None:
    info = DatasetInfo(
        name="toy",
        license="CC0",
        columns={
            "age": Column(pl.Int64, "numerical", missing_codes=(-9,), description="Age."),
            "sex": Column(pl.Int64, "categorical", levels=(0, 1)),
        },
    )
    assert format_overview(info) == (
        "dataset toy\n"
        "targets: none\n"
        "license: CC0\n"
        "The license and metadata may be inaccurate or out of date: check the original source.\n"
        "column  type   column type  roles  missing codes\n"
        "------  -----  -----------  -----  -------------\n"
        "age     Int64  numerical           -9\n"
        "sex     Int64  categorical\n"
        "description of age: Age.\n"
        "levels of sex: 0, 1"
    )


#########################################
#     Tests for format_check_report     #
#########################################


def render_check_report(*results: CheckResult) -> str:
    return format_check_report(CheckReport("toy", results))


def test_format_check_report_passed_check() -> None:
    output = render_check_report(CheckResult("rows", passed=True, detail="1"))
    assert "✓  rows   1" in output


def test_format_check_report_failed_check() -> None:
    output = render_check_report(CheckResult("rows", passed=False, detail="1, expected 2"))
    assert "✗  rows   1, expected 2" in output


def test_format_check_report_title() -> None:
    output = render_check_report(
        CheckResult("rows", passed=True), CheckResult("levels", passed=False)
    )
    assert output.startswith("toy: 1 of 2 checks passed\n")


def test_format_check_report_brackets() -> None:
    output = render_check_report(CheckResult("[bold]", passed=False, detail="[red]x[/red]"))
    assert "✗  [bold]  [red]x[/red]" in output


def test_format_check_report_no_result() -> None:
    assert render_check_report().startswith("toy: 0 of 0 checks passed\n")


###################################
#     Tests for format_status     #
###################################


def test_format_status_downloaded(tmp_path: Path) -> None:
    dataset = CompasDataset(data_dir=tmp_path)
    dataset.path.mkdir()
    dataset.cache_path.write_bytes(b"x")
    # 2026-01-02 03:04:05 UTC.
    os.utime(dataset.cache_path, (1767323045, 1767323045))
    lines = format_status(["compas"], data_dir=tmp_path).splitlines()
    assert lines[0] == "1 of 1 datasets downloaded"
    assert lines[-1].split() == [
        "compas",
        "yes",
        "2026-01-02",
        "03:04:05",
        "1",
        "1",
        "B",
        str(dataset.cache_path),
    ]


def test_format_status_not_downloaded(tmp_path: Path) -> None:
    lines = format_status(["compas"], data_dir=tmp_path).splitlines()
    assert lines[-1].split() == [
        "compas",
        "no",
        "1",
        str(CompasDataset(data_dir=tmp_path).cache_path),
    ]
