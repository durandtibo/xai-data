from __future__ import annotations

from dataclasses import replace
from io import StringIO
from typing import TYPE_CHECKING
from unittest.mock import patch

import polars as pl
import pytest
from coola.utils.imports import MissingPackageError, is_rich_available

from tests.conftest import rich_available
from xaidata.core import CheckReport, CheckResult, Column, DatasetInfo, RawData
from xaidata.datasets import CompasDataset, list_datasets
from xaidata.display.report import Cell, Report, Table
from xaidata.display.rich import (
    _make_box,
    _make_count,
    _make_field,
    _make_report_table,
    _make_table,
    _make_title,
    _make_warning,
    _print_panel,
    print_catalog,
    print_check_report,
    print_overview,
    print_status,
    print_summary,
    write_report,
)

if TYPE_CHECKING:
    from pathlib import Path

    from rich.table import Table as RichTable

if is_rich_available():
    from rich.console import Console
    from rich.text import Text

pytestmark = rich_available

MODULE = "xaidata.display.rich"

INFO = DatasetInfo(
    name="toy",
    license="CC0",
    source="https://example.com",
    targets=("y",),
    num_rows=3,
    columns={
        "age": Column(pl.Int64, "numerical"),
        "y": Column(pl.Int64, type="categorical", levels=(0, 1)),
    },
)

PASSED = CheckResult("rows", passed=True, detail="3")
FAILED = CheckResult("levels", passed=False, detail="bad")


def make_raw(info: DatasetInfo = INFO) -> RawData:
    return RawData(pl.DataFrame({"age": [30, None, 2000], "y": [1, 0, 1]}), info)


def make_console(*, color: bool = False, width: int = 100) -> Console:
    return Console(
        file=StringIO(),
        width=width,
        force_terminal=color,
        color_system="standard" if color else None,
    )


def get_output(console: Console) -> str:
    file = console.file
    assert isinstance(file, StringIO)
    return file.getvalue()


##################################
#     Tests for write_report     #
##################################

TOY = Report(
    title="toy [bold]",
    fields=(("license", "CC0 [1]"),),
    notes=("careful",),
    tables=(Table(("name", "rows"), ((Cell("a"), Cell("5")),), right=("rows",)),),
)


def test_write_report() -> None:
    console = make_console()
    write_report(TOY, console=console)
    assert get_output(console) == (
        "╭─ toy [bold] ─────╮\n"
        "│ license: CC0 [1] │\n"
        "│ careful          │\n"
        "│ name  rows       │\n"
        "│ ──────────       │\n"
        "│ a        5       │\n"
        "╰──────────────────╯\n"
    )


@pytest.mark.parametrize(
    ("tone", "color"), [("", "36"), ("good", "32"), ("bad", "31"), ("notice", "33")]
)
def test_write_report_tone(tone: str, color: str) -> None:
    console = make_console(color=True)
    write_report(Report("toy", tone=tone), console=console)
    assert get_output(console).startswith(f"\x1b[{color}m╭")


def test_write_report_default_console() -> None:
    console = make_console()
    with patch(f"{MODULE}.get_console", return_value=console):
        write_report(Report("toy"))
    assert "toy" in get_output(console)


def test_write_report_without_rich() -> None:
    with (
        patch(f"{MODULE}.check_rich", side_effect=MissingPackageError("rich is missing")),
        pytest.raises(MissingPackageError, match=r"rich is missing"),
    ):
        write_report(Report("toy"))


def first_cell(table: RichTable) -> Text:
    cell = next(iter(table.columns[0].cells))
    assert isinstance(cell, Text)
    return cell


########################################
#     Tests for _make_report_table     #
########################################


@pytest.mark.parametrize(
    ("tone", "style"),
    [("", ""), ("good", "bold green"), ("bad", "bold red"), ("notice", "bold yellow")],
)
def test_make_report_table_tone(tone: str, style: str) -> None:
    table = _make_report_table(Table(("x",), ((Cell("a", tone),),)))
    assert first_cell(table).style == style


def test_make_report_table_alignment() -> None:
    table = _make_report_table(Table(("name", "rows"), (), right=("rows",)))
    assert table.columns[0].justify == "left"
    assert table.columns[1].justify == "right"


def test_make_report_table_does_not_read_markup() -> None:
    table = _make_report_table(Table(("x",), ((Cell("[red]a[/red]"),),)))
    assert first_cell(table).plain == "[red]a[/red]"


###################################
#     Tests for print_summary     #
###################################


def test_print_summary_without_range_has_no_statistics() -> None:
    info = DatasetInfo(license="CC0", name="toy", columns={"x": Column(pl.String, "categorical")})
    console = make_console()
    print_summary(RawData(pl.DataFrame({"x": ["a"]}), info), console=console)
    assert "statistics" not in get_output(console)


def test_print_summary() -> None:
    console = make_console()
    print_summary(make_raw(), console=console)
    assert get_output(console) == (
        "╭─ dataset toy ─────────────────────────────────────────────────────────────────────────────╮\n"
        "│ ╭─ info ────────────────────────────────────────────────────────────────────────────────╮ │\n"
        "│ │ 3 rows, 2 columns                                                                     │ │\n"
        "│ │ duplicated rows: 0                                                                    │ │\n"
        "│ │ targets: y                                                                            │ │\n"
        "│ │ task of y: binary_classification (0: 1, 1: 2)                                         │ │\n"
        "│ │ license: CC0                                                                          │ │\n"
        "│ │ source: https://example.com                                                           │ │\n"
        "│ │ The license and metadata may be inaccurate or out of date: check the original source. │ │\n"
        "│ ╰───────────────────────────────────────────────────────────────────────────────────────╯ │\n"
        "│ ╭─ columns ─────────────────────────────────────────────────────────────────────────────╮ │\n"
        "│ │ column  type   column type  nulls  missing  distinct                                  │ │\n"
        "│ │ ────────────────────────────────────────────────────                                  │ │\n"
        "│ │ age     Int64  numerical        1        1         2                                  │ │\n"
        "│ │ y       Int64  categorical      0        0         2                                  │ │\n"
        "│ ╰───────────────────────────────────────────────────────────────────────────────────────╯ │\n"
        "│ ╭─ statistics ──────────────────────────────────────────────────────────────────────────╮ │\n"
        "│ │ column  min   max  mean   std                                                         │ │\n"
        "│ │ ─────────────────────────────                                                         │ │\n"
        "│ │ age      30  2000  1015  1393                                                         │ │\n"
        "│ │ y         0     1                                                                     │ │\n"
        "│ ╰───────────────────────────────────────────────────────────────────────────────────────╯ │\n"
        "╰───────────────────────────────────────────────────────────────────────────────────────────╯\n"
    )


def test_print_summary_without_source() -> None:
    console = make_console()
    print_summary(make_raw(replace(INFO, source=None)), console=console)
    assert "source:" not in get_output(console)


def test_print_summary_keeps_brackets() -> None:
    console = make_console()
    print_summary(make_raw(replace(INFO, license="CC0 [bold]x[/bold] :smile:")), console=console)
    assert "license: CC0 [bold]x[/bold] :smile:" in get_output(console)


def test_print_summary_narrow_console_cuts_nothing() -> None:
    console = make_console(width=40)
    print_summary(make_raw(), console=console)
    assert "…" not in get_output(console)


def test_print_summary_default_console() -> None:
    console = make_console()
    with patch(f"{MODULE}.get_console", return_value=console):
        print_summary(make_raw())
    assert "3 rows, 2 columns" in get_output(console)


def test_print_summary_without_rich() -> None:
    with (
        patch(f"{MODULE}.check_rich", side_effect=MissingPackageError("rich is missing")),
        pytest.raises(MissingPackageError, match=r"rich is missing"),
    ):
        print_summary(make_raw())


###################################
#     Tests for print_catalog     #
###################################


def test_print_catalog() -> None:
    console = make_console()
    print_catalog([INFO], console=console)
    assert get_output(console) == (
        "╭─ dataset catalog: 1 dataset ────────────────────────────────────────────────────────────╮\n"
        "│ name  rows  features  tasks                     license                                 │\n"
        "│ ───────────────────────────────────────────────────────                                 │\n"
        "│ toy      3         1  y: binary_classification  CC0                                     │\n"
        "│ The licenses and metadata may be inaccurate or out of date: check the original sources. │\n"
        "╰─────────────────────────────────────────────────────────────────────────────────────────╯\n"
    )


@pytest.mark.parametrize(("num_datasets", "expected"), [(0, "0 datasets"), (2, "2 datasets")])
def test_print_catalog_title_counts_the_datasets(num_datasets: int, expected: str) -> None:
    console = make_console()
    print_catalog([INFO] * num_datasets, console=console)
    assert f"dataset catalog: {expected} " in get_output(console)


def test_print_catalog_unknown_rows() -> None:
    console = make_console()
    print_catalog([replace(INFO, num_rows=None)], console=console)
    assert "toy                1  y" in get_output(console)


def test_print_catalog_has_no_leaking_column() -> None:
    console = make_console()
    print_catalog([INFO], console=console)
    assert "leaking" not in get_output(console)


def test_print_catalog_has_no_source() -> None:
    console = make_console()
    print_catalog([INFO], console=console)
    assert "https://example.com" not in get_output(console)


def test_print_catalog_keeps_brackets_of_the_license() -> None:
    console = make_console()
    print_catalog([replace(INFO, license="CC0 [bold]x[/bold]")], console=console)
    assert "CC0 [bold]x[/bold]" in get_output(console)


def test_print_catalog_empty() -> None:
    console = make_console()
    print_catalog([], console=console)
    assert "may be inaccurate or out of date" in get_output(console)


def test_print_catalog_accepts_a_generator() -> None:
    console = make_console()
    print_catalog((info for info in [INFO]), console=console)
    assert "CC0" in get_output(console)


@pytest.mark.parametrize("name", list_datasets())
def test_print_catalog_default_has_every_dataset(name: str) -> None:
    console = make_console(width=200)
    print_catalog(console=console)
    assert name in get_output(console)


def test_print_catalog_default_console() -> None:
    console = make_console()
    with patch(f"{MODULE}.get_console", return_value=console):
        print_catalog([INFO])
    assert "CC0" in get_output(console)


def test_print_catalog_without_rich() -> None:
    with (
        patch(f"{MODULE}.check_rich", side_effect=MissingPackageError("rich is missing")),
        pytest.raises(MissingPackageError, match=r"rich is missing"),
    ):
        print_catalog([INFO])


########################################
#     Tests for print_check_report     #
########################################


def test_print_check_report() -> None:
    console = make_console()
    print_check_report(CheckReport("toy", (PASSED, FAILED)), console=console)
    assert get_output(console) == (
        "╭─ toy: 1 of 2 checks passed ─╮\n"
        "│    check   detail           │\n"
        "│ ─────────────────           │\n"
        "│ ✓  rows    3                │\n"
        "│ ✗  levels  bad              │\n"
        "╰─────────────────────────────╯\n"
    )


@pytest.mark.parametrize(("result", "color"), [(PASSED, "32"), (FAILED, "31")])
def test_print_check_report_border_color(result: CheckResult, color: str) -> None:
    console = make_console(color=True)
    print_check_report(CheckReport("toy", (result,)), console=console)
    assert get_output(console).startswith(f"\x1b[{color}m╭")


def test_print_check_report_keeps_brackets() -> None:
    console = make_console()
    report = CheckReport("toy", (CheckResult("[bold]", passed=False, detail="[red]x[/red]"),))
    print_check_report(report, console=console)
    assert "[red]x[/red]" in get_output(console)


def test_print_check_report_no_result() -> None:
    console = make_console()
    print_check_report(CheckReport("toy", ()), console=console)
    assert "toy: 0 of 0 checks passed" in get_output(console)


def test_print_check_report_default_console() -> None:
    console = make_console()
    with patch(f"{MODULE}.get_console", return_value=console):
        print_check_report(CheckReport("toy", (PASSED,)))
    assert "toy: 1 of 1 checks passed" in get_output(console)


def test_print_check_report_without_rich() -> None:
    with (
        patch(f"{MODULE}.check_rich", side_effect=MissingPackageError("rich is missing")),
        pytest.raises(MissingPackageError, match=r"rich is missing"),
    ):
        print_check_report(CheckReport("toy", ()))


#################################
#     Tests for _make_count     #
#################################


@pytest.mark.parametrize(("count", "style"), [(0, ""), (1, "bold yellow")])
def test_make_count_style(count: int, style: str) -> None:
    assert _make_count(count).style == style


def test_make_count_text() -> None:
    assert _make_count(12).plain == "12"


####################################
#     Tests for print_overview     #
####################################


@pytest.mark.parametrize(
    "value",
    [
        "dataset toy",
        "rows: 3",
        "targets: y (binary_classification)",
        "license: CC0",
        "source: https://example.com",
        "may be inaccurate or out of date",
    ],
)
def test_print_overview_shows_the_declaration(value: str) -> None:
    console = make_console()
    print_overview(INFO, console=console)
    assert value in get_output(console)


def test_print_overview_shows_the_roles() -> None:
    console = make_console()
    columns = {"sex": Column(pl.String, "categorical", roles=("sensitive",))}
    print_overview(DatasetInfo(name="toy", license="CC0", columns=columns), console=console)
    assert "sex     String  categorical  sensitive" in get_output(console)


@pytest.mark.parametrize("value", ["rows:", "source:"])
def test_print_overview_leaves_out_what_is_not_declared(value: str) -> None:
    console = make_console()
    print_overview(replace(INFO, num_rows=None, source=None), console=console)
    assert value not in get_output(console)


def test_print_overview_without_target() -> None:
    console = make_console()
    columns = {"x": Column(pl.Int64, "numerical")}
    print_overview(DatasetInfo(name="toy", license="CC0", columns=columns), console=console)
    assert "targets: none" in get_output(console)


def test_print_overview_column_without_type() -> None:
    console = make_console()
    columns = {"id": Column(pl.Int64, roles=("identifier",))}
    print_overview(DatasetInfo(name="toy", license="CC0", columns=columns), console=console)
    assert "id      Int64               identifier" in get_output(console)


def test_print_overview_uses_colors() -> None:
    console = make_console(color=True)
    print_overview(INFO, console=console)
    assert "\x1b[1;36mlicense:" in get_output(console)


def test_print_overview_default_console() -> None:
    console = make_console()
    with patch(f"{MODULE}.get_console", return_value=console):
        print_overview(INFO)
    assert "dataset toy" in get_output(console)


def test_print_overview_without_rich() -> None:
    with (
        patch(f"{MODULE}.check_rich", side_effect=MissingPackageError("rich is missing")),
        pytest.raises(MissingPackageError, match=r"rich is missing"),
    ):
        print_overview(INFO)


#################################
#     Tests for _make_title     #
#################################


def test_make_title() -> None:
    assert _make_title("dataset", "toy").plain == "dataset toy"


def test_make_title_without_name() -> None:
    assert _make_title("datasets").plain == "datasets"


#################################
#     Tests for _make_field     #
#################################


def test_make_field_text() -> None:
    assert _make_field("rows", "[red]3[/red]").plain == "rows: [red]3[/red]"


def test_make_field_label_style() -> None:
    assert _make_field("rows", "3").spans[0].style == "bold cyan"


###################################
#     Tests for _make_warning     #
###################################


def test_make_warning_text() -> None:
    assert _make_warning("careful").plain == "careful"


def test_make_warning_style() -> None:
    assert _make_warning("careful").style == "italic yellow"


#################################
#     Tests for _make_table     #
#################################


def test_make_table_header_style() -> None:
    assert _make_table().header_style == "bold cyan"


def test_make_table_has_no_column() -> None:
    assert len(_make_table().columns) == 0


###############################
#     Tests for _make_box     #
###############################


def test_make_box() -> None:
    console = make_console(width=12)
    console.print(_make_box("info", "text"))
    assert get_output(console) == "╭─ info ───╮\n│ text     │\n╰──────────╯\n"


##################################
#     Tests for _print_panel     #
##################################


def test_print_panel() -> None:
    console = make_console()
    _print_panel(Text("title"), "first", "second", console=console)
    assert get_output(console) == "╭─ title ─╮\n│ first   │\n│ second  │\n╰─────────╯\n"


def test_print_panel_border_style() -> None:
    console = make_console(color=True)
    _print_panel(Text("title"), "text", border_style="red", console=console)
    assert get_output(console).startswith("\x1b[31m╭")


def test_print_panel_default_console() -> None:
    console = make_console()
    with patch(f"{MODULE}.get_console", return_value=console):
        _print_panel(Text("title"), "text")
    assert "text" in get_output(console)


##################################
#     Tests for print_status     #
##################################


@pytest.mark.parametrize(
    "value", ["0 of 1 datasets downloaded", "compas", "no", "downloaded at (UTC)"]
)
def test_print_status_not_downloaded(tmp_path: Path, value: str) -> None:
    console = make_console(width=200)
    print_status(["compas"], data_dir=tmp_path, console=console)
    assert value in get_output(console)


@pytest.mark.parametrize(
    "value", ["1 of 1 datasets downloaded", "yes", "unknown", "1 B", ".parquet"]
)
def test_print_status_downloaded(tmp_path: Path, value: str) -> None:
    dataset = CompasDataset(data_dir=tmp_path)
    dataset.path.mkdir()
    dataset.cache_path.write_bytes(b"x")
    console = make_console(width=300)
    print_status(["compas"], data_dir=tmp_path, console=console)
    assert value in get_output(console)


def test_print_status_default_console(tmp_path: Path) -> None:
    console = make_console()
    with patch(f"{MODULE}.get_console", return_value=console):
        print_status(["compas"], data_dir=tmp_path)
    assert "0 of 1 datasets downloaded" in get_output(console)


def test_print_status_without_rich() -> None:
    with (
        patch(f"{MODULE}.check_rich", side_effect=MissingPackageError("rich is missing")),
        pytest.raises(MissingPackageError, match=r"rich is missing"),
    ):
        print_status()
