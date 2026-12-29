from __future__ import annotations

from dataclasses import replace
from io import StringIO
from unittest.mock import patch

import polars as pl
import pytest
from coola.utils.imports import MissingPackageError, is_rich_available

from tests.conftest import rich_available
from xaidata.core import CheckReport, CheckResult, Column, DatasetInfo, RawData
from xaidata.datasets import list_datasets
from xaidata.display.rich import _make_count, print_catalog, print_check_report, print_summary

if is_rich_available():
    from rich.console import Console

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


###################################
#     Tests for print_summary     #
###################################


def test_print_summary() -> None:
    console = make_console()
    print_summary(make_raw(), console=console)
    assert get_output(console) == (
        "╭─ toy ────────────────────────────────────────────────────────────────────╮\n"
        "│ 3 rows, 2 columns                                                        │\n"
        "│ duplicated rows: 0                                                       │\n"
        "│ targets: y                                                               │\n"
        "│ task of y: binary_classification (0: 1, 1: 2)                            │\n"
        "│ license: CC0                                                             │\n"
        "│ source: https://example.com                                              │\n"
        "│ The license may be inaccurate or out of date: check the original source. │\n"
        "│                                                                          │\n"
        "│  column  type   column type  nulls  missing  distinct  min   max         │\n"
        "│  ───────────────────────────────────────────────────────────────         │\n"
        "│  age     Int64  numerical        1        1         2   30  2000         │\n"
        "│  y       Int64  categorical      0        0         2    0     1         │\n"
        "│                                                                          │\n"
        "╰──────────────────────────────────────────────────────────────────────────╯\n"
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
        "╭─ datasets ─────────────────────────────────────────────────────────────────╮\n"
        "│                                                                            │\n"
        "│  dataset  rows  features  leaking  tasks                                   │\n"
        "│  ──────────────────────────────────────────────────────────                │\n"
        "│  toy         3         1        0  y: binary_classification                │\n"
        "│                                                                            │\n"
        "│ license of toy: CC0                                                        │\n"
        "│ source of toy: https://example.com                                         │\n"
        "│ The licenses may be inaccurate or out of date: check the original sources. │\n"
        "╰────────────────────────────────────────────────────────────────────────────╯\n"
    )


def test_print_catalog_unknown_rows_and_no_source() -> None:
    console = make_console()
    print_catalog([replace(INFO, num_rows=None, source=None)], console=console)
    assert "source of" not in get_output(console)


def test_print_catalog_empty() -> None:
    console = make_console()
    print_catalog([], console=console)
    assert "may be inaccurate or out of date" in get_output(console)


def test_print_catalog_accepts_a_generator() -> None:
    console = make_console()
    print_catalog((info for info in [INFO]), console=console)
    assert "license of toy: CC0" in get_output(console)


@pytest.mark.parametrize("name", list_datasets())
def test_print_catalog_default_has_every_dataset(name: str) -> None:
    console = make_console(width=200)
    print_catalog(console=console)
    assert f"license of {name}:" in get_output(console)


def test_print_catalog_default_console() -> None:
    console = make_console()
    with patch(f"{MODULE}.get_console", return_value=console):
        print_catalog([INFO])
    assert "license of toy: CC0" in get_output(console)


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
        "│                             │\n"
        "│       check    detail       │\n"
        "│  ─────────────────────      │\n"
        "│   ✓   rows     3            │\n"
        "│   ✗   levels   bad          │\n"
        "│                             │\n"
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
