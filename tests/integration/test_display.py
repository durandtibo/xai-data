r"""Test the displays with real objects, without patching."""

from __future__ import annotations

from io import StringIO
from typing import TYPE_CHECKING

import polars as pl
import pytest
from coola.utils.imports import MissingPackageError, is_rich_available

from tests.conftest import rich_available, rich_not_available
from xaidata.core import RawData
from xaidata.datasets import CaliforniaHousingDataset, get_dataset_class, list_datasets
from xaidata.display import (
    format_catalog,
    format_check_report,
    format_overview,
    format_status,
    format_summary,
    print_catalog,
    print_check_report,
    print_overview,
    print_status,
    print_summary,
)

if is_rich_available():
    from rich import get_console
    from rich.console import Console

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.fixture
def raw() -> RawData:
    info = CaliforniaHousingDataset.info
    frame = pl.DataFrame({name: [1, 2, 3] for name in info.columns})
    return RawData(frame.cast(pl.Schema(info.schema)), info)


def capture(display: Callable[[], None]) -> str:
    console = get_console()
    with console.capture() as captured:
        display()
    return captured.get()


###################################
#     Tests for print_summary     #
###################################


@rich_available
@pytest.mark.parametrize(
    "value",
    [
        "california_housing: 3 rows, 9 columns",
        "duplicated rows: 0",
        "targets: MedHouseVal",
        "task of MedHouseVal: regression",
        "MedInc",
        "Float64",
        "mean",
        "std",
    ],
)
def test_print_summary_shows_the_values_of_format_summary(raw: RawData, value: str) -> None:
    assert value in format_summary(raw)
    assert value in capture(lambda: print_summary(raw))


###################################
#     Tests for print_catalog     #
###################################


@rich_available
@pytest.mark.parametrize(
    "value", ["california_housing", "compas", "284,807", "10,459", "may be inaccurate"]
)
def test_print_catalog_shows_the_values_of_format_catalog(value: str) -> None:
    assert value in format_catalog()
    assert value in capture(print_catalog)


@rich_available
def test_print_catalog_shows_the_names_that_are_given() -> None:
    output = capture(lambda: print_catalog(["compas"]))
    assert "compas" in output
    assert "fico_heloc" not in output


########################################
#     Tests for print_check_report     #
########################################


@rich_available
@pytest.mark.parametrize("value", ["checks passed", "rows", "columns", "3, expected 20,640"])
def test_print_check_report_shows_the_values_of_format_check_report(
    raw: RawData, value: str
) -> None:
    report = raw.check()
    assert value in format_check_report(report)
    assert value in capture(lambda: print_check_report(report))


####################################
#     Tests for print_overview     #
####################################


@rich_available
@pytest.mark.parametrize("value", ["california_housing", "20,640", "MedInc", "Float64"])
def test_print_overview_shows_the_values_of_format_overview(value: str) -> None:
    assert value in format_overview(CaliforniaHousingDataset.info)
    assert value in capture(lambda: print_overview(CaliforniaHousingDataset.info))


##################################
#     Tests for print_status     #
##################################


@rich_available
@pytest.mark.parametrize("value", ["compas", "fico_heloc", "0 of 12"])
def test_print_status_shows_the_values_of_format_status(value: str) -> None:
    assert value in format_status()
    assert value in capture(print_status)


##############################################
#     Tests for every registered dataset     #
##############################################


@rich_available
@pytest.mark.parametrize("value", ["description", "Median income in the block group."])
def test_overview_shows_the_descriptions(value: str) -> None:
    info = CaliforniaHousingDataset.info
    assert value in format_overview(info)
    console = Console(file=StringIO(), width=200)
    print_overview(info, console=console)
    file = console.file
    assert isinstance(file, StringIO)
    assert value in file.getvalue()


@rich_available
@pytest.mark.parametrize("value", ["missing codes", "-9, -8, -7"])
def test_overview_shows_the_missing_codes_of_fico_heloc(value: str) -> None:
    info = get_dataset_class("fico_heloc").info
    assert value in format_overview(info)
    console = Console(file=StringIO(), width=300)
    print_overview(info, console=console)
    file = console.file
    assert isinstance(file, StringIO)
    assert value in file.getvalue()


@rich_available
@pytest.mark.parametrize("name", list_datasets())
def test_overview_of_every_dataset(name: str) -> None:
    info = get_dataset_class(name).info
    assert name in format_overview(info)
    assert name in capture(lambda: print_overview(info))


@rich_available
@pytest.mark.parametrize("name", list_datasets())
def test_summary_and_check_report_of_every_dataset(name: str) -> None:
    info = get_dataset_class(name).info
    frame = pl.DataFrame(
        {column: pl.Series([None], dtype=dtype) for column, dtype in info.schema.items()}
    )
    raw = RawData(frame, info)
    report = raw.check()
    assert name in format_summary(raw)
    assert name in capture(lambda: print_summary(raw))
    assert name in format_check_report(report)
    assert name in capture(lambda: print_check_report(report))


##################################
#     Tests without ``rich``     #
##################################


@rich_not_available
def test_print_summary_without_rich(raw: RawData) -> None:
    with pytest.raises(MissingPackageError, match=r"rich"):
        print_summary(raw)


@rich_not_available
def test_print_overview_without_rich() -> None:
    with pytest.raises(MissingPackageError, match=r"rich"):
        print_overview(CaliforniaHousingDataset.info)


@rich_not_available
def test_print_status_without_rich() -> None:
    with pytest.raises(MissingPackageError, match=r"rich"):
        print_status()


@rich_not_available
def test_print_catalog_without_rich() -> None:
    with pytest.raises(MissingPackageError, match=r"rich"):
        print_catalog()


@rich_not_available
def test_print_check_report_without_rich(raw: RawData) -> None:
    with pytest.raises(MissingPackageError, match=r"rich"):
        print_check_report(raw.check())


def test_format_functions_need_no_optional_library(raw: RawData) -> None:
    assert format_summary(raw)
