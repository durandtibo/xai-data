from __future__ import annotations

from dataclasses import replace
from io import StringIO
from typing import TYPE_CHECKING
from unittest.mock import patch

import polars as pl
import pytest
from coola.registry import Registry
from rich.console import Console, Group

from xaidata.datasets import (
    BaseDataset,
    Column,
    DatasetInfo,
    list_datasets,
    register_dataset,
    show_overview,
)
from xaidata.datasets.overview import make_overview

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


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


class ToyDataset(BaseDataset):
    info = INFO

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        raise NotImplementedError


def render(overview: Group) -> str:
    stream = StringIO()
    Console(file=stream, width=200).print(overview)
    return stream.getvalue()


def get_row(output: str, name: str) -> list[str]:
    line = next(line for line in output.splitlines() if f" {name} " in line)
    return [cell.strip() for cell in line.split("│")[1:-1]]


###################################
#     Tests for make_overview     #
###################################


def test_make_overview_row() -> None:
    output = render(make_overview([ToyDataset]))
    assert get_row(output, "toy") == ["toy", "1,000", "2", "1", "y: regression"]


def test_make_overview_license() -> None:
    assert "license of toy: CC0 [1.0]" in render(make_overview([ToyDataset]))


def test_make_overview_notice() -> None:
    assert "may be inaccurate or out of date" in render(make_overview([]))


def test_make_overview_unknown_number_of_rows() -> None:
    class NoRows(ToyDataset):
        info = replace(INFO, num_rows=None)

    assert get_row(render(make_overview([NoRows])), "toy")[1] == ""


@pytest.mark.parametrize("name", list_datasets())
def test_make_overview_default_has_every_dataset(name: str) -> None:
    assert f" {name} " in render(make_overview())


def test_make_overview_default_has_registered_dataset() -> None:
    with patch("xaidata.datasets.registry._REGISTRY", Registry()):
        register_dataset(ToyDataset)
        output = render(make_overview())
    assert get_row(output, "toy")[0] == "toy"


###################################
#     Tests for show_overview     #
###################################


def test_show_overview_console() -> None:
    stream = StringIO()
    show_overview(console=Console(file=stream, width=200))
    assert " compas " in stream.getvalue()


def test_show_overview_default_console(capsys: pytest.CaptureFixture[str]) -> None:
    show_overview()
    assert "compas" in capsys.readouterr().out
