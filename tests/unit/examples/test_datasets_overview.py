from __future__ import annotations

import logging
import runpy
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import polars as pl
from examples.datasets_overview import main, make_dataset_overview

from xaidata.core import Column, DatasetInfo

if TYPE_CHECKING:
    import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "examples" / "datasets_overview.py"


###########################################
#     Tests for make_dataset_overview     #
###########################################


def test_make_dataset_overview() -> None:
    info = DatasetInfo(
        name="toy",
        license="CC0 1.0",
        source="https://example.com",
        num_rows=1000,
        targets=("y",),
        columns={
            "sex": Column(pl.String, "categorical", roles=("sensitive",)),
            "y": Column(pl.Float64, "numerical"),
        },
    )
    assert make_dataset_overview(info) == (
        "=== toy ===\n"
        "rows: 1,000\n"
        "targets: y (regression)\n"
        "license: CC0 1.0\n"
        "source: https://example.com\n"
        "column  type     column type  roles\n"
        "------  -------  -----------  ---------\n"
        "sex     String   categorical  sensitive\n"
        "y       Float64  numerical"
    )


def test_make_dataset_overview_without_target() -> None:
    info = DatasetInfo(name="toy", license="CC0 1.0", columns={"x": Column(pl.Int64, "numerical")})
    assert "targets: none\n" in make_dataset_overview(info)


def test_make_dataset_overview_column_without_type() -> None:
    columns = {"id": Column(pl.Int64, roles=("identifier",))}
    info = DatasetInfo(name="toy", license="CC0 1.0", columns=columns)
    assert make_dataset_overview(info).splitlines()[-1].split() == ["id", "Int64", "identifier"]


##########################
#     Tests for main     #
##########################


def test_main_shows_the_list(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    with patch("xaidata.datasets.list_datasets", return_value=("compas",)):
        runpy.run_path(str(SCRIPT))["main"]()
    assert "Datasets (1): compas" in caplog.text


def test_main_shows_each_dataset(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    main()
    assert "=== fico_heloc ===" in caplog.text


def test_run_as_a_script(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert "=== compas ===" in caplog.text
