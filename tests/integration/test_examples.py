r"""Test the examples without patching, from a local Parquet file."""

from __future__ import annotations

import importlib.util
import logging
import runpy
from pathlib import Path

import polars as pl
import pytest

from xaidata.datasets import CaliforniaHousingDataset

SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "california_housing.py"


@pytest.mark.skipif(not SCRIPT.is_file(), reason="the source distribution has no examples/")
def test_california_housing_example(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    spec = importlib.util.spec_from_file_location("california_housing_example", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dataset = CaliforniaHousingDataset(data_dir=tmp_path)
    dataset.path.mkdir()
    rows = dataset.info.num_rows
    assert rows is not None
    frame = pl.DataFrame({name: range(rows) for name in dataset.info.columns})
    frame.cast(pl.Schema(dataset.info.schema)).write_parquet(dataset.cache_path)
    caplog.set_level(logging.INFO)
    module.main(data_dir=tmp_path, download=False)
    assert "column names and order" in caplog.text
    assert "8 features, 16,512 training rows, 4,128 test rows" in caplog.text


OVERVIEW_SCRIPT = SCRIPT.with_name("datasets_overview.py")


@pytest.mark.skipif(
    not OVERVIEW_SCRIPT.is_file(), reason="the source distribution has no examples/"
)
def test_datasets_overview_example(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    runpy.run_path(str(OVERVIEW_SCRIPT), run_name="__main__")
    assert "=== california_housing ===" in caplog.text
