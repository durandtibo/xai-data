r"""Test the examples without patching, from a local Parquet file."""

from __future__ import annotations

import importlib.util
import logging
from io import StringIO
from pathlib import Path

import polars as pl
import pytest
from coola.utils.imports import is_rich_available

from tests.conftest import rich_available
from xaidata.datasets import CaliforniaHousingDataset, get_dataset_class, list_datasets

if is_rich_available():
    from rich.console import Console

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
    assert "4 of 4 checks passed" in caplog.text
    assert "8 features, 16,512 training rows, 4,128 test rows" in caplog.text


OVERVIEW_SCRIPT = SCRIPT.with_name("datasets_overview.py")


@rich_available
@pytest.mark.skipif(
    not OVERVIEW_SCRIPT.is_file(), reason="the source distribution has no examples/"
)
def test_datasets_overview_example(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("datasets_overview_example", OVERVIEW_SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Every dataset is on the disk, so nothing is downloaded.
    for name in list_datasets():
        dataset = get_dataset_class(name)(data_dir=tmp_path)
        dataset.path.mkdir()
        rows = dataset.info.num_rows
        assert rows is not None
        frame = pl.select(
            pl.repeat(dtype.categories[0], rows, dtype=dtype).alias(column)
            if isinstance(dtype, pl.Enum)
            else pl.int_range(rows).cast(dtype).alias(column)
            for column, dtype in dataset.info.schema.items()
        )
        frame.write_parquet(dataset.cache_path)
    console = Console(file=StringIO(), width=200)
    module.main(data_dir=tmp_path, console=console)
    assert isinstance(console.file, StringIO)
    output = console.file.getvalue()
    assert "dataset status: 4 of 4 downloaded" in output
    assert "california_housing: 5 of 5 checks passed" in output
    assert "20,640 rows, 9 columns" in output
