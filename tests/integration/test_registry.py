r"""Test the loading of a dataset by name, without patching, from the
disk."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import polars as pl
import pytest

from xaidata.core import BaseDataset, Column, DatasetInfo, RemoteFile
from xaidata.datasets import (
    FicoHelocDataset,
    download_datasets,
    fetch_dataset,
    list_datasets,
    register_dataset,
)
from xaidata.datasets.registry import _REGISTRY
from xaidata.display import format_catalog

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

CONTENT = b"y\n0\n"


@pytest.fixture
def local_dataset(tmp_path: Path) -> Iterator[type[BaseDataset]]:
    source = tmp_path / "source.csv"
    source.write_bytes(CONTENT)

    class LocalDataset(BaseDataset):
        info = DatasetInfo(
            name="local",
            license="CC0 1.0",
            targets=("y",),
            columns={"y": Column(pl.Int64, "numerical")},
        )
        files = (
            RemoteFile("data.csv", url=source.as_uri(), sha256=hashlib.sha256(CONTENT).hexdigest()),
        )

        def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
            return pl.read_csv(paths["data.csv"])

    register_dataset(LocalDataset)
    yield LocalDataset
    _REGISTRY.unregister("local")


###################################
#     Tests for fetch_dataset     #
###################################


def test_fetch_dataset_from_the_disk(tmp_path: Path) -> None:
    dataset = FicoHelocDataset(data_dir=tmp_path)
    dataset.path.mkdir()
    assert dataset.info.num_rows is not None
    schema = dataset.info.schema
    frame = pl.DataFrame(
        {name: [None] * dataset.info.num_rows for name in schema}, schema=schema
    ).with_columns(pl.col("RiskPerformance").fill_null("Good"))
    frame.write_parquet(dataset.cache_path)
    raw = fetch_dataset("fico_heloc", data_dir=tmp_path, download=False)
    assert raw.frame.equals(frame.select(sorted(frame.columns)))


@pytest.mark.usefixtures("local_dataset")
def test_fetch_dataset_registered(tmp_path: Path) -> None:
    raw = fetch_dataset("local", data_dir=tmp_path / "data")
    assert raw.frame.to_dicts() == [{"y": 0}]


@pytest.mark.usefixtures("local_dataset")
def test_fetch_dataset_force_builds_a_damaged_file_again(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    fetch_dataset("local", data_dir=data_dir)
    next((data_dir / "local").iterdir()).write_bytes(b"PAR1junk")
    assert fetch_dataset("local", data_dir=data_dir, force=True).frame.to_dicts() == [{"y": 0}]


#######################################
#     Tests for download_datasets     #
#######################################


@pytest.mark.usefixtures("local_dataset")
def test_download_datasets_from_the_disk(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    download_datasets(["local"], data_dir=data_dir)
    raw = fetch_dataset("local", data_dir=data_dir, download=False)
    assert raw.frame.to_dicts() == [{"y": 0}]


######################################
#     Tests for register_dataset     #
######################################


@pytest.mark.usefixtures("local_dataset")
def test_register_dataset_is_listed() -> None:
    assert "local" in list_datasets()


@pytest.mark.usefixtures("local_dataset")
def test_register_dataset_is_in_the_catalog() -> None:
    assert "\nlocal " in format_catalog()
