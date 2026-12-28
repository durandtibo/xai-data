from __future__ import annotations

import inspect
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from coola.registry import AlreadyRegisteredError, Registry

import xaidata.datasets
from xaidata.datasets import (
    BaseDataset,
    CompasDataset,
    FicoHelocDataset,
    fetch_dataset,
    get_dataset_class,
    list_datasets,
    register_dataset,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

    import polars as pl

DATASETS = tuple(
    cls
    for cls in (getattr(xaidata.datasets, name) for name in xaidata.datasets.__all__)
    if inspect.isclass(cls) and issubclass(cls, BaseDataset) and cls is not BaseDataset
)


class ToyDataset(BaseDataset):
    name = "toy"
    license = "CC0 1.0"
    target_names = ("y",)

    def _read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        raise NotImplementedError


class OtherToyDataset(ToyDataset):
    pass


@pytest.fixture
def registry() -> Iterator[Registry]:
    with patch("xaidata.datasets.registry._REGISTRY", Registry({"compas": CompasDataset})) as reg:
        yield reg


######################################
#     Tests for register_dataset     #
######################################


@pytest.mark.usefixtures("registry")
def test_register_dataset() -> None:
    register_dataset(ToyDataset)
    assert get_dataset_class("toy") is ToyDataset


@pytest.mark.usefixtures("registry")
def test_register_dataset_already_registered() -> None:
    register_dataset(ToyDataset)
    with pytest.raises(AlreadyRegisteredError, match=r"'toy'"):
        register_dataset(OtherToyDataset)
    assert get_dataset_class("toy") is ToyDataset


@pytest.mark.usefixtures("registry")
def test_register_dataset_exist_ok() -> None:
    register_dataset(ToyDataset)
    register_dataset(OtherToyDataset, exist_ok=True)
    assert get_dataset_class("toy") is OtherToyDataset


#######################################
#     Tests for get_dataset_class     #
#######################################


def test_get_dataset_class() -> None:
    assert get_dataset_class("fico_heloc") is FicoHelocDataset


def test_get_dataset_class_unknown_name() -> None:
    with pytest.raises(ValueError, match=r"name"):
        get_dataset_class("iris")


###################################
#     Tests for list_datasets     #
###################################


def test_list_datasets_has_every_dataset() -> None:
    assert list_datasets() == tuple(sorted(cls.name for cls in DATASETS))


@pytest.mark.usefixtures("registry")
def test_list_datasets_sorted_with_registered() -> None:
    register_dataset(ToyDataset)
    assert list_datasets() == ("compas", "toy")


###################################
#     Tests for fetch_dataset     #
###################################


@pytest.mark.parametrize("download", [True, False])
def test_fetch_dataset_calls_fetch(tmp_path: Path, download: bool) -> None:
    with patch.object(FicoHelocDataset, "fetch", autospec=True) as fetch:
        raw = fetch_dataset("fico_heloc", data_dir=tmp_path, download=download)
    assert raw is fetch.return_value
    assert fetch.call_args.args[0].path == tmp_path / "fico_heloc"
    assert fetch.call_args.kwargs == {"download": download}


def test_fetch_dataset_unknown_name() -> None:
    with pytest.raises(ValueError, match=r"name"):
        fetch_dataset("iris")
