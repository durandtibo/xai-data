from __future__ import annotations

import inspect
import logging
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import polars as pl
import pytest
from coola.registry import AlreadyRegisteredError, Registry

import xaidata.datasets
from xaidata.core import BaseDataset, Column, DatasetInfo, RemoteFile
from xaidata.datasets import (
    CompasDataset,
    FicoHelocDataset,
    fetch_dataset,
    get_dataset_class,
    list_datasets,
    register_dataset,
    show_overview,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path


DATASETS = tuple(
    cls
    for cls in (getattr(xaidata.datasets, name) for name in xaidata.datasets.__all__)
    if inspect.isclass(cls) and issubclass(cls, BaseDataset) and cls is not BaseDataset
)


class ToyDataset(BaseDataset):
    info = DatasetInfo(
        name="toy", license="CC0 1.0", targets=("y",), columns={"y": Column(pl.Int64)}
    )
    files = (RemoteFile("data.csv", url="https://example.com/data.csv", sha256="0" * 64),)

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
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


class AbstractDataset(BaseDataset):
    info = ToyDataset.info
    files = ToyDataset.files


@pytest.mark.parametrize("obj", [AbstractDataset, BaseDataset, int, "compas", None])
def test_register_dataset_not_a_concrete_dataset(registry: Registry, obj: Any) -> None:
    with pytest.raises(TypeError, match=r"must be a subclass of BaseDataset that implements read"):
        register_dataset(obj)
    assert list(registry.keys()) == ["compas"]


def test_register_dataset_invalid_info(registry: Registry) -> None:
    class NoColumn(ToyDataset):
        info = DatasetInfo(name="toy", license="CC0 1.0")

    with pytest.raises(ValueError, match=r"declares no column"):
        register_dataset(NoColumn)
    assert not registry.has("toy")


@pytest.mark.usefixtures("registry")
def test_register_dataset_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="xaidata.datasets.registry")
    register_dataset(ToyDataset)
    assert caplog.messages == ["Registered dataset 'toy': ToyDataset"]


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
    assert list_datasets() == tuple(sorted(cls.info.name for cls in DATASETS))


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
    assert fetch.call_args.kwargs == {"download": download, "force": False}


def test_fetch_dataset_force(tmp_path: Path) -> None:
    with patch.object(FicoHelocDataset, "fetch", autospec=True) as fetch:
        fetch_dataset("fico_heloc", data_dir=tmp_path, force=True)
    assert fetch.call_args.kwargs == {"download": True, "force": True}


def test_fetch_dataset_unknown_name() -> None:
    with pytest.raises(ValueError, match=r"name"):
        fetch_dataset("iris")


###################################
#     Tests for show_overview     #
###################################


@pytest.mark.usefixtures("registry")
def test_show_overview_registered_dataset(caplog: pytest.LogCaptureFixture) -> None:
    register_dataset(ToyDataset)
    caplog.set_level(logging.INFO)
    show_overview()
    assert "\ntoy " in caplog.text


def test_show_overview(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    show_overview()
    assert "\ncompas " in caplog.text
