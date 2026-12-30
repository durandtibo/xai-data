from __future__ import annotations

import inspect
import logging
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock, patch

import polars as pl
import pytest
from coola.registry import AlreadyRegisteredError, Registry

import xaidata.datasets
from xaidata.core import BaseDataset, Column, DatasetInfo, RemoteFile
from xaidata.datasets import (
    CompasDataset,
    FicoHelocDataset,
    download_datasets,
    fetch_dataset,
    get_dataset_class,
    get_dataset_info,
    list_datasets,
    register_dataset,
)
from xaidata.datasets.registry import resolve_names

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
        name="toy", license="CC0 1.0", targets=("y",), columns={"y": Column(pl.Int64, "numerical")}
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


@pytest.mark.parametrize("value", ["no", 1, None])
@pytest.mark.usefixtures("registry")
def test_register_dataset_exist_ok_not_a_bool(value: Any) -> None:
    register_dataset(ToyDataset)
    with pytest.raises(TypeError, match=r"exist_ok must be an instance of bool"):
        register_dataset(OtherToyDataset, exist_ok=value)
    assert get_dataset_class("toy") is ToyDataset


class AbstractDataset(BaseDataset):
    info = ToyDataset.info
    files = ToyDataset.files


@pytest.mark.parametrize("obj", [AbstractDataset, BaseDataset, int, "compas", None])
def test_register_dataset_not_a_concrete_dataset(registry: Registry, obj: Any) -> None:
    with pytest.raises(TypeError, match=r"must be a subclass of BaseDataset that implements read"):
        register_dataset(obj)
    assert list(registry.keys()) == ["compas"]


def test_register_dataset_invalid_info(registry: Registry) -> None:
    class NoFile(ToyDataset):
        files = ()

    with pytest.raises(ValueError, match=r"'toy' has no file"):
        register_dataset(NoFile)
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


######################################
#     Tests for get_dataset_info     #
######################################


def test_get_dataset_info() -> None:
    assert get_dataset_info("fico_heloc") is FicoHelocDataset.info


@pytest.mark.usefixtures("registry")
def test_get_dataset_info_registered_dataset() -> None:
    register_dataset(ToyDataset)
    assert get_dataset_info("toy") is ToyDataset.info


def test_get_dataset_info_needs_no_data_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XAI_DATA_DIR", raising=False)
    assert get_dataset_info("compas").name == "compas"


def test_get_dataset_info_unknown_name() -> None:
    with pytest.raises(ValueError, match=r"name"):
        get_dataset_info("iris")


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
#     Tests for resolve_names     #
###################################


@pytest.mark.parametrize("names", [["compas", "fico_heloc"], ("compas", "fico_heloc")])
def test_resolve_names(names: list[str] | tuple[str, ...]) -> None:
    assert resolve_names(names) == ("compas", "fico_heloc")


def test_resolve_names_none_is_every_dataset() -> None:
    assert resolve_names(None) == list_datasets()


def test_resolve_names_default_is_every_dataset() -> None:
    assert resolve_names() == list_datasets()


def test_resolve_names_repeated() -> None:
    assert resolve_names(["fico_heloc", "compas", "fico_heloc"]) == ("fico_heloc", "compas")


def test_resolve_names_generator() -> None:
    assert resolve_names(name for name in ["compas"]) == ("compas",)


def test_resolve_names_empty() -> None:
    assert resolve_names([]) == ()


def test_resolve_names_str() -> None:
    with pytest.raises(TypeError, match=r"use \['compas'\]"):
        resolve_names("compas")


def test_resolve_names_unknown() -> None:
    with pytest.raises(ValueError, match=r"name"):
        resolve_names(["compas", "unknown"])


@pytest.mark.parametrize("name", [["compas"], {"compas": 1}, 1, None])
def test_resolve_names_name_not_a_str(name: Any) -> None:
    with pytest.raises(TypeError, match=r"name must be an instance of str"):
        resolve_names(["compas", name])


#######################################
#     Tests for download_datasets     #
#######################################


@pytest.fixture
def download() -> Iterator[Mock]:
    with patch.object(BaseDataset, "download", autospec=True) as mock:
        yield mock


def downloaded_names(download: Mock) -> list[str]:
    return [call.args[0].info.name for call in download.call_args_list]


def test_downloaded_names() -> None:
    download = Mock()
    download(CompasDataset(data_dir="data"))
    assert downloaded_names(download) == ["compas"]


@pytest.mark.usefixtures("registry")
def test_download_datasets_all(tmp_path: Path, download: Mock) -> None:
    register_dataset(ToyDataset)
    download_datasets(data_dir=tmp_path)
    assert downloaded_names(download) == ["compas", "toy"]


def test_download_datasets_subset_in_order(tmp_path: Path, download: Mock) -> None:
    download_datasets(["fico_heloc", "compas"], data_dir=tmp_path)
    assert downloaded_names(download) == ["fico_heloc", "compas"]


def test_download_datasets_generator(tmp_path: Path, download: Mock) -> None:
    download_datasets((name for name in ["compas"]), data_dir=tmp_path)
    assert downloaded_names(download) == ["compas"]


def test_download_datasets_duplicates(tmp_path: Path, download: Mock) -> None:
    download_datasets(["compas", "compas"], data_dir=tmp_path)
    assert downloaded_names(download) == ["compas"]


def test_download_datasets_empty(tmp_path: Path, download: Mock) -> None:
    download_datasets([], data_dir=tmp_path)
    download.assert_not_called()


def test_download_datasets_data_dir(tmp_path: Path, download: Mock) -> None:
    download_datasets(["compas"], data_dir=tmp_path)
    assert download.call_args.args[0].path == tmp_path / "compas"


@pytest.mark.parametrize("force", [True, False])
def test_download_datasets_force(tmp_path: Path, download: Mock, force: bool) -> None:
    download_datasets(["compas"], data_dir=tmp_path, force=force)
    assert download.call_args.kwargs == {"force": force}


@pytest.mark.parametrize("value", ["no", 1, None])
@pytest.mark.parametrize("names", [["compas"], []])
def test_download_datasets_force_not_a_bool(
    tmp_path: Path, download: Mock, names: list[str], value: Any
) -> None:
    with pytest.raises(TypeError, match=r"force must be an instance of bool"):
        download_datasets(names, data_dir=tmp_path, force=value)
    download.assert_not_called()


def test_download_datasets_unknown_name(tmp_path: Path, download: Mock) -> None:
    with pytest.raises(ValueError, match=r"'unknown'"):
        download_datasets(["compas", "unknown"], data_dir=tmp_path)
    download.assert_not_called()


def test_download_datasets_str(tmp_path: Path, download: Mock) -> None:
    with pytest.raises(TypeError, match=r"not a str"):
        download_datasets("compas", data_dir=tmp_path)
    download.assert_not_called()


def test_download_datasets_stops_at_first_error(tmp_path: Path, download: Mock) -> None:
    download.side_effect = OSError("no network")
    with pytest.raises(OSError, match=r"no network"):
        download_datasets(["compas", "fico_heloc"], data_dir=tmp_path)
    assert downloaded_names(download) == ["compas"]


@pytest.mark.parametrize("names", [1, 1.5])
def test_resolve_names_not_an_iterable(names: Any) -> None:
    with pytest.raises(TypeError, match=r"names must be an instance of .*Iterable"):
        resolve_names(names)
