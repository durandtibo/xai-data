r"""Test the datasets without patching, from local ``file://`` URLs."""

from __future__ import annotations

import hashlib
import inspect
from typing import TYPE_CHECKING

import polars as pl
import pytest

from xaidata.datasets import (
    BaseDataset,
    ColumnRole,
    ColumnType,
    Metadata,
    RawData,
    RemoteFile,
    get_dataset_class,
    list_datasets,
    replace_missing_values,
)
from xaidata.datasets.metadata import NON_FEATURE_ROLES

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

CONTENT = b"x,y\n1,0\n"

NOTICE = (
    "The license and the other information given here may be inaccurate or out of date: "
    "check the original source, and that its terms allow your use case."
)
DATASET_CLASSES = [get_dataset_class(name) for name in list_datasets()]


def get_docstring(obj: object) -> str:
    # The line breaks depend on the indentation of the docstring.
    return " ".join((obj.__doc__ or "").split())


def make_dataset(tmp_path: Path, sha256: str) -> BaseDataset:
    source = tmp_path / "source.csv"
    source.write_bytes(CONTENT)

    class LocalDataset(BaseDataset):
        name = "local"
        license = "CC0 1.0"
        target_names = ("y",)
        files = (RemoteFile("data.csv", url=source.as_uri(), sha256=sha256),)

        def _read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
            return pl.read_csv(paths["data.csv"])

    return LocalDataset(data_dir=tmp_path / "data")


##############################
#     Tests for datasets     #
##############################


def test_fetch_downloads_and_loads(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    raw = dataset.fetch()
    assert raw.frame.to_dicts() == [{"x": 1, "y": 0}]
    assert dataset.fetch(download=False) == raw
    assert raw.metadata.name == "local"
    assert raw.metadata.source == tmp_path.joinpath("source.csv").as_uri()


def test_fetch_incorrect_digest(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, "0" * 64)
    with pytest.raises(RuntimeError, match=r"invalid hash value"):
        dataset.fetch()
    assert list(dataset.path.iterdir()) == []


def test_download_keeps_only_the_parquet_file(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    dataset.download()
    assert [path.name for path in dataset.path.iterdir()] == ["data-v1.parquet"]


def test_fetch_no_download_does_not_rebuild(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    dataset.download()
    dataset.cache_path.unlink()
    with pytest.raises(RuntimeError, match=r"call download first"):
        dataset.fetch(download=False)


def test_replace_missing_values_of_a_loaded_dataset(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    type(dataset).metadata = Metadata(missing_values={"x": (1,)})
    assert replace_missing_values(dataset.fetch())["x"].to_list() == [None]


def test_fetch_unexpected_data(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    type(dataset).schema = {"x": pl.Int64, "y": pl.String}
    with pytest.raises(RuntimeError, match=r"'y' has the type Int64, expected String"):
        dataset.fetch()
    assert not dataset.is_downloaded()


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_class_declares_a_schema(cls: type[BaseDataset]) -> None:
    assert set(cls.target_names) <= set(cls.schema or ())


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_class_declares_the_number_of_rows(cls: type[BaseDataset]) -> None:
    assert cls.num_rows


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_class_gives_every_column_a_type_or_a_role(cls: type[BaseDataset]) -> None:
    metadata = cls.metadata
    non_features = {
        name
        for name, roles in metadata.column_roles.items()
        if NON_FEATURE_ROLES.intersection(roles)
    }
    assert set(metadata.column_types) | non_features == set(cls.schema or ())


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_class_targets_are_not_leakage(cls: type[BaseDataset]) -> None:
    roles = cls.metadata.column_roles
    assert all(ColumnRole.LEAKAGE not in roles.get(name, ()) for name in cls.target_names)


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_class_has_no_unknown_column(cls: type[BaseDataset]) -> None:
    assert ColumnType.UNKNOWN not in cls.metadata.column_types.values()


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_class_has_a_task_for_every_target(cls: type[BaseDataset]) -> None:
    frame = pl.DataFrame(schema=cls.schema)
    raw = RawData(
        frame=frame, target_names=cls.target_names, license=cls.license, metadata=cls.metadata
    )
    assert set(raw.tasks) == set(cls.target_names)


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_class_has_the_license_notice(cls: type[BaseDataset]) -> None:
    assert NOTICE in get_docstring(cls)


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_module_has_the_license_notice(cls: type[BaseDataset]) -> None:
    assert NOTICE in get_docstring(inspect.getmodule(cls))
