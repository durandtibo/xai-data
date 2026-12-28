r"""Test the datasets without patching, from local ``file://`` URLs."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import polars as pl
import pytest

from xaidata.datasets import BaseDataset, RemoteFile

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

CONTENT = b"x,y\n1,0\n"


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
    assert dataset.fetch(download=False).frame.equals(raw.frame)


def test_fetch_incorrect_digest(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, "0" * 64)
    with pytest.raises(RuntimeError, match=r"invalid hash value"):
        dataset.fetch()
    assert not dataset.is_downloaded()
