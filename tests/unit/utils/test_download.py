from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import pytest

from xaidata.utils.download import download_file

if TYPE_CHECKING:
    from pathlib import Path

CONTENT = b"1,2\n"
SHA256 = hashlib.sha256(CONTENT).hexdigest()


@pytest.fixture
def url(tmp_path: Path) -> str:
    source = tmp_path / "source.csv"
    source.write_bytes(CONTENT)
    return source.as_uri()


###################################
#     Tests for download_file     #
###################################


def test_download_file(tmp_path: Path, url: str) -> None:
    path = tmp_path / "data.csv"
    download_file(url, path, sha256=SHA256)
    assert path.read_bytes() == CONTENT


def test_download_file_replaces_the_file(tmp_path: Path, url: str) -> None:
    path = tmp_path / "data.csv"
    path.write_bytes(b"old")
    download_file(url, path, sha256=SHA256)
    assert path.read_bytes() == CONTENT


def test_download_file_leaves_no_temporary_file(tmp_path: Path, url: str) -> None:
    download_file(url, tmp_path / "data.csv", sha256=SHA256)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["data.csv", "source.csv"]


def test_download_file_incorrect_digest(tmp_path: Path, url: str) -> None:
    path = tmp_path / "data.csv"
    path.write_bytes(b"old")
    with pytest.raises(RuntimeError, match=r"invalid hash value"):
        download_file(url, path, sha256="0" * 64)
    assert path.read_bytes() == b"old"


def test_download_file_missing_source(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    with pytest.raises(OSError, match=r"No such file or directory"):
        download_file((tmp_path / "missing.csv").as_uri(), path, sha256=SHA256)
    assert not path.exists()


def test_download_file_unsupported_scheme(tmp_path: Path) -> None:
    with pytest.raises(OSError, match=r"unknown url type"):
        download_file("ftp://example.com/data.csv", tmp_path / "data.csv", sha256=SHA256)
