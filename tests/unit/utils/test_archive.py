from __future__ import annotations

import io
import zipfile
from typing import TYPE_CHECKING

import pytest

from xaidata.utils.archive import read_zip_member

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def path(tmp_path: Path) -> Path:
    path = tmp_path / "data.zip"
    with zipfile.ZipFile(path, mode="w") as archive:
        archive.writestr("data.csv", "1,2\n")
    return path


#####################################
#     Tests for read_zip_member     #
#####################################


def test_read_zip_member_path(path: Path) -> None:
    assert read_zip_member(path, "data.csv") == b"1,2\n"


def test_read_zip_member_binary_file(path: Path) -> None:
    assert read_zip_member(io.BytesIO(path.read_bytes()), "data.csv") == b"1,2\n"


def test_read_zip_member_missing_member(path: Path) -> None:
    with pytest.raises(KeyError, match=r"other.csv"):
        read_zip_member(path, "other.csv")


def test_read_zip_member_not_an_archive(tmp_path: Path) -> None:
    path = tmp_path / "data.zip"
    path.write_text("1,2\n")
    with pytest.raises(zipfile.BadZipFile, match=r"not a zip file"):
        read_zip_member(path, "data.csv")


def test_read_zip_member_missing_archive(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"data.zip"):
        read_zip_member(tmp_path / "data.zip", "data.csv")
