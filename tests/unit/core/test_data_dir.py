from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from coola.utils.imports import MissingPackageError

from tests.conftest import dotenv_available
from xaidata.core import get_data_dir
from xaidata.core.data_dir import _read_env_file_value

if TYPE_CHECKING:
    from collections.abc import Iterator

##################################
#     Tests for get_data_dir     #
##################################


def test_get_data_dir_argument(tmp_path: Path) -> None:
    assert get_data_dir(str(tmp_path)) == tmp_path


def test_get_data_dir_expands_user() -> None:
    assert get_data_dir("~/data") == Path.home().resolve() / "data"


def test_get_data_dir_relative(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    assert get_data_dir("data") == tmp_path / "data"


def test_get_data_dir_file_uri_remote_host() -> None:
    with pytest.raises(ValueError, match=r"file URI with a host is not supported"):
        get_data_dir("file://server/data")


def test_get_data_dir_env_var(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XAI_DATA_DIR", str(tmp_path))
    assert get_data_dir() == tmp_path


@pytest.mark.parametrize("value", [None, ""])
def test_get_data_dir_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str | None
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("XAI_DATA_DIR", raising=False)
    if value is not None:
        monkeypatch.setenv("XAI_DATA_DIR", value)
    assert get_data_dir() == Path.home().joinpath(".cache", "xaidata", "datasets").resolve()


@dotenv_available
@pytest.mark.parametrize("value", [None, ""])
def test_get_data_dir_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str | None
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("XAI_DATA_DIR", raising=False)
    if value is not None:
        monkeypatch.setenv("XAI_DATA_DIR", value)
    tmp_path.joinpath(".env").write_text("XAI_DATA_DIR=~/from-file\n")
    assert get_data_dir() == Path.home().resolve() / "from-file"


def test_get_data_dir_env_var_before_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XAI_DATA_DIR", "from-env")
    tmp_path.joinpath(".env").write_text("XAI_DATA_DIR=from-file\n")
    assert get_data_dir() == tmp_path / "from-env"


def test_get_data_dir_argument_before_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    tmp_path.joinpath(".env").write_text("XAI_DATA_DIR=from-file\n")
    assert get_data_dir("argument") == tmp_path / "argument"


def test_get_data_dir_empty_argument(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    assert get_data_dir("") == tmp_path


def test_get_data_dir_resolves_symbolic_links(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target)
    assert get_data_dir(link) == target


def test_get_data_dir_unknown_user() -> None:
    with pytest.raises(ValueError, match=r"home directory"):
        get_data_dir("~xaidata-unknown-user/data")


##########################################
#     Tests for _read_env_file_value     #
##########################################


@dotenv_available
@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("NAME=/data", "/data"),
        ("  NAME = /data  ", "/data"),
        ("export NAME=/data", "/data"),
        ('NAME="/my data # 1"', "/my data # 1"),
        ("NAME='/data' # comment", "/data"),
        ("NAME=/data # comment", "/data"),
        ("NAME=/data#1", "/data#1"),
        ("NAME=#c", "#c"),
        ('NAME="a\\tb"', "a\tb"),
        ("NAME=C:\\temp", "C:\\temp"),
        ("NAME=${HOME}/d", "${HOME}/d"),
        ("NAME=", ""),
        ("\ufeffNAME=/data", "/data"),
        ("NAME=/first\nNAME=/last", "/last"),
        ("OTHER=1\nNAME=/data\n", "/data"),
        ("# NAME=/data", None),
        ("NAME_2=/data", None),
        ("NAME", None),
        ("", None),
    ],
)
def test_read_env_file_value(tmp_path: Path, content: str, expected: str | None) -> None:
    path = tmp_path / ".env"
    path.write_text(content, encoding="utf-8")
    assert _read_env_file_value(path, "NAME") == expected


@dotenv_available
def test_read_env_file_value_unclosed_quote(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / ".env"
    path.write_text('NAME="/data')
    with caplog.at_level(logging.WARNING):
        assert _read_env_file_value(path, "NAME") is None
    assert "could not parse" in caplog.text


def test_read_env_file_value_missing_file(tmp_path: Path) -> None:
    assert _read_env_file_value(tmp_path / ".env", "NAME") is None


def test_read_env_file_value_directory(tmp_path: Path) -> None:
    assert _read_env_file_value(tmp_path, "NAME") is None


@pytest.fixture
def without_dotenv() -> Iterator[None]:
    with (
        patch("xaidata.core.data_dir.is_dotenv_available", return_value=False),
        patch("xaidata.utils.imports.is_dotenv_available", return_value=False),
    ):
        yield


@pytest.mark.usefixtures("without_dotenv")
@pytest.mark.parametrize("content", ["NAME=/data", "# NAME=/data"])
def test_read_env_file_value_without_dotenv_named(tmp_path: Path, content: str) -> None:
    path = tmp_path / ".env"
    path.write_text(content)
    with pytest.raises(MissingPackageError, match=r"'dotenv' package is required"):
        _read_env_file_value(path, "NAME")


@pytest.mark.usefixtures("without_dotenv")
def test_read_env_file_value_without_dotenv_not_named(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text("OTHER=1")
    assert _read_env_file_value(path, "NAME") is None


@pytest.mark.usefixtures("without_dotenv")
def test_read_env_file_value_without_dotenv_missing_file(tmp_path: Path) -> None:
    assert _read_env_file_value(tmp_path / ".env", "NAME") is None


@pytest.mark.usefixtures("without_dotenv")
def test_get_data_dir_without_dotenv_env_var_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XAI_DATA_DIR", "from-env")
    tmp_path.joinpath(".env").write_text("XAI_DATA_DIR=from-file\n")
    assert get_data_dir() == tmp_path / "from-env"


@dotenv_available
def test_get_data_dir_empty_value_in_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("XAI_DATA_DIR", raising=False)
    tmp_path.joinpath(".env").write_text("XAI_DATA_DIR=\n")
    assert get_data_dir() == Path.home().joinpath(".cache", "xaidata", "datasets").resolve()


@dotenv_available
def test_get_data_dir_does_not_change_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("XAI_DATA_DIR", raising=False)
    tmp_path.joinpath(".env").write_text("XAI_DATA_DIR=from-file\nSECRET=1\n")
    environ = dict(os.environ)
    get_data_dir()
    assert dict(os.environ) == environ


def test_get_data_dir_ignores_parent_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tmp_path.joinpath(".env").write_text("XAI_DATA_DIR=from-parent\n")
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    monkeypatch.delenv("XAI_DATA_DIR", raising=False)
    assert get_data_dir() == Path.home().joinpath(".cache", "xaidata", "datasets").resolve()


def test_get_data_dir_logs_argument(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="xaidata")
    path = get_data_dir(tmp_path)
    assert caplog.messages == [f"Data directory from the data_dir argument: {path}"]


def test_get_data_dir_logs_environment_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("XAI_DATA_DIR", str(tmp_path))
    caplog.set_level(logging.DEBUG, logger="xaidata")
    path = get_data_dir()
    assert caplog.messages == [f"Data directory from the environment variable XAI_DATA_DIR: {path}"]


@dotenv_available
def test_get_data_dir_logs_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("XAI_DATA_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    tmp_path.joinpath(".env").write_text(f"XAI_DATA_DIR={tmp_path}\n")
    caplog.set_level(logging.DEBUG, logger="xaidata")
    path = get_data_dir()
    assert caplog.messages == [f"Data directory from the .env file: {path}"]


def test_get_data_dir_logs_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("XAI_DATA_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.DEBUG, logger="xaidata")
    path = get_data_dir()
    assert caplog.messages == [f"Data directory from the default: {path}"]
