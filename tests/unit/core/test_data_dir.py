from __future__ import annotations

import logging
from pathlib import Path

import pytest

from xaidata.core import get_data_dir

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
def test_get_data_dir_undefined(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str | None
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("XAI_DATA_DIR", raising=False)
    if value is not None:
        monkeypatch.setenv("XAI_DATA_DIR", value)
    with pytest.raises(ValueError, match=r"No data directory"):
        get_data_dir()


@pytest.mark.parametrize("content", ["XAI_DATA_DIR=from-file\n", ""])
def test_get_data_dir_ignores_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("XAI_DATA_DIR")
    tmp_path.joinpath(".env").write_text(content)
    with pytest.raises(ValueError, match=r"No data directory"):
        get_data_dir()


def test_get_data_dir_empty_argument() -> None:
    with pytest.raises(ValueError, match=r"data_dir must not be empty"):
        get_data_dir("")


@pytest.mark.parametrize("data_dir", [".", Path()])
def test_get_data_dir_current_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, data_dir: Path | str
) -> None:
    monkeypatch.chdir(tmp_path)
    assert get_data_dir(data_dir) == tmp_path


def test_get_data_dir_resolves_symbolic_links(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target)
    assert get_data_dir(link) == target


def test_get_data_dir_unknown_user() -> None:
    with pytest.raises(ValueError, match=r"home directory"):
        get_data_dir("~xaidata-unknown-user/data")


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
