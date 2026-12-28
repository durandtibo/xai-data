from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import replace
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import polars as pl
import pytest
from coola.utils.imports import MissingPackageError
from rich.console import Console

from tests.conftest import dotenv_available
from xaidata.datasets import (
    BaseDataset,
    Column,
    DatasetInfo,
    RemoteFile,
    get_data_dir,
)
from xaidata.datasets.base import _read_env_file_value

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

CONTENT = b"1,2\n"
FILE = RemoteFile(
    "data.csv",
    url="https://example.com/data.csv",
    sha256=hashlib.sha256(CONTENT).hexdigest(),
)


INFO = DatasetInfo(
    name="fake",
    license="CC0 1.0",
    targets=("y",),
    columns={"files": Column(pl.String), "y": Column(pl.Enum(["a", "b"]))},
)


class FakeDataset(BaseDataset):
    info = INFO
    files = (FILE,)

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        return pl.DataFrame({"files": [",".join(paths)], "y": ["b"]}, schema=self.info.schema)


class SchemaDataset(FakeDataset):
    info = DatasetInfo(
        name="fake",
        license="CC0 1.0",
        targets=("y",),
        columns={"x": Column(pl.Int64), "y": Column(pl.Int64)},
        num_rows=2,
    )

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:  # noqa: ARG002
        return pl.DataFrame({"x": [1], "y": [0]})


@pytest.fixture
def dataset(tmp_path: Path) -> FakeDataset:
    return FakeDataset(data_dir=tmp_path)


@pytest.fixture
def downloaded(dataset: FakeDataset) -> FakeDataset:
    dataset.path.mkdir()
    frame = pl.DataFrame({"files": [""], "y": ["a"]}, schema=INFO.schema)
    frame.write_parquet(dataset.cache_path)
    return dataset


@pytest.fixture
def download() -> Iterator[Any]:
    def write(url: str, path: Path, **kwargs: Any) -> None:  # noqa: ARG001
        path.write_bytes(CONTENT)

    with patch("xaidata.datasets.base.download_file", side_effect=write) as mock:
        yield mock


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
        patch("xaidata.datasets.base.is_dotenv_available", return_value=False),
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


#################################
#     Tests for BaseDataset     #
#################################


def test_base_dataset_check_info() -> None:
    assert FakeDataset.check_info() == "fake"


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"name": None}, r"Invalid\.info has no name"),
        ({"columns": {}}, r"'fake' declares no column"),
        ({"columns": {"y": Column()}}, r"column 'y' of 'fake' has no dtype"),
    ],
)
def test_base_dataset_check_info_invalid(changes: dict[str, Any], match: str) -> None:
    class Invalid(FakeDataset):
        info = replace(INFO, **changes)

    with pytest.raises(ValueError, match=match):
        Invalid.check_info()


def test_base_dataset_init_invalid_info(tmp_path: Path) -> None:
    class Invalid(FakeDataset):
        info = replace(INFO, name=None)

    with pytest.raises(ValueError, match=r"has no name"):
        Invalid(data_dir=tmp_path)


def test_base_dataset_path(tmp_path: Path) -> None:
    assert FakeDataset(data_dir=tmp_path).path == tmp_path / "fake"


def test_base_dataset_repr(dataset: FakeDataset) -> None:
    assert repr(dataset) == f"FakeDataset(path={dataset.path})"


def test_base_dataset_cache_path(dataset: FakeDataset) -> None:
    assert dataset.cache_path == dataset.path / "data-v1.parquet"


@pytest.mark.usefixtures("download")
def test_base_dataset_load_source_several_files(tmp_path: Path) -> None:
    class TwoFiles(FakeDataset):
        files = (FILE, RemoteFile("b.csv", url="https://example.com/b.csv", sha256="0" * 64))

    dataset = TwoFiles(data_dir=tmp_path)
    dataset.download()
    source = dataset.load().info.source
    assert source == "https://example.com/data.csv, https://example.com/b.csv"


def test_base_dataset_load_source_without_file(tmp_path: Path) -> None:
    class LibraryDataset(FakeDataset):
        files = ()

    dataset = LibraryDataset(data_dir=tmp_path)
    dataset.download()
    assert dataset.load().info.source is None


@pytest.mark.usefixtures("download")
def test_base_dataset_load_declared_source(tmp_path: Path) -> None:
    class LibraryDataset(FakeDataset):
        info = replace(INFO, source="a library")

    dataset = LibraryDataset(data_dir=tmp_path)
    dataset.download()
    assert dataset.load().info.source == "a library"


def test_base_dataset_is_downloaded_true(downloaded: FakeDataset) -> None:
    assert downloaded.is_downloaded()


def test_base_dataset_is_downloaded_false(dataset: FakeDataset) -> None:
    assert not dataset.is_downloaded()


def test_base_dataset_download(dataset: FakeDataset, download: Any) -> None:
    dataset.download()
    download.assert_called_once()
    assert download.call_args.args[0] == FILE.url
    assert download.call_args.args[1].name == "data.csv"
    assert download.call_args.args[1].parent.parent == dataset.path
    assert download.call_args.kwargs["sha256"] == FILE.sha256
    assert download.call_args.kwargs["console"].stderr


def test_base_dataset_download_without_progress(dataset: FakeDataset, download: Any) -> None:
    dataset.download(progress=False)
    assert download.call_args.kwargs["console"] is None


def test_base_dataset_fetch_without_progress(dataset: FakeDataset, download: Any) -> None:
    dataset.fetch(progress=False)
    assert download.call_args.kwargs["console"] is None


class LibraryDataset(FakeDataset):
    files = ()


@pytest.mark.parametrize(("progress", "expected"), [(True, True), (False, False)])
def test_base_dataset_download_spinner(tmp_path: Path, progress: bool, expected: bool) -> None:
    dataset = LibraryDataset(data_dir=tmp_path)
    with patch.object(dataset, "_show_spinner", wraps=dataset._show_spinner) as spinner:
        dataset.download(progress=progress)
    assert (spinner.call_args.args[0] is not None) == expected


def test_base_dataset_download_no_spinner_with_files(dataset: FakeDataset, download: Any) -> None:
    with patch.object(dataset, "_show_spinner") as spinner:
        dataset.download()
    spinner.assert_not_called()
    download.assert_called_once()


def test_base_dataset_show_spinner_interactive(dataset: FakeDataset) -> None:
    stream = StringIO()
    console = Console(file=stream, force_terminal=True, force_interactive=True, color_system=None)
    with dataset._show_spinner(console):
        pass
    assert "downloading fake" in stream.getvalue()


def test_base_dataset_show_spinner_not_interactive(dataset: FakeDataset) -> None:
    stream = StringIO()
    with dataset._show_spinner(Console(file=stream, force_interactive=False)):
        pass
    assert stream.getvalue() == ""


def test_base_dataset_show_spinner_without_console(
    dataset: FakeDataset, capsys: pytest.CaptureFixture[str]
) -> None:
    with dataset._show_spinner(None):
        pass
    assert capsys.readouterr() == ("", "")


def test_base_dataset_show_spinner_keeps_stdout(
    dataset: FakeDataset, capsys: pytest.CaptureFixture[str]
) -> None:
    console = Console(file=StringIO(), force_terminal=True, force_interactive=True)
    with dataset._show_spinner(console):
        print("out")  # noqa: T201
    assert capsys.readouterr().out == "out\n"


@pytest.mark.usefixtures("download")
def test_base_dataset_download_writes_the_frame(dataset: FakeDataset) -> None:
    dataset.download()
    assert pl.read_parquet(dataset.cache_path)["files"].to_list() == ["data.csv"]


@pytest.mark.usefixtures("download")
def test_base_dataset_download_keeps_only_the_parquet_file(dataset: FakeDataset) -> None:
    dataset.download()
    assert [path.name for path in dataset.path.iterdir()] == ["data-v1.parquet"]


def test_base_dataset_download_available(downloaded: FakeDataset, download: Any) -> None:
    downloaded.download()
    download.assert_not_called()


def test_base_dataset_download_force(downloaded: FakeDataset, download: Any) -> None:
    downloaded.download(force=True)
    download.assert_called_once()
    assert downloaded.load().frame["y"].to_list() == ["b"]


def test_base_dataset_download_error(dataset: FakeDataset) -> None:
    with (
        patch("xaidata.datasets.base.download_file", side_effect=OSError("offline")),
        pytest.raises(OSError, match=r"offline"),
    ):
        dataset.download()
    assert list(dataset.path.iterdir()) == []


@pytest.mark.usefixtures("download")
def test_base_dataset_load(dataset: FakeDataset) -> None:
    dataset.download()
    raw = dataset.load()
    assert raw.frame.to_dicts() == [{"files": "data.csv", "y": "b"}]
    assert raw.frame.schema["y"] == pl.Enum(["a", "b"])
    assert raw.info == replace(INFO, source=FILE.url)
    assert dataset.info.source is None


def test_base_dataset_load_not_downloaded(dataset: FakeDataset) -> None:
    with pytest.raises(RuntimeError, match=r"call download first"):
        dataset.load()


@pytest.mark.parametrize("content", [b"", b"PAR1junk"])
def test_base_dataset_load_unreadable(dataset: FakeDataset, content: bytes) -> None:
    dataset.path.mkdir(parents=True)
    dataset.cache_path.write_bytes(content)
    with pytest.raises(RuntimeError, match=r"Cannot read .*data-v1\.parquet: call download"):
        dataset.load()


def test_base_dataset_check_data_valid(tmp_path: Path) -> None:
    frame = pl.DataFrame({"x": [1, None], "y": [0, 1]})
    SchemaDataset(data_dir=tmp_path)._check_data(frame)
    assert frame.height == 2


@pytest.mark.parametrize(
    ("frame", "match"),
    [
        (pl.DataFrame({"x": [], "y": []}), r"'fake' has no row"),
        (pl.DataFrame({"x": [1], "y": [0]}), r"has 1 rows, expected 2"),
        (pl.DataFrame({"x": [1, 2], "y": [0, None]}), r"target 'y' of 'fake' has null"),
        (pl.DataFrame({"x": [1.0, 2.0], "y": [0, 1]}), r"'x' has the type Float64, expected"),
    ],
)
def test_base_dataset_check_data_invalid(tmp_path: Path, frame: pl.DataFrame, match: str) -> None:
    with pytest.raises(RuntimeError, match=match):
        SchemaDataset(data_dir=tmp_path)._check_data(frame)


@pytest.mark.parametrize(
    ("columns", "match"),
    [
        (["x"], r"missing: \['y'\], unexpected: \[\]"),
        (["x", "y", "z"], r"missing: \[\], unexpected: \['z'\]"),
        (["y", "x"], r"in another order"),
    ],
)
def test_base_dataset_check_schema_columns(tmp_path: Path, columns: list[str], match: str) -> None:
    frame = pl.DataFrame({name: [1] for name in columns})
    with pytest.raises(RuntimeError, match=match):
        SchemaDataset(data_dir=tmp_path)._check_schema(frame)


@pytest.mark.usefixtures("download")
def test_base_dataset_download_invalid_data(tmp_path: Path) -> None:
    dataset = SchemaDataset(data_dir=tmp_path)
    with pytest.raises(RuntimeError, match=r"has 1 rows, expected 2"):
        dataset.download()
    assert list(dataset.path.iterdir()) == []


def test_base_dataset_load_out_of_date(tmp_path: Path) -> None:
    dataset = SchemaDataset(data_dir=tmp_path)
    dataset.path.mkdir()
    pl.DataFrame({"y": [1]}).write_parquet(dataset.cache_path)
    with pytest.raises(RuntimeError, match=r"is out of date: call download\(force=True\)"):
        dataset.load()


@pytest.mark.parametrize(
    "frame",
    [
        pl.DataFrame({"x": [], "y": []}, schema={"x": pl.Int64, "y": pl.Int64}),
        pl.DataFrame({"x": [1], "y": [0]}),
        pl.DataFrame({"x": [1, 2], "y": [0, None]}),
    ],
)
def test_base_dataset_load_invalid_data(tmp_path: Path, frame: pl.DataFrame) -> None:
    dataset = SchemaDataset(data_dir=tmp_path)
    dataset.path.mkdir()
    frame.write_parquet(dataset.cache_path)
    with pytest.raises(RuntimeError, match=r"is out of date: call download\(force=True\)"):
        dataset.load()


def test_base_dataset_load_missing_target(dataset: FakeDataset) -> None:
    dataset.path.mkdir()
    pl.DataFrame({"x": [1]}).write_parquet(dataset.cache_path)
    with pytest.raises(RuntimeError, match=r"is out of date: call download\(force=True\)"):
        dataset.load()


def test_base_dataset_fetch(dataset: FakeDataset, download: Any) -> None:
    assert dataset.fetch().frame.height == 1
    download.assert_called_once()


def test_base_dataset_fetch_no_download(dataset: FakeDataset, download: Any) -> None:
    with pytest.raises(RuntimeError, match=r"call download first"):
        dataset.fetch(download=False)
    download.assert_not_called()
