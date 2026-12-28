from __future__ import annotations

import hashlib
from dataclasses import replace
from io import StringIO
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import polars as pl
import pytest
from rich.console import Console

from xaidata.core import BaseDataset, Column, DatasetInfo, RemoteFile

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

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

    with patch("xaidata.core.base.download_file", side_effect=write) as mock:
        yield mock


################################
#     Tests for RemoteFile     #
################################


@pytest.mark.parametrize("filename", ["data.csv", "a b.tgz", ".env"])
def test_remote_file_filename(filename: str) -> None:
    assert RemoteFile(filename, url="https://example.com", sha256="0" * 64).filename == filename


@pytest.mark.parametrize(
    "filename", ["", ".", "..", "../../out.csv", "a/b.csv", "/abs.csv", "data.csv/"]
)
def test_remote_file_filename_invalid(filename: str) -> None:
    with pytest.raises(ValueError, match=r"Invalid filename"):
        RemoteFile(filename, url="https://example.com", sha256="0" * 64)


def test_remote_file_sha256_lower_case() -> None:
    assert RemoteFile("a", url="https://example.com", sha256="AB" * 32).sha256 == "ab" * 32


@pytest.mark.parametrize("sha256", ["", "0" * 63, "0" * 65, "g" * 64, "0" * 64 + "\n"])
def test_remote_file_sha256_invalid(sha256: str) -> None:
    with pytest.raises(ValueError, match=r"Invalid sha256 of 'data.csv'"):
        RemoteFile("data.csv", url="https://example.com", sha256=sha256)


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


def test_base_dataset_check_info_without_info() -> None:
    class Invalid(BaseDataset):
        def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
            raise NotImplementedError

    with pytest.raises(ValueError, match=r"Invalid has no info"):
        Invalid.check_info()


def test_base_dataset_check_info_repeated_filename() -> None:
    class Invalid(FakeDataset):
        files = (FILE, RemoteFile("data.csv", url="https://example.com/b.csv", sha256="0" * 64))

    with pytest.raises(ValueError, match=r"files of 'fake' have the same name"):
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
        patch("xaidata.core.base.download_file", side_effect=OSError("offline")),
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
