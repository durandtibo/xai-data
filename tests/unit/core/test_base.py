from __future__ import annotations

import hashlib
import logging
import os
import traceback
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import polars as pl
import pytest
from coola.equality import objects_are_equal

from xaidata.core import (
    BaseDataset,
    CheckReport,
    CheckResult,
    Column,
    DatasetInfo,
    RemoteFile,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

CONTENT = b"1,2\n"
HIDDEN = "s3cret-value"
FILE = RemoteFile(
    "data.csv",
    url="https://example.com/data.csv",
    sha256=hashlib.sha256(CONTENT).hexdigest(),
)


INFO = DatasetInfo(
    name="fake",
    license="CC0 1.0",
    targets=("y",),
    columns={
        "files": Column(pl.String, "mixed"),
        "y": Column(pl.Enum(["a", "b"]), "categorical", positive_class="b"),
    },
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
        columns={"x": Column(pl.Int64, "numerical"), "y": Column(pl.Int64, "numerical")},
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


@pytest.mark.parametrize("name", ["filename", "url", "sha256"])
@pytest.mark.parametrize("value", [None, 1, b"a"])
def test_remote_file_not_a_str(name: str, value: Any) -> None:
    kwargs: dict[str, Any] = {"filename": "a", "url": "https://example.com", "sha256": "0" * 64}
    kwargs[name] = value
    with pytest.raises(TypeError, match=rf"{name} must be an instance of str"):
        RemoteFile(**kwargs)


def test_remote_file_empty_url() -> None:
    with pytest.raises(ValueError, match=r"url must not be empty"):
        RemoteFile("a", url="", sha256="0" * 64)


def test_remote_file_url_is_not_parsed() -> None:
    assert RemoteFile("a", url="data.csv", sha256="0" * 64).url == "data.csv"


def test_remote_file_frozen() -> None:
    with pytest.raises(FrozenInstanceError, match=r"url"):
        FILE.url = "https://example.com/other.csv"  # ty: ignore[invalid-assignment]


#################################
#     Tests for BaseDataset     #
#################################


def test_base_dataset_validate_info() -> None:
    assert FakeDataset.validate_info() == "fake"


def test_base_dataset_validate_info_without_info() -> None:
    class Invalid(BaseDataset):
        def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
            raise NotImplementedError

    with pytest.raises(ValueError, match=r"Invalid has no info"):
        Invalid.validate_info()


def test_base_dataset_validate_info_without_files() -> None:
    class Invalid(BaseDataset):
        info = INFO

        def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
            raise NotImplementedError

    with pytest.raises(ValueError, match=r"'fake' has no file"):
        Invalid.validate_info()


def test_base_dataset_validate_info_empty_files() -> None:
    class Invalid(FakeDataset):
        files = ()

    with pytest.raises(ValueError, match=r"'fake' has no file"):
        Invalid.validate_info()


def test_base_dataset_validate_info_repeated_filename() -> None:
    class Invalid(FakeDataset):
        files = (FILE, RemoteFile("data.csv", url="https://example.com/b.csv", sha256="0" * 64))

    with pytest.raises(ValueError, match=r"files of 'fake' have the same name"):
        Invalid.validate_info()


def test_base_dataset_validate_info_info_not_a_dataset_info() -> None:
    invalid = type("Invalid", (FakeDataset,), {"info": {"name": "fake"}})
    with pytest.raises(TypeError, match=r"info of Invalid must be an instance of .*DatasetInfo"):
        invalid.validate_info()


@pytest.mark.parametrize("files", [FILE, [FILE], "a", None])
def test_base_dataset_validate_info_files_not_a_tuple(files: Any) -> None:
    invalid = type("Invalid", (FakeDataset,), {"files": files})
    with pytest.raises(TypeError, match=r"files of 'fake' must be an instance of tuple"):
        invalid.validate_info()


@pytest.mark.parametrize("files", [("a",), (FILE, None)])
def test_base_dataset_validate_info_file_not_a_remote_file(files: tuple[Any, ...]) -> None:
    invalid = type("Invalid", (FakeDataset,), {"files": files})
    with pytest.raises(TypeError, match=r"a file of 'fake' must be an instance of .*RemoteFile"):
        invalid.validate_info()


@pytest.mark.parametrize("result", [None, pl.LazyFrame({"x": [1]}), {"x": [1]}])
def test_base_dataset_download_read_not_a_frame(tmp_path: Path, result: Any) -> None:
    invalid = type("Invalid", (FakeDataset,), {"read": lambda _self, _paths: result})
    dataset = invalid(data_dir=tmp_path)
    with (
        patch("xaidata.core.base.download_file"),
        pytest.raises(TypeError, match=r"frame returned by read of 'fake' must be an instance of"),
    ):
        dataset.download()
    assert not dataset.is_downloaded()


def test_base_dataset_init_invalid_info(tmp_path: Path) -> None:
    class Invalid(FakeDataset):
        files = ()

    with pytest.raises(ValueError, match=r"'fake' has no file"):
        Invalid(data_dir=tmp_path)


def test_base_dataset_path(tmp_path: Path) -> None:
    assert FakeDataset(data_dir=tmp_path).path == tmp_path / "fake"


def test_base_dataset_repr(dataset: FakeDataset) -> None:
    assert repr(dataset) == f"FakeDataset(path={dataset.path})"


def test_base_dataset_cache_path(dataset: FakeDataset) -> None:
    assert dataset.cache_path == dataset.path / "data-v1-c9744479.parquet"


def test_base_dataset_cache_path_new_digest(tmp_path: Path) -> None:
    class NewSource(FakeDataset):
        files = (RemoteFile("data.csv", url=FILE.url, sha256="0" * 64),)

    assert NewSource(data_dir=tmp_path).cache_path.name == "data-v1-60e05bd1.parquet"


def test_base_dataset_cache_path_new_version(tmp_path: Path) -> None:
    class NewVersion(FakeDataset):
        info = replace(INFO, version=2)

    assert NewVersion(data_dir=tmp_path).cache_path.name == "data-v2-c9744479.parquet"


def test_base_dataset_cache_path_several_files(tmp_path: Path) -> None:
    class TwoFiles(FakeDataset):
        files = (FILE, RemoteFile("b.csv", url="https://example.com/b.csv", sha256="0" * 64))

    # The first 8 characters of the digest of the two digests, in the order of the files.
    assert TwoFiles(data_dir=tmp_path).cache_path.name == "data-v1-dff67961.parquet"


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


@pytest.mark.usefixtures("download")
def test_base_dataset_download_writes_the_frame(dataset: FakeDataset) -> None:
    dataset.download()
    assert pl.read_parquet(dataset.cache_path)["files"].to_list() == ["data.csv"]


@pytest.mark.usefixtures("download")
def test_base_dataset_download_sorts_the_columns(tmp_path: Path) -> None:
    class UnsortedDataset(FakeDataset):
        def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
            return super().read(paths).select("y", "files")

    dataset = UnsortedDataset(data_dir=tmp_path)
    dataset.download()
    assert pl.read_parquet(dataset.cache_path).columns == ["files", "y"]


@pytest.mark.usefixtures("download")
def test_base_dataset_download_keeps_only_the_parquet_file(dataset: FakeDataset) -> None:
    dataset.download()
    assert [path.name for path in dataset.path.iterdir()] == ["data-v1-c9744479.parquet"]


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
    assert raw.info == INFO


@pytest.mark.usefixtures("download")
def test_base_dataset_load_declared_source(tmp_path: Path) -> None:
    class SourceDataset(FakeDataset):
        info = replace(INFO, source="https://example.com")

    dataset = SourceDataset(data_dir=tmp_path)
    dataset.download()
    assert dataset.load().info.source == "https://example.com"


def test_base_dataset_load_not_downloaded(dataset: FakeDataset) -> None:
    with pytest.raises(RuntimeError, match=r"call download first"):
        dataset.load()


@pytest.mark.parametrize("content", [b"", b"PAR1junk"])
def test_base_dataset_load_unreadable(dataset: FakeDataset, content: bytes) -> None:
    dataset.path.mkdir(parents=True)
    dataset.cache_path.write_bytes(content)
    with pytest.raises(
        RuntimeError,
        match=r"readable file: cannot read data-v1-c9744479\.parquet: .*: build it again with force=True",
    ):
        dataset.load()


@pytest.mark.parametrize(
    "error",
    [PermissionError("denied"), pl.exceptions.PanicException("panicked")],
    ids=["permission", "panic"],
)
def test_base_dataset_load_read_error(downloaded: FakeDataset, error: BaseException) -> None:
    with (
        patch("xaidata.core.base.pl.read_parquet", side_effect=error),
        pytest.raises(
            RuntimeError,
            match=rf"parquet: {type(error).__name__}.*: build it again with force=True",
        ),
    ):
        downloaded.load()


@pytest.mark.usefixtures("download")
def test_base_dataset_download_invalid_data(tmp_path: Path) -> None:
    dataset = SchemaDataset(data_dir=tmp_path)
    with pytest.raises(RuntimeError, match=r"\(rows: 1, expected 2\)"):
        dataset.download()
    assert list(dataset.path.iterdir()) == []


def test_base_dataset_load_stale_file(tmp_path: Path) -> None:
    dataset = SchemaDataset(data_dir=tmp_path)
    dataset.path.mkdir()
    pl.DataFrame({"y": [1]}).write_parquet(dataset.cache_path)
    with pytest.raises(
        RuntimeError, match=r"does not pass the checks .*: build it again with force=True"
    ):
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
    with pytest.raises(
        RuntimeError, match=r"does not pass the checks .*: build it again with force=True"
    ):
        dataset.load()


def test_base_dataset_load_missing_target(dataset: FakeDataset) -> None:
    dataset.path.mkdir()
    pl.DataFrame({"x": [1]}).write_parquet(dataset.cache_path)
    with pytest.raises(
        RuntimeError, match=r"does not pass the checks .*: build it again with force=True"
    ):
        dataset.load()


def test_base_dataset_load_names_every_failed_check(tmp_path: Path) -> None:
    dataset = SchemaDataset(data_dir=tmp_path)
    dataset.path.mkdir()
    pl.DataFrame({"x": [1], "y": [None]}, schema={"x": pl.Int64, "y": pl.Int64}).write_parquet(
        dataset.cache_path
    )
    with pytest.raises(
        RuntimeError, match=r"\(rows: 1, expected 2; targets: y: 1 null values\): build"
    ):
        dataset.load()


def test_base_dataset_fetch(dataset: FakeDataset, download: Any) -> None:
    assert dataset.fetch().frame.height == 1
    download.assert_called_once()


def test_base_dataset_fetch_no_download(dataset: FakeDataset, download: Any) -> None:
    with pytest.raises(RuntimeError, match=r"call download first"):
        dataset.fetch(download=False)
    download.assert_not_called()


def test_base_dataset_fetch_force(downloaded: FakeDataset, download: Any) -> None:
    raw = downloaded.fetch(force=True)
    download.assert_called_once()
    assert raw.frame["y"].to_list() == ["b"]


def test_base_dataset_fetch_force_damaged_file(dataset: FakeDataset, download: Any) -> None:
    dataset.path.mkdir()
    dataset.cache_path.write_bytes(b"PAR1junk")
    assert dataset.fetch(force=True).frame.height == 1
    download.assert_called_once()


def test_base_dataset_fetch_damaged_file_is_not_built_again(
    dataset: FakeDataset, download: Any
) -> None:
    dataset.path.mkdir()
    dataset.cache_path.write_bytes(b"PAR1junk")
    with pytest.raises(RuntimeError, match=r"build it again with force=True"):
        dataset.fetch()
    download.assert_not_called()


def test_base_dataset_fetch_force_without_download(downloaded: FakeDataset, download: Any) -> None:
    with pytest.raises(ValueError, match=r"cannot be used with download=False"):
        downloaded.fetch(download=False, force=True)
    download.assert_not_called()


@pytest.mark.parametrize("value", ["no", 1, None])
def test_base_dataset_download_force_not_a_bool(
    downloaded: FakeDataset, download: Any, value: Any
) -> None:
    with pytest.raises(TypeError, match=r"force must be an instance of bool"):
        downloaded.download(force=value)
    download.assert_not_called()


@pytest.mark.parametrize("value", ["no", 1, None])
def test_base_dataset_fetch_download_not_a_bool(
    dataset: FakeDataset, download: Any, value: Any
) -> None:
    with pytest.raises(TypeError, match=r"download must be an instance of bool"):
        dataset.fetch(download=value)
    download.assert_not_called()


@pytest.mark.parametrize("value", ["no", 1, None])
def test_base_dataset_fetch_force_not_a_bool(
    downloaded: FakeDataset, download: Any, value: Any
) -> None:
    with pytest.raises(TypeError, match=r"force must be an instance of bool"):
        downloaded.fetch(force=value)
    download.assert_not_called()


def test_base_dataset_download_read_error_shows_no_value(
    dataset: FakeDataset,
    download: Any,  # noqa: ARG001
) -> None:
    error = pl.exceptions.InvalidOperationError(f"conversion failed for {HIDDEN}")
    with (
        patch.object(FakeDataset, "read", side_effect=error),
        pytest.raises(RuntimeError, match=r"'fake': InvalidOperationError\.") as info,
    ):
        dataset.download()
    assert HIDDEN not in "".join(traceback.format_exception(info.value))


@pytest.mark.usefixtures("download")
def test_base_dataset_download_read_error_writes_nothing(dataset: FakeDataset) -> None:
    error = pl.exceptions.ComputeError("could not parse")
    with (
        patch.object(FakeDataset, "read", side_effect=error),
        pytest.raises(RuntimeError, match=r"Cannot read the files of 'fake'"),
    ):
        dataset.download()
    assert list(dataset.path.iterdir()) == []


@pytest.mark.usefixtures("download")
def test_base_dataset_download_read_other_error(dataset: FakeDataset) -> None:
    with (
        patch.object(FakeDataset, "read", side_effect=KeyError("missing")),
        pytest.raises(KeyError, match=r"missing"),
    ):
        dataset.download()


@pytest.mark.usefixtures("download")
def test_base_dataset_download_force_read_error_keeps_the_file(downloaded: FakeDataset) -> None:
    content = downloaded.cache_path.read_bytes()
    with (
        patch.object(FakeDataset, "read", side_effect=KeyError("missing")),
        pytest.raises(KeyError, match=r"missing"),
    ):
        downloaded.download(force=True)
    assert downloaded.cache_path.read_bytes() == content


@pytest.mark.usefixtures("download")
def test_base_dataset_download_force_write_error_keeps_the_file(downloaded: FakeDataset) -> None:
    content = downloaded.cache_path.read_bytes()
    with (
        patch.object(pl.DataFrame, "write_parquet", side_effect=OSError("disk full")),
        pytest.raises(OSError, match=r"disk full"),
    ):
        downloaded.download(force=True)
    assert downloaded.cache_path.read_bytes() == content
    assert list(downloaded.path.iterdir()) == [downloaded.cache_path]


def test_base_dataset_download_creates_the_missing_parents(tmp_path: Path, download: Any) -> None:
    dataset = FakeDataset(data_dir=tmp_path / "a" / "b")
    dataset.download()
    download.assert_called_once()
    assert dataset.is_downloaded()


def test_base_dataset_download_logs_the_number_of_checks(
    dataset: FakeDataset, download: Any, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="xaidata.core.base")
    dataset.download()
    download.assert_called_once()
    assert "Dataset 'fake' passed 4 checks" in caplog.messages


def test_base_dataset_download_url_without_scheme(tmp_path: Path) -> None:
    class Invalid(FakeDataset):
        files = (RemoteFile("data.csv", url="data.csv", sha256="0" * 64),)

    dataset = Invalid(data_dir=tmp_path)
    with pytest.raises(ValueError, match=r"unknown url type"):
        dataset.download()
    assert list(dataset.path.iterdir()) == []


#######################################
#     Tests for BaseDataset.check     #
#######################################


@pytest.mark.usefixtures("download")
def test_base_dataset_check_passed(dataset: FakeDataset) -> None:
    dataset.download()
    assert dataset.check() == CheckReport(
        "fake",
        (
            CheckResult("readable file", passed=True),
            CheckResult("rows", passed=True, detail="1"),
            CheckResult("columns", passed=True),
            CheckResult("targets", passed=True),
            CheckResult("levels", passed=True),
        ),
    )


def test_base_dataset_check_not_downloaded(dataset: FakeDataset) -> None:
    with pytest.raises(RuntimeError, match=r"'fake' is not in .*: call download first"):
        dataset.check()
    assert not dataset.path.exists()


@pytest.mark.parametrize("content", [b"", b"PAR1junk"])
def test_base_dataset_check_damaged_file(dataset: FakeDataset, content: bytes) -> None:
    dataset.path.mkdir()
    dataset.cache_path.write_bytes(content)
    report = dataset.check()
    assert report.dataset == "fake"
    assert [(result.name, result.passed) for result in report.results] == [("readable file", False)]


def test_base_dataset_check_os_error(downloaded: FakeDataset) -> None:
    with patch("xaidata.core.base.pl.read_parquet", side_effect=PermissionError("denied")):
        report = downloaded.check()
    assert report.results == (
        CheckResult(
            "readable file",
            passed=False,
            detail="cannot read data-v1-c9744479.parquet: PermissionError",
        ),
    )


def test_base_dataset_check_panic(downloaded: FakeDataset) -> None:
    error = pl.exceptions.PanicException("panicked")
    with patch("xaidata.core.base.pl.read_parquet", side_effect=error):
        report = downloaded.check()
    assert report.results == (
        CheckResult(
            "readable file",
            passed=False,
            detail="cannot read data-v1-c9744479.parquet: PanicException",
        ),
    )


def test_base_dataset_check_stale_file(tmp_path: Path) -> None:
    dataset = SchemaDataset(data_dir=tmp_path)
    dataset.path.mkdir()
    pl.DataFrame({"y": [1]}).write_parquet(dataset.cache_path)
    report = dataset.check()
    assert report.results[0] == CheckResult("readable file", passed=True)
    assert not report.passed


def test_base_dataset_check_does_not_change_the_file(downloaded: FakeDataset) -> None:
    content = downloaded.cache_path.read_bytes()
    downloaded.check()
    assert downloaded.cache_path.read_bytes() == content


def test_base_dataset_check_does_not_download(downloaded: FakeDataset, download: Any) -> None:
    downloaded.check()
    download.assert_not_called()


#############################################
#     Tests for BaseDataset._read_cache     #
#############################################


def test_base_dataset_read_cache(downloaded: FakeDataset) -> None:
    report, frame = downloaded._read_cache()
    assert report == downloaded.check()
    assert objects_are_equal(frame, pl.DataFrame({"files": [""], "y": ["a"]}, schema=INFO.schema))


def test_base_dataset_read_cache_unreadable(dataset: FakeDataset) -> None:
    dataset.path.mkdir()
    dataset.cache_path.write_bytes(b"PAR1junk")
    report, frame = dataset._read_cache()
    assert not report.passed
    assert frame is None


def test_base_dataset_read_cache_stale_file(tmp_path: Path) -> None:
    dataset = SchemaDataset(data_dir=tmp_path)
    dataset.path.mkdir()
    pl.DataFrame({"y": [1]}).write_parquet(dataset.cache_path)
    report, frame = dataset._read_cache()
    assert not report.passed
    assert objects_are_equal(frame, pl.DataFrame({"y": [1]}))


def test_base_dataset_read_cache_not_downloaded(dataset: FakeDataset) -> None:
    with pytest.raises(RuntimeError, match=r"call download first"):
        dataset._read_cache()


@pytest.mark.usefixtures("download")
def test_base_dataset_download_logs(dataset: FakeDataset, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="xaidata")
    with patch("xaidata.core.base.time.perf_counter", side_effect=[1.0, 3.5]):
        dataset.download()
    assert caplog.messages == [
        f"Building dataset 'fake' from 1 downloaded file(s): {dataset.cache_path}",
        "Reading the files of dataset 'fake'",
        "Checking the data of dataset 'fake': 1 rows, 2 columns",
        (
            f"Saved dataset 'fake' to {dataset.cache_path} "
            f"({dataset.cache_path.stat().st_size:,} bytes) in 2.5 s and deleted the downloaded files"
        ),
    ]


def test_base_dataset_download_logs_available(
    downloaded: FakeDataset, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="xaidata")
    downloaded.download()
    assert caplog.messages == [
        f"Dataset 'fake' is already in the cache, nothing to download: {downloaded.cache_path}"
    ]


def test_base_dataset_load_logs(downloaded: FakeDataset, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="xaidata")
    downloaded.load()
    assert caplog.messages == [
        f"Loading dataset 'fake' from {downloaded.cache_path}",
        "Loaded dataset 'fake': 1 rows, 2 columns",
    ]


###################################
#     Tests for download_time     #
###################################


def test_download_time_is_the_modification_time(downloaded: FakeDataset) -> None:
    # 2026-01-02 03:04:05 UTC.
    os.utime(downloaded.cache_path, (1767323045, 1767323045))
    assert downloaded.download_time() == datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def test_download_time_is_in_utc(downloaded: FakeDataset) -> None:
    time_ = downloaded.download_time()
    assert time_ is not None
    assert time_.tzinfo == UTC


def test_download_time_not_downloaded(dataset: FakeDataset) -> None:
    assert dataset.download_time() is None


@pytest.mark.usefixtures("download")
def test_download_again_keeps_the_time(dataset: FakeDataset) -> None:
    dataset.download()
    os.utime(dataset.cache_path, (1767323045, 1767323045))
    dataset.download()
    assert dataset.download_time() == datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


@pytest.mark.usefixtures("download")
def test_download_force_replaces_the_time(dataset: FakeDataset) -> None:
    dataset.download()
    os.utime(dataset.cache_path, (1767323045, 1767323045))
    dataset.download(force=True)
    time_ = dataset.download_time()
    assert time_ is not None
    assert time_ > datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def test_download_failure_records_no_time(dataset: FakeDataset) -> None:
    with (
        patch("xaidata.core.base.download_file", side_effect=OSError("offline")),
        pytest.raises(OSError, match=r"offline"),
    ):
        dataset.download()
    assert dataset.download_time() is None
