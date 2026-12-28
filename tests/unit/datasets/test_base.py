from __future__ import annotations

import hashlib
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from unittest.mock import patch

import polars as pl
import pytest
from rich.console import Console

from xaidata.datasets import (
    BaseDataset,
    ColumnRole,
    ColumnType,
    Metadata,
    RawData,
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


class FakeDataset(BaseDataset):
    name = "fake"
    license = "CC0 1.0"
    target_names = ("y",)
    files = (FILE,)

    def _read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        return pl.DataFrame(
            {"files": [",".join(paths)], "y": ["b"]}, schema_overrides={"y": pl.Enum(["a", "b"])}
        )


@pytest.fixture
def dataset(tmp_path: Path) -> FakeDataset:
    return FakeDataset(data_dir=tmp_path)


@pytest.fixture
def downloaded(dataset: FakeDataset) -> FakeDataset:
    dataset.path.mkdir()
    dataset.path.joinpath("data.csv").write_bytes(CONTENT)
    pl.DataFrame({"y": [1]}).write_parquet(dataset.cache_path)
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


class SchemaDataset(FakeDataset):
    schema: ClassVar = {"x": pl.Int64, "y": pl.Int64}
    num_rows = 2


##########################################
#     Tests for _read_env_file_value     #
##########################################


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
        ("NAME= # comment", ""),
        ("NAME=", ""),
        ('NAME="/data', '"/data'),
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


def test_read_env_file_value_missing_file(tmp_path: Path) -> None:
    assert _read_env_file_value(tmp_path / ".env", "NAME") is None


def test_read_env_file_value_directory(tmp_path: Path) -> None:
    assert _read_env_file_value(tmp_path, "NAME") is None


#############################
#     Tests for RawData     #
#############################


def test_raw_data_incorrect_target() -> None:
    with pytest.raises(ValueError, match=r"target"):
        RawData(frame=pl.DataFrame({"x": [1]}), target_names=("y",), license="CC0 1.0")


@pytest.mark.parametrize("target_names", ["y", ["y"]])
def test_raw_data_target_names_not_a_tuple(target_names: Any) -> None:
    with pytest.raises(TypeError, match=r"target_names"):
        RawData(frame=pl.DataFrame({"y": [1]}), target_names=target_names, license="CC0 1.0")


def test_raw_data_repeated_target() -> None:
    with pytest.raises(ValueError, match=r"repeated names"):
        RawData(frame=pl.DataFrame({"y": [1]}), target_names=("y", "y"), license="CC0 1.0")


def make_raw(**kwargs: Any) -> RawData:
    defaults: dict[str, Any] = {
        "frame": pl.DataFrame({"x": [1.0, float("nan"), None], "y": [0, 1, 0]}),
        "target_names": ("y",),
        "license": "CC0 1.0",
    }
    return RawData(**(defaults | kwargs))


def test_raw_data_equal() -> None:
    assert make_raw() == make_raw()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frame": pl.DataFrame({"x": [1.0, 2.0, None], "y": [0, 1, 0]})},
        {"frame": pl.DataFrame({"x": [None, float("nan"), 1.0], "y": [0, 1, 0]})},
        {"frame": pl.DataFrame({"x": [1.0, float("nan"), None], "y": [0.0, 1.0, 0.0]})},
        {"target_names": ("x",)},
        {"license": "MIT"},
    ],
)
def test_raw_data_not_equal(kwargs: dict[str, Any]) -> None:
    assert make_raw() != make_raw(**kwargs)


def test_raw_data_not_equal_other_type() -> None:
    assert make_raw() != 1


def test_raw_data_repr_with_name() -> None:
    raw = make_raw(metadata=Metadata(name="toy"))
    assert repr(raw) == "RawData(name='toy', shape=(3, 2), target_names=('y',))"


def test_raw_data_unhashable() -> None:
    with pytest.raises(TypeError, match=r"unhashable"):
        hash(make_raw())


def test_raw_data_repr() -> None:
    assert repr(make_raw()) == "RawData(shape=(3, 2), target_names=('y',))"


def make_typed_raw() -> RawData:
    return RawData(
        frame=pl.DataFrame(
            {
                "id": ["a"],
                "color": ["red"],
                "size": [1],
                "age": [20],
                "code": [1],
                "other": [1],
                "y": [1],
            }
        ),
        target_names=("y",),
        license="CC0 1.0",
        metadata=Metadata(
            column_types={
                "color": "categorical",
                "size": "ordinal",
                "age": "numerical",
                "code": "mixed",
                "y": "categorical",
            },
            column_roles={"id": ("identifier",)},
            levels={"y": (0, 1)},
            positive_classes={"y": 1},
        ),
    )


def test_raw_data_column_types() -> None:
    assert make_typed_raw().column_types == {
        "color": "categorical",
        "size": "ordinal",
        "age": "numerical",
        "code": "mixed",
        "other": "unknown",
        "y": "categorical",
    }


def test_raw_data_column_types_typed_column_with_role() -> None:
    raw = make_raw(metadata=Metadata(column_types={"x": "numerical"}, column_roles={"x": ["date"]}))
    assert raw.column_types["x"] == ColumnType.NUMERICAL


@pytest.mark.parametrize("role", ["sensitive", "leakage"])
def test_raw_data_column_types_unknown_with_role(role: str) -> None:
    raw = make_raw(metadata=Metadata(column_roles={"x": (role,)}))
    assert raw.column_types["x"] == ColumnType.UNKNOWN


@pytest.mark.parametrize("role", ["identifier", "date", "text"])
def test_raw_data_column_types_no_type_for_role(role: str) -> None:
    raw = make_raw(metadata=Metadata(column_roles={"x": (role, "sensitive")}))
    assert "x" not in raw.column_types


def test_raw_data_column_roles() -> None:
    raw = make_raw(metadata=Metadata(column_roles={"y": ("leakage",), "x": ("date",)}))
    assert list(raw.column_roles.items()) == [("x", ("date",)), ("y", ("leakage",))]


def test_raw_data_column_roles_empty() -> None:
    assert make_raw(metadata=Metadata(column_roles={"x": ()})).column_roles == {}


@pytest.mark.parametrize(
    ("role", "expected"),
    [("sensitive", ("x", "y")), ("leakage", ("y",)), (ColumnRole.TEXT, ())],
)
def test_raw_data_columns_with_role(role: str, expected: tuple[str, ...]) -> None:
    roles = {"y": ("sensitive", "leakage"), "x": ("sensitive",)}
    assert make_raw(metadata=Metadata(column_roles=roles)).columns_with_role(role) == expected


def test_raw_data_columns_with_role_unknown() -> None:
    with pytest.raises(ValueError, match=r"'id' is not a valid ColumnRole"):
        make_raw().columns_with_role("id")


def test_raw_data_feature_types() -> None:
    assert list(make_typed_raw().feature_types) == ["color", "size", "age", "code", "other"]


def test_raw_data_target_types() -> None:
    assert make_typed_raw().target_types == {"y": "categorical"}


@pytest.mark.parametrize(
    ("attribute", "expected"),
    [
        ("categorical_features", ("color",)),
        ("ordinal_features", ("size",)),
        ("numerical_features", ("age",)),
        ("mixed_features", ("code",)),
        ("unknown_features", ("other",)),
    ],
)
def test_raw_data_features_by_type(attribute: str, expected: tuple[str, ...]) -> None:
    assert getattr(make_typed_raw(), attribute) == expected


def test_raw_data_features_of_type() -> None:
    assert make_typed_raw()._features_of_type(ColumnType.ORDINAL) == ("size",)


def test_raw_data_positive_classes() -> None:
    assert make_typed_raw().positive_classes == {"y": 1}


def test_raw_data_positive_classes_not_a_target() -> None:
    metadata = Metadata(levels={"x": (1, 2)}, positive_classes={"x": 1})
    assert make_raw(metadata=metadata).positive_classes == {}


def test_raw_data_missing_values() -> None:
    raw = make_raw(metadata=Metadata(missing_values={"x": [-9, -8]}))
    assert raw.missing_values == {"x": (-9, -8)}


def test_raw_data_missing_values_unknown_column() -> None:
    with pytest.raises(ValueError, match=r"column of the metadata"):
        make_raw(metadata=Metadata(missing_values={"z": (-9,)}))


def test_raw_data_tasks() -> None:
    assert make_typed_raw().tasks == {"y": "binary_classification"}


def test_raw_data_tasks_multiclass_enum() -> None:
    raw = RawData(
        frame=pl.DataFrame({"y": ["a"]}, schema={"y": pl.Enum(["a", "b", "c"])}),
        target_names=("y",),
        license="CC0 1.0",
        metadata=Metadata(column_types={"y": "categorical"}),
    )
    assert raw.tasks == {"y": "multiclass_classification"}


@pytest.mark.parametrize("column_type", ["unknown", "mixed", "categorical"])
def test_raw_data_tasks_cannot_be_told(column_type: str) -> None:
    raw = make_raw(metadata=Metadata(column_types={"y": column_type}))
    with pytest.raises(KeyError, match=r"y"):
        raw.tasks["y"]


def test_raw_data_metadata_unknown_column() -> None:
    with pytest.raises(ValueError, match=r"column of the metadata"):
        make_raw(metadata=Metadata(column_types={"z": "numerical"}))


def test_raw_data_categorical_target_with_one_level() -> None:
    with pytest.raises(ValueError, match=r"number of levels of 'y'"):
        RawData(
            frame=pl.DataFrame({"y": ["a"]}, schema={"y": pl.Enum(["a"])}),
            target_names=("y",),
            license="CC0 1.0",
            metadata=Metadata(column_types={"y": "categorical"}),
        )


@pytest.mark.parametrize("levels", [{}, {"y": (0, 1, 2)}])
def test_raw_data_positive_class_without_two_levels(levels: dict[str, tuple[int, ...]]) -> None:
    with pytest.raises(ValueError, match=r"not two levels"):
        make_raw(metadata=Metadata(levels=levels, positive_classes={"y": 1}))


def test_raw_data_positive_class_not_a_level() -> None:
    with pytest.raises(ValueError, match=r"positive class of 'y'"):
        make_raw(metadata=Metadata(levels={"y": (0, 1)}, positive_classes={"y": 2}))


def test_raw_data_not_equal_metadata() -> None:
    assert make_raw() != make_raw(metadata=Metadata(column_types={"x": "numerical"}))


#################################
#     Tests for BaseDataset     #
#################################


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
    source = dataset.load().metadata.source
    assert source == "https://example.com/data.csv, https://example.com/b.csv"


def test_base_dataset_load_source_without_file(tmp_path: Path) -> None:
    class LibraryDataset(FakeDataset):
        files = ()

    dataset = LibraryDataset(data_dir=tmp_path)
    dataset.download()
    assert dataset.load().metadata.source is None


@pytest.mark.usefixtures("download")
def test_base_dataset_load_declared_source(tmp_path: Path) -> None:
    class LibraryDataset(FakeDataset):
        source = "a library"

    dataset = LibraryDataset(data_dir=tmp_path)
    dataset.download()
    assert dataset.load().metadata.source == "a library"


def test_base_dataset_is_downloaded_true(downloaded: FakeDataset) -> None:
    assert downloaded.is_downloaded()


def test_base_dataset_is_downloaded_false(dataset: FakeDataset) -> None:
    assert not dataset.is_downloaded()


def test_base_dataset_is_valid_missing(dataset: FakeDataset) -> None:
    assert not dataset._is_valid(FILE)


def test_base_dataset_is_valid_corrupted(downloaded: FakeDataset) -> None:
    downloaded.path.joinpath("data.csv").write_bytes(b"corrupted")
    assert not downloaded._is_valid(FILE)


def test_base_dataset_download(dataset: FakeDataset, download: Any) -> None:
    dataset.download()
    download.assert_called_once_with(FILE.url, dataset.path / "data.csv", sha256=FILE.sha256)


@pytest.mark.usefixtures("download")
def test_base_dataset_download_writes_the_frame(dataset: FakeDataset) -> None:
    dataset.download()
    assert pl.read_parquet(dataset.cache_path)["files"].to_list() == ["data.csv"]


@pytest.mark.usefixtures("download")
def test_base_dataset_download_leaves_no_temporary_file(dataset: FakeDataset) -> None:
    dataset.download()
    assert sorted(path.name for path in dataset.path.iterdir()) == ["data-v1.parquet", "data.csv"]


def test_base_dataset_download_available(downloaded: FakeDataset, download: Any) -> None:
    downloaded.path.joinpath("data.csv").unlink()
    downloaded.download()
    download.assert_not_called()


def test_base_dataset_download_valid_file(downloaded: FakeDataset, download: Any) -> None:
    downloaded.cache_path.unlink()
    downloaded.download()
    download.assert_not_called()


def test_base_dataset_download_force(downloaded: FakeDataset, download: Any) -> None:
    downloaded.download(force=True)
    download.assert_called_once()
    assert downloaded.load().frame["y"].to_list() == ["b"]


def test_base_dataset_download_corrupted_file(downloaded: FakeDataset, download: Any) -> None:
    downloaded.cache_path.unlink()
    downloaded.path.joinpath("data.csv").write_bytes(b"corrupted")
    downloaded.download()
    download.assert_called_once()


def test_base_dataset_download_error(dataset: FakeDataset) -> None:
    with (
        patch("xaidata.datasets.base.download_file", side_effect=OSError("offline")),
        pytest.raises(OSError, match=r"offline"),
    ):
        dataset.download()
    assert not dataset.is_downloaded()


@pytest.mark.usefixtures("download")
def test_base_dataset_load(dataset: FakeDataset) -> None:
    dataset.download()
    raw = dataset.load()
    assert raw.frame.to_dicts() == [{"files": "data.csv", "y": "b"}]
    assert raw.frame.schema["y"] == pl.Enum(["a", "b"])
    assert raw.target_names == ("y",)
    assert raw.license == "CC0 1.0"
    assert raw.metadata == Metadata(name="fake", source=FILE.url, version=1)
    assert dataset.metadata == Metadata()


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


def test_base_dataset_check_data_missing_target(dataset: FakeDataset) -> None:
    with pytest.raises(ValueError, match=r"target"):
        dataset._check_data(pl.DataFrame({"x": [1]}))


def test_base_dataset_check_data_without_schema(dataset: FakeDataset) -> None:
    frame = pl.DataFrame({"z": ["a"], "y": [0]})
    dataset._check_data(frame)
    assert frame.columns == ["z", "y"]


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
    assert not dataset.is_downloaded()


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


def test_base_dataset_fetch_no_download_local_file(dataset: FakeDataset, download: Any) -> None:
    dataset.path.mkdir()
    dataset.path.joinpath("data.csv").write_bytes(CONTENT)
    assert dataset.fetch(download=False).frame["files"].to_list() == ["data.csv"]
    download.assert_not_called()


def test_base_dataset_fetch_no_download_corrupted_file(dataset: FakeDataset) -> None:
    dataset.path.mkdir()
    dataset.path.joinpath("data.csv").write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match=r"call download first"):
        dataset.fetch(download=False)
    assert not dataset.is_downloaded()


def test_base_dataset_fetch_no_download_without_file(tmp_path: Path) -> None:
    class LibraryDataset(FakeDataset):
        files = ()

    dataset = LibraryDataset(data_dir=tmp_path)
    with pytest.raises(RuntimeError, match=r"call download first"):
        dataset.fetch(download=False)
    assert not dataset.path.exists()


def test_base_dataset_write_cache(dataset: FakeDataset) -> None:
    dataset.path.mkdir()
    dataset._write_cache()
    assert pl.read_parquet(dataset.cache_path)["files"].to_list() == ["data.csv"]
    assert [path.name for path in dataset.path.iterdir()] == ["data-v1.parquet"]


def test_base_dataset_write_cache_invalid_data(tmp_path: Path) -> None:
    dataset = SchemaDataset(data_dir=tmp_path)
    dataset.path.mkdir()
    with pytest.raises(RuntimeError, match=r"has 1 rows, expected 2"):
        dataset._write_cache()
    assert not dataset.is_downloaded()


def test_raw_data_show_summary_console() -> None:
    stream = StringIO()
    raw = RawData(frame=pl.DataFrame({"age": [20]}), target_names=(), license="CC0 1.0")
    raw.show_summary(console=Console(file=stream, width=100))
    assert "1 rows, 1 columns" in stream.getvalue()


def test_raw_data_show_summary_default_console(capsys: pytest.CaptureFixture[str]) -> None:
    raw = RawData(frame=pl.DataFrame({"age": [20]}), target_names=(), license="CC0 1.0")
    raw.show_summary()
    assert "license: CC0 1.0" in capsys.readouterr().out
