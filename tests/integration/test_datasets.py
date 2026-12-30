r"""Test the datasets without patching, from local ``file://`` URLs."""

from __future__ import annotations

import hashlib
import inspect
import os
import pickle
import traceback
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import polars as pl
import pytest

from xaidata.core import (
    BaseDataset,
    Column,
    ColumnRole,
    DatasetInfo,
    RawData,
    RemoteFile,
    replace_missing_values,
)
from xaidata.datasets import get_dataset_class, get_dataset_info, list_datasets

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

CONTENT = b"x,y\n1,0\n"

# A Parquet file of one row with one changed byte, which makes ``polars`` panic. If a release of
# ``polars`` stops panicking on it, replace it or remove the tests that use it.
PANIC_PARQUET = bytes.fromhex(
    "504152311504151015104c15021500000001000000000000001500151015102c1516151015061506000002000000"
    "02010003150419350006101918017815001602165c165c26322608001504151015104c1502150000000000000000"
    "0000001500151015102c150215101506150600000200000002010003150419350006101918017915001602165c16"
    "5c26be0126940100191c1632153216000000191c16be011532160000001502193c4804726f6f7415040015042502"
    "1801780015042502180179001602191c192c268e011c150419350006101918017815001602165c165c2632260800"
    "16a402151400269a021c150419350006101918017915001602165c165c26be012694010016b80215160016b80116"
    "02260816b801140000191c180c4152524f573a736368656d6118e8012f2f2f2f2f36594141414145414141413876"
    "2f2f2f78514141414145414145414141414b414173414341414b414151412b502f2f2f7777414141414941416741"
    "4141414541414941414141304141414142414141414d442f2f2f3867414141414541414141416741414141424167"
    "414141414141414c6a2f2f2f3941414141414151414141414541414142354141414137502f2f2f7a674141414167"
    "414141414741414141414543414141514142494142414151414245414341414141417741414141414150542f2f2f"
    "39414141414141514141414167414351414541416741415141414148674100184e506f6c6172732028707974686f"
    "6e292076657273696f6e20322e322e3020286275696c642030386232383134636536333836633065666530666561"
    "35313239313233353366343261386237623629192c1c00001c000000cb01000050415231"
)

NOTICE = (
    "The license and the other information given here may be inaccurate or out of date: "
    "check the original source, and that its terms allow your use case."
)
DATASET_CLASSES = [get_dataset_class(name) for name in list_datasets()]


def get_docstring(obj: object) -> str:
    # The line breaks depend on the indentation of the docstring.
    return " ".join((obj.__doc__ or "").split())


def make_dataset(
    tmp_path: Path,
    sha256: str,
    *,
    y_dtype: type[pl.DataType] = pl.Int64,
    codes: tuple[int, ...] = (),
    content: bytes = CONTENT,
) -> BaseDataset:
    source = tmp_path / "source.csv"
    source.write_bytes(content)

    class LocalDataset(BaseDataset):
        info = DatasetInfo(
            name="local",
            license="CC0 1.0",
            targets=("y",),
            columns={
                "x": Column(pl.Int64, "numerical", missing_codes=codes),
                "y": Column(y_dtype, "numerical"),
            },
        )
        files = (RemoteFile("data.csv", url=source.as_uri(), sha256=sha256),)

        def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
            return pl.read_csv(paths["data.csv"])

    return LocalDataset(data_dir=tmp_path / "data")


def make_checked_dataset(tmp_path: Path, content: bytes) -> BaseDataset:
    source = tmp_path / "source.csv"
    source.write_bytes(content)

    class CheckedDataset(BaseDataset):
        info = DatasetInfo(
            name="local",
            license="CC0 1.0",
            targets=("y",),
            columns={
                "x": Column(pl.Int64, "numerical"),
                "y": Column(pl.Float64, "categorical", levels=(0.0, 1.0), positive_class=1.0),
            },
        )
        files = (
            RemoteFile("data.csv", url=source.as_uri(), sha256=hashlib.sha256(content).hexdigest()),
        )

        def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
            return pl.read_csv(paths["data.csv"], schema=self.info.schema)

    return CheckedDataset(data_dir=tmp_path / "data")


##############################
#     Tests for datasets     #
##############################


def test_fetch_downloads_and_loads(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    raw = dataset.fetch()
    assert raw.frame.to_dicts() == [{"x": 1, "y": 0}]
    assert dataset.fetch(download=False) == raw
    assert raw.info.name == "local"
    assert raw.info.source is None


def test_fetch_incorrect_digest(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, "0" * 64)
    with pytest.raises(RuntimeError, match=r"invalid hash value"):
        dataset.fetch()
    assert list(dataset.path.iterdir()) == []


def test_fetch_new_source_file(tmp_path: Path) -> None:
    make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest()).fetch()
    content = b"x,y\n2,1\n"
    digest = hashlib.sha256(content).hexdigest()
    raw = make_dataset(tmp_path, digest, content=content).fetch()
    assert raw.frame.to_dicts() == [{"x": 2, "y": 1}]


@pytest.mark.parametrize(
    ("content", "match"),
    [
        (b"x,y\n1,2\n", r"levels: y: 1 values outside the levels"),
        (b"x,y\n1,NaN\n", r"targets: y: 1 NaN values"),
    ],
)
def test_download_and_load_refuse_the_same_values(
    tmp_path: Path, content: bytes, match: str
) -> None:
    dataset = make_checked_dataset(tmp_path, content)
    with pytest.raises(RuntimeError, match=match):
        dataset.download()
    assert not dataset.is_downloaded()


@pytest.mark.parametrize("value", [2.0, float("nan")])
def test_load_refuses_invalid_values(tmp_path: Path, value: float) -> None:
    dataset = make_checked_dataset(tmp_path, CONTENT)
    dataset.path.mkdir(parents=True)
    pl.DataFrame({"x": [1], "y": [value]}).write_parquet(dataset.cache_path)
    with pytest.raises(RuntimeError, match=r"does not pass the checks"):
        dataset.load()


def test_download_keeps_only_the_parquet_file(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    dataset.download()
    assert [path.name for path in dataset.path.iterdir()] == ["data-v1-31b1ab2d.parquet"]


def test_fetch_no_download_does_not_rebuild(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    dataset.download()
    dataset.cache_path.unlink()
    with pytest.raises(RuntimeError, match=r"call download first"):
        dataset.fetch(download=False)


def test_replace_missing_values_of_a_loaded_dataset(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest(), codes=(1,))
    assert replace_missing_values(dataset.fetch())["x"].to_list() == [None]


def test_fetch_unexpected_data(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest(), y_dtype=pl.String)
    with pytest.raises(RuntimeError, match=r"columns: y: Int64, expected String"):
        dataset.fetch()
    assert not dataset.is_downloaded()


def test_download_read_error_shows_no_value(tmp_path: Path) -> None:
    content = b"x,y\ns3cret-value,0\n"
    dataset = make_checked_dataset(tmp_path, content)
    with pytest.raises(RuntimeError, match=r"'local': ComputeError\.") as error:
        dataset.download()
    assert "s3cret" not in "".join(traceback.format_exception(error.value))


def make_empty_raw(cls: type[BaseDataset]) -> RawData:
    return RawData(pl.DataFrame(schema=cls.info.schema), cls.info)


def test_download_refuses_a_lazy_frame(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())

    def read(_self: BaseDataset, paths: Mapping[str, Path]) -> pl.LazyFrame:
        return pl.scan_csv(paths["data.csv"])

    lazy_class = type("LazyDataset", (type(dataset),), {"read": read})
    with pytest.raises(TypeError, match=r"frame returned by read of 'local' must be an instance"):
        lazy_class(data_dir=tmp_path / "data").download()
    assert not dataset.is_downloaded()


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_class_info_is_valid(cls: type[BaseDataset]) -> None:
    assert cls.validate_info() == cls.info.name


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_class_declares_the_number_of_rows(cls: type[BaseDataset]) -> None:
    assert cls.info.num_rows


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_class_declares_a_source(cls: type[BaseDataset]) -> None:
    assert cls.info.source is not None
    assert cls.info.source.startswith(("http://", "https://"))


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_class_info_can_be_pickled(cls: type[BaseDataset]) -> None:
    assert pickle.loads(pickle.dumps(cls.info)) == cls.info  # noqa: S301


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_class_info_is_hashable(cls: type[BaseDataset]) -> None:
    assert hash(cls.info) == hash(pickle.loads(pickle.dumps(cls.info)))  # noqa: S301


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_class_default_features_do_not_leak(cls: type[BaseDataset]) -> None:
    names = make_empty_raw(cls).feature_names()
    assert all(ColumnRole.LEAKAGE not in cls.info.columns[name].roles for name in names)


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_class_has_the_license_notice(cls: type[BaseDataset]) -> None:
    assert NOTICE in get_docstring(cls)


@pytest.mark.parametrize("cls", DATASET_CLASSES)
def test_dataset_module_has_the_license_notice(cls: type[BaseDataset]) -> None:
    assert NOTICE in get_docstring(inspect.getmodule(cls))


def test_check_downloaded_dataset(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    dataset.download()
    assert dataset.check().passed


def test_check_stale_file(tmp_path: Path) -> None:
    dataset = make_checked_dataset(tmp_path, CONTENT)
    dataset.path.mkdir(parents=True)
    pl.DataFrame({"x": [1], "y": [2.0]}).write_parquet(dataset.cache_path)
    failed = [result.name for result in dataset.check().results if not result.passed]
    assert failed == ["levels"]


def test_check_damaged_file(tmp_path: Path) -> None:
    dataset = make_checked_dataset(tmp_path, CONTENT)
    dataset.path.mkdir(parents=True)
    dataset.cache_path.write_bytes(b"PAR1junk")
    assert [result.name for result in dataset.check().results] == ["readable file"]


needs_permissions = pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs file permissions"
)


@needs_permissions
def test_check_file_without_permission(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    dataset.download()
    dataset.cache_path.chmod(0)
    assert not dataset.check().passed


@needs_permissions
def test_load_file_without_permission(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    dataset.download()
    dataset.cache_path.chmod(0)
    with pytest.raises(RuntimeError, match=r"parquet: PermissionError.*force=True"):
        dataset.load()


def test_panic_parquet_file_panics(tmp_path: Path) -> None:
    path = tmp_path / "data.parquet"
    path.write_bytes(PANIC_PARQUET)
    with pytest.raises(pl.exceptions.PanicException, match=r".+"):
        pl.read_parquet(path)


def test_check_file_that_makes_polars_panic(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    dataset.path.mkdir(parents=True)
    dataset.cache_path.write_bytes(PANIC_PARQUET)
    assert [result.detail for result in dataset.check().results] == [
        "cannot read data-v1-31b1ab2d.parquet: PanicException"
    ]


def test_load_file_that_makes_polars_panic(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    dataset.path.mkdir(parents=True)
    dataset.cache_path.write_bytes(PANIC_PARQUET)
    with pytest.raises(RuntimeError, match=r"parquet: PanicException.*force=True"):
        dataset.load()


def test_load_truncated_file(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    dataset.download()
    dataset.cache_path.write_bytes(dataset.cache_path.read_bytes()[:-10])
    with pytest.raises(RuntimeError, match=r"readable file: cannot read .*force=True"):
        dataset.load()


def test_load_sorts_the_rows_of_the_file(tmp_path: Path) -> None:
    content = b"x,y\n3,0\n1,2\n"
    dataset = make_dataset(tmp_path, hashlib.sha256(content).hexdigest(), content=content)
    assert dataset.fetch().frame.rows() == [(1, 2), (3, 0)]


def test_load_keeps_the_order_of_the_parquet_file(tmp_path: Path) -> None:
    content = b"x,y\n3,0\n1,2\n"
    dataset = make_dataset(tmp_path, hashlib.sha256(content).hexdigest(), content=content)
    dataset.download()
    assert pl.read_parquet(dataset.cache_path).rows() == [(3, 0), (1, 2)]


def test_fetch_force_builds_a_damaged_file_again(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    dataset.download()
    dataset.cache_path.write_bytes(b"PAR1junk")
    assert dataset.fetch(force=True).frame.to_dicts() == [{"x": 1, "y": 0}]


def test_download_that_cannot_write_leaves_no_partial_file(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    dataset.cache_path.mkdir(parents=True)
    with pytest.raises(OSError, match=r"[Dd]irectory"):
        dataset.download()
    assert list(dataset.path.iterdir()) == [dataset.cache_path]


def test_download_records_the_time_of_completion(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    before = datetime.now(tz=UTC)
    dataset.download()
    time_ = dataset.download_time()
    assert time_ is not None
    # The clock of the file system can be a little behind the one of ``datetime``.
    assert abs(time_ - before) < timedelta(seconds=10)


####################################
#     Tests for ordinal levels     #
####################################


def get_ordinal_levels() -> dict[tuple[str, str], tuple[object, ...] | None]:
    r"""Return the levels of every ``ordinal`` column of the registered
    datasets, by the names of the dataset and of the column."""
    return {
        (dataset, name): column.levels
        for dataset in list_datasets()
        for name, column in get_dataset_info(dataset).columns.items()
        if column.type == "ordinal"
    }


def test_levels_of_the_ordinal_columns_are_ordered_from_the_lowest_to_the_highest() -> None:
    assert get_ordinal_levels() == {
        ("adult", "education"): (
            "Preschool",
            "1st-4th",
            "5th-6th",
            "7th-8th",
            "9th",
            "10th",
            "11th",
            "12th",
            "HS-grad",
            "Some-college",
            "Assoc-voc",
            "Assoc-acdm",
            "Bachelors",
            "Masters",
            "Prof-school",
            "Doctorate",
        ),
        ("adult", "education-num"): tuple(range(1, 17)),
        ("bank_marketing", "day"): tuple(range(1, 32)),
        ("bank_marketing", "education"): ("primary", "secondary", "tertiary"),
        ("bank_marketing", "month"): (
            "jan",
            "feb",
            "mar",
            "apr",
            "may",
            "jun",
            "jul",
            "aug",
            "sep",
            "oct",
            "nov",
            "dec",
        ),
        ("bike_sharing", "hr"): tuple(range(24)),
        ("bike_sharing", "mnth"): tuple(range(1, 13)),
        ("bike_sharing", "weathersit"): (1, 2, 3, 4),
        ("bike_sharing", "yr"): (0, 1),
        ("compas", "age_cat"): ("Less than 25", "25 - 45", "Greater than 45"),
        ("compas", "decile_score"): (1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
        # Redundant, so it has no levels.
        ("compas", "decile_score_duplicated_0"): None,
        ("compas", "score_text"): ("Low", "Medium", "High"),
        ("compas", "v_decile_score"): (1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
        ("compas", "v_score_text"): ("Low", "Medium", "High"),
        ("support2", "ca"): ("no", "yes", "metastatic"),
        ("support2", "income"): ("under $11k", "$11-$25k", "$25-$50k", ">$50k"),
        ("wine_quality", "quality"): (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
    }
