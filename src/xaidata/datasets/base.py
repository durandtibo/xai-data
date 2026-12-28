r"""Contain the common interface of the datasets."""

from __future__ import annotations

__all__ = ["BaseDataset", "RawData", "RemoteFile", "get_data_dir"]

import hashlib
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, ClassVar

import polars as pl
from coola.equality import objects_are_equal
from coola.utils.path import sanitize_path
from coola.validation import validate_ge, validate_in, validate_isinstance
from rich.console import Console

from xaidata.datasets.metadata import (
    NON_FEATURE_ROLES,
    ColumnRole,
    ColumnType,
    Metadata,
    TaskType,
    find_levels,
    find_task,
)
from xaidata.datasets.summary import make_summary
from xaidata.utils.download import download_file

if TYPE_CHECKING:
    from collections.abc import Mapping

DATA_DIR_ENV_VAR = "XAI_DATA_DIR"
ENV_FILE = ".env"


def _read_env_file_value(path: Path, name: str) -> str | None:
    r"""Read the value of a variable in a ``.env`` file.

    The lines are ``NAME=value``, optionally preceded by ``export``. The
    value can be quoted with ``'`` or ``"``. A ``#`` at the start of an
    unquoted value or after a space starts a comment. The variables in a
    value (for example ``$HOME``) are not expanded. The file is not
    loaded in the environment.

    Args:
        path: The path of the file.
        name: The name of the variable.

    Returns:
        The value of the last assignment of the variable, or ``None``
            if the file does not exist or does not assign it.
    """
    if not path.is_file():
        return None
    result = None
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        key, separator, value = line.strip().removeprefix("export ").partition("=")
        if not separator or key.strip() != name:
            continue
        value = value.strip()
        quoted = re.match(r"""(["'])(.*?)\1""", value)
        result = quoted[2] if quoted else re.split(r"(?:^|\s)#", value)[0].rstrip()
    return result


def get_data_dir(data_dir: Path | str | None = None) -> Path:
    r"""Return the directory where the datasets are stored.

    Args:
        data_dir: The directory. ``None`` means the first value that
            is set and not empty among the environment variable
            ``XAI_DATA_DIR`` and ``XAI_DATA_DIR`` in the ``.env``
            file of the current working directory, otherwise
            ``~/.cache/xaidata/datasets``.

    Returns:
        The absolute path of the directory, with ``~`` expanded and the
            symbolic links resolved. It is not created.

    Raises:
        ValueError: if the directory is a ``file://`` URI with a remote
            host, or if the home directory of ``~user`` cannot be found.

    Example:
        ```pycon
        >>> from xaidata.datasets import get_data_dir
        >>> get_data_dir("/tmp/datasets").name
        'datasets'

        ```
    """
    if data_dir is None:
        data_dir = (
            os.environ.get(DATA_DIR_ENV_VAR)
            or _read_env_file_value(Path(ENV_FILE), DATA_DIR_ENV_VAR)
            or "~/.cache/xaidata/datasets"
        )
    return sanitize_path(data_dir)


@dataclass(frozen=True)
class RemoteFile:
    r"""A file of a dataset that can be downloaded.

    Args:
        filename: The name of the file in the directory of the dataset.
        url: The URL of the file.
        sha256: The SHA-256 digest of the file, in hexadecimal.

    Example:
        ```pycon
        >>> from xaidata.datasets import RemoteFile
        >>> file = RemoteFile("data.csv", url="https://example.com/data.csv", sha256="0" * 64)
        >>> file.filename
        'data.csv'

        ```
    """

    filename: str
    url: str
    sha256: str


@dataclass(frozen=True)
class RawData:
    r"""A dataset as its source gives it, before any preprocessing.

    Two objects are equal if their targets, licenses, metadata and
    frames are equal. The frames are equal if they have the same columns, types and
    values in the same order; a null or ``NaN`` is equal to itself. The
    object is not hashable, and its frame is not copied: a change of
    the frame in place changes the object. The representation gives only
    the name, if any, the shape and the targets, so no value of the data
    is shown.

    Args:
        frame: The source values, one row per example.
        target_names: The names of the target columns of the frame, in
            a tuple.
        license: The license of the data, or what is known about it
            when none is declared. It may be inaccurate or out of
            date: check the original source, and that its terms allow
            your use case.
        metadata: What is declared about the dataset: its name, source
            and version, and the types, roles, levels and positive
            classes of the columns. Nothing is declared by default, so
            every column is ``unknown``.

    Raises:
        TypeError: if ``target_names`` is not a tuple.
        ValueError: if a target is not a column of the frame, if a
            target is repeated, if ``metadata`` mentions a column that
            is not in the frame, if a categorical target has a single
            level, or if a positive class is not one of the two levels
            of its column.

    Example:
        ```pycon
        >>> from xaidata.datasets import RawData
        >>> import polars as pl
        >>> raw = RawData(
        ...     frame=pl.DataFrame({"age": [20], "label": [1]}),
        ...     target_names=("label",),
        ...     license="CC0 1.0",
        ... )
        >>> raw.frame.shape
        (1, 2)

        ```
    """

    frame: pl.DataFrame
    target_names: tuple[str, ...]
    license: str
    metadata: Metadata = field(default_factory=Metadata)

    def __post_init__(self) -> None:
        validate_isinstance(self.target_names, tuple, name="target_names")
        for name in self.target_names:
            validate_in(name, self.frame.columns, name="target")
        if len(set(self.target_names)) != len(self.target_names):
            msg = f"target_names has repeated names: {self.target_names}"
            raise ValueError(msg)
        for name in self.metadata.column_names():
            validate_in(name, self.frame.columns, name="column of the metadata")
        for name in self.target_names:
            levels = find_levels(name, self.frame.schema[name], self.metadata)
            if self.column_types.get(name) == ColumnType.CATEGORICAL and levels is not None:
                validate_ge(len(levels), 2, name=f"number of levels of {name!r}")
        for name, positive in self.metadata.positive_classes.items():
            levels = find_levels(name, self.frame.schema[name], self.metadata) or ()
            if len(levels) != 2:
                msg = f"The column {name!r} has a positive class but not two levels: {levels}"
                raise ValueError(msg)
            validate_in(positive, levels, name=f"positive class of {name!r}")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RawData):
            return NotImplemented
        return (
            self.target_names == other.target_names
            and self.license == other.license
            and self.metadata == other.metadata
            and objects_are_equal(self.frame, other.frame, equal_nan=True)
        )

    def __hash__(self) -> int:
        # The frame is not hashable.
        msg = f"unhashable type: {type(self).__qualname__!r}"
        raise TypeError(msg)

    def __repr__(self) -> str:
        name = "" if self.metadata.name is None else f"name={self.metadata.name!r}, "
        return (
            f"{type(self).__qualname__}({name}shape={self.frame.shape}, "
            f"target_names={self.target_names})"
        )

    @property
    def column_types(self) -> dict[str, ColumnType]:
        r"""The type of each column that has one, in the order of the
        frame.

        A column without a declared type is ``unknown``, unless it is an
        identifier, a date or free text: it then has no type.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.datasets import RawData
            >>> raw = RawData(
            ...     frame=pl.DataFrame({"age": [20]}), target_names=(), license="CC0 1.0"
            ... )
            >>> [str(value) for value in raw.column_types.values()]
            ['unknown']

            ```
        """
        declared = self.metadata.column_types
        return {
            name: ColumnType(declared.get(name, ColumnType.UNKNOWN))
            for name in self.frame.columns
            if name in declared
            or not NON_FEATURE_ROLES.intersection(self.metadata.column_roles.get(name, ()))
        }

    @property
    def column_roles(self) -> dict[str, tuple[ColumnRole, ...]]:
        r"""The roles of the columns that have one, in the order of the
        frame.

        They are a judgement, which may be wrong or incomplete: a column
        without the ``leakage`` role can still give the target away.
        """
        roles = self.metadata.column_roles
        return {
            name: tuple(ColumnRole(role) for role in roles[name])
            for name in self.frame.columns
            if roles.get(name)
        }

    def columns_with_role(self, role: ColumnRole | str) -> tuple[str, ...]:
        r"""Return the names of the columns that have a role.

        Args:
            role: The role, as ``ColumnRole`` or its value.

        Returns:
            The names, in the order of the frame.

        Raises:
            ValueError: if the role is unknown.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.datasets import Metadata, RawData
            >>> raw = RawData(
            ...     frame=pl.DataFrame({"name": ["a"], "age": [20]}),
            ...     target_names=(),
            ...     license="CC0 1.0",
            ...     metadata=Metadata(column_roles={"name": ("identifier", "sensitive")}),
            ... )
            >>> raw.columns_with_role("sensitive")
            ('name',)

            ```
        """
        role = ColumnRole(role)
        return tuple(name for name, roles in self.column_roles.items() if role in roles)

    @property
    def feature_types(self) -> dict[str, ColumnType]:
        r"""The ``column_types`` of the columns that are not targets."""
        return {
            name: value
            for name, value in self.column_types.items()
            if name not in self.target_names
        }

    @property
    def target_types(self) -> dict[str, ColumnType]:
        r"""The ``column_types`` of the targets."""
        return {
            name: value for name, value in self.column_types.items() if name in self.target_names
        }

    @property
    def categorical_features(self) -> tuple[str, ...]:
        r"""The names of the categorical features."""
        return self._features_of_type(ColumnType.CATEGORICAL)

    @property
    def ordinal_features(self) -> tuple[str, ...]:
        r"""The names of the ordinal features.

        Their levels are the categories of the ``pl.Enum`` of a string
        column, from the lowest, and the sorted values of an integer
        column.
        """
        return self._features_of_type(ColumnType.ORDINAL)

    @property
    def numerical_features(self) -> tuple[str, ...]:
        r"""The names of the numerical features."""
        return self._features_of_type(ColumnType.NUMERICAL)

    @property
    def mixed_features(self) -> tuple[str, ...]:
        r"""The names of the features of mixed type."""
        return self._features_of_type(ColumnType.MIXED)

    @property
    def unknown_features(self) -> tuple[str, ...]:
        r"""The names of the features of unknown type."""
        return self._features_of_type(ColumnType.UNKNOWN)

    @property
    def missing_values(self) -> dict[str, tuple[Any, ...]]:
        r"""The codes of each column that uses codes for its missing
        values, see ``replace_missing_values``."""
        return {name: tuple(codes) for name, codes in self.metadata.missing_values.items()}

    @property
    def positive_classes(self) -> dict[str, Any]:
        r"""The positive class of each binary target that declares
        one."""
        return {
            name: value
            for name, value in self.metadata.positive_classes.items()
            if name in self.target_names
        }

    @property
    def tasks(self) -> dict[str, TaskType]:
        r"""The task of each target.

        A target whose task cannot be told (``unknown`` or ``mixed``
        type, or categorical without known levels) is not in the
        dictionary, so asking for its task raises a ``KeyError``.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.datasets import Metadata, RawData
            >>> raw = RawData(
            ...     frame=pl.DataFrame({"y": [1]}),
            ...     target_names=("y",),
            ...     license="CC0 1.0",
            ...     metadata=Metadata(column_types={"y": "numerical"}),
            ... )
            >>> {name: str(task) for name, task in raw.tasks.items()}
            {'y': 'regression'}

            ```
        """
        tasks = {
            name: find_task(value, find_levels(name, self.frame.schema[name], self.metadata))
            for name, value in self.target_types.items()
        }
        return {name: task for name, task in tasks.items() if task is not None}

    def show_summary(self, *, console: Console | None = None) -> None:
        r"""Print a summary of the dataset, see ``make_summary``.

        Args:
            console: The ``rich`` console where the summary is printed.
                ``None`` means a new console on the standard output.

        Example:
            ```pycon
            >>> from io import StringIO
            >>> import polars as pl
            >>> from rich.console import Console
            >>> from xaidata.datasets import RawData
            >>> raw = RawData(
            ...     frame=pl.DataFrame({"age": [20], "label": [1]}),
            ...     target_names=("label",),
            ...     license="CC0 1.0",
            ... )
            >>> raw.show_summary(console=Console(file=StringIO()))

            ```
        """
        console = console or Console()
        console.print(
            make_summary(
                self.frame,
                target_names=self.target_names,
                license_info=self.license,
                column_types=self.column_types,
                tasks=self.tasks,
                missing_values=self.missing_values,
            )
        )

    def _features_of_type(self, column_type: ColumnType) -> tuple[str, ...]:
        r"""Return the names of the features of a type.

        Args:
            column_type: The type.

        Returns:
            The names, in the order of the frame.
        """
        return tuple(name for name, value in self.feature_types.items() if value == column_type)


class BaseDataset(ABC):
    r"""Define the interface of a dataset that is downloaded once, then
    loaded from the disk.

    ``download`` builds the raw ``polars`` DataFrame and saves it in a
    Parquet file, the only file that ``load`` reads.

    A child class sets the class attributes ``name``, the name of the
    directory of the dataset, ``license``, ``target_names`` and
    ``files``, the files to download, and implements ``_read``. A
    dataset that comes from a library has no file: its ``_read``
    downloads the data. The options specific to a dataset are arguments
    of its constructor.

    The ``license`` of a dataset is given for information only. A child
    class states what is known about it, and the user checks the
    original source.

    ``_read`` of a dataset with ``files`` must not use the network:
    ``fetch(download=False)`` calls it to build the Parquet file from
    the files that are on the disk.

    A child class increments the class attribute ``version`` when the
    frame it builds changes, so that an old Parquet file is not used.

    A child class can declare the class attributes ``schema``, the name
    and the type of each column, in the order of the columns, and
    ``num_rows``, the number of rows. ``download`` does not save a frame
    that does not match them, has no row or has a null in a target, and
    ``load`` rejects a Parquet file in the same cases. The datasets of ``xaidata`` declare both.

    A child class can declare the class attribute ``metadata``, the
    types, roles, levels and positive classes of the columns, which
    ``load`` copies in the ``RawData`` with the ``name``, the
    ``version`` and the source of the data.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.
            The files are stored in its ``name`` subdirectory.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.datasets import BaseDataset
        >>> class ToyDataset(BaseDataset):
        ...     name = "toy"
        ...     license = "CC0 1.0"
        ...     target_names = ("y",)
        ...     def _read(self, paths):
        ...         return pl.DataFrame({"x": [1.0], "y": [0]})
        ...
        >>> ToyDataset(data_dir="/tmp/datasets").cache_path.name
        'data-v1.parquet'

        ```
    """

    name: ClassVar[str]
    license: ClassVar[str]
    target_names: ClassVar[tuple[str, ...]]
    files: ClassVar[tuple[RemoteFile, ...]] = ()
    version: ClassVar[int] = 1
    schema: ClassVar[Mapping[str, pl.DataType | type[pl.DataType]] | None] = None
    num_rows: ClassVar[int | None] = None
    metadata: ClassVar[Metadata] = Metadata()

    def __init__(self, *, data_dir: Path | str | None = None) -> None:
        self.path = get_data_dir(data_dir) / self.name

    def __repr__(self) -> str:
        return f"{type(self).__qualname__}(path={self.path})"

    @property
    def cache_path(self) -> Path:
        r"""The path of the Parquet file of the dataset.

        Example:
            ```pycon
            >>> from xaidata.datasets import BaseDataset
            >>> class ToyDataset(BaseDataset):
            ...     name = "toy"
            ...     def _read(self, paths):
            ...         raise NotImplementedError
            ...
            >>> ToyDataset().cache_path.name
            'data-v1.parquet'

            ```
        """
        return self.path / self._cache_filename()

    def is_downloaded(self) -> bool:
        r"""Indicate if the dataset is on the disk.

        Returns:
            ``True`` if the Parquet file exists.
        """
        return self.cache_path.is_file()

    def download(self, *, force: bool = False) -> None:
        r"""Download the dataset and save it in its Parquet file, if it
        does not exist.

        The data is checked before it is saved: it has at least one row,
        no null in a target and matches ``schema`` and ``num_rows`` when
        they are declared.

        Args:
            force: If ``True``, the data is downloaded and the Parquet
                file written again.

        Raises:
            MissingPackageError: if an optional package that is needed is
                not installed.
            OSError: if the data cannot be downloaded.
            RuntimeError: if a downloaded file does not have the
                expected SHA-256 digest (it is not saved), or if the data
                does not pass the checks (the Parquet file is not
                written).
            ValueError: if a target is not a column of the data.
        """
        if not force and self.is_downloaded():
            return
        self.path.mkdir(parents=True, exist_ok=True)
        files = self._remote_files()
        for file in files:
            if force or not self._is_valid(file):
                download_file(file.url, self.path / file.filename, sha256=file.sha256)
        self._write_cache(files)

    def load(self) -> RawData:
        r"""Load the dataset from the disk, without downloading it.

        Returns:
            The dataset.

        Raises:
            RuntimeError: if the dataset is not on the disk, or if its
                Parquet file cannot be read or does not pass the checks of
                ``download``.
        """
        if not self.is_downloaded():
            msg = f"The dataset {self.name!r} is not in {self.path}: call download first"
            raise RuntimeError(msg)
        try:
            frame = pl.read_parquet(self.cache_path)
        except pl.exceptions.PolarsError as error:
            msg = f"Cannot read {self.cache_path}: call download(force=True) to build it again"
            raise RuntimeError(msg) from error
        try:
            self._check_data(frame)
        except (RuntimeError, ValueError) as error:
            msg = f"{self.cache_path} is out of date: call download(force=True) to build it again"
            raise RuntimeError(msg) from error
        return RawData(
            frame=frame,
            target_names=self.target_names,
            license=self.license,
            metadata=replace(
                self.metadata, name=self.name, source=self._data_source(), version=self.version
            ),
        )

    def fetch(self, *, download: bool = True) -> RawData:
        r"""Load the dataset, after downloading it if it is not
        available.

        Args:
            download: If ``False``, nothing is downloaded. The Parquet
                file is still built if it does not exist and all the
                files of the dataset are on the disk with the expected
                content.

        Returns:
            The dataset.

        Raises:
            MissingPackageError: if an optional package that is needed is
                not installed.
            OSError: if the data cannot be downloaded, or the Parquet
                file cannot be written.
            RuntimeError: if a downloaded file does not have the
                expected SHA-256 digest, if ``download`` is ``False``
                and the dataset is not available, if the data does not
                pass the checks of ``download``, or if its Parquet file
                cannot be read or does not pass them.
            ValueError: if a target is not a column of the data.
        """
        if download:
            self.download()
        elif not self.is_downloaded():
            files = self._remote_files()
            # A dataset without file comes from a library, which needs the network.
            if files and all(self._is_valid(file) for file in files):
                self._write_cache(files)
        return self.load()

    def _write_cache(self, files: tuple[RemoteFile, ...]) -> None:
        r"""Build the frame from the files on the disk, check it and save
        it in the Parquet file.

        Args:
            files: The files of the dataset, which are on the disk.

        Raises:
            RuntimeError: if the frame does not pass ``_check_data``.
            ValueError: if a target is not a column of the frame.
            OSError: if the file cannot be written.
        """
        frame = self._read({file.filename: self.path / file.filename for file in files})
        self._check_data(frame)
        # The file is moved in place once complete, so a partial one is never loaded.
        with TemporaryDirectory(dir=self.path) as directory:
            path = Path(directory) / self._cache_filename()
            frame.write_parquet(path)
            path.replace(self.cache_path)

    def _check_data(self, frame: pl.DataFrame) -> None:
        r"""Check a frame, before it is saved and after it is loaded.

        Args:
            frame: The frame to check.

        Raises:
            RuntimeError: if the frame has no row, does not have
                ``num_rows`` rows, does not match ``schema``, or has a
                null in a target.
            ValueError: if a target is not a column of the frame.
        """
        if frame.height == 0:
            msg = f"The data of {self.name!r} has no row"
            raise RuntimeError(msg)
        if self.num_rows is not None and frame.height != self.num_rows:
            msg = f"The data of {self.name!r} has {frame.height} rows, expected {self.num_rows}"
            raise RuntimeError(msg)
        self._check_schema(frame)
        for name in self.target_names:
            validate_in(name, frame.columns, name="target")
            if frame[name].null_count():
                msg = f"The target {name!r} of {self.name!r} has null values"
                raise RuntimeError(msg)

    def _check_schema(self, frame: pl.DataFrame) -> None:
        r"""Check the names, the order and the types of the columns.

        Nothing is checked if ``schema`` is ``None``.

        Args:
            frame: The frame to check.

        Raises:
            RuntimeError: if the frame does not match ``schema``.
        """
        if self.schema is None:
            return
        expected = pl.Schema(self.schema)
        if frame.columns != expected.names():
            missing = [name for name in expected if name not in frame.columns]
            unexpected = [name for name in frame.columns if name not in expected]
            msg = (
                f"The columns of {self.name!r} are not the expected ones (missing: {missing}, "
                f"unexpected: {unexpected}, or in another order)"
            )
            raise RuntimeError(msg)
        for name, dtype in expected.items():
            if frame.schema[name] != dtype:
                msg = f"The column {name!r} has the type {frame.schema[name]}, expected {dtype}"
                raise RuntimeError(msg)

    def _cache_filename(self) -> str:
        r"""Return the name of the Parquet file.

        A child class whose options change the data overrides it.

        Returns:
            The name of the file.
        """
        return f"data-v{self.version}.parquet"

    def _remote_files(self) -> tuple[RemoteFile, ...]:
        r"""Return the files to download.

        A child class whose options change the files overrides it.

        Returns:
            The files.
        """
        return self.files

    def _data_source(self) -> str | None:
        r"""Describe where the data comes from.

        A child class without file, or with several sources, overrides
        it.

        Returns:
            The URLs of the files, separated by commas, or ``None`` if
                the dataset has no file.
        """
        return ", ".join(file.url for file in self._remote_files()) or None

    def _is_valid(self, file: RemoteFile) -> bool:
        r"""Indicate if a file is on the disk and has the expected
        content.

        Args:
            file: The file to check.

        Returns:
            ``True`` if the file exists and has the expected SHA-256
                digest.
        """
        path = self.path / file.filename
        if not path.is_file():
            return False
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == file.sha256

    @abstractmethod
    def _read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Build the frame of the dataset.

        Args:
            paths: The path of each downloaded file, indexed by its
                filename.

        Returns:
            The frame.
        """
