r"""Contain the common interface of the datasets."""

from __future__ import annotations

__all__ = ["BaseDataset", "RemoteFile"]

import hashlib
import json
import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, ClassVar

import polars as pl
from coola.validation import validate_isinstance, validate_not_empty

from xaidata.core.check import CheckReport, CheckResult, check_frame
from xaidata.core.data_dir import get_data_dir
from xaidata.core.info import DatasetInfo
from xaidata.core.raw import RawData
from xaidata.utils.columns import sort_columns
from xaidata.utils.download import download_file

if TYPE_CHECKING:
    from collections.abc import Mapping


logger: logging.Logger = logging.getLogger(__name__)

_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")


@dataclass(frozen=True)
class RemoteFile:
    r"""A file of a dataset that can be downloaded.

    Args:
        filename: The name of the file, without any directory.
        url: The URL of the file, not empty. It is parsed when the file
            is downloaded only, see
            ``xaidata.utils.download.download_file``.
        sha256: The SHA-256 digest of the file, 64 hexadecimal
            characters. It is stored in lower case.

    Raises:
        TypeError: if ``filename``, ``url`` or ``sha256`` is not a
            ``str``.
        ValueError: if ``filename`` is not a plain file name, ``url`` is
            empty or ``sha256`` is not a SHA-256 digest.

    Example:
        ```pycon
        >>> from xaidata.core import RemoteFile
        >>> file = RemoteFile("data.csv", url="https://example.com/data.csv", sha256="0" * 64)
        >>> file.filename
        'data.csv'

        ```
    """

    filename: str
    url: str
    sha256: str

    def __post_init__(self) -> None:
        validate_isinstance(self.filename, str, name="filename")
        validate_isinstance(self.url, str, name="url")
        validate_isinstance(self.sha256, str, name="sha256")
        validate_not_empty(self.url, name="url")
        # A path would write outside the temporary directory of the download.
        if self.filename in ("", "..") or Path(self.filename).name != self.filename:
            msg = f"Invalid filename {self.filename!r}: it must be a file name, not a path"
            raise ValueError(msg)
        if not _SHA256_PATTERN.fullmatch(self.sha256):
            msg = f"Invalid sha256 of {self.filename!r}: expected 64 hexadecimal characters"
            raise ValueError(msg)
        object.__setattr__(self, "sha256", self.sha256.lower())


class BaseDataset(ABC):
    r"""Define the interface of a dataset that is downloaded once, then
    loaded from the disk.

    ``download`` downloads the files of the dataset in a temporary
    directory, builds the raw ``polars`` DataFrame and saves it in a
    Parquet file. Beside it, a small JSON file records when the download
    was completed. No other file stays on the disk.

    A child class sets the class attributes ``info``, the declaration
    of the dataset, and ``files``, the files to download, and
    implements ``read``. There is at least one file.

    One name, one frame: the name of the Parquet file does not depend on
    the arguments of a constructor, so no option of a dataset changes its
    frame. A variant of a dataset is another class with another
    ``name``.

    The ``info`` has a ``name``, the name of the directory of the
    dataset, and the ``columns`` of the frame. It also has the
    ``license``, given for information only: a child class states what
    is known about it, and the user checks the original source.

    The files that ``read`` receives are deleted after it returns.

    The name of the Parquet file has ``info.version`` and a key of the
    digests of ``files``, so a new file of the source is not answered
    by an old Parquet file. A child class increments ``info.version``
    when the frame it builds from the same files changes.

    ``load`` also rejects a file that cannot be read, and ``check``
    reports it.

    ``download`` does not save, and ``load`` rejects, a frame that does
    not pass ``xaidata.core.check.check_frame``: it does not have the
    columns and types of ``info.columns``, has no row, has a null or a
    ``NaN`` in a target, has a value that is not one of the levels of
    its column or does not have ``info.num_rows`` rows, if it is
    declared. The error names every failed check, and ``check`` reports
    all of them, passed or failed.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.
            The files are stored in its subdirectory of the name of the
            dataset.

    Raises:
        TypeError: if ``info`` is not a ``DatasetInfo``, or ``files``
            is not a tuple of ``RemoteFile``.
        ValueError: if the class has no ``info`` or no file, if two
            files have the same name, if no data directory is defined,
            or if ``data_dir`` is not a valid directory, see
            ``get_data_dir``.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import BaseDataset, Column, DatasetInfo, RemoteFile
        >>> class ToyDataset(BaseDataset):
        ...     info = DatasetInfo(
        ...         name="toy",
        ...         license="CC0 1.0",
        ...         targets=("y",),
        ...         columns={
        ...             "x": Column(pl.Float64, "numerical"),
        ...             "y": Column(pl.Int64, "numerical"),
        ...         },
        ...     )
        ...     files = (
        ...         RemoteFile("data.csv", url="https://example.com/data.csv", sha256="0" * 64),
        ...     )
        ...
        ...     def read(self, paths):
        ...         return pl.DataFrame({"x": [1.0], "y": [0]})
        >>> ToyDataset(data_dir="/tmp/datasets").cache_path.name
        'data-v1-60e05bd1.parquet'

        ```
    """

    info: ClassVar[DatasetInfo]
    files: ClassVar[tuple[RemoteFile, ...]]

    def __init__(self, *, data_dir: Path | str | None = None) -> None:
        self.path = get_data_dir(data_dir) / self.validate_info()

    @classmethod
    def validate_info(cls) -> str:
        r"""Validate that ``info`` and ``files`` declare what a
        dataset needs.

        Returns:
            The name of the dataset.

        Raises:
            TypeError: if ``info`` is not a ``DatasetInfo``, or ``files``
                is not a tuple of ``RemoteFile``.
            ValueError: if the class has no ``info`` or no file, or if
                two files have the same name.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import BaseDataset, Column, DatasetInfo, RemoteFile
            >>> class ToyDataset(BaseDataset):
            ...     info = DatasetInfo(
            ...         name="toy", license="CC0 1.0", columns={"x": Column(pl.Int64, "numerical")}
            ...     )
            ...     files = (
            ...         RemoteFile("data.csv", url="https://example.com/data.csv", sha256="0" * 64),
            ...     )
            ...
            ...     def read(self, paths):
            ...         return pl.DataFrame({"x": [1]})
            >>> ToyDataset.validate_info()
            'toy'

            ```
        """
        if not hasattr(cls, "info"):
            msg = f"{cls.__qualname__} has no info: set info = DatasetInfo(...)"
            raise ValueError(msg)
        validate_isinstance(cls.info, DatasetInfo, name=f"info of {cls.__qualname__}")
        files = getattr(cls, "files", ())
        validate_isinstance(files, tuple, name=f"files of {cls.info.name!r}")
        for file in files:
            validate_isinstance(file, RemoteFile, name=f"a file of {cls.info.name!r}")
        if not files:
            msg = f"The dataset {cls.info.name!r} has no file: set files = (RemoteFile(...),)"
            raise ValueError(msg)
        filenames = [file.filename for file in files]
        if len(set(filenames)) != len(filenames):
            msg = f"The files of {cls.info.name!r} have the same name: {filenames}"
            raise ValueError(msg)
        return cls.info.name

    def __repr__(self) -> str:
        return f"{type(self).__qualname__}(path={self.path})"

    @property
    def cache_path(self) -> Path:
        r"""The path of the Parquet file of the dataset.

        Its name is ``data-v{version}-{key}.parquet``, where ``key`` is
        the first 8 characters of the SHA-256 digest of the digests of
        ``files``.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import BaseDataset, Column, DatasetInfo, RemoteFile
            >>> class ToyDataset(BaseDataset):
            ...     info = DatasetInfo(
            ...         name="toy", license="CC0 1.0", columns={"x": Column(pl.Int64, "numerical")}
            ...     )
            ...     files = (
            ...         RemoteFile("data.csv", url="https://example.com/data.csv", sha256="0" * 64),
            ...     )
            ...
            ...     def read(self, paths):
            ...         return pl.DataFrame({"x": [1]})
            >>> ToyDataset(data_dir="/tmp/datasets").cache_path.name
            'data-v1-60e05bd1.parquet'

            ```
        """
        digests = "".join(file.sha256 for file in self.files)
        key = hashlib.sha256(digests.encode()).hexdigest()[:8]
        return self.path / f"data-v{self.info.version}-{key}.parquet"

    @property
    def metadata_path(self) -> Path:
        r"""The path of the JSON file that records the download.

        It is beside the Parquet file, with the same name and the
        suffix ``.json``.

        Example:
            ```pycon
            >>> from xaidata.datasets import get_dataset_class
            >>> get_dataset_class("fico_heloc")(data_dir="/tmp/datasets").metadata_path.suffix
            '.json'

            ```
        """
        return self.cache_path.with_suffix(".json")

    def download_time(self) -> datetime | None:
        r"""Return when the download of the dataset was completed.

        Returns:
            The time, in UTC. ``None`` if the dataset is not on the
                disk, or if the time is not known: its JSON file is
                missing, for example for a Parquet file written by an
                earlier version of ``xaidata``, or cannot be read.

        Example:
            ```pycon
            >>> from tempfile import TemporaryDirectory
            >>> from xaidata.datasets import get_dataset_class
            >>> with TemporaryDirectory() as directory:
            ...     print(get_dataset_class("fico_heloc")(data_dir=directory).download_time())
            ...
            None

            ```
        """
        if not self.is_downloaded():
            return None
        try:
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            time_ = datetime.fromisoformat(metadata["downloaded_at"])
        # A file that is missing, damaged or written by hand gives no time.
        except (OSError, ValueError, KeyError, TypeError):
            return None
        # A time without time zone would be read as a local time.
        if time_.tzinfo is None:
            return None
        return time_.astimezone(UTC)

    def is_downloaded(self) -> bool:
        r"""Indicate if the dataset is on the disk.

        Returns:
            ``True`` if the Parquet file exists. It is not read, see
                ``check`` to know if it can be loaded.

        Example:
            ```pycon
            >>> from tempfile import TemporaryDirectory
            >>> from xaidata.datasets import get_dataset_class
            >>> with TemporaryDirectory() as directory:
            ...     get_dataset_class("fico_heloc")(data_dir=directory).is_downloaded()
            ...
            False

            ```
        """
        return self.cache_path.is_file()

    def download(self, *, force: bool = False) -> None:
        r"""Download the dataset and save it in its Parquet file, if it
        does not exist.

        The data is checked before it is saved, see
        ``xaidata.core.check.check_frame``. Once the Parquet file is
        saved, the time is recorded, see ``download_time``. Each step is logged at the
        ``INFO`` level, with the path of the Parquet file.

        Args:
            force: If ``True``, the data is downloaded and the Parquet
                file written again.

        Raises:
            TypeError: if ``read`` does not return a ``pl.DataFrame``. A
                ``pl.LazyFrame`` is not collected.
            ValueError: if the URL of a file is not a URL, for example
                without a scheme.
            OSError: if the data cannot be downloaded, or a file cannot
                be written.
            RuntimeError: if a downloaded file does not have the
                expected SHA-256 digest (it is not saved), if ``polars``
                fails in ``read``, or if the data does not pass the checks
                (the Parquet file is not written). The message names the
                failed checks or the class of the error of ``polars``,
                never a value of the data.

        The other errors of ``read`` are raised as they are. After an
        error, the Parquet file that was there before is unchanged.

        Example:
            ```pycon
            >>> from xaidata.datasets import get_dataset_class
            >>> get_dataset_class("fico_heloc")(data_dir="~/data").download()  # doctest: +SKIP

            ```
        """
        if not force and self.is_downloaded():
            logger.info(
                "Dataset %r is already in the cache, nothing to download: %s",
                self.info.name,
                self.cache_path,
            )
            return
        logger.info(
            "Building dataset %r from %d downloaded file(s): %s",
            self.info.name,
            len(self.files),
            self.cache_path,
        )
        start = time.perf_counter()
        self.path.mkdir(parents=True, exist_ok=True)
        # The files of the source are deleted with the directory, even after an error.
        with TemporaryDirectory(dir=self.path) as directory:
            paths = {file.filename: Path(directory) / file.filename for file in self.files}
            for file in self.files:
                download_file(file.url, paths[file.filename], sha256=file.sha256)
            logger.info("Reading the files of dataset %r", self.info.name)
            try:
                frame = self.read(paths)
                validate_isinstance(
                    frame, pl.DataFrame, name=f"frame returned by read of {self.info.name!r}"
                )
                frame = sort_columns(frame)
            except pl.exceptions.PolarsError as error:
                # The message of the error quotes values of the data, so it is not chained.
                msg = (
                    f"Cannot read the files of {self.info.name!r}: {type(error).__name__}. "
                    "Its message is hidden because it can show values of the data: "
                    "call read on the files to see it"
                )
                raise RuntimeError(msg) from None
            logger.info(
                "Checking the data of dataset %r: %s rows, %d columns",
                self.info.name,
                f"{frame.height:,}",
                frame.width,
            )
            report = check_frame(frame, self.info)
            report.raise_if_failed()
            logger.debug("Dataset %r passed %d checks", self.info.name, len(report.results))
            # The file is moved in place once complete, so a partial one is never loaded.
            path = Path(directory) / self.cache_path.name
            frame.write_parquet(path)
            # The time of the file that is replaced must not stay with the new one.
            self.metadata_path.unlink(missing_ok=True)
            path.replace(self.cache_path)
            metadata = {"downloaded_at": datetime.now(tz=UTC).isoformat()}
            metadata_path = Path(directory) / self.metadata_path.name
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            metadata_path.replace(self.metadata_path)
        logger.info(
            "Saved dataset %r to %s (%s bytes) in %.1f s and deleted the downloaded files",
            self.info.name,
            self.cache_path,
            f"{self.cache_path.stat().st_size:,}",
            time.perf_counter() - start,
        )

    def load(self) -> RawData:
        r"""Load the dataset from the disk, without downloading it.

        Returns:
            The dataset, with its rows sorted, see ``RawData``.

        Raises:
            RuntimeError: if the dataset is not on the disk, or if its
                Parquet file does not pass ``check``: it cannot be read
                (damaged, without permission, ...) or its data does not pass
                the checks of ``download``. The message names every failed
                check.

        Example:
            ```pycon
            >>> from xaidata.datasets import get_dataset_class
            >>> raw = get_dataset_class("fico_heloc")(data_dir="~/data").load()  # doctest: +SKIP

            ```
        """
        logger.info("Loading dataset %r from %s", self.info.name, self.cache_path)
        report, frame = self._read_cache()
        # There is no frame only if the check "readable file" failed.
        if not report.passed or frame is None:
            msg = (
                f"{self.cache_path}: {report.describe_failures()}: build it again with "
                "force=True, in download, fetch or fetch_dataset"
            )
            raise RuntimeError(msg)
        logger.info(
            "Loaded dataset %r: %s rows, %d columns",
            self.info.name,
            f"{frame.height:,}",
            frame.width,
        )
        return RawData(frame, self.info)

    def check(self) -> CheckReport:
        r"""Check the Parquet file of the dataset, without downloading or
        writing anything.

        The first result, ``readable file``, says if the file can be
        read. The others are the ones of
        ``xaidata.core.check.check_frame``, which ``download`` runs too.
        A file that cannot be read gives a report with the first result
        only. ``load`` refuses exactly what this report says failed.

        Returns:
            The report. Nothing is raised for data that does not pass.

        Raises:
            RuntimeError: if the dataset is not on the disk, because
                there is nothing to check.

        Example:
            ```pycon
            >>> from xaidata.datasets import get_dataset_class
            >>> report = get_dataset_class("fico_heloc")(
            ...     data_dir="~/data"
            ... ).check()  # doctest: +SKIP
            >>> report.passed  # doctest: +SKIP
            True

            ```
        """
        return self._read_cache()[0]

    def fetch(self, *, download: bool = True, force: bool = False) -> RawData:
        r"""Load the dataset, after downloading it if it is not
        available.

        Args:
            download: If ``False``, nothing is downloaded and the
                dataset is only loaded from the disk, like ``load``.
            force: If ``True``, the data is downloaded and the Parquet
                file written again, like ``download``. A file that
                cannot be loaded is not built again without it.

        Returns:
            The dataset.

        Raises:
            ValueError: if ``force`` is ``True`` and ``download`` is
                ``False``, or if the URL of a file is not a URL.
            OSError: if the data cannot be downloaded, or the Parquet
                file cannot be written.
            RuntimeError: if a downloaded file does not have the
                expected SHA-256 digest, if ``download`` is ``False``
                and the dataset is not available, if the data does not
                pass the checks of ``download``, or if its Parquet file
                cannot be read or does not pass them.

        Example:
            ```pycon
            >>> from xaidata.datasets import get_dataset_class
            >>> raw = get_dataset_class("fico_heloc")(data_dir="~/data").fetch()  # doctest: +SKIP

            ```
        """
        if force and not download:
            msg = "force=True downloads the data, so it cannot be used with download=False"
            raise ValueError(msg)
        if download:
            self.download(force=force)
        return self.load()

    def _read_cache(self) -> tuple[CheckReport, pl.DataFrame | None]:
        r"""Read the Parquet file and check its data.

        It is the only way the file is read, so ``load`` refuses exactly
        what ``check`` reports as failed.

        Returns:
            The report, whose first result is ``readable file``, and the
                frame, ``None`` if the file cannot be read.

        Raises:
            RuntimeError: if the dataset is not on the disk.

        Example:
            ```pycon
            >>> from xaidata.datasets import get_dataset_class
            >>> report, frame = get_dataset_class("fico_heloc")(
            ...     data_dir="~/data"
            ... )._read_cache()  # doctest: +SKIP

            ```
        """
        if not self.is_downloaded():
            msg = f"The dataset {self.info.name!r} is not in {self.path}: call download first"
            raise RuntimeError(msg)
        try:
            frame = pl.read_parquet(self.cache_path)
        # A damaged file can make ``polars`` panic, which is not an ``Exception``.
        except (OSError, pl.exceptions.PolarsError, pl.exceptions.PanicException) as error:
            # The message of the error is not used: it can show a value of the data.
            detail = f"cannot read {self.cache_path.name}: {type(error).__name__}"
            result = CheckResult("readable file", passed=False, detail=detail)
            return CheckReport(self.info.name, (result,)), None
        report = check_frame(frame, self.info)
        results = (CheckResult("readable file", passed=True), *report.results)
        return replace(report, results=results), frame

    @abstractmethod
    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Build the frame of the dataset.

        Args:
            paths: The path of each downloaded file, indexed by its
                filename. The files are deleted after the method returns.

        Returns:
            The frame, with the columns of ``info.columns``, in any order:
                they are sorted by name before the frame is checked.

        Example:
            ```pycon
            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> import polars as pl
            >>> from xaidata.core import BaseDataset, Column, DatasetInfo, RemoteFile
            >>> class ToyDataset(BaseDataset):
            ...     info = DatasetInfo(
            ...         name="toy", license="CC0 1.0", columns={"x": Column(pl.Int64, "numerical")}
            ...     )
            ...     files = (
            ...         RemoteFile("data.csv", url="https://example.com/data.csv", sha256="0" * 64),
            ...     )
            ...
            ...     def read(self, paths):
            ...         return pl.read_csv(paths["data.csv"], schema=self.info.schema)
            >>> with TemporaryDirectory() as directory:
            ...     path = Path(directory) / "data.csv"
            ...     _ = path.write_text("x\n1\n")
            ...     frame = ToyDataset(data_dir=directory).read({"data.csv": path})
            ...
            >>> frame.rows()
            [(1,)]

            ```
        """
