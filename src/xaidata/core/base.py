r"""Contain the common interface of the datasets."""

from __future__ import annotations

__all__ = ["BaseDataset", "RemoteFile"]

import re
from abc import ABC, abstractmethod
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, ClassVar

import polars as pl
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from xaidata.core.check import check_frame
from xaidata.core.data_dir import get_data_dir
from xaidata.core.raw import RawData
from xaidata.utils.download import download_file

if TYPE_CHECKING:
    from collections.abc import Mapping

    from xaidata.core.info import DatasetInfo


_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")


@dataclass(frozen=True)
class RemoteFile:
    r"""A file of a dataset that can be downloaded.

    Args:
        filename: The name of the file, without any directory.
        url: The URL of the file.
        sha256: The SHA-256 digest of the file, 64 hexadecimal
            characters. It is stored in lower case.

    Raises:
        ValueError: if ``filename`` is not a plain file name or
            ``sha256`` is not a SHA-256 digest.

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
    Parquet file, the only file that stays on the disk.

    A child class sets the class attributes ``info``, the declaration
    of the dataset, and ``files``, the files to download, and
    implements ``read``. A dataset that comes from a library has no
    file: its ``read`` downloads the data, and its ``info`` gives the
    ``source``. The options specific to a dataset are arguments of its
    constructor.

    The ``info`` needs a ``name``, the name of the directory of the
    dataset, and ``columns``, each with its ``dtype``. It also has the
    ``license``, given for information only: a child class states what
    is known about it, and the user checks the original source.

    The files that ``read`` receives are deleted after it returns.

    A child class increments ``info.version`` when the frame it builds
    changes, so that an old Parquet file is not used.

    ``download`` does not save, and ``load`` rejects, a frame that does
    not have the columns and types of ``info.columns``, has no row, has
    a null in a target or does not have ``info.num_rows`` rows, if it is
    declared.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.
            The files are stored in its subdirectory of the name of the
            dataset.

    Raises:
        ValueError: if the class has no ``info``, if ``info`` has no
            name, no columns or a column without ``dtype``, or if two
            files have the same name.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import BaseDataset, Column, DatasetInfo
        >>> class ToyDataset(BaseDataset):
        ...     info = DatasetInfo(
        ...         name="toy",
        ...         license="CC0 1.0",
        ...         targets=("y",),
        ...         columns={"x": Column(pl.Float64, "numerical"), "y": Column(pl.Int64)},
        ...     )
        ...     def read(self, paths):
        ...         return pl.DataFrame({"x": [1.0], "y": [0]})
        ...
        >>> ToyDataset(data_dir="/tmp/datasets").cache_path.name
        'data-v1.parquet'

        ```
    """

    info: ClassVar[DatasetInfo]
    files: ClassVar[tuple[RemoteFile, ...]] = ()

    def __init__(self, *, data_dir: Path | str | None = None) -> None:
        self.path = get_data_dir(data_dir) / self.check_info()

    @classmethod
    def check_info(cls) -> str:
        r"""Check that ``info`` and ``files`` declare what a dataset
        needs.

        Returns:
            The name of the dataset.

        Raises:
            ValueError: if the class has no ``info``, if ``info`` has no
                name, no columns or a column without ``dtype``, or if two
                files have the same name.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import BaseDataset, Column, DatasetInfo
            >>> class ToyDataset(BaseDataset):
            ...     info = DatasetInfo(name="toy", license="CC0 1.0", columns={"x": Column(pl.Int64)})
            ...     def read(self, paths):
            ...         return pl.DataFrame({"x": [1]})
            ...
            >>> ToyDataset.check_info()
            'toy'

            ```
        """
        if not hasattr(cls, "info"):
            msg = f"{cls.__qualname__} has no info: set info = DatasetInfo(...)"
            raise ValueError(msg)
        if cls.info.name is None:
            msg = f"{cls.__qualname__}.info has no name: set DatasetInfo(name=...)"
            raise ValueError(msg)
        if not cls.info.columns:
            msg = f"The dataset {cls.info.name!r} declares no column: set DatasetInfo(columns=...)"
            raise ValueError(msg)
        for name, column in cls.info.columns.items():
            if column.dtype is None:
                msg = f"The column {name!r} of {cls.info.name!r} has no dtype: set Column(dtype)"
                raise ValueError(msg)
        filenames = [file.filename for file in cls.files]
        if len(set(filenames)) != len(filenames):
            msg = f"The files of {cls.info.name!r} have the same name: {filenames}"
            raise ValueError(msg)
        return cls.info.name

    def __repr__(self) -> str:
        return f"{type(self).__qualname__}(path={self.path})"

    @property
    def cache_path(self) -> Path:
        r"""The path of the Parquet file of the dataset.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import BaseDataset, Column, DatasetInfo
            >>> class ToyDataset(BaseDataset):
            ...     info = DatasetInfo(name="toy", license="CC0 1.0", columns={"x": Column(pl.Int64)})
            ...     def read(self, paths):
            ...         return pl.DataFrame({"x": [1]})
            ...
            >>> ToyDataset().cache_path.name
            'data-v1.parquet'

            ```
        """
        return self.path / f"data-v{self.info.version}.parquet"

    def is_downloaded(self) -> bool:
        r"""Indicate if the dataset is on the disk.

        Returns:
            ``True`` if the Parquet file exists.
        """
        return self.cache_path.is_file()

    def download(self, *, force: bool = False, progress: bool = True) -> None:
        r"""Download the dataset and save it in its Parquet file, if it
        does not exist.

        The data is checked before it is saved: it matches the columns of
        ``info``, has at least one row, no null in a target and
        ``info.num_rows`` rows if it is declared.

        Args:
            force: If ``True``, the data is downloaded and the Parquet
                file written again.
            progress: If ``True``, an interactive session shows the
                progress of the download on the standard error.

        Raises:
            MissingPackageError: if an optional package that is needed is
                not installed.
            OSError: if the data cannot be downloaded.
            RuntimeError: if a downloaded file does not have the
                expected SHA-256 digest (it is not saved), or if the data
                does not pass the checks (the Parquet file is not
                written).
        """
        if not force and self.is_downloaded():
            return
        self.path.mkdir(parents=True, exist_ok=True)
        console = Console(stderr=True) if progress else None
        # The files of the source are deleted with the directory, even after an error.
        with TemporaryDirectory(dir=self.path) as directory:
            paths = {file.filename: Path(directory) / file.filename for file in self.files}
            for file in self.files:
                download_file(file.url, paths[file.filename], sha256=file.sha256, console=console)
            # A dataset without file is downloaded by its ``read``, which reports no size.
            with nullcontext() if self.files else self._show_spinner(console):
                frame = self.read(paths)
            check_frame(frame, self.info)
            # The file is moved in place once complete, so a partial one is never loaded.
            path = Path(directory) / self.cache_path.name
            frame.write_parquet(path)
            path.replace(self.cache_path)

    def _show_spinner(self, console: Console | None) -> Progress:
        r"""Make a spinner with the name of the dataset.

        Args:
            console: The console where the spinner is shown, if it is
                interactive. ``None`` means no spinner.

        Returns:
            The display, shown while it is used as a context manager.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import BaseDataset, Column, DatasetInfo
            >>> class ToyDataset(BaseDataset):
            ...     info = DatasetInfo(name="toy", license="CC0 1.0", columns={"x": Column(pl.Int64)})
            ...     def read(self, paths):
            ...         return pl.DataFrame({"x": [1]})
            ...
            >>> with ToyDataset()._show_spinner(None):
            ...     pass
            ...

            ```
        """
        spinner = Progress(
            SpinnerColumn(),
            TextColumn("{task.description}", markup=False),
            console=console,
            disable=console is None or not console.is_interactive,
            redirect_stdout=False,
        )
        spinner.add_task(f"downloading {self.info.name}", total=None)
        return spinner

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
            msg = f"The dataset {self.info.name!r} is not in {self.path}: call download first"
            raise RuntimeError(msg)
        try:
            frame = pl.read_parquet(self.cache_path)
        except pl.exceptions.PolarsError as error:
            msg = f"Cannot read {self.cache_path}: call download(force=True) to build it again"
            raise RuntimeError(msg) from error
        try:
            check_frame(frame, self.info)
        except RuntimeError as error:
            msg = f"{self.cache_path} is out of date: call download(force=True) to build it again"
            raise RuntimeError(msg) from error
        source = self.info.source or ", ".join(file.url for file in self.files) or None
        return RawData(frame, replace(self.info, source=source))

    def fetch(self, *, download: bool = True, progress: bool = True) -> RawData:
        r"""Load the dataset, after downloading it if it is not
        available.

        Args:
            download: If ``False``, nothing is downloaded and the
                dataset is only loaded from the disk, like ``load``.
            progress: If ``True``, an interactive session shows the
                progress of a download on the standard error.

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
        """
        if download:
            self.download(progress=progress)
        return self.load()

    @abstractmethod
    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Build the frame of the dataset.

        Args:
            paths: The path of each downloaded file, indexed by its
                filename. The files are deleted after the method returns.

        Returns:
            The frame, with the columns of ``info.columns``.
        """
