r"""Contain the registry of the datasets, the loading of a dataset by
name and the overview of the datasets.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = [
    "fetch_dataset",
    "get_dataset_class",
    "list_datasets",
    "register_dataset",
    "show_overview",
]

import inspect
from typing import TYPE_CHECKING

from coola.registry import Registry
from coola.validation import validate_in
from rich.console import Console

from xaidata.core.base import BaseDataset
from xaidata.core.display import make_overview
from xaidata.datasets.california import CaliforniaHousingDataset
from xaidata.datasets.compas import CompasDataset
from xaidata.datasets.credit import CreditCardFraudDataset
from xaidata.datasets.fico import FicoHelocDataset

if TYPE_CHECKING:
    from pathlib import Path

    from xaidata.core.raw import RawData

# The name of each dataset and its class.
_REGISTRY: Registry[str, type[BaseDataset]] = Registry(
    {
        cls.validate_info(): cls
        for cls in (
            CaliforniaHousingDataset,
            CompasDataset,
            CreditCardFraudDataset,
            FicoHelocDataset,
        )
    }
)


def register_dataset(cls: type[BaseDataset], *, exist_ok: bool = False) -> None:
    r"""Register a dataset, so it can be used by its name.

    The dataset is then listed by ``list_datasets``, loaded by
    ``fetch_dataset`` and shown by ``show_overview``. The registration
    lasts as long as the process.

    Args:
        cls: The class of the dataset. It is registered under its
            ``info.name``.
        exist_ok: If ``True``, a dataset registered under the same name
            is replaced.

    Raises:
        TypeError: if ``cls`` is not a subclass of ``BaseDataset``, or
            is abstract, for example without ``read``.
        coola.registry.AlreadyRegisteredError: if a dataset is already
            registered under the name and ``exist_ok`` is ``False``.
        ValueError: if ``cls`` does not declare what a dataset needs,
            see ``BaseDataset.validate_info``.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import BaseDataset, Column, DatasetInfo, RemoteFile
        >>> from xaidata.datasets import register_dataset
        >>> class ToyDataset(BaseDataset):
        ...     info = DatasetInfo(
        ...         name="toy",
        ...         license="CC0 1.0",
        ...         targets=("y",),
        ...         columns={"x": Column(pl.Float64), "y": Column(pl.Int64)},
        ...     )
        ...     files = (RemoteFile("data.csv", url="https://example.com/data.csv", sha256="0" * 64),)
        ...     def read(self, paths):
        ...         return pl.DataFrame({"x": [1.0], "y": [0]})
        ...
        >>> register_dataset(ToyDataset, exist_ok=True)

        ```
    """
    if not (isinstance(cls, type) and issubclass(cls, BaseDataset)) or inspect.isabstract(cls):
        msg = f"Cannot register {cls!r}: it must be a subclass of BaseDataset that implements read"
        raise TypeError(msg)
    _REGISTRY.register(cls.validate_info(), cls, exist_ok=exist_ok)


def get_dataset_class(name: str) -> type[BaseDataset]:
    r"""Return the class of a dataset.

    Args:
        name: The name of the dataset, see ``list_datasets``.

    Returns:
        The class.

    Raises:
        ValueError: if the name is unknown.

    Example:
        ```pycon
        >>> from xaidata.datasets import get_dataset_class
        >>> get_dataset_class("compas").__name__
        'CompasDataset'

        ```
    """
    validate_in(name, list_datasets(), name="name")
    return _REGISTRY[name]


def list_datasets() -> tuple[str, ...]:
    r"""Return the names of the datasets.

    Returns:
        The names that ``fetch_dataset`` accepts, sorted.

    Example:
        ```pycon
        >>> from xaidata.datasets import list_datasets
        >>> "fico_heloc" in list_datasets()
        True

        ```
    """
    return tuple(sorted(_REGISTRY.keys()))


def fetch_dataset(
    name: str,
    *,
    data_dir: Path | str | None = None,
    download: bool = True,
    force: bool = False,
    progress: bool = True,
) -> RawData:
    r"""Load a dataset by name, after downloading it if it is not
    available.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        name: The name of the dataset, see ``list_datasets``.
        data_dir: The directory of the datasets, see ``get_data_dir``.
        download: If ``False``, nothing is downloaded.
        force: If ``True``, the data is downloaded and the Parquet file
            written again, for example after it was damaged.
        progress: If ``True``, an interactive session shows the progress
            of a download on the standard error.

    Returns:
        The dataset.

    Raises:
        ValueError: if the name is unknown, if ``force`` is ``True``
            and ``download`` is ``False``, or if ``data_dir`` is not a
            valid directory, see ``get_data_dir``.
        MissingPackageError: if an optional package that is needed is
            not installed.
        OSError: if the data cannot be downloaded, or the Parquet file
            cannot be written.
        RuntimeError: if a downloaded file does not have the expected
            content, if ``download`` is ``False`` and the dataset is not
            available, if the data does not pass the checks, or if its
            Parquet file cannot be read, see ``BaseDataset.fetch``.

    Example:
        ```pycon
        >>> from xaidata.datasets import fetch_dataset
        >>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP

        ```
    """
    dataset = get_dataset_class(name)(data_dir=data_dir)
    return dataset.fetch(download=download, force=force, progress=progress)


def show_overview(*, console: Console | None = None) -> None:
    r"""Print the overview of the registered datasets, see
    ``make_overview``.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        console: The ``rich`` console where the overview is printed.
            ``None`` means a new console on the standard output.

    Example:
        ```pycon
        >>> from io import StringIO
        >>> from rich.console import Console
        >>> from xaidata.datasets import show_overview
        >>> show_overview(console=Console(file=StringIO()))

        ```
    """
    console = console or Console()
    console.print(make_overview(get_dataset_class(name).info for name in list_datasets()))
