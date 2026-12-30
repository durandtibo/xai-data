r"""Contain the registry of the datasets and the loading of a dataset by
name.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = [
    "download_datasets",
    "fetch_dataset",
    "get_dataset_class",
    "get_dataset_info",
    "list_datasets",
    "register_dataset",
    "resolve_names",
]

import inspect
import logging
from collections.abc import Iterable
from typing import TYPE_CHECKING

from coola.registry import Registry
from coola.validation import validate_in, validate_isinstance

from xaidata.core.base import BaseDataset
from xaidata.datasets.abalone import AbaloneDataset
from xaidata.datasets.adult import AdultDataset
from xaidata.datasets.bank_marketing import BankMarketingDataset
from xaidata.datasets.bike_sharing import BikeSharingDataset
from xaidata.datasets.california import CaliforniaHousingDataset
from xaidata.datasets.communities_and_crime import CommunitiesAndCrimeDataset
from xaidata.datasets.compas import CompasDataset
from xaidata.datasets.covertype import CovertypeDataset
from xaidata.datasets.credit import CreditCardFraudDataset
from xaidata.datasets.fico import FicoHelocDataset
from xaidata.datasets.support2 import Support2Dataset
from xaidata.datasets.wine_quality import WineQualityDataset

if TYPE_CHECKING:
    from pathlib import Path

    from xaidata.core.info import DatasetInfo
    from xaidata.core.raw import RawData

logger: logging.Logger = logging.getLogger(__name__)

# The name of each dataset and its class.
_REGISTRY: Registry[str, type[BaseDataset]] = Registry(
    {
        cls.validate_info(): cls
        for cls in (
            AbaloneDataset,
            AdultDataset,
            BankMarketingDataset,
            BikeSharingDataset,
            CaliforniaHousingDataset,
            CommunitiesAndCrimeDataset,
            CompasDataset,
            CovertypeDataset,
            CreditCardFraudDataset,
            FicoHelocDataset,
            Support2Dataset,
            WineQualityDataset,
        )
    }
)


def register_dataset(cls: type[BaseDataset], *, exist_ok: bool = False) -> None:
    r"""Register a dataset, so it can be used by its name.

    The dataset is then listed by ``list_datasets``, loaded by
    ``fetch_dataset`` and part of the default catalog of
    ``xaidata.display``. The registration lasts as long as the process.

    Args:
        cls: The class of the dataset. It is registered under its
            ``info.name``.
        exist_ok: If ``True``, a dataset registered under the same name
            is replaced. The name of the Parquet file does not depend on
            the class, so a class with the same ``name``, ``version``
            and ``files`` loads the file that the replaced one built: use
            another ``name`` or ``version``, or ``force=True``.

    Raises:
        TypeError: if ``cls`` is not a subclass of ``BaseDataset``, is
            abstract, for example without ``read``, or has an ``info``
            or ``files`` of the wrong type, see
            ``BaseDataset.validate_info``, or if ``exist_ok`` is not a
            ``bool``.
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
        >>> register_dataset(ToyDataset, exist_ok=True)

        ```
    """
    if not (isinstance(cls, type) and issubclass(cls, BaseDataset)) or inspect.isabstract(cls):
        msg = f"Cannot register {cls!r}: it must be a subclass of BaseDataset that implements read"
        raise TypeError(msg)
    validate_isinstance(exist_ok, bool, name="exist_ok")
    name = cls.validate_info()
    _REGISTRY.register(name, cls, exist_ok=exist_ok)
    logger.debug("Registered dataset %r: %s", name, cls.__qualname__)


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


def get_dataset_info(name: str) -> DatasetInfo:
    r"""Return what a dataset declares.

    No data directory is needed, and nothing is downloaded or read.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        name: The name of the dataset, see ``list_datasets``.

    Returns:
        The declaration.

    Raises:
        ValueError: if the name is unknown.

    Example:
        ```pycon
        >>> from xaidata.datasets import get_dataset_info
        >>> get_dataset_info("compas").targets
        ('two_year_recid',)

        ```
    """
    return get_dataset_class(name).info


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


def resolve_names(names: Iterable[str] | None = None) -> tuple[str, ...]:
    r"""Return the names of the datasets that a function of several
    datasets uses.

    Args:
        names: The names of the datasets, see ``list_datasets``.
            ``None`` means all the registered ones.

    Returns:
        The names, in the order of ``names``, each one once. The
            registered ones are sorted.

    Raises:
        TypeError: if ``names`` is a ``str`` or is not an iterable, or
            if a name is not a ``str``.
        ValueError: if a name is unknown.

    Example:
        ```pycon
        >>> from xaidata.datasets.registry import resolve_names
        >>> resolve_names(["fico_heloc", "compas", "fico_heloc"])
        ('fico_heloc', 'compas')

        ```
    """
    if names is None:
        return list_datasets()
    if isinstance(names, str):
        msg = f"names must be several names, not a str: use [{names!r}]"
        raise TypeError(msg)
    validate_isinstance(names, Iterable, name="names")
    # A generator can be read only once.
    names = tuple(names)
    # Before the names are hashed, which a list, for example, cannot be.
    for name in names:
        validate_isinstance(name, str, name="name")
    names = tuple(dict.fromkeys(names))
    for name in names:
        validate_in(name, list_datasets(), name="name")
    return names


def fetch_dataset(
    name: str,
    *,
    data_dir: Path | str | None = None,
    download: bool = True,
    force: bool = False,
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

    Returns:
        The dataset.

    Raises:
        TypeError: if ``download`` or ``force`` is not a ``bool``
            (nothing is downloaded).
        ValueError: if the name is unknown, if ``force`` is ``True``
            and ``download`` is ``False``, if ``data_dir`` is ``None``
            and ``XAI_DATA_DIR`` is not defined, if ``data_dir`` is not a
            valid directory, see ``get_data_dir``, or if the URL of a
            file of the dataset is not a URL.
        OSError: if the data cannot be downloaded, or the Parquet file
            cannot be written.
        RuntimeError: if a downloaded file does not have the expected
            content, if ``download`` is ``False`` and the dataset is not
            available, if the data does not pass the checks, or if its
            Parquet file cannot be read, see ``BaseDataset.fetch``.

    Example:
        ```pycon
        >>> from xaidata.datasets import fetch_dataset
        >>> raw = fetch_dataset("fico_heloc", data_dir="~/data")  # doctest: +SKIP

        ```
    """
    dataset = get_dataset_class(name)(data_dir=data_dir)
    return dataset.fetch(download=download, force=force)


def download_datasets(
    names: Iterable[str] | None = None,
    *,
    data_dir: Path | str | None = None,
    force: bool = False,
) -> None:
    r"""Download several datasets, without loading them.

    The datasets are downloaded one after the other. One that is
    already on the disk is skipped, unless ``force`` is ``True``. The
    first error stops the downloads: the datasets saved before it stay
    on the disk, so calling the function again does not download them
    again.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        names: The names of the datasets, see ``list_datasets``.
            ``None`` means all the registered datasets. A name given
            twice is downloaded once.
        data_dir: The directory of the datasets, see ``get_data_dir``.
        force: If ``True``, the data is downloaded and the Parquet files
            written again.

    Raises:
        TypeError: if ``names`` is a ``str`` or is not an iterable, or
            if ``force`` is not a ``bool`` (nothing is downloaded).
        ValueError: if a name is unknown (nothing is downloaded), if
            ``data_dir`` is ``None`` and ``XAI_DATA_DIR`` is not
            defined, if ``data_dir`` is not a valid directory, see
            ``get_data_dir``, or if the URL of a file is not a URL.
        OSError: if the data cannot be downloaded, or a Parquet file
            cannot be written.
        RuntimeError: if a downloaded file does not have the expected
            content, or if the data does not pass the checks, see
            ``BaseDataset.download``.

    Example:
        ```pycon
        >>> from xaidata.datasets import download_datasets
        >>> download_datasets(data_dir="~/data")  # doctest: +SKIP
        >>> download_datasets(["compas", "fico_heloc"], data_dir="~/data")  # doctest: +SKIP

        ```
    """
    # Checked here too: there may be no dataset to download.
    validate_isinstance(force, bool, name="force")
    # Every name is checked before the first download.
    for name in resolve_names(names):
        get_dataset_class(name)(data_dir=data_dir).download(force=force)
