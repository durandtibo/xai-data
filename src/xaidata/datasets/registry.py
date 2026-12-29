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
import logging
from typing import TYPE_CHECKING

from coola.registry import Registry
from coola.validation import validate_in

from xaidata.core.base import BaseDataset
from xaidata.core.display import make_overview
from xaidata.datasets.california import CaliforniaHousingDataset
from xaidata.datasets.compas import CompasDataset
from xaidata.datasets.credit import CreditCardFraudDataset
from xaidata.datasets.fico import FicoHelocDataset

if TYPE_CHECKING:
    from pathlib import Path

    from xaidata.core.raw import RawData

logger: logging.Logger = logging.getLogger(__name__)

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


def show_overview() -> None:
    r"""Log the overview of the registered datasets, see
    ``make_overview``.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    The overview is logged at the ``INFO`` level, as one record, so
    nothing is shown if ``logging`` is not configured.

    Example:
        ```pycon
        >>> from xaidata.datasets import show_overview
        >>> show_overview()

        ```
    """
    logger.info("\n%s", make_overview(get_dataset_class(name).info for name in list_datasets()))
