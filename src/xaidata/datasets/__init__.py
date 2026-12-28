r"""Contain the real-world datasets and the interface to download and
load them.

The information that ``xaidata`` gives about a dataset (its license,
source, terms of use and description) is provided for convenience only.
It may be inaccurate, incomplete or out of date, and it is not legal
advice. The original source is the reference: before you use a dataset,
read its current license, terms and documentation, and make sure that
they allow your use case.
"""

from __future__ import annotations

__all__ = [
    "BaseDataset",
    "CaliforniaHousingDataset",
    "Column",
    "ColumnRole",
    "ColumnType",
    "CompasDataset",
    "CreditCardFraudDataset",
    "DatasetInfo",
    "FicoHelocDataset",
    "RawData",
    "RemoteFile",
    "TaskType",
    "fetch_dataset",
    "get_data_dir",
    "get_dataset_class",
    "list_datasets",
    "register_dataset",
    "replace_missing_values",
    "show_overview",
]

from xaidata.datasets.base import BaseDataset, RemoteFile, get_data_dir
from xaidata.datasets.california import CaliforniaHousingDataset
from xaidata.datasets.compas import CompasDataset
from xaidata.datasets.credit import CreditCardFraudDataset
from xaidata.datasets.fico import FicoHelocDataset
from xaidata.datasets.info import (
    Column,
    ColumnRole,
    ColumnType,
    DatasetInfo,
    TaskType,
)
from xaidata.datasets.missing import replace_missing_values
from xaidata.datasets.overview import show_overview
from xaidata.datasets.raw import RawData
from xaidata.datasets.registry import (
    fetch_dataset,
    get_dataset_class,
    list_datasets,
    register_dataset,
)
