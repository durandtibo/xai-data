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
    "ColumnRole",
    "ColumnType",
    "CompasDataset",
    "CreditCardFraudDataset",
    "FicoHelocDataset",
    "Metadata",
    "RawData",
    "RemoteFile",
    "TaskType",
    "fetch_california_housing",
    "fetch_compas",
    "fetch_credit_card_fraud",
    "fetch_dataset",
    "fetch_fico_heloc",
    "get_data_dir",
    "list_datasets",
    "replace_missing_values",
    "show_overview",
]

from xaidata.datasets.base import BaseDataset, RawData, RemoteFile, get_data_dir
from xaidata.datasets.california import (
    CaliforniaHousingDataset,
    fetch_california_housing,
)
from xaidata.datasets.compas import CompasDataset, fetch_compas
from xaidata.datasets.credit import CreditCardFraudDataset, fetch_credit_card_fraud
from xaidata.datasets.fico import FicoHelocDataset, fetch_fico_heloc
from xaidata.datasets.metadata import ColumnRole, ColumnType, Metadata, TaskType
from xaidata.datasets.missing import replace_missing_values
from xaidata.datasets.overview import show_overview
from xaidata.datasets.registry import fetch_dataset, list_datasets
