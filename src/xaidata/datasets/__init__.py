r"""Contain the real-world datasets and the functions to load them by
name.

The interface of a dataset and what is needed to define a new one are in
``xaidata.core``.

The information that ``xaidata`` gives about a dataset (its license,
source, terms of use and description) is provided for convenience only.
It may be inaccurate, incomplete or out of date, and it is not legal
advice. The original source is the reference: before you use a dataset,
read its current license, terms and documentation, and make sure that
they allow your use case.
"""

from __future__ import annotations

__all__ = [
    "AbaloneDataset",
    "AdultDataset",
    "BankMarketingDataset",
    "BikeSharingDataset",
    "CaliforniaHousingDataset",
    "CommunitiesAndCrimeDataset",
    "CompasDataset",
    "CovertypeDataset",
    "CreditCardFraudDataset",
    "FicoHelocDataset",
    "Support2Dataset",
    "WineQualityDataset",
    "download_datasets",
    "fetch_dataset",
    "get_dataset_class",
    "get_dataset_info",
    "list_datasets",
    "register_dataset",
]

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
from xaidata.datasets.registry import (
    download_datasets,
    fetch_dataset,
    get_dataset_class,
    get_dataset_info,
    list_datasets,
    register_dataset,
)
from xaidata.datasets.support2 import Support2Dataset
from xaidata.datasets.wine_quality import WineQualityDataset
