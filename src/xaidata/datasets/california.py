r"""Contain the California Housing dataset.

It has the block groups of the 1990 California census of Pace and Barry,
Sparse Spatial Autoregressions (1997). It is used to evaluate NAMs, for
example by Agarwal et al. (
https://arxiv.org/pdf/2004.13912).
It is downloaded with
``sklearn.datasets.fetch_california_housing``.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = ["CaliforniaHousingDataset"]

import importlib
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import polars as pl

from xaidata.datasets.base import BaseDataset
from xaidata.datasets.info import Column, ColumnType, DatasetInfo
from xaidata.utils.imports import check_sklearn

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


class CaliforniaHousingDataset(BaseDataset):
    r"""The California Housing dataset.

    It has 20640 block groups and 8 numerical features. The target
    ``MedHouseVal`` is the median house value, in units of 100,000
    dollars. The columns are the ones of scikit-learn, which derives
    some features from the census values (for example the average
    number of rooms per household), and the rows are in its order.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from xaidata.datasets import CaliforniaHousingDataset
        >>> dataset = CaliforniaHousingDataset()
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    info = DatasetInfo(
        name="california_housing",
        license=(
            "No license declared by StatLib, the original host. The licenses of mirrors are not "
            "from the authors."
        ),
        targets=("MedHouseVal",),
        columns={
            name: Column(pl.Float64, ColumnType.NUMERICAL)
            for name in (
                "MedInc",
                "HouseAge",
                "AveRooms",
                "AveBedrms",
                "Population",
                "AveOccup",
                "Latitude",
                "Longitude",
                "MedHouseVal",
            )
        },
        num_rows=20640,
        source="sklearn.datasets.fetch_california_housing",
    )

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Download the data with scikit-learn.

        The cache of scikit-learn is in a temporary directory, which is
        deleted.

        Args:
            paths: Not used, the dataset has no file.

        Returns:
            The features and the target, as ``Float64`` columns.

        Raises:
            MissingPackageError: if ``scikit-learn`` is not installed.
            OSError: if the dataset cannot be downloaded.
        """
        del paths  # The dataset has no file.
        check_sklearn()
        datasets = importlib.import_module("sklearn.datasets")
        with TemporaryDirectory(dir=self.path) as data_home:
            bunch = datasets.fetch_california_housing(data_home=data_home)
        columns = {name: bunch.data[:, i] for i, name in enumerate(bunch.feature_names)}
        columns[self.info.targets[0]] = bunch.target
        return pl.DataFrame(columns)
