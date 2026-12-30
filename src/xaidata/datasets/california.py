r"""Contain the California Housing dataset.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.

References:
- scikit-learn: https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset
- Descriptions of the columns: https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/descr/california_housing.rst
- Agarwal et al.: https://arxiv.org/pdf/2004.13912
"""

from __future__ import annotations

__all__ = ["CaliforniaHousingDataset"]

import tarfile
from typing import TYPE_CHECKING, ClassVar

import polars as pl

from xaidata.core.base import BaseDataset, RemoteFile
from xaidata.core.info import Column, ColumnType, DatasetInfo
from xaidata.utils.csv import read_csv

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


FILENAME = "cal_housing.tgz"
URL = "https://ndownloader.figshare.com/files/5976036"
SHA256 = "aaa5c9a6afe2225cc2aed2723682ae403280c4a3695a2ddda4ffb5d8215ea681"
MEMBER = "CaliforniaHousing/cal_housing.data"
TARGET_NAME = "MedHouseVal"
# The columns of the file, which has no header, in its order.
RAW_COLUMNS = (
    "longitude",
    "latitude",
    "housingMedianAge",
    "totalRooms",
    "totalBedrooms",
    "population",
    "households",
    "medianIncome",
    "medianHouseValue",
)
# The description of each column, after the one of scikit-learn (see the module docstring).
DESCRIPTIONS = {
    "MedInc": "Median income in the block group.",
    "HouseAge": "Median age of the houses in the block group.",
    "AveRooms": "Mean number of rooms of a household.",
    "AveBedrms": "Mean number of bedrooms of a household.",
    "Population": "Number of people living in the block group.",
    "AveOccup": "Mean number of people in a household.",
    "Latitude": "Latitude of the block group.",
    "Longitude": "Longitude of the block group.",
    TARGET_NAME: "Median house value, in hundreds of thousands of dollars.",
}


class CaliforniaHousingDataset(BaseDataset):
    r"""The California Housing dataset.

    It has the block groups of the 1990 California census of Pace and
    Barry, Sparse Spatial Autoregressions (1997), and is used to
    evaluate NAMs, for example by Agarwal et al. It is downloaded from
    the archive that scikit-learn uses, and derived as scikit-learn does
    (see ``URL``). The descriptions of the columns follow the ones of
    scikit-learn.

    The features are numerical: ``MedInc``, ``HouseAge``, ``AveRooms``,
    ``AveBedrms``, ``Population``, ``AveOccup``, ``Latitude`` and
    ``Longitude``. The target ``MedHouseVal`` is the median house value,
    in units of 100,000 dollars. The columns are the ones of
    scikit-learn, which derives some features from the census values
    (for example the average number of rooms per household). The rows
    are sorted by all the columns, see ``RawData``, not in the order of
    the file.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from xaidata.datasets import CaliforniaHousingDataset
        >>> dataset = CaliforniaHousingDataset(data_dir="~/data")
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    info: ClassVar[DatasetInfo] = DatasetInfo(
        name="california_housing",
        source="http://lib.stat.cmu.edu/datasets/",
        license=(
            "No license declared by StatLib, the original host. The licenses of mirrors are not "
            "from the authors."
        ),
        targets=(TARGET_NAME,),
        columns={
            name: Column(pl.Float64, ColumnType.NUMERICAL, description=description)
            for name, description in DESCRIPTIONS.items()
        },
        num_rows=20640,
    )
    files: ClassVar[tuple[RemoteFile, ...]] = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Read the census values in the archive and derive the
        features.

        The archive is read in memory: nothing is extracted to the disk.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The features and the target, as ``Float64`` columns.

        Raises:
            KeyError: if the archive does not have the data file.
            RuntimeError: if the data file of the archive is not a file.
            polars.exceptions.ComputeError: if a value is not a number.
            polars.exceptions.SchemaError: if the first line does not
                have one value per column.

        Example:
            ```pycon
            >>> import tarfile
            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from xaidata.datasets import CaliforniaHousingDataset
            >>> with TemporaryDirectory() as directory:
            ...     data = Path(directory) / "cal_housing.data"
            ...     _ = data.write_text("-122.0,37.0,41.0,880.0,129.0,322.0,100.0,8.3,450000.0\n")
            ...     path = Path(directory) / "cal_housing.tgz"
            ...     with tarfile.open(path, mode="w:gz") as archive:
            ...         archive.add(data, arcname="CaliforniaHousing/cal_housing.data")
            ...     dataset = CaliforniaHousingDataset(data_dir=directory)
            ...     frame = dataset.read({"cal_housing.tgz": path})
            ...
            >>> frame.select("AveRooms", "MedHouseVal").rows()
            [(8.8, 4.5)]

            ```
        """
        with tarfile.open(paths[FILENAME], mode="r:gz") as archive:
            member = archive.extractfile(MEMBER)
            if member is None:
                msg = f"{MEMBER!r} of {FILENAME!r} is not a file"
                raise RuntimeError(msg)
            content = member.read()
        census = read_csv(content, dict.fromkeys(RAW_COLUMNS, pl.Float64), has_header=False)
        households = pl.col("households")
        # The divisor is a column of the frame's length: ``polars`` optimises a division by a
        # scalar, even inside an expression, and the last bit of many values then differs from
        # the one of scikit-learn.
        divisor = pl.repeat(100_000.0, census.height, eager=True)
        return census.select(
            pl.col("medianIncome").alias("MedInc"),
            pl.col("housingMedianAge").alias("HouseAge"),
            (pl.col("totalRooms") / households).alias("AveRooms"),
            (pl.col("totalBedrooms") / households).alias("AveBedrms"),
            pl.col("population").alias("Population"),
            (pl.col("population") / households).alias("AveOccup"),
            pl.col("latitude").alias("Latitude"),
            pl.col("longitude").alias("Longitude"),
            (census["medianHouseValue"] / divisor).alias(TARGET_NAME),
        )
