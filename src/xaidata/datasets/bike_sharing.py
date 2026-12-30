r"""Contain the Bike Sharing dataset, by hour.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.

References:
- UCI: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
"""

from __future__ import annotations

__all__ = ["BikeSharingDataset"]

from typing import TYPE_CHECKING, ClassVar

import polars as pl

from xaidata.core.base import BaseDataset, RemoteFile
from xaidata.core.info import Column, DatasetInfo
from xaidata.utils.archive import read_zip_member
from xaidata.utils.csv import read_csv

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


FILENAME = "bike_sharing_dataset.zip"
URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SHA256 = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"
MEMBER = "hour.csv"
TARGET_NAME = "cnt"


class BikeSharingDataset(BaseDataset):
    r"""The Bike Sharing dataset of UCI, by hour.

    It counts the bikes rented in each hour of 2011 and 2012 in the
    Capital Bikeshare system of Washington D.C., and is used to evaluate
    NAM-like models, for example by NODE-GAM and GAMI-Net. It is the
    file ``hour.csv``, downloaded from the UCI Machine Learning
    Repository, which declares the license CC BY 4.0. The descriptions
    of the columns follow the README of the archive. The target ``cnt``
    is the number of rented bikes. ``dteday`` is a date and ``instant``
    is the index of the row. ``casual`` and ``registered`` add up to
    ``cnt``, so they have the ``leakage`` role. ``temp``, ``atemp``,
    ``hum`` and ``windspeed`` are divided by a maximum in the source.

    The daily counts of ``day.csv`` are not included. No row is filtered
    and no column is removed. The rows are sorted by all the columns,
    see ``RawData``, so they are not in the order of time: sort by
    ``instant`` to get it back.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from xaidata.datasets import BikeSharingDataset
        >>> dataset = BikeSharingDataset(data_dir="~/data")
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    info: ClassVar[DatasetInfo] = DatasetInfo(
        name="bike_sharing",
        source="https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset",
        license="CC BY 4.0, as declared by the UCI Machine Learning Repository.",
        targets=(TARGET_NAME,),
        num_rows=17379,
        columns={
            "instant": Column(pl.Int64, roles=("identifier",), description="Index of the row."),
            "dteday": Column(pl.Date, roles=("date",), description="Date."),
            "season": Column(
                pl.Int64,
                "categorical",
                levels=(1, 2, 3, 4),
                description="Season: 1 spring, 2 summer, 3 fall, 4 winter.",
            ),
            "yr": Column(
                pl.Int64, "ordinal", levels=(0, 1), description="Year: 0 is 2011, 1 is 2012."
            ),
            "mnth": Column(
                pl.Int64, "ordinal", levels=tuple(range(1, 13)), description="Month, from 1 to 12."
            ),
            "hr": Column(
                pl.Int64, "ordinal", levels=tuple(range(24)), description="Hour, from 0 to 23."
            ),
            "holiday": Column(
                pl.Int64, "categorical", levels=(0, 1), description="Whether it is a holiday."
            ),
            "weekday": Column(
                pl.Int64, "categorical", levels=tuple(range(7)), description="Day of the week."
            ),
            "workingday": Column(
                pl.Int64,
                "categorical",
                levels=(0, 1),
                description="Whether it is neither a weekend nor a holiday.",
            ),
            "weathersit": Column(
                pl.Int64,
                "ordinal",
                levels=(1, 2, 3, 4),
                description="Weather, from 1 (clear) to 4 (heavy rain or snow).",
            ),
            "temp": Column(pl.Float64, "numerical", description="Temperature in Celsius, / 41."),
            "atemp": Column(
                pl.Float64, "numerical", description="Feeling temperature in Celsius, / 50."
            ),
            "hum": Column(pl.Float64, "numerical", description="Humidity, / 100."),
            "windspeed": Column(pl.Float64, "numerical", description="Wind speed, / 67."),
            "casual": Column(
                pl.Int64,
                "numerical",
                roles=("leakage",),
                description="Rentals by casual users.",
            ),
            "registered": Column(
                pl.Int64,
                "numerical",
                roles=("leakage",),
                description="Rentals by registered users.",
            ),
            TARGET_NAME: Column(pl.Int64, "numerical", description="Number of rented bikes."),
        },
    )
    files: ClassVar[tuple[RemoteFile, ...]] = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Read the hourly file of the archive.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The frame, in the order of the file.

        Raises:
            KeyError: if the archive does not have the hourly file.
            polars.exceptions.ColumnNotFoundError: if a column is
                missing.
            polars.exceptions.ComputeError: if a number cannot be
                parsed.
            polars.exceptions.InvalidOperationError: if a date cannot be
                parsed.

        Example:
            ```pycon
            >>> import zipfile
            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from xaidata.datasets import BikeSharingDataset
            >>> columns = BikeSharingDataset.info.columns
            >>> row = ",".join("2011-01-01" if name == "dteday" else "1" for name in columns)
            >>> with TemporaryDirectory() as directory:
            ...     path = Path(directory) / "bike_sharing_dataset.zip"
            ...     with zipfile.ZipFile(path, mode="w") as archive:
            ...         archive.writestr("hour.csv", f"{','.join(columns)}\n{row}\n")
            ...     dataset = BikeSharingDataset(data_dir=directory)
            ...     frame = dataset.read({"bike_sharing_dataset.zip": path})
            ...
            >>> frame["dteday"].to_list()
            [datetime.date(2011, 1, 1)]

            ```
        """
        content = read_zip_member(paths[FILENAME], MEMBER)
        return read_csv(content, self.info.schema)
