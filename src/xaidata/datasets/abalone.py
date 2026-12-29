r"""Contain the Abalone dataset.

It has physical measurements of abalones and their number of rings, which
gives their age. It is used to evaluate NAM-like models, for example by
NAMLSS and NAMformer. It is downloaded from the UCI Machine Learning
Repository (https://archive.ics.uci.edu/dataset/1/abalone), which
declares the license CC BY 4.0. The descriptions of the columns follow
the file ``abalone.names`` of the archive.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = ["AbaloneDataset"]

from typing import TYPE_CHECKING

import polars as pl

from xaidata.core.base import BaseDataset, RemoteFile
from xaidata.core.info import Column, DatasetInfo
from xaidata.utils.archive import read_zip_member
from xaidata.utils.csv import read_csv

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


FILENAME = "abalone.zip"
URL = "https://archive.ics.uci.edu/static/public/1/abalone.zip"
SHA256 = "755a6a67c5b266961a3f149ea13be2cfb6e6c727e48cee3c83bc0b4526210ee4"
MEMBER = "abalone.data"
TARGET_NAME = "Rings"
# The description of each measured column, after ``abalone.names``.
MEASURES = {
    "Length": "Longest shell measurement, in mm / 200.",
    "Diameter": "Diameter perpendicular to the length, in mm / 200.",
    "Height": "Height with the meat in the shell, in mm / 200.",
    "Whole_weight": "Weight of the whole abalone, in grams / 200.",
    "Shucked_weight": "Weight of the meat, in grams / 200.",
    "Viscera_weight": "Weight of the gut after bleeding, in grams / 200.",
    "Shell_weight": "Weight of the shell after drying, in grams / 200.",
}
# The columns, in the order of the file, which has no header.
COLUMNS = ("Sex", *MEASURES, TARGET_NAME)


class AbaloneDataset(BaseDataset):
    r"""The Abalone dataset of UCI.

    It has 4177 abalones and 8 features: ``Sex`` (``F``, ``M`` or ``I``
    for infant) and 7 measurements, which the source divided by 200. The
    target ``Rings`` is the number of rings: adding 1.5 gives the age in
    years. The file has no header, so the names of the columns follow
    ``abalone.names``.

    No row is filtered and no column is removed. The rows are sorted by
    all the columns, see ``RawData``, not in the order of the file.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from xaidata.datasets import AbaloneDataset
        >>> dataset = AbaloneDataset(data_dir="~/data")
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    info = DatasetInfo(
        name="abalone",
        source="https://archive.ics.uci.edu/dataset/1/abalone",
        license="CC BY 4.0, as declared by the UCI Machine Learning Repository.",
        targets=(TARGET_NAME,),
        num_rows=4177,
        columns={
            name: Column(pl.Float64, "numerical", description=description)
            for name, description in MEASURES.items()
        }
        | {
            "Sex": Column(
                pl.Enum(["F", "I", "M"]),
                "categorical",
                description="Sex: female, infant or male.",
            ),
            TARGET_NAME: Column(pl.Int64, "numerical", description="Number of rings."),
        },
    )
    files = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Read the data file of the archive.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The frame, in the order of the file.

        Raises:
            KeyError: if the archive does not have the data file.
            polars.exceptions.ComputeError: if a line has too many
                values or a number cannot be parsed.
            polars.exceptions.SchemaError: if the first line does not
                have one value per column.
            polars.exceptions.InvalidOperationError: if the sex is
                unknown.

        Example:
            ```pycon
            >>> import zipfile
            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from xaidata.datasets import AbaloneDataset
            >>> with TemporaryDirectory() as directory:
            ...     path = Path(directory) / "abalone.zip"
            ...     with zipfile.ZipFile(path, mode="w") as archive:
            ...         archive.writestr("abalone.data", "M,1,1,1,1,1,1,1,15\n")
            ...     frame = AbaloneDataset(data_dir=directory).read({"abalone.zip": path})
            ...
            >>> frame.select("Sex", "Rings").rows()
            [('M', 15)]

            ```
        """
        content = read_zip_member(paths[FILENAME], MEMBER)
        schema = {name: self.info.schema[name] for name in COLUMNS}
        return read_csv(content, schema, has_header=False)
