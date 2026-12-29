r"""Contain the Covertype dataset.

It has cartographic variables of 30 x 30 meter cells of the Roosevelt
National Forest (Colorado) and their forest cover type. It is used to
evaluate NAM-like models, for example by NBM and GRAND-SLAMIN. It is
downloaded from the UCI Machine Learning Repository
(https://archive.ics.uci.edu/dataset/31/covertype), which declares the
license CC BY 4.0. The file ``covtype.info`` of the archive describes the
columns.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = ["CovertypeDataset"]

from typing import TYPE_CHECKING

import polars as pl

from xaidata.core.base import BaseDataset, RemoteFile
from xaidata.core.info import Column, DatasetInfo
from xaidata.utils.archive import read_zip_member
from xaidata.utils.csv import read_csv

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


FILENAME = "covertype.zip"
URL = "https://archive.ics.uci.edu/static/public/31/covertype.zip"
SHA256 = "89a975c2457cd48e824238ae43c5a3cb762e42c4b4078d9b44a4514055105f6d"
MEMBER = "covtype.data.gz"
TARGET_NAME = "Cover_Type"
# The quantitative columns, in the order of the file.
MEASURES = (
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
)
# The binary columns, which encode the wilderness area and the soil type.
INDICATORS = tuple(f"Wilderness_Area{i}" for i in range(1, 5)) + tuple(
    f"Soil_Type{i}" for i in range(1, 41)
)
# The columns, in the order of the file, which has no header.
COLUMNS = (*MEASURES, *INDICATORS, TARGET_NAME)


class CovertypeDataset(BaseDataset):
    r"""The Covertype dataset of UCI.

    It has 581012 cells and 54 integer features: 10 quantitative ones,
    4 binary columns of the wilderness area and 40 binary columns of the
    soil type. The target ``Cover_Type`` is one of 7 cover types: 1
    spruce/fir, 2 lodgepole pine, 3 ponderosa pine, 4 cottonwood/willow,
    5 aspen, 6 douglas-fir and 7 krummholz. The file has no header, so
    the names of the columns follow ``covtype.info``.

    No row is filtered and no column is removed. The rows are sorted by
    all the columns, see ``RawData``, not in the order of the file.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from xaidata.datasets import CovertypeDataset
        >>> dataset = CovertypeDataset(data_dir="~/data")
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    info = DatasetInfo(
        name="covertype",
        source="https://archive.ics.uci.edu/dataset/31/covertype",
        license="CC BY 4.0, as declared by the UCI Machine Learning Repository.",
        targets=(TARGET_NAME,),
        num_rows=581012,
        columns={name: Column(pl.Int64, "numerical") for name in MEASURES}
        | {name: Column(pl.Int64, "categorical", levels=(0, 1)) for name in INDICATORS}
        | {
            TARGET_NAME: Column(
                pl.Int64,
                "categorical",
                levels=(1, 2, 3, 4, 5, 6, 7),
                description="Forest cover type, from 1 to 7.",
            )
        },
    )
    files = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Read the compressed file of the archive.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The frame, in the order of the file.

        Raises:
            KeyError: if the archive does not have the data file.
            polars.exceptions.ComputeError: if a line has too many values
                or a value is not an integer.
            polars.exceptions.SchemaError: if the first line does not
                have one value per column.

        Example:
            ```pycon
            >>> import gzip
            >>> import zipfile
            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from xaidata.datasets import CovertypeDataset
            >>> content = gzip.compress(f"{','.join(['1'] * 55)}\n".encode())
            >>> with TemporaryDirectory() as directory:
            ...     path = Path(directory) / "covertype.zip"
            ...     with zipfile.ZipFile(path, mode="w") as archive:
            ...         archive.writestr("covtype.data.gz", content)
            ...     frame = CovertypeDataset(data_dir=directory).read({"covertype.zip": path})
            ...
            >>> frame.shape
            (1, 55)

            ```
        """
        # ``polars`` decompresses the gzip content.
        content = read_zip_member(paths[FILENAME], MEMBER)
        schema = {name: self.info.schema[name] for name in COLUMNS}
        return read_csv(content, schema, has_header=False)
