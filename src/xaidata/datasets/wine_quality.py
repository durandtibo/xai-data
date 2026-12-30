r"""Contain the Wine Quality dataset.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.

References:
- UCI: https://archive.ics.uci.edu/dataset/186/wine+quality
"""

from __future__ import annotations

__all__ = ["WineQualityDataset"]

from typing import TYPE_CHECKING, ClassVar

import polars as pl

from xaidata.core.base import BaseDataset, RemoteFile
from xaidata.core.info import Column, DatasetInfo
from xaidata.utils.archive import read_zip_member
from xaidata.utils.csv import read_csv

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


FILENAME = "wine_quality.zip"
URL = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
SHA256 = "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4"
# The file of each color.
MEMBERS = {"red": "winequality-red.csv", "white": "winequality-white.csv"}
TARGET_NAME = "quality"
# The measured columns, in the order of the files.
MEASURES = (
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
)


class WineQualityDataset(BaseDataset):
    r"""The Wine Quality dataset of UCI.

    It has physicochemical tests of red and white Portuguese "Vinho
    Verde" wines and their quality score, and is used to evaluate
    NAM-like models, for example by NODE-GAM and SIAN. It is downloaded
    from the UCI Machine Learning Repository, which declares the license
    CC BY 4.0. The source has one file for each color, and the column
    ``color``, which ``xaidata`` adds, says which file a row comes from.
    Many papers use the white wines only: filter the rows where
    ``color`` is ``white``. The target ``quality`` is a score given by
    wine experts, between 0 and 10, and its task is ordinal regression.

    No row is filtered and no column is removed, so duplicated rows are
    kept. The rows are sorted by all the columns, see ``RawData``.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from xaidata.datasets import WineQualityDataset
        >>> dataset = WineQualityDataset(data_dir="~/data")
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    info: ClassVar[DatasetInfo] = DatasetInfo(
        name="wine_quality",
        source="https://archive.ics.uci.edu/dataset/186/wine+quality",
        license="CC BY 4.0, as declared by the UCI Machine Learning Repository.",
        targets=(TARGET_NAME,),
        num_rows=6497,
        columns={name: Column(pl.Float64, "numerical") for name in MEASURES}
        | {
            "color": Column(
                pl.Enum(list(MEMBERS)), "categorical", description="Color of the wine."
            ),
            TARGET_NAME: Column(
                pl.Int64,
                "ordinal",
                levels=tuple(range(11)),
                description="Quality score, between 0 and 10.",
            ),
        },
    )
    files: ClassVar[tuple[RemoteFile, ...]] = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Read the files of the two colors.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The red wines, then the white ones, with their ``color``.

        Raises:
            KeyError: if the archive does not have one of the files.
            polars.exceptions.ColumnNotFoundError: if a column is
                missing.
            polars.exceptions.ComputeError: if a number cannot be
                parsed.

        Example:
            ```pycon
            >>> import zipfile
            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from xaidata.datasets import WineQualityDataset
            >>> names = [name for name in WineQualityDataset.info.columns if name != "color"]
            >>> content = f"{';'.join(names)}\n{';'.join('5' for _ in names)}\n"
            >>> with TemporaryDirectory() as directory:
            ...     path = Path(directory) / "wine_quality.zip"
            ...     with zipfile.ZipFile(path, mode="w") as archive:
            ...         archive.writestr("winequality-red.csv", content)
            ...         archive.writestr("winequality-white.csv", content)
            ...     frame = WineQualityDataset(data_dir=directory).read({"wine_quality.zip": path})
            ...
            >>> frame["color"].to_list()
            ['red', 'white']

            ```
        """
        # ``color`` is not in the files: it comes from the file that is read.
        schema = {name: dtype for name, dtype in self.info.schema.items() if name != "color"}
        frames = [
            read_csv(read_zip_member(paths[FILENAME], member), schema, separator=";").with_columns(
                color=pl.lit(color, dtype=self.info.schema["color"])
            )
            for color, member in MEMBERS.items()
        ]
        return pl.concat(frames)
