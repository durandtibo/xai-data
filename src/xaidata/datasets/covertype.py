r"""Contain the Covertype dataset.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.

References:
- UCI: https://archive.ics.uci.edu/dataset/31/covertype
"""

from __future__ import annotations

__all__ = ["CovertypeDataset"]

from typing import TYPE_CHECKING, ClassVar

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
# The quantitative columns, in the order of the file, and their description in ``covtype.info``.
MEASURES = {
    "Elevation": "Elevation, in meters.",
    "Aspect": "Aspect, in degrees azimuth.",
    "Slope": "Slope, in degrees.",
    "Horizontal_Distance_To_Hydrology": "Horizontal distance to the nearest surface water, in meters.",
    "Vertical_Distance_To_Hydrology": "Vertical distance to the nearest surface water, in meters.",
    "Horizontal_Distance_To_Roadways": "Horizontal distance to the nearest roadway, in meters.",
    "Hillshade_9am": "Hillshade index at 9am, summer solstice, from 0 to 255.",
    "Hillshade_Noon": "Hillshade index at noon, summer solstice, from 0 to 255.",
    "Hillshade_3pm": "Hillshade index at 3pm, summer solstice, from 0 to 255.",
    "Horizontal_Distance_To_Fire_Points": "Horizontal distance to the nearest wildfire ignition point, in meters.",
}
# The wilderness areas of ``covtype.info``, numbered from 1.
WILDERNESS_AREAS = ("Rawah", "Neota", "Comanche Peak", "Cache la Poudre")
# The soil types of ``covtype.info``, numbered from 1.
SOIL_TYPES = (
    "Cathedral family - Rock outcrop complex, extremely stony",
    "Vanet - Ratake families complex, very stony",
    "Haploborolis - Rock outcrop complex, rubbly",
    "Ratake family - Rock outcrop complex, rubbly",
    "Vanet family - Rock outcrop complex, rubbly",
    "Vanet - Wetmore families - Rock outcrop complex, stony",
    "Gothic family",
    "Supervisor - Limber families complex",
    "Troutville family, very stony",
    "Bullwark - Catamount families - Rock outcrop complex, rubbly",
    "Bullwark - Catamount families - Rock land complex, rubbly",
    "Legault family - Rock land complex, stony",
    "Catamount family - Rock land - Bullwark family complex, rubbly",
    "Pachic Argiborolis - Aquolis complex",
    "unspecified in the USFS Soil and ELU Survey",
    "Cryaquolis - Cryoborolis complex",
    "Gateview family - Cryaquolis complex",
    "Rogert family, very stony",
    "Typic Cryaquolis - Borohemists complex",
    "Typic Cryaquepts - Typic Cryaquolls complex",
    "Typic Cryaquolls - Leighcan family, till substratum complex",
    "Leighcan family, till substratum, extremely bouldery",
    "Leighcan family, till substratum - Typic Cryaquolls complex",
    "Leighcan family, extremely stony",
    "Leighcan family, warm, extremely stony",
    "Granile - Catamount families complex, very stony",
    "Leighcan family, warm - Rock outcrop complex, extremely stony",
    "Leighcan family - Rock outcrop complex, extremely stony",
    "Como - Legault families complex, extremely stony",
    "Como family - Rock land - Legault family complex, extremely stony",
    "Leighcan - Catamount families complex, extremely stony",
    "Catamount family - Rock outcrop - Leighcan family complex, extremely stony",
    "Leighcan - Catamount families - Rock outcrop complex, extremely stony",
    "Cryorthents - Rock land complex, extremely stony",
    "Cryumbrepts - Rock outcrop - Cryaquepts complex",
    "Bross family - Rock land - Cryumbrepts complex, extremely stony",
    "Rock outcrop - Cryumbrepts - Cryorthents complex, extremely stony",
    "Leighcan - Moran families - Cryaquolls complex, extremely stony",
    "Moran family - Cryorthents - Leighcan family complex, extremely stony",
    "Moran family - Cryorthents - Rock land complex, extremely stony",
)
# The binary columns, which encode the wilderness area and the soil type, and their description.
INDICATORS = {
    f"Wilderness_Area{i}": f"Whether the cell is in the {area} Wilderness Area."
    for i, area in enumerate(WILDERNESS_AREAS, start=1)
} | {
    f"Soil_Type{i}": f"Whether the soil type is {i}: {soil}."
    for i, soil in enumerate(SOIL_TYPES, start=1)
}
# The columns, in the order of the file, which has no header.
COLUMNS = (*MEASURES, *INDICATORS, TARGET_NAME)


class CovertypeDataset(BaseDataset):
    r"""The Covertype dataset of UCI.

    It has cartographic variables of 30 x 30 meter cells of the
    Roosevelt National Forest (Colorado), and is used to evaluate
    NAM-like models, for example by NBM and GRAND-SLAMIN. It is
    downloaded from the UCI Machine Learning Repository, which declares
    the license CC BY 4.0.

    The features are integers: quantitative ones, and binary columns of
    the wilderness area and of the soil type. The target ``Cover_Type``
    is a forest cover type: 1 spruce/fir, 2 lodgepole pine, 3 ponderosa
    pine, 4 cottonwood/willow, 5 aspen, 6 douglas-fir and 7 krummholz.
    The file has no header, so the names and descriptions of the columns
    follow the file ``covtype.info`` of the archive.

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

    info: ClassVar[DatasetInfo] = DatasetInfo(
        name="covertype",
        source="https://archive.ics.uci.edu/dataset/31/covertype",
        license="CC BY 4.0, as declared by the UCI Machine Learning Repository.",
        targets=(TARGET_NAME,),
        num_rows=581012,
        columns={
            name: Column(pl.Int64, "numerical", description=description)
            for name, description in MEASURES.items()
        }
        | {
            name: Column(pl.Int64, "categorical", levels=(0, 1), description=description)
            for name, description in INDICATORS.items()
        }
        | {
            TARGET_NAME: Column(
                pl.Int64,
                "categorical",
                levels=(1, 2, 3, 4, 5, 6, 7),
                description="Forest cover type, from 1 to 7.",
            )
        },
    )
    files: ClassVar[tuple[RemoteFile, ...]] = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)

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
