r"""Contain the Credit Card Fraud dataset.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.

References:
- ULB: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Agarwal et al.: https://arxiv.org/pdf/2004.13912
"""

from __future__ import annotations

__all__ = ["CreditCardFraudDataset"]

from typing import TYPE_CHECKING, ClassVar

import polars as pl

from xaidata.core.base import BaseDataset, RemoteFile
from xaidata.core.info import Column, ColumnType, DatasetInfo
from xaidata.utils.csv import read_csv

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


FILENAME = "creditcard.csv"
URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
TARGET_NAME = "Class"
FEATURE_NAMES = ("Time", *(f"V{i}" for i in range(1, 29)), "Amount")
# The description of each column, after the page of the source (see the module docstring).
DESCRIPTIONS = {
    "Time": "Seconds elapsed since the first transaction of the dataset.",
    **{f"V{i}": f"Principal component {i} of confidential features." for i in range(1, 29)},
    "Amount": "Amount of the transaction.",
    TARGET_NAME: "1 for a fraudulent transaction, 0 otherwise.",
}


class CreditCardFraudDataset(BaseDataset):
    r"""The Credit Card Fraud dataset.

    It has the card transactions of European cardholders collected by
    the Machine Learning Group of ULB, and is used to evaluate NAMs, for
    example by Agarwal et al., whose reference code keeps the ``Time``
    column. The file is downloaded from the copy that TensorFlow hosts
    for its tutorials. The OpenML copy (dataset 1597) has the same rows,
    ``Time`` included, with ``Class`` as a category of texts. The
    descriptions of the columns follow the ones of the page of the
    source. The data is under the Open Database License 1.0 and its
    contents under the Database Contents License 1.0.

    Few transactions are frauds. The features are ``Time``, the seconds
    since the first transaction, ``V1`` to ``V28``, the principal
    components of confidential features, and ``Amount``. The target
    ``Class`` is 1 for a fraud and 0 otherwise. The rows are sorted by
    all the columns, see ``RawData``: the first column is ``Amount``.
    The download is about 150 MB.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from xaidata.datasets import CreditCardFraudDataset
        >>> dataset = CreditCardFraudDataset(data_dir="~/data")
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    info: ClassVar[DatasetInfo] = DatasetInfo(
        name="credit_card_fraud",
        source="https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
        license="Open Database License (ODbL) 1.0, contents under the Database Contents License 1.0",
        targets=(TARGET_NAME,),
        columns={
            name: Column(pl.Float64, ColumnType.NUMERICAL, description=DESCRIPTIONS[name])
            for name in FEATURE_NAMES
        }
        | {
            TARGET_NAME: Column(
                pl.Int64,
                ColumnType.CATEGORICAL,
                levels=(0, 1),
                positive_class=1,
                description=DESCRIPTIONS[TARGET_NAME],
            )
        },
        num_rows=284807,
    )
    files: ClassVar[tuple[RemoteFile, ...]] = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Read the CSV file.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The features as ``Float64`` columns and the target as an
                ``Int64`` column.

        Raises:
            polars.exceptions.ComputeError: if a value is not a number.

        Example:
            ```pycon
            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from xaidata.datasets import CreditCardFraudDataset
            >>> columns = CreditCardFraudDataset.info.columns
            >>> with TemporaryDirectory() as directory:
            ...     path = Path(directory) / "creditcard.csv"
            ...     _ = path.write_text(f"{','.join(columns)}\n{','.join('0' for _ in columns)}\n")
            ...     frame = CreditCardFraudDataset(data_dir=directory).read({"creditcard.csv": path})
            ...
            >>> frame.shape
            (1, 31)

            ```
        """
        return read_csv(paths[FILENAME], self.info.schema)
