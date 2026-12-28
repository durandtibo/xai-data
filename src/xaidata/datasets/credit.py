r"""Contain the Credit Card Fraud dataset.

It has the card transactions of European cardholders collected by the
Machine Learning Group of ULB
(https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). It is used
to evaluate NAMs, for example by Agarwal et al.
(https://arxiv.org/pdf/2004.13912), whose reference code keeps the
``Time`` column. The OpenML copy (dataset 1597) hides this column, so
the file is downloaded from the copy that TensorFlow hosts for its
tutorials.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = ["CreditCardFraudDataset", "fetch_credit_card_fraud"]

from typing import TYPE_CHECKING

import polars as pl

from xaidata.datasets.base import BaseDataset, RawData, RemoteFile
from xaidata.datasets.metadata import ColumnType, Metadata

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


FILENAME = "creditcard.csv"
URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
TARGET_NAME = "Class"
FEATURE_NAMES = ("Time", *(f"V{i}" for i in range(1, 29)), "Amount")
SCHEMA = dict.fromkeys(FEATURE_NAMES, pl.Float64) | {TARGET_NAME: pl.Int64}


class CreditCardFraudDataset(BaseDataset):
    r"""The Credit Card Fraud dataset.

    It has 284807 transactions, 492 of which are frauds. The 30
    features are ``Time``, the seconds since the first transaction,
    ``V1`` to ``V28``, the principal components of confidential
    features, and ``Amount``. The target ``Class`` is 1 for a fraud and
    0 otherwise. The rows are in the order of the file. The download is
    about 150 MB.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from xaidata.datasets import CreditCardFraudDataset
        >>> dataset = CreditCardFraudDataset()
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    name = "credit_card_fraud"
    license = "Open Database License (ODbL) 1.0, contents under the Database Contents License 1.0"
    target_names = (TARGET_NAME,)
    files = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)
    schema = SCHEMA
    num_rows = 284807
    metadata = Metadata(
        column_types=dict.fromkeys(FEATURE_NAMES, ColumnType.NUMERICAL)
        | {TARGET_NAME: ColumnType.CATEGORICAL},
        levels={TARGET_NAME: (0, 1)},
        positive_classes={TARGET_NAME: 1},
    )

    def _read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Read the CSV file.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The features as ``Float64`` columns and the target as an
                ``Int64`` column.
        """
        # The types are given: some columns look like integers at the start of the file.
        return pl.read_csv(paths[FILENAME], schema_overrides=SCHEMA)


def fetch_credit_card_fraud(
    *,
    data_dir: Path | str | None = None,
    download: bool = True,
) -> RawData:
    r"""Load the Credit Card Fraud dataset, after downloading it if it is
    not available.

    See ``CreditCardFraudDataset`` for the description of the data.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.
        download: If ``False``, nothing is downloaded.

    Returns:
        The dataset.

    Raises:
        OSError: if the file cannot be downloaded.
        RuntimeError: if the downloaded file does not have the expected
            content, or if ``download`` is ``False`` and the dataset is
            not available.

    Example:
        ```pycon
        >>> from xaidata.datasets import fetch_credit_card_fraud
        >>> raw = fetch_credit_card_fraud()  # doctest: +SKIP
        >>> raw.frame.shape  # doctest: +SKIP
        (284807, 31)

        ```
    """
    return CreditCardFraudDataset(data_dir=data_dir).fetch(download=download)
