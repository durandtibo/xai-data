r"""Contain the FICO HELOC credit score dataset.

It has the Home Equity Line of Credit (HELOC) applications of the FICO
Explainable Machine Learning Challenge
(https://community.fico.com/s/explainable-machine-learning-challenge).
It is used to evaluate NAMs, for example by Chen and Zhang
(https://arxiv.org/pdf/2301.07060). It is downloaded from a public copy
of the challenge data
(https://github.com/5teffen/FICO-xML-Challenge), not from FICO.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = ["FicoHelocDataset", "fetch_fico_heloc"]

from typing import TYPE_CHECKING

import polars as pl

from xaidata.datasets.base import BaseDataset, RawData, RemoteFile
from xaidata.datasets.metadata import ColumnType, Metadata

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


FILENAME = "heloc_dataset_v1.csv"
URL = (
    "https://raw.githubusercontent.com/5teffen/FICO-xML-Challenge/"
    "056ca9505910db184c10d20457551ab48925e317/"
    "xML%20Challenge%20Dataset%20and%20Data%20Dictionary/heloc_dataset_v1.csv"
)
SHA256 = "e5a914f742ad7f8472c5417902ec06b321ebc5de1d68ec13f136d62c87a7fbf3"
TARGET_NAME = "RiskPerformance"
CLASS_NAMES = ("Good", "Bad")
# -7: condition not met, -8: no usable trade or inquiry, -9: no bureau record.
SPECIAL_VALUES = (-9, -8, -7)
# The columns, in the order of the header of the published file.
COLUMNS = (
    TARGET_NAME,
    "ExternalRiskEstimate",
    "MSinceOldestTradeOpen",
    "MSinceMostRecentTradeOpen",
    "AverageMInFile",
    "NumSatisfactoryTrades",
    "NumTrades60Ever2DerogPubRec",
    "NumTrades90Ever2DerogPubRec",
    "PercentTradesNeverDelq",
    "MSinceMostRecentDelq",
    "MaxDelq2PublicRecLast12M",
    "MaxDelqEver",
    "NumTotalTrades",
    "NumTradesOpeninLast12M",
    "PercentInstallTrades",
    "MSinceMostRecentInqexcl7days",
    "NumInqLast6M",
    "NumInqLast6Mexcl7days",
    "NetFractionRevolvingBurden",
    "NetFractionInstallBurden",
    "NumRevolvingTradesWBalance",
    "NumInstallTradesWBalance",
    "NumBank2NatlTradesWHighUtilization",
    "PercentTradesWBalance",
)
SCHEMA = {name: pl.Enum(CLASS_NAMES) if name == TARGET_NAME else pl.Int64 for name in COLUMNS}
# Some codes of these columns ("unknown delinquency", "all other") have no place in the order.
MIXED_COLUMNS = ("MaxDelq2PublicRecLast12M", "MaxDelqEver")


class FicoHelocDataset(BaseDataset):
    r"""The FICO HELOC credit score dataset.

    It has 10459 applications and 23 integer features from a credit
    bureau report. The target ``RiskPerformance`` is an enum: ``Bad``
    if the applicant was at least 90 days past due once in the 24
    months after the account was opened, and ``Good`` otherwise.

    The features use special values: -7 (condition not met, for
    example no delinquency), -8 (no usable trade or inquiry) and -9 (no
    bureau record or no investigation). 588 examples have -9 for all
    the features; they are kept. The values are not replaced: the codes
    are listed in ``missing_values``, see ``replace_missing_values``.

    The rows are sorted by all the columns, ascending, in the order of
    the columns, so their order is not the one of the published file.

    The features are numerical, except ``MaxDelq2PublicRecLast12M`` and
    ``MaxDelqEver``, which are ``mixed``. According to the data
    dictionary of the public copy of the challenge data, their codes are
    ordered levels from "derogatory comment" to "current and never
    delinquent", plus codes without a place in this order: 5 and 6
    ("unknown delinquency"), 8 and 9 ("all other") for the first one,
    and 1 ("no such value"), 7 ("unknown delinquency") and 9 ("all
    other") for the second one. The positive class of the target is
    ``Bad``.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from xaidata.datasets import FicoHelocDataset
        >>> dataset = FicoHelocDataset()
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    name = "fico_heloc"
    license = (
        "No license declared by the authors. See the terms of FICO: "
        "https://community.fico.com/s/explainable-machine-learning-challenge"
    )
    target_names = (TARGET_NAME,)
    files = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)
    schema = SCHEMA
    num_rows = 10459
    metadata = Metadata(
        column_types=dict.fromkeys(COLUMNS, ColumnType.NUMERICAL)
        | dict.fromkeys(MIXED_COLUMNS, ColumnType.MIXED)
        | {TARGET_NAME: ColumnType.CATEGORICAL},
        positive_classes={TARGET_NAME: "Bad"},
        missing_values=dict.fromkeys(COLUMNS[1:], SPECIAL_VALUES),
    )

    def _read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Read the CSV file.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The frame, with the features as integers, the target as an
                enum and the rows sorted.

        Raises:
            polars.exceptions.ComputeError: if a feature is not an
                integer.
            polars.exceptions.InvalidOperationError: if a value of the
                target is unknown.
        """
        # The types are given, so a value that is not an integer is an error.
        schema = dict.fromkeys(COLUMNS, pl.Int64) | {TARGET_NAME: pl.String}
        frame = pl.read_csv(paths[FILENAME], schema_overrides=schema)
        return frame.with_columns(pl.col(TARGET_NAME).cast(pl.Enum(CLASS_NAMES))).sort(COLUMNS)


def fetch_fico_heloc(
    *,
    data_dir: Path | str | None = None,
    download: bool = True,
) -> RawData:
    r"""Load the FICO HELOC credit score dataset, after downloading it if
    it is not available.

    See ``FicoHelocDataset`` for the description of the data.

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
        >>> from xaidata.datasets import fetch_fico_heloc
        >>> raw = fetch_fico_heloc()  # doctest: +SKIP
        >>> raw.frame.shape  # doctest: +SKIP
        (10459, 24)

        ```
    """
    return FicoHelocDataset(data_dir=data_dir).fetch(download=download)
