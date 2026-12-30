r"""Contain the FICO HELOC credit score dataset.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.

References:
- FICO: https://community.fico.com/s/explainable-machine-learning-challenge
- Public copy of the data: https://github.com/5teffen/FICO-xML-Challenge
- Data dictionary of this copy: https://github.com/5teffen/FICO-xML-Challenge/tree/056ca9505910db184c10d20457551ab48925e317/xML%20Challenge%20Dataset%20and%20Data%20Dictionary
- Chen and Zhang: https://arxiv.org/pdf/2301.07060
"""

from __future__ import annotations

__all__ = ["FicoHelocDataset"]

from typing import TYPE_CHECKING, ClassVar

import polars as pl

from xaidata.core.base import BaseDataset, RemoteFile
from xaidata.core.info import Column, ColumnType, DatasetInfo
from xaidata.utils.csv import read_csv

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
# Some codes of these columns ("unknown delinquency", "all other") have no place in the order.
MIXED_COLUMNS = ("MaxDelq2PublicRecLast12M", "MaxDelqEver")
# The description of each column, after the data dictionary (see the module docstring).
DESCRIPTIONS = {
    TARGET_NAME: "Whether the account was paid as agreed over 12 to 36 months: Good or Bad.",
    "ExternalRiskEstimate": "Summary of risk markers.",
    "MSinceOldestTradeOpen": "Months since the oldest credit account was opened.",
    "MSinceMostRecentTradeOpen": "Months since the newest credit account was opened.",
    "AverageMInFile": "Mean age, in months, of the accounts in the file.",
    "NumSatisfactoryTrades": "Number of accounts in good standing.",
    "NumTrades60Ever2DerogPubRec": "Number of accounts ever 60 or more days late.",
    "NumTrades90Ever2DerogPubRec": "Number of accounts ever 90 or more days late.",
    "PercentTradesNeverDelq": "Percentage of accounts that were never late.",
    "MSinceMostRecentDelq": "Months since the latest late payment.",
    "MaxDelq2PublicRecLast12M": "Code of the worst lateness or public record of the last 12 months.",
    "MaxDelqEver": "Code of the worst lateness ever.",
    "NumTotalTrades": "Total number of credit accounts.",
    "NumTradesOpeninLast12M": "Number of accounts opened in the last 12 months.",
    "PercentInstallTrades": "Percentage of accounts that are installment loans.",
    "MSinceMostRecentInqexcl7days": "Months since the latest credit inquiry, without the last 7 days.",
    "NumInqLast6M": "Number of credit inquiries in the last 6 months.",
    "NumInqLast6Mexcl7days": "Number of credit inquiries in the last 6 months, without the last 7 days.",
    "NetFractionRevolvingBurden": "Revolving balance as a share of the credit limit.",
    "NetFractionInstallBurden": "Installment balance as a share of the original loan amount.",
    "NumRevolvingTradesWBalance": "Number of revolving accounts with a balance.",
    "NumInstallTradesWBalance": "Number of installment accounts with a balance.",
    "NumBank2NatlTradesWHighUtilization": "Number of bank or national accounts with a high utilization.",
    "PercentTradesWBalance": "Percentage of accounts with a balance.",
}


class FicoHelocDataset(BaseDataset):
    r"""The FICO HELOC credit score dataset.

    It has the Home Equity Line of Credit (HELOC) applications of the
    FICO Explainable Machine Learning Challenge, and is used to evaluate
    NAMs, for example by Chen and Zhang. It is downloaded from a public
    copy of the challenge data, not from FICO, and no license is
    declared. The descriptions of the columns follow the data dictionary
    of this copy.

    The features are integers from a credit bureau report. The target
    ``RiskPerformance`` is an enum, ``Good`` or ``Bad``: whether the
    account was paid as agreed over 12 to 36 months, according to the
    data dictionary of the public copy of the challenge data.

    The features use special values: -7 (condition not met, for example
    no delinquency), -8 (no usable trade or inquiry) and -9 (no bureau
    record or no investigation). Some examples have -9 for all the
    features; they are kept. The values are the ones of the source, so
    the codes stay in the frame, where they look like numbers. They are
    the ``missing_codes`` of the columns, and ``replace_missing_values``
    replaces them by nulls.

    The rows are sorted by all the columns, see ``RawData``, not in the
    order of the published file, and they are not shuffled, which would
    need a hidden seed. The first column is ``AverageMInFile``: shuffle
    the frame with ``shuffle_rows`` before taking a split or a batch in
    order.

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
        >>> dataset = FicoHelocDataset(data_dir="~/data")
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    info: ClassVar[DatasetInfo] = DatasetInfo(
        name="fico_heloc",
        source="https://community.fico.com/s/explainable-machine-learning-challenge",
        license=(
            "No license declared by the authors. See the terms of FICO: "
            "https://community.fico.com/s/explainable-machine-learning-challenge"
        ),
        targets=(TARGET_NAME,),
        columns={
            TARGET_NAME: Column(
                pl.Enum(CLASS_NAMES),
                ColumnType.CATEGORICAL,
                positive_class="Bad",
                description=DESCRIPTIONS[TARGET_NAME],
            )
        }
        | {
            name: Column(
                pl.Int64,
                ColumnType.MIXED if name in MIXED_COLUMNS else ColumnType.NUMERICAL,
                missing_codes=SPECIAL_VALUES,
                description=DESCRIPTIONS[name],
            )
            for name in COLUMNS[1:]
        },
        num_rows=10459,
    )
    files: ClassVar[tuple[RemoteFile, ...]] = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Read the CSV file.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The frame, with the features as integers, the target as an
                enum and the rows in the order of the file.

        Raises:
            polars.exceptions.ComputeError: if a feature is not an
                integer.
            polars.exceptions.InvalidOperationError: if a value of the
                target is unknown.

        Example:
            ```pycon
            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from xaidata.datasets import FicoHelocDataset
            >>> columns = FicoHelocDataset.info.columns
            >>> row = ",".join("Bad" if name == "RiskPerformance" else "-9" for name in columns)
            >>> with TemporaryDirectory() as directory:
            ...     path = Path(directory) / "heloc_dataset_v1.csv"
            ...     _ = path.write_text(f"{','.join(columns)}\n{row}\n")
            ...     frame = FicoHelocDataset(data_dir=directory).read({"heloc_dataset_v1.csv": path})
            ...
            >>> frame["RiskPerformance"].to_list(), frame["MaxDelqEver"].to_list()
            (['Bad'], [-9])

            ```
        """
        return read_csv(paths[FILENAME], self.info.schema)
