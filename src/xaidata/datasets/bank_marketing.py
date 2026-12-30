r"""Contain the Bank Marketing dataset.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.

References:
- UCI: https://archive.ics.uci.edu/dataset/222/bank+marketing
"""

from __future__ import annotations

__all__ = ["BankMarketingDataset"]

import io
from typing import TYPE_CHECKING, ClassVar

import polars as pl

from xaidata.core.base import BaseDataset, RemoteFile
from xaidata.core.info import Column, DatasetInfo
from xaidata.utils.archive import read_zip_member
from xaidata.utils.csv import read_csv

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


FILENAME = "bank_marketing.zip"
URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
SHA256 = "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4"
# The archive has another archive, which has the file.
ARCHIVE_MEMBER = "bank.zip"
MEMBER = "bank-full.csv"
TARGET_NAME = "y"
MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
JOBS = (
    "admin.",
    "blue-collar",
    "entrepreneur",
    "housemaid",
    "management",
    "retired",
    "self-employed",
    "services",
    "student",
    "technician",
    "unemployed",
)
YES_NO = ("no", "yes")


class BankMarketingDataset(BaseDataset):
    r"""The Bank Marketing dataset of UCI.

    It has the phone calls of the marketing campaigns of a Portuguese
    bank, and is used to evaluate NAM-like models, for example by
    GAMI-Net. It is the file ``bank-full.csv``, downloaded from the UCI
    Machine Learning Repository, which declares the license CC BY 4.0.
    The descriptions of the columns follow the file ``bank-names.txt``
    of the archive. The target ``y`` is ``yes``, the positive class, if
    the client subscribed a term deposit, and ``no`` otherwise.

    ``duration``, the length of the call, is only known after the call,
    so it has the ``leakage`` role. ``job``, ``education``, ``contact``
    and ``poutcome`` use ``unknown``, and ``pdays`` uses -1 (the client
    was not contacted before), as ``missing_codes``. ``age``, ``job``,
    ``marital`` and ``education`` have the ``sensitive`` role, a
    judgement to check.

    No row is filtered and no column is removed. The rows are sorted by
    all the columns, see ``RawData``, not by date as in the file.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from xaidata.datasets import BankMarketingDataset
        >>> dataset = BankMarketingDataset(data_dir="~/data")
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    info: ClassVar[DatasetInfo] = DatasetInfo(
        name="bank_marketing",
        source="https://archive.ics.uci.edu/dataset/222/bank+marketing",
        license="CC BY 4.0, as declared by the UCI Machine Learning Repository.",
        targets=(TARGET_NAME,),
        num_rows=45211,
        columns={
            "age": Column(pl.Int64, "numerical", roles=("sensitive",), description="Age."),
            "job": Column(
                pl.String,
                "categorical",
                roles=("sensitive",),
                levels=JOBS,
                missing_codes=("unknown",),
                description="Type of job.",
            ),
            "marital": Column(
                pl.Enum(["divorced", "married", "single"]),
                "categorical",
                roles=("sensitive",),
                description="Marital status, where divorced also means widowed.",
            ),
            "education": Column(
                pl.String,
                "ordinal",
                roles=("sensitive",),
                levels=("primary", "secondary", "tertiary"),
                missing_codes=("unknown",),
                description="Level of education.",
            ),
            "default": Column(
                pl.Enum(YES_NO), "categorical", description="Whether a credit is in default."
            ),
            "balance": Column(
                pl.Int64, "numerical", description="Average yearly balance, in euros."
            ),
            "housing": Column(
                pl.Enum(YES_NO), "categorical", description="Whether there is a housing loan."
            ),
            "loan": Column(
                pl.Enum(YES_NO), "categorical", description="Whether there is a personal loan."
            ),
            "contact": Column(
                pl.String,
                "categorical",
                levels=("cellular", "telephone"),
                missing_codes=("unknown",),
                description="Type of the phone of the last contact.",
            ),
            "day": Column(
                pl.Int64,
                "ordinal",
                levels=tuple(range(1, 32)),
                description="Day of the month of the last contact.",
            ),
            "month": Column(pl.Enum(MONTHS), "ordinal", description="Month of the last contact."),
            "duration": Column(
                pl.Int64,
                "numerical",
                roles=("leakage",),
                description="Duration of the last contact, in seconds.",
            ),
            "campaign": Column(
                pl.Int64, "numerical", description="Number of contacts during this campaign."
            ),
            "pdays": Column(
                pl.Int64,
                "numerical",
                missing_codes=(-1,),
                description="Days since the contact of a previous campaign.",
            ),
            "previous": Column(
                pl.Int64, "numerical", description="Number of contacts before this campaign."
            ),
            "poutcome": Column(
                pl.String,
                "categorical",
                levels=("failure", "other", "success"),
                missing_codes=("unknown",),
                description="Outcome of the previous campaign.",
            ),
            TARGET_NAME: Column(
                pl.Enum(YES_NO),
                "categorical",
                positive_class="yes",
                description="Whether the client subscribed a term deposit.",
            ),
        },
    )
    files: ClassVar[tuple[RemoteFile, ...]] = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Read the full file of the archive.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The frame, in the order of the file.

        Raises:
            KeyError: if an archive does not have the expected file.
            polars.exceptions.ColumnNotFoundError: if a column is
                missing.
            polars.exceptions.ComputeError: if a number cannot be
                parsed.
            polars.exceptions.InvalidOperationError: if a category of an
                enum is unknown.

        Example:
            ```pycon
            >>> import io
            >>> import zipfile
            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from xaidata.datasets import BankMarketingDataset
            >>> columns = BankMarketingDataset.info.columns
            >>> values = {"marital": "single", "month": "may", "default": "no",
            ...           "housing": "no", "loan": "no", "y": "yes"}
            >>> row = ";".join(values.get(name, "1") for name in columns)
            >>> inner = io.BytesIO()
            >>> with zipfile.ZipFile(inner, mode="w") as archive:
            ...     archive.writestr("bank-full.csv", f"{';'.join(columns)}\n{row}\n")
            ...
            >>> with TemporaryDirectory() as directory:
            ...     path = Path(directory) / "bank_marketing.zip"
            ...     with zipfile.ZipFile(path, mode="w") as archive:
            ...         archive.writestr("bank.zip", inner.getvalue())
            ...     dataset = BankMarketingDataset(data_dir=directory)
            ...     frame = dataset.read({"bank_marketing.zip": path})
            ...
            >>> frame["y"].to_list()
            ['yes']

            ```
        """
        archive = io.BytesIO(read_zip_member(paths[FILENAME], ARCHIVE_MEMBER))
        content = read_zip_member(archive, MEMBER)
        return read_csv(content, self.info.schema, separator=";")
