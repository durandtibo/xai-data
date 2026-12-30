r"""Contain the SUPPORT2 dataset.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.

References:
- UCI: https://archive.ics.uci.edu/dataset/880/support2
- Vanderbilt Department of Biostatistics: https://hbiostat.org/data/
"""

from __future__ import annotations

__all__ = ["Support2Dataset"]

from typing import TYPE_CHECKING, ClassVar

import polars as pl

from xaidata.core.base import BaseDataset, RemoteFile
from xaidata.core.info import Column, DatasetInfo
from xaidata.utils.csv import read_csv

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


FILENAME = "support2.csv"
URL = "https://archive.ics.uci.edu/static/public/880/data.csv"
SHA256 = "9da794bbd5c3a6a816e677cc17535e58c122d9ef4cbefd404489330a9f9cd2de"
TARGET_NAME = "hospdead"


def _numerical(description: str, *, roles: tuple[str, ...] = (), integer: bool = False) -> Column:
    r"""Declare a numerical column.

    Args:
        description: What the column is.
        roles: The roles of the column.
        integer: If ``True``, the column has integers, else floats.

    Returns:
        The declaration.

    Example:
        ```pycon
        >>> from xaidata.datasets.support2 import _numerical
        >>> str(_numerical("Heart rate.").dtype)
        'Float64'

        ```
    """
    dtype = pl.Int64 if integer else pl.Float64
    return Column(dtype, "numerical", roles=roles, description=description)


class Support2Dataset(BaseDataset):
    r"""The SUPPORT2 dataset.

    It has seriously ill hospitalized adults of five US medical centers,
    of the Study to Understand Prognoses and Preferences for Outcomes
    and Risks of Treatments, and is used to evaluate NAM-like models,
    for example by NODE-GAM. It is downloaded from the UCI Machine
    Learning Repository, whose page the descriptions of the columns
    follow. This page, when it was read, did not show a license. The
    page of the Vanderbilt Department of Biostatistics gives the
    permission to use its datasets, and asks to reference the original
    paper and to note "Data obtained from http://hbiostat.org/data
    courtesy of the Vanderbilt University Department of Biostatistics".

    The data describes real patients, with their age, sex, race and
    income. Do not use a model trained on it to make decisions about
    people.

    The target ``hospdead`` is 1 if the patient died in the hospital.
    The source writes a missing value as ``NaN``, which is read as a
    null.

    The columns that are only known after day 3 of the study, or that are
    other outcomes, have the ``leakage`` role, so they are not features
    by default: ``death``, ``d.time``, ``slos``, ``sfdm2``, ``charges``,
    ``totcst``, ``totmcst``, ``avtisst``, ``dnr`` and ``dnrday``. This is
    a judgement to check, as are the ``sensitive`` roles of ``age``,
    ``sex``, ``race``, ``edu`` and ``income``. The estimates of the
    SUPPORT model (``surv2m``, ``surv6m``) and of the physicians
    (``prg2m``, ``prg6m``) have no role: they are predictions of another
    model or person. ``id`` is the identifier of the patient.

    ``dzclass`` and ``adls`` have the ``redundant`` role, so they are not
    features: ``dzclass`` is a function of ``dzgroup``, and ``adls`` of
    ``adlsc``, which has its values where it is observed and an imputed
    one where it is missing.

    No row is filtered and no column is removed. The rows are sorted by
    all the columns, see ``RawData``. Survival analysis, with ``death``
    and ``d.time``, is not a task that ``xaidata`` describes.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from xaidata.datasets import Support2Dataset
        >>> dataset = Support2Dataset(data_dir="~/data")
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    info: ClassVar[DatasetInfo] = DatasetInfo(
        name="support2",
        source="https://archive.ics.uci.edu/dataset/880/support2",
        license=(
            "No license seen on the page of UCI. https://hbiostat.org/data/ gives the permission "
            "to use its datasets, with an acknowledgment."
        ),
        targets=(TARGET_NAME,),
        num_rows=9105,
        columns={
            "id": Column(pl.Int64, roles=("identifier",), description="Identifier of the patient."),
            "age": _numerical("Age in years.", roles=("sensitive",)),
            "death": Column(
                pl.Int64,
                "categorical",
                levels=(0, 1),
                roles=("leakage",),
                description="Death at any time, up to the end of 1994.",
            ),
            "sex": Column(
                pl.Enum(["female", "male"]),
                "categorical",
                roles=("sensitive",),
                description="Sex.",
            ),
            TARGET_NAME: Column(
                pl.Int64,
                "categorical",
                levels=(0, 1),
                positive_class=1,
                description="Death in the hospital.",
            ),
            "slos": _numerical(
                "Days from the entry in the study to the discharge.",
                roles=("leakage",),
                integer=True,
            ),
            "d.time": _numerical("Days of follow-up.", roles=("leakage",), integer=True),
            "dzgroup": Column(
                pl.String,
                "categorical",
                levels=(
                    "ARF/MOSF w/Sepsis",
                    "CHF",
                    "COPD",
                    "Cirrhosis",
                    "Colon Cancer",
                    "Coma",
                    "Lung Cancer",
                    "MOSF w/Malig",
                ),
                description="Disease sub-category.",
            ),
            "dzclass": Column(
                pl.String,
                "categorical",
                roles=("redundant",),
                levels=("ARF/MOSF", "COPD/CHF/Cirrhosis", "Cancer", "Coma"),
                description="Disease category.",
            ),
            "num.co": _numerical("Number of comorbidities.", integer=True),
            "edu": _numerical("Years of education.", roles=("sensitive",), integer=True),
            "income": Column(
                pl.Enum(["under $11k", "$11-$25k", "$25-$50k", ">$50k"]),
                "ordinal",
                roles=("sensitive",),
                description="Income.",
            ),
            "scoma": _numerical("Coma score at day 3.", integer=True),
            "charges": _numerical("Hospital charges.", roles=("leakage",)),
            "totcst": _numerical("Total ratio of costs to charges cost.", roles=("leakage",)),
            "totmcst": _numerical("Total micro cost.", roles=("leakage",)),
            "avtisst": _numerical("Mean TISS score of days 3 to 25.", roles=("leakage",)),
            "race": Column(
                pl.Enum(["asian", "black", "hispanic", "other", "white"]),
                "categorical",
                roles=("sensitive",),
                description="Race.",
            ),
            "sps": _numerical("SUPPORT physiology score at day 3."),
            "aps": _numerical("APACHE III physiology score at day 3.", integer=True),
            "surv2m": _numerical("2-month survival estimate of the SUPPORT model."),
            "surv6m": _numerical("6-month survival estimate of the SUPPORT model."),
            "hday": _numerical("Day in hospital of the entry in the study.", integer=True),
            "diabetes": Column(
                pl.Int64, "categorical", levels=(0, 1), description="Whether there is diabetes."
            ),
            "dementia": Column(
                pl.Int64, "categorical", levels=(0, 1), description="Whether there is dementia."
            ),
            "ca": Column(pl.Enum(["no", "yes", "metastatic"]), "ordinal", description="Cancer."),
            "prg2m": _numerical("2-month survival estimate of the physician."),
            "prg6m": _numerical("6-month survival estimate of the physician."),
            "dnr": Column(
                pl.String,
                "categorical",
                roles=("leakage",),
                levels=("dnr after sadm", "dnr before sadm", "no dnr"),
                description="Do-not-resuscitate order.",
            ),
            "dnrday": _numerical(
                "Day of the do-not-resuscitate order.", roles=("leakage",), integer=True
            ),
            "meanbp": _numerical("Mean arterial blood pressure at day 3."),
            "wblc": _numerical("White blood cells count at day 3, in thousands."),
            "hrt": _numerical("Heart rate at day 3."),
            "resp": _numerical("Respiration rate at day 3.", integer=True),
            "temp": _numerical("Temperature at day 3, in Celsius."),
            "pafi": _numerical("PaO2 / FiO2 ratio at day 3."),
            "alb": _numerical("Serum albumin at day 3."),
            "bili": _numerical("Bilirubin at day 3."),
            "crea": _numerical("Serum creatinine at day 3."),
            "sod": _numerical("Serum sodium at day 3.", integer=True),
            "ph": _numerical("Arterial blood pH at day 3."),
            "glucose": _numerical("Glucose at day 3."),
            "bun": _numerical("Blood urea nitrogen at day 3."),
            "urine": _numerical("Urine output at day 3."),
            "adlp": _numerical(
                "Activities of daily living at day 3, by the patient.", integer=True
            ),
            "adls": _numerical(
                "Activities of daily living at day 3, by a surrogate.",
                roles=("redundant",),
                integer=True,
            ),
            "sfdm2": Column(
                pl.String,
                "categorical",
                roles=("leakage",),
                levels=(
                    "<2 mo. follow-up",
                    "Coma or Intub",
                    "SIP>=30",
                    "adl>=4 (>=5 if sur)",
                    "no(M2 and SIP pres)",
                ),
                description="Level of functional disability.",
            ),
            "adlsc": _numerical("Imputed activities of daily living, calibrated to a surrogate."),
        },
    )
    files: ClassVar[tuple[RemoteFile, ...]] = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Read the CSV file.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The frame, in the order of the file, where ``NaN`` is null.

        Raises:
            polars.exceptions.ColumnNotFoundError: if a column is
                missing.
            polars.exceptions.ComputeError: if a number cannot be
                parsed.
            polars.exceptions.InvalidOperationError: if a category of an
                enum is unknown.

        Example:
            ```pycon
            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from xaidata.datasets import Support2Dataset
            >>> columns = Support2Dataset.info.columns
            >>> with TemporaryDirectory() as directory:
            ...     path = Path(directory) / "support2.csv"
            ...     _ = path.write_text(f"{','.join(columns)}\n{','.join(['NaN'] * len(columns))}\n")
            ...     frame = Support2Dataset(data_dir=directory).read({"support2.csv": path})
            ...
            >>> frame["pafi"].to_list()
            [None]

            ```
        """
        return read_csv(paths[FILENAME], self.info.schema, null_values="NaN")
