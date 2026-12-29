r"""Contain the COMPAS recidivism dataset.

It has the defendants of Broward County (Florida) that ProPublica
studied in "Machine Bias". It is used to evaluate NAMs, for example by
Agarwal et al. It is downloaded from the repository of ProPublica.

The README of ProPublica describes no column. The columns that have a
description follow section 4.1.1 of Chen and Zhang, who name the features
of a simplified dataset ``x1``, ``x2``, ..., so the match with each column
is a judgement.

References:
- ProPublica: https://github.com/propublica/compas-analysis
- Agarwal et al.: https://arxiv.org/pdf/2004.13912
- Chen and Zhang: https://arxiv.org/pdf/2301.07060

The data describes real people, with their names, dates of birth, sex
and race, and it is known to be biased. Do not use a model trained on it
to make decisions about people.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = ["CompasDataset"]

from typing import TYPE_CHECKING

import polars as pl

from xaidata.core.base import BaseDataset, RemoteFile
from xaidata.core.info import Column, DatasetInfo
from xaidata.utils.csv import read_csv

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


FILENAME = "compas-scores-two-years.csv"
URL = (
    "https://raw.githubusercontent.com/propublica/compas-analysis/"
    "bafff5da3f2e45eca6c2d5055faad269defd135a/compas-scores-two-years.csv"
)
SHA256 = "c451db85908b2f7fef1d83203bedf6b71ecda0d5af468d82ae62178f91d0cc7d"
TARGET_NAME = "two_year_recid"
# The degrees of the charges of a new offense.
CHARGE_DEGREES = (
    "(CO3)",
    "(F1)",
    "(F2)",
    "(F3)",
    "(F5)",
    "(F6)",
    "(F7)",
    "(M1)",
    "(M2)",
    "(MO3)",
)


class CompasDataset(BaseDataset):
    r"""The COMPAS recidivism dataset of ProPublica.

    It has 7214 defendants and the columns of the file
    ``compas-scores-two-years.csv``. The target ``two_year_recid`` is 1
    if the defendant committed a new offense within two years, and 0
    otherwise. ``sex``, ``race``, ``age_cat``, ``c_charge_degree``,
    ``r_charge_degree``, ``vr_charge_degree``, ``score_text`` and
    ``v_score_text`` are enums. ``c_jail_in``
    and ``c_jail_out`` are datetimes without time zone and the other
    columns of dates are dates. ``violent_recid``, which is empty
    in the file, is an integer column of nulls. The other columns are
    integers or strings. The file has two columns named
    ``decile_score`` and two named ``priors_count``: the second ones
    are suffixed with ``_duplicated_0``.

    Eight columns have the ``redundant`` role, so they are never
    features: ``decile_score_duplicated_0`` and
    ``priors_count_duplicated_0`` are copies of ``decile_score`` and
    ``priors_count``, ``type_of_assessment``, ``v_type_of_assessment``
    and ``violent_recid`` are constant, and ``age_cat``, ``score_text``
    and ``v_score_text`` are functions (a binning) of ``age``,
    ``decile_score`` and ``v_decile_score``. The frame still has them.

    Each column that is not an identifier, a date or free text has a
    column type, a judgement to check. The positive class of the target
    is 1.

    The rows are sorted by all the columns, see ``RawData``: the first
    column is ``age``.

    No row is filtered and no column is removed. Some columns, such
    as ``is_recid``, give the target away: they have the ``leakage``
    role, so ``feature_names`` leaves them out, unless
    ``include_leakage=True``. The frame still has them. The
    ``leakage`` and ``sensitive`` roles of ``info.columns`` are a
    judgement to check. The scores of the COMPAS tool
    (``decile_score``, ``score_text``, ...) have no role: they were
    computed at the screening, but they are predictions of another
    model.

    The sensitive columns ``sex``, ``race`` and ``age`` are features,
    because fairness and explanation studies need them, and leaving
    them out does not remove their proxies.
    ``feature_names(exclude_roles=("sensitive",))`` leaves them out.

    The data has sensitive attributes and the names and dates of birth
    of real people, and it is known to be biased. Do not use a model
    trained on it to make decisions about people.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from xaidata.datasets import CompasDataset
        >>> dataset = CompasDataset(data_dir="~/data")
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    info = DatasetInfo(
        name="compas",
        source="https://github.com/propublica/compas-analysis",
        license="No license declared by ProPublica (https://github.com/propublica/compas-analysis).",
        targets=(TARGET_NAME,),
        num_rows=7214,
        columns={
            "id": Column(pl.Int64, roles=("identifier",)),
            "name": Column(pl.String, roles=("identifier", "sensitive")),
            "first": Column(pl.String, roles=("identifier", "sensitive")),
            "last": Column(pl.String, roles=("identifier", "sensitive")),
            "compas_screening_date": Column(pl.Date, roles=("date",)),
            "sex": Column(
                pl.Enum(["Female", "Male"]),
                "categorical",
                roles=("sensitive",),
                description="Sex of the defendant.",
            ),
            "dob": Column(pl.Date, roles=("date", "sensitive")),
            "age": Column(
                pl.Int64, "numerical", roles=("sensitive",), description="Age of the defendant."
            ),
            "age_cat": Column(
                pl.Enum(["Less than 25", "25 - 45", "Greater than 45"]),
                "ordinal",
                roles=("sensitive", "redundant"),
            ),
            "race": Column(
                pl.Enum(
                    [
                        "African-American",
                        "Asian",
                        "Caucasian",
                        "Hispanic",
                        "Native American",
                        "Other",
                    ]
                ),
                "categorical",
                roles=("sensitive",),
                description="Race of the defendant.",
            ),
            "juv_fel_count": Column(
                pl.Int64, "numerical", description="Number of felony charges as a juvenile."
            ),
            "decile_score": Column(
                pl.Int64,
                "ordinal",
                levels=tuple(range(1, 11)),
                description="COMPAS risk score of recidivism, from 1 (low) to 10 (high).",
            ),
            "juv_misd_count": Column(
                pl.Int64, "numerical", description="Number of misdemeanor charges as a juvenile."
            ),
            "juv_other_count": Column(pl.Int64, "numerical"),
            "priors_count": Column(
                pl.Int64, "numerical", description="Number of charges outside of the juvenile ones."
            ),
            "days_b_screening_arrest": Column(pl.Int64, "numerical"),
            "c_jail_in": Column(pl.Datetime("us"), roles=("date",)),
            "c_jail_out": Column(pl.Datetime("us"), roles=("date",)),
            "c_case_number": Column(pl.String, roles=("identifier",)),
            "c_offense_date": Column(pl.Date, roles=("date",)),
            "c_arrest_date": Column(pl.Date, roles=("date",)),
            "c_days_from_compas": Column(pl.Int64, "numerical"),
            "c_charge_degree": Column(
                pl.Enum(["M", "F"]),
                "categorical",
                description="Degree of the charge: misdemeanor or felony.",
            ),
            "c_charge_desc": Column(pl.String, roles=("text",)),
            "is_recid": Column(pl.Int64, "categorical", roles=("leakage",), levels=(0, 1)),
            "r_case_number": Column(pl.String, roles=("identifier", "leakage")),
            "r_charge_degree": Column(pl.Enum(CHARGE_DEGREES), "categorical", roles=("leakage",)),
            "r_days_from_arrest": Column(pl.Int64, "numerical", roles=("leakage",)),
            "r_offense_date": Column(pl.Date, roles=("date", "leakage")),
            "r_charge_desc": Column(pl.String, roles=("text", "leakage")),
            "r_jail_in": Column(pl.Date, roles=("date", "leakage")),
            "r_jail_out": Column(pl.Date, roles=("date", "leakage")),
            "violent_recid": Column(pl.Int64, "categorical", roles=("leakage", "redundant")),
            "is_violent_recid": Column(pl.Int64, "categorical", roles=("leakage",), levels=(0, 1)),
            "vr_case_number": Column(pl.String, roles=("identifier", "leakage")),
            "vr_charge_degree": Column(pl.Enum(CHARGE_DEGREES), "categorical", roles=("leakage",)),
            "vr_offense_date": Column(pl.Date, roles=("date", "leakage")),
            "vr_charge_desc": Column(pl.String, roles=("text", "leakage")),
            "type_of_assessment": Column(pl.String, "categorical", roles=("redundant",)),
            "decile_score_duplicated_0": Column(pl.Int64, "ordinal", roles=("redundant",)),
            "score_text": Column(
                pl.Enum(["Low", "Medium", "High"]), "ordinal", roles=("redundant",)
            ),
            "screening_date": Column(pl.Date, roles=("date",)),
            "v_type_of_assessment": Column(pl.String, "categorical", roles=("redundant",)),
            "v_decile_score": Column(pl.Int64, "ordinal", levels=tuple(range(1, 11))),
            "v_score_text": Column(
                pl.Enum(["Low", "Medium", "High"]), "ordinal", roles=("redundant",)
            ),
            "v_screening_date": Column(pl.Date, roles=("date",)),
            "in_custody": Column(pl.Date, roles=("date", "leakage")),
            "out_custody": Column(pl.Date, roles=("date", "leakage")),
            "priors_count_duplicated_0": Column(pl.Int64, "numerical", roles=("redundant",)),
            "start": Column(pl.Int64, "numerical", roles=("leakage",)),
            "end": Column(pl.Int64, "numerical", roles=("leakage",)),
            "event": Column(pl.Int64, "categorical", roles=("leakage",), levels=(0, 1)),
            "two_year_recid": Column(
                pl.Int64,
                "categorical",
                levels=(0, 1),
                positive_class=1,
                description="Whether the defendant committed a new offense within two years.",
            ),
        },
    )
    files = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Read the CSV file.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The frame, where the categorical columns are enums and the
                dates are parsed.

        Raises:
            polars.exceptions.ComputeError: if a number cannot be parsed.
            polars.exceptions.InvalidOperationError: if a category is
                unknown or a date does not have the expected format.

        Example:
            ```pycon
            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from xaidata.datasets import CompasDataset
            >>> with TemporaryDirectory() as directory:
            ...     path = Path(directory) / "compas-scores-two-years.csv"
            ...     _ = path.write_text(",".join(CompasDataset.info.columns) + "\n")
            ...     paths = {"compas-scores-two-years.csv": path}
            ...     frame = CompasDataset(data_dir=directory).read(paths)
            ...
            >>> frame.shape
            (0, 53)

            ```
        """
        return read_csv(paths[FILENAME], self.info.schema)
