r"""Contain the COMPAS recidivism dataset.

It has the defendants of Broward County (Florida) that ProPublica
studied in "Machine Bias" (
https://github.com/propublica/compas-analysis).
 It is used to evaluate NAMs, for example by Agarwal et al. (
https://arxiv.org/pdf/2004.13912).
It is downloaded from the
repository of ProPublica.

The data describes real people, with their names, dates of birth, sex
and race, and it is known to be biased. Do not use a model trained on it
to make decisions about people.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = ["CompasDataset", "fetch_compas"]

from typing import TYPE_CHECKING

import polars as pl

from xaidata.datasets.base import BaseDataset, RawData, RemoteFile
from xaidata.datasets.metadata import ColumnRole, ColumnType, Metadata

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
# The categorical columns and their categories, the ordered ones from the lowest.
CATEGORIES = {
    "sex": ("Female", "Male"),
    "race": ("African-American", "Asian", "Caucasian", "Hispanic", "Native American", "Other"),
    "age_cat": ("Less than 25", "25 - 45", "Greater than 45"),
    "c_charge_degree": ("M", "F"),
    "r_charge_degree": CHARGE_DEGREES,
    "vr_charge_degree": CHARGE_DEGREES,
    "score_text": ("Low", "Medium", "High"),
    "v_score_text": ("Low", "Medium", "High"),
}
# The columns of dates, written as ``YYYY-MM-DD`` in the file.
DATE_COLUMNS = (
    "compas_screening_date",
    "dob",
    "c_offense_date",
    "c_arrest_date",
    "r_offense_date",
    "r_jail_in",
    "r_jail_out",
    "vr_offense_date",
    "screening_date",
    "v_screening_date",
    "in_custody",
    "out_custody",
)
# The columns of dates and times, written as ``YYYY-MM-DD HH:MM:SS``.
DATETIME_COLUMNS = ("c_jail_in", "c_jail_out")
# The columns of the frame, in the order of the file.
SCHEMA = {
    "id": pl.Int64,
    "name": pl.String,
    "first": pl.String,
    "last": pl.String,
    "compas_screening_date": pl.Date,
    "sex": pl.Enum(CATEGORIES["sex"]),
    "dob": pl.Date,
    "age": pl.Int64,
    "age_cat": pl.Enum(CATEGORIES["age_cat"]),
    "race": pl.Enum(CATEGORIES["race"]),
    "juv_fel_count": pl.Int64,
    "decile_score": pl.Int64,
    "juv_misd_count": pl.Int64,
    "juv_other_count": pl.Int64,
    "priors_count": pl.Int64,
    "days_b_screening_arrest": pl.Int64,
    "c_jail_in": pl.Datetime("us"),
    "c_jail_out": pl.Datetime("us"),
    "c_case_number": pl.String,
    "c_offense_date": pl.Date,
    "c_arrest_date": pl.Date,
    "c_days_from_compas": pl.Int64,
    "c_charge_degree": pl.Enum(CATEGORIES["c_charge_degree"]),
    "c_charge_desc": pl.String,
    "is_recid": pl.Int64,
    "r_case_number": pl.String,
    "r_charge_degree": pl.Enum(CATEGORIES["r_charge_degree"]),
    "r_days_from_arrest": pl.Int64,
    "r_offense_date": pl.Date,
    "r_charge_desc": pl.String,
    "r_jail_in": pl.Date,
    "r_jail_out": pl.Date,
    "violent_recid": pl.Int64,
    "is_violent_recid": pl.Int64,
    "vr_case_number": pl.String,
    "vr_charge_degree": pl.Enum(CATEGORIES["vr_charge_degree"]),
    "vr_offense_date": pl.Date,
    "vr_charge_desc": pl.String,
    "type_of_assessment": pl.String,
    "decile_score_duplicated_0": pl.Int64,
    "score_text": pl.Enum(CATEGORIES["score_text"]),
    "screening_date": pl.Date,
    "v_type_of_assessment": pl.String,
    "v_decile_score": pl.Int64,
    "v_score_text": pl.Enum(CATEGORIES["v_score_text"]),
    "v_screening_date": pl.Date,
    "in_custody": pl.Date,
    "out_custody": pl.Date,
    "priors_count_duplicated_0": pl.Int64,
    "start": pl.Int64,
    "end": pl.Int64,
    "event": pl.Int64,
    "two_year_recid": pl.Int64,
}
# The type of the columns that are not identifiers, dates or free text.
CATEGORICAL_COLUMNS = (
    "sex",
    "race",
    "c_charge_degree",
    "is_recid",
    "r_charge_degree",
    "violent_recid",
    "is_violent_recid",
    "vr_charge_degree",
    "type_of_assessment",
    "v_type_of_assessment",
    "event",
    TARGET_NAME,
)
ORDINAL_COLUMNS = (
    "age_cat",
    "decile_score",
    "decile_score_duplicated_0",
    "score_text",
    "v_decile_score",
    "v_score_text",
)
NUMERICAL_COLUMNS = (
    "age",
    "juv_fel_count",
    "juv_misd_count",
    "juv_other_count",
    "priors_count",
    "days_b_screening_arrest",
    "c_days_from_compas",
    "r_days_from_arrest",
    "priors_count_duplicated_0",
    "start",
    "end",
)
IDENTIFIER_COLUMNS = (
    "id",
    "name",
    "first",
    "last",
    "c_case_number",
    "r_case_number",
    "vr_case_number",
)
TEXT_COLUMNS = ("c_charge_desc", "r_charge_desc", "vr_charge_desc")
SENSITIVE_COLUMNS = ("name", "first", "last", "sex", "dob", "age", "age_cat", "race")
# The columns about a new offense, or about what happened after the screening.
LEAKAGE_COLUMNS = (
    "is_recid",
    "r_case_number",
    "r_charge_degree",
    "r_days_from_arrest",
    "r_offense_date",
    "r_charge_desc",
    "r_jail_in",
    "r_jail_out",
    "violent_recid",
    "is_violent_recid",
    "vr_case_number",
    "vr_charge_degree",
    "vr_offense_date",
    "vr_charge_desc",
    "in_custody",
    "out_custody",
    "start",
    "end",
    "event",
)
# The columns of each role.
ROLE_COLUMNS = {
    ColumnRole.IDENTIFIER: IDENTIFIER_COLUMNS,
    ColumnRole.DATE: (*DATE_COLUMNS, *DATETIME_COLUMNS),
    ColumnRole.TEXT: TEXT_COLUMNS,
    ColumnRole.LEAKAGE: LEAKAGE_COLUMNS,
    ColumnRole.SENSITIVE: SENSITIVE_COLUMNS,
}


def _make_column_roles(
    role_columns: Mapping[ColumnRole, tuple[str, ...]],
) -> dict[str, tuple[ColumnRole, ...]]:
    r"""Give the roles of each column from the columns of each role.

    Args:
        role_columns: The columns of each role.

    Returns:
        The roles of each column, in the order of ``role_columns``.

    Example:
        ```pycon
        >>> from xaidata.datasets.compas import _make_column_roles
        >>> from xaidata.datasets.metadata import ColumnRole
        >>> roles = _make_column_roles({ColumnRole.TEXT: ("note",)})
        >>> [str(role) for role in roles["note"]]
        ['text']

        ```
    """
    result: dict[str, tuple[ColumnRole, ...]] = {}
    for role, names in role_columns.items():
        for name in names:
            result[name] = (*result.get(name, ()), role)
    return result


# ``map(str, ...)`` gives ``str`` keys to the type checkers, rather than the literal names.
COLUMN_TYPES: Mapping[str, str] = (
    dict.fromkeys(map(str, CATEGORICAL_COLUMNS), ColumnType.CATEGORICAL)
    | dict.fromkeys(map(str, ORDINAL_COLUMNS), ColumnType.ORDINAL)
    | dict.fromkeys(map(str, NUMERICAL_COLUMNS), ColumnType.NUMERICAL)
)


class CompasDataset(BaseDataset):
    r"""The COMPAS recidivism dataset of ProPublica.

    It has 7214 defendants and the columns of the file
    ``compas-scores-two-years.csv``. The target ``two_year_recid`` is 1
    if the defendant committed a new offense within two years, and 0
    otherwise. ``sex``, ``race``, ``age_cat``, ``c_charge_degree``,
    ``r_charge_degree``, ``vr_charge_degree``, ``score_text`` and
    ``v_score_text`` are enums. The columns of
    ``DATE_COLUMNS`` are dates and the ones of ``DATETIME_COLUMNS``
    are datetimes without time zone. ``violent_recid``, which is empty
    in the file, is an integer column of nulls. The other columns are
    integers or strings. The file has two columns named
    ``decile_score`` and two named ``priors_count``: the second ones
    are suffixed with ``_duplicated_0``.

    Each column that is not an identifier, a date or free text has a
    column type, a judgement to check. The positive class of the target
    is 1.

    No row is filtered and no feature is selected. Some columns, such
    as ``is_recid``, give the target away: choose the features. The
    columns of ``LEAKAGE_COLUMNS`` have the ``leakage`` role and the
    ones of ``SENSITIVE_COLUMNS`` the ``sensitive`` role. These roles
    are a judgement to check. The scores of the COMPAS tool
    (``decile_score``, ``score_text``, ...) have no role: they were
    computed at the screening, but they are predictions of another
    model.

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
        >>> dataset = CompasDataset()
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    name = "compas"
    version = 3
    license = "No license declared by ProPublica (https://github.com/propublica/compas-analysis)."
    target_names = (TARGET_NAME,)
    files = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)
    schema = SCHEMA
    num_rows = 7214
    metadata = Metadata(
        column_types=COLUMN_TYPES,
        column_roles=_make_column_roles(ROLE_COLUMNS),
        levels={TARGET_NAME: (0, 1)},
        positive_classes={TARGET_NAME: 1},
    )

    def _read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Read the CSV file.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The frame, where the categorical columns are enums and the
                dates are parsed.

        Raises:
            polars.exceptions.InvalidOperationError: if a category is
                unknown or a date does not have the expected format.
        """
        # The types are given: the columns of integers are parsed by the reader and the other
        # ones are read as strings, then cast. So identifiers keep their leading zeros.
        overrides = {
            name: pl.Int64 if dtype == pl.Int64 else pl.String for name, dtype in SCHEMA.items()
        }
        frame = pl.read_csv(paths[FILENAME], schema_overrides=overrides)
        return frame.with_columns(
            *(pl.col(name).cast(pl.Enum(categories)) for name, categories in CATEGORIES.items()),
            pl.col(DATE_COLUMNS).str.to_date("%Y-%m-%d"),
            pl.col(DATETIME_COLUMNS).str.to_datetime("%Y-%m-%d %H:%M:%S"),
        )


def fetch_compas(
    *,
    data_dir: Path | str | None = None,
    download: bool = True,
) -> RawData:
    r"""Load the COMPAS recidivism dataset, after downloading it if it is
    not available.

    See ``CompasDataset`` for the description of the data, in particular
    its sensitive attributes and biases.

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
        >>> from xaidata.datasets import fetch_compas
        >>> raw = fetch_compas()  # doctest: +SKIP
        >>> raw.frame.shape  # doctest: +SKIP
        (7214, 53)

        ```
    """
    return CompasDataset(data_dir=data_dir).fetch(download=download)
