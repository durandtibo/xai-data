r"""Contain the Adult (Census Income) dataset.

It has adults of the 1994 US census database, and whether they earn more
than 50,000 dollars a year. It is used to evaluate NAM-like models, for
example by NODE-GAM. It is downloaded from the UCI Machine Learning
Repository (https://archive.ics.uci.edu/dataset/2/adult), which declares
the license CC BY 4.0.

The data has sensitive attributes, such as the sex and the race, and it
is an old census that is known to be biased. Do not use a model trained
on it to make decisions about people.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = ["AdultDataset"]

from typing import TYPE_CHECKING

import polars as pl

from xaidata.core.base import BaseDataset, RemoteFile
from xaidata.core.info import Column, DatasetInfo
from xaidata.utils.archive import read_zip_member

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


FILENAME = "adult.zip"
URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
SHA256 = "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb"
# The two files of the source: the training and the test sets.
MEMBERS = ("adult.data", "adult.test")
TARGET_NAME = "income"
CLASS_NAMES = ("<=50K", ">50K")
# The columns, in the order of the files.
COLUMNS = (
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    TARGET_NAME,
)
WORKCLASSES = (
    "Federal-gov",
    "Local-gov",
    "Never-worked",
    "Private",
    "Self-emp-inc",
    "Self-emp-not-inc",
    "State-gov",
    "Without-pay",
)
EDUCATIONS = (
    "Preschool",
    "1st-4th",
    "5th-6th",
    "7th-8th",
    "9th",
    "10th",
    "11th",
    "12th",
    "HS-grad",
    "Some-college",
    "Assoc-voc",
    "Assoc-acdm",
    "Bachelors",
    "Masters",
    "Prof-school",
    "Doctorate",
)
MARITAL_STATUSES = (
    "Divorced",
    "Married-AF-spouse",
    "Married-civ-spouse",
    "Married-spouse-absent",
    "Never-married",
    "Separated",
    "Widowed",
)
OCCUPATIONS = (
    "Adm-clerical",
    "Armed-Forces",
    "Craft-repair",
    "Exec-managerial",
    "Farming-fishing",
    "Handlers-cleaners",
    "Machine-op-inspct",
    "Other-service",
    "Priv-house-serv",
    "Prof-specialty",
    "Protective-serv",
    "Sales",
    "Tech-support",
    "Transport-moving",
)
RELATIONSHIPS = (
    "Husband",
    "Not-in-family",
    "Other-relative",
    "Own-child",
    "Unmarried",
    "Wife",
)
RACES = ("Amer-Indian-Eskimo", "Asian-Pac-Islander", "Black", "Other", "White")
COUNTRIES = (
    "Cambodia",
    "Canada",
    "China",
    "Columbia",
    "Cuba",
    "Dominican-Republic",
    "Ecuador",
    "El-Salvador",
    "England",
    "France",
    "Germany",
    "Greece",
    "Guatemala",
    "Haiti",
    "Holand-Netherlands",
    "Honduras",
    "Hong",
    "Hungary",
    "India",
    "Iran",
    "Ireland",
    "Italy",
    "Jamaica",
    "Japan",
    "Laos",
    "Mexico",
    "Nicaragua",
    "Outlying-US(Guam-USVI-etc)",
    "Peru",
    "Philippines",
    "Poland",
    "Portugal",
    "Puerto-Rico",
    "Scotland",
    "South",
    "Taiwan",
    "Thailand",
    "Trinadad&Tobago",
    "United-States",
    "Vietnam",
    "Yugoslavia",
)


class AdultDataset(BaseDataset):
    r"""The Adult (Census Income) dataset of UCI.

    It has 48842 adults: the rows of the training file (32561) and of the
    test file (16281) of the source. Which file a row comes from is not
    kept. The target ``income`` is ``<=50K`` or ``>50K``, the positive
    class. The test file ends each value of the target with a dot, which
    is removed, and the spaces around the values are removed. No row is
    filtered and no column is removed. The rows are sorted by all the
    columns, see ``RawData``.

    ``workclass``, ``occupation`` and ``native-country`` use ``?`` for a
    missing value: it is their ``missing_codes``, and
    ``replace_missing_values`` replaces it by nulls. ``education`` has
    the ``redundant`` role, because ``education-num`` is the same
    information as an integer. ``fnlwgt`` is the weight that the census
    gives to the row. The ``sensitive`` roles of ``age``, ``race``,
    ``sex`` and ``native-country`` are a judgement to check.

    The data has sensitive attributes and it is known to be biased. Do
    not use a model trained on it to make decisions about people.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from xaidata.datasets import AdultDataset
        >>> dataset = AdultDataset(data_dir="~/data")
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    info = DatasetInfo(
        name="adult",
        source="https://archive.ics.uci.edu/dataset/2/adult",
        license="CC BY 4.0, as declared by the UCI Machine Learning Repository.",
        targets=(TARGET_NAME,),
        num_rows=48842,
        columns={
            "age": Column(pl.Int64, "numerical", roles=("sensitive",), description="Age in years."),
            "workclass": Column(
                pl.String,
                "categorical",
                levels=WORKCLASSES,
                missing_codes=("?",),
                description="Kind of employer.",
            ),
            "fnlwgt": Column(
                pl.Int64, "numerical", description="Weight given to the row by the census."
            ),
            "education": Column(
                pl.Enum(EDUCATIONS),
                "ordinal",
                roles=("redundant",),
                description="Highest level of education.",
            ),
            "education-num": Column(
                pl.Int64,
                "ordinal",
                levels=tuple(range(1, 17)),
                description="Highest level of education, as an integer.",
            ),
            "marital-status": Column(
                pl.Enum(MARITAL_STATUSES), "categorical", description="Marital status."
            ),
            "occupation": Column(
                pl.String,
                "categorical",
                levels=OCCUPATIONS,
                missing_codes=("?",),
                description="Occupation.",
            ),
            "relationship": Column(
                pl.Enum(RELATIONSHIPS), "categorical", description="Role in the family."
            ),
            "race": Column(
                pl.Enum(RACES), "categorical", roles=("sensitive",), description="Race."
            ),
            "sex": Column(
                pl.Enum(["Female", "Male"]),
                "categorical",
                roles=("sensitive",),
                description="Sex.",
            ),
            "capital-gain": Column(pl.Int64, "numerical", description="Capital gains."),
            "capital-loss": Column(pl.Int64, "numerical", description="Capital losses."),
            "hours-per-week": Column(pl.Int64, "numerical", description="Hours worked per week."),
            "native-country": Column(
                pl.String,
                "categorical",
                roles=("sensitive",),
                levels=COUNTRIES,
                missing_codes=("?",),
                description="Country of origin.",
            ),
            TARGET_NAME: Column(
                pl.Enum(CLASS_NAMES),
                "categorical",
                positive_class=">50K",
                description="Whether the yearly income is over 50,000 dollars.",
            ),
        },
    )
    files = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Read the training and test files of the archive.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The rows of the two files, one after the other.

        Raises:
            KeyError: if the archive does not have one of the files.
            polars.exceptions.ComputeError: if a line has too many
                values.
            polars.exceptions.InvalidOperationError: if a number cannot
                be parsed or a category of an enum is unknown.

        Example:
            ```pycon
            >>> import zipfile
            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from xaidata.datasets import AdultDataset
            >>> row = "39, ?, 1, HS-grad, 9, Divorced, ?, Wife, White, Female, 0, 0, 40, ?"
            >>> with TemporaryDirectory() as directory:
            ...     path = Path(directory) / "adult.zip"
            ...     with zipfile.ZipFile(path, mode="w") as archive:
            ...         archive.writestr("adult.data", f"{row}, <=50K\n\n")
            ...         archive.writestr("adult.test", f"|header\n{row}, >50K.\n")
            ...     frame = AdultDataset(data_dir=directory).read({"adult.zip": path})
            ...
            >>> frame["income"].to_list()
            ['<=50K', '>50K']

            ```
        """
        schema = dict.fromkeys(COLUMNS, pl.String)
        frames = [
            pl.read_csv(
                read_zip_member(paths[FILENAME], member),
                has_header=False,
                schema=schema,
                comment_prefix="|",
            )
            for member in MEMBERS
        ]
        return (
            pl.concat(frames)
            # The files end with an empty line.
            .filter(~pl.all_horizontal(pl.all().is_null()))
            .with_columns(pl.all().str.strip_chars())
            .with_columns(pl.col(TARGET_NAME).str.strip_suffix("."))
            .cast(dict(self.info.schema))
        )
