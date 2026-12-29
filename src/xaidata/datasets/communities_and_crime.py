r"""Contain the Communities and Crime dataset.

It combines the 1990 US census, the 1990 LEMAS survey of law enforcement
and the 1995 FBI crime reports for communities of the United States. It
is used to evaluate NAM-like models, for example by IGANN Sparse. It is
downloaded from the UCI Machine Learning Repository
(https://archive.ics.uci.edu/dataset/183/communities+and+crime), which
declares the license CC BY 4.0. The descriptions of the columns follow
the file ``communities.names`` of the archive.

The data has the racial composition of communities and crime rates, and
it is known to be biased. Do not use a model trained on it to make
decisions about people.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = ["CommunitiesAndCrimeDataset"]

from typing import TYPE_CHECKING

import polars as pl

from xaidata.core.base import BaseDataset, RemoteFile
from xaidata.core.info import Column, DatasetInfo
from xaidata.utils.archive import read_zip_member
from xaidata.utils.csv import read_csv

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


FILENAME = "communities_and_crime.zip"
URL = "https://archive.ics.uci.edu/static/public/183/communities+and+crime.zip"
SHA256 = "f0dcda420cdecc4dcf58939f6e6e637969d14ac8f95da1abde495088714c5038"
MEMBER = "communities.data"
TARGET_NAME = "ViolentCrimesPerPop"
# The description of each column, after ``communities.names``, in the order of the
# data file, which has no header.
DESCRIPTIONS = {
    "state": (
        "US state (by number) - not counted as predictive above, but if considered, should be "
        "considered nominal."
    ),
    "county": "Numeric code for county - not predictive, and many missing values.",
    "community": "Numeric code for community - not predictive and many missing values.",
    "communityname": "Community name - not predictive - for information only.",
    "fold": (
        "Fold number for non-random 10 fold cross validation, potentially useful for "
        "debugging, paired tests - not predictive."
    ),
    "population": "Population for community.",
    "householdsize": "Mean people per household.",
    "racepctblack": "Percentage of population that is african american.",
    "racePctWhite": "Percentage of population that is caucasian.",
    "racePctAsian": "Percentage of population that is of asian heritage.",
    "racePctHisp": "Percentage of population that is of hispanic heritage.",
    "agePct12t21": "Percentage of population that is 12-21 in age.",
    "agePct12t29": "Percentage of population that is 12-29 in age.",
    "agePct16t24": "Percentage of population that is 16-24 in age.",
    "agePct65up": "Percentage of population that is 65 and over in age.",
    "numbUrban": "Number of people living in areas classified as urban.",
    "pctUrban": "Percentage of people living in areas classified as urban.",
    "medIncome": "Median household income.",
    "pctWWage": "Percentage of households with wage or salary income in 1989.",
    "pctWFarmSelf": "Percentage of households with farm or self employment income in 1989.",
    "pctWInvInc": "Percentage of households with investment / rent income in 1989.",
    "pctWSocSec": "Percentage of households with social security income in 1989.",
    "pctWPubAsst": "Percentage of households with public assistance income in 1989.",
    "pctWRetire": "Percentage of households with retirement income in 1989.",
    "medFamInc": (
        "Median family income (differs from household income for non-family households)."
    ),
    "perCapInc": "Per capita income.",
    "whitePerCap": "Per capita income for caucasians.",
    "blackPerCap": "Per capita income for african americans.",
    "indianPerCap": "Per capita income for native americans.",
    "AsianPerCap": "Per capita income for people with asian heritage.",
    "OtherPerCap": "Per capita income for people with 'other' heritage.",
    "HispPerCap": "Per capita income for people with hispanic heritage.",
    "NumUnderPov": "Number of people under the poverty level.",
    "PctPopUnderPov": "Percentage of people under the poverty level.",
    "PctLess9thGrade": "Percentage of people 25 and over with less than a 9th grade education.",
    "PctNotHSGrad": "Percentage of people 25 and over that are not high school graduates.",
    "PctBSorMore": (
        "Percentage of people 25 and over with a bachelors degree or higher education."
    ),
    "PctUnemployed": "Percentage of people 16 and over, in the labor force, and unemployed.",
    "PctEmploy": "Percentage of people 16 and over who are employed.",
    "PctEmplManu": "Percentage of people 16 and over who are employed in manufacturing.",
    "PctEmplProfServ": (
        "Percentage of people 16 and over who are employed in professional services."
    ),
    "PctOccupManu": "Percentage of people 16 and over who are employed in manufacturing.",
    "PctOccupMgmtProf": (
        "Percentage of people 16 and over who are employed in management or professional "
        "occupations."
    ),
    "MalePctDivorce": "Percentage of males who are divorced.",
    "MalePctNevMarr": "Percentage of males who have never married.",
    "FemalePctDiv": "Percentage of females who are divorced.",
    "TotalPctDiv": "Percentage of population who are divorced.",
    "PersPerFam": "Mean number of people per family.",
    "PctFam2Par": "Percentage of families (with kids) that are headed by two parents.",
    "PctKids2Par": "Percentage of kids in family housing with two parents.",
    "PctYoungKids2Par": "Percent of kids 4 and under in two parent households.",
    "PctTeen2Par": "Percent of kids age 12-17 in two parent households.",
    "PctWorkMomYoungKids": "Percentage of moms of kids 6 and under in labor force.",
    "PctWorkMom": "Percentage of moms of kids under 18 in labor force.",
    "NumIlleg": "Number of kids born to never married.",
    "PctIlleg": "Percentage of kids born to never married.",
    "NumImmig": "Total number of people known to be foreign born.",
    "PctImmigRecent": "Percentage of immigrants who immigrated within last 3 years.",
    "PctImmigRec5": "Percentage of immigrants who immigrated within last 5 years.",
    "PctImmigRec8": "Percentage of immigrants who immigrated within last 8 years.",
    "PctImmigRec10": "Percentage of immigrants who immigrated within last 10 years.",
    "PctRecentImmig": "Percent of population who have immigrated within the last 3 years.",
    "PctRecImmig5": "Percent of population who have immigrated within the last 5 years.",
    "PctRecImmig8": "Percent of population who have immigrated within the last 8 years.",
    "PctRecImmig10": "Percent of population who have immigrated within the last 10 years.",
    "PctSpeakEnglOnly": "Percent of people who speak only English.",
    "PctNotSpeakEnglWell": "Percent of people who do not speak English well.",
    "PctLargHouseFam": "Percent of family households that are large (6 or more).",
    "PctLargHouseOccup": "Percent of all occupied households that are large (6 or more people).",
    "PersPerOccupHous": "Mean persons per household.",
    "PersPerOwnOccHous": "Mean persons per owner occupied household.",
    "PersPerRentOccHous": "Mean persons per rental household.",
    "PctPersOwnOccup": "Percent of people in owner occupied households.",
    "PctPersDenseHous": "Percent of persons in dense housing (more than 1 person per room).",
    "PctHousLess3BR": "Percent of housing units with less than 3 bedrooms.",
    "MedNumBR": "Median number of bedrooms.",
    "HousVacant": "Number of vacant households.",
    "PctHousOccup": "Percent of housing occupied.",
    "PctHousOwnOcc": "Percent of households owner occupied.",
    "PctVacantBoarded": "Percent of vacant housing that is boarded up.",
    "PctVacMore6Mos": "Percent of vacant housing that has been vacant more than 6 months.",
    "MedYrHousBuilt": "Median year housing units built.",
    "PctHousNoPhone": (
        "Percent of occupied housing units without phone (in 1990, this was rare!)."
    ),
    "PctWOFullPlumb": "Percent of housing without complete plumbing facilities.",
    "OwnOccLowQuart": "Owner occupied housing - lower quartile value.",
    "OwnOccMedVal": "Owner occupied housing - median value.",
    "OwnOccHiQuart": "Owner occupied housing - upper quartile value.",
    "RentLowQ": "Rental housing - lower quartile rent.",
    "RentMedian": "Rental housing - median rent (Census variable H32B from file STF1A).",
    "RentHighQ": "Rental housing - upper quartile rent.",
    "MedRent": ("Median gross rent (Census variable H43A from file STF3A - includes utilities)."),
    "MedRentPctHousInc": "Median gross rent as a percentage of household income.",
    "MedOwnCostPctInc": (
        "Median owners cost as a percentage of household income - for owners with a mortgage."
    ),
    "MedOwnCostPctIncNoMtg": (
        "Median owners cost as a percentage of household income - for owners without a mortgage."
    ),
    "NumInShelters": "Number of people in homeless shelters.",
    "NumStreet": "Number of homeless people counted in the street.",
    "PctForeignBorn": "Percent of people foreign born.",
    "PctBornSameState": "Percent of people born in the same state as currently living.",
    "PctSameHouse85": ("Percent of people living in the same house as in 1985 (5 years before)."),
    "PctSameCity85": "Percent of people living in the same city as in 1985 (5 years before).",
    "PctSameState85": ("Percent of people living in the same state as in 1985 (5 years before)."),
    "LemasSwornFT": "Number of sworn full time police officers.",
    "LemasSwFTPerPop": "Sworn full time police officers per 100K population.",
    "LemasSwFTFieldOps": (
        "Number of sworn full time police officers in field operations (on the street as "
        "opposed to administrative etc)."
    ),
    "LemasSwFTFieldPerPop": (
        "Sworn full time police officers in field operations (on the street as opposed to "
        "administrative etc) per 100K population."
    ),
    "LemasTotalReq": "Total requests for police.",
    "LemasTotReqPerPop": "Total requests for police per 100K population.",
    "PolicReqPerOffic": "Total requests for police per police officer.",
    "PolicPerPop": "Police officers per 100K population.",
    "RacialMatchCommPol": (
        "A measure of the racial match between the community and the police force. High "
        "values indicate proportions in community and police force are similar."
    ),
    "PctPolicWhite": "Percent of police that are caucasian.",
    "PctPolicBlack": "Percent of police that are african american.",
    "PctPolicHisp": "Percent of police that are hispanic.",
    "PctPolicAsian": "Percent of police that are asian.",
    "PctPolicMinor": "Percent of police that are minority of any kind.",
    "OfficAssgnDrugUnits": "Number of officers assigned to special drug units.",
    "NumKindsDrugsSeiz": "Number of different kinds of drugs seized.",
    "PolicAveOTWorked": "Police average overtime worked.",
    "LandArea": "Land area in square miles.",
    "PopDens": "Population density in persons per square mile.",
    "PctUsePubTrans": "Percent of people using public transit for commuting.",
    "PolicCars": "Number of police cars.",
    "PolicOperBudg": "Police operating budget.",
    "LemasPctPolicOnPatr": "Percent of sworn full time police officers on patrol.",
    "LemasGangUnitDeploy": "Gang unit deployed.",
    "LemasPctOfficDrugUn": "Percent of officers assigned to drug units.",
    "PolicBudgPerPop": "Police operating budget per population.",
    "ViolentCrimesPerPop": "Total number of violent crimes per 100K population.",
}
COLUMNS = tuple(DESCRIPTIONS)
# The columns that the source calls "not predictive".
IDENTIFIERS = ("state", "county", "community", "communityname", "fold")
# The columns about a race or an origin, a judgement to check.
SENSITIVE_COLUMNS = (
    "racepctblack",
    "racePctWhite",
    "racePctAsian",
    "racePctHisp",
    "whitePerCap",
    "blackPerCap",
    "indianPerCap",
    "AsianPerCap",
    "OtherPerCap",
    "HispPerCap",
    "RacialMatchCommPol",
    "PctPolicWhite",
    "PctPolicBlack",
    "PctPolicHisp",
    "PctPolicAsian",
    "PctPolicMinor",
)


def _column(name: str) -> Column:
    r"""Declare one column.

    Args:
        name: The name of the column.

    Returns:
        The declaration.

    Raises:
        KeyError: if the column is unknown.

    Example:
        ```pycon
        >>> from xaidata.datasets.communities_and_crime import _column
        >>> str(_column("population").type)
        'numerical'

        ```
    """
    description = DESCRIPTIONS[name]
    if name in IDENTIFIERS:
        dtype = pl.String if name == "communityname" else pl.Int64
        return Column(dtype, roles=("identifier",), description=description)
    roles = ("sensitive",) if name in SENSITIVE_COLUMNS else ()
    return Column(pl.Float64, "numerical", roles=roles, description=description)


class CommunitiesAndCrimeDataset(BaseDataset):
    r"""The Communities and Crime dataset of UCI.

    It has 1994 communities and 122 features. The target
    ``ViolentCrimesPerPop`` is the number of violent crimes per
    population. The source normalized the numerical values, the target
    included, between 0 and 1, so the units of the descriptions are those
    before the normalization. ``state``, ``county``, ``community``,
    ``communityname`` and ``fold`` are not predictive according to the
    source: they have the ``identifier`` role.

    The source writes a missing value as ``?``, which is read as a null.
    Many columns of the police survey are mostly missing. The columns
    about a race or an origin have the ``sensitive`` role.

    The file has no header, so the names of the columns follow
    ``communities.names``. No row is filtered and no column is removed.
    The rows are sorted by all the columns, see ``RawData``.

    The data is known to be biased. Do not use a model trained on it to
    make decisions about people.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.

    Example:
        ```pycon
        >>> from xaidata.datasets import CommunitiesAndCrimeDataset
        >>> dataset = CommunitiesAndCrimeDataset(data_dir="~/data")
        >>> raw = dataset.fetch()  # doctest: +SKIP

        ```
    """

    info = DatasetInfo(
        name="communities_and_crime",
        source="https://archive.ics.uci.edu/dataset/183/communities+and+crime",
        license="CC BY 4.0, as declared by the UCI Machine Learning Repository.",
        targets=(TARGET_NAME,),
        num_rows=1994,
        columns={name: _column(name) for name in COLUMNS},
    )
    files = (RemoteFile(FILENAME, url=URL, sha256=SHA256),)

    def read(self, paths: Mapping[str, Path]) -> pl.DataFrame:
        r"""Read the data file of the archive.

        Args:
            paths: The path of each file, indexed by its filename.

        Returns:
            The frame, in the order of the file, where ``?`` is null.

        Raises:
            KeyError: if the archive does not have the data file.
            polars.exceptions.ComputeError: if a line has too many
                values or a number cannot be parsed.
            polars.exceptions.SchemaError: if the first line does not
                have one value per column.

        Example:
            ```pycon
            >>> import zipfile
            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from xaidata.datasets import CommunitiesAndCrimeDataset
            >>> columns = CommunitiesAndCrimeDataset.info.columns
            >>> with TemporaryDirectory() as directory:
            ...     path = Path(directory) / "communities_and_crime.zip"
            ...     with zipfile.ZipFile(path, mode="w") as archive:
            ...         archive.writestr("communities.data", ",".join("?" for _ in columns))
            ...     dataset = CommunitiesAndCrimeDataset(data_dir=directory)
            ...     frame = dataset.read({"communities_and_crime.zip": path})
            ...
            >>> frame["county"].to_list()
            [None]

            ```
        """
        content = read_zip_member(paths[FILENAME], MEMBER)
        schema = {name: self.info.schema[name] for name in COLUMNS}
        return read_csv(content, schema, has_header=False, null_values="?")
