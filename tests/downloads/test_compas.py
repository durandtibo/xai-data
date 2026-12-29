r"""Test the real download of COMPAS.

It needs the network.
"""

from __future__ import annotations

import datetime

import polars as pl
import pytest

from tests.conftest import downloads_enabled
from xaidata.datasets import CompasDataset, fetch_dataset

# The redundant columns that are the binning of another one.
BINNED_COLUMNS = {"age_cat": "age", "score_text": "decile_score", "v_score_text": "v_decile_score"}


# The dataset is downloaded once for the tests of the module.
@pytest.fixture(scope="module")
def frame(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    return fetch_dataset("compas", data_dir=tmp_path_factory.mktemp("data")).frame


###################################
#     Tests for fetch_dataset     #
###################################


@downloads_enabled
def test_fetch_compas_shape(frame: pl.DataFrame) -> None:
    assert frame.shape == (7214, 53)


@downloads_enabled
def test_fetch_compas_columns(frame: pl.DataFrame) -> None:
    assert frame.columns == [
        "age",
        "age_cat",
        "c_arrest_date",
        "c_case_number",
        "c_charge_degree",
        "c_charge_desc",
        "c_days_from_compas",
        "c_jail_in",
        "c_jail_out",
        "c_offense_date",
        "compas_screening_date",
        "days_b_screening_arrest",
        "decile_score",
        "decile_score_duplicated_0",
        "dob",
        "end",
        "event",
        "first",
        "id",
        "in_custody",
        "is_recid",
        "is_violent_recid",
        "juv_fel_count",
        "juv_misd_count",
        "juv_other_count",
        "last",
        "name",
        "out_custody",
        "priors_count",
        "priors_count_duplicated_0",
        "r_case_number",
        "r_charge_degree",
        "r_charge_desc",
        "r_days_from_arrest",
        "r_jail_in",
        "r_jail_out",
        "r_offense_date",
        "race",
        "score_text",
        "screening_date",
        "sex",
        "start",
        "two_year_recid",
        "type_of_assessment",
        "v_decile_score",
        "v_score_text",
        "v_screening_date",
        "v_type_of_assessment",
        "violent_recid",
        "vr_case_number",
        "vr_charge_degree",
        "vr_charge_desc",
        "vr_offense_date",
    ]


@downloads_enabled
def test_fetch_compas_dates(frame: pl.DataFrame) -> None:
    assert frame.schema["dob"] == pl.Date
    assert frame.schema["c_jail_in"] == pl.Datetime("us")


@downloads_enabled
def test_fetch_compas_first_row(frame: pl.DataFrame) -> None:
    assert frame.row(0) == (
        18,
        "Less than 25",
        None,
        "14006412CF10A",
        "F",
        "Burglary Conveyance Unoccup",
        32,
        datetime.datetime.fromisoformat("2014-08-09 03:38:35"),
        datetime.datetime.fromisoformat("2014-08-10 12:29:20"),
        datetime.date(2014, 4, 14),
        datetime.date(2014, 5, 16),
        85,
        8,
        8,
        datetime.date(1997, 8, 1),
        85,
        0,
        "zachary",
        5670,
        datetime.date(2014, 8, 9),
        1,
        0,
        5,
        0,
        0,
        "brooks",
        "zachary brooks",
        datetime.date(2014, 8, 10),
        4,
        4,
        "15011063CF10A",
        "(F3)",
        "Burglary Conveyance Unoccup",
        None,
        None,
        None,
        datetime.date(2015, 7, 23),
        "Caucasian",
        "High",
        datetime.date(2014, 5, 16),
        "Male",
        0,
        1,
        "Risk of Recidivism",
        8,
        "High",
        datetime.date(2014, 5, 16),
        "Risk of Violence",
        None,
        None,
        None,
        None,
        None,
    )


@downloads_enabled
def test_fetch_compas_last_row(frame: pl.DataFrame) -> None:
    assert frame.row(-1) == (
        96,
        "Greater than 45",
        None,
        "14004376CF10A",
        "F",
        "Aggravated Assault W/Dead Weap",
        3,
        datetime.datetime.fromisoformat("2014-03-28 12:45:33"),
        datetime.datetime.fromisoformat("2014-03-29 09:09:59"),
        datetime.date(2014, 3, 28),
        datetime.date(2014, 3, 31),
        -3,
        2,
        2,
        datetime.date(1919, 10, 14),
        178,
        1,
        "jorge",
        3989,
        datetime.date(2014, 9, 25),
        1,
        0,
        0,
        0,
        0,
        "castro",
        "jorge castro",
        datetime.date(2014, 10, 8),
        2,
        2,
        "14014182MM10A",
        "(M2)",
        "Petit Theft",
        0,
        datetime.date(2014, 9, 25),
        datetime.date(2014, 10, 8),
        datetime.date(2014, 9, 25),
        "Hispanic",
        "Low",
        datetime.date(2014, 3, 31),
        "Male",
        0,
        1,
        "Risk of Recidivism",
        1,
        "Low",
        datetime.date(2014, 3, 31),
        "Risk of Violence",
        None,
        None,
        None,
        None,
        None,
    )


@downloads_enabled
def test_fetch_compas_sums(frame: pl.DataFrame) -> None:
    sums = frame.select(pl.selectors.numeric().sum()).row(0, named=True)
    assert sums == {
        "id": 39686059,
        "age": 251177,
        "juv_fel_count": 485,
        "decile_score": 32532,
        "juv_misd_count": 656,
        "juv_other_count": 789,
        "priors_count": 25050,
        "days_b_screening_arrest": 22826,
        "c_days_from_compas": 415204,
        "is_recid": 3471,
        "r_days_from_arrest": 46944,
        "violent_recid": 0,
        "is_violent_recid": 819,
        "decile_score_duplicated_0": 32532,
        "v_decile_score": 26633,
        "priors_count_duplicated_0": 25050,
        "start": 82709,
        "end": 3992492,
        "event": 2762,
        "two_year_recid": 3251,
    }


@downloads_enabled
@pytest.mark.parametrize(
    "name",
    [
        name
        for name, column in CompasDataset.info.columns.items()
        if "redundant" in column.roles and name not in BINNED_COLUMNS
    ],
)
def test_fetch_compas_redundant_column(frame: pl.DataFrame, name: str) -> None:
    series = frame[name]
    constant = series.n_unique() == 1
    copy = any(series.equals(frame[other]) for other in frame.columns if other != name)
    assert constant or copy


@downloads_enabled
@pytest.mark.parametrize(("name", "source"), list(BINNED_COLUMNS.items()))
def test_fetch_compas_binned_column(frame: pl.DataFrame, name: str, source: str) -> None:
    # Each value of the source gives one value only, so the column is a function of it.
    assert frame.group_by(source).agg(pl.col(name).n_unique())[name].max() == 1
