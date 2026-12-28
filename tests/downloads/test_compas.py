r"""Test the real download of COMPAS.

It needs the network.
"""

from __future__ import annotations

import datetime

import polars as pl
import pytest

from tests.conftest import downloads_enabled
from xaidata.datasets import fetch_dataset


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
        "id",
        "name",
        "first",
        "last",
        "compas_screening_date",
        "sex",
        "dob",
        "age",
        "age_cat",
        "race",
        "juv_fel_count",
        "decile_score",
        "juv_misd_count",
        "juv_other_count",
        "priors_count",
        "days_b_screening_arrest",
        "c_jail_in",
        "c_jail_out",
        "c_case_number",
        "c_offense_date",
        "c_arrest_date",
        "c_days_from_compas",
        "c_charge_degree",
        "c_charge_desc",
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
        "type_of_assessment",
        "decile_score_duplicated_0",
        "score_text",
        "screening_date",
        "v_type_of_assessment",
        "v_decile_score",
        "v_score_text",
        "v_screening_date",
        "in_custody",
        "out_custody",
        "priors_count_duplicated_0",
        "start",
        "end",
        "event",
        "two_year_recid",
    ]


@downloads_enabled
def test_fetch_compas_dates(frame: pl.DataFrame) -> None:
    assert frame.schema["dob"] == pl.Date
    assert frame.schema["c_jail_in"] == pl.Datetime("us")


@downloads_enabled
def test_fetch_compas_first_row(frame: pl.DataFrame) -> None:
    assert frame.row(0) == (
        1,
        "miguel hernandez",
        "miguel",
        "hernandez",
        datetime.date(2013, 8, 14),
        "Male",
        datetime.date(1947, 4, 18),
        69,
        "Greater than 45",
        "Other",
        0,
        1,
        0,
        0,
        0,
        -1,
        datetime.datetime.fromisoformat("2013-08-13 06:03:42"),
        datetime.datetime.fromisoformat("2013-08-14 05:41:20"),
        "13011352CF10A",
        datetime.date(2013, 8, 13),
        None,
        1,
        "F",
        "Aggravated Assault w/Firearm",
        0,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        0,
        None,
        None,
        None,
        None,
        "Risk of Recidivism",
        1,
        "Low",
        datetime.date(2013, 8, 14),
        "Risk of Violence",
        1,
        "Low",
        datetime.date(2013, 8, 14),
        datetime.date(2014, 7, 7),
        datetime.date(2014, 7, 14),
        0,
        0,
        327,
        0,
        0,
    )


@downloads_enabled
def test_fetch_compas_last_row(frame: pl.DataFrame) -> None:
    assert frame.row(-1) == (
        11001,
        "florencia sanmartin",
        "florencia",
        "sanmartin",
        datetime.date(2014, 6, 30),
        "Female",
        datetime.date(1992, 12, 18),
        23,
        "Less than 25",
        "Hispanic",
        0,
        4,
        0,
        0,
        2,
        -2,
        datetime.datetime.fromisoformat("2014-06-28 12:16:41"),
        datetime.datetime.fromisoformat("2014-06-30 11:19:23"),
        "14008895CF10A",
        datetime.date(2014, 6, 28),
        None,
        2,
        "F",
        "Possession of Ethylone",
        1,
        "15008160TC10A",
        "(M2)",
        0,
        datetime.date(2015, 3, 15),
        "Operating W/O Valid License",
        datetime.date(2015, 3, 15),
        datetime.date(2015, 3, 15),
        None,
        0,
        None,
        None,
        None,
        None,
        "Risk of Recidivism",
        4,
        "Low",
        datetime.date(2014, 6, 30),
        "Risk of Violence",
        4,
        "Low",
        datetime.date(2014, 6, 30),
        datetime.date(2015, 3, 15),
        datetime.date(2015, 3, 15),
        2,
        0,
        258,
        0,
        1,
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
