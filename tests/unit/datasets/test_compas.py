from __future__ import annotations

from datetime import date, datetime
from typing import TYPE_CHECKING

import polars as pl
import pytest

from xaidata.datasets import CompasDataset
from xaidata.datasets.compas import CHARGE_DEGREES, FILENAME

if TYPE_CHECKING:
    from pathlib import Path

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
DATETIME_COLUMNS = ("c_jail_in", "c_jail_out")
DATES = ",".join(DATE_COLUMNS)
DATETIMES = ",".join(DATETIME_COLUMNS)
HEADER = (
    "sex,race,age_cat,c_charge_degree,score_text,v_score_text,r_charge_degree,vr_charge_degree,"
    f"priors_count,violent_recid,priors_count,two_year_recid,{DATES},{DATETIMES}"
)
DATE_VALUES = ",".join(["2013-08-14"] * len(DATE_COLUMNS))
DATETIME_VALUES = ",".join(["2013-08-13 06:03:42"] * len(DATETIME_COLUMNS))
CONTENT = (
    f"{HEADER}\n"
    f"Male,Other,25 - 45,F,Low,High,(F1),(M2),2,,2,1,{DATE_VALUES},{DATETIME_VALUES}\n"
    f"Female,Asian,Less than 25,M,High,Low,,,0,,0,0{',' * (len(DATE_COLUMNS) + len(DATETIME_COLUMNS))}\n"
)

###################################
#     Tests for CompasDataset     #
###################################


def test_compas_dataset_path(tmp_path: Path) -> None:
    assert CompasDataset(data_dir=tmp_path).path == tmp_path / "compas"


def test_compas_dataset_read_values(tmp_path: Path) -> None:
    path = tmp_path / FILENAME
    path.write_text(CONTENT)
    frame = CompasDataset().read({FILENAME: path})
    assert frame.select(frame.columns[:12]).rows() == [
        ("Male", "Other", "25 - 45", "F", "Low", "High", "(F1)", "(M2)", 2, None, 2, 1),
        ("Female", "Asian", "Less than 25", "M", "High", "Low", None, None, 0, None, 0, 0),
    ]
    assert frame.columns[10] == "priors_count_duplicated_0"


@pytest.mark.parametrize("name", list(CATEGORIES))
def test_compas_dataset_read_enum(tmp_path: Path, name: str) -> None:
    path = tmp_path / FILENAME
    path.write_text(CONTENT)
    frame = CompasDataset().read({FILENAME: path})
    assert frame.schema[name] == pl.Enum(CATEGORIES[name])


def test_compas_dataset_read_unknown_category(tmp_path: Path) -> None:
    path = tmp_path / FILENAME
    path.write_text(CONTENT.replace("Other", "Martian"))
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"conversion"):
        CompasDataset().read({FILENAME: path})


@pytest.mark.parametrize("name", DATE_COLUMNS)
def test_compas_dataset_read_date(tmp_path: Path, name: str) -> None:
    path = tmp_path / FILENAME
    path.write_text(CONTENT)
    frame = CompasDataset().read({FILENAME: path})
    assert frame.schema[name] == pl.Date
    assert frame[name].to_list() == [date(2013, 8, 14), None]


@pytest.mark.parametrize("name", DATETIME_COLUMNS)
def test_compas_dataset_read_datetime(tmp_path: Path, name: str) -> None:
    path = tmp_path / FILENAME
    path.write_text(CONTENT)
    frame = CompasDataset().read({FILENAME: path})
    assert frame.schema[name] == pl.Datetime("us")
    assert frame[name].to_list() == [datetime.fromisoformat("2013-08-13 06:03:42"), None]


def test_compas_dataset_read_empty_violent_recid(tmp_path: Path) -> None:
    path = tmp_path / FILENAME
    path.write_text(CONTENT)
    frame = CompasDataset().read({FILENAME: path})
    assert frame.schema["violent_recid"] == pl.Int64


@pytest.mark.parametrize(
    ("valid", "invalid"),
    [("2013-08-14", "14/08/2013"), ("2013-08-13 06:03:42", "2013-08-13T06:03")],
)
def test_compas_dataset_read_invalid_date(tmp_path: Path, valid: str, invalid: str) -> None:
    path = tmp_path / FILENAME
    path.write_text(CONTENT.replace(valid, invalid))
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"conversion"):
        CompasDataset().read({FILENAME: path})


def test_compas_dataset_read_identifier_keeps_leading_zeros(tmp_path: Path) -> None:
    path = tmp_path / FILENAME
    path.write_text(
        "c_case_number,"
        + CONTENT.replace("\nMale", "\n007,Male").replace("\nFemale", "\n008,Female")
    )
    frame = CompasDataset().read({FILENAME: path})
    assert frame["c_case_number"].to_list() == ["007", "008"]


def test_compas_dataset_enum_columns() -> None:
    enums = {
        name: dtype
        for name, dtype in CompasDataset.info.schema.items()
        if isinstance(dtype, pl.Enum)
    }
    assert enums == {name: pl.Enum(values) for name, values in CATEGORIES.items()}


@pytest.mark.parametrize(
    ("name", "roles"),
    [
        ("name", ("identifier", "sensitive")),
        ("r_offense_date", ("date", "leakage")),
        ("decile_score", ()),
        ("decile_score_duplicated_0", ("redundant",)),
        ("priors_count_duplicated_0", ("redundant",)),
        ("type_of_assessment", ("redundant",)),
        ("v_type_of_assessment", ("redundant",)),
        ("two_year_recid", ()),
    ],
)
def test_compas_dataset_roles(name: str, roles: tuple[str, ...]) -> None:
    assert CompasDataset.info.columns[name].roles == roles


def test_compas_dataset_feature_names() -> None:
    assert CompasDataset.info.feature_names() == (
        "age",
        "c_charge_degree",
        "c_days_from_compas",
        "days_b_screening_arrest",
        "decile_score",
        "juv_fel_count",
        "juv_misd_count",
        "juv_other_count",
        "priors_count",
        "race",
        "sex",
        "v_decile_score",
    )


def test_compas_dataset_feature_names_include_leakage() -> None:
    assert CompasDataset.info.feature_names(include_leakage=True) == (
        "age",
        "c_charge_degree",
        "c_days_from_compas",
        "days_b_screening_arrest",
        "decile_score",
        "end",
        "event",
        "is_recid",
        "is_violent_recid",
        "juv_fel_count",
        "juv_misd_count",
        "juv_other_count",
        "priors_count",
        "r_charge_degree",
        "r_days_from_arrest",
        "race",
        "sex",
        "start",
        "v_decile_score",
        "vr_charge_degree",
    )


def test_compas_dataset_every_role() -> None:
    roles = {
        name: column.roles for name, column in CompasDataset.info.columns.items() if column.roles
    }
    assert roles == {
        "id": ("identifier",),
        "name": ("identifier", "sensitive"),
        "first": ("identifier", "sensitive"),
        "last": ("identifier", "sensitive"),
        "compas_screening_date": ("date",),
        "sex": ("sensitive",),
        "dob": ("date", "sensitive"),
        "age": ("sensitive",),
        "age_cat": ("sensitive", "redundant"),
        "race": ("sensitive",),
        "c_jail_in": ("date",),
        "c_jail_out": ("date",),
        "c_case_number": ("identifier",),
        "c_offense_date": ("date",),
        "c_arrest_date": ("date",),
        "c_charge_desc": ("text",),
        "is_recid": ("leakage",),
        "r_case_number": ("identifier", "leakage"),
        "r_charge_degree": ("leakage",),
        "r_days_from_arrest": ("leakage",),
        "r_offense_date": ("date", "leakage"),
        "r_charge_desc": ("text", "leakage"),
        "r_jail_in": ("date", "leakage"),
        "r_jail_out": ("date", "leakage"),
        "violent_recid": ("leakage", "redundant"),
        "is_violent_recid": ("leakage",),
        "vr_case_number": ("identifier", "leakage"),
        "vr_charge_degree": ("leakage",),
        "vr_offense_date": ("date", "leakage"),
        "vr_charge_desc": ("text", "leakage"),
        "type_of_assessment": ("redundant",),
        "decile_score_duplicated_0": ("redundant",),
        "score_text": ("redundant",),
        "screening_date": ("date",),
        "v_score_text": ("redundant",),
        "v_type_of_assessment": ("redundant",),
        "priors_count_duplicated_0": ("redundant",),
        "v_screening_date": ("date",),
        "in_custody": ("date", "leakage"),
        "out_custody": ("date", "leakage"),
        "start": ("leakage",),
        "end": ("leakage",),
        "event": ("leakage",),
    }


def test_compas_dataset_redundant_columns() -> None:
    redundant = [
        name for name, column in CompasDataset.info.columns.items() if "redundant" in column.roles
    ]
    assert redundant == [
        "age_cat",
        "decile_score_duplicated_0",
        "priors_count_duplicated_0",
        "score_text",
        "type_of_assessment",
        "v_score_text",
        "v_type_of_assessment",
        "violent_recid",
    ]


def test_compas_dataset_charge_degrees() -> None:
    assert CompasDataset.info.columns["r_charge_degree"].levels == (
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


def test_compas_dataset_target() -> None:
    info = CompasDataset.info
    assert info.columns["two_year_recid"].positive_class == 1
    assert info.num_rows == 7214


def test_compas_dataset_cache_path(tmp_path: Path) -> None:
    assert CompasDataset(data_dir=tmp_path).cache_path.name == "data-v1-551ee472.parquet"


def test_compas_dataset_source() -> None:
    assert CompasDataset.info.source == "https://github.com/propublica/compas-analysis"


def test_compas_dataset_targets() -> None:
    assert CompasDataset.info.targets == ("two_year_recid",)


#######################################################
#     Tests for the descriptions of CompasDataset     #
#######################################################


def test_compas_description() -> None:
    description = CompasDataset.info.columns["priors_count"].description
    assert description == "Number of charges outside of the juvenile ones."


@pytest.mark.parametrize("name", ["is_recid", "is_violent_recid", "event", "two_year_recid"])
def test_compas_dataset_levels_of_the_binary_columns(name: str) -> None:
    assert CompasDataset.info.columns[name].levels == (0, 1)


@pytest.mark.parametrize(
    ("name", "levels"),
    [
        ("decile_score", (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)),
        ("v_decile_score", (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)),
    ],
)
def test_compas_dataset_levels(name: str, levels: tuple[int, ...]) -> None:
    assert CompasDataset.info.columns[name].levels == levels
