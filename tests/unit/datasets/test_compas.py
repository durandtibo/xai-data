from __future__ import annotations

from datetime import date, datetime
from typing import TYPE_CHECKING
from unittest.mock import patch

import polars as pl
import pytest

from xaidata.datasets import ColumnRole, CompasDataset, fetch_compas
from xaidata.datasets.compas import (
    CATEGORIES,
    DATE_COLUMNS,
    DATETIME_COLUMNS,
    FILENAME,
    SCHEMA,
    _make_column_roles,
)

if TYPE_CHECKING:
    from pathlib import Path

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
    frame = CompasDataset()._read({FILENAME: path})
    assert frame.select(frame.columns[:12]).rows() == [
        ("Male", "Other", "25 - 45", "F", "Low", "High", "(F1)", "(M2)", 2, None, 2, 1),
        ("Female", "Asian", "Less than 25", "M", "High", "Low", None, None, 0, None, 0, 0),
    ]
    assert frame.columns[10] == "priors_count_duplicated_0"


@pytest.mark.parametrize("name", list(CATEGORIES))
def test_compas_dataset_read_enum(tmp_path: Path, name: str) -> None:
    path = tmp_path / FILENAME
    path.write_text(CONTENT)
    frame = CompasDataset()._read({FILENAME: path})
    assert frame.schema[name] == pl.Enum(CATEGORIES[name])


def test_compas_dataset_read_unknown_category(tmp_path: Path) -> None:
    path = tmp_path / FILENAME
    path.write_text(CONTENT.replace("Other", "Martian"))
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"conversion"):
        CompasDataset()._read({FILENAME: path})


@pytest.mark.parametrize("name", DATE_COLUMNS)
def test_compas_dataset_read_date(tmp_path: Path, name: str) -> None:
    path = tmp_path / FILENAME
    path.write_text(CONTENT)
    frame = CompasDataset()._read({FILENAME: path})
    assert frame.schema[name] == pl.Date
    assert frame[name].to_list() == [date(2013, 8, 14), None]


@pytest.mark.parametrize("name", DATETIME_COLUMNS)
def test_compas_dataset_read_datetime(tmp_path: Path, name: str) -> None:
    path = tmp_path / FILENAME
    path.write_text(CONTENT)
    frame = CompasDataset()._read({FILENAME: path})
    assert frame.schema[name] == pl.Datetime("us")
    assert frame[name].to_list() == [datetime.fromisoformat("2013-08-13 06:03:42"), None]


def test_compas_dataset_read_empty_violent_recid(tmp_path: Path) -> None:
    path = tmp_path / FILENAME
    path.write_text(CONTENT)
    frame = CompasDataset()._read({FILENAME: path})
    assert frame.schema["violent_recid"] == pl.Int64


@pytest.mark.parametrize(
    ("valid", "invalid"),
    [("2013-08-14", "14/08/2013"), ("2013-08-13 06:03:42", "2013-08-13T06:03")],
)
def test_compas_dataset_read_invalid_date(tmp_path: Path, valid: str, invalid: str) -> None:
    path = tmp_path / FILENAME
    path.write_text(CONTENT.replace(valid, invalid))
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"conversion"):
        CompasDataset()._read({FILENAME: path})


def test_compas_dataset_read_identifier_keeps_leading_zeros(tmp_path: Path) -> None:
    path = tmp_path / FILENAME
    path.write_text(
        "c_case_number,"
        + CONTENT.replace("\nMale", "\n007,Male").replace("\nFemale", "\n008,Female")
    )
    frame = CompasDataset()._read({FILENAME: path})
    assert frame["c_case_number"].to_list() == ["007", "008"]


def test_compas_dataset_schema_categories() -> None:
    assert {name: pl.Enum(values) for name, values in CATEGORIES.items()} == {
        name: dtype for name, dtype in SCHEMA.items() if isinstance(dtype, pl.Enum)
    }


def test_compas_dataset_column_roles() -> None:
    roles = CompasDataset.metadata.column_roles
    assert roles["name"] == ("identifier", "sensitive")
    assert roles["r_offense_date"] == ("date", "leakage")
    assert "decile_score" not in roles
    assert "two_year_recid" not in roles


########################################
#     Tests for _make_column_roles     #
########################################


def test_make_column_roles() -> None:
    roles = _make_column_roles(
        {ColumnRole.TEXT: ("a", "b"), ColumnRole.LEAKAGE: ("b",), ColumnRole.DATE: ()}
    )
    assert roles == {"a": ("text",), "b": ("text", "leakage")}


def test_make_column_roles_empty() -> None:
    assert _make_column_roles({}) == {}


##################################
#     Tests for fetch_compas     #
##################################


@pytest.mark.parametrize("download", [True, False])
def test_fetch_compas_arguments(tmp_path: Path, download: bool) -> None:
    with patch.object(CompasDataset, "fetch", autospec=True) as fetch:
        fetch_compas(data_dir=tmp_path, download=download)
    assert fetch.call_args.args[0].path == tmp_path / "compas"
    assert fetch.call_args.kwargs == {"download": download}


def test_fetch_compas_not_available(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match=r"call download first"):
        fetch_compas(data_dir=tmp_path, download=False)
