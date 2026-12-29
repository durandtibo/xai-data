from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

from xaidata.datasets import Support2Dataset
from xaidata.datasets.support2 import FILENAME, _numerical

if TYPE_CHECKING:
    from pathlib import Path

NAMES = list(Support2Dataset.info.columns)


def write_file(path: Path, values: dict[str, str]) -> Path:
    row = ",".join(values.get(name, "NaN") for name in NAMES)
    path.write_text(f"{','.join(NAMES)}\n{row}\n")
    return path


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return write_file(
        tmp_path / FILENAME, {"id": "1", "age": "62.5", "sex": "male", "income": "$11-$25k"}
    )


################################
#     Tests for _numerical     #
################################


def test_numerical_float() -> None:
    column = _numerical("Age.")
    assert column.dtype == pl.Float64
    assert str(column.type) == "numerical"
    assert column.roles == ()
    assert column.description == "Age."


def test_numerical_integer_with_roles() -> None:
    column = _numerical("Days.", roles=("leakage",), integer=True)
    assert column.dtype == pl.Int64
    assert column.roles == ("leakage",)


#####################################
#     Tests for Support2Dataset     #
#####################################


def test_support2_dataset_path(tmp_path: Path) -> None:
    assert Support2Dataset(data_dir=tmp_path).path == tmp_path / "support2"


def test_support2_dataset_read(path: Path) -> None:
    frame = Support2Dataset().read({FILENAME: path})
    assert frame.select("id", "age", "sex", "income", "pafi").rows() == [
        (1, 62.5, "male", "$11-$25k", None)
    ]


def test_support2_dataset_read_schema(path: Path) -> None:
    frame = Support2Dataset().read({FILENAME: path})
    assert frame.schema == pl.Schema({name: Support2Dataset.info.schema[name] for name in NAMES})


def test_support2_dataset_read_unknown_race(tmp_path: Path) -> None:
    path = write_file(tmp_path / FILENAME, {"race": "martian"})
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"martian"):
        Support2Dataset().read({FILENAME: path})


def test_support2_dataset_read_missing_column(tmp_path: Path) -> None:
    path = tmp_path / FILENAME
    path.write_text("id\n1\n")
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match=r"unable to find column"):
        Support2Dataset().read({FILENAME: path})


@pytest.mark.parametrize(
    "name",
    [
        "death",
        "d.time",
        "slos",
        "sfdm2",
        "charges",
        "totcst",
        "totmcst",
        "avtisst",
        "dnr",
        "dnrday",
    ],
)
def test_support2_dataset_leakage(name: str) -> None:
    assert name not in Support2Dataset.info.feature_names()


@pytest.mark.parametrize("name", ["dzclass", "adls"])
def test_support2_dataset_redundant(name: str) -> None:
    assert name not in Support2Dataset.info.feature_names()


@pytest.mark.parametrize("name", ["dzgroup", "adlsc"])
def test_support2_dataset_finer_column_is_a_feature(name: str) -> None:
    assert name in Support2Dataset.info.feature_names()


def test_support2_dataset_number_of_features() -> None:
    assert len(Support2Dataset.info.feature_names()) == 34


def test_support2_dataset_target() -> None:
    info = Support2Dataset.info
    assert info.targets == ("hospdead",)
    assert info.columns["hospdead"].positive_class == 1
    assert info.num_rows == 9105


@pytest.mark.parametrize(
    ("name", "levels"),
    [
        ("dzclass", ("ARF/MOSF", "COPD/CHF/Cirrhosis", "Cancer", "Coma")),
        (
            "dzgroup",
            (
                "ARF/MOSF w/Sepsis",
                "CHF",
                "COPD",
                "Cirrhosis",
                "Colon Cancer",
                "Coma",
                "Lung Cancer",
                "MOSF w/Malig",
            ),
        ),
        ("dnr", ("dnr after sadm", "dnr before sadm", "no dnr")),
        (
            "sfdm2",
            (
                "<2 mo. follow-up",
                "Coma or Intub",
                "SIP>=30",
                "adl>=4 (>=5 if sur)",
                "no(M2 and SIP pres)",
            ),
        ),
    ],
)
def test_support2_dataset_levels(name: str, levels: tuple[str, ...]) -> None:
    assert Support2Dataset.info.columns[name].levels == levels
