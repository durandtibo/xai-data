from __future__ import annotations

import io
import zipfile
from typing import TYPE_CHECKING

import polars as pl
import pytest
from coola.equality import objects_are_equal

from xaidata.datasets import BankMarketingDataset
from xaidata.datasets.bank_marketing import FILENAME

if TYPE_CHECKING:
    from pathlib import Path

HEADER = (
    '"age";"job";"marital";"education";"default";"balance";"housing";"loan";"contact";"day";'
    '"month";"duration";"campaign";"pdays";"previous";"poutcome";"y"'
)
ROW = (
    '58;"management";"married";"tertiary";"no";2143;"yes";"no";"unknown";5;"may";261;1;-1;0;'
    '"unknown";"no"'
)


def write_archive(path: Path, content: str) -> Path:
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, mode="w") as archive:
        archive.writestr("bank-full.csv", content)
    with zipfile.ZipFile(path, mode="w") as archive:
        archive.writestr("bank.zip", inner.getvalue())
    return path


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return write_archive(tmp_path / FILENAME, f"{HEADER}\n{ROW}\n")


##########################################
#     Tests for BankMarketingDataset     #
##########################################


def test_bank_marketing_dataset_path(tmp_path: Path) -> None:
    assert BankMarketingDataset(data_dir=tmp_path).path == tmp_path / "bank_marketing"


def test_bank_marketing_dataset_read(path: Path) -> None:
    frame = BankMarketingDataset().read({FILENAME: path})
    assert frame.columns == HEADER.replace('"', "").split(";")
    client = (58, "management", "married", "tertiary", "no", 2143, "yes", "no")
    contact = ("unknown", 5, "may", 261, 1, -1, 0, "unknown", "no")
    assert objects_are_equal(frame.rows(), [(*client, *contact)])


def test_bank_marketing_dataset_read_unknown_month(tmp_path: Path) -> None:
    path = write_archive(tmp_path / FILENAME, f"{HEADER}\n{ROW.replace('may', 'mai')}\n")
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"mai"):
        BankMarketingDataset().read({FILENAME: path})


def test_bank_marketing_dataset_read_missing_column(tmp_path: Path) -> None:
    path = write_archive(tmp_path / FILENAME, "age\n1\n")
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match=r"unable to find column"):
        BankMarketingDataset().read({FILENAME: path})


def test_bank_marketing_dataset_duration_is_leakage() -> None:
    assert BankMarketingDataset.info.columns["duration"].roles == ("leakage",)


def test_bank_marketing_dataset_number_of_features() -> None:
    assert len(BankMarketingDataset.info.feature_names()) == 15


@pytest.mark.parametrize(
    ("name", "codes"),
    [
        ("job", ("unknown",)),
        ("education", ("unknown",)),
        ("contact", ("unknown",)),
        ("poutcome", ("unknown",)),
        ("pdays", (-1,)),
    ],
)
def test_bank_marketing_dataset_missing_codes(name: str, codes: tuple[object, ...]) -> None:
    assert BankMarketingDataset.info.columns[name].missing_codes == codes


def test_bank_marketing_dataset_target() -> None:
    info = BankMarketingDataset.info
    assert info.targets == ("y",)
    assert info.columns["y"].positive_class == "yes"
    assert info.num_rows == 45211
