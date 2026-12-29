from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

from xaidata.datasets import CreditCardFraudDataset
from xaidata.datasets.credit import FILENAME

if TYPE_CHECKING:
    from pathlib import Path

COLUMNS = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount", "Class"]

############################################
#     Tests for CreditCardFraudDataset     #
############################################


def test_credit_card_fraud_dataset_path(tmp_path: Path) -> None:
    assert CreditCardFraudDataset(data_dir=tmp_path).path == tmp_path / "credit_card_fraud"


def test_credit_card_fraud_dataset_read(tmp_path: Path) -> None:
    path = tmp_path / FILENAME
    header = ",".join(f'"{name}"' for name in COLUMNS)
    path.write_text(f'{header}\n{",".join(["0"] * 30)},"0"\n{",".join(["1.5"] * 30)},"1"\n')
    frame = CreditCardFraudDataset().read({FILENAME: path})
    assert frame.columns == COLUMNS
    assert frame.rows() == [(*[0.0] * 30, 0), (*[1.5] * 30, 1)]
    assert frame.dtypes == [pl.Float64] * 30 + [pl.Int64]


def test_credit_card_fraud_dataset_declaration() -> None:
    info = CreditCardFraudDataset.info
    assert list(info.columns) == sorted(COLUMNS)
    assert info.targets == ("Class",)
    assert info.columns["Class"].positive_class == 1
    assert info.num_rows == 284807


def test_credit_card_fraud_dataset_cache_path(tmp_path: Path) -> None:
    name = CreditCardFraudDataset(data_dir=tmp_path).cache_path.name
    assert name == "data-v1-1bfe953b.parquet"


def test_credit_card_fraud_dataset_read_not_a_number(tmp_path: Path) -> None:
    path = tmp_path / FILENAME
    path.write_text(f"{','.join(COLUMNS)}\nhigh,{','.join(['0'] * 30)}\n")
    with pytest.raises(pl.exceptions.ComputeError, match=r"could not parse"):
        CreditCardFraudDataset().read({FILENAME: path})


def test_credit_card_fraud_dataset_source() -> None:
    assert (
        CreditCardFraudDataset.info.source
        == "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
    )


################################################################
#     Tests for the descriptions of CreditCardFraudDataset     #
################################################################


def test_creditcardfraud_description() -> None:
    description = CreditCardFraudDataset.info.columns["V28"].description
    assert description == "Principal component 28 of confidential features."


@pytest.mark.parametrize("name", list(CreditCardFraudDataset.info.columns))
def test_creditcardfraud_every_column_has_a_description(name: str) -> None:
    assert CreditCardFraudDataset.info.columns[name].description is not None
