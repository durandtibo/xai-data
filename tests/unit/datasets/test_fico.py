from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

from xaidata.datasets import FicoHelocDataset
from xaidata.datasets.fico import COLUMNS, FILENAME

if TYPE_CHECKING:
    from pathlib import Path


def make_rows() -> list[dict[str, object]]:
    # The three rows are not sorted.
    return [
        dict.fromkeys(COLUMNS, value) | {"RiskPerformance": label}
        for label, value in [("Bad", 2), ("Good", 5), ("Good", -9)]
    ]


@pytest.fixture
def path(tmp_path: Path) -> Path:
    path = tmp_path / FILENAME
    rows = [",".join(str(row[name]) for name in COLUMNS) for row in make_rows()]
    lines = [",".join(COLUMNS), *rows]
    path.write_text("\n".join(lines))
    return path


######################################
#     Tests for FicoHelocDataset     #
######################################


def test_fico_heloc_dataset_path(tmp_path: Path) -> None:
    assert FicoHelocDataset(data_dir=tmp_path).path == tmp_path / "fico_heloc"


def test_fico_heloc_dataset_read(path: Path) -> None:
    frame = FicoHelocDataset().read({FILENAME: path})
    assert frame.columns == list(COLUMNS)
    assert frame["RiskPerformance"].to_list() == ["Bad", "Good", "Good"]
    assert frame["ExternalRiskEstimate"].to_list() == [2, 5, -9]
    assert frame.schema["RiskPerformance"] == pl.Enum(["Good", "Bad"])
    assert frame.schema["ExternalRiskEstimate"] == pl.Int64


def test_fico_heloc_dataset_cache_path(tmp_path: Path) -> None:
    assert FicoHelocDataset(data_dir=tmp_path).cache_path.name == "data-v1-9608bb73.parquet"


def test_fico_heloc_dataset_read_not_an_integer(path: Path) -> None:
    path.write_text(path.read_text().replace("Good,5,", "Good,5.5,"))
    with pytest.raises(pl.exceptions.ComputeError, match=r"could not parse"):
        FicoHelocDataset().read({FILENAME: path})


def test_fico_heloc_dataset_read_unknown_class(path: Path) -> None:
    path.write_text(path.read_text().replace("Bad,", "Ugly,"))
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"Ugly"):
        FicoHelocDataset().read({FILENAME: path})


def test_fico_heloc_dataset_columns() -> None:
    assert list(FicoHelocDataset.info.columns) == [
        "AverageMInFile",
        "ExternalRiskEstimate",
        "MSinceMostRecentDelq",
        "MSinceMostRecentInqexcl7days",
        "MSinceMostRecentTradeOpen",
        "MSinceOldestTradeOpen",
        "MaxDelq2PublicRecLast12M",
        "MaxDelqEver",
        "NetFractionInstallBurden",
        "NetFractionRevolvingBurden",
        "NumBank2NatlTradesWHighUtilization",
        "NumInqLast6M",
        "NumInqLast6Mexcl7days",
        "NumInstallTradesWBalance",
        "NumRevolvingTradesWBalance",
        "NumSatisfactoryTrades",
        "NumTotalTrades",
        "NumTrades60Ever2DerogPubRec",
        "NumTrades90Ever2DerogPubRec",
        "NumTradesOpeninLast12M",
        "PercentInstallTrades",
        "PercentTradesNeverDelq",
        "PercentTradesWBalance",
        "RiskPerformance",
    ]


def test_fico_heloc_dataset_missing_codes() -> None:
    codes = {
        column.missing_codes
        for name, column in FicoHelocDataset.info.columns.items()
        if name != "RiskPerformance"
    }
    assert codes == {(-9, -8, -7)}


def test_fico_heloc_dataset_mixed_columns() -> None:
    assert FicoHelocDataset.info.feature_names(types=("mixed",)) == (
        "MaxDelq2PublicRecLast12M",
        "MaxDelqEver",
    )


def test_fico_heloc_dataset_target() -> None:
    info = FicoHelocDataset.info
    assert info.targets == ("RiskPerformance",)
    assert info.columns["RiskPerformance"].positive_class == "Bad"
    assert info.num_rows == 10459


def test_fico_heloc_dataset_source() -> None:
    assert (
        FicoHelocDataset.info.source
        == "https://community.fico.com/s/explainable-machine-learning-challenge"
    )


##########################################################
#     Tests for the descriptions of FicoHelocDataset     #
##########################################################


def test_ficoheloc_description() -> None:
    description = FicoHelocDataset.info.columns["NumInqLast6M"].description
    assert description == "Number of credit inquiries in the last 6 months."


@pytest.mark.parametrize("name", list(FicoHelocDataset.info.columns))
def test_ficoheloc_every_column_has_a_description(name: str) -> None:
    assert FicoHelocDataset.info.columns[name].description is not None


@pytest.mark.parametrize(
    "text",
    [FicoHelocDataset.__doc__, FicoHelocDataset.info.columns["RiskPerformance"].description],
)
def test_fico_heloc_target_is_described_like_in_the_data_dictionary(text: str) -> None:
    assert "paid as agreed over 12 to 36 months" in " ".join(text.split())
