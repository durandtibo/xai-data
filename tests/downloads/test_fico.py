r"""Test the real downloads of FICO HELOC.

They need the network.
"""

from __future__ import annotations

import polars as pl
import pytest

from tests.conftest import downloads_enabled
from xaidata.core import RawData, replace_missing_values
from xaidata.datasets import fetch_dataset
from xaidata.datasets.fico import COLUMNS


@pytest.fixture(scope="module")
def raw(tmp_path_factory: pytest.TempPathFactory) -> RawData:
    return fetch_dataset("fico_heloc", data_dir=tmp_path_factory.mktemp("data"))


@pytest.fixture(scope="module")
def frame(raw: RawData) -> pl.DataFrame:
    return raw.frame


###################################
#     Tests for fetch_dataset     #
###################################


@downloads_enabled
def test_fetch_fico_heloc_shape(frame: pl.DataFrame) -> None:
    assert frame.shape == (10459, 24)


@downloads_enabled
def test_fetch_fico_heloc_columns(frame: pl.DataFrame) -> None:
    assert frame.columns == sorted(COLUMNS)


@downloads_enabled
def test_fetch_fico_heloc_first_row(frame: pl.DataFrame) -> None:
    assert frame.row(0) == (
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        -9,
        "Good",
    )


@downloads_enabled
def test_fetch_fico_heloc_last_row(frame: pl.DataFrame) -> None:
    assert frame.row(-1) == (
        383,
        -9,
        -7,
        -7,
        383,
        383,
        6,
        8,
        -8,
        -8,
        -8,
        1,
        1,
        -8,
        -8,
        1,
        1,
        1,
        1,
        0,
        100,
        100,
        -8,
        "Bad",
    )


@downloads_enabled
def test_fetch_fico_heloc_sums(frame: pl.DataFrame) -> None:
    sums = frame.select(pl.selectors.numeric().sum()).row(0, named=True)
    assert sums == {
        "ExternalRiskEstimate": 705206,
        "MSinceOldestTradeOpen": 1926604,
        "MSinceMostRecentTradeOpen": 89356,
        "AverageMInFile": 772327,
        "NumSatisfactoryTrades": 203198,
        "NumTrades60Ever2DerogPubRec": 447,
        "NumTrades90Ever2DerogPubRec": -1494,
        "PercentTradesNeverDelq": 906393,
        "MSinceMostRecentDelq": 70728,
        "MaxDelq2PublicRecLast12M": 51545,
        "MaxDelqEver": 57631,
        "NumTotalTrades": 218143,
        "NumTradesOpeninLast12M": 13106,
        "PercentInstallTrades": 336429,
        "MSinceMostRecentInqexcl7days": -3403,
        "NumInqLast6M": 9080,
        "NumInqLast6Mexcl7days": 8499,
        "NetFractionRevolvingBurden": 330817,
        "NetFractionInstallBurden": 409563,
        "NumRevolvingTradesWBalance": 33312,
        "NumInstallTradesWBalance": 10209,
        "NumBank2NatlTradesWHighUtilization": 189,
        "PercentTradesWBalance": 649286,
    }


@downloads_enabled
def test_fetch_fico_heloc_replace_missing_values(raw: RawData) -> None:
    frame = replace_missing_values(raw)
    assert frame.shape == (10459, 24)
    assert min(frame.select(pl.exclude("RiskPerformance").min()).row(0)) == 0
