r"""Test the real download of Credit Card Fraud.

It needs the network.
"""

from __future__ import annotations

import polars as pl
import pytest
from coola.equality import objects_are_allclose

from tests.conftest import downloads_enabled
from xaidata.datasets import fetch_dataset


# The dataset is downloaded once for the tests of the module.
@pytest.fixture(scope="module")
def frame(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    return fetch_dataset("credit_card_fraud", data_dir=tmp_path_factory.mktemp("data")).frame


###################################
#     Tests for fetch_dataset     #
###################################


@downloads_enabled
def test_fetch_credit_card_fraud_shape(frame: pl.DataFrame) -> None:
    assert frame.shape == (284807, 31)


@downloads_enabled
def test_fetch_credit_card_fraud_columns(frame: pl.DataFrame) -> None:
    assert frame.columns == sorted(["Time", *(f"V{i}" for i in range(1, 29)), "Amount", "Class"])


@downloads_enabled
def test_fetch_credit_card_fraud_first_row(frame: pl.DataFrame) -> None:
    assert frame.row(0) == (
        0.0,
        0,
        282.0,
        -0.356466189895633,
        -0.0599432188183031,
        -0.508270231790023,
        0.425506043041155,
        0.414309244458954,
        -0.698375266726369,
        -1.46534865127239,
        -0.119008625259757,
        -0.144735012716226,
        -1.33222124868776,
        -1.54744049309526,
        0.725417515222339,
        -0.133602120335957,
        0.0208037896947035,
        0.424311754701893,
        -0.015989128605844,
        0.466754445207633,
        -0.809962007197632,
        0.657334415234234,
        -0.0431501856619478,
        -0.0464013951451372,
        1.97174888880699,
        0.831342715103123,
        0.369681434554579,
        -0.107776262637238,
        0.75160990401556,
        -0.120166260063708,
        -0.420674967946903,
    )


@downloads_enabled
def test_fetch_credit_card_fraud_last_row(frame: pl.DataFrame) -> None:
    assert frame.row(-1) == (
        25691.16,
        0,
        166198.0,
        -35.5485392112513,
        -12.0054867807373,
        6.85389670664344,
        -9.18941787565569,
        7.12688295859376,
        -6.79594155719079,
        8.87774159774277,
        17.3151115176278,
        -7.17380530169518,
        -1.96804418826701,
        5.5017472139665,
        -31.8504841430453,
        -54.497720494566,
        -21.6201196505274,
        5.71230304286357,
        -1.58109750786105,
        4.58454913689817,
        4.55468275626127,
        3.41563624349633,
        31.6121981061363,
        -15.4300839055349,
        -48.3255893623954,
        15.3041839851875,
        -113.743306711146,
        73.3016255459646,
        120.589493945238,
        -27.3473599337598,
        -3.87242453038611,
    )


@downloads_enabled
def test_fetch_credit_card_fraud_sums(frame: pl.DataFrame) -> None:
    sums = frame.select(pl.selectors.numeric().sum()).row(0, named=True)
    assert objects_are_allclose(
        sums,
        {
            "Time": 27003650904.0,
            "V1": 3.356035449542105e-10,
            "V2": 9.458744898438454e-11,
            "V3": -3.892637323588133e-10,
            "V4": 5.95719029661268e-10,
            "V5": 2.8194335754960775e-10,
            "V6": 4.256435204297304e-10,
            "V7": -1.6007106751203537e-10,
            "V8": 3.3026026358129457e-11,
            "V9": -6.889422365929931e-10,
            "V10": 6.376410510711139e-10,
            "V11": 4.856701707467437e-10,
            "V12": -3.5288394428789616e-10,
            "V13": 2.355591277591884e-10,
            "V14": 3.474269760772586e-10,
            "V15": 1.3915268937125802e-09,
            "V16": 4.0881786844693124e-10,
            "V17": -1.0868461686186492e-10,
            "V18": 2.760316419880837e-10,
            "V19": 2.9524471756303683e-10,
            "V20": 1.8144419300369918e-10,
            "V21": 4.524736141320318e-11,
            "V22": -1.014086592476815e-10,
            "V23": 7.503331289626658e-11,
            "V24": 1.274315764021594e-09,
            "V25": 1.4642864698544145e-10,
            "V26": 4.799858288606629e-10,
            "V27": -1.042792519001523e-10,
            "V28": -3.4646063795662485e-11,
            "Amount": 25162590.009999998,
            "Class": 492,
        },
    )
