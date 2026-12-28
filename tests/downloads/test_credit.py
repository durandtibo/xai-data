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
    assert frame.columns == ["Time", *(f"V{i}" for i in range(1, 29)), "Amount", "Class"]


@downloads_enabled
def test_fetch_credit_card_fraud_first_row(frame: pl.DataFrame) -> None:
    assert frame.row(0) == (
        0.0,
        -1.3598071336738,
        -0.0727811733098497,
        2.53634673796914,
        1.37815522427443,
        -0.338320769942518,
        0.462387777762292,
        0.239598554061257,
        0.0986979012610507,
        0.363786969611213,
        0.0907941719789316,
        -0.551599533260813,
        -0.617800855762348,
        -0.991389847235408,
        -0.311169353699879,
        1.46817697209427,
        -0.470400525259478,
        0.207971241929242,
        0.0257905801985591,
        0.403992960255733,
        0.251412098239705,
        -0.018306777944153,
        0.277837575558899,
        -0.110473910188767,
        0.0669280749146731,
        0.128539358273528,
        -0.189114843888824,
        0.133558376740387,
        -0.0210530534538215,
        149.62,
        0,
    )


@downloads_enabled
def test_fetch_credit_card_fraud_last_row(frame: pl.DataFrame) -> None:
    assert frame.row(-1) == (
        172792.0,
        -0.53341252200504,
        -0.189733337002305,
        0.703337366963779,
        -0.506271240328258,
        -0.0125456787599659,
        -0.649616685713792,
        1.57700625437629,
        -0.414650407552662,
        0.486179505267237,
        -0.915426648905893,
        -1.04045833522361,
        -0.0315130540252157,
        -0.188092900791737,
        -0.0843164698151014,
        0.0413334553360658,
        -0.302620086427415,
        -0.660376645182784,
        0.16742993371973,
        -0.256116871098099,
        0.382948104875066,
        0.261057330790975,
        0.643078437820093,
        0.376777014169917,
        0.00879737940024202,
        -0.473648703898825,
        -0.818267121041176,
        -0.00241530880001015,
        0.0136489143320671,
        217.0,
        0,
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
