r"""Test the real download of Adult.

It needs the network.
"""

from __future__ import annotations

import polars as pl
import pytest

from tests.conftest import downloads_enabled
from xaidata.core import RawData, replace_missing_values
from xaidata.datasets import fetch_dataset


@pytest.fixture(scope="module")
def raw(tmp_path_factory: pytest.TempPathFactory) -> RawData:
    return fetch_dataset("adult", data_dir=tmp_path_factory.mktemp("data"))


###################################
#     Tests for fetch_dataset     #
###################################


@downloads_enabled
def test_fetch_adult_shape(raw: RawData) -> None:
    assert raw.frame.shape == (48842, 15)


@downloads_enabled
def test_fetch_adult_classes(raw: RawData) -> None:
    assert dict(raw.frame["income"].value_counts().iter_rows()) == {"<=50K": 37155, ">50K": 11687}


@downloads_enabled
def test_fetch_adult_missing_values(raw: RawData) -> None:
    frame = replace_missing_values(raw)
    assert frame["workclass"].null_count() == 2799
    assert frame["occupation"].null_count() == 2809
    assert frame["native-country"].null_count() == 857


@downloads_enabled
def test_fetch_adult_sums(raw: RawData) -> None:
    sums = raw.frame.select(pl.col("age", "education-num").sum()).row(0)
    assert sums == (1887430, 492234)
