r"""Test the real download of Bank Marketing.

It needs the network.
"""

from __future__ import annotations

import polars as pl
import pytest

from tests.conftest import downloads_enabled
from xaidata.datasets import fetch_dataset


@pytest.fixture(scope="module")
def frame(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    return fetch_dataset("bank_marketing", data_dir=tmp_path_factory.mktemp("data")).frame


###################################
#     Tests for fetch_dataset     #
###################################


@downloads_enabled
def test_fetch_bank_marketing_shape(frame: pl.DataFrame) -> None:
    assert frame.shape == (45211, 17)


@downloads_enabled
def test_fetch_bank_marketing_classes(frame: pl.DataFrame) -> None:
    assert dict(frame["y"].value_counts().iter_rows()) == {"no": 39922, "yes": 5289}


@downloads_enabled
def test_fetch_bank_marketing_sums(frame: pl.DataFrame) -> None:
    sums = frame.select(pl.col("age", "duration", "balance").sum()).row(0)
    assert sums == (1850767, 11671811, 61589682)
