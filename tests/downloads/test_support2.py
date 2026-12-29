r"""Test the real download of SUPPORT2.

It needs the network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.conftest import downloads_enabled
from xaidata.datasets import fetch_dataset

if TYPE_CHECKING:
    import polars as pl


@pytest.fixture(scope="module")
def frame(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    return fetch_dataset("support2", data_dir=tmp_path_factory.mktemp("data")).frame


###################################
#     Tests for fetch_dataset     #
###################################


@downloads_enabled
def test_fetch_support2_shape(frame: pl.DataFrame) -> None:
    assert frame.shape == (9105, 48)


@downloads_enabled
def test_fetch_support2_deaths(frame: pl.DataFrame) -> None:
    assert frame["hospdead"].sum() == 2360
    assert frame["death"].sum() == 6201


@downloads_enabled
def test_fetch_support2_nulls(frame: pl.DataFrame) -> None:
    assert frame["pafi"].null_count() == 2325
    assert frame["edu"].null_count() == 1634
