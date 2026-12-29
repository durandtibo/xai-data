r"""Test the real download of Communities and Crime.

It needs the network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from coola.equality import objects_are_allclose

from tests.conftest import downloads_enabled
from xaidata.datasets import fetch_dataset

if TYPE_CHECKING:
    import polars as pl


@pytest.fixture(scope="module")
def frame(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    data_dir = tmp_path_factory.mktemp("data")
    return fetch_dataset("communities_and_crime", data_dir=data_dir).frame


###################################
#     Tests for fetch_dataset     #
###################################


@downloads_enabled
def test_fetch_communities_and_crime_shape(frame: pl.DataFrame) -> None:
    assert frame.shape == (1994, 128)


@downloads_enabled
def test_fetch_communities_and_crime_target_sum(frame: pl.DataFrame) -> None:
    assert objects_are_allclose(frame["ViolentCrimesPerPop"].sum(), 474.53)


@downloads_enabled
def test_fetch_communities_and_crime_nulls(frame: pl.DataFrame) -> None:
    assert frame["county"].null_count() == 1174
    assert frame["community"].null_count() == 1177
