r"""Test the real download of Abalone.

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
    return fetch_dataset("abalone", data_dir=tmp_path_factory.mktemp("data")).frame


###################################
#     Tests for fetch_dataset     #
###################################


@downloads_enabled
def test_fetch_abalone_shape(frame: pl.DataFrame) -> None:
    assert frame.shape == (4177, 9)


@downloads_enabled
def test_fetch_abalone_sexes(frame: pl.DataFrame) -> None:
    assert dict(frame["Sex"].value_counts().iter_rows()) == {"F": 1307, "I": 1342, "M": 1528}


@downloads_enabled
def test_fetch_abalone_rings(frame: pl.DataFrame) -> None:
    assert frame["Rings"].sum() == 41493
