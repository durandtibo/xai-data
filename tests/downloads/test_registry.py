r"""Test the real download of every dataset, so that a new one is
covered.

It needs the network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.conftest import downloads_enabled
from xaidata.datasets import fetch_dataset, list_datasets

if TYPE_CHECKING:
    from pathlib import Path

###################################
#     Tests for fetch_dataset     #
###################################


@downloads_enabled
@pytest.mark.parametrize("name", list_datasets())
def test_fetch_dataset_download(tmp_path: Path, name: str) -> None:
    assert fetch_dataset(name, data_dir=tmp_path).frame.height > 0


@downloads_enabled
@pytest.mark.parametrize("name", list_datasets())
def test_fetch_dataset_constant_columns_are_redundant(tmp_path: Path, name: str) -> None:
    raw = fetch_dataset(name, data_dir=tmp_path)
    missed = [
        series.name
        for series in raw.frame.iter_columns()
        if series.n_unique() == 1 and "redundant" not in raw.info.columns[series.name].roles
    ]
    assert missed == []


@downloads_enabled
@pytest.mark.parametrize("name", list_datasets())
def test_fetch_dataset_no_feature_is_a_function_of_another(tmp_path: Path, name: str) -> None:
    raw = fetch_dataset(name, data_dir=tmp_path)
    frame = raw.frame
    counts = {feature: frame[feature].n_unique() for feature in raw.feature_names()}
    # Any column is a function of a near-unique one, so such a pair says nothing.
    found = [
        f"{other} is a function of {feature}"
        for feature, count in counts.items()
        if count <= 0.9 * frame.height
        for other in counts
        if other != feature and frame.select(feature, other).n_unique() == count
    ]
    assert found == []
