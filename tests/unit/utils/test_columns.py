from __future__ import annotations

import polars as pl
import pytest

from xaidata.utils.columns import sort_columns

##################################
#     Tests for sort_columns     #
##################################


def test_sort_columns() -> None:
    frame = pl.DataFrame({"b": [1], "c": [2], "a": [3]})
    assert sort_columns(frame).to_dicts() == [{"a": 3, "b": 1, "c": 2}]


def test_sort_columns_order() -> None:
    frame = pl.DataFrame({"b": [1], "c": [2], "a": [3]})
    assert sort_columns(frame).columns == ["a", "b", "c"]


def test_sort_columns_by_code_points() -> None:
    frame = pl.DataFrame({"a": [1], "V2": [2], "V10": [3], "B": [4]})
    assert sort_columns(frame).columns == ["B", "V10", "V2", "a"]


@pytest.mark.parametrize("frame", [pl.DataFrame(), pl.DataFrame({"a": [1]})])
def test_sort_columns_nothing_to_sort(frame: pl.DataFrame) -> None:
    assert sort_columns(frame).columns == frame.columns


def test_sort_columns_keeps_the_types() -> None:
    frame = pl.DataFrame({"b": ["x"], "a": [1.0]})
    assert sort_columns(frame).schema == pl.Schema({"a": pl.Float64, "b": pl.String})


def test_sort_columns_does_not_change_the_frame() -> None:
    frame = pl.DataFrame({"b": [1], "a": [2]})
    sort_columns(frame)
    assert frame.columns == ["b", "a"]
