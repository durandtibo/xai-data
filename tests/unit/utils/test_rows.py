from __future__ import annotations

import random

import polars as pl
import pytest
from coola.equality import objects_are_equal

from xaidata.utils.rows import shuffle_rows, sort_rows

###############################
#     Tests for sort_rows     #
###############################


def test_sort_rows() -> None:
    frame = pl.DataFrame({"x": [2, 1, 2], "y": ["a", "c", "b"]})
    assert objects_are_equal(sort_rows(frame), pl.DataFrame({"x": [1, 2, 2], "y": ["c", "a", "b"]}))


def test_sort_rows_nulls_first() -> None:
    frame = pl.DataFrame({"x": [1, None, 1], "y": [2, 3, None]})
    assert sort_rows(frame).rows() == [(None, 3), (1, None), (1, 2)]


def test_sort_rows_nan_last() -> None:
    frame = pl.DataFrame({"x": [float("nan"), float("inf"), None]})
    assert objects_are_equal(
        sort_rows(frame), pl.DataFrame({"x": [None, float("inf"), float("nan")]}), equal_nan=True
    )


def test_sort_rows_enum_in_the_order_of_the_categories() -> None:
    frame = pl.DataFrame({"x": ["a", "b", "c"]}, schema={"x": pl.Enum(["c", "a", "b"])})
    assert sort_rows(frame)["x"].to_list() == ["c", "a", "b"]


def test_sort_rows_identical_rows() -> None:
    frame = pl.DataFrame({"x": [2, 1, 2], "y": [0, 0, 0]})
    assert sort_rows(frame).rows() == [(1, 0), (2, 0), (2, 0)]


@pytest.mark.parametrize(
    "frame", [pl.DataFrame(), pl.DataFrame(schema={"x": pl.Int64}), pl.DataFrame({"x": [1]})]
)
def test_sort_rows_small(frame: pl.DataFrame) -> None:
    assert objects_are_equal(sort_rows(frame), frame)


def test_sort_rows_does_not_change_the_frame() -> None:
    frame = pl.DataFrame({"x": [2, 1]})
    sort_rows(frame)
    assert frame["x"].to_list() == [2, 1]


def test_sort_rows_unsortable_type() -> None:
    frame = pl.DataFrame({"x": pl.Series([object(), object()], dtype=pl.Object)})
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"does not support sorting"):
        sort_rows(frame)


##################################
#     Tests for shuffle_rows     #
##################################

FRAME = pl.DataFrame({"x": [1, 2, 3, 4, 5], "y": ["a", "b", "c", "d", "e"]})


def test_shuffle_rows() -> None:
    assert objects_are_equal(
        shuffle_rows(FRAME, seed=42),
        pl.DataFrame({"x": [2, 4, 3, 1, 5], "y": ["b", "d", "c", "a", "e"]}),
    )


def test_shuffle_rows_same_seed() -> None:
    assert objects_are_equal(shuffle_rows(FRAME, seed=1), shuffle_rows(FRAME, seed=1))


def test_shuffle_rows_other_seed() -> None:
    assert shuffle_rows(FRAME, seed=0)["x"].to_list() == [4, 3, 5, 2, 1]


def test_shuffle_rows_opposite_seed() -> None:
    assert objects_are_equal(shuffle_rows(FRAME, seed=-42), shuffle_rows(FRAME, seed=42))


def test_shuffle_rows_does_not_use_the_global_generator() -> None:
    state = random.getstate()
    shuffle_rows(FRAME, seed=42)
    assert random.getstate() == state


@pytest.mark.parametrize("frame", [pl.DataFrame(), pl.DataFrame(schema={"x": pl.Int64})])
def test_shuffle_rows_empty(frame: pl.DataFrame) -> None:
    assert objects_are_equal(shuffle_rows(frame, seed=42), frame)


def test_shuffle_rows_single_row() -> None:
    assert shuffle_rows(pl.DataFrame({"x": [1]}), seed=42)["x"].to_list() == [1]


def test_shuffle_rows_does_not_change_the_frame() -> None:
    frame = pl.DataFrame({"x": [1, 2, 3]})
    shuffle_rows(frame, seed=42)
    assert frame["x"].to_list() == [1, 2, 3]
