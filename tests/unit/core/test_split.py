from __future__ import annotations

import random
from typing import Any

import polars as pl
import pytest
from coola.equality import objects_are_equal

from xaidata.core import Column, DatasetInfo, RawData, shuffle_rows, split_frame
from xaidata.utils.rows import sort_rows

##################################
#     Tests for shuffle_rows     #
##################################

FRAME = pl.DataFrame({"x": [1, 2, 3, 4, 5], "y": ["a", "b", "c", "d", "e"]})
RAW = RawData(
    pl.DataFrame({"x": [1]}),
    DatasetInfo(license="CC0 1.0", name="toy", columns={"x": Column(pl.Int64, "numerical")}),
)


def test_shuffle_rows() -> None:
    assert objects_are_equal(
        shuffle_rows(FRAME, seed=42),
        pl.DataFrame({"x": [2, 4, 3, 1, 5], "y": ["b", "d", "c", "a", "e"]}),
    )


def test_shuffle_rows_same_seed() -> None:
    assert objects_are_equal(shuffle_rows(FRAME, seed=1), shuffle_rows(FRAME, seed=1))


def test_shuffle_rows_other_seed() -> None:
    assert shuffle_rows(FRAME, seed=0)["x"].to_list() == [4, 3, 5, 2, 1]


@pytest.mark.parametrize("seed", [-1, -42])
def test_shuffle_rows_negative_seed(seed: int) -> None:
    with pytest.raises(ValueError, match=r"seed must be"):
        shuffle_rows(FRAME, seed=seed)


@pytest.mark.parametrize("kwargs", [{}, {"seed": None}])
def test_shuffle_rows_without_seed_keeps_every_row(kwargs: dict[str, None]) -> None:
    assert objects_are_equal(sort_rows(shuffle_rows(FRAME, **kwargs)), FRAME)


def test_shuffle_rows_without_seed_is_not_the_same_on_each_call() -> None:
    frame = pl.DataFrame({"x": range(100)})
    # The probability of the same order twice is 1 / 100!.
    assert not objects_are_equal(shuffle_rows(frame), shuffle_rows(frame))


@pytest.mark.parametrize("seed", [1.5, float("nan"), True, "a"])
def test_shuffle_rows_wrong_seed(seed: Any) -> None:
    with pytest.raises(TypeError, match=r"seed must be an int"):
        shuffle_rows(FRAME, seed=seed)


@pytest.mark.parametrize("frame", [pl.LazyFrame({"x": [1]}), {"x": [1]}, None])
def test_shuffle_rows_frame_not_a_dataframe(frame: Any) -> None:
    with pytest.raises(TypeError, match=r"frame must be an instance of DataFrame"):
        shuffle_rows(frame)


def test_shuffle_rows_raw_data() -> None:
    raw: Any = RAW
    with pytest.raises(TypeError, match=r"frame must be an instance of DataFrame"):
        shuffle_rows(raw)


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


#################################
#     Tests for split_frame     #
#################################


def test_split_frame() -> None:
    assert objects_are_equal(
        split_frame(FRAME, [3, 1, 1], seed=42),
        [
            pl.DataFrame({"x": [2, 4, 3], "y": ["b", "d", "c"]}),
            pl.DataFrame({"x": [1], "y": ["a"]}),
            pl.DataFrame({"x": [5], "y": ["e"]}),
        ],
    )


def test_split_frame_same_seed() -> None:
    assert objects_are_equal(split_frame(FRAME, [3, 2], seed=1), split_frame(FRAME, [3, 2], seed=1))


def test_split_frame_zero_size() -> None:
    first, second = split_frame(FRAME, [0, 5], seed=42)
    assert first.shape == (0, 2)
    assert second.shape == (5, 2)


@pytest.mark.parametrize("sizes", [[], [0]])
def test_split_frame_empty(sizes: list[int]) -> None:
    assert len(split_frame(FRAME.clear(), sizes, seed=1)) == len(sizes)


@pytest.mark.parametrize("kwargs", [{}, {"seed": None}])
def test_split_frame_without_seed_keeps_every_row(kwargs: dict[str, None]) -> None:
    parts = split_frame(FRAME, [3, 2], **kwargs)
    assert objects_are_equal(sort_rows(pl.concat(parts)), FRAME)


@pytest.mark.parametrize("seed", [1.5, float("nan"), True, "a"])
def test_split_frame_wrong_seed(seed: Any) -> None:
    with pytest.raises(TypeError, match=r"seed must be an int"):
        split_frame(FRAME, [3, 2], seed=seed)


@pytest.mark.parametrize("size", [5.0, True, "5", None])
def test_split_frame_wrong_size_type(size: Any) -> None:
    with pytest.raises(TypeError, match=r"size must be an int"):
        split_frame(FRAME, [size], seed=42)


@pytest.mark.parametrize("frame", [RAW, pl.LazyFrame({"x": [1]}), {"x": [1]}, None])
def test_split_frame_frame_not_a_dataframe(frame: Any) -> None:
    with pytest.raises(TypeError, match=r"frame must be an instance of DataFrame"):
        split_frame(frame, [1])


@pytest.mark.parametrize("sizes", [1, None])
def test_split_frame_sizes_not_iterable(sizes: Any) -> None:
    with pytest.raises(TypeError, match=r"sizes must be an instance of Iterable"):
        split_frame(FRAME, sizes, seed=42)


def test_split_frame_negative_seed() -> None:
    with pytest.raises(ValueError, match=r"seed must be"):
        split_frame(FRAME, [3, 2], seed=-1)


def test_split_frame_negative_size() -> None:
    with pytest.raises(ValueError, match=r"size"):
        split_frame(FRAME, [6, -1], seed=42)


@pytest.mark.parametrize("sizes", [[], [4], [3, 3]])
def test_split_frame_wrong_sum(sizes: list[int]) -> None:
    with pytest.raises(ValueError, match=r"sum of sizes"):
        split_frame(FRAME, sizes, seed=42)


def test_split_frame_does_not_change_the_arguments() -> None:
    frame = pl.DataFrame({"x": [1, 2, 3]})
    sizes = [2, 1]
    split_frame(frame, sizes, seed=42)
    assert frame["x"].to_list() == [1, 2, 3]
    assert sizes == [2, 1]


def test_split_frame_sizes_generator() -> None:
    parts = split_frame(pl.DataFrame({"x": [1, 2, 3, 4, 5]}), (size for size in (3, 2)), seed=42)
    assert objects_are_equal(parts, [pl.DataFrame({"x": [2, 4, 3]}), pl.DataFrame({"x": [1, 5]})])
