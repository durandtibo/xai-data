from __future__ import annotations

from typing import Any

import polars as pl
import pytest
from coola.equality import objects_are_equal

from xaidata.datasets import Column, DatasetInfo, RawData, replace_missing_values
from xaidata.datasets.missing import find_missing_codes


def make_raw(frame: pl.DataFrame, codes: dict[str, tuple[Any, ...]]) -> RawData:
    columns = {name: Column(missing_codes=values) for name, values in codes.items()}
    if columns:
        columns = {"y": Column()} | columns
    return RawData(frame, DatasetInfo(license="CC0 1.0", targets=("y",), columns=columns))


########################################
#     Tests for find_missing_codes     #
########################################


@pytest.mark.parametrize(
    ("series", "codes", "expected"),
    [
        (pl.Series([3, -9, None, -8]), (-9, -8), [False, True, False, True]),
        (pl.Series([1.0, -9.0, None, float("nan")]), (-9,), [False, True, False, False]),
        (pl.Series([1, -9]), (-9.5,), [False, False]),
        (pl.Series([1, 2], dtype=pl.UInt8), (-9,), [False, False]),
        (pl.Series(["?", "-9", None]), ("?", -9), [True, False, False]),
        (pl.Series(["a"], dtype=pl.Enum(["a"])), ("?", "a"), [True]),
        (pl.Series([1, 2]), ("?",), [False, False]),
        (pl.Series([None, None], dtype=pl.Int64), (-9,), [False, False]),
        (pl.Series([1]), (), [False]),
        (pl.Series([], dtype=pl.Int8), (1000,), []),
    ],
)
def test_find_missing_codes(
    series: pl.Series, codes: tuple[Any, ...], expected: list[bool]
) -> None:
    assert find_missing_codes(series, codes).to_list() == expected


@pytest.mark.parametrize("codes", [(1,), (5,)])
def test_find_missing_codes_name(codes: tuple[int, ...]) -> None:
    assert find_missing_codes(pl.Series("x", [1]), codes).name == "x"


############################################
#     Tests for replace_missing_values     #
############################################


def test_replace_missing_values() -> None:
    # A column with only codes, one with only nulls, one that is not listed.
    frame = pl.DataFrame(
        {
            "a": [-9, -9],
            "b": [None, None],
            "c": [-9, 2],
            "y": [0, 1],
        },
        schema_overrides={"b": pl.Int64},
    )
    raw = make_raw(frame, {"a": (-9, -8), "b": (-9,)})
    expected = pl.DataFrame(
        {"a": [None, None], "b": [None, None], "c": [-9, 2], "y": [0, 1]},
        schema=frame.schema,
    )
    assert objects_are_equal(replace_missing_values(raw), expected)


def test_replace_missing_values_does_not_change_the_dataset() -> None:
    raw = make_raw(pl.DataFrame({"x": [-9], "y": [0]}), {"x": (-9,)})
    replace_missing_values(raw)
    assert raw.frame["x"].to_list() == [-9]


@pytest.mark.parametrize(("include_targets", "expected"), [(False, [-9]), (True, [None])])
def test_replace_missing_values_targets(include_targets: bool, expected: list[int | None]) -> None:
    raw = make_raw(pl.DataFrame({"y": [-9]}), {"y": (-9,)})
    assert replace_missing_values(raw, include_targets=include_targets)["y"].to_list() == expected


def test_replace_missing_values_float_writes_null() -> None:
    raw = make_raw(pl.DataFrame({"x": [1.0, -9.0, float("nan")], "y": [0, 0, 0]}), {"x": (-9,)})
    series = replace_missing_values(raw)["x"]
    assert series.null_count() == 1
    assert series.is_nan().sum() == 1


def test_replace_missing_values_nothing_declared() -> None:
    frame = pl.DataFrame({"x": [-9], "y": [0]})
    assert objects_are_equal(replace_missing_values(make_raw(frame, {})), frame)


def test_replace_missing_values_enum_keeps_the_type() -> None:
    frame = pl.DataFrame(
        {"x": ["?", "a"], "y": [0, 1]}, schema_overrides={"x": pl.Enum(["?", "a"])}
    )
    result = replace_missing_values(make_raw(frame, {"x": ("?",)}))
    assert result.schema["x"] == pl.Enum(["?", "a"])
    assert result["x"].to_list() == [None, "a"]
