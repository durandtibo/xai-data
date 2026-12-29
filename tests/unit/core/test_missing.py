from __future__ import annotations

from datetime import date
from typing import Any

import polars as pl
import pytest
from coola.equality import objects_are_equal

from xaidata.core import Column, DatasetInfo, RawData, replace_missing_values
from xaidata.core.missing import find_missing_codes


def make_raw(frame: pl.DataFrame, codes: dict[str, tuple[Any, ...]]) -> RawData:
    columns = {
        name: Column(dtype, "numerical", missing_codes=codes.get(name, ()))
        for name, dtype in frame.schema.items()
    }
    targets = tuple(name for name in ("y",) if name in columns)
    info = DatasetInfo(license="CC0 1.0", name="toy", columns=columns, targets=targets)
    return RawData(frame, info)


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


@pytest.mark.parametrize(
    ("series", "codes", "expected"),
    [
        (pl.Series([date(1900, 1, 1), date(2000, 1, 1)]), (date(1900, 1, 1),), [True, False]),
        (pl.Series(["a", "?"], dtype=pl.Categorical), ("?",), [False, True]),
        (pl.Series([[1], [2]]), ([1],), [True, False]),
        # A code is found when it is equal to the value in Python, and ``True == 1``.
        (pl.Series([True, False]), (1,), [True, False]),
    ],
)
def test_find_missing_codes_other_types(
    series: pl.Series, codes: tuple[Any, ...], expected: list[bool]
) -> None:
    assert find_missing_codes(series, codes).to_list() == expected


def test_find_missing_codes_null_next_to_a_code() -> None:
    result = find_missing_codes(pl.Series([None, -9]), (-9,))
    assert result.null_count() == 0
    assert result.to_list() == [False, True]


@pytest.mark.parametrize(
    "series",
    [
        pl.Series([{"x": 1}, None]),
        pl.Series(["-9.00"]).cast(pl.Decimal(5, 2)),
    ],
)
def test_find_missing_codes_unmatched_types(series: pl.Series) -> None:
    assert not find_missing_codes(series, ("-9",)).any()


############################################
#     Tests for replace_missing_values     #
############################################


def test_replace_missing_values_keeps_the_targets_by_default() -> None:
    raw = make_raw(pl.DataFrame({"y": [-9]}), {"y": (-9,)})
    assert replace_missing_values(raw)["y"].to_list() == [-9]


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


def test_replace_missing_values_integer_code_of_a_float_column() -> None:
    raw = make_raw(pl.DataFrame({"x": [-9.0, 1.0], "y": [0, 1]}), {"x": (-9,)})
    assert replace_missing_values(raw)["x"].to_list() == [None, 1.0]


@pytest.mark.parametrize("value", ["no", 1, 0, None])
def test_replace_missing_values_include_targets_not_a_bool(value: Any) -> None:
    raw = make_raw(pl.DataFrame({"y": [-9]}), {"y": (-9,)})
    with pytest.raises(TypeError, match=r"include_targets must be an instance of bool"):
        replace_missing_values(raw, include_targets=value)


@pytest.mark.parametrize("value", [pl.DataFrame({"x": [-9]}), None, "compas"])
def test_replace_missing_values_wrong_object(value: Any) -> None:
    with pytest.raises(TypeError, match=r"raw must be an instance of .*RawData"):
        replace_missing_values(value)
