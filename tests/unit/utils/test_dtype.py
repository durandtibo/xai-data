from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from xaidata.utils.dtype import (
    describe_dtype,
    describe_schema_differences,
    to_exact_dtype,
)

####################################
#     Tests for describe_dtype     #
####################################


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (pl.Int64, "Int64"),
        (pl.String(), "String"),
        (pl.Datetime("us"), "Datetime(time_unit='us', time_zone=None)"),
        (pl.Enum([]), "Enum of 0 categories"),
        (pl.Enum(["a", "b"]), "Enum of 2 categories"),
        (pl.List(pl.Enum(["a"])), "List(Enum of 1 categories)"),
        (pl.Array(pl.Enum(["a", "b"]), 3), "Array(Enum of 2 categories, size=3)"),
        (
            pl.Struct({"x": pl.Enum(["a"]), "y": pl.List(pl.Int64)}),
            "Struct({'x': Enum of 1 categories, 'y': List(Int64)})",
        ),
    ],
)
def test_describe_dtype(dtype: Any, expected: str) -> None:
    assert describe_dtype(dtype) == expected


#################################################
#     Tests for describe_schema_differences     #
#################################################


@pytest.mark.parametrize(
    "schema",
    [{}, {"x": pl.Int64}, {"x": pl.Int64(), "y": pl.Datetime("us")}],
)
def test_describe_schema_differences_none(schema: dict[str, Any]) -> None:
    assert describe_schema_differences(schema, dict(schema)) == ""


def test_describe_schema_differences_type_without_parameters() -> None:
    assert describe_schema_differences({"x": pl.Datetime("us")}, {"x": pl.Datetime}) == ""


@pytest.mark.parametrize(
    ("schema", "differences"),
    [
        ({"x": pl.Int64}, "missing ['y']"),
        ({"x": pl.Int64, "y": pl.Int64, "z": pl.Int64}, "unexpected ['z']"),
        ({"x": pl.String, "y": pl.Int64}, "x: String, expected Int64"),
        ({"y": pl.Int64, "x": pl.Int64}, "in another order"),
        (
            {"z": pl.Int64, "x": pl.String},
            "missing ['y']; unexpected ['z']; x: String, expected Int64",
        ),
    ],
)
def test_describe_schema_differences(schema: dict[str, Any], differences: str) -> None:
    assert describe_schema_differences(schema, {"x": pl.Int64, "y": pl.Int64}) == differences


def test_describe_schema_differences_shows_no_category() -> None:
    differences = describe_schema_differences({"x": pl.Enum(["s3cret"])}, {"x": pl.Int64})
    assert differences == "x: Enum of 1 categories, expected Int64"


def test_describe_schema_differences_does_not_change_the_schemas() -> None:
    schema = {"b": pl.Int64, "a": pl.Int64}
    describe_schema_differences(schema, {"a": pl.Int64})
    assert list(schema) == ["b", "a"]


####################################
#     Tests for to_exact_dtype     #
####################################


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (pl.Int64, "Int64"),
        (pl.Datetime, "Datetime(time_unit='us', time_zone=None)"),
        (pl.Duration, "Duration(time_unit='us')"),
        (pl.Decimal, "Decimal(precision=38, scale=0)"),
        (pl.Datetime("ms", "UTC"), "Datetime(time_unit='ms', time_zone='UTC')"),
        (pl.Enum(["a"]), "Enum(categories=['a'])"),
        (pl.List(pl.Datetime), "List(Datetime(time_unit='us', time_zone=None))"),
        (pl.Array(pl.Datetime, 2), "Array(Datetime(time_unit='us', time_zone=None), shape=(2,))"),
        (pl.Array(pl.Int64, (2, 3)), "Array(Int64, shape=(2, 3))"),
        (
            pl.Struct({"a": pl.Datetime}),
            "Struct({'a': Datetime(time_unit='us', time_zone=None)})",
        ),
    ],
)
def test_to_exact_dtype(dtype: Any, expected: str) -> None:
    assert repr(to_exact_dtype(dtype)) == expected


@pytest.mark.parametrize("dtype", [pl.Enum, pl.List, pl.Array, pl.Struct])
def test_to_exact_dtype_class_with_parameters(dtype: Any) -> None:
    with pytest.raises(TypeError, match=rf"pl\.{dtype.__name__} needs parameters"):
        to_exact_dtype(dtype)


@pytest.mark.parametrize(
    "dtype",
    [pl.List(pl.Enum), pl.Array(pl.List, 2), pl.Struct({"a": pl.Enum})],
)
def test_to_exact_dtype_inner_class_with_parameters(dtype: Any) -> None:
    with pytest.raises(TypeError, match=r"needs parameters"):
        to_exact_dtype(dtype)
