from __future__ import annotations

import polars as pl
import pytest

from xaidata.core import Column, DatasetInfo
from xaidata.core.check import _check_levels, _check_schema, _check_targets, check_frame

INFO = DatasetInfo(
    name="fake",
    license="CC0 1.0",
    targets=("y",),
    columns={"x": Column(pl.Int64), "y": Column(pl.Int64)},
    num_rows=2,
)

#################################
#     Tests for check_frame     #
#################################


def test_check_frame_valid() -> None:
    frame = pl.DataFrame({"x": [1, None], "y": [0, 1]})
    check_frame(frame, INFO)
    assert frame.to_dicts() == [{"x": 1, "y": 0}, {"x": None, "y": 1}]


def test_check_frame_without_declared_num_rows() -> None:
    info = DatasetInfo(license="CC0 1.0", columns={"x": Column(pl.Int64)})
    frame = pl.DataFrame({"x": [1, 2, 3]})
    check_frame(frame, info)
    assert frame.height == 3


@pytest.mark.parametrize(
    ("frame", "match"),
    [
        (pl.DataFrame({"x": [], "y": []}), r"'fake' has no row"),
        (pl.DataFrame({"x": [1], "y": [0]}), r"has 1 rows, expected 2"),
        (pl.DataFrame({"x": [1, 2], "y": [0, None]}), r"target 'y' of 'fake' has null"),
        (pl.DataFrame({"x": [1.0, 2.0], "y": [0, 1]}), r"'x' has the type Float64, expected"),
    ],
)
def test_check_frame_invalid(frame: pl.DataFrame, match: str) -> None:
    with pytest.raises(RuntimeError, match=match):
        check_frame(frame, INFO)


###################################
#     Tests for _check_schema     #
###################################


def test_check_schema_valid() -> None:
    frame = pl.DataFrame({"x": [1], "y": [0]})
    _check_schema(frame, INFO)
    assert frame.columns == ["x", "y"]


@pytest.mark.parametrize(
    ("columns", "match"),
    [
        (["x"], r"missing: \['y'\], unexpected: \[\]"),
        (["x", "y", "z"], r"missing: \[\], unexpected: \['z'\]"),
        (["y", "x"], r"in another order"),
    ],
)
def test_check_schema_columns(columns: list[str], match: str) -> None:
    frame = pl.DataFrame({name: [1] for name in columns})
    with pytest.raises(RuntimeError, match=match):
        _check_schema(frame, INFO)


def test_check_schema_type() -> None:
    frame = pl.DataFrame({"x": ["1"], "y": [0]})
    with pytest.raises(RuntimeError, match=r"'x' has the type String, expected Int64"):
        _check_schema(frame, INFO)


####################################
#     Tests for _check_targets     #
####################################


def make_target_info(dtype: type[pl.DataType]) -> DatasetInfo:
    return DatasetInfo(license="CC0 1.0", name="fake", targets=("y",), columns={"y": Column(dtype)})


@pytest.mark.parametrize(
    ("dtype", "values"), [(pl.Float64, [1.0, float("inf")]), (pl.String, ["NaN"])]
)
def test_check_targets_valid(dtype: type[pl.DataType], values: list[object]) -> None:
    frame = pl.DataFrame({"y": values})
    _check_targets(frame, make_target_info(dtype))
    assert frame.height == len(values)


def test_check_targets_null() -> None:
    with pytest.raises(RuntimeError, match=r"target 'y' of 'fake' has null"):
        _check_targets(pl.DataFrame({"y": [1.0, None]}), make_target_info(pl.Float64))


def test_check_targets_nan() -> None:
    with pytest.raises(RuntimeError, match=r"target 'y' of 'fake' has NaN"):
        _check_targets(pl.DataFrame({"y": [1.0, float("nan")]}), make_target_info(pl.Float64))


def test_check_targets_nan_in_a_feature() -> None:
    info = DatasetInfo(license="CC0 1.0", columns={"x": Column(pl.Float64)})
    frame = pl.DataFrame({"x": [float("nan")]})
    _check_targets(frame, info)
    assert frame.height == 1


###################################
#     Tests for _check_levels     #
###################################


@pytest.mark.parametrize(
    ("column", "values"),
    [
        (Column(pl.Int64, levels=(0, 1)), [0, 1, None]),
        (Column(pl.Int64, levels=(0, 1), missing_codes=(-9,)), [0, -9]),
        (Column(pl.Int64, levels=(0, 1)), [None, None]),
        (Column(pl.String, levels=("a", "b")), ["b", "a"]),
        (Column(pl.Enum(["a", "b"])), ["a"]),
        (Column(pl.Int64), [5]),
    ],
)
def test_check_levels_valid(column: Column, values: list[object]) -> None:
    info = DatasetInfo(license="CC0 1.0", columns={"x": column})
    frame = pl.DataFrame({"x": values}, schema=info.schema)
    _check_levels(frame, info)
    assert frame.height == len(values)


@pytest.mark.parametrize(
    ("column", "values"),
    [
        (Column(pl.Int64, levels=(1, 2)), [0, 1]),
        (Column(pl.Int64, levels=(0, 1), missing_codes=(-9,)), [-8, 1]),
        (Column(pl.String, levels=("a", "b")), ["c"]),
        (Column(pl.Float64, levels=(0.0, 1.0)), [float("nan")]),
    ],
)
def test_check_levels_invalid(column: Column, values: list[object]) -> None:
    info = DatasetInfo(license="CC0 1.0", name="fake", columns={"x": column})
    with pytest.raises(RuntimeError, match=r"column 'x' of 'fake' has 1 values that are not"):
        _check_levels(pl.DataFrame({"x": values}, schema=info.schema), info)
