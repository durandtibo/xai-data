from __future__ import annotations

import traceback
from dataclasses import FrozenInstanceError, replace
from typing import Any

import polars as pl
import pytest

from xaidata.core import (
    CheckReport,
    CheckResult,
    Column,
    ColumnRole,
    ColumnType,
    DatasetInfo,
    RawData,
)

HIDDEN = "s3cret-value"


#############################
#     Tests for RawData     #
#############################


COLUMNS = {"x": Column(pl.Float64, "numerical"), "y": Column(pl.Int64, "numerical")}


def make_info(**kwargs: Any) -> DatasetInfo:
    info = DatasetInfo(license="CC0 1.0", name="toy", columns=COLUMNS, targets=("y",))
    return replace(info, **kwargs)


def make_raw(info: DatasetInfo | None = None, frame: pl.DataFrame | None = None) -> RawData:
    if frame is None:
        frame = pl.DataFrame({"x": [1.0, float("nan"), None], "y": [0, 1, 0]})
    return RawData(frame, info or make_info())


def make_frame_raw(frame: pl.DataFrame, *, name: str = "toy") -> RawData:
    columns = {name: Column(dtype, "numerical") for name, dtype in frame.schema.items()}
    return RawData(frame, DatasetInfo(license="CC0 1.0", name=name, columns=columns))


@pytest.mark.parametrize(
    ("frame", "match"),
    [
        (pl.DataFrame({"y": [0]}), r"'toy': missing \['x'\]$"),
        (pl.DataFrame({"x": [1.0], "y": [0], "z": [1]}), r"'toy': unexpected \['z'\]$"),
        (pl.DataFrame({"x": [1], "y": [0]}), r"'toy': x: Int64, expected Float64$"),
    ],
)
def test_raw_data_other_schema(frame: pl.DataFrame, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        RawData(frame, make_info())


def test_raw_data_target_with_a_null() -> None:
    frame = pl.DataFrame({"x": [1.0], "y": [None]}, schema={"x": pl.Float64, "y": pl.Int64})
    assert make_raw(frame=frame).frame.rows() == [(1.0, None)]


def test_raw_data_equal() -> None:
    assert make_raw() == make_raw()


@pytest.mark.parametrize(
    "frame",
    [
        pl.DataFrame({"x": [1.0, 2.0, None], "y": [0, 1, 0]}),
        pl.DataFrame({"x": [1.0, float("nan"), None], "y": [1, 0, 0]}),
    ],
)
def test_raw_data_not_equal_frame(frame: pl.DataFrame) -> None:
    assert make_raw() != make_raw(frame=frame)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"targets": ("x",)},
        {"license": "MIT"},
        {"name": "other"},
        {"columns": COLUMNS | {"x": Column(pl.Float64, "mixed")}},
    ],
)
def test_raw_data_not_equal_info(kwargs: dict[str, Any]) -> None:
    assert make_raw() != make_raw(make_info(**kwargs))


def test_raw_data_not_equal_type_of_frame_changed_in_place() -> None:
    raw = make_raw()
    raw.frame.replace_column(1, raw.frame["y"].cast(pl.Int32))
    assert raw != make_raw()


def test_raw_data_not_equal_values_of_frame_changed_in_place() -> None:
    raw = make_raw()
    raw.frame.replace_column(1, pl.Series("y", [1, 1, 1]))
    assert raw != make_raw()


def test_raw_data_not_equal_other_type() -> None:
    assert make_raw() != 1


def test_raw_data_unhashable() -> None:
    with pytest.raises(TypeError, match=r"unhashable"):
        hash(make_raw())


def test_raw_data_repr() -> None:
    assert repr(make_raw()) == "RawData(name='toy', shape=(3, 2), target_names=('y',))"


def test_raw_data_target_names() -> None:
    assert make_raw().target_names == ("y",)


def make_typed_raw() -> RawData:
    columns = {
        "id": Column(pl.Int64, roles=("identifier",)),
        "color": Column(pl.Int64, type="categorical", levels=(0, 1), roles=("sensitive",)),
        "size": Column(pl.Int64, type="ordinal", levels=(0, 1), roles=("leakage",)),
        "age": Column(pl.Int64, type="numerical", roles=("sensitive", "leakage")),
        "day": Column(pl.Int64, type="numerical", roles=("date",)),
        "note": Column(pl.Int64, roles=("text",)),
        "code": Column(pl.Int64, type="mixed"),
        "y": Column(pl.Int64, type="categorical", levels=(0, 1), positive_class=1),
    }
    frame = pl.DataFrame({name: [1] for name in columns})
    return RawData(frame, make_info(columns=columns))


def test_raw_data_feature_names() -> None:
    assert make_typed_raw().feature_names() == ("code", "color")


def test_raw_data_feature_names_include_leakage() -> None:
    names = make_typed_raw().feature_names(include_leakage=True)
    assert names == ("age", "code", "color", "size")


@pytest.mark.parametrize(
    ("types", "expected"),
    [
        (("categorical",), ("color",)),
        ((ColumnType.ORDINAL, "numerical"), ()),
        (("mixed",), ("code",)),
        ((), ()),
    ],
)
def test_raw_data_feature_names_types(types: tuple[str, ...], expected: tuple[str, ...]) -> None:
    assert make_typed_raw().feature_names(types=types) == expected


def test_raw_data_feature_names_types_include_leakage() -> None:
    raw = make_typed_raw()
    names = raw.feature_names(types=(ColumnType.ORDINAL, "numerical"), include_leakage=True)
    assert names == ("age", "size")


@pytest.mark.parametrize(
    ("roles", "expected"),
    [
        (("leakage",), ("code", "color")),
        ((ColumnRole.SENSITIVE,), ("code",)),
        (("leakage", "sensitive"), ("code",)),
        (("identifier",), ("code", "color")),
    ],
)
def test_raw_data_feature_names_exclude_roles(
    roles: tuple[str, ...], expected: tuple[str, ...]
) -> None:
    assert make_typed_raw().feature_names(exclude_roles=roles) == expected


@pytest.mark.parametrize(
    ("roles", "expected"),
    [
        (("leakage",), ("code", "color")),
        (("sensitive",), ("code", "size")),
    ],
)
def test_raw_data_feature_names_exclude_roles_include_leakage(
    roles: tuple[str, ...], expected: tuple[str, ...]
) -> None:
    raw = make_typed_raw()
    assert raw.feature_names(exclude_roles=roles, include_leakage=True) == expected


def test_raw_data_feature_names_types_and_roles() -> None:
    raw = make_typed_raw()
    names = raw.feature_names(types=("ordinal", "categorical"), exclude_roles=("leakage",))
    assert names == ("color",)


def test_raw_data_feature_names_unknown_type() -> None:
    with pytest.raises(ValueError, match=r"'binary' is not a valid ColumnType"):
        make_raw().feature_names(types=("binary",))


def test_raw_data_feature_names_unknown_role() -> None:
    with pytest.raises(ValueError, match=r"'id' is not a valid ColumnRole"):
        make_raw().feature_names(exclude_roles=("id",))


def test_raw_data_frozen() -> None:
    raw = make_raw()
    with pytest.raises(FrozenInstanceError, match=r"frame"):
        raw.frame = pl.DataFrame()  # ty: ignore[invalid-assignment]


def test_raw_data_unsortable_column() -> None:
    frame = pl.DataFrame({"x": pl.Series([object(), object()], dtype=pl.Object)})
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"does not support sorting"):
        make_frame_raw(frame)


###################################
#     Tests for RawData.check     #
###################################


def test_raw_data_check_passed() -> None:
    assert make_frame_raw(pl.DataFrame({"age": [20]})).check() == CheckReport(
        "toy",
        (
            CheckResult("rows", passed=True, detail="1"),
            CheckResult("columns", passed=True),
            CheckResult("targets", passed=True),
            CheckResult("levels", passed=True),
        ),
    )


def test_raw_data_check_after_a_change_in_place() -> None:
    raw = make_frame_raw(pl.DataFrame({"age": [20]}))
    raw.frame.drop_in_place("age")
    assert not raw.check().passed


##################################
#     Tests for the row order     #
##################################


def test_raw_data_rows_are_sorted() -> None:
    raw = make_frame_raw(pl.DataFrame({"x": [2, None, 1]}))
    assert raw.frame["x"].to_list() == [None, 1, 2]


def test_raw_data_equal_with_rows_in_another_order() -> None:
    schema = {"x": pl.Float64, "y": pl.Enum(["b", "a"])}
    first = pl.DataFrame({"x": [float("nan"), None, 1.0, 1.0], "y": ["a", "b", "a", "a"]}, schema)
    second = pl.DataFrame({"x": [1.0, float("nan"), 1.0, None], "y": ["a", "a", "a", "b"]}, schema)
    assert make_frame_raw(first) == make_frame_raw(second)


def test_raw_data_equal_with_columns_in_another_order() -> None:
    first = make_frame_raw(pl.DataFrame({"x": [1], "y": [2]}))
    second = make_frame_raw(pl.DataFrame({"y": [2], "x": [1]}))
    assert first == second


def test_raw_data_sorts_the_columns_of_the_frame() -> None:
    raw = make_frame_raw(pl.DataFrame({"b": [1], "a": [2]}))
    assert raw.frame.columns == ["a", "b"]


def test_raw_data_sorts_the_columns_of_info() -> None:
    raw = make_frame_raw(pl.DataFrame({"b": [1], "a": [2]}))
    assert list(raw.info.columns) == ["a", "b"]


def test_raw_data_sorts_the_rows_by_the_first_column_by_name() -> None:
    raw = make_frame_raw(pl.DataFrame({"b": [1, 2], "a": [4, 3]}))
    assert raw.frame.rows() == [(3, 2), (4, 1)]


def test_raw_data_does_not_change_the_given_frame() -> None:
    frame = pl.DataFrame({"x": [2, 1]})
    make_frame_raw(frame)
    assert frame["x"].to_list() == [2, 1]


###########################################
#     Tests for the errors of RawData     #
###########################################


@pytest.mark.parametrize(
    "frame", [pl.LazyFrame({"x": [1.0], "y": [0]}), {"x": [1.0], "y": [0]}, None]
)
def test_raw_data_frame_not_a_dataframe(frame: Any) -> None:
    with pytest.raises(TypeError, match=r"frame must be an instance of DataFrame"):
        RawData(frame, make_info())


@pytest.mark.parametrize("info", ["toy", {}, None])
def test_raw_data_info_not_a_dataset_info(info: Any) -> None:
    with pytest.raises(TypeError, match=r"info must be an instance of DatasetInfo"):
        RawData(pl.DataFrame({"x": [1.0], "y": [0]}), info)


@pytest.mark.parametrize(
    ("dtype", "match"),
    [
        (pl.String, r"y: Enum of 1 categories, expected String"),
        (pl.Enum(["a", "b"]), r"y: Enum of 1 categories, expected Enum of 2 categories"),
    ],
)
def test_raw_data_error_shows_no_category(dtype: Any, match: str) -> None:
    frame = pl.DataFrame({"y": [HIDDEN]}, schema={"y": pl.Enum([HIDDEN])})
    with pytest.raises(ValueError, match=match) as error:
        RawData(frame, make_info(columns={"y": Column(dtype, "numerical")}))
    assert HIDDEN not in "".join(traceback.format_exception(error.value))
