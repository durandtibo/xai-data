from __future__ import annotations

import logging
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


def make_info(**kwargs: Any) -> DatasetInfo:
    return replace(DatasetInfo(license="CC0 1.0", targets=("y",)), **kwargs)


def make_raw(info: DatasetInfo | None = None, frame: pl.DataFrame | None = None) -> RawData:
    if frame is None:
        frame = pl.DataFrame({"x": [1.0, float("nan"), None], "y": [0, 1, 0]})
    return RawData(frame, info or make_info())


def test_raw_data_missing_target() -> None:
    with pytest.raises(ValueError, match=r"target"):
        RawData(pl.DataFrame({"x": [1]}), make_info())


def test_raw_data_missing_declared_column() -> None:
    info = make_info(targets=(), columns={"z": Column()})
    with pytest.raises(ValueError, match=r"declared column"):
        make_raw(info)


def test_raw_data_equal() -> None:
    assert make_raw() == make_raw()


@pytest.mark.parametrize(
    "frame",
    [
        pl.DataFrame({"x": [1.0, 2.0, None], "y": [0, 1, 0]}),
        pl.DataFrame({"x": [1.0, float("nan"), None], "y": [1, 0, 0]}),
        pl.DataFrame({"x": [1.0, float("nan"), None], "y": [0.0, 1.0, 0.0]}),
    ],
)
def test_raw_data_not_equal_frame(frame: pl.DataFrame) -> None:
    assert make_raw() != make_raw(frame=frame)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"targets": ("x",)},
        {"license": "MIT"},
        {"columns": {"x": Column(type="numerical"), "y": Column()}},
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
    assert repr(make_raw()) == "RawData(shape=(3, 2), target_names=('y',))"


def test_raw_data_repr_with_name() -> None:
    raw = make_raw(make_info(name="toy"))
    assert repr(raw) == "RawData(name='toy', shape=(3, 2), target_names=('y',))"


def test_raw_data_license() -> None:
    assert make_raw().license == "CC0 1.0"


def test_raw_data_target_names() -> None:
    assert make_raw().target_names == ("y",)


def test_raw_data_columns() -> None:
    raw = make_raw(make_info(columns={"y": Column(type="numerical")}))
    assert list(raw.columns.items()) == [
        ("x", Column(pl.Float64)),
        ("y", Column(pl.Int64, "numerical")),
    ]


def make_typed_raw() -> RawData:
    columns = {
        "id": Column(roles=("identifier",)),
        "color": Column(type="categorical", roles=("sensitive",)),
        "size": Column(type="ordinal", roles=("leakage",)),
        "age": Column(type="numerical", roles=("sensitive", "leakage")),
        "day": Column(type="numerical", roles=("date",)),
        "note": Column(roles=("text",)),
        "code": Column(type="mixed"),
        "y": Column(type="categorical", levels=(0, 1), positive_class=1),
    }
    frame = pl.DataFrame({name: [1] for name in [*columns, "other"]})
    return RawData(frame, make_info(columns=columns))


def test_raw_data_tasks() -> None:
    assert make_typed_raw().tasks == {"y": "binary_classification"}


def test_raw_data_tasks_multiclass_enum() -> None:
    raw = RawData(
        pl.DataFrame({"y": ["a"]}, schema={"y": pl.Enum(["a", "b", "c"])}),
        make_info(columns={"y": Column(type="categorical")}),
    )
    assert raw.tasks == {"y": "multiclass_classification"}


@pytest.mark.parametrize("column_type", ["unknown", "mixed", "categorical"])
def test_raw_data_tasks_cannot_be_told(column_type: str) -> None:
    raw = make_raw(make_info(columns={"y": Column(type=column_type)}))
    assert raw.tasks == {}


def test_raw_data_feature_names() -> None:
    assert make_typed_raw().feature_names() == ("code", "color", "other")


def test_raw_data_feature_names_include_leakage() -> None:
    names = make_typed_raw().feature_names(include_leakage=True)
    assert names == ("age", "code", "color", "other", "size")


@pytest.mark.parametrize(
    ("types", "expected"),
    [
        (("categorical",), ("color",)),
        ((ColumnType.ORDINAL, "numerical"), ()),
        (("mixed",), ("code",)),
        (("unknown",), ("other",)),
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
        (("leakage",), ("code", "color", "other")),
        ((ColumnRole.SENSITIVE,), ("code", "other")),
        (("leakage", "sensitive"), ("code", "other")),
        (("identifier",), ("code", "color", "other")),
    ],
)
def test_raw_data_feature_names_exclude_roles(
    roles: tuple[str, ...], expected: tuple[str, ...]
) -> None:
    assert make_typed_raw().feature_names(exclude_roles=roles) == expected


@pytest.mark.parametrize(
    ("roles", "expected"),
    [
        (("leakage",), ("code", "color", "other")),
        (("sensitive",), ("code", "other", "size")),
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


def test_raw_data_show_summary(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    make_typed_raw().show_summary()
    assert "1 rows, 9 columns" in caplog.text


def test_raw_data_columns_are_the_ones_of_info() -> None:
    raw = make_raw()
    assert raw.columns is raw.info.columns


def test_raw_data_does_not_change_the_given_info() -> None:
    info = make_info(columns={"y": Column(type="numerical")})
    make_raw(info)
    assert info == make_info(columns={"y": Column(type="numerical")})


def test_raw_data_fills_the_levels_of_an_enum() -> None:
    frame = pl.DataFrame({"y": ["a"]}, schema={"y": pl.Enum(["a", "b"])})
    assert RawData(frame, make_info()).columns["y"].levels == ("a", "b")


def test_raw_data_declared_dtype() -> None:
    raw = make_raw(make_info(columns={"y": Column(pl.Int64)}))
    assert raw.columns["y"] == Column(pl.Int64)


def test_raw_data_wrong_dtype() -> None:
    info = make_info(columns={"y": Column(pl.String)})
    with pytest.raises(ValueError, match=r"'y' has the type Int64, but String is declared"):
        make_raw(info)


@pytest.mark.parametrize(
    "column",
    [Column(missing_codes=("-9",)), Column(levels=("a", "b")), Column(levels=(0.5, 1.5))],
)
def test_raw_data_declaration_that_contradicts_the_frame(column: Column) -> None:
    info = make_info(columns={"y": column})
    with pytest.raises(ValueError, match=r"column 'y' of the type Int64: .* not values of"):
        make_raw(info)


def test_raw_data_levels_that_contradict_an_enum() -> None:
    frame = pl.DataFrame({"y": ["a"]}, schema={"y": pl.Enum(["a", "b"])})
    info = make_info(columns={"y": Column(levels=("x", "y"))})
    with pytest.raises(ValueError, match=r"column 'y' .* levels of a pl.Enum"):
        RawData(frame, info)


def test_raw_data_frozen() -> None:
    raw = make_raw()
    with pytest.raises(FrozenInstanceError, match=r"frame"):
        raw.frame = pl.DataFrame()  # ty: ignore[invalid-assignment]


def test_raw_data_unsortable_column() -> None:
    frame = pl.DataFrame({"x": pl.Series([object(), object()], dtype=pl.Object)})
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"does not support sorting"):
        RawData(frame, DatasetInfo(license="CC0 1.0"))


def test_raw_data_frame_without_column() -> None:
    raw = RawData(pl.DataFrame(), DatasetInfo(license="CC0 1.0"))
    assert raw.frame.shape == (0, 0)
    assert dict(raw.columns) == {}


##############################################
#     Tests for RawData._complete_column     #
##############################################


def test_complete_column_declared() -> None:
    raw = make_raw(make_info(columns={"y": Column(type="numerical")}))
    assert raw._complete_column("y", pl.Int64()) == Column(pl.Int64, "numerical")


def test_complete_column_not_declared() -> None:
    assert make_raw()._complete_column("z", pl.String()) == Column(pl.String)


def test_complete_column_wrong_dtype() -> None:
    with pytest.raises(ValueError, match=r"has the type String, but Int64 is declared"):
        make_raw()._complete_column("y", pl.String())


###################################
#     Tests for RawData.check     #
###################################


def test_raw_data_check_passed() -> None:
    raw = RawData(pl.DataFrame({"age": [20]}), DatasetInfo(license="CC0 1.0", name="toy"))
    assert raw.check() == CheckReport(
        "toy",
        (
            CheckResult("rows", passed=True, detail="1"),
            CheckResult("number of columns", passed=True, detail="1"),
            CheckResult("column names and order", passed=True),
            CheckResult("column types", passed=True),
            CheckResult("targets", passed=True),
            CheckResult("levels", passed=True),
        ),
    )


def test_raw_data_check_after_a_change_in_place() -> None:
    raw = RawData(pl.DataFrame({"age": [20]}), DatasetInfo(license="CC0 1.0"))
    raw.frame.drop_in_place("age")
    assert not raw.check().passed


##################################
#     Tests for the row order     #
##################################


def test_raw_data_rows_are_sorted() -> None:
    raw = RawData(pl.DataFrame({"x": [2, None, 1]}), DatasetInfo(license="CC0 1.0"))
    assert raw.frame["x"].to_list() == [None, 1, 2]


def test_raw_data_equal_with_rows_in_another_order() -> None:
    info = DatasetInfo(license="CC0 1.0")
    schema = {"x": pl.Float64, "y": pl.Enum(["b", "a"])}
    first = pl.DataFrame({"x": [float("nan"), None, 1.0, 1.0], "y": ["a", "b", "a", "a"]}, schema)
    second = pl.DataFrame({"x": [1.0, float("nan"), 1.0, None], "y": ["a", "a", "a", "b"]}, schema)
    assert RawData(first, info) == RawData(second, info)


def test_raw_data_equal_with_columns_in_another_order() -> None:
    info = DatasetInfo(license="CC0 1.0")
    first = RawData(pl.DataFrame({"x": [1], "y": [2]}), info)
    second = RawData(pl.DataFrame({"y": [2], "x": [1]}), info)
    assert first == second


def test_raw_data_sorts_the_columns_of_the_frame() -> None:
    raw = RawData(pl.DataFrame({"b": [1], "a": [2]}), DatasetInfo(license="CC0 1.0"))
    assert raw.frame.columns == ["a", "b"]


def test_raw_data_sorts_the_columns_of_info() -> None:
    info = DatasetInfo(license="CC0 1.0", columns={"b": Column(), "a": Column()})
    raw = RawData(pl.DataFrame({"b": [1], "a": [2]}), info)
    assert list(raw.columns) == ["a", "b"]


def test_raw_data_sorts_the_rows_by_the_first_column_by_name() -> None:
    raw = RawData(pl.DataFrame({"b": [1, 2], "a": [4, 3]}), DatasetInfo(license="CC0 1.0"))
    assert raw.frame.rows() == [(3, 2), (4, 1)]


def test_raw_data_does_not_change_the_given_frame() -> None:
    frame = pl.DataFrame({"x": [2, 1]})
    RawData(frame, DatasetInfo(license="CC0 1.0"))
    assert frame["x"].to_list() == [2, 1]


###########################################
#     Tests for the errors of RawData     #
###########################################


@pytest.mark.parametrize(
    ("column", "match"),
    [
        (Column(pl.String), r"has the type Enum of 1 categories, but String is declared"),
        (Column(levels=("a", "b")), r"of the type Enum of 1 categories: The levels of a pl\.Enum"),
        (Column(missing_codes=(1,)), r"missing codes \(1,\) are not values of Enum of 1"),
    ],
)
def test_raw_data_error_shows_no_category(column: Column, match: str) -> None:
    frame = pl.DataFrame({"y": [HIDDEN]}, schema={"y": pl.Enum([HIDDEN])})
    info = DatasetInfo(license="CC0 1.0", columns={"y": column})
    with pytest.raises(ValueError, match=match) as error:
        RawData(frame, info)
    assert HIDDEN not in "".join(traceback.format_exception(error.value))
