from __future__ import annotations

import pickle
from dataclasses import FrozenInstanceError, replace
from typing import Any

import polars as pl
import pytest

from xaidata.core import Column, ColumnRole, ColumnType, DatasetInfo, TaskType

############################
#     Tests for Column     #
############################


def test_column_default() -> None:
    assert Column() == Column(
        dtype=None,
        type="unknown",
        roles=(),
        levels=None,
        positive_class=None,
        missing_codes=(),
    )


def test_column_converts_the_type() -> None:
    assert Column(type="ordinal").type is ColumnType.ORDINAL


def test_column_converts_the_roles() -> None:
    assert Column(roles=("identifier", "text")).roles == (ColumnRole.IDENTIFIER, ColumnRole.TEXT)


@pytest.mark.parametrize("name", ["roles", "levels", "missing_codes"])
@pytest.mark.parametrize("value", ["-9", ["a", "b"]])
def test_column_not_a_tuple(name: str, value: Any) -> None:
    kwargs: dict[str, Any] = {name: value}
    with pytest.raises(TypeError, match=rf"{name} must be an instance of tuple"):
        Column(**kwargs)


def test_column_frozen() -> None:
    column = Column()
    with pytest.raises(FrozenInstanceError, match=r"cannot assign"):
        column.type = "ordinal"  # ty: ignore[invalid-assignment]


def test_column_unknown_type() -> None:
    with pytest.raises(ValueError, match=r"'binary' is not a valid ColumnType"):
        Column(type="binary")


def test_column_unknown_role() -> None:
    with pytest.raises(ValueError, match=r"'id' is not a valid ColumnRole"):
        Column(roles=("id",))


@pytest.mark.parametrize("levels", [(), (1,)])
def test_column_too_few_levels(levels: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"number of levels"):
        Column(levels=levels)


def test_column_repeated_levels() -> None:
    with pytest.raises(ValueError, match=r"levels are repeated"):
        Column(levels=(1, 1))


@pytest.mark.parametrize(
    "column",
    [
        {"levels": (0, 1), "positive_class": 0},
        {"dtype": pl.Enum(["a", "b"]), "positive_class": "b"},
    ],
)
def test_column_positive_class(column: dict[str, Any]) -> None:
    assert Column(**column).positive_class == column["positive_class"]


@pytest.mark.parametrize("column", [{"levels": (0, 1)}, {"dtype": pl.Int64}, {}])
def test_column_positive_class_not_a_level(column: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"positive class"):
        Column(positive_class=2, **column)


def test_column_levels_of_an_enum() -> None:
    assert Column(pl.Enum(["a", "b"])).levels == ("a", "b")


def test_column_levels_of_an_enum_with_one_category() -> None:
    assert Column(pl.Enum(["a"])).levels == ("a",)


def test_column_levels_of_an_enum_given() -> None:
    assert Column(pl.Enum(["a", "b"]), levels=("a", "b")).levels == ("a", "b")


@pytest.mark.parametrize("levels", [("x", "y"), ("b", "a"), ("a",)])
def test_column_levels_of_an_enum_conflicting(levels: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match=r"levels of a pl.Enum are its categories"):
        Column(pl.Enum(["a", "b"]), levels=levels)


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Enum, None])
def test_column_levels_unknown(dtype: Any) -> None:
    assert Column(dtype).levels is None


def test_column_replace_keeps_the_levels_of_an_enum() -> None:
    assert replace(Column(pl.Enum(["a"])), type="ordinal").levels == ("a",)


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (pl.Int64, ("0", "1")),
        (pl.Int8, (0, 1000)),
        (pl.UInt8, (-9, 1)),
        (pl.Int64, (0.0, 1.5)),
        (pl.String, (0, 1)),
    ],
)
def test_column_levels_of_another_type(dtype: Any, values: tuple[Any, ...]) -> None:
    with pytest.raises(ValueError, match=r"The levels .* are not values of"):
        Column(dtype, levels=values)


@pytest.mark.parametrize(
    ("dtype", "codes"),
    [
        (pl.Int64, ("-9",)),
        (pl.Int8, (1000,)),
        (pl.String, (-9,)),
        (pl.Enum(["a", "b"]), ("z",)),
    ],
)
def test_column_codes_of_another_type(dtype: Any, codes: tuple[Any, ...]) -> None:
    with pytest.raises(ValueError, match=r"The missing codes .* are not values of"):
        Column(dtype, missing_codes=codes)


@pytest.mark.parametrize(
    ("dtype", "codes"),
    [(pl.Int64, (-9,)), (pl.Float64, (-9,)), (pl.Enum(["a", "?"]), ("?",)), (None, ("-9",))],
)
def test_column_codes_of_the_type(dtype: Any, codes: tuple[Any, ...]) -> None:
    assert Column(dtype, missing_codes=codes).missing_codes == codes


@pytest.mark.parametrize("dtype", [pl.Float64, None])
def test_column_nan_code(dtype: Any) -> None:
    with pytest.raises(ValueError, match=r"NaN cannot be a code"):
        Column(dtype, missing_codes=(float("nan"),))


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        (Column(type="numerical"), TaskType.REGRESSION),
        (Column(type="ordinal"), TaskType.ORDINAL_REGRESSION),
        (Column(type="categorical", levels=(0, 1)), TaskType.BINARY_CLASSIFICATION),
        (Column(type="categorical", levels=(0, 1, 2)), TaskType.MULTICLASS_CLASSIFICATION),
        (Column(pl.Enum(["a", "b"]), "categorical"), TaskType.BINARY_CLASSIFICATION),
        (Column(pl.Enum(["a"]), "categorical"), None),
        (Column(type="categorical"), None),
        (Column(levels=(0, 1)), None),
        (Column(type="mixed", levels=(0, 1)), None),
    ],
)
def test_column_task(column: Column, expected: TaskType | None) -> None:
    assert column.task == expected


def test_column_levels_of_an_enum_conflicting_shows_no_category() -> None:
    dtype = pl.Enum(["s3cret-a", "s3cret-b"])
    with pytest.raises(ValueError, match=r"its categories, not \('x', 'y'\)$") as error:
        Column(dtype, levels=("x", "y"))
    assert "s3cret" not in str(error.value)


def test_column_positive_class_of_an_enum_shows_no_category() -> None:
    dtype = pl.Enum(["s3cret-a", "s3cret-b"])
    with pytest.raises(ValueError, match=r"categories of the pl\.Enum, got 'x'$") as error:
        Column(dtype, positive_class="x")
    assert "s3cret" not in str(error.value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"dtype": pl.Int64, "type": "ordinal", "roles": ("sensitive",), "levels": (0, 1)},
        {"dtype": pl.Enum(["a", "b"]), "positive_class": "a", "missing_codes": ("b",)},
    ],
)
def test_column_hash(kwargs: dict[str, Any]) -> None:
    assert hash(Column(**kwargs)) == hash(Column(**kwargs))


@pytest.mark.parametrize(
    ("dtype", "other"), [(pl.Datetime, pl.Datetime("us")), (pl.List, pl.List(pl.Int64))]
)
def test_column_hash_of_equal_types(dtype: Any, other: Any) -> None:
    assert Column(dtype) == Column(other)
    assert hash(Column(dtype)) == hash(Column(other))


@pytest.mark.parametrize(("levels", "positive"), [((0, 1), 0), ((False, True), False)])
def test_column_positive_class_that_is_falsy(levels: tuple[int, ...], positive: int) -> None:
    assert Column(levels=levels, positive_class=positive).positive_class is positive


def test_column_float_code_that_is_not_nan() -> None:
    assert Column(pl.Float64, missing_codes=(-9.0,)).missing_codes == (-9.0,)


def test_column_levels_of_several_types_without_dtype() -> None:
    assert Column(levels=(1, "a")).levels == (1, "a")


@pytest.mark.parametrize("name", ["levels", "missing_codes"])
def test_column_text_for_an_integer_type(name: str) -> None:
    kwargs: dict[str, Any] = {name: ("0", "1")}
    with pytest.raises(ValueError, match=r"are not values of Int64"):
        Column(pl.Int64, **kwargs)


def test_column_code_out_of_the_range_of_the_type() -> None:
    with pytest.raises(ValueError, match=r"missing codes \(1000,\) are not values of Int8"):
        Column(pl.Int8, missing_codes=(1000,))


#################################
#     Tests for DatasetInfo     #
#################################


def test_dataset_info_default() -> None:
    assert DatasetInfo(license="CC0 1.0") == DatasetInfo(
        license="CC0 1.0",
        name=None,
        targets=(),
        columns={},
        num_rows=None,
        source=None,
        version=1,
    )


def test_dataset_info_copies_the_columns() -> None:
    columns = {"x": Column()}
    info = DatasetInfo(license="CC0 1.0", columns=columns)
    columns["y"] = Column()
    assert list(info.columns) == ["x"]


def test_dataset_info_columns_read_only() -> None:
    info = DatasetInfo(license="CC0 1.0", columns={"x": Column()})
    with pytest.raises(TypeError, match=r"does not support item assignment"):
        info.columns["x"] = Column()  # ty: ignore[invalid-assignment]


def test_dataset_info_frozen() -> None:
    info = DatasetInfo(license="CC0 1.0")
    with pytest.raises(FrozenInstanceError, match=r"cannot assign"):
        info.license = "MIT"  # ty: ignore[invalid-assignment]


def test_dataset_info_pickle() -> None:
    info = DatasetInfo(license="CC0 1.0", columns={"x": Column(pl.Int64)})
    assert pickle.loads(pickle.dumps(info)) == info  # noqa: S301


@pytest.mark.parametrize("targets", ["y", ["y"]])
def test_dataset_info_targets_not_a_tuple(targets: Any) -> None:
    with pytest.raises(TypeError, match=r"targets"):
        DatasetInfo(license="CC0 1.0", targets=targets)


def test_dataset_info_repeated_target() -> None:
    with pytest.raises(ValueError, match=r"repeated names"):
        DatasetInfo(license="CC0 1.0", targets=("y", "y"))


def test_dataset_info_target_not_declared() -> None:
    with pytest.raises(ValueError, match=r"target"):
        DatasetInfo(license="CC0 1.0", targets=("y",), columns={"x": Column()})


def test_dataset_info_target_without_columns() -> None:
    assert DatasetInfo(license="CC0 1.0", targets=("y",)).targets == ("y",)


def test_dataset_info_categorical_target_with_one_level() -> None:
    column = Column(pl.Enum(["a"]), "categorical")
    with pytest.raises(ValueError, match=r"number of levels of 'y'"):
        DatasetInfo(license="CC0 1.0", targets=("y",), columns={"y": column})


def test_dataset_info_positive_class_with_three_levels() -> None:
    column = Column(pl.Int64, levels=(0, 1, 2), positive_class=1)
    with pytest.raises(ValueError, match=r"number of levels of 'y'"):
        DatasetInfo(license="CC0 1.0", targets=("y",), columns={"y": column})


def test_dataset_info_empty_license() -> None:
    with pytest.raises(ValueError, match=r"license must not be empty"):
        DatasetInfo(license="")


@pytest.mark.parametrize("num_rows", [0, -1])
def test_dataset_info_num_rows_too_small(num_rows: int) -> None:
    with pytest.raises(ValueError, match=r"num_rows"):
        DatasetInfo(license="CC0 1.0", num_rows=num_rows)


@pytest.mark.parametrize("version", [0, -1])
def test_dataset_info_version_too_small(version: int) -> None:
    with pytest.raises(ValueError, match=r"version"):
        DatasetInfo(license="CC0 1.0", version=version)


def test_dataset_info_smallest_num_rows_and_version() -> None:
    info = DatasetInfo(license="CC0 1.0", num_rows=1, version=1)
    assert info.num_rows == 1
    assert info.version == 1


def test_dataset_info_schema() -> None:
    info = DatasetInfo(license="CC0 1.0", columns={"b": Column(pl.Int64), "a": Column(pl.String)})
    assert list(info.schema.items()) == [("a", pl.String), ("b", pl.Int64)]


def test_dataset_info_sorts_the_columns() -> None:
    info = DatasetInfo(license="CC0 1.0", columns={"b": Column(), "C": Column(), "a": Column()})
    assert list(info.columns) == ["C", "a", "b"]


def test_dataset_info_schema_without_dtype() -> None:
    info = DatasetInfo(license="CC0 1.0", columns={"a": Column()})
    assert info.schema == {}


def test_dataset_info_hash() -> None:
    info = DatasetInfo(license="CC0 1.0", targets=("y",), columns={"y": Column(pl.Int64)})
    other = DatasetInfo(license="CC0 1.0", targets=("y",), columns={"y": Column(pl.Int64)})
    assert hash(info) == hash(other)


#######################################
#     Tests for DatasetInfo.tasks     #
#######################################


def test_dataset_info_tasks() -> None:
    columns = {
        "a": Column(type="numerical"),
        "b": Column(pl.Enum(["x", "y"]), "categorical"),
        "c": Column(type="unknown"),
    }
    info = DatasetInfo(license="CC0 1.0", targets=("c", "b", "a"), columns=columns)
    assert list(info.tasks.items()) == [("a", "regression"), ("b", "binary_classification")]


def test_dataset_info_tasks_not_a_target() -> None:
    info = DatasetInfo(license="CC0 1.0", columns={"a": Column(type="numerical")})
    assert info.tasks == {}


def test_dataset_info_is_keyword_only() -> None:
    with pytest.raises(TypeError, match=r"positional argument"):
        DatasetInfo("CC0 1.0")  # ty: ignore[missing-argument, too-many-positional-arguments]


def test_dataset_info_ordinal_target_with_one_level() -> None:
    column = Column(pl.Enum(["a"]), "ordinal")
    info = DatasetInfo(license="CC0 1.0", targets=("y",), columns={"y": column})
    assert info.targets == ("y",)


###############################################
#     Tests for DatasetInfo.feature_names     #
###############################################


INFO = DatasetInfo(
    license="CC0 1.0",
    targets=("y",),
    columns={
        "id": Column(roles=("identifier",)),
        "a": Column(type="numerical", roles=("leakage",)),
        "b": Column(type="categorical"),
        "y": Column(type="numerical"),
    },
)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, ("b",)),
        ({"include_leakage": True}, ("a", "b")),
        ({"types": ("categorical",)}, ("b",)),
        ({"types": ("numerical",)}, ()),
        ({"types": ("numerical",), "include_leakage": True}, ("a",)),
        ({"exclude_roles": ("sensitive",)}, ("b",)),
        ({"exclude_roles": ("leakage",), "include_leakage": True}, ("b",)),
    ],
)
def test_dataset_info_feature_names(kwargs: dict[str, Any], expected: tuple[str, ...]) -> None:
    assert INFO.feature_names(**kwargs) == expected


@pytest.mark.parametrize("name", ["types", "exclude_roles"])
@pytest.mark.parametrize("value", ["numerical", ["numerical"]])
def test_dataset_info_feature_names_not_a_tuple(name: str, value: Any) -> None:
    kwargs: dict[str, Any] = {name: value}
    with pytest.raises(TypeError, match=rf"{name} must be an instance of tuple"):
        INFO.feature_names(**kwargs)


def test_dataset_info_feature_names_unknown_type() -> None:
    with pytest.raises(ValueError, match=r"'binary' is not a valid ColumnType"):
        INFO.feature_names(types=("binary",))


def test_dataset_info_feature_names_unknown_role() -> None:
    with pytest.raises(ValueError, match=r"'id' is not a valid ColumnRole"):
        INFO.feature_names(exclude_roles=("id",))


@pytest.mark.parametrize("name", ["a", "compas", "fico_heloc", "a1_", "2d"])
def test_dataset_info_name(name: str) -> None:
    assert DatasetInfo(license="CC0 1.0", name=name).name == name


@pytest.mark.parametrize(
    "name", ["", ".", "..", "../escape", "a/b", "/abs", "a\\b", "A", "_a", "a-b", "a b", "a\n"]
)
def test_dataset_info_name_invalid(name: str) -> None:
    with pytest.raises(ValueError, match=r"Invalid dataset name"):
        DatasetInfo(license="CC0 1.0", name=name)


##########################################
#     Tests for Column._check_values     #
##########################################


@pytest.mark.parametrize(("dtype", "values"), [(pl.Int64, (1, 2)), (pl.Int64, ()), (None, ("a",))])
def test_column_check_values(dtype: Any, values: tuple[Any, ...]) -> None:
    column = Column(dtype)
    column._check_values(values, name="levels")
    assert column.levels is None


def test_column_check_values_invalid() -> None:
    with pytest.raises(ValueError, match=r"The codes \('a',\) are not values of Int64"):
        Column(pl.Int64)._check_values(("a",), name="codes")
