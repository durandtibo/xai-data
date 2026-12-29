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
    assert Column(pl.Int64) == Column(
        dtype=pl.Int64,
        type=None,
        roles=(),
        levels=None,
        positive_class=None,
        missing_codes=(),
    )


def test_column_converts_the_type() -> None:
    assert Column(pl.Int64, type="ordinal").type is ColumnType.ORDINAL


def test_column_converts_the_roles() -> None:
    assert Column(pl.Int64, roles=("identifier", "text")).roles == (
        ColumnRole.IDENTIFIER,
        ColumnRole.TEXT,
    )


@pytest.mark.parametrize("name", ["roles", "levels", "missing_codes"])
@pytest.mark.parametrize("value", ["-9", ["a", "b"]])
def test_column_not_a_tuple(name: str, value: Any) -> None:
    kwargs: dict[str, Any] = {name: value}
    with pytest.raises(TypeError, match=rf"{name} must be an instance of tuple"):
        Column(pl.Int64, **kwargs)


def test_column_without_dtype() -> None:
    with pytest.raises(TypeError, match=r"missing 1 required positional argument: 'dtype'"):
        Column()  # ty: ignore[missing-argument]


@pytest.mark.parametrize("dtype", ["Int64", int, None, 1])
def test_column_dtype_not_a_polars_type(dtype: Any) -> None:
    with pytest.raises(TypeError, match=r"dtype must be an instance of"):
        Column(dtype)


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Int64(), pl.Datetime("us"), pl.List(pl.String)])
def test_column_dtype(dtype: Any) -> None:
    assert Column(dtype).dtype == dtype


def test_column_frozen() -> None:
    column = Column(pl.Int64)
    with pytest.raises(FrozenInstanceError, match=r"cannot assign"):
        column.type = "ordinal"  # ty: ignore[invalid-assignment]


def test_column_unknown_type() -> None:
    with pytest.raises(ValueError, match=r"'binary' is not a valid ColumnType"):
        Column(pl.Int64, type="binary")


def test_column_unknown_role() -> None:
    with pytest.raises(ValueError, match=r"'id' is not a valid ColumnRole"):
        Column(pl.Int64, roles=("id",))


@pytest.mark.parametrize("levels", [(), (1,)])
def test_column_too_few_levels(levels: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"number of levels"):
        Column(pl.Int64, levels=levels)


def test_column_repeated_levels() -> None:
    with pytest.raises(ValueError, match=r"levels are repeated"):
        Column(pl.Int64, levels=(1, 1))


@pytest.mark.parametrize(
    "column",
    [
        {"dtype": pl.Int64, "levels": (0, 1), "positive_class": 0},
        {"dtype": pl.Enum(["a", "b"]), "positive_class": "b"},
    ],
)
def test_column_positive_class(column: dict[str, Any]) -> None:
    assert Column(**column).positive_class == column["positive_class"]


@pytest.mark.parametrize("column", [{"dtype": pl.Int64, "levels": (0, 1)}, {"dtype": pl.Int64}])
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


def test_column_levels_unknown() -> None:
    assert Column(pl.Int64).levels is None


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
    [(pl.Int64, (-9,)), (pl.Float64, (-9,)), (pl.String, ("-9",))],
)
def test_column_codes_of_the_type(dtype: Any, codes: tuple[Any, ...]) -> None:
    assert Column(dtype, missing_codes=codes).missing_codes == codes


def test_column_nan_code() -> None:
    with pytest.raises(ValueError, match=r"NaN cannot be in missing_codes"):
        Column(pl.Float64, missing_codes=(float("nan"),))


# Two different ``NaN`` objects are not seen as repeated.
@pytest.mark.parametrize("levels", [(float("nan"), float("nan")), (1.0, float("nan"))])
def test_column_nan_level(levels: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match=r"NaN cannot be in levels"):
        Column(pl.Float64, "categorical", levels=levels)


@pytest.mark.parametrize("name", ["levels", "missing_codes"])
@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float64, pl.String])
def test_column_bool_of_a_column_that_is_not_boolean(name: str, dtype: Any) -> None:
    kwargs: dict[str, Any] = {name: (False, True)}
    with pytest.raises(ValueError, match=rf"{name} cannot have a bool in a column of"):
        Column(dtype, **kwargs)


@pytest.mark.parametrize(("name", "values"), [("levels", (0, True)), ("missing_codes", (True,))])
def test_column_bool_with_numbers(name: str, values: tuple[Any, ...]) -> None:
    kwargs: dict[str, Any] = {name: values}
    with pytest.raises(ValueError, match=rf"{name} cannot have a bool in a column of Int64"):
        Column(pl.Int64, **kwargs)


def test_column_bool_code_of_a_boolean_column() -> None:
    assert Column(pl.Boolean, missing_codes=(False,)).missing_codes == (False,)


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        (Column(pl.Int64, type="numerical"), TaskType.REGRESSION),
        (Column(pl.Int64, type="ordinal"), TaskType.ORDINAL_REGRESSION),
        (Column(pl.Int64, type="categorical", levels=(0, 1)), TaskType.BINARY_CLASSIFICATION),
        (
            Column(pl.Int64, type="categorical", levels=(0, 1, 2)),
            TaskType.MULTICLASS_CLASSIFICATION,
        ),
        (Column(pl.Enum(["a", "b"]), "categorical"), TaskType.BINARY_CLASSIFICATION),
        (Column(pl.Enum(["a"]), "categorical"), None),
        (Column(pl.Int64, type="categorical"), None),
        (Column(pl.Int64, levels=(0, 1)), None),
        (Column(pl.Int64, type="mixed", levels=(0, 1)), None),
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
        {"dtype": pl.Int64},
        {"dtype": pl.Int64, "type": "ordinal", "roles": ("sensitive",), "levels": (0, 1)},
        {"dtype": pl.Enum(["a", "b"]), "positive_class": "a"},
    ],
)
def test_column_hash(kwargs: dict[str, Any]) -> None:
    assert hash(Column(**kwargs)) == hash(Column(**kwargs))


@pytest.mark.parametrize(
    ("dtype", "other"),
    [
        (pl.Int64, pl.Int64()),
        (pl.Datetime, pl.Datetime("us")),
        (pl.List(pl.Datetime), pl.List(pl.Datetime("us"))),
        (pl.Array(pl.Int64, 2), pl.Array(pl.Int64(), 2)),
        (pl.Struct({"a": pl.Int64}), pl.Struct({"a": pl.Int64()})),
    ],
)
def test_column_hash_of_equal_types(dtype: Any, other: Any) -> None:
    assert hash(Column(dtype)) == hash(Column(other))


def test_column_dtype_of_a_class() -> None:
    assert repr(Column(pl.Datetime).dtype) == "Datetime(time_unit='us', time_zone=None)"


@pytest.mark.parametrize("dtype", [pl.Datetime("ms"), pl.Datetime("us", "UTC")])
def test_column_dtype_does_not_match_another_datetime(dtype: pl.DataType) -> None:
    assert Column(pl.Datetime).dtype != dtype


@pytest.mark.parametrize("dtype", [pl.Enum, pl.List, pl.Array, pl.Struct])
def test_column_dtype_without_its_parameters(dtype: Any) -> None:
    with pytest.raises(TypeError, match=rf"pl\.{dtype.__name__} needs parameters"):
        Column(dtype)


@pytest.mark.parametrize(
    ("dtype", "levels", "positive"), [(pl.Int64, (0, 1), 0), (pl.Boolean, (False, True), False)]
)
def test_column_positive_class_that_is_falsy(
    dtype: Any, levels: tuple[int, ...], positive: int
) -> None:
    assert Column(dtype, levels=levels, positive_class=positive).positive_class is positive


def test_column_float_code_that_is_not_nan() -> None:
    assert Column(pl.Float64, missing_codes=(-9.0,)).missing_codes == (-9.0,)


@pytest.mark.parametrize("name", ["levels", "missing_codes"])
def test_column_text_for_an_integer_type(name: str) -> None:
    kwargs: dict[str, Any] = {name: ("0", "1")}
    with pytest.raises(ValueError, match=r"are not values of Int64"):
        Column(pl.Int64, **kwargs)


def test_column_code_out_of_the_range_of_the_type() -> None:
    with pytest.raises(ValueError, match=r"missing codes \(1000,\) are not values of Int8"):
        Column(pl.Int8, missing_codes=(1000,))


@pytest.mark.parametrize(
    "roles", [("sensitive", "sensitive"), ("identifier", ColumnRole.IDENTIFIER)]
)
def test_column_role_written_twice(roles: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match=r"A role is written twice"):
        Column(pl.Int64, roles=roles)


@pytest.mark.parametrize("name", ["levels", "missing_codes"])
def test_column_null_listed(name: str) -> None:
    kwargs: dict[str, Any] = {name: (0, None)}
    with pytest.raises(ValueError, match=rf"None cannot be in {name}"):
        Column(pl.Int64, **kwargs)


def test_column_repeated_code() -> None:
    with pytest.raises(ValueError, match=r"A code of a missing value is repeated: \(-9, -9\)"):
        Column(pl.Int64, "numerical", missing_codes=(-9, -9))


@pytest.mark.parametrize("codes", [(1,), (-9, 0)])
def test_column_code_that_is_a_level(codes: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"A code of a missing value cannot be a level"):
        Column(pl.Int64, "categorical", levels=(0, 1), missing_codes=codes)


def test_column_code_that_is_the_positive_class() -> None:
    with pytest.raises(ValueError, match=r"cannot be a level: \(1,\)"):
        Column(pl.Int64, "categorical", levels=(0, 1), positive_class=1, missing_codes=(1,))


def test_column_code_that_is_a_category_of_an_enum_shows_no_category() -> None:
    with pytest.raises(ValueError, match=r"cannot be a level: 1 of them$"):
        Column(pl.Enum(["a", "b"]), "categorical", missing_codes=("b",))


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"levels": (["a"], ["b"])}, "levels"),
        ({"missing_codes": (["a"],)}, "missing_codes"),
        ({"positive_class": ["a"]}, "positive_class"),
    ],
)
def test_column_value_not_hashable(kwargs: dict[str, Any], name: str) -> None:
    with pytest.raises(TypeError, match=rf"{name} must be hashable, not list"):
        Column(pl.List(pl.String), **kwargs)


@pytest.mark.parametrize("positive_class", [True, False])
def test_column_bool_positive_class_of_a_column_that_is_not_boolean(positive_class: bool) -> None:
    with pytest.raises(ValueError, match=r"positive class cannot be a bool in a column of Int64"):
        Column(pl.Int64, "categorical", levels=(0, 1), positive_class=positive_class)


def test_column_check_hashable() -> None:
    Column(pl.Int64, "categorical", levels=(0, 1), missing_codes=(-9,))._check_hashable()


def test_column_check_positive_class() -> None:
    Column(pl.Int64, "categorical", levels=(0, 1), positive_class=1)._check_positive_class()


def test_column_check_nan_and_bool() -> None:
    column = Column(pl.Int64, "categorical", levels=(0, 1), missing_codes=(-9,))
    assert column._check_nan_and_bool() is None


def test_column_check_nan_and_bool_nan() -> None:
    column = Column(pl.Float64)
    object.__setattr__(column, "levels", (0.0, float("nan")))
    with pytest.raises(ValueError, match=r"NaN cannot be in levels"):
        column._check_nan_and_bool()


def test_column_check_nan_and_bool_bool() -> None:
    column = Column(pl.Int64)
    object.__setattr__(column, "missing_codes", (True,))
    with pytest.raises(ValueError, match=r"missing_codes cannot have a bool"):
        column._check_nan_and_bool()


def test_column_check_codes() -> None:
    Column(pl.Int64, "categorical", levels=(0, 1), missing_codes=(-9,))._check_codes()


#################################
#     Tests for DatasetInfo     #
#################################


def test_column_description() -> None:
    assert Column(pl.Int64, "numerical", description="Age.").description == "Age."


def test_column_description_default() -> None:
    assert Column(pl.Int64, "numerical").description is None


@pytest.mark.parametrize("description", ["", " ", "\t\n"])
def test_column_blank_description(description: str) -> None:
    with pytest.raises(ValueError, match=r"description must not be empty"):
        Column(pl.Int64, "numerical", description=description)


@pytest.mark.parametrize("description", [1, b"Age.", ("Age.",)])
def test_column_description_not_a_str(description: Any) -> None:
    with pytest.raises(TypeError, match=r"description must be an instance of str"):
        Column(pl.Int64, "numerical", description=description)


def test_column_description_is_part_of_the_equality() -> None:
    assert Column(pl.Int64, "numerical", description="Age.") != Column(pl.Int64, "numerical")


def make_info(**kwargs: Any) -> DatasetInfo:
    defaults: dict[str, Any] = {
        "license": "CC0 1.0",
        "name": "toy",
        "columns": {"y": Column(pl.Int64, "numerical")},
    }
    return DatasetInfo(**(defaults | kwargs))


def test_dataset_info_default() -> None:
    assert make_info() == DatasetInfo(
        license="CC0 1.0",
        name="toy",
        columns={"y": Column(pl.Int64, "numerical")},
        targets=(),
        num_rows=None,
        source=None,
        version=1,
    )


@pytest.mark.parametrize("name", ["license", "name", "columns"])
def test_dataset_info_required_argument(name: str) -> None:
    kwargs: dict[str, Any] = {"license": "CC0 1.0", "name": "toy", "columns": {}}
    del kwargs[name]
    with pytest.raises(TypeError, match=rf"missing 1 required keyword-only argument: '{name}'"):
        DatasetInfo(**kwargs)


def test_dataset_info_empty_columns() -> None:
    with pytest.raises(ValueError, match=r"columns must not be empty"):
        make_info(columns={})


@pytest.mark.parametrize("columns", [("x",), [("x", Column(pl.Int64))], None])
def test_dataset_info_columns_not_a_mapping(columns: Any) -> None:
    with pytest.raises(TypeError, match=r"columns must be an instance of"):
        make_info(columns=columns)


@pytest.mark.parametrize("column", [pl.Int64, pl.Int64(), "Int64", None])
def test_dataset_info_column_not_a_column(column: Any) -> None:
    with pytest.raises(TypeError, match=r"column 'a' must be an instance of"):
        make_info(columns={"a": column})


@pytest.mark.parametrize("name", [None, 1])
def test_dataset_info_name_not_a_string(name: Any) -> None:
    with pytest.raises(TypeError, match=r"name must be an instance of"):
        make_info(name=name)


def test_dataset_info_copies_the_columns() -> None:
    columns = {"x": Column(pl.Int64, "numerical")}
    info = make_info(columns=columns)
    columns["y"] = Column(pl.Int64, "numerical")
    assert list(info.columns) == ["x"]


def test_dataset_info_columns_read_only() -> None:
    info = make_info(columns={"x": Column(pl.Int64, "numerical")})
    with pytest.raises(TypeError, match=r"does not support item assignment"):
        info.columns["x"] = Column(pl.Int64, "numerical")  # ty: ignore[invalid-assignment]


def test_dataset_info_frozen() -> None:
    info = make_info()
    with pytest.raises(FrozenInstanceError, match=r"cannot assign"):
        info.license = "MIT"  # ty: ignore[invalid-assignment]


def test_dataset_info_pickle() -> None:
    info = make_info()
    assert pickle.loads(pickle.dumps(info)) == info  # noqa: S301


@pytest.mark.parametrize("targets", ["y", ["y"]])
def test_dataset_info_targets_not_a_tuple(targets: Any) -> None:
    with pytest.raises(TypeError, match=r"targets"):
        make_info(targets=targets)


@pytest.mark.parametrize("target", [1, None, ["y"], {"y": 1}])
def test_dataset_info_target_name_not_a_string(target: Any) -> None:
    with pytest.raises(TypeError, match=r"target name must be an instance of str"):
        make_info(targets=(target,))


def test_dataset_info_repeated_target() -> None:
    with pytest.raises(ValueError, match=r"repeated names"):
        make_info(targets=("y", "y"))


def test_dataset_info_target_not_declared() -> None:
    with pytest.raises(ValueError, match=r"target"):
        make_info(targets=("y",), columns={"x": Column(pl.Int64, "numerical")})


def test_dataset_info_positive_class_with_three_levels() -> None:
    column = Column(pl.Int64, "categorical", levels=(0, 1, 2), positive_class=1)
    with pytest.raises(ValueError, match=r"number of levels of 'y'"):
        make_info(targets=("y",), columns={"y": column})


@pytest.mark.parametrize("license_info", ["", " ", " \t\n"])
def test_dataset_info_blank_license(license_info: str) -> None:
    with pytest.raises(ValueError, match=r"license must not be empty"):
        make_info(license=license_info)


@pytest.mark.parametrize("license_info", [None, 1, ["CC0"]])
def test_dataset_info_license_not_a_str(license_info: Any) -> None:
    with pytest.raises(TypeError, match=r"license must be an instance of str"):
        make_info(license=license_info)


@pytest.mark.parametrize("num_rows", [0, -1])
def test_dataset_info_num_rows_too_small(num_rows: int) -> None:
    with pytest.raises(ValueError, match=r"num_rows"):
        make_info(num_rows=num_rows)


@pytest.mark.parametrize("version", [0, -1])
def test_dataset_info_version_too_small(version: int) -> None:
    with pytest.raises(ValueError, match=r"version"):
        make_info(version=version)


def test_dataset_info_smallest_num_rows_and_version() -> None:
    info = make_info(num_rows=1, version=1)
    assert info.num_rows == 1
    assert info.version == 1


def test_dataset_info_schema() -> None:
    info = make_info(columns={"b": Column(pl.Int64, "numerical"), "a": Column(pl.String, "mixed")})
    assert list(info.schema.items()) == [("a", pl.String), ("b", pl.Int64)]


def test_dataset_info_sorts_the_columns() -> None:
    info = make_info(
        columns={
            "b": Column(pl.Int64, "numerical"),
            "C": Column(pl.Int64, "numerical"),
            "a": Column(pl.Int64, "numerical"),
        }
    )
    assert list(info.columns) == ["C", "a", "b"]


def test_dataset_info_hash() -> None:
    info = make_info(targets=("y",))
    other = make_info(targets=("y",))
    assert hash(info) == hash(other)


#######################################
#     Tests for DatasetInfo.tasks     #
#######################################


def test_dataset_info_tasks() -> None:
    columns = {
        "a": Column(pl.Int64, type="numerical"),
        "b": Column(pl.Enum(["x", "y"]), "categorical", positive_class="y"),
    }
    info = make_info(targets=("b", "a"), columns=columns)
    assert list(info.tasks.items()) == [("b", "binary_classification"), ("a", "regression")]


def test_dataset_info_tasks_multiclass_enum() -> None:
    columns = {"y": Column(pl.Enum(["a", "b", "c"]), "categorical")}
    info = make_info(targets=("y",), columns=columns)
    assert info.tasks == {"y": "multiclass_classification"}


@pytest.mark.parametrize(
    "column",
    [
        Column(pl.Int64, "mixed", levels=(0, 1)),
        Column(pl.Int64, "categorical"),
        Column(pl.Enum(["a"]), "categorical"),
    ],
)
def test_dataset_info_target_without_task(column: Column) -> None:
    with pytest.raises(ValueError, match=r"target 'y' has no task"):
        make_info(targets=("y",), columns={"y": column})


@pytest.mark.parametrize("roles", [("identifier",), ("date",), ("text",)])
def test_dataset_info_column_without_type_allowed(roles: tuple[str, ...]) -> None:
    info = make_info(columns={"a": Column(pl.Int64, roles=roles)})
    assert info.columns["a"].type is None


@pytest.mark.parametrize("roles", [(), ("sensitive",), ("leakage",), ("redundant",)])
def test_dataset_info_column_without_type_refused(roles: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match=r"columns \('a',\) have no type"):
        make_info(columns={"a": Column(pl.Int64, roles=roles)})


def test_dataset_info_names_every_column_without_type() -> None:
    columns = {"b": Column(pl.Int64), "a": Column(pl.Int64)}
    with pytest.raises(ValueError, match=r"columns \('a', 'b'\) have no type"):
        make_info(columns=columns)


def test_dataset_info_tasks_not_a_target() -> None:
    info = make_info(columns={"a": Column(pl.Int64, type="numerical")})
    assert info.tasks == {}


def test_dataset_info_is_keyword_only() -> None:
    with pytest.raises(TypeError, match=r"positional argument"):
        DatasetInfo("CC0 1.0")  # ty: ignore[missing-argument, too-many-positional-arguments]


def test_dataset_info_ordinal_target_with_one_level() -> None:
    column = Column(pl.Enum(["a"]), "ordinal")
    info = make_info(targets=("y",), columns={"y": column})
    assert info.targets == ("y",)


###############################################
#     Tests for DatasetInfo.feature_names     #
###############################################


INFO = DatasetInfo(
    license="CC0 1.0",
    name="toy",
    targets=("y",),
    columns={
        "id": Column(pl.Int64, roles=("identifier",)),
        "a": Column(pl.Int64, type="numerical", roles=("leakage",)),
        "b": Column(pl.Int64, type="categorical", levels=(0, 1)),
        "copy": Column(pl.Int64, type="categorical", roles=("redundant",)),
        "y": Column(pl.Int64, type="numerical"),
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
        ({"exclude_roles": ("redundant",)}, ("b",)),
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
    assert make_info(name=name).name == name


@pytest.mark.parametrize(
    "name", ["", ".", "..", "../escape", "a/b", "/abs", "a\\b", "A", "_a", "a-b", "a b", "a\n"]
)
def test_dataset_info_name_invalid(name: str) -> None:
    with pytest.raises(ValueError, match=r"Invalid dataset name"):
        make_info(name=name)


##########################################
#     Tests for Column._check_values     #
##########################################


@pytest.mark.parametrize(
    ("dtype", "values"), [(pl.Int64, (1, 2)), (pl.Int64, ()), (pl.String, ("a",))]
)
def test_column_check_values(dtype: Any, values: tuple[Any, ...]) -> None:
    column = Column(dtype)
    column._check_values(values, name="levels")
    assert column.levels is None


def test_column_check_values_invalid() -> None:
    with pytest.raises(ValueError, match=r"The codes \('a',\) are not values of Int64"):
        Column(pl.Int64)._check_values(("a",), name="codes")


def test_dataset_info_feature_names_redundant_and_leakage() -> None:
    info = make_info(columns={"a": Column(pl.Int64, "numerical", roles=("leakage", "redundant"))})
    assert info.feature_names(include_leakage=True) == ()


@pytest.mark.parametrize("value", ["no", 1, 0, None])
def test_dataset_info_feature_names_include_leakage_not_a_bool(value: Any) -> None:
    info = make_info()
    with pytest.raises(TypeError, match=r"include_leakage must be an instance of bool"):
        info.feature_names(include_leakage=value)


@pytest.mark.parametrize("column_type", ["categorical", "ordinal"])
def test_dataset_info_column_without_levels(column_type: str) -> None:
    with pytest.raises(ValueError, match=r"columns \('x',\) have no levels"):
        make_info(columns={"x": Column(pl.Int64, column_type)})


def test_dataset_info_names_every_column_without_levels() -> None:
    columns = {"b": Column(pl.String, "categorical"), "a": Column(pl.Int64, "ordinal")}
    with pytest.raises(ValueError, match=r"columns \('a', 'b'\) have no levels"):
        make_info(columns=columns)


def test_dataset_info_ordinal_target_without_levels() -> None:
    with pytest.raises(ValueError, match=r"columns \('y',\) have no levels"):
        make_info(columns={"y": Column(pl.Int64, "ordinal")}, targets=("y",))


@pytest.mark.parametrize(
    "column",
    [
        Column(pl.Int64, "categorical", roles=("redundant",)),
        Column(pl.Int64, "ordinal", roles=("redundant",)),
        Column(pl.Enum(["a"]), "categorical"),
        Column(pl.Int64, "mixed"),
        Column(pl.Int64, "numerical"),
    ],
)
def test_dataset_info_column_without_levels_allowed(column: Column) -> None:
    assert make_info(columns={"x": column}).columns["x"] == column


@pytest.mark.parametrize(
    "column",
    [
        Column(pl.Int64, "categorical", levels=(0, 1)),
        Column(pl.Enum(["a", "b"]), "categorical"),
        Column(pl.Boolean, "categorical", levels=(False, True)),
    ],
)
def test_dataset_info_binary_target_without_positive_class(column: Column) -> None:
    with pytest.raises(ValueError, match=r"binary target 'y' has no positive class"):
        make_info(columns={"y": column}, targets=("y",))


def test_dataset_info_multiclass_target_without_positive_class() -> None:
    column = Column(pl.Int64, "categorical", levels=(0, 1, 2))
    info = make_info(columns={"y": column}, targets=("y",))
    assert info.tasks == {"y": "multiclass_classification"}


############################################################
#     Tests for DatasetInfo._check_columns_and_targets     #
############################################################


def test_dataset_info_check_columns_and_targets() -> None:
    assert INFO._check_columns_and_targets() is None


def test_dataset_info_check_columns_and_targets_column_without_type() -> None:
    info = make_info()
    object.__setattr__(info, "columns", {"a": Column(pl.Int64)})
    with pytest.raises(ValueError, match=r"columns \('a',\) have no type"):
        info._check_columns_and_targets()


def test_dataset_info_check_columns_and_targets_target_without_task() -> None:
    info = make_info()
    object.__setattr__(info, "targets", ("y",))
    object.__setattr__(info, "columns", {"y": Column(pl.Int64, "mixed")})
    with pytest.raises(ValueError, match=r"target 'y' has no task"):
        info._check_columns_and_targets()


def test_dataset_info_check_columns_and_targets_positive_class_with_three_levels() -> None:
    info = make_info()
    object.__setattr__(info, "targets", ("y",))
    column = Column(pl.Int64, "categorical", levels=(0, 1, 2), positive_class=1)
    object.__setattr__(info, "columns", {"y": column})
    with pytest.raises(ValueError, match=r"number of levels of 'y'"):
        info._check_columns_and_targets()


def test_dataset_info_check_columns_and_targets_unknown_target() -> None:
    info = make_info()
    object.__setattr__(info, "targets", ("z",))
    with pytest.raises(ValueError, match=r"target"):
        info._check_columns_and_targets()


@pytest.mark.parametrize("role", ["identifier", "date", "text", "redundant", "leakage"])
def test_dataset_info_target_with_a_refused_role(role: str) -> None:
    column = Column(pl.Int64, "numerical", roles=(role,))
    with pytest.raises(ValueError, match=r"role of the target 'y' must be"):
        make_info(targets=("y",), columns={"y": column})


def test_dataset_info_sensitive_target() -> None:
    column = Column(pl.Int64, "numerical", roles=("sensitive",))
    assert make_info(targets=("y",), columns={"y": column}).targets == ("y",)


@pytest.mark.parametrize("name", [1, None])
def test_dataset_info_column_name_not_a_string(name: Any) -> None:
    columns = {name: Column(pl.Int64, "numerical")}
    with pytest.raises(TypeError, match=r"column name must be an instance of str"):
        make_info(columns=columns)


@pytest.mark.parametrize("source", [3, b"https://example.com"])
def test_dataset_info_source_not_a_string(source: Any) -> None:
    with pytest.raises(TypeError, match=r"source must be an instance of"):
        make_info(source=source)


@pytest.mark.parametrize("name", ["version", "num_rows"])
@pytest.mark.parametrize("value", [1.5, 2.0, "2", True])
def test_dataset_info_number_not_an_int(name: str, value: Any) -> None:
    with pytest.raises(TypeError, match=rf"{name} must be an int"):
        make_info(**{name: value})


###################################################
#     Tests for Column._check_roles_and_nulls     #
###################################################


def test_column_check_roles_and_nulls() -> None:
    column = Column(pl.Int64, "numerical", roles=("sensitive",), levels=(0, 1))
    assert column._check_roles_and_nulls() is None


def test_column_check_roles_and_nulls_repeated_role() -> None:
    column = Column(pl.Int64)
    object.__setattr__(column, "roles", (ColumnRole.DATE, ColumnRole.DATE))
    with pytest.raises(ValueError, match=r"A role is written twice"):
        column._check_roles_and_nulls()


def test_column_check_roles_and_nulls_null_code() -> None:
    column = Column(pl.Int64)
    object.__setattr__(column, "missing_codes", (None,))
    with pytest.raises(ValueError, match=r"None cannot be in missing_codes"):
        column._check_roles_and_nulls()


###############################################
#     Tests for Column._check_description     #
###############################################


@pytest.mark.parametrize("description", [None, "Age."])
def test_column_check_description(description: str | None) -> None:
    column = Column(pl.Int64, "numerical", description=description)
    assert column._check_description() is None


def test_column_check_description_blank() -> None:
    column = Column(pl.Int64, "numerical")
    object.__setattr__(column, "description", " ")
    with pytest.raises(ValueError, match=r"description must not be empty"):
        column._check_description()


def test_column_check_description_not_a_str() -> None:
    column = Column(pl.Int64, "numerical")
    object.__setattr__(column, "description", 1)
    with pytest.raises(TypeError, match=r"description must be an instance of str"):
        column._check_description()
