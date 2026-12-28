from __future__ import annotations

import pickle
from dataclasses import FrozenInstanceError
from typing import Any

import polars as pl
import pytest

from xaidata.core import Column, ColumnRole, ColumnType, DatasetInfo, TaskType
from xaidata.core.info import find_feature_names, find_levels, find_task, find_tasks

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


def test_column_converts_the_levels() -> None:
    assert Column(levels=[0, 1]).levels == (0, 1)  # ty: ignore[invalid-argument-type]


def test_column_converts_the_codes() -> None:
    codes: Any = [-9]
    assert Column(missing_codes=codes).missing_codes == (-9,)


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


def test_dataset_info_schema() -> None:
    info = DatasetInfo(license="CC0 1.0", columns={"b": Column(pl.Int64), "a": Column(pl.String)})
    assert list(info.schema.items()) == [("b", pl.Int64), ("a", pl.String)]


def test_dataset_info_schema_without_dtype() -> None:
    info = DatasetInfo(license="CC0 1.0", columns={"a": Column()})
    assert info.schema == {}


#################################
#     Tests for find_levels     #
#################################


def test_find_levels_declared() -> None:
    assert find_levels(Column(levels=("b", "a")), pl.Enum(["a", "b"])) == ("b", "a")


def test_find_levels_enum() -> None:
    assert find_levels(Column(), pl.Enum(["a", "b"])) == ("a", "b")


@pytest.mark.parametrize("dtype", [pl.Int64(), pl.Enum, None])
def test_find_levels_unknown(dtype: object) -> None:
    assert find_levels(Column(), dtype) is None


###############################
#     Tests for find_task     #
###############################


@pytest.mark.parametrize(
    ("column_type", "levels", "expected"),
    [
        (ColumnType.NUMERICAL, None, TaskType.REGRESSION),
        (ColumnType.ORDINAL, None, TaskType.ORDINAL_REGRESSION),
        (ColumnType.CATEGORICAL, (0, 1), TaskType.BINARY_CLASSIFICATION),
        (ColumnType.CATEGORICAL, (0, 1, 2), TaskType.MULTICLASS_CLASSIFICATION),
        (ColumnType.CATEGORICAL, (0,), None),
        (ColumnType.CATEGORICAL, None, None),
        (ColumnType.UNKNOWN, (0, 1), None),
        (ColumnType.MIXED, (0, 1), None),
    ],
)
def test_find_task(
    column_type: ColumnType, levels: tuple[int, ...] | None, expected: TaskType | None
) -> None:
    assert find_task(column_type, levels) == expected


########################################
#     Tests for find_feature_names     #
########################################


COLUMNS = {
    "id": Column(roles=("identifier",)),
    "a": Column(type="numerical", roles=("leakage",)),
    "b": Column(type="categorical"),
    "y": Column(type="numerical"),
}


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, ("a", "b")),
        ({"types": ("categorical",)}, ("b",)),
        ({"exclude_roles": ("leakage",)}, ("b",)),
        ({"types": ("numerical",), "exclude_roles": ("leakage",)}, ()),
    ],
)
def test_find_feature_names(kwargs: dict[str, Any], expected: tuple[str, ...]) -> None:
    assert find_feature_names(COLUMNS, ("y",), **kwargs) == expected


def test_find_feature_names_unknown_type() -> None:
    with pytest.raises(ValueError, match=r"'binary' is not a valid ColumnType"):
        find_feature_names(COLUMNS, ("y",), types=("binary",))


def test_find_feature_names_unknown_role() -> None:
    with pytest.raises(ValueError, match=r"'id' is not a valid ColumnRole"):
        find_feature_names(COLUMNS, ("y",), exclude_roles=("id",))


################################
#     Tests for find_tasks     #
################################


def test_find_tasks() -> None:
    columns = {
        "a": Column(type="numerical"),
        "b": Column(type="categorical"),
        "c": Column(type="unknown"),
    }
    tasks = find_tasks(columns, ("c", "b", "a"), {"b": pl.Enum(["x", "y"])})
    assert list(tasks.items()) == [("a", "regression"), ("b", "binary_classification")]


def test_find_tasks_not_a_target() -> None:
    assert find_tasks({"a": Column(type="numerical")}, (), {}) == {}


@pytest.mark.parametrize("name", ["a", "compas", "fico_heloc", "a1_", "2d"])
def test_dataset_info_name(name: str) -> None:
    assert DatasetInfo(license="CC0 1.0", name=name).name == name


@pytest.mark.parametrize(
    "name", ["", ".", "..", "../escape", "a/b", "/abs", "a\\b", "A", "_a", "a-b", "a b", "a\n"]
)
def test_dataset_info_name_invalid(name: str) -> None:
    with pytest.raises(ValueError, match=r"Invalid dataset name"):
        DatasetInfo(license="CC0 1.0", name=name)
