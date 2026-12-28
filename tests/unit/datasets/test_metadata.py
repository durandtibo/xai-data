from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from xaidata.datasets import ColumnRole, ColumnType, Metadata, TaskType
from xaidata.datasets.metadata import find_levels, find_task

##############################
#     Tests for Metadata     #
##############################


def test_metadata_default() -> None:
    assert Metadata() == Metadata(column_types={}, column_roles={}, levels={}, positive_classes={})


def test_metadata_converts_the_types() -> None:
    assert Metadata(column_types={"x": "ordinal"}).column_types["x"] is ColumnType.ORDINAL


def test_metadata_converts_the_roles() -> None:
    metadata = Metadata(column_roles={"x": ["identifier", "text"]})
    assert metadata.column_roles == {"x": (ColumnRole.IDENTIFIER, ColumnRole.TEXT)}


def test_metadata_copies_the_mappings() -> None:
    levels: dict[str, tuple[Any, ...]] = {"y": (0, 1)}
    metadata = Metadata(levels=levels)
    levels["x"] = (1, 2)
    assert metadata.levels == {"y": (0, 1)}


def test_metadata_converts_the_codes() -> None:
    assert Metadata(missing_values={"x": [-9]}).missing_values == {"x": (-9,)}


def test_metadata_unknown_type() -> None:
    with pytest.raises(ValueError, match=r"'binary' is not a valid ColumnType"):
        Metadata(column_types={"x": "binary"})


def test_metadata_unknown_role() -> None:
    with pytest.raises(ValueError, match=r"'id' is not a valid ColumnRole"):
        Metadata(column_roles={"x": ("id",)})


@pytest.mark.parametrize("levels", [(), (1,), (1, 1)])
def test_metadata_incorrect_levels(levels: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"at least two different levels"):
        Metadata(levels={"y": levels})


def test_metadata_column_names() -> None:
    metadata = Metadata(
        column_types={"a": "numerical", "b": "numerical"},
        column_roles={"c": ("date",), "a": ("text",)},
        levels={"d": (0, 1)},
        positive_classes={"e": 1},
        missing_values={"f": (-9,)},
    )
    assert metadata.column_names() == ("a", "b", "c", "d", "e", "f")


#################################
#     Tests for find_levels     #
#################################


def test_find_levels_declared_before_enum() -> None:
    metadata = Metadata(levels={"y": ("b", "a")})
    assert find_levels("y", pl.Enum(["a", "b"]), metadata) == ("b", "a")


def test_find_levels_enum() -> None:
    assert find_levels("y", pl.Enum(["a", "b"]), Metadata()) == ("a", "b")


def test_find_levels_unknown() -> None:
    assert find_levels("y", pl.Int64(), Metadata()) is None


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
