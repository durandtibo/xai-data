from __future__ import annotations

from dataclasses import replace
from io import StringIO
from typing import Any

import polars as pl
import pytest
from rich.console import Console

from xaidata.datasets import Column, ColumnRole, ColumnType, DatasetInfo, RawData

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
        pl.DataFrame({"x": [None, float("nan"), 1.0], "y": [0, 1, 0]}),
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
    assert list(raw.columns.items()) == [("x", Column()), ("y", Column(type="numerical"))]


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
    assert make_typed_raw().feature_names() == ("color", "size", "age", "code", "other")


@pytest.mark.parametrize(
    ("types", "expected"),
    [
        (("categorical",), ("color",)),
        ((ColumnType.ORDINAL, "numerical"), ("size", "age")),
        (("mixed",), ("code",)),
        (("unknown",), ("other",)),
        ((), ()),
    ],
)
def test_raw_data_feature_names_types(types: tuple[str, ...], expected: tuple[str, ...]) -> None:
    assert make_typed_raw().feature_names(types=types) == expected


@pytest.mark.parametrize(
    ("roles", "expected"),
    [
        (("leakage",), ("color", "code", "other")),
        ((ColumnRole.SENSITIVE,), ("size", "code", "other")),
        (("leakage", "sensitive"), ("code", "other")),
        (("identifier",), ("color", "size", "age", "code", "other")),
    ],
)
def test_raw_data_feature_names_exclude_roles(
    roles: tuple[str, ...], expected: tuple[str, ...]
) -> None:
    assert make_typed_raw().feature_names(exclude_roles=roles) == expected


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


def test_raw_data_show_summary_console() -> None:
    stream = StringIO()
    make_typed_raw().show_summary(console=Console(file=stream, width=200))
    assert "1 rows, 9 columns" in stream.getvalue()


def test_raw_data_show_summary_default_console(capsys: pytest.CaptureFixture[str]) -> None:
    make_raw().show_summary()
    assert "license: CC0 1.0" in capsys.readouterr().out
