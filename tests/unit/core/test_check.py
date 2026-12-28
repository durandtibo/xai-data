from __future__ import annotations

import polars as pl
import pytest

from xaidata.core import Column, DatasetInfo
from xaidata.core.check import _check_schema, check_frame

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
