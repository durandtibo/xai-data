from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from xaidata.utils.dtype import describe_dtype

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
