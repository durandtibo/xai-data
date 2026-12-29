from __future__ import annotations

import sys

import polars as pl
import pytest

from xaidata.core import Column, DatasetInfo, RawData

#############################
#     Tests for RawData     #
#############################


# ``xaidata`` does not depend on ``numpy``, which is made impossible to import.
@pytest.fixture
def _without_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "numpy", None)


def make_raw(last: float) -> RawData:
    frame = pl.DataFrame({"x": [last, float("nan"), None]})
    info = DatasetInfo(
        license="CC0 1.0", name="toy", columns={"x": Column(pl.Float64, "numerical")}
    )
    return RawData(frame, info)


@pytest.mark.usefixtures("_without_numpy")
def test_raw_data_equal_without_numpy() -> None:
    assert make_raw(1.0) == make_raw(1.0)


@pytest.mark.usefixtures("_without_numpy")
def test_raw_data_not_equal_without_numpy() -> None:
    assert make_raw(1.0) != make_raw(2.0)
