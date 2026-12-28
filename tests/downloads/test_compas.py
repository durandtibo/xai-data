r"""Test the real download of COMPAS.

It needs the network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from tests.conftest import downloads_enabled
from xaidata.datasets import fetch_dataset

if TYPE_CHECKING:
    from pathlib import Path

###################################
#     Tests for fetch_dataset     #
###################################


@downloads_enabled
def test_fetch_compas_frame(tmp_path: Path) -> None:
    frame = fetch_dataset("compas", data_dir=tmp_path).frame
    assert frame.shape == (7214, 53)
    assert frame["two_year_recid"].sum() == 3251
    assert frame.schema["dob"] == pl.Date
    assert frame.schema["c_jail_in"] == pl.Datetime("us")
