r"""Test the real download of California Housing.

It needs the network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests.conftest import downloads_enabled
from xaidata.datasets import fetch_california_housing

if TYPE_CHECKING:
    from pathlib import Path

##############################################
#     Tests for fetch_california_housing     #
##############################################


@downloads_enabled
def test_fetch_california_housing_frame(tmp_path: Path) -> None:
    frame = fetch_california_housing(data_dir=tmp_path).frame
    assert frame.shape == (20640, 9)
    assert frame.columns == [
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude",
        "MedHouseVal",
    ]
