r"""Test the real download of every dataset, so that a new one is
covered.

It needs the network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.conftest import downloads_enabled
from xaidata.datasets import fetch_dataset, list_datasets

if TYPE_CHECKING:
    from pathlib import Path

###################################
#     Tests for fetch_dataset     #
###################################


@downloads_enabled
@pytest.mark.parametrize("name", list_datasets())
def test_fetch_dataset_download(tmp_path: Path, name: str) -> None:
    assert fetch_dataset(name, data_dir=tmp_path).frame.height > 0
