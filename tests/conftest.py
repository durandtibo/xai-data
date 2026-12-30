from __future__ import annotations

import os
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from coola.registry import Registry
from coola.testing.marks import requires
from coola.utils.imports import is_numpy_available, is_rich_available

from xaidata.core import BaseDataset, RemoteFile
from xaidata.datasets import register_dataset

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from xaidata.core import DatasetInfo

    # Register one dataset per declaration and give their names.
    RegisterInfos = Callable[..., list[str]]

pytest_plugins = ["coola.testing.fixtures"]

numpy_available, numpy_not_available = requires(is_numpy_available(), "numpy")
rich_available, rich_not_available = requires(is_rich_available(), "rich")

# The tests that download the real datasets, which need the network.
downloads_enabled = pytest.mark.skipif(
    not os.environ.get("XAIDATA_TEST_DOWNLOADS"), reason="set XAIDATA_TEST_DOWNLOADS=1 to download"
)


# The developer can have ``XAI_DATA_DIR`` set, and there is no default directory.
@pytest.fixture(autouse=True)
def _isolate_data_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XAI_DATA_DIR", str(tmp_path / "xaidata"))


def _read_nothing(self: BaseDataset, paths: object) -> None:
    r"""Stand for the ``read`` of a dataset whose frame is never
    built."""


@pytest.fixture
def register_infos() -> Iterator[RegisterInfos]:
    r"""Give a function that registers declarations, so a display that
    takes names can show them.

    The registry is empty, and the real one is back after the test.
    """

    def register(*infos: DatasetInfo) -> list[str]:
        for info in infos:
            attributes = {
                "info": info,
                "files": (RemoteFile("data.csv", url="https://example.com", sha256="0" * 64),),
                "read": _read_nothing,
            }
            register_dataset(type("Dataset", (BaseDataset,), attributes), exist_ok=True)
        return [info.name for info in infos]

    with patch("xaidata.datasets.registry._REGISTRY", Registry()):
        yield register
