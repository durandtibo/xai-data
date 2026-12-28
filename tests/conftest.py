from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest
from coola.testing.marks import requires
from coola.utils.imports import is_numpy_available, module_available

if TYPE_CHECKING:
    from pathlib import Path

pytest_plugins = ["coola.testing.fixtures"]

numpy_available, numpy_not_available = requires(is_numpy_available(), "numpy")
dotenv_available, dotenv_not_available = requires(module_available("dotenv"), "python-dotenv")
sklearn_available, sklearn_not_available = requires(module_available("sklearn"), "scikit-learn")

# The tests that download the real datasets, which need the network.
downloads_enabled = pytest.mark.skipif(
    not os.environ.get("XAIDATA_TEST_DOWNLOADS"), reason="set XAIDATA_TEST_DOWNLOADS=1 to download"
)


# The tests run from the repository, where the developer can have a ``.env`` file.
@pytest.fixture(autouse=True)
def _isolate_data_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XAI_DATA_DIR", str(tmp_path / "xaidata"))
