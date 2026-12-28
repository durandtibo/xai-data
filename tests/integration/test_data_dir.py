r"""Test the data directory of a ``.env`` file without patching."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests.conftest import dotenv_available
from xaidata.datasets import get_data_dir

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

##################################
#     Tests for get_data_dir     #
##################################


@dotenv_available
def test_get_data_dir_env_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("XAI_DATA_DIR", raising=False)
    tmp_path.joinpath(".env").write_text('export XAI_DATA_DIR="data dir" # comment\n')
    assert get_data_dir() == tmp_path / "data dir"
