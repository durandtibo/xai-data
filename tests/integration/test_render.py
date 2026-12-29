from __future__ import annotations

import logging
import os
import sys
from typing import TYPE_CHECKING

import pytest
from rich.text import Text

from xaidata.utils.render import RichColorFormatter, log_renderable

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.skipif(sys.platform == "win32", reason="requires a pseudo terminal")
def test_color_in_terminal_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    path = tmp_path / "log.txt"
    leader, follower = os.openpty()
    with os.fdopen(follower, "w", encoding="utf-8") as stream:
        terminal = logging.StreamHandler(stream)
        terminal.setFormatter(RichColorFormatter(stream=stream))
        file = logging.FileHandler(path, encoding="utf-8")
        logger = logging.getLogger("test_color_in_terminal_only")
        logger.setLevel(logging.INFO)
        logger.addHandler(terminal)
        logger.addHandler(file)
        log_renderable(logger, Text("x", style="red"))
        logger.removeHandler(terminal)
        logger.removeHandler(file)
        file.close()
        output = os.read(leader, 1024)
    os.close(leader)
    assert b"\x1b[31mx" in output
    assert path.read_text(encoding="utf-8") == "\nx\n"
