from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import xaidata

#################################
#     Tests for __version__     #
#################################


def test_version_from_the_source_tree_without_metadata() -> None:
    # -S leaves out site-packages, so the metadata of the installed package is not found.
    source = Path(xaidata.__file__).parents[1]
    result = subprocess.run(
        [sys.executable, "-S", "-c", "import xaidata; print(xaidata.__version__)"],
        env=os.environ | {"PYTHONPATH": str(source)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "0.0.0+unknown"
