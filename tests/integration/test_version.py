from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import xaidata

#################################
#     Tests for __version__     #
#################################


def test_version_from_the_source_tree_without_metadata(tmp_path: Path) -> None:
    # -S leaves out site-packages, so the metadata of the installed package is not found. The package
    # is copied, because the directory of an installed package also holds its metadata.
    shutil.copytree(Path(xaidata.__file__).parent, tmp_path / "xaidata")
    result = subprocess.run(
        [sys.executable, "-S", "-c", "import xaidata; print(xaidata.__version__)"],
        env=os.environ | {"PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "0.0.0+unknown"
