from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from tests.conftest import dotenv_available, sklearn_available

ROOT = Path(__file__).parents[2]

###############################
#     Tests for checks.py     #
###############################

# A new interpreter, so that no optional library is already imported.


def test_package_checks() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "tests.package.checks"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@dotenv_available
@sklearn_available
def test_package_checks_all_extras() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "tests.package.checks", "--extra", "all"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
