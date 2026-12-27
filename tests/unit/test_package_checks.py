from __future__ import annotations

from unittest.mock import patch

import pytest

from tests.package.checks import check_version, main

###################################
#     Tests for check_version     #
###################################


def test_check_version() -> None:
    check_version()


def test_check_version_unknown() -> None:
    with (
        patch("xaidata.__version__", "0.0.0+unknown"),
        pytest.raises(RuntimeError, match=r"version of the installed package is unknown"),
    ):
        check_version()


##########################
#     Tests for main     #
##########################


def test_main() -> None:
    with patch("tests.package.checks.check_version") as check:
        main()
    check.assert_called_once_with()
