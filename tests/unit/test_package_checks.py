from __future__ import annotations

import logging
import runpy
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

import pytest

import xaidata
from tests.package import checks
from tests.package.checks import (
    check_distribution_files,
    check_extras_installed,
    check_import_all_modules,
    check_install_location,
    check_lazy_imports,
    check_version,
    get_required_extras,
    is_editable_install,
    main,
    parse_args,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

MODULE = "tests.package.checks"


# The package has no extra, so the tests declare one.
@pytest.fixture(autouse=True)
def _extras() -> Iterator[None]:
    with patch.dict(f"{MODULE}.EXTRAS", {"dotenv": ("python-dotenv", "dotenv")}):
        yield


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


#########################################
#     Tests for is_editable_install     #
#########################################


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"dir_info": {"editable": true}}', True),
        ('{"dir_info": {"editable": false}}', False),
        ('{"url": "file:///tmp/xaidata.whl"}', False),
        (None, False),
    ],
)
def test_is_editable_install(text: str | None, expected: bool) -> None:
    distribution = Mock(read_text=Mock(return_value=text))
    with patch("importlib.metadata.distribution", return_value=distribution):
        assert is_editable_install() is expected


############################################
#     Tests for check_install_location     #
############################################


def test_check_install_location_installed(tmp_path: Path) -> None:
    with (
        patch(f"{MODULE}.is_editable_install", return_value=False),
        patch("xaidata.__file__", str(tmp_path / "xaidata" / "__init__.py")),
    ):
        check_install_location()


def test_check_install_location_source_tree() -> None:
    source = Path(__file__).parents[2] / "src" / "xaidata" / "__init__.py"
    with (
        patch(f"{MODULE}.is_editable_install", return_value=False),
        patch("xaidata.__file__", str(source)),
        pytest.raises(RuntimeError, match=r"imported from the source tree"),
    ):
        check_install_location()


def test_check_install_location_editable() -> None:
    source = Path(__file__).parents[2] / "src" / "xaidata" / "__init__.py"
    with (
        patch(f"{MODULE}.is_editable_install", return_value=True),
        patch("xaidata.__file__", str(source)),
    ):
        check_install_location()


##############################################
#     Tests for check_distribution_files     #
##############################################


def test_check_distribution_files() -> None:
    with patch("importlib.metadata.files", return_value=[Path("xaidata/licenses/LICENSE")]):
        check_distribution_files()


def test_check_distribution_files_missing_typing_marker(tmp_path: Path) -> None:
    with (
        patch("xaidata.__file__", str(tmp_path / "__init__.py")),
        pytest.raises(RuntimeError, match=r"py.typed is missing"),
    ):
        check_distribution_files()


@pytest.mark.parametrize("files", [None, [], [Path("xaidata/__init__.py")]])
def test_check_distribution_files_missing_license(files: list[Path] | None) -> None:
    with (
        patch("importlib.metadata.files", return_value=files),
        pytest.raises(RuntimeError, match=r"LICENSE is missing"),
    ):
        check_distribution_files()


##############################################
#     Tests for check_import_all_modules     #
##############################################


def test_check_import_all_modules() -> None:
    with patch("importlib.import_module") as import_module:
        check_import_all_modules()
    import_module.assert_any_call(f"{xaidata.__name__}.datasets.compas")


def test_check_import_all_modules_failure() -> None:
    with (
        patch("importlib.import_module", side_effect=ImportError("broken module")),
        pytest.raises(ImportError, match=r"broken module"),
    ):
        check_import_all_modules()


########################################
#     Tests for check_lazy_imports     #
########################################


def test_check_lazy_imports() -> None:
    with (
        patch(f"{MODULE}.check_import_all_modules"),
        patch.dict("sys.modules", clear=True),
    ):
        check_lazy_imports()


def test_check_lazy_imports_eager_import() -> None:
    with (
        patch(f"{MODULE}.check_import_all_modules"),
        patch.dict("sys.modules", {"dotenv": Mock()}),
        pytest.raises(RuntimeError, match=r"imported by the package at import time"),
    ):
        check_lazy_imports()


############################################
#     Tests for check_extras_installed     #
############################################


def test_check_extras_installed() -> None:
    with patch("importlib.metadata.version") as version:
        check_extras_installed({"dotenv"})
    version.assert_called_once_with("python-dotenv")


def test_check_extras_installed_empty() -> None:
    with patch("importlib.metadata.version") as version:
        check_extras_installed(set())
    version.assert_not_called()


def test_check_extras_installed_missing() -> None:
    with (
        patch("importlib.metadata.version", side_effect=PackageNotFoundError("python-dotenv")),
        pytest.raises(PackageNotFoundError, match=r"python-dotenv"),
    ):
        check_extras_installed({"dotenv"})


#########################################
#     Tests for get_required_extras     #
#########################################


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([], set()),
        ([""], set()),
        (["dotenv"], {"dotenv"}),
        (["all"], {"dotenv"}),
        (["dotenv, dotenv"], {"dotenv"}),
        (["unknown"], set()),
    ],
)
def test_get_required_extras(values: list[str], expected: set[str]) -> None:
    assert get_required_extras(values) == expected


################################
#     Tests for parse_args     #
################################


def test_parse_args_default() -> None:
    assert parse_args([]).extra == []


def test_parse_args_repeated_extra() -> None:
    assert parse_args(["--extra", "dotenv", "--extra", "all"]).extra == ["dotenv", "all"]


##########################
#     Tests for main     #
##########################


def test_main() -> None:
    with (
        patch(f"{MODULE}.check_install_location") as location,
        patch(f"{MODULE}.check_version") as version,
        patch(f"{MODULE}.check_distribution_files") as files,
        patch(f"{MODULE}.check_extras_installed") as extras,
        patch(f"{MODULE}.check_lazy_imports") as lazy,
    ):
        main(["--extra", "dotenv"])
    location.assert_called_once_with()
    version.assert_called_once_with()
    files.assert_called_once_with()
    extras.assert_called_once_with({"dotenv"})
    lazy.assert_called_once_with()


def test_script_runs_the_checks(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    with patch("sys.argv", ["checks.py"]):
        runpy.run_path(checks.__file__, run_name="__main__")
    assert caplog.messages[-1] == f"xaidata {xaidata.__version__} works"
