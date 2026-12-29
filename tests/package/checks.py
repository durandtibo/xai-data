r"""Check that the installed ``xaidata`` package works.

The script is run by the CI against a package that is *installed* (built
from the source distribution or the wheel, or downloaded from PyPI), not
against the source tree. It is a standalone script, not a pytest module:
it must run in an environment where only ``xaidata`` (and the requested
extras) are installed, so it does not import ``pytest``.

Usage::

    python tests/package/checks.py                    # no extra
    python tests/package/checks.py --extra <name>     # the library of the extra is required
    python tests/package/checks.py --extra all        # every extra is required
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import logging
import pkgutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import xaidata

if TYPE_CHECKING:
    from collections.abc import Sequence

logger: logging.Logger = logging.getLogger(__name__)

PACKAGE = "xaidata"

# Extra name -> (distribution, module) that the extra installs.
EXTRAS: dict[str, tuple[str, str]] = {"rich": ("rich", "rich")}

# The modules that import an optional library when it is installed, by design.
EAGER_MODULES: tuple[str, ...] = (f"{PACKAGE}.display",)


def check_version() -> None:
    r"""Check that the version of the installed package is known.

    Raises:
        RuntimeError: if the version is the fallback of an uninstalled
            package.
    """
    if xaidata.__version__ == "0.0.0+unknown":
        msg = "The version of the installed package is unknown"
        raise RuntimeError(msg)


def is_editable_install() -> bool:
    r"""Indicate if ``xaidata`` is installed in editable mode (PEP 610).

    Returns:
        ``True`` if the install is editable, otherwise ``False``.
    """
    text = importlib.metadata.distribution(PACKAGE).read_text("direct_url.json")
    return bool(json.loads(text or "{}").get("dir_info", {}).get("editable"))


def check_install_location() -> None:
    r"""Check that ``xaidata`` is imported from the installed package,
    not from the source tree.

    An editable install is imported from the source tree by design, so
    it is not checked.

    Raises:
        RuntimeError: if the package is imported from the source tree.
    """
    if is_editable_install():
        return
    location = Path(xaidata.__file__).resolve()
    if Path(__file__).resolve().parents[2] / "src" in location.parents:
        msg = f"xaidata is imported from the source tree: {location}"
        raise RuntimeError(msg)


def check_distribution_files() -> None:
    r"""Check that the typing marker and the license are shipped.

    Raises:
        RuntimeError: if ``py.typed`` or ``LICENSE`` is missing.
    """
    if not (Path(xaidata.__file__).parent / "py.typed").is_file():
        msg = "py.typed is missing"
        raise RuntimeError(msg)
    files = importlib.metadata.files(PACKAGE) or []
    if not any(str(file).endswith("LICENSE") for file in files):
        msg = "LICENSE is missing"
        raise RuntimeError(msg)


def check_import_all_modules(
    path: Sequence[str] | None = None,
    prefix: str = f"{PACKAGE}.",
    *,
    skip: Sequence[str] = (),
) -> None:
    r"""Check that every module of the package can be imported.

    This catches a module that is missing from the sdist or the wheel.
    ``pkgutil.walk_packages`` is not used: it imports the packages that
    are skipped.

    Args:
        path: The directories of the modules. ``None`` means the ones of
            ``xaidata``.
        prefix: The name of the package of these directories, with a
            final dot.
        skip: The names of the modules that are not imported. The
            modules of a skipped package are not imported either.
    """
    for info in pkgutil.iter_modules(xaidata.__path__ if path is None else path, prefix):
        if info.name in skip:
            continue
        module = importlib.import_module(info.name)
        if info.ispkg:
            check_import_all_modules(module.__path__, f"{info.name}.", skip=skip)


def check_lazy_imports() -> None:
    r"""Check that importing the modules does not import the optional
    libraries.

    The modules of ``EAGER_MODULES`` are imported afterwards, so the
    build without extra verifies that they can be imported without the
    optional libraries.

    Raises:
        RuntimeError: if an optional library was imported.
    """
    check_import_all_modules(skip=EAGER_MODULES)
    imported = [module for _, module in EXTRAS.values() if module in sys.modules]
    if imported:
        msg = f"imported by the package at import time: {imported}"
        raise RuntimeError(msg)
    check_import_all_modules()


def check_extras_installed(extras: set[str]) -> None:
    r"""Check that the library of each requested extra is installed.

    Args:
        extras: The names of the extras.

    Raises:
        PackageNotFoundError: if a library is not installed.
    """
    for extra in sorted(extras):
        distribution, _ = EXTRAS[extra]
        importlib.metadata.version(distribution)


def get_required_extras(values: Sequence[str]) -> set[str]:
    r"""Get the extras whose library is required.

    Args:
        values: The values of ``--extra``.

    Returns:
        The names of the extras.
    """
    extras = {e.strip() for value in values for e in value.split(",") if e.strip()}
    if "all" in extras:
        extras = (extras - {"all"}) | set(EXTRAS)
    # An extra without an optional library has nothing to check.
    return extras & set(EXTRAS)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    r"""Parse the command line arguments.

    Args:
        argv: The arguments. ``None`` means ``sys.argv[1:]``.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Check that the installed package works.")
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        help="extra installed with the package: its library must be installed. "
        "Can be repeated or comma-separated; 'all' means every extra; '' means none.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run the checks.

    Args:
        argv: The command line arguments.
    """
    logging.basicConfig(level=logging.INFO)
    extras = get_required_extras(parse_args(argv).extra)
    check_install_location()
    check_version()
    check_distribution_files()
    check_extras_installed(extras)
    check_lazy_imports()
    logger.info("xaidata %s works", xaidata.__version__)


if __name__ == "__main__":
    main()
