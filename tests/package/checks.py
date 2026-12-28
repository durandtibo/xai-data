r"""Check that the installed ``xaidata`` package works.

The script is run by the CI against a package that is *installed* (built
from the source distribution or the wheel), not against the source tree.
It is a standalone script, not a pytest module: it must run in an
environment where only ``xaidata`` is installed, so it does not import
``pytest``.

Usage::

    python tests/package/checks.py
"""

from __future__ import annotations

import logging

import xaidata

logger: logging.Logger = logging.getLogger(__name__)


def check_version() -> None:
    r"""Check that the version of the installed package is known.

    Raises:
        RuntimeError: if the version is the fallback of an uninstalled
            package.
    """
    if xaidata.__version__ == "0.0.0+unknown":
        msg = "The version of the installed package is unknown"
        raise RuntimeError(msg)


def main() -> None:
    r"""Run the checks."""
    logging.basicConfig(level=logging.INFO)
    check_version()
    logger.info("xaidata %s works", xaidata.__version__)


if __name__ == "__main__":
    main()
