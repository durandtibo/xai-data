r"""Contain the directory where the datasets are stored."""

from __future__ import annotations

__all__ = ["get_data_dir"]

import importlib
import logging
import os
from pathlib import Path

from coola.utils.path import sanitize_path

from xaidata.utils.imports import check_dotenv, is_dotenv_available

logger: logging.Logger = logging.getLogger(__name__)

DATA_DIR_ENV_VAR = "XAI_DATA_DIR"
ENV_FILE = ".env"


def _read_env_file_value(path: Path, name: str) -> str | None:
    r"""Read the value of a variable in a ``.env`` file.

    The file is parsed by ``python-dotenv``, without expanding the
    variables of the values (for example ``$HOME``). It is not loaded in
    the environment.

    Args:
        path: The path of the file.
        name: The name of the variable.

    Returns:
        The value of the last assignment of the variable, or ``None``
            if the file does not exist or does not assign it.

    Raises:
        MissingPackageError: if ``python-dotenv`` is not installed and
            the file contains ``name``, so its value is not ignored
            without a word.
    """
    if not path.is_file():
        return None
    if not is_dotenv_available():
        if name.encode() in path.read_bytes():
            check_dotenv()
        return None
    dotenv = importlib.import_module("dotenv")
    return dotenv.dotenv_values(path, interpolate=False, encoding="utf-8-sig").get(name)


def get_data_dir(data_dir: Path | str | None = None) -> Path:
    r"""Return the directory where the datasets are stored.

    The directory and where it comes from are logged at the ``DEBUG``
    level.

    Args:
        data_dir: The directory. ``None`` means the first value that
            is set and not empty among the environment variable
            ``XAI_DATA_DIR`` and ``XAI_DATA_DIR`` in the ``.env``
            file of the current working directory. There is no default
            directory. Reading the ``.env`` file
            needs the ``dotenv`` extra. An empty string that is given
            here is not replaced: it is the current directory.

    Returns:
        The absolute path of the directory, with ``~`` expanded and the
            symbolic links resolved. It is not created.

    Raises:
        MissingPackageError: if ``python-dotenv`` is not installed and
            the ``.env`` file that would be read contains
            ``XAI_DATA_DIR``.
        ValueError: if ``data_dir`` is ``None`` and ``XAI_DATA_DIR`` is
            not defined, if the directory is a ``file://`` URI with a remote
            host, or if the home directory of ``~user`` cannot be found.

    Example:
        ```pycon
        >>> from xaidata.core import get_data_dir
        >>> get_data_dir("/tmp/datasets").name
        'datasets'

        ```
    """
    source = "the data_dir argument"
    if data_dir is None:
        if value := os.environ.get(DATA_DIR_ENV_VAR):
            source = f"the environment variable {DATA_DIR_ENV_VAR}"
        elif value := _read_env_file_value(Path(ENV_FILE), DATA_DIR_ENV_VAR):
            source = f"the {ENV_FILE} file"
        else:
            msg = (
                f"No data directory: set the data_dir argument or {DATA_DIR_ENV_VAR} "
                f"(environment variable or {ENV_FILE} file)"
            )
            raise ValueError(msg)
        data_dir = value
    path = sanitize_path(data_dir)
    logger.debug("Data directory from %s: %s", source, path)
    return path
