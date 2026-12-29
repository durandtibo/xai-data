r"""Contain the directory where the datasets are stored."""

from __future__ import annotations

__all__ = ["get_data_dir"]

import logging
import os
from typing import TYPE_CHECKING

from coola.utils.path import sanitize_path
from coola.validation import validate_not_empty

if TYPE_CHECKING:
    from pathlib import Path

logger: logging.Logger = logging.getLogger(__name__)

DATA_DIR_ENV_VAR = "XAI_DATA_DIR"


def get_data_dir(data_dir: Path | str | None = None) -> Path:
    r"""Return the directory where the datasets are stored.

    The directory and where it comes from are logged at the ``DEBUG``
    level.

    Args:
        data_dir: The directory. ``None`` means the value of the
            environment variable ``XAI_DATA_DIR``, which must be set and
            not empty. There is no default directory, and no ``.env``
            file is read: call ``dotenv.load_dotenv`` first to use one. An
            empty string that is given here is refused, not replaced:
            the current directory is written ``"."``.

    Returns:
        The absolute path of the directory, with ``~`` expanded and the
            symbolic links resolved. It is not created.

    Raises:
        ValueError: if ``data_dir`` is an empty string, if it is
            ``None`` and ``XAI_DATA_DIR`` is not defined, if the directory is a ``file://`` URI with a remote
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
        if not (value := os.environ.get(DATA_DIR_ENV_VAR)):
            msg = (
                f"No data directory: set the data_dir argument or the environment variable "
                f"{DATA_DIR_ENV_VAR}"
            )
            raise ValueError(msg)
        source = f"the environment variable {DATA_DIR_ENV_VAR}"
        data_dir = value
    # ``sanitize_path`` reads an empty string as the current directory. A ``Path`` cannot be empty.
    elif isinstance(data_dir, str):
        validate_not_empty(data_dir, name="data_dir")
    path = sanitize_path(data_dir)
    logger.debug("Data directory from %s: %s", source, path)
    return path
