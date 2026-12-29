r"""Contain the reading of zip archives."""

from __future__ import annotations

__all__ = ["read_zip_member"]

import zipfile
from typing import IO, TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def read_zip_member(source: Path | IO[bytes], member: str) -> bytes:
    r"""Read one file of a zip archive.

    The file is read in memory: nothing is extracted to the disk.

    Args:
        source: The path of the archive, or a binary file that has it,
            for example an archive inside another one.
        member: The name of the file in the archive.

    Returns:
        The content of the file.

    Raises:
        OSError: if the archive cannot be read, for example if it does
            not exist.
        zipfile.BadZipFile: if ``source`` is not a zip archive.
        KeyError: if the archive does not have the file.

    Example:
        ```pycon
        >>> import io
        >>> import zipfile
        >>> from xaidata.utils.archive import read_zip_member
        >>> buffer = io.BytesIO()
        >>> with zipfile.ZipFile(buffer, mode="w") as archive:
        ...     archive.writestr("data.csv", "1,2")
        ...
        >>> read_zip_member(buffer, "data.csv")
        b'1,2'

        ```
    """
    with zipfile.ZipFile(source) as archive:
        return archive.read(member)
