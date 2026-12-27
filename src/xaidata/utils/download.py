r"""Contain the download of a file."""

from __future__ import annotations

__all__ = ["download_file"]

import hashlib
import shutil
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

# The handlers of the supported schemes. There is none for the other schemes, such as ftp.
_HANDLERS = (
    urllib.request.ProxyHandler,
    urllib.request.HTTPHandler,
    urllib.request.HTTPSHandler,
    urllib.request.FileHandler,
    urllib.request.HTTPDefaultErrorHandler,
    urllib.request.HTTPRedirectHandler,
    urllib.request.HTTPErrorProcessor,
    urllib.request.UnknownHandler,
)


def download_file(url: str, path: Path, *, sha256: str, timeout: float = 60.0) -> None:
    r"""Download a file and check its content.

    The file is written to a temporary directory next to ``path``, then
    moved in place once its digest is checked, so ``path`` never has a
    partial or unexpected content.

    Args:
        url: The ``http``, ``https`` or ``file`` URL of the file.
        path: The path where the file is saved. Its directory must
            exist.
        sha256: The expected SHA-256 digest of the file, in
            hexadecimal.
        timeout: The number of seconds without answer of the server
            after which the download fails.

    Raises:
        OSError: if the file cannot be downloaded.
        RuntimeError: if the file does not have the expected digest.
            It is not saved.

    Example:
        ```pycon
        >>> from pathlib import Path
        >>> from xaidata.utils.download import download_file
        >>> download_file(  # doctest: +SKIP
        ...     "https://example.com/data.csv", Path("data.csv"), sha256="0" * 64
        ... )

        ```
    """
    opener = urllib.request.OpenerDirector()
    for handler in _HANDLERS:
        opener.add_handler(handler())
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with opener.open(url, timeout=timeout) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        with temporary.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != sha256:
            msg = f"invalid hash value for {url} (expected {sha256}, received {digest})"
            raise RuntimeError(msg)
        temporary.replace(path)
