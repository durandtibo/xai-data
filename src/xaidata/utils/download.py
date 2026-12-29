r"""Contain the download of a file."""

from __future__ import annotations

__all__ = ["download_file"]

import hashlib
import socket
import time
import urllib.error
import urllib.request
from http.client import HTTPException, InvalidURL
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from coola.validation import validate_ge
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

if TYPE_CHECKING:
    from rich.console import Console
    from rich.progress import TaskID

_CHUNK_SIZE = 64 * 1024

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


def _is_transient(error: Exception) -> bool:
    r"""Indicate if a failed download can succeed if it is tried again.

    Args:
        error: The error of the download.

    Returns:
        ``True`` for a timeout, a lost or refused connection, a failure
            to resolve a host, a truncated or malformed response and the
            HTTP statuses 408, 429 and 5xx. ``False`` for the other
            errors, such as an invalid URL.

    Example:
        ```pycon
        >>> from xaidata.utils.download import _is_transient
        >>> _is_transient(TimeoutError("timed out"))
        True

        ```
    """
    if isinstance(error, urllib.error.HTTPError):
        return error.code in (408, 429) or error.code >= 500
    if isinstance(error, urllib.error.ContentTooShortError):
        return True
    # It is an ``HTTPException``, but no response was received.
    if isinstance(error, InvalidURL):
        return False
    reason = error.reason if isinstance(error, urllib.error.URLError) else error
    return isinstance(reason, (TimeoutError, ConnectionError, socket.gaierror, HTTPException))


def _copy_url(
    opener: urllib.request.OpenerDirector,
    url: str,
    path: Path,
    *,
    timeout: float,
    progress: Progress,
    task: TaskID,
) -> None:
    r"""Copy the content of a URL to a file, once.

    Args:
        opener: The opener of the URL.
        url: The URL.
        path: The path of the file, which is overwritten.
        timeout: The number of seconds without answer of the server
            after which the copy fails.
        progress: The progress display.
        task: The task of the display that shows the copy. It restarts
            from zero, with the ``Content-Length`` of the response as
            total, if it has one.

    Raises:
        OSError: if the content cannot be copied, in particular a
            ``urllib.error.ContentTooShortError`` if the response is
            shorter than its ``Content-Length``.
        http.client.HTTPException: if the response is malformed.

    Example:
        ```pycon
        >>> import urllib.request
        >>> from pathlib import Path
        >>> from rich.progress import Progress
        >>> from xaidata.utils.download import _copy_url
        >>> opener = urllib.request.build_opener()
        >>> progress = Progress(disable=True)
        >>> _copy_url(
        ...     opener,
        ...     "https://example.com/data.csv",
        ...     Path("data.csv"),
        ...     timeout=10,
        ...     progress=progress,
        ...     task=progress.add_task("data.csv"),
        ... )  # doctest: +SKIP

        ```
    """
    with opener.open(url, timeout=timeout) as response, path.open("wb") as stream:
        length = response.headers.get("Content-Length")
        progress.reset(task, total=None if length is None else int(length))
        while chunk := response.read(_CHUNK_SIZE):
            stream.write(chunk)
            progress.advance(task, len(chunk))
        size = stream.tell()
    # Reading in chunks does not raise when the connection is closed too early.
    if length is not None and size < int(length):
        msg = f"truncated response from {url}: received {size} of {length} bytes"
        raise urllib.error.ContentTooShortError(msg, content=(str(path), response.headers))


def download_file(
    url: str,
    path: Path,
    *,
    sha256: str,
    timeout: float = 60.0,
    retries: int = 2,
    delay: float = 1.0,
    console: Console | None = None,
) -> None:
    r"""Download a file and check its content.

    The file is written to a temporary directory next to ``path``, then
    moved in place once its digest is checked, so ``path`` never has a
    partial or unexpected content.

    A failure that can be temporary (a timeout, a lost or refused
    connection, a truncated response, the HTTP statuses 408, 429 and
    5xx) is tried again. The other failures, such as a missing file
    (404) or an unexpected content, are not.

    Args:
        url: The ``http``, ``https`` or ``file`` URL of the file.
        path: The path where the file is saved. Its directory must
            exist.
        sha256: The expected SHA-256 digest of the file, in
            hexadecimal, in any case.
        timeout: The number of seconds without answer of the server
            after which the download fails.
        retries: The number of times the download is tried again.
        delay: The number of seconds before the first new attempt. It is
            doubled before each following one.
        console: The ``rich`` console where a progress bar is shown, if
            it is interactive. ``None`` means no progress bar.

    Raises:
        OSError: if the file cannot be downloaded.
        RuntimeError: if the file does not have the expected digest.
            It is not saved.
        ValueError: if ``retries`` or ``delay`` is negative, or if
            ``url`` is not a URL, for example without a scheme.

    Example:
        ```pycon
        >>> from pathlib import Path
        >>> from xaidata.utils.download import download_file
        >>> download_file(  # doctest: +SKIP
        ...     "https://example.com/data.csv", Path("data.csv"), sha256="0" * 64
        ... )

        ```
    """
    validate_ge(retries, 0, name="retries")
    validate_ge(delay, 0, name="delay")
    sha256 = sha256.lower()
    opener = urllib.request.OpenerDirector()
    for handler in _HANDLERS:
        opener.add_handler(handler())
    columns = (
        # A file name is not markup.
        TextColumn("{task.description}", markup=False),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
    )
    disable = console is None or not console.is_interactive
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        # The standard output of the caller is not redirected to the console.
        with Progress(
            *columns, console=console, disable=disable, redirect_stdout=False
        ) as progress:
            task = progress.add_task(path.name, total=None)
            attempt = 0
            while True:
                try:
                    _copy_url(opener, url, temporary, timeout=timeout, progress=progress, task=task)
                    break
                except (OSError, HTTPException) as error:
                    if isinstance(error, urllib.error.HTTPError):
                        error.close()  # It holds the response of the server.
                    if attempt == retries or not _is_transient(error):
                        if isinstance(error, OSError):
                            raise
                        problem = "URL" if isinstance(error, InvalidURL) else "response from"
                        msg = f"invalid {problem} {url}: {error!r}"
                        raise OSError(msg) from error
                time.sleep(delay * 2**attempt)
                attempt += 1
        with temporary.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != sha256:
            msg = f"invalid hash value for {url} (expected {sha256}, received {digest})"
            raise RuntimeError(msg)
        temporary.replace(path)
