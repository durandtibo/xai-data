r"""Contain the download of a file."""

from __future__ import annotations

__all__ = ["download_file"]

import hashlib
import logging
import socket
import time
import urllib.error
import urllib.request
from http.client import HTTPException, InvalidURL
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit, urlunsplit

from coola.validation import validate_ge

logger: logging.Logger = logging.getLogger(__name__)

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


def _redact_url(url: str) -> str:
    r"""Hide the parts of a URL that can hold a secret, to log it.

    Args:
        url: The URL.

    Returns:
        The URL where the user information and the query are replaced by
            ``***``, and without fragment. A URL that cannot be parsed
            is replaced by ``<invalid URL>``.

    Example:
        ```pycon
        >>> from xaidata.utils.download import _redact_url
        >>> _redact_url("https://user:pass@example.com/data.csv?token=abc")
        'https://***@example.com/data.csv?***'

        ```
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return "<invalid URL>"
    _, separator, host = parts.netloc.rpartition("@")
    netloc = f"***@{host}" if separator else host
    query = "***" if parts.query else ""
    return urlunsplit((parts.scheme, netloc, parts.path, query, ""))


def _check_url(url: str) -> None:
    r"""Check that a URL can be parsed and has a scheme.

    ``urllib`` checks it too, but its error quotes the whole URL, which
    can hold a secret.

    Args:
        url: The URL.

    Raises:
        ValueError: if the URL cannot be parsed or has no scheme. The
            message has the redacted URL.

    Example:
        ```pycon
        >>> from xaidata.utils.download import _check_url
        >>> _check_url("https://example.com/data.csv")

        ```
    """
    redacted = _redact_url(url)
    if redacted == "<invalid URL>" or not urlsplit(url).scheme:
        msg = f"unknown url type: {redacted!r}"
        raise ValueError(msg)


def _copy_url(
    opener: urllib.request.OpenerDirector,
    url: str,
    path: Path,
    *,
    timeout: float,
) -> None:
    r"""Copy the content of a URL to a file, once.

    Args:
        opener: The opener of the URL.
        url: The URL.
        path: The path of the file, which is overwritten.
        timeout: The number of seconds without answer of the server
            after which the copy fails.

    Raises:
        OSError: if the content cannot be copied, in particular a
            ``urllib.error.ContentTooShortError`` if the response is
            shorter than its ``Content-Length``.
        http.client.HTTPException: if the response is malformed.

    Example:
        ```pycon
        >>> import urllib.request
        >>> from pathlib import Path
        >>> from xaidata.utils.download import _copy_url
        >>> opener = urllib.request.build_opener()
        >>> _copy_url(
        ...     opener, "https://example.com/data.csv", Path("data.csv"), timeout=10
        ... )  # doctest: +SKIP

        ```
    """
    with opener.open(url, timeout=timeout) as response, path.open("wb") as stream:
        length = response.headers.get("Content-Length")
        while chunk := response.read(_CHUNK_SIZE):
            stream.write(chunk)
        size = stream.tell()
    # Reading in chunks does not raise when the connection is closed too early.
    # As ``http.client``, a length that is not a number is ignored: the digest is checked anyway.
    if length is not None and length.isdecimal() and size < int(length):
        msg = f"truncated response from {_redact_url(url)}: received {size} of {length} bytes"
        raise urllib.error.ContentTooShortError(msg, content=(str(path), response.headers))


def download_file(
    url: str,
    path: Path,
    *,
    sha256: str,
    timeout: float = 60.0,
    retries: int = 2,
    delay: float = 1.0,
) -> None:
    r"""Download a file and check its content.

    The file is written to a temporary directory next to ``path``, then
    moved in place once its digest is checked, so ``path`` never has a
    partial or unexpected content.

    A failure that can be temporary (a timeout, a lost or refused
    connection, a truncated response, the HTTP statuses 408, 429 and
    5xx) is tried again. The other failures, such as a missing file
    (404) or an unexpected content, are not.

    The start of the download (the URL and ``path``) and the saved file
    (its size and the duration) are logged at the ``INFO`` level, each
    failure that is tried again at the ``WARNING`` level, and the
    verified digest at the ``DEBUG`` level. The
    user information and the query of the URL, which can hold a secret,
    are not logged. They are also hidden in the messages of the errors.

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

    Raises:
        OSError: if the file cannot be downloaded.
        RuntimeError: if the file does not have the expected digest.
            It is not saved.
        ValueError: if ``retries`` or ``delay`` is negative, or if
            ``url`` is not a URL, for example without a scheme or with
            non-ASCII characters in its path or query, which must be
            percent-encoded.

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
    _check_url(url)
    opener = urllib.request.OpenerDirector()
    for handler in _HANDLERS:
        opener.add_handler(handler())
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        logger.info("Downloading %s to %s", _redact_url(url), path)
        start = time.perf_counter()
        attempt = 0
        while True:
            try:
                _copy_url(opener, url, temporary, timeout=timeout)
                break
            except (OSError, HTTPException) as error:
                if isinstance(error, urllib.error.HTTPError):
                    error.close()  # It holds the response of the server.
                if attempt == retries or not _is_transient(error):
                    if isinstance(error, OSError):
                        raise
                    problem = "URL" if isinstance(error, InvalidURL) else "response from"
                    # The message of the error can quote the URL, so it is not chained.
                    msg = f"invalid {problem} {_redact_url(url)}: {type(error).__name__}"
                    raise OSError(msg) from None
                wait = delay * 2**attempt
                reason = type(error).__name__
                if isinstance(error, urllib.error.HTTPError):
                    reason = f"{reason} {error.code}"
                elif isinstance(error, urllib.error.URLError) and isinstance(
                    error.reason, Exception
                ):
                    # Only the class names: a message can hold the URL, which can hold a secret.
                    reason = f"{reason}: {type(error.reason).__name__}"
                logger.warning(
                    "Download of %s failed (%s): retry %d of %d in %.1f s",
                    path.name,
                    reason,
                    attempt + 1,
                    retries,
                    wait,
                )
            time.sleep(wait)
            attempt += 1
        with temporary.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != sha256:
            msg = (
                f"invalid hash value for {_redact_url(url)} (expected {sha256}, received {digest})"
            )
            raise RuntimeError(msg)
        logger.debug("Verified the SHA-256 digest of %s: %s", path.name, digest)
        size = temporary.stat().st_size
        temporary.replace(path)
    logger.info(
        "Downloaded %s (%s bytes) in %.1f s", path.name, f"{size:,}", time.perf_counter() - start
    )
