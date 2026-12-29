r"""Test the retries of the downloads without patching, with a local
HTTP server."""

from __future__ import annotations

import hashlib
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, ClassVar

import pytest

from xaidata.utils.download import download_file

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

CONTENT = b"1,2\n"
SHA256 = hashlib.sha256(CONTENT).hexdigest()


class Handler(BaseHTTPRequestHandler):
    r"""Answer each request with the next status of ``statuses``.

    The status 0 is a response that is closed before its end. A status
    3xx redirects to ``location``. The path of each request is added to
    ``paths``. The ``Content-Length`` of the responses is ``length``.
    """

    statuses: ClassVar[list[int]] = []
    paths: ClassVar[list[str]] = []
    location: ClassVar[str] = ""
    length: ClassVar[str] = str(len(CONTENT))

    def do_GET(self) -> None:
        self.paths.append(self.path)
        status = self.statuses.pop(0)
        content = CONTENT if status == 200 or 300 <= status < 400 else CONTENT[:1]
        self.send_response(status or 200)
        self.send_header("Content-Length", self.length)
        if 300 <= status < 400:
            self.send_header("Location", self.location)
        self.end_headers()
        self.wfile.write(content)
        self.close_connection = True

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        pass


@pytest.fixture
def url(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(Handler, "length", str(len(CONTENT)))
    Handler.statuses.clear()
    Handler.paths.clear()
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        yield f"http://127.0.0.1:{server.server_port}/data.csv"
        server.shutdown()
        thread.join()


###################################
#     Tests for download_file     #
###################################


@pytest.mark.parametrize("status", [0, 429, 503])
def test_download_file_retries(tmp_path: Path, url: str, status: int) -> None:
    Handler.statuses.extend([status, 200])
    path = tmp_path / "data.csv"
    download_file(url, path, sha256=SHA256, delay=0)
    assert path.read_bytes() == CONTENT
    assert Handler.statuses == []


def test_download_file_truncated(tmp_path: Path, url: str) -> None:
    Handler.statuses.extend([0, 0])
    with pytest.raises(OSError, match=r"truncated response .*received 1 of 4 bytes"):
        download_file(url, tmp_path / "data.csv", sha256=SHA256, retries=1, delay=0)
    assert list(tmp_path.iterdir()) == []


def test_download_file_not_found(tmp_path: Path, url: str) -> None:
    Handler.statuses.extend([404, 200])
    with pytest.raises(OSError, match=r"404"):
        download_file(url, tmp_path / "data.csv", sha256=SHA256, delay=0)
    assert Handler.statuses == [200]


def test_download_file_logs_after_a_retry(
    tmp_path: Path, url: str, caplog: pytest.LogCaptureFixture
) -> None:
    Handler.statuses.extend([0, 200])
    caplog.set_level(logging.INFO, logger="xaidata")
    download_file(url, tmp_path / "data.csv", sha256=SHA256, delay=0)
    assert caplog.messages[0] == f"Downloading {url} to {tmp_path / 'data.csv'}"
    assert caplog.messages[1].startswith("Download of data.csv failed (")
    assert caplog.messages[2].startswith("Downloaded data.csv (")


def test_download_file_invalid_url(tmp_path: Path) -> None:
    with pytest.raises(OSError, match=r"invalid URL .*InvalidURL"):
        download_file("http://localhost:abc/data.csv", tmp_path / "data.csv", sha256=SHA256)
    assert list(tmp_path.iterdir()) == []


def test_download_file_ignores_an_invalid_content_length(
    tmp_path: Path, url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Handler, "length", "abc")
    Handler.statuses.append(200)
    path = tmp_path / "data.csv"
    download_file(url, path, sha256=SHA256, retries=0)
    assert path.read_bytes() == CONTENT


def test_download_file_follows_a_redirect(tmp_path: Path, url: str) -> None:
    Handler.statuses.extend([302, 200])
    Handler.location = "/other.csv"
    path = tmp_path / "data.csv"
    download_file(url, path, sha256=SHA256)
    assert path.read_bytes() == CONTENT
    assert Handler.paths == ["/data.csv", "/other.csv"]


def test_download_file_refuses_a_redirect_to_a_file(tmp_path: Path, url: str) -> None:
    source = tmp_path / "source.csv"
    source.write_bytes(CONTENT)
    Handler.statuses.append(302)
    Handler.location = source.as_uri()
    with pytest.raises(OSError, match=r"Redirection to url .* is not allowed"):
        download_file(url, tmp_path / "data.csv", sha256=SHA256)
    assert not tmp_path.joinpath("data.csv").exists()


def test_download_file_uses_the_proxy(
    tmp_path: Path, url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    Handler.statuses.append(200)
    monkeypatch.setenv("http_proxy", url.removesuffix("/data.csv"))
    path = tmp_path / "data.csv"
    download_file("http://xaidata.invalid/data.csv", path, sha256=SHA256, retries=0)
    assert path.read_bytes() == CONTENT
    assert Handler.paths == ["http://xaidata.invalid/data.csv"]


def test_download_file_supports_https(tmp_path: Path, url: str) -> None:
    # The server does not speak TLS: the error shows that the handshake was tried.
    Handler.statuses.append(200)
    with pytest.raises(OSError, match=r"SSL"):
        download_file(
            url.replace("http:", "https:"), tmp_path / "data.csv", sha256=SHA256, retries=0
        )
