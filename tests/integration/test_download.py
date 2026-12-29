r"""Test the retries of the downloads without patching, with a local
HTTP server."""

from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from typing import TYPE_CHECKING, ClassVar

import pytest
from rich.console import Console

from xaidata.utils.download import download_file

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

CONTENT = b"1,2\n"
SHA256 = hashlib.sha256(CONTENT).hexdigest()


class Handler(BaseHTTPRequestHandler):
    r"""Answer each request with the next status of ``statuses``.

    The status 0 is a response that is closed before its end.
    """

    statuses: ClassVar[list[int]] = []

    def do_GET(self) -> None:
        status = self.statuses.pop(0)
        content = CONTENT if status == 200 else CONTENT[:1]
        self.send_response(status or 200)
        self.send_header("Content-Length", str(len(CONTENT)))
        self.end_headers()
        self.wfile.write(content)
        self.close_connection = True

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        pass


@pytest.fixture
def url(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    Handler.statuses.clear()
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


def make_console(stream: StringIO) -> Console:
    return Console(
        file=stream, width=120, color_system=None, force_terminal=True, force_interactive=True
    )


def test_download_file_progress_bar_from_file_url(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    source.write_bytes(CONTENT)
    stream = StringIO()
    path = tmp_path / "data.csv"
    download_file(source.as_uri(), path, sha256=SHA256, console=make_console(stream))
    assert "4/4 bytes" in stream.getvalue()


def test_download_file_progress_bar_after_a_retry(tmp_path: Path, url: str) -> None:
    Handler.statuses.extend([0, 200])
    stream = StringIO()
    path = tmp_path / "data.csv"
    download_file(url, path, sha256=SHA256, delay=0, console=make_console(stream))
    assert "4/4 bytes" in stream.getvalue()


def test_download_file_invalid_url(tmp_path: Path) -> None:
    with pytest.raises(OSError, match=r"invalid URL .*nonnumeric port"):
        download_file("http://localhost:abc/data.csv", tmp_path / "data.csv", sha256=SHA256)
    assert list(tmp_path.iterdir()) == []
