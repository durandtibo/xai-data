from __future__ import annotations

import hashlib
import io
import socket
import sys
import urllib.error
import urllib.request
from email.message import Message
from http.client import IncompleteRead, InvalidURL, RemoteDisconnected
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock, patch

import pytest
from rich.console import Console
from rich.progress import Progress

from xaidata.utils.download import _copy_url, _is_transient, download_file

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

CONTENT = b"1,2\n"
SHA256 = hashlib.sha256(CONTENT).hexdigest()


@pytest.fixture
def url(tmp_path: Path) -> str:
    source = tmp_path / "source.csv"
    source.write_bytes(CONTENT)
    return source.as_uri()


###################################
#     Tests for download_file     #
###################################


def test_download_file(tmp_path: Path, url: str) -> None:
    path = tmp_path / "data.csv"
    download_file(url, path, sha256=SHA256)
    assert path.read_bytes() == CONTENT


def test_download_file_upper_case_digest(tmp_path: Path, url: str) -> None:
    path = tmp_path / "data.csv"
    download_file(url, path, sha256=SHA256.upper())
    assert path.read_bytes() == CONTENT


def test_download_file_replaces_the_file(tmp_path: Path, url: str) -> None:
    path = tmp_path / "data.csv"
    path.write_bytes(b"old")
    download_file(url, path, sha256=SHA256)
    assert path.read_bytes() == CONTENT


def test_download_file_leaves_no_temporary_file(tmp_path: Path, url: str) -> None:
    download_file(url, tmp_path / "data.csv", sha256=SHA256)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["data.csv", "source.csv"]


def test_download_file_incorrect_digest(tmp_path: Path, url: str) -> None:
    path = tmp_path / "data.csv"
    path.write_bytes(b"old")
    with pytest.raises(RuntimeError, match=r"invalid hash value"):
        download_file(url, path, sha256="0" * 64)
    assert path.read_bytes() == b"old"


def test_download_file_missing_source(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    with pytest.raises(OSError, match=r"No such file or directory"):
        download_file((tmp_path / "missing.csv").as_uri(), path, sha256=SHA256)
    assert not path.exists()


def test_download_file_unsupported_scheme(tmp_path: Path) -> None:
    with pytest.raises(OSError, match=r"unknown url type"):
        download_file("ftp://example.com/data.csv", tmp_path / "data.csv", sha256=SHA256)


def make_http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.com", code, "error", Message(), None)


def write_content(opener: Any, url: str, path: Path, **kwargs: Any) -> None:  # noqa: ARG001
    path.write_bytes(CONTENT)


@pytest.fixture
def sleep() -> Iterator[Mock]:
    with patch("xaidata.utils.download.time.sleep") as mock:
        yield mock


def patch_copy(*effects: Any) -> Any:
    r"""Patch ``_copy_url``: each attempt raises an error or writes the
    content."""
    remaining = list(effects)

    def copy(*args: Any, **kwargs: Any) -> None:
        effect = remaining.pop(0)
        if effect is not None:
            raise effect
        write_content(*args, **kwargs)

    return patch("xaidata.utils.download._copy_url", side_effect=copy)


def test_download_file_retries(tmp_path: Path, sleep: Mock) -> None:
    path = tmp_path / "data.csv"
    with patch_copy(TimeoutError("first"), TimeoutError("second"), None) as copy:
        download_file("https://example.com/data.csv", path, sha256=SHA256)
    assert path.read_bytes() == CONTENT
    assert copy.call_count == 3
    assert [call.args for call in sleep.call_args_list] == [(1.0,), (2.0,)]


@pytest.mark.parametrize("retries", [0, 1])
def test_download_file_retries_exhausted(tmp_path: Path, sleep: Mock, retries: int) -> None:
    path = tmp_path / "data.csv"
    with (
        patch_copy(*[TimeoutError("timed out")] * 2) as copy,
        pytest.raises(TimeoutError, match=r"timed out"),
    ):
        download_file("https://example.com/data.csv", path, sha256=SHA256, retries=retries)
    assert copy.call_count == retries + 1
    assert sleep.call_count == retries
    assert list(tmp_path.iterdir()) == []


def test_download_file_permanent_error(tmp_path: Path, sleep: Mock) -> None:
    with (
        patch_copy(make_http_error(404)),
        pytest.raises(urllib.error.HTTPError, match=r"404"),
    ):
        download_file("https://example.com/data.csv", tmp_path / "data.csv", sha256=SHA256)
    sleep.assert_not_called()


def test_download_file_incorrect_digest_is_not_retried(
    tmp_path: Path, url: str, sleep: Mock
) -> None:
    with pytest.raises(RuntimeError, match=r"invalid hash value"):
        download_file(url, tmp_path / "data.csv", sha256="0" * 64)
    sleep.assert_not_called()


@pytest.mark.usefixtures("sleep")
def test_download_file_malformed_response(tmp_path: Path) -> None:
    with (
        patch_copy(IncompleteRead(b"1")),
        pytest.raises(OSError, match=r"invalid response from .*IncompleteRead"),
    ):
        download_file(
            "https://example.com/data.csv", tmp_path / "data.csv", sha256=SHA256, retries=0
        )


def test_download_file_invalid_url(tmp_path: Path, sleep: Mock) -> None:
    with (
        patch_copy(InvalidURL("nonnumeric port: 'abc'")),
        pytest.raises(OSError, match=r"invalid URL .*nonnumeric port"),
    ):
        download_file("http://localhost:abc/data.csv", tmp_path / "data.csv", sha256=SHA256)
    sleep.assert_not_called()


def test_download_file_negative_retries(tmp_path: Path, url: str) -> None:
    with pytest.raises(ValueError, match=r"retries"):
        download_file(url, tmp_path / "data.csv", sha256=SHA256, retries=-1)


def test_download_file_negative_delay(tmp_path: Path, url: str) -> None:
    with pytest.raises(ValueError, match=r"delay"):
        download_file(url, tmp_path / "data.csv", sha256=SHA256, delay=-1)


def make_console(stream: io.StringIO, *, interactive: bool = True) -> Console:
    return Console(
        file=stream,
        width=120,
        color_system=None,
        force_terminal=True,
        force_interactive=interactive,
    )


def test_download_file_progress_bar(tmp_path: Path, url: str) -> None:
    stream = io.StringIO()
    download_file(url, tmp_path / "data[1].csv", sha256=SHA256, console=make_console(stream))
    assert "data[1].csv" in stream.getvalue()
    assert "4/4 bytes" in stream.getvalue()


def test_download_file_progress_bar_not_interactive(tmp_path: Path, url: str) -> None:
    stream = io.StringIO()
    console = make_console(stream, interactive=False)
    download_file(url, tmp_path / "data.csv", sha256=SHA256, console=console)
    assert stream.getvalue() == ""


def test_download_file_without_console(
    tmp_path: Path, url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    download_file(url, tmp_path / "data.csv", sha256=SHA256, console=None)
    assert capsys.readouterr() == ("", "")


@pytest.mark.usefixtures("sleep")
def test_download_file_default_retries_and_timeout(tmp_path: Path) -> None:
    with (
        patch_copy(*[TimeoutError("timed out")] * 3) as copy,
        pytest.raises(TimeoutError, match=r"timed out"),
    ):
        download_file("https://example.com/data.csv", tmp_path / "data.csv", sha256=SHA256)
    assert copy.call_count == 3
    assert copy.call_args.kwargs["timeout"] == 60.0


def test_download_file_temporary_file_next_to_the_path(tmp_path: Path) -> None:
    # The file is moved in place atomically only from the same file system.
    with patch_copy(None) as copy:
        download_file("https://example.com/data.csv", tmp_path / "data.csv", sha256=SHA256)
    assert copy.call_args.args[2].parent.parent == tmp_path


def test_download_file_empty_file(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    source.write_bytes(b"")
    path = tmp_path / "data.csv"
    download_file(source.as_uri(), path, sha256=hashlib.sha256(b"").hexdigest())
    assert path.read_bytes() == b""


@pytest.mark.parametrize("url", ["", "data.csv"])
def test_download_file_not_a_url(tmp_path: Path, url: str) -> None:
    with pytest.raises(ValueError, match=r"unknown url type"):
        download_file(url, tmp_path / "data.csv", sha256=SHA256)
    assert list(tmp_path.iterdir()) == []


def test_download_file_progress_bar_name_is_not_markup(tmp_path: Path, url: str) -> None:
    stream = io.StringIO()
    download_file(url, tmp_path / "[bold].csv", sha256=SHA256, console=make_console(stream))
    assert "[bold].csv" in stream.getvalue()


def test_download_file_does_not_redirect_the_standard_output(tmp_path: Path) -> None:
    streams = []

    def copy(*args: Any, **kwargs: Any) -> None:
        streams.append(sys.stdout)
        write_content(*args, **kwargs)

    stdout = sys.stdout
    with patch("xaidata.utils.download._copy_url", side_effect=copy):
        download_file(
            "https://example.com/data.csv",
            tmp_path / "data.csv",
            sha256=SHA256,
            console=make_console(io.StringIO()),
        )
    assert streams == [stdout]


###################################
#     Tests for _is_transient     #
###################################


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (make_http_error(404), False),
        (make_http_error(403), False),
        (make_http_error(408), True),
        (make_http_error(429), True),
        (make_http_error(500), True),
        (make_http_error(503), True),
        (urllib.error.ContentTooShortError("short", content=("", Message())), True),
        (urllib.error.URLError(TimeoutError()), True),
        (urllib.error.URLError(ConnectionRefusedError()), True),
        (urllib.error.URLError(socket.gaierror()), True),
        (urllib.error.URLError(FileNotFoundError()), False),
        (urllib.error.URLError("unknown url type: ftp"), False),
        (TimeoutError(), True),
        (ConnectionResetError(), True),
        (RemoteDisconnected("closed"), True),
        (IncompleteRead(b""), True),
        (OSError("No space left on device"), False),
        (InvalidURL("nonnumeric port: 'abc'"), False),
    ],
)
def test_is_transient(error: Exception, expected: bool) -> None:
    assert _is_transient(error) is expected


###############################
#     Tests for _copy_url     #
###############################


def make_opener(content: bytes, length: int | None) -> Mock:
    headers = Message()
    if length is not None:
        headers["Content-Length"] = str(length)
    response = Mock(wraps=io.BytesIO(content), headers=headers)
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=None)
    return Mock(open=Mock(return_value=response))


def copy(opener: Mock, path: Path, progress: Progress | None = None) -> None:
    progress = progress or Progress(disable=True)
    _copy_url(
        opener,
        "https://example.com/data.csv",
        path,
        timeout=5.0,
        progress=progress,
        task=progress.add_task("data.csv", total=None),
    )


@pytest.mark.parametrize("length", [4, None])
def test_copy_url(tmp_path: Path, length: int | None) -> None:
    opener = make_opener(CONTENT, length)
    copy(opener, tmp_path / "data.csv")
    assert tmp_path.joinpath("data.csv").read_bytes() == CONTENT
    opener.open.assert_called_once_with("https://example.com/data.csv", timeout=5.0)


def test_copy_url_truncated(tmp_path: Path) -> None:
    opener = make_opener(CONTENT, 10)
    with pytest.raises(urllib.error.ContentTooShortError, match=r"received 4 of 10 bytes"):
        copy(opener, tmp_path / "data.csv")


@pytest.mark.parametrize("length", [4, None])
def test_copy_url_progress(tmp_path: Path, length: int | None) -> None:
    progress = Progress(disable=True)
    copy(make_opener(CONTENT, length), tmp_path / "data.csv", progress)
    assert progress.tasks[0].completed == 4
    assert progress.tasks[0].total == length


def test_copy_url_progress_restarts(tmp_path: Path) -> None:
    progress = Progress(disable=True)
    task = progress.add_task("data.csv", total=None)
    progress.advance(task, 3)
    _copy_url(
        make_opener(CONTENT, 4),
        "https://example.com/data.csv",
        tmp_path / "data.csv",
        timeout=5.0,
        progress=progress,
        task=task,
    )
    assert progress.tasks[0].completed == 4
