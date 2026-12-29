from __future__ import annotations

import io
import logging

import pytest
from rich.text import Text

from xaidata.utils.render import (
    RichColorFormatter,
    color_displays,
    log_renderable,
    make_panel,
    make_table,
    render_text,
)


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def make_record(**extra: object) -> logging.LogRecord:
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "plain", (), None)
    record.__dict__.update(extra)
    return record


@pytest.fixture(autouse=True)
def _no_color_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)


#################################
#     Tests for render_text     #
#################################


def test_render_text() -> None:
    assert render_text("hello") == "hello"


@pytest.mark.parametrize("text", ["[bold]x[/bold]", ":smile:", "[a] 1"])
def test_render_text_no_markup_nor_emoji(text: str) -> None:
    assert render_text(text) == text


def test_render_text_long_line_is_not_wrapped() -> None:
    assert render_text("a " * 500 + "b") == "a " * 500 + "b"


def test_render_text_without_color() -> None:
    assert render_text(Text("x", style="red")) == "x"


def test_render_text_color() -> None:
    assert render_text(Text("x", style="red"), color=True) == "\x1b[31mx\x1b[0m"


def test_render_text_dumb_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TERM", "dumb")
    assert render_text("a" * 200, color=True) == "a" * 200


################################
#     Tests for make_table     #
################################


def test_make_table() -> None:
    table = make_table(["name", "n"], [["a", "5"], ["bbbbb", "10"]], right=["n"])
    assert render_text(table) == ("\n  name     n\n ────────────\n  a        5\n  bbbbb   10")


def test_make_table_no_rows() -> None:
    assert render_text(make_table(["x"], [])) == "\n  x\n ───"


@pytest.mark.parametrize(("cell", "escaped"), [("a\nb", "a\\nb"), ("a\rb", "a\\rb")])
def test_make_table_escapes_line_breaks(cell: str, escaped: str) -> None:
    assert escaped in render_text(make_table(["x"], [[cell]]))


def test_make_table_brackets() -> None:
    assert "[red]" in render_text(make_table(["[b]"], [["[red]"]]))


def test_make_table_text_cell_keeps_style() -> None:
    table = make_table(["x"], [[Text("y", style="green")]])
    assert "\x1b[32my" in render_text(table, color=True)


@pytest.mark.parametrize("row", [["a"], ["a", "b", "c"]])
def test_make_table_wrong_number_of_cells(row: list[str]) -> None:
    with pytest.raises(ValueError, match=r"zip\(\) argument"):
        make_table(["x", "y"], [row])


################################
#     Tests for make_panel     #
################################


def test_make_panel_wide_content() -> None:
    assert render_text(make_panel("abcdefgh", title="t")) == (
        "╭─ t ──────╮\n│ abcdefgh │\n╰──────────╯"
    )


def test_make_panel_long_title_is_not_truncated() -> None:
    assert "─ [a] long title ─" in render_text(make_panel("x", title="[a] long title"))


def test_make_panel_border_style() -> None:
    assert "\x1b[31m" in render_text(make_panel("x", title="t", border_style="red"), color=True)


####################################
#     Tests for log_renderable     #
####################################


def test_log_renderable(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    log_renderable(logging.getLogger("test"), "hello")
    assert caplog.messages == ["\nhello"]


def test_log_renderable_keeps_renderable(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    text = Text("hello")
    log_renderable(logging.getLogger("test"), text)
    assert vars(caplog.records[0])["renderable"] is text


def test_log_renderable_level_disabled(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)
    log_renderable(logging.getLogger("test"), "hello")
    assert caplog.messages == []


########################################
#     Tests for RichColorFormatter     #
########################################


def test_rich_color_formatter_terminal() -> None:
    formatter = RichColorFormatter(stream=Terminal())
    record = make_record(renderable=Text("x", style="red"))
    assert formatter.format(record) == "\n\x1b[31mx\x1b[0m"


def test_rich_color_formatter_does_not_mutate_record() -> None:
    record = make_record(renderable=Text("x", style="red"))
    RichColorFormatter(stream=Terminal()).format(record)
    assert record.getMessage() == "plain"


def test_rich_color_formatter_uses_formatter() -> None:
    base = logging.Formatter("%(levelname)s %(message)s")
    formatter = RichColorFormatter(base, stream=Terminal())
    assert formatter.format(make_record(renderable="x")) == "INFO \nx"


def test_rich_color_formatter_other_record() -> None:
    assert RichColorFormatter(stream=Terminal()).format(make_record()) == "plain"


def test_rich_color_formatter_not_terminal() -> None:
    formatter = RichColorFormatter(stream=io.StringIO())
    assert formatter.format(make_record(renderable=Text("x", style="red"))) == "plain"


def test_rich_color_formatter_no_color(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    formatter = RichColorFormatter(stream=Terminal())
    assert formatter.format(make_record(renderable=Text("x", style="red"))) == "plain"


def test_rich_color_formatter_default_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stderr", Terminal())
    record = make_record(renderable=Text("x", style="red"))
    assert RichColorFormatter().format(record) == "\n\x1b[31mx\x1b[0m"


####################################
#     Tests for color_displays     #
####################################


@pytest.fixture
def logger() -> logging.Logger:
    logger = logging.getLogger("test_color_displays")
    logger.handlers = [logging.StreamHandler(Terminal())]
    return logger


def test_color_displays(logger: logging.Logger) -> None:
    color_displays(logger)
    record = make_record(renderable=Text("x", style="red"))
    assert logger.handlers[0].format(record) == "\n\x1b[31mx\x1b[0m"


def test_color_displays_keeps_formatter(logger: logging.Logger) -> None:
    logger.handlers[0].setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    color_displays(logger)
    assert logger.handlers[0].format(make_record()) == "INFO plain"


def test_color_displays_other_handler() -> None:
    logger = logging.getLogger("test_color_displays_other_handler")
    handler = logging.NullHandler()
    logger.handlers = [handler]
    color_displays(logger)
    assert handler.formatter is None


def test_color_displays_root_logger(monkeypatch: pytest.MonkeyPatch) -> None:
    handler = logging.StreamHandler(Terminal())
    monkeypatch.setattr(logging.getLogger(), "handlers", [handler])
    color_displays()
    assert isinstance(handler.formatter, RichColorFormatter)
