r"""Contain the rendering of the displays with ``rich``.

A display is logged as plain text, so that it can be kept in a file. The
record also carries what was rendered, so that ``RichColorFormatter``
can render it again with colours for a terminal.
"""

from __future__ import annotations

__all__ = [
    "RichColorFormatter",
    "color_displays",
    "log_renderable",
    "make_panel",
    "make_table",
    "render_text",
]

import copy
import io
import logging
import os
import sys
from typing import TYPE_CHECKING

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence
    from typing import TextIO

    from rich.console import RenderableType

# Wide enough that nothing is wrapped or truncated. The boxes and the tables do not expand, so they
# are as wide as their content.
_WIDTH = 10_000


def render_text(renderable: RenderableType, *, color: bool = False) -> str:
    r"""Render an object of ``rich`` as a string.

    The result does not depend on the size or the type of the terminal.
    The brackets of a string are not read as markup.

    Args:
        renderable: The object to render, for example a table.
        color: If ``True``, the string has the ANSI codes of the colours
            and the styles.

    Returns:
        The rendering, without trailing spaces and line breaks.

    Example:
        ```pycon
        >>> from xaidata.utils.render import render_text
        >>> render_text("[a] b")
        '[a] b'

        ```
    """
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        width=_WIDTH,
        height=25,
        force_terminal=color,
        force_jupyter=False,
        force_interactive=False,
        color_system="standard" if color else None,
        legacy_windows=False,
        markup=False,
        emoji=False,
        highlight=False,
    )
    console.print(renderable)
    return "\n".join(line.rstrip() for line in buffer.getvalue().rstrip().split("\n"))


def make_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str | Text]],
    *,
    right: Collection[str] = (),
) -> Table:
    r"""Make a table of ``rich``.

    The line breaks of a cell are escaped, so a row is always on one
    line. A cell of type ``Text`` keeps its style and is not escaped.

    Args:
        headers: The name of each column.
        rows: The cells of each row, one per column.
        right: The headers of the columns aligned on the right. The other
            ones are aligned on the left.

    Returns:
        The table.

    Raises:
        ValueError: if a row does not have one cell per column.

    Example:
        ```pycon
        >>> from xaidata.utils.render import make_table, render_text
        >>> text = render_text(make_table(["name", "rows"], [["a", "5"]], right=["rows"]))

        ```
    """
    table = Table(box=box.SIMPLE_HEAD)
    for header in headers:
        table.add_column(Text(header), justify="right" if header in right else "left")
    for row in rows:
        cells = [
            cell if isinstance(cell, Text) else Text(cell.replace("\r", "\\r").replace("\n", "\\n"))
            for _, cell in zip(headers, row, strict=True)
        ]
        table.add_row(*cells)
    return table


def make_panel(content: RenderableType, *, title: str, border_style: str = "none") -> Panel:
    r"""Make a box with a title around an object of ``rich``.

    The box is as wide as its content or its title, so the title is not
    truncated.

    Args:
        content: The object in the box.
        title: The title of the box.
        border_style: The style of the border, for example ``"red"``.

    Returns:
        The box.

    Example:
        ```pycon
        >>> from xaidata.utils.render import make_panel, render_text
        >>> print(render_text(make_panel("x", title="a title")))
        ╭─ a title ─╮
        │ x         │
        ╰───────────╯

        ```
    """
    panel = Panel(
        content, title=Text(title), title_align="left", border_style=border_style, expand=False
    )
    console = Console(width=_WIDTH, height=25, markup=False, emoji=False)
    # A border and a space on each side of the title and of the content.
    panel.width = max(console.measure(content).maximum, Text(title).cell_len + 2) + 4
    return panel


def log_renderable(logger: logging.Logger, renderable: RenderableType) -> None:
    r"""Log an object of ``rich`` as one record, at the ``INFO`` level.

    The message is the rendering without colours, on new lines. The
    record keeps the object in its ``renderable`` attribute, for
    ``RichColorFormatter``.

    Args:
        logger: The logger.
        renderable: The object to log.

    Example:
        ```pycon
        >>> import logging
        >>> from xaidata.utils.render import log_renderable
        >>> log_renderable(logging.getLogger("example"), "hello")

        ```
    """
    if logger.isEnabledFor(logging.INFO):
        logger.info("\n%s", render_text(renderable), extra={"renderable": renderable})


class RichColorFormatter(logging.Formatter):
    r"""Format the displays with colours, for the handlers of a terminal.

    Another formatter does the formatting. Only the records of
    ``log_renderable`` are changed, and only for this formatter: the
    other handlers keep the text without colours. No colour is added if
    ``stream`` is not a terminal or if the ``NO_COLOR`` environment
    variable is not empty.

    Args:
        formatter: The formatter of the records. ``None`` gives the
            default one of ``logging``.
        stream: The stream of the handler. ``None`` means
            ``sys.stderr``, the default of ``logging.StreamHandler``.

    Example:
        ```pycon
        >>> import logging
        >>> from xaidata.utils.render import RichColorFormatter
        >>> handler = logging.StreamHandler()
        >>> handler.setFormatter(RichColorFormatter(logging.Formatter("%(message)s")))

        ```
    """

    def __init__(
        self, formatter: logging.Formatter | None = None, *, stream: TextIO | None = None
    ) -> None:
        super().__init__()
        self._formatter = logging.Formatter() if formatter is None else formatter
        self._stream = sys.stderr if stream is None else stream

    def format(self, record: logging.LogRecord) -> str:
        renderable = getattr(record, "renderable", None)
        if renderable is not None and self._stream.isatty() and not os.environ.get("NO_COLOR"):
            # A copy, so that the other handlers do not get the colours.
            record = copy.copy(record)
            record.msg = "\n%s"
            record.args = (render_text(renderable, color=True),)
        return self._formatter.format(record)


def color_displays(logger: logging.Logger | None = None) -> None:
    r"""Add colours to the displays of the terminal handlers of a logger.

    The formatter of each ``StreamHandler`` is wrapped in a
    ``RichColorFormatter``. A handler that does not write to a terminal,
    such as a ``FileHandler``, keeps the text without colours.

    Args:
        logger: The logger. ``None`` means the root logger.

    Example:
        ```pycon
        >>> import logging
        >>> from xaidata.utils.render import color_displays
        >>> color_displays(logging.getLogger("example"))

        ```
    """
    for handler in (logging.getLogger() if logger is None else logger).handlers:
        if isinstance(handler, logging.StreamHandler):
            handler.setFormatter(RichColorFormatter(handler.formatter, stream=handler.stream))
