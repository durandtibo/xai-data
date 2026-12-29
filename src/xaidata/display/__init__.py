r"""Contain the displays of the datasets and of their checks.

The ``format_*`` functions return plain text: they need no optional
library, write nothing and log nothing.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.

Example:
    ```pycon
    >>> from xaidata.display import format_catalog
    >>> text = format_catalog()

    ```
"""

from __future__ import annotations

__all__ = ["format_catalog", "format_check_report", "format_summary"]

from xaidata.display.text import format_catalog, format_check_report, format_summary
