r"""Contain the overview of all the datasets, shown with ``rich``.

The license and the other information given here may be inaccurate or
out of date: check the original source, and that its terms allow your
use case.
"""

from __future__ import annotations

__all__ = ["make_overview", "show_overview"]

from typing import TYPE_CHECKING

import polars as pl
from rich.console import Console, Group
from rich.table import Table
from rich.text import Text

from xaidata.datasets.info import ColumnRole
from xaidata.datasets.raw import RawData
from xaidata.datasets.registry import get_dataset_class, list_datasets

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xaidata.datasets.base import BaseDataset


def make_overview(classes: Sequence[type[BaseDataset]] | None = None) -> Group:
    r"""Make the overview of datasets from what they declare.

    Nothing is downloaded or read. For each dataset, it gives its name,
    its numbers of rows, of features and of features with the
    ``leakage`` role and the task of each target, then, below the
    table, its license. The features are the columns that are not
    targets, identifiers, dates or free text.

    Args:
        classes: The dataset classes. ``None`` means the registered
            datasets, sorted by name.

    Returns:
        The overview, to print with a ``rich`` console.

    Example:
        ```pycon
        >>> from xaidata.datasets.overview import make_overview
        >>> overview = make_overview()

        ```
    """
    table = Table()
    table.add_column("dataset", overflow="fold")
    for header in ("rows", "features", "leaking"):
        table.add_column(header, justify="right")
    table.add_column("tasks", overflow="fold")
    licenses = []
    if classes is None:
        classes = [get_dataset_class(name) for name in list_datasets()]
    for cls in classes:
        info = cls.info
        # A frame without row has the columns, which is all that the types and tasks need.
        raw = RawData(pl.DataFrame(schema=info.schema), info)
        features = raw.feature_names()
        leaking = set(features) - set(raw.feature_names(exclude_roles=(ColumnRole.LEAKAGE,)))
        # ``Text`` is used so that brackets are not read as markup.
        table.add_row(
            Text(cls.check_info()),
            "" if info.num_rows is None else f"{info.num_rows:,}",
            str(len(features)),
            str(len(leaking)),
            Text(", ".join(f"{name}: {task}" for name, task in raw.tasks.items())),
        )
        # ``Text`` keeps the whole license, wrapped on the width of the console.
        licenses.append(Text(f"license of {info.name}: {info.license}"))
    return Group(
        Text("The licenses may be inaccurate or out of date: check the original sources."),
        table,
        *licenses,
    )


def show_overview(*, console: Console | None = None) -> None:
    r"""Print the overview of the registered datasets, see
    ``make_overview``.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        console: The ``rich`` console where the overview is printed.
            ``None`` means a new console on the standard output.

    Example:
        ```pycon
        >>> from io import StringIO
        >>> from rich.console import Console
        >>> from xaidata.datasets import show_overview
        >>> show_overview(console=Console(file=StringIO()))

        ```
    """
    console = console or Console()
    console.print(make_overview())
