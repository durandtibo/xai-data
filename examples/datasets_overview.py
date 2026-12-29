r"""Show the list of the datasets and an overview of each one.

It shows the names of the datasets, a table that compares them, then,
for each dataset, its size, tasks, license, source and columns. It only
reads what the datasets declare: nothing is downloaded.

Run it from the root of the repository:

```shell
uv run python examples/datasets_overview.py
```

The license and the other information about the datasets may be
inaccurate or out of date: check the original sources, and that their
terms allow your use case.
"""

from __future__ import annotations

__all__ = []

import logging
from typing import TYPE_CHECKING

from coola.display.colorlog import configure_colorlog_logging
from dotenv import load_dotenv
from rich.console import Group

from xaidata.datasets import get_dataset_class, list_datasets, show_overview
from xaidata.utils.render import (
    color_displays,
    log_renderable,
    make_panel,
    make_table,
    render_text,
)

if TYPE_CHECKING:
    from rich.panel import Panel

    from xaidata.core import DatasetInfo

logger: logging.Logger = logging.getLogger(__name__)


def make_dataset_overview(info: DatasetInfo) -> str:
    r"""Make the overview of a dataset, as text without colours.

    Args:
        info: The declaration of the dataset, see
            ``build_dataset_overview``.

    Returns:
        The rendering of ``build_dataset_overview``, on several lines.

    Example:
        ```pycon
        >>> from examples.datasets_overview import make_dataset_overview
        >>> from xaidata.core import DatasetInfo
        >>> text = make_dataset_overview(DatasetInfo(name="toy", license="CC0 1.0"))

        ```
    """
    return render_text(build_dataset_overview(info))


def build_dataset_overview(info: DatasetInfo) -> Panel:
    r"""Build the overview of a dataset from what it declares.

    Args:
        info: The declaration of the dataset. Each column has a
            ``dtype``, as for a registered dataset.

    Returns:
        A box with the name of the dataset, its number of rows if it is
            declared, its targets and their tasks, its license, its
            source if it is declared and a table of its columns.

    Example:
        ```pycon
        >>> from examples.datasets_overview import build_dataset_overview
        >>> from xaidata.core import DatasetInfo
        >>> panel = build_dataset_overview(DatasetInfo(name="toy", license="CC0 1.0"))

        ```
    """
    tasks = info.tasks
    targets = ", ".join(
        f"{name} ({tasks[name]})" if name in tasks else name for name in info.targets
    )
    rows = [
        [name, info.schema[name].base_type().__name__, str(column.type), ", ".join(column.roles)]
        for name, column in info.columns.items()
    ]
    content = Group(
        *[
            *([] if info.num_rows is None else [f"rows: {info.num_rows:,}"]),
            f"targets: {targets or 'none'}",
            f"license: {info.license}",
            *([] if info.source is None else [f"source: {info.source}"]),
            make_table(["column", "type", "column type", "roles"], rows),
        ]
    )
    return make_panel(content, title=info.name or "dataset")


def main() -> None:
    r"""Run the example.

    The results are logged at the ``INFO`` level.

    Example:
        ```pycon
        >>> from examples.datasets_overview import main
        >>> main()

        ```
    """
    names = list_datasets()
    logger.info("%d datasets: %s", len(names), ", ".join(names))
    show_overview()
    for name in names:
        log_renderable(logger, build_dataset_overview(get_dataset_class(name).info))


if __name__ == "__main__":
    configure_colorlog_logging(level=logging.INFO)
    color_displays()
    load_dotenv(".env")
    main()
