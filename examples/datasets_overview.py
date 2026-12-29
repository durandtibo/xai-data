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

from xaidata.datasets import get_dataset_class, list_datasets
from xaidata.display import format_catalog
from xaidata.utils.table import format_table

if TYPE_CHECKING:
    from xaidata.core import DatasetInfo

logger: logging.Logger = logging.getLogger(__name__)


def make_dataset_overview(info: DatasetInfo) -> str:
    r"""Make the overview of a dataset from what it declares.

    Args:
        info: The declaration of the dataset.

    Returns:
        The name, the number of rows if it is declared, the targets and
            their tasks, the license, the source if it is declared and a
            table of the columns, on several lines.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> from examples.datasets_overview import make_dataset_overview
        >>> info = DatasetInfo(
        ...     name="toy", license="CC0 1.0", columns={"x": Column(pl.Int64, "numerical")}
        ... )
        >>> print(make_dataset_overview(info))
        === toy ===
        targets: none
        license: CC0 1.0
        column  type   column type  roles
        ------  -----  -----------  -----
        x       Int64  numerical

        ```
    """
    tasks = info.tasks
    targets = ", ".join(f"{name} ({tasks[name]})" for name in info.targets)
    rows = [
        [
            name,
            info.schema[name].base_type().__name__,
            str(column.type or ""),
            ", ".join(column.roles),
        ]
        for name, column in info.columns.items()
    ]
    return "\n".join(
        [
            f"=== {info.name} ===",
            *([] if info.num_rows is None else [f"rows: {info.num_rows:,}"]),
            f"targets: {targets or 'none'}",
            f"license: {info.license}",
            *([] if info.source is None else [f"source: {info.source}"]),
            format_table(["column", "type", "column type", "roles"], rows),
        ]
    )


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
    logger.info("Datasets (%d): %s", len(names), ", ".join(names))
    logger.info("\n%s", format_catalog())
    for name in names:
        logger.info("\n%s", make_dataset_overview(get_dataset_class(name).info))


if __name__ == "__main__":
    configure_colorlog_logging(level=logging.INFO)
    load_dotenv(".env")
    main()
