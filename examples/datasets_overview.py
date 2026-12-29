r"""Show the catalog of the datasets and the ones that are on the disk.

It displays, with ``rich``, a catalog that compares the datasets, then,
for each dataset that is already in the data directory, the report of the
checks of its data and its summary. The other datasets are only named.
Nothing is downloaded.

Run it from the root of the repository, with the ``dev`` dependency
group, which ``uv run`` installs by default and which has ``rich``. The
data directory is given by ``XAI_DATA_DIR``, in the environment or in a
``.env`` file of the current working directory. Without it, only the
catalog is shown:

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
import os
from typing import TYPE_CHECKING

from coola.display.colorlog import configure_colorlog_logging
from dotenv import load_dotenv

from xaidata.core.data_dir import DATA_DIR_ENV_VAR
from xaidata.datasets import get_dataset_class, list_datasets
from xaidata.display import print_catalog, print_check_report, print_summary

if TYPE_CHECKING:
    from pathlib import Path

    from rich.console import Console

    from xaidata.core import BaseDataset

logger: logging.Logger = logging.getLogger(__name__)


def show_dataset(dataset: BaseDataset, *, console: Console | None = None) -> None:
    r"""Display the report of the checks and the summary of a dataset, if
    it is on the disk.

    Nothing is downloaded. A dataset that is not on the disk is only
    named, in a log message at the ``INFO`` level. The summary is not
    shown if a check failed.

    Args:
        dataset: The dataset.
        console: The console to write to. ``None`` means the current
            console of ``rich``.

    Example:
        ```pycon
        >>> from tempfile import TemporaryDirectory
        >>> from examples.datasets_overview import show_dataset
        >>> from xaidata.datasets import get_dataset_class
        >>> with TemporaryDirectory() as directory:
        ...     show_dataset(get_dataset_class("fico_heloc")(data_dir=directory))
        ...

        ```
    """
    if not dataset.is_downloaded():
        logger.info("Dataset %r is not downloaded: %s", dataset.info.name, dataset.cache_path)
        return
    report = dataset.check()
    print_check_report(report, console=console)
    if report.passed:
        print_summary(dataset.load(), console=console)


def main(*, data_dir: Path | str | None = None, console: Console | None = None) -> None:
    r"""Run the example.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.
            If it is ``None`` and ``XAI_DATA_DIR`` is not set, only the
            catalog is shown.
        console: The console to write to. ``None`` means the current
            console of ``rich``.

    Example:
        ```pycon
        >>> from io import StringIO
        >>> from tempfile import TemporaryDirectory
        >>> from rich.console import Console
        >>> from examples.datasets_overview import main
        >>> with TemporaryDirectory() as directory:
        ...     main(data_dir=directory, console=Console(file=StringIO()))
        ...

        ```
    """
    print_catalog(console=console)
    if data_dir is None and not os.environ.get(DATA_DIR_ENV_VAR):
        logger.info("Set %s to also show the datasets on the disk", DATA_DIR_ENV_VAR)
        return
    for name in list_datasets():
        show_dataset(get_dataset_class(name)(data_dir=data_dir), console=console)


if __name__ == "__main__":
    configure_colorlog_logging(level=logging.INFO)
    load_dotenv(".env")
    main()
