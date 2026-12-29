r"""Download the datasets, then show their catalog, their status and an
overview of each one.

It downloads the datasets that are not already in the data directory,
then displays, with ``rich``, a catalog that compares them and their
status on the disk, then, for each dataset, the overview of what it
declares, the report of the checks of its data and its summary.

Run it from the root of the repository, with the ``dev`` dependency
group, which ``uv run`` installs by default and which has ``rich``. The
data directory is given by ``XAI_DATA_DIR``, which must be set in the
environment or in a ``.env`` file of the current working directory:

.. code-block:: shell

    XAI_DATA_DIR=~/data/xaidata uv run python examples/datasets_overview.py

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
from xaidata.datasets import download_datasets, get_dataset_class, list_datasets
from xaidata.display import (
    print_catalog,
    print_check_report,
    print_overview,
    print_status,
    print_summary,
)

if TYPE_CHECKING:
    from pathlib import Path

    from rich.console import Console

    from xaidata.core import BaseDataset

logger: logging.Logger = logging.getLogger(__name__)


def show_dataset(dataset: BaseDataset, *, console: Console | None = None) -> None:
    r"""Display the report of the checks and the summary of a dataset, if
    it is on the disk.

    Nothing is downloaded, and nothing is shown for a dataset that is not
    on the disk. The summary is not shown if a check failed.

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
        return
    report = dataset.check()
    print_check_report(report, console=console)
    if report.passed:
        print_summary(dataset.load(), console=console)


def main(*, data_dir: Path | str, console: Console | None = None) -> None:
    r"""Run the example.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.
            The datasets that are not in it are downloaded.
        console: The console to write to. ``None`` means the current
            console of ``rich``.

    Example:
        ```pycon
        >>> from io import StringIO
        >>> from tempfile import TemporaryDirectory
        >>> from rich.console import Console
        >>> from examples.datasets_overview import main
        >>> with TemporaryDirectory() as directory:
        ...     main(data_dir=directory, console=Console(file=StringIO()))  # doctest: +SKIP
        ...

        ```
    """
    print_catalog(console=console)
    download_datasets(data_dir=data_dir)
    print_status(data_dir=data_dir, console=console)
    for name in list_datasets():
        cls = get_dataset_class(name)
        print_overview(cls.info, console=console)
        show_dataset(cls(data_dir=data_dir), console=console)


if __name__ == "__main__":
    configure_colorlog_logging(level=logging.INFO)
    load_dotenv(".env")
    main(data_dir=os.environ[DATA_DIR_ENV_VAR])
