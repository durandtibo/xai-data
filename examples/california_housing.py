r"""Show how to use the California Housing dataset.

It loads the dataset, which is downloaded the first time, shows the
checks of its data, splits it and shows what a model has to do better
than: the error of always predicting the mean of the training target.

Run it from the root of the repository, with the ``dev`` dependency
group, which ``uv run`` installs by default. The data directory is given
by ``XAI_DATA_DIR``, in the environment or in a ``.env`` file of the
current working directory:

```shell
uv run python examples/california_housing.py
```

The license and the other information about the dataset may be
inaccurate or out of date: check the original source, and that its terms
allow your use case.
"""

from __future__ import annotations

__all__ = []

import logging
from typing import TYPE_CHECKING

import polars as pl
from coola.display.colorlog import configure_colorlog_logging
from dotenv import load_dotenv

from xaidata.datasets import fetch_dataset
from xaidata.display import format_check_report, format_summary
from xaidata.utils.rows import split_frame
from xaidata.utils.table import format_table

if TYPE_CHECKING:
    from pathlib import Path

logger: logging.Logger = logging.getLogger(__name__)


def compute_correlations(
    frame: pl.DataFrame, features: tuple[str, ...], target: str
) -> list[tuple[str, float]]:
    r"""Compute the correlation of each feature with the target.

    Args:
        frame: The frame with the features and the target.
        features: The names of the features.
        target: The name of the target.

    Returns:
        The names and the Pearson correlations, the strongest first.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from examples.california_housing import compute_correlations
        >>> frame = pl.DataFrame({"a": [3.0, 2.0, 1.0], "y": [1.0, 2.0, 3.0]})
        >>> compute_correlations(frame, ("a",), "y")
        [('a', -1.0)]

        ```
    """
    values = frame.select(pl.corr(name, target).alias(name) for name in features).row(0, named=True)
    return sorted(values.items(), key=lambda item: abs(item[1]), reverse=True)


def compute_baseline_rmse(train: pl.DataFrame, test: pl.DataFrame, target: str) -> float:
    r"""Compute the error of always predicting the mean of the training
    target.

    Args:
        train: The training frame.
        test: The test frame.
        target: The name of the target.

    Returns:
        The root mean squared error on the test frame.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from examples.california_housing import compute_baseline_rmse
        >>> train = pl.DataFrame({"y": [1.0, 3.0]})
        >>> compute_baseline_rmse(train, pl.DataFrame({"y": [5.0]}), "y")
        3.0

        ```
    """
    mean = train[target].mean()
    return test.select(((pl.col(target) - mean) ** 2).mean().sqrt()).item()


def main(
    *,
    data_dir: Path | str | None = None,
    download: bool = True,
    seed: int = 42,
) -> None:
    r"""Run the example.

    The results are logged at the ``INFO`` level.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.
        download: If ``False``, nothing is downloaded.
        seed: The seed of the split.

    Example:
        ```pycon
        >>> from examples.california_housing import main
        >>> main()  # doctest: +SKIP

        ```
    """
    raw = fetch_dataset("california_housing", data_dir=data_dir, download=download)
    # What was verified in the data: each check, if it passed and what was found.
    logger.info("\n%s", format_check_report(raw.check()))
    # What the dataset declares: its size, targets, license, source and columns.
    logger.info("\n%s", format_summary(raw))

    target = raw.target_names[0]
    features = raw.feature_names()
    # 80% of the rows for training and the rest for testing.
    train_size = int(0.8 * raw.frame.height)
    train, test = split_frame(raw.frame, [train_size, raw.frame.height - train_size], seed=seed)
    logger.info(
        "%d features, %s training rows, %s test rows",
        len(features),
        f"{train.height:,}",
        f"{test.height:,}",
    )

    # Only the training rows are used to look at the data.
    rows = [
        [name, f"{correlation:+.3f}"]
        for name, correlation in compute_correlations(train, features, target)
    ]
    logger.info("\n%s", format_table(["feature", f"correlation with {target}"], rows))
    logger.info("Baseline RMSE on the test rows: %.3f", compute_baseline_rmse(train, test, target))


if __name__ == "__main__":
    configure_colorlog_logging(level=logging.INFO)
    load_dotenv(".env")
    main()
