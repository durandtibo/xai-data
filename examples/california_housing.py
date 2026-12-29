r"""Show how to use the California Housing dataset.

It loads the dataset, which is downloaded the first time, shows the
checks of its data, splits it and shows what a model has to do better
than: the error of always predicting the mean of the training target.

Run it from the root of the repository:

```shell
python examples/california_housing.py
```

The license and the other information about the dataset may be
inaccurate or out of date: check the original source, and that its terms
allow your use case.
"""

from __future__ import annotations

__all__ = ["compute_baseline_rmse", "compute_correlations", "main", "split_frame"]

import logging
from typing import TYPE_CHECKING

import polars as pl
from rich import get_console
from rich.table import Table

from xaidata.datasets import fetch_dataset
from xaidata.utils.rows import shuffle_rows

if TYPE_CHECKING:
    from pathlib import Path

    from rich.console import Console


def split_frame(frame: pl.DataFrame, *, seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    r"""Split a frame at random in 80% for training and 20% for testing.

    The rows of a ``RawData`` are sorted, so they are shuffled before
    they are sliced.

    Args:
        frame: The frame to split.
        seed: The seed of the shuffle.

    Returns:
        The training and the test frames.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from examples.california_housing import split_frame
        >>> train, test = split_frame(pl.DataFrame({"x": [1, 2, 3, 4, 5]}), seed=42)
        >>> (train.height, test.height)
        (4, 1)

        ```
    """
    shuffled = shuffle_rows(frame, seed=seed)
    size = int(0.8 * shuffled.height)
    return shuffled[:size], shuffled[size:]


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
    console: Console | None = None,
) -> None:
    r"""Run the example.

    Args:
        data_dir: The directory of the datasets, see ``get_data_dir``.
        download: If ``False``, nothing is downloaded.
        seed: The seed of the split.
        console: The ``rich`` console where the results are printed.
            ``None`` means the global ``rich`` console.

    Example:
        ```pycon
        >>> from examples.california_housing import main
        >>> main()  # doctest: +SKIP

        ```
    """
    console = console or get_console()
    raw = fetch_dataset("california_housing", data_dir=data_dir, download=download)
    # What was verified in the data: each check, if it passed and what was found.
    raw.check().show(console=console)
    # What the dataset declares: its size, targets, license, source and columns.
    raw.show_summary(console=console)

    target = raw.target_names[0]
    features = raw.feature_names()
    train, test = split_frame(raw.frame, seed=seed)
    console.print(
        f"{len(features)} features, {train.height:,} training rows, {test.height:,} test rows"
    )

    # Only the training rows are used to look at the data.
    table = Table("feature", f"correlation with {target}")
    for name, correlation in compute_correlations(train, features, target):
        table.add_row(name, f"{correlation:+.3f}")
    console.print(table)
    rmse = compute_baseline_rmse(train, test, target)
    console.print(f"baseline RMSE on the test rows: {rmse:.3f}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
