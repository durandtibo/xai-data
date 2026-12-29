# Custom datasets

`xaidata.datasets` has the datasets and the functions to load them by name. What is needed to define
a dataset or to handle a `RawData`, such as `BaseDataset`, `Column` or `replace_missing_values`, is
in `xaidata.core`.

## Common interface

Each dataset is a `BaseDataset` with these methods:

- `download` downloads the data and saves it in its Parquet file, if the file does not exist.
- `is_downloaded` says if the Parquet file exists.
- `load` reads the file, without downloading, and returns a `RawData`.
- `fetch` downloads if needed, then returns the `RawData` of `load`.
- `check` reports whether the data of the file is the one declared, see
  [Checking a dataset](checking.md).

## Adding a dataset

To add a dataset, derive from `BaseDataset`, set `info` and `files` (at least one file), and implement `read`, which
builds the frame from the downloaded files. `xaidata.utils.csv.read_csv` reads a CSV file with the
types of a schema. `info` declares every column of the frame. The name has lowercase letters, digits and underscores, the `filename` of a `RemoteFile`
is a file name without directory, the files of a dataset have different names and `sha256` is 64
hexadecimal characters:

```pycon
>>> import polars as pl
>>> from xaidata.core import BaseDataset, Column, DatasetInfo, RemoteFile
>>> from xaidata.datasets import register_dataset
>>> from xaidata.utils.csv import read_csv
>>> class MyDataset(BaseDataset):
...     info = DatasetInfo(
...         name="my_dataset",
...         license="CC BY 4.0",
...         targets=("target",),
...         columns={
...             "x": Column(pl.Float64, "numerical"),
...             "target": Column(pl.Int64, "categorical", levels=(0, 1)),
...         },
...     )
...     files = (RemoteFile("data.csv", url="https://example.com/data.csv", sha256="0" * 64),)
...
...     def read(self, paths):
...         return read_csv(paths["data.csv"], self.info.schema)
>>> register_dataset(MyDataset, exist_ok=True)

```

`register_dataset` raises a `TypeError` for an object that is not a subclass of `BaseDataset` or that
does not implement `read`. Once registered, the dataset is used by its name with `fetch_dataset`, listed by `list_datasets` and
shown by `show_overview`, for as long as the process runs.

:warning: A dataset chooses the URLs that are downloaded and runs the Python code of `read`: only
use dataset classes from a source that you trust, see the
[security policy](https://github.com/durandtibo/xai-tabular-data/blob/main/SECURITY.md). To add a
dataset to `xaidata` itself, see the
[contributing guidelines](https://github.com/durandtibo/xai-tabular-data/blob/main/CONTRIBUTING.md).
