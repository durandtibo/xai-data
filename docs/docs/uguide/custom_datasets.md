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

To add a dataset, derive from `BaseDataset`, set `info` and `files` (at least one file), and
implement `read`, which builds the frame from the downloaded files. `xaidata.utils.csv.read_csv`
reads a delimited file, or its content in `bytes`, with the types of a schema. It has options for a
file without header (`has_header=False`, the schema then gives the columns in their order), for
another `separator` and for a text that means a missing value (`null_values`). `info` declares every
column of the frame, with its [column type](raw_data.md#column-types-and-tasks). A `categorical` or
`ordinal` column that is not `redundant` needs `levels` (a `pl.Enum` has them), written from the
lowest to the highest for an `ordinal` column, and a binary target a `positive_class`. For a column
with a large vocabulary, use a `pl.Enum` or the type `mixed`. The name has lowercase letters, digits
and underscores, the `filename` of a `RemoteFile` is a file name without directory, the files of a
dataset have different names and `sha256` is 64 hexadecimal characters:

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
...             "target": Column(pl.Int64, "categorical", levels=(0, 1), positive_class=1),
...         },
...     )
...     files = (RemoteFile("data.csv", url="https://example.com/data.csv", sha256="0" * 64),)
...
...     def read(self, paths):
...         return read_csv(paths["data.csv"], self.info.schema)
>>> register_dataset(MyDataset, exist_ok=True)

```

`info` is a `DatasetInfo`, `files` a tuple of `RemoteFile` (write `(file,)` for one file) and `read`
returns a `pl.DataFrame`, not a `LazyFrame`: a `TypeError` says what was expected otherwise.
`register_dataset` raises a `TypeError` for an object that is not a subclass of `BaseDataset` or
that does not implement `read`. Once registered, the dataset is used by its name with
`fetch_dataset`, listed by `list_datasets` and part of the catalog of `format_catalog()`, for as
long as the process runs.

The name of the Parquet file comes from `name`, `version` and the digests of `files`, not from the
class. So after `register_dataset(cls, exist_ok=True)`, a class that replaces another one with the
same three loads the file that the replaced class built, without any message. Give it another `name`
or `version`, or load it with `force=True`.

:warning: A dataset chooses the URLs that are downloaded and runs the Python code of `read`: only
use dataset classes from a source that you trust, see the
[security policy](https://github.com/durandtibo/xai-tabular-data/blob/main/SECURITY.md). To add a
dataset to `xaidata` itself, see the
[contributing guidelines](https://github.com/durandtibo/xai-tabular-data/blob/main/CONTRIBUTING.md).

## Rules for the datasets

A dataset of `xaidata` follows these rules, and a custom one can follow them too. Some of these
choices cannot be changed later without breaking the frame:

| Case                                                       | Rule                                                                                                                                                                                                                     |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| A marker of missing value that the `dtype` can hold        | It stays a value and is declared in `missing_codes` (`-9`, or `"?"` in a string column).                                                                                                                                 |
| A marker that the `dtype` cannot hold, or an empty field   | `read` makes it a null (for example a blank in a numeric column), and the docstring says so.                                                                                                                             |
| A source split in several files                            | The files are concatenated and the split is not kept. If a paper to reproduce needs it, the dataset gets a column `split` with the role `identifier`, decided when it is added, since adding it later changes the frame. |
| A source whose order has a meaning (such as a time series) | A column holds it, since the order of the source is not kept. It is decided when the dataset is added, like a `split` column.                                                                                            |
| Variants in one source (such as hourly and daily files)    | One dataset per variant, each with its `name`. They share `files` and a private reader.                                                                                                                                  |
| Columns that add up to the target                          | The role `leakage`.                                                                                                                                                                                                      |
| A file that `read_csv` cannot read                         | `read` calls `polars` directly, as Adult does, which strips spaces and a dot before the cast. An option enters `xaidata.utils` when a second dataset needs it.                                                           |
| A source that needs an account or credentials              | Not supported: a pinned URL cannot provide it.                                                                                                                                                                           |
