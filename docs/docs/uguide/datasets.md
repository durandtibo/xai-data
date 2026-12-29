# Datasets

`xaidata.datasets` downloads real-world datasets. `fetch_dataset` downloads a dataset the first
time, saves it in a Parquet file, then reads that file. It returns a `RawData`: the source values in
a [`polars`](https://pola.rs) DataFrame (`frame`) and what is declared about the data (`info`, a
`DatasetInfo`): its `license`, `targets`, `columns`, `name`, `source` and `version`, to say which
data a result used. `source` is the page of the original source, where to check the license.
`raw.license` and `raw.target_names` are shortcuts. Two `RawData` are equal if their declarations
and frames are equal, and the representation of a `RawData` shows no value of the data.

The rows of a `RawData` are sorted by all its columns, the first column first, in ascending order
with the nulls first; an enum sorts in the order of its categories. So the same rows in any order
give equal objects. The order of the source is not kept, and this holds for a `RawData` that you
build too: do not rely on the order of the frame that you give. `xaidata.utils.rows.sort_rows` sorts
a frame in this order.

:warning: A sorted frame can be ordered by its target, so shuffle it before taking a split or a
batch in order. For example, the first 1000 rows of FICO HELOC are all `Good`.

`xaidata.utils.rows.shuffle_rows` shuffles the rows of a frame. The `seed` is required, and the same
frame and seed give the same order. It returns a frame, not a `RawData`, which would sort it again:

```pycon
>>> from xaidata.utils.rows import shuffle_rows
>>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP
>>> frame = shuffle_rows(raw.frame, seed=42)  # doctest: +SKIP

```

The files are stored in `~/.cache/xaidata/datasets`. To use another directory, set the argument
`data_dir`, the environment variable `XAI_DATA_DIR`, or this variable in a `.env` file of the
current working directory (the parent directories are not searched):

```text
XAI_DATA_DIR=~/data/xaidata
```

The argument has the priority over the environment variable, which has the priority over the
`.env` file. The `.env` file is read with [`python-dotenv`](https://pypi.org/project/python-dotenv/),
which the `dotenv` extra installs (`xaidata[dotenv]`). Without it, a `.env` file that contains
`XAI_DATA_DIR` raises an error, rather than being ignored, and the other `.env` files are not a
problem. The variables in a value, such as `${HOME}`, are not expanded, and only `XAI_DATA_DIR` is
read: the environment is not changed. A file downloaded from a URL is
checked against its SHA-256 digest, and `download=False` prevents any download. A download that
fails for a temporary reason, such as a timeout or a server error, is tried again twice.

An interactive session shows the progress of a download on the standard error, one bar per file.
Nothing is written to a pipe, a file or in CI, and `progress=False`
(in `fetch_dataset`, `fetch` and `download`) turns it off. In Jupyter, `rich` needs `ipywidgets` to show it.

The directory holds one Parquet file per dataset, named `data-v{version}-{key}.parquet`, where the
key comes from the SHA-256 digests of the files of the source, so a new file of the source is not
answered by an old Parquet file. `xaidata` deletes no file that an earlier version wrote: the old
Parquet files can be removed by hand. The files of the source are downloaded in a
temporary directory and deleted once converted, so a new version of the Parquet file of a dataset,
or a damaged one, needs the network again.

## Licenses and terms of use

:warning: The information that `xaidata` gives about a dataset (its license, source, terms of use and
description) is provided for convenience only. It may be inaccurate, incomplete or out of date, and
it is not legal advice. The original source is the reference: before you use a dataset, read its
current license, terms and documentation, and make sure that they allow your use case. The datasets
belong to their respective owners and are not covered by the license of `xaidata`.

This applies to the sections below and to the `license` of a `DatasetInfo`. A dataset with no
declared license is not free to use by default.

## Loading a dataset

`fetch_dataset` loads a dataset by its name, and `list_datasets` gives the names:

```pycon
>>> from xaidata.datasets import fetch_dataset, list_datasets
>>> "fico_heloc" in list_datasets()
True
>>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP

```

`show_overview` prints what every dataset declares, without downloading anything: its number of
rows and of features, its tasks, its license and its source:

```pycon
>>> from xaidata.datasets import show_overview
>>> show_overview()  # doctest: +SKIP

```

Each dataset also has a class, such as `FicoHelocDataset`, which `get_dataset_class` gives by its
name:

```pycon
>>> from xaidata.datasets import get_dataset_class
>>> get_dataset_class("fico_heloc").__name__
'FicoHelocDataset'

```

`show_summary` prints a summary of a dataset: its size, targets, tasks, license and source and, for each
column, its types, its numbers of nulls, of missing values (nulls and codes) and of distinct values,
and the range of the numbers and dates:

```pycon
>>> raw = fetch_dataset("compas")  # doctest: +SKIP
>>> raw.show_summary()  # doctest: +SKIP

```

## Column types and tasks

`raw.columns`, which is `raw.info.columns`, gives a `Column` for each column of the frame, in its order: its `dtype`, its `type`,
its `roles`, its `levels`, its `positive_class` and its `missing_codes`. Each feature of a dataset of
`xaidata` has a type, `categorical`, `ordinal`, `numerical` or `mixed`. The types are declared, not
guessed from the values: they are a judgement, to check like the rest of the information.

A feature is a column that is not a target and is not an identifier, a date, free text or a column
that gives the target away (`leakage`, see below).
`raw.feature_names` gives their names, and `types` keeps some types:

```pycon
>>> raw = fetch_dataset("compas")  # doctest: +SKIP
>>> raw.feature_names(types=("categorical",))  # doctest: +SKIP
>>> raw.frame.select(raw.feature_names(types=("ordinal",)))  # doctest: +SKIP

```

A binary column is `categorical`. A `mixed` column has values of more than one type, see the
dataset. `raw.tasks` gives the task of each target (`regression`, `binary_classification`,
`multiclass_classification` or `ordinal_regression`) and the `positive_class` of a column the
positive class of a binary target.

A `Column` refuses a declaration that contradicts itself: the levels of a `pl.Enum` are its
categories, the `levels` and `missing_codes` are values of the `dtype`, and `NaN` is not a code.
`roles`, `levels`, `missing_codes`, `types` and `exclude_roles` are tuples: a string or a list raises
a `TypeError`. A
`RawData` completes its `info` with a `Column` for each column of the frame and refuses a `dtype`
that is not the one of the frame. `raw.info.tasks` and `raw.info.feature_names` are the same as the
ones of `raw`. A `RawData` that you build declares only what its `DatasetInfo` says, so the other
columns are `unknown` and they have no task:

```pycon
>>> import polars as pl
>>> from xaidata.core import Column, DatasetInfo, RawData
>>> info = DatasetInfo(
...     license="CC0 1.0",
...     targets=("label",),
...     columns={
...         "age": Column(type="numerical"),
...         "label": Column(type="categorical", levels=(0, 1), positive_class=1),
...     },
... )
>>> raw = RawData(pl.DataFrame({"age": [20, 30], "label": [0, 1]}), info)
>>> raw.feature_names(types=("numerical",))
('age',)
>>> str(raw.tasks["label"])
'binary_classification'

```

## Column roles

A column can have roles: `identifier`, `date`, `text`, `leakage` (it gives the target away) and
`sensitive` (a personal attribute, such as the sex or the race).

`feature_names` leaves the `leakage` columns out: a model trained on them is meaningless, and its
explanation too. `include_leakage=True` keeps them, for example to reproduce an experiment that used
them. The frame has every column of the source in both cases. `exclude_roles` leaves more roles out;
it adds to what is left out, so it cannot bring the leaking columns back:

```pycon
>>> raw = fetch_dataset("compas")  # doctest: +SKIP
>>> len(raw.feature_names())  # doctest: +SKIP
19
>>> len(raw.feature_names(include_leakage=True))  # doctest: +SKIP
28
>>> features = raw.feature_names(exclude_roles=("sensitive",))  # doctest: +SKIP
>>> [name for name, c in raw.columns.items() if "sensitive" in c.roles]  # doctest: +SKIP

```

:warning: The roles are a judgement, like the types. A column without the `leakage` role can still
give the target away, and a column without the `sensitive` role can be a proxy of a sensitive
attribute.

## California Housing

The block groups of the 1990 California census, used for example by the
[NAM paper](https://arxiv.org/pdf/2004.13912). It has 20640 rows and 8 numerical features, and the
target `MedHouseVal` is the median house value in units of 100,000 dollars. It is downloaded from the
[archive](https://ndownloader.figshare.com/files/5976036) that
[scikit-learn](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)
uses, and some features are derived from the census values as scikit-learn does, so the frame is the
one of `fetch_california_housing`.

StatLib, the original host, declares no license, which does not mean that the data is free to use
or to redistribute.

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("california_housing")  # doctest: +SKIP
>>> raw.frame.shape  # doctest: +SKIP
(20640, 9)

```

## COMPAS

The defendants of Broward County (Florida) that ProPublica studied in
["Machine Bias"](https://github.com/propublica/compas-analysis), used for example by the
[NAM paper](https://arxiv.org/pdf/2004.13912). The frame has the 7214 rows and the columns of
`compas-scores-two-years.csv`, and the target is `two_year_recid`. No row is filtered and no
column is removed. Some columns, such as `is_recid`, give the target away: `feature_names` leaves
them out by default. The scores of the COMPAS tool have no role and stay features. The dates are
parsed: `dob` and the other date columns are `pl.Date`, and `c_jail_in` and `c_jail_out` are
`pl.Datetime`.

:warning: The data has sensitive attributes (`sex`, `race`) and the names and dates of birth of
real people, and it is known to be biased. Do not use a model trained on it to make decisions about
people.

ProPublica declares no license, which does not mean that the data is free to use or to
redistribute.

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("compas")  # doctest: +SKIP
>>> raw.frame.select("age", "sex", "priors_count", *raw.target_names).shape  # doctest: +SKIP
(7214, 4)

```

## Credit Card Fraud

The card transactions of European cardholders collected by the
[Machine Learning Group of ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), used for
example by the [NAM paper](https://arxiv.org/pdf/2004.13912). It has 284807 transactions, of which
492 are frauds, and 30 features: `Time`, `V1` to `V28` and `Amount`. The target `Class` is 1 for a
fraud. The file, about 150 MB, is downloaded from the
[copy that TensorFlow hosts](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv).

The data is under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/),
and its contents under the
[Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/).

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("credit_card_fraud")  # doctest: +SKIP
>>> raw.frame.shape  # doctest: +SKIP
(284807, 31)

```

## FICO HELOC

The credit score dataset of the
[FICO Explainable Machine Learning Challenge](https://community.fico.com/s/explainable-machine-learning-challenge),
used for example by [Chen and Zhang (2023)](https://arxiv.org/pdf/2301.07060). It has 10459
applications and 23 features. The target `RiskPerformance` is `Bad` or `Good`.

The data is downloaded from a
[public copy of the challenge data](https://github.com/5teffen/FICO-xML-Challenge), not from FICO.
The target is the first column, so the sorted rows start with all the `Good` applications.

No license is declared by the authors, which does not mean that the data is free to use or to
redistribute: check the terms of FICO.

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP
>>> raw.frame.shape  # doctest: +SKIP
(10459, 24)

```

The features use the special values -7 (condition not met), -8 (no usable trade or inquiry) and -9
(no bureau record) to say why a value is not available. They are the `missing_codes` of the columns, and
`replace_missing_values` replaces them by nulls in a new frame:

```pycon
>>> from xaidata.core import replace_missing_values
>>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP
>>> frame = replace_missing_values(raw)  # doctest: +SKIP

```

The rows of this frame are in the order of `raw.frame`, so they stay aligned with it.

The three codes become the same null, so the reason is lost. `ExternalRiskEstimate` also has codes:
if you use it as a regression target, drop the rows where it is null.

## Common interface

`xaidata.datasets` has the datasets and the functions to load them by name. What is needed to define
a dataset or to handle a `RawData`, such as `BaseDataset`, `Column` or `replace_missing_values`, is
in `xaidata.core`.

Each dataset is a `BaseDataset` with the methods `download`, `is_downloaded`, `load` (from the
disk only) and `fetch` (download if needed, then load), which return a `RawData`. If the Parquet
file of a dataset cannot be read (damaged, without permission, ...), or does not pass the checks
below, loading it raises a `RuntimeError` that names what failed. `force=True`, in `download`,
`fetch` or `fetch_dataset`, downloads the data and builds the file again. Nothing is built again
without it, and it cannot be used with `download=False`:

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("fico_heloc", force=True)  # doctest: +SKIP

```

Each dataset declares its columns and their types (`info.columns`), and the datasets of `xaidata`
their number of rows (`info.num_rows`). `download` does not save data that does not match them, that
has no row, that has a null or a `NaN` in a target or that has, in a column with `levels`, a value
that is not a level, a null or a code of a missing value, so a change of a source is reported
instead of being loaded. `load` reads the Parquet file and runs the same checks, the same way as
`check`, so it refuses exactly what `check` reports as failed. Every check runs, and the
error names each one that failed, with names, types and counts but no value of the data. The
categories of an enum can be values of the data, so the errors of `xaidata` count them instead of
showing them. The errors of `polars` quote values, so `download` replaces an error of `polars` in
`read` by a `RuntimeError` that gives its class only: call `read` on the files to see the message.

To add a dataset, derive from `BaseDataset`, set `info` and `files` (at least one file), and implement `read`, which
builds the frame from the downloaded files. `xaidata.utils.csv.read_csv` reads a CSV file with the
types of a schema. `info` needs a `name` and `columns`, each with its
`dtype`. The name has lowercase letters, digits and underscores, the `filename` of a `RemoteFile`
is a file name without directory, the files of a dataset have different names and `sha256` is 64
hexadecimal characters:

```pycon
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

## Checking a dataset

`check` says whether the data is the one that the dataset declares. It reads the Parquet file, so the
dataset has to be downloaded, and it downloads and writes nothing. `show` prints one line per check,
with a `✓` if it passed and a `✗` otherwise:

```pycon
>>> from xaidata.datasets import get_dataset_class
>>> report = get_dataset_class("fico_heloc")().check()  # doctest: +SKIP
>>> report.show()  # doctest: +SKIP
>>> report.passed  # doctest: +SKIP
True

```

A dataset that is not downloaded raises a `RuntimeError`, but data that does not pass raises
nothing: the report says what failed. A file that cannot be read gives a report with the failed
check `readable file` only. A damaged file can make `polars` print a panic message on the standard
error, and some corrupted files abort the process, which Python cannot catch. `report.results` has the `name`, `passed` and `detail` of each check, and
`report.raise_if_failed()` raises an error that names every failed check.

| Check                  | Passes if                                                                              |
| ---------------------- | -------------------------------------------------------------------------------------- |
| readable file          | the Parquet file can be read (only for the `check` and `load` of a dataset)            |
| rows                   | there is at least one row, and `info.num_rows` rows if it is declared                  |
| number of columns      | the frame has as many columns as `info.columns`                                        |
| column names and order | the names are the ones of `info.columns`, in their order                               |
| column types           | each declared column is present with its `dtype`                                       |
| targets                | each target is present, without null and without `NaN`                                 |
| levels                 | each column with `levels` is present, with no value outside them and the missing codes |

`raw.check()` runs the same checks, except `readable file`, on a frame that is already in memory,
for example after a change in place. For a `RawData` that you build, the `info` is completed from
the frame, so only what you declared is really verified:

```pycon
>>> import polars as pl
>>> from xaidata.core import Column, DatasetInfo, RawData
>>> info = DatasetInfo(license="CC0 1.0", columns={"label": Column(levels=(0, 1))})
>>> raw = RawData(pl.DataFrame({"label": [0, 2]}), info)
>>> report = raw.check()
>>> report.passed
False
>>> [result.detail for result in report.results if not result.passed]
['label: 1 values outside the levels (0, 1)']

```

## Properties

`xaidata` downloads popular tabular datasets used in explainable AI papers, and returns each one as
its source gives it, in a canonical row order, with what is declared about its columns. These are the properties that the
package is designed to keep:

| Property                 | Statement                                                                                                                                                                           | Enforced by                        |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| Raw                      | The values are the ones of the source. A derived column exists only if it is what the dataset is known as.                                                                          | `read`, the pinned fingerprints    |
| Canonical order          | The rows of a `RawData` are sorted by all its columns, so the same rows in any order give equal objects.                                                                            | `RawData`                          |
| Reproducible shuffle     | A random order comes from an explicit seed only: the same data and seed give the same order.                                                                                        | `shuffle_rows`                     |
| One name, one frame      | A dataset name and version give one frame. Sources that give different rows are different datasets.                                                                                 | cache name, `RawData`              |
| Pinned                   | **Every** downloaded file is checked against a SHA-256 digest written in `xaidata` or in the user's class.                                                                          | `RemoteFile`, `download_file`      |
| Contained                | Nothing is written outside the data directory, whatever the name of a dataset or of a file.                                                                                         | `DatasetInfo`, `RemoteFile`        |
| Declared, not guessed    | Types, roles, levels, positive classes and missing codes are written in the code. A column that declares nothing is `unknown`.                                                      | `Column`                           |
| Declared once            | Everything about a column is in its `Column`, and everything derived from it (features, tasks, levels) is computed by one implementation.                                           | `Column`, `DatasetInfo`            |
| Consistent declarations  | A declaration that contradicts itself or its frame raises when it is created, not later and never silently.                                                                         | `Column`, `DatasetInfo`, `RawData` |
| One set of checks        | What `download` and `load` refuse is exactly what `check` reports as failed.                                                                                                        | `check_frame`                      |
| Verifiable               | A user can ask at any time whether the data passes the checks, and gets one line per check, passed or failed. Asking changes nothing and raises nothing for bad data.               | `check`                            |
| Complete report          | A failure does not hide another one: every check runs, and a check that cannot run fails.                                                                                           | `check_frame`                      |
| No value shown           | A check report, its error and a `repr` give names, types and counts, never a value of the data.                                                                                     | review, tests                      |
| Cross-checked sources    | When a dataset has several independent sources, a weekly test says if they still give the same data.                                                                                | `tests/downloads/`                 |
| Offline after download   | A downloaded dataset is loaded and checked without the network, and `download=False` never uses it.                                                                                 | `BaseDataset`                      |
| No partial file          | The Parquet file is moved in place once complete and checked.                                                                                                                       | `BaseDataset`                      |
| Parquet only             | The data directory holds Parquet files. The files of the source are deleted once converted.                                                                                         | `BaseDataset`                      |
| Visible downloads        | An interactive session shows the progress on the standard error. Logs and pipes get nothing, and `progress=False` turns it off.                                                     | `download_file`                    |
| Immutable declarations   | `DatasetInfo`, `Column` and the check reports are frozen, and the columns are a read-only mapping.                                                                                  | dataclasses, `FrozenDict`          |
| Light                    | Importing the package imports no optional library, and a plain install loads **every** dataset.                                                                                     | lazy imports, package checks       |
| Extensible               | A new dataset is one class with `info`, `files` and `read`. It gets `check` for free, and once registered it works with `fetch_dataset`, `list_datasets` and `show_overview`.       | `BaseDataset`, the registry        |
| Separated                | What builds a dataset is in `core`, the datasets are in `datasets`, and `core` never imports `datasets`.                                                                            | import-linter                      |
| Early, clear errors      | A wrong class or object fails before any download. An error names the dataset, the column and what to do.                                                                           | constructors                       |
| Documented configuration | The data directory comes from the argument, else `XAI_DATA_DIR`, else the `.env` file of the current directory, else the default. Reading the file changes nothing in `os.environ`. | `get_data_dir`                     |
| Honest about licenses    | `license` states only what the source declares, and the user is **given the page of the original source** to check it.                                                              | `DatasetInfo`, integration tests   |

Not guaranteed:

- **The correctness of the declarations.** Types and roles are a judgement.
- **The values of a file on the disk.** `load` and `check` verify the shape, the columns, the types,
  the targets and the levels. A changed value that keeps them is not seen; `force=True`
  builds the file again from the pinned source. Anyone who can write in the data directory (or in a
  `.env` file that points to it) chooses what is loaded.
- **That a second source is right.** Two sources that agree can both be copies of one wrong file.
  COMPAS has no second source.
- **The availability of a source.** A file that moves or changes makes the download fail.
- **The immutability of the frame.** `RawData` does not protect it.
- **The order of the source.** It is not kept.
- **Splits, encodings and tensors.** They depend on the model and the experiment.
