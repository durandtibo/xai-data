# Datasets

`xaidata.datasets` downloads real-world datasets. `fetch_dataset` downloads a dataset the first
time, saves it in a Parquet file, then reads that file. It returns a `RawData`: the source values in
a [`polars`](https://pola.rs) DataFrame (`frame`) and what is declared about the data (`info`, a
`DatasetInfo`): its `license`, `targets`, `columns`, `num_rows`, `name`, `source` and `version`. The
name and version say which data a result used. `source` is the page of the original source, where to check the license.
What is declared is read on
`raw.info`, and `raw.target_names` and `raw.feature_names` select columns of `raw.frame`. Two `RawData` are equal if their declarations
and frames are equal, and the representation of a `RawData` shows no value of the data.

The columns of a `RawData` are sorted by their name, compared by code points: uppercase letters come
before lowercase ones, and `V10` before `V2`. Then the rows are sorted by all the columns, the first
column first, in ascending order with the nulls first and `NaN` after the other numbers; an enum sorts in the order of its categories.
So the same data in any order of columns and rows gives equal objects. The orders of the source are
not kept, and this holds for a `RawData` that you build too: do not rely on the order of the frame
that you give. `xaidata.utils.columns.sort_columns` and `xaidata.utils.rows.sort_rows` sort a frame
in these orders. Select a column by its name, not by its position.

`raw.info.columns` is in the same order of names, and so are the columns of the Parquet file of a
dataset.

:warning: A sorted frame can be ordered by its target, so shuffle it before taking a split or a
batch in order. For example, the rows of California Housing are sorted by `AveBedrms`.

`xaidata.utils.rows.shuffle_rows` shuffles the rows of a frame. The `seed` is required, and the same
frame and seed give the same order. It returns a frame, not a `RawData`, which would sort it again:

```pycon
>>> from xaidata.utils.rows import shuffle_rows
>>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP
>>> frame = shuffle_rows(raw.frame, seed=42)  # doctest: +SKIP

```

## Splitting a dataset

`xaidata` makes no protocol of split: papers use different ones (holdout, k-fold, stratified, by
time), and other libraries support them. For a random holdout split, `split_frame` shuffles the rows
with a seed, then slices them in parts of the given sizes:

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> from xaidata.utils.rows import split_frame
>>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP
>>> size = int(0.8 * raw.frame.height)  # doctest: +SKIP
>>> train, test = split_frame(raw.frame, [size, raw.frame.height - size], seed=42)  # doctest: +SKIP

```

This split is not stratified, which matters for a rare class: only 492 of the 284807 transactions of
Credit Card Fraud are frauds.

Some datasets have duplicated rows, which are values of their source: Credit Card Fraud has 1,081
copies and FICO HELOC 587, and `show_summary` counts them. A random split can put copies of a row in
both the train and the test sets, so the test error is then measured partly on rows seen in
training. Nothing is removed by default, because papers report results on all the rows. Drop the
copies before the split if this matters for your experiment:

```pycon
>>> frame = raw.frame.unique(maintain_order=True)  # doctest: +SKIP

```

## Where the files are stored

The files are stored in the data directory, in one subdirectory per dataset, named after it. There
is no default directory: set the argument `data_dir` or the environment variable `XAI_DATA_DIR`.
Otherwise, loading a dataset raises a `ValueError`. The argument has the priority over the
environment variable. The examples of this page that give no `data_dir` expect `XAI_DATA_DIR` to be
defined.

No `.env` file is read automatically. To define `XAI_DATA_DIR` in a `.env` file:

```text
XAI_DATA_DIR=~/data/xaidata
```

install [`python-dotenv`](https://pypi.org/project/python-dotenv/), which `xaidata` does not depend
on (in a clone of the repository, the `dev` dependency group installs it), and load the file before
the datasets:

```pycon
>>> from dotenv import load_dotenv
>>> load_dotenv(".env")  # doctest: +SKIP

```

It loads all the variables of the file in the environment. A variable that is already in the
environment is kept, unless `override=True`. Give the path: without it, `load_dotenv` does not
necessarily read the file of the current working directory.

A file downloaded from a URL is
checked against its SHA-256 digest, and `download=False` prevents any download. A download that
fails for a temporary reason, such as a timeout or a server error, is tried again twice.

`xaidata` reports with the standard `logging` module. At the `INFO` level, it logs:

- the URL and the destination of each download, and the size and duration of the saved file,
- whether a dataset is already in the cache or has to be built, and the path of its Parquet file,
- the reading, checking, saving and loading of the data, with its number of rows and columns,
- the output of `show`, `show_summary` and `show_overview`.

A failed download attempt that is tried again is logged at the `WARNING` level, so it is shown even
if `logging` is not configured. The `DEBUG` level adds where the data directory comes from, the verified digests, the number of
checks that passed and the registered datasets. The user information and the query of a URL, which
can hold a secret, are not logged.

Nothing else is shown until `logging` is configured, for example with:

```pycon
>>> import logging
>>> logging.basicConfig(level=logging.INFO)

```

The directory of a dataset holds its Parquet file, named `data-v{version}-{key}.parquet`, where the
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

`show_overview` logs what every dataset declares, without downloading anything: its number of
rows, of features (the ones of `feature_names`) and of columns that give the target away, its tasks,
its license and its source:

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

`show_summary` logs a summary of a dataset: its size, number of duplicated rows, targets, tasks, license and source and, for each
column, its types, its numbers of nulls, of missing values (nulls and codes) and of distinct values,
and the range of the numbers and dates:

```pycon
>>> raw = fetch_dataset("compas")  # doctest: +SKIP
>>> raw.show_summary()  # doctest: +SKIP

```

## Column types and tasks

`raw.info.columns` gives a `Column` for each column of the frame, in its order: its `dtype`, its `type`,
its `roles`, its `levels`, its `positive_class` and its `missing_codes`. Each feature of a dataset of
`xaidata` has a type, `categorical`, `ordinal`, `numerical` or `mixed`. The types are declared, not
guessed from the values: they are a judgement, to check like the rest of the information.

A feature is a column that is not a target and is not an identifier, a date, free text, a redundant
column or a column that gives the target away (`leakage`, see below).
`raw.feature_names` gives their names, and `types` keeps some types:

```pycon
>>> raw = fetch_dataset("compas")  # doctest: +SKIP
>>> raw.feature_names(types=("categorical",))  # doctest: +SKIP
>>> raw.frame.select(raw.feature_names(types=("ordinal",)))  # doctest: +SKIP

```

A binary column is `categorical`. A `mixed` column has values of more than one type, see the
dataset. `raw.info.tasks` gives the task of each target (`regression`, `binary_classification`,
`multiclass_classification` or `ordinal_regression`) and the `positive_class` of a column
gives the positive class of a binary target.

A `Column` refuses a declaration that contradicts itself: the levels of a `pl.Enum` are its
categories, the `levels` and `missing_codes` are values of the `dtype`, and `NaN` is not a code.
`roles`, `levels`, `missing_codes`, `types` and `exclude_roles` are tuples: a string or a list raises
a `TypeError`.

A declaration is complete. A `DatasetInfo` needs a `license`, a `name` and the `columns` of the
frame, at least one, each a `Column` with its `dtype`, a type of `polars`. A `RawData` refuses a
frame whose column names or types are not the ones of `info.schema`, so a `RawData` that you build
declares every column too. `raw.feature_names` is `raw.info.feature_names`:

```pycon
>>> import polars as pl
>>> from xaidata.core import Column, DatasetInfo, RawData
>>> info = DatasetInfo(
...     license="CC0 1.0",
...     name="toy",
...     columns={
...         "age": Column(pl.Int64, "numerical"),
...         "label": Column(pl.Int64, "categorical", levels=(0, 1), positive_class=1),
...     },
...     targets=("label",),
... )
>>> raw = RawData(pl.DataFrame({"age": [20, 30], "label": [0, 1]}), info)
>>> raw.feature_names(types=("numerical",))
('age',)
>>> str(raw.info.tasks["label"])
'binary_classification'

```

## Column roles

A column can have roles: `identifier`, `date`, `text`, `redundant` (it is constant or a copy of
another column), `leakage` (it gives the target away) and `sensitive` (a personal attribute, such as
the sex or the race). `feature_names` never returns an `identifier`, `date`, `text` or `redundant`
column.

`feature_names` leaves the `leakage` columns out: a model trained on them is meaningless, and its
explanation too. `include_leakage=True` keeps them, for example to reproduce an experiment that used
them. The frame has every column of the source in both cases. `exclude_roles` leaves more roles out;
it adds to what is left out, so it cannot bring the leaking columns back:

```pycon
>>> raw = fetch_dataset("compas")  # doctest: +SKIP
>>> len(raw.feature_names())  # doctest: +SKIP
15
>>> len(raw.feature_names(include_leakage=True))  # doctest: +SKIP
24
>>> features = raw.feature_names(exclude_roles=("sensitive",))  # doctest: +SKIP
>>> [name for name, c in raw.info.columns.items() if "sensitive" in c.roles]  # doctest: +SKIP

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

[`examples/california_housing.py`](https://github.com/durandtibo/xai-tabular-data/blob/main/examples/california_housing.py)
is a script that loads it, shows the checks of its data, splits it and computes the error that a
model has to do better than.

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

Four columns are never features, because they have the `redundant` role:
`decile_score_duplicated_0` and `priors_count_duplicated_0` are copies of `decile_score` and
`priors_count`, and `type_of_assessment` and `v_type_of_assessment` are constant.

:warning: The data has sensitive attributes (`sex`, `race`, `age`) and the names and dates of birth
of real people, and it is known to be biased. Do not use a model trained on it to make decisions about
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

Each dataset is a `BaseDataset` with these methods:

- `download` downloads the data and saves it in its Parquet file, if the file does not exist.
- `is_downloaded` says if the Parquet file exists.
- `load` reads the file, without downloading, and returns a `RawData`.
- `fetch` downloads if needed, then returns the `RawData` of `load`.
- `check` reports whether the data of the file is the one declared, see
  [Checking a dataset](#checking-a-dataset).

If the Parquet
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
types of a schema. `info` declares every column of the frame. The name has lowercase letters, digits and underscores, the `filename` of a `RemoteFile`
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
dataset has to be downloaded, and it downloads and writes nothing. `show` logs one line per check,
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

| Check         | Passes if                                                                              |
| ------------- | -------------------------------------------------------------------------------------- |
| readable file | the Parquet file can be read (only for the `check` and `load` of a dataset)            |
| rows          | there is at least one row, and `info.num_rows` rows if it is declared                  |
| columns       | the names, types and order of the columns are the ones of `info.schema`                |
| targets       | each target is present, without null and without `NaN`                                 |
| levels        | each column with `levels` is present, with no value outside them and the missing codes |

`raw.check()` runs the same checks, except `readable file`, on a frame that is already in memory,
for example after a change in place. A `RawData` verifies the names and types of the columns when it
is created, but not the number of rows, the targets or the levels, which `check` reports:

```pycon
>>> import polars as pl
>>> from xaidata.core import Column, DatasetInfo, RawData
>>> info = DatasetInfo(
...     license="CC0 1.0", name="toy", columns={"label": Column(pl.Int64, levels=(0, 1))}
... )
>>> raw = RawData(pl.DataFrame({"label": [0, 2]}), info)
>>> report = raw.check()
>>> report.passed
False
>>> [result.detail for result in report.results if not result.passed]
['label: 1 values outside the levels (0, 1)']

```

## Properties

`xaidata` downloads popular tabular datasets used in explainable AI (XAI) papers, and returns each
one as its source gives it, in a canonical column and row order, with what is declared about its columns. These
are the properties that the package is designed to keep.

### Safe by default

| Property        | Statement                                                                                                                                                       | Enforced by                   |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- |
| Safe by default | A call without options uses only verified data, gives no leaking or redundant feature and shows no value in an error or a `repr`. Anything less safe is asked for explicitly. | the defaults of each function |

It has three deliberate exceptions, where another property wins:

- **Sensitive columns are features** (`sex`, `race`, `age` and `age_cat` of COMPAS). Fairness and
  explanation studies need them, and leaving them out does not remove their proxies.
  `exclude_roles=("sensitive",)` leaves them out.
- **The rows are sorted, not shuffled,** so a split by slicing is biased (the first 1000 rows of
  California Housing have the lowest `AveBedrms`). A default shuffle would need a hidden seed.
  `shuffle_rows` and `split_frame` take an explicit one.
- **Codes of missing values stay in the frame** (-7, -8 and -9 of FICO HELOC look like numbers),
  because the values are the ones of the source. `replace_missing_values` replaces them.

`show_summary` is an explicit request to describe the data: it gives ranges and target counts, so it
is not covered by this property. It is kept wherever the logs go.

### The data

| Property              | Statement                                                                                                        | Enforced by                   |
| --------------------- | ---------------------------------------------------------------------------------------------------------------- | ----------------------------- |
| Raw                   | The values are the ones of the source. A derived column exists only if it is what the dataset is known as.       | `read`, the pinned fingerprints |
| Canonical order       | The columns of a `RawData` are sorted by name and its rows by all the columns, so any order gives equal objects. | `RawData`                     |
| Reproducible shuffle  | A random order comes from an explicit seed only: the same data and seed give the same order.                     | `shuffle_rows`                |
| One name, one frame   | A dataset name and version give one frame. No option of a dataset changes it: a variant is another dataset.      | cache name, `BaseDataset`     |
| Pinned                | Every downloaded file, of the package, of a user's dataset or of a test, is checked against a SHA-256 digest.    | `RemoteFile`, `download_file` |
| Cross-checked sources | When a dataset has a second independent source, a weekly test says if both still give the same data.             | `tests/downloads/`            |

### The declarations

| Property                | Statement                                                                                                              | Enforced by                        |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| Declared, not guessed   | Names, types of `polars`, column types, roles, levels, positive classes and missing codes are written in the code.     | `Column`, `DatasetInfo`            |
| Declared once           | Everything about a column is in its `Column`, and everything derived from it is computed by one implementation.        | `Column`, `DatasetInfo`            |
| Consistent declarations | A declaration that is contradictory or of the wrong type raises when it is created. It is never silently reinterpreted. | `Column`, `DatasetInfo`, `RawData` |
| Safe features           | The default features have no column declared as leaking the target, constant or a copy of another feature.             | `DatasetInfo.feature_names`        |
| Honest about licenses   | `license` states only what the source declares, and the user is given the page of the original source.                  | `DatasetInfo`, integration tests   |
| Immutable declarations  | `DatasetInfo`, `Column` and the check reports are frozen and hashable.                                                  | dataclasses, `FrozenDict`          |

### Verification and errors

| Property                 | Statement                                                                                                    | Enforced by                     |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ | ------------------------------- |
| One set of checks        | What `load` refuses is exactly what `check` reports as failed.                                               | one method that reads and checks |
| Failures are not crashes | A file that cannot be read gives a `RuntimeError` from `load` and a failed report from `check`.             | the same method                 |
| Complete report          | A failure does not hide another one: every check runs, and a check that cannot run fails.                    | `check_frame`                   |
| No value shown           | A report, a `repr` and an error raised by `xaidata` give names, types and counts, never a value of the data. | `describe_dtype`, `download`    |
| Actionable errors        | An error names the dataset and what to do, and what it says to do is possible from the function called.      | `BaseDataset`, the registry     |

### The disk, the network and the installation

| Property               | Statement                                                                                        | Enforced by                 |
| ---------------------- | ------------------------------------------------------------------------------------------------ | --------------------------- |
| Contained              | Nothing is written outside the data directory, whatever the name of a dataset or of a file.      | `DatasetInfo`, `RemoteFile` |
| Offline after download | A downloaded dataset is loaded and checked without the network, and `download=False` never uses it. | `BaseDataset`            |
| No partial file        | The Parquet file is moved in place once complete and checked.                                    | `BaseDataset`               |
| Parquet only           | After a download, its directory holds no file of the source.                                     | `BaseDataset`               |
| Logged steps           | Downloads, the cache and loading are logged, without data values or secrets of a URL.              | `download_file`, `BaseDataset` |
| Configurable directory | The data directory is the argument, else `XAI_DATA_DIR`. There is no default.                    | `get_data_dir`              |
| Light                  | Importing the package imports no optional library, and a plain install loads every dataset.      | lazy imports, package checks |
| Extensible             | A new dataset is one class with `info`, `files` and `read`. It gets the checks for free.         | `BaseDataset`, the registry |
| Layered                | `datasets` uses `core`, which uses `utils`, never the reverse.                                   | import-linter               |

### Not guaranteed

- **The correctness of the declarations.** Types and roles, including `leakage`, are a judgement.
- **The values of a file on the disk.** A changed value that keeps the shape, types, targets and
  levels is not seen. `force=True` builds the file again from the pinned source. Anyone who can write
  in the data directory (or in a `.env` file that is loaded and points to it) chooses what is loaded.
- **That every damaged file is reported.** The Parquet reader of `polars` can abort the process on a
  corrupted file, and Python cannot catch it. Removing the file and fetching again repairs it.
- **That a second source is right.** Two sources can be copies of one wrong file. COMPAS has no
  second source.
- **The availability of a source.** A file that moves or changes makes the download fail.
- **The messages of the code of a dataset.** `read` of a user's dataset raises what it raises, apart
  from the errors of `polars`, which `download` replaces.
- **That a default is fair or fit for a model.** See the exceptions above.
- **Unique rows.** Duplicates of the source are kept, see [Splitting a dataset](#splitting-a-dataset).
- **The immutability of the frame.** `RawData` does not copy it.
- **The order of the source.** It is not kept.
- **Splits, encodings and tensors.** `split_frame` is a random holdout: the protocol of a paper
  belongs to the experiment.
