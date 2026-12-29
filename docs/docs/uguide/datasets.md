# Datasets

`xaidata.datasets` downloads real-world datasets. `fetch_dataset` downloads a dataset the first
time, saves it in a Parquet file, then reads that file. It returns a `RawData`: the source values in
a [`polars`](https://pola.rs) DataFrame (`frame`) and what is declared about the data (`info`).

## Properties

`xaidata` downloads popular tabular datasets used in explainable AI (XAI) papers, and returns each
one as its source gives it, in a canonical column and row order, with what is declared about its columns. These
are the properties that the package is designed to keep.

### Safe by default

| Property        | Statement                                                                                                                                                                     | Enforced by                   |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- |
| Safe by default | A call without options uses only verified data, gives no leaking or redundant feature and shows no value in an error or a `repr`. Anything less safe is asked for explicitly. | the defaults of each function |

It has three deliberate exceptions, where another property wins:

- **Sensitive columns are features** (`sex`, `race` and `age` of COMPAS). Fairness and
  explanation studies need them, and leaving them out does not remove their proxies.
  `exclude_roles=("sensitive",)` leaves them out.
- **The rows are sorted, not shuffled,** so a split by slicing is biased (the first 1000 rows of
  California Housing have the lowest `AveBedrms`). A default shuffle would need a hidden seed.
  `shuffle_rows` and `split_frame` shuffle them, reproducibly when a seed is given.
- **Codes of missing values stay in the frame** (-7, -8 and -9 of FICO HELOC look like numbers),
  because the values are the ones of the source. `replace_missing_values` replaces them.

`format_summary` is an explicit request to describe the data: it gives ranges, means and target counts, so
it is not covered by this property. It is kept wherever you send it.

### The data

| Property              | Statement                                                                                                        | Enforced by                     |
| --------------------- | ---------------------------------------------------------------------------------------------------------------- | ------------------------------- |
| Raw                   | The values are the ones of the source. A derived column exists only if it is what the dataset is known as.       | `read`, the pinned fingerprints |
| Canonical order       | The columns of a `RawData` are sorted by name and its rows by all the columns. The order of the source is not kept. | `RawData`                       |
| Reproducible shuffle  | With a seed, the same data and seed give the same order. Without one, the order is random.                       | `shuffle_rows`                  |
| One name, one frame   | A dataset name and version give one frame. No option of a dataset changes it: a variant is another dataset.      | cache name, `BaseDataset`       |
| Pinned                | Every downloaded file, of the package, of a user's dataset or of a test, is checked against a SHA-256 digest.    | `RemoteFile`, `download_file`   |
| Cross-checked sources | When a dataset has a second independent source, a weekly test says if both still give the same data.             | `tests/downloads/`              |

### The declarations

| Property                | Statement                                                                                                               | Enforced by                                      |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| Declared, not guessed   | Names, types of `polars`, column types, roles, levels, positive classes and missing codes are written in the code.      | `Column`, `DatasetInfo`                          |
| Exact types             | A declared `dtype` matches one type of `polars`, with all its parameters.                                               | `Column`                                         |
| Typed columns           | Every column has a type, unless it is an `identifier`, a `date` or a `text`, and every target has a task.               | `DatasetInfo`                                    |
| Declared once           | Everything about a column is in its `Column`, and everything derived from it is computed by one implementation.         | `Column`, `DatasetInfo`                          |
| Consistent declarations | A declaration that is contradictory or of the wrong type raises when it is created. It is never silently reinterpreted. | `Column`, `DatasetInfo`, `RemoteFile`, `RawData` |
| Safe features           | The default features have no column that leaks the target, is constant, or is a copy or a function of another column.   | `DatasetInfo.feature_names`                      |
| Honest about licenses   | `license` states only what the source declares, and every display of it gives the page of the original source.          | `DatasetInfo`, the displays                      |
| Stated order            | The targets and their tasks are in the declared order of `targets`; the other columns are sorted by name.              | `DatasetInfo`                                    |
| Immutable declarations  | `DatasetInfo`, `Column` and the check reports are frozen and hashable.                                                  | dataclasses, `FrozenDict`                        |
| Described when known    | A column has the description that a cited source gives. It is never guessed: none means not known.                      | `Column`, the dataset rules                      |

### Verification and errors

| Property                 | Statement                                                                                                    | Enforced by                      |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ | -------------------------------- |
| One set of checks        | What `load` refuses is exactly what `check` reports as failed.                                               | one method that reads and checks |
| Failures are not crashes | A file that cannot be read gives a `RuntimeError` from `load` and a failed report from `check`.              | the same method                  |
| Complete report          | A failure does not hide another one: every check runs, and a check that cannot run fails.                    | `check_frame`                    |
| No value shown           | A report, a `repr` and an error raised by `xaidata` give names, types and counts, never a value of the data. | `describe_dtype`, `download`     |
| Actionable errors        | A wrong argument raises a `TypeError` or a `ValueError` that names it and says what to give, never an `AttributeError` from inside. | all public functions             |

### The displays

| Property       | Statement                                                                                  | Enforced by               |
| -------------- | ------------------------------------------------------------------------------------------ | ------------------------- |
| Two forms      | Every display has a `format_*` (plain text) and a `print_*` (`rich`).                      | `xaidata.display`         |
| Same content   | Both forms of a display show the same values and notes. Only the layout and colors differ. | one description, `Report` |
| Complete overview | The overview shows the roles, levels, codes of missing values and descriptions, and the positive class of each target. | `make_overview_report`    |
| No side effect | `format_*` returns a `str` and writes and logs nothing. A display downloads nothing.       | `xaidata.display`         |

### The disk, the network and the installation

| Property               | Statement                                                                                           | Enforced by                                 |
| ---------------------- | --------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| Contained              | Nothing is written outside the data directory, and it is never the current directory by accident.   | `get_data_dir`, `DatasetInfo`, `RemoteFile` |
| Offline after download | A downloaded dataset is loaded and checked without the network, and `download=False` never uses it. | `BaseDataset`                               |
| No partial file        | The Parquet file is moved in place once complete and checked.                                       | `BaseDataset`                               |
| One file               | After a download, the directory of a dataset has gained one Parquet file and nothing else.          | `BaseDataset`                               |
| Logged steps           | Downloads, the cache and loading are logged, without data values or secrets of a URL.               | `download_file`, `BaseDataset`              |
| Configurable directory | The data directory is the argument, else `XAI_DATA_DIR`. There is no default.                       | `get_data_dir`                              |
| Light                  | Only `xaidata.display` imports an optional library, and a plain install loads every dataset.        | lazy imports, package checks                |
| Discoverable           | What is needed to load, describe and split a dataset is in `xaidata.datasets`, `core` and `display`. | the exports                                 |
| Extensible             | A new dataset is one class with `info`, `files` and `read`. It gets the checks for free.            | `BaseDataset`, the registry                 |
| Documented as declared | The tables of datasets in the documentation give what the datasets declare.                         | an integration test                         |
| Layered                | `display` uses `datasets`, then `core`, then `utils`, never the reverse.                            | import-linter                               |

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
- **Unique rows.** Duplicates of the source are kept, see [Splitting a dataset](raw_data.md#splitting-a-dataset).
- **The immutability of the frame.** `RawData` does not copy it. After a column is added in place,
  `format_summary` raises a `KeyError`, and `raw.check()` reports the change.
- **That a cached file matches the current `read`.** The name of the file comes from `version` and the
  digests of the files of the source, so two classes with the same `name`, `version` and files share
  it, see [Defining a new dataset](custom_datasets.md).
- **The order of the source.** It is not kept.
- **Splits, encodings and tensors.** `split_frame` is a random holdout: the protocol of a paper
  belongs to the experiment.

## Available datasets

| Dataset                                   | Name                 |   Rows | Features | Task                  | Declared license    |
| ----------------------------------------- | -------------------- | -----: | -------: | --------------------- | ------------------- |
| [California Housing](#california-housing) | `california_housing` |  20640 |        8 | regression            | none                |
| [COMPAS](#compas)                         | `compas`             |   7214 |       12 | binary classification | none                |
| [Credit Card Fraud](#credit-card-fraud)   | `credit_card_fraud`  | 284807 |       30 | binary classification | ODbL 1.0 / DbCL 1.0 |
| [FICO HELOC](#fico-heloc)                 | `fico_heloc`         |  10459 |       23 | binary classification | none                |

The number of features is the one of `feature_names` without options. The licenses may be
inaccurate or out of date, see [Licenses and terms of use](#licenses-and-terms-of-use).

The other pages of the guide describe:

- [the data that is loaded](raw_data.md): `RawData`, column types and roles, missing values and
  splits,
- [the files and the logs](storage.md): where the files are stored, the downloads and what is logged,
- [the checks](checking.md) of the data of a dataset,
- [how to add a dataset](custom_datasets.md).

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

`format_catalog` gives what every dataset declares, without downloading anything: its number of
rows and of features (the ones of `feature_names`), its tasks, its license and its source:

```pycon
>>> from xaidata.display import format_catalog
>>> print(format_catalog())  # doctest: +SKIP

```

Each dataset also has a class, such as `FicoHelocDataset`, which `get_dataset_class` gives by its
name:

```pycon
>>> from xaidata.datasets import get_dataset_class
>>> get_dataset_class("fico_heloc").__name__
'FicoHelocDataset'

```

`format_summary` gives a summary of a dataset: its size, number of duplicated rows, targets, tasks, license and source and, for each
column, its types, its numbers of nulls, of missing values (nulls and codes) and of distinct values,
the range of the numbers and dates, and the mean and standard deviation of the numerical columns
(without the missing values):

```pycon
>>> from xaidata.display import format_summary
>>> raw = fetch_dataset("compas")  # doctest: +SKIP
>>> print(format_summary(raw))  # doctest: +SKIP

```

`format_overview` gives what one dataset declares, with the roles of its columns, their levels, codes
of missing values and descriptions, and the positive classes of its targets, without downloading
anything:

```pycon
>>> from xaidata.datasets import get_dataset_info
>>> from xaidata.display import format_overview
>>> print(format_overview(get_dataset_info("compas")))  # doctest: +SKIP

```

Every `format_*` function has a `print_*` twin, which shows the same values and notes with colors
and tables. A function that is given the wrong object, such as a name instead of a `DatasetInfo`,
raises a `TypeError` that says what to give. They need [`rich`](https://github.com/Textualize/rich), which `pip install xaidata[rich]`
installs, and write to the current console of `rich`, or to the one given by `console`:

```pycon
>>> from xaidata.display import print_catalog, print_overview, print_summary
>>> print_catalog()  # doctest: +SKIP
>>> print_overview(raw.info)  # doctest: +SKIP
>>> print_summary(raw)  # doctest: +SKIP

```

## California Housing

The block groups of the 1990 California census, used for example by the
[NAM paper](https://arxiv.org/pdf/2004.13912). It has 20640 rows and 8 numerical features, and the
target `MedHouseVal` is the median house value in units of 100,000 dollars. It is downloaded from the
[archive](https://ndownloader.figshare.com/files/5976036) that
[scikit-learn](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)
uses, and some features are derived from the census values as scikit-learn does. So the values are
the ones of `fetch_california_housing`, in the
[canonical order](raw_data.md#order-of-the-columns-and-rows): the columns and the rows are sorted, so
neither is in the order of scikit-learn.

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

The descriptions of the columns follow the
[description of scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/descr/california_housing.rst).

## COMPAS

The defendants of Broward County (Florida) that ProPublica studied in
["Machine Bias"](https://github.com/propublica/compas-analysis), used for example by the
[NAM paper](https://arxiv.org/pdf/2004.13912). The frame has the 7214 rows and the columns of
`compas-scores-two-years.csv`, and the target is `two_year_recid`. No row is filtered and no
column is removed. Some columns, such as `is_recid`, give the target away: `feature_names` leaves
them out by default. `is_recid`, `is_violent_recid`, `event` and `two_year_recid` have the levels
0 and 1, which `check` verifies. The scores of the COMPAS tool have no role and stay features. The dates are
parsed: `dob` and the other date columns are `pl.Date`, and `c_jail_in` and `c_jail_out` are
`pl.Datetime`.

Eight columns are never features, because they have the `redundant` role:
`decile_score_duplicated_0` and `priors_count_duplicated_0` are copies of `decile_score` and
`priors_count`, `type_of_assessment`, `v_type_of_assessment` and `violent_recid` (only nulls) are
constant, and `age_cat`, `score_text` and `v_score_text` are the binnings of `age`, `decile_score`
and `v_decile_score`. A model that had both would split the effect of one quantity between them.
`raw.frame.select` gets them by name.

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

Only some columns have a description: the README of ProPublica describes none, so they follow
section 4.1.1 of [Chen and Zhang](https://arxiv.org/pdf/2301.07060). The paper names the features of
a simplified dataset `x1`, `x2`, ..., so the match with each column is a judgement.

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

The descriptions of the columns follow the ones of the
[page of the source](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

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
[`replace_missing_values`](raw_data.md#missing-values) replaces them by nulls in a new frame:

```pycon
>>> from xaidata.core import replace_missing_values
>>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP
>>> frame = replace_missing_values(raw)  # doctest: +SKIP

```

The rows of this frame are in the order of `raw.frame`, so they stay aligned with it.

The three codes become the same null, so the reason is lost. `ExternalRiskEstimate` also has codes:
if you use it as a regression target, drop the rows where it is null.

The descriptions of the columns follow the
[data dictionary](https://github.com/5teffen/FICO-xML-Challenge/tree/056ca9505910db184c10d20457551ab48925e317/xML%20Challenge%20Dataset%20and%20Data%20Dictionary)
of the public copy of the challenge data.
