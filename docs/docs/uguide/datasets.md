# Datasets

`xaidata.datasets` downloads real-world datasets. `fetch_dataset` downloads a dataset the first
time, saves it in a Parquet file, then reads that file. It returns a `RawData`: the source values in
a [`polars`](https://pola.rs) DataFrame (`frame`), the names of the target columns (`target_names`),
the license (`license`) and what is declared about the data (`metadata`), such as its `name`,
`source` and `version`, to say which data a result used. Two `RawData` are equal if their targets,
licenses, metadata and frames are equal, and the representation of a `RawData` shows no value of the
data.

California Housing needs the `sklearn` extra.

The files are stored in `~/.cache/xaidata/datasets`. To use another directory, set the argument
`data_dir`, the environment variable `XAI_DATA_DIR`, or this variable in a `.env` file of the
current working directory (the parent directories are not searched):

```text
XAI_DATA_DIR=~/data/xaidata
```

The argument has the priority over the environment variable, which has the priority over the
`.env` file. A file downloaded from a URL is
checked against its SHA-256 digest, and `download=False` prevents any download. A download that
fails for a temporary reason, such as a timeout or a server error, is tried again twice.

The directory holds one Parquet file per dataset. The files of the source are downloaded in a
temporary directory and deleted once converted, so a new version of the Parquet file of a dataset,
or a damaged one, needs the network again.

## Licenses and terms of use

:warning: The information that `xaidata` gives about a dataset (its license, source, terms of use and
description) is provided for convenience only. It may be inaccurate, incomplete or out of date, and
it is not legal advice. The original source is the reference: before you use a dataset, read its
current license, terms and documentation, and make sure that they allow your use case. The datasets
belong to their respective owners and are not covered by the license of `xaidata`.

This applies to the sections below and to the `license` field of a `RawData`. A dataset with no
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
rows and of features, its tasks and its license:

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

`show_summary` prints a summary of a dataset: its size, targets, tasks and license and, for each
column, its types, its numbers of nulls, of missing values (nulls and codes) and of distinct values,
and the range of the numbers and dates:

```pycon
>>> raw = fetch_dataset("compas")  # doctest: +SKIP
>>> raw.show_summary()  # doctest: +SKIP

```

## Column types and tasks

Each column of a dataset of `xaidata` has a type, `categorical`, `ordinal`, `numerical` or `mixed`,
unless it is an identifier, a date or free text (`raw.column_roles`). The types are
declared, not guessed from the values: they are a judgement, to check like the rest of the
information. `raw.column_types` gives them, and `raw.feature_types` and `raw.target_types` split
them:

```pycon
>>> raw = fetch_dataset("compas")  # doctest: +SKIP
>>> raw.categorical_features  # doctest: +SKIP
>>> raw.frame.select(raw.ordinal_features)  # doctest: +SKIP

```

A binary column is `categorical`. A `mixed` column has values of more than one type, see the
dataset. `raw.tasks` gives the task of each target (`regression`, `binary_classification`,
`multiclass_classification` or `ordinal_regression`) and `raw.positive_classes` the positive class
of the binary ones.

A `RawData` that you build declares nothing unless you give a `Metadata`, so its columns are
`unknown` and it has no task:

```pycon
>>> import polars as pl
>>> from xaidata.datasets import Metadata, RawData
>>> raw = RawData(
...     frame=pl.DataFrame({"age": [20, 30], "label": [0, 1]}),
...     target_names=("label",),
...     license="CC0 1.0",
...     metadata=Metadata(
...         column_types={"age": "numerical", "label": "categorical"},
...         levels={"label": (0, 1)},
...         positive_classes={"label": 1},
...     ),
... )
>>> raw.numerical_features
('age',)
>>> str(raw.tasks["label"])
'binary_classification'

```

## Column roles

A column can have roles: `identifier`, `date`, `text`, `leakage` (it gives the target away) and
`sensitive` (a personal attribute, such as the sex or the race). `raw.columns_with_role` gives the
columns of a role, for example to leave them out of the features:

```pycon
>>> raw = fetch_dataset("compas")  # doctest: +SKIP
>>> excluded = raw.columns_with_role("leakage") + raw.columns_with_role("sensitive")  # doctest: +SKIP
>>> features = [name for name in raw.feature_types if name not in excluded]  # doctest: +SKIP

```

:warning: The roles are a judgement, like the types. A column without the `leakage` role can still
give the target away, and a column without the `sensitive` role can be a proxy of a sensitive
attribute.

## California Housing

The block groups of the 1990 California census, used for example by the
[NAM paper](https://arxiv.org/pdf/2004.13912). It has 20640 rows and 8 numerical features, and the
target `MedHouseVal` is the median house value in units of 100,000 dollars. It is downloaded with
[scikit-learn](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset),
which derives some features from the census values.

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
feature is selected, and some columns, such as `is_recid`, give the target away. The dates are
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
The rows are sorted by all the columns, so their order is not the one of the published file.

No license is declared by the authors, which does not mean that the data is free to use or to
redistribute: check the terms of FICO.

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP
>>> raw.frame.shape  # doctest: +SKIP
(10459, 24)

```

The features use the special values -7 (condition not met), -8 (no usable trade or inquiry) and -9
(no bureau record) to say why a value is not available. They are listed in `raw.missing_values`, and
`replace_missing_values` replaces them by nulls in a new frame:

```pycon
>>> from xaidata.datasets import replace_missing_values
>>> raw = fetch_dataset("fico_heloc")  # doctest: +SKIP
>>> frame = replace_missing_values(raw)  # doctest: +SKIP

```

The three codes become the same null, so the reason is lost. `ExternalRiskEstimate` also has codes:
if you use it as a regression target, drop the rows where it is null.

## Common interface

Each dataset is a `BaseDataset` with the methods `download`, `is_downloaded`, `load` (from the
disk only) and `fetch` (download if needed, then load), which return a `RawData`. If the Parquet
file of a dataset is damaged, or does not pass the checks below, loading it raises an error: `download(force=True)` builds it again.

Each dataset of `xaidata` declares its columns (`schema`) and its number of rows (`num_rows`).
`download` does not save data that does not match them, that has no row or that has a null in a
target, so a change of a source is reported instead of being loaded. `load` runs the same checks on
the Parquet file.

To add a dataset, derive from `BaseDataset`, set `name`, `license`, `target_names` and `files`,
optionally `schema` and `num_rows`, and implement `_read`, which builds the frame from the
downloaded files:

```pycon
>>> from xaidata.datasets import BaseDataset, RemoteFile, register_dataset
>>> class MyDataset(BaseDataset):
...     name = "my_dataset"
...     license = "CC BY 4.0"
...     target_names = ("target",)
...     files = (RemoteFile("data.csv", url="https://example.com/data.csv", sha256="0" * 64),)
...
...     def _read(self, paths):
...         import polars as pl
...
...         return pl.read_csv(paths["data.csv"])
...
>>> register_dataset(MyDataset, exist_ok=True)

```

Once registered, the dataset is used by its name with `fetch_dataset`, listed by `list_datasets` and
shown by `show_overview`, for as long as the process runs.
