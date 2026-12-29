# xai-tabular-data

<p align="center">
    <a href="https://github.com/durandtibo/xai-tabular-data/actions/workflows/ci.yaml">
        <img alt="CI" src="https://img.shields.io/github/actions/workflow/status/durandtibo/xai-tabular-data/ci.yaml?branch=main&label=CI&logo=github"></a>
    <a href="https://www.python.org/">
        <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white"></a>
    <a href="https://opensource.org/licenses/BSD-3-Clause">
        <img alt="BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-blue"></a>
    <br/>
    <a href="https://github.com/astral-sh/ruff">
        <img alt="Ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"></a>
    <a href="https://google.github.io/styleguide/pyguide.html#s3.8-comments-and-docstrings">
        <img alt="Doc style: google" src="https://img.shields.io/badge/docstyle-google-3666d6"></a>
    <a href="https://scorecard.dev/viewer/?uri=github.com/durandtibo/xai-tabular-data">
        <img alt="OpenSSF Scorecard" src="https://img.shields.io/ossf-scorecard/github.com/durandtibo/xai-tabular-data?label=openssf%20scorecard"></a>
</p>

## Overview

`xaidata` is a Python library that prepares popular tabular datasets used in explainable AI (XAI)
papers. It downloads a dataset from a third party, checks it, and returns it as a
[`polars`](https://pola.rs) DataFrame with what is declared about it:

- **Load**: `fetch_dataset` downloads a dataset once, then loads it from the disk.
  `download_datasets` downloads several, or all of them, in advance.
- **Describe**: each column declares its type, its role and its missing-value codes, and each target
  its task.
- **Verify**: every downloaded file is checked against a SHA-256 digest, and the data against its
  declaration.

**Quick Links:**

- [User Guide](docs/docs/uguide/datasets.md)
- [Installation](docs/docs/get_started.md)
- [Features](#features)
- [Contributing](#contributing)
- [License](#license)
- [Security](SECURITY.md)

## Why xaidata?

`xaidata` gives each dataset with what is needed to use it correctly. Nothing is downloaded in the
examples below.

**Know what a dataset contains before downloading it:**

```pycon
>>> from xaidata.datasets import get_dataset_info, list_datasets
>>> "compas" in list_datasets()
True
>>> info = get_dataset_info("compas")
>>> info.num_rows
7214
>>> {name: str(task) for name, task in info.tasks.items()}
{'two_year_recid': 'binary_classification'}

```

**Leave out the columns that give the target away:**

```pycon
>>> len(info.columns)
53
>>> len(info.feature_names())  # no identifier, date, text, redundant or leaking column
12
>>> len(info.feature_names(include_leakage=True))
20
>>> len(info.feature_names(exclude_roles=("sensitive",)))
9

```

**Split with an explicit seed:**

```pycon
>>> import polars as pl
>>> from xaidata.core import split_frame
>>> train, test = split_frame(pl.DataFrame({"x": [1, 2, 3, 4, 5]}), [4, 1], seed=42)
>>> train.shape, test.shape
((4, 1), (1, 1))

```

## Loading a dataset

`fetch_dataset` downloads a dataset the first time, then loads it from the disk. There is no default
data directory: give `data_dir` or set the environment variable `XAI_DATA_DIR`.

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> from xaidata.display import format_summary
>>> raw = fetch_dataset("fico_heloc", data_dir="~/data")  # doctest: +SKIP
>>> features = raw.frame.select(raw.feature_names())  # doctest: +SKIP
>>> target = raw.frame[raw.target_names[0]]  # doctest: +SKIP
>>> print(format_summary(raw))  # doctest: +SKIP
>>> from xaidata.display import print_summary
>>> print_summary(raw)  # with rich  # doctest: +SKIP

```

## Datasets

| Dataset               | Name                    |   Rows | Features | Task                      | Declared license    |
| --------------------- | ----------------------- | -----: | -------: | ------------------------- | ------------------- |
| Abalone               | `abalone`               |   4177 |        8 | regression                | CC BY 4.0           |
| Adult                 | `adult`                 |  48842 |       13 | binary classification     | CC BY 4.0           |
| Bank Marketing        | `bank_marketing`        |  45211 |       15 | binary classification     | CC BY 4.0           |
| Bike Sharing          | `bike_sharing`          |  17379 |       12 | regression                | CC BY 4.0           |
| California Housing    | `california_housing`    |  20640 |        8 | regression                | none                |
| Communities and Crime | `communities_and_crime` |   1994 |      122 | regression                | CC BY 4.0           |
| COMPAS                | `compas`                |   7214 |       12 | binary classification     | none                |
| Covertype             | `covertype`             | 581012 |       54 | multiclass classification | CC BY 4.0           |
| Credit Card Fraud     | `credit_card_fraud`     | 284807 |       30 | binary classification     | ODbL 1.0 / DbCL 1.0 |
| FICO HELOC            | `fico_heloc`            |  10459 |       23 | binary classification     | none                |
| SUPPORT2              | `support2`              |   9105 |       34 | binary classification     | none                |
| Wine Quality          | `wine_quality`          |   6497 |       12 | ordinal regression        | CC BY 4.0           |

:warning: The information about a dataset (license, source, terms of use, description) may be
inaccurate or out of date, and it is not legal advice. Check the original source of a dataset, and
that its terms allow your use case. A dataset with no declared license is not free to use by
default. See the [datasets guide](docs/docs/uguide/datasets.md).

:warning: COMPAS describes real people and is known to be biased. Do not use a model trained on it
to make decisions about people.

## Features

- **Raw values**: the values are the ones of the source, in a canonical order of columns and rows.
  [Learn more →](docs/docs/uguide/raw_data.md)
- **Column types and roles**: `categorical`, `ordinal`, `numerical` or `mixed`, and roles such as
  `leakage` or `sensitive`. [Learn more →](docs/docs/uguide/raw_data.md#column-types-and-tasks)
- **Missing values**: `replace_missing_values` turns the codes of a source into nulls.
  [Learn more →](docs/docs/uguide/raw_data.md#missing-values)
- **Splits**: `split_frame` and `shuffle_rows` are reproducible when given a seed.
  [Learn more →](docs/docs/uguide/raw_data.md#splitting-a-dataset)
- **Checks**: `check` reports whether the data is the one that the dataset declares.
  [Learn more →](docs/docs/uguide/checking.md)
- **Cache and logs**: one Parquet file per dataset, offline after the download, with the standard
  `logging` module. [Learn more →](docs/docs/uguide/storage.md)
- **Custom datasets**: subclass `BaseDataset` and register it.
  [Learn more →](docs/docs/uguide/custom_datasets.md)

## Installation

`xaidata` is not published on PyPI yet, so it is installed from GitHub, preferably in a
[virtual environment](https://packaging.python.org/guides/installing-using-pip-and-virtual-environments/).

### Using uv (recommended)

```shell
uv pip install git+https://github.com/durandtibo/xai-tabular-data.git
```

### Using pip

```shell
pip install git+https://github.com/durandtibo/xai-tabular-data.git
```

### Colored displays

The `print_*` functions of `xaidata.display` need [`rich`](https://github.com/Textualize/rich), an
optional dependency installed with the `rich` extra:

```shell
pip install "xaidata[rich] @ git+https://github.com/durandtibo/xai-tabular-data.git"
```

See the [installation guide](docs/docs/get_started.md) to install a clone of the repository.

### Requirements

- **Python**: 3.11 or higher
- **Operating system**: Linux or macOS
- **Core dependencies**: [coola](https://github.com/durandtibo/coola) and
  [polars](https://pola.rs/)
- **Optional dependency**: [rich](https://github.com/Textualize/rich), for the `print_*` functions

### Compatibility Matrix

| `xaidata` | `coola`    | `polars`   | `python` |
| --------- | ---------- | ---------- | -------- |
| `main`    | `>=2.0,<3` | `>=2.0,<3` | `>=3.11` |

## Examples

Run these from the root of a clone of the repository:

- [`examples/datasets_overview.py`](examples/datasets_overview.py) downloads all the
  datasets in the directory given by `XAI_DATA_DIR`, which must be set (it can be in a `.env` file), then shows with `rich` their
  catalog, their status on the disk and, for each one, its overview, checks and summary.
- [`examples/california_housing.py`](examples/california_housing.py) goes from the loading to the
  evaluation of a baseline. It downloads the dataset in the directory given by `XAI_DATA_DIR`, which
  can be set in a `.env` file.

```shell
XAI_DATA_DIR=~/data/xaidata uv run python examples/datasets_overview.py
uv run python examples/california_housing.py
```

[`knowledge/nam_dataset_catalog.md`](knowledge/nam_dataset_catalog.md) catalogs the datasets used to
evaluate Neural Additive Models and similar interpretable models.

## Contributing

Contributions are welcome: bug fixes, new datasets and documentation improvements. See the
[contributing guidelines](CONTRIBUTING.md).

## API Stability

:warning: **Important**: `xaidata` is at an early stage and its API is not stable: it may change
without deprecation. Pin a commit in your project’s dependencies to get a consistent behavior.

## License

The code of `xaidata` is released under the BSD 3-Clause License, available in the
[LICENSE](LICENSE) file. This license does not cover the datasets, which belong to their
respective owners.
