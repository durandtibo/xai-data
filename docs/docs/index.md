# Home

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
[`polars`](https://pola.rs) DataFrame with what is declared about it: the type and role of each
column, the codes of missing values and the task of each target.

## A first example

`fetch_dataset` downloads a dataset the first time, then loads it from the disk. There is no default
data directory: give `data_dir` or set the environment variable `XAI_DATA_DIR`.

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("fico_heloc", data_dir="~/data")  # doctest: +SKIP
>>> features = raw.frame.select(raw.feature_names())  # doctest: +SKIP
>>> target = raw.frame[raw.target_names[0]]  # doctest: +SKIP

```

:warning: The datasets belong to their respective owners, and the information about them may be
inaccurate or out of date. Read [Licenses and terms of use](uguide/datasets.md#licenses-and-terms-of-use)
before you use one.

:warning: `xaidata` is at an early stage and its API is not stable: it may change without
deprecation. Pin a commit in your project's dependencies to get a consistent behavior.

## Links

- [Installation](get_started.md)
- [Datasets](uguide/datasets.md)
- [Properties of the package](uguide/properties.md)
- [Raw data, roles, missing values and splits](uguide/raw_data.md)
- [Files and logs](uguide/storage.md)
- [Checking a dataset](uguide/checking.md)
- [Custom datasets](uguide/custom_datasets.md)
- [API reference](refs/index.md)
- [Contributing](https://github.com/durandtibo/xai-tabular-data/blob/main/CONTRIBUTING.md)
- [Security](https://github.com/durandtibo/xai-tabular-data/blob/main/SECURITY.md)
- [License](https://github.com/durandtibo/xai-tabular-data/blob/main/LICENSE) of the code, which does
  not cover the datasets
