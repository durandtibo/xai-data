# xai-tabular-data

A Python library to prepare popular tabular datasets used in explainable AI (XAI) papers, such as
California Housing, COMPAS, Credit Card Fraud or FICO HELOC.

> **Status:** early development. The package is not published on PyPI.

## Installation from source

The project requires Python 3.11 or later and uses [uv](https://docs.astral.sh/uv/).

```shell
git clone https://github.com/durandtibo/xai-tabular-data.git
cd xai-tabular-data
uv sync
```

## Contributing

See the [contributing guidelines](CONTRIBUTING.md).

## Datasets

California Housing, COMPAS, Credit Card Fraud and FICO HELOC are available, see the
[datasets guide](docs/docs/uguide/datasets.md).

`fetch_dataset` downloads a dataset the first time, then loads it from the disk:

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("fico_heloc", data_dir="~/data")  # doctest: +SKIP
>>> features = raw.frame.select(raw.feature_names())  # doctest: +SKIP

```

There is no default data directory: give `data_dir` or set the environment variable `XAI_DATA_DIR`.

[`examples/california_housing.py`](examples/california_housing.py) is a complete example, from the
loading to the evaluation of a baseline. It reads the data directory from the environment variable
`XAI_DATA_DIR`, which can be set in a `.env` file:

```shell
uv run python examples/california_housing.py
```

[`examples/datasets_overview.py`](examples/datasets_overview.py) lists the datasets and shows an
overview of each one, without downloading anything:

```shell
uv run python examples/datasets_overview.py
```

The `check` method of a dataset shows whether the downloaded data is the one that the dataset
declares:

```pycon
>>> import logging
>>> from xaidata.datasets import get_dataset_class
>>> logging.basicConfig(level=logging.INFO)  # the output is logged
>>> get_dataset_class("fico_heloc")(data_dir="~/data").check().show()  # doctest: +SKIP

```

[`knowledge/nam_dataset_catalog.md`](knowledge/nam_dataset_catalog.md) catalogs the datasets used to
evaluate Neural Additive Models and similar interpretable models.

The license and terms of use differ from one dataset to another. Check the original source of a
dataset, and that its terms allow your use case.

## Security

See the [security policy](SECURITY.md) to report a vulnerability.

## License

The code is released under the [BSD 3-Clause License](LICENSE). This license does not cover the
datasets.
