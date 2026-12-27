# xai-tabular-data

A Python library to prepare popular tabular datasets used in explainable AI (XAI) papers, such as
California Housing, FICO HELOC, Bike Sharing, Adult or COMPAS.

> **Status:** early development. No dataset is available yet, and the package is not published on
> PyPI.

## Installation from source

The project requires Python 3.11 or later and uses [uv](https://docs.astral.sh/uv/).

```shell
git clone https://github.com/durandtibo/xai-tabular-data.git
cd xai-tabular-data
uv sync
```

## Datasets

[`knowledge/nam_dataset_catalog.md`](knowledge/nam_dataset_catalog.md) catalogs the datasets used to
evaluate Neural Additive Models and similar interpretable models.

The license and terms of use differ from one dataset to another. Check the original source of a
dataset, and that its terms allow your use case.

## License

The code is released under the [BSD 3-Clause License](LICENSE). This license does not cover the
datasets.
