# Get Started

The package is not published on PyPI. It requires Python 3.11 or later and is installed from the
source with [uv](https://docs.astral.sh/uv/):

```shell
git clone https://github.com/durandtibo/xai-tabular-data.git
cd xai-tabular-data
uv sync
```

To set the data directory in a `.env` file, add the `dotenv` extra:

```shell
uv sync --extra dotenv
```

```pycon
>>> import xaidata
>>> xaidata.__version__
'...'

```

`fetch_dataset` downloads a dataset the first time, then loads it from the disk. `feature_names`
gives the columns to give to a model:

```pycon
>>> from xaidata.datasets import fetch_dataset
>>> raw = fetch_dataset("fico_heloc", data_dir="~/data")  # doctest: +SKIP
>>> features = raw.frame.select(raw.feature_names())  # doctest: +SKIP

```

The [datasets guide](uguide/datasets.md) lists the datasets and what is declared about them.
