# Get Started

`xaidata` requires Python 3.11 or higher and runs on Linux and macOS. Its dependencies are
[coola](https://github.com/durandtibo/coola) and [polars](https://pola.rs/). [rich](https://github.com/Textualize/rich)
is optional.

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

## First steps

After the installation, look at what a dataset declares. This downloads nothing:

```pycon
>>> import xaidata
>>> xaidata.__version__
'...'
>>> from xaidata.datasets import get_dataset_class, list_datasets
>>> list_datasets()
('california_housing', 'compas', 'credit_card_fraud', 'fico_heloc')
>>> get_dataset_class("california_housing").info.feature_names()
('AveBedrms', 'AveOccup', 'AveRooms', 'HouseAge', 'Latitude', 'Longitude', 'MedInc', 'Population')

```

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

Loading a dataset needs a network connection the first time only. Read its license first, see the
[datasets guide](uguide/datasets.md#licenses-and-terms-of-use).

## Installing from source

The repository is managed with [uv](https://docs.astral.sh/uv/):

```shell
git clone https://github.com/durandtibo/xai-tabular-data.git
cd xai-tabular-data
uv sync
```

This installs the package and the `dev` dependency group, which the
[examples](https://github.com/durandtibo/xai-tabular-data/tree/main/examples) need. To contribute, see the
[contributing guidelines](https://github.com/durandtibo/xai-tabular-data/blob/main/CONTRIBUTING.md).
