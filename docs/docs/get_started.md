# Get Started

The package is not published on PyPI. It requires Python 3.11 or later and is installed from the
source with [uv](https://docs.astral.sh/uv/):

```shell
git clone https://github.com/durandtibo/xai-tabular-data.git
cd xai-tabular-data
uv sync
```

Some datasets need scikit-learn, which the `sklearn` extra installs:

```shell
uv sync --extra sklearn
```

```pycon
>>> import xaidata
>>> xaidata.__version__
'...'

```
