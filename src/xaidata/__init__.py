r"""Root package of xaidata, a library to prepare popular tabular
datasets used in explainable AI.

The datasets and the functions to load them by name are in
``xaidata.datasets``, what is needed to define, build and read a dataset
is in ``xaidata.core``, the displays are in ``xaidata.display``
(``print_*`` need the optional ``rich``) and the shared helpers are in
``xaidata.utils``.

Example:
    ```pycon
    >>> import xaidata
    >>> xaidata.__version__
    '...'
    >>> from xaidata.datasets import list_datasets
    >>> list_datasets()
    ('california_housing', 'compas', 'credit_card_fraud', 'fico_heloc')

    ```
"""

from __future__ import annotations

__all__ = ["__version__"]

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version(__name__)
except PackageNotFoundError:
    # The source is used without being installed (vendored copy, ``PYTHONPATH``).
    __version__ = "0.0.0+unknown"
