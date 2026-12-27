r"""Root package of xaidata, a library to prepare popular tabular
datasets used in explainable AI.

Example:
    ```pycon
    >>> import xaidata
    >>> xaidata.__version__
    '...'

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
