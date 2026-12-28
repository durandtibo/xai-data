r"""Contain the availability checks of the optional libraries.

``is_<package>_available`` indicates if a library can be imported and
``check_<package>`` raises a ``MissingPackageError`` if it cannot. The
checks of ``numpy``, ``pandas`` and ``pyarrow`` are in
``coola.utils.imports``.
"""

from __future__ import annotations

__all__ = [
    "check_sklearn",
    "is_sklearn_available",
]

from coola.utils.imports import (
    availability_cache,
    module_available,
    raise_package_missing_error,
)


@availability_cache
def is_sklearn_available() -> bool:
    r"""Indicate if the ``scikit-learn`` package is installed and can be
    imported.

    Returns:
        ``True`` if ``sklearn`` is available otherwise ``False``.

    Example:
        ```pycon
        >>> from xaidata.utils.imports import is_sklearn_available
        >>> is_sklearn_available() in (True, False)
        True

        ```
    """
    return module_available("sklearn")


def check_sklearn() -> None:
    r"""Check if the ``scikit-learn`` package is installed.

    Raises:
        MissingPackageError: if the ``scikit-learn`` package is not installed.

    Example:
        ```pycon
        >>> from xaidata.utils.imports import check_sklearn, is_sklearn_available
        >>> if is_sklearn_available():
        ...     check_sklearn()
        ...

        ```
    """
    if not is_sklearn_available():
        raise_package_missing_error("sklearn", install="xaidata[sklearn]")
