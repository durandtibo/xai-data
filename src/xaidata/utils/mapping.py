r"""Contain a read-only mapping."""

from __future__ import annotations

__all__ = ["FrozenDict"]

from collections.abc import Mapping
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Iterator

K = TypeVar("K")
V = TypeVar("V")


class FrozenDict(Mapping[K, V]):
    r"""A mapping that cannot be changed.

    It keeps the order of the keys. As for a ``dict``, the equality of
    two mappings ignores it. Unlike ``types.MappingProxyType``, it can
    be pickled and copied. The values are not copied. It is hashable if
    its values are, and equal mappings have the same hash.

    Args:
        data: The items, which are copied.

    Example:
        ```pycon
        >>> from xaidata.utils.mapping import FrozenDict
        >>> mapping = FrozenDict({"a": 1})
        >>> mapping["a"]
        1
        >>> mapping
        FrozenDict({'a': 1})

        ```
    """

    def __init__(self, data: Mapping[K, V]) -> None:
        self._data = dict(data)

    def __getitem__(self, key: K) -> V:
        return self._data[key]

    def __iter__(self) -> Iterator[K]:
        return iter(self._data)

    def __hash__(self) -> int:
        # The equality ignores the order of the keys, so the hash does too.
        return hash(frozenset(self._data.items()))

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"{type(self).__qualname__}({self._data!r})"
