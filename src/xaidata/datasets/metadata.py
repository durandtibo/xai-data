r"""Contain the metadata of the datasets: where the data comes from, the
type and the role of each column, and the task of each target."""

from __future__ import annotations

__all__ = ["ColumnRole", "ColumnType", "Metadata", "TaskType", "find_levels", "find_task"]

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class ColumnType(StrEnum):
    r"""The type of the values of a column.

    ``CATEGORICAL`` has levels with no order, ``ORDINAL`` has levels
    with an order and ``NUMERICAL`` has quantities, where gaps matter.
    A binary column is categorical. ``MIXED`` is a column that no single
    of these types fits, for example ordered levels and "other" codes.
    ``UNKNOWN`` is a column whose type is not established. A column with
    missing-value codes is not ``MIXED``.

    Example:
        ```pycon
        >>> from xaidata.datasets import ColumnType
        >>> ColumnType.ORDINAL == "ordinal"
        True

        ```
    """

    CATEGORICAL = "categorical"
    ORDINAL = "ordinal"
    NUMERICAL = "numerical"
    UNKNOWN = "unknown"
    MIXED = "mixed"


class ColumnRole(StrEnum):
    r"""What a column is, besides its type.

    ``IDENTIFIER``, ``DATE`` and ``TEXT`` columns are not features by
    themselves. A ``LEAKAGE`` column gives the target away, because it
    is only known with it or after the moment of the prediction. A
    ``SENSITIVE`` column is an attribute of a person that a model may
    need to leave out, such as the name, the sex or the race. A column
    can have several roles.

    Example:
        ```pycon
        >>> from xaidata.datasets import ColumnRole
        >>> ColumnRole.IDENTIFIER == "identifier"
        True

        ```
    """

    IDENTIFIER = "identifier"
    DATE = "date"
    TEXT = "text"
    LEAKAGE = "leakage"
    SENSITIVE = "sensitive"


# The roles of the columns that are not features by themselves.
NON_FEATURE_ROLES = frozenset({ColumnRole.IDENTIFIER, ColumnRole.DATE, ColumnRole.TEXT})


class TaskType(StrEnum):
    r"""The task of a target.

    Example:
        ```pycon
        >>> from xaidata.datasets import TaskType
        >>> TaskType.REGRESSION == "regression"
        True

        ```
    """

    REGRESSION = "regression"
    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    ORDINAL_REGRESSION = "ordinal_regression"


@dataclass(frozen=True)
class Metadata:
    r"""What is declared about a dataset and its columns.

    Nothing is guessed from the values. The information is a judgement
    that can be wrong: check it against the documentation of the source.

    Args:
        column_types: The type of the columns, as ``ColumnType`` or its
            value.
        column_roles: The roles of the columns, as ``ColumnRole`` or
            their values, in a tuple per column.
        levels: The levels of the columns, at least two per column. They
            are needed for a categorical target that is not a
            ``pl.Enum``.
        positive_classes: The positive level of binary targets.
        missing_values: The codes that the source uses for a missing
            value, in a tuple per column. The nulls are not listed.
        name: The name of the dataset.
        source: Where the data comes from, for example a URL.
        version: The version of the frame that ``xaidata`` builds from
            the source, not a version of the source.

    Raises:
        ValueError: if a type or a role is unknown, if a column has less
            than two levels or a repeated level.

    Example:
        ```pycon
        >>> from xaidata.datasets import Metadata
        >>> metadata = Metadata(column_types={"age": "numerical"})
        >>> str(metadata.column_types["age"])
        'numerical'

        ```
    """

    column_types: Mapping[str, str] = field(default_factory=dict)
    column_roles: Mapping[str, Sequence[str]] = field(default_factory=dict)
    levels: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)
    positive_classes: Mapping[str, Any] = field(default_factory=dict)
    name: str | None = None
    source: str | None = None
    version: int | None = None
    missing_values: Mapping[str, Sequence[Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # The values are converted, so an unknown one raises and the mappings are copies.
        object.__setattr__(
            self,
            "column_types",
            {name: ColumnType(value) for name, value in self.column_types.items()},
        )
        object.__setattr__(
            self,
            "column_roles",
            {
                name: tuple(ColumnRole(role) for role in roles)
                for name, roles in self.column_roles.items()
            },
        )
        for name, levels in self.levels.items():
            if len(levels) < 2 or len(set(levels)) != len(levels):
                msg = f"The column {name!r} needs at least two different levels: {levels}"
                raise ValueError(msg)
        object.__setattr__(self, "levels", dict(self.levels))
        object.__setattr__(self, "positive_classes", dict(self.positive_classes))
        object.__setattr__(
            self,
            "missing_values",
            {name: tuple(codes) for name, codes in self.missing_values.items()},
        )

    def column_names(self) -> tuple[str, ...]:
        r"""Return the names of the columns that the metadata mentions.

        Returns:
            The names, without repetition, in the order of their first
                mention.

        Example:
            ```pycon
            >>> from xaidata.datasets import Metadata
            >>> Metadata(column_types={"age": "numerical"}).column_names()
            ('age',)

            ```
        """
        names = [
            *self.column_types,
            *self.column_roles,
            *self.levels,
            *self.positive_classes,
            *self.missing_values,
        ]
        return tuple(dict.fromkeys(names))


def find_levels(name: str, dtype: pl.DataType, metadata: Metadata) -> tuple[Any, ...] | None:
    r"""Find the declared levels of a column.

    Args:
        name: The name of the column.
        dtype: The type of the column in ``polars``.
        metadata: The metadata of the dataset.

    Returns:
        The levels of ``metadata``, otherwise the categories of a
            ``pl.Enum``, otherwise ``None``. The values of the column are
            not read.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.datasets.metadata import Metadata, find_levels
        >>> find_levels("y", pl.Enum(["a", "b"]), Metadata())
        ('a', 'b')

        ```
    """
    if name in metadata.levels:
        return metadata.levels[name]
    if isinstance(dtype, pl.Enum):
        return tuple(dtype.categories)
    return None


def find_task(column_type: ColumnType, levels: tuple[Any, ...] | None) -> TaskType | None:
    r"""Find the task of a target.

    Args:
        column_type: The type of the target.
        levels: The levels of the target, see ``find_levels``.

    Returns:
        The task, or ``None`` if it cannot be told: the type is
            ``UNKNOWN`` or ``MIXED``, or the target is categorical and
            has less than two known levels.

    Example:
        ```pycon
        >>> from xaidata.datasets.metadata import ColumnType, find_task
        >>> str(find_task(ColumnType.CATEGORICAL, (0, 1)))
        'binary_classification'

        ```
    """
    if column_type == ColumnType.NUMERICAL:
        return TaskType.REGRESSION
    if column_type == ColumnType.ORDINAL:
        return TaskType.ORDINAL_REGRESSION
    if column_type != ColumnType.CATEGORICAL or levels is None or len(levels) < 2:
        return None
    if len(levels) == 2:
        return TaskType.BINARY_CLASSIFICATION
    return TaskType.MULTICLASS_CLASSIFICATION
