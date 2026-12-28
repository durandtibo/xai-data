r"""Contain the declarations of the datasets: where the data comes from,
the type and the role of each column, and the task of each target."""

from __future__ import annotations

__all__ = [
    "NON_FEATURE_ROLES",
    "Column",
    "ColumnRole",
    "ColumnType",
    "DatasetInfo",
    "TaskType",
    "find_feature_names",
    "find_levels",
    "find_task",
    "find_tasks",
]

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import polars as pl
from coola.validation import validate_ge, validate_in, validate_isinstance, validate_range

from xaidata.utils.mapping import FrozenDict

if TYPE_CHECKING:
    import builtins
    from collections.abc import Iterable, Mapping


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
        >>> from xaidata.core import ColumnType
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
        >>> from xaidata.core import ColumnRole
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


# A name of a dataset is a directory name and a key of the registry.
NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9_]*")


class TaskType(StrEnum):
    r"""The task of a target.

    Example:
        ```pycon
        >>> from xaidata.core import TaskType
        >>> TaskType.REGRESSION == "regression"
        True

        ```
    """

    REGRESSION = "regression"
    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    ORDINAL_REGRESSION = "ordinal_regression"


@dataclass(frozen=True)
class Column:
    r"""What is declared about a column.

    Nothing is guessed from the values. The information is a judgement
    that can be wrong: check it against the documentation of the source.
    The name of the column is its key in ``DatasetInfo.columns``.

    Args:
        dtype: The type of the column in ``polars``. A dataset needs it,
            a ``RawData`` built by hand does not.
        type: The type of the column, as ``ColumnType`` or its value.
        roles: The roles of the column, as ``ColumnRole`` or their
            values, in a tuple.
        levels: The levels, at least two. The levels of a ``pl.Enum``
            column are its categories, so they are only given for the
            other types.
        positive_class: The positive level of a binary target.
        missing_codes: The codes that the source uses for a missing
            value, in a tuple. The nulls are not listed.

    Raises:
        ValueError: if the type or a role is unknown, if the column has
            less than two levels or a repeated level, or if the positive
            class is not one of the levels.

    Example:
        ```pycon
        >>> from xaidata.core import Column
        >>> column = Column(type="categorical", levels=(0, 1), positive_class=1)
        >>> str(column.type)
        'categorical'

        ```
    """

    dtype: pl.DataType | builtins.type[pl.DataType] | None = None
    type: ColumnType | str = ColumnType.UNKNOWN
    roles: tuple[ColumnRole | str, ...] = ()
    levels: tuple[Any, ...] | None = None
    positive_class: Any = None
    missing_codes: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        # The values are converted, so an unknown one raises.
        object.__setattr__(self, "type", ColumnType(self.type))
        object.__setattr__(self, "roles", tuple(ColumnRole(role) for role in self.roles))
        object.__setattr__(self, "missing_codes", tuple(self.missing_codes))
        if self.levels is not None:
            object.__setattr__(self, "levels", tuple(self.levels))
            validate_ge(len(self.levels), 2, name="number of levels")
            if len(set(self.levels)) != len(self.levels):
                msg = f"The levels are repeated: {self.levels}"
                raise ValueError(msg)
        if self.positive_class is not None:
            levels = find_levels(self, self.dtype) or ()
            validate_in(self.positive_class, levels, name="positive class")


@dataclass(frozen=True, kw_only=True)
class DatasetInfo:
    r"""What is declared about a dataset.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    Args:
        license: The license of the data, or what is known about it
            when none is declared.
        name: The name of the dataset, made of lowercase letters,
            digits and underscores, and not starting with an underscore.
            It is the name of its directory.
        targets: The names of the target columns, in a tuple.
        columns: The declared columns by name, in the order of the
            columns. They are copied in a read-only mapping.
        num_rows: The number of rows.
        source: Where the data comes from, for example a URL. ``None``
            means the URLs of the files of the dataset.
        version: The version of the frame that ``xaidata`` builds from
            the source, not a version of the source.

    Raises:
        TypeError: if ``targets`` is not a tuple.
        ValueError: if ``name`` has a character that is not allowed, if
            a target is repeated, if ``columns`` is not empty and a
            target is not one of them, if a categorical target has a
            single level, or if a target with a positive class does not
            have two levels.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> info = DatasetInfo(
        ...     license="CC0 1.0",
        ...     targets=("y",),
        ...     columns={"y": Column(pl.Int64, "numerical")},
        ... )
        >>> list(info.columns)
        ['y']

        ```
    """

    license: str
    name: str | None = None
    targets: tuple[str, ...] = ()
    columns: Mapping[str, Column] = field(default_factory=dict)
    num_rows: int | None = None
    source: str | None = None
    version: int = 1

    def __post_init__(self) -> None:
        validate_isinstance(self.targets, tuple, name="targets")
        object.__setattr__(self, "columns", FrozenDict(self.columns))
        if self.name is not None and not NAME_PATTERN.fullmatch(self.name):
            msg = f"Invalid dataset name {self.name!r}: it must match {NAME_PATTERN.pattern!r}"
            raise ValueError(msg)
        if len(set(self.targets)) != len(self.targets):
            msg = f"targets has repeated names: {self.targets}"
            raise ValueError(msg)
        if not self.columns:
            return
        for name in self.targets:
            validate_in(name, tuple(self.columns), name="target")
            column = self.columns[name]
            levels = find_levels(column, column.dtype)
            if column.type == ColumnType.CATEGORICAL and levels is not None:
                validate_ge(len(levels), 2, name=f"number of levels of {name!r}")
            if column.positive_class is not None:
                validate_range(len(levels or ()), 2, 2, name=f"number of levels of {name!r}")

    @property
    def schema(self) -> dict[str, pl.DataType | builtins.type[pl.DataType]]:
        r"""The ``polars`` type of each column that declares one, in the
        order of the columns.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column, DatasetInfo
            >>> info = DatasetInfo(license="CC0 1.0", columns={"y": Column(pl.Int64)})
            >>> info.schema
            {'y': Int64}

            ```
        """
        return {
            name: column.dtype for name, column in self.columns.items() if column.dtype is not None
        }


def find_levels(column: Column, dtype: object) -> tuple[Any, ...] | None:
    r"""Find the declared levels of a column.

    Args:
        column: The declaration of the column.
        dtype: The type of the column in ``polars``.

    Returns:
        The levels of the declaration, otherwise the categories of a
            ``pl.Enum``, otherwise ``None``. The values of the column are
            not read.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core.info import Column, find_levels
        >>> find_levels(Column(), pl.Enum(["a", "b"]))
        ('a', 'b')

        ```
    """
    if column.levels is not None:
        return column.levels
    if isinstance(dtype, pl.Enum):
        return tuple(dtype.categories)
    return None


def find_task(column_type: str, levels: tuple[Any, ...] | None) -> TaskType | None:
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
        >>> from xaidata.core.info import find_task
        >>> str(find_task("categorical", (0, 1)))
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


def find_feature_names(
    columns: Mapping[str, Column],
    targets: tuple[str, ...],
    *,
    types: Iterable[ColumnType | str] | None = None,
    exclude_roles: Iterable[ColumnRole | str] = (),
) -> tuple[str, ...]:
    r"""Find the names of the features among columns.

    A feature is a column that is not a target and has no
    ``identifier``, ``date`` or ``text`` role.

    Args:
        columns: The declaration of each column, in order.
        targets: The names of the target columns.
        types: The types to keep, as ``ColumnType`` or their values.
            ``None`` means all the types.
        exclude_roles: The roles of the features to leave out, as
            ``ColumnRole`` or their values.

    Returns:
        The names, in the order of ``columns``.

    Raises:
        ValueError: if a type or a role is unknown.

    Example:
        ```pycon
        >>> from xaidata.core.info import Column, find_feature_names
        >>> find_feature_names({"x": Column(), "y": Column()}, ("y",))
        ('x',)

        ```
    """
    kept = None if types is None else {ColumnType(value) for value in types}
    excluded = NON_FEATURE_ROLES | {ColumnRole(role) for role in exclude_roles}
    return tuple(
        name
        for name, column in columns.items()
        if name not in targets
        and not excluded.intersection(column.roles)
        and (kept is None or column.type in kept)
    )


def find_tasks(
    columns: Mapping[str, Column],
    targets: tuple[str, ...],
    dtypes: Mapping[str, object],
) -> dict[str, TaskType]:
    r"""Find the task of each target.

    Args:
        columns: The declaration of each column, in order.
        targets: The names of the target columns.
        dtypes: The ``polars`` type of the columns, which gives the
            levels of a ``pl.Enum``.

    Returns:
        The task of each target whose task can be told, see
            ``find_task``, in the order of ``columns``.

    Example:
        ```pycon
        >>> from xaidata.core.info import Column, find_tasks
        >>> tasks = find_tasks({"y": Column(type="numerical")}, ("y",), {})
        >>> {name: str(task) for name, task in tasks.items()}
        {'y': 'regression'}

        ```
    """
    tasks = {}
    for name, column in columns.items():
        if name not in targets:
            continue
        task = find_task(column.type, find_levels(column, dtypes.get(name)))
        if task is not None:
            tasks[name] = task
    return tasks
