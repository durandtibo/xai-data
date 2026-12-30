r"""Contain the declarations of the datasets: where the data comes from,
the type and the role of each column, and the task of each target."""

from __future__ import annotations

__all__ = ["Column", "ColumnRole", "ColumnType", "DatasetInfo", "TaskType"]

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import polars as pl
from coola.validation import (
    validate_ge,
    validate_in,
    validate_int,
    validate_isinstance,
    validate_not_empty,
    validate_range,
)
from polars.datatypes import DataTypeClass

from xaidata.utils.dtype import describe_dtype, to_exact_dtype
from xaidata.utils.mapping import FrozenDict

if TYPE_CHECKING:
    import builtins


class ColumnType(StrEnum):
    r"""The type of the values of a column.

    ``CATEGORICAL`` has levels with no order, ``ORDINAL`` has levels
    with an order and ``NUMERICAL`` has quantities, where gaps matter.
    A binary column is categorical. ``MIXED`` is a column that no single
    of these types fits, for example ordered levels and "other" codes.
    A column with missing-value codes is not ``MIXED``.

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
    MIXED = "mixed"


class ColumnRole(StrEnum):
    r"""What a column is, besides its type.

    ``IDENTIFIER``, ``DATE`` and ``TEXT`` columns are not features by
    themselves. A ``REDUNDANT`` column is constant, a copy or a function
    of another column (such as its binning), so it says nothing more to
    a model: it is never a feature either. A ``LEAKAGE`` column gives the target away, because it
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
    REDUNDANT = "redundant"


# The roles of the columns that need no type.
UNTYPED_ROLES = frozenset({ColumnRole.IDENTIFIER, ColumnRole.DATE, ColumnRole.TEXT})

# The roles of the columns that are never features.
NON_FEATURE_ROLES = UNTYPED_ROLES | {ColumnRole.REDUNDANT}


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
        dtype: The type of the column in ``polars``, such as
            ``pl.Int64`` or ``pl.Enum(["a", "b"])``. It is stored as an
            instance, which matches one type only, see
            ``xaidata.utils.dtype.to_exact_dtype``: ``pl.Datetime`` is
            in microseconds without time zone.
        type: The type of the column, as ``ColumnType`` or its value.
            ``None`` means no type, which a ``DatasetInfo`` accepts only
            for an ``identifier``, a ``date`` or a ``text`` column.
        roles: The roles of the column, as ``ColumnRole`` or their
            values, in a tuple, each written once.
        levels: The levels, at least two, in a tuple. The levels of a
            ``pl.Enum`` column are its categories, however many there
            are: they are filled from them, and other levels are
            refused. The levels are values of ``dtype``. ``NaN`` is not
            a level, and a ``bool`` is a level of a ``pl.Boolean``
            column only. The levels of an ``ordinal`` column are written
            from the lowest to the highest, which cannot be checked.
        positive_class: The positive level of a binary target. It is a
            ``bool`` for a ``pl.Boolean`` column only.
        missing_codes: The codes that the source uses for a missing
            value, in a tuple, each written once. The codes are values
            of ``dtype``. A code is not a level, so the codes of a
            ``pl.Enum`` column, whose values are all levels, are empty.
            A null is not listed, in ``levels`` either, ``NaN`` is not
            a code, and a ``bool`` is a code of a ``pl.Boolean`` column
            only.
        description: One short sentence that says what the column is, or
            ``None`` if it is not known. It is information only: no
            check, cached file or feature selection depends on it.

    Raises:
        TypeError: if ``dtype`` is not a type of ``polars``, if it is
            a ``pl.Enum``, ``pl.List``, ``pl.Array`` or ``pl.Struct``
            without its parameters, or if
            ``roles``, ``levels`` or ``missing_codes`` is not a tuple,
            so that a string is not read as its characters, if a
            level, a code or the positive class is not hashable, or if
            ``description`` is neither a ``str`` nor ``None``.
        ValueError: if the type or a role is unknown, if a role is
            written twice, if ``None`` is one of the levels or of the
            codes, if a code is repeated or is one of the levels, if
            ``NaN`` is a level or a code, if a level, a code or the
            positive class is a ``bool`` and the column is not boolean,
            if the column has
            less than two levels or a repeated level (except a
            ``pl.Enum``), if the levels of a ``pl.Enum`` are not its
            categories, if a level or a code is
            not a value of ``dtype``, if the
            positive class is not one of the levels, or if ``description``
            is empty or made of blanks.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column
        >>> column = Column(pl.Int64, "categorical", levels=(0, 1), positive_class=1)
        >>> str(column.type)
        'categorical'

        ```
    """

    dtype: pl.DataType | builtins.type[pl.DataType]
    type: ColumnType | str | None = None
    roles: tuple[ColumnRole | str, ...] = ()
    levels: tuple[Any, ...] | None = None
    positive_class: Any = None
    missing_codes: tuple[Any, ...] = ()
    description: str | None = None

    def __post_init__(self) -> None:
        validate_isinstance(self.dtype, (pl.DataType, DataTypeClass), name="dtype")
        validate_isinstance(self.roles, tuple, name="roles")
        validate_isinstance(self.missing_codes, tuple, name="missing_codes")
        if self.levels is not None:
            validate_isinstance(self.levels, tuple, name="levels")
        self._check_hashable()
        self._check_description()
        # A class would match every type of its family.
        object.__setattr__(self, "dtype", to_exact_dtype(self.dtype))
        # The values are converted, so an unknown one raises.
        object.__setattr__(self, "type", None if self.type is None else ColumnType(self.type))
        object.__setattr__(self, "roles", tuple(ColumnRole(role) for role in self.roles))
        self._check_roles_and_nulls()
        # Before the other checks: two ``NaN`` are not repeated, and ``True == 1``.
        self._check_nan_and_bool()
        if isinstance(self.dtype, pl.Enum):
            categories = tuple(self.dtype.categories)
            if self.levels is not None and self.levels != categories:
                # The categories can be values of the data, so they are not shown.
                msg = f"The levels of a pl.Enum are its categories, not {self.levels}"
                raise ValueError(msg)
            object.__setattr__(self, "levels", categories)
        elif self.levels is not None:
            validate_ge(len(self.levels), 2, name="number of levels")
            if len(set(self.levels)) != len(self.levels):
                msg = f"The levels are repeated: {self.levels}"
                raise ValueError(msg)
            self._check_values(self.levels, name="levels")
        self._check_values(self.missing_codes, name="missing codes")
        self._check_codes()
        self._check_positive_class()

    def _check_hashable(self) -> None:
        r"""Check that the levels, the codes and the positive class can
        be hashed, so the column can be.

        Raises:
            TypeError: if one of them is not hashable.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column
            >>> Column(pl.Int64, "categorical", levels=(0, 1))._check_hashable()

            ```
        """
        for name, values in (
            ("levels", self.levels or ()),
            ("missing_codes", self.missing_codes),
            ("positive_class", (self.positive_class,)),
        ):
            for value in values:
                try:
                    hash(value)
                except TypeError as error:
                    msg = f"{name} must be hashable, not {type(value).__name__}"
                    raise TypeError(msg) from error

    def _check_nan_and_bool(self) -> None:
        r"""Check that ``NaN`` is neither a level nor a code, and that a
        ``bool`` is one in a boolean column only.

        Raises:
            ValueError: if ``NaN`` is one of the levels or of the codes
                of missing values, or if one of them is a ``bool`` and
                the column is not boolean.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column
            >>> Column(pl.Int64, "categorical", levels=(0, 1))._check_nan_and_bool()

            ```
        """
        for name, values in (("levels", self.levels or ()), ("missing_codes", self.missing_codes)):
            if any(isinstance(value, float) and math.isnan(value) for value in values):
                msg = f"NaN cannot be in {name}"
                raise ValueError(msg)
            if self.dtype != pl.Boolean and any(isinstance(value, bool) for value in values):
                msg = f"{name} cannot have a bool in a column of {describe_dtype(self.dtype)}"
                raise ValueError(msg)

    def _check_codes(self) -> None:
        r"""Check that no code is repeated and that no code is a level.

        Raises:
            ValueError: if a code is written twice or is one of the
                levels.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column
            >>> Column(pl.Int64, "numerical", missing_codes=(-9,))._check_codes()

            ```
        """
        if len(set(self.missing_codes)) != len(self.missing_codes):
            msg = f"A code of a missing value is repeated: {self.missing_codes}"
            raise ValueError(msg)
        levels = set(self.levels or ())
        both = tuple(code for code in self.missing_codes if code in levels)
        if not both:
            return
        # The categories of an enum can be values of the data, so they are not shown.
        shown = f"{len(both)} of them" if isinstance(self.dtype, pl.Enum) else str(both)
        msg = f"A code of a missing value cannot be a level: {shown}"
        raise ValueError(msg)

    def _check_positive_class(self) -> None:
        r"""Check that the positive class, if there is one, is one of
        the levels, and a ``bool`` only for a boolean column.

        Raises:
            ValueError: if the positive class is not one of the levels, or
                is a ``bool`` and the column is not boolean.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column
            >>> Column(pl.Int64, "categorical", levels=(0, 1))._check_positive_class()

            ```
        """
        if self.positive_class is None:
            return
        # ``True == 1``, so a ``bool`` would be read as a level of numbers.
        if isinstance(self.positive_class, bool) and self.dtype != pl.Boolean:
            msg = (
                f"positive class cannot be a bool in a column of {describe_dtype(self.dtype)}: "
                "give one of its levels"
            )
            raise ValueError(msg)
        if not isinstance(self.dtype, pl.Enum):
            validate_in(self.positive_class, self.levels or (), name="positive class")
        # ``validate_in`` would show the categories, which can be values of the data.
        elif self.positive_class not in (self.levels or ()):
            msg = (
                "positive class must be one of the categories of the pl.Enum, "
                f"got {self.positive_class!r}"
            )
            raise ValueError(msg)

    def _check_description(self) -> None:
        r"""Check the description, if there is one.

        Raises:
            TypeError: if ``description`` is not a ``str``.
            ValueError: if ``description`` is empty or made of blanks.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column
            >>> Column(pl.Int64, "numerical", description="Age.")._check_description()

            ```
        """
        if self.description is None:
            return
        validate_isinstance(self.description, str, name="description")
        # A description made of blanks says nothing.
        validate_not_empty(self.description.strip(), name="description")

    def _check_roles_and_nulls(self) -> None:
        r"""Check that no role is written twice and that no null is
        listed in the levels or the codes.

        Raises:
            ValueError: if a role is written twice, or if ``None`` is one
                of the levels or of the codes of missing values.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column
            >>> Column(pl.Int64, "numerical")._check_roles_and_nulls()

            ```
        """
        if len(set(self.roles)) != len(self.roles):
            msg = f"A role is written twice: {tuple(str(role) for role in self.roles)}"
            raise ValueError(msg)
        for name, values in (("levels", self.levels), ("missing_codes", self.missing_codes)):
            # A null is the missing value of ``polars``, not a value of the column.
            if values is not None and any(value is None for value in values):
                msg = f"None cannot be in {name}: a null is never listed"
                raise ValueError(msg)

    def _check_values(self, values: tuple[Any, ...], *, name: str) -> None:
        r"""Check that values are values of the type of the column.

        Args:
            values: The values. Nothing is checked if there is none.
            name: What the values are, for the message of the error.

        Raises:
            ValueError: if a value is not a value of ``dtype``.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column
            >>> Column(pl.Int64, "numerical")._check_values((1, 2), name="levels")

            ```
        """
        if not values:
            return
        try:
            pl.Series(values, dtype=self.dtype, strict=True)
        except (TypeError, OverflowError, pl.exceptions.PolarsError) as error:
            msg = f"The {name} {values} are not values of {describe_dtype(self.dtype)}"
            raise ValueError(msg) from error

    @property
    def task(self) -> TaskType | None:
        r"""The task if this column is a target.

        ``None`` if it cannot be told: the column has no type or is
        ``mixed``, or it is categorical and has less than two known
        levels.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column
            >>> str(Column(pl.Int64, "categorical", levels=(0, 1)).task)
            'binary_classification'

            ```
        """
        if self.type == ColumnType.NUMERICAL:
            return TaskType.REGRESSION
        if self.type == ColumnType.ORDINAL:
            return TaskType.ORDINAL_REGRESSION
        if self.type != ColumnType.CATEGORICAL or self.levels is None or len(self.levels) < 2:
            return None
        if len(self.levels) == 2:
            return TaskType.BINARY_CLASSIFICATION
        return TaskType.MULTICLASS_CLASSIFICATION


@dataclass(frozen=True, kw_only=True)
class DatasetInfo:
    r"""What is declared about a dataset.

    The license and the other information given here may be inaccurate
    or out of date: check the original source, and that its terms allow
    your use case.

    A declaration is complete: every column has a type, unless it has the
    role ``identifier``, ``date`` or ``text``, and every target has a type
    that gives its task, see ``Column.task``. A target is the value to
    predict, so ``sensitive`` is the only role that it can have.

    A declaration is also enough to build a model: a ``categorical`` or
    ``ordinal`` column has ``levels``, unless it has the role
    ``redundant`` (a ``pl.Enum`` has them from its categories), and a
    binary target has a ``positive_class``.

    Args:
        license: The license of the data, or what is known about it
            when none is declared. It is not empty nor made of blanks.
        name: The name of the dataset, made of lowercase letters,
            digits and underscores, and not starting with an underscore.
            It is the name of its directory.
        columns: The ``Column`` of every column of the frame, by name,
            in any order, at least one. They are copied in a read-only
            mapping, sorted by name, see
            ``xaidata.utils.columns.sort_columns``.
        targets: The names of the target columns, in a tuple. Their order
            is kept, in ``tasks`` too.
        num_rows: The number of rows, at least 1.
        source: The page of the original source, where the license is
            checked, not the URL of a file. ``None`` means that it is
            not declared.
        version: The version of the frame that ``xaidata`` builds from
            the source, not a version of the source, at least 1.

    Raises:
        TypeError: if ``license`` or ``name`` is not a string,
            ``columns`` is not a mapping, one of its names is not a string or one of its values
            is not a ``Column``, ``targets`` is not a tuple or one of its
            names is not a string, ``source`` is
            neither a string nor ``None``, or ``version`` or ``num_rows``
            is not an ``int``.
        ValueError: if ``license`` is empty or made of blanks, if
            ``columns`` is empty, if
            ``num_rows`` or ``version`` is less than 1, if ``name`` has a
            character that is not allowed, if a target is repeated or is
            not one of the columns, if a target has another role than
            ``sensitive``, if a column without the role
            ``identifier``, ``date`` or ``text`` has no type, if the type
            of a target gives no task (no type, ``mixed``, or
            ``categorical`` with less than two levels), if a target
            with a positive class does not have two levels, if a binary
            target has no positive class, or if a ``categorical`` or
            ``ordinal`` column without the role ``redundant`` has no
            levels.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo
        >>> info = DatasetInfo(
        ...     license="CC0 1.0",
        ...     name="toy",
        ...     columns={"y": Column(pl.Int64, "numerical")},
        ...     targets=("y",),
        ... )
        >>> list(info.columns)
        ['y']

        ```
    """

    license: str
    name: str
    columns: Mapping[str, Column]
    targets: tuple[str, ...] = ()
    num_rows: int | None = None
    source: str | None = None
    version: int = 1

    def __post_init__(self) -> None:
        validate_isinstance(self.name, str, name="name")
        validate_isinstance(self.columns, Mapping, name="columns")
        validate_not_empty(self.columns, name="columns")
        for name, column in self.columns.items():
            validate_isinstance(name, str, name="column name")
            validate_isinstance(column, Column, name=f"column {name!r}")
        validate_isinstance(self.targets, tuple, name="targets")
        for name in self.targets:
            validate_isinstance(name, str, name="target name")
        validate_isinstance(self.license, str, name="license")
        # A license made of blanks says nothing.
        validate_not_empty(self.license.strip(), name="license")
        validate_isinstance(self.source, str | None, name="source")
        if self.num_rows is not None:
            validate_int(self.num_rows, name="num_rows")
            validate_ge(self.num_rows, 1, name="num_rows")
        validate_int(self.version, name="version")
        validate_ge(self.version, 1, name="version")
        object.__setattr__(self, "columns", FrozenDict(dict(sorted(self.columns.items()))))
        if not NAME_PATTERN.fullmatch(self.name):
            msg = f"Invalid dataset name {self.name!r}: it must match {NAME_PATTERN.pattern!r}"
            raise ValueError(msg)
        if len(set(self.targets)) != len(self.targets):
            msg = f"targets has repeated names: {self.targets}"
            raise ValueError(msg)
        self._check_columns_and_targets()

    def _check_columns_and_targets(self) -> None:
        r"""Check that every column that needs a type or levels has
        them, and that every target is a column with no role but
        ``sensitive``, a task and, if it is binary, a positive class.

        Raises:
            ValueError: if a column without the role ``identifier``,
                ``date`` or ``text`` has no type, if a target is not one
                of the columns, has another role than ``sensitive`` or
                has no task, if a target with a positive class does not
                have two levels, if a binary target has no positive class,
                or if a ``categorical`` or ``ordinal`` column without the
                role ``redundant`` has no levels.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column, DatasetInfo
            >>> info = DatasetInfo(
            ...     license="CC0 1.0", name="toy", columns={"x": Column(pl.Int64, "numerical")}
            ... )
            >>> info._check_columns_and_targets()

            ```
        """
        untyped = tuple(
            name
            for name, column in self.columns.items()
            if column.type is None and not UNTYPED_ROLES.intersection(column.roles)
        )
        if untyped:
            msg = (
                f"The columns {untyped} have no type: give one, or the role identifier, date "
                "or text"
            )
            raise ValueError(msg)
        for name in self.targets:
            validate_in(name, tuple(self.columns), name="target")
            column = self.columns[name]
            for role in column.roles:
                validate_in(role, (ColumnRole.SENSITIVE,), name=f"role of the target {name!r}")
            if column.task is None:
                msg = (
                    f"The target {name!r} has no task: its type must be numerical, ordinal or "
                    "categorical with at least two levels"
                )
                raise ValueError(msg)
            if column.positive_class is not None:
                validate_range(len(column.levels or ()), 2, 2, name=f"number of levels of {name!r}")
            elif column.task == TaskType.BINARY_CLASSIFICATION:
                msg = f"The binary target {name!r} has no positive class: give positive_class"
                raise ValueError(msg)
        unlisted = tuple(
            name
            for name, column in self.columns.items()
            if column.type in (ColumnType.CATEGORICAL, ColumnType.ORDINAL)
            and column.levels is None
            and ColumnRole.REDUNDANT not in column.roles
        )
        if unlisted:
            msg = (
                f"The categorical or ordinal columns {unlisted} have no levels: give levels, a "
                "pl.Enum, the type mixed or the role redundant"
            )
            raise ValueError(msg)

    @property
    def schema(self) -> dict[str, pl.DataType | builtins.type[pl.DataType]]:
        r"""The ``polars`` type of each column, in the order of the
        columns.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column, DatasetInfo
            >>> info = DatasetInfo(
            ...     license="CC0 1.0", name="toy", columns={"y": Column(pl.Int64, "numerical")}
            ... )
            >>> info.schema
            {'y': Int64}

            ```
        """
        return {name: column.dtype for name, column in self.columns.items()}

    @property
    def tasks(self) -> dict[str, TaskType]:
        r"""The task of each target, in the order of ``targets``.

        Every target has a task.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column, DatasetInfo
            >>> info = DatasetInfo(
            ...     license="CC0 1.0",
            ...     name="toy",
            ...     columns={"y": Column(pl.Int64, "numerical")},
            ...     targets=("y",),
            ... )
            >>> {name: str(task) for name, task in info.tasks.items()}
            {'y': 'regression'}

            ```
        """
        tasks = {name: self.columns[name].task for name in self.targets}
        # A target always has a task.
        return {name: task for name, task in tasks.items() if task is not None}

    def feature_names(
        self,
        *,
        types: tuple[ColumnType | str, ...] | None = None,
        exclude_roles: tuple[ColumnRole | str, ...] = (),
        include_leakage: bool = False,
    ) -> tuple[str, ...]:
        r"""Return the names of the features.

        A feature is a column that is not a target and has no
        ``identifier``, ``date``, ``text`` or ``redundant`` role. A column
        with the ``leakage`` role gives the target away, so it is left out too,
        unless ``include_leakage`` is ``True``. The roles are a
        judgement: a feature can still give the target away.

        Args:
            types: The types to keep, as ``ColumnType`` or their values,
                in a tuple. ``None`` means all the types.
            exclude_roles: The roles of the features to leave out, as
                ``ColumnRole`` or their values, in a tuple. They add to
                the roles that are always left out.
            include_leakage: If ``True``, the columns with the
                ``leakage`` role are features, for example to reproduce
                an experiment that used them. A ``leakage`` role in
                ``exclude_roles`` still leaves them out.

        Returns:
            The names, in the order of the columns.

        Raises:
            TypeError: if ``types`` or ``exclude_roles`` is not a tuple,
                or ``include_leakage`` is not a ``bool``.
            ValueError: if a type or a role is unknown.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column, DatasetInfo
            >>> info = DatasetInfo(
            ...     license="CC0 1.0",
            ...     name="toy",
            ...     columns={
            ...         "x": Column(pl.Int64, "numerical"),
            ...         "y": Column(pl.Int64, "numerical"),
            ...     },
            ...     targets=("y",),
            ... )
            >>> info.feature_names()
            ('x',)

            ```
        """
        if types is not None:
            validate_isinstance(types, tuple, name="types")
        validate_isinstance(exclude_roles, tuple, name="exclude_roles")
        validate_isinstance(include_leakage, bool, name="include_leakage")
        kept = None if types is None else {ColumnType(value) for value in types}
        excluded = NON_FEATURE_ROLES | {ColumnRole(role) for role in exclude_roles}
        if not include_leakage:
            excluded |= {ColumnRole.LEAKAGE}
        return tuple(
            name
            for name, column in self.columns.items()
            if name not in self.targets
            and not excluded.intersection(column.roles)
            and (kept is None or column.type in kept)
        )
