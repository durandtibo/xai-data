r"""Contain a dataset as its source gives it."""

from __future__ import annotations

__all__ = ["RawData"]

from dataclasses import dataclass
from typing import TYPE_CHECKING

from coola.equality import objects_are_equal
from coola.validation import validate_in
from rich.console import Console

from xaidata.datasets.info import (
    NON_FEATURE_ROLES,
    Column,
    ColumnRole,
    ColumnType,
    DatasetInfo,
    TaskType,
    find_levels,
    find_task,
)
from xaidata.datasets.summary import make_summary

if TYPE_CHECKING:
    from collections.abc import Iterable

    import polars as pl


@dataclass(frozen=True)
class RawData:
    r"""A dataset as its source gives it, before any preprocessing.

    Two objects are equal if their declarations and frames are equal.
    The frames are equal if they have the same columns, types and values
    in the same order; a null or ``NaN`` is equal to itself. The object
    is not hashable, and its frame is not copied: a change of the frame
    in place changes the object. The representation gives only the name,
    if any, the shape and the targets, so no value of the data is shown.

    Args:
        frame: The source values, one row per example.
        info: What is declared about the dataset. A column that it does
            not declare is ``unknown``.

    Raises:
        ValueError: if a target or a declared column is not a column of
            the frame.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.datasets import DatasetInfo, RawData
        >>> raw = RawData(
        ...     pl.DataFrame({"age": [20], "label": [1]}),
        ...     DatasetInfo(license="CC0 1.0", targets=("label",)),
        ... )
        >>> raw.frame.shape
        (1, 2)

        ```
    """

    frame: pl.DataFrame
    info: DatasetInfo

    def __post_init__(self) -> None:
        for name in self.info.targets:
            validate_in(name, self.frame.columns, name="target")
        for name in self.info.columns:
            validate_in(name, self.frame.columns, name="declared column")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RawData):
            return NotImplemented
        return self.info == other.info and objects_are_equal(
            self.frame, other.frame, equal_nan=True
        )

    def __hash__(self) -> int:
        # The frame is not hashable.
        msg = f"unhashable type: {type(self).__qualname__!r}"
        raise TypeError(msg)

    def __repr__(self) -> str:
        name = "" if self.info.name is None else f"name={self.info.name!r}, "
        return (
            f"{type(self).__qualname__}({name}shape={self.frame.shape}, "
            f"target_names={self.target_names})"
        )

    @property
    def license(self) -> str:
        r"""The license of the data, see ``DatasetInfo``."""
        return self.info.license

    @property
    def target_names(self) -> tuple[str, ...]:
        r"""The names of the target columns."""
        return self.info.targets

    @property
    def columns(self) -> dict[str, Column]:
        r"""The declaration of each column of the frame, in its order.

        A column that is not declared is ``Column()``, of ``unknown``
        type and without role. The types and roles are a judgement, which
        may be wrong or incomplete: a column without the ``leakage`` role
        can still give the target away.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.datasets import DatasetInfo, RawData
            >>> raw = RawData(pl.DataFrame({"age": [20]}), DatasetInfo(license="CC0 1.0"))
            >>> str(raw.columns["age"].type)
            'unknown'

            ```
        """
        declared = self.info.columns
        return {name: declared.get(name, Column()) for name in self.frame.columns}

    @property
    def tasks(self) -> dict[str, TaskType]:
        r"""The task of each target.

        A target whose task cannot be told (``unknown`` or ``mixed``
        type, or categorical without known levels) is not in the
        dictionary, so asking for its task raises a ``KeyError``.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.datasets import Column, DatasetInfo, RawData
            >>> info = DatasetInfo(
            ...     license="CC0 1.0", targets=("y",), columns={"y": Column(type="numerical")}
            ... )
            >>> raw = RawData(pl.DataFrame({"y": [1]}), info)
            >>> {name: str(task) for name, task in raw.tasks.items()}
            {'y': 'regression'}

            ```
        """
        tasks = {}
        for name, column in self.columns.items():
            if name not in self.target_names:
                continue
            task = find_task(column.type, find_levels(column, self.frame.schema[name]))
            if task is not None:
                tasks[name] = task
        return tasks

    def feature_names(
        self,
        *,
        types: Iterable[ColumnType | str] | None = None,
        exclude_roles: Iterable[ColumnRole | str] = (),
    ) -> tuple[str, ...]:
        r"""Return the names of the features.

        A feature is a column that is not a target and has no
        ``identifier``, ``date`` or ``text`` role.

        Args:
            types: The types to keep, as ``ColumnType`` or their values.
                ``None`` means all the types.
            exclude_roles: The roles of the features to leave out, as
                ``ColumnRole`` or their values.

        Returns:
            The names, in the order of the frame.

        Raises:
            ValueError: if a type or a role is unknown.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.datasets import Column, DatasetInfo, RawData
            >>> info = DatasetInfo(
            ...     license="CC0 1.0", columns={"sex": Column(roles=("sensitive",))}
            ... )
            >>> raw = RawData(pl.DataFrame({"sex": ["F"], "age": [20]}), info)
            >>> raw.feature_names(exclude_roles=("sensitive",))
            ('age',)

            ```
        """
        kept = None if types is None else {ColumnType(value) for value in types}
        excluded = NON_FEATURE_ROLES | {ColumnRole(role) for role in exclude_roles}
        return tuple(
            name
            for name, column in self.columns.items()
            if name not in self.target_names
            and not excluded.intersection(column.roles)
            and (kept is None or column.type in kept)
        )

    def show_summary(self, *, console: Console | None = None) -> None:
        r"""Print a summary of the dataset, see ``make_summary``.

        Args:
            console: The ``rich`` console where the summary is printed.
                ``None`` means a new console on the standard output.

        Example:
            ```pycon
            >>> from io import StringIO
            >>> import polars as pl
            >>> from rich.console import Console
            >>> from xaidata.datasets import DatasetInfo, RawData
            >>> raw = RawData(pl.DataFrame({"age": [20]}), DatasetInfo(license="CC0 1.0"))
            >>> raw.show_summary(console=Console(file=StringIO()))

            ```
        """
        console = console or Console()
        columns = self.columns
        console.print(
            make_summary(
                self.frame,
                target_names=self.target_names,
                license_info=self.license,
                # An identifier, a date or a text without a declared type has none.
                column_types={
                    name: ColumnType(column.type)
                    for name, column in columns.items()
                    if column.type != ColumnType.UNKNOWN
                    or not NON_FEATURE_ROLES.intersection(column.roles)
                },
                tasks=self.tasks,
                missing_values={
                    name: column.missing_codes
                    for name, column in columns.items()
                    if column.missing_codes
                },
            )
        )
