r"""Contain a dataset as its source gives it."""

from __future__ import annotations

__all__ = ["RawData"]

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from coola.validation import validate_in

from xaidata.core.check import check_frame
from xaidata.core.display import make_summary
from xaidata.core.info import Column
from xaidata.utils.columns import sort_columns
from xaidata.utils.dtype import describe_dtype
from xaidata.utils.rows import sort_rows

if TYPE_CHECKING:
    from collections.abc import Mapping

    import polars as pl

    from xaidata.core.check import CheckReport
    from xaidata.core.info import ColumnRole, ColumnType, DatasetInfo, TaskType


logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RawData:
    r"""A dataset as its source gives it, before any preprocessing.

    The columns are sorted by their name, see
    ``xaidata.utils.columns.sort_columns``, then the rows by all the
    columns, see ``xaidata.utils.rows.sort_rows``: ``frame`` is a sorted
    frame with the data of the one that is given, whose orders are not
    kept. A sorted frame can be ordered by its target, so shuffle it
    before taking a split or a batch in order.

    Two objects are equal if their declarations and frames are equal.
    The frames are equal if they have the same columns, the same types
    and the same rows, both in any order; a null or
    ``NaN`` is equal to itself. The object is not hashable, and it does
    not protect its frame: a change of ``frame`` in place changes the
    object. The representation gives only the name, if any, the shape
    and the targets, so no value of the data is shown.

    Args:
        frame: The source values, one row per example.
        info: What is declared about the dataset. It is completed, in a
            copy, so that ``info.columns`` has exactly the columns of the
            frame, in its order, the alphabetical one: a column that it does not declare is
            ``unknown``, and a column declared without ``dtype`` gets the
            one of the frame.

    Raises:
        ValueError: if a target or a declared column is not a column of
            the frame, if a column does not have its declared ``dtype``
            or if its declaration contradicts its type in the frame. The
            message does not show the categories of an enum, which can be
            values of the data.
        polars.exceptions.InvalidOperationError: if the rows cannot be
            sorted, because of a column of a type such as ``pl.Object``.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import DatasetInfo, RawData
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
        frame = sort_columns(self.frame)
        columns = {name: self._complete_column(name, dtype) for name, dtype in frame.schema.items()}
        object.__setattr__(self, "info", replace(self.info, columns=columns))
        object.__setattr__(self, "frame", sort_rows(frame))

    def _complete_column(self, name: str, dtype: pl.DataType) -> Column:
        r"""Return the declaration of a column with the type of the frame.

        Args:
            name: The name of a column of the frame.
            dtype: Its type in the frame.

        Returns:
            The declared column, or an unknown one, with ``dtype``.

        Raises:
            ValueError: if the declared ``dtype`` is another one, or if
                the declaration contradicts ``dtype``.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import DatasetInfo, RawData
            >>> raw = RawData(pl.DataFrame({"age": [20]}), DatasetInfo(license="CC0 1.0"))
            >>> raw._complete_column("age", pl.Int64).dtype
            Int64

            ```
        """
        column = self.info.columns.get(name, Column())
        if column.dtype is not None and column.dtype != dtype:
            msg = (
                f"The column {name!r} has the type {describe_dtype(dtype)}, "
                f"but {describe_dtype(column.dtype)} is declared"
            )
            raise ValueError(msg)
        try:
            return replace(column, dtype=dtype)
        except ValueError as error:
            msg = f"The column {name!r} of the type {describe_dtype(dtype)}: {error}"
            raise ValueError(msg) from error

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RawData):
            return NotImplemented
        # ``equals`` needs no optional library, unlike ``coola``, but it ignores the types,
        # which can differ after a change of the frame in place.
        return (
            self.info == other.info
            and self.frame.schema == other.frame.schema
            and self.frame.equals(other.frame)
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
        r"""The license of the data, see ``DatasetInfo``.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import DatasetInfo, RawData
            >>> RawData(pl.DataFrame({"age": [20]}), DatasetInfo(license="CC0 1.0")).license
            'CC0 1.0'

            ```
        """
        return self.info.license

    @property
    def target_names(self) -> tuple[str, ...]:
        r"""The names of the target columns.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import DatasetInfo, RawData
            >>> info = DatasetInfo(license="CC0 1.0", targets=("y",))
            >>> RawData(pl.DataFrame({"y": [1]}), info).target_names
            ('y',)

            ```
        """
        return self.info.targets

    @property
    def columns(self) -> Mapping[str, Column]:
        r"""The declaration of each column of the frame, in its order:
        ``info.columns``.

        A column that was not declared is of ``unknown`` type and without
        role. The types and roles are a judgement, which may be wrong or
        incomplete: a column without the ``leakage`` role can still give
        the target away.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import DatasetInfo, RawData
            >>> raw = RawData(pl.DataFrame({"age": [20]}), DatasetInfo(license="CC0 1.0"))
            >>> str(raw.columns["age"].type)
            'unknown'

            ```
        """
        return self.info.columns

    @property
    def tasks(self) -> dict[str, TaskType]:
        r"""The task of each target.

        A target whose task cannot be told (``unknown`` or ``mixed``
        type, or categorical without known levels) is not in the
        dictionary, so asking for its task raises a ``KeyError``.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column, DatasetInfo, RawData
            >>> info = DatasetInfo(
            ...     license="CC0 1.0", targets=("y",), columns={"y": Column(type="numerical")}
            ... )
            >>> raw = RawData(pl.DataFrame({"y": [1]}), info)
            >>> {name: str(task) for name, task in raw.tasks.items()}
            {'y': 'regression'}

            ```
        """
        return self.info.tasks

    def feature_names(
        self,
        *,
        types: tuple[ColumnType | str, ...] | None = None,
        exclude_roles: tuple[ColumnRole | str, ...] = (),
        include_leakage: bool = False,
    ) -> tuple[str, ...]:
        r"""Return the names of the features.

        A feature is a column that is not a target and has no
        ``identifier``, ``date`` or ``text`` role. A column with the
        ``leakage`` role gives the target away, so it is left out too,
        unless ``include_leakage`` is ``True``. ``frame`` keeps every
        column of the source.

        Args:
            types: The types to keep, as ``ColumnType`` or their values,
                in a tuple. ``None`` means all the types.
            exclude_roles: The roles of the features to leave out, as
                ``ColumnRole`` or their values, in a tuple. They add to
                the roles that are always left out.
            include_leakage: If ``True``, the columns with the
                ``leakage`` role are features. A ``leakage`` role in
                ``exclude_roles`` still leaves them out.

        Returns:
            The names, in the order of the frame.

        Raises:
            TypeError: if ``types`` or ``exclude_roles`` is not a tuple.
            ValueError: if a type or a role is unknown.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column, DatasetInfo, RawData
            >>> info = DatasetInfo(
            ...     license="CC0 1.0", columns={"sex": Column(roles=("sensitive",))}
            ... )
            >>> raw = RawData(pl.DataFrame({"sex": ["F"], "age": [20]}), info)
            >>> raw.feature_names(exclude_roles=("sensitive",))
            ('age',)

            ```
        """
        return self.info.feature_names(
            types=types, exclude_roles=exclude_roles, include_leakage=include_leakage
        )

    def check(self) -> CheckReport:
        r"""Check the frame as it is now, see ``check_frame``.

        It is useful after a change of the frame in place. The ``info``
        of a ``RawData`` built by hand is completed from its frame, so
        only what the caller declared is really verified.

        Returns:
            The report.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import DatasetInfo, RawData
            >>> raw = RawData(pl.DataFrame({"age": [20]}), DatasetInfo(license="CC0 1.0"))
            >>> raw.check().passed
            True

            ```
        """
        return check_frame(self.frame, self.info)

    def show_summary(self) -> None:
        r"""Print a summary of the dataset, see ``make_summary``.

        The summary is logged at the ``INFO`` level, as one record, so
        nothing is shown if ``logging`` is not configured.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import DatasetInfo, RawData
            >>> raw = RawData(pl.DataFrame({"age": [20]}), DatasetInfo(license="CC0 1.0"))
            >>> raw.show_summary()

            ```
        """
        logger.info("\n%s", make_summary(self))
