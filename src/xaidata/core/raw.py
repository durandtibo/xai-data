r"""Contain a dataset as its source gives it."""

from __future__ import annotations

__all__ = ["RawData"]

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from xaidata.core.check import check_frame
from xaidata.core.display import make_summary
from xaidata.utils.columns import sort_columns
from xaidata.utils.dtype import describe_schema_differences
from xaidata.utils.rows import sort_rows

if TYPE_CHECKING:
    from collections.abc import Mapping

    import polars as pl

    from xaidata.core.check import CheckReport
    from xaidata.core.info import Column, ColumnRole, ColumnType, DatasetInfo, TaskType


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
    object. The representation gives only the name, the shape and the
    targets, so no value of the data is shown.

    Args:
        frame: The source values, one row per example.
        info: What is declared about the dataset. The names and types
            of the frame are the ones of ``info.schema``. The number of
            rows, the targets and the levels are not verified here, see
            ``check``.

    Raises:
        ValueError: if a column of ``info.columns`` is not in the
            frame, if the frame has another column or if a column does
            not have its declared ``dtype``. The message does not show
            the categories of an enum, which can be values of the data.
        polars.exceptions.InvalidOperationError: if the rows cannot be
            sorted, because of a column of a type such as ``pl.Object``.

    Example:
        ```pycon
        >>> import polars as pl
        >>> from xaidata.core import Column, DatasetInfo, RawData
        >>> info = DatasetInfo(
        ...     license="CC0 1.0",
        ...     name="toy",
        ...     columns={"age": Column(pl.Int64), "label": Column(pl.Int64)},
        ...     targets=("label",),
        ... )
        >>> raw = RawData(pl.DataFrame({"age": [20], "label": [1]}), info)
        >>> raw.frame.shape
        (1, 2)

        ```
    """

    frame: pl.DataFrame
    info: DatasetInfo

    def __post_init__(self) -> None:
        frame = sort_columns(self.frame)
        differences = describe_schema_differences(frame.schema, self.info.schema)
        if differences:
            msg = (
                f"The frame does not have the declared columns of {self.info.name!r}: {differences}"
            )
            raise ValueError(msg)
        object.__setattr__(self, "frame", sort_rows(frame))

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
        return (
            f"{type(self).__qualname__}(name={self.info.name!r}, shape={self.frame.shape}, "
            f"target_names={self.target_names})"
        )

    @property
    def license(self) -> str:
        r"""The license of the data, see ``DatasetInfo``.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column, DatasetInfo, RawData
            >>> info = DatasetInfo(license="CC0 1.0", name="toy", columns={"age": Column(pl.Int64)})
            >>> RawData(pl.DataFrame({"age": [20]}), info).license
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
            >>> from xaidata.core import Column, DatasetInfo, RawData
            >>> info = DatasetInfo(
            ...     license="CC0 1.0", name="toy", columns={"y": Column(pl.Int64)}, targets=("y",)
            ... )
            >>> RawData(pl.DataFrame({"y": [1]}), info).target_names
            ('y',)

            ```
        """
        return self.info.targets

    @property
    def columns(self) -> Mapping[str, Column]:
        r"""The declaration of each column of the frame, in its order:
        ``info.columns``.

        The types and roles are a judgement, which may be wrong or
        incomplete: a column without the ``leakage`` role can still give
        the target away.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column, DatasetInfo, RawData
            >>> info = DatasetInfo(license="CC0 1.0", name="toy", columns={"age": Column(pl.Int64)})
            >>> raw = RawData(pl.DataFrame({"age": [20]}), info)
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
            ...     license="CC0 1.0",
            ...     name="toy",
            ...     columns={"y": Column(pl.Int64, "numerical")},
            ...     targets=("y",),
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
            ...     license="CC0 1.0",
            ...     name="toy",
            ...     columns={"age": Column(pl.Int64), "sex": Column(pl.String, roles=("sensitive",))},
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

        It is useful after a change of the frame in place.

        Returns:
            The report.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column, DatasetInfo, RawData
            >>> info = DatasetInfo(license="CC0 1.0", name="toy", columns={"age": Column(pl.Int64)})
            >>> raw = RawData(pl.DataFrame({"age": [20]}), info)
            >>> raw.check().passed
            True

            ```
        """
        return check_frame(self.frame, self.info)

    def show_summary(self) -> None:
        r"""Log a summary of the dataset, see ``make_summary``.

        The summary is logged at the ``INFO`` level, as one record, so
        nothing is shown if ``logging`` is not configured.

        Example:
            ```pycon
            >>> import polars as pl
            >>> from xaidata.core import Column, DatasetInfo, RawData
            >>> info = DatasetInfo(license="CC0 1.0", name="toy", columns={"age": Column(pl.Int64)})
            >>> raw = RawData(pl.DataFrame({"age": [20]}), info)
            >>> raw.show_summary()

            ```
        """
        logger.info("\n%s", make_summary(self))
