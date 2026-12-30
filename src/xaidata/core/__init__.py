r"""Contain what is needed to define, build and read a dataset.

``core`` knows no dataset: the datasets are in ``xaidata.datasets``.
"""

from __future__ import annotations

__all__ = [
    "BaseDataset",
    "CheckReport",
    "CheckResult",
    "Column",
    "ColumnRole",
    "ColumnType",
    "DatasetInfo",
    "RawData",
    "RemoteFile",
    "TaskType",
    "check_frame",
    "get_data_dir",
    "replace_missing_values",
    "shuffle_rows",
    "split_frame",
]

from xaidata.core.base import BaseDataset, RemoteFile
from xaidata.core.check import CheckReport, CheckResult, check_frame
from xaidata.core.data_dir import get_data_dir
from xaidata.core.info import (
    Column,
    ColumnRole,
    ColumnType,
    DatasetInfo,
    TaskType,
)
from xaidata.core.missing import replace_missing_values
from xaidata.core.raw import RawData
from xaidata.core.split import shuffle_rows, split_frame
