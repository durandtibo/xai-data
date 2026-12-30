r"""Test that the table of datasets of the documentation gives what the
datasets declare, and that the rest of the documentation does not repeat
its numbers."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

from xaidata.datasets import get_dataset_class, list_datasets

ROOT = Path(__file__).resolve().parents[2]

DOCUMENT = "docs/docs/uguide/datasets.md"


def read_table() -> dict[str, dict[str, str]]:
    r"""Return the rows of the table of datasets of the guide, by name
    of dataset."""
    lines = (ROOT / DOCUMENT).read_text().splitlines()
    start = next(
        i for i, line in enumerate(lines) if line.startswith("| Dataset ") and "| Name " in line
    )
    end = next((i for i in range(start, len(lines)) if not lines[i].startswith("|")), len(lines))
    table = [[cell.strip() for cell in line.split("|")[1:-1]] for line in lines[start:end]]
    rows = [dict(zip(table[0], cells, strict=True)) for cells in table[2:]]
    return {row["Name"].strip("`"): row for row in rows}


def read_section(name: str) -> str:
    r"""Return the section of a dataset in the guide."""
    title = next(
        row["Dataset"][1:].split("]")[0] for key, row in read_table().items() if key == name
    )
    text = (ROOT / DOCUMENT).read_text()
    return text.split(f"\n## {title}\n")[1].split("\n## ")[0]


def find_counts(text: str, num_rows: int) -> list[str]:
    r"""Return the counts of rows or features that a text gives."""
    return re.findall(rf"\b(?:{num_rows}|{num_rows:,})\b|\b[\d,]+ (?:rows|features)\b", text)


def get_num_rows(name: str) -> int:
    r"""Return the number of rows that a dataset declares."""
    num_rows = get_dataset_class(name).info.num_rows
    assert num_rows is not None
    return num_rows


def test_documented_table_has_every_dataset() -> None:
    assert sorted(read_table()) == list(list_datasets())


@pytest.mark.parametrize("name", list_datasets())
def test_documented_dataset_is_the_declared_one(name: str) -> None:
    info = get_dataset_class(name).info
    row = read_table()[name]
    assert int(row["Rows"]) == info.num_rows
    assert int(row["Features"]) == len(info.feature_names())
    assert row["Task"] == ", ".join(str(task).replace("_", " ") for task in info.tasks.values())


@pytest.mark.parametrize("name", list_datasets())
def test_guide_section_does_not_repeat_the_counts(name: str) -> None:
    assert find_counts(read_section(name), get_num_rows(name)) == []


@pytest.mark.parametrize("name", list_datasets())
def test_class_docstring_does_not_repeat_the_counts(name: str) -> None:
    cls = get_dataset_class(name)
    docstring = inspect.getdoc(cls)
    assert docstring is not None
    assert find_counts(docstring, get_num_rows(name)) == []


@pytest.mark.parametrize("name", list_datasets())
def test_module_docstring_does_not_repeat_the_counts(name: str) -> None:
    cls = get_dataset_class(name)
    docstring = inspect.getdoc(inspect.getmodule(cls))
    assert docstring is not None
    assert find_counts(docstring, get_num_rows(name)) == []
