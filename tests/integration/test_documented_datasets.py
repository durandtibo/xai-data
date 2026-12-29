r"""Test that the tables of datasets of the documentation give what the
datasets declare."""

from __future__ import annotations

from pathlib import Path

import pytest

from xaidata.datasets import get_dataset_class, list_datasets

ROOT = Path(__file__).resolve().parents[2]

DOCUMENTS = ("README.md", "docs/docs/index.md", "docs/docs/uguide/datasets.md")


def read_table(document: str) -> dict[str, dict[str, str]]:
    r"""Return the rows of the table of datasets of a document, by name
    of dataset."""
    lines = (ROOT / document).read_text().splitlines()
    start = next(
        i for i, line in enumerate(lines) if line.startswith("| Dataset ") and "| Name " in line
    )
    end = next((i for i in range(start, len(lines)) if not lines[i].startswith("|")), len(lines))
    table = [[cell.strip() for cell in line.split("|")[1:-1]] for line in lines[start:end]]
    rows = [dict(zip(table[0], cells, strict=True)) for cells in table[2:]]
    return {row["Name"].strip("`"): row for row in rows}


@pytest.mark.parametrize("document", DOCUMENTS)
def test_documented_table_has_every_dataset(document: str) -> None:
    assert sorted(read_table(document)) == list(list_datasets())


@pytest.mark.parametrize("name", list_datasets())
@pytest.mark.parametrize("document", DOCUMENTS)
def test_documented_dataset_is_the_declared_one(document: str, name: str) -> None:
    info = get_dataset_class(name).info
    row = read_table(document)[name]
    assert int(row["Rows"]) == info.num_rows
    assert int(row["Features"]) == len(info.feature_names())
    assert row["Task"] == ", ".join(str(task).replace("_", " ") for task in info.tasks.values())
