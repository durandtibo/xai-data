from __future__ import annotations

import pytest

from xaidata.utils.table import format_table

##################################
#     Tests for format_table     #
##################################


def test_format_table() -> None:
    assert format_table(["name", "n"], [["a", "5"], ["bbbbb", "10"]], right=["n"]) == (
        "name    n\n-----  --\na       5\nbbbbb  10"
    )


def test_format_table_left_by_default() -> None:
    assert format_table(["x", "y"], [["long", "1"]]) == "x     y\n----  -\nlong  1"


def test_format_table_no_rows() -> None:
    assert format_table(["x", "y"], []) == "x  y\n-  -"


@pytest.mark.parametrize(("cell", "escaped"), [("a\nb", "a\\nb"), ("a\rb", "a\\rb")])
def test_format_table_escapes_line_breaks(cell: str, escaped: str) -> None:
    assert format_table(["x"], [[cell]]) == f"x\n----\n{escaped}"


@pytest.mark.parametrize("row", [["1"], ["1", "2", "3"]])
def test_format_table_wrong_number_of_cells(row: list[str]) -> None:
    with pytest.raises(ValueError, match=r"zip\(\) argument"):
        format_table(["x", "y"], [row])
